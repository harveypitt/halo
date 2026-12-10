import argparse
import base64
import json
import os
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError

from alive_labeler.budget import check_router_budget, openrouter_cost
from alive_labeler.draft import NATIVE_BOX_FIELDS, Draft, InvalidCall
from alive_labeler.falcon import falcon_detector
from alive_labeler.media import frame_overlay
from alive_labeler.metrics import _match_observations, _observations, iou
from alive_labeler.pilot import GEMINI, OPENROUTER, STRICT, TEACHER, write_json
from alive_labeler.raw_qwen import completion, decode_json


def apply_ops(draft, frame, ops, box_format):
    if not isinstance(ops, list):
        raise ValueError("Expected a JSON array of operations")
    field = NATIVE_BOX_FIELDS[box_format]
    seen = set()
    for op in ops:
        if not isinstance(op, dict):
            raise ValueError("Expected an operation object")
        name = op.get("op")
        if name == "add" and op.keys() == {"op", "class", field}:
            continue
        if (name == "fix_box" and op.keys() == {"op", "id", field}) or (
            name == "reject" and op.keys() == {"op", "id"}
        ):
            key = op["id"]
            if (
                not isinstance(key, str)
                or key in seen
                or draft.state["observations"].get(key, {}).get("frame") != frame
            ):
                raise ValueError("Operation needs a unique observation ID from this frame")
            seen.add(key)
        else:
            raise ValueError("Only native fix_box, add and reject operations are allowed")
    if ops:
        draft.call(
            "edit",
            {"ops": [{**op, "frame": frame} if op["op"] == "add" else op for op in ops]},
            procedure=True,
            native_box_format=box_format,
        )


def assess_fix(before, after, truth):
    candidates = [
        (track["id"], iou(before["box"], box["box"]), iou(after["box"], box["box"]))
        for track in truth
        if track["class"] == before["class"]
        for box in track["boxes"]
        if box["frame"] == before["frame"]
    ]
    match = max(candidates, key=lambda row: max(row[1:]), default=None)
    if match is None or max(match[1:]) < 0.5:
        return {"outcome": "unmatched"}
    track, old, new = match
    return {
        "truth_id": track,
        "before_iou": old,
        "after_iou": new,
        "outcome": "unchanged" if abs(new - old) < 1e-9 else "improved" if new > old else "worsened",
    }


def recall_by_height(clips, predictions, classes):
    heights = {clip["id"]: clip["height"] for clip in clips}
    actual = _observations({clip["id"]: clip["tracks"] for clip in clips})
    inferred = _observations(predictions)
    hits, totals = Counter(), Counter()
    for label in classes:
        bins = {}
        for frame, track, item in actual[label]:
            height = (item["box"][3] - item["box"][1]) * heights[frame[0]]
            bins[frame, track] = "<40" if height < 40 else "40–<100" if height < 100 else "≥100"
        totals.update(bins.values())
        hits.update(
            bins[frame, track]
            for frame, _, _, track in _match_observations(actual[label], inferred[label])
            if track is not None
        )
    hits["overall"], totals["overall"] = sum(hits.values()), sum(totals.values())
    return {
        name: hits[name] / totals[name] if totals[name] else None for name in ("overall", "<40", "40–<100", "≥100")
    }


def frame_reply(draft, frame, prompt, box_format, complete, *, zoom=False):
    def image(url):
        return {"type": "image_url", "image_url": {"url": url}}

    rows = [item for item in draft.state["observations"].values() if item["frame"] == frame]
    overlay = frame_overlay(draft.frames[frame], rows)
    content = [
        {"type": "text", "text": prompt},
        image("data:image/png;base64," + base64.b64encode(overlay).decode()),
    ]
    responses, views = [], []
    for step in range(3 if zoom else 1):
        response = complete(content)
        responses.append(response)
        choice = response["choices"][0]
        if not zoom or step == 2 or choice["finish_reason"] != "stop":
            break
        try:
            request = decode_json(choice["message"]["content"])
        except ValueError:
            break
        if not isinstance(request, dict) or request.get("op") != "zoom":
            break
        args = {k: v for k, v in request.items() if k != "op"}
        start = monotonic()
        before = len(draft.detections)
        try:
            if args.get("frame") != frame:
                raise InvalidCall("zoom must use the current frame")
            view = draft.call("zoom", args, procedure=True, native_box_format=box_format)
            crop = view.pop("image")
        except InvalidCall as error:
            crop, view = None, {"error": str(error)}
        views.append(
            {"args": args, "result": view, "calls": len(draft.detections) - before, "seconds": monotonic() - start}
        )
        content.append(
            {
                "type": "text",
                "text": f"Zoom request: {json.dumps(args)}. Result (full-frame normalized XYXY): {json.dumps(view)}. "
                + ("Return the final array of edits now." if step == 1 else "Return edits or request one more zoom."),
            }
        )
        if crop:
            content.append(image(f"data:{crop['mimeType']};base64,{crop['data']}"))
    return responses, views


def run(manifest, baseline, output, box_format, budget, replay=None, *, detector=None):
    data = json.loads(manifest.read_text())
    classes, clips = data["classes"], data["clips"]
    comparison = box_format == "gemini"
    model = GEMINI if comparison else TEACHER
    provider = None if comparison else STRICT
    api_key = os.environ["INTEL_OPENROUTER_API_KEY"] if replay is None else None
    check_router_budget([], 1, budget)
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "metadata.json",
        {"model": model, "provider": provider, "training_eligible": False, "zoom": detector is not None},
    )
    annotated = {
        clip["id"]: sorted({box["frame"] for track in clip["tracks"] for box in track["boxes"]}) for clip in clips
    }
    total = sum(map(len, annotated.values()))
    costs, fixes, before, after = [], [], {}, {}
    zoom_by_clip = {}
    counts = Counter()
    field = NATIVE_BOX_FIELDS[box_format]
    order = "[ymin,xmin,ymax,xmax]" if comparison else "[xmin,ymin,xmax,ymax]"
    for clip in clips:
        clip_id = clip["id"]
        before[clip_id] = json.loads((baseline / clip_id / "prediction.json").read_text())["tracks"]
        images = [manifest.parent / frame["file"] for frame in clip["frames"]]
        draft = Draft(images, [frame["time_s"] for frame in clip["frames"]], classes, detector=detector)
        zoom_counts = {"requests": 0, "falcon_calls": 0, "seconds": 0.0}
        zoom_by_clip[clip_id] = zoom_counts
        for track in before[clip_id]:
            for box in track["boxes"]:
                item = draft._new(draft.state, box["frame"], track["class"], box["box"], "accepted", box.get("score"))
                item["track"] = f"falcon:{track['id']}"
        original = deepcopy(draft.state["observations"])
        for frame in annotated[clip_id]:
            rows = [item for item in original.values() if item["frame"] == frame]
            boxes = [{key: item[key] for key in ("id", "class", "box")} for item in rows]
            prompt = (
                "Review only this keyframe. Correct loose boxes and add missed objects of the target classes. "
                "Reject obvious false boxes. Keep correct boxes unchanged. When a box merges two objects, fix it "
                "to one and add the other. Return only a JSON array (or []), with operations of these shapes: "
                f'{{"op":"fix_box","id":"1","{field}":{order}}}, '
                f'{{"op":"add","class":"person","{field}":{order}}}, or {{"op":"reject","id":"1"}}. '
                f"Use integer {order} coordinates on a 0–1000 grid. Use string IDs from the overlay. "
                f"Classes: {json.dumps(classes)}. Draft boxes (normalized XYXY): {json.dumps(boxes)}"
            )
            filename = f"{clip_id}.{frame}.json"
            views = []
            if replay is not None:
                recorded = json.loads((replay / filename).read_text())
                if recorded["prompt"] != prompt:
                    raise ValueError(f"Replay prompt differs for {filename}")
                response = recorded["response"]
                frame_costs = [openrouter_cost(response.get("usage", {}))]
            else:
                if detector is not None:
                    prompt += (
                        " Especially for small or distant objects, instead of edits you may first return just "
                        f'{{"op":"zoom","frame":{frame},"{field}":{order}}} with integer full-frame coordinates. '
                        'Optionally include "prompts":[{"class":"person","text":"person"}] to limit Falcon to '
                        "selected classes; when omitted it searches all classes. The numbered crop shows existing "
                        "and newly added boxes; use their IDs and full-frame coordinates for your final edits. "
                        "You have at most two zoom requests."
                    )
                frame_costs = []

                def complete(content, frame_costs=frame_costs):
                    response = completion(
                        OPENROUTER,
                        api_key,
                        model,
                        content,
                        comparison_only=comparison,
                        provider=provider,
                        max_tokens=4096,
                    )
                    frame_costs.append(openrouter_cost(response.get("usage", {})))
                    check_router_budget(
                        [*costs, sum(frame_costs)] if None not in frame_costs else [None], total, budget
                    )
                    return response

                try:
                    responses, views = frame_reply(
                        draft, frame, prompt, box_format, complete, zoom=detector is not None
                    )
                    response = responses[-1]
                except HTTPError as error:
                    raise RuntimeError(
                        f"Correction endpoint returned HTTP {error.code} on {clip_id}/{frame}"
                    ) from error
            record = {"clip": clip_id, "frame": frame, "prompt": prompt, "response": response}
            if detector is not None:
                record.update(zoom=views, responses=responses)
                zoom_counts["requests"] += len(views)
                zoom_counts["falcon_calls"] += sum(view["calls"] for view in views)
                zoom_counts["seconds"] += sum(view["seconds"] for view in views)
            try:
                choice = response["choices"][0]
                if choice["finish_reason"] != "stop":
                    raise ValueError(f"Unfinished response: {choice['finish_reason']}")
                ops = decode_json(choice["message"]["content"])
                pre_edit = draft.state["observations"]
                apply_ops(draft, frame, ops, box_format)
                counts.update(op["op"] for op in ops)
                for op in ops:
                    if op["op"] == "fix_box":
                        oid = op["id"]
                        fix = assess_fix(pre_edit[oid], draft.state["observations"][oid], clip["tracks"])
                        fixes.append({"clip": clip_id, "frame": frame, "id": oid, **fix})
            except (ValueError, InvalidCall) as error:
                counts["invalid_response"] += 1
                record["error"] = str(error)
            write_json(output / filename, record)
            costs.append(sum(frame_costs))
            print(model, clip_id, frame, dict(counts), round(sum(costs), 5), flush=True)  # noqa: T201
        after[clip_id] = draft._tracks(draft.state)
    metrics = {
        "before": recall_by_height(clips, before, classes),
        "after": recall_by_height(clips, after, classes),
        "cost": sum(costs),
        "counts": counts,
        "fix_outcomes": Counter(fix["outcome"] for fix in fixes),
        "fixes": fixes,
        "zoom_by_clip": zoom_by_clip,
    }
    write_json(output / "predictions.json", after)
    write_json(output / "metrics.json", metrics)


def main():
    parser = argparse.ArgumentParser(description="Compare single-keyframe native corrections of a fixed Falcon draft")
    for name in ("data", "baseline", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--format", choices=("qwen", "gemini"), required=True)
    parser.add_argument("--router-budget", type=float)
    parser.add_argument("--replay", type=Path, help="Score previously saved responses without sending model requests")
    parser.add_argument("--zoom-falcon-url", help="Enable native-resolution Falcon crop calls during correction")
    args = parser.parse_args()
    if args.replay is None and args.router_budget is None:
        parser.error("live runs require --router-budget")
    if args.replay is not None and args.zoom_falcon_url:
        parser.error("--zoom-falcon-url is only supported for live runs")
    detector = (
        falcon_detector(args.zoom_falcon_url, api_key=os.environ["ALIVE_LABELER_FALCON_API_KEY"], max_tokens=128)
        if args.zoom_falcon_url
        else None
    )
    run(args.data, args.baseline, args.output, args.format, args.router_budget, args.replay, detector=detector)


if __name__ == "__main__":
    main()
