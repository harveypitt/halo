import argparse
import base64
import json
import os
from collections import Counter
from copy import deepcopy
from pathlib import Path
from urllib.error import HTTPError

from alive_labeler.budget import check_router_budget, openrouter_cost
from alive_labeler.draft import NATIVE_BOX_FIELDS, Draft, InvalidCall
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


def run(manifest, baseline, output, box_format, budget, replay=None):
    data = json.loads(manifest.read_text())
    classes, clips = data["classes"], data["clips"]
    comparison = box_format == "gemini"
    model = GEMINI if comparison else TEACHER
    provider = None if comparison else STRICT
    key = os.environ["INTEL_OPENROUTER_API_KEY"] if replay is None else None
    check_router_budget([], 1, budget)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "metadata.json", {"model": model, "provider": provider, "training_eligible": False})
    annotated = {
        clip["id"]: sorted({box["frame"] for track in clip["tracks"] for box in track["boxes"]}) for clip in clips
    }
    total = sum(map(len, annotated.values()))
    costs, fixes, before, after = [], [], {}, {}
    counts = Counter()
    field = NATIVE_BOX_FIELDS[box_format]
    order = "[ymin,xmin,ymax,xmax]" if comparison else "[xmin,ymin,xmax,ymax]"
    for clip in clips:
        clip_id = clip["id"]
        before[clip_id] = json.loads((baseline / clip_id / "prediction.json").read_text())["tracks"]
        images = [manifest.parent / frame["file"] for frame in clip["frames"]]
        draft = Draft(images, [frame["time_s"] for frame in clip["frames"]], classes, detector=None)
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
            if replay is not None:
                recorded = json.loads((replay / filename).read_text())
                if recorded["prompt"] != prompt:
                    raise ValueError(f"Replay prompt differs for {filename}")
                response = recorded["response"]
            else:
                overlay = frame_overlay(images[frame], rows)
                content = [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + base64.b64encode(overlay).decode()},
                    },
                ]
                try:
                    response = completion(
                        OPENROUTER, key, model, content, comparison_only=comparison, provider=provider, max_tokens=4096
                    )
                except HTTPError as error:
                    raise RuntimeError(
                        f"Correction endpoint returned HTTP {error.code} on {clip_id}/{frame}"
                    ) from error
            record = {"clip": clip_id, "frame": frame, "prompt": prompt, "response": response}
            try:
                choice = response["choices"][0]
                if choice["finish_reason"] != "stop":
                    raise ValueError(f"Unfinished response: {choice['finish_reason']}")
                ops = decode_json(choice["message"]["content"])
                apply_ops(draft, frame, ops, box_format)
                counts.update(op["op"] for op in ops)
                for op in ops:
                    if op["op"] == "fix_box":
                        oid = op["id"]
                        fix = assess_fix(original[oid], draft.state["observations"][oid], clip["tracks"])
                        fixes.append({"clip": clip_id, "frame": frame, "id": oid, **fix})
            except (ValueError, InvalidCall) as error:
                counts["invalid_response"] += 1
                record["error"] = str(error)
            write_json(output / filename, record)
            costs.append(openrouter_cost(response.get("usage", {})))
            if replay is None:
                check_router_budget(costs, total, budget)
            print(model, clip_id, frame, dict(counts), round(sum(costs), 5), flush=True)  # noqa: T201
        after[clip_id] = draft._tracks(draft.state)
    metrics = {
        "before": recall_by_height(clips, before, classes),
        "after": recall_by_height(clips, after, classes),
        "cost": sum(costs),
        "counts": counts,
        "fix_outcomes": Counter(fix["outcome"] for fix in fixes),
        "fixes": fixes,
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
    args = parser.parse_args()
    if args.replay is None and args.router_budget is None:
        parser.error("live runs require --router-budget")
    run(args.data, args.baseline, args.output, args.format, args.router_budget, args.replay)


if __name__ == "__main__":
    main()
