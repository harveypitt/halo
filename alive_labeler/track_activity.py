import argparse
import base64
import json
import os
from collections import Counter
from copy import deepcopy
from functools import partial
from html import escape
from pathlib import Path
from urllib.error import HTTPError, URLError

from PIL import Image, ImageDraw, ImageOps

from alive_labeler.budget import openrouter_cost
from alive_labeler.correction import assess_fix
from alive_labeler.metrics import _match_observations, _observations, score_events
from alive_labeler.pilot import GEMINI, OPENROUTER, QWEN, STRICT, TEACHER, write_json
from alive_labeler.raw_benchmark import tracked
from alive_labeler.raw_qwen import completion, decode_json
from alive_labeler.taxonomy import ACTIVITIES

ARMS = {"qwen": QWEN, "teacher": TEACHER, "gemini": GEMINI}


def pixels(box, image):
    return tuple(round(x * scale) for x, scale in zip(box, (*image.size, *image.size), strict=True))


def area(row):
    x, y, r, b = row["box"]
    return (r - x) * (b - y)


def overview(frames, frame, path, box=None):
    with Image.open(frames[frame]) as source:
        image = source.convert("RGB")
    image.thumbnail((1280, 1280))
    draw = ImageDraw.Draw(image)
    if box:
        draw.rectangle(pixels(box, image), outline="lime", width=3)
    draw.text((7, 7), f"Frame {frame}", fill="white", stroke_width=2, stroke_fill="black")
    image.save(path, quality=91)
    return path


def sheet(frames, tracks, path):
    cell, header = 144, 20
    canvas = Image.new("RGB", (cell * len(frames), (cell + header) * max(1, len(tracks))), "#181818")
    draw = ImageDraw.Draw(canvas)
    if not tracks:
        draw.text((8, 8), "No kept tracks", fill="white")
    for index, track in enumerate(tracks):
        y = index * (cell + header)
        for row in track["boxes"]:
            frame = row["frame"]
            x = frame * cell
            with Image.open(frames[frame]) as source:
                box = pixels(row["box"], source)
                left, top, right, bottom = box
                dx, dy = max(3, (right - left) // 5), max(3, (bottom - top) // 5)
                bounds = (
                    max(0, left - dx),
                    max(0, top - dy),
                    min(source.width, right + dx),
                    min(source.height, bottom + dy),
                )
                crop = source.crop(bounds).convert("RGB")
            draw_box = (left - bounds[0], top - bounds[1], right - bounds[0], bottom - bounds[1])
            ImageDraw.Draw(crop).rectangle(draw_box, outline="lime", width=1)
            tile = ImageOps.contain(crop, (cell, cell))
            canvas.paste(tile, (x + (cell - tile.width) // 2, y + header))
            draw.text((x + 4, y + 3), f"{track['id']} | Frame {frame}", fill="white")
    canvas.save(path, quality=91)
    return path


def review_answer(content, track):
    value = decode_json(content)
    if value in ({"decision": "keep"}, {"decision": "reject"}):
        return value
    if (
        not isinstance(value, dict)
        or value.keys() != {"decision", "frame", "box"}
        or value["decision"] != "fix_box"
        or type(value["frame"]) is not int
        or value["frame"] not in {row["frame"] for row in track["boxes"]}
        or not isinstance(value["box"], list)
        or len(value["box"]) != 4
        or any(type(x) is not int or not 0 <= x <= 1000 for x in value["box"])
        or not (value["box"][0] < value["box"][2] and value["box"][1] < value["box"][3])
    ):
        raise ValueError("Invalid track decision")
    return value


def activity_answer(content, tracks, frame_count):
    value = decode_json(content)
    if not isinstance(value, list):
        raise ValueError("Expected a list of events")
    allowed = {track["id"] for track in tracks}
    for event in value:
        if (
            not isinstance(event, dict)
            or event.keys() != {"type", "actor_track_ids", "start", "end"}
            or event["type"] not in ACTIVITIES
            or type(event["start"]) is not int
            or type(event["end"]) is not int
            or not 0 <= event["start"] <= event["end"] < frame_count
            or not isinstance(event["actor_track_ids"], list)
            or not event["actor_track_ids"]
            or any(not isinstance(actor, str) or actor not in allowed for actor in event["actor_track_ids"])
            or len(set(event["actor_track_ids"])) != len(event["actor_track_ids"])
        ):
            raise ValueError("Invalid activity or actor ID")
        event["evidence_frames"] = list(range(event["start"], event["end"] + 1))
    return value


def ask(send, prompt, paths, parse, root):
    content = [{"type": "text", "text": prompt}]
    content.extend(
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()},
        }
        for path in paths
    )
    record = {"images": [str(path.relative_to(root)) for path in paths], "prompt": prompt}
    try:
        result = send(content)
    except (HTTPError, URLError, TimeoutError, ValueError) as exc:
        record["error"] = str(exc)
        return record
    choice = result["choices"][0]
    record.update(text=choice["message"]["content"], usage=result.get("usage"), finish=choice["finish_reason"])
    try:
        if record["finish"] != "stop":
            raise ValueError(f"Finish reason: {record['finish']}")
        record["answer"] = parse(record["text"])
    except ValueError as exc:
        record["invalid"] = str(exc)
    return record


def track_weights(truth, predictions):
    actual, inferred = _observations(truth), _observations(predictions)
    return Counter(
        (pred, match)
        for label, rows in inferred.items()
        for _, pred, _, match in _match_observations(actual[label], rows)
        if match is not None
    )


def box_metrics(clips, predictions):
    height = {clip["id"]: clip["height"] for clip in clips}
    actual = _observations({clip["id"]: clip["tracks"] for clip in clips})
    inferred = _observations(predictions)

    def band(frame, box):
        size = (box[3] - box[1]) * height[frame[0]]
        return "<40" if size < 40 else "40–<100" if size < 100 else "≥100"

    counts = {name: Counter() for name in ("overall", "<40", "40–<100", "≥100")}
    for label in actual.keys() | inferred.keys():
        truth = {(frame, identity): band(frame, row["box"]) for frame, identity, row in actual[label]}
        counts["overall"]["truth"] += len(truth)
        for name in truth.values():
            counts[name]["truth"] += 1
        for frame, _, row, matched in _match_observations(actual[label], inferred[label]):
            predicted = counts[band(frame, row["box"])]
            for bucket in (counts["overall"], predicted):
                bucket["predicted"] += 1
                bucket["precision_hits"] += int(matched is not None)
            if matched is not None:
                counts["overall"]["recall_hits"] += 1
                counts[truth[frame, matched]]["recall_hits"] += 1
    return {
        name: {
            **counter,
            "recall": counter["recall_hits"] / counter["truth"] if counter["truth"] else None,
            "precision": counter["precision_hits"] / counter["predicted"] if counter["predicted"] else None,
        }
        for name, counter in counts.items()
    }


def actor_events(truth, predictions, weights):
    mapping = {}
    for pair, _ in weights.most_common():
        pred, actual = pair
        if pred not in mapping and actual not in mapping.values():
            mapping[pred] = actual

    def encode(clip, events, *, predicted):
        return [
            {
                **event,
                "type": (
                    event["type"],
                    tuple(
                        sorted(
                            mapping.get((clip, actor), ("", actor)) if predicted else (clip, actor)
                            for actor in event["actor_track_ids"]
                        )
                    ),
                ),
            }
            for event in events
        ]

    return score_events(
        {clip: encode(clip, events, predicted=False) for clip, events in truth.items()},
        {clip: encode(clip, events, predicted=True) for clip, events in predictions.items()},
    )


def run_clip(send, root, directory, frames, clip, tracks, inputs):
    directory.mkdir()
    matches = track_weights({clip["id"]: clip["tracks"]}, {clip["id"]: tracks})
    kept, records, fixes = [], [], []
    rejects = Counter()
    for track in tracks:
        image_frame = max(track["boxes"], key=area)["frame"]
        prompt = (
            f"Review track {track['id']} (proposed class: {track['class']}). The first image is full frame "
            f"{image_frame}; its green box is the proposal. The second image shows crops over time with frame labels. "
            'Return only JSON: {"decision":"keep"} if this is the stated object, {"decision":"reject"} if false, '
            'or {"decision":"fix_box","frame":N,"box":[xmin,ymin,xmax,ymax]} for one clearly wrong box on '
            "a shown frame of a real track. Box coordinates are integer 0–1000 relative to that entire original "
            "frame, not the crop. Only fix if you can ground the replacement; otherwise keep."
        )
        record = ask(send, prompt, inputs[track["id"]], partial(review_answer, track=track), root)
        records.append({"track": track["id"], **record})
        answer = record.get("answer", {})
        decision = answer.get("decision")
        if decision == "reject":
            is_matched = any(pred == (clip["id"], track["id"]) for pred, _ in matches)
            rejects["matched" if is_matched else "unmatched"] += 1
            continue
        if decision == "fix_box":
            track = deepcopy(track)
            row = next(row for row in track["boxes"] if row["frame"] == answer["frame"])
            before = {**row, "class": track["class"]}
            row["box"] = [x / 1000 for x in answer["box"]]
            fixes.append(
                {"track": track["id"], **assess_fix(before, {**row, "class": track["class"]}, clip["tracks"])}
            )
        kept.append(track)
    # Retain an uncertain track in the detection score, but only verified tracks enter activity review.
    verified = {
        record["track"] for record in records if record.get("answer", {}).get("decision") in ("keep", "fix_box")
    }
    actors = [track for track in kept if track["id"] in verified]
    prompt = (
        "Label only activities you can see. Image 1 shows one verified actor track per row and keyframes "
        "left to right; tiles show the track ID and frame index. Image 2 is a full frame for scene context. "
        f"Allowed MEVA activity IDs: {', '.join(ACTIVITIES)}. "
        'Return only a JSON list of {"type":"MEVA activity ID","actor_track_ids":["T1"],"start":0,"end":1}. '
        "Use only displayed actor IDs and inclusive keyframe indices. Return [] if no listed activity is visible."
    )
    paths = (
        sheet(frames, actors, directory / "actors.jpg"),
        overview(frames, len(frames) // 2, directory / "scene.jpg"),
    )
    activities = ask(send, prompt, paths, partial(activity_answer, tracks=actors, frame_count=len(frames)), root)
    return {
        "reviews": records,
        "activity": activities,
        "kept": kept,
        "actors": actors,
        "rejects": dict(rejects),
        "fixes": fixes,
    }


def gallery(root, clips, results):
    def render(record, *, images=True):
        pictures = (
            "".join(f'<img src="{escape(path)}" alt="{escape(path)}">' for path in record["images"]) if images else ""
        )
        return pictures + "<pre>" + escape(record.get("text", record.get("error", ""))) + "</pre>"

    sections = []
    for clip in clips:
        cid = clip["id"]
        examples = [(arm, rows[cid]["reviews"][0]) for arm, rows in results.items() if rows[cid]["reviews"]]
        if examples:
            pictures = "".join(f'<img src="{escape(path)}" alt="{escape(path)}">' for path in examples[0][1]["images"])
            sections.append(
                f"<section><h2>{escape(cid.split('.')[-1])} · track {examples[0][1]['track']}</h2>{pictures}"
            )
            sections.extend(f"<h3>{arm}</h3>{render(record, images=False)}" for arm, record in examples)
            sections.append("</section>")
    sections.append("<section><h2>G336 · activity inputs (vary by reviewer)</h2>")
    sections.extend(f"<h3>{arm}</h3>{render(rows[clips[0]['id']]['activity'])}" for arm, rows in results.items())
    sections.append("</section>")
    (root / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>MEVA frame + contact sheet</title>'
        "<style>body{font:16px system-ui;margin:2rem;background:#eee}section{background:white;padding:1.5rem;"
        "margin:1rem 0}img{max-width:min(100%,900px);max-height:550px;display:block;margin:.5rem 0}"
        "pre{white-space:pre-wrap;background:#eee;padding:1rem}</style><h1>MEVA frame + contact sheet</h1>"
        + "".join(sections)
    )


def summarize(clips, rows):
    predictions = {cid: row["activity"].get("answer", []) for cid, row in rows.items()}
    truth = {clip["id"]: clip["events"] for clip in clips}
    weights = track_weights(
        {clip["id"]: clip["tracks"] for clip in clips}, {cid: row["actors"] for cid, row in rows.items()}
    )
    records = [record for row in rows.values() for record in [*row["reviews"], row["activity"]]]
    usage = [record["usage"] for record in records if record.get("usage")]
    fixes = [fix for row in rows.values() for fix in row["fixes"]]
    matched = [fix for fix in fixes if "before_iou" in fix]
    return {
        "after": box_metrics(clips, {cid: row["kept"] for cid, row in rows.items()}),
        "rejects": dict(sum((Counter(row["rejects"]) for row in rows.values()), Counter())),
        "fixes": {
            "outcomes": dict(Counter(fix["outcome"] for fix in fixes)),
            **{
                key: sum(row[key] for row in matched) / len(matched) if matched else None
                for key in ("before_iou", "after_iou")
            },
        },
        "events": score_events(truth, predictions),
        "events_exact_actors": actor_events(truth, predictions, weights),
        "calls": len(records),
        "invalid": sum("invalid" in record for record in records),
        "invalid_json": sum("invalid" in record and not valid_json(record["text"]) for record in records),
        "errors": sum("error" in record for record in records),
        "usage_records": len(usage),
        "prompt_tokens": sum(u["prompt_tokens"] for u in usage),
        "completion_tokens": sum(u["completion_tokens"] for u in usage),
        "router_usd": sum(cost for u in usage if (cost := openrouter_cost(u)) is not None),
        "priced_records": sum(openrouter_cost(u) is not None for u in usage),
    }


def valid_json(text):
    try:
        decode_json(text)
    except ValueError:
        return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--detector-results", type=Path, required=True, help="Arm directory from detector_review")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qwen-url", required=True)
    parser.add_argument("--track-cap", type=int, default=8)
    parser.add_argument("--router-budget", type=float, default=5.0)
    args = parser.parse_args()
    if args.track_cap < 1 or args.router_budget <= 0:
        parser.error("track cap and router budget must be positive")
    root = args.output
    root.mkdir()
    clips = json.loads(args.data.read_text())["clips"]
    selected, uncapped, frames_by_clip, images = {}, {}, {}, {}
    for clip in clips:
        cid = clip["id"]
        frames = [args.data.parent / row["file"] for row in clip["frames"]]
        frames_by_clip[cid] = frames
        raw = json.loads((args.detector_results / cid / "detector-review.json").read_text())["plain_0.01"]
        tracks = tracked(raw, len(frames))
        uncapped[cid] = tracks
        ranked = sorted(
            tracks,
            key=lambda track: (len(track["boxes"]), sum(row["score"] for row in track["boxes"]) / len(track["boxes"])),
            reverse=True,
        )
        selected[cid] = [{**track, "id": f"T{index}"} for index, track in enumerate(ranked[: args.track_cap], start=1)]
        directory = root / cid
        directory.mkdir()
        images[cid] = {
            track["id"]: (
                overview(frames, largest["frame"], directory / f"{track['id']}-frame.jpg", largest["box"]),
                sheet(frames, [track], directory / f"{track['id']}-sheet.jpg"),
            )
            for track in selected[cid]
            for largest in [max(track["boxes"], key=area)]
        }
    report = {
        "uncapped": box_metrics(clips, uncapped),
        "before": box_metrics(clips, selected),
        "reviewed_tracks": {cid: len(tracks) for cid, tracks in selected.items()},
        "uncapped_tracks": {cid: len(tracks) for cid, tracks in uncapped.items()},
    }
    write_json(root / "metrics.json", report)
    results, spent = {}, 0.0
    for arm, model in ARMS.items():
        router = arm != "qwen"
        key = os.environ["INTEL_OPENROUTER_API_KEY" if router else "HF_TOKEN_HALO"]
        url = OPENROUTER if router else args.qwen_url
        complete = partial(
            completion,
            url,
            key,
            model,
            comparison_only=arm == "gemini",
            provider=STRICT if arm == "teacher" else None,
            repetition_penalty=1.16 if not router else None,
            max_tokens=1536,
        )

        def send(content, *, complete=complete, router=router):
            nonlocal spent
            if router and spent >= args.router_budget:
                raise RuntimeError("Router budget reached")
            response = complete(content)
            if router:
                cost = openrouter_cost(response.get("usage") or {})
                if cost is None:
                    raise RuntimeError("Router did not return price; stopping")
                spent += cost
            return response

        results[arm] = rows = {}
        for clip in clips:
            cid = clip["id"]
            rows[cid] = run_clip(send, root, root / cid / arm, frames_by_clip[cid], clip, selected[cid], images[cid])
            write_json(root / cid / arm / "answers.json", rows[cid])
        report[arm] = summarize(clips, rows)
        write_json(root / "metrics.json", report)
    gallery(root, clips, results)


if __name__ == "__main__":
    main()
