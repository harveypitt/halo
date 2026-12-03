import argparse
import base64
import json
import os
import re
from collections import Counter, defaultdict
from functools import cached_property, partial
from html import escape
from math import isfinite
from pathlib import Path

from alive_labeler.budget import openrouter_cost
from alive_labeler.detector_review import MEVA_CLASSES
from alive_labeler.detector_tools import coco_detector
from alive_labeler.metrics import IOU_THRESHOLD, iou, score_events
from alive_labeler.meva import Source, prepare_pilot
from alive_labeler.pilot import OPENROUTER, STRICT, TEACHER, write_json
from alive_labeler.raw_benchmark import tracked
from alive_labeler.raw_qwen import completion
from alive_labeler.taxonomy import ACTIVITIES
from alive_labeler.track_activity import actor_events, area, ask, box_metrics, overview, sheet, track_weights

KINDS = ("keep", "fix_box", "remove")
LOOSE_IOU = 0.75


def load(path):
    return json.loads(path.read_text())


def selected_sources(pool, pilot, hand_labels):
    sources = pool.read_text().split()
    held_out = set(re.findall(r"`(20[0-9.\-]+\.[a-z]+\.G\d+)`", hand_labels.read_text()))
    if len(sources) != 150 or len(set(sources)) != 150 or len(held_out) != 20:
        raise ValueError("Expected the staged 150 unique sources and 20 hand-label holdouts")
    held_out.update(clip["id"] for clip in pilot)
    if set(sources) & held_out:
        raise ValueError("Staged sources overlap holdouts")
    return sources[::15]


class Detector:
    @cached_property
    def predict(self):
        return coco_detector()

    def __call__(self, frames):
        return [
            {**row, "id": f"P{frame}:{index}"}
            for frame, path in enumerate(frames)
            for index, row in enumerate(self.predict(path, frame, MEVA_CLASSES))
        ]


def quantize(box):
    return [round(coord * 1000) for coord in box]


def size_band(box, height):
    size = (box[3] - box[1]) * height
    return "<40" if size < 40 else "40–<100" if size < 100 else "≥100"


def track_targets(clip, tracks):
    cid = clip["id"]
    weights = track_weights({cid: clip["tracks"]}, {cid: tracks})
    truth = {track["id"]: track for track in clip["tracks"]}
    mapping, used = {}, set()
    for ((_, pred), (_, actual)), _ in sorted(weights.items(), key=lambda item: (-item[1], item[0])):
        if pred not in mapping and actual not in used:
            mapping[pred] = actual
            used.add(actual)
    outcomes = {}
    for track in tracks:
        tid = track["id"]
        if tid not in mapping:
            overlaps_annotation = any(
                iou(row["box"], box["box"]) >= 0.10
                for candidate in truth.values()
                if candidate["class"] == track["class"]
                for row in track["boxes"]
                for box in candidate["boxes"]
                if row["frame"] == box["frame"]
            )
            outcomes[tid] = ("unclear" if overlaps_annotation else "verify_empty", None)
            continue
        actual = {row["frame"]: row["box"] for row in truth[mapping[tid]]["boxes"]}
        alternatives = [
            (iou(row["box"], actual[row["frame"]]), row["frame"], actual[row["frame"]])
            for row in track["boxes"]
            if row["frame"] in actual
        ]
        fixes = []
        for overlap, frame, box in alternatives:
            coords = quantize(box)
            if coords[0] >= coords[2] or coords[1] >= coords[3] or not 0 < overlap < LOOSE_IOU:
                continue
            improved = iou(box, [x / 1000 for x in coords])
            if improved > overlap:
                fixes.append((overlap >= IOU_THRESHOLD, overlap, frame, coords))
        if fixes:
            _, _, frame, coords = min(fixes)
            outcomes[tid] = ("fix_box", {"decision": "fix_box", "frame": frame, "box": coords})
        elif all(overlap >= LOOSE_IOU for overlap, _, _ in alternatives):
            outcomes[tid] = ("keep", {"decision": "keep"})
        else:
            outcomes[tid] = ("unclear", None)
    return outcomes, mapping


def activity_targets(events, mapping):
    ids = {actual: pred for pred, actual in mapping.items()}
    targets, dropped = [], 0
    for event in events:
        actors = set(event["actor_track_ids"])
        if not actors or not actors <= ids.keys():
            dropped += 1
            continue
        start = end = None
        for frame in sorted(set(event["evidence_frames"])):
            if end is None or frame != end + 1:
                if start is not None:
                    targets.append(
                        {
                            "type": event["type"],
                            "actor_track_ids": sorted(ids[a] for a in actors),
                            "start": start,
                            "end": end,
                        }
                    )
                start = frame
            end = frame
        if start is not None:
            targets.append(
                {"type": event["type"], "actor_track_ids": sorted(ids[a] for a in actors), "start": start, "end": end}
            )
    return targets, dropped


def apply_targets(tracks, outcomes):
    return [
        {
            **track,
            "boxes": [
                {**row, "box": [x / 1000 for x in target["box"]]}
                if kind == "fix_box" and row["frame"] == target["frame"]
                else row
                for row in track["boxes"]
            ],
        }
        for track in tracks
        for kind, target in [outcomes[track["id"]]]
        if kind != "remove"
    ]


def halo_row(prompt, paths, target):
    content = [{"type": "text", "text": prompt}]
    content.extend(
        {"type": "image", "image": "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode()}
        for path in paths
    )
    return {
        "conversation": json.dumps(
            [{"role": "user", "content": content}, {"role": "assistant", "content": json.dumps(target)}]
        ),
        "tools": "[]",
    }


def balanced(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["band"]][row["clip"]].append(row)

    def interleave(groups):
        return [
            group[index]
            for index in range(max(map(len, groups.values()), default=0))
            for key in sorted(groups)
            if index < len(group := groups[key])
        ]

    return interleave({band: interleave(clips) for band, clips in groups.items()})


def track_inputs(frames, directory, track):
    largest = max(track["boxes"], key=area)
    tid = track["id"]
    paths = (
        overview(frames, largest["frame"], directory / f"{tid}-frame.jpg", largest["box"]),
        sheet(frames, [track], directory / f"{tid}-sheet.jpg"),
    )
    boxes = {row["frame"]: quantize(row["box"]) for row in track["boxes"]}
    prompt = (
        f"Review {tid}, proposed class {track['class']}. Image 1 shows full keyframe {largest['frame']} "
        "with the proposal highlighted. Image 2 shows crops from that track with frame numbers. "
        f"Current full-frame XYXY boxes by keyframe: {json.dumps(boxes)}. "
        'Return JSON only: {"decision":"keep"} if the track and boxes are adequate, '
        '{"decision":"remove"} if no person, vehicle or bike is actually there, or '
        '{"decision":"fix_box","frame":N,"box":[xmin,ymin,xmax,ymax]} to correct one box on a shown frame. '
        "Use integer XYXY coordinates from 0 to 1000 relative to the full frame, not the crop."
    )
    return prompt, paths


def activity_inputs(frames, directory, actors):
    paths = (
        sheet(frames, actors, directory / "actors.jpg"),
        overview(frames, len(frames) // 2, directory / "scene.jpg"),
    )
    prompt = (
        "Label the activities of the displayed tracks. Image 1 shows actor rows and keyframes left to "
        "right, labelled with track ID and frame index. Image 2 provides full-frame scene context. "
        f"Allowed MEVA activity IDs: {', '.join(ACTIVITIES)}. "
        'Return only a JSON list of {"type":"MEVA activity ID","actor_track_ids":["T1"],"start":0,"end":1}. '
        f"Use displayed actor IDs and inclusive keyframe indices 0 through {len(frames) - 1}. "
        "Return [] if none of the listed activities is visible."
    )
    return prompt, paths


def empty_answer(value):
    answer = value.strip().lower()
    if answer not in ("yes", "no"):
        raise ValueError("Expected yes or no")
    return answer == "no"


class Verifier:
    def __init__(self, budget, root):
        self.budget = budget
        self.root = root
        self.spent = 0.0
        self.counts = Counter()
        self.ledger = root / "verification.jsonl"
        self.cached = {}
        if self.ledger.exists():
            for line in self.ledger.read_text().splitlines():
                record = json.loads(line)
                self.cached[record["images"][0]] = record
                self.spent += openrouter_cost(record.get("usage") or {}) or 0
        self.complete = partial(
            completion, OPENROUTER, os.environ["INTEL_OPENROUTER_API_KEY"], TEACHER, provider=STRICT, max_tokens=32
        )

    def send(self, content):
        if self.spent >= self.budget:
            raise RuntimeError("Router verification budget reached")
        response = self.complete(content)
        cost = openrouter_cost(response.get("usage") or {})
        if cost is None or not isfinite(cost) or cost < 0:
            raise RuntimeError("OpenRouter did not report a valid verification cost")
        self.spent += cost
        return response

    def __call__(self, path):
        prompt = (
            "Is there any person, vehicle (including a parked car), or bike in any crop in this sheet? "
            "Look at every crop. If you are unsure, answer yes. Answer only yes or no."
        )
        key = str(path.relative_to(self.root))
        record = self.cached.get(key)
        if record is None:
            record = ask(self.send, prompt, (path,), empty_answer, self.root)
            with self.ledger.open("a") as out:
                out.write(json.dumps(record) + "\n")
            self.cached[key] = record
        kind = "empty" if record.get("answer") is True else "visible" if record.get("answer") is False else "unclear"
        self.counts[kind] += 1
        return kind == "empty"


def collect(clip, frames, raw, directory):
    directory.mkdir(parents=True, exist_ok=True)
    tracks = [{**track, "id": f"T{index}"} for index, track in enumerate(tracked(raw, len(frames)), start=1)]
    outcomes, mapping = track_targets(clip, tracks)
    candidates = [
        {
            "clip": clip["id"],
            "track": track,
            "band": size_band(
                [x / 1000 for x in target["box"]] if kind == "fix_box" else max(track["boxes"], key=area)["box"],
                clip["height"],
            ),
        }
        for track in tracks
        for kind, target in [outcomes[track["id"]]]
    ]
    activities, dropped = activity_targets(clip["events"], mapping)
    return {
        "clip": clip,
        "frames": frames,
        "directory": directory,
        "raw": raw,
        "tracks": tracks,
        "candidates": candidates,
        "outcomes": outcomes,
        "mapping": mapping,
        "activities": activities,
        "dropped_activities": dropped,
    }


def verify_candidate(row, context, verify):
    track = row["track"]
    directory = context["directory"]
    path = sheet(context["frames"], [track], directory / f"{track['id']}-verify.jpg")
    result = ("remove", {"decision": "remove"}) if verify(path) else ("unclear", None)
    context["outcomes"][track["id"]] = result
    return result[0] == "remove"


def training_rows(contexts, verify, limit):
    candidates = defaultdict(list)
    rows = []
    for cid, context in contexts.items():
        events = context["activities"]
        if events or not context["clip"]["events"]:
            actors = [track for track in context["tracks"] if track["id"] in context["mapping"]]
            prompt, paths = activity_inputs(context["frames"], context["directory"], actors)
            rows.append({"clip": cid, "kind": "activity", "prompt": prompt, "paths": paths, "target": events})
        for row in context["candidates"]:
            kind, _ = context["outcomes"][row["track"]["id"]]
            candidates[kind].append(row)
    remaining = limit - len(rows)
    maximum = (remaining + len(KINDS) - 1) // len(KINDS)
    pending = iter(balanced(candidates["verify_empty"]))
    while len(candidates["remove"]) < maximum:
        row = next(pending, None)
        if row is None:
            break
        if verify_candidate(row, contexts[row["clip"]], verify):
            candidates["remove"].append(row)
    groups = {kind: iter(balanced(candidates[kind])) for kind in KINDS}
    while remaining > 0:
        picked = [row for kind in KINDS if (row := next(groups[kind], None)) is not None]
        if not picked:
            break
        for row in picked[:remaining]:
            cid, track = row["clip"], row["track"]
            context = contexts[cid]
            kind, target = context["outcomes"][track["id"]]
            prompt, paths = track_inputs(context["frames"], context["directory"], track)
            rows.append(
                {"clip": cid, "kind": kind, "band": row["band"], "prompt": prompt, "paths": paths, "target": target}
            )
        remaining -= len(picked)
    return rows


def oracle(contexts, verify):
    clips = [context["clip"] for context in contexts.values()]
    raw = {cid: context["raw"] for cid, context in contexts.items()}
    inputs, predictions, activities, actors = {}, {}, {}, {}
    for cid, context in contexts.items():
        for row in context["candidates"]:
            if context["outcomes"][row["track"]["id"]][0] == "verify_empty":
                verify_candidate(row, context, verify)
        inputs[cid] = context["tracks"]
        predictions[cid] = apply_targets(inputs[cid], context["outcomes"])
        activities[cid] = [
            {**event, "evidence_frames": list(range(event["start"], event["end"] + 1))}
            for event in context["activities"]
        ]
        actors[cid] = [track for track in predictions[cid] if track["id"] in context["mapping"]]

    truth = {clip["id"]: clip["events"] for clip in clips}
    weights = track_weights({clip["id"]: clip["tracks"] for clip in clips}, actors)
    return {
        "plain_0.01": box_metrics(clips, raw),
        "plain_0.25": box_metrics(
            clips, {cid: [track for track in rows if track["boxes"][0]["score"] >= 0.25] for cid, rows in raw.items()}
        ),
        "tracked_0.01": box_metrics(clips, inputs),
        "oracle": box_metrics(clips, predictions),
        "activity": score_events(truth, activities),
        "exact_actors": actor_events(truth, activities, weights),
    }


def counts(contexts):
    return {
        "track_candidates": dict(
            Counter(kind for context in contexts.values() for kind, _ in context["outcomes"].values())
        ),
        "activities_dropped": sum(context["dropped_activities"] for context in contexts.values()),
        "activities_annotated": sum(len(context["clip"]["events"]) for context in contexts.values()),
    }


def gallery(root, rows):
    examples = []
    for kind in (*KINDS, "activity"):
        examples.extend([index for index, row in enumerate(rows) if row["kind"] == kind][:5])
    chosen = set(examples)
    examples.extend([index for index in range(len(rows)) if index not in chosen][: max(0, 20 - len(examples))])
    sections = []
    for index in examples:
        row = rows[index]
        pictures = "".join(
            f'<a href="{escape(str(path.relative_to(root)))}"><img src="{escape(str(path.relative_to(root)))}" '
            f'alt="Input image {index}"></a>'
            for index, path in enumerate(row["paths"], start=1)
        )
        target = escape(json.dumps(row["target"], indent=2))
        heading = " · ".join(part for part in (row["clip"], row["kind"], row.get("band")) if part)
        sections.append(f"<section><h2>{escape(heading)}</h2>{pictures}<pre>{target}</pre></section>")
    (root / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>MEVA SFT trial</title>'
        "<style>body{font:16px system-ui;margin:2rem;background:#eee}section{background:white;padding:1.5rem;"
        "margin:1rem 0}img{max-width:min(100%,900px);max-height:540px;display:block;margin:.5rem 0}"
        "pre{white-space:pre-wrap;background:#eee;padding:1rem}</style><h1>MEVA SFT trial</h1>" + "".join(sections)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--hand-label-set", type=Path, default=Path(__file__).parent / "docs/hand-label-set.md")
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--pilot-detector-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=float, default=1.90)
    args = parser.parse_args()
    if not 0 < args.budget <= 1.90:
        parser.error("budget must be positive and at most $1.90")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    pilot = load(args.pilot)["clips"]
    ids = selected_sources(args.sources, pilot, args.hand_label_set)
    detector = Detector()
    train = {}
    for cid in ids:
        folder = root / "source" / cid
        manifest = folder / "clips.json"
        if not manifest.exists():
            prepare_pilot(folder, sources=[Source(cid)])
        clip = load(manifest)["clips"][0]
        frames = [folder / row["file"] for row in clip["frames"]]
        cached = folder / "proposals.json"
        if not cached.exists():
            write_json(cached, detector(frames))
        train[cid] = collect(clip, frames, load(cached), root / "train" / cid)
    verify = Verifier(args.budget, root)
    rows = training_rows(train, verify, 50)
    with (root / "train.jsonl").open("w") as out:
        for row in rows:
            out.write(json.dumps(halo_row(row["prompt"], row["paths"], row["target"])) + "\n")
    gallery(root, rows)
    report = {
        "sources": ids,
        "training": counts(train),
        "training_verification": dict(verify.counts),
        "rows": dict(Counter(row["kind"] for row in rows)),
        "row_size_bands": {kind: dict(Counter(row["band"] for row in rows if row["kind"] == kind)) for kind in KINDS},
    }
    write_json(root / "metrics.json", report)
    test = {}
    for clip in pilot:
        cid = clip["id"]
        raw = load(args.pilot_detector_results / cid / "detector-review.json")["plain_0.01"]
        frames = [args.pilot.parent / row["file"] for row in clip["frames"]]
        test[cid] = collect(clip, frames, raw, root / "oracle" / cid)
    report["pilot"] = oracle(test, verify)
    report["pilot_candidates"] = counts(test)
    report.update(verification=dict(verify.counts), router_usd=verify.spent)
    write_json(root / "metrics.json", report)


if __name__ == "__main__":
    main()
