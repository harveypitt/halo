import argparse
import base64
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, partial
from html import escape
from itertools import batched
from math import isfinite
from pathlib import Path
from threading import Lock

from PIL import Image, ImageDraw, ImageOps

from alive_labeler.budget import openrouter_cost
from alive_labeler.detector_review import MEVA_CLASSES
from alive_labeler.detector_tools import coco_detector
from alive_labeler.metrics import IOU_THRESHOLD, iou, score_events
from alive_labeler.meva import Source, extract_keyframes, load_tracks, prepare_pilot
from alive_labeler.pilot import OPENROUTER, STRICT, TEACHER, write_json
from alive_labeler.raw_benchmark import tracked
from alive_labeler.raw_qwen import completion, decode_json
from alive_labeler.taxonomy import ACTIVITIES
from alive_labeler.tile_sweep import regions
from alive_labeler.track_activity import actor_events, area, ask, box_metrics, overview, pixels, sheet, track_weights

KINDS = ("keep", "fix_box", "remove")
ADD_KINDS = ("add", "empty_add")
BATCH_SIZE = 64
THRESHOLDS = (0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.25)
REVIEW_THRESHOLD = 0.10
GEMINI_NEON = "google/gemini-4-neon"
FIX_IOU = 0.30
EMPTY_GUARD_IOU = 0.10
PROPOSED_HOLDOUT_CAMERAS = frozenset({"G299", "G419", "G474", "G475", "G476"})


def load(path):
    return json.loads(path.read_text())


def held_out_cameras(pilot):
    return PROPOSED_HOLDOUT_CAMERAS | {clip["id"].rsplit(".", 1)[1] for clip in pilot}


def selected_sources(pool, pilot, hand_labels):
    sources = pool.read_text().split()
    held_out = set(re.findall(r"`(20[0-9.\-]+\.[a-z]+\.G\d+)`", hand_labels.read_text()))
    if len(sources) != 150 or len(set(sources)) != 150 or len(held_out) != 20:
        raise ValueError("Expected the staged 150 unique sources and 20 hand-label holdouts")
    held_out.update(clip["id"] for clip in pilot)
    if set(sources) & held_out:
        raise ValueError("Staged sources overlap holdouts")
    held_out_views = held_out_cameras(pilot)
    return [cid for cid in sources[::15] if cid.rsplit(".", 1)[1] not in held_out_views]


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
    mapping, box_mapping, used = {}, {}, set()
    for ((_, pred), (_, actual)), _ in sorted(weights.items(), key=lambda item: (-item[1], item[0])):
        box_mapping.setdefault(pred, actual)
        if pred not in mapping and actual not in used:
            mapping[pred] = actual
            used.add(actual)
    by_frame = defaultdict(list)
    for candidate in truth.values():
        for row in candidate["boxes"]:
            by_frame[candidate["class"], row["frame"]].append(row["box"])
    outcomes = {}
    for track in tracks:
        tid = track["id"]
        if tid not in box_mapping:
            overlaps_annotation = any(
                iou(row["box"], box) >= 0.10
                for row in track["boxes"]
                for box in by_frame[track["class"], row["frame"]]
            )
            outcomes[tid] = ("unclear" if overlaps_annotation else "verify_empty", None)
            continue
        actual = {row["frame"]: row["box"] for row in truth[box_mapping[tid]]["boxes"]}
        alternatives = [
            (iou(row["box"], actual[row["frame"]]), row["frame"], actual[row["frame"]])
            for row in track["boxes"]
            if row["frame"] in actual
        ]
        enough_frames = 4 * sum(overlap >= IOU_THRESHOLD for overlap, _, _ in alternatives) >= 3 * len(track["boxes"])
        if enough_frames and all(overlap >= IOU_THRESHOLD for overlap, _, _ in alternatives):
            outcomes[tid] = ("keep", {"decision": "keep"})
            continue
        fixes = []
        for overlap, frame, box in alternatives:
            coords = quantize(box)
            if coords[0] >= coords[2] or coords[1] >= coords[3]:
                continue
            improved = iou(box, [x / 1000 for x in coords])
            if improved > overlap:
                fixes.append((overlap, frame, coords))
        if fixes:
            _, frame, coords = min(fixes)
            outcomes[tid] = ("fix_box", {"decision": "fix_box", "frame": frame, "box": coords})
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


def apply_targets(tracks, outcomes, fixes=None):
    if fixes is None:
        fixes = {tid: {target["frame"]: target} for tid, (kind, target) in outcomes.items() if kind == "fix_box"}
    return [
        {
            **track,
            "boxes": [
                {**row, "box": [x / 1000 for x in target["box"]]}
                if (target := fixes.get(track["id"], {}).get(row["frame"])) is not None
                else row
                for row in track["boxes"]
            ],
        }
        for track in tracks
        if outcomes[track["id"]][0] != "remove"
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


def track_inputs(frames, directory, track, *, fix_frame=None):
    focus = (
        max(track["boxes"], key=area)
        if fix_frame is None
        else next(row for row in track["boxes"] if row["frame"] == fix_frame)
    )
    tid = track["id"]
    name = tid if fix_frame is None else f"{tid}-fix-{fix_frame}"
    paths = (
        overview(frames, focus["frame"], directory / f"{name}-frame.jpg", focus["box"]),
        sheet(frames, [track], directory / f"{tid}-sheet.jpg"),
    )
    boxes = {row["frame"]: quantize(row["box"]) for row in track["boxes"]}
    scope = f"Review the proposal for keyframe {focus['frame']}. " if fix_frame is not None else ""
    prompt = (
        f"Review {tid}, proposed class {track['class']}. Image 1 shows full keyframe {focus['frame']} "
        "with the proposal highlighted. Image 2 shows crops from that track with frame numbers. "
        f"Current full-frame XYXY boxes by keyframe: {json.dumps(boxes)}. "
        f"{scope}"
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


def empty_indices(value, count):
    answer = decode_json(value)
    if (
        not isinstance(answer, list)
        or any(type(index) is not int or not 1 <= index <= count for index in answer)
        or len(set(answer)) != len(answer)
    ):
        raise ValueError("Expected distinct crop numbers from the sheet")
    return answer


def singleton_sheet(image, tracks, path):
    cell, columns, header = 112, 8, 20
    canvas = Image.new("RGB", (cell * columns, (cell + header) * ((len(tracks) + columns - 1) // columns)), "#181818")
    draw = ImageDraw.Draw(canvas)
    for index, track in enumerate(tracks):
        x, y = (index % columns) * cell, (index // columns) * (cell + header)
        left, top, right, bottom = pixels(track["boxes"][0]["box"], image)
        dx, dy = max(3, (right - left) // 5), max(3, (bottom - top) // 5)
        crop = image.crop(
            (max(0, left - dx), max(0, top - dy), min(image.width, right + dx), min(image.height, bottom + dy))
        )
        tile = ImageOps.contain(crop, (cell, cell))
        canvas.paste(tile, (x + (cell - tile.width) // 2, y + header))
        draw.text((x + 4, y + 3), str(index + 1), fill="white")
    canvas.save(path, quality=91)
    return path


class Verifier:
    def __init__(self, budget, root, *, model=TEACHER):
        self.budget = budget
        self.root = root
        self.model = model
        self.spent = 0.0
        self.counts = Counter()
        self.lock = Lock()
        self.ledger = root / "verification.jsonl"
        self.cached = {}
        if self.ledger.exists():
            for line in self.ledger.read_text().splitlines():
                record = json.loads(line)
                if record.get("verifier_model", TEACHER) == model:
                    self.cached[record["images"][0]] = record
                self.spent += openrouter_cost(record.get("usage") or {}) or 0
        provider = STRICT if model == TEACHER else {"require_parameters": True}
        reasoning = {"effort": "minimal"} if model == GEMINI_NEON else None
        self.complete = partial(
            completion,
            OPENROUTER,
            os.environ["INTEL_OPENROUTER_API_KEY"],
            model,
            provider=provider,
            reasoning=reasoning,
        )

    def send(self, content, max_tokens):
        with self.lock:
            if self.spent >= self.budget:
                raise RuntimeError("Router verification budget reached")
        response = self.complete(content, max_tokens=max(128, max_tokens) if self.model == GEMINI_NEON else max_tokens)
        cost = openrouter_cost(response.get("usage") or {})
        if cost is None or not isfinite(cost) or cost < 0:
            raise RuntimeError("OpenRouter did not report a valid verification cost")
        with self.lock:
            self.spent += cost
        return response

    def record(self, paths, prompt, parse, max_tokens):
        key = str(paths[0].relative_to(self.root))
        record = self.cached.get(key)
        if record is None:
            record = ask(partial(self.send, max_tokens=max_tokens), prompt, paths, parse, self.root)
            record["verifier_model"] = self.model
            with self.lock:
                with self.ledger.open("a") as out:
                    out.write(json.dumps(record) + "\n")
                self.cached[key] = record
        return record

    def __call__(self, path):
        prompt = (
            "Is there any person, vehicle (including a parked car), or bike in any crop in this sheet? "
            "Look at every crop. If you are unsure, answer yes. Answer only yes or no."
        )
        record = self.record((path,), prompt, empty_answer, 32)
        kind = "empty" if record.get("answer") is True else "visible" if record.get("answer") is False else "unclear"
        self.counts[kind] += 1
        return kind == "empty"

    def batch(self, job):
        path, tracks = job
        prompt = (
            f"Review each of the {len(tracks)} numbered crops independently. For each crop ask: "
            "Is there any person, vehicle (including a parked car), or bike in this crop? "
            "Return only a JSON list of the numbers whose answer is definitely no. "
            "Omit a number if any of those objects is present or if you are unsure. Do not report blank grid cells."
        )
        record = self.record((path,), prompt, partial(empty_indices, count=len(tracks)), 384)
        return tracks, record.get("answer")

    def covered(self, paths):
        prompt = (
            "Image 1 is a crop with numbered detection boxes. Image 2 outlines that crop on the full frame. "
            "Is any visible person, vehicle (including parked cars), or bike inside or partly inside that tile "
            "without an adequate box of its own? If you are unsure, answer yes. Answer only yes or no."
        )
        record = self.record(paths, prompt, empty_answer, 32)
        return record.get("answer") is True


def collect(clip, frames, raw, directory):
    directory.mkdir(parents=True, exist_ok=True)
    linked = tracked(raw, len(frames), preserve_unmatched=True)
    tracks = [{**track, "id": f"T{index}"} for index, track in enumerate(linked, start=1)]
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


def observation_targets(clip, tracks):
    truth, proposals = defaultdict(dict), defaultdict(list)
    for track in clip["tracks"]:
        for row in track["boxes"]:
            truth[track["class"], row["frame"]][track["id"]] = row["box"]
    for track in tracks:
        for row in track["boxes"]:
            proposals[track["class"], row["frame"]].append((track["id"], row["box"]))
    fixes, missing = defaultdict(dict), defaultdict(list)
    for (label, frame), observations in truth.items():
        hits, occupied, pairs = set(), set(), []
        for actual, box in observations.items():
            for tid, proposal in proposals[label, frame]:
                overlap = iou(box, proposal)
                if overlap >= IOU_THRESHOLD:
                    hits.add(actual)
                    occupied.add(tid)
                elif overlap >= FIX_IOU:
                    pairs.append((-overlap, actual, tid))
        for _, actual, tid in sorted(pairs):
            if actual in hits or tid in occupied:
                continue
            coords = quantize(observations[actual])
            if coords[0] >= coords[2] or coords[1] >= coords[3]:
                continue
            hits.add(actual)
            occupied.add(tid)
            fixes[tid][frame] = {"decision": "fix_box", "frame": frame, "box": coords}
        missing[frame].extend((label, box) for actual, box in observations.items() if actual not in hits)
    return dict(fixes), {frame: boxes for frame, boxes in missing.items() if boxes}


def prepare_review(clip, frames, raw, directory):
    context = collect(clip, frames, at_threshold(raw, REVIEW_THRESHOLD), directory)
    fixes, missing = observation_targets(clip, context["tracks"])
    context["fixes"] = fixes
    for tid, (kind, _) in context["outcomes"].items():
        if tid in fixes:
            context["outcomes"][tid] = ("fix_box", None)
        elif kind == "fix_box":
            context["outcomes"][tid] = ("unclear", None)
    return context, add_candidates(clip, raw, REVIEW_THRESHOLD, missing)


def verify_candidate(row, context, verify):
    track = row["track"]
    directory = context["directory"]
    path = sheet(context["frames"], [track], directory / f"{track['id']}-verify.jpg")
    result = ("remove", {"decision": "remove"}) if verify(path) else ("unclear", None)
    context["outcomes"][track["id"]] = result
    return result[0] == "remove"


def training_rows(contexts, verify, limit, additions, negatives, extra):
    candidates = defaultdict(list)
    rows = []
    for cid, context in contexts.items():
        events = context["activities"]
        if events or not context["clip"]["events"]:
            actors = [track for track in context["tracks"] if track["id"] in context["mapping"]]
            prompt, paths = activity_inputs(context["frames"], context["directory"], actors)
            rows.append({"clip": cid, "kind": "activity", "prompt": prompt, "paths": paths, "target": events})
        for row in context["candidates"]:
            tid = row["track"]["id"]
            kind, _ = context["outcomes"][tid]
            if kind == "fix_box":
                candidates[kind].extend(
                    {
                        **row,
                        "target": target,
                        "band": size_band([x / 1000 for x in target["box"]], context["clip"]["height"]),
                    }
                    for target in context["fixes"][tid].values()
                )
            else:
                candidates[kind].append(row)
    remaining = limit - len(rows)
    maximum = (remaining + len(KINDS) + len(ADD_KINDS) - 1) // (len(KINDS) + len(ADD_KINDS))
    pending = iter(balanced(candidates["verify_empty"]))
    while len(candidates["remove"]) < maximum:
        row = next(pending, None)
        if row is None:
            break
        if verify_candidate(row, contexts[row["clip"]], verify):
            candidates["remove"].append(row)
    candidates["add"] = [row for rows_by_clip in additions.values() for row in rows_by_clip]
    for row in balanced([row for rows_by_clip in negatives.values() for row in rows_by_clip]):
        cid = row["clip"]
        row = add_inputs(contexts[cid]["frames"], contexts[cid]["directory"], row)
        if verify.covered(row["paths"]):
            candidates["empty_add"].append(row)
            if len(candidates["empty_add"]) >= maximum:
                break
    kinds = (*KINDS, *ADD_KINDS)
    groups = {kind: iter(balanced(candidates[kind])) for kind in kinds}
    while remaining > 0:
        picked = [(kind, row) for kind in kinds if (row := next(groups[kind], None)) is not None]
        if not picked:
            break
        for kind, row in picked[:remaining]:
            cid = row["clip"]
            context = extra[cid] if cid in extra else contexts[cid]
            if kind in ADD_KINDS:
                rows.append(row if kind == "empty_add" else add_inputs(context["frames"], context["directory"], row))
                continue
            track = row["track"]
            target = row["target"] if kind == "fix_box" else context["outcomes"][track["id"]][1]
            focus = target["frame"] if kind == "fix_box" else None
            prompt, paths = track_inputs(context["frames"], context["directory"], track, fix_frame=focus)
            rows.append(
                {"clip": cid, "kind": kind, "band": row["band"], "prompt": prompt, "paths": paths, "target": target}
            )
        remaining -= len(picked)
    return rows


def oracle(contexts, verify, additions):
    clips = [context["clip"] for context in contexts.values()]
    inputs, predictions, activities, actors = {}, {}, {}, {}
    for cid, context in contexts.items():
        singles = defaultdict(list)
        for row in context["candidates"]:
            if context["outcomes"][row["track"]["id"]][0] == "verify_empty":
                track = row["track"]
                if len(track["boxes"]) == 1:
                    singles[track["boxes"][0]["frame"]].append(track)
                else:
                    verify_candidate(row, context, verify)
        jobs = []
        for frame, tracks in singles.items():
            with Image.open(context["frames"][frame]) as source:
                image = source.convert("RGB")
            for index, group in enumerate(batched(tracks, BATCH_SIZE)):
                path = context["directory"] / f"verify-{frame}-{index}.jpg"
                jobs.append((singleton_sheet(image, group, path), group))
        with ThreadPoolExecutor(max_workers=12) as pool:
            for tracks, answer in pool.map(verify.batch, jobs):
                if answer is None:
                    verify.counts["unclear"] += len(tracks)
                else:
                    verify.counts["empty"] += len(answer)
                    verify.counts["not_selected"] += len(tracks) - len(answer)
                for index, track in enumerate(tracks, start=1):
                    context["outcomes"][track["id"]] = (
                        ("remove", {"decision": "remove"}) if answer and index in answer else ("unclear", None)
                    )
        inputs[cid] = context["tracks"]
        predictions[cid] = apply_targets(inputs[cid], context["outcomes"], context["fixes"])
        activities[cid] = [
            {**event, "evidence_frames": list(range(event["start"], event["end"] + 1))}
            for event in context["activities"]
        ]
        actors[cid] = [track for track in predictions[cid] if track["id"] in context["mapping"]]

    truth = {clip["id"]: clip["events"] for clip in clips}
    weights = track_weights({clip["id"]: clip["tracks"] for clip in clips}, actors)
    enriched = {cid: predictions[cid] + added_tracks(additions[cid]) for cid in contexts}
    return {
        "tracked": box_metrics(clips, inputs),
        "oracle": box_metrics(clips, predictions),
        "oracle_with_add": box_metrics(clips, enriched),
        "activity": score_events(truth, activities),
        "exact_actors": actor_events(truth, activities, weights),
    }


def counts(contexts):
    return {
        "track_candidates": dict(
            Counter(kind for context in contexts.values() for kind, _ in context["outcomes"].values())
        ),
        "fix_boxes": sum(len(rows) for context in contexts.values() for rows in context["fixes"].values()),
        "activities_dropped": sum(context["dropped_activities"] for context in contexts.values()),
        "activities_annotated": sum(len(context["clip"]["events"]) for context in contexts.values()),
    }


def review_volume(contexts):
    result = {}
    for cid, context in contexts.items():
        tracks = context["tracks"]
        singles = Counter(track["boxes"][0]["frame"] for track in tracks if len(track["boxes"]) == 1)
        multi = len(tracks) - sum(singles.values())
        batches = {str(n): multi + sum((count + n - 1) // n for count in singles.values()) for n in (16, BATCH_SIZE)}
        result[cid] = {
            "proposals": len(context["raw"]),
            "singleton_tracks": sum(singles.values()),
            "multi_box_tracks": multi,
            "one_track_calls": len(tracks),
            "batched_calls": batches,
        }
    return result


def at_threshold(raw, threshold):
    return [track for track in raw if track["boxes"][0]["score"] >= threshold]


def tile_box(box, bounds):
    left, top, right, bottom = bounds
    x1, y1, x2, y2 = box
    return [
        (max(left, x1) - left) / (right - left),
        (max(top, y1) - top) / (bottom - top),
        (min(right, x2) - left) / (right - left),
        (min(bottom, y2) - top) / (bottom - top),
    ]


def frame_box(box, bounds):
    left, top, right, bottom = bounds
    return [
        left + box[0] * (right - left),
        top + box[1] * (bottom - top),
        left + box[2] * (right - left),
        top + box[3] * (bottom - top),
    ]


def overlaps(box, other):
    return min(box[2], other[2]) > max(box[0], other[0]) and min(box[3], other[3]) > max(box[1], other[1])


def add_candidates(clip, raw, threshold, missing):
    width, height = clip["width"], clip["height"]
    grid = regions(width, height, 4)
    bounds = [[value / scale for value, scale in zip(region, (width, height) * 2, strict=True)] for region in grid]
    retained, lower, truth = defaultdict(list), defaultdict(list), defaultdict(list)
    for track in raw:
        row = track["boxes"][0]
        bucket = retained if row["score"] >= threshold else lower
        bucket[row["frame"]].append((track["class"], row["box"]))
    for track in clip["tracks"]:
        for row in track["boxes"]:
            truth[row["frame"]].append((track["class"], row["box"]))
    positives, negatives, counts = [], [], Counter()
    for frame in range(len(clip["frames"])):
        proposals = retained[frame]
        targets, missed = defaultdict(list), []
        for label, box in missing.get(frame, ()):
            missed.append(box)
            counts["missed_boxes"] += 1
            x, y, r, b = box
            index = max(
                range(len(bounds)),
                key=lambda i: (
                    iou(box, frame_box(tile_box(box, bounds[i]), bounds[i])) if overlaps(box, bounds[i]) else 0,
                    min(x - bounds[i][0], y - bounds[i][1], bounds[i][2] - r, bounds[i][3] - b),
                ),
            )
            coords = quantize(tile_box(box, bounds[index]))
            if coords[0] >= coords[2] or coords[1] >= coords[3]:
                counts["unrepresentable_boxes"] += 1
                continue
            if not (
                x >= bounds[index][0] and y >= bounds[index][1] and r <= bounds[index][2] and b <= bounds[index][3]
            ):
                counts["clipped_boxes"] += 1
            targets[index].append({"decision": "add", "class": label, "box": coords})
        uncovered = [
            box
            for _, box in lower[frame]
            if not any(iou(box, covered) >= EMPTY_GUARD_IOU for _, covered in (*proposals, *truth[frame]))
        ]
        for index, (region, bound) in enumerate(zip(grid, bounds, strict=True)):
            row = {
                "clip": clip["id"],
                "frame": frame,
                "tile": index,
                "region": region,
                "bounds": bound,
                "proposals": [(label, tile_box(box, bound)) for label, box in proposals if overlaps(box, bound)],
                "target": targets[index],
            }
            if row["target"]:
                heights = [frame_box([x / 1000 for x in target["box"]], bound) for target in row["target"]]
                band = size_band(min(heights, key=lambda box: box[3] - box[1]), height)
                positives.append({**row, "kind": "add", "band": band})
            elif not any(overlaps(box, bound) for box in missed):
                if any(overlaps(box, bound) for box in uncovered):
                    counts["blocked_empty_tiles"] += 1
                else:
                    negatives.append({**row, "kind": "empty_add", "band": "empty"})
    return positives, negatives, counts


def added_tracks(rows):
    return [
        {
            "id": f"A{row['frame']}:{row['tile']}:{index}",
            "class": target["class"],
            "boxes": [
                {
                    "frame": row["frame"],
                    "box": frame_box([x / 1000 for x in target["box"]], row["bounds"]),
                    "score": 1.0,
                }
            ],
        }
        for row in rows
        for index, target in enumerate(row["target"], start=1)
    ]


def add_inputs(frames, directory, row):
    frame = row["frame"]
    name = f"add-{frame}-{row['tile']}"
    path = directory / f"{name}-tile.jpg"
    context = directory / f"{name}-frame.jpg"
    with Image.open(frames[frame]) as source:
        tile = source.convert("RGB").crop(row["region"]).resize((640, 640), Image.Resampling.BILINEAR)
    draw = ImageDraw.Draw(tile)
    proposals = []
    for index, (label, box) in enumerate(row["proposals"], start=1):
        x, y, r, b = pixels(box, tile)
        draw.rectangle((x, y, r, b), outline="lime", width=1)
        draw.text((x, y), str(index), fill="white", stroke_width=1, stroke_fill="black")
        proposals.append([index, label])
    tile.save(path, quality=91)
    overview(frames, frame, context, row["bounds"])
    prompt = (
        "Image 1 shows an enlarged tile with numbered proposals. Image 2 outlines that tile on the full frame. "
        f"Proposal numbers and classes: {json.dumps(proposals)}. Add boxes only for missing persons, vehicles, or bikes. "
        'Return only a JSON list of {"decision":"add","class":"person|vehicle|bike","box":[xmin,ymin,xmax,ymax]}. '
        "Use integer XYXY coordinates from 0 to 1000 relative to image 1, not the full frame. "
        "Return [] if all visible objects are already boxed or there are none."
    )
    return {**row, "paths": (path, context), "prompt": prompt}


def extra_add_window(clip, folder, first, detector, directory, threshold):
    source = folder / "sources" / clip["id"]
    window = {**clip, "id": f"{clip['id']}:{first}"}
    indices = range(first, first + 45, 15)
    directory.mkdir(parents=True, exist_ok=True)
    images = directory / "frames"
    frames = sorted(images.glob("*.jpg"))
    if len(frames) != len(indices):
        frames = extract_keyframes(source / "video.avi", images, first, 15, len(indices))
    window["frames"] = [{"source_frame": index} for index in indices]
    window["tracks"] = load_tracks(source / "types.yml", source / "geom.yml", indices, clip["width"], clip["height"])
    cached = directory / "proposals.json"
    if not cached.exists():
        write_json(cached, detector(frames))
    raw = load(cached)
    tracks = tracked(at_threshold(raw, threshold), len(frames), preserve_unmatched=True)
    _, missing = observation_targets(window, tracks)
    positives, _, counts = add_candidates(window, raw, threshold, missing)
    return positives, {"frames": frames, "directory": directory}, counts


def threshold_sweep(pilot, data, detector_results, directory):
    proposals = {
        clip["id"]: load(detector_results / clip["id"] / "detector-review.json")["plain_0.01"] for clip in pilot
    }
    sweep = {}
    for threshold in THRESHOLDS:
        contexts = {}
        for clip in pilot:
            cid = clip["id"]
            frames = [data / row["file"] for row in clip["frames"]]
            contexts[cid] = collect(clip, frames, at_threshold(proposals[cid], threshold), directory / cid)
        draft = {cid: context["tracks"] for cid, context in contexts.items()}
        edits = {cid: apply_targets(draft[cid], context["outcomes"]) for cid, context in contexts.items()}
        sweep[threshold] = {
            "draft": box_metrics(pilot, draft),
            "oracle_fixes": box_metrics(pilot, edits),
            "volume": review_volume(contexts),
        }
    qualified = [t for t, run in sweep.items() if run["oracle_fixes"]["overall"]["recall"] >= 0.80]
    if not qualified:
        best_recall = max(run["oracle_fixes"]["overall"]["recall"] for run in sweep.values())
        qualified = [t for t, run in sweep.items() if run["oracle_fixes"]["overall"]["recall"] == best_recall]
    threshold = min(
        qualified,
        key=lambda t: (sum(row["batched_calls"]["16"] for row in sweep[t]["volume"].values()), -t),
    )
    return threshold, sweep, proposals


def gallery(root, rows):
    examples = []
    for kind in (*KINDS, *ADD_KINDS, "activity"):
        examples.extend([index for index, row in enumerate(rows) if row["kind"] == kind][:3])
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
    parser.add_argument("--source-cache", type=Path, help="Reuse prepared clip manifests and RT-DETR proposals")
    parser.add_argument("--threshold-sweep", action="store_true", help="Also rerun the historical track-rule sweep")
    parser.add_argument(
        "--add-window",
        action="append",
        default=[],
        metavar="CLIP:START",
        help="Also mine add targets in three keyframes from a staged training clip",
    )
    parser.add_argument("--budget", type=float, default=1.90)
    args = parser.parse_args()
    if not 0 < args.budget <= 1.90:
        parser.error("budget must be positive and at most $1.90")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    pilot = load(args.pilot)["clips"]
    ids = selected_sources(args.sources, pilot, args.hand_label_set)
    staged = set(args.sources.read_text().split())
    holdouts = held_out_cameras(pilot)
    windows = defaultdict(set)
    for value in args.add_window:
        cid, _, first = value.rpartition(":")
        if cid not in staged or cid.rsplit(".", 1)[1] in holdouts or not first.isdecimal():
            parser.error(
                "--add-window needs a staged clip outside the held-out cameras and a nonnegative source frame"
            )
        windows[cid].add(int(first))
    threshold = REVIEW_THRESHOLD
    detector = Detector()
    train, additions, negatives, training_add, extra = {}, {}, {}, {}, {}
    for cid in ids:
        folder = (args.source_cache or root / "source") / cid
        manifest = folder / "clips.json"
        if not manifest.exists():
            prepare_pilot(folder, sources=[Source(cid)])
        clip = load(manifest)["clips"][0]
        frames = [folder / row["file"] for row in clip["frames"]]
        cached = folder / "proposals.json"
        if not cached.exists():
            write_json(cached, detector(frames))
        raw = load(cached)
        train[cid], (adds, empties, counts_by_tile) = prepare_review(clip, frames, raw, root / "train" / cid)
        additions[cid], negatives[cid] = adds, empties
        training_add[cid] = {**counts_by_tile, "add_rows": len(adds), "empty_candidates": len(empties)}
    for cid, starts in sorted(windows.items()):
        folder = (args.source_cache or root / "source") / cid
        manifest = folder / "clips.json"
        if not manifest.exists():
            prepare_pilot(folder, count=1, sources=[Source(cid, min(starts))])
        clip = load(manifest)["clips"][0]
        for first in sorted(starts):
            key = f"{cid}:{first}"
            adds, extra[key], counts_by_tile = extra_add_window(
                clip, folder, first, detector, root / "train-add" / key, threshold
            )
            additions[key] = adds
            training_add[key] = {**counts_by_tile, "add_rows": len(adds), "empty_candidates": 0}
    verify = Verifier(args.budget, root)
    rows = training_rows(train, verify, 60, additions, negatives, extra)
    with (root / "train.jsonl").open("w") as out:
        for row in rows:
            out.write(json.dumps(halo_row(row["prompt"], row["paths"], row["target"])) + "\n")
    gallery(root, rows)
    report = {
        "sources": ids,
        "held_out_cameras": sorted(holdouts),
        "threshold": threshold,
        "training": counts(train),
        "training_add": training_add,
        "training_verification": dict(verify.counts),
        "training_review_volume": review_volume(train),
        "rows": dict(Counter(row["kind"] for row in rows)),
        "row_size_bands": {
            kind: dict(Counter(row["band"] for row in rows if row["kind"] == kind)) for kind in (*KINDS, "add")
        },
    }
    if args.threshold_sweep:
        _, report["sweep"], _ = threshold_sweep(pilot, args.pilot.parent, args.pilot_detector_results, root / "oracle")
    write_json(root / "metrics.json", report)
    test, additions, pilot_add = {}, {}, {}
    for clip in pilot:
        cid = clip["id"]
        raw = load(args.pilot_detector_results / cid / "detector-review.json")["plain_0.01"]
        frames = [args.pilot.parent / row["file"] for row in clip["frames"]]
        directory = root / "oracle" / cid
        test[cid], (adds, empties, counts_by_tile) = prepare_review(clip, frames, raw, directory)
        additions[cid] = adds
        empty_rows = sum(verify.covered(add_inputs(frames, directory, row)["paths"]) for row in empties)
        pilot_add[cid] = {
            **counts_by_tile,
            "add_rows": len(adds),
            "empty_rows": empty_rows,
            "empty_candidates": len(empties),
        }
    report["pilot_add"] = pilot_add
    report["pilot"] = oracle(test, verify, additions)
    report["pilot_review_volume"] = review_volume(test)
    report["pilot_candidates"] = counts(test)
    report.update(verification=dict(verify.counts), router_usd=verify.spent)
    write_json(root / "metrics.json", report)


if __name__ == "__main__":
    main()
