import argparse
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from itertools import batched, zip_longest
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError

from PIL import Image

from alive_labeler.meva import ANNOTATION_REVISION, PILOT, Source, prepare_pilot
from alive_labeler.pilot import TEACHER
from alive_labeler.raw_qwen import IncompleteCompletionError
from alive_labeler.sft_trial import (
    Detector,
    Verifier,
    activity_inputs,
    add_inputs,
    balanced,
    halo_row,
    load,
    prepare_review,
    singleton_sheet,
    size_band,
    track_inputs,
    verify_candidate,
)
from alive_labeler.taxonomy import ACTIVITIES
from alive_labeler.track_activity import overview

SHEET_SIZE = 16
DEFAULT_EXPORT_THRESHOLD = 0.30
MAX_KEEP = 20
MAX_REMOVE = 20
MAX_SHEETS = 10
MAX_EMPTY_ADD = 2
VERIFIER_BACKOFF_SECONDS = (1, 2, 4)


class DatasetVerifier(Verifier):
    def __init__(self, budget, root, *, model=TEACHER):
        super().__init__(budget, root, model=model)
        self.cached = {key: record for key, record in self.cached.items() if not record.get("error")}

    def send(self, content, max_tokens):
        delays = iter(VERIFIER_BACKOFF_SECONDS)
        while True:
            try:
                return super().send(content, max_tokens)
            except HTTPError as exc:
                if exc.code not in (408, 429) and not 500 <= exc.code < 600:
                    raise RuntimeError(f"Verification failed: {exc}") from exc
                failure = exc
            except (URLError, TimeoutError, ConnectionError, IncompleteRead, IncompleteCompletionError) as exc:
                failure = exc
            except ValueError as exc:
                raise RuntimeError(f"Verification failed: {exc}") from exc
            if (delay := next(delays, None)) is None:
                raise URLError(failure) from failure
            sleep(delay)


def dataset_sources(index, split_path):
    manifest = load(split_path)
    cameras = manifest["splits"]
    owners = {cam: split for split, ids in cameras.items() for cam in ids}
    hand = set(
        re.findall(
            r"`(20[0-9.\-]+\.[a-z]+\.G\d+)`", (split_path.parent / manifest["hand_label_clip_list"]).read_text()
        )
    )
    clips = index.read_text().splitlines()[2:]
    if (
        manifest["annotation_revision"] != ANNOTATION_REVISION
        or set(cameras) != {"train", "validation", "test"}
        or len(owners) != sum(map(len, cameras.values()))
        or set(owners) != {cid.rsplit(".", 1)[1] for cid in clips}
        or len(clips) != len(set(clips))
        or len(hand) != 20
        or not hand <= set(clips)
    ):
        raise ValueError("Camera manifest, annotation index and hand-label set disagree")
    result = {"train": [], "validation": []}
    for cid in sorted(clips):
        split = owners[cid.rsplit(".", 1)[1]]
        if split in result and cid not in hand:
            result[split].append(cid)
    return result


def atomic_json(path, data):
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(data, allow_nan=False) + "\n")
    partial.replace(path)


def clip_inputs(root, cid, source_cache, pilot_cache, pilot_results):
    if cid in {source.id for source in PILOT} and pilot_cache and pilot_results:
        annotation = next(clip for clip in load(pilot_cache / "clips.json")["clips"] if clip["id"] == cid)
        raw = load(pilot_results / cid / "detector-review.json")["plain_0.01"]
        return annotation, [pilot_cache / row["file"] for row in annotation["frames"]], raw
    directory = root / "sources" / cid
    if source_cache and (source_cache / cid / "clips.json").is_file():
        directory = source_cache / cid
    if not (directory / "clips.json").is_file():
        source = next((source for source in PILOT if source.id == cid), Source(cid))
        manifest = prepare_pilot(directory, sources=[source])
        (directory / "sources" / cid / "video.avi").unlink()
    else:
        manifest = directory / "clips.json"
    annotation = load(manifest)["clips"][0]
    cached = directory / "proposals.json"
    return (
        annotation,
        [directory / row["file"] for row in annotation["frames"]],
        load(cached) if cached.is_file() else None,
    )


def detect_chunks(root, sources, args):
    detector = Detector()
    started = monotonic()
    stats = root / "detection-metrics.json"
    elapsed = load(stats)["detection_wall_seconds"] if stats.is_file() else 0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for chunk in batched(sources, args.chunk_size):
            pending = [(cid, root / "detections" / f"{cid}.json") for cid in chunk]
            futures = {
                cid: pool.submit(clip_inputs, root, cid, args.source_cache, args.pilot_cache, args.pilot_results)
                for cid, path in pending
                if not path.is_file()
            }
            for cid, path in pending:
                if cid not in futures:
                    continue
                start = monotonic()
                clip, frames, raw = futures[cid].result()
                atomic_json(
                    path,
                    {"clip": clip, "frames": list(map(str, frames)), "raw": detector(frames) if raw is None else raw},
                )
                print(f"detected {cid} in {monotonic() - start:.1f}s", flush=True)  # noqa: T201
            atomic_json(stats, {"detection_wall_seconds": elapsed + monotonic() - started})


def track_row(context, row, kind, target, band=None):
    focus = target["frame"] if kind == "fix_box" else None
    prompt, paths = track_inputs(context["frames"], context["directory"], row["track"], fix_frame=focus)
    return kind, band or row["band"], prompt, paths, target


def clip_rows(context, additions, empties, verify):
    clip, frames, directory = (context[key] for key in ("clip", "frames", "directory"))
    candidates = defaultdict(list)
    for row in context["candidates"]:
        candidates[context["outcomes"][row["track"]["id"]][0]].append(row)
    for row in balanced(candidates["keep"])[:MAX_KEEP]:
        yield track_row(context, row, "keep", {"decision": "keep"})
    for row in candidates["fix_box"]:
        for target in context["fixes"][row["track"]["id"]].values():
            band = size_band([x / 1000 for x in target["box"]], clip["height"])
            yield track_row(context, row, "fix_box", target, band)
    for row in additions:
        rendered = add_inputs(frames, directory, row)
        yield "add", row["band"], rendered["prompt"], rendered["paths"], row["target"]
    events = context["activities"]
    if events or not clip["events"]:
        actors = [track for track in context["tracks"] if track["id"] in context["mapping"]]
        prompt, paths = activity_inputs(frames, directory, actors)
        yield "activity", "n/a", prompt, paths, events

    singles, multis, removals = defaultdict(list), [], []
    for row in balanced(candidates["verify_empty"]):
        boxes = row["track"]["boxes"]
        if len(boxes) == 1:
            singles[boxes[0]["frame"]].append(row)
        else:
            multis.append(row)
    groups = [list(batched(rows, SHEET_SIZE)) for _, rows in sorted(singles.items())]
    jobs = (
        (rows[0]["track"]["boxes"][0]["frame"], rows)
        for index in range(max(map(len, groups), default=0))
        for group in groups
        if index < len(group) and len(rows := group[index]) == SHEET_SIZE
    )
    for index, (frame, rows) in enumerate(jobs):
        if index >= MAX_SHEETS:
            break
        tracks = [row["track"] for row in rows]
        with Image.open(frames[frame]) as image:
            path = singleton_sheet(image.convert("RGB"), tracks, directory / f"review16-{index}.jpg")
        _, answer = verify.batch((path, tracks))
        if answer is None:
            continue
        full = overview(frames, frame, directory / f"review16-{index}-frame.jpg")
        prompt = (
            "Image 1 shows 16 numbered proposal crops. Image 2 shows their keyframe. "
            "Return only a JSON list of crop numbers whose crop definitely contains no person, vehicle "
            "(including a parked car), or bike. Omit uncertain numbers."
        )
        bands = {row["band"] for row in rows}
        yield "review16", next(iter(bands)) if len(bands) == 1 else "mixed", prompt, (path, full), answer
        removals.extend(rows[n - 1] for n in answer)
    for row in balanced(removals)[:MAX_REMOVE]:
        yield track_row(context, row, "remove", {"decision": "remove"})
    removed = min(len(removals), MAX_REMOVE)
    for row in multis[: MAX_REMOVE - removed]:
        if verify_candidate(row, context, verify):
            yield track_row(context, row, "remove", {"decision": "remove"})
    empty_count = 0
    for row in empties[: 4 * MAX_EMPTY_ADD]:
        rendered = add_inputs(frames, directory, row)
        if verify.covered(rendered["paths"]):
            yield "empty_add", "n/a", rendered["prompt"], rendered["paths"], []
            empty_count += 1
            if empty_count >= MAX_EMPTY_ADD:
                break


def export_clip(root, cid, input_path, metadata_path, shard, verify, threshold):
    payload = load(input_path)
    frames = list(map(Path, payload["frames"]))
    context, (additions, empties, _) = prepare_review(
        payload["clip"], frames, payload["raw"], root / "review" / cid, threshold=threshold
    )
    counts, bands, activities = Counter(), defaultdict(Counter), Counter()
    partial = shard.with_suffix(".part")
    with partial.open("w") as output:
        for kind, band, prompt, paths, target in clip_rows(context, additions, empties, verify):
            row = halo_row(prompt, paths, target)
            row["metadata"] = {
                "verifier_model": verify.model,
                "clip": cid,
                "type": kind,
                "size_band": band,
            }
            output.write(json.dumps(row) + "\n")
            counts[kind] += 1
            bands[kind][band] += 1
            if kind == "activity":
                activities.update(event["type"] for event in target)
    partial.replace(shard)
    atomic_json(
        metadata_path,
        {
            "verifier_model": verify.model,
            "rows": counts,
            "size_bands": bands,
            "activities": activities,
            "dropped_activities": context["dropped_activities"],
        },
    )


def configure_export(root, sources, threshold):
    config = root / "export-config.json"
    settings = {"threshold": threshold}
    if config.is_file():
        if load(config) != settings:
            raise ValueError("Export cutoff differs; move old shards and verification ledger aside before exporting")
    elif (root / "verification.jsonl").exists() or any(
        (root / split / f"{cid}.json").is_file() for split, ids in sources.items() for cid in ids
    ):
        raise ValueError("Export cutoff is unknown; move old shards and verification ledger aside before exporting")
    else:
        atomic_json(config, settings)


def export_pending(root, sources, verify, workers, *, threshold=DEFAULT_EXPORT_THRESHOLD):
    jobs = []
    for split, ids in sources.items():
        directory = root / split
        directory.mkdir(exist_ok=True)
        for cid in ids:
            detection = root / "detections" / f"{cid}.json"
            meta, shard = directory / f"{cid}.json", directory / f"{cid}.jsonl"
            if meta.is_file() and shard.is_file():
                model = load(meta).get("verifier_model", TEACHER)
                if model != verify.model:
                    raise ValueError(f"{split}/{cid} was verified by {model}; move old shards aside before exporting")
            elif detection.is_file():
                jobs.append((split, cid, detection, meta, shard))

    def export(job):
        split, cid, detection, meta, shard = job
        export_clip(root, cid, detection, meta, shard, verify, threshold)
        print(f"exported {split} {cid}", flush=True)  # noqa: T201

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for chunk in batched(jobs, workers * 2):
            for _ in pool.map(export, chunk):
                pass


def export_splits(root, sources):
    report = {}
    for split, ids in sources.items():
        counts, bands, activities = Counter(), defaultdict(Counter), Counter(dict.fromkeys(ACTIVITIES, 0))
        shards = root / split
        shards.mkdir(exist_ok=True)
        complete, dropped = 0, 0
        for cid in ids:
            meta, shard = shards / f"{cid}.json", shards / f"{cid}.jsonl"
            if not (meta.is_file() and shard.is_file()):
                continue
            stats = load(meta)
            complete += 1
            dropped += stats["dropped_activities"]
            counts.update(stats["rows"])
            activities.update(stats["activities"])
            for kind, sizes in stats["size_bands"].items():
                bands[kind].update(sizes)
        report[split] = {
            "completed_clips": complete,
            "expected_clips": len(ids),
            "rows": counts,
            "size_bands": bands,
            "activities": activities,
            "dropped_activities": dropped,
            "activity_classes_under_10": {name: count for name, count in activities.items() if count < 10},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description="Generate camera-separated MEVA SFT shards")
    parser.add_argument("stage", choices=("detect", "export"))
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--camera-split", type=Path, default=Path(__file__).with_name("meva_camera_split.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path)
    parser.add_argument("--pilot-cache", type=Path)
    parser.add_argument("--pilot-results", type=Path)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--budget", type=float, default=7.75)
    parser.add_argument("--threshold", type=float, default=DEFAULT_EXPORT_THRESHOLD, help="Export proposal cutoff")
    parser.add_argument(
        "--verifier-model", default=TEACHER, help="OpenRouter model ID for export (default: %(default)s)"
    )
    parser.add_argument("--export-workers", type=int, default=1, help="Number of clips exported concurrently")
    args = parser.parse_args()
    if args.chunk_size < 1 or args.export_workers < 1 or not 0 < args.budget <= 25:
        parser.error("chunk size and export workers must be positive and verification budget must be in (0, 25]")
    if not 0 <= args.threshold <= 1:
        parser.error("export threshold must be in [0, 1]")
    sources = dataset_sources(args.index, args.camera_split)
    root = args.output.resolve()
    (root / "detections").mkdir(parents=True, exist_ok=True)
    manifest = root / "sources.json"
    if manifest.is_file() and load(manifest) != sources:
        parser.error("output directory already contains a different source selection")
    if args.stage == "detect":
        if not manifest.is_file():
            atomic_json(manifest, sources)
        detect_chunks(root, (cid for pair in zip_longest(*sources.values()) for cid in pair if cid), args)
    else:
        started = monotonic()
        if not manifest.is_file():
            parser.error("run the detect stage before export")
        verify = DatasetVerifier(args.budget, root, model=args.verifier_model)
        configure_export(root, sources, args.threshold)
        stats = root / "metrics.json"
        elapsed = load(stats)["export_wall_seconds"] if stats.is_file() else 0
        try:
            export_pending(root, sources, verify, args.export_workers, threshold=args.threshold)
        finally:
            report = export_splits(root, sources)
            report.update(
                verifier_model=verify.model,
                threshold=args.threshold,
                router_usd=verify.spent,
                export_wall_seconds=elapsed + monotonic() - started,
            )
            if (detection_metrics := root / "detection-metrics.json").is_file():
                report.update(load(detection_metrics))
            atomic_json(stats, report)


if __name__ == "__main__":
    main()
