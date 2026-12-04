import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

from alive_labeler.raw_benchmark import tracked
from alive_labeler.sft_audit_reviewer import source_content
from alive_labeler.sft_dataset import DatasetVerifier
from alive_labeler.sft_remove_verify import verify_track
from alive_labeler.sft_trial import at_threshold, load, quantize


def audit_proposals(root, items, threshold):
    @lru_cache(maxsize=8)
    def checkpoint(clip):
        payload = load(root / "detections" / f"{clip}.json")
        frames = payload["frames"]
        tracks = tracked(at_threshold(payload["raw"], threshold), len(frames), preserve_unmatched=True)
        return frames, {f"T{index}": {**track, "id": f"T{index}"} for index, track in enumerate(tracks, 1)}

    for item in items:
        extra = item["extra"]
        tags = dict(tag.split(":", 1) for tag in extra["user_tags"])
        if tags["audit_type"] != "remove":
            continue
        clip = extra["clip"]
        frames, tracks = checkpoint(clip)
        prompt = source_content(root, item, tags["split"])[0]["text"]
        track = tracks[prompt.split(",", 1)[0].removeprefix("Review ")]
        saved_boxes = json.JSONDecoder().raw_decode(prompt.split("Current full-frame XYXY boxes by keyframe: ", 1)[1])[
            0
        ]
        if {str(row["frame"]): quantize(row["box"]) for row in track["boxes"]} != saved_boxes:
            raise ValueError(f"Reconstructed boxes differ for audit item {item['id']}")
        yield item["id"], clip, frames, track


def replay(verify, proposals, workers):
    def check(proposal):
        item, clip, frames, track = proposal
        directory = verify.root / str(item) / clip / track["id"]
        verdict, records = verify_track(verify, frames, track, directory)
        return {"id": item, "clip": clip, "track": track["id"], "verdict": verdict, "checks": records}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(check, proposals))


def main():
    parser = argparse.ArgumentParser(description="Recheck a remove audit with the optional context-rich verifier")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--budget", required=True, type=float)
    parser.add_argument("--workers", default=8, type=int)
    args = parser.parse_args()
    if args.workers < 1 or not 0 < args.budget < float("inf"):
        parser.error("Specify positive workers and a finite, positive budget")
    if args.output.resolve().is_relative_to(args.dataset.resolve()):
        parser.error("Use a replay output directory outside the source dataset")
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.audit) as archive:
        items = json.loads(archive.read("_annotations.coco.json"))["images"]
    threshold = load(args.dataset / "export-config.json")["threshold"]
    proposals = list(audit_proposals(args.dataset, items, threshold))
    if len({p[0] for p in proposals}) != len(proposals) or not proposals:
        parser.error("Expected one or more remove audit items with unique IDs")
    verify = DatasetVerifier(args.budget, args.output)
    start = monotonic()
    results = replay(verify, proposals, args.workers)
    report = {
        "threshold": threshold,
        "workers": args.workers,
        "replay_seconds": monotonic() - start,
        "ledger_cost_usd": verify.spent,
        "verdicts": dict(Counter(result["verdict"] for result in results)),
        "results": results,
    }
    (args.output / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != "results"}))  # noqa: T201


if __name__ == "__main__":
    main()
