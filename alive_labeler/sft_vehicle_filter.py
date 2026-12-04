import argparse
import json
import os
import random
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import batched
from pathlib import Path
from time import monotonic

import pyarrow as pa
from datasets import DatasetInfo, load_from_disk

from alive_labeler.pilot import TEACHER
from alive_labeler.raw_benchmark import tracked
from alive_labeler.sft_dataset import DatasetVerifier, atomic_json
from alive_labeler.sft_remove_second_opinion import VEHICLE
from alive_labeler.sft_remove_verify import PROMPT, context_keyframes, verify_track
from alive_labeler.sft_trial import at_threshold, empty_answer, quantize


def prepare(root, source):
    originals = {}
    with (root / "verification.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["prompt"] == PROMPT:
                originals[row["images"][0]] = row
    work = []
    threshold = json.loads((root / "export-config.json").read_text())["threshold"]
    if threshold != 0.30:
        raise ValueError(f"Expected the 0.30 source export, got {threshold}")
    for split, ds in source.items():
        groups = defaultdict(list)
        for index, meta in enumerate(ds.select_columns("metadata")["metadata"]):
            if meta["type"] == "remove":
                groups[meta["clip"]].append(index)
        for clip, indices in groups.items():
            payload = json.loads((root / "detections" / f"{clip}.json").read_text())
            frames = list(map(Path, payload["frames"]))
            tracks = tracked(at_threshold(payload["raw"], threshold), len(frames), preserve_unmatched=True)
            ids = set()
            for index, row in zip(indices, ds.select(indices), strict=True):
                convo = json.loads(row["conversation"])
                prompt = convo[0]["content"][0]["text"]
                match = re.match(r"Review (T[1-9]\d*), proposed class ([^.]*)\.", prompt)
                if not match or json.loads(convo[-1]["content"]) != {"decision": "remove"}:
                    raise ValueError(f"Not a full-frame Remove: {clip} {index}")
                track_id, label = match.groups()
                track = tracks[int(track_id[1:]) - 1]
                boxes, _ = json.JSONDecoder().raw_decode(
                    prompt.split("Current full-frame XYXY boxes by keyframe: ", 1)[1]
                )
                if (
                    track_id in ids
                    or label != track["class"]
                    or boxes != {str(box["frame"]): quantize(box["box"]) for box in track["boxes"]}
                ):
                    raise ValueError(f"Reconstruction mismatch: {clip} {track_id}")
                ids.add(track_id)
                directory = Path("review") / clip / "remove-check" / track_id
                for box in context_keyframes(track):
                    frame = box["frame"]
                    images = [str(directory / f"{frame}-{suffix}.jpg") for suffix in ("full", "crop")]
                    record = originals[images[0]]
                    if (
                        record["images"] != images
                        or record["verifier_model"] != TEACHER
                        or record["finish"] != "stop"
                        or record["answer"] is not True
                        or empty_answer(record["text"]) is not True
                        or not frames[frame].is_file()
                    ):
                        raise ValueError(f"Original verifier mismatch: {images[0]}")
                work.append((split, index, frames, {**track, "id": track_id}, directory))
    return work


def save_compressed(source, selections, path):
    scratch = path.with_name(path.name + "-building")
    scratch.mkdir()
    for split, indices in selections.items():
        ds = source[split]
        directory = scratch / split
        directory.mkdir()
        files, fingerprint = [], sha256()
        schema = ds.features.arrow_schema
        options = pa.ipc.IpcWriteOptions(compression="zstd")
        for number, indices_batch in enumerate(batched(indices, 256)):
            if shutil.disk_usage(path.parent).free < 750 * 1024**2:
                raise OSError("Persistent disk free space fell below 750 MiB")
            file = directory / f"data-{number:05}.arrow"
            with pa.ipc.new_stream(str(file), schema, options=options) as writer:
                for batch in batched(indices_batch, 16):
                    selected = ds.select(batch).with_format("arrow")[:]
                    writer.write_table(selected.cast(schema))
            with file.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    fingerprint.update(chunk)
            files.append({"filename": file.name})
        DatasetInfo(features=ds.features).write_to_directory(directory)
        atomic_json(
            directory / "state.json",
            {
                "_data_files": files,
                "_fingerprint": fingerprint.hexdigest()[:16],
                "_format_columns": None,
                "_format_kwargs": {},
                "_format_type": None,
                "_output_all_columns": False,
                "_split": split,
            },
        )
    atomic_json(scratch / "dataset_dict.json", {"splits": list(selections)})
    scratch.rename(path)


def stage_training_dataset(root, destination):
    if destination.exists():
        raise FileExistsError(destination)
    source_path = root / "dataset"
    source = load_from_disk(str(source_path))
    plan = json.loads((root / "eval-indices.json").read_text())
    indices = plan["validation_indices"]
    if len(source["train"]) != 8665 or len(indices) != 128 or len(set(indices)) != len(indices):
        raise ValueError("Expected 8665 train rows and 128 distinct validation indices")
    if min(indices) < 0 or max(indices) >= len(source["validation"]):
        raise ValueError("Validation index out of bounds")
    scratch = destination.with_name(destination.name + "-staging")
    save_compressed(source, {"validation": indices}, scratch)
    train = source_path / "train"
    copy = scratch / "train"
    copy.mkdir()
    state = json.loads((train / "state.json").read_text())
    for name in ["state.json", "dataset_info.json", *(part["filename"] for part in state["_data_files"])]:
        os.link(train / name, copy / name)
    atomic_json(scratch / "dataset_dict.json", {"splits": ["train", "validation"]})
    scratch.rename(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--stage-training", action="store_true")
    args = parser.parse_args()
    root, out = args.root, args.out
    if args.stage_training:
        stage_training_dataset(root, out)
        return
    source = load_from_disk(str(root / "dataset"))
    start = monotonic()
    work = prepare(root, source)
    print(  # noqa: T201
        "Preflight verified all emitted rows against the detector tracks and original ledger:",
        dict(Counter(job[0] for job in work)),
        "keyframes:",
        sum(len(context_keyframes(j[3])) for j in work),
        flush=True,
    )
    if not args.run:
        return
    out.mkdir(exist_ok=True)
    verify = DatasetVerifier(4.95, out)

    def check(job):
        split, index, frames, track, directory = job
        try:
            verdict, records = verify_track(verify, frames, track, out / directory, prompt=VEHICLE)
            if any(row["prompt"] != VEHICLE or row.get("error") for row in records):
                raise ValueError(f"Vehicle check missing or failed: {directory}")
            return split, index, verdict
        finally:
            shutil.rmtree(out / directory, ignore_errors=True)

    outcomes = defaultdict(dict)
    with ThreadPoolExecutor(max_workers=12) as pool:
        for count, (split, index, verdict) in enumerate(pool.map(check, work), 1):
            outcomes[split][index] = verdict
            if count % 250 == 0:
                print(f"{count}/{len(work)} tracks, OpenRouter ${verify.spent:.6f}", flush=True)  # noqa: T201
    selections, filtered, summary = {}, {}, {}
    for split, ds in source.items():
        kinds = [row["type"] for row in ds.select_columns("metadata")["metadata"]]
        kept = [i for i, kind in enumerate(kinds) if kind != "remove" or outcomes[split][i] == "no"]
        filtered[split] = kept[:]
        if split == "train":
            removes = [i for i in kept if kinds[i] == "remove"]
            cap = kinds.count("keep") + kinds.count("fix_box")
            sample = set(random.Random(27).sample(removes, min(cap, len(removes))))
            kept = [i for i in kept if kinds[i] != "remove" or i in sample]
        selections[split] = kept
        summary[split] = {
            "before": dict(Counter(kinds)),
            "vehicle_outcomes": dict(Counter(outcomes[split].values())),
            "filtered": dict(Counter(kinds[i] for i in filtered[split])),
            "balanced": dict(Counter(kinds[i] for i in kept)),
        }
    atomic_json(out / "indices.json", {"vehicle_only": filtered, "balanced": selections})
    report = {"seed": 27, "openrouter_usd": verify.spent, "verification_seconds": monotonic() - start, **summary}
    atomic_json(out / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)  # noqa: T201
    save_compressed(source, selections, out / "dataset")
    loaded = load_from_disk(str(out / "dataset"))
    assert {split: len(ds) for split, ds in loaded.items()} == {split: len(ix) for split, ix in selections.items()}


if __name__ == "__main__":
    main()
