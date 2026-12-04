import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

from alive_labeler.sft_dataset import atomic_json, clip_inputs
from alive_labeler.sft_trial import Detector, at_threshold, load
from alive_labeler.tile_sweep import RT_CHECKPOINT, RT_REVISION

SEED = 27
THRESHOLD = 0.30
FOLD_COUNTS = {"test": 120, "validation": 80}
CATEGORIES = {"person": 1, "vehicle": 2, "bike": 3}
LICENSE = {"id": 1, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}
NOTES = (
    "MEVA KF1 by Kitware Inc. and IARPA (https://mevadata.org/), CC BY 4.0. "
    "Eight keyframes are sampled per clip; the package includes all or a spread from each clip.\n\n"
    "Label every visible person, motor vehicle (including parked and partly visible ones), and bike. "
    "Use full-frame boxes around the visible extent, not the detector's outline. "
    "Delete duplicate or incorrect prelabels; add missed objects. Leave truly empty frames labelled empty. "
    "Record an ambiguous case for a second reviewer rather than ignoring it.\n\n"
    "annotations.coco.json is an empty template; do not score it as ground truth. "
    "rtdetr-0.30.coco.json contains optional unverified proposals. "
    "Keep the test split out of training and tuning.\n"
)


def select_clips(clips, splits, held_out, *, seed=SEED):
    randomizer = random.Random(seed)
    plan = {}
    candidates = defaultdict(list)
    for cid in sorted(clips):
        candidates[cid.rsplit(".", 1)[1]].append(cid)
    for split, count in FOLD_COUNTS.items():
        cameras = sorted(splits[split])
        if set(cameras) & (set(splits["train"]) | set(splits["test" if split == "validation" else "validation"])):
            raise ValueError(f"Overlapping camera folds: {split}")
        quota, remainder = divmod(count, len(cameras))
        for number, camera in enumerate(cameras):
            dates = defaultdict(list)
            for cid in candidates[camera]:
                dates[cid.split(".", 1)[0]].append(cid)
            days = sorted(dates)
            randomizer.shuffle(days)
            selected = []
            preferred = sorted(set(candidates[camera]) & held_out)
            randomizer.shuffle(preferred)
            for cid in preferred:
                date = cid.split(".", 1)[0]
                if date in days:
                    selected.append(cid)
                    days.remove(date)
                if len(selected) * 8 >= quota + (number < remainder):
                    break
            for date in days:
                if len(selected) * 8 >= quota + (number < remainder):
                    break
                selected.append(randomizer.choice(dates[date]))
            left = quota + (number < remainder)
            remaining = sorted(set(candidates[camera]) - set(selected))
            randomizer.shuffle(remaining)
            while len(selected) * 8 < left and remaining:
                selected.append(remaining.pop())
            if len(selected) * 8 < left:
                raise ValueError(f"Not enough clips for {camera}: {len(selected)} clips for {left} frames")
            for cid in selected:
                take = min(left, 8)
                keys = [round(i * 7 / max(1, take - 1)) for i in range(take)]
                left -= take
                plan[cid] = split, keys
    return plan


def input_sources(source, cache, cid, keys):
    saved = source / "detections" / f"{cid}.json"
    local = cache / "detections" / f"{cid}.json"
    if saved.is_file() or local.is_file():
        payload = load(saved if saved.is_file() else local)
        return payload["clip"], payload["frames"], payload["raw"]
    clip, frames, raw = clip_inputs(cache, cid, None, None, None)
    if len(frames) != 8 or not all(frames[i].is_file() for i in keys):
        raise ValueError(f"Missing source keyframes for {cid}")
    return clip, list(map(str, frames)), raw


def package(plan, directory, source, cache, view_status, workers):
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "images").mkdir()
    (cache / "detections").mkdir(parents=True, exist_ok=True)
    images, prelabels = [], []
    detector = Detector()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = pool.map(lambda cid: input_sources(source, cache, cid, plan[cid][1]), plan)
        for cid, (clip, frames, raw) in zip(plan, jobs, strict=True):
            split, keys = plan[cid]
            if clip["id"] != cid or len(frames) != 8 or len(clip["frames"]) != len(frames):
                raise ValueError(f"Checkpoint does not align with {cid}")
            if raw is None:
                raw = detector(frames)
                atomic_json(cache / "detections" / f"{cid}.json", {"clip": clip, "frames": frames, "raw": raw})
            date, _, _, site, camera = cid.split(".")
            scene = view_status[camera, date]
            predictions = defaultdict(list)
            for detection in at_threshold(raw, THRESHOLD):
                for box in detection["boxes"]:
                    predictions[box["frame"]].append((detection["class"], box))
            for key in keys:
                frame = clip["frames"][key]
                name = f"images/{cid}-kf{key:02d}.jpg"
                path = frames[key]
                with Image.open(path) as image:
                    width, height = image.size
                if (width, height) != (clip["width"], clip["height"]):
                    raise ValueError(f"Frame dimensions do not match checkpoint: {path}")
                shutil.copyfile(path, directory / name)
                image_id = len(images) + 1
                images.append(
                    {
                        "id": image_id,
                        "file_name": name,
                        "width": width,
                        "height": height,
                        "license": 1,
                        "extra": {
                            "clip": cid,
                            "split": split,
                            "camera": camera,
                            "site": site,
                            "scene": scene,
                            "keyframe": key,
                            "source_frame": frame["source_frame"],
                            "excerpt_time_s": frame["time_s"],
                            "source_video": clip["source"]["video"],
                            "user_tags": [
                                f"{k}:{v}"
                                for k, v in (("split", split), ("camera", camera), ("site", site), ("scene", scene))
                            ],
                        },
                    }
                )
                for label, box in predictions[key]:
                    x0, y0, x1, y1 = box["box"]
                    w, h = (x1 - x0) * width, (y1 - y0) * height
                    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                        raise ValueError(f"Invalid prelabel for {cid} frame {key}: {box}")
                    prelabels.append(
                        {
                            "id": len(prelabels) + 1,
                            "image_id": image_id,
                            "category_id": CATEGORIES[label],
                            "bbox": [x0 * width, y0 * height, w, h],
                            "area": w * h,
                            "iscrowd": 0,
                            "score": box["score"],
                        }
                    )
            print(f"{split} {cid}: {len(keys)} keyframes", flush=True)  # noqa: T201

    folds = Counter(frame["extra"]["split"] for frame in images)
    if folds != FOLD_COUNTS:
        raise ValueError(f"Wrong fold sizes: {folds}")
    coco = {
        "info": {"description": "Exhaustive labelling template; the frames are not yet labelled.", "seed": SEED},
        "licenses": [LICENSE],
        "images": images,
        "categories": [{"id": identifier, "name": name} for name, identifier in CATEGORIES.items()],
        "annotations": [],
    }
    atomic_json(directory / "annotations.coco.json", coco)
    atomic_json(
        directory / "rtdetr-0.30.coco.json",
        {
            **coco,
            "info": {
                "description": "Optional unverified RT-DETR boxes. Not ground truth.",
                "model": RT_CHECKPOINT,
                "revision": RT_REVISION,
                "threshold": THRESHOLD,
            },
            "annotations": prelabels,
        },
    )
    (directory / "LABELING.txt").write_text(NOTES)
    with ZipFile(directory.with_suffix(".zip"), "x") as archive:
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(directory))
    print(json.dumps({"frames": folds, "clips": len(plan), "prelabels": len(prelabels)}))  # noqa: T201


def main():
    parser = argparse.ArgumentParser(description="Package held-out MEVA keyframes for exhaustive labelling")
    for name in ("index", "camera-status", "split", "dataset", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    indexed = args.index.read_text().splitlines()[2:]
    status = {}
    for row in args.camera_status.read_text().splitlines()[1:]:
        camera, date, mode = row.split("|")
        status[camera, date] = {"int": "indoor", "ext": "outdoor"}[mode]
    manifest = load(args.split)
    doc = (args.split.parent / manifest["hand_label_clip_list"]).read_text()
    held_out = {cid for cid in indexed if f"`{cid}`" in doc}
    plan = select_clips(indexed, manifest["splits"], held_out)
    package(plan, args.output, args.dataset, args.cache, status, args.workers)


if __name__ == "__main__":
    main()
