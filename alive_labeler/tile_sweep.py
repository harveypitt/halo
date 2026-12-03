"""Run and score the five-clip MEVA detector sweep without tracking."""

import argparse
import base64
import io
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

from PIL import Image

from alive_labeler.falcon import PROMPTS
from alive_labeler.falcon_grid import request_tile
from alive_labeler.metrics import _match_observations, _observations, score
from alive_labeler.pilot import QWEN
from alive_labeler.raw_benchmark import stitch
from alive_labeler.raw_qwen import completion, decode_boxes, grounding_prompt

GRIDS = (1, 2, 3, 4, 5)
COCO_LABELS = {
    "person": "person",
    "bicycle": "bike",
    "skateboard": "bike",
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "motorcycle": "vehicle",
    "motorbike": "vehicle",
}
SIZES = ("overall", "<40", "40–<100", "≥100", "<10", "10–<20", "20–<40", "G336 small person")
RT_CHECKPOINT = "PekingU/rtdetr_v2_r18vd"
RT_REVISION = "5650961749fa93567c0d46fc7f43ea4f9e914107"
GEMMA = "google/gemma-4-26b-a4b-it"


def axis_tiles(length, grid):
    if grid == 1:
        return [(0, length)]
    # Align crop size to Falcon's 16-pixel patches without resampling any pixels.
    size = ((100 * length + (85 * grid + 15) * 16 - 1) // ((85 * grid + 15) * 16)) * 16
    starts = [round(index * (length - size) / (grid - 1)) for index in range(grid)]
    return [(start, start + size) for start in starts]


def regions(width, height, grid):
    return [
        (left, top, right, bottom)
        for top, bottom in axis_tiles(height, grid)
        for left, right in axis_tiles(width, grid)
    ]


def local_box(label, box, size, frame, confidence=None):
    coords = [min(1.0, max(0.0, value / scale)) for value, scale in zip(box, size * 2, strict=True)]
    if coords[0] >= coords[2] or coords[1] >= coords[3]:
        return None
    observation = {"frame": frame, "box": coords}
    if confidence is not None:
        observation["score"] = float(confidence)
    return {"class": label, "boxes": [observation]}


def size_groups(height, clip, label):
    groups = ["overall"]
    if height < 40:
        groups.extend(("<40", "<10" if height < 10 else "10–<20" if height < 20 else "20–<40"))
        if clip.endswith(".G336") and label == "person":
            groups.append("G336 small person")
    else:
        groups.append("40–<100" if height < 100 else "≥100")
    return groups


def predict_falcon(endpoint, key, image, frame):
    boxes, truncated = [], 0
    size = image.size
    if max(size) > 1536:
        raise ValueError("Falcon input exceeds the sweep's 1536-pixel JSON limit")
    for label, prompt in PROMPTS.items():
        result = request_tile(
            endpoint, key, image, frame, (0, 0, *size), {"query": prompt, "max_image_size": 1536, "max_tokens": 768}
        )
        overhead = result["input_tokens"] - size[0] * size[1] // 256
        if not 0 < overhead < 40:
            raise ValueError(f"Falcon input tokens do not match native crop {size}")
        truncated += result["output_tokens"] >= 768
        for mask in result["masks"]:
            if box := local_box(label, mask["bbox"], size, frame, mask.get("score")):
                boxes.append(box)
    return boxes, {"truncated": truncated, "invalid": 0, "calls": len(PROMPTS)}


def predict_qwen(endpoint, key, classes, image, frame):
    buffer = io.BytesIO()
    padded = pad_for_stride(image)
    padded.save(buffer, "JPEG", quality=95)
    content = [
        {"type": "text", "text": grounding_prompt(classes, 1, box_format="qwen4b")},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()},
        },
    ]
    for cap in (8192, 12288):
        result = completion(endpoint, key, QWEN, content, max_tokens=cap, repetition_penalty=1.16)
        reply = result["choices"][0]
        if reply["finish_reason"] != "length":
            break
    try:
        tracks, invalid, missing = decode_boxes(reply["message"]["content"], [frame], classes, box_format="qwen4b")
    except ValueError:
        tracks, invalid, missing = [], 0, [frame]
    boxes = []
    for track in tracks:
        pixels = [coord * scale for coord, scale in zip(track["boxes"][0]["box"], padded.size * 2, strict=True)]
        if box := local_box(track["class"], pixels, image.size, frame):
            boxes.append(box)
    return boxes, {
        "truncated": int(reply["finish_reason"] == "length"),
        "invalid": int(bool(invalid or missing)),
        "calls": 1 if cap == 8192 else 2,
    }


def pad_for_stride(image):
    width, height = image.size
    padded = Image.new("RGB", (((width + 31) // 32) * 32, ((height + 31) // 32) * 32), (114, 114, 114))
    padded.paste(image)
    return padded


def predict_gemma(endpoint, key, classes, image, frame):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=95)
    content = [
        {"type": "text", "text": grounding_prompt(classes, 1, box_format="gemini")},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()},
        },
    ]
    usage = Counter()
    calls = 0
    for cap in (8192, 12288):
        calls += 1
        result = completion(
            endpoint,
            key,
            GEMMA,
            content,
            max_tokens=cap,
            provider={"only": ["Google"], "allow_fallbacks": False},
            reasoning={"enabled": False},
        )
        reported = result["usage"]
        usage.update(prompt_tokens=reported["prompt_tokens"], completion_tokens=reported["completion_tokens"])
        reply = result["choices"][0]
        if reply["finish_reason"] != "length":
            break
    try:
        tracks, invalid, missing = decode_boxes(reply["message"]["content"], [frame], classes, box_format="gemini")
    except ValueError:
        tracks, invalid, missing = [], 0, [frame]
    return tracks, {
        "truncated": int(reply["finish_reason"] == "length"),
        "invalid": int(bool(invalid or missing)),
        "calls": calls,
        "estimated_usd": (usage["prompt_tokens"] * 0.15 + usage["completion_tokens"] * 0.60) / 1_000_000,
    }


def yolo_detector(weights, default_size):
    import torch  # noqa: PLC0415
    from ultralytics import YOLO  # noqa: PLC0415

    device = 0 if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    model = YOLO(weights)
    classes = [idx for idx, label in model.names.items() if label in COCO_LABELS]

    def predict(image, frame):
        padded = image if default_size else pad_for_stride(image)
        size = 640 if default_size else (padded.height, padded.width)
        result = model.predict(
            padded, imgsz=size, device=device, classes=classes, conf=0.01, max_det=1000, verbose=False
        )[0]
        boxes = []
        for raw, confidence, index in zip(
            result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=True
        ):
            if box := local_box(COCO_LABELS[result.names[int(index)]], raw, image.size, frame, confidence):
                boxes.append(box)
        return boxes, {"calls": 1, "truncated": 0, "invalid": 0}

    return predict


def rtdetr_detector(default_size, labels=None):
    import torch  # noqa: PLC0415
    from transformers import AutoImageProcessor, RTDetrV2ForObjectDetection  # noqa: PLC0415

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    processor = AutoImageProcessor.from_pretrained(RT_CHECKPOINT, revision=RT_REVISION, use_fast=False)
    model = RTDetrV2ForObjectDetection.from_pretrained(RT_CHECKPOINT, revision=RT_REVISION).to(device).eval()
    labels = COCO_LABELS if labels is None else labels

    def predict(image, frame):
        padded = image if default_size else pad_for_stride(image)
        inputs = processor(images=padded, do_resize=default_size, return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model(**inputs)
            result = processor.post_process_object_detection(
                output, target_sizes=[(padded.height, padded.width)], threshold=0.01
            )[0]
        boxes = []
        for raw, confidence, index in zip(
            result["boxes"].tolist(), result["scores"].tolist(), result["labels"].tolist(), strict=True
        ):
            label = labels.get(model.config.id2label[index])
            if label and (box := local_box(label, raw, image.size, frame, confidence)):
                boxes.append(box)
        return boxes, {"calls": 1, "truncated": 0, "invalid": 0}

    return predict


def jobs(clips, grids, model, manifest):
    for grid in grids:
        if grid == 1 and model == "falcon":
            continue
        for clip in clips:
            width, height = clip["width"], clip["height"]
            for frame, item in enumerate(clip["frames"]):
                for region in regions(width, height, grid):
                    yield grid, clip["id"], frame, region, manifest.parent / item["file"]


def capture(predict, job):
    grid, clip, frame, region, path = job
    start = monotonic()
    with Image.open(path) as raw:
        boxes, info = predict(raw.crop(region).convert("RGB"), frame)
    return {
        "grid": grid,
        "clip": clip,
        "frame": frame,
        "region": region,
        "boxes": boxes,
        "seconds": monotonic() - start,
        **info,
    }


def summarize(clips, classes, records, model):
    rows = defaultdict(list)
    for record in records:
        rows[record["grid"], record["clip"], record["frame"]].append(record)
    truth = {clip["id"]: clip["tracks"] for clip in clips}
    truth_by_class = _observations(truth)
    heights = {clip["id"]: (clip["width"], clip["height"]) for clip in clips}
    detector = model.startswith(("yolo", "rtdetr"))
    report = {}
    for grid in GRIDS:
        grid_rows = {key: values for key, values in rows.items() if key[0] == grid}
        expected = {
            (grid, clip["id"], frame): set(regions(clip["width"], clip["height"], grid))
            for clip in clips
            for frame in range(len(clip["frames"]))
        }
        if grid_rows.keys() != expected.keys() or any(
            len(group) != len(expected[key]) or {tuple(item["region"]) for item in group} != expected[key]
            for key, group in grid_rows.items()
        ):
            continue
        predictions = defaultdict(list)
        for (_, clip, frame), group in grid_rows.items():
            width, height = heights[clip]
            boxes = stitch([(item["region"], item["boxes"]) for item in group], width, height, use_confidence=detector)
            for i, box in enumerate(boxes):
                predictions[clip].append({**box, "id": f"{frame}:{i}"})
        totals = Counter()
        for label in classes:
            for (clip, _), _, box in truth_by_class[label]:
                totals.update(size_groups((box["box"][3] - box["box"][1]) * heights[clip][1], clip, label))
        for cutoff in (0.01, 0.25) if detector else (None,):
            filtered = {
                clip: [row for row in boxes if cutoff is None or row["boxes"][0]["score"] >= cutoff]
                for clip, boxes in predictions.items()
            }
            observed = _observations(filtered)
            hits = Counter()
            for label in classes:
                buckets = {
                    (frame, key): size_groups((box["box"][3] - box["box"][1]) * heights[frame[0]][1], frame[0], label)
                    for frame, key, box in truth_by_class[label]
                }
                for frame, _, _, key in _match_observations(truth_by_class[label], observed[label]):
                    if key is not None:
                        hits.update(buckets[frame, key])
            stats = Counter()
            for group in grid_rows.values():
                for row in group:
                    stats.update({key: row[key] for key in ("calls", "truncated", "invalid", "seconds")})
            report[f"{grid}:{cutoff}"] = {
                "recall": {band: [hits[band], totals[band]] for band in SIZES},
                "map_at_0_5": score(truth, filtered, classes, 0.5)["map_at_0_5"] if detector else None,
                "boxes": sum(map(len, filtered.values())),
                **stats,
            }
            if model == "gemma":
                report[f"{grid}:{cutoff}"]["estimated_usd"] = sum(
                    row["estimated_usd"] for group in grid_rows.values() for row in group
                )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model",
        choices=("falcon", "qwen4b", "gemma", "yolo-native", "yolo-default", "rtdetr-native", "rtdetr-default"),
    )
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("--grids", type=int, nargs="+", choices=GRIDS, default=GRIDS)
    parser.add_argument("--seconds", type=float, default=6200)
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--router-budget", type=float, default=2)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    clips, classes = data["clips"], data["classes"]
    if not args.score_only:
        collect(args, clips, classes)
    records = [json.loads(line) for line in args.log.read_text().splitlines()]
    print(json.dumps(summarize(clips, classes, records, args.model), indent=2))  # noqa: T201


def collect(args, clips, classes):
    if args.model in {"falcon", "qwen4b", "gemma"}:
        endpoint, key = os.environ["SWEEP_ENDPOINT"], os.environ["SWEEP_API_KEY"]
        if args.model == "falcon":

            def predict(image, frame):
                return predict_falcon(endpoint, key, image, frame)
        elif args.model == "qwen4b":

            def predict(image, frame):
                return predict_qwen(endpoint, key, classes, image, frame)
        else:

            def predict(image, frame):
                return predict_gemma(endpoint, key, classes, image, frame)
    elif args.model.startswith("yolo"):
        predict = yolo_detector(args.weights, args.model.endswith("default"))
    else:
        predict = rtdetr_detector(args.model.endswith("default"))
    cutoff = monotonic() + args.seconds
    count = 4 if args.model in {"qwen4b", "gemma"} else 1
    spent = 0.0
    schedule = iter(jobs(clips, args.grids, args.model, args.data))
    with args.log.open("x") as log, ThreadPoolExecutor(max_workers=count) as pool:
        while monotonic() < cutoff and spent < args.router_budget:
            batch = [job for _ in range(count) if (job := next(schedule, None)) is not None]
            if not batch:
                break
            for record in pool.map(lambda job: capture(predict, job), batch):
                print(json.dumps(record), file=log, flush=True)
                spent += record.get("estimated_usd", 0.0)


if __name__ == "__main__":
    main()
