"""Measure pre-tracking Falcon person recall on native G336 crops."""

import argparse
import base64
import io
import json
import os
import sys
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen

from PIL import Image

from alive_labeler.metrics import _match_observations, _observations, iou


def regions(width, height):
    tw, th = (2 * width + 4) // 5, (2 * height + 4) // 5
    return [
        (left, top, left + tw, top + th)
        for top in (0, (height - th) // 2, height - th)
        for left in (0, (width - tw) // 2, width - tw)
    ]


def request_tile(url, key, image, frame, region, parameters):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    body = {
        "image": {"base64": base64.b64encode(buffer.getvalue()).decode()},
        "query": "person",
        "task": "detection",
        **parameters,
    }
    request = Request(url, json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    request.add_unredirected_header("Authorization", f"Bearer {key}")
    start = monotonic()
    with urlopen(request, timeout=120) as response:
        result = json.load(response)
    return {
        "frame": frame,
        "region": region,
        "parameters": parameters,
        "seconds": monotonic() - start,
        **{key: result[key] for key in ("image_width", "image_height", "input_tokens", "output_tokens")},
        "masks": [{key: mask[key] for key in ("bbox", "score") if key in mask} for mask in result["masks"]],
    }


def frame_boxes(rows, width, height, cutoff, nms):
    mapped = []
    for row in rows:
        left, top, right, bottom = row["region"]
        dw, dh = row["image_width"], row["image_height"]
        for mask in row["masks"]:
            if cutoff is not None and mask.get("score", 1.0) < cutoff:
                continue
            x, y, r, b = [
                min(1.0, max(0.0, coord / scale)) for coord, scale in zip(mask["bbox"], (dw, dh, dw, dh), strict=True)
            ]
            if x < r and y < b:
                mapped.append(
                    {
                        **({"score": mask["score"]} if "score" in mask else {}),
                        "box": [
                            (left + x * (right - left)) / width,
                            (top + y * (bottom - top)) / height,
                            (left + r * (right - left)) / width,
                            (top + b * (bottom - top)) / height,
                        ],
                    }
                )
    kept = []
    for box in sorted(mapped, key=lambda item: -item.get("score", 1.0)):
        if not nms or all(iou(box["box"], prior["box"]) < 0.5 for prior in kept):
            kept.append(box)
    return kept


def recall(clip, rows, *, cutoff=None, nms=False):
    cid, width, height = clip["id"], clip["width"], clip["height"]
    frames = {row["frame"] for row in rows}
    truth = [row for row in _observations({cid: clip["tracks"]})["person"] if row[0][1] in frames]
    small = {(frame, track) for frame, track, gt in truth if (gt["box"][3] - gt["box"][1]) * height < 40}
    predictions = []
    for frame in sorted(frames):
        boxes = frame_boxes([row for row in rows if row["frame"] == frame], width, height, cutoff, nms)
        predictions.extend(((cid, frame), (cid, index), box) for index, box in enumerate(boxes))
    matches = {(frame, track) for frame, _, _, track in _match_observations(truth, predictions) if track is not None}
    return {
        "boxes": len(predictions),
        "small_matched": len(small & matches),
        "small_total": len(small),
        "all_matched": len(matches),
        "all_total": len(truth),
    }


def collect(url, data, clip, output, probes):
    key = os.environ["ALIVE_LABELER_FALCON_API_KEY"]
    for frame, row in enumerate(clip["frames"]):
        with Image.open(data.parent / row["file"]) as source:
            image = source.convert("RGB")
        width, height = image.size
        if (width, height) != (1920, 1080):
            raise ValueError("The G336 experiment requires 1920 × 1080 keyframes")
        if frame == 0 and probes:
            with probes.open("x") as log:
                for parameters in ({}, {"max_image_size": 1024}, {"max_image_size": 1536}):
                    print(
                        json.dumps(request_tile(url, key, image, frame, (0, 0, width, height), parameters)), file=log
                    )
        for region in regions(width, height):
            result = request_tile(url, key, image.crop(region), frame, region, {"max_image_size": 1024})
            print(json.dumps(result), file=output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--tiles", required=True, type=Path)
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--falcon-url", help="Running Falcon JSON endpoint; omit to score saved tiles")
    args = parser.parse_args()
    clip = next(clip for clip in json.loads(args.data.read_text())["clips"] if clip["id"].endswith(".G336"))
    if args.falcon_url:
        with args.tiles.open("x") as output:
            collect(args.falcon_url, args.data, clip, output, args.probes)
    rows = [json.loads(line) for line in args.tiles.read_text().splitlines()]
    expected = [(frame, region) for frame in range(len(clip["frames"])) for region in regions(1920, 1080)]
    if [(row["frame"], tuple(row["region"])) for row in rows] != expected:
        parser.error("tile log does not cover the complete G336 grid in frame order")
    if args.probes:
        for line in args.probes.read_text().splitlines():
            row = json.loads(line)
            sys.stdout.write(
                f"Full-frame probe {row['parameters']} {row['input_tokens']} {row['output_tokens']} "
                f"{recall(clip, [row])}\n"
            )
    sys.stdout.write(f"{len(rows)} calls in {sum(row['seconds'] for row in rows):.2f} s\n")
    sys.stdout.write(f"Tile input tokens: {sorted({row['input_tokens'] for row in rows})}\n")
    sys.stdout.write(f"Scored masks: {sum('score' in mask for row in rows for mask in row['masks'])}\n")
    for nms in (False, True):
        for cutoff in (None, 0.5):
            sys.stdout.write(f"NMS={nms} cutoff={cutoff}: {recall(clip, rows, cutoff=cutoff, nms=nms)}\n")


if __name__ == "__main__":
    main()
