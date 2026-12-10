import base64
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

from PIL import Image

from alive_labeler.metrics import iou, track_motion

PROMPTS = {"person": "person", "vehicle": "motor vehicle", "bike": "bicycle, kick scooter or skateboard"}


@dataclass(frozen=True)
class Detection:
    boxes: list[dict]
    input_tokens: int | None = None
    output_tokens: int | None = None


class FalconRequestError(RuntimeError):
    pass


def falcon_detector(endpoint, *, api_key=None, image_size=None, max_tokens=None):
    def detect(image, prompt, *, native_resolution=False):
        if image_size is None or native_resolution:
            image_bytes = image.read_bytes()
        else:
            with Image.open(image) as picture:
                picture.thumbnail((image_size, image_size))
                buffer = io.BytesIO()
                picture.convert("RGB").save(buffer, "JPEG")
            image_bytes = buffer.getvalue()
        data = {
            "image": {"base64": base64.b64encode(image_bytes).decode()},
            "query": prompt,
            "task": "detection",
        }
        if max_tokens is not None:
            data["max_tokens"] = max_tokens
        request = Request(endpoint, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
        if api_key:
            request.add_unredirected_header("Authorization", f"Bearer {api_key}")
        try:
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
        except OSError as error:
            raise FalconRequestError(f"Falcon prediction failed for {image}, query={prompt!r}: {error}") from None
        width, height = result["image_width"], result["image_height"]
        if width <= 0 or height <= 0:
            raise ValueError("Falcon returned invalid image dimensions")
        boxes = []
        for mask in result["masks"]:
            box = [
                min(1.0, max(0.0, coordinate / scale))
                for coordinate, scale in zip(mask["bbox"], (width, height, width, height), strict=True)
            ]
            if box[0] < box[2] and box[1] < box[3]:
                boxes.append({"box": box, **({"score": mask["score"]} if "score" in mask else {})})
        return Detection(boxes, result.get("input_tokens"), result.get("output_tokens"))

    return detect


def mock_detect(_image, _prompt, *, native_resolution=False):
    return Detection([{"box": [0.1, 0.1, 0.3, 0.3], "score": 0.9}], 0, 0)


def tiled_detect(image, prompt, detector):
    proposals = []
    with Image.open(image) as picture, TemporaryDirectory() as directory:
        width, height = picture.size
        tile_width = (width * 115 + 199) // 200
        tile_height = (height * 115 + 199) // 200
        tile_path = Path(directory) / image.with_suffix(".png").name
        for top in dict.fromkeys((0, height - tile_height)):
            for left in dict.fromkeys((0, width - tile_width)):
                picture.crop((left, top, left + tile_width, top + tile_height)).convert("RGB").save(tile_path)
                result = detector(tile_path, prompt, native_resolution=True)
                for item in result.boxes:
                    x1, y1, x2, y2 = item["box"]
                    box = [
                        (left + x1 * tile_width) / width,
                        (top + y1 * tile_height) / height,
                        (left + x2 * tile_width) / width,
                        (top + y2 * tile_height) / height,
                    ]
                    proposals.append({**item, "box": box})
    kept = []
    for item in sorted(proposals, key=lambda item: -item.get("score", 1.0)):
        if all(iou(item["box"], prior["box"]) < 0.5 for prior in kept):
            kept.append(item)
    return kept


def byte_track(frames, *, preserve_unmatched=False):
    import numpy as np  # noqa: PLC0415
    from supervision import ByteTrack, Detections  # noqa: PLC0415

    tracker = ByteTrack()
    tracks = defaultdict(list)
    singletons = []
    for frame, observations in enumerate(frames):
        detections = Detections(
            xyxy=np.asarray([item["box"] for item in observations], dtype=float).reshape(-1, 4),
            confidence=np.asarray([item.get("score", 1.0) for item in observations], dtype=float),
            data={"index": np.arange(len(observations))},
        )
        matched = tracker.update_with_detections(detections)
        if len(matched):
            for track, index in zip(matched.tracker_id, matched.data["index"], strict=True):
                tracks[int(track)].append({"frame": frame, **observations[index]})
        if preserve_unmatched:
            used = set(matched.data.get("index", ()))
            singletons.extend({"frame": frame, **row} for index, row in enumerate(observations) if index not in used)
    tracks.update({-index: [row] for index, row in enumerate(singletons, start=1)})
    return tracks


def run_falcon(frames, classes, detect, *, threshold=0.5, track=byte_track):
    tracks = []
    usage = []
    for label, definition in classes.items():
        observations = []
        for image in frames:
            result = detect(image, PROMPTS.get(label, definition))
            usage.append(result)
            observations.append([box for box in result.boxes if box.get("score", 1.0) >= threshold])
        tracks.extend(
            {"id": f"{label}:{track_id}", "class": label, "boxes": boxes, "motion": track_motion(boxes)}
            for track_id, boxes in track(observations).items()
        )
    return {
        "tracks": tracks,
        "description": "No scene description was generated.",
        "tool_calls": {"detect": len(usage), "track": len(classes)},
        **{
            field: None if any(value is None for value in values) else sum(values)
            for field in ("input_tokens", "output_tokens")
            for values in [[getattr(item, field) for item in usage]]
        },
    }
