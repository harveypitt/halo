import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from alive_labeler.falcon import PROMPTS

ATTRIBUTION = (
    "MEVA KF1 by Kitware Inc. and IARPA (https://mevadata.org/), CC BY 4.0 "
    "(https://creativecommons.org/licenses/by/4.0/). Selected frames were re-encoded as JPEG. "
    "Falcon Perception bounding boxes are unverified pre-labels, not MEVA annotations.\n"
)


def export_coco(manifest, detections, output):
    data = json.loads(manifest.read_text())
    categories = {label: index for index, label in enumerate(data["classes"], start=1)}
    prompt_ids = {PROMPTS[label]: identifier for label, identifier in categories.items()}
    images, annotations, sources = [], [], []
    for clip in data["clips"]:
        clip_id = clip["id"]
        first_id = len(images) + 1
        for index, frame in enumerate(clip["frames"]):
            path = manifest.parent / frame["file"]
            name = f"{clip_id}-{index:03d}{path.suffix}"
            with Image.open(path) as image:
                width, height = image.size
            images.append({"id": first_id + index, "file_name": name, "width": width, "height": height, "license": 1})
            sources.append((path, name))
        rows = json.loads((detections / clip_id / "detections.json").read_text())
        for row in rows:
            index = row["frame"]
            if not 0 <= index < len(clip["frames"]):
                raise ValueError(f"{clip_id}: invalid detection frame {index}")
            image = images[first_id + index - 1]
            width, height = image["width"], image["height"]
            for item in row["boxes"]:
                left, top, right, bottom = item["box"]
                w, h = (right - left) * width, (bottom - top) * height
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image["id"],
                        "category_id": prompt_ids[row["prompt"]],
                        "bbox": [left * width, top * height, w, h],
                        "area": w * h,
                        "iscrowd": 0,
                        **({"score": item["score"]} if "score" in item else {}),
                    }
                )
    coco = {
        "info": {"description": ATTRIBUTION.strip()},
        "licenses": [{"id": 1, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}],
        "categories": [{"id": identifier, "name": label} for label, identifier in categories.items()],
        "images": images,
        "annotations": annotations,
    }
    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        for path, name in sources:
            archive.write(path, name)
        archive.writestr("_annotations.coco.json", json.dumps(coco, indent=2, allow_nan=False))
        archive.writestr("ATTRIBUTION.txt", ATTRIBUTION)
    return len(images), len(annotations)


def main():
    parser = argparse.ArgumentParser(description="Export pilot keyframes and cached Falcon pre-labels as COCO")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images, boxes = export_coco(args.data, args.detections, args.output)
    print(f"{args.output}: {images} images, {boxes} Falcon pre-labels")  # noqa: T201


if __name__ == "__main__":
    main()
