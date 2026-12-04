import argparse
import base64
import io
import json
import re
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw

from alive_labeler.raw_benchmark import tracked
from alive_labeler.sft_full_frame import SEARCH_WINDOW, local_box
from alive_labeler.sft_trial import REVIEW_THRESHOLD, at_threshold, load, overlaps, quantize, tile_box
from alive_labeler.tile_sweep import regions
from alive_labeler.track_activity import area, pixels


def jpeg(image, size):
    image.thumbnail(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=68, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def overview(frame, box):
    image = frame.copy()
    image.thumbnail((840, 640), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    bounds = pixels(box, image)
    draw.rectangle(bounds, outline="#111827", width=4)
    draw.rectangle(bounds, outline="#facc15", width=2)
    return jpeg(image, image.size)


def remove_view(frame, box):
    left, top, right, bottom = pixels(box, frame)
    x_pad, y_pad = max(12, (right - left) // 2), max(12, (bottom - top) // 2)
    bounds = (
        max(0, left - x_pad),
        max(0, top - y_pad),
        min(frame.width, right + x_pad),
        min(frame.height, bottom + y_pad),
    )
    crop = frame.crop(bounds)
    crop.thumbnail((600, 600), Image.Resampling.LANCZOS)
    sx, sy = crop.width / (bounds[2] - bounds[0]), crop.height / (bounds[3] - bounds[1])
    highlight = ((left - bounds[0]) * sx, (top - bounds[1]) * sy, (right - bounds[0]) * sx, (bottom - bounds[1]) * sy)
    ImageDraw.Draw(crop, "RGBA").rectangle(highlight, outline=(250, 204, 21, 155), width=1)
    return jpeg(crop, crop.size)


def tile_view(frame, region):
    tile = frame.crop(region)
    tile.thumbnail((600, 600), Image.Resampling.LANCZOS)
    return jpeg(tile, tile.size), tile.size


def tile_location(directory, images):
    expected = tuple(base64.b64decode(image.split(",", 1)[1]) for image in images)
    for tile in sorted(directory.glob("add-*-tile.jpg")):
        if tile.read_bytes() == expected[0] and (
            tile.with_name(tile.name.replace("-tile.jpg", "-frame.jpg")).read_bytes() == expected[1]
        ):
            _, frame, index, _ = tile.stem.split("-")
            return int(frame), int(index)
    raise ValueError(f"Cannot match the original verifier tile in {directory}")


def source_content(root, item, split):
    extra = item["extra"]
    path = root / split / f"{extra['clip']}.jsonl"
    with path.open("rb") as shard:
        shard.seek(extra["source_offset"])
        return json.loads(json.loads(shard.readline())["conversation"])[0]["content"]


def review_items(root, items, threshold):
    @lru_cache(maxsize=8)
    def checkpoint(clip):
        return load(root / "detections" / f"{clip}.json")

    @lru_cache(maxsize=8)
    def tracks(clip):
        payload = checkpoint(clip)
        return tracked(at_threshold(payload["raw"], threshold), len(payload["frames"]), preserve_unmatched=True)

    for item in items:
        clip = item["extra"]["clip"]
        tags = dict(tag.split(":", 1) for tag in item["extra"]["user_tags"])
        kind = tags["audit_type"]
        content = source_content(root, item, tags["split"])
        payload = checkpoint(clip)
        views = []
        search = False
        if kind == "remove":
            prompt = content[0]["text"]
            match = re.match(r"Review T(\d+), proposed class ", prompt)
            rows = tracks(clip)[int(match[1]) - 1]["boxes"]
            original = json.JSONDecoder().raw_decode(
                prompt.split("Current full-frame XYXY boxes by keyframe: ", 1)[1]
            )[0]
            if {str(row["frame"]): quantize(row["box"]) for row in rows} != original:
                raise ValueError(f"Reconstructed boxes differ for audit item {item['id']}")
            focus = max(rows, key=area)
            for row in (focus, *(row for row in rows if row is not focus)):
                keyframe, box = row["frame"], row["box"]
                with Image.open(payload["frames"][keyframe]) as source:
                    frame = source.convert("RGB")
                views.append({"frame": keyframe, "detail": remove_view(frame, box), "context": overview(frame, box)})
        elif kind == "empty_add":
            prompt = content[0]["text"]
            search = SEARCH_WINDOW in prompt
            if search:
                keyframe = int(re.match(r"Image 1 shows full keyframe (\d+)", prompt)[1])
                region = json.JSONDecoder().raw_decode(prompt.split(SEARCH_WINDOW, 1)[1])[0]
                proposal_marker = "Numbered proposals [number, class, full-frame XYXY]: "
            else:
                keyframe, tile = tile_location(
                    root / "review" / clip, [p["image"] for p in content if p["type"] == "image"]
                )
                region = regions(payload["clip"]["width"], payload["clip"]["height"], 4)[tile]
                proposal_marker = "Proposal numbers and classes: "
            with Image.open(payload["frames"][keyframe]) as source:
                frame = source.convert("RGB")
            if frame.size != (payload["clip"]["width"], payload["clip"]["height"]):
                raise ValueError(f"Frame and detection sizes differ for {clip}")
            bounds = [value / scale for value, scale in zip(region, frame.size * 2, strict=True)]
            proposals = [
                (track["class"], row["box"])
                for track in at_threshold(payload["raw"], threshold)
                if (row := track["boxes"][0])["frame"] == keyframe and overlaps(row["box"], bounds)
            ]
            original = json.JSONDecoder().raw_decode(prompt.split(proposal_marker, 1)[1])[0]
            if search and original != [
                [index, label, quantize(box)] for index, (label, box) in enumerate(proposals, 1)
            ]:
                raise ValueError(f"Reconstructed boxes differ for audit item {item['id']}")
            to_local = local_box if search else tile_box
            boxes = [to_local(box, bounds) for _, box in proposals]
            if len(original) != len(boxes):
                raise ValueError(f"Reconstructed proposals differ for audit item {item['id']}")
            detail, size = tile_view(frame, region)
            views.append(
                {"frame": keyframe, "detail": detail, "context": overview(frame, bounds), "boxes": boxes, "size": size}
            )
        else:
            raise ValueError(f"Unexpected audit decision: {kind}")
        yield {"id": item["id"], **tags, "views": views, "search_window": search}


def review_page(root, items):
    config = root / "export-config.json"
    settings = load(config) if config.is_file() else {}
    cutoff = settings.get("threshold")
    storage_key = "meva-qwen-seed27-audit-v1" if cutoff is None else f"meva-qwen-seed27-audit-cutoff-{cutoff}-v1"
    if settings.get("row_format"):
        storage_key += f"-{settings['row_format']}"
    threshold = REVIEW_THRESHOLD if cutoff is None else cutoff
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(list(review_items(root, items, threshold)), separators=(",", ":")).replace("<", "\\u003c")
    return page.replace("/* AUDIT_STORAGE_KEY */", json.dumps(storage_key)).replace("/* AUDIT_ITEMS */", data)


def main():
    parser = argparse.ArgumentParser(description="Render an existing Qwen COCO audit as a single offline review page")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.audit) as archive:
        items = json.loads(archive.read("_annotations.coco.json"))["images"]
    page = review_page(args.dataset, items)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(page)


if __name__ == "__main__":
    main()
