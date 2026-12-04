from PIL import Image, ImageDraw

from alive_labeler.sft_trial import empty_answer
from alive_labeler.track_activity import area, overview, pixels

PROMPT = (
    "Image 1 is the full keyframe. Image 2 is a zoomed crop from the same keyframe. "
    "The outline shows the same proposal in both images. Is ANY part of a person, "
    "vehicle (including a parked vehicle), or bike inside the outlined box, even if the box only partly "
    "covers the object? Objects entirely outside the outline do not count. If unsure, answer yes. "
    "Answer only yes or no."
)


def context_keyframes(track):
    boxes = sorted(track["boxes"], key=lambda row: row["frame"])
    count = min(3, len(boxes))
    return [max(boxes[i * len(boxes) // count : (i + 1) * len(boxes) // count], key=area) for i in range(count)]


def context_crop(frame, box):
    left, top, right, bottom = pixels(box, frame)
    dx, dy = max(1, right - left), max(1, bottom - top)
    x, y = max(0, left - dx), max(0, top - dy)
    crop = frame.crop((x, y, min(frame.width, right + dx), min(frame.height, bottom + dy)))
    scale = max(1, 448 / max(crop.size))
    if scale > 1:
        crop = crop.resize(tuple(max(1, round(side * scale)) for side in crop.size), Image.Resampling.LANCZOS)
    outline = tuple(round(v * scale) for v in (left - x, top - y, right - x, bottom - y))
    ImageDraw.Draw(crop).rectangle(
        (outline[0], outline[1], min(crop.width - 1, outline[2]), min(crop.height - 1, outline[3])),
        outline="lime",
        width=2,
    )
    return crop


def verify_track(verify, frames, track, directory, *, prompt=PROMPT):
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    for row in context_keyframes(track):
        index, box = row["frame"], row["box"]
        full = directory / f"{index}-full.jpg"
        detail = directory / f"{index}-crop.jpg"
        overview(frames, index, full, box)
        with Image.open(frames[index]) as frame:
            context_crop(frame.convert("RGB"), box).save(detail, quality=91)
        record = verify.record((full, detail), prompt, empty_answer, 32)
        records.append(record)
    answers = [record.get("answer") for record in records]
    verdict = "yes" if False in answers else "no" if answers and all(answers) else "unclear"
    return verdict, records
