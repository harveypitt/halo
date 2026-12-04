import json
from collections import defaultdict
from math import ceil, floor

from PIL import Image, ImageDraw

from alive_labeler.metrics import IOU_THRESHOLD, iou
from alive_labeler.sft_trial import activity_targets, at_threshold, overlaps, quantize, size_band
from alive_labeler.taxonomy import ACTIVITIES
from alive_labeler.track_activity import area, pixels

ROW_FORMAT = "full-frame-v1"
SEARCH_WINDOW = "Search window XYXY in source-frame pixels: "
COORDINATES = "Use integer XYXY coordinates from 0 to 1000 relative to the full frame, not the zoom."


def union(boxes):
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def window(boxes, *, margin, minimum=0):
    x, y, r, b = union(boxes)
    dx, dy = max((r - x) * margin, (minimum - (r - x)) / 2), max((b - y) * margin, (minimum - (b - y)) / 2)
    return [max(0, x - dx), max(0, y - dy), min(1, r + dx), min(1, b + dy)]


def pixel_window(bounds, size):
    return tuple(
        (floor if index < 2 else ceil)(value * scale)
        for index, (value, scale) in enumerate(zip(bounds, size * 2, strict=True))
    )


def contains(bounds, box):
    return bounds[0] <= box[0] and bounds[1] <= box[1] and bounds[2] >= box[2] and bounds[3] >= box[3]


def search_window(seed, truth, size):
    region = pixel_window(window([seed], margin=0.5, minimum=0.30), size)
    objects = [(box, pixel_window(window([box], margin=0.1), size)) for _, box in truth]
    while True:
        actual = [value / scale for value, scale in zip(region, size * 2, strict=True)]
        expansion = [padded for box, padded in objects if overlaps(box, actual) and not contains(region, padded)]
        if not expansion:
            return region, actual
        region = tuple(union([region, *expansion]))


def full_frame_search(clip, raw, threshold, missing):
    size = (clip["width"], clip["height"])
    truth, retained = defaultdict(list), defaultdict(list)
    for track in clip["tracks"]:
        for row in track["boxes"]:
            truth[row["frame"]].append((track["class"], row["box"]))
    for track in at_threshold(raw, threshold):
        row = track["boxes"][0]
        retained[row["frame"]].append((track["class"], row["box"]))

    def search_row(frame, region, bounds, target, band):
        return {
            "frame": frame,
            "region": region,
            "bounds": bounds,
            "proposals": [(label, box) for label, box in retained[frame] if overlaps(box, bounds)],
            "target": target,
            "band": band,
        }

    positives, negatives = [], []
    for frame in range(len(clip["frames"])):
        unique = {}
        for label, box in missing.get(frame, ()):
            coords = quantize(box)
            if coords[0] < coords[2] and coords[1] < coords[3]:
                key = (label, *coords)
                unique[key] = union([unique[key], box]) if key in unique else box
        groups = []
        for seed in unique.values():
            if any(contains(bounds, seed) for _, _, bounds in groups):
                continue
            region, bounds = search_window(seed, truth[frame], size)
            while (
                shared := next(
                    (
                        i
                        for i, (_, _, other) in enumerate(groups)
                        if any(contains(bounds, box) and contains(other, box) for box in unique.values())
                    ),
                    None,
                )
            ) is not None:
                seed = union([seed, groups.pop(shared)[0]])
                region, bounds = search_window(seed, truth[frame], size)
            groups.append((seed, region, bounds))
        for _, region, bounds in groups:
            keys = [key for key, box in unique.items() if contains(bounds, box)]
            targets = [{"decision": "add", "class": label, "box": list(coords)} for label, *coords in keys]
            band = size_band(min((unique[key] for key in keys), key=lambda b: b[3] - b[1]), size[1])
            positives.append(search_row(frame, region, bounds, targets, band))
        uncovered = [
            box
            for label, box in truth[frame]
            if not any(
                label == proposed and iou(box, proposal) >= IOU_THRESHOLD for proposed, proposal in retained[frame]
            )
        ]
        uncovered.extend(box for _, box in missing.get(frame, ()))
        seeds = [*(box for _, box in retained[frame]), [0.35, 0.35, 0.65, 0.65]]
        for seed in seeds:
            region, bounds = search_window(seed, truth[frame], size)
            if not any(overlaps(box, bounds) for box in uncovered):
                negatives.append(search_row(frame, region, bounds, [], "n/a"))
                break
    return positives, negatives, None


def full_frame_additions(rows):
    return [
        {
            "id": f"A{row_index}:{index}",
            "class": target["class"],
            "boxes": [{"frame": row["frame"], "box": [x / 1000 for x in target["box"]], "score": 1.0}],
        }
        for row_index, row in enumerate(rows)
        for index, target in enumerate(row["target"])
    ]


def annotated(image, boxes, *, labels=False):
    draw = ImageDraw.Draw(image)
    for index, (_, box) in enumerate(boxes, 1):
        coords = pixels(box, image)
        draw.rectangle(coords, outline="lime", width=2)
        if labels:
            draw.text(coords[:2], str(index), fill="white", stroke_width=1, stroke_fill="black")
    return image


def zoom_image(source, region, minimum):
    crop = source.crop(region)
    scale = max(1, minimum / max(crop.size))
    if scale > 1:
        crop = crop.resize(tuple(max(1, round(n * scale)) for n in crop.size), Image.Resampling.LANCZOS)
    return crop


def local_box(box, bounds):
    x, y, r, b = bounds
    return [
        min(1, max(0, (v - start) / span)) for v, start, span in zip(box, (x, y) * 2, (r - x, b - y) * 2, strict=True)
    ]


def image_pair(source, bounds, region, paths, *, outline, proposals=(), minimum=448, labels=False):
    full = source.copy()
    full.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    annotated(full, [("", outline)]).save(paths[0], quality=91)
    zoom = zoom_image(source, region, minimum)
    annotated(zoom, [(label, local_box(box, bounds)) for label, box in proposals], labels=labels).save(
        paths[1], quality=91
    )
    return paths


def proposal_inputs(frames, directory, track, kind, target, truth):
    by_frame = defaultdict(list)
    if kind != "remove":
        for other in truth:
            if other["class"] == track["class"]:
                for row in other["boxes"]:
                    by_frame[row["frame"]].append(row["box"])
    focus = (
        next(row for row in track["boxes"] if row["frame"] == target["frame"])
        if kind == "fix_box"
        else max(
            track["boxes"],
            key=lambda row: (
                any(iou(box, row["box"]) >= IOU_THRESHOLD for box in by_frame[row["frame"]]),
                area(row),
            ),
        )
    )
    tid, frame, proposal = track["id"], focus["frame"], focus["box"]
    candidates = by_frame[frame]
    objects = [proposal]
    if kind == "fix_box":
        fixed = [x / 1000 for x in target["box"]]
        objects.append(fixed)
        objects.extend(box for box in candidates if quantize(box) == target["box"])
    elif kind == "keep" and candidates:
        match = max(candidates, key=lambda box: iou(box, proposal))
        if iou(match, proposal) >= IOU_THRESHOLD:
            objects.append(match)
    stem = f"{tid}-{kind}-{frame}"
    paths = tuple(directory / f"{stem}-{suffix}.jpg" for suffix in ("frame", "zoom"))
    with Image.open(frames[frame]) as image:
        bounds = window(objects, margin=1)
        region = pixel_window(bounds, image.size)
        actual = [v / scale for v, scale in zip(region, image.size * 2, strict=True)]
        image_pair(image.convert("RGB"), actual, region, paths, outline=proposal, proposals=[("", proposal)])
    boxes = {row["frame"]: quantize(row["box"]) for row in track["boxes"]}
    prompt = (
        f"Review {tid}, proposed class {track['class']}. Image 1 shows full keyframe {frame} "
        "with the proposal outlined. Image 2 zooms into the same scene and proposal. "
        f"Current full-frame XYXY boxes by keyframe: {json.dumps(boxes)}. Judge the proposal on the shown keyframe. "
        'Return JSON only: {"decision":"keep"} if the box is adequate, '
        '{"decision":"remove"} if no part of a person, vehicle (including a parked car), or bike is inside the box, '
        f'or {{"decision":"fix_box","frame":{frame},"box":[xmin,ymin,xmax,ymax]}} if the box needs correcting. '
        f"Box the whole visible object on the full frame. {COORDINATES}"
    )
    return prompt, paths


def search_inputs(frames, directory, row):
    frame, region, bounds, proposals = (row[k] for k in ("frame", "region", "bounds", "proposals"))
    stem = f"search-{frame}-{'-'.join(map(str, region))}"
    paths = tuple(directory / f"{stem}-{suffix}.jpg" for suffix in ("frame", "zoom"))
    with Image.open(frames[frame]) as image:
        image_pair(
            image.convert("RGB"), bounds, region, paths, outline=bounds, proposals=proposals, minimum=896, labels=True
        )
    numbered = [[index, label, quantize(box)] for index, (label, box) in enumerate(proposals, 1)]
    prompt = (
        f"Image 1 shows full keyframe {frame} with the search window outlined. "
        f"Image 2 zooms into that window. {SEARCH_WINDOW}{json.dumps(region)}. "
        f"Numbered proposals [number, class, full-frame XYXY]: {json.dumps(numbered)}. "
        "Add full boxes for missing people, vehicles (including parked cars), or bikes inside the search window. "
        'Return only a JSON list of {"decision":"add","class":"person|vehicle|bike","box":[xmin,ymin,xmax,ymax]}. '
        f"{COORDINATES} Return [] if every visible object is adequately boxed or none are present."
    )
    return prompt, paths


def visible_activities(context):
    tracks = {t["id"]: {r["frame"] for r in t["boxes"]} for t in context["tracks"]}
    ids = {actual: pred for pred, actual in context["mapping"].items()}
    kept, excluded = [], 0
    for event in context["clip"]["events"]:
        actors = event["actor_track_ids"]
        if (
            actors
            and all(actor in ids for actor in actors)
            and not any(all(frame in tracks[ids[actor]] for actor in actors) for frame in event["evidence_frames"])
        ):
            excluded += 1
        else:
            kept.append(event)
    targets, dropped = activity_targets(kept, context["mapping"])
    unique = {(e["type"], tuple(e["actor_track_ids"]), e["start"], e["end"]): e for e in targets}
    return list(unique.values()), dropped + excluded


def activity_zoom(context):
    frames, directory = context["frames"], context["directory"]
    actors = context["mapping"].keys()
    boxes = defaultdict(list)
    for track in context["tracks"]:
        if track["id"] in actors:
            for row in track["boxes"]:
                boxes[row["frame"]].append((track["id"], row["box"]))
    focus = max(range(len(frames)), key=lambda frame: (len(boxes[frame]), -abs(frame - len(frames) // 2)))
    all_boxes = [box for rows in boxes.values() for _, box in rows]
    bounds = window(all_boxes, margin=0.35) if all_boxes else [0, 0, 1, 1]
    paths = (directory / "activity-frame.jpg", directory / "activity-zoom.jpg")
    tiles = []
    for frame, path in enumerate(frames):
        with Image.open(path) as source:
            image = source.convert("RGB")
        if frame == focus:
            full = image.copy()
            full.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            annotated(full, [("", bounds), *boxes[frame]]).save(paths[0], quality=91)
        region = pixel_window(bounds, image.size)
        actual = [v / scale for v, scale in zip(region, image.size * 2, strict=True)]
        tile = zoom_image(image, region, 448)
        tile.thumbnail((640, 640))
        annotated(tile, [(label, local_box(box, actual)) for label, box in boxes[frame]], labels=True)
        tiles.append(tile)
    cols = min(4, len(tiles))
    width, height = max(t.width for t in tiles), max(t.height for t in tiles) + 20
    page = Image.new("RGB", (cols * width, ceil(len(tiles) / cols) * height), "#181818")
    draw = ImageDraw.Draw(page)
    for frame, tile in enumerate(tiles):
        x, y = frame % cols * width, frame // cols * height
        page.paste(tile, (x, y + 20))
        names = ", ".join(f"{i}={actor}" for i, (actor, _) in enumerate(boxes[frame], 1))
        draw.text((x + 3, y + 3), f"Frame {frame}: {names}", fill="white")
    page.save(paths[1], quality=91)
    prompt = (
        f"Image 1 shows full keyframe {focus} with the actor region outlined. "
        "Image 2 shows the same zoom window over time. Numbers on each zoom identify tracks listed in its header. "
        f"Allowed MEVA activity IDs: {', '.join(ACTIVITIES)}. "
        'Return only a JSON list of {"type":"MEVA activity ID","actor_track_ids":["T1"],"start":0,"end":1}. '
        f"Use displayed actor IDs and inclusive keyframe indices 0 through {len(frames) - 1}. "
        "Return [] if none of the listed activities is visible."
    )
    return prompt, paths
