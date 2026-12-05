"""Build the MEVA-free Stage 1 projector-alignment dataset for Nemotron 3.5 Lightning.

Public Hugging Face sources only (zero customer or MEVA data):
- 40% COCO 2017 (`detection-datasets/coco`):
    * Synthetic 2-turn `zoom` tool-use add / empty_add rows (exact `meva-zoom-v2` schema)
    * Synthetic 2-image `keep` / `fix_box` / `remove` rows (exact `meva-zoom-v2` schema)
    * Direct single-image `0-1000` XYXY multi-object grounding
- 25% Grounded OCR (`docling-project/DocLayNet-v1.1`):
    * Dense `0-1000` XYXY text-line localization + transcription
    * Region-read (`box` -> text) and layout-region detection
- 35% General VQA & spatial reasoning (`HuggingFaceM4/the_cauldron`):
    * `aokvqa`, `textvqa`, `tallyqa`, `docvqa`, `localized_narratives`, `chartqa`, `vsr`

Output is a Hugging Face `DatasetDict` (`train`, `validation`) with columns
`conversation`, `tools`, `metadata` matching Halo's VLM SFT schema.
"""

from __future__ import annotations

import base64
import io
import json
import random
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, Features, Value, load_dataset
from PIL import Image, ImageDraw

SEED = 27
MAX_IMAGE_SIDE = 1024
JPEG_QUALITY = 88

# Exact zoom tool schema from meva-zoom-v2 for full Stage 1 -> Stage 2 parity.
ZOOM_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "zoom",
            "description": "Inspect one region of the source frame at higher resolution. Use full-frame XYXY, 0 to 1000.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x1": {"type": "integer", "minimum": 0, "maximum": 1000},
                    "y1": {"type": "integer", "minimum": 0, "maximum": 1000},
                    "x2": {"type": "integer", "minimum": 0, "maximum": 1000},
                    "y2": {"type": "integer", "minimum": 0, "maximum": 1000},
                },
                "required": ["x1", "y1", "x2", "y2"],
                "additionalProperties": False,
            },
        },
    }
]
ZOOM_TOOLS_JSON = json.dumps(ZOOM_TOOLS)
EMPTY_TOOLS_JSON = "[]"

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

COCO_TO_MEVA = {
    "person": "person",
    "car": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "train": "vehicle",
    "bicycle": "bike",
    "motorcycle": "bike",
}

DOCLAYNET_CATS = {
    1: "Caption",
    2: "Footnote",
    3: "Formula",
    4: "List-item",
    5: "Page-footer",
    6: "Page-header",
    7: "Picture",
    8: "Section-header",
    9: "Table",
    10: "Text",
    11: "Title",
}

CAULDRON_CONFIGS = [
    "aokvqa",
    "textvqa",
    "tallyqa",
    "docvqa",
    "localized_narratives",
    "chartqa",
    "vsr",
]


def encode_jpeg_uri(img: Image.Image, max_side: int = MAX_IMAGE_SIDE) -> str:
    rgb = img.convert("RGB")
    if max(rgb.size) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=JPEG_QUALITY)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def norm_to_q1000(box: list[float]) -> list[int]:
    x1, y1, x2, y2 = [max(0, min(1000, round(v * 1000))) for v in box]
    if x2 <= x1:
        x2 = min(1000, x1 + 1)
    if y2 <= y1:
        y2 = min(1000, y1 + 1)
    return [x1, y1, x2, y2]


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, area_a + area_b - inter)


def draw_boxes(
    img: Image.Image,
    boxes: list[tuple[list[float], str, str | None]],
    width: int = 3,
) -> Image.Image:
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    for box, color, label in boxes:
        coords = [
            max(0, min(w - 1, round(box[0] * w))),
            max(0, min(h - 1, round(box[1] * h))),
            max(0, min(w - 1, round(box[2] * w))),
            max(0, min(h - 1, round(box[3] * h))),
        ]
        if coords[2] <= coords[0] or coords[3] <= coords[1]:
            continue
        draw.rectangle(coords, outline=color, width=width)
        if label:
            draw.text((coords[0] + 2, coords[1] + 2), label, fill="white", stroke_width=1, stroke_fill="black")
    return out


def crop_and_upscale(img: Image.Image, bounds: list[float], min_side: int = 448) -> tuple[Image.Image, list[int]]:
    w, h = img.size
    x1 = max(0, min(w - 2, int(bounds[0] * w)))
    y1 = max(0, min(h - 2, int(bounds[1] * h)))
    x2 = max(x1 + 2, min(w, int(bounds[2] * w)))
    y2 = max(y1 + 2, min(h, int(bounds[3] * h)))
    crop = img.convert("RGB").crop((x1, y1, x2, y2))
    scale = max(1.0, min_side / max(1, max(crop.size)))
    if scale > 1.0:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.LANCZOS)
    return crop, [x1, y1, x2, y2]


def expand_bounds(box: list[float], margin: float = 0.5, min_span: float = 0.28) -> list[float]:
    bw, bh = box[2] - box[0], box[3] - box[1]
    dx = max(bw * margin, (min_span - bw) / 2)
    dy = max(bh * margin, (min_span - bh) / 2)
    return [max(0.0, box[0] - dx), max(0.0, box[1] - dy), min(1.0, box[2] + dx), min(1.0, box[3] + dy)]


def local_box(box: list[float], bounds: list[float]) -> list[float]:
    bx1, by1, bx2, by2 = bounds
    sw, sh = max(1e-6, bx2 - bx1), max(1e-6, by2 - by1)
    return [
        max(0.0, min(1.0, (box[0] - bx1) / sw)),
        max(0.0, min(1.0, (box[1] - by1) / sh)),
        max(0.0, min(1.0, (box[2] - bx1) / sw)),
        max(0.0, min(1.0, (box[3] - by1) / sh)),
    ]


def overlaps(a: list[float], b: list[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def make_row(conversation: list[dict], *, tools: str, task: str, source: str) -> dict:
    return {
        "conversation": json.dumps(conversation),
        "tools": tools,
        "metadata": {"task": task, "source": source},
    }


def _parse_coco_objects(row: dict) -> tuple[Image.Image, list[tuple[str, list[float]]]]:
    img = row["image"].convert("RGB")
    w, h = img.size
    objs = []
    for bbox, cat in zip(row["objects"]["bbox"], row["objects"]["category"], strict=True):
        if cat < 0 or cat >= len(COCO_CLASSES):
            continue
        x1, y1, x2, y2 = bbox
        # detection-datasets/coco uses pixel XYXY
        nx1, ny1 = max(0.0, min(1.0, x1 / w)), max(0.0, min(1.0, y1 / h))
        nx2, ny2 = max(0.0, min(1.0, x2 / w)), max(0.0, min(1.0, y2 / h))
        if nx2 - nx1 < 0.015 or ny2 - ny1 < 0.015:
            continue
        objs.append((COCO_CLASSES[cat], [nx1, ny1, nx2, ny2]))
    return img, objs


def build_coco_zoom_row(img: Image.Image, meva_objs: list[tuple[str, list[float]]], rng: random.Random, *, empty: bool) -> dict | None:
    if not meva_objs:
        return None
    if empty:
        # All objects are already proposed; search a window around one proposal or random region -> []
        existing = list(meva_objs)
        seed = rng.choice(meva_objs)[1]
        search = expand_bounds(seed, margin=0.45, min_span=0.35)
        zoom_bounds = expand_bounds(seed, margin=0.3, min_span=0.25)
        targets = []
        task = "coco_zoom_empty"
    else:
        # Hide 1-2 objects as missed targets, keep the rest as existing green proposals
        idx = rng.randrange(len(meva_objs))
        hidden_cls, hidden_box = meva_objs[idx]
        search = expand_bounds(hidden_box, margin=0.65, min_span=0.40)
        zoom_bounds = expand_bounds(hidden_box, margin=0.35, min_span=0.25)
        existing = []
        targets = [{"decision": "add", "class": hidden_cls, "box": norm_to_q1000(hidden_box)}]
        for j, (cls, box) in enumerate(meva_objs):
            if j == idx:
                continue
            # Randomly hide a second nearby object occasionally, else show as green proposal
            if len(targets) < 2 and overlaps(box, zoom_bounds) and rng.random() < 0.35:
                targets.append({"decision": "add", "class": cls, "box": norm_to_q1000(box)})
            else:
                existing.append((cls, box))
        task = "coco_zoom_add"

    full_ann = draw_boxes(
        img,
        [(b, "#00ff00", None) for _, b in existing] + [(search, "#00ffff", None)],
        width=2,
    )
    crop_img, crop_px = crop_and_upscale(img, zoom_bounds, min_side=512)
    visible_props = [(cls, b) for cls, b in existing if overlaps(b, zoom_bounds)]
    crop_ann = draw_boxes(
        crop_img,
        [(local_box(b, zoom_bounds), "#00ff00", str(i)) for i, (_, b) in enumerate(visible_props, 1)],
        width=2,
    )
    numbered = [[i, cls, norm_to_q1000(b)] for i, (cls, b) in enumerate(visible_props, 1)]
    zq = norm_to_q1000(zoom_bounds)

    conv = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Green boxes are existing proposals. Look for unboxed people, vehicles (including parked cars), "
                        "and bikes in the cyan search window. Call zoom once to inspect a promising area. The crop can "
                        "cross the outline to see complete objects. Return only a JSON list of "
                        '{"decision":"add","class":"person|vehicle|bike","box":[x1,y1,x2,y2]}. '
                        "Use integer XYXY coordinates from 0 to 1000 relative to the full frame, not the zoom. "
                        "Return [] if nothing is missing."
                    ),
                },
                {"type": "image", "image": encode_jpeg_uri(full_ann)},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_zoom",
                    "type": "function",
                    "function": {
                        "name": "zoom",
                        "arguments": {"x1": zq[0], "y1": zq[1], "x2": zq[2], "y2": zq[3]},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_zoom",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Crop XYXY in source-frame pixels: {json.dumps(crop_px)}. "
                        f"Numbered proposals [number, class, full-frame XYXY]: {json.dumps(numbered)}"
                    ),
                },
                {"type": "image", "image": encode_jpeg_uri(crop_ann, max_side=768)},
            ],
        },
        {"role": "assistant", "content": json.dumps(targets)},
    ]
    return make_row(conv, tools=ZOOM_TOOLS_JSON, task=task, source="detection-datasets/coco")


def build_coco_review_row(img: Image.Image, meva_objs: list[tuple[str, list[float]]], rng: random.Random, mode: str) -> dict | None:
    if not meva_objs:
        return None
    cls, gt_box = rng.choice(meva_objs)
    if mode == "keep":
        prop = gt_box
        answer = {"decision": "keep"}
    elif mode == "fix_box":
        bw, bh = gt_box[2] - gt_box[0], gt_box[3] - gt_box[1]
        # Shift/scale enough that IoU drops below 0.65 while still overlapping
        for _ in range(10):
            dx = rng.uniform(-0.35, 0.35) * bw
            dy = rng.uniform(-0.35, 0.35) * bh
            sw = rng.uniform(0.65, 1.45)
            sh = rng.uniform(0.65, 1.45)
            cx, cy = (gt_box[0] + gt_box[2]) / 2 + dx, (gt_box[1] + gt_box[3]) / 2 + dy
            cand = [
                max(0.0, cx - bw * sw / 2),
                max(0.0, cy - bh * sh / 2),
                min(1.0, cx + bw * sw / 2),
                min(1.0, cy + bh * sh / 2),
            ]
            if cand[2] - cand[0] > 0.02 and cand[3] - cand[1] > 0.02 and 0.15 <= box_iou(cand, gt_box) <= 0.65:
                prop = cand
                break
        else:
            return None
        answer = {"decision": "fix_box", "frame": 0, "box": norm_to_q1000(gt_box)}
    else:  # remove
        # Sample a background box that has zero overlap with any person/vehicle/bike
        prop = None
        for _ in range(25):
            rw, rh = rng.uniform(0.06, 0.22), rng.uniform(0.06, 0.22)
            rx, ry = rng.uniform(0.0, 1.0 - rw), rng.uniform(0.0, 1.0 - rh)
            cand = [rx, ry, rx + rw, ry + rh]
            if all(box_iou(cand, b) == 0.0 for _, b in meva_objs):
                prop = cand
                break
        if prop is None:
            return None
        answer = {"decision": "remove"}

    union_box = [
        min(prop[0], gt_box[0]) if mode == "fix_box" else prop[0],
        min(prop[1], gt_box[1]) if mode == "fix_box" else prop[1],
        max(prop[2], gt_box[2]) if mode == "fix_box" else prop[2],
        max(prop[3], gt_box[3]) if mode == "fix_box" else prop[3],
    ]
    zbounds = expand_bounds(union_box, margin=0.8, min_span=0.28)
    full_ann = draw_boxes(img, [(prop, "#ff3b30", None)], width=3)
    crop_img, _ = crop_and_upscale(img, zbounds, min_side=448)
    crop_ann = draw_boxes(crop_img, [(local_box(prop, zbounds), "#ff3b30", None)], width=3)

    conv = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Review T1, proposed class {cls}. Image 1 shows full keyframe 0 with the proposal outlined. "
                        f"Image 2 zooms into the same scene and proposal. Current full-frame XYXY boxes by keyframe: "
                        f'{{"0": {json.dumps(norm_to_q1000(prop))}}}. Judge the proposal on the shown keyframe. '
                        'Return JSON only: {"decision":"keep"} if the box is adequate, '
                        '{"decision":"remove"} if no part of a person, vehicle (including a parked car), or bike is '
                        'inside the box, or {"decision":"fix_box","frame":0,"box":[xmin,ymin,xmax,ymax]} if the box '
                        "needs correcting. Box the whole visible object on the full frame. "
                        "Use integer XYXY coordinates from 0 to 1000 relative to the full frame, not the zoom."
                    ),
                },
                {"type": "image", "image": encode_jpeg_uri(full_ann)},
                {"type": "image", "image": encode_jpeg_uri(crop_ann, max_side=640)},
            ],
        },
        {"role": "assistant", "content": json.dumps(answer)},
    ]
    return make_row(conv, tools=EMPTY_TOOLS_JSON, task=f"coco_{mode}", source="detection-datasets/coco")


def build_coco_ground_row(img: Image.Image, objs: list[tuple[str, list[float]]], rng: random.Random) -> dict | None:
    if not objs:
        return None
    # Sort top-to-bottom, left-to-right and cap at 15 objects for clean sequence length
    if rng.random() < 0.5:
        target_cls = rng.choice([c for c, _ in objs])
        selected = [(c, b) for c, b in objs if c == target_cls][:15]
        prompt = (
            f'Detect all "{target_cls}" instances in this image. '
            'Return JSON only as a list of {"class": string, "box": [x1, y1, x2, y2]} '
            "using integer XYXY coordinates from 0 to 1000."
        )
    else:
        selected = sorted(objs, key=lambda x: (round(x[1][1], 2), round(x[1][0], 2)))[:15]
        prompt = (
            "Detect the visible objects in this image. "
            'Return JSON only as a list of {"class": string, "box": [x1, y1, x2, y2]} '
            "using integer XYXY coordinates from 0 to 1000."
        )
    ans = [{"class": c, "box": norm_to_q1000(b)} for c, b in selected]
    conv = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image", "image": encode_jpeg_uri(img)},
            ],
        },
        {"role": "assistant", "content": json.dumps(ans)},
    ]
    return make_row(conv, tools=EMPTY_TOOLS_JSON, task="coco_ground", source="detection-datasets/coco")


def build_doclaynet_row(row: dict, rng: random.Random) -> dict | None:
    img = row["image"].convert("RGB")
    meta = row.get("metadata") or {}
    cw = float(meta.get("coco_width") or img.width)
    ch = float(meta.get("coco_height") or img.height)

    # Flatten non-empty text cells (XYWH in coco_width x coco_height)
    cells = []
    for group in row.get("pdf_cells") or []:
        for cell in group or []:
            txt = (cell.get("text") or "").strip()
            bb = cell.get("bbox")
            if not txt or not bb or len(bb) != 4:
                continue
            x, y, w, h = bb
            if w <= 1 or h <= 1:
                continue
            nx1, ny1 = max(0.0, min(1.0, x / cw)), max(0.0, min(1.0, y / ch))
            nx2, ny2 = max(0.0, min(1.0, (x + w) / cw)), max(0.0, min(1.0, (y + h) / ch))
            if nx2 <= nx1 or ny2 <= ny1:
                continue
            cells.append((txt[:120], [nx1, ny1, nx2, ny2]))

    roll = rng.random()
    if cells and roll < 0.65:
        # Dense grounded OCR: localize + transcribe up to 18 lines
        cells.sort(key=lambda c: (round(c[1][1], 3), round(c[1][0], 3)))
        picked = cells[:18] if len(cells) <= 18 else sorted(rng.sample(cells, 18), key=lambda c: (c[1][1], c[1][0]))
        ans = [{"text": t, "box": norm_to_q1000(b)} for t, b in picked]
        prompt = (
            "Locate and transcribe the text lines in this document. "
            'Return JSON only as a list of {"text": string, "box": [x1, y1, x2, y2]} '
            "using integer XYXY coordinates from 0 to 1000."
        )
        task = "ocr_grounded_lines"
    elif cells and roll < 0.85:
        # Region-read: given 3-5 boxes in 0-1000, transcribe exact text in each box
        k = min(len(cells), rng.randint(2, 5))
        picked = rng.sample(cells, k)
        boxes = [norm_to_q1000(b) for _, b in picked]
        ans = [{"box": q, "text": t} for (_, _), q, (t, _) in zip(picked, boxes, picked, strict=True)]
        prompt = (
            f"Read the exact text inside each 0-1000 XYXY box: {json.dumps(boxes)}. "
            'Return JSON only as a list of {"box": [x1, y1, x2, y2], "text": string}.'
        )
        task = "ocr_region_read"
    else:
        # Layout region localization
        bboxes = row.get("bboxes") or []
        cats = row.get("category_id") or []
        regions = []
        for bb, cid in zip(bboxes, cats, strict=True):
            if len(bb) != 4:
                continue
            x, y, w, h = bb
            if w <= 2 or h <= 2:
                continue
            nx1, ny1 = max(0.0, min(1.0, x / cw)), max(0.0, min(1.0, y / ch))
            nx2, ny2 = max(0.0, min(1.0, (x + w) / cw)), max(0.0, min(1.0, (y + h) / ch))
            if nx2 > nx1 and ny2 > ny1:
                regions.append((DOCLAYNET_CATS.get(int(cid), "Text"), [nx1, ny1, nx2, ny2]))
        if not regions:
            return None
        regions.sort(key=lambda r: (round(r[1][1], 2), round(r[1][0], 2)))
        ans = [{"class": c, "box": norm_to_q1000(b)} for c, b in regions[:18]]
        prompt = (
            "Detect the document layout regions in this page. "
            'Return JSON only as a list of {"class": string, "box": [x1, y1, x2, y2]} '
            "using integer XYXY coordinates from 0 to 1000."
        )
        task = "ocr_layout_boxes"

    conv = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image", "image": encode_jpeg_uri(img)},
            ],
        },
        {"role": "assistant", "content": json.dumps(ans)},
    ]
    return make_row(conv, tools=EMPTY_TOOLS_JSON, task=task, source="docling-project/DocLayNet-v1.1")


def build_cauldron_row(row: dict, cfg: str, rng: random.Random) -> dict | None:
    images = row.get("images") or []
    texts = row.get("texts") or []
    if len(images) != 1 or not texts:
        return None
    pair = rng.choice(texts)
    user_txt = (pair.get("user") or "").strip()
    asst_txt = (pair.get("assistant") or "").strip()
    if not user_txt or not asst_txt:
        return None
    conv = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_txt},
                {"type": "image", "image": encode_jpeg_uri(images[0])},
            ],
        },
        {"role": "assistant", "content": asst_txt},
    ]
    return make_row(conv, tools=EMPTY_TOOLS_JSON, task=f"vqa_{cfg}", source=f"HuggingFaceM4/the_cauldron:{cfg}")


def _collect_coco(split: str, quotas: dict[str, int], rng: random.Random) -> list[dict]:
    ds = load_dataset("detection-datasets/coco", split=split, streaming=True)
    need = dict(quotas)
    rows: list[dict] = []
    for raw in ds:
        if sum(need.values()) <= 0:
            break
        img, objs = _parse_coco_objects(raw)
        if not objs:
            continue
        meva_objs = [(COCO_TO_MEVA[c], b) for c, b in objs if c in COCO_TO_MEVA]
        # Pick whichever task still needs rows and fits this image
        choices = [k for k, v in need.items() if v > 0 and (k == "ground" or meva_objs)]
        if not choices:
            continue
        weights = [need[k] for k in choices]
        kind = rng.choices(choices, weights=weights, k=1)[0]
        built = None
        if kind == "zoom_add":
            built = build_coco_zoom_row(img, meva_objs, rng, empty=False)
        elif kind == "zoom_empty":
            built = build_coco_zoom_row(img, meva_objs, rng, empty=True)
        elif kind in ("keep", "fix_box", "remove"):
            built = build_coco_review_row(img, meva_objs, rng, kind)
        elif kind == "ground":
            built = build_coco_ground_row(img, objs, rng)
        if built is not None:
            rows.append(built)
            need[kind] -= 1
    return rows


def _collect_doclaynet(split: str, count: int, rng: random.Random) -> list[dict]:
    ds = load_dataset("docling-project/DocLayNet-v1.1", split=split, streaming=True)
    rows: list[dict] = []
    for raw in ds:
        if len(rows) >= count:
            break
        built = build_doclaynet_row(raw, rng)
        if built is not None:
            rows.append(built)
    return rows


def _collect_cauldron(train_per_cfg: int, val_per_cfg: int, rng: random.Random) -> tuple[list[dict], list[dict]]:
    train_rows: list[dict] = []
    val_rows: list[dict] = []
    for cfg in CAULDRON_CONFIGS:
        ds = load_dataset("HuggingFaceM4/the_cauldron", cfg, split="train", streaming=True)
        v_buf: list[dict] = []
        t_buf: list[dict] = []
        for raw in ds:
            if len(v_buf) >= val_per_cfg and len(t_buf) >= train_per_cfg:
                break
            built = build_cauldron_row(raw, cfg, rng)
            if built is None:
                continue
            if len(v_buf) < val_per_cfg:
                v_buf.append(built)
            else:
                t_buf.append(built)
        val_rows.extend(v_buf)
        train_rows.extend(t_buf)
    return train_rows, val_rows


def build_stage1_dataset(output_dir: Path, *, scale: float = 1.0, seed: int = SEED) -> dict:
    rng = random.Random(seed)
    coco_train_quotas = {
        "zoom_add": max(1, round(2100 * scale)),
        "zoom_empty": max(1, round(1400 * scale)),
        "fix_box": max(1, round(1000 * scale)),
        "keep": max(1, round(650 * scale)),
        "remove": max(1, round(650 * scale)),
        "ground": max(1, round(3000 * scale)),
    }
    coco_val_quotas = {
        "zoom_add": 18,
        "zoom_empty": 14,
        "fix_box": 10,
        "keep": 7,
        "remove": 7,
        "ground": 24,
    }
    ocr_train_n = max(1, round(5500 * scale))
    ocr_val_n = 50
    cauldron_train_per_cfg = max(1, round(1100 * scale))
    cauldron_val_per_cfg = 10

    print("[stage1-data] Collecting COCO train & val...", flush=True)
    coco_train = _collect_coco("train", coco_train_quotas, rng)
    coco_val = _collect_coco("val", coco_val_quotas, rng)

    print("[stage1-data] Collecting DocLayNet grounded OCR train & val...", flush=True)
    ocr_train = _collect_doclaynet("train", ocr_train_n, rng)
    ocr_val = _collect_doclaynet("val", ocr_val_n, rng)

    print("[stage1-data] Collecting the_cauldron VQA train & val...", flush=True)
    vqa_train, vqa_val = _collect_cauldron(cauldron_train_per_cfg, cauldron_val_per_cfg, rng)

    train_rows = coco_train + ocr_train + vqa_train
    val_rows = coco_val + ocr_val + vqa_val
    rng.shuffle(train_rows)

    features = Features(
        {
            "conversation": Value("large_string"),
            "tools": Value("large_string"),
            "metadata": {"task": Value("string"), "source": Value("string")},
        }
    )

    def _gen_train():
        yield from train_rows

    def _gen_val():
        yield from val_rows

    ds_dict = DatasetDict(
        {
            "train": Dataset.from_generator(_gen_train, features=features, writer_batch_size=250),
            "validation": Dataset.from_generator(_gen_val, features=features, writer_batch_size=100),
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(output_dir), max_shard_size="250MB")

    summary = {
        "output_dir": str(output_dir),
        "seed": seed,
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "train_by_task": dict(Counter(r["metadata"]["task"] for r in train_rows)),
        "val_by_task": dict(Counter(r["metadata"]["task"] for r in val_rows)),
    }
    (output_dir / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
