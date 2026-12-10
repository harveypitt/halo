"""Modal runner for Nemotron 3.5 Lightning Stage 2b (MEVA + exhaustive VisDrone-DET + COCO replay).

Builds `/mnt/halo/nemotron-stage2b-v1` combining:
  - All 9,001 MEVA `meva-zoom-v2/train` rows
  - 6,000 exhaustive overhead VisDrone-DET (`shijli/visdrone2019-det`) rows using the exact
    canonical MEVA review & 2-turn zoom-search prompts and crop geometry:
      * 2,200 `visdrone_keep` (IoU >= 0.78 -> keep, curing fix_box over-triggering)
      * 1,400 `visdrone_fix_box` (0.22 <= IoU <= 0.62 -> exact 0-1000 fix_box)
      *   900 `visdrone_remove` (hard background boxes avoiding ignored regions)
      *   900 `visdrone_zoom_add` (2-turn zoom tool on hidden exhaustive objects)
      *   600 `visdrone_zoom_empty_add` (2-turn zoom tool -> [] when all objects boxed)
  - 1,000 Stage-1 COCO replay rows

Then trains from Stage 2 (`checkpoint-658`) with unfrozen `vision_model` + `multi_modal_projector`
+ `vision_final_layernorm` + `language_model` LoRA at a gentler cosine LR (`3e-5`) via unmodified
`whitehalo==1.3.0`.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import modal

VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
MEVA_DIR = ROOT / "meva-zoom-v2"
STAGE1_DIR = ROOT / "nemotron-stage1-v1"
DATASET_DIR = ROOT / "nemotron-stage2b-v1"
CONFIG_PATH = Path("/root/nemotron-stage2b.yaml")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

COORDINATES = "Use integer XYXY coordinates from 0 to 1000 relative to the full frame, not the zoom."
ZOOM_TOOLS_JSON = json.dumps(
    [
        {
            "type": "function",
            "function": {
                "name": "zoom",
                "description": (
                    "Inspect a crop of the full frame at higher resolution. "
                    "Coordinates use full-frame 0 to 1000 XYXY."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "x1": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "y1": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "x2": {"type": "integer", "minimum": 0, "maximum": 1000},
                        "y2": {"type": "integer", "minimum": 0, "maximum": 1000},
                    },
                    "required": ["x1", "y1", "x2", "y2"],
                },
            },
        }
    ]
)

# VisDrone2019-DET class IDs -> MEVA 3-class taxonomy
# 0: ignored regions, 1: pedestrian, 2: people, 3: bicycle, 4: car, 5: van,
# 6: truck, 7: tricycle, 8: awning-tricycle, 9: bus, 10: motor, 11: others
VISDRONE_TO_MEVA = {
    1: "person",
    2: "person",
    3: "bike",
    4: "vehicle",
    5: "vehicle",
    6: "vehicle",
    7: "vehicle",
    8: "vehicle",
    9: "vehicle",
    10: "bike",
}

app = modal.App("nemotron-stage2b-visdrone-sft")
volume = modal.Volume.from_name(VOLUME_NAME)

image = (
    modal.Image.from_registry(IMAGE, add_python=None)
    .entrypoint([])
    .add_local_file(
        Path(__file__).with_name("nemotron_stage2b.yaml"),
        str(CONFIG_PATH),
    )
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _quantize(box: list[float]) -> list[int]:
    return [max(0, min(1000, round(v * 1000))) for v in box]


def _box_iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ba - inter)


def _overlaps(a: list[float], b: list[float]) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _window(boxes: list[list[float]], *, margin: float, minimum: float = 0.0) -> list[float]:
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[2] for box in boxes)
    bottom = max(box[3] for box in boxes)
    width = max(right - left, minimum)
    height = max(bottom - top, minimum)
    cx = (left + right) / 2
    cy = (top + bottom) / 2
    hw = width * (0.5 + margin)
    hh = height * (0.5 + margin)
    return [_clamp01(cx - hw), _clamp01(cy - hh), _clamp01(cx + hw), _clamp01(cy + hh)]


def _pixel_window(bounds: list[float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    x0 = max(0, min(w - 1, int(bounds[0] * w)))
    y0 = max(0, min(h - 1, int(bounds[1] * h)))
    x1 = max(x0 + 1, min(w, int(bounds[2] * w)))
    y1 = max(y0 + 1, min(h, int(bounds[3] * h)))
    return (x0, y0, x1, y1)


def _local_box(box: list[float], window: list[float]) -> list[float]:
    w = max(window[2] - window[0], 1e-6)
    h = max(window[3] - window[1], 1e-6)
    return [
        _clamp01((box[0] - window[0]) / w),
        _clamp01((box[1] - window[1]) / h),
        _clamp01((box[2] - window[0]) / w),
        _clamp01((box[3] - window[1]) / h),
    ]


def _pixels(box: list[float], size: tuple[int, int]) -> list[int]:
    w, h = size
    return [
        max(0, min(w - 1, round(box[0] * w))),
        max(0, min(h - 1, round(box[1] * h))),
        max(0, min(w - 1, round(box[2] * w))),
        max(0, min(h - 1, round(box[3] * h))),
    ]


def _encode_jpeg_uri(img, *, max_side: int | None = None, quality: int = 90) -> str:
    from PIL import Image

    out = img.convert("RGB")
    if max_side and max(out.size) > max_side:
        out = out.copy()
        out.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _draw_boxes(img, boxes: list[tuple[str, list[float]]], *, outline: str = "lime", labels: bool = False):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    for idx, (_, box) in enumerate(boxes, 1):
        coords = _pixels(box, img.size)
        if coords[2] <= coords[0]:
            coords[2] = min(img.size[0] - 1, coords[0] + 1)
        if coords[3] <= coords[1]:
            coords[3] = min(img.size[1] - 1, coords[1] + 1)
        draw.rectangle(coords, outline=outline, width=2)
        if labels:
            draw.text((coords[0], coords[1]), str(idx), fill="white", stroke_width=1, stroke_fill="black")
    return img


def _zoom_crop(source, region: tuple[int, int, int, int], minimum: int):
    from PIL import Image

    crop = source.crop(region)
    scale = max(1.0, minimum / max(crop.size))
    if scale > 1.0:
        crop = crop.resize(tuple(max(1, round(n * scale)) for n in crop.size), Image.Resampling.LANCZOS)
    return crop


def _normalize_row(row: dict, *, default_source: str) -> dict:
    conv = row["conversation"]
    if not isinstance(conv, str):
        conv = json.dumps(conv)
    tools = row.get("tools", "[]")
    if tools is None:
        tools = "[]"
    elif not isinstance(tools, str):
        tools = json.dumps(tools)
    meta = row.get("metadata") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    task = str(meta.get("task") or meta.get("type") or meta.get("row_type") or "unknown")
    source = str(meta.get("source") or default_source)
    return {
        "conversation": conv,
        "tools": tools,
        "metadata": {"task": task, "source": source},
    }


def _make_row(conv: list[dict], *, tools: str = "[]", task: str, source: str = "shijli/visdrone2019-det") -> dict:
    return {
        "conversation": json.dumps(conv),
        "tools": tools,
        "metadata": {"task": task, "source": source},
    }


def _parse_visdrone_objects(ex: dict) -> tuple[list[tuple[str, list[float], int]], list[list[float]]]:
    """Return (valid_objs, ignored_boxes) where valid_objs is [(cls, norm_xyxy, occlusion)]."""
    w = max(1, int(ex["width"]))
    h = max(1, int(ex["height"]))
    objs = ex["objects"]
    bboxes = objs["bbox"]
    cats = objs["category"]
    occs = objs.get("occlusion") or [0] * len(bboxes)

    valid: list[tuple[str, list[float], int]] = []
    ignored: list[list[float]] = []
    for bb, cat, occ in zip(bboxes, cats, occs):
        x, y, bw, bh = bb
        if bw <= 2 or bh <= 2:
            continue
        box = [_clamp01(x / w), _clamp01(y / h), _clamp01((x + bw) / w), _clamp01((y + bh) / h)]
        if box[2] - box[0] < 0.008 or box[3] - box[1] < 0.008:
            continue
        if int(cat) == 0:
            ignored.append(box)
            continue
        cls = VISDRONE_TO_MEVA.get(int(cat))
        if cls is None:
            continue
        valid.append((cls, box, int(occ)))
    return valid, ignored


def _build_visdrone_review_row(
    source,
    valid_objs: list[tuple[str, list[float], int]],
    ignored: list[list[float]],
    rng: random.Random,
    mode: str,
) -> dict | None:
    from PIL import Image

    clean_objs = [(c, b) for c, b, occ in valid_objs if occ <= 1 and (b[2] - b[0]) >= 0.015 and (b[3] - b[1]) >= 0.015]
    if not clean_objs:
        return None
    all_boxes = [b for _, b, _ in valid_objs] + ignored

    frame = rng.choice([0, 1, 2, 3, 4, 5, 6, 7])
    track_id = f"t{rng.randint(1, 40)}"

    if mode == "keep":
        cls, gt_box = rng.choice(clean_objs)
        bw, bh = gt_box[2] - gt_box[0], gt_box[3] - gt_box[1]
        if rng.random() < 0.35:
            prop = gt_box
        else:
            # Tiny jitter with IoU >= 0.78 -> MUST keep!
            prop = gt_box
            for _ in range(8):
                dx = rng.uniform(-0.06, 0.06) * bw
                dy = rng.uniform(-0.06, 0.06) * bh
                sw = rng.uniform(0.92, 1.08)
                sh = rng.uniform(0.92, 1.08)
                cx, cy = (gt_box[0] + gt_box[2]) / 2 + dx, (gt_box[1] + gt_box[3]) / 2 + dy
                cand = [_clamp01(cx - bw * sw / 2), _clamp01(cy - bh * sh / 2), _clamp01(cx + bw * sw / 2), _clamp01(cy + bh * sh / 2)]
                if cand[2] > cand[0] and cand[3] > cand[1] and _box_iou(cand, gt_box) >= 0.78:
                    prop = cand
                    break
        answer = {"decision": "keep"}
    elif mode == "fix_box":
        cls, gt_box = rng.choice(clean_objs)
        bw, bh = gt_box[2] - gt_box[0], gt_box[3] - gt_box[1]
        prop = None
        for _ in range(16):
            dx = rng.uniform(-0.40, 0.40) * bw
            dy = rng.uniform(-0.40, 0.40) * bh
            sw = rng.uniform(0.55, 1.55)
            sh = rng.uniform(0.55, 1.55)
            cx, cy = (gt_box[0] + gt_box[2]) / 2 + dx, (gt_box[1] + gt_box[3]) / 2 + dy
            cand = [_clamp01(cx - bw * sw / 2), _clamp01(cy - bh * sh / 2), _clamp01(cx + bw * sw / 2), _clamp01(cy + bh * sh / 2)]
            if cand[2] - cand[0] >= 0.012 and cand[3] - cand[1] >= 0.012 and 0.22 <= _box_iou(cand, gt_box) <= 0.62:
                prop = cand
                break
        if prop is None:
            return None
        answer = {"decision": "fix_box", "frame": frame, "box": _quantize(gt_box)}
    elif mode == "remove":
        cls = rng.choice(["person", "vehicle", "vehicle", "bike"])
        prop = None
        for _ in range(25):
            bw = rng.uniform(0.02, 0.14)
            bh = rng.uniform(0.02, 0.14)
            x0 = rng.uniform(0.0, 1.0 - bw)
            y0 = rng.uniform(0.0, 1.0 - bh)
            cand = [x0, y0, x0 + bw, y0 + bh]
            if all(_box_iou(cand, b) < 0.02 for b in all_boxes):
                prop = cand
                break
        if prop is None:
            return None
        answer = {"decision": "remove"}
    else:
        return None

    bounds = _window([prop], margin=1.0)
    region = _pixel_window(bounds, source.size)
    actual = [region[0] / source.size[0], region[1] / source.size[1], region[2] / source.size[0], region[3] / source.size[1]]

    full = source.copy()
    full.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    _draw_boxes(full, [("", prop)], outline="lime", labels=False)

    zoom = _zoom_crop(source, region, 448)
    _draw_boxes(zoom, [("", _local_box(prop, actual))], outline="lime", labels=False)

    boxes_map = {frame: _quantize(prop)}
    prompt = (
        f"Review {track_id}, proposed class {cls}. Image 1 shows full keyframe {frame} "
        "with the proposal outlined. Image 2 zooms into the same scene and proposal. "
        f"Current full-frame XYXY boxes by keyframe: {json.dumps(boxes_map)}. Judge the proposal on the shown keyframe. "
        'Return JSON only: {"decision":"keep"} if the box is adequate, '
        '{"decision":"remove"} if no part of a person, vehicle (including a parked car), or bike is inside the box, '
        f'or {{"decision":"fix_box","frame":{frame},"box":[xmin,ymin,xmax,ymax]}} if the box needs correcting. '
        f"Box the whole visible object on the full frame. {COORDINATES}"
    )

    conv = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image", "image": _encode_jpeg_uri(full)},
                {"type": "image", "image": _encode_jpeg_uri(zoom, max_side=640)},
            ],
        },
        {"role": "assistant", "content": json.dumps(answer)},
    ]
    return _make_row(conv, task=f"visdrone_{mode}")


def _build_visdrone_zoom_row(
    source,
    valid_objs: list[tuple[str, list[float], int]],
    ignored: list[list[float]],
    rng: random.Random,
    *,
    empty: bool,
) -> dict | None:
    from PIL import Image

    # Choose one of the 4 standard 2x2 overlapping tiles
    tiles = [
        [0.0, 0.0, 0.575, 0.575],
        [0.425, 0.0, 1.0, 0.575],
        [0.0, 0.425, 0.575, 1.0],
        [0.425, 0.425, 1.0, 1.0],
    ]
    tile = rng.choice(tiles)

    # Filter objects inside tile
    all_objs = [(c, b, occ) for c, b, occ in valid_objs]
    in_tile_clean = [
        (i, c, b)
        for i, (c, b, occ) in enumerate(all_objs)
        if occ <= 1
        and (b[2] - b[0]) >= 0.016
        and (b[3] - b[1]) >= 0.016
        and b[0] >= tile[0]
        and b[1] >= tile[1]
        and b[2] <= tile[2]
        and b[3] <= tile[3]
    ]

    if empty:
        # Show ALL GT objects as existing proposals; zoom into a sub-region of tile -> return []
        # Skip if tile overlaps large ignored regions (which might contain unlabelled people/cars)
        if any(_box_iou(tile, ig) > 0.05 for ig in ignored):
            return None
        existing = [(c, b) for c, b, _ in all_objs]
        # Pick a zoom crop inside tile (either around an existing object or random sub-window)
        if in_tile_clean and rng.random() < 0.7:
            _, _, anchor = rng.choice(in_tile_clean)
            zoom_bounds = _window([anchor], margin=1.5, minimum=0.18)
        else:
            zw = rng.uniform(0.24, 0.42)
            zh = rng.uniform(0.24, 0.42)
            zx = rng.uniform(tile[0], max(tile[0], tile[2] - zw))
            zy = rng.uniform(tile[1], max(tile[1], tile[3] - zh))
            zoom_bounds = [_clamp01(zx), _clamp01(zy), _clamp01(zx + zw), _clamp01(zy + zh)]
        targets: list[dict] = []
        task = "visdrone_zoom_empty_add"
    else:
        if not in_tile_clean:
            return None
        # Pick 1-3 clean objects inside the tile to hide
        anchor_idx, _, anchor_box = rng.choice(in_tile_clean)
        zoom_bounds = _window([anchor_box], margin=1.4, minimum=0.20)
        # Find clean objects fully inside zoom_bounds
        in_zoom = [
            (i, c, b)
            for i, c, b in in_tile_clean
            if b[0] >= zoom_bounds[0] and b[1] >= zoom_bounds[1] and b[2] <= zoom_bounds[2] and b[3] <= zoom_bounds[3]
        ]
        if not in_zoom:
            return None
        k = min(len(in_zoom), rng.choice([1, 1, 2, 3]))
        hidden = rng.sample(in_zoom, k)
        hidden_ids = {i for i, _, _ in hidden}
        existing = [(c, b) for i, (c, b, _) in enumerate(all_objs) if i not in hidden_ids]
        targets = [{"decision": "add", "class": c, "box": _quantize(b)} for _, c, b in hidden]
        task = "visdrone_zoom_add"

    full = source.copy()
    full.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    _draw_boxes(full, existing, outline="lime", labels=False)
    _draw_boxes(full, [("", tile)], outline="cyan", labels=False)

    region = _pixel_window(zoom_bounds, source.size)
    actual = [region[0] / source.size[0], region[1] / source.size[1], region[2] / source.size[0], region[3] / source.size[1]]
    visible = [(cls, box) for cls, box in existing if _overlaps(box, actual)]
    zoom = _zoom_crop(source, region, 896)
    _draw_boxes(zoom, [(cls, _local_box(box, actual)) for cls, box in visible], outline="lime", labels=True)
    numbered = [[idx, cls, _quantize(box)] for idx, (cls, box) in enumerate(visible, 1)]
    zq = _quantize(zoom_bounds)

    prompt1 = (
        "Green boxes are existing proposals. Look for unboxed people, vehicles (including parked cars), "
        "and bikes in the cyan search window. Call zoom once to inspect a promising area. "
        "The crop can cross the outline to see complete objects. "
        'Return only a JSON list of {"decision":"add","class":"person|vehicle|bike","box":[x1,y1,x2,y2]}. '
        f"{COORDINATES} Return [] if nothing is missing."
    )
    tool_text = (
        f"Crop XYXY in source-frame pixels: {json.dumps(list(region))}. "
        f"Numbered proposals [number, class, full-frame XYXY]: {json.dumps(numbered)}"
    )

    conv = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt1},
                {"type": "image", "image": _encode_jpeg_uri(full)},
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
                {"type": "text", "text": tool_text},
                {"type": "image", "image": _encode_jpeg_uri(zoom, max_side=896)},
            ],
        },
        {"role": "assistant", "content": json.dumps(targets)},
    ]
    return _make_row(conv, tools=ZOOM_TOOLS_JSON, task=task)


@app.function(
    image=image,
    volumes={str(ROOT): volume},
    secrets=[modal.Secret.from_dict({"HF_HOME": "/mnt/halo/hf"})],
    cpu=8,
    memory=32768,
    timeout=2400,
)
def build_data(force: bool = False, coco_replay: int = 1000, val_limit: int = 256):
    from datasets import Dataset, DatasetDict, Features, Value, load_dataset, load_from_disk
    from transformers import AutoProcessor

    summary_path = DATASET_DIR / "stage2b-summary.json"
    if summary_path.exists() and not force:
        return json.loads(summary_path.read_text())

    started = monotonic()
    rng = random.Random(27)

    # 1. All MEVA zoom-v2 train rows
    meva = load_from_disk(str(MEVA_DIR))
    meva_train_rows = [_normalize_row(meva["train"][i], default_source="meva-zoom-v2") for i in range(len(meva["train"]))]
    print(f"Loaded {len(meva_train_rows)} MEVA train rows", flush=True)

    # 2. Exhaustive VisDrone-DET overhead rows (train split only!)
    print("Loading shijli/visdrone2019-det (detection, train)...", flush=True)
    vd = load_dataset("shijli/visdrone2019-det", "detection", split="train")
    print(f"Loaded VisDrone-DET train: {len(vd)} images", flush=True)

    quotas = {
        "keep": 2200,
        "fix_box": 1400,
        "remove": 900,
        "zoom_add": 900,
        "zoom_empty_add": 600,
    }
    vd_rows: list[dict] = []
    vd_counts: Counter[str] = Counter()
    idxs = list(range(len(vd)))

    for mode, target_n in quotas.items():
        rng.shuffle(idxs)
        attempts = 0
        for pass_i in range(3):
            if vd_counts[mode] >= target_n:
                break
            rng.shuffle(idxs)
            for idx in idxs:
                if vd_counts[mode] >= target_n:
                    break
                attempts += 1
                ex = vd[idx]
                valid_objs, ignored = _parse_visdrone_objects(ex)
                if not valid_objs:
                    continue
                img = ex["image"]
                if mode in ("keep", "fix_box", "remove"):
                    row = _build_visdrone_review_row(img, valid_objs, ignored, rng, mode)
                elif mode == "zoom_add":
                    row = _build_visdrone_zoom_row(img, valid_objs, ignored, rng, empty=False)
                else:
                    row = _build_visdrone_zoom_row(img, valid_objs, ignored, rng, empty=True)
                if row is not None:
                    vd_rows.append(row)
                    vd_counts[mode] += 1
        print(f"  VisDrone {mode}: built {vd_counts[mode]}/{target_n} (attempts={attempts})", flush=True)

    # 3. Sample COCO replay rows from Stage 1
    stage1_train = load_from_disk(str(STAGE1_DIR))["train"]
    coco_indices = [
        i
        for i in range(len(stage1_train))
        if str((stage1_train[i].get("metadata") or {}).get("task", "")).startswith("coco_")
    ]
    rng.shuffle(coco_indices)
    chosen_coco = coco_indices[: min(coco_replay, len(coco_indices))]
    coco_rows = [_normalize_row(stage1_train[i], default_source="coco-replay") for i in chosen_coco]
    print(f"Loaded {len(coco_rows)} COCO replay rows", flush=True)

    train_rows = meva_train_rows + vd_rows + coco_rows
    rng.shuffle(train_rows)

    # 4. Stratified MEVA validation subset
    by_task: dict[str, list[int]] = defaultdict(list)
    meva_val = meva["validation"]
    for i in range(len(meva_val)):
        meta = meva_val[i].get("metadata") or {}
        task = str(meta.get("task") or meta.get("type") or meta.get("row_type") or "unknown")
        by_task[task].append(i)
    val_indices: list[int] = []
    per_bucket = max(1, val_limit // max(1, len(by_task)))
    for task, bucket in sorted(by_task.items()):
        rng.shuffle(bucket)
        val_indices.extend(bucket[:per_bucket])
    rng.shuffle(val_indices)
    val_indices = val_indices[:val_limit]
    val_rows = [_normalize_row(meva_val[i], default_source="meva-zoom-v2") for i in val_indices]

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
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(DATASET_DIR))

    # Sanity-check chat template rendering on a visdrone_zoom_add row
    proc = AutoProcessor.from_pretrained("/mnt/halo/nemotron-stage2-v1-ckpt/checkpoint-658", trust_remote_code=False)
    sample_zoom = next(r for r in vd_rows if r["metadata"]["task"] == "visdrone_zoom_add")
    rendered = proc.apply_chat_template(
        json.loads(sample_zoom["conversation"]),
        tools=json.loads(sample_zoom["tools"]),
        tokenize=False,
        enable_thinking=False,
    )
    assert "<function=zoom>" in rendered and rendered.count("<image>") == 2, "Zoom template check failed"

    summary = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "task_counts": dict(Counter(r["metadata"]["task"] for r in train_rows)),
        "source_counts": dict(Counter(r["metadata"]["source"] for r in train_rows)),
        "visdrone_counts": dict(vd_counts),
        "wall_seconds": round(monotonic() - started, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


@app.function(
    image=image,
    gpu="H200:4",
    volumes={str(ROOT): volume},
    cpu=32,
    memory=262144,
    timeout=7200,
)
def train_stage2b():
    import subprocess

    started = monotonic()
    os.chdir("/workspace")
    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "/workspace/scripts/training/sft.py",
        str(CONFIG_PATH),
    ]
    env = dict(os.environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"
    proc = subprocess.run(cmd, env=env, check=False)
    volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"Stage 2b halo sft failed with exit code {proc.returncode}")
    ckpts = sorted((ROOT / "nemotron-stage2b-v1-ckpt").glob("checkpoint-*"))
    return {
        "returncode": proc.returncode,
        "wall_seconds": round(monotonic() - started, 1),
        "checkpoints": [str(p) for p in ckpts],
    }


@app.local_entrypoint()
def main(build_only: bool = False, force_build: bool = False):
    print("Building Stage 2b dataset (MEVA + VisDrone-DET + COCO replay)...", flush=True)
    summary = build_data.remote(force=force_build)
    print("Dataset summary:", json.dumps(summary, indent=2), flush=True)
    if build_only:
        return
    print("Launching Stage 2b whitehalo SFT on H200:4...", flush=True)
    res = train_stage2b.remote()
    print("Stage 2b training result:", json.dumps(res, indent=2), flush=True)
