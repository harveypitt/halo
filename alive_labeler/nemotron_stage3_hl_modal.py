"""Nemotron 3.5 Lightning Stage 3b: Exhaustive VAL_80 CCTV hard-FP calibration + VisDrone replay.

Builds /mnt/halo/nemotron-stage3-hl-v1 from ONLY the 4 VAL_80 cameras
(G340, G421, G479, G638 — 12 clips, 80 exhaustively hand-labelled frames)
plus exhaustive VisDrone replay from Stage 2b (zero noisy MEVA remove rows,
zero overlap with the 6 held-out TEST_116 cameras: G301, G326, G330, G331, G424, G506).

Trains unmodified whitehalo==1.3.0 scripts/training/sft.py from Stage 2b
checkpoint-501 with frozen C-RADIO vision_model and trainable projector + LLM LoRA.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import random
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-nemotron-stage3-hl"
VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
HL_ROOT = ROOT / "hand-labelled-meva-v1"
STAGE2B_DS = ROOT / "nemotron-stage2b-v1"
STAGE2B_CKPT = ROOT / "nemotron-stage2b-v1-ckpt" / "checkpoint-501"
STAGE3_HL_DS = ROOT / "nemotron-stage3-hl-v1"
STAGE3_HL_CKPT = ROOT / "nemotron-stage3-hl-v1-ckpt"
STAGE3_HL_BAL_DS = ROOT / "nemotron-stage3-hl-bal-v1"
STAGE3_HL_BAL_CKPT = ROOT / "nemotron-stage3-hl-bal-v1-ckpt"
CONFIG_PATH = Path("/root/nemotron_stage3_hl.yaml")
BAL_CONFIG_PATH = Path("/root/nemotron_stage3_hl_bal.yaml")
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

VAL_CAMERAS = frozenset({"G340", "G421", "G479", "G638"})
TEST_CAMERAS = frozenset({"G301", "G326", "G330", "G331", "G424", "G506"})
COORDINATES = "Use integer XYXY coordinates from 0 to 1000 relative to the full frame, not the zoom."

CAT_TO_CLS = {
    "person": "person",
    "pedestrian": "person",
    "vehicle": "vehicle",
    "car": "vehicle",
    "truck": "vehicle",
    "bus": "vehicle",
    "van": "vehicle",
    "bike": "bike",
    "bicycle": "bike",
    "motorcycle": "bike",
}

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)

data_image = (
    modal.Image.from_registry(HALO_IMAGE, add_python=None)
    .entrypoint([])
)

train_image = (
    modal.Image.from_registry(HALO_IMAGE, add_python=None)
    .entrypoint([])
    .add_local_file(
        str(Path(__file__).with_name("nemotron_stage3_hl.yaml")),
        remote_path=str(CONFIG_PATH),
    )
    .add_local_file(
        str(Path(__file__).with_name("nemotron_stage3_hl_bal.yaml")),
        remote_path=str(BAL_CONFIG_PATH),
    )
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def _quantize(box: list[float]) -> list[int]:
    return [round(v * 1000) for v in box]


def _box_iou(a: list[float], b: list[float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    iw = max(0.0, x1 - x0)
    ih = max(0.0, y1 - y0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, ua + ub - inter)


def _union(boxes: list[list[float]]) -> list[float]:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def _window(boxes: list[list[float]], *, margin: float, minimum: float = 0.0) -> list[float]:
    x, y, r, b = _union(boxes)
    dx = max((r - x) * margin, (minimum - (r - x)) / 2)
    dy = max((b - y) * margin, (minimum - (b - y)) / 2)
    return [max(0.0, x - dx), max(0.0, y - dy), min(1.0, r + dx), min(1.0, b + dy)]


def _pixel_window(bounds: list[float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    w, h = size
    x1 = max(0, min(w - 1, math.floor(bounds[0] * w)))
    y1 = max(0, min(h - 1, math.floor(bounds[1] * h)))
    x2 = max(x1 + 1, min(w, math.ceil(bounds[2] * w)))
    y2 = max(y1 + 1, min(h, math.ceil(bounds[3] * h)))
    return (x1, y1, x2, y2)


def _local_box(box: list[float], bounds: list[float]) -> list[float]:
    x, y, r, b = bounds
    span_x = max(1e-6, r - x)
    span_y = max(1e-6, b - y)
    return [
        min(1.0, max(0.0, (box[0] - x) / span_x)),
        min(1.0, max(0.0, (box[1] - y) / span_y)),
        min(1.0, max(0.0, (box[2] - x) / span_x)),
        min(1.0, max(0.0, (box[3] - y) / span_y)),
    ]


def _pixels(box: list[float], size: tuple[int, int]) -> list[int]:
    w, h = size
    return [
        max(0, min(w - 1, round(box[0] * w))),
        max(0, min(h - 1, round(box[1] * h))),
        max(0, min(w - 1, round(box[2] * w))),
        max(0, min(h - 1, round(box[3] * h))),
    ]


def _draw_boxes(img, boxes: list[tuple[str, list[float]]], *, outline: str = "lime"):
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    for _, box in boxes:
        coords = _pixels(box, img.size)
        if coords[2] <= coords[0]:
            coords[2] = min(img.size[0] - 1, coords[0] + 1)
        if coords[3] <= coords[1]:
            coords[3] = min(img.size[1] - 1, coords[1] + 1)
        draw.rectangle(coords, outline=outline, width=2)
    return img


def _zoom_crop(source, region: tuple[int, int, int, int], minimum: int):
    from PIL import Image

    crop = source.crop(region)
    scale = max(1.0, minimum / max(crop.size))
    if scale > 1.0:
        crop = crop.resize(tuple(max(1, round(n * scale)) for n in crop.size), Image.Resampling.LANCZOS)
    return crop


def _encode_jpeg_b64(img) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=91)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _build_review_row(source, track: dict, frame: int, answer: dict, task: str) -> dict:
    from PIL import Image

    proposal = next(b["box"] for b in track["boxes"] if int(b["frame"]) == frame)
    bounds = _window([proposal], margin=1.0)
    region = _pixel_window(bounds, source.size)
    actual = [
        region[0] / source.size[0],
        region[1] / source.size[1],
        region[2] / source.size[0],
        region[3] / source.size[1],
    ]

    full = source.copy()
    full.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
    _draw_boxes(full, [("", proposal)], outline="lime")

    zoom = _zoom_crop(source, region, 448)
    _draw_boxes(zoom, [("", _local_box(proposal, actual))], outline="lime")

    boxes = {int(row["frame"]): _quantize(row["box"]) for row in track["boxes"]}
    prompt = (
        f"Review {track['id']}, proposed class {track['class']}. Image 1 shows full keyframe {frame} "
        "with the proposal outlined. Image 2 zooms into the same scene and proposal. "
        f"Current full-frame XYXY boxes by keyframe: {json.dumps(boxes)}. Judge the proposal on the shown keyframe. "
        'Return JSON only: {"decision":"keep"} if the box is adequate, '
        '{"decision":"remove"} if no part of a person, vehicle (including a parked car), or bike is inside the box, '
        f'or {{"decision":"fix_box","frame":{frame},"box":[xmin,ymin,xmax,ymax]}} if the box needs correcting. '
        f"Box the whole visible object on the full frame. {COORDINATES}"
    )

    conv = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": _encode_jpeg_b64(full)},
                {"type": "image", "image": _encode_jpeg_b64(zoom)},
                {"type": "text", "text": prompt},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": json.dumps(answer, separators=(",", ":"))}],
        },
    ]
    return {
        "conversation": json.dumps(conv),
        "tools": "[]",
        "metadata": {"task": task, "source": "hand-labelled-val80"},
    }


@app.function(
    image=data_image,
    volumes={str(ROOT): volume},
    cpu=4,
    memory=32768,
    timeout=1800,
)
def build_stage3_hl_dataset(
    coco_json_bytes: bytes,
    val80_weight: int = 3,
    n_visdrone_remove: int = 600,
    n_visdrone_keep: int = 500,
    n_visdrone_fix: int = 300,
    n_visdrone_zoom_add: int = 200,
    n_visdrone_zoom_empty: int = 200,
    out_ds_path: str = str(STAGE3_HL_DS),
    seed: int = 27,
    force: bool = False,
) -> dict[str, Any]:
    from datasets import Dataset, DatasetDict, load_from_disk
    from PIL import Image

    out_dir = Path(out_ds_path)
    if not force and (out_dir / "dataset_dict.json").exists():
        ds = load_from_disk(str(out_dir))
        print(f"Stage 3 HL dataset already exists at {out_dir}: train={len(ds['train'])} val={len(ds['validation'])}")
        return {"cached": True, "train": len(ds["train"]), "val": len(ds["validation"])}

    rng = random.Random(seed)
    coco = json.loads(coco_json_bytes.decode("utf-8"))
    cats = {c["id"]: CAT_TO_CLS.get(c["name"].lower()) for c in coco["categories"]}

    img_meta: dict[int, tuple[str, int, int, int]] = {}
    val_clips: set[str] = set()
    for im in coco["images"]:
        m = re.match(r"^(.*)-kf(\d+)\.jpg$", im["file_name"])
        if not m:
            continue
        cid, kf = m.group(1), int(m.group(2))
        cam = cid.split(".")[-1]
        if cam in TEST_CAMERAS:
            continue
        assert cam in VAL_CAMERAS, f"Unexpected camera {cam} in {cid}"
        img_meta[im["id"]] = (cid, kf, int(im["width"]), int(im["height"]))
        val_clips.add(cid)

    gt_by_key: dict[tuple[str, int], list[tuple[str, list[float]]]] = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["image_id"] not in img_meta:
            continue
        cls = cats.get(ann["category_id"])
        if cls is None:
            continue
        cid, kf, w, h = img_meta[ann["image_id"]]
        x, y, bw, bh = ann["bbox"]
        box = [_clamp01(x / w), _clamp01(y / h), _clamp01((x + bw) / w), _clamp01((y + bh) / h)]
        if box[2] > box[0] and box[3] > box[1]:
            gt_by_key[(cid, kf)].append((cls, box))

    print(f"VAL_80 clips: {len(val_clips)} | frames: {len(img_meta)} | GT boxes: {sum(len(v) for v in gt_by_key.values())}", flush=True)
    assert len(img_meta) == 80, f"Expected 80 VAL frames, got {len(img_meta)}"
    for cid in val_clips:
        assert cid.split(".")[-1] not in TEST_CAMERAS, f"LEAKAGE DETECTED: {cid}"

    val80_unique_rows: list[dict[str, Any]] = []
    counts = Counter()

    for cid in sorted(val_clips):
        cdir = (
            (HL_ROOT / "inputs" / cid)
            if (HL_ROOT / "inputs" / cid / "draft.json").exists()
            else (ROOT / "meva-validation-inputs" / cid)
        )
        drafts = json.loads((cdir / "draft.json").read_text())
        kfs_in_clip = sorted({kf for (c, kf, _, _) in img_meta.values() if c == cid})
        for kf in kfs_in_clip:
            img_path = (cdir / f"{kf:06d}.jpg") if (cdir / f"{kf:06d}.jpg").exists() else (cdir / f"{kf}.jpg")
            source = Image.open(img_path).convert("RGB")
            gts = gt_by_key[(cid, kf)]
            for trk in drafts:
                box_entry = next((b for b in trk["boxes"] if int(b["frame"]) == kf), None)
                if box_entry is None:
                    continue
                prop = box_entry["box"]
                cls = trk["class"]
                best_iou = 0.0
                best_gt: list[float] | None = None
                for gcls, gbox in gts:
                    if gcls != cls:
                        continue
                    v = _box_iou(prop, gbox)
                    if v > best_iou:
                        best_iou = v
                        best_gt = gbox

                if best_iou >= 0.55:
                    answer = {"decision": "keep"}
                    task = "val80_keep"
                elif best_iou >= 0.25 and best_gt is not None:
                    answer = {"decision": "fix_box", "frame": kf, "box": _quantize(best_gt)}
                    task = "val80_fix_box"
                else:
                    answer = {"decision": "remove"}
                    task = "val80_remove"

                row = _build_review_row(source, trk, kf, answer, task)
                val80_unique_rows.append(row)
                counts[task] += 1

    print(f"VAL_80 unique review rows: {len(val80_unique_rows)} | breakdown: {dict(counts)}", flush=True)

    # Load exhaustive VisDrone replay rows from Stage 2b (ZERO MEVA rows!)
    s2b = load_from_disk(str(STAGE2B_DS))
    vis_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_meta_samples = Counter()
    for row in s2b["train"]:
        meta = row.get("metadata") or {}
        src = str(meta.get("source") or "")
        tsk = str(meta.get("task") or "")
        all_meta_samples[(src, tsk)] += 1
        if "visdrone" not in src.lower() and "visdrone" not in tsk.lower():
            continue
        vis_pools[tsk].append(
            {
                "conversation": row["conversation"],
                "tools": row["tools"],
                "metadata": {"task": tsk, "source": src or "shijli/visdrone2019-det"},
            }
        )
    print("Stage 2b metadata breakdown:", dict(all_meta_samples), flush=True)
    print("Available VisDrone replay pools:", {k: len(v) for k, v in sorted(vis_pools.items())}, flush=True)

    vis_quotas = {
        "visdrone_remove": n_visdrone_remove,
        "visdrone_keep": n_visdrone_keep,
        "visdrone_fix_box": n_visdrone_fix,
        "visdrone_zoom_add": n_visdrone_zoom_add,
        "visdrone_zoom_empty_add": n_visdrone_zoom_empty,
    }
    replay_rows: list[dict[str, Any]] = []
    for task_key, quota in vis_quotas.items():
        pool = vis_pools.get(task_key, [])
        rng.shuffle(pool)
        take = pool[: min(quota, len(pool))]
        replay_rows.extend(take)
        counts[f"replay_{task_key}"] = len(take)

    train_rows = (val80_unique_rows * val80_weight) + replay_rows
    rng.shuffle(train_rows)

    val_rows = [
        {
            "conversation": r["conversation"],
            "tools": r["tools"],
            "metadata": {
                "task": str((r.get("metadata") or {}).get("task") or "val"),
                "source": str((r.get("metadata") or {}).get("source") or "meva-val"),
            },
        }
        for r in s2b["validation"]
    ]

    from datasets import Features, Value, concatenate_datasets

    feats = Features(
        {
            "conversation": Value("large_string"),
            "tools": Value("string"),
            "metadata": {"task": Value("string"), "source": Value("string")},
        }
    )

    def _to_ds(rows: list[dict[str, Any]], chunk_size: int = 500) -> Dataset:
        chunks = [Dataset.from_list(rows[i : i + chunk_size], features=feats) for i in range(0, len(rows), chunk_size)]
        return concatenate_datasets(chunks) if len(chunks) > 1 else chunks[0]

    ds_dict = DatasetDict(
        {
            "train": _to_ds(train_rows),
            "validation": _to_ds(val_rows),
        }
    )
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    ds_dict.save_to_disk(str(out_dir))
    volume.commit()

    summary = {
        "out_dir": str(out_dir),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "val80_unique": len(val80_unique_rows),
        "val80_weight": val80_weight,
        "visdrone_replay": len(replay_rows),
        "counts": dict(counts),
    }
    print("Stage 3 HL dataset saved:", json.dumps(summary, indent=2), flush=True)
    return summary


@app.function(
    image=train_image,
    gpu="H200:4",
    volumes={str(ROOT): volume},
    timeout=7200,
)
def train_stage3_hl(balanced: bool = False) -> dict[str, Any]:
    t0 = time.time()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    ds_dir = STAGE3_HL_BAL_DS if balanced else STAGE3_HL_DS
    ckpt_dir = STAGE3_HL_BAL_CKPT if balanced else STAGE3_HL_CKPT
    cfg_path = BAL_CONFIG_PATH if balanced else CONFIG_PATH

    assert STAGE2B_CKPT.exists(), f"Missing Stage 2b checkpoint: {STAGE2B_CKPT}"
    assert (ds_dir / "dataset_dict.json").exists(), f"Missing Stage 3 HL dataset: {ds_dir}"

    if ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir)

    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "/workspace/scripts/training/sft.py",
        str(cfg_path),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()

    ckpts = sorted(str(p) for p in ckpt_dir.glob("checkpoint-*"))
    res = {"wall_seconds": round(time.time() - t0, 1), "checkpoints": ckpts}
    print("Stage 3 HL training complete:", json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def main(force: bool = False, data_only: bool = False, train_only: bool = False, balanced: bool = False):
    coco_bytes = Path("/tmp/hand_labelled/annotations/instances_default.json").read_bytes()
    if not train_only:
        if balanced:
            data_res = build_stage3_hl_dataset.remote(
                coco_bytes,
                val80_weight=2,
                n_visdrone_remove=600,
                n_visdrone_keep=900,
                n_visdrone_fix=400,
                n_visdrone_zoom_add=200,
                n_visdrone_zoom_empty=200,
                out_ds_path=str(STAGE3_HL_BAL_DS),
                force=force,
            )
        else:
            data_res = build_stage3_hl_dataset.remote(coco_bytes, force=force)
        print("Data build result:", json.dumps(data_res, indent=2))
    if not data_only:
        train_res = train_stage3_hl.remote(balanced=balanced)
        print("Train result:", json.dumps(train_res, indent=2))
