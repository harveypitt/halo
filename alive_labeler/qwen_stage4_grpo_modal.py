"""Stage 4 Offline GRPO on Qwen3-VL-4B Stage 3b HL using unmodified whitehalo==1.3.1.

Step 1 (H200): Sample K=4 on-policy rollouts per prompt from Qwen Stage 3b HL
               (/mnt/halo/qwen-stage3-hl-v1-merged) via vLLM on the identical
               VAL_80 NMS@0.70 review prompts as Nemotron Stage 4, score with the
               identical verifiable keep/remove + continuous IoU reward, and write
               /mnt/halo/qwen-stage4-grpo-v1/{train,val}.jsonl (zero TEST_116 overlap).
Step 2 (H200:2): Run unmodified whitehalo==1.3.1 scripts/training/grpo/offline.py with
                 live PEFT KL -> /mnt/halo/qwen-stage4-grpo-v1-ckpt.
Step 3 (H200): Merge LoRA adapter -> /mnt/halo/qwen-stage4-grpo-v1-merged.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-qwen-stage4-grpo"
VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
HL_ROOT = ROOT / "hand-labelled-meva-v1"
STAGE3B_MERGED = ROOT / "qwen-stage3-hl-v1-merged"
NEM_GRPO_IMGS = ROOT / "nemotron-stage4-grpo-v1" / "images"
GRPO_DIR = ROOT / "qwen-stage4-grpo-v1"
GRPO_CKPT = ROOT / "qwen-stage4-grpo-v1-ckpt"
GRPO_MERGED = ROOT / "qwen-stage4-grpo-v1-merged"
CONFIG_PATH = Path("/root/qwen_stage4_grpo.yaml")

HALO_131_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"

VAL_CAMERAS = frozenset({"G340", "G421", "G479", "G638"})
TEST_CAMERAS = frozenset({"G301", "G326", "G330", "G331", "G424", "G506"})
CAT_TO_CLS = {
    "person": "person", "pedestrian": "person",
    "vehicle": "vehicle", "car": "vehicle", "truck": "vehicle", "bus": "vehicle", "van": "vehicle",
    "bike": "bike", "bicycle": "bike", "motorcycle": "bike",
}

REVIEW_PROMPT_TMPL = (
    "You are reviewing a CCTV object detection proposed by an automated detector.\n"
    "Image 1 is the full frame with a red box around the proposed {cls}.\n"
    "Image 2 is a zoomed-in crop around the same proposed {cls} (red box).\n"
    "Proposed class: {cls}. Proposed box (0-1000 normalized [x1,y1,x2,y2]): {box_1000}.\n"
    "Decide one of:\n"
    '- "keep": real {cls} and box is accurate\n'
    '- "fix_box": real {cls} (or better class) but box needs tightening; provide "box" [x1,y1,x2,y2] in 0-1000 full-frame coords and "class"\n'
    '- "remove": false positive (shadow, reflection, pole, bush, background, or no {cls} inside the red box)\n'
    'Reply ONLY with JSON: {{"decision": "keep"|"fix_box"|"remove", "class": "{cls}", "box": [x1,y1,x2,y2]}}.'
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .pip_install("modal", "httpx>=0.27", "pillow>=10.0")
    .entrypoint([])
)

train_image = (
    modal.Image.from_registry(HALO_131_IMAGE, add_python=None)
    .entrypoint([])
    .add_local_file(
        str(Path(__file__).resolve().parent / "qwen_stage4_grpo.yaml"),
        remote_path=str(CONFIG_PATH),
    )
)


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _box_iou(a: list[float], b: list[float]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if inter <= 0.0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, ua + ub - inter)


def _to_1000(box: list[float]) -> list[int]:
    return [int(round(_clamp01(v) * 1000)) for v in box]


def _parse_json(text: str | None) -> dict[str, Any] | None:
    if not text:
        return None
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def _score_rollout(
    text: str,
    gt_decision: str,
    gt_cls: str,
    gt_box: list[float] | None,
    orig_box: list[float],
) -> float:
    obj = _parse_json(text)
    if obj is None:
        return -1.0
    dec = str(obj.get("decision", "")).strip().lower()
    if dec not in {"keep", "fix_box", "remove"}:
        return -1.0

    pred_box = None
    if isinstance(obj.get("box"), list) and len(obj["box"]) == 4:
        try:
            vals = [float(v) for v in obj["box"]]
            if max(vals) > 1.5:
                vals = [v / 1000.0 for v in vals]
            vals = [_clamp01(v) for v in vals]
            if vals[2] > vals[0] and vals[3] > vals[1]:
                pred_box = vals
        except Exception:
            pred_box = None

    if gt_decision == "remove":
        return 1.0 if dec == "remove" else -1.0

    if gt_decision == "keep":
        if dec == "keep":
            return 1.0
        if dec == "remove":
            return -1.0
        if pred_box is not None and gt_box is not None:
            iou = _box_iou(pred_box, gt_box)
            return round(max(-0.5, min(0.5, 0.5 * iou - 0.1)), 4)
        return -0.5

    if dec == "remove":
        return -1.0
    if dec == "keep":
        orig_iou = _box_iou(orig_box, gt_box) if gt_box is not None else 0.0
        return round(0.15 + 0.3 * orig_iou, 4)
    if pred_box is not None and gt_box is not None:
        iou = _box_iou(pred_box, gt_box)
        orig_iou = _box_iou(orig_box, gt_box)
        bonus = 0.25 if iou >= max(0.65, orig_iou + 0.05) else 0.0
        return round(max(-0.4, min(1.0, iou + bonus)), 4)
    return -0.5


def _draw_full_and_crop(img, box: list[float]):
    from PIL import ImageDraw

    w, h = img.size
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    full_im = img.copy()
    d = ImageDraw.Draw(full_im)
    d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(2, int(round(min(w, h) * 0.004))))

    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pad_x, pad_y = max(bw * 1.5, w * 0.08), max(bh * 1.5, h * 0.08)
    cx1, cy1 = max(0, int(round(x1 - pad_x))), max(0, int(round(y1 - pad_y)))
    cx2, cy2 = min(w, int(round(x2 + pad_x))), min(h, int(round(y2 + pad_y)))
    crop_im = img.crop((cx1, cy1, cx2, cy2))
    dc = ImageDraw.Draw(crop_im)
    dc.rectangle([x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], outline=(255, 0, 0), width=2)
    return full_im, crop_im


def _file_to_b64_url(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={str(ROOT): volume},
    cpu=8,
    memory=65536,
    timeout=3600,
)
def build_grpo_dataset(
    coco_bytes: bytes,
    k_samples: int = 4,
    val80_nms_iou: float = 0.70,
    seed: int = 27,
    force: bool = False,
) -> dict[str, Any]:
    import httpx

    train_path = GRPO_DIR / "train.jsonl"
    val_path = GRPO_DIR / "val.jsonl"
    meta_path = GRPO_DIR / "meta.json"
    if not force and train_path.exists() and meta_path.exists():
        print("Reusing existing Qwen Stage 4 GRPO dataset.", flush=True)
        return json.loads(meta_path.read_text())

    GRPO_DIR.mkdir(parents=True, exist_ok=True)
    imgs_dir = GRPO_DIR / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    rng = random.Random(seed)

    coco = json.loads(coco_bytes)
    cats = {c["id"]: CAT_TO_CLS.get(c["name"].strip().lower()) for c in coco["categories"]}

    val_imgs: dict[int, tuple[str, int, int, int]] = {}
    for im in coco["images"]:
        m = re.match(r"^(.*)-kf(\d+)\.jpg$", im["file_name"])
        if not m:
            continue
        cid, kf = m.group(1), int(m.group(2))
        cam = cid.split(".")[-1]
        if cam in TEST_CAMERAS:
            continue
        if cam in VAL_CAMERAS:
            val_imgs[im["id"]] = (cid, kf, int(im["width"]), int(im["height"]))

    gt_by_key: dict[tuple[str, int], list[tuple[str, list[float]]]] = defaultdict(list)
    for ann in coco["annotations"]:
        if ann["image_id"] not in val_imgs:
            continue
        cls = cats.get(ann["category_id"])
        if not cls:
            continue
        cid, kf, w, h = val_imgs[ann["image_id"]]
        x, y, bw, bh = ann["bbox"]
        gt_by_key[(cid, kf)].append((cls, [_clamp01(x / w), _clamp01(y / h), _clamp01((x + bw) / w), _clamp01((y + bh) / h)]))

    val_clips = sorted({cid for cid, _, _, _ in val_imgs.values()})
    val_counts = Counter()
    idx_counter = 0
    items: list[dict[str, Any]] = []

    for cid in val_clips:
        cdir = (HL_ROOT / "inputs" / cid) if (HL_ROOT / "inputs" / cid / "draft.json").exists() else (ROOT / "meva-validation-inputs" / cid)
        tracks = json.loads((cdir / "draft.json").read_text())
        if isinstance(tracks, dict):
            tracks = tracks["tracks"]
        kfs_in_clip = sorted({kf for c, kf, _, _ in val_imgs.values() if c == cid})

        for kf in kfs_in_clip:
            img_path = (cdir / f"{kf:06d}.jpg") if (cdir / f"{kf:06d}.jpg").exists() else (cdir / f"{kf}.jpg")
            frame_img = Image.open(img_path).convert("RGB")
            gts = gt_by_key[(cid, kf)]
            by_cls: dict[str, list[tuple[float, list[float]]]] = defaultdict(list)
            for t in tracks:
                for b in t["boxes"]:
                    if int(b["frame"]) == kf:
                        by_cls[t["class"]].append((float(b.get("score", 0.5)), list(b["box"])))

            deduped: list[tuple[str, list[float]]] = []
            for cls, citems in by_cls.items():
                citems.sort(key=lambda x: -x[0])
                kept_boxes: list[list[float]] = []
                for _, box in citems:
                    if all(_box_iou(box, kb) < val80_nms_iou for kb in kept_boxes):
                        kept_boxes.append(box)
                        deduped.append((cls, box))

            for cls, box in deduped:
                best_iou, best_gt = 0.0, None
                for gc, gb in gts:
                    if gc == cls:
                        v = _box_iou(box, gb)
                        if v > best_iou:
                            best_iou, best_gt = v, gb

                if best_iou >= 0.75 and best_gt is not None:
                    gt_dec = "keep"
                    gt_reply = json.dumps({"decision": "keep", "class": cls, "box": _to_1000(box)})
                elif best_iou >= 0.30 and best_gt is not None:
                    gt_dec = "fix_box"
                    gt_reply = json.dumps({"decision": "fix_box", "class": cls, "box": _to_1000(best_gt)})
                elif best_iou < 0.15:
                    gt_dec = "remove"
                    gt_reply = json.dumps({"decision": "remove", "class": cls, "box": _to_1000(box)})
                    best_gt = None
                else:
                    continue

                full_im, crop_im = _draw_full_and_crop(frame_img, box)
                p_full = imgs_dir / f"v80_{idx_counter:05d}_full.jpg"
                p_crop = imgs_dir / f"v80_{idx_counter:05d}_crop.jpg"
                full_im.save(p_full, format="JPEG", quality=88)
                crop_im.save(p_crop, format="JPEG", quality=88)
                idx_counter += 1

                prompt_txt = REVIEW_PROMPT_TMPL.format(cls=cls, box_1000=_to_1000(box))
                items.append({
                    "source": "val80",
                    "gt_decision": gt_dec,
                    "gt_cls": cls,
                    "gt_box": best_gt,
                    "orig_box": box,
                    "gt_reply": gt_reply,
                    "prompt_txt": prompt_txt,
                    "img_paths": [str(p_full), str(p_crop)],
                })
                val_counts[gt_dec] += 1

    print(f"Prepared VAL_80 NMS@{val80_nms_iou} prompts: {dict(val_counts)} (total={len(items)})", flush=True)

    vllm_cmd = [
        "vllm", "serve", str(STAGE3B_MERGED),
        "--host", "127.0.0.1", "--port", "8000",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", '{"image": 4}',
    ]
    vllm_log = Path("/tmp/vllm_qwen_stage4_rollout.log").open("w")
    proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT, text=True)
    base_url = "http://127.0.0.1:8000/v1"

    async def run_rollouts():
        t0 = time.time()
        ready = False
        async with httpx.AsyncClient(timeout=30.0) as hc:
            for _ in range(300):
                if proc.poll() is not None:
                    vllm_log.flush()
                    raise RuntimeError(f"vLLM exited early: {Path('/tmp/vllm_qwen_stage4_rollout.log').read_text()[-2000:]}")
                try:
                    r = await hc.get(f"{base_url}/models")
                    if r.status_code == 200:
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(2.0)
        if not ready:
            raise RuntimeError("vLLM startup timeout")
        print(f"vLLM ready in {time.time() - t0:.1f}s; sampling K={k_samples} on {len(items)} prompts...", flush=True)

        sem = asyncio.Semaphore(32)
        done = 0
        errs = 0

        async def sample_one(client: httpx.AsyncClient, it: dict[str, Any]) -> list[str]:
            nonlocal done, errs
            msgs = [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _file_to_b64_url(Path(it["img_paths"][0]))}},
                    {"type": "image_url", "image_url": {"url": _file_to_b64_url(Path(it["img_paths"][1]))}},
                    {"type": "text", "text": it["prompt_txt"]},
                ],
            }]
            payload = {
                "model": str(STAGE3B_MERGED),
                "messages": msgs,
                "n": k_samples,
                "temperature": 0.7,
                "top_p": 0.9,
                "max_tokens": 128,
            }
            async with sem:
                try:
                    resp = await client.post(f"{base_url}/chat/completions", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    outs = [(c["message"]["content"] or "").strip() for c in data["choices"]]
                except Exception as e:
                    errs += 1
                    outs = []
                    if errs <= 5:
                        print(f"Rollout error: {e}", flush=True)
                done += 1
                if done % 200 == 0 or done == len(items):
                    print(f"  rollouts {done}/{len(items)} (errs={errs}, elapsed={time.time()-t0:.1f}s)", flush=True)
                return outs

        async with httpx.AsyncClient(timeout=180.0) as client:
            return await asyncio.gather(*(sample_one(client, it) for it in items))

    try:
        all_outs = asyncio.run(run_rollouts())
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()

    groups = []
    stats = Counter()
    for it, outs in zip(items, all_outs):
        if len(outs) < 2:
            stats["dropped_empty"] += 1
            continue
        rewards = [
            _score_rollout(o, it["gt_decision"], it["gt_cls"], it["gt_box"], it["orig_box"])
            for o in outs
        ]
        if max(rewards) < 0.75:
            worst_i = min(range(len(rewards)), key=lambda i: rewards[i])
            outs[worst_i] = it["gt_reply"]
            rewards[worst_i] = 1.0
            stats["expert_guided"] += 1

        if max(rewards) - min(rewards) < 0.05:
            stats["zero_var_skipped"] += 1
            continue

        stats[f"kept_{it['source']}_{it['gt_decision']}"] += 1
        groups.append({
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "path": it["img_paths"][0]},
                        {"type": "image", "path": it["img_paths"][1]},
                        {"type": "text", "text": it["prompt_txt"]},
                    ],
                }
            ],
            "completions": [
                [{"role": "assistant", "content": [{"type": "text", "text": o}]}]
                for o in outs
            ],
            "rewards": [float(r) for r in rewards],
        })

    rng.shuffle(groups)
    n_val = max(48, min(128, len(groups) // 12))
    val_groups = groups[:n_val]
    train_groups = groups[n_val:]

    train_path.write_text("\n".join(json.dumps(g) for g in train_groups) + "\n")
    val_path.write_text("\n".join(json.dumps(g) for g in val_groups) + "\n")

    meta = {
        "total_prompts": len(items),
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "val80_counts": dict(val_counts),
        "stats": dict(stats),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    volume.commit()
    print("Qwen Stage 4 GRPO dataset built:", json.dumps(meta, indent=2), flush=True)
    return meta


@app.function(
    image=train_image,
    gpu="H200:2",
    volumes={str(ROOT): volume},
    cpu=16,
    memory=131072,
    timeout=3600,
)
def train_stage4_grpo() -> dict[str, Any]:
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["HF_HOME"] = "/mnt/halo/hf"
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets_cache"
    t0 = time.time()

    cmd = [
        "torchrun",
        "--nproc_per_node=2",
        "/workspace/scripts/training/grpo/offline.py",
        str(CONFIG_PATH),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()
    ckpts = sorted(str(p) for p in GRPO_CKPT.glob("checkpoint-*"))
    res = {"wall_seconds": round(time.time() - t0, 1), "checkpoints": ckpts}
    print("Qwen Stage 4 Offline GRPO complete:", json.dumps(res, indent=2), flush=True)
    return res


@app.function(
    image=train_image,
    gpu="H200",
    volumes={str(ROOT): volume},
    cpu=8,
    memory=65536,
    timeout=1800,
)
def merge_stage4_grpo() -> dict[str, Any]:
    import shutil
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    ckpts = sorted(GRPO_CKPT.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    adapter_dir = ckpts[-1]
    if GRPO_MERGED.exists():
        shutil.rmtree(GRPO_MERGED)
    GRPO_MERGED.mkdir(parents=True, exist_ok=True)

    print(f"Loading base {STAGE3B_MERGED} (bf16)...", flush=True)
    base = AutoModelForImageTextToText.from_pretrained(
        str(STAGE3B_MERGED),
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    print(f"Applying PEFT adapter {adapter_dir}...", flush=True)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = model.merge_and_unload()
    print(f"Saving merged model to {GRPO_MERGED}...", flush=True)
    merged.save_pretrained(str(GRPO_MERGED), safe_serialization=True)

    for p in STAGE3B_MERGED.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            dst = GRPO_MERGED / p.name
            if not dst.exists() or p.name in ("config.json", "chat_template.jinja", "preprocessor_config.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"):
                shutil.copy2(p, dst)

    volume.commit()
    res = {"adapter": str(adapter_dir), "merged_dir": str(GRPO_MERGED), "wall_seconds": round(time.time() - t0, 1)}
    print("Qwen Stage 4 merge complete:", json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def main(force_data: bool = False, data_only: bool = False, train_only: bool = False, merge_only: bool = False):
    if merge_only:
        print("Merge result:", json.dumps(merge_stage4_grpo.remote(), indent=2))
        return
    coco_bytes = Path("/tmp/hand_labelled/annotations/instances_default.json").read_bytes()
    if not train_only:
        print("Data result:", json.dumps(build_grpo_dataset.remote(coco_bytes, force=force_data), indent=2))
    if not data_only:
        print("Train result:", json.dumps(train_stage4_grpo.remote(), indent=2))
        print("Merge result:", json.dumps(merge_stage4_grpo.remote(), indent=2))
