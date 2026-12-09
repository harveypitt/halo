"""Stage 4 Offline GRPO on Nemotron Stage 3b HL using unmodified whitehalo==1.3.1.

Step 1 (H200): Sample K=4 on-policy rollouts per prompt from Stage 3b HL (checkpoint-196)
               via vLLM on NMS-deduped exhaustive VAL_80 + VisDrone review prompts,
               score with verifiable keep/remove + continuous IoU reward, and write
               /mnt/halo/nemotron-stage4-grpo-v1/{train,val}.jsonl (zero TEST_116 overlap).
Step 2 (H200:4): Run unmodified whitehalo==1.3.1 scripts/training/grpo/offline.py with
                 live PEFT KL against Stage 3b HL -> /mnt/halo/nemotron-stage4-grpo-v1-ckpt.
"""
from __future__ import annotations

import asyncio
import base64
import io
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

APP_NAME = "halo-nemotron-stage4-grpo"
VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
HL_ROOT = ROOT / "hand-labelled-meva-v1"
STAGE2B_DS = ROOT / "nemotron-stage2b-v1"
STAGE3B_CKPT = ROOT / "nemotron-stage3-hl-v1-ckpt" / "checkpoint-196"
GRPO_DIR = ROOT / "nemotron-stage4-grpo-v1"
GRPO_CKPT = ROOT / "nemotron-stage4-grpo-v1-ckpt"
CONFIG_PATH = Path("/root/nemotron_stage4_grpo.yaml")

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
    .pip_install("modal", "httpx>=0.27", "pillow>=10.0", "datasets>=3.0")
    .entrypoint([])
)

train_image = (
    modal.Image.from_registry(HALO_131_IMAGE, add_python=None)
    .entrypoint([])
    .add_local_file(
        str(Path(__file__).resolve().parent / "nemotron_stage4_grpo.yaml"),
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
    s = text.strip()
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


def _draw_full_and_crop(img, box: list[float]):
    from PIL import ImageDraw

    w, h = img.size
    x1, y1, x2, y2 = [int(round(box[0] * w)), int(round(box[1] * h)), int(round(box[2] * w)), int(round(box[3] * h))]
    x1, x2 = max(0, min(w - 1, x1)), max(1, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(1, min(h, y2))

    full = img.copy()
    d = ImageDraw.Draw(full)
    d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(2, w // 400))
    if max(full.size) > 768:
        full.thumbnail((768, 768))

    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x, pad_y = max(48, int(bw * 1.2)), max(48, int(bh * 1.2))
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    crop = img.crop((cx1, cy1, cx2, cy2))
    dc = ImageDraw.Draw(crop)
    dc.rectangle([x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], outline=(255, 0, 0), width=2)
    if max(crop.size) > 384:
        crop.thumbnail((384, 384))
    return full, crop


def _file_to_b64_url(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _score_completion(
    text: str,
    gt_decision: str,
    gt_cls: str,
    gt_box: list[float] | None,
    orig_box: list[float],
) -> float:
    parsed = _parse_json(text)
    if not isinstance(parsed, dict):
        return -1.5
    dec = parsed.get("decision")
    if dec not in ("keep", "fix_box", "remove"):
        return -1.5

    if gt_decision == "remove":
        return 1.0 if dec == "remove" else -1.0

    # Positive GT (keep or fix_box)
    if dec == "remove":
        return -1.3

    assert gt_box is not None
    orig_iou = _box_iou(orig_box, gt_box)

    if dec == "keep":
        if gt_decision == "keep":
            return 1.0
        # GT was fix_box; keeping is a safe fallback proportional to orig_iou
        return round(0.4 * orig_iou, 4)

    # dec == "fix_box"
    pbox_raw = parsed.get("box")
    if not isinstance(pbox_raw, list) or len(pbox_raw) != 4:
        return -0.8
    try:
        pbox = [_clamp01(float(v) / 1000.0) for v in pbox_raw]
    except Exception:
        return -0.8
    if pbox[0] >= pbox[2] or pbox[1] >= pbox[3]:
        return -0.8

    pred_iou = _box_iou(pbox, gt_box)
    if gt_decision == "keep":
        # Discourage unnecessary fix_box when original box is already accurate
        return round(0.6 * pred_iou - 0.1, 4)
    # gt_decision == "fix_box": continuous IoU reward in [-0.5, +1.0]
    return round(1.5 * pred_iou - 0.5, 4)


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
    n_visdrone_each: int = 400,
    val80_nms_iou: float = 0.70,
    k_samples: int = 4,
    seed: int = 42,
    force: bool = False,
) -> dict[str, Any]:
    import httpx
    from datasets import load_from_disk
    from PIL import Image

    GRPO_DIR.mkdir(parents=True, exist_ok=True)
    imgs_dir = GRPO_DIR / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    train_path = GRPO_DIR / "train.jsonl"
    val_path = GRPO_DIR / "val.jsonl"
    meta_path = GRPO_DIR / "meta.json"

    if not force and train_path.exists() and val_path.exists() and meta_path.exists():
        print("Stage 4 GRPO dataset already exists, skipping build.", flush=True)
        return json.loads(meta_path.read_text())

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []

    # --- 1. Exhaustive VAL_80 prompts (NMS@0.70 deduped, ZERO TEST_116) ---
    coco = json.loads(coco_bytes.decode("utf-8"))
    cats = {c["id"]: CAT_TO_CLS.get(c["name"].lower()) for c in coco["categories"]}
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

    for cid in val_clips:
        cdir = (HL_ROOT / "inputs" / cid) if (HL_ROOT / "inputs" / cid / "draft.json").exists() else (ROOT / "meva-validation-inputs" / cid)
        tracks = json.loads((cdir / "draft.json").read_text())
        kfs_in_clip = sorted({kf for c, kf, _, _ in val_imgs.values() if c == cid})

        for kf in kfs_in_clip:
            img_path = (cdir / f"{kf:06d}.jpg") if (cdir / f"{kf:06d}.jpg").exists() else (cdir / f"{kf}.jpg")
            frame_img = Image.open(img_path).convert("RGB")
            gts = gt_by_key[(cid, kf)]

            # Collect proposals on this keyframe and apply class-wise NMS@0.70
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
                    # Ambiguous 0.15-0.30 overlap: skip so reward signal is crisp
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

    print(f"Prepared VAL_80 NMS@{val80_nms_iou} prompts: {dict(val_counts)} (total={sum(val_counts.values())})", flush=True)

    # --- 2. Exhaustive VisDrone review prompts from Stage 2b dataset ---
    s2b = load_from_disk(str(STAGE2B_DS))["train"]
    vis_by_task: dict[str, list[int]] = defaultdict(list)
    for i, md in enumerate(s2b["metadata"]):
        if md.get("source") == "visdrone" and md.get("task") in ("visdrone_remove", "visdrone_keep", "visdrone_fix_box"):
            vis_by_task[md["task"]].append(i)

    vis_counts = Counter()
    for task, target_dec in [
        ("visdrone_remove", "remove"),
        ("visdrone_keep", "keep"),
        ("visdrone_fix_box", "fix_box"),
    ]:
        pool = vis_by_task[task]
        rng.shuffle(pool)
        picked = pool[: min(n_visdrone_each, len(pool))]
        for ridx in picked:
            conv = json.loads(s2b[ridx]["conversation"])
            user_parts = conv[0]["content"]
            asst_txt = conv[1]["content"][0]["text"]
            parsed_gt = _parse_json(asst_txt)
            if not isinstance(parsed_gt, dict):
                continue

            img_urls = [p["image_url"]["url"] for p in user_parts if p.get("type") == "image_url"]
            text_parts = [p["text"] for p in user_parts if p.get("type") == "text"]
            if len(img_urls) != 2 or not text_parts:
                continue

            prompt_txt = text_parts[0]
            # Extract proposed box from prompt text
            m_box = re.search(r"\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]", prompt_txt)
            if not m_box:
                continue
            orig_box = [_clamp01(int(m_box.group(j)) / 1000.0) for j in range(1, 5)]
            gt_cls = parsed_gt.get("class", "person")
            gt_box = None
            if target_dec in ("keep", "fix_box") and isinstance(parsed_gt.get("box"), list) and len(parsed_gt["box"]) == 4:
                gt_box = [_clamp01(float(v) / 1000.0) for v in parsed_gt["box"]]
            elif target_dec in ("keep", "fix_box"):
                continue

            saved_paths = []
            for j, url in enumerate(img_urls):
                b64 = url.split(",", 1)[1]
                p = imgs_dir / f"vis_{idx_counter:05d}_{j}.jpg"
                p.write_bytes(base64.b64decode(b64))
                saved_paths.append(str(p))
            idx_counter += 1

            items.append({
                "source": "visdrone",
                "gt_decision": target_dec,
                "gt_cls": gt_cls,
                "gt_box": gt_box,
                "orig_box": orig_box,
                "gt_reply": asst_txt,
                "prompt_txt": prompt_txt,
                "img_paths": saved_paths,
            })
            vis_counts[target_dec] += 1

    print(f"Prepared VisDrone prompts: {dict(vis_counts)} (total={len(items)} combined)", flush=True)

    # --- 3. Launch vLLM on Stage 3b HL checkpoint-196 and sample K=4 completions ---
    vllm_cmd = [
        "vllm", "serve", str(STAGE3B_CKPT),
        "--host", "127.0.0.1", "--port", "8000",
        "--trust-remote-code",
        "--mamba-ssm-cache-dtype", "float32",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", '{"image": 4}',
    ]
    vllm_log = Path("/tmp/vllm_stage4_rollout.log").open("w")
    proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT, text=True)
    base_url = "http://127.0.0.1:8000/v1"

    async def run_rollouts():
        t0 = time.time()
        ready = False
        async with httpx.AsyncClient(timeout=30.0) as hc:
            for _ in range(300):
                if proc.poll() is not None:
                    vllm_log.flush()
                    raise RuntimeError(f"vLLM exited early: {Path('/tmp/vllm_stage4_rollout.log').read_text()[-2000:]}")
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

        sem = asyncio.Semaphore(20)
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
                "model": str(STAGE3B_CKPT),
                "messages": msgs,
                "n": k_samples,
                "temperature": 0.7,
                "top_p": 0.95,
                "max_tokens": 160,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            async with sem:
                for attempt in range(3):
                    try:
                        r = await client.post(f"{base_url}/chat/completions", json=payload)
                        r.raise_for_status()
                        outs = [(c["message"].get("content") or "").strip() for c in r.json()["choices"]]
                        done += 1
                        if done % 250 == 0 or done == len(items):
                            print(f"  rollouts {done}/{len(items)} (errs={errs}, dt={time.time() - t0:.1f}s)", flush=True)
                        return outs
                    except Exception as e:
                        if attempt == 2:
                            errs += 1
                            return []
                        await asyncio.sleep(1.0 * (attempt + 1))
            return []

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
        vllm_log.close()

    # --- 4. Score rollouts with verifiable reward & build non-zero-variance GRPO groups ---
    groups: list[dict[str, Any]] = []
    stats = Counter()
    for it, outs in zip(items, all_outs):
        if len(outs) < k_samples:
            stats["failed_rollout"] += 1
            continue
        rewards = [
            _score_completion(o, it["gt_decision"], it["gt_cls"], it["gt_box"], it["orig_box"])
            for o in outs
        ]
        # Expert-guided augmentation for hard failures (when all K rollouts miss target)
        if max(rewards) < 0.70:
            # Replace the lowest-reward (or duplicate) slot with exact GT completion
            worst_i = min(range(len(rewards)), key=lambda i: rewards[i])
            outs[worst_i] = it["gt_reply"]
            rewards[worst_i] = _score_completion(it["gt_reply"], it["gt_decision"], it["gt_cls"], it["gt_box"], it["orig_box"])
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
        "visdrone_counts": dict(vis_counts),
        "stats": dict(stats),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    volume.commit()
    print("Stage 4 GRPO dataset built:", json.dumps(meta, indent=2), flush=True)
    return meta


@app.function(
    image=train_image,
    gpu="H200:4",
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
        "--nproc_per_node=4",
        "/workspace/scripts/training/grpo/offline.py",
        str(CONFIG_PATH),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()
    ckpts = sorted(str(p) for p in GRPO_CKPT.glob("checkpoint-*"))
    res = {"wall_seconds": round(time.time() - t0, 1), "checkpoints": ckpts}
    print("Stage 4 Offline GRPO complete:", json.dumps(res, indent=2), flush=True)
    return res


@app.function(
    image=train_image,
    gpu="H200",
    volumes={str(ROOT): volume},
    cpu=16,
    memory=131072,
    timeout=1800,
)
def merge_stage4_grpo(ckpt_name: str = "checkpoint-87") -> dict[str, Any]:
    import shutil
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    adapter_dir = GRPO_CKPT / ckpt_name
    merged_dir = ROOT / "nemotron-stage4-grpo-v1-merged"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading base {STAGE3B_CKPT} (bf16, trust_remote_code=False)...", flush=True)
    base = AutoModelForImageTextToText.from_pretrained(
        str(STAGE3B_CKPT),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        device_map="cpu",
    )
    print(f"Applying PEFT adapter {adapter_dir}...", flush=True)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = model.merge_and_unload()
    print(f"Saving merged model to {merged_dir}...", flush=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)

    # Copy tokenizer/processor/custom modeling files from Stage 3b so vLLM serves identically
    for p in STAGE3B_CKPT.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            dst = merged_dir / p.name
            if not dst.exists() or p.name in ("config.json", "chat_template.jinja", "preprocessor_config.json", "processor_config.json") or p.suffix == ".py":
                shutil.copy2(p, dst)

    volume.commit()
    res = {"merged_dir": str(merged_dir), "wall_seconds": round(time.time() - t0, 1)}
    print("Stage 4 merge complete:", json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def main(force_data: bool = False, data_only: bool = False, train_only: bool = False, merge_only: bool = False):
    if merge_only:
        mres = merge_stage4_grpo.remote()
        print("Merge result:", json.dumps(mres, indent=2))
        return
    coco_bytes = Path("/tmp/hand_labelled/annotations/instances_default.json").read_bytes()
    if not train_only:
        dres = build_grpo_dataset.remote(coco_bytes, force=force_data)
        print("Data result:", json.dumps(dres, indent=2))
    if not data_only:
        tres = train_stage4_grpo.remote()
        print("Train result:", json.dumps(tres, indent=2))
        mres = merge_stage4_grpo.remote()
        print("Merge result:", json.dumps(mres, indent=2))
