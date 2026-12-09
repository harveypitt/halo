"""Stage 3: On-policy IoU-graded SMPO for Nemotron 3.5 Lightning (whitehalo==1.3.0).

1. `build_smpo_dataset`: Serves Stage 2b (`checkpoint-501`) via vLLM on 1x H200,
   samples K=4 on-policy completions per prompt across a balanced MEVA+VisDrone
   train review slice (`remove` / `keep` / `fix_box`), grades each completion
   with verifiable decision + continuous IoU reward, and writes an Arrow
   DatasetDict `(prompt, chosen, rejected, images)` to `/mnt/halo/nemotron-stage3-smpo-v1`.
2. `train_smpo`: Runs unmodified `whitehalo==1.3.0`
   `scripts/training/preference/smpo.py` on `H200:4` from Stage 2b (`checkpoint-501`)
   with frozen C-RADIO vision tower + trainable projector + LLM LoRA.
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
from collections import Counter
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-nemotron-stage3-smpo"
VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
STAGE2B_DS = ROOT / "nemotron-stage2b-v1"
STAGE2B_CKPT = ROOT / "nemotron-stage2b-v1-ckpt" / "checkpoint-501"
SMPO_DS = ROOT / "nemotron-stage3-smpo-v1"
SMPO_CKPT = ROOT / "nemotron-stage3-smpo-v1-ckpt"
CONFIG_PATH = Path("/root/nemotron_stage3_smpo.yaml")

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .pip_install("modal", "pillow", "httpx", "datasets==3.6.0")
    .entrypoint([])
)

train_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .add_local_file(
        Path(__file__).with_name("nemotron_stage3_smpo.yaml"),
        remote_path=str(CONFIG_PATH),
    )
)

VALID_CLASSES = {"person", "vehicle", "bike"}


def _iou(a: list[float], b: list[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


def _extract_json(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{[^{}]*\}", s, re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def _parse_valid_box(raw: Any) -> list[float] | None:
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    try:
        vals = [float(x) for x in raw]
    except Exception:
        return None
    x0, y0, x1, y1 = vals
    if not (0.0 <= x0 < x1 <= 1000.0 and 0.0 <= y0 < y1 <= 1000.0):
        return None
    return [x0, y0, x1, y1]


def _grade_review(pred_text: str, gt_obj: dict[str, Any]) -> tuple[float, dict[str, Any] | None]:
    """Verifiable decision + continuous IoU reward in [-1.0, 1.0]."""
    pred = _extract_json(pred_text)
    if pred is None:
        return -1.0, None
    p_dec = pred.get("decision")
    if p_dec not in ("keep", "fix_box", "remove"):
        return -1.0, None

    g_dec = gt_obj.get("decision")
    g_cls = gt_obj.get("class")
    g_box = _parse_valid_box(gt_obj.get("box"))

    if g_dec == "remove":
        if p_dec == "remove":
            return 1.0, pred
        return -1.0, pred

    if g_dec == "keep":
        if p_dec == "remove":
            return -1.0, pred
        if p_dec == "keep":
            return 1.0, pred
        # Unnecessary fix_box on an already accurate box: penalize!
        p_box = _parse_valid_box(pred.get("box"))
        if p_box is None:
            return -0.5, pred
        return 0.2, pred

    if g_dec == "fix_box":
        if p_dec == "remove":
            return -1.0, pred
        if p_dec == "keep":
            return 0.0, pred
        p_box = _parse_valid_box(pred.get("box"))
        if p_box is None or g_box is None:
            return -0.6, pred
        iou_val = _iou(p_box, g_box)
        return max(-0.5, iou_val), pred

    return -1.0, pred


def _extract_proposal_from_user_text(user_text: str) -> tuple[str, list[int] | None]:
    cls = "person"
    m_cls = re.search(r"Proposal:\s*(person|vehicle|bike)", user_text)
    if m_cls:
        cls = m_cls.group(1)
    m_box = re.search(r"box=\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]", user_text)
    box = [int(m_box.group(i)) for i in range(1, 5)] if m_box else None
    return cls, box


def _synthetic_hard_rejected(gt_obj: dict[str, Any], user_text: str, rng: random.Random) -> str:
    """Fallback hard-negative completion when all K on-policy rollouts are already perfect."""
    g_dec = gt_obj.get("decision")
    _, prop_box = _extract_proposal_from_user_text(user_text)
    m_frame = re.search(r"frame\s+(\d+)", user_text, re.IGNORECASE)
    frame_id = int(gt_obj.get("frame", int(m_frame.group(1)) if m_frame else 0))
    if g_dec == "remove":
        return json.dumps({"decision": "keep"})
    if g_dec == "keep":
        # Alternate between false remove and unnecessary shifted fix_box
        if prop_box and rng.random() < 0.6:
            x0, y0, x1, y1 = prop_box
            dx = max(12, int(0.25 * (x1 - x0))) * rng.choice([-1, 1])
            dy = max(12, int(0.25 * (y1 - y0))) * rng.choice([-1, 1])
            nx0 = max(0, min(980, x0 + dx))
            ny0 = max(0, min(980, y0 + dy))
            nx1 = max(nx0 + 10, min(1000, x1 + dx))
            ny1 = max(ny0 + 10, min(1000, y1 + dy))
            return json.dumps({"decision": "fix_box", "frame": frame_id, "box": [nx0, ny0, nx1, ny1]})
        return json.dumps({"decision": "remove"})
    # fix_box: either wrong keep or shifted box
    g_box = gt_obj.get("box") or prop_box or [400, 400, 500, 500]
    if rng.random() < 0.45:
        return json.dumps({"decision": "keep"})
    x0, y0, x1, y1 = [int(v) for v in g_box]
    w, h = max(16, x1 - x0), max(16, y1 - y0)
    dx = int(rng.uniform(0.45, 0.75) * w) * rng.choice([-1, 1])
    dy = int(rng.uniform(0.45, 0.75) * h) * rng.choice([-1, 1])
    nx0 = max(0, min(980, x0 + dx))
    ny0 = max(0, min(980, y0 + dy))
    nx1 = max(nx0 + 10, min(1000, x1 + dx))
    ny1 = max(ny0 + 10, min(1000, y1 + dy))
    return json.dumps({"decision": "fix_box", "frame": frame_id, "box": [nx0, ny0, nx1, ny1]})


def _unpack_conv_for_smpo_and_vllm(conv: list[dict[str, Any]]) -> tuple[list[dict], list[dict], list[bytes], str, str]:
    """Return (vllm_messages, smpo_prompt_msgs, jpeg_bytes_list, gt_assistant_text, user_text)."""
    vllm_msgs: list[dict] = []
    smpo_prompt: list[dict] = []
    img_bytes_list: list[bytes] = []
    user_text = ""
    gt_text = ""

    for msg in conv:
        role = msg["role"]
        content = msg["content"]
        if role == "assistant":
            if isinstance(content, str):
                gt_text = content
            elif isinstance(content, list):
                gt_text = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            break

        if isinstance(content, str):
            vllm_msgs.append({"role": role, "content": content})
            smpo_prompt.append({"role": role, "content": [{"type": "text", "text": content}]})
            if role == "user":
                user_text += content
            continue

        v_parts = []
        s_parts = []
        for p in content:
            if not isinstance(p, dict):
                continue
            ptype = p.get("type")
            if ptype == "image":
                url = p.get("image") or ""
                if url.startswith("data:image"):
                    b64 = url.split(",", 1)[1]
                    img_bytes_list.append(base64.b64decode(b64))
                    v_parts.append({"type": "image_url", "image_url": {"url": url}})
                    s_parts.append({"type": "image"})
            elif ptype == "text":
                t = p.get("text", "")
                v_parts.append({"type": "text", "text": t})
                s_parts.append({"type": "text", "text": t})
                if role == "user":
                    user_text += t
        vllm_msgs.append({"role": role, "content": v_parts})
        smpo_prompt.append({"role": role, "content": s_parts})

    return vllm_msgs, smpo_prompt, img_bytes_list, gt_text.strip(), user_text


def _classify_review_task(task_str: str, gt_obj: dict[str, Any]) -> str | None:
    dec = gt_obj.get("decision")
    if dec not in ("remove", "keep", "fix_box"):
        return None
    if "zoom" in task_str or "activity" in task_str or "add" in task_str or "coco" in task_str:
        return None
    return dec


@app.function(
    image=vllm_image,
    gpu="H200",
    volumes={str(ROOT): volume},
    timeout=3600,
)
def build_smpo_dataset(
    n_remove: int = 1900,
    n_keep: int = 1150,
    n_fix_box: int = 1150,
    n_val: int = 120,
    k_samples: int = 4,
    seed: int = 27,
    force: bool = False,
) -> dict[str, Any]:
    import httpx
    from datasets import Dataset, DatasetDict, Features, Image as HFImage, Sequence, Value, load_from_disk
    from PIL import Image

    if SMPO_DS.exists() and not force:
        ds_existing = load_from_disk(str(SMPO_DS))
        return {"status": "exists", "train": len(ds_existing["train"]), "val": len(ds_existing["validation"])}

    t0 = time.time()
    rng = random.Random(seed)
    ds2b = load_from_disk(str(STAGE2B_DS))
    print(f"[stage3-data] Loaded {STAGE2B_DS}: train={len(ds2b['train'])}, val={len(ds2b['validation'])}")

    # Stratify candidate review prompts from train (balanced remove / keep / fix_box, mixing MEVA + VisDrone)
    buckets: dict[tuple[str, str], list[int]] = {}
    for idx in range(len(ds2b["train"])):
        row = ds2b["train"][idx]
        task = row.get("task", "")
        if any(tok in task for tok in ("zoom", "add", "activity", "coco", "ocr", "vqa")):
            continue
        conv = json.loads(row["conversation"])
        if len(conv) < 2 or conv[-1].get("role") != "assistant":
            continue
        gt_raw = conv[-1]["content"]
        gt_str = gt_raw if isinstance(gt_raw, str) else "".join(p.get("text", "") for p in gt_raw if isinstance(p, dict))
        gt_obj = _extract_json(gt_str)
        if not gt_obj:
            continue
        dec = _classify_review_task(task, gt_obj)
        if dec is None:
            continue
        src = "visdrone" if "visdrone" in task or "visdrone" in str(row.get("source", "")) else "meva"
        buckets.setdefault((dec, src), []).append(idx)

    print("[stage3-data] Available train review pools:", {f"{k[0]}_{k[1]}": len(v) for k, v in sorted(buckets.items())})

    def _pick(dec: str, total: int, meva_frac: float) -> list[int]:
        m_pool = list(buckets.get((dec, "meva"), []))
        v_pool = list(buckets.get((dec, "visdrone"), []))
        rng.shuffle(m_pool)
        rng.shuffle(v_pool)
        n_m = min(len(m_pool), int(total * meva_frac))
        n_v = min(len(v_pool), total - n_m)
        picked = m_pool[:n_m] + v_pool[:n_v]
        if len(picked) < total:
            rem = m_pool[n_m:] + v_pool[n_v:]
            rng.shuffle(rem)
            picked.extend(rem[: total - len(picked)])
        return picked

    # MEVA-weighted on remove (where CCTV FPs live), 55/45 MEVA/VisDrone on keep & fix_box
    train_indices = (
        _pick("remove", n_remove, 0.70)
        + _pick("keep", n_keep, 0.55)
        + _pick("fix_box", n_fix_box, 0.55)
    )
    rng.shuffle(train_indices)

    val_buckets: dict[str, list[int]] = {"remove": [], "keep": [], "fix_box": []}
    for idx in range(len(ds2b["validation"])):
        row = ds2b["validation"][idx]
        task = row.get("task", "")
        if any(tok in task for tok in ("zoom", "add", "activity")):
            continue
        conv = json.loads(row["conversation"])
        gt_raw = conv[-1]["content"]
        gt_str = gt_raw if isinstance(gt_raw, str) else "".join(p.get("text", "") for p in gt_raw if isinstance(p, dict))
        gt_obj = _extract_json(gt_str)
        if gt_obj and gt_obj.get("decision") in val_buckets:
            val_buckets[gt_obj["decision"]].append(idx)
    val_indices: list[int] = []
    for dec, cap in [("remove", n_val // 2), ("keep", n_val // 4), ("fix_box", n_val - (n_val // 2) - (n_val // 4))]:
        pool = list(val_buckets[dec])
        rng.shuffle(pool)
        val_indices.extend(pool[:cap])
    rng.shuffle(val_indices)

    print(f"[stage3-data] Selected prompts: train={len(train_indices)}, val={len(val_indices)}")

    # Launch vLLM serving Stage 2b checkpoint-501
    port = 8017
    cmd = [
        "vllm", "serve", str(STAGE2B_CKPT),
        "--served-model-name", "nemotron-stage2b",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--trust-remote-code",
        "--mamba-ssm-cache-dtype", "float32",
        "--max-model-len", "8192",
        "--gpu-memory-utilization", "0.90",
        "--limit-mm-per-prompt", '{"image": 4}',
    ]
    vllm_log = open("/tmp/vllm_stage3_rollout.log", "w")
    proc = subprocess.Popen(cmd, stdout=vllm_log, stderr=subprocess.STDOUT)

    async def _wait_vllm() -> None:
        t_wait = time.time()
        async with httpx.AsyncClient(timeout=10.0) as client:
            while time.time() - t_wait < 420:
                if proc.poll() is not None:
                    vllm_log.flush()
                    raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n" + Path("/tmp/vllm_stage3_rollout.log").read_text()[-2500:])
                try:
                    r = await client.get(f"http://127.0.0.1:{port}/health")
                    if r.status_code == 200:
                        print(f"[stage3-data] vLLM ready in {time.time() - t_wait:.1f}s")
                        return
                except Exception:
                    pass
                await asyncio.sleep(2.0)
        raise TimeoutError("vLLM failed to start within 420s")

    async def _rollout_split(split_name: str, split_ds, indices: list[int]) -> tuple[list[dict], dict[str, Any]]:
        sem = asyncio.Semaphore(32)
        stats = Counter()
        reward_gaps: list[float] = []
        iou_gaps: list[float] = []
        out_rows: list[dict] = []
        t_s = time.time()
        done = 0

        async with httpx.AsyncClient(timeout=180.0) as client:
            async def _one(row_idx: int) -> dict | None:
                nonlocal done
                row = split_ds[row_idx]
                conv = json.loads(row["conversation"])
                vllm_msgs, smpo_prompt, img_bytes_list, gt_text, user_text = _unpack_conv_for_smpo_and_vllm(conv)
                gt_obj = _extract_json(gt_text)
                if not gt_obj or not img_bytes_list:
                    return None
                dec = gt_obj.get("decision", "unknown")

                payload = {
                    "model": "nemotron-stage2b",
                    "messages": vllm_msgs,
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "max_tokens": 128,
                    "n": k_samples,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                async with sem:
                    try:
                        resp = await client.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=payload)
                        resp.raise_for_status()
                        choices = resp.json().get("choices", [])
                    except Exception:
                        stats["req_errors"] += 1
                        return None

                scored: list[tuple[float, str]] = []
                for ch in choices:
                    txt = (ch.get("message", {}).get("content") or "").strip()
                    r, _ = _grade_review(txt, gt_obj)
                    scored.append((r, txt))
                if not scored:
                    return None

                scored.sort(key=lambda x: x[0])
                min_r, worst_txt = scored[0]
                max_r, best_txt = scored[-1]

                # Build (chosen, rejected) pair
                if min_r < 0.85:
                    # True on-policy mistake from Stage 2b!
                    rejected_txt = worst_txt
                    if max_r >= 0.85 and (max_r - min_r) >= 0.20:
                        chosen_txt = best_txt
                        chosen_r = max_r
                        stats[f"{dec}_onpolicy_both"] += 1
                    else:
                        chosen_txt = gt_text
                        chosen_r = 1.0
                        stats[f"{dec}_onpolicy_rej_gt_chosen"] += 1
                    reward_gaps.append(chosen_r - min_r)
                    if dec == "fix_box":
                        iou_gaps.append(chosen_r - max(0.0, min_r))
                else:
                    # All K rollouts were already >= 0.85: keep balanced signal with a hard negative
                    chosen_txt = gt_text
                    rejected_txt = _synthetic_hard_rejected(gt_obj, user_text, rng)
                    rej_r, _ = _grade_review(rejected_txt, gt_obj)
                    stats[f"{dec}_all_correct_synth_rej"] += 1
                    reward_gaps.append(1.0 - rej_r)

                if chosen_txt.strip() == rejected_txt.strip():
                    stats["skipped_identical"] += 1
                    return None

                stats[f"kept_{dec}"] += 1
                done += 1
                if done % 500 == 0:
                    print(f"[stage3-data:{split_name}] {done}/{len(indices)} done in {time.time() - t_s:.1f}s errs={stats['req_errors']}")

                return {
                    "prompt": smpo_prompt,
                    "chosen": [{"role": "assistant", "content": [{"type": "text", "text": chosen_txt}]}],
                    "rejected": [{"role": "assistant", "content": [{"type": "text", "text": rejected_txt}]}],
                    "images": [{"bytes": b, "path": None} for b in img_bytes_list],
                    "task": dec,
                }

            results = await asyncio.gather(*[_one(i) for i in indices])
            for item in results:
                if item is not None:
                    out_rows.append(item)

        summary = {
            "rows": len(out_rows),
            "counts": dict(stats),
            "mean_reward_gap": round(sum(reward_gaps) / max(1, len(reward_gaps)), 4),
            "mean_fixbox_iou_gap": round(sum(iou_gaps) / max(1, len(iou_gaps)), 4),
            "seconds": round(time.time() - t_s, 1),
        }
        return out_rows, summary

    try:
        asyncio.run(_wait_vllm())
        train_rows, train_summary = asyncio.run(_rollout_split("train", ds2b["train"], train_indices))
        val_rows, val_summary = asyncio.run(_rollout_split("val", ds2b["validation"], val_indices))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()
        vllm_log.close()

    print("[stage3-data] Train summary:", json.dumps(train_summary, indent=2))
    print("[stage3-data] Val summary:", json.dumps(val_summary, indent=2))

    # Build Arrow DatasetDict with explicit Sequence(Image()) feature so SMPO's VLM detector triggers cleanly
    def _to_ds(rows: list[dict]) -> Dataset:
        ds = Dataset.from_list(rows)
        ds = ds.cast_column("images", Sequence(HFImage()))
        return ds

    dd = DatasetDict({
        "train": _to_ds(train_rows),
        "validation": _to_ds(val_rows),
    })
    if SMPO_DS.exists():
        import shutil
        shutil.rmtree(SMPO_DS)
    dd.save_to_disk(str(SMPO_DS))
    (SMPO_DS / "stage3_summary.json").write_text(
        json.dumps({"train": train_summary, "val": val_summary, "total_seconds": round(time.time() - t0, 1)}, indent=2)
    )
    volume.commit()
    return {"dataset": str(SMPO_DS), "train": train_summary, "val": val_summary}


@app.function(
    image=train_image,
    gpu="H200:4",
    volumes={str(ROOT): volume},
    timeout=7200,
)
def train_smpo() -> dict[str, Any]:
    os.chdir("/workspace")
    t0 = time.time()

    # Quick 1-row preflight check of tokenize_vlm_preference_row on Nemotron-H processor
    from datasets import load_from_disk
    from transformers import AutoProcessor
    from halo.data.pipeline.preferences import tokenize_vlm_preference_row

    ds = load_from_disk(str(SMPO_DS))
    proc = AutoProcessor.from_pretrained(str(STAGE2B_CKPT), trust_remote_code=False)
    sample = ds["train"][0]
    tok_row = tokenize_vlm_preference_row(
        sample,
        proc,
        max_prompt_length=7680,
        max_completion_length=512,
        truncation_mode="keep_end",
    )
    print(
        f"[stage3-smpo] Preflight OK: images={len(tok_row['images'])}, "
        f"chosen_ids={len(tok_row['chosen_input_ids'])}, rejected_ids={len(tok_row['rejected_input_ids'])}, "
        f"overlap={tok_row['prompt_overlap']}"
    )

    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "/workspace/scripts/training/preference/smpo.py",
        str(CONFIG_PATH),
    ]
    print("[stage3-smpo] Launching:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    volume.commit()

    ckpts = sorted(SMPO_CKPT.glob("checkpoint-*"))
    return {
        "wall_seconds": round(time.time() - t0, 1),
        "checkpoints": [str(c) for c in ckpts],
    }


@app.local_entrypoint()
def main(build_only: bool = False, train_only: bool = False, force_build: bool = False):
    if not train_only:
        res_data = build_smpo_dataset.remote(force=force_build)
        print("Stage 3 dataset ready:", json.dumps(res_data, indent=2))
    if not build_only:
        res_train = train_smpo.remote()
        print("Stage 3 SMPO training complete:", json.dumps(res_train, indent=2))
