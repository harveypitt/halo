"""Modal runner for Nemotron 3.5 Lightning Stage 2 CCTV + COCO replay SFT.

Unfreezes C-RADIOv4-H (`vision_model`), `multi_modal_projector`, and
`vision_final_layernorm` alongside Lightning `language_model` LoRA (attention,
Mamba, and native grouped expert-LoRA) via unmodified `whitehalo==1.3.0`.
"""

from __future__ import annotations

import base64
import io
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from time import monotonic

import modal

VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
MEVA_DIR = ROOT / "meva-zoom-v2"
STAGE1_DIR = ROOT / "nemotron-stage1-v1"
DATASET_DIR = ROOT / "nemotron-stage2-v1"
CONFIG_PATH = Path("/root/nemotron-stage2.yaml")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("nemotron-stage2-cctv-sft")
volume = modal.Volume.from_name(VOLUME_NAME)

image = (
    modal.Image.from_registry(IMAGE, add_python=None)
    .entrypoint([])
    .add_local_file(
        Path(__file__).with_name("nemotron_stage2.yaml"),
        str(CONFIG_PATH),
    )
)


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


@app.function(
    image=image,
    volumes={str(ROOT): volume},
    cpu=8,
    memory=32768,
    timeout=1800,
)
def build_data(force: bool = False, coco_replay: int = 1500, val_limit: int = 256):
    from datasets import Dataset, DatasetDict, Features, Value, load_from_disk  # noqa: PLC0415
    from transformers import AutoProcessor  # noqa: PLC0415

    summary_path = DATASET_DIR / "stage2-summary.json"
    if summary_path.exists() and not force:
        return json.loads(summary_path.read_text())

    started = monotonic()
    meva = load_from_disk(str(MEVA_DIR))
    stage1_train = load_from_disk(str(STAGE1_DIR))["train"]

    rng = random.Random(27)

    # 1. All MEVA zoom-v2 train rows
    meva_train_rows = [_normalize_row(meva["train"][i], default_source="meva-zoom-v2") for i in range(len(meva["train"]))]

    # 2. Sample ~15% COCO replay rows from Stage 1 (keep general grounding/zoom/review sharp)
    coco_indices = [
        i
        for i in range(len(stage1_train))
        if str((stage1_train[i].get("metadata") or {}).get("task", "")).startswith("coco_")
    ]
    rng.shuffle(coco_indices)
    chosen_coco = coco_indices[: min(coco_replay, len(coco_indices))]
    coco_rows = [_normalize_row(stage1_train[i], default_source="coco-replay") for i in chosen_coco]

    train_rows = meva_train_rows + coco_rows
    rng.shuffle(train_rows)

    # 3. Stratified MEVA validation subset for fast periodic eval during training
    by_task: dict[str, list[int]] = defaultdict(list)
    meva_val = meva["validation"]
    for i in range(len(meva_val)):
        meta = meva_val[i].get("metadata") or {}
        task = str(meta.get("task") or meta.get("type") or meta.get("row_type") or "unknown")
        by_task[task].append(i)

    val_indices: list[int] = []
    per_bucket = max(1, val_limit // max(1, len(by_task)))
    for task, idxs in sorted(by_task.items()):
        rng.shuffle(idxs)
        val_indices.extend(idxs[:per_bucket])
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
    ds_dict.save_to_disk(str(DATASET_DIR), max_shard_size="250MB")

    # Verify Nemotron chat template renders a MEVA zoom-tool row cleanly
    ckpt_dir = ROOT / "nemotron-stage1-v1-ckpt" / "checkpoint-344"
    processor = AutoProcessor.from_pretrained(str(ckpt_dir), trust_remote_code=False)
    zoom_ok = False
    for r in val_rows:
        tools = json.loads(r["tools"])
        if tools:
            conv = json.loads(r["conversation"])
            for msg in conv:
                if isinstance(msg.get("content"), list):
                    for part in msg["content"]:
                        if part.get("type") == "image":
                            part["image"] = "dummy"
            rendered = processor.apply_chat_template(conv, tools=tools, tokenize=False)
            assert "<tool_call>" in rendered and "<tool_response>" in rendered
            assert rendered.count("<image>") >= 2
            zoom_ok = True
            break

    summary = {
        "dataset_dir": str(DATASET_DIR),
        "meva_train_rows": len(meva_train_rows),
        "coco_replay_rows": len(coco_rows),
        "total_train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_tasks": dict(Counter(r["metadata"]["task"] for r in train_rows)),
        "val_tasks": dict(Counter(r["metadata"]["task"] for r in val_rows)),
        "zoom_render_verified": zoom_ok,
        "build_seconds": round(monotonic() - started, 1),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    volume.commit()
    return summary


@app.function(
    image=image,
    volumes={str(ROOT): volume},
    gpu="H200:4",
    cpu=32,
    memory=262144,
    timeout=7200,
    startup_timeout=600,
)
def train():
    import subprocess  # noqa: PLC0415

    import yaml  # noqa: PLC0415

    started = monotonic()
    config = yaml.safe_load(CONFIG_PATH.read_text())
    os.chdir("/workspace")
    result = subprocess.run(
        [
            "torchrun",
            "--nproc_per_node=4",
            "/workspace/scripts/training/sft.py",
            str(CONFIG_PATH),
        ],
        check=False,
    )
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"Halo sft.py exited with {result.returncode}")

    out_dir = Path(config["output_dir"])
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    latest = ckpts[-1] if ckpts else out_dir
    state_path = latest / "trainer_state.json"
    report: dict = {"checkpoint": str(latest), "train_seconds": round(monotonic() - started, 1)}
    if state_path.exists():
        state = json.loads(state_path.read_text())
        logs = state.get("log_history", [])
        train_losses = [e["loss"] for e in logs if "loss" in e]
        eval_losses = [
            {
                "step": e.get("step"),
                "eval_loss": e["eval_loss"],
                "eval_mean_token_accuracy": e.get("eval_mean_token_accuracy"),
            }
            for e in logs
            if "eval_loss" in e
        ]
        report.update(
            {
                "global_step": state.get("global_step"),
                "first_loss": train_losses[0] if train_losses else None,
                "last_loss": train_losses[-1] if train_losses else None,
                "min_loss": min(train_losses) if train_losses else None,
                "eval_losses": eval_losses,
                "num_logged_steps": len(train_losses),
            }
        )
    report_path = ROOT / "nemotron-stage2-v1-train-report.json"
    report_path.write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


def _decode_conv_images(conv: list[dict]) -> list[dict]:
    from PIL import Image  # noqa: PLC0415

    out = []
    for msg in conv:
        m = dict(msg)
        content = m.get("content")
        if isinstance(content, list):
            new_parts = []
            for part in content:
                if part.get("type") == "image":
                    uri = part.get("image", "")
                    if isinstance(uri, str) and uri.startswith("data:image/"):
                        b64 = uri.split(",", 1)[1]
                        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
                        new_parts.append({"type": "image", "image": img})
                    else:
                        new_parts.append(part)
                else:
                    new_parts.append(part)
            m["content"] = new_parts
        out.append(m)
    return out


def _box_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


@app.function(
    image=image,
    volumes={str(ROOT): volume},
    gpu="H200",
    cpu=12,
    memory=131072,
    timeout=2400,
    startup_timeout=600,
)
def evaluate(checkpoint: str = "", limit_per_type: int = 12):
    import torch  # noqa: PLC0415
    from datasets import load_from_disk  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    if not checkpoint:
        out_dir = ROOT / "nemotron-stage2-v1-ckpt"
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        checkpoint = str(ckpts[-1])

    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False
    ).eval()

    meva_val = load_from_disk(str(MEVA_DIR))["validation"]

    def generate(msgs: list[dict], tools: list | None, max_new_tokens: int = 128) -> str:
        kwargs = {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": False,
            "return_tensors": "pt",
            "return_dict": True,
        }
        if tools:
            kwargs["tools"] = tools
        inputs = processor.apply_chat_template(msgs, **kwargs).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return _strip_think(processor.decode(ids[0, inputs.input_ids.shape[-1] :], skip_special_tokens=True))

    seen: Counter[str] = Counter()
    decision_counts: dict[str, Counter[str]] = defaultdict(Counter)
    fix_ious: list[float] = []
    add_turn1_ok = add_turn2_json_ok = add_total = 0
    add_ious: list[float] = []
    empty_turn1_ok = empty_exact_ok = empty_total = 0
    activity_total = activity_json_ok = activity_exact_ok = 0
    samples: list[dict] = []

    for idx in range(len(meva_val)):
        row = meva_val[idx]
        meta = row.get("metadata") or {}
        rtype = str(meta.get("type") or meta.get("task") or "unknown")
        if limit_per_type > 0 and seen[rtype] >= limit_per_type:
            continue
        seen[rtype] += 1
        conv = _decode_conv_images(json.loads(row["conversation"]))
        tools = json.loads(row.get("tools") or "[]") or None

        if rtype in ("keep", "fix_box", "remove"):
            pred_s = generate(conv[:1], None, max_new_tokens=80)
            gold = json.loads(conv[1]["content"])
            pred_dec = "invalid_json"
            try:
                pred = json.loads(pred_s)
                pred_dec = str(pred.get("decision", "missing"))
                if rtype == "fix_box" and isinstance(pred.get("box"), list) and len(pred["box"]) == 4:
                    fix_ious.append(_box_iou(pred["box"], gold["box"]))
            except Exception:
                pass
            decision_counts[rtype][pred_dec] += 1
            if len(samples) < 6:
                samples.append({"type": rtype, "pred": pred_s[:200], "gold": conv[1]["content"]})
        elif rtype == "add":
            add_total += 1
            t1 = generate(conv[:1], tools, max_new_tokens=64)
            if "<function=zoom>" in t1 and "<parameter=x1>" in t1:
                add_turn1_ok += 1
            t2 = generate(conv[:3], tools, max_new_tokens=128)
            try:
                pred = json.loads(t2)
                gold = json.loads(conv[3]["content"])
                if isinstance(pred, list):
                    add_turn2_json_ok += 1
                    if pred and gold and isinstance(pred[0], dict) and isinstance(pred[0].get("box"), list):
                        best = max(_box_iou(pred[0]["box"], g["box"]) for g in gold if "box" in g)
                        add_ious.append(best)
            except Exception:
                pass
            if len(samples) < 10:
                samples.append({"type": rtype, "turn1": t1[:160], "turn2": t2[:200], "gold": conv[3]["content"]})
        elif rtype == "empty_add":
            empty_total += 1
            t1 = generate(conv[:1], tools, max_new_tokens=64)
            if "<function=zoom>" in t1 and "<parameter=x1>" in t1:
                empty_turn1_ok += 1
            t2 = generate(conv[:3], tools, max_new_tokens=64)
            try:
                if json.loads(t2) == []:
                    empty_exact_ok += 1
            except Exception:
                pass
        elif rtype == "activity":
            activity_total += 1
            pred_s = generate(conv[:1], None, max_new_tokens=128)
            try:
                pred = json.loads(pred_s)
                gold = json.loads(conv[1]["content"])
                activity_json_ok += 1
                if pred == gold:
                    activity_exact_ok += 1
            except Exception:
                pass
        print(f"[stage2-eval] done {sum(seen.values())} ({rtype})", flush=True)

    review_correct = sum(decision_counts[k][k] for k in ("keep", "fix_box", "remove"))
    review_total = sum(sum(decision_counts[k].values()) for k in ("keep", "fix_box", "remove"))

    report = {
        "checkpoint": checkpoint,
        "evaluated_rows": dict(seen),
        "review_accuracy": f"{review_correct}/{review_total}" if review_total else "0/0",
        "review_confusion": {k: dict(v) for k, v in decision_counts.items()},
        "fix_box_mean_iou": round(sum(fix_ious) / len(fix_ious), 3) if fix_ious else None,
        "fix_box_iou50": f"{sum(x >= 0.5 for x in fix_ious)}/{len(fix_ious)}" if fix_ious else "0/0",
        "add_zoom_call_valid": f"{add_turn1_ok}/{add_total}",
        "add_turn2_json_valid": f"{add_turn2_json_ok}/{add_total}",
        "add_mean_iou": round(sum(add_ious) / len(add_ious), 3) if add_ious else None,
        "add_iou50": f"{sum(x >= 0.5 for x in add_ious)}/{len(add_ious)}" if add_ious else "0/0",
        "empty_add_zoom_call_valid": f"{empty_turn1_ok}/{empty_total}",
        "empty_add_exact_empty": f"{empty_exact_ok}/{empty_total}",
        "activity_json_valid": f"{activity_json_ok}/{activity_total}",
        "activity_exact_match": f"{activity_exact_ok}/{activity_total}",
        "samples": samples,
    }
    report_path = ROOT / "nemotron-stage2-v1-eval.json"
    report_path.write_text(json.dumps(report, indent=2))
    volume.commit()
    return report


@app.local_entrypoint()
def main(
    force_data: bool = False,
    skip_data: bool = False,
    skip_train: bool = False,
    build_only: bool = False,
    eval_only: bool = False,
):
    if not skip_data and not eval_only:
        summary = build_data.remote(force=force_data)
        print(json.dumps(summary, indent=2))
        if build_only:
            return
    if not skip_train and not eval_only:
        train_report = train.remote()
        print(json.dumps(train_report, indent=2))
    eval_report = evaluate.remote()
    print(json.dumps(eval_report, indent=2))
