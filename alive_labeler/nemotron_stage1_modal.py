"""Build Stage 1 dataset, run whitehalo==1.3.0 projector alignment, and evaluate on Modal."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
from pathlib import Path
from statistics import mean
from time import monotonic

import modal

VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
DATASET_DIR = ROOT / "nemotron-stage1-v1"
CONFIG_PATH = Path("/root/nemotron-stage1.yaml")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("nemotron-lightning-stage1")
volume = modal.Volume.from_name(VOLUME_NAME, version=2)
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .pip_install("whitehalo==1.3.0")
    .env(
        {
            "HALO_IN_CONTAINER": "1",
            "HALO_DATA_ROOT": str(ROOT),
            "HF_HOME": str(ROOT / "hf"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(Path(__file__).with_name("nemotron_stage1.yaml"), str(CONFIG_PATH))
    .add_local_file(Path(__file__).with_name("nemotron_stage1_data.py"), "/root/nemotron_stage1_data.py")
)


@app.function(
    image=image,
    volumes={str(ROOT): volume},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
    cpu=8,
    memory=32768,
    timeout=3600,
)
def build_data(force: bool = False, scale: float = 1.0):
    import sys  # noqa: PLC0415

    sys.path.insert(0, "/root")
    from nemotron_stage1_data import build_stage1_dataset  # noqa: PLC0415
    from transformers import AutoProcessor  # noqa: PLC0415

    sentinel = DATASET_DIR / "build_summary.json"
    if sentinel.is_file() and not force:
        return json.loads(sentinel.read_text())

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    started = monotonic()
    summary = build_stage1_dataset(DATASET_DIR, scale=scale)

    # Verify Nemotron's processor renders a 2-turn zoom-tool row cleanly
    from datasets import load_from_disk  # noqa: PLC0415

    ds = load_from_disk(str(DATASET_DIR))["validation"]
    zoom_row = next(r for r in ds if r["metadata"]["task"] == "coco_zoom_add")
    conv = json.loads(zoom_row["conversation"])
    tools = json.loads(zoom_row["tools"])
    for msg in conv:
        if isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "image":
                    part["image"] = "dummy"
    proc = AutoProcessor.from_pretrained(str(ROOT / "nemotron-lightning-vision-init"), trust_remote_code=False)
    rendered = proc.apply_chat_template(conv, tools=tools, tokenize=False)
    if "<tool_call>" not in rendered or "<tool_response>" not in rendered or rendered.count("<image>") != 2:
        raise ValueError(f"Zoom tool render check failed: images={rendered.count('<image>')}")

    summary["build_seconds"] = round(monotonic() - started, 1)
    summary["zoom_render_verified"] = True
    sentinel.write_text(json.dumps(summary, indent=2) + "\n")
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
        ["torchrun", "--nproc_per_node=4", "/workspace/scripts/training/sft.py", str(CONFIG_PATH)],
        check=False,
    )
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"Halo sft.py exited with {result.returncode}")

    out_dir = Path(config["output_dir"])
    ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    final_ckpt = ckpts[-1]
    state = json.loads((final_ckpt / "trainer_state.json").read_text())
    train_losses = [e["loss"] for e in state["log_history"] if "loss" in e]
    eval_losses = [
        {"step": e["step"], "eval_loss": e["eval_loss"]}
        for e in state["log_history"]
        if "eval_loss" in e
    ]
    report = {
        "checkpoint": str(final_ckpt),
        "global_step": state["global_step"],
        "train_seconds": round(monotonic() - started, 1),
        "first_loss": train_losses[0] if train_losses else None,
        "last_loss": train_losses[-1] if train_losses else None,
        "min_loss": min(train_losses) if train_losses else None,
        "eval_losses": eval_losses,
        "num_logged_steps": len(train_losses),
    }
    (ROOT / "nemotron-stage1-v1-train-report.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


def _decode_conv_images(msgs: list[dict]) -> list[dict]:
    from PIL import Image  # noqa: PLC0415

    out = []
    for m in msgs:
        m2 = dict(m)
        if isinstance(m2.get("content"), list):
            parts = []
            for p in m2["content"]:
                if isinstance(p, dict) and p.get("type") == "image":
                    raw = base64.b64decode(p["image"].split(",", 1)[1])
                    parts.append({"type": "image", "image": Image.open(io.BytesIO(raw)).convert("RGB")})
                else:
                    parts.append(p)
            m2["content"] = parts
        out.append(m2)
    return out


def _box_iou(a: list[int | float], b: list[int | float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, aa + ab - inter)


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
def evaluate(checkpoint: str = "", limit_per_task: int = 4):
    from collections import Counter  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from datasets import load_from_disk  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    if not checkpoint:
        out_dir = ROOT / "nemotron-stage1-v1-ckpt"
        ckpts = sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        checkpoint = str(ckpts[-1])

    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False
    ).eval()

    val = load_from_disk(str(DATASET_DIR))["validation"]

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

    seen_per_task: Counter[str] = Counter()
    zoom_total = zoom_valid_call = zoom_add_json_ok = 0
    zoom_add_ious: list[float] = []
    review_total = review_exact = 0
    fix_ious: list[float] = []
    ground_total = ground_json_ok = 0
    ocr_total = ocr_json_ok = 0
    vqa_total = vqa_match = 0
    samples: list[dict] = []

    for idx in range(len(val)):
        row = val[idx]
        task = row["metadata"]["task"]
        if limit_per_task > 0 and seen_per_task[task] >= limit_per_task:
            continue
        seen_per_task[task] += 1
        conv = _decode_conv_images(json.loads(row["conversation"]))
        tools = json.loads(row["tools"]) or None

        if task in ("coco_zoom_add", "coco_zoom_empty"):
            zoom_total += 1
            turn1 = generate(conv[:1], tools, max_new_tokens=64)
            if "<function=zoom>" in turn1 and "<parameter=x1>" in turn1:
                zoom_valid_call += 1
            turn2 = generate(conv[:3], tools, max_new_tokens=96)
            try:
                pred = json.loads(turn2)
                gold = json.loads(conv[3]["content"])
                if isinstance(pred, list):
                    zoom_add_json_ok += 1
                    if gold and pred and isinstance(pred[0], dict) and "box" in pred[0]:
                        zoom_add_ious.append(_box_iou(pred[0]["box"], gold[0]["box"]))
            except Exception:
                pass
            if len(samples) < 4:
                samples.append({"task": task, "turn1": turn1[:200], "turn2": turn2[:200], "gold": conv[3]["content"]})
        elif task in ("coco_keep", "coco_fix_box", "coco_remove"):
            review_total += 1
            pred_s = generate(conv[:1], None, max_new_tokens=64)
            gold = json.loads(conv[1]["content"])
            try:
                pred = json.loads(pred_s)
                if pred.get("decision") == gold["decision"]:
                    review_exact += 1
                if gold["decision"] == "fix_box" and isinstance(pred.get("box"), list) and len(pred["box"]) == 4:
                    fix_ious.append(_box_iou(pred["box"], gold["box"]))
            except Exception:
                pass
        elif task == "coco_ground":
            ground_total += 1
            pred_s = generate(conv[:1], None, max_new_tokens=160)
            try:
                if isinstance(json.loads(pred_s), list):
                    ground_json_ok += 1
            except Exception:
                pass
        elif task.startswith("ocr_"):
            ocr_total += 1
            pred_s = generate(conv[:1], None, max_new_tokens=160)
            try:
                if isinstance(json.loads(pred_s), list):
                    ocr_json_ok += 1
            except Exception:
                pass
        elif task.startswith("vqa_"):
            vqa_total += 1
            pred_s = generate(conv[:1], None, max_new_tokens=48)
            gold_s = conv[1]["content"].strip().lower().rstrip(".")
            if gold_s and gold_s in pred_s.lower():
                vqa_match += 1
        print(f"[eval] done {sum(seen_per_task.values())} ({task})", flush=True)

    # Also run 2 zero-shot MEVA val rows to see baseline CCTV transfer before Stage 2
    meva_samples = []
    meva_path = ROOT / "meva-zoom-v2"
    if meva_path.exists():
        mval = load_from_disk(str(meva_path))["validation"]
        for i in (0, len(mval) - 1):
            mrow = mval[i]
            mconv = _decode_conv_images(json.loads(mrow["conversation"]))
            mtools = json.loads(mrow["tools"]) or None
            pred_s = generate(mconv[:1], mtools, max_new_tokens=128)
            meva_samples.append(
                {
                    "type": mrow["metadata"].get("type"),
                    "clip": mrow["metadata"].get("clip"),
                    "pred": pred_s[:240],
                    "gold": mconv[1].get("content") or str(mconv[1].get("tool_calls"))[:200],
                }
            )

    report = {
        "checkpoint": checkpoint,
        "val_rows": len(val),
        "zoom_tool_call_valid": f"{zoom_valid_call}/{zoom_total}",
        "zoom_turn2_json_valid": f"{zoom_add_json_ok}/{zoom_total}",
        "zoom_add_mean_iou": round(mean(zoom_add_ious), 3) if zoom_add_ious else None,
        "review_decision_acc": f"{review_exact}/{review_total}",
        "fix_box_mean_iou": round(mean(fix_ious), 3) if fix_ious else None,
        "coco_ground_json_valid": f"{ground_json_ok}/{ground_total}",
        "ocr_json_valid": f"{ocr_json_ok}/{ocr_total}",
        "vqa_contains_match": f"{vqa_match}/{vqa_total}",
        "samples": samples,
        "meva_zero_shot_samples": meva_samples,
    }
    (ROOT / "nemotron-stage1-v1-eval.json").write_text(json.dumps(report, indent=2) + "\n")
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
        print(json.dumps(build_data.remote(force=force_data), indent=2))  # noqa: T201
    if build_only:
        return
    if not skip_train and not eval_only:
        print(json.dumps(train.remote(), indent=2))  # noqa: T201
    print(json.dumps(evaluate.remote(), indent=2))  # noqa: T201
