"""Qwen3.6-35B-A3B Stage 3b HL SFT on identical 6,255-row VAL_80 + VisDrone dataset (whitehalo==1.3.1).

Step 1 (H200:4): Train LoRA (attention + GatedDeltaNet) on /mnt/halo/nemotron-stage3-hl-v1.
Step 2 (H200): Merge LoRA adapter into Qwen/Qwen3.6-35B-A3B -> /mnt/halo/qwen36-35b-stage3-hl-v1-merged.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "halo-qwen36-35b-stage3-hl"
VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
CKPT_DIR = ROOT / "qwen36-35b-stage3-hl-v1-ckpt"
MERGED_DIR = ROOT / "qwen36-35b-stage3-hl-v1-merged"
CONFIG_PATH = Path("/root/qwen36_35b_stage3_hl.yaml")
HALO_131_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)

train_image = (
    modal.Image.from_registry(HALO_131_IMAGE, add_python=None)
    .entrypoint([])
    .add_local_file(
        str(Path(__file__).resolve().parent / "qwen36_35b_stage3_hl.yaml"),
        remote_path=str(CONFIG_PATH),
    )
)


@app.function(
    image=train_image,
    gpu="H200:4",
    volumes={str(ROOT): volume},
    cpu=16,
    memory=131072,
    timeout=5400,
)
def train_s3b() -> dict[str, Any]:
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["HF_HOME"] = "/mnt/halo/hf"
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf_datasets_cache"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    t0 = time.time()

    cmd = [
        "torchrun",
        "--nproc_per_node=4",
        "/workspace/scripts/training/sft.py",
        str(CONFIG_PATH),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    volume.commit()
    ckpts = sorted(str(p) for p in CKPT_DIR.glob("checkpoint-*"))
    res = {"wall_seconds": round(time.time() - t0, 1), "checkpoints": ckpts}
    print("Qwen3.6-35B-A3B Stage 3b SFT complete:", json.dumps(res, indent=2), flush=True)
    return res


@app.function(
    image=train_image,
    gpu="H200",
    volumes={str(ROOT): volume},
    cpu=16,
    memory=196608,
    timeout=3600,
)
def merge_s3b() -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    os.environ["HF_HOME"] = "/mnt/halo/hf"
    t0 = time.time()
    ckpts = sorted(CKPT_DIR.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    adapter_dir = ckpts[-1]
    if MERGED_DIR.exists():
        shutil.rmtree(MERGED_DIR)
    MERGED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading Qwen/Qwen3.6-35B-A3B (bf16, cpu)...", flush=True)
    base = AutoModelForImageTextToText.from_pretrained(
        "Qwen/Qwen3.6-35B-A3B",
        dtype=torch.bfloat16,
        device_map="cpu",
    )
    print(f"Applying PEFT adapter {adapter_dir}...", flush=True)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = model.merge_and_unload()
    print(f"Saving merged model to {MERGED_DIR}...", flush=True)
    merged.save_pretrained(str(MERGED_DIR), safe_serialization=True)
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3.6-35B-A3B")
    proc.save_pretrained(str(MERGED_DIR))

    volume.commit()
    res = {"adapter": str(adapter_dir), "merged_dir": str(MERGED_DIR), "wall_seconds": round(time.time() - t0, 1)}
    print("Qwen3.6-35B-A3B Stage 3b merge complete:", json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def main(merge_only: bool = False):
    if not merge_only:
        print("Train result:", json.dumps(train_s3b.remote(), indent=2))
    print("Merge result:", json.dumps(merge_s3b.remote(), indent=2))
