"""Qwen3-VL-4B Stage 3b: Exhaustive VAL_80 CCTV hard-FP + VisDrone calibration.

Merges Qwen/Qwen3-VL-4B-Instruct with our meva-zoom-v2-lora/checkpoint-2251
adapter, then runs unmodified whitehalo==1.3.0 SFT on the exact same
/mnt/halo/nemotron-stage3-hl-v1 dataset (3x VAL_80 + 1,800 VisDrone replay,
zero TEST_116 overlap) and saves a merged checkpoint for clean vLLM evaluation.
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

APP_NAME = "halo-qwen-stage3-hl"
VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
STAGE3_HL_DS = ROOT / "nemotron-stage3-hl-v1"
QWEN_BASE = "Qwen/Qwen3-VL-4B-Instruct"
QWEN_REV = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
QWEN_ZOOM_LORA = ROOT / "meva-zoom-v2-lora" / "checkpoint-2251"
QWEN_STAGE3_OUT = ROOT / "qwen-stage3-hl-v1-ckpt"
QWEN_STAGE3_MERGED = ROOT / "qwen-stage3-hl-v1-merged"
CONFIG_PATH = Path("/root/qwen_stage3_hl.yaml")
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)

train_image = (
    modal.Image.from_registry(HALO_IMAGE, add_python=None)
    .entrypoint([])
    .add_local_file(
        str(Path(__file__).with_name("qwen_stage3_hl.yaml")),
        remote_path=str(CONFIG_PATH),
    )
)


@app.function(
    image=train_image,
    gpu="H200:2",
    volumes={str(ROOT): volume},
    timeout=5400,
)
def train_qwen_stage3_hl() -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    t0 = time.time()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    assert (STAGE3_HL_DS / "dataset_dict.json").exists(), f"Missing dataset: {STAGE3_HL_DS}"
    assert QWEN_ZOOM_LORA.exists(), f"Missing Qwen Zoom LoRA: {QWEN_ZOOM_LORA}"

    # 1. Merge base Qwen3-VL-4B + meva-zoom-v2-lora into /tmp/qwen_zoom_v2_merged
    tmp_base = Path("/tmp/qwen_zoom_v2_merged")
    if tmp_base.exists():
        shutil.rmtree(tmp_base)
    print(f"Merging {QWEN_BASE} + {QWEN_ZOOM_LORA} -> {tmp_base} ...", flush=True)
    base_model = AutoModelForImageTextToText.from_pretrained(
        QWEN_BASE,
        revision=QWEN_REV,
        torch_dtype=torch.bfloat16,
    )
    peft_model = PeftModel.from_pretrained(base_model, str(QWEN_ZOOM_LORA))
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(tmp_base))
    proc = AutoProcessor.from_pretrained(str(QWEN_ZOOM_LORA))
    proc.save_pretrained(str(tmp_base))
    del merged, peft_model, base_model
    torch.cuda.empty_cache()
    print(f"Merged Zoom LoRA base in {time.time() - t0:.1f}s", flush=True)

    # 2. Run unmodified whitehalo==1.3.0 SFT on 2x H200
    if QWEN_STAGE3_OUT.exists():
        shutil.rmtree(QWEN_STAGE3_OUT)
    cmd = [
        "torchrun",
        "--nproc_per_node=2",
        "/workspace/scripts/training/sft.py",
        str(CONFIG_PATH),
    ]
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    ckpts = sorted(QWEN_STAGE3_OUT.glob("checkpoint-*"))
    assert ckpts, f"No checkpoints saved in {QWEN_STAGE3_OUT}"
    final_lora = ckpts[-1]

    # 3. Merge final LoRA into standalone HF checkpoint for zero-friction vLLM eval
    if QWEN_STAGE3_MERGED.exists():
        shutil.rmtree(QWEN_STAGE3_MERGED)
    print(f"Merging {tmp_base} + {final_lora} -> {QWEN_STAGE3_MERGED} ...", flush=True)
    m_base = AutoModelForImageTextToText.from_pretrained(str(tmp_base), torch_dtype=torch.bfloat16)
    m_peft = PeftModel.from_pretrained(m_base, str(final_lora))
    m_final = m_peft.merge_and_unload()
    m_final.save_pretrained(str(QWEN_STAGE3_MERGED))
    proc.save_pretrained(str(QWEN_STAGE3_MERGED))
    volume.commit()

    res = {
        "wall_seconds": round(time.time() - t0, 1),
        "lora_checkpoint": str(final_lora),
        "merged_checkpoint": str(QWEN_STAGE3_MERGED),
    }
    print("Qwen Stage 3 HL complete:", json.dumps(res, indent=2), flush=True)
    return res


@app.local_entrypoint()
def main():
    res = train_qwen_stage3_hl.remote()
    print("Qwen Stage 3 HL result:", json.dumps(res, indent=2))
