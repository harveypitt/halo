import base64
import io
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import modal

VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
CONFIG = Path("/root/meva-sft-smoke.yaml")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SEED = 27
app = modal.App("meva-fullframe-halo-smoke")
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
    .add_local_file(Path(__file__).with_suffix(".yaml"), str(CONFIG))
)


def balanced_indices(kinds, seed):
    removes = [i for i, kind in enumerate(kinds) if kind == "remove"]
    cap = kinds.count("keep") + kinds.count("fix_box")
    if not cap or not removes:
        raise ValueError("Expected Remove, Keep or Fix rows")
    chosen = set(random.Random(seed).sample(removes, min(cap, len(removes))))
    return [i for i, kind in enumerate(kinds) if kind != "remove" or i in chosen]


def parse_proposal(text, frame):
    result = json.loads(text)
    if result in ({"decision": "keep"}, {"decision": "remove"}):
        return result
    if isinstance(result, dict) and result.keys() == {"decision", "frame", "box"}:
        box = result["box"]
        if (
            result["decision"] == "fix_box"
            and type(result["frame"]) is int
            and result["frame"] == frame
            and isinstance(box, list)
            and len(box) == 4
            and all(type(v) is int and 0 <= v <= 1000 for v in box)
            and box[0] < box[2]
            and box[1] < box[3]
        ):
            return result
    raise ValueError(f"Invalid proposal output: {text!r}")


@app.function(image=image, volumes={str(ROOT): volume}, cpu=4, memory=16384, timeout=1200)
def prepare():
    import yaml  # noqa: PLC0415
    from datasets import DatasetDict, load_from_disk  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    source = load_from_disk(str(ROOT / "source"))
    kinds = [meta["type"] for meta in source["train"].select_columns("metadata")["metadata"]]
    indices = balanced_indices(kinds, SEED)
    DatasetDict(train=source["train"].select(indices), validation=source["validation"]).save_to_disk(
        str(ROOT / "balanced")
    )
    report = {
        "seed": SEED,
        "train_before": Counter(kinds),
        "train_after": Counter(kinds[i] for i in indices),
        "validation_rows": len(source["validation"]),
    }
    (ROOT / "data-prep.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    config = yaml.safe_load(CONFIG.read_text())
    snapshot_download(
        config["model_name_or_path"],
        revision=config["model_revision"],
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    )
    volume.commit()
    return report


def generate(checkpoint, config):
    import torch  # noqa: PLC0415
    from datasets import load_from_disk  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    validation = load_from_disk(str(ROOT / "balanced"))["validation"]
    kinds = (m["type"] for m in validation.select_columns("metadata")["metadata"])
    row = validation[next(i for i, kind in enumerate(kinds) if kind == "keep")]
    user = json.loads(row["conversation"])[0]
    for part in user["content"]:
        if part["type"] == "image":
            part["image"] = Image.open(io.BytesIO(base64.b64decode(part["image"].split(",", 1)[1]))).convert("RGB")
    processor = AutoProcessor.from_pretrained(checkpoint)
    base = AutoModelForImageTextToText.from_pretrained(
        config["model_name_or_path"], revision=config["model_revision"], dtype=torch.bfloat16, device_map="cuda"
    )
    model = PeftModel.from_pretrained(base, checkpoint).eval()
    inputs = processor.apply_chat_template(
        [user], tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    text = processor.decode(ids[0, inputs.input_ids.shape[-1] :], skip_special_tokens=True).strip()
    frame = int(re.search(r"full keyframe (\d+)", user["content"][0]["text"])[1])
    return {"clip": row["metadata"]["clip"], "raw_output": text, "parsed": parse_proposal(text, frame)}


@app.function(
    image=image, volumes={str(ROOT): volume}, gpu="H100", cpu=6, memory=32768, timeout=1800, startup_timeout=600
)
def train():
    import whitehalo as wh  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    config = yaml.safe_load(CONFIG.read_text())
    os.chdir("/workspace")
    result = wh.sft(wh.config_file(CONFIG))
    volume.commit()
    if result.returncode != 0:
        raise RuntimeError(f"White Halo exited with {result.returncode}")
    checkpoint = Path(config["output_dir"]) / "checkpoint-20"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    losses = [entry["loss"] for entry in state["log_history"] if "loss" in entry]
    if state["global_step"] != 20 or len(losses) != 20:
        raise ValueError(f"Expected 20 logged losses, received {len(losses)} at step {state['global_step']}")
    report = {
        "checkpoint": str(checkpoint),
        "losses": losses,
        "first_5_mean_loss": mean(losses[:5]),
        "last_5_mean_loss": mean(losses[-5:]),
        "generation": generate(checkpoint, config),
    }
    (ROOT / "smoke-result.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def main(reuse_prepared: bool = False):
    if not reuse_prepared:
        print(json.dumps(prepare.remote(), indent=2))  # noqa: T201
    print(json.dumps(train.remote(), indent=2))  # noqa: T201
