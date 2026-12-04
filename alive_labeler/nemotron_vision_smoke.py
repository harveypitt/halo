import base64
import io
import json
import os
import shutil
from pathlib import Path
from statistics import mean

import modal

VOLUME_NAME = "halo-meva-fullframe-smoke-v1"
ROOT = Path("/mnt/halo")
INIT_DIR = ROOT / "nemotron-lightning-vision-init"
CONFIG = Path("/root/nemotron-vision-smoke.yaml")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

LIGHTNING_REPO = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
SUPER_VL_REPO = "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16"
PROJECTOR_HIDDEN_SIZE = 5376  # 2x Lightning hidden_size (2688) -> ~42M mlp1 params
SEED = 27

SUPER_VL_META_FILES = [
    "config.json",
    "generation_config.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "configuration_nemotron_h_omni.py",
    "configuration_radio.py",
    "image_processing_nemotron_h_omni.py",
    "modeling_nemotron_h_omni.py",
    "modeling_radio.py",
    "processing_nemotron_h_omni.py",
    "model.safetensors.index.json",
]

app = modal.App("nemotron-lightning-vision-smoke")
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


@app.function(
    image=image,
    volumes={str(ROOT): volume},
    secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ.get("HF_TOKEN", "")})],
    cpu=8,
    memory=32768,
    timeout=3600,
)
def assemble(force: bool = False):
    import torch  # noqa: PLC0415
    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415
    from safetensors.torch import save_file  # noqa: PLC0415
    from transformers import AutoTokenizer  # noqa: PLC0415

    sentinel = INIT_DIR / "assemble_manifest.json"
    if sentinel.is_file() and not force:
        return json.loads(sentinel.read_text())

    if INIT_DIR.exists():
        shutil.rmtree(INIT_DIR)
    INIT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download Lightning BF16 weights & config
    lt_dir = Path(
        snapshot_download(
            LIGHTNING_REPO,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
        )
    )
    lt_config = json.loads((lt_dir / "config.json").read_text())
    lt_index = json.loads((lt_dir / "model.safetensors.index.json").read_text())

    # 2. Download Super VL metadata + only the non-LLM vision shards (~1.7 GB)
    svl_cache = ROOT / "hf" / "super-vl-vision-src"
    svl_cache.mkdir(parents=True, exist_ok=True)
    for fname in SUPER_VL_META_FILES:
        hf_hub_download(SUPER_VL_REPO, filename=fname, local_dir=str(svl_cache))

    svl_config = json.loads((svl_cache / "config.json").read_text())
    svl_index = json.loads((svl_cache / "model.safetensors.index.json").read_text())
    svl_wm = svl_index["weight_map"]

    # Verify Lightning and Super VL tokenizers share identical base token IDs
    lt_tok = AutoTokenizer.from_pretrained(str(lt_dir))
    svl_tok = AutoTokenizer.from_pretrained(str(svl_cache))
    probe = "Hello world: keep, remove, fix_box [123, 456, 789, 999]"
    if lt_tok.encode(probe, add_special_tokens=False) != svl_tok.encode(probe, add_special_tokens=False):
        raise ValueError("Tokenizer mismatch between Lightning and Super VL!")

    vis_keys = [
        k for k in svl_wm if k.startswith("vision_model.") or k.startswith("vision_projector.")
    ]
    vis_shards = sorted({svl_wm[k] for k in vis_keys})
    for shard in vis_shards:
        hf_hub_download(SUPER_VL_REPO, filename=shard, local_dir=str(svl_cache))

    # 3. Build composite config.json (nemotron_h_omni with Lightning llm_config)
    composite_config = dict(svl_config)
    composite_config["llm_config"] = dict(lt_config)
    composite_config["projector_hidden_size"] = PROJECTOR_HIDDEN_SIZE
    composite_config["tie_word_embeddings"] = lt_config.get("tie_word_embeddings", False)
    composite_config["eos_token_id"] = lt_config.get("eos_token_id", svl_config.get("eos_token_id"))
    (INIT_DIR / "config.json").write_text(json.dumps(composite_config, indent=2) + "\n")

    # Copy processor, tokenizer, chat template, and auto_map files from Super VL
    for fname in SUPER_VL_META_FILES:
        if fname in ("config.json", "model.safetensors.index.json"):
            continue
        shutil.copy2(svl_cache / fname, INIT_DIR / fname)

    weight_map = {}
    total_size = 0

    # 4. Write vision_model.* + vision_projector.vision_final_layernorm.* into one shard
    vis_tensors = {}
    for shard in vis_shards:
        with safe_open(str(svl_cache / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("vision_model.") or k.startswith("vision_projector."):
                    vis_tensors[k] = f.get_tensor(k)
    vis_out = "model-vision-00001.safetensors"
    save_file(vis_tensors, str(INIT_DIR / vis_out))
    for k, t in vis_tensors.items():
        weight_map[k] = vis_out
        total_size += t.numel() * t.element_size()
    del vis_tensors

    # 5. Initialize fresh mlp1 projector (hub format: mlp1.0/1/3.weight)
    vit_in = svl_config["vit_hidden_size"] * int(1 / svl_config["downsample_ratio"]) ** 2
    llm_hidden = lt_config["hidden_size"]
    gen = torch.Generator().manual_seed(SEED)
    mlp1_tensors = {
        "mlp1.0.weight": torch.ones(vit_in, dtype=torch.bfloat16),
        "mlp1.1.weight": (
            torch.randn((PROJECTOR_HIDDEN_SIZE, vit_in), generator=gen, dtype=torch.float32) * 0.02
        ).to(torch.bfloat16),
        "mlp1.3.weight": (
            torch.randn((llm_hidden, PROJECTOR_HIDDEN_SIZE), generator=gen, dtype=torch.float32) * 0.02
        ).to(torch.bfloat16),
    }
    mlp1_out = "model-mlp1-init.safetensors"
    save_file(mlp1_tensors, str(INIT_DIR / mlp1_out))
    mlp1_params = sum(t.numel() for t in mlp1_tensors.values())
    for k, t in mlp1_tensors.items():
        weight_map[k] = mlp1_out
        total_size += t.numel() * t.element_size()
    del mlp1_tensors

    # 6. Stream-copy Lightning shards, prefixing keys with language_model. (skip mtp.*)
    lt_shards = sorted(set(lt_index["weight_map"].values()))
    llm_key_count = 0
    for idx, shard in enumerate(lt_shards, start=1):
        out_name = f"model-llm-{idx:05d}-of-{len(lt_shards):05d}.safetensors"
        out_tensors = {}
        with safe_open(str(lt_dir / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("mtp."):
                    continue
                new_k = f"language_model.{k}"
                t = f.get_tensor(k)
                out_tensors[new_k] = t
                weight_map[new_k] = out_name
                total_size += t.numel() * t.element_size()
                llm_key_count += 1
        if out_tensors:
            save_file(out_tensors, str(INIT_DIR / out_name))
        del out_tensors

    index_payload = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
    (INIT_DIR / "model.safetensors.index.json").write_text(json.dumps(index_payload, indent=2) + "\n")

    manifest = {
        "init_dir": str(INIT_DIR),
        "lightning_repo": LIGHTNING_REPO,
        "super_vl_repo": SUPER_VL_REPO,
        "projector_hidden_size": PROJECTOR_HIDDEN_SIZE,
        "vit_in": vit_in,
        "llm_hidden": llm_hidden,
        "mlp1_params": mlp1_params,
        "vision_keys": len(vis_keys),
        "llm_keys": llm_key_count,
        "total_bytes": total_size,
        "img_context_token_id": svl_tok.convert_tokens_to_ids("<image>"),
    }
    sentinel.write_text(json.dumps(manifest, indent=2) + "\n")
    volume.commit()
    return manifest


def generate_one(checkpoint: Path):
    import torch  # noqa: PLC0415
    from datasets import load_from_disk  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    validation = load_from_disk(str(ROOT / "balanced"))["validation"]
    row = validation[0]
    user = json.loads(row["conversation"])[0]
    for part in user["content"]:
        if part["type"] == "image":
            part["image"] = Image.open(io.BytesIO(base64.b64decode(part["image"].split(",", 1)[1]))).convert("RGB")
    processor = AutoProcessor.from_pretrained(str(checkpoint), trust_remote_code=False)
    model = AutoModelForImageTextToText.from_pretrained(
        str(checkpoint), dtype=torch.bfloat16, device_map="cuda", trust_remote_code=False
    ).eval()
    inputs = processor.apply_chat_template(
        [user], tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    text = processor.decode(ids[0, inputs.input_ids.shape[-1] :], skip_special_tokens=True).strip()
    return {"clip": row["metadata"]["clip"], "raw_output": text}


@app.function(
    image=image, volumes={str(ROOT): volume}, gpu="H200", cpu=12, memory=131072, timeout=2400, startup_timeout=600
)
def train(verify_only: bool = False):
    import whitehalo as wh  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    config = yaml.safe_load(CONFIG.read_text())
    if not verify_only:
        os.chdir("/workspace")
        result = wh.sft(wh.config_file(CONFIG))
        volume.commit()
        if result.returncode != 0:
            raise RuntimeError(f"White Halo exited with {result.returncode}")
    checkpoint = Path(config["output_dir"]) / f"checkpoint-{config['max_steps']}"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    losses = [entry["loss"] for entry in state["log_history"] if "loss" in entry]
    if state["global_step"] != config["max_steps"] or len(losses) != config["max_steps"]:
        raise ValueError(
            f"Expected {config['max_steps']} logged losses, got {len(losses)} at step {state['global_step']}"
        )
    report = {
        "checkpoint": str(checkpoint),
        "losses": losses,
        "first_loss": losses[0],
        "last_loss": losses[-1],
        "mean_loss": mean(losses),
        "generation": generate_one(checkpoint),
    }
    (ROOT / "nemotron-vision-smoke-result.json").write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def main(force_assemble: bool = False, skip_assemble: bool = False, verify_only: bool = False):
    if not skip_assemble and not verify_only:
        print(json.dumps(assemble.remote(force=force_assemble), indent=2))  # noqa: T201
    print(json.dumps(train.remote(verify_only=verify_only), indent=2))  # noqa: T201
