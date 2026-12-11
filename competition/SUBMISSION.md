# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.6-35B-A3B` (with `Qwen/Qwen3-VL-4B-Instruct` 4B comparison)
- Best-use tracks: `modal`
- Team lead: `@harveypitt`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

We built **Relabel by Alive Intelligence (`relabel.dev`)** in `relabel-harness/` and post-trained `Qwen/Qwen3.6-35B-A3B` (plus `Qwen/Qwen3-VL-4B-Instruct` for scale comparison) with `whitehalo==1.3.1` to review RT-DETR CCTV proposals via full-frame + zoomed crop JSON decisions (`keep`, `remove`, `fix_box`). Standard MEVA annotations omit stationary parked vehicles and idle people, causing naive SFT to delete valid static objects. Training on exhaustive camera-disjoint hand-labelled crops (`VAL_80`, 4 cameras) plus VisDrone overhead replay, paired with deterministic `conf>=0.45` filtering and class-wise `NMS@0.70` baked into `relabel-harness/relabel/`, eliminates duplicate boxes and background false alarms without leaking any test cameras.

## Result

Evaluated on untouched held-out **`TEST_116`** (`116` frames, `6` unseen cameras `G301/G326/G330/G331/G424/G506`, `1,427` objects, greedy decoding `temperature=0.0`, identical `conf>=0.45 + NMS@0.70` Relabel harness, Modal `H200`):

- **Headline (`Qwen/Qwen3.6-35B-A3B`):** `68.5%` → **`72.5%` F1** (`+4.0` pts), false positives cut from `5.73` → **`3.41` FP/frame**, `0` empty-frame FPs (`72.3%` precision, `72.6%` recall, `63.9%` mAP50, `46.6%` Person AP50).
- **4B comparison (`Qwen/Qwen3-VL-4B-Instruct`):** `54.9%` → **`67.9%` F1** (`+13.0` pts), `5.94` → `4.18` FP/frame, `0` empty-frame FPs.
- **Raw RT-DETR @ `0.45` + `NMS@0.70` (no VLM):** `63.4%` F1, `8.22` FP/frame, `4` empty-frame FPs.
- **Ablation (`Qwen3.6-35B-A3B` Stage 4 Offline GRPO):** `68.6%` F1 (`-3.9` pts vs Stage 3b HL SFT; slightly overfit `VAL_80`).

## How to reproduce

```bash
make -C relabel-harness test
make -C relabel-harness download-data
make -C relabel-harness evals
make -C relabel-harness chart
```

Training runs on `4x H200` via Modal (`make -C relabel-harness train MODEL=qwen36`, ~15 min; `MODEL=qwen4b` for 4B); checkpoints & datasets live on Hugging Face (`harveypitt/relabel-qwen3.6-35b-a3b-sft`, `harveypitt/relabel-qwen3-vl-4b-sft`, `harveypitt/relabel-cctv-datasets`).

## What it builds on

- White Circle Halo `1.3.1` (`https://github.com/whitecircle/halo`)
- `Qwen/Qwen3.6-35B-A3B` and `Qwen/Qwen3-VL-4B-Instruct` (Apache 2.0)
- **MEVA** (CC BY 4.0, Kitware / IARPA DIVA): Corona et al., *"MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection,"* IEEE/CVF WACV 2021 (`https://mevadata.org`)
- **VisDrone-DET** (CC BY-NC-SA 3.0, AISKYEYE Team): Zhu et al., *"Detection and Tracking Meet Drones Challenge,"* IEEE TPAMI 2021 (`https://github.com/VisDrone/VisDrone-Dataset`)

## Limits

Offline GRPO slightly overfit `VAL_80` on both native Qwen VLMs (reported above as an ablation), so Stage 3b HL SFT is shipped as the `ft-hf` model. Public writeup is live at `https://huggingface.co/spaces/harveypitt/relabel-qwen-writeup`; X post is live at `https://x.com/harv_net/status/2131420220799517164`; final submission is pushed to `harveypitt/halo` (`ft-hf`) with `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @harveypitt, 2026-12-02
