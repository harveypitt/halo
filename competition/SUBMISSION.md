# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (grafted with `nvidia/C-RADIOv4-H`)
- Best-use tracks: `modal`
- Team lead: `@harveypitt`
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why

We built **Relabel by Alive Intelligence (`relabel.dev`)** in `relabel-harness/` and turned text-only `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` into a CCTV auto-labelling VLM using a 4-stage `whitehalo==1.3.1` post-training pipeline: (1) grafting `C-RADIOv4-H` via projector alignment, (2) unfrozen vision-tower + LLM LoRA SFT on MEVA CCTV crops and VisDrone overhead scenes, (3) exhaustive camera-disjoint `VAL_80` + VisDrone SFT to fix MEVA's missing-stationary-object label bias, and (4) `whitehalo==1.3.1` multimodal Offline GRPO with verifiable `keep`/`remove` + IoU rewards on `K=4` on-policy rollouts. At inference, `relabel-harness/relabel/` applies RT-DETR `conf>=0.45` filtering, VLM crop-zoom JSON review, and deterministic class-wise `NMS@0.70`.

## Result

Evaluated on untouched held-out **`TEST_116`** (`116` frames, `6` unseen cameras `G301/G326/G330/G331/G424/G506`, `1,427` objects, greedy decoding `temperature=0.0`, identical `conf>=0.45 + NMS@0.70` Relabel harness, Modal `H200`):

- **Headline (`Nemotron 3.5` Stage 1 vision → Stage 4 Offline GRPO):** `63.4%` → **`69.5%` F1** (`+6.1` pts at `conf=0.45`; `52.8%` → **`67.8%` F1** / `+15.0` pts at `conf=0.30`), false positives cut from `8.22` → **`3.76` FP/frame** (`-54%`), **`0` empty-frame FPs** (`69.5%` precision, `69.6%` recall, `60.0%` mAP50, `39.9%` Person AP50).
- **Stage progression at `conf=0.45 + NMS@0.70`:** Stage 1 vision `63.4%` → Stage 3b HL SFT `69.0%` → **Stage 4 Offline GRPO `69.5%` F1**.
- **Cross-family reference (same harness):** Beats fine-tuned `Qwen3-VL-4B` Stage 3b HL (`67.9%` F1, `4.18` FP/fr) and comes within `3.0` pts of native 35B `Qwen3.6-35B-A3B` Stage 3b HL (`72.5%` F1).

## How to reproduce

```bash
make -C relabel-harness test
make -C relabel-harness download-data
make -C relabel-harness evals
make -C relabel-harness chart
```

Stage 4 Offline GRPO runs on `4x H200` via Modal (`make -C relabel-harness train MODEL=nemotron`, ~12 min); checkpoint & datasets live on Hugging Face (`harveypitt/relabel-nemotron-3.5-lightning-30b-a3b-grpo`, `harveypitt/relabel-cctv-datasets`).

## What it builds on

- White Circle Halo `1.3.1` (`https://github.com/whitecircle/halo`)
- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and `nvidia/C-RADIOv4-H` (NVIDIA Open Model License)
- Inspired by vision-grafting work from: [TNG Technology Consulting](https://huggingface.co/blog/tngtech/making-nvidia-nemotron-35-lightning-see) and [engram-ae/Nemotron-3.5-Lightning-Omni-30B-A3B-GGUF](https://huggingface.co/engram-ae/Nemotron-3.5-Lightning-Omni-30B-A3B-GGUF)
- **MEVA** (CC BY 4.0, Kitware / IARPA DIVA): Corona et al., *"MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection,"* IEEE/CVF WACV 2021 (`https://mevadata.org`)
- **VisDrone-DET** (CC BY-NC-SA 3.0, AISKYEYE Team): Zhu et al., *"Detection and Tracking Meet Drones Challenge,"* IEEE TPAMI 2021 (`https://github.com/VisDrone/VisDrone-Dataset`)

## Limits

Because the grafted vision tower's `fix_box` coordinates are slightly noisier than RT-DETR's native boxes on unseen cameras, `remove-only + NMS@0.70` is used at inference. Vehicle AP50 traded off slightly under GRPO (`84.3% → 80.0%`) for higher precision and `-21%` fewer FPs. Public writeup is live at `https://huggingface.co/spaces/harveypitt/relabel-nemotron-writeup`; X post is live at `https://x.com/harv_net/status/2131420220799517164`; final submission is pushed to `harveypitt/halo` (`ft-nemotron`) with `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @harveypitt, 2026-12-02
