# Relabel by Alive Intelligence (`relabel.dev`)

Post-training and deterministic review harness for CCTV auto-labelling, built on **White Circle Halo (`whitehalo==1.3.1`)**.

## Pipeline Architecture

Every model runs through the exact same three-stage **Relabel** harness (`relabel-harness/relabel/`):

1. **Proposal Draft (`conf >= 0.45`)** — RT-DETR + ByteTrack detections filtered at `conf >= 0.45` (tuned exclusively on `VAL_80`).
2. **VLM Crop-Zoom Review (`relabel/review.py`)** — Full frame + zoomed red-box crop reviewed as strict JSON (`keep` / `remove` / `fix_box`).
3. **Deterministic Class-Wise `NMS@0.70` (`relabel/nms.py`)** — Removes duplicate overlapping RT-DETR boxes on the same object without dropping true positives.

## Held-out `TEST_116` Results (`116` frames | `6` unseen cameras | `1,427` objects)

All 7 rows evaluated through the identical `conf >= 0.45` + `NMS@0.70` harness (`0` eval errors):

| # | Model (`TEST_116`, `conf >= 0.45`, `NMS@0.70`) | F1 | Prec | Rec | mAP50 | FP/fr | EmpFP |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Raw RT-DETR (no VLM) | 63.4% | 53.7% | 77.4% | 63.2% | 8.22 | 4 |
| 2 | Base Qwen3-VL-4B | 54.9% | 53.8% | 56.1% | 47.3% | 5.94 | 0 |
| 3 | **Best Qwen3-VL-4B (Stage 3b HL SFT)** | **67.9%** | 67.0% | 68.9% | 61.3% | 4.18 | **0** |
| 4 | Base Qwen3.6-35B-A3B | 68.5% | 62.1% | 76.5% | 65.1% | 5.73 | 0 |
| 5 | **Best Qwen3.6-35B-A3B (Stage 3b HL SFT)** — `ft-hf` | **72.5%** | **72.3%** | 72.6% | **63.9%** | **3.41** | **0** |
| 6 | Base Nemotron 3.5 (Stage 1 grafted vision) | 63.4% | 53.7% | 77.4% | 63.2% | 8.22 | 4 |
| 7 | **Best Nemotron 3.5 (Stage 4 Offline GRPO)** — `ft-nemotron` | **69.5%** | 69.5% | 69.6% | 60.0% | 3.76 | **0** |

## Hugging Face Artifacts (`harveypitt/`)

- **Datasets (all training + eval splits):** `harveypitt/relabel-cctv-datasets`
- **`ft-nemotron` winning checkpoint (Stage 4 Offline GRPO):** `harveypitt/relabel-nemotron-3.5-lightning-30b-a3b-grpo`
- **`ft-hf` winning checkpoint (Qwen3.6-35B-A3B Stage 3b HL SFT):** `harveypitt/relabel-qwen3.6-35b-a3b-sft`
- **`ft-hf` 4B comparison checkpoint (Qwen3-VL-4B Stage 3b HL SFT):** `harveypitt/relabel-qwen3-vl-4b-sft`

## Quickstart (`Makefile`)

```bash
# 1. Run unit tests for conf>=0.45, NMS@0.70, VLM review parser, and COCO export (<1s, CPU)
make -C relabel-harness test

# 2. Download all exact training + evaluation datasets from Hugging Face
make -C relabel-harness download-data

# 3. Reproduce the 7-row TEST_116 benchmark and render the SVG chart
make -C relabel-harness evals
make -C relabel-harness chart

# 4. Replicate post-training on Modal 4x H200 (whitehalo==1.3.1)
make -C relabel-harness train MODEL=nemotron   # Nemotron 3.5 Stage 4 Offline GRPO (69.5% F1)
make -C relabel-harness train MODEL=qwen36     # Qwen3.6-35B-A3B Stage 3b HL SFT (72.5% F1)
make -C relabel-harness train MODEL=qwen4b     # Qwen3-VL-4B Stage 3b HL SFT (67.9% F1)

# 5. Run the Relabel CLI on any RT-DETR draft JSON + VLM review JSONL
PYTHONPATH=relabel-harness python3 -m relabel.cli label \
  --draft draft.json --reviews review.jsonl --out labeled.json
```

Run `make -C relabel-harness help` to list every individual training stage (`train-nemotron-s1` through `train-nemotron-s4-grpo`, plus Qwen SFT/GRPO ablations).

## Data Attribution & Licenses

This project builds on and gratefully credits the following public datasets under their respective licenses:

- **MEVA (Multiview Extended Video with Activities)** — Licensed under **CC BY 4.0** (Kitware / IARPA DIVA). Used for CCTV evaluation frames (`VAL_80` / camera-disjoint `TEST_116`) and Stage 2 CCTV SFT.
  > K. Corona, K. Osterdahl, R. Collins, and A. Hoogs, *"MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection,"* IEEE/CVF WACV 2021. https://mevadata.org
- **VisDrone-DET** — Licensed for **non-commercial academic/research use (CC BY-NC-SA 3.0)** (AISKYEYE Team, Tianjin University). Used for overhead stationary-vehicle & person replay in Stage 2b and Stage 3b.
  > P. Zhu, L. Wen, D. Du, X. Bian, H. Fan, Q. Hu, and H. Ling, *"Detection and Tracking Meet Drones Challenge,"* IEEE TPAMI 2021. https://github.com/VisDrone/VisDrone-Dataset
- **Base models:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` & `nvidia/C-RADIOv4-H` (NVIDIA Open Model License), `Qwen/Qwen3.6-35B-A3B` & `Qwen/Qwen3-VL-4B-Instruct` (Apache 2.0), trained with **White Circle Halo 1.3.1** (`https://github.com/whitecircle/halo`).
