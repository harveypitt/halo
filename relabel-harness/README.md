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

## Quickstart (`Makefile`)

```bash
# Run unit tests for conf>=0.45, NMS@0.70, VLM review parser, and COCO export
make -C relabel-harness test

# Reproduce the 7-row TEST_116 benchmark
make -C relabel-harness eval-7rows

# Render the 7-row comparison chart
make -C relabel-harness chart

# Run the Relabel CLI on any RT-DETR draft JSON + VLM review JSONL
PYTHONPATH=relabel-harness python3 -m relabel.cli label \
  --draft draft.json --reviews review.jsonl --out labeled.json
```

See `make -C relabel-harness help` for all `whitehalo==1.3.1` training targets.
