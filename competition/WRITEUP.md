# Post-training Qwen3.6-35B-A3B and Qwen3-VL-4B with Halo 1.3.1 for CCTV auto-labelling

Team lead: @harveypitt  
Track: `ft-hf`  
Partner track: `modal`  
Code branch: `ft-hf` (`relabel-harness/`, Relabel by Alive Intelligence, [relabel.dev](https://relabel.dev))  
Model checkpoint: [harveypitt/relabel-qwen3.6-35b-a3b-sft](https://huggingface.co/harveypitt/relabel-qwen3.6-35b-a3b-sft)  
Comparison checkpoint: [harveypitt/relabel-qwen3-vl-4b-sft](https://huggingface.co/harveypitt/relabel-qwen3-vl-4b-sft)  
Dataset: [harveypitt/relabel-cctv-datasets](https://huggingface.co/datasets/harveypitt/relabel-cctv-datasets)

## Summary

We built Relabel in `relabel-harness/`, an automated CCTV review pipeline that pairs an RT-DETR object detector with a post-trained vision-language model and deterministic post-processing. Using `whitehalo==1.3.1`, we fine-tuned `Qwen/Qwen3.6-35B-A3B` and `Qwen/Qwen3-VL-4B-Instruct` on exhaustive, camera-disjoint hand-labelled CCTV crops plus VisDrone-DET overhead scenes.

On held-out `TEST_116`, `Qwen3.6-35B-A3B` Stage 3b HL SFT reaches 72.5% F1. That is 4.0 points above base `Qwen3.6-35B-A3B` at 68.5% and 9.1 points above raw RT-DETR at 63.4%. It cuts false positives from 5.73 to 3.41 per frame with 0 empty-frame false positives. `TEST_116` holds 116 untouched frames across six unseen MEVA cameras with 1,427 objects, scored with greedy decoding at `temperature=0.0` through the same `conf>=0.45` and class-wise `NMS@0.70` harness on a Modal H200. On the same harness, `Qwen3-VL-4B-Instruct` rises from 54.9% base F1 to 67.9% F1, a 13.0 point gain.

## Why autonomous CCTV auto-labelling matters

Physical security teams rely on small edge object detectors like RT-DETR to flag people and vehicles across dozens of fixed overhead cameras. Out of the box, generic detectors generate heavy false-alarm volume on site-specific clutter such as swaying trees, shadows, reflections, signs, and duplicate overlapping boxes. That noise causes alert fatigue for operators and makes raw detector output unusable as training labels. Fixing it requires fine-tuning the edge detector on footage from the actual cameras being monitored.

Hand-labelling that footage runs straight into a data-sovereignty problem. Security video from commercial sites, depots, and public venues often cannot leave on-premise or sovereign infrastructure to be sent to third-party cloud VLM APIs or external annotation vendors. An open-weight vision-language model that runs locally and reviews detector proposals autonomously removes both bottlenecks: sensitive video stays inside the customer's boundary, and sites can generate clean, camera-specific training labels without manual frame-by-frame review.

We benchmark this workflow on [MEVA](https://mevadata.org) (Multiview Extended Video with Activities), a public multi-camera security video dataset collected by Kitware for IARPA DIVA covering outdoor parking lots, roads, and building entrances. On `TEST_116`, RT-DETR with ByteTrack at `conf>=0.30` outputs 22.16 false positives per frame at 45.7% F1 and fires 32 false detections on completely empty frames. Raising the threshold to `conf>=0.45` and adding class-wise `NMS@0.70` still leaves 8.22 false positives per frame at 63.4% F1.

Putting a zero-shot vision-language model in front of those proposals ran into two problems:

1. Zero-shot VLMs reject real distant people and small vehicles on low-resolution overhead crops. Base `Qwen3-VL-4B-Instruct` drops F1 below raw RT-DETR, from 63.4% down to 54.9%. Base `Qwen3.6-35B-A3B` improves F1 to 68.5% but still leaves 5.73 false positives per frame.
2. Standard MEVA annotations omit stationary objects. MEVA labels actors involved in activities and skips parked cars or idle pedestrians. Fine-tuning a reviewer on raw MEVA crops teaches the model to delete valid static vehicles and standing people.

## Method

### Relabel harness

`relabel-harness/relabel/` implements the inference pipeline used for every row in our benchmark:

1. Proposal filtering in `nms.py` drops RT-DETR + ByteTrack boxes below `conf>=0.45`.
2. Crop-zoom VLM review in `review.py` sends the full camera frame with the candidate box drawn, plus a padded zoom crop, to the VLM. The model returns JSON with `decision` (`keep`, `remove`, or `fix_box`), `class` (`person` or `vehicle`), and optional tightened coordinates. A multi-frame track is dropped only when every sampled keyframe votes `remove`.
3. Deterministic duplicate removal in `nms.py` runs per-frame, class-wise Non-Maximum Suppression at `IoU=0.70`. An audit of raw RT-DETR false positives found about 400 near-duplicate overlapping boxes on already-matched objects; `NMS@0.70` removes those duplicates without hurting recall.

We selected the `conf>=0.45` cutoff on `VAL_80` alone before scoring `TEST_116`.

### Camera-disjoint data split

We split 196 exhaustively hand-labelled MEVA frames from `Meva-HandLabelled-2`, where every person and vehicle including parked cars is annotated, strictly by camera so no test camera appears in training or threshold selection:

- `VAL_80` holds 80 frames from 4 cameras (`G340`, `G421`, `G479`, `G638`) for training and threshold selection.
- `TEST_116` holds 116 frames from 6 unseen cameras (`G301`, `G326`, `G330`, `G331`, `G424`, `G506`) with 1,427 objects for held-out evaluation only.

The Stage 3b HL SFT dataset (`train/stage3b-val80-visdrone` in `harveypitt/relabel-cctv-datasets`) contains 6,255 multimodal conversation rows: `3x` oversampled `VAL_80` exhaustive crops combined with 1,800 VisDrone-DET overhead crops for viewpoint diversity.

### Post-training in Halo 1.3.1

Both models trained on 4x H200 on Modal using `whitehalo==1.3.1` (`scripts/training/sft.py`) with `bf16`, `flash_attention_2`, `train_on_completions_only: true`, `max_length: 8192`, `max_pixels: 1048576`, and `report_to: none`:

- `Qwen/Qwen3.6-35B-A3B` (`alive_labeler/stages/qwen/qwen36_35b_stage3_hl.yaml`) trained with LoRA at `r=32`, `lora_alpha=64`, and `lora_dropout=0.05` on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, and `out_proj`. It used `expert_parallel_size=1`, `learning_rate=2e-5`, cosine schedule, 20 warmup steps, 1 epoch, and effective batch size 16, finishing in about 15 minutes on 4x H200.
- `Qwen/Qwen3-VL-4B-Instruct` (`alive_labeler/stages/qwen/qwen_stage3_hl.yaml`) trained on the same 6,255-row dataset with LoRA at `r=16`, `learning_rate=3e-5`, and 1 epoch.

We also tested Stage 4 multimodal Offline GRPO using `scripts/training/grpo/offline.py` with DAPO loss, `kl_beta=0.04`, and `K=4` on-policy vLLM rollouts on `VAL_80` graded by verifiable `keep`/`remove` and continuous IoU rewards. On both native Qwen VLMs, Stage 3b SFT had already reached 84.5% F1 on `VAL_80`. Offline GRPO pushed `VAL_80` F1 higher, to 84.8% on 4B and 85.3% on 35B, while held-out `TEST_116` F1 dropped from 72.5% to 68.6% on 35B and from 67.9% to 67.6% on 4B. That divergence happened because `VAL_80` spans only 4 cameras: once the native Qwen VLMs had already saturated those 4 views during SFT, optimizing further on rollouts from the same 4 cameras overfit the policy to their specific angles and backgrounds instead of generalizing to the 6 unseen test cameras. We ship Stage 3b HL SFT for `ft-hf` and keep Stage 4 GRPO as a negative ablation below.

## Results

Every row below ran through the same `relabel-harness` pipeline at `conf>=0.45` with deterministic class-wise `NMS@0.70`, greedy decoding at `temperature=0.0`, one run per model on a Modal H200, on held-out `TEST_116` (116 frames, 6 unseen cameras, 1,427 objects):

| # | Model (`TEST_116`, `conf>=0.45 + NMS@0.70`) | F1 | Precision | Recall | mAP50 | Person AP50 | Vehicle AP50 | FP/frame | Empty-frame FPs | F1 at `conf>=0.30` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Raw RT-DETR (no VLM) | 63.4% | 53.7% | 77.4% | 63.2% | 39.3% | 87.2% | 8.22 | 4 | 52.7% |
| 2 | Base `Qwen3-VL-4B-Instruct` | 54.9% | 53.8% | 56.1% | 47.3% | 21.0% | 73.6% | 5.94 | 0 | 49.8% |
| 3 | Best `Qwen3-VL-4B-Instruct` (Stage 3b HL SFT) | 67.9% | 67.0% | 68.9% | 61.3% | 37.4% | 85.2% | 4.18 | 0 | 66.2% |
| 4 | Base `Qwen3.6-35B-A3B` | 68.5% | 61.9% | 76.7% | 65.1% | 45.2% | 85.0% | 5.73 | 0 | 58.3% |
| 5 | **Best `Qwen3.6-35B-A3B` (Stage 3b HL SFT)** | **72.5%** | **72.3%** | **72.6%** | **63.9%** | **46.6%** | **81.2%** | **3.41** | **0** | **70.4%** |
| 6 | Base Nemotron 3.5 (Stage 1 vision, reference) | 63.4% | 53.7% | 77.4% | 63.2% | 39.3% | 87.2% | 8.22 | 4 | 52.8% |
| 7 | Best Nemotron 3.5 (Stage 4 GRPO, `ft-nemotron`) | 69.5% | 69.5% | 69.6% | 60.0% | 39.9% | 80.0% | 3.76 | 0 | 67.8% |

For the `ft-nemotron` reference rows (6 and 7), grafting a vision encoder onto text-only Nemotron 3.5 Lightning is not a novel approach; we were inspired by [TNG Technology Consulting's vision-grafting writeup](https://huggingface.co/blog/tngtech/making-nvidia-nemotron-35-lightning-see) and [engram-ae/Nemotron-3.5-Lightning-Omni-30B-A3B-GGUF](https://huggingface.co/engram-ae/Nemotron-3.5-Lightning-Omni-30B-A3B-GGUF).

### Ablations on `TEST_116`

| Configuration (`conf>=0.45 + NMS@0.70`) | F1 | Precision | Recall | mAP50 | Person AP50 | FP/frame | Empty-frame FPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.6-35B-A3B` Stage 3b HL SFT (shipped) | 72.5% | 72.3% | 72.6% | 63.9% | 46.6% | 3.41 | 0 |
| `Qwen3.6-35B-A3B` Stage 4 Offline GRPO | 68.6% | 69.4% | 67.8% | 59.9% | 39.7% | 3.67 | 0 |
| `Qwen3-VL-4B-Instruct` Stage 3b HL SFT | 67.9% | 67.0% | 68.9% | 61.3% | 37.4% | 4.18 | 0 |
| `Qwen3-VL-4B-Instruct` Stage 4 Offline GRPO | 67.6% | 67.8% | 67.4% | 60.1% | 34.7% | 3.95 | 0 |

`Qwen3.6-35B-A3B` Stage 3b HL SFT was the only model whose `fix_box` coordinate edits improved both F1 and Person AP50 on unseen cameras, reaching 46.6% Person AP50 against 39.3% for raw RT-DETR. Vehicle AP50 moved from 87.2% to 81.2% as total false positives fell 58.5% relative to raw RT-DETR, from 8.22 down to 3.41 per frame.

## How to reproduce

Unit tests run locally on CPU with the Python standard library. Dataset downloads pull from public Hugging Face with no token required. Evaluation and training dispatch to Modal:

```bash
# 1. Verify conf>=0.45 filtering, class-wise NMS@0.70, review parsing, and CLI (CPU, <1s)
make -C relabel-harness test

# 2. Download the exact eval and training datasets from Hugging Face (public, no token)
make -C relabel-harness download-data

# 3. Reproduce the 7-row TEST_116 benchmark table on Modal
make -C relabel-harness evals

# 4. Render the 7-row comparison SVG chart
make -C relabel-harness chart

# 5. Re-run whitehalo==1.3.1 SFT on Modal 4x H200 (~15 min)
make -C relabel-harness train MODEL=qwen36
make -C relabel-harness train MODEL=qwen4b
```

## Platforms used

- **Modal** ran all `whitehalo==1.3.1` SFT and Offline GRPO training jobs on 4x H200, all vLLM rollout and evaluation runs on 1x H200, persistent dataset and checkpoint volumes, and the 7-row `TEST_116` benchmark runner.
- **Hugging Face Hub** hosts the public checkpoints `harveypitt/relabel-qwen3.6-35b-a3b-sft` and `harveypitt/relabel-qwen3-vl-4b-sft`, plus the public dataset `harveypitt/relabel-cctv-datasets`.

## Third-party models, software, and datasets

- White Circle Halo `1.3.1` (`base_commit: f46dfdbb0bd1217101ed308fd449485d0602d01e`, `https://github.com/whitecircle/halo`) provided the SFT and Offline GRPO training framework.
- `Qwen/Qwen3.6-35B-A3B` (Apache 2.0, `https://huggingface.co/Qwen/Qwen3.6-35B-A3B`) is the primary base VLM.
- `Qwen/Qwen3-VL-4B-Instruct` (Apache 2.0, `https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct`) is the 4B comparison base VLM.
- RT-DETR (`rtdetr_r50vd`) and ByteTrack generated first-stage proposal drafts.
- MEVA (Multiview Extended Video with Activities) is licensed under CC BY 4.0 by Kitware / IARPA DIVA. K. Corona, K. Osterdahl, R. Collins, and A. Hoogs, *"MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection,"* IEEE/CVF WACV 2021. `https://mevadata.org`
- VisDrone-DET is licensed under CC BY-NC-SA 3.0 for non-commercial academic and research use by the AISKYEYE Team, Tianjin University. P. Zhu, L. Wen, D. Du, X. Bian, H. Fan, Q. Hu, and H. Ling, *"Detection and Tracking Meet Drones Challenge,"* IEEE TPAMI 2021. `https://github.com/VisDrone/VisDrone-Dataset`

## Limitations and what next

- **Small exhaustive dataset (196 frames total):** Our largest constraint was having only 196 exhaustively hand-labelled CCTV frames, split into 80 frames across 4 cameras for training (`VAL_80`) and 116 frames across 6 unseen cameras for testing (`TEST_116`). That small camera pool is why Offline GRPO overfit `VAL_80` on both native Qwen VLMs (`72.5%` down to `68.6%` on 35B). Because a single SFT pass over just 80 frames from 4 cameras already delivered a 4.0-point F1 gain on 35B and a 13.0-point gain on 4B across completely unseen cameras, we hypothesise that scaling to a larger and more varied exhaustive dataset covering thousands of frames across dozens of sites, weather conditions, and night or IR feeds could yield much larger gains from both SFT and verifiable-reward GRPO.
- **Evaluation repeats:** All `TEST_116` scores come from one greedy run at `temperature=0.0` (`repeats=1`) rather than multi-seed averages.
- **Dataset licensing:** VisDrone-DET carries a non-commercial research license under CC BY-NC-SA 3.0, so any commercial deployment needs to replace the VisDrone overhead replay subset with commercially licensed overhead data.
