# Grafting C-RADIOv4-H onto Nemotron 3.5 Lightning with Halo 1.3.1 SFT and Offline GRPO for CCTV auto-labelling

Team lead: @harveypitt  
Track: `ft-nemotron`  
Partner track: `modal`  
Code branch: `ft-nemotron` (`relabel-harness/`, Relabel by Alive Intelligence, [relabel.dev](https://relabel.dev))  
Model checkpoint: [harveypitt/relabel-nemotron-3.5-lightning-30b-a3b-grpo](https://huggingface.co/harveypitt/relabel-nemotron-3.5-lightning-30b-a3b-grpo)  
Dataset: [harveypitt/relabel-cctv-datasets](https://huggingface.co/datasets/harveypitt/relabel-cctv-datasets)

## Summary

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` ships as a text-only language model with no vision encoder. Grafting a vision tower onto it is not a novel approach; we were inspired by [TNG Technology Consulting's vision-grafting writeup](https://huggingface.co/blog/tngtech/making-nvidia-nemotron-35-lightning-see) and [engram-ae/Nemotron-3.5-Lightning-Omni-30B-A3B-GGUF](https://huggingface.co/engram-ae/Nemotron-3.5-Lightning-Omni-30B-A3B-GGUF). Following that pattern, we grafted `nvidia/C-RADIOv4-H` onto Nemotron 3.5 Lightning and ran a four-stage `whitehalo==1.3.1` post-training pipeline to turn it into an autonomous CCTV auto-labelling reviewer inside Relabel (`relabel-harness/`).

On held-out `TEST_116`, Nemotron Stage 4 Offline GRPO reaches 69.5% F1. That is 6.1 points above the Stage 1 vision baseline at 63.4%, cuts false positives from 8.22 to 3.76 per frame, and reaches 0 empty-frame false positives. `TEST_116` holds 116 untouched frames across six unseen MEVA cameras with 1,427 objects, scored with greedy decoding at `temperature=0.0` through the same `conf>=0.45` and class-wise `NMS@0.70` harness on a Modal H200. At `conf>=0.30`, the same checkpoint improves F1 by 15.0 points, from 52.8% to 67.8%. Through the identical harness, this grafted Nemotron model beats fine-tuned `Qwen3-VL-4B-Instruct` at 67.9% F1 and finishes 3.0 points behind native 35B `Qwen3.6-35B-A3B` at 72.5% F1.

## Why autonomous CCTV auto-labelling matters

Physical security teams rely on small edge object detectors like RT-DETR to flag people and vehicles across dozens of fixed overhead cameras. Out of the box, generic detectors generate heavy false-alarm volume on site-specific clutter such as swaying trees, shadows, reflections, signs, and duplicate overlapping boxes. That noise causes alert fatigue for operators and makes raw detector output unusable as training labels. Fixing it requires fine-tuning the edge detector on footage from the actual cameras being monitored.

Hand-labelling that footage runs straight into a data-sovereignty problem. Security video from commercial sites, depots, and public venues often cannot leave on-premise or sovereign infrastructure to be sent to third-party cloud VLM APIs or external annotation vendors. An open-weight vision-language model that runs locally and reviews detector proposals autonomously removes both bottlenecks: sensitive video stays inside the customer's boundary, and sites can generate clean, camera-specific training labels without manual frame-by-frame review.

We benchmark this workflow on [MEVA](https://mevadata.org) (Multiview Extended Video with Activities), a public multi-camera security video dataset collected by Kitware for IARPA DIVA covering outdoor parking lots, roads, and building entrances. On `TEST_116`, RT-DETR with ByteTrack at `conf>=0.30` outputs 22.16 false positives per frame at 45.7% F1 and triggers 32 false detections on completely empty frames. Filtering at `conf>=0.45` with class-wise `NMS@0.70` still leaves 8.22 false positives per frame at 63.4% F1.

Two domain issues shaped our training pipeline:

1. Nemotron 3.5 Lightning starts blind. After grafting `C-RADIOv4-H` and running Stage 1 projector alignment on general vision data, the model passes RT-DETR proposals through unchanged on `TEST_116` at 63.4% F1 until CCTV post-training teaches it overhead security scenes.
2. Standard MEVA annotations omit stationary objects. MEVA tracks actors involved in activities and leaves parked cars and idle people unlabelled. Training only on raw MEVA crops teaches a reviewer to delete valid static vehicles and standing people.

## Method

### Relabel harness

`relabel-harness/relabel/` implements the inference pipeline used for every row in our benchmark:

1. Proposal filtering in `nms.py` drops RT-DETR + ByteTrack boxes below `conf>=0.45`.
2. Crop-zoom VLM review in `review.py` sends the full camera frame with the candidate box drawn, plus a padded zoom crop, to the model. The model returns JSON with `decision` (`keep`, `remove`, or `fix_box`), `class` (`person` or `vehicle`), and optional coordinates. A multi-frame track is removed only when every sampled keyframe votes `remove`.
3. Deterministic duplicate removal in `nms.py` runs per-frame, class-wise Non-Maximum Suppression at `IoU=0.70`. An audit of raw RT-DETR false positives found about 400 near-duplicate overlapping boxes on already-matched objects; `NMS@0.70` clears those duplicates without hurting recall.

We chose `conf>=0.45` on `VAL_80` alone before scoring `TEST_116`. Because the grafted vision tower produces slightly noisier `fix_box` coordinates than RT-DETR on unseen cameras, Nemotron runs in `remove-only` mode plus `NMS@0.70`.

### Camera-disjoint data split

We split 196 exhaustively hand-labelled MEVA frames from `Meva-HandLabelled-2`, where every person and vehicle including parked cars is annotated, strictly by camera so no test camera appears in training or threshold selection:

- `VAL_80` holds 80 frames from 4 cameras (`G340`, `G421`, `G479`, `G638`) for Stage 3b SFT, Stage 4 GRPO rollouts, and threshold selection.
- `TEST_116` holds 116 frames from 6 unseen cameras (`G301`, `G326`, `G330`, `G331`, `G424`, `G506`) with 1,427 objects for held-out evaluation only.

### Four-stage Halo 1.3.1 training pipeline

All four stages ran on 4x H200 on Modal using `whitehalo==1.3.1` with `bf16`, `expert_parallel_size=1`, and `report_to: none`:

1. **Stage 1 projector alignment (`alive_labeler/stages/nemotron/nemotron_stage1.yaml`):** Grafted `nvidia/C-RADIOv4-H` onto `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and trained the multimodal projector on about 10,000 general vision rows from COCO, DocVQA, and TextVQA while keeping the vision tower and LLM frozen.
2. **Stage 2 and Stage 2b overhead SFT (`alive_labeler/stages/nemotron/nemotron_stage2.yaml`, `nemotron_stage2b.yaml`):** Unfroze `C-RADIOv4-H` and added LLM LoRA (`r=32`), training first on 9,001 MEVA CCTV rows (`train/stage2-meva`) and then on 6,000 VisDrone-DET overhead rows plus 1,000 COCO replay rows (`train/stage2b-visdrone`).
3. **Stage 3b exhaustive CCTV SFT (`alive_labeler/stages/nemotron/nemotron_stage3_hl.yaml`):** Trained on 6,255 rows (`train/stage3b-val80-visdrone`): `3x` oversampled `VAL_80` exhaustive crops plus 1,800 VisDrone-DET crops at `learning_rate=2e-5`. This fixed the MEVA stationary-object bias and lifted `TEST_116` F1 to 69.0% at `conf>=0.45` (66.2% at `conf>=0.30`).
4. **Stage 4 multimodal Offline GRPO (`alive_labeler/stages/nemotron/nemotron_stage4_grpo.yaml`):** Generated `K=4` on-policy vLLM rollouts per prompt from Stage 3b on `VAL_80` (`3,020` rollouts, `train/stage4-nemotron-grpo`), graded each rollout with a verifiable reward combining exact `keep`/`remove` F1 accuracy, continuous IoU on `fix_box`, and a penalty for breaking true detections, and trained with `scripts/training/grpo/offline.py`. Hyperparameters: DAPO loss, live PEFT KL at `kl_beta=0.04`, LoRA `r=32` (`lora_alpha=64`) on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj`, `out_proj` plus `multi_modal_projector` and `vision_final_layernorm` in `lora_modules_to_save`, `learning_rate=1e-5`, 1 epoch, finishing in 11.8 minutes on 4x H200.

Offline GRPO improved Nemotron on both `VAL_80` (79.9% to 81.5% F1) and held-out `TEST_116` (69.0% to 69.5% at `conf>=0.45`; 66.2% to 67.8% at `conf>=0.30`). Because Nemotron's grafted vision tower still had decision-boundary headroom after SFT, GRPO sharpened its precision without overfitting `VAL_80`'s four cameras the way it did on the already-saturated native Qwen VLMs. An earlier experimental Stage 3 SMPO ablation trained on un-exhausted MEVA labels scored 56.1% F1 with `NMS@0.70` and was discarded in favor of branching Stage 3b directly from Stage 2b.

## Results

Every row below ran through the same `relabel-harness` pipeline at `conf>=0.45` with deterministic class-wise `NMS@0.70`, greedy decoding at `temperature=0.0`, one run per model on a Modal H200, on held-out `TEST_116` (116 frames, 6 unseen cameras, 1,427 objects):

| # | Model (`TEST_116`, `conf>=0.45 + NMS@0.70`) | F1 | Precision | Recall | mAP50 | Person AP50 | Vehicle AP50 | FP/frame | Empty-frame FPs | F1 at `conf>=0.30` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Raw RT-DETR (no VLM) | 63.4% | 53.7% | 77.4% | 63.2% | 39.3% | 87.2% | 8.22 | 4 | 52.7% |
| 2 | Base `Qwen3-VL-4B-Instruct` | 54.9% | 53.8% | 56.1% | 47.3% | 21.0% | 73.6% | 5.94 | 0 | 49.8% |
| 3 | Best `Qwen3-VL-4B-Instruct` (Stage 3b HL SFT) | 67.9% | 67.0% | 68.9% | 61.3% | 37.4% | 85.2% | 4.18 | 0 | 66.2% |
| 4 | Base `Qwen3.6-35B-A3B` | 68.5% | 62.1% | 76.5% | 65.1% | 44.7% | 85.5% | 5.73 | 0 | 62.7% |
| 5 | Best `Qwen3.6-35B-A3B` (Stage 3b HL SFT, `ft-hf`) | 72.5% | 72.3% | 72.6% | 63.9% | 46.6% | 81.2% | 3.41 | 0 | 70.4% |
| 6 | Base Nemotron 3.5 (Stage 1 vision) | 63.4% | 53.7% | 77.4% | 63.2% | 39.3% | 87.2% | 8.22 | 4 | 52.8% |
| 7 | **Best Nemotron 3.5 (Stage 4 Offline GRPO)** | **69.5%** | **69.5%** | **69.6%** | **60.0%** | **39.9%** | **80.0%** | **3.76** | **0** | **67.8%** |

### Nemotron stage progression on `TEST_116`

| Stage (`conf>=0.45 + NMS@0.70`, unless noted) | F1 | Precision | Recall | mAP50 | Person AP50 | Vehicle AP50 | FP/frame | Empty-frame FPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stage 1 projector vision baseline | 63.4% | 53.7% | 77.4% | 63.2% | 39.3% | 87.2% | 8.22 | 4 |
| Stage 2 MEVA SFT (`conf>=0.30 + NMS@0.70`) | 60.6% | 48.9% | 79.5% | 65.6% | 46.5% | 84.6% | 10.21 | 2 |
| Stage 3 SMPO ablation on raw MEVA (`conf>=0.30 + NMS@0.70`) | 56.1% | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| Stage 3b HL SFT (`VAL_80` + VisDrone) | 69.0% | 65.3% | 73.2% | 61.6% | 38.8% | 84.3% | 4.78 | 0 |
| **Stage 4 Offline GRPO (shipped)** | **69.5%** | **69.5%** | **69.6%** | **60.0%** | **39.9%** | **80.0%** | **3.76** | **0** |

Stage 4 Offline GRPO raised precision by 4.2 points over Stage 3b SFT, from 65.3% to 69.5%, and cut false positives by 21% from 4.78 down to 3.76 per frame, while trading off Vehicle AP50 from 84.3% to 80.0%.

## How to reproduce

Unit tests run locally on CPU with the Python standard library. Dataset downloads pull from public Hugging Face with no token required. Evaluation and Stage 4 training dispatch to Modal:

```bash
# 1. Verify conf>=0.45 filtering, class-wise NMS@0.70, review parsing, and CLI (CPU, <1s)
make -C relabel-harness test

# 2. Download the exact eval and training datasets from Hugging Face (public, no token)
make -C relabel-harness download-data

# 3. Reproduce the 7-row TEST_116 benchmark table on Modal
make -C relabel-harness evals

# 4. Render the 7-row comparison SVG chart
make -C relabel-harness chart

# 5. Re-run Stage 4 whitehalo==1.3.1 Offline GRPO on Modal 4x H200 (~12 min)
make -C relabel-harness train MODEL=nemotron
```

## Platforms used

- **Modal** ran all four stages of `whitehalo==1.3.1` SFT and Offline GRPO training on 4x H200, all vLLM rollout and evaluation runs on 1x H200, persistent dataset and checkpoint volumes, and the 7-row `TEST_116` benchmark runner.
- **Hugging Face Hub** hosts the public merged checkpoint `harveypitt/relabel-nemotron-3.5-lightning-30b-a3b-grpo` and the public dataset `harveypitt/relabel-cctv-datasets`.

## Third-party models, software, and datasets

- White Circle Halo `1.3.1` (`base_commit: f46dfdbb0bd1217101ed308fd449485d0602d01e`, `https://github.com/whitecircle/halo`) provided the SFT and multimodal Offline GRPO training framework.
- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and `nvidia/C-RADIOv4-H` (NVIDIA Open Model License) supplied the base text model and grafted vision tower.
- Vision-grafting inspiration: [TNG Technology Consulting](https://huggingface.co/blog/tngtech/making-nvidia-nemotron-35-lightning-see) and [engram-ae/Nemotron-3.5-Lightning-Omni-30B-A3B-GGUF](https://huggingface.co/engram-ae/Nemotron-3.5-Lightning-Omni-30B-A3B-GGUF).
- RT-DETR (`rtdetr_r50vd`) and ByteTrack generated first-stage proposal drafts.
- MEVA (Multiview Extended Video with Activities) is licensed under CC BY 4.0 by Kitware / IARPA DIVA. K. Corona, K. Osterdahl, R. Collins, and A. Hoogs, *"MEVA: A Large-Scale Multiview, Multimodal Video Dataset for Activity Detection,"* IEEE/CVF WACV 2021. `https://mevadata.org`
- VisDrone-DET is licensed under CC BY-NC-SA 3.0 for non-commercial academic and research use by the AISKYEYE Team, Tianjin University. P. Zhu, L. Wen, D. Du, X. Bian, H. Fan, Q. Hu, and H. Ling, *"Detection and Tracking Meet Drones Challenge,"* IEEE TPAMI 2021. `https://github.com/VisDrone/VisDrone-Dataset`

## Limitations and what next

- **Small exhaustive dataset (196 frames total):** Our largest constraint was having only 196 exhaustively hand-labelled CCTV frames, split into 80 frames across 4 cameras for training (`VAL_80`) and 116 frames across 6 unseen cameras for testing (`TEST_116`). Because even 80 frames across 4 cameras drove a 6.1-point F1 gain at `conf>=0.45` and a 15.0-point gain at `conf>=0.30` on completely unseen cameras, we hypothesise that scaling to a larger and more varied exhaustive dataset covering thousands of frames across dozens of sites, weather conditions, and night or IR feeds could yield much larger gains from both SFT and verifiable-reward GRPO.
- **Box tightening on a grafted vision tower:** Grafted `C-RADIOv4-H` `fix_box` coordinates remain noisier than RT-DETR native boxes on unseen cameras, lowering `TEST_116` F1 when applied (`60.7%` vs `67.8%` at `conf>=0.30`), so inference runs in `remove-only` mode plus `NMS@0.70`. Larger exhaustive coordinate-refinement datasets and higher-resolution vision unfreezing are the direct next step.
- **Precision-recall trade-off under GRPO:** Vehicle AP50 moved from 84.3% after Stage 3b SFT to 80.0% after Stage 4 Offline GRPO in exchange for higher precision and 21% fewer false positives.
- **Evaluation repeats and licensing:** All `TEST_116` scores come from one greedy run at `temperature=0.0` (`repeats=1`) rather than multi-seed averages. VisDrone-DET carries a non-commercial research license under CC BY-NC-SA 3.0, so commercial deployment requires replacing the VisDrone overhead subset with commercially licensed overhead data.
