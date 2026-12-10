.PHONY: help test download-data evals eval-7rows chart train train-qwen36-sft train-qwen36-grpo train-qwen4b-sft train-qwen4b-grpo train-nemotron-s1 train-nemotron-s2 train-nemotron-s2b train-nemotron-s3b train-nemotron-s4-grpo

REPO_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
PYTHON ?= python3
MODEL ?= nemotron
DATA_DIR ?= /tmp/relabel-cctv-datasets
REPORT ?= /tmp/seven_rows_report.json
CHART ?= /tmp/relabel_7rows_test116.svg
HF_DATASET_REPO ?= harveypitt/relabel-cctv-datasets

help:
	@echo "Relabel by Alive Intelligence (relabel.dev) — Halo Competition Harness"
	@echo ""
	@echo "Quickstart:"
	@echo "  make test                     Run unit tests (conf>=0.45 + NMS@0.70 + review + COCO export)"
	@echo "  make download-data            Download $(HF_DATASET_REPO) from Hugging Face to $(DATA_DIR)"
	@echo "  make evals                    Reproduce the 7-row TEST_116 benchmark on Modal"
	@echo "  make chart                    Render 7-row TEST_116 comparison SVG from $(REPORT)"
	@echo "  make train MODEL=nemotron     Train Nemotron 3.5 Stage 4 Offline GRPO (ft-nemotron winner: 69.5% F1)"
	@echo "  make train MODEL=qwen36       Train Qwen3.6-35B-A3B Stage 3b HL SFT (ft-hf winner: 72.5% F1)"
	@echo "  make train MODEL=qwen4b       Train Qwen3-VL-4B Stage 3b HL SFT (4B comparison: 67.9% F1)"
	@echo ""
	@echo "All individual whitehalo==1.3.1 stages (Modal H200:4):"
	@echo "  make train-nemotron-s1        Nemotron 3.5 Stage 1 projector alignment (C-RADIOv4-H)"
	@echo "  make train-nemotron-s2        Nemotron 3.5 Stage 2 MEVA CCTV SFT"
	@echo "  make train-nemotron-s2b       Nemotron 3.5 Stage 2b VisDrone overhead SFT"
	@echo "  make train-nemotron-s3b       Nemotron 3.5 Stage 3b Exhaustive VAL_80 + VisDrone SFT"
	@echo "  make train-nemotron-s4-grpo   Nemotron 3.5 Stage 4 Offline GRPO"
	@echo "  make train-qwen36-sft         Qwen3.6-35B-A3B Stage 3b HL SFT"
	@echo "  make train-qwen36-grpo        Qwen3.6-35B-A3B Stage 4 Offline GRPO ablation"
	@echo "  make train-qwen4b-sft         Qwen3-VL-4B Stage 3b HL SFT"
	@echo "  make train-qwen4b-grpo        Qwen3-VL-4B Stage 4 Offline GRPO ablation"

test:
	PYTHONPATH=$(REPO_ROOT)/relabel-harness $(PYTHON) -m unittest discover -s $(REPO_ROOT)/relabel-harness/tests -v

download-data:
	$(PYTHON) -c "from huggingface_hub import snapshot_download; print(snapshot_download('$(HF_DATASET_REPO)', repo_type='dataset', local_dir='$(DATA_DIR)'))"

evals: eval-7rows

eval-7rows:
	cd $(REPO_ROOT) && modal run relabel-harness/eval/benchmark_7rows.py --out $(REPORT)

chart:
	$(PYTHON) $(REPO_ROOT)/relabel-harness/eval/render_7row_chart.py --input $(REPORT) --output $(CHART)

train:
ifeq ($(MODEL),nemotron)
	@$(MAKE) train-nemotron-s4-grpo
else ifeq ($(MODEL),qwen36)
	@$(MAKE) train-qwen36-sft
else ifeq ($(MODEL),qwen4b)
	@$(MAKE) train-qwen4b-sft
else
	@echo "Unknown MODEL='$(MODEL)'. Use MODEL=nemotron, MODEL=qwen36, or MODEL=qwen4b." >&2; exit 1
endif

train-qwen36-sft:
	cd $(REPO_ROOT) && modal run alive_labeler/stages/qwen/qwen36_35b_stage3_hl_modal.py

train-qwen36-grpo:
	cd $(REPO_ROOT) && modal run alive_labeler/stages/qwen/qwen36_35b_stage4_grpo_modal.py

train-qwen4b-sft:
	cd $(REPO_ROOT) && modal run alive_labeler/stages/qwen/qwen_stage3_hl_modal.py

train-qwen4b-grpo:
	cd $(REPO_ROOT) && modal run alive_labeler/stages/qwen/qwen_stage4_grpo_modal.py

train-nemotron-s1:
	cd $(REPO_ROOT) && modal run alive_labeler/stages/nemotron/nemotron_stage1_modal.py

train-nemotron-s2:
	cd $(REPO_ROOT) && modal run alive_labeler/stages/nemotron/nemotron_stage2_modal.py

train-nemotron-s2b:
	cd $(REPO_ROOT) && modal run alive_labeler/stages/nemotron/nemotron_stage2b_modal.py

train-nemotron-s3b:
	cd $(REPO_ROOT) && modal run alive_labeler/stages/nemotron/nemotron_stage3_hl_modal.py

train-nemotron-s4-grpo:
	cd $(REPO_ROOT) && modal run alive_labeler/stages/nemotron/nemotron_stage4_grpo_modal.py
