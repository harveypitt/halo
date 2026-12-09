.PHONY: help test eval-7rows chart train-qwen36-sft train-qwen36-grpo train-qwen4b-sft train-qwen4b-grpo train-nemotron-s1 train-nemotron-s2 train-nemotron-s2b train-nemotron-s3b train-nemotron-s4-grpo

REPO_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
PYTHON ?= python3
REPORT ?= /tmp/seven_rows_report.json
CHART ?= /tmp/relabel_7rows_test116.svg

help:
	@echo "Relabel by Alive Intelligence (relabel.dev) — Halo Competition Harness"
	@echo ""
	@echo "Core verification & evaluation:"
	@echo "  make test                    Run unit tests for conf>=0.45 + NMS@0.70 + review pipeline"
	@echo "  make eval-7rows              Reproduce the 7-row TEST_116 benchmark on Modal"
	@echo "  make chart                   Render 7-row TEST_116 comparison PNG from $(REPORT)"
	@echo ""
	@echo "Post-training recipes (whitehalo==1.3.1 on Modal H200:4):"
	@echo "  make train-qwen36-sft        Train Qwen3.6-35B-A3B Stage 3b HL SFT (ft-hf winner: 72.5% F1)"
	@echo "  make train-qwen36-grpo       Train Qwen3.6-35B-A3B Stage 4 Offline GRPO ablation"
	@echo "  make train-qwen4b-sft        Train Qwen3-VL-4B Stage 3b HL SFT (67.9% F1)"
	@echo "  make train-qwen4b-grpo       Train Qwen3-VL-4B Stage 4 Offline GRPO ablation"
	@echo "  make train-nemotron-s1       Train Nemotron 3.5 Stage 1 projector alignment (C-RADIOv4-H)"
	@echo "  make train-nemotron-s2       Train Nemotron 3.5 Stage 2 MEVA CCTV SFT"
	@echo "  make train-nemotron-s2b      Train Nemotron 3.5 Stage 2b VisDrone overhead SFT"
	@echo "  make train-nemotron-s3b      Train Nemotron 3.5 Stage 3b Exhaustive VAL_80 + VisDrone SFT"
	@echo "  make train-nemotron-s4-grpo  Train Nemotron 3.5 Stage 4 Offline GRPO (ft-nemotron winner: 69.5% F1)"

test:
	PYTHONPATH=$(REPO_ROOT)/relabel-harness $(PYTHON) -m unittest discover -s $(REPO_ROOT)/relabel-harness/tests -v

eval-7rows:
	cd $(REPO_ROOT) && modal run relabel-harness/eval/benchmark_7rows.py --out $(REPORT)

chart:
	$(PYTHON) $(REPO_ROOT)/relabel-harness/eval/render_7row_chart.py --input $(REPORT) --output $(CHART)

train-qwen36-sft:
	cd $(REPO_ROOT) && modal run alive_labeler/qwen36_35b_stage3_hl_modal.py

train-qwen36-grpo:
	cd $(REPO_ROOT) && modal run alive_labeler/qwen36_35b_stage4_grpo_modal.py

train-qwen4b-sft:
	cd $(REPO_ROOT) && modal run alive_labeler/qwen_stage3_hl_modal.py

train-qwen4b-grpo:
	cd $(REPO_ROOT) && modal run alive_labeler/qwen_stage4_grpo_modal.py

train-nemotron-s1:
	cd $(REPO_ROOT) && modal run alive_labeler/nemotron_stage1_modal.py

train-nemotron-s2:
	cd $(REPO_ROOT) && modal run alive_labeler/nemotron_stage2_modal.py

train-nemotron-s2b:
	cd $(REPO_ROOT) && modal run alive_labeler/nemotron_stage2b_modal.py

train-nemotron-s3b:
	cd $(REPO_ROOT) && modal run alive_labeler/nemotron_stage3_hl_modal.py

train-nemotron-s4-grpo:
	cd $(REPO_ROOT) && modal run alive_labeler/nemotron_stage4_grpo_modal.py
