# `alive_labeler/` — Training stages, evaluation runners, and legacy prototypes

For the packaged **Relabel by Alive Intelligence (`relabel.dev`)** pipeline (`conf>=0.45` + VLM crop-zoom review + deterministic class-wise `NMS@0.70`), unit tests, and one-command `make` targets (`make test`, `make download-data`, `make evals`, `make train MODEL=...`), see [`../relabel-harness/README.md`](../relabel-harness/README.md).

## Directory layout

- `stages/nemotron/` — Halo `1.3.1` YAML configs and Modal runners for Nemotron 3.5 Lightning + grafted `C-RADIOv4-H` (Stages 1, 2, 2b, 3b HL SFT, Stage 3 SMPO ablation, and Stage 4 Offline GRPO).
- `stages/qwen/` — Halo `1.3.1` YAML configs and Modal runners for `Qwen3.6-35B-A3B` and `Qwen3-VL-4B-Instruct` (Stage 3b HL SFT and Stage 4 Offline GRPO ablation).
- `eval/` — Held-out `TEST_116` and MEVA Modal evaluation runners, camera split JSON, and chart scripts.
- `legacy/` — Earlier exploration, prototype audit, and dataset-drafting scripts kept for historical reproducibility.
- `docs/` — Early design notes.
