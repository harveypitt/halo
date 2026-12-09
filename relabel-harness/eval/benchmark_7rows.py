"""Reproduce the 7-row held-out TEST_116 benchmark through the identical Relabel harness.

All 7 models pass through the exact same deterministic pipeline:
  RT-DETR proposals (conf >= 0.45) -> VLM crop-zoom review -> class-wise NMS@0.70.

Usage:
    modal run relabel-harness/eval/benchmark_7rows.py
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

ROOT = Path("/mnt/halo")
HL_ROOT = ROOT / "hand-labelled-meva-v1"
VAL_CAMERAS = frozenset({"G340", "G421", "G479", "G638"})
TEST_CAMERAS = frozenset({"G301", "G326", "G330", "G331", "G424", "G506"})
_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/root")

app = modal.App("relabel-benchmark-7rows")
volume = modal.Volume.from_name("halo-meva-fullframe-smoke-v1")
cpu_image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.1")
if modal.is_local():
    cpu_image = cpu_image.add_local_dir(
        str(REPO_ROOT / "relabel-harness" / "relabel"), "/root/relabel"
    ).add_local_file(
        str(REPO_ROOT / "alive_labeler" / "hand_labelled_eval_modal.py"),
        "/root/hand_labelled_eval_modal.py",
    )


@app.function(image=cpu_image, volumes={str(ROOT): volume}, cpu=4, memory=16384, timeout=300)
def score_seven_rows() -> dict[str, Any]:
    from hand_labelled_eval_modal import score_exhaustive
    from relabel.nms import clamp01
    from relabel.pipeline import RelabelConfig, run_relabel_on_draft

    volume.reload()
    coco = json.loads((HL_ROOT / "instances_default.json").read_text())
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    img_info = {}
    for im in coco["images"]:
        m = re.match(r"^(.*)-kf(\d+)\.jpg$", im["file_name"])
        assert m is not None
        img_info[im["id"]] = (m.group(1), int(m.group(2)), im["width"], im["height"])

    gt_by_key: dict[tuple[str, int], list[tuple[str, list[float]]]] = defaultdict(list)
    for ann in coco["annotations"]:
        cid, kf, w, h = img_info[ann["image_id"]]
        x, y, bw, bh = ann["bbox"]
        gt_by_key[(cid, kf)].append(
            (cat_map[ann["category_id"]], [clamp01(x / w), clamp01(y / h), clamp01((x + bw) / w), clamp01((y + bh) / h)])
        )

    all_keys = sorted((cid, kf) for cid, kf, _, _ in img_info.values())
    test_keys = [k for k in all_keys if k[0].split(".")[-1] in TEST_CAMERAS]
    all_cids = sorted({cid for cid, _ in all_keys})

    val_dir = ROOT / "meva-validation-inputs"
    avail_val_cids = {p.name for p in val_dir.iterdir() if p.is_dir()}
    val11 = set(all_cids) & avail_val_cids
    drafts = {
        c: json.loads((val_dir / c / "draft.json").read_text())
        if c in avail_val_cids
        else json.loads((HL_ROOT / "inputs" / c / "draft.json").read_text())
        for c in all_cids
    }

    def load_sharded_jsonl(base_dir: Path, fname: str, cset: set[str]) -> dict[str, list[dict[str, Any]]]:
        by_c: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sh in range(4):
            p = base_dir / f"shard-0{sh}" / fname
            if p.exists():
                for line in p.read_text().splitlines():
                    r = json.loads(line)
                    if r["clip"] in cset:
                        by_c[r["clip"]].append(r)
        return by_c

    def load_reviews(tag: str) -> dict[str, list[dict[str, Any]]]:
        d = HL_ROOT / "preds_19_v2" / tag
        revs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for line in (d / "review.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                revs[r["clip"]].append(r)
        return revs

    qb_val_raw = json.loads((ROOT / "meva-paired-validation-vllm-1/base.json").read_text())
    qb_val_map = qb_val_raw.get("tracks", qb_val_raw)
    qb_19_rev = load_reviews("qwen-base")
    q4_s3b_rev = load_reviews("qwen-stage3-hl")
    q36_base_rev = load_reviews("qwen36-35b-base")
    q36_s3b_rev = load_reviews("qwen36-35b-s3b")
    n1_val_rev = load_sharded_jsonl(ROOT / "nemotron-stage1-meva-eval-v1", "review.jsonl", val11)
    n1_19_rev = load_reviews("nemotron-stage1")
    n4_rev = load_reviews("nemotron-stage4-grpo")

    def build_preds(
        row_fn,
        *,
        min_conf: float,
        nms_iou: float | None,
    ) -> dict[tuple[str, int], list[tuple[str, float, list[float]]]]:
        preds: dict[tuple[str, int], list[tuple[str, float, list[float]]]] = {}
        for c in all_cids:
            tracks, revs, apply_fix = row_fn(c)
            cfg = RelabelConfig(min_conf=min_conf, nms_iou=nms_iou, apply_fix_box=apply_fix)
            by_frame = run_relabel_on_draft(tracks, revs, config=cfg)
            for fi, items in by_frame.items():
                preds[(c, fi)] = items
        return preds

    row_specs = [
        ("1. Raw RT-DETR (no VLM)", lambda c: (drafts[c], None, False)),
        (
            "2. Base Qwen3-VL-4B",
            lambda c: (
                ([t for t in qb_val_map[c] if not t["id"].startswith("A")], None, False)
                if (c in val11 and c in qb_val_map)
                else (drafts[c], qb_19_rev[c], True)
            ),
        ),
        ("3. Best Qwen3-VL-4B (S3b HL)", lambda c: (drafts[c], q4_s3b_rev[c], True)),
        ("4. Base Qwen3.6-35B-A3B", lambda c: (drafts[c], q36_base_rev[c], True)),
        ("5. Best Qwen3.6-35B-A3B (S3b HL)", lambda c: (drafts[c], q36_s3b_rev[c], True)),
        (
            "6. Base Nemotron 3.5 (Stage 1 vision)",
            lambda c: (drafts[c], n1_val_rev[c] if c in val11 else n1_19_rev[c], False),
        ),
        ("7. Best Nemotron 3.5 (Stage 4 GRPO)", lambda c: (drafts[c], n4_rev[c], False)),
    ]

    report: dict[str, Any] = {}
    for label, row_fn in row_specs:
        report[label] = {}
        for mode, conf, nms in [
            ("nms070_0.45", 0.45, 0.70),
            ("nms070_0.30", 0.30, 0.70),
            ("raw_0.45", 0.45, None),
        ]:
            preds = build_preds(row_fn, min_conf=conf, nms_iou=nms)
            report[label][mode] = score_exhaustive(gt_by_key, preds, test_keys)
    return report


@app.local_entrypoint()
def main(out: str = "/tmp/seven_rows_report.json") -> None:
    report = score_seven_rows.remote()
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n=== Relabel TEST_116 (116 frames, 6 unseen cameras, 1,427 objects) | conf>=0.45 + NMS@0.70 ===")
    header = f"{'Model':38s} | {'Prec':>6s} | {'Rec':>6s} | {'F1':>6s} | {'mAP50':>6s} | {'FP/fr':>6s} | {'EmpFP':>5s}"
    print(header)
    print("-" * len(header))
    for label, modes in report.items():
        m = modes["nms070_0.45"]
        print(
            f"{label:38s} | {m['prec']:5.1f}% | {m['rec']:5.1f}% | {m['f1']:5.1f}% | "
            f"{m['map50_pv']:5.1f}% | {m['fp_per_frame']:6.2f} | {m['empty_fp']:5d}"
        )
    print(f"\nSaved full JSON report to {out_path}")
