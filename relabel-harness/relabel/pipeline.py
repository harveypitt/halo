"""End-to-end Relabel pipeline: RT-DETR draft -> VLM review -> conf>=0.45 + NMS@0.70 -> COCO export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from relabel.nms import apply_conf_and_nms
from relabel.review import CLASSES, apply_vlm_reviews


@dataclass(frozen=True)
class RelabelConfig:
    """Default Relabel operating point tuned exclusively on VAL_80."""

    min_conf: float = 0.45
    nms_iou: float | None = 0.70
    apply_fix_box: bool = True


def run_relabel_on_draft(
    draft_tracks: list[dict[str, Any]],
    review_records: list[dict[str, Any]] | None = None,
    *,
    config: RelabelConfig = RelabelConfig(),
) -> dict[int, list[tuple[str, float, list[float]]]]:
    """Run the deterministic Relabel post-processing harness on a clip's draft tracks.

    Steps:
      1. Apply VLM crop-zoom review decisions (keep / remove / optional fix_box).
      2. Filter proposals below `config.min_conf` (default 0.45, tuned on VAL_80).
      3. Run deterministic per-frame class-wise NMS at `config.nms_iou` (default 0.70).
    """
    reviewed = (
        apply_vlm_reviews(draft_tracks, review_records, apply_fix=config.apply_fix_box)
        if review_records
        else draft_tracks
    )
    return apply_conf_and_nms(reviewed, min_conf=config.min_conf, nms_iou=config.nms_iou)


def export_coco_predictions(
    preds_by_frame: dict[tuple[str, int], list[tuple[str, float, list[float]]]],
    image_meta: dict[tuple[str, int], tuple[int, int, int]],
    output_path: Path,
) -> Path:
    """Write normalized frame predictions to standard COCO JSON format."""
    cat_to_id = {name: idx + 1 for idx, name in enumerate(CLASSES)}
    annotations: list[dict[str, Any]] = []
    ann_id = 1
    for key, dets in sorted(preds_by_frame.items()):
        if key not in image_meta:
            continue
        img_id, w, h = image_meta[key]
        for cls, score, box in dets:
            if cls not in cat_to_id:
                continue
            x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat_to_id[cls],
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "score": round(float(score), 4),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    payload = {
        "categories": [{"id": i, "name": n} for n, i in cat_to_id.items()],
        "annotations": annotations,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    return output_path
