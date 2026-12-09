"""Deterministic confidence filtering and class-wise Non-Maximum Suppression (NMS)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def box_iou(a: list[float], b: list[float]) -> float:
    """Compute IoU between two normalized [x1, y1, x2, y2] boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def classwise_nms(
    detections: list[tuple[str, float, list[float]]],
    iou_threshold: float = 0.70,
) -> list[tuple[str, float, list[float]]]:
    """Suppress lower-confidence same-class boxes whose IoU >= iou_threshold."""
    if iou_threshold is None:
        return list(detections)

    by_cls: dict[str, list[tuple[float, list[float]]]] = defaultdict(list)
    for cls, score, box in detections:
        by_cls[cls].append((float(score), list(box)))

    kept_all: list[tuple[str, float, list[float]]] = []
    for cls, items in by_cls.items():
        items.sort(key=lambda item: -item[0])
        kept: list[tuple[float, list[float]]] = []
        for score, box in items:
            if all(box_iou(box, prev_box) < iou_threshold for _, prev_box in kept):
                kept.append((score, box))
        for score, box in kept:
            kept_all.append((cls, score, box))
    return kept_all


def apply_conf_and_nms(
    tracks: list[dict[str, Any]],
    *,
    min_conf: float = 0.45,
    nms_iou: float | None = 0.70,
) -> dict[int, list[tuple[str, float, list[float]]]]:
    """Filter track boxes by confidence and apply deterministic per-frame class-wise NMS."""
    by_frame: dict[int, list[tuple[str, float, list[float]]]] = defaultdict(list)
    for track in tracks:
        cls = track["class"]
        for entry in track.get("boxes", []):
            score = float(entry.get("score", 1.0))
            if score >= min_conf:
                box = [clamp01(c) for c in entry["box"]]
                by_frame[int(entry["frame"])].append((cls, score, box))

    if nms_iou is None:
        return dict(by_frame)
    return {frame: classwise_nms(items, iou_threshold=nms_iou) for frame, items in by_frame.items()}
