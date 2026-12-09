"""Relabel by Alive Intelligence (relabel.dev) — CCTV auto-labelling harness."""

from relabel.nms import apply_conf_and_nms, box_iou, classwise_nms
from relabel.pipeline import RelabelConfig, run_relabel_on_draft
from relabel.review import apply_vlm_reviews, build_review_prompt, parse_review_json

__all__ = [
    "RelabelConfig",
    "apply_conf_and_nms",
    "apply_vlm_reviews",
    "box_iou",
    "build_review_prompt",
    "classwise_nms",
    "parse_review_json",
    "run_relabel_on_draft",
]
