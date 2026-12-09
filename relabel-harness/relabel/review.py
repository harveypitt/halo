"""VLM crop-zoom review prompt construction, JSON parsing, and track application."""

from __future__ import annotations

import base64
import copy
import io
import json
import re
from typing import Any

from relabel.nms import clamp01

CLASSES = ("person", "vehicle", "bike")

REVIEW_SYSTEM_PROMPT = (
    "You review CCTV object-detector proposals. You see the full frame with a red "
    "box around the proposal and a zoomed crop around that same red box. Reply with "
    "strict JSON only: {\"decision\": \"keep\"|\"remove\"|\"fix_box\", "
    "\"class\": \"person\"|\"vehicle\"|\"bike\", \"box\": [x1, y1, x2, y2]} "
    "with coordinates in 0..1000 relative to the full frame."
)


def quantize_box(box: list[float]) -> list[int]:
    return [int(round(clamp01(c) * 1000)) for c in box]


def dequantize_box(box: list[float | int]) -> list[float]:
    vals = [float(c) for c in box]
    if max(vals) > 1.5:
        vals = [c / 1000.0 for c in vals]
    x1, y1, x2, y2 = [clamp01(c) for c in vals]
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def build_review_prompt(cls: str, box: list[float]) -> str:
    q = quantize_box(box)
    return (
        f"Review this RT-DETR proposal: class={cls}, box={q} (0..1000 full-frame coords). "
        "Keep true people/vehicles/bikes (including stationary parked cars), fix shifted "
        "boxes, and remove false alarms (shadows, poles, reflections, bushes, signage). "
        "Return strict JSON only."
    )


def render_review_pair(image: Any, box: list[float]) -> tuple[str, str]:
    """Render (full_frame_b64, zoomed_crop_b64) JPEGs with a red overlay around box."""
    from PIL import ImageDraw

    w, h = image.size
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h

    full_im = image.copy()
    d = ImageDraw.Draw(full_im)
    d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=max(2, int(round(min(w, h) * 0.004))))

    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    pad_x, pad_y = max(bw * 1.5, w * 0.08), max(bh * 1.5, h * 0.08)
    cx1, cy1 = max(0, int(round(x1 - pad_x))), max(0, int(round(y1 - pad_y)))
    cx2, cy2 = min(w, int(round(x2 + pad_x))), min(h, int(round(y2 + pad_y)))
    crop_im = image.crop((cx1, cy1, cx2, cy2))
    dc = ImageDraw.Draw(crop_im)
    dc.rectangle([x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], outline=(255, 0, 0), width=2)

    def _b64(im: Any) -> str:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    return _b64(full_im), _b64(crop_im)


def parse_review_json(text: str | None) -> dict[str, Any] | None:
    """Parse a VLM review response, tolerating markdown fences or thinking tags."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        m = re.search(r"\{[^{}]*\}", cleaned)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def apply_vlm_reviews(
    draft_tracks: list[dict[str, Any]],
    review_records: list[dict[str, Any]],
    *,
    apply_fix: bool = True,
) -> list[dict[str, Any]]:
    """Apply VLM keep/remove/fix_box review records to RT-DETR draft tracks.

    A multi-frame track is removed only when every sampled keyframe review votes
    ``remove`` (conservative track-level unanimity, matching hand_labelled_eval_modal.py).
    """
    by_track: dict[str, list[tuple[int, dict[str, Any] | None]]] = {}
    for rec in review_records:
        key = rec.get("key")
        if isinstance(key, (list, tuple)) and len(key) >= 2:
            tid, frame = str(key[0]), int(key[1])
        else:
            tid = str(rec.get("track_id", ""))
            frame = int(rec.get("frame", 0))
        if tid:
            by_track.setdefault(tid, []).append((frame, parse_review_json(rec.get("content"))))

    kept_tracks: list[dict[str, Any]] = []
    for raw_track in draft_tracks:
        track = copy.deepcopy(raw_track)
        recs = by_track.get(str(track["id"]), [])
        if recs and all(isinstance(d, dict) and str(d.get("decision", "")).lower().strip() == "remove" for _, d in recs):
            continue

        fixes: dict[int, list[float]] = {}
        if apply_fix:
            for frame, d in recs:
                if isinstance(d, dict) and str(d.get("decision", "")).lower().strip() == "fix_box":
                    box = d.get("box")
                    target_frame = int(d.get("frame", frame))
                    if isinstance(box, list) and len(box) == 4:
                        norm = dequantize_box(box)
                        if norm[0] < norm[2] and norm[1] < norm[3]:
                            fixes[target_frame] = norm

        if apply_fix and fixes:
            for b in track.get("boxes", []):
                fi = int(b["frame"])
                if fi in fixes:
                    b["box"] = fixes[fi]
        kept_tracks.append(track)
    return kept_tracks
