"""Command-line interface for Relabel by Alive Intelligence (relabel.dev)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from relabel.pipeline import RelabelConfig, run_relabel_on_draft


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="relabel",
        description="Relabel by Alive Intelligence (relabel.dev) — CCTV auto-labelling harness.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_label = sub.add_parser("label", help="Apply VLM review + conf filtering + class-wise NMS@0.70 to a draft JSON.")
    p_label.add_argument("--draft", type=Path, required=True, help="Input RT-DETR + ByteTrack draft JSON.")
    p_label.add_argument("--reviews", type=Path, default=None, help="Optional VLM review JSONL.")
    p_label.add_argument("--out", type=Path, required=True, help="Output filtered detections JSON.")
    p_label.add_argument("--min-conf", type=float, default=0.45, help="Minimum detector confidence (default: 0.45).")
    p_label.add_argument("--nms-iou", type=float, default=0.70, help="Class-wise NMS IoU threshold (default: 0.70).")
    p_label.add_argument("--remove-only", action="store_true", help="Keep original detector boxes (disable fix_box).")

    args = parser.parse_args(argv)
    if args.cmd == "label":
        draft_tracks = json.loads(args.draft.read_text())
        reviews = None
        if args.reviews is not None:
            reviews = [json.loads(line) for line in args.reviews.read_text().splitlines() if line.strip()]
        cfg = RelabelConfig(
            min_conf=args.min_conf,
            nms_iou=args.nms_iou if args.nms_iou > 0 else None,
            apply_fix_box=not args.remove_only,
        )
        preds = run_relabel_on_draft(draft_tracks, reviews, config=cfg)
        serializable = {
            str(frame): [{"class": c, "score": s, "box": b} for c, s, b in items]
            for frame, items in sorted(preds.items())
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(serializable, indent=2))
        total = sum(len(v) for v in preds.values())
        print(f"Wrote {total} detections across {len(preds)} frames to {args.out}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
