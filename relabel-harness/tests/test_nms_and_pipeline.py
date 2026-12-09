"""Unit tests for Relabel deterministic confidence filtering, NMS@0.70, and VLM review application."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from relabel.cli import main as cli_main
from relabel.nms import apply_conf_and_nms, box_iou, classwise_nms
from relabel.pipeline import RelabelConfig, export_coco_predictions, run_relabel_on_draft
from relabel.review import parse_review_json


class TestRelabelHarness(unittest.TestCase):
    def test_box_iou_exact_and_disjoint(self) -> None:
        self.assertEqual(box_iou([0.1, 0.1, 0.5, 0.5], [0.1, 0.1, 0.5, 0.5]), 1.0)
        self.assertEqual(box_iou([0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.8, 0.8]), 0.0)

    def test_classwise_nms_suppresses_same_class_duplicates_only(self) -> None:
        dets = [
            ("vehicle", 0.90, [0.10, 0.10, 0.40, 0.40]),
            ("vehicle", 0.72, [0.11, 0.11, 0.40, 0.40]),  # duplicate (>0.70 IoU) -> dropped
            ("person", 0.75, [0.10, 0.10, 0.40, 0.40]),   # different class -> kept
        ]
        kept = classwise_nms(dets, iou_threshold=0.70)
        self.assertEqual(len(kept), 2)
        self.assertIn(("vehicle", 0.90, [0.10, 0.10, 0.40, 0.40]), kept)
        self.assertIn(("person", 0.75, [0.10, 0.10, 0.40, 0.40]), kept)

    def test_apply_conf_and_nms_filters_low_confidence(self) -> None:
        tracks = [
            {
                "id": "T1",
                "class": "person",
                "boxes": [
                    {"frame": 10, "score": 0.35, "box": [0.1, 0.1, 0.2, 0.3]},
                    {"frame": 10, "score": 0.62, "box": [0.5, 0.5, 0.6, 0.7]},
                ],
            }
        ]
        by_frame = apply_conf_and_nms(tracks, min_conf=0.45, nms_iou=0.70)
        self.assertEqual(list(by_frame.keys()), [10])
        self.assertEqual(len(by_frame[10]), 1)
        self.assertEqual(by_frame[10][0][1], 0.62)

    def test_parse_review_json_handles_thinking_and_fences(self) -> None:
        raw = '<think>looks like a shadow</think>\n```json\n{"decision": "remove"}\n```'
        self.assertEqual(parse_review_json(raw), {"decision": "remove"})

    def test_run_relabel_on_draft_applies_remove_fix_and_nms(self) -> None:
        draft = [
            {"id": "T1", "class": "vehicle", "boxes": [{"frame": 0, "score": 0.85, "box": [0.10, 0.10, 0.40, 0.40]}]},
            {"id": "T2", "class": "vehicle", "boxes": [{"frame": 0, "score": 0.70, "box": [0.11, 0.11, 0.40, 0.40]}]},
            {"id": "T3", "class": "person", "boxes": [{"frame": 0, "score": 0.80, "box": [0.60, 0.60, 0.70, 0.80]}]},
        ]
        reviews = [
            {"key": ["T1", 0], "content": '{"decision": "fix_box", "class": "vehicle", "box": [120, 120, 420, 420]}'},
            {"key": ["T3", 0], "content": '{"decision": "remove"}'},
        ]
        preds = run_relabel_on_draft(draft, reviews, config=RelabelConfig(min_conf=0.45, nms_iou=0.70, apply_fix_box=True))
        self.assertEqual(len(preds[0]), 1)
        cls, score, box = preds[0][0]
        self.assertEqual(cls, "vehicle")
        self.assertEqual(score, 0.85)
        self.assertEqual(box, [0.12, 0.12, 0.42, 0.42])

        preds_rem = run_relabel_on_draft(draft, reviews, config=RelabelConfig(min_conf=0.45, nms_iou=0.70, apply_fix_box=False))
        self.assertEqual(preds_rem[0][0][2], [0.10, 0.10, 0.40, 0.40])

    def test_cli_and_coco_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            draft_path = tmp_path / "draft.json"
            out_path = tmp_path / "labeled.json"
            draft_path.write_text(
                json.dumps([{"id": "T1", "class": "person", "boxes": [{"frame": 5, "score": 0.75, "box": [0.2, 0.2, 0.4, 0.6]}]}])
            )
            self.assertEqual(cli_main(["label", "--draft", str(draft_path), "--out", str(out_path)]), 0)
            labeled = json.loads(out_path.read_text())
            self.assertEqual(len(labeled["5"]), 1)

            coco_path = tmp_path / "coco.json"
            export_coco_predictions(
                {("clipA", 5): [("person", 0.75, [0.2, 0.2, 0.4, 0.6])]},
                {("clipA", 5): (1, 1000, 500)},
                coco_path,
            )
            coco = json.loads(coco_path.read_text())
            self.assertEqual(coco["annotations"][0]["bbox"], [200.0, 100.0, 200.0, 200.0])


if __name__ == "__main__":
    unittest.main()
