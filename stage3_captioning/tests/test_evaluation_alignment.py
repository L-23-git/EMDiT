#!/usr/bin/env python3

import json
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from evaluate_umbrae_caption import (
    UMBRAE_METRICS,
    align_predictions,
    load_predictions,
)

class EvaluationAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.captions = [
            {"image": "a.png"},
            {"image": "b.png"},
            {"image": "c.png"},
        ]

    def test_aligns_by_index(self):
        predictions = [
            {"index": 2, "prediction": "third"},
            {"index": 0, "prediction": "first"},
            {"index": 1, "prediction": "second"},
        ]
        aligned = align_predictions(
            predictions,
            self.captions,
            [0, 1, 2],
        )
        self.assertEqual(
            [record["prediction"] for record in aligned],
            ["first", "second", "third"],
        )

    def test_aligns_by_image_basename(self):
        predictions = [
            {"image": "nested/c.png", "prediction": "third"},
            {"image": "nested/a.png", "prediction": "first"},
            {"image": "nested/b.png", "prediction": "second"},
        ]
        aligned = align_predictions(
            predictions,
            self.captions,
            [0, 1, 2],
        )
        self.assertEqual(
            [record["prediction"] for record in aligned],
            ["first", "second", "third"],
        )

    def test_rejects_positional_index_mismatch(self):
        predictions = [
            {"index": 0, "prediction": "first"},
            {"index": 2, "prediction": "wrong"},
        ]
        with self.assertRaises(ValueError):
            align_predictions(predictions, self.captions, [0, 1])

    def test_loads_json_prediction_mapping(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.json"
            path.write_text(
                json.dumps(
                    {
                        "a.png": "first",
                        "b.png": {"prediction": "second"},
                    }
                ),
                encoding="utf-8",
            )
            records = load_predictions(path)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["prediction"], "first")

    def test_loads_single_line_jsonl_prediction(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "predictions.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "index": 0,
                        "image": "a.png",
                        "prediction": "first",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            records = load_predictions(path)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["index"], 0)

    def test_protocol_has_exactly_ten_umbrae_metrics(self):
        self.assertEqual(len(UMBRAE_METRICS), 10)
        self.assertEqual(UMBRAE_METRICS[-2:], ("CLIP-S", "RefCLIP-S"))

if __name__ == "__main__":
    unittest.main()
