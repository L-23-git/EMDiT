#!/usr/bin/env python3

import json
import sys
import tempfile
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from data_utils import (
    caption_text,
    read_caption_records,
    reference_texts,
    resolve_image_path,
    split_indices,
)

class DataContractTests(unittest.TestCase):
    def test_jsonl_captions_and_reference_precedence(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "captions.jsonl"
            rows = [
                {
                    "image": "images/one.png",
                    "class": 3,
                    "captions": {"object": "a red bus"},
                    "references": ["a red bus", "a bus on the road"],
                },
                {
                    "image": "images/two.png",
                    "class": 4,
                    "full": "a person walking",
                },
            ]
            path.write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n",
                encoding="utf-8",
            )
            records = read_caption_records(path)

        self.assertEqual(caption_text(records[0], "object"), "a red bus")
        self.assertEqual(
            reference_texts(records[0], caption_key="object"),
            ["a red bus", "a bus on the road"],
        )
        self.assertEqual(
            caption_text(records[1], "object"),
            "a person walking",
        )

    def test_single_line_jsonl_is_one_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "caption.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "image": "one.png",
                        "captions": {"object": "one object"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            records = read_caption_records(path)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["image"], "one.png")

    def test_image_and_class_splits_are_deterministic(self):
        records = [
            {"image": f"{index}.png", "class": index // 2} for index in range(12)
        ]
        for split_level in ("class", "image"):
            first_train, first_val = split_indices(
                records,
                images_per_class=2,
                val_ratio=0.25,
                seed=7,
                split_level=split_level,
            )
            second_train, second_val = split_indices(
                records,
                images_per_class=2,
                val_ratio=0.25,
                seed=7,
                split_level=split_level,
            )
            self.assertEqual(first_train, second_train)
            self.assertEqual(first_val, second_val)
            self.assertFalse(set(first_train) & set(first_val))
            self.assertEqual(
                sorted(first_train + first_val),
                list(range(len(records))),
            )

    def test_image_path_uses_root_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "test_images" / "sample.png"
            image.parent.mkdir()
            image.write_bytes(b"not-an-image")
            resolved = resolve_image_path("nested/sample.png", root)
        self.assertEqual(resolved, image)

    def test_class_split_has_no_class_overlap_when_groups_are_unusual(self):
        records = [
            {"image": f"{index}.png", "class": class_id}
            for index, class_id in enumerate([0] * 10 + [0] * 10 + [1] * 10)
        ]
        train_indices, val_indices = split_indices(
            records,
            images_per_class=10,
            val_ratio=0.34,
            seed=5,
            split_level="class",
        )
        train_classes = {records[index]["class"] for index in train_indices}
        val_classes = {records[index]["class"] for index in val_indices}
        self.assertFalse(train_classes & val_classes)
        self.assertFalse(set(train_indices) & set(val_indices))

if __name__ == "__main__":
    unittest.main()
