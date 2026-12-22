import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.build_test_1000_split import (
    build_official_records,
    download_annotations,
    validate_official_test_ids,
)
from scripts.run_test_1000 import validate_official_output_root


class OfficialTestSplitTests(unittest.TestCase):
    def test_official_ids_require_one_thousand_unique_ids_and_no_overlap(self):
        test_ids = list(range(20_001, 21_001))
        kb_ids = np.arange(1, 10_001, dtype=np.int64)
        validate_official_test_ids(test_ids, kb_ids, {30_000})

        with self.assertRaisesRegex(ValueError, "10,000-image KB"):
            validate_official_test_ids(
                [1, *test_ids[1:]],
                kb_ids,
                set(),
            )
        with self.assertRaisesRegex(ValueError, "1,000 unique IDs"):
            validate_official_test_ids(test_ids[:-1], kb_ids, set())
        with self.assertRaisesRegex(ValueError, "existing 100-image test"):
            validate_official_test_ids(test_ids, kb_ids, {test_ids[0]})

    def test_official_records_are_enriched_from_real_annotation_rows(self):
        images = [
            {
                "id": 123,
                "file_name": "000000000123.jpg",
                "width": 640,
                "height": 480,
            }
        ]
        records = build_official_records(
            [123],
            images,
            {123: 5},
            {123: 2},
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["image_id"], 123)
        self.assertEqual(records[0]["source"], "val2017")
        self.assertEqual(
            records[0]["coco_url"],
            "http://images.cocodataset.org/val2017/000000000123.jpg",
        )

        with self.assertRaisesRegex(ValueError, "fewer than 5 captions"):
            build_official_records([123], images, {123: 4}, {123: 2})
        with self.assertRaisesRegex(ValueError, "not found in COCO val2017"):
            build_official_records([999], images, {}, {})

    def test_incomplete_annotation_inputs_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = Path(directory)
            annotations = raw / "annotations"
            annotations.mkdir()
            existing = annotations / "instances_val2017.json"
            existing.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                download_annotations(raw)
            self.assertEqual(existing.read_text(encoding="utf-8"), "keep")

    def test_official_run_refuses_existing_or_legacy_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            experiments_root = root / "experiments"
            experiments_root.mkdir()
            legacy = experiments_root / "legacy"
            legacy.mkdir()
            official = experiments_root / "official"
            validate_official_output_root(official, legacy, experiments_root)

            official.mkdir()
            marker = official / "keep.txt"
            marker.write_text("existing output", encoding="utf-8")
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                validate_official_output_root(official, legacy, experiments_root)
            self.assertEqual(marker.read_text(encoding="utf-8"), "existing output")

            with self.assertRaisesRegex(ValueError, "legacy experiment directory"):
                validate_official_output_root(legacy, legacy, experiments_root)


if __name__ == "__main__":
    unittest.main()
