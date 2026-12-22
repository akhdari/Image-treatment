from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.regenerate_official_siglip import (
    _ensure_index,
    build_caption_rows,
    preflight_images,
    write_resumable_matrix,
    _preprocess_image,
    _matrix_identity,
)


class OfficialSiglipGenerationTests(unittest.TestCase):
    def test_caption_rows_follow_official_faiss_caption_indices(self):
        master = [
            {"image_id": 20, "faiss_caption_indices": [5, 6, 7, 8, 9]},
            {"image_id": 10, "faiss_caption_indices": [0, 1, 2, 3, 4]},
        ]
        groups = [
            {
                "image_id": 20,
                "caption_raw": [f"raw twenty {i}" for i in range(5)],
                "caption_clean": [f"clean twenty {i}" for i in range(5)],
            },
            {
                "image_id": 10,
                "caption_raw": [f"raw ten {i}" for i in range(5)],
                "caption_clean": [f"clean ten {i}" for i in range(5)],
            },
        ]

        rows = build_caption_rows(master, groups, expected_count=10)

        self.assertEqual([row["caption_id"] for row in rows], list(range(10)))
        self.assertEqual([row["image_id"] for row in rows], [10] * 5 + [20] * 5)
        self.assertEqual(rows[5]["caption_raw"], "raw twenty 0")

    def test_caption_rows_reject_incomplete_or_duplicate_mapping(self):
        master = [{"image_id": 10, "faiss_caption_indices": [0, 1, 2, 3, 3]}]
        groups = [
            {
                "image_id": 10,
                "caption_raw": [f"raw {i}" for i in range(5)],
                "caption_clean": [f"clean {i}" for i in range(5)],
            }
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate official caption row"):
            build_caption_rows(master, groups, expected_count=5)

    def test_preflight_reports_missing_source_without_creating_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            existing = root / "train2017" / "000000000010.jpg"
            existing.parent.mkdir()
            Image.new("RGB", (20, 10), (20, 40, 60)).save(existing)
            absent = root / "train2017" / "000000000020.jpg"
            rows = [
                {
                    "split": "kb",
                    "image_id": 10,
                    "file_name": existing.name,
                    "path": existing,
                },
                {
                    "split": "kb",
                    "image_id": 20,
                    "file_name": absent.name,
                    "path": absent,
                },
            ]

            available, missing = preflight_images(rows)

            self.assertEqual(len(available), 1)
            self.assertEqual(missing, [absent])
            self.assertEqual(sorted(path.name for path in root.rglob("*") if path.is_file()),
                             ["000000000010.jpg"])

    def test_image_preprocessing_matches_phase1_rgb_resize(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "source.png"
            Image.new("RGB", (40, 20), (12, 34, 56)).save(path)

            processed = _preprocess_image(path, max_side=10, jpeg_quality=95)

            self.assertEqual(processed.mode, "RGB")
            self.assertEqual(processed.size, (10, 5))

    def test_resumable_matrix_continues_and_never_reencodes_completed_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "embeddings" / "siglip-b16" / "kb_img.npy"
            manifest_path = root / "manifest.json"
            manifest_path.write_text('{"outputs": {}}\n', encoding="utf-8")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            ids = [10, 20, 30]
            row_sources = [10, 20, 30]
            identity = _matrix_identity(
                run_fingerprint="fixture",
                name="kb_img.npy",
                rows=3,
                ids=ids,
                row_source_fingerprint="fixture-sources",
            )
            calls = []

            def interrupted_encoder(batch):
                calls.append(list(batch))
                if batch[0] == 30:
                    raise RuntimeError("simulated interruption")
                vectors = np.zeros((len(batch), 768), dtype=np.float32)
                for row, image_id in enumerate(batch):
                    vectors[row, image_id // 10 - 1] = 1.0
                return vectors

            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                write_resumable_matrix(
                    target,
                    row_count=3,
                    ids=ids,
                    row_sources=row_sources,
                    identity=identity,
                    batch_size=2,
                    encode_batch=interrupted_encoder,
                    manifest=manifest,
                    manifest_path=manifest_path,
                )
            self.assertFalse(target.exists())
            self.assertTrue(target.with_name(".kb_img.npy.state.json").is_file())

            def resumed_encoder(batch):
                calls.append(list(batch))
                vectors = np.zeros((len(batch), 768), dtype=np.float32)
                for row, image_id in enumerate(batch):
                    vectors[row, image_id // 10 - 1] = 1.0
                return vectors

            vectors = write_resumable_matrix(
                target,
                row_count=3,
                ids=ids,
                row_sources=row_sources,
                identity=identity,
                batch_size=2,
                encode_batch=resumed_encoder,
                manifest=manifest,
                manifest_path=manifest_path,
            )
            self.assertEqual(calls, [[10, 20], [30], [30]])
            self.assertEqual(vectors.shape, (3, 768))
            self.assertEqual(np.argmax(vectors, axis=1).tolist(), [0, 1, 2])

            def must_not_encode(_batch):
                raise AssertionError("completed output should be reused")

            reused = write_resumable_matrix(
                target,
                row_count=3,
                ids=ids,
                row_sources=row_sources,
                identity=identity,
                batch_size=2,
                encode_batch=must_not_encode,
                manifest=manifest,
                manifest_path=manifest_path,
            )
            self.assertTrue(np.array_equal(vectors, reused))
            del reused, vectors

    def test_flatip_index_is_written_and_revalidated_without_replacement(self):
        import faiss

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            index_path = root / "index" / "kb_img.index"
            manifest_path = root / "manifest.json"
            manifest_path.write_text('{"outputs": {}}\n', encoding="utf-8")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            vectors = np.zeros((3, 768), dtype=np.float32)
            vectors[0, 0] = 1.0
            vectors[1, 1] = 1.0
            vectors[2, 2] = 1.0

            _ensure_index(
                index_path,
                vectors,
                manifest=manifest,
                manifest_path=manifest_path,
                faiss_module=faiss,
            )
            output_key = str(index_path.relative_to(root))
            first_hash = manifest["outputs"][output_key]["sha256"]
            _ensure_index(
                index_path,
                vectors,
                manifest=manifest,
                manifest_path=manifest_path,
                faiss_module=faiss,
            )

            index = faiss.read_index(str(index_path))
            self.assertEqual(index.d, 768)
            self.assertEqual(index.ntotal, 3)
            self.assertEqual(
                manifest["outputs"][output_key]["sha256"],
                first_hash,
            )


if __name__ == "__main__":
    unittest.main()
