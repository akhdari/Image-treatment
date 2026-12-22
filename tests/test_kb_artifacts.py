import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kb_artifacts import (
    index_path,
    load_kb_image_embeddings,
    load_kb_image_ids,
    load_kb_text_artifacts,
    load_test_ids,
    read_metadata,
    validate_faiss_index,
    validate_text_caption_records,
)


class FakeIndex:
    def __init__(self, vectors, *, metric_type=0, id_map=None):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.ntotal = len(self.vectors)
        self.d = self.vectors.shape[1]
        self.metric_type = metric_type
        self.id_map = id_map

    def reconstruct_n(self, start, count):
        return self.vectors[start:start + count]


class FakeFaiss:
    METRIC_INNER_PRODUCT = 0

    def __init__(self, index):
        self.index = index

    def read_index(self, path):
        if not path:
            raise ValueError("Index path must be provided")
        return self.index


class KBArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.embedding_dir = Path(self.temp.name) / "embeddings" / "siglip-b16"
        self.embedding_dir.mkdir(parents=True)

    def tearDown(self):
        self.temp.cleanup()

    def test_prefers_official_ids_and_accepts_legacy_name(self):
        np.save(self.embedding_dir / "ids_kb.npy", np.asarray([11, 12]))
        np.save(self.embedding_dir / "kb_img_ids.npy", np.asarray([21, 22]))
        self.assertEqual(
            load_kb_image_ids(self.embedding_dir, expected_count=2).tolist(),
            [21, 22],
        )
        (self.embedding_dir / "kb_img_ids.npy").unlink()
        self.assertEqual(
            load_kb_image_ids(self.embedding_dir, expected_count=2).tolist(),
            [11, 12],
        )

    def test_kb_ids_require_unique_expected_count_and_expected_set(self):
        path = self.embedding_dir / "kb_img_ids.npy"
        np.save(path, np.asarray([11, 11]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_kb_image_ids(self.embedding_dir)
        np.save(path, np.asarray([11, 12]))
        with self.assertRaisesRegex(ValueError, "3 unique IDs"):
            load_kb_image_ids(self.embedding_dir, expected_count=3)
        with self.assertRaisesRegex(ValueError, "expected KB IDs"):
            load_kb_image_ids(self.embedding_dir, expected_ids={11, 13})

    def test_image_embeddings_validate_dimension_finiteness_and_norm(self):
        ids = np.asarray([11, 12])
        path = self.embedding_dir / "kb_img.npy"
        np.save(path, np.eye(2, dtype=np.float32))
        vectors = load_kb_image_embeddings(
            self.embedding_dir,
            ids,
            dimension=2,
        )
        self.assertEqual(vectors.shape, (2, 2))
        bad_shape_dir = Path(self.temp.name) / "bad-shape"
        bad_shape_dir.mkdir()
        np.save(bad_shape_dir / "kb_img.npy", np.ones((2, 3), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "shape"):
            load_kb_image_embeddings(bad_shape_dir, ids, dimension=2)
        bad_values_dir = Path(self.temp.name) / "bad-values"
        bad_values_dir.mkdir()
        np.save(
            bad_values_dir / "kb_img.npy",
            np.asarray([[1.0, 0.0], [np.nan, 0.0]], dtype=np.float32),
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            load_kb_image_embeddings(bad_values_dir, ids, dimension=2)

    def test_text_mappings_are_required_and_checked(self):
        kb_ids = np.asarray([11, 12])
        vectors = np.eye(2, dtype=np.float32)
        np.save(self.embedding_dir / "kb_txt.npy", vectors)
        with self.assertRaisesRegex(FileNotFoundError, "cannot be inferred"):
            load_kb_text_artifacts(self.embedding_dir, kb_ids, dimension=2)

        np.save(self.embedding_dir / "kb_txt_caption_ids.npy", [101, 102])
        np.save(self.embedding_dir / "kb_txt_image_ids.npy", [11, 12])
        loaded, caption_ids, image_ids = load_kb_text_artifacts(
            self.embedding_dir,
            kb_ids,
            dimension=2,
        )
        self.assertEqual(loaded.shape, (2, 2))
        self.assertEqual(caption_ids.tolist(), [101, 102])
        self.assertEqual(image_ids.tolist(), [11, 12])

        np.save(self.embedding_dir / "kb_txt_image_ids.npy", [11, 13])
        with self.assertRaisesRegex(ValueError, "outside the KB"):
            load_kb_text_artifacts(self.embedding_dir, kb_ids, dimension=2)

    def test_caption_image_mapping_must_match_caption_table(self):
        caption_ids = np.asarray([101, 102])
        image_ids = np.asarray([11, 12])
        rows = [
            {"caption_id": 101, "image_id": 11},
            {"caption_id": 102, "image_id": 12},
        ]
        validate_text_caption_records(caption_ids, image_ids, rows)
        with self.assertRaisesRegex(ValueError, "disagree"):
            validate_text_caption_records(
                caption_ids,
                np.asarray([11, 11]),
                rows,
            )
        with self.assertRaisesRegex(ValueError, "absent"):
            validate_text_caption_records(caption_ids, image_ids, rows[:1])

    def test_official_and_legacy_index_paths(self):
        root = Path(self.temp.name)
        index_dir = root / "index"
        index_dir.mkdir()
        official = index_dir / "kb_img.index"
        official.touch()
        legacy = index_dir / "siglip-b16_flatip.faiss"
        legacy.touch()
        self.assertEqual(
            index_path(index_dir, self.embedding_dir, encoder="siglip-b16", kind="image"),
            official,
        )
        official.unlink()
        self.assertEqual(
            index_path(index_dir, self.embedding_dir, encoder="siglip-b16", kind="image"),
            legacy,
        )

    def test_faiss_index_matches_vector_rows_dimensions_and_metric(self):
        vectors = np.eye(2, dtype=np.float32)
        path = Path(self.temp.name) / "kb_img.index"
        matching = FakeFaiss(FakeIndex(vectors))
        self.assertIs(
            validate_faiss_index(path, vectors, faiss_module=matching),
            matching.index,
        )
        with self.assertRaisesRegex(ValueError, "row order"):
            validate_faiss_index(
                path,
                vectors,
                faiss_module=FakeFaiss(FakeIndex(vectors[::-1])),
            )
        with self.assertRaisesRegex(ValueError, "dimension"):
            validate_faiss_index(
                path,
                vectors,
                faiss_module=FakeFaiss(FakeIndex(np.eye(2, 3, dtype=np.float32))),
            )
        with self.assertRaisesRegex(ValueError, "inner-product"):
            validate_faiss_index(
                path,
                vectors,
                faiss_module=FakeFaiss(FakeIndex(vectors, metric_type=1)),
            )
        with self.assertRaisesRegex(ValueError, "contains 1 vectors"):
            validate_faiss_index(
                path,
                vectors,
                faiss_module=FakeFaiss(FakeIndex(vectors[:1])),
            )
        with self.assertRaisesRegex(ValueError, "non-positional"):
            validate_faiss_index(
                path,
                vectors,
                faiss_module=FakeFaiss(
                    FakeIndex(vectors, id_map=np.asarray([7, 8]))
                ),
            )

    def test_real_faiss_flat_ip_serialization_when_installed(self):
        try:
            import faiss
        except ImportError:
            self.skipTest("faiss-cpu is not installed in the active interpreter")
        vectors = np.eye(2, dtype=np.float32)
        path = Path(self.temp.name) / "kb_img.index"
        index = faiss.IndexFlatIP(2)
        index.add(vectors)
        faiss.write_index(index, str(path))
        validate_faiss_index(path, vectors)

        reversed_index = faiss.IndexFlatIP(2)
        reversed_index.add(vectors[::-1].copy())
        faiss.write_index(reversed_index, str(path))
        with self.assertRaisesRegex(ValueError, "row order"):
            validate_faiss_index(path, vectors)

    def test_json_and_jsonl_metadata_formats(self):
        json_path = self.embedding_dir / "kb_metadata.json"
        json_path.write_text(
            json.dumps({"images": {"11": {"category_counts": {"cat": 1}}}}),
            encoding="utf-8",
        )
        self.assertIn(11, read_metadata(json_path))
        jsonl_path = self.embedding_dir / "metadata.jsonl"
        jsonl_path.write_text(
            '{"image_id":11,"category_counts":{"cat":1}}\n',
            encoding="utf-8",
        )
        self.assertIn(11, read_metadata(jsonl_path))

    def test_official_test_id_json_shapes_and_validation(self):
        path = Path(self.temp.name) / "test_ids_1000.json"
        ids = list(range(1, 1001))
        path.write_text(json.dumps(ids), encoding="utf-8")
        self.assertEqual(load_test_ids(path), ids)
        path.write_text(json.dumps({"test_ids": ids}), encoding="utf-8")
        self.assertEqual(load_test_ids(path), ids)
        path.write_text(json.dumps({"test_ids_1000": ids}), encoding="utf-8")
        self.assertEqual(load_test_ids(path), ids)
        path.write_text(json.dumps({"images": [{"image_id": value} for value in ids]}), encoding="utf-8")
        self.assertEqual(load_test_ids(path), ids)
        path.write_text(json.dumps(ids[:-1]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly 1,000"):
            load_test_ids(path)
        path.write_text(json.dumps(ids[:-1] + [ids[0]]), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_test_ids(path)


if __name__ == "__main__":
    unittest.main()
