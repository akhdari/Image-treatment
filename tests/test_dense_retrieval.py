import tempfile
import unittest
import warnings
import json
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from dense_retrieval import (
    DenseRetriever,
    SigLIPQueryEmbedder,
    VisualQuery,
    cosine_top_k,
    normalize_embeddings,
    validate_embeddings,
)
from rag_data import Release
from scripts.build_test_1000_embeddings import encode_images
from visual_query import VisualQueryBuilder


class DenseRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.database = np.asarray(
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
            dtype=np.float32,
        )
        self.ids = np.asarray([101, 202, 303], dtype=np.int64)
        self.retriever = DenseRetriever(
            self.database,
            self.ids,
            dimension=2,
        )

    def test_normalization_and_dimension_validation(self):
        normalized = normalize_embeddings(np.asarray([[3.0, 4.0]], dtype=np.float32))
        np.testing.assert_allclose(normalized, [[0.6, 0.8]], rtol=1e-6)
        np.testing.assert_allclose(
            np.linalg.norm(normalized, axis=1),
            [1.0],
            rtol=1e-6,
        )
        with self.assertRaisesRegex(ValueError, "zero-length"):
            normalize_embeddings(np.asarray([[0.0, 0.0]], dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            validate_embeddings(
                np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
                expected_dimension=2,
            )
        with self.assertRaisesRegex(ValueError, "NaN|finite"):
            normalize_embeddings(np.asarray([[np.nan, 1.0]], dtype=np.float32))

    def test_cosine_ranking_and_top_k(self):
        scores, offsets = cosine_top_k(
            np.asarray([[1.0, 0.1]], dtype=np.float32),
            self.database,
            top_k=2,
        )
        self.assertEqual(offsets.tolist(), [[0, 1]])
        self.assertGreater(scores[0, 0], scores[0, 1])

    def test_top_k_errors(self):
        with self.assertRaisesRegex(ValueError, "database size"):
            cosine_top_k(np.asarray([[1.0, 0.0]], dtype=np.float32), self.database, top_k=4)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            cosine_top_k(np.asarray([[1.0, 0.0]], dtype=np.float32), self.database, top_k=0)
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            cosine_top_k(
                np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32),
                self.database,
                top_k=1,
            )

    def test_structured_results_and_ties(self):
        database = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        retriever = DenseRetriever(database, np.asarray([10, 20]), dimension=2)
        results = retriever.retrieve(
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            top_k=2,
            missing_file_policy="ignore",
        )
        self.assertEqual([row.image_id for row in results[0]], [10, 20])
        np.testing.assert_allclose(
            [row.score for row in results[0]],
            [1.0, 1.0],
            rtol=1e-6,
        )

    def test_mapped_paths_and_missing_query_errors(self):
        retriever = DenseRetriever(
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            np.asarray([10]),
            dimension=2,
            image_paths=[Path("images") / "query.jpg"],
        )
        results = retriever.retrieve(
            np.asarray([[1.0, 0.0]], dtype=np.float32),
            top_k=1,
            missing_file_policy="ignore",
        )
        self.assertEqual(results[0][0].image_path, Path("images") / "query.jpg")

        embedder = SigLIPQueryEmbedder()
        with self.assertRaisesRegex(FileNotFoundError, "Query image not found"):
            embedder.encode_path("does-not-exist.jpg")

    def test_phase1_encoder_rgb_preprocessing_and_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "grayscale.png"
            Image.new("L", (16, 12), color=128).save(image_path)
            received_modes = []

            class FakeModel:
                config = object()

                def to(self, device):
                    if device not in ("cpu", "cuda"):
                        raise AssertionError(f"Unexpected device: {device}")
                    return self

                def eval(self):
                    return self

                def get_image_features(self, *, pixel_values):
                    row = torch.tensor([[3.0, 4.0] + [0.0] * 766])
                    return row.repeat(pixel_values.shape[0], 1)

            class FakeProcessor:
                def __call__(self, *, images, return_tensors):
                    if return_tensors != "pt":
                        raise AssertionError(f"Unexpected tensor format: {return_tensors}")
                    received_modes.extend(image.mode for image in images)
                    return {"pixel_values": torch.zeros((len(images), 3, 224, 224))}

            with mock.patch(
                "scripts.build_test_1000_embeddings.AutoModel.from_pretrained",
                return_value=FakeModel(),
            ) as load_model, mock.patch(
                "scripts.build_test_1000_embeddings.AutoProcessor.from_pretrained",
                return_value=FakeProcessor(),
            ) as load_processor:
                vectors = encode_images(
                    "siglip",
                    "google/siglip-base-patch16-224",
                    [image_path],
                    batch=1,
                    local_files_only=True,
                )

            self.assertEqual(received_modes, ["RGB"])
            load_model.assert_called_once_with(
                "google/siglip-base-patch16-224",
                local_files_only=True,
            )
            load_processor.assert_called_once_with(
                "google/siglip-base-patch16-224",
                local_files_only=True,
            )
            self.assertEqual(vectors.shape, (1, 768))
            self.assertEqual(vectors.dtype, np.float32)
            np.testing.assert_allclose(vectors[0, :2], [0.6, 0.8], rtol=1e-6)
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0], rtol=1e-6)

    def test_query_construction_and_release_integration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            query_path = root / "query.png"
            Image.new("RGB", (16, 16), color=(20, 40, 60)).save(query_path)

            embedding_dir = root / "embeddings" / "siglip-b16"
            embedding_dir.mkdir(parents=True)
            database = np.zeros((2, 768), dtype=np.float32)
            database[0, 0] = 1.0
            database[1, 1] = 1.0
            np.save(embedding_dir / "kb_img.npy", database)
            np.save(embedding_dir / "ids_kb.npy", np.asarray([10, 20], dtype=np.int64))

            class FakeImageEncoder:
                def __init__(self):
                    self.calls = 0

                def encode(self, paths, batch):
                    if batch < 1:
                        raise AssertionError("Expected a positive batch size")
                    self.calls += 1
                    vectors = np.zeros((len(paths), 768), dtype=np.float32)
                    vectors[:, :2] = [3.0, 4.0]
                    return vectors

            fake_encoder = FakeImageEncoder()
            with mock.patch(
                "scripts.build_test_1000_embeddings.HFImageEncoder",
                return_value=fake_encoder,
            ) as load_encoder:
                embedder = SigLIPQueryEmbedder()
                query = embedder.build_query(query_path, query_id=999)
                embedder.build_query(query_path)
                load_encoder.assert_called_once()
            self.assertEqual(fake_encoder.calls, 2)

            self.assertEqual(query.image_path, query_path)
            self.assertEqual(query.query_id, 999)
            self.assertEqual(query.embeddings.shape, (1, 768))
            self.assertEqual(query.embeddings.dtype, np.float32)
            np.testing.assert_allclose(
                np.linalg.norm(query.embeddings, axis=1),
                [1.0],
                rtol=1e-6,
            )

            release = Release(str(root), encoder="siglip-b16")
            scores, image_ids = embedder.search_release(
                release,
                query,
                top_k=1,
            )
            self.assertEqual(image_ids.tolist(), [[20]])
            self.assertEqual(scores.shape, (1, 1))
            invalid_query_embeddings = np.zeros((2, 768), dtype=np.float32)
            invalid_query_embeddings[:, 0] = 1.0
            with self.assertRaisesRegex(ValueError, "exactly one"):
                embedder.search_release(
                    release,
                    VisualQuery(invalid_query_embeddings, query_path),
                    top_k=1,
                )

    def test_member1_visual_query_builder_smoke_interface(self):
        with tempfile.TemporaryDirectory() as directory:
            query_path = Path(directory) / "query.png"
            Image.new("RGB", (16, 16), color=(30, 60, 90)).save(query_path)

            class FakeSigLIPEmbedder:
                def encode_path(self, path):
                    return np.asarray([0.6, 0.8] + [0.0] * 766, dtype=np.float32)

                def build_query(self, path, *, query_id=None):
                    vector = np.asarray(
                        [[0.6, 0.8] + [0.0] * 766],
                        dtype=np.float32,
                    )
                    return VisualQuery(
                        embeddings=vector,
                        image_path=Path(path),
                        query_id=query_id,
                    )

                def search_release(self, retriever, query, *, top_k=5):
                    return retriever.search_images(
                        query.embeddings,
                        k=top_k,
                        query_ids=[query.query_id] if query.query_id is not None else None,
                    )

            class FakeRetriever:
                def search_images(self, Q, k=5, query_ids=None, kind="flatip"):
                    self.received = Q
                    self.k = k
                    self.query_ids = query_ids
                    return np.asarray([[1.0]], dtype=np.float32), np.asarray([[10]], dtype=np.int64)

            builder = VisualQueryBuilder()
            builder.embedder = FakeSigLIPEmbedder()
            retriever = FakeRetriever()

            embedding = builder.encode_image(query_path)
            query = builder.build_query(query_path, image_id=101)
            scores, ids = builder.retrieve(
                retriever,
                query_path,
                top_k=3,
                image_id=101,
            )

            self.assertEqual(embedding.shape, (768,))
            np.testing.assert_allclose(np.linalg.norm(embedding), 1.0, rtol=1e-6)
            self.assertEqual(query.query_id, 101)
            self.assertEqual(query.embeddings.shape, (1, 768))
            self.assertEqual(retriever.k, 3)
            self.assertEqual(retriever.query_ids, [101])
            np.testing.assert_array_equal(ids, [[10]])
            np.testing.assert_array_equal(scores, [[1.0]])

    def test_invalid_image_and_encoder_loading_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invalid_path = root / "not-an-image.jpg"
            invalid_path.write_text("not an image", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid query image"):
                SigLIPQueryEmbedder().encode_path(invalid_path)

            image_path = root / "valid.png"
            Image.new("RGB", (8, 8), color=(10, 20, 30)).save(image_path)
            with mock.patch(
                "scripts.build_test_1000_embeddings.HFImageEncoder",
                side_effect=OSError("model files unavailable"),
            ):
                with self.assertRaisesRegex(RuntimeError, "cached"):
                    SigLIPQueryEmbedder().encode_path(image_path)

    def test_id_alignment_duplicate_empty_and_mapped_paths(self):
        with self.assertRaisesRegex(ValueError, "alignment mismatch"):
            DenseRetriever(
                np.asarray([[1.0, 0.0]], dtype=np.float32),
                np.asarray([1, 2]),
                dimension=2,
            )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            DenseRetriever(
                np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                np.asarray([1, 1]),
                dimension=2,
            )
        with self.assertRaisesRegex(ValueError, "empty"):
            DenseRetriever(np.empty((0, 2)), np.empty((0,), dtype=np.int64), dimension=2)

    def test_self_retrieval_guard_and_missing_result_file(self):
        with self.assertRaisesRegex(ValueError, "Leakage guard"):
            self.retriever.retrieve(
                np.asarray([[1.0, 0.0]], dtype=np.float32),
                top_k=1,
                query_ids=[101],
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            results = self.retriever.retrieve(
                np.asarray([[1.0, 0.0]], dtype=np.float32),
                top_k=1,
                missing_file_policy="warn",
            )
        self.assertEqual(results[0][0].image_id, 101)
        with self.assertRaisesRegex(FileNotFoundError, "Retrieved image file"):
            self.retriever.retrieve(
                np.asarray([[1.0, 0.0]], dtype=np.float32),
                top_k=1,
                missing_file_policy="raise",
            )

    def test_missing_artifacts_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "embedding artifact"):
                DenseRetriever.from_artifacts(directory)

    def test_artifact_loading_validates_ids_and_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            embedding_dir = root / "embeddings" / "siglip-b16"
            embedding_dir.mkdir(parents=True)
            kb_vectors = np.zeros((2, 768), dtype=np.float32)
            kb_vectors[0, 0] = 3.0
            kb_vectors[0, 1] = 4.0
            kb_vectors[1, 1] = 2.0
            np.save(embedding_dir / "kb_img.npy", kb_vectors)
            np.save(embedding_dir / "ids_kb.npy", np.asarray([10, 20], dtype=np.int64))

            retriever = DenseRetriever.from_artifacts(root)
            np.testing.assert_allclose(
                np.linalg.norm(retriever.database_embeddings, axis=1),
                [1.0, 1.0],
                rtol=1e-6,
            )
            query = np.zeros((1, 768), dtype=np.float32)
            query[0, 0] = 1.0
            results = retriever.retrieve(query, top_k=1, missing_file_policy="ignore")
            self.assertEqual(results[0][0].image_id, 10)

    def test_artifact_loading_accepts_official_kb_id_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            embedding_dir = root / "embeddings" / "siglip-b16"
            embedding_dir.mkdir(parents=True)
            vectors = np.zeros((2, 768), dtype=np.float32)
            vectors[0, 0] = 1.0
            vectors[1, 1] = 1.0
            np.save(embedding_dir / "kb_img.npy", vectors)
            np.save(embedding_dir / "kb_img_ids.npy", np.asarray([10, 20]))

            retriever = DenseRetriever.from_artifacts(root)
            self.assertEqual(retriever.image_ids.tolist(), [10, 20])

    def test_release_loads_official_text_mappings_without_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            embedding_dir = root / "embeddings" / "siglip-b16"
            embedding_dir.mkdir(parents=True)
            tables = root / "tables"
            tables.mkdir()
            np.save(embedding_dir / "kb_img_ids.npy", np.asarray([10, 20]))
            np.save(embedding_dir / "kb_txt.npy", np.eye(2, 768, dtype=np.float32))
            np.save(embedding_dir / "kb_txt_caption_ids.npy", np.asarray([101, 102]))
            np.save(embedding_dir / "kb_txt_image_ids.npy", np.asarray([10, 20]))
            (tables / "kb_captions.jsonl").write_text(
                '{"caption_id":101,"image_id":10,"caption_raw":"one"}\n'
                '{"caption_id":102,"image_id":20,"caption_raw":"two"}\n',
                encoding="utf-8",
            )

            release = Release(str(root), encoder="siglip-b16")
            _, caption_ids, image_ids = release.kb_text_embeddings()
            self.assertEqual(caption_ids.tolist(), [101, 102])
            self.assertEqual(image_ids.tolist(), [10, 20])

            (tables / "kb_captions.jsonl").write_text(
                '{"caption_id":101,"image_id":20,"caption_raw":"one"}\n'
                '{"caption_id":102,"image_id":10,"caption_raw":"two"}\n',
                encoding="utf-8",
            )
            release._kbc = None
            with self.assertRaisesRegex(ValueError, "disagree"):
                release.kb_text_embeddings()

    def test_release_reads_official_test_experiment_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "artifacts"
            experiment = root / "experiments" / "test_1000_official"
            split_dir = experiment / "splits"
            embedding_dir = experiment / "embeddings" / "siglip-b16"
            tables = experiment / "tables"
            for path in (split_dir, embedding_dir, tables):
                path.mkdir(parents=True)
            rows = [{"image_id": 123}, {"image_id": 456}]
            (split_dir / "test_1000.json").write_text(
                json.dumps({"images": rows}),
                encoding="utf-8",
            )
            np.save(embedding_dir / "ids_test_1000.npy", [123, 456])
            np.save(embedding_dir / "test_1000_img.npy", np.eye(2, 768, dtype=np.float32))
            (tables / "eval_refs_test_1000.jsonl").write_text(
                '{"image_id":123,"caption_raw":"a"}\n'
                '{"image_id":456,"caption_raw":"b"}\n',
                encoding="utf-8",
            )
            (tables / "metadata_test_1000.jsonl").write_text(
                '{"image_id":123,"category_counts":{"cat":1}}\n'
                '{"image_id":456,"category_counts":{"dog":1}}\n',
                encoding="utf-8",
            )

            release = Release(str(artifacts), encoder="siglip-b16")
            self.assertEqual(release.ids("test1000_official").tolist(), [123, 456])
            self.assertEqual(
                release.eval_refs("test1000_official"),
                {123: ["a"], 456: ["b"]},
            )
            self.assertEqual(set(release.metadata("test1000_official")), {123, 456})

    def test_release_does_not_support_unsupported_test_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            splits_dir = root / "splits"
            splits_dir.mkdir()
            (splits_dir / "kb.json").write_text(
                json.dumps({"images": []}),
                encoding="utf-8",
            )
            (splits_dir / "val.json").write_text(
                json.dumps({"images": []}),
                encoding="utf-8",
            )
            (splits_dir / "test.json").write_text(
                json.dumps({"images": [{"image_id": 999}]}),
                encoding="utf-8",
            )

            release = Release(str(root), encoder="siglip-b16")
            self.assertNotIn("test", release.splits)
            with self.assertRaisesRegex(ValueError, "Unsupported test alias"):
                release.ids("test")
            with self.assertRaisesRegex(ValueError, "Unsupported test alias"):
                release.image_embeddings("test")

    def test_release_numpy_fallback_preserves_api_and_leakage_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            embedding_dir = root / "embeddings" / "siglip-b16"
            embedding_dir.mkdir(parents=True)
            splits_dir = root / "splits"
            splits_dir.mkdir()
            vectors = np.zeros((2, 768), dtype=np.float32)
            vectors[0, 0] = 1.0
            vectors[1, 1] = 1.0
            np.save(embedding_dir / "kb_img.npy", vectors)
            np.save(embedding_dir / "ids_kb.npy", np.asarray([10, 20], dtype=np.int64))
            for split in ("kb", "val", "test"):
                (splits_dir / f"{split}.json").write_text(
                    json.dumps({"images": []}),
                    encoding="utf-8",
                )

            release = Release(str(root), encoder="siglip-b16")
            query = np.zeros((1, 768), dtype=np.float32)
            query[0, 0] = 1.0
            scores, ids = release.search_images(query, k=1)
            self.assertEqual(scores.shape, (1, 1))
            self.assertEqual(ids.tolist(), [[10]])

            with self.assertRaisesRegex(AssertionError, "FUITE"):
                release.search_images(query, k=1, query_ids=[10])

            self.assertIsNotNone(release._dense_retriever)


if __name__ == "__main__":
    unittest.main(verbosity=2)
