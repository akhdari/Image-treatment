"""Torch-free Member 1 tests plus optional frozen SigLIP embedding tests."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from rag_data import Release
from visual_query import VisualQueryBatch, VisualQueryBuilder, precomputed_queries


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
HAS_REAL = (ARTIFACTS / "embeddings" / "siglip-b16" / "kb_img.npy").is_file()


class FakeEncoder:
    def __init__(self) -> None:
        self.sizes = []

    def encode(self, paths, batch):
        out = np.zeros((len(paths), 768), dtype=np.float32)
        for i, path in enumerate(paths):
            with Image.open(path) as image:
                self.sizes.append(image.size)
            out[i, i % 768] = 3.0
            out[i, (i + 1) % 768] = 4.0
        return out


def make_builder():
    builder = VisualQueryBuilder()
    builder.embedder._encoder = FakeEncoder()
    return builder


class QueryConstructionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.paths = []
        for i in range(3):
            path = self.dir / f"img{i}.png"
            Image.new("RGB", (40, 20), color=(i * 40, 10, 10)).save(path)
            self.paths.append(path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_batch_shape_dtype_norm_and_ids(self):
        batch = make_builder().build_query_batch(
            self.paths,
            image_ids=[7, 8, 9],
        )
        self.assertEqual(batch.embeddings.shape, (3, 768))
        self.assertEqual(batch.embeddings.dtype, np.float32)
        np.testing.assert_allclose(
            np.linalg.norm(batch.embeddings, axis=1),
            1.0,
            rtol=1e-6,
        )
        self.assertEqual(batch.query_ids, (7, 8, 9))
        self.assertEqual(len(batch), 3)
        row = batch.row(1)
        self.assertEqual(row.embeddings.shape, (1, 768))
        self.assertEqual(row.query_id, 8)
        self.assertEqual(row.image_path, self.paths[1])

    def test_batch_id_validation(self):
        builder = make_builder()
        with self.assertRaisesRegex(ValueError, "expected 3"):
            builder.build_query_batch(self.paths, image_ids=[1, 2])
        with self.assertRaisesRegex(ValueError, "integers"):
            builder.build_query_batch(self.paths, image_ids=[1, 2, "x"])
        with self.assertRaisesRegex(ValueError, "At least one"):
            builder.encode_images([])

    def test_single_query_keeps_original_path(self):
        query = make_builder().build_query(self.paths[0], image_id=5)
        self.assertEqual(query.image_path, self.paths[0])
        self.assertEqual(query.query_id, 5)
        self.assertEqual(query.embeddings.shape, (1, 768))

    def test_exif_orientation_is_corrected(self):
        rotated = self.dir / "rot.jpg"
        image = Image.new("RGB", (40, 20), color=(200, 50, 50))
        exif = Image.Exif()
        exif[0x0112] = 6
        image.save(rotated, exif=exif)
        builder = make_builder()
        query = builder.build_query(rotated)
        self.assertEqual(builder.embedder._encoder.sizes[-1], (20, 40))
        self.assertEqual(query.image_path, rotated)

    def test_plain_image_is_not_rewritten(self):
        builder = make_builder()
        builder.encode_image(self.paths[0])
        self.assertEqual(builder.embedder._encoder.sizes[-1], (40, 20))

    def test_missing_and_invalid_images_fail_explicitly(self):
        builder = make_builder()
        with self.assertRaises(FileNotFoundError):
            builder.build_query(self.dir / "nope.jpg")
        bad = self.dir / "bad.jpg"
        bad.write_text("not an image")
        with self.assertRaisesRegex(ValueError, "Invalid query image"):
            builder.build_query(bad)


class CaptionRetrievalTests(unittest.TestCase):
    def _release(self, image_ids):
        class FakeRelease:
            def search_texts(self, Q, k=5):
                raise FileNotFoundError("no faiss text index")

            def kb_text_embeddings(self):
                embeddings = np.eye(4, 768, dtype=np.float32)
                return embeddings, np.arange(100, 104), np.asarray(image_ids)

        return FakeRelease()

    def test_numpy_fallback_returns_caption_and_image_ids(self):
        query = np.zeros((1, 768), dtype=np.float32)
        query[0, 2] = 1.0
        batch = VisualQueryBatch(query, query_ids=(999,))
        scores, captions, image_ids = VisualQueryBuilder.retrieve_captions(
            self._release([10, 10, 20, 20]),
            batch,
            top_k=2,
        )
        self.assertEqual(captions[0, 0], 102)
        self.assertEqual(image_ids[0, 0], 20)
        self.assertEqual(scores.shape, (1, 2))

    def test_own_caption_triggers_leakage_guard(self):
        query = np.zeros((1, 768), dtype=np.float32)
        query[0, 2] = 1.0
        batch = VisualQueryBatch(query, query_ids=(20,))
        with self.assertRaises(AssertionError):
            VisualQueryBuilder.retrieve_captions(
                self._release([10, 10, 20, 20]),
                batch,
                top_k=1,
            )


@unittest.skipUnless(HAS_REAL, "frozen SigLIP embeddings not present")
class RealFrozenEmbeddingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release = Release(str(ARTIFACTS), encoder="siglip-b16")
        cls.kb_ids = np.load(
            ARTIFACTS / "embeddings" / "siglip-b16" / "ids_kb.npy"
        )

    def test_validation_queries_are_aligned_and_disjoint_from_kb(self):
        batch = precomputed_queries(self.release, "val")
        self.assertEqual(batch.embeddings.shape, (100, 768))
        self.assertEqual(len(batch.query_ids), 100)
        self.assertFalse(set(batch.query_ids) & set(self.kb_ids.tolist()))

    def test_top10_retrieval_on_real_kb(self):
        batch = precomputed_queries(self.release, "val")
        scores, ids = VisualQueryBuilder.retrieve_batch(
            self.release,
            batch,
            top_k=10,
        )
        self.assertEqual(scores.shape, (100, 10))
        self.assertEqual(ids.shape, (100, 10))
        self.assertTrue(np.all(np.diff(scores, axis=1) <= 1e-6))
        self.assertTrue(set(ids.ravel().tolist()) <= set(self.kb_ids.tolist()))
        self.assertEqual(ids.dtype.kind, "i")

    def test_self_retrieval_guard_fires_for_kb_image(self):
        kb = np.load(
            ARTIFACTS / "embeddings" / "siglip-b16" / "kb_img.npy"
        )
        batch = VisualQueryBatch(
            kb[:1],
            query_ids=(int(self.kb_ids[0]),),
        )
        with self.assertRaises(AssertionError):
            VisualQueryBuilder.retrieve_batch(
                self.release,
                batch,
                top_k=1,
            )

    def test_test_alias_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "test1000"):
            precomputed_queries(self.release, "test")


if __name__ == "__main__":
    unittest.main()
