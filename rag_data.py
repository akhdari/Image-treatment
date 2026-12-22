"""API de lecture de la release figée — c'est ce que les autres groupes importent.

    from rag_data import Release
    R = Release("artifacts")
    Q = R.image_embeddings("test")                    # (100, d) float32 normalisé, lignes alignées sur R.ids("test")
    scores, kb_img_ids = R.search_images(Q, k=5, query_ids=R.ids("test"))   # garde-fou anti-fuite intégré
    caps = R.kb_captions_of(kb_img_ids[0, 0])         # captions (brutes) de l'image retrouvée
    refs = R.eval_refs("test")                        # {image_id: [5 captions]} -> UNIQUEMENT pour l'évaluation

Le retriever n'a accès qu'à la KB : les références val/test sont dans des fichiers séparés.
"""
from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from kb_artifacts import (
    ENCODER_DIMENSIONS,
    find_kb_metadata,
    index_path,
    load_kb_image_embeddings,
    load_kb_image_ids,
    load_kb_text_artifacts,
    read_metadata,
    validate_faiss_index,
    validate_text_caption_records,
)


def _jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


class Release:
    def __init__(self, root="artifacts", encoder=None):
        self.root = Path(root)
        if encoder is None:
            from common import load_config
            encoder = load_config()["primary_encoder"]
        self.encoder = encoder
        self.tables, self.emb, self.idx = self.root / "tables", self.root / "embeddings" / encoder, self.root / "index"
        self._kbc = None; self._meta = None; self._faiss = {}
        self._kb_metadata_ids = set()
        self._dense_retriever = None
        self.splits = {}
        for split in ("kb", "val", "test"):
            if split == "test":
                continue
            split_path = self.root / "splits" / f"{split}.json"
            if split_path.is_file():
                with split_path.open(encoding="utf-8") as stream:
                    self.splits[split] = json.load(stream)["images"]

        for alias, experiment in (
            ("test1000", "test_1000_val2017"),
            ("test1000_official", "test_1000_official"),
        ):
            split_path = (
                self.root.parent
                / "experiments"
                / experiment
                / "splits"
                / "test_1000.json"
            )
            if split_path.is_file():
                with split_path.open(encoding="utf-8") as stream:
                    rows = json.load(stream)["images"]
                self.splits[alias] = rows

    def _test_experiment_root(self, split: str) -> Path:
        experiment = (
            "test_1000_official"
            if split == "test1000_official"
            else "test_1000_val2017"
        )
        return self.root.parent / "experiments" / experiment

    # ---- identifiants & images
    def ids(self, split) -> np.ndarray:
        if split == "test":
            raise ValueError(
                "Unsupported test alias; use 'test1000' or 'test1000_official'."
            )
        if split in ("test1000", "test1000_official"):
            return np.load(
                self._test_experiment_root(split)
                / "embeddings"
                / self.encoder
                / "ids_test_1000.npy"
            )
        return np.load(self.emb / f"ids_{split}.npy")

    def image_path(self, split, image_id) -> Path:
        if split == "test":
            raise ValueError(
                "Unsupported test alias; use 'test1000' or 'test1000_official'."
            )
        if split in ("test1000", "test1000_official"):
            return (
                self._test_experiment_root(split)
                / "images_rgb"
                / "test_1000"
                / f"{int(image_id):012d}.jpg"
            )
        return self.root / "images_rgb" / split / f"{int(image_id):012d}.jpg"

    # ---- embeddings
    def image_embeddings(self, split) -> np.ndarray:
        if split == "test":
            raise ValueError(
                "Unsupported test alias; use 'test1000' or 'test1000_official'."
            )
        if split in ("test1000", "test1000_official"):
            return np.load(
                self._test_experiment_root(split)
                / "embeddings"
                / self.encoder
                / "test_1000_img.npy"
            )
        return np.load(self.emb / f"{split}_img.npy")

    def kb_text_embeddings(self):
        """Embeddings texte (tour texte de l'encodeur) des captions KB + (caption_ids, image_ids)."""
        kb_ids = load_kb_image_ids(self.emb)
        vectors, caption_ids, image_ids = load_kb_text_artifacts(
            self.emb,
            kb_ids,
            dimension=ENCODER_DIMENSIONS[self.encoder],
        )
        validate_text_caption_records(caption_ids, image_ids, self.kb_captions())
        return vectors, caption_ids, image_ids

    def sbert_embeddings(self):
        return np.load(self.root / "embeddings" / "sbert_kb_txt.npy"), np.load(self.root / "embeddings" / "sbert_kb_txt_caption_ids.npy")

    # ---- captions
    def kb_captions(self) -> list[dict]:
        if self._kbc is None:
            captions_path = self.tables / "kb_captions.jsonl"
            if not captions_path.is_file():
                raise FileNotFoundError(
                    "KB captions are required for text retrieval but were not found: "
                    f"{captions_path}"
                )
            self._kbc = _jsonl(captions_path)
            self._by_img = defaultdict(list)
            for c in self._kbc:
                self._by_img[c["image_id"]].append(c)
        return self._kbc

    def kb_captions_of(self, image_id, field="caption_raw") -> list[str]:
        self.kb_captions()
        return [c[field] for c in self._by_img[int(image_id)]]

    def eval_refs(self, split) -> dict[int, list[str]]:
        if split in ("test1000", "test1000_official"):
            out = defaultdict(list)
            path = (
                self._test_experiment_root(split)
                / "tables"
                / "eval_refs_test_1000.jsonl"
            )
            for row in _jsonl(path):
                out[int(row["image_id"])].append(row["caption_raw"])
            return dict(out)
        if split not in ("val", "test"):
            raise ValueError(f"Unsupported evaluation-reference split: {split}")
        out = defaultdict(list)
        for r in _jsonl(self.tables / f"eval_refs_{split}.jsonl"):
            out[r["image_id"]].append(r["caption_raw"])
        return dict(out)

    def metadata(self, split=None) -> dict[int, dict]:
        if split in ("test1000", "test1000_official"):
            return read_metadata(
                self._test_experiment_root(split)
                / "tables"
                / "metadata_test_1000.jsonl"
            )
        if self._meta is None:
            metadata_path = self.tables / "metadata.jsonl"
            if metadata_path.is_file():
                self._meta = read_metadata(metadata_path)
            else:
                metadata_path = find_kb_metadata(
                    self.emb,
                    phase1_root=self.root.parent,
                )
                self._meta = read_metadata(metadata_path)
                self._kb_metadata_ids.update(self._meta)
            try:
                kb_metadata_path = find_kb_metadata(
                    self.emb,
                    phase1_root=self.root.parent,
                )
            except FileNotFoundError:
                pass
            else:
                kb_metadata = read_metadata(kb_metadata_path)
                self._meta.update(kb_metadata)
                self._kb_metadata_ids.update(kb_metadata)
        return {
            key: row
            for key, row in self._meta.items()
            if split is None
            or row.get("split") == split
            or (split == "kb" and key in self._kb_metadata_ids)
        }

    # ---- recherche
    def _index(self, kind):
        import faiss
        if kind not in self._faiss:
            is_text = kind == "txt_flatip"
            artifact_kind = "text" if is_text else (
                "image_hnsw" if kind == "hnsw" else "image"
            )
            path = index_path(
                self.idx,
                self.emb,
                encoder=self.encoder,
                kind=artifact_kind,
            )
            if path is None:
                raise FileNotFoundError(
                    f"Missing {artifact_kind} FAISS index for encoder {self.encoder}"
                )
            if is_text:
                vectors, _, _ = self.kb_text_embeddings()
            else:
                kb_ids = load_kb_image_ids(self.emb)
                vectors = load_kb_image_embeddings(
                    self.emb,
                    kb_ids,
                    dimension=ENCODER_DIMENSIONS[self.encoder],
                )
            self._faiss[kind] = validate_faiss_index(
                path,
                vectors,
                faiss_module=faiss,
            )
        return self._faiss[kind]

    def search_images(self, Q: np.ndarray, k=5, query_ids=None, kind="flatip"):
        """Top-k images de la KB (cosinus). `query_ids` : IDs des images requêtes -> toute collision est refusée."""
        artifact_kind = "image_hnsw" if kind == "hnsw" else "image"
        resolved_index_path = index_path(
            self.idx,
            self.emb,
            encoder=self.encoder,
            kind=artifact_kind,
        )
        if resolved_index_path is None:
            return self.search_images_numpy(Q, k=k, query_ids=query_ids)
        try:
            S, I = self._index(kind).search(np.ascontiguousarray(Q, dtype=np.float32), k)
            kb_ids = load_kb_image_ids(self.emb)
            out = kb_ids[I]
            if query_ids is not None:
                qi = np.asarray(query_ids)[:, None]
                assert not (out == qi).any(), "FUITE : une image requête a été retrouvée elle-même"
            return S, out
        except (FileNotFoundError, ImportError, ModuleNotFoundError):
            return self.search_images_numpy(Q, k=k, query_ids=query_ids)

    def search_images_numpy(self, Q: np.ndarray, k=5, query_ids=None, chunk_size=5000):
        """NumPy exact cosine fallback, using the existing KB embedding/ID artifacts."""
        from dense_retrieval import DenseRetriever

        if self._dense_retriever is None:
            self._dense_retriever = DenseRetriever.from_artifacts(
                self.root,
                encoder=self.encoder,
            )
        try:
            rows = self._dense_retriever.retrieve(
                np.ascontiguousarray(Q, dtype=np.float32),
                top_k=k,
                query_ids=query_ids,
                chunk_size=chunk_size,
                missing_file_policy="ignore",
            )
        except ValueError as exc:
            if "Leakage guard" in str(exc):
                raise AssertionError("FUITE : une image requête a été retrouvée elle-même") from exc
            raise
        S = np.asarray([[result.score for result in row] for row in rows], dtype=np.float32)
        I = np.asarray([[result.image_id for result in row] for row in rows], dtype=np.int64)
        return S, I

    def search_texts(self, Q: np.ndarray, k=5):
        """Image->texte : Q = embeddings image (même espace que la tour texte, CLIP/SigLIP). Renvoie (scores, caption_ids, image_ids)."""
        T, cids, iids = self.kb_text_embeddings()
        S, I = self._index("txt_flatip").search(np.ascontiguousarray(Q, dtype=np.float32), k)
        return S, cids[I], iids[I]

    def verify(self):
        """Compare les SHA-256 des fichiers à artifacts/manifest.json (garantit que tous les groupes ont la même release)."""
        from common import sha256_file
        man = json.load(open(self.root / "manifest.json")); bad = []
        for rel, info in man["files"].items():
            f = self.root / rel
            if not f.exists() or sha256_file(f) != info["sha256"]:
                bad.append(rel)
        return bad
