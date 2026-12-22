"""NumPy-based dense visual retrieval for the frozen G1 release.

This module intentionally has no FAISS or vector-database dependency. It reuses
the SigLIP model and preprocessing convention established in Phase 1.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np
from PIL import Image

from kb_artifacts import ENCODER_DIMENSIONS, load_kb_image_ids


PRIMARY_ENCODER = "siglip-b16"
SIGLIP_MODEL = "google/siglip-base-patch16-224"
SIGLIP_DIMENSION = 768


@dataclass(frozen=True)
class RetrievalResult:
    """One ranked result for a visual query."""

    image_id: int
    image_path: Path
    score: float


@dataclass(frozen=True)
class VisualQuery:
    """Single-image query in the matrix format accepted by Release.search_images."""

    embeddings: np.ndarray
    image_path: Path
    query_id: int | None = None


class ReleaseImageSearch(Protocol):
    """The existing image-search surface exposed by rag_data.Release."""

    def search_images(
        self,
        Q: np.ndarray,
        k: int = 5,
        query_ids: Sequence[int] | None = None,
        kind: str = "flatip",
    ) -> tuple[np.ndarray, np.ndarray]: ...


class ImageFeatureEncoder(Protocol):
    """Loaded encoder contract shared with the Phase 1 embedding script."""

    def encode(self, paths: Sequence[str | Path], batch: int) -> np.ndarray: ...


def normalize_embeddings(values: np.ndarray, *, name: str = "embeddings") -> np.ndarray:
    """Validate and L2-normalize a rank-2 float32 embedding matrix."""
    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a rank-2 array, got shape {array.shape}")
    if array.shape[0] == 0:
        raise ValueError(f"{name} is empty")
    if array.shape[1] == 0:
        raise ValueError(f"{name} has zero-dimensional vectors")
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must contain numeric values")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    array = array.astype(np.float32, copy=False)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if np.any(norms <= np.finfo(np.float32).eps):
        raise ValueError(f"{name} contains zero-length vectors")
    return np.ascontiguousarray(array / norms, dtype=np.float32)


def validate_embeddings(
    values: np.ndarray,
    *,
    expected_dimension: int | None = None,
    name: str = "embeddings",
) -> np.ndarray:
    """Validate finite rank-2 embeddings and normalize a copy."""
    normalized = normalize_embeddings(values, name=name)
    if expected_dimension is not None and normalized.shape[1] != expected_dimension:
        raise ValueError(
            f"{name} dimension mismatch: expected {expected_dimension}, "
            f"got {normalized.shape[1]}"
        )
    return normalized


def cosine_top_k(
    query_embeddings: np.ndarray,
    database_embeddings: np.ndarray,
    top_k: int,
    *,
    chunk_size: int = 5000,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact cosine top-K scores and database offsets.

    Results use descending score and ascending database offset for stable ties.
    """
    queries = validate_embeddings(query_embeddings, name="query embeddings")
    database = validate_embeddings(database_embeddings, name="database embeddings")
    if queries.shape[1] != database.shape[1]:
        raise ValueError(
            f"Embedding dimensions differ: query={queries.shape[1]}, "
            f"database={database.shape[1]}"
        )
    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise ValueError("top_k must be an integer")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if top_k > len(database):
        raise ValueError(f"top_k cannot exceed database size ({len(database)})")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    best_scores = np.empty((len(queries), 0), dtype=np.float32)
    best_offsets = np.empty((len(queries), 0), dtype=np.int64)
    for start in range(0, len(database), chunk_size):
        stop = min(start + chunk_size, len(database))
        chunk_scores = queries @ database[start:stop].T
        chunk_offsets = np.broadcast_to(
            np.arange(start, stop, dtype=np.int64),
            (len(queries), stop - start),
        )
        candidate_scores = np.concatenate((best_scores, chunk_scores), axis=1)
        candidate_offsets = np.concatenate((best_offsets, chunk_offsets), axis=1)
        order = np.lexsort((candidate_offsets, -candidate_scores), axis=1)[:, :top_k]
        best_scores = np.take_along_axis(candidate_scores, order, axis=1)
        best_offsets = np.take_along_axis(candidate_offsets, order, axis=1)
    return best_scores, best_offsets


class SigLIPQueryEmbedder:
    """Produce 768-dimensional normalized SigLIP embeddings for image queries."""

    def __init__(
        self,
        *,
        model_name: str = SIGLIP_MODEL,
        dimension: int = SIGLIP_DIMENSION,
        batch_size: int = 64,
        local_files_only: bool = True,
    ) -> None:
        self.model_name = model_name
        self.dimension = dimension
        self.batch_size = batch_size
        self.local_files_only = local_files_only
        self._encoder: ImageFeatureEncoder | None = None

    def _get_encoder(self) -> ImageFeatureEncoder:
        if self._encoder is None:
            try:
                from scripts.build_test_1000_embeddings import HFImageEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "SigLIP query embedding dependencies are unavailable; "
                    "install the Phase 1 requirements"
                ) from exc

            try:
                self._encoder = HFImageEncoder(
                    "siglip",
                    self.model_name,
                    local_files_only=self.local_files_only,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                cache_hint = (
                    " Ensure the model is already cached or explicitly set "
                    "local_files_only=False to allow downloading it."
                    if self.local_files_only
                    else ""
                )
                raise RuntimeError(
                    f"Could not load SigLIP model '{self.model_name}'.{cache_hint}"
                ) from exc
        return self._encoder

    def encode_paths(self, paths: Sequence[str | Path]) -> np.ndarray:
        if not paths:
            raise ValueError("At least one query image path is required")

        resolved: list[Path] = []
        for value in paths:
            path = Path(value)
            if not path.is_file():
                raise FileNotFoundError(f"Query image not found: {path}")
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, ValueError, SyntaxError) as exc:
                raise ValueError(f"Invalid query image: {path}") from exc
            resolved.append(path)

        vectors = self._get_encoder().encode(resolved, self.batch_size)
        return validate_embeddings(
            vectors,
            expected_dimension=self.dimension,
            name="SigLIP query embeddings",
        )

    def encode_path(self, path: str | Path) -> np.ndarray:
        return self.encode_paths([path])[0]

    def build_query(
        self,
        path: str | Path,
        *,
        query_id: int | None = None,
    ) -> VisualQuery:
        """Build a one-row query matrix ready for Release.search_images."""
        if query_id is not None:
            if isinstance(query_id, bool) or not isinstance(query_id, (int, np.integer)):
                raise ValueError("query_id must be an integer or None")
            query_id = int(query_id)
        vector = self.encode_path(path)
        return VisualQuery(
            embeddings=np.ascontiguousarray(vector.reshape(1, -1), dtype=np.float32),
            image_path=Path(path),
            query_id=query_id,
        )

    def search_release(
        self,
        release: ReleaseImageSearch,
        query: VisualQuery,
        *,
        top_k: int = 5,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run this query through the backward-compatible Release search API."""
        embeddings = validate_embeddings(
            query.embeddings,
            expected_dimension=self.dimension,
            name="query embeddings",
        )
        if embeddings.shape[0] != 1:
            raise ValueError("VisualQuery must contain exactly one image embedding")
        if query.query_id is not None and (
            isinstance(query.query_id, bool)
            or not isinstance(query.query_id, (int, np.integer))
        ):
            raise ValueError("query_id must be an integer or None")
        query_ids = [query.query_id] if query.query_id is not None else None
        return release.search_images(embeddings, k=top_k, query_ids=query_ids)


class DenseRetriever:
    """Release-independent NumPy retriever for the 10,000-image knowledge base."""

    def __init__(
        self,
        database_embeddings: np.ndarray,
        image_ids: np.ndarray,
        *,
        dimension: int = SIGLIP_DIMENSION,
        image_root: str | Path | None = None,
        image_paths: Sequence[str | Path] | None = None,
    ) -> None:
        if image_ids.ndim != 1:
            raise ValueError(f"image_ids must be rank-1, got shape {image_ids.shape}")
        if len(image_ids) != len(database_embeddings):
            raise ValueError(
                "Image ID alignment mismatch: "
                f"{len(image_ids)} IDs for {len(database_embeddings)} embeddings"
            )
        if len(image_ids) == 0:
            raise ValueError("Knowledge-base embeddings and image IDs are empty")

        unique_ids = np.unique(image_ids)
        if len(unique_ids) != len(image_ids):
            raise ValueError("image_ids contains duplicate image IDs")

        self.image_ids = np.asarray(image_ids, dtype=np.int64)
        self.database_embeddings = validate_embeddings(
            database_embeddings,
            expected_dimension=dimension,
            name="Knowledge-base embeddings",
        )
        self.dimension = dimension
        self.image_root = Path(image_root) if image_root is not None else None
        self.image_paths = (
            [Path(path) for path in image_paths]
            if image_paths is not None
            else None
        )
        if self.image_paths is not None and len(self.image_paths) != len(self.image_ids):
            raise ValueError("image_paths and image_ids have different lengths")

    @classmethod
    def from_artifacts(
        cls,
        release_root: str | Path,
        *,
        encoder: str = PRIMARY_ENCODER,
    ) -> "DenseRetriever":
        root = Path(release_root)
        embedding_dir = root / "embeddings" / encoder
        embeddings_path = embedding_dir / "kb_img.npy"
        if encoder not in ENCODER_DIMENSIONS:
            raise ValueError(
                f"Unsupported encoder '{encoder}'; expected one of "
                f"{sorted(ENCODER_DIMENSIONS)}"
            )

        if not embeddings_path.is_file():
            raise FileNotFoundError(
                f"Missing Phase 1 knowledge-base embedding artifact: {embeddings_path}"
            )
        ids = load_kb_image_ids(embedding_dir)

        return cls(
            np.load(embeddings_path),
            ids,
            dimension=ENCODER_DIMENSIONS[encoder],
            image_root=root / "images_rgb" / "kb",
        )

    def image_path(self, image_id: int) -> Path:
        if self.image_paths is not None:
            return self.image_paths[int(np.where(self.image_ids == int(image_id))[0][0])]
        if self.image_root is None:
            return Path(f"{int(image_id):012d}.jpg")
        return self.image_root / f"{int(image_id):012d}.jpg"

    def retrieve(
        self,
        query_embeddings: np.ndarray,
        top_k: int = 5,
        *,
        query_ids: Iterable[int] | None = None,
        chunk_size: int = 5000,
        missing_file_policy: str = "warn",
    ) -> list[list[RetrievalResult]]:
        queries = validate_embeddings(
            query_embeddings,
            expected_dimension=self.dimension,
            name="query embeddings",
        )
        scores, offsets = cosine_top_k(
            queries,
            self.database_embeddings,
            top_k,
            chunk_size=chunk_size,
        )

        query_ids_array = None
        if query_ids is not None:
            query_ids_array = np.asarray(list(query_ids), dtype=np.int64)
            if query_ids_array.ndim != 1 or len(query_ids_array) != len(queries):
                raise ValueError("query_ids must contain exactly one ID per query")

        output: list[list[RetrievalResult]] = []
        for row_index, (row_scores, row_offsets) in enumerate(zip(scores, offsets)):
            row_results: list[RetrievalResult] = []
            for score, offset in zip(row_scores, row_offsets):
                image_id = int(self.image_ids[int(offset)])
                if (
                    query_ids_array is not None
                    and image_id == int(query_ids_array[row_index])
                ):
                    raise ValueError(
                        f"Leakage guard: query image {image_id} was retrieved as its own result"
                    )
                path = self.image_path(image_id)
                if missing_file_policy not in ("ignore", "warn", "raise"):
                    raise ValueError("missing_file_policy must be ignore, warn, or raise")
                if not path.is_file():
                    message = f"Retrieved image file not found: {path}"
                    if missing_file_policy == "raise":
                        raise FileNotFoundError(message)
                    if missing_file_policy == "warn":
                        import warnings
                        warnings.warn(message, RuntimeWarning)
                row_results.append(
                    RetrievalResult(
                        image_id=image_id,
                        image_path=path,
                        score=float(score),
                    )
                )
            output.append(row_results)
        return output
