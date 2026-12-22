"""Member 1: SigLIP visual analysis and retrieval-query construction."""
from __future__ import annotations

import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from PIL import Image, ImageOps

from dense_retrieval import (
    SIGLIP_DIMENSION,
    SIGLIP_MODEL,
    SigLIPQueryEmbedder,
    VisualQuery,
    cosine_top_k,
)


class ImageRetriever(Protocol):
    """Minimal retrieval interface consumed by visual query construction."""

    def search_images(
        self,
        Q: np.ndarray,
        k: int = 5,
        query_ids: Sequence[int] | None = None,
        kind: str = "flatip",
    ) -> tuple[np.ndarray, np.ndarray]: ...


@dataclass(frozen=True)
class VisualQueryBatch:
    """A fixed matrix of N unit-normalized SigLIP query embeddings."""

    embeddings: np.ndarray
    query_ids: tuple[int, ...] | None = None
    image_paths: tuple[Path, ...] | None = None

    def __post_init__(self) -> None:
        embeddings = np.asarray(self.embeddings)
        if embeddings.ndim != 2:
            raise ValueError(
                f"embeddings must be rank-2, got shape {embeddings.shape}"
            )
        if embeddings.shape[0] == 0:
            raise ValueError("embeddings is empty")
        if embeddings.shape[1] != SIGLIP_DIMENSION:
            raise ValueError(
                f"embeddings dimension mismatch: expected {SIGLIP_DIMENSION}, "
                f"got {embeddings.shape[1]}"
            )
        if not np.issubdtype(embeddings.dtype, np.number):
            raise ValueError("embeddings must contain numeric values")
        if not np.isfinite(embeddings).all():
            raise ValueError("embeddings contains non-finite values")

        embeddings = embeddings.astype(np.float32, copy=False)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        if np.any(norms <= np.finfo(np.float32).eps):
            raise ValueError("embeddings contains zero-length vectors")
        embeddings = np.ascontiguousarray(
            embeddings / norms,
            dtype=np.float32,
        )
        object.__setattr__(self, "embeddings", embeddings)

        if self.query_ids is not None:
            if len(self.query_ids) != embeddings.shape[0]:
                raise ValueError(
                    f"query_ids count mismatch: expected {embeddings.shape[0]}, "
                    f"got {len(self.query_ids)}"
                )
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                for value in self.query_ids
            ):
                raise ValueError("query_ids must contain only integers")
            object.__setattr__(
                self,
                "query_ids",
                tuple(int(value) for value in self.query_ids),
            )

        if self.image_paths is not None:
            if len(self.image_paths) != embeddings.shape[0]:
                raise ValueError(
                    f"image_paths count mismatch: expected {embeddings.shape[0]}, "
                    f"got {len(self.image_paths)}"
                )
            object.__setattr__(
                self,
                "image_paths",
                tuple(Path(value) for value in self.image_paths),
            )

    def __len__(self) -> int:
        return len(self.embeddings)

    def row(self, i: int) -> VisualQuery:
        if isinstance(i, bool) or not isinstance(i, (int, np.integer)):
            raise ValueError("row index must be an integer")
        i = int(i)
        if i < 0 or i >= len(self):
            raise IndexError("visual query row index out of range")
        query_id = None if self.query_ids is None else self.query_ids[i]
        image_path = Path("") if self.image_paths is None else self.image_paths[i]
        return VisualQuery(
            embeddings=np.ascontiguousarray(
                self.embeddings[i : i + 1].copy(),
                dtype=np.float32,
            ),
            image_path=image_path,
            query_id=query_id,
        )


class VisualQueryBuilder:
    """Build normalized SigLIP queries from input image files."""

    def __init__(
        self,
        *,
        model_name: str = SIGLIP_MODEL,
        dimension: int = SIGLIP_DIMENSION,
        batch_size: int = 64,
        local_files_only: bool = True,
    ) -> None:
        self.embedder = SigLIPQueryEmbedder(
            model_name=model_name,
            dimension=dimension,
            batch_size=batch_size,
            local_files_only=local_files_only,
        )

    def encode_image(self, image_path: str | Path) -> np.ndarray:
        """Return one normalized 768-dimensional embedding."""
        return self.encode_images([image_path])[0]

    def encode_images(self, paths: Sequence[str | Path]) -> np.ndarray:
        """Encode a non-empty batch of external images with SigLIP."""
        resolved = [Path(path) for path in paths]
        if not resolved:
            raise ValueError("At least one image path is required")

        with tempfile.TemporaryDirectory(prefix="member1_visual_query_") as temp_dir:
            temp_root = Path(temp_dir)
            encoder_paths: list[Path] = []

            for index, path in enumerate(resolved):
                if not path.is_file():
                    raise FileNotFoundError(f"Query image not found: {path}")
                try:
                    with Image.open(path) as image:
                        image.verify()
                except (OSError, ValueError, SyntaxError) as exc:
                    raise ValueError(f"Invalid query image: {path}") from exc

                try:
                    with Image.open(path) as image:
                        orientation = int(image.getexif().get(0x0112, 1))
                        if orientation == 1:
                            encoder_paths.append(path)
                            continue
                        oriented = ImageOps.exif_transpose(image).convert("RGB")
                        temp_path = temp_root / f"oriented_{index}.jpg"
                        oriented.save(
                            temp_path,
                            format="JPEG",
                            quality=95,
                            subsampling=0,
                        )
                        encoder_paths.append(temp_path)
                except (OSError, ValueError, SyntaxError) as exc:
                    raise ValueError(f"Invalid query image: {path}") from exc

            if hasattr(self.embedder, "encode_paths"):
                vectors = self.embedder.encode_paths(encoder_paths)
            else:
                vectors = np.ascontiguousarray(
                    np.vstack(
                        [
                            np.asarray(
                                self.embedder.encode_path(path),
                                dtype=np.float32,
                            )
                            for path in encoder_paths
                        ]
                    ),
                    dtype=np.float32,
                )

        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(resolved), SIGLIP_DIMENSION):
            raise ValueError(
                f"Encoder dimension mismatch: expected "
                f"({len(resolved)}, {SIGLIP_DIMENSION}), got {vectors.shape}"
            )
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= np.finfo(np.float32).eps):
            raise ValueError("Encoder produced zero-length embeddings")
        return np.ascontiguousarray(vectors / norms, dtype=np.float32)

    def build_query(
        self,
        image_path: str | Path,
        *,
        image_id: int | None = None,
    ) -> VisualQuery:
        """Return a retrieval-ready query with optional anti-leakage ID."""
        if image_id is not None:
            if isinstance(image_id, bool) or not isinstance(
                image_id,
                (int, np.integer),
            ):
                raise ValueError("image_id must be an integer or None")
            image_id = int(image_id)
        path = Path(image_path)
        embedding = self.encode_images([path])[0]
        return VisualQuery(
            embeddings=np.ascontiguousarray(
                embedding.reshape(1, -1),
                dtype=np.float32,
            ),
            image_path=path,
            query_id=image_id,
        )

    def build_query_batch(
        self,
        paths: Sequence[str | Path],
        image_ids: Sequence[int] | None = None,
    ) -> VisualQueryBatch:
        """Construct a batch with original paths and optional validated IDs."""
        resolved = [Path(path) for path in paths]
        if not resolved:
            raise ValueError("At least one image path is required")

        query_ids: tuple[int, ...] | None
        if image_ids is not None:
            if len(image_ids) != len(resolved):
                raise ValueError(
                    f"image_ids expected {len(resolved)} values, "
                    f"got {len(image_ids)}"
                )
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                for value in image_ids
            ):
                raise ValueError("image_ids must contain only integers")
            query_ids = tuple(int(value) for value in image_ids)
        else:
            query_ids = None

        embeddings = self.encode_images(resolved)
        return VisualQueryBatch(
            embeddings,
            query_ids=query_ids,
            image_paths=tuple(resolved),
        )

    def retrieve(
        self,
        retriever: ImageRetriever,
        image_path: str | Path,
        *,
        top_k: int = 5,
        image_id: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct a visual query and call the retrieval integration."""
        query = self.build_query(image_path, image_id=image_id)
        return self.embedder.search_release(
            retriever,
            query,
            top_k=top_k,
        )

    @staticmethod
    def retrieve_batch(
        retriever: ImageRetriever,
        batch: VisualQueryBatch,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Call the existing Release.search_images API with a query batch."""
        query_ids = list(batch.query_ids) if batch.query_ids is not None else None
        return retriever.search_images(
            batch.embeddings,
            k=top_k,
            query_ids=query_ids,
        )

    @staticmethod
    def retrieve_captions(
        release,
        batch: VisualQueryBatch,
        top_k: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retrieve captions, falling back to NumPy cosine search."""
        try:
            scores, caption_ids, image_ids = release.search_texts(
                batch.embeddings,
                k=top_k,
            )
            return_scores = np.asarray(scores, dtype=np.float32)
            return_caption_ids = np.asarray(caption_ids, dtype=np.int64)
            return_image_ids = np.asarray(image_ids, dtype=np.int64)
        except (FileNotFoundError, ImportError, RuntimeError):
            text_vectors, caption_ids, image_ids = release.kb_text_embeddings()
            text_vectors = np.asarray(text_vectors)
            caption_ids = np.asarray(caption_ids)
            image_ids = np.asarray(image_ids)

            if (
                text_vectors.ndim != 2
                or text_vectors.shape[1] != batch.embeddings.shape[1]
            ):
                raise ValueError("Knowledge-base text embedding dimension mismatch")
            if (
                len(text_vectors) != len(caption_ids)
                or len(text_vectors) != len(image_ids)
            ):
                raise ValueError("Caption and image ID arrays are not aligned")

            scores, offsets = cosine_top_k(
                batch.embeddings,
                text_vectors,
                top_k,
                chunk_size=5000,
            )
            return_scores = np.asarray(scores, dtype=np.float32)
            return_caption_ids = np.asarray(
                [caption_ids[row_offsets] for row_offsets in offsets],
                dtype=np.int64,
            )
            return_image_ids = np.asarray(
                [image_ids[row_offsets] for row_offsets in offsets],
                dtype=np.int64,
            )

        if batch.query_ids is not None:
            for row_index, query_id in enumerate(batch.query_ids):
                if np.any(return_image_ids[row_index] == int(query_id)):
                    raise AssertionError(
                        "FUITE : une image requête a été retrouvée elle-même"
                    )
        return return_scores, return_caption_ids, return_image_ids


def precomputed_queries(release, split: str = "val") -> VisualQueryBatch:
    """Load precomputed 768-D split embeddings without loading SigLIP."""
    if split == "test":
        raise ValueError("Use split 'test1000' for the official test set")

    vectors = np.asarray(release.image_embeddings(split))
    ids = np.asarray(release.ids(split))

    if vectors.ndim != 2 or vectors.shape[1] != SIGLIP_DIMENSION:
        raise ValueError(
            f"Embeddings dimension mismatch: expected (N, {SIGLIP_DIMENSION}), "
            f"got {vectors.shape}"
        )
    if vectors.shape[0] == 0:
        raise ValueError("Embeddings collection is empty")
    if not np.issubdtype(vectors.dtype, np.number):
        raise ValueError("Embeddings must contain numeric values")
    if not np.isfinite(vectors).all():
        raise ValueError("Embeddings contains non-finite values")
    if ids.ndim != 1 or len(ids) != len(vectors):
        raise ValueError("Embedding and image ID arrays are not aligned")
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Image IDs must contain integers")

    ids = ids.astype(np.int64, copy=False)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Image ID array contains duplicates")

    vectors = vectors.astype(np.float32, copy=False)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= np.finfo(np.float32).eps):
        raise ValueError("Embeddings contains zero-length vectors")
    normalized = np.ascontiguousarray(vectors / norms, dtype=np.float32)

    image_paths = tuple(
        release.image_path(split, int(image_id))
        for image_id in ids
    )
    return VisualQueryBatch(
        normalized,
        query_ids=tuple(int(image_id) for image_id in ids),
        image_paths=image_paths,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--image-id", type=int, default=None)
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--embed-only", action="store_true")
    args = parser.parse_args()

    builder = VisualQueryBuilder(local_files_only=not args.allow_download)
    query = builder.build_query(args.image, image_id=args.image_id)
    embedding = query.embeddings
    print(
        f"embedding_shape={embedding.shape} "
        f"dtype={embedding.dtype} "
        f"norm={float(np.linalg.norm(embedding[0])):.6f}"
    )
    if args.embed_only:
        return 0

    from rag_data import Release

    release = Release(str(args.artifacts), encoder="siglip-b16")
    batch = VisualQueryBatch(
        embedding,
        query_ids=None if args.image_id is None else (args.image_id,),
        image_paths=(args.image,),
    )
    scores, image_ids = VisualQueryBuilder.retrieve_batch(
        release,
        batch,
        top_k=args.top_k,
    )
    for rank, (image_id, score) in enumerate(
        zip(image_ids[0], scores[0]),
        start=1,
    ):
        print(f"{rank}\timage_id={int(image_id)}\tcosine={float(score):.9f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
