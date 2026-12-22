from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


ENCODER_DIMENSIONS = {
    "clip-b32": 512,
    "siglip-b16": 768,
    "dinov2-s": 384,
}
NORMALIZATION_TOLERANCE = 1e-3
INDEX_RECONSTRUCTION_TOLERANCE = 1e-5


def _first_existing(paths: list[Path], label: str) -> Path:
    for path in paths:
        if path.is_file():
            return path
    searched = ", ".join(str(path) for path in paths)
    raise FileNotFoundError(f"Missing {label}; searched: {searched}")


def kb_image_ids_path(embedding_dir: Path) -> Path:
    return _first_existing(
        [
            embedding_dir / "kb_img_ids.npy",
            embedding_dir / "ids_kb.npy",
        ],
        "KB image IDs (kb_img_ids.npy or legacy ids_kb.npy)",
    )


def load_kb_image_ids(
    embedding_dir: Path,
    *,
    expected_count: int | None = None,
    expected_ids: set[int] | None = None,
) -> np.ndarray:
    path = kb_image_ids_path(embedding_dir)
    ids = np.load(path, allow_pickle=False)
    if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"{path} must contain a rank-1 integer ID array")
    ids = ids.astype(np.int64, copy=False)
    if np.any(ids <= 0):
        raise ValueError(f"{path} contains non-positive image IDs")
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{path} contains duplicate image IDs")
    if expected_count is not None and len(ids) != expected_count:
        raise ValueError(
            f"{path} must contain {expected_count} unique IDs; found {len(ids)}"
        )
    if expected_ids is not None and set(map(int, ids)) != expected_ids:
        missing = sorted(expected_ids - set(map(int, ids)))
        extra = sorted(set(map(int, ids)) - expected_ids)
        raise ValueError(
            f"{path} does not match the expected KB IDs: "
            f"{len(missing)} missing, {len(extra)} unexpected"
        )
    return ids


def load_kb_image_embeddings(
    embedding_dir: Path,
    ids: np.ndarray,
    *,
    dimension: int,
) -> np.ndarray:
    path = embedding_dir / "kb_img.npy"
    if not path.is_file():
        raise FileNotFoundError(f"Missing KB image embeddings: {path}")
    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    _validate_vectors(vectors, path, len(ids), dimension)
    return vectors


def _validate_vectors(
    vectors: np.ndarray,
    path: Path,
    expected_rows: int,
    expected_dimension: int,
) -> None:
    if expected_rows == 0:
        raise ValueError(f"{path} contains no vectors")
    if vectors.ndim != 2 or vectors.shape != (expected_rows, expected_dimension):
        raise ValueError(
            f"{path} must have shape ({expected_rows}, {expected_dimension}); "
            f"got {vectors.shape}"
        )
    if not np.issubdtype(vectors.dtype, np.number):
        raise ValueError(f"{path} must contain numeric values")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{path} contains non-finite values")
    norms = np.linalg.norm(vectors, axis=1)
    max_error = float(np.max(np.abs(norms - 1.0)))
    if max_error > NORMALIZATION_TOLERANCE:
        raise ValueError(
            f"{path} must contain L2-normalized vectors; "
            f"maximum norm error is {max_error:.6g}"
        )


def load_kb_text_artifacts(
    embedding_dir: Path,
    kb_ids: np.ndarray,
    *,
    dimension: int,
    mmap_mode: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vectors_path = embedding_dir / "kb_txt.npy"
    if not vectors_path.is_file():
        raise FileNotFoundError(f"Missing KB text embeddings: {vectors_path}")
    vectors = np.load(vectors_path, mmap_mode=mmap_mode, allow_pickle=False)
    caption_ids_path = embedding_dir / "kb_txt_caption_ids.npy"
    image_ids_path = embedding_dir / "kb_txt_image_ids.npy"
    missing_mappings = [
        path for path in (caption_ids_path, image_ids_path) if not path.is_file()
    ]
    if missing_mappings:
        missing = ", ".join(str(path) for path in missing_mappings)
        raise FileNotFoundError(
            "KB text-to-caption/image mappings are required and cannot be "
            f"inferred from kb_txt.npy: {missing}"
        )
    caption_ids = np.load(caption_ids_path, allow_pickle=False)
    image_ids = np.load(image_ids_path, allow_pickle=False)
    if caption_ids.ndim != 1 or not np.issubdtype(caption_ids.dtype, np.integer):
        raise ValueError(f"{caption_ids_path} must contain rank-1 integer IDs")
    if image_ids.ndim != 1 or not np.issubdtype(image_ids.dtype, np.integer):
        raise ValueError(f"{image_ids_path} must contain rank-1 integer IDs")
    if len(caption_ids) != len(vectors) or len(image_ids) != len(vectors):
        raise ValueError(
            "KB text vectors, caption IDs, and parent image IDs must have "
            "identical row counts"
        )
    if len(np.unique(caption_ids)) != len(caption_ids):
        raise ValueError(f"{caption_ids_path} contains duplicate caption IDs")
    unknown_images = set(map(int, image_ids)) - set(map(int, kb_ids))
    if unknown_images:
        examples = sorted(unknown_images)[:5]
        raise ValueError(
            f"{image_ids_path} references image IDs outside the KB; "
            f"examples: {examples}"
        )
    _validate_vectors(vectors, vectors_path, len(caption_ids), dimension)
    return vectors, caption_ids.astype(np.int64, copy=False), image_ids.astype(
        np.int64, copy=False
    )


def validate_text_caption_records(
    caption_ids: np.ndarray,
    image_ids: np.ndarray,
    caption_rows: list[dict[str, Any]],
) -> None:
    caption_parent_by_id: dict[int, int] = {}
    for row in caption_rows:
        caption_id = int(row["caption_id"])
        if caption_id in caption_parent_by_id:
            raise ValueError(f"KB captions contain duplicate caption ID {caption_id}")
        caption_parent_by_id[caption_id] = int(row["image_id"])
    missing = set(map(int, caption_ids)) - set(caption_parent_by_id)
    if missing:
        raise ValueError(
            "KB text mappings reference caption IDs absent from "
            f"kb_captions.jsonl; examples: {sorted(missing)[:5]}"
        )
    mismatched = [
        int(caption_id)
        for caption_id, image_id in zip(caption_ids, image_ids)
        if caption_parent_by_id[int(caption_id)] != int(image_id)
    ]
    if mismatched:
        raise ValueError(
            "KB text caption-to-image mappings disagree with "
            f"kb_captions.jsonl; examples: {mismatched[:5]}"
        )


def index_path(
    index_dir: Path,
    embedding_dir: Path,
    *,
    encoder: str,
    kind: str,
) -> Path | None:
    if kind in ("image", "image_hnsw"):
        official_name = "kb_img.index"
        suffix = "hnsw" if kind == "image_hnsw" else "flatip"
        legacy_name = f"{encoder}_{suffix}.faiss"
    elif kind == "text":
        official_name = "kb_txt.index"
        legacy_name = f"{encoder}_txt_flatip.faiss"
    else:
        raise ValueError(f"Unsupported KB index kind: {kind}")
    official_paths = [
        index_dir / official_name,
        embedding_dir / official_name,
        embedding_dir.parent.parent / official_name,
    ]
    candidates = (
        [index_dir / legacy_name, *official_paths]
        if kind == "image_hnsw"
        else [*official_paths, index_dir / legacy_name]
    )
    return next((path for path in candidates if path.is_file()), None)


def validate_faiss_index(
    path: Path,
    vectors: np.ndarray,
    *,
    faiss_module: Any | None = None,
) -> Any:
    if faiss_module is None:
        try:
            import faiss as faiss_module
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot validate {path}: install the project's faiss-cpu dependency"
            ) from exc
    index = faiss_module.read_index(str(path))
    if index.ntotal != len(vectors):
        raise ValueError(
            f"{path} contains {index.ntotal} vectors but its embedding file "
            f"contains {len(vectors)} rows"
        )
    if index.d != vectors.shape[1]:
        raise ValueError(
            f"{path} dimension {index.d} does not match embedding dimension "
            f"{vectors.shape[1]}"
        )
    metric = getattr(index, "metric_type", None)
    inner_product = getattr(faiss_module, "METRIC_INNER_PRODUCT", None)
    if inner_product is not None and metric != inner_product:
        raise ValueError(
            f"{path} must use inner-product similarity; found metric {metric}"
        )
    id_map = getattr(index, "id_map", None)
    if id_map is not None:
        if hasattr(faiss_module, "vector_to_array"):
            stored_ids = faiss_module.vector_to_array(id_map).astype(
                np.int64,
                copy=False,
            )
        else:
            stored_ids = np.asarray(id_map, dtype=np.int64)
        if not np.array_equal(stored_ids, np.arange(len(vectors), dtype=np.int64)):
            raise ValueError(
                f"{path} uses non-positional FAISS IDs; retrieval requires "
                "index rows to map directly to embedding rows"
            )
    try:
        reconstructed = np.asarray(
            index.reconstruct_n(0, len(vectors)),
            dtype=np.float32,
        )
    except (AttributeError, RuntimeError, TypeError) as exc:
        raise ValueError(
            f"{path} cannot reconstruct index rows, so embedding row order "
            "cannot be verified"
        ) from exc
    if reconstructed.shape != vectors.shape or not np.isfinite(reconstructed).all():
        raise ValueError(f"{path} reconstructed rows have invalid shape or values")
    if not np.allclose(
        reconstructed,
        np.asarray(vectors, dtype=np.float32),
        rtol=0.0,
        atol=INDEX_RECONSTRUCTION_TOLERANCE,
    ):
        max_error = float(
            np.max(np.abs(reconstructed - np.asarray(vectors, dtype=np.float32)))
        )
        raise ValueError(
            f"{path} row order does not match the embedding file; "
            f"maximum absolute difference is {max_error:.6g}"
        )
    return index


def read_metadata(path: Path) -> dict[int, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing KB metadata: {path}")
    if path.suffix.lower() == ".jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        result = {int(row["image_id"]): row for row in rows}
        if len(result) != len(rows):
            raise ValueError(f"{path} contains duplicate metadata image IDs")
        return result

    data = json.loads(path.read_text(encoding="utf-8"))
    images = data.get("images") if isinstance(data, dict) else None
    if not isinstance(images, dict):
        raise ValueError(f"{path} must contain an 'images' mapping")
    try:
        result = {int(image_id): row for image_id, row in images.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} contains a non-integer image ID") from exc
    if len(result) != len(images):
        raise ValueError(f"{path} contains duplicate image IDs")
    if any(not isinstance(row, dict) for row in result.values()):
        raise ValueError(f"{path} image metadata values must be objects")
    return result


def find_kb_metadata(
    embedding_dir: Path,
    *,
    phase1_root: Path | None = None,
) -> Path:
    artifact_root = embedding_dir.parent.parent
    candidates = []
    if phase1_root is not None:
        candidates.append(phase1_root / "metadata" / "kb_metadata.json")
    candidates.extend(
        [
            embedding_dir / "kb_metadata.json",
            artifact_root / "metadata" / "kb_metadata.json",
            artifact_root / "tables" / "kb_metadata.json",
        ]
    )
    return _first_existing(candidates, "KB metadata (kb_metadata.json)")


def load_test_ids(path: Path, *, expected_count: int = 1000) -> list[int]:
    if not path.is_file():
        raise FileNotFoundError(f"Official test ID file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        values = data
    elif isinstance(data, dict):
        values = None
        for key in ("test_ids_1000", "test_ids", "image_ids", "ids"):
            if key in data:
                values = data[key]
                break
        if values is None and isinstance(data.get("images"), list):
            rows = data["images"]
            if any(not isinstance(row, dict) for row in rows):
                values = None
            else:
                values = [row.get("image_id") for row in rows]
    else:
        values = None
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, int) for value in values
    ):
        raise ValueError(
            f"{path} must be a JSON integer list or an object containing "
            "test_ids_1000, test_ids, image_ids, ids, or images[].image_id"
        )
    if len(values) != expected_count:
        raise ValueError(
            f"{path} must contain exactly {expected_count:,} test IDs; "
            f"found {len(values)}"
        )
    if len(set(values)) != expected_count:
        raise ValueError(f"{path} contains duplicate test IDs")
    if any(image_id <= 0 for image_id in values):
        raise ValueError(f"{path} contains non-positive image IDs")
    return values
