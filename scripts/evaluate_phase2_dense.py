"""Evaluate SigLIP dense image retrieval on the Phase 2 validation split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dense_retrieval import DenseRetriever, SIGLIP_DIMENSION, SIGLIP_MODEL
from kb_artifacts import (
    find_kb_metadata,
    index_path,
    kb_image_ids_path,
    load_kb_image_ids,
    load_kb_text_artifacts,
    read_metadata,
    validate_faiss_index,
)

DEFAULT_PHASE1_ROOT = ROOT.parent / "Phase 1 livrable" / "Phase 1 livrable"
DEFAULT_EMBEDDING_DIR = ROOT / "artifacts" / "embeddings" / "siglip-b16"
DEFAULT_REPORT_DIR = ROOT / "reports"
EXPECTED_ARCHIVE_SHA256 = "7b1b068644c55b57cd331afc2e8384f0d1293fa04d1efd25f6dbc8bc345d83dd"
TOP_K = 10
METRICS_K = (1, 5, 10)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def classes_for(metadata: dict[int, dict[str, Any]], image_id: int) -> set[str]:
    row = metadata.get(int(image_id))
    if row is None:
        raise ValueError(f"Missing object annotations for image ID {image_id}")
    return {
        str(category)
        for category, count in row.get("category_counts", {}).items()
        if int(count) > 0
    }


def check_vectors(path: Path, expected_rows: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required embedding artifact: {path}")
    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    if vectors.shape != (expected_rows, SIGLIP_DIMENSION):
        raise ValueError(
            f"{path.name} must have shape ({expected_rows}, {SIGLIP_DIMENSION}); "
            f"got {vectors.shape}"
        )
    if not np.issubdtype(vectors.dtype, np.number):
        raise ValueError(f"{path.name} must contain numeric values")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{path.name} contains non-finite values")
    norms = np.linalg.norm(vectors, axis=1)
    max_norm_error = float(np.max(np.abs(norms - 1.0)))
    if max_norm_error > 1e-3:
        raise ValueError(
            f"{path.name} is not L2-normalized; max norm error={max_norm_error:.6g}"
        )
    return vectors


def load_ids(path: Path, expected_rows: int, split_ids: list[int]) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required image-ID artifact: {path}")
    ids = np.load(path, allow_pickle=False)
    if ids.ndim != 1 or len(ids) != expected_rows:
        raise ValueError(f"{path.name} must contain {expected_rows} rank-1 IDs")
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError(f"{path.name} must contain integer image IDs")
    ids = ids.astype(np.int64, copy=False)
    if len(np.unique(ids)) != len(ids):
        raise ValueError(f"{path.name} contains duplicate image IDs")
    split_set = set(split_ids)
    artifact_set = set(map(int, ids))
    if artifact_set != split_set:
        missing = sorted(split_set - artifact_set)
        extra = sorted(artifact_set - split_set)
        raise ValueError(
            f"{path.name} does not match the Phase 1 split: "
            f"{len(split_set & artifact_set)}/{expected_rows} shared IDs; "
            f"{len(missing)} split IDs missing and {len(extra)} unexpected IDs. "
            f"Missing examples: {missing[:5]}; unexpected examples: {extra[:5]}"
        )
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-root", type=Path, default=DEFAULT_PHASE1_ROOT)
    parser.add_argument("--embedding-dir", type=Path, default=DEFAULT_EMBEDDING_DIR)
    parser.add_argument("--index-dir", type=Path, default=ROOT / "artifacts" / "index")
    parser.add_argument("--kb-metadata", type=Path)
    parser.add_argument(
        "--require-faiss",
        action="store_true",
        help="Require and validate both official KB FAISS indexes",
    )
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optional official ZIP to re-check and record its SHA-256",
    )
    parser.add_argument(
        "--expected-archive-sha256",
        default=EXPECTED_ARCHIVE_SHA256,
        help="Expected archive digest; defaults to the existing release digest",
    )
    args = parser.parse_args()

    archive_sha256 = None
    if args.archive is not None:
        if not args.archive.is_file():
            raise FileNotFoundError(f"Embeddings archive not found: {args.archive}")
        digest = hashlib.sha256()
        with args.archive.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        archive_sha256 = digest.hexdigest()
        if archive_sha256 != args.expected_archive_sha256:
            raise ValueError("Local official embeddings archive SHA-256 does not match")

    phase1 = args.phase1_root
    kb_split = read_json(phase1 / "splits" / "kb_train_ids.json")
    val_split = read_json(phase1 / "splits" / "val_ids.json")
    if not isinstance(kb_split, list) or not isinstance(val_split, list):
        raise ValueError("Phase 1 KB and validation split files must contain ID lists")
    kb_split_ids = [int(image_id) for image_id in kb_split]
    val_split_ids = [int(image_id) for image_id in val_split]
    if len(kb_split_ids) != 10_000 or len(set(kb_split_ids)) != 10_000:
        raise ValueError("Expected exactly 10,000 unique knowledge-base split IDs")
    if len(val_split_ids) != 100 or len(set(val_split_ids)) != 100:
        raise ValueError("Expected exactly 100 unique validation split IDs")
    if set(kb_split_ids) & set(val_split_ids):
        raise ValueError("Knowledge-base and validation split IDs overlap")

    kb_vector_path = args.embedding_dir / "kb_img.npy"
    val_vector_path = args.embedding_dir / "val_img.npy"
    kb_ids_path = kb_image_ids_path(args.embedding_dir)
    kb_ids = load_kb_image_ids(
        args.embedding_dir,
        expected_count=10_000,
        expected_ids=set(kb_split_ids),
    )
    val_ids = load_ids(args.embedding_dir / "ids_val.npy", 100, val_split_ids)
    kb_vectors = check_vectors(kb_vector_path, len(kb_ids))
    val_vectors = check_vectors(val_vector_path, len(val_ids))

    metadata_path = args.kb_metadata or find_kb_metadata(
        args.embedding_dir,
        phase1_root=phase1,
    )
    kb_metadata = read_metadata(metadata_path)
    val_metadata = read_metadata(phase1 / "metadata" / "val_objects_gt.json")
    if len(kb_metadata) != 10_000:
        raise ValueError(
            f"{metadata_path} must contain metadata for exactly 10,000 KB images; "
            f"found {len(kb_metadata)}"
        )
    missing_categories = [
        image_id
        for image_id, row in kb_metadata.items()
        if not isinstance(row.get("category_counts"), dict)
    ]
    if missing_categories:
        raise ValueError(
            f"{metadata_path} lacks category_counts for KB image IDs; "
            f"examples: {sorted(missing_categories)[:5]}"
        )
    master_rows = read_json(phase1 / "processed" / "kb_master.json")
    if not isinstance(master_rows, list):
        raise ValueError("Expected kb_master.json to contain a list of image records")
    filename_by_id = {
        int(row["image_id"]): str(row["file_name"])
        for row in master_rows
    }
    if len(filename_by_id) != 10_000 or set(filename_by_id) != set(map(int, kb_ids)):
        raise ValueError("KB image IDs do not align with the Phase 1 image metadata")
    if not set(map(int, kb_ids)).issubset(kb_metadata):
        raise ValueError("KB embedding IDs are missing from the Phase 1 annotations")
    if not set(map(int, val_ids)).issubset(val_metadata):
        raise ValueError("Validation embedding IDs are missing from the Phase 1 annotations")
    if set(map(int, kb_ids)) & set(map(int, val_ids)):
        raise ValueError("Knowledge-base and validation embedding IDs overlap")

    image_index_path = index_path(
        args.index_dir,
        args.embedding_dir,
        encoder="siglip-b16",
        kind="image",
    )
    if image_index_path is not None:
        validate_faiss_index(image_index_path, kb_vectors)
    text_vectors_path = args.embedding_dir / "kb_txt.npy"
    text_index_path = index_path(
        args.index_dir,
        args.embedding_dir,
        encoder="siglip-b16",
        kind="text",
    )
    if args.require_faiss and image_index_path is None:
        raise FileNotFoundError(
            "Required KB image FAISS index not found (kb_img.index or legacy "
            "siglip-b16_flatip.faiss)"
        )
    if args.require_faiss and text_index_path is None:
        raise FileNotFoundError(
            "Required KB text FAISS index not found (kb_txt.index or legacy "
            "siglip-b16_txt_flatip.faiss)"
        )
    if args.require_faiss and not text_vectors_path.is_file():
        raise FileNotFoundError(
            f"--require-faiss also requires KB text vectors: {text_vectors_path}"
        )
    if text_vectors_path.is_file():
        text_vectors, _, _ = load_kb_text_artifacts(
            args.embedding_dir,
            kb_ids,
            dimension=SIGLIP_DIMENSION,
        )
        if text_index_path is not None:
            validate_faiss_index(text_index_path, text_vectors)
    elif text_index_path is not None:
        raise FileNotFoundError(
            f"Found text FAISS index {text_index_path} without kb_txt.npy"
        )

    image_paths = [
        Path("artifacts") / "images_rgb" / "kb" / filename_by_id[int(image_id)]
        for image_id in kb_ids
    ]
    retriever = DenseRetriever(
        kb_vectors,
        kb_ids,
        dimension=SIGLIP_DIMENSION,
        image_paths=image_paths,
    )

    result_rows: list[dict[str, Any]] = []
    query_metrics: list[dict[str, Any]] = []
    latency_ms: list[float] = []
    for row_index, query_id_raw in enumerate(val_ids):
        query_id = int(query_id_raw)
        started = time.perf_counter()
        results = retriever.retrieve(
            val_vectors[row_index : row_index + 1],
            top_k=TOP_K,
            query_ids=[query_id],
            missing_file_policy="ignore",
        )[0]
        latency_ms.append((time.perf_counter() - started) * 1000.0)

        query_classes = classes_for(val_metadata, query_id)
        if not query_classes:
            raise ValueError(f"Validation image {query_id} has no annotated objects")
        relevance: list[bool] = []
        for rank, result in enumerate(results, start=1):
            shared_classes = sorted(query_classes & classes_for(kb_metadata, result.image_id))
            is_relevant = bool(shared_classes)
            relevance.append(is_relevant)
            result_rows.append(
                {
                    "query_image_id": query_id,
                    "query_object_categories": "|".join(sorted(query_classes)),
                    "rank": rank,
                    "image_id": result.image_id,
                    "image_path": result.image_path.as_posix(),
                    "cosine_similarity": f"{result.score:.9f}",
                    "is_relevant": str(is_relevant).lower(),
                    "shared_object_categories": "|".join(shared_classes),
                }
            )
        query_metrics.append(
            {
                "query_image_id": query_id,
                "relevance": relevance,
                "first_relevant_rank": next(
                    (rank for rank, found in enumerate(relevance, start=1) if found),
                    None,
                ),
            }
        )

    metrics: dict[str, float] = {}
    for k in METRICS_K:
        hits = [
            any(query["relevance"][:k])
            for query in query_metrics
        ]
        precisions = [
            sum(query["relevance"][:k]) / k
            for query in query_metrics
        ]
        metrics[f"recall@{k}"] = float(np.mean(hits))
        metrics[f"precision@{k}"] = float(np.mean(precisions))
    metrics["mrr"] = float(
        np.mean(
            [
                0.0 if query["first_relevant_rank"] is None
                else 1.0 / query["first_relevant_rank"]
                for query in query_metrics
            ]
        )
    )

    norm_errors = {
        "kb_max_abs_l2_norm_error": float(
            np.max(np.abs(np.linalg.norm(kb_vectors, axis=1) - 1.0))
        ),
        "validation_max_abs_l2_norm_error": float(
            np.max(np.abs(np.linalg.norm(val_vectors, axis=1) - 1.0))
        ),
    }
    latency_mean = float(np.mean(latency_ms))
    latency_std = float(np.std(latency_ms, ddof=0))

    report_data = {
        "dataset": {
            "knowledge_base_images": len(kb_ids),
            "validation_queries": len(val_ids),
            "knowledge_base_validation_overlap": 0,
            "official_test_used": False,
            "query_and_database_ids_verified_against_phase1_splits": True,
            "images_loaded": False,
        },
        "model": {
            "encoder": "SigLIP-B/16",
            "model_id": SIGLIP_MODEL,
            "embedding_dimension": SIGLIP_DIMENSION,
            "similarity": "cosine similarity via dot product over L2-normalized vectors",
            "retrieval": "exact NumPy dense search",
        },
        "artifacts": {
            "embedding_files": [
                "kb_img.npy",
                kb_ids_path.name,
                "val_img.npy",
                "ids_val.npy",
            ],
            "faiss_index_files": [
                str(path)
                for path in (image_index_path, text_index_path)
                if path is not None
            ],
            "official_archive_sha256": archive_sha256,
            "expected_official_archive_sha256": args.expected_archive_sha256,
            "embedding_dtype_kb": str(kb_vectors.dtype),
            "embedding_dtype_validation": str(val_vectors.dtype),
            **norm_errors,
        },
        "relevance": {
            "criterion": (
                "A retrieved KB image is relevant when its Phase 1 annotated "
                "COCO object-category set has at least one category in common "
                "with the validation query's annotated category set."
            ),
            "recall_definition": (
                "Query-level hit rate: fraction of validation queries with at "
                "least one relevant image in the top K, matching "
                "scripts/compare_encoders.py."
            ),
            "mrr_definition": "Mean reciprocal rank of the first relevant result within top 10.",
            "evaluated_queries": len(query_metrics),
            "queries_without_object_annotations": 0,
        },
        "metrics": metrics,
        "latency_ms_per_query": {
            "mean": latency_mean,
            "standard_deviation": latency_std,
            "measurement": (
                "One sequential DenseRetriever.retrieve call per validation "
                "query; includes vector validation/normalization, exact search, "
                "and result mapping. No image loading or model inference."
            ),
        },
        "limitations": [
            "The optional RGB image archive was not needed or restored; result paths are derived from Phase 1 filenames and identify the expected local KB image paths.",
            "Validation query vectors were reused from the official compatible embeddings archive; no query images were re-encoded.",
            "Object-category overlap measures annotation-level semantic overlap, not human-judged visual relevance.",
        ],
    }

    args.report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.report_dir / "phase2_dense_retrieval_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "query_image_id",
                "query_object_categories",
                "rank",
                "image_id",
                "image_path",
                "cosine_similarity",
                "is_relevant",
                "shared_object_categories",
            ],
        )
        writer.writeheader()
        writer.writerows(result_rows)
    metrics_path = args.report_dir / "phase2_dense_retrieval_metrics.json"
    metrics_path.write_text(json.dumps(report_data, indent=2) + "\n", encoding="utf-8")

    report_lines = [
        "# Phase 2 Dense Retrieval Validation Evaluation",
        "",
        "## Method",
        "",
        "- Knowledge base: 10,000 Phase 1 `kb_train_ids.json` images.",
        "- Validation queries: 100 Phase 1 `val_ids.json` images; each query ID is disjoint from the KB.",
        "- Encoder: SigLIP-B/16 (`google/siglip-base-patch16-224`), 768 dimensions.",
        "- Retrieval: exact NumPy cosine similarity over normalized embeddings; top 10 retained per query.",
        "- Query vectors: official precomputed validation vectors from the g1-v1.2 embeddings archive; no images or model weights were loaded for inference.",
        "- Relevance: at least one shared Phase 1 annotated COCO object category between query and KB image. This follows the existing `scripts/compare_encoders.py` convention; it is an annotation-based proxy, not human judgment.",
        "- Recall@K is query-level hit rate; MRR is reciprocal rank of the first relevant result within top 10.",
        "- Latency is measured for one sequential `DenseRetriever.retrieve` call per query and includes validation, normalization, exact search, and ID/path result mapping.",
        "",
        "## Integrity checks",
        "",
        f"- Embedding shapes: KB `{tuple(kb_vectors.shape)}`, validation `{tuple(val_vectors.shape)}`.",
        f"- Embedding dtypes: KB `{kb_vectors.dtype}`, validation `{val_vectors.dtype}`.",
        f"- Maximum absolute L2 norm error: KB `{norm_errors['kb_max_abs_l2_norm_error']:.3g}`, validation `{norm_errors['validation_max_abs_l2_norm_error']:.3g}`.",
        "- Both ID arrays match their corresponding Phase 1 split ID sets; IDs are unique and the splits are disjoint.",
        f"- Official archive SHA-256: `{archive_sha256 or 'not rechecked by this invocation'}`.",
        "",
        "## Results",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    report_lines.extend(
        f"| {name} | {value:.4f} |" for name, value in metrics.items()
    )
    report_lines.extend(
        [
            f"| Mean retrieval latency (ms/query) | {latency_mean:.4f} |",
            f"| Retrieval latency std. dev. (ms/query) | {latency_std:.4f} |",
            "",
            "## Limitations",
            "",
            "- The optional RGB image archive was not restored. CSV image paths are derived from Phase 1 filenames and refer to expected local paths; image pixels were not loaded or visually inspected.",
            "- Validation embeddings were reused from the official release rather than re-encoded from validation images.",
            "- Object-category overlap is an annotation-based relevance proxy and does not establish human-perceived visual similarity.",
            "- The official test split was not loaded or used.",
            "",
            "Detailed per-query top-10 IDs, paths, scores, and relevance labels are in `phase2_dense_retrieval_results.csv`; the complete machine-readable results are in `phase2_dense_retrieval_metrics.json`.",
        ]
    )
    (args.report_dir / "phase2_dense_retrieval_report.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"metrics": metrics, "latency_ms_mean": latency_mean, "latency_ms_std": latency_std}))


if __name__ == "__main__":
    main()
