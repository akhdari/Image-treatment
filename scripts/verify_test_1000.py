from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.experiment_common import EXPERIMENT_ROOT, read_json, sha256_ids, split_ids
from kb_artifacts import load_kb_image_ids


DIMENSIONS = {"clip-b32": 512, "siglip-b16": 768, "dinov2-s": 384}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    original_test_path = ROOT / "artifacts" / "splits" / "test.json"
    original_ids = split_ids(original_test_path) if original_test_path.is_file() else set()
    new_split = read_json(EXPERIMENT_ROOT / "splits" / "test_1000.json")
    new_id_rows = [int(row["image_id"]) for row in new_split["images"]]
    new_ids = set(new_id_rows)
    kb_ids = load_kb_image_ids(
        ROOT / "artifacts" / "embeddings" / "siglip-b16",
        expected_count=10_000,
    )

    if original_ids and len(original_ids) != 100:
        raise ValueError(f"Expected 100 original test IDs, found {len(original_ids)}")
    if len(new_id_rows) != 1000 or len(new_ids) != 1000:
        raise ValueError(
            f"Official test split must contain 1,000 unique image IDs; "
            f"found {len(new_id_rows)} rows and {len(new_ids)} unique IDs"
        )
    if set(map(int, kb_ids)) & new_ids:
        overlap = set(map(int, kb_ids)) & new_ids
        raise ValueError(
            f"Official test split overlaps the 10,000-image KB by "
            f"{len(overlap)} IDs; examples: {sorted(overlap)[:5]}"
        )
    if original_ids & new_ids:
        raise ValueError(
            f"Official test split overlaps the existing test split by "
            f"{len(original_ids & new_ids)} IDs"
        )
    if not all(row["source"] == "val2017" for row in new_split["images"]):
        raise ValueError("Every official test record must identify COCO val2017 as its source")

    references = read_jsonl(EXPERIMENT_ROOT / "tables" / "eval_refs_test_1000.jsonl")
    reference_ids = {int(row["image_id"]) for row in references}
    if reference_ids != new_ids:
        raise ValueError("Evaluation references do not cover exactly the official test IDs")
    counts = {image_id: sum(int(row["image_id"]) == image_id for row in references) for image_id in new_ids}
    if not all(count == 5 for count in counts.values()):
        raise ValueError("Each official test image must have exactly five evaluation captions")

    for encoder, dimension in DIMENSIONS.items():
        directory = EXPERIMENT_ROOT / "embeddings" / encoder
        ids = np.load(directory / "ids_test_1000.npy")
        vectors = np.load(directory / "test_1000_img.npy")
        expected_ids = np.asarray(new_id_rows, dtype=np.int64)
        if ids.shape != (1000,) or not np.array_equal(ids, expected_ids):
            raise ValueError(
                f"{encoder}: test embedding IDs must match the split row order"
            )
        if vectors.shape != (1000, dimension):
            raise ValueError(
                f"{encoder}: expected test embeddings shape (1000, {dimension}), "
                f"got {vectors.shape}"
            )
        if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
            raise ValueError(f"{encoder}: test embeddings must be finite float32 values")
        if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5):
            raise ValueError(f"{encoder}: test embeddings are not L2-normalized")

    frozen_paths = [
        ROOT / "artifacts" / "splits" / "test.json",
        ROOT / "artifacts" / "splits" / "val.json",
        ROOT / "artifacts" / "splits" / "kb.json",
        ROOT / "reports" / "tables" / "encoder_comparison_test.csv",
    ]
    report = {
        "original_test_count": len(original_ids),
        "new_test_count": len(new_ids),
        "overlap_count": len(original_ids & new_ids),
        "new_test_id_hash": sha256_ids(new_ids),
        "frozen_file_hashes": {str(path.relative_to(ROOT)): sha256_file(path) for path in frozen_paths if path.exists()},
    }
    (EXPERIMENT_ROOT / "manifests").mkdir(parents=True, exist_ok=True)
    (EXPERIMENT_ROOT / "manifests" / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Verified: 1,000 test IDs are unique, disjoint from the KB, and row-aligned")


if __name__ == "__main__":
    main()
