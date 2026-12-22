from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from collections.abc import Iterable
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.experiment_common import (
    DEFAULT_EXPERIMENT_ROOT,
    EXPERIMENT_ROOT,
    deterministic_sample,
    read_json,
    read_official_test_ids,
    sha256_ids,
    split_ids,
    write_json,
)
from kb_artifacts import load_kb_image_ids


ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def download_annotations(raw: Path) -> tuple[Path, Path]:
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "annotations_trainval2017.zip"
    annotations = raw / "annotations"
    instances_path = annotations / "instances_val2017.json"
    captions_path = annotations / "captions_val2017.json"
    if instances_path.is_file() and captions_path.is_file():
        return instances_path, captions_path
    if instances_path.exists() or captions_path.exists():
        raise FileExistsError(
            "Refusing to overwrite an incomplete COCO annotation directory; "
            f"both {instances_path} and {captions_path} must exist."
        )
    if not archive.exists() or archive.stat().st_size == 0:
        print(f"Downloading COCO annotations to {archive}")
        urllib.request.urlretrieve(ANN_URL, archive)
    if archive.stat().st_size < 100_000_000:
        raise ValueError(f"Incomplete COCO annotations archive: {archive}")
    annotations.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        wanted = ("instances_val2017.json", "captions_val2017.json")
        for name in wanted:
            member = f"annotations/{name}"
            zipped.extract(member, raw)
    if not instances_path.is_file() or not captions_path.is_file():
        raise FileNotFoundError(
            "COCO annotation archive did not produce both required val2017 files"
        )
    return instances_path, captions_path


def build_official_records(
    ids: list[int],
    images: list[dict],
    caption_counts: dict[int, int],
    object_counts: dict[int, int],
) -> list[dict]:
    image_by_id = {int(row["id"]): row for row in images}
    missing = [image_id for image_id in ids if image_id not in image_by_id]
    if missing:
        raise ValueError(
            "Official test IDs not found in COCO val2017 image metadata; "
            f"examples: {missing[:5]}"
        )

    invalid = []
    records = []
    for image_id in ids:
        image = image_by_id[image_id]
        reasons = []
        if caption_counts.get(image_id, 0) < 5:
            reasons.append("fewer than 5 captions")
        if object_counts.get(image_id, 0) < 1:
            reasons.append("no non-crowd object annotations")
        if min(int(image["width"]), int(image["height"])) < 200:
            reasons.append("minimum image side below 200 pixels")
        if reasons:
            invalid.append(f"{image_id}: {', '.join(reasons)}")
            continue
        file_name = image["file_name"]
        records.append({
            "image_id": image_id,
            "source": "val2017",
            "file_name": file_name,
            "coco_url": f"http://images.cocodataset.org/val2017/{file_name}",
            "width": int(image["width"]),
            "height": int(image["height"]),
            "n_objects": object_counts[image_id],
            "n_captions": caption_counts[image_id],
        })
    if invalid:
        raise ValueError(
            "Official test IDs do not satisfy the existing COCO evaluation "
            f"requirements: {'; '.join(invalid[:5])}"
        )
    return records


def validate_official_test_ids(
    ids: list[int],
    kb_ids: Iterable[int],
    original_test_ids: set[int],
) -> None:
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError("Official test input must contain exactly 1,000 unique IDs")
    kb_overlap = set(ids) & set(map(int, kb_ids))
    if kb_overlap:
        raise ValueError(
            f"Official test IDs overlap the 10,000-image KB by "
            f"{len(kb_overlap)} IDs; examples: {sorted(kb_overlap)[:5]}"
        )
    old_test_overlap = set(ids) & original_test_ids
    if old_test_overlap:
        raise ValueError(
            f"Official test IDs overlap the existing 100-image test by "
            f"{len(old_test_overlap)} IDs; examples: "
            f"{sorted(old_test_overlap)[:5]}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--official-test-ids",
        type=Path,
        help="Professor-provided JSON containing exactly 1,000 COCO val2017 image IDs",
    )
    args = parser.parse_args()

    if args.official_test_ids and EXPERIMENT_ROOT == DEFAULT_EXPERIMENT_ROOT:
        raise ValueError(
            "Run official IDs through scripts/run_test_1000.py or set "
            "RAG_EXPERIMENT_ROOT to a new experiment directory; the legacy "
            "experiment directory is protected."
        )

    original_test_path = ROOT / "artifacts" / "splits" / "test.json"
    if not args.official_test_ids and not original_test_path.is_file():
        raise FileNotFoundError(
            f"Missing legacy test split required by the existing sampler: "
            f"{original_test_path}"
        )
    original_ids = split_ids(original_test_path) if original_test_path.is_file() else set()
    if original_ids and len(original_ids) != 100:
        raise ValueError(f"Expected 100 original test images, found {len(original_ids)}")
    kb_overlap_count = 0

    instances_path, captions_path = download_annotations(args.raw)
    instances = read_json(instances_path)
    captions = read_json(captions_path)

    caption_counts: dict[int, int] = {}
    for row in captions["annotations"]:
        image_id = int(row["image_id"])
        caption_counts[image_id] = caption_counts.get(image_id, 0) + 1

    object_counts: dict[int, int] = {}
    for row in instances["annotations"]:
        if not row.get("iscrowd", 0):
            image_id = int(row["image_id"])
            object_counts[image_id] = object_counts.get(image_id, 0) + 1

    if args.official_test_ids:
        selected = read_official_test_ids(args.official_test_ids)
        kb_ids = load_kb_image_ids(
            ROOT / "artifacts" / "embeddings" / "siglip-b16",
            expected_count=10_000,
        )
        validate_official_test_ids(selected, kb_ids, original_ids)
        kb_overlap_count = len(set(selected) & set(map(int, kb_ids)))
        records = build_official_records(
            selected,
            instances["images"],
            caption_counts,
            object_counts,
        )
        if len(records) != 1000:
            raise ValueError(
                f"Expected 1,000 official test records; found {len(records)}"
            )
        split_version = "professor-official-test-ids-v1"
        selected_id_source = str(args.official_test_ids.resolve())
        eligible_count = len(records)
    else:
        candidates = []
        for image in instances["images"]:
            image_id = int(image["id"])
            if image_id in original_ids:
                continue
            if caption_counts.get(image_id, 0) < 5:
                continue
            if object_counts.get(image_id, 0) < 1:
                continue
            if min(int(image["width"]), int(image["height"])) < 200:
                continue
            candidates.append((image_id, image))

        if len(candidates) < args.count:
            raise ValueError(f"Only {len(candidates)} eligible disjoint val2017 images are available")

        selected = deterministic_sample(
            {image_id for image_id, _ in candidates},
            args.count,
            args.seed,
        )
        by_id = {image_id: image for image_id, image in candidates}
        records = []
        for image_id in selected:
            image = by_id[image_id]
            file_name = image["file_name"]
            records.append({
                "image_id": image_id,
                "source": "val2017",
                "file_name": file_name,
                "coco_url": f"http://images.cocodataset.org/val2017/{file_name}",
                "width": int(image["width"]),
                "height": int(image["height"]),
                "n_objects": object_counts[image_id],
                "n_captions": caption_counts[image_id],
            })
        split_version = "test-1000-val2017-v1"
        selected_id_source = "deterministic-sample"
        eligible_count = len(candidates)

    split_path = EXPERIMENT_ROOT / "splits" / "test_1000.json"
    manifest_path = EXPERIMENT_ROOT / "manifests" / "split_manifest.json"
    if args.official_test_ids and (split_path.exists() or manifest_path.exists()):
        raise FileExistsError(
            "Refusing to overwrite an existing official test split or manifest: "
            f"{split_path} / {manifest_path}. Choose a new --experiment-root."
        )
    write_json(split_path, {
        "split": "test_1000",
        "version": split_version,
        "seed": args.seed,
        "source": "val2017",
        "id_source": selected_id_source,
        "images": records,
    })

    manifest = {
        "experiment": EXPERIMENT_ROOT.name,
        "source": "val2017",
        "seed": args.seed,
        "count": len(records),
        "original_test_count": len(original_ids),
        "original_test_id_hash": sha256_ids(original_ids),
        "selected_id_hash": sha256_ids(selected),
        "overlap_count": len(set(selected) & original_ids),
        "kb_overlap_count": kb_overlap_count,
        "eligible_candidate_count": eligible_count,
    }
    write_json(manifest_path, manifest)
    print(f"Created {split_path} with {len(records)} images")


if __name__ == "__main__":
    main()
