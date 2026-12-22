from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import load_config
from kb_artifacts import (
    ENCODER_DIMENSIONS,
    validate_faiss_index,
    validate_text_caption_records,
)

MODEL_NAME = "google/siglip-base-patch16-224"
DIMENSION = ENCODER_DIMENSIONS["siglip-b16"]
SCHEMA_VERSION = 1


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        _atomic_no_replace(Path(temporary_name), path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _atomic_replace_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _validate_id_list(values: Any, label: str, expected_count: int) -> list[int]:
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in values
    ):
        raise ValueError(f"{label} must be a list of positive integer image IDs")
    if len(values) != expected_count or len(set(values)) != expected_count:
        raise ValueError(
            f"{label} must contain exactly {expected_count:,} unique IDs; "
            f"found {len(values)} rows and {len(set(values))} unique IDs"
        )
    return values


def _filename_map(rows: Any, ids: Sequence[int], label: str) -> dict[int, str]:
    if not isinstance(rows, list):
        raise ValueError(f"{label} must contain a list of image records")
    expected = set(map(int, ids))
    result: dict[int, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError(f"{label} contains a non-object image record")
        try:
            image_id = int(row["image_id"])
            file_name = row["file_name"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{label} has an invalid image record") from exc
        if not isinstance(file_name, str) or Path(file_name).name != file_name:
            raise ValueError(f"{label} contains an unsafe COCO filename: {file_name!r}")
        if file_name != f"{image_id:012d}.jpg":
            raise ValueError(
                f"{label} filename does not match image ID {image_id}: {file_name}"
            )
        if image_id in result:
            raise ValueError(f"{label} contains duplicate image ID {image_id}")
        result[image_id] = file_name
    if set(result) != expected:
        missing = sorted(expected - set(result))
        extra = sorted(set(result) - expected)
        raise ValueError(
            f"{label} IDs do not match the official split: "
            f"{len(missing)} missing, {len(extra)} unexpected"
        )
    return result


def build_caption_rows(
    master_rows: list[dict],
    caption_groups: list[dict],
    *,
    expected_count: int = 50_000,
) -> list[dict]:
    grouped = {int(row["image_id"]): row for row in caption_groups}
    if len(grouped) != len(caption_groups):
        raise ValueError("Official KB captions contain duplicate image IDs")

    ordered: list[dict | None] = [None] * expected_count
    for master in master_rows:
        image_id = int(master["image_id"])
        group = grouped.get(image_id)
        if group is None:
            raise ValueError(f"Missing official captions for KB image {image_id}")
        raw = group.get("caption_raw")
        clean = group.get("caption_clean")
        indices = master.get("faiss_caption_indices")
        if (
            not isinstance(raw, list)
            or not isinstance(clean, list)
            or not isinstance(indices, list)
            or len(raw) != 5
            or len(clean) != 5
            or len(indices) != 5
        ):
            raise ValueError(
                f"KB image {image_id} must have five raw/clean captions and "
                "five official caption row indices"
            )
        for caption_index, raw_text, clean_text in zip(indices, raw, clean):
            if isinstance(caption_index, bool) or not isinstance(caption_index, int):
                raise ValueError("Official caption row indices must be integers")
            if caption_index < 0 or caption_index >= len(ordered):
                raise ValueError(f"Caption row index out of range: {caption_index}")
            if ordered[caption_index] is not None:
                raise ValueError(f"Duplicate official caption row index: {caption_index}")
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError(f"Empty raw caption at row {caption_index}")
            if not isinstance(clean_text, str) or not clean_text.strip():
                raise ValueError(f"Empty cleaned caption at row {caption_index}")
            ordered[caption_index] = {
                "caption_id": caption_index,
                "image_id": image_id,
                "caption_raw": raw_text,
                "caption_clean": clean_text,
            }
    if any(row is None for row in ordered):
        missing = [i for i, row in enumerate(ordered) if row is None][:5]
        raise ValueError(f"Official caption row map is incomplete; examples: {missing}")
    return [row for row in ordered if row is not None]


def load_official_inputs(phase1_root: Path) -> dict[str, Any]:
    kb_ids = _validate_id_list(
        _read_json(phase1_root / "splits" / "kb_train_ids.json"),
        "Official KB split",
        10_000,
    )
    val_ids = _validate_id_list(
        _read_json(phase1_root / "splits" / "val_ids.json"),
        "Official validation split",
        100,
    )
    test_ids = _validate_id_list(
        _read_json(phase1_root / "splits" / "test_ids_1000.json"),
        "Official test split",
        1_000,
    )
    if set(kb_ids) & set(val_ids) or set(kb_ids) & set(test_ids) or set(val_ids) & set(test_ids):
        raise ValueError("Official KB, validation, and test splits must be disjoint")

    master = _read_json(phase1_root / "processed" / "kb_master.json")
    if not isinstance(master, list):
        raise ValueError("Official kb_master.json must contain a list")
    master_ids = [int(row["image_id"]) for row in master]
    if master_ids != kb_ids:
        raise ValueError("kb_master.json order does not match kb_train_ids.json")
    if [int(row["faiss_image_idx"]) for row in master] != list(range(len(kb_ids))):
        raise ValueError("Official image index rows are not contiguous and ordered")

    val_refs = _read_json(phase1_root / "processed" / "val_references.json")
    test_refs = _read_json(phase1_root / "processed" / "test_1000_references.json")
    if [int(row["image_id"]) for row in test_refs] != test_ids:
        raise ValueError("Official test references do not match test IDs in row order")
    if any(
        (
            not isinstance(row.get("caption_raw"), list)
            or len(row["caption_raw"]) != 5
            or any(
                not isinstance(text, str) or not text.strip()
                for text in row["caption_raw"]
            )
        )
        for row in [*val_refs, *test_refs]
    ):
        raise ValueError("Official validation/test references must have five non-empty captions")
    val_names = _filename_map(val_refs, val_ids, "Official validation references")
    test_names = _filename_map(test_refs, test_ids, "Official test references")
    kb_names = _filename_map(master, kb_ids, "Official KB master")

    caption_groups = _read_json(phase1_root / "processed" / "kb_captions.json")
    if len(caption_groups) != len(kb_ids):
        raise ValueError("Official KB captions must have one group per KB image")
    captions = build_caption_rows(master, caption_groups)
    validate_text_caption_records(
        np.asarray([row["caption_id"] for row in captions], dtype=np.int64),
        np.asarray([row["image_id"] for row in captions], dtype=np.int64),
        captions,
    )

    from kb_artifacts import read_metadata

    kb_metadata = read_metadata(phase1_root / "metadata" / "kb_metadata.json")
    if set(kb_metadata) != set(kb_ids):
        raise ValueError("Official KB metadata does not cover the exact KB ID set")
    metadata_splits = (
        ("metadata/val_objects_gt.json", set(val_ids)),
        ("metadata/test1000_objects_gt.json", set(test_ids)),
        ("metadata/detected_kb.json", set(kb_ids)),
        ("metadata/detected_val.json", set(val_ids)),
        ("metadata/detected_test1000.json", set(test_ids)),
    )
    for relative_path, expected_ids in metadata_splits:
        image_map = _read_json(phase1_root / relative_path).get("images")
        if not isinstance(image_map, dict) or set(map(int, image_map)) != expected_ids:
            raise ValueError(
                f"{relative_path} does not cover its exact official split IDs"
            )

    return {
        "kb_ids": kb_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "kb_names": kb_names,
        "val_names": val_names,
        "test_names": test_names,
        "captions": captions,
        "metadata_path": phase1_root / "metadata" / "kb_metadata.json",
        "phase1_root": phase1_root,
    }


def _image_records(
    ids: Sequence[int],
    filenames: dict[int, str],
    image_root: Path,
    split: str,
) -> list[dict[str, Any]]:
    return [
        {
            "split": split,
            "image_id": int(image_id),
            "file_name": filenames[int(image_id)],
            "path": image_root / filenames[int(image_id)],
        }
        for image_id in ids
    ]


def preflight_images(
    records: Sequence[dict[str, Any]],
    *,
    verify_images: bool = True,
) -> tuple[list[dict[str, Any]], list[Path]]:
    available: list[dict[str, Any]] = []
    missing: list[Path] = []
    invalid: list[Path] = []
    for row in records:
        path = Path(row["path"])
        if not path.is_file():
            missing.append(path)
            continue
        if verify_images:
            try:
                with Image.open(path) as image:
                    image.verify()
            except (OSError, ValueError, SyntaxError):
                invalid.append(path)
                continue
        stat = path.stat()
        available.append(
            {
                "split": row["split"],
                "image_id": int(row["image_id"]),
                "file_name": row["file_name"],
                "source": str(path.resolve()),
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "sha256": _sha256_file(path),
            }
        )
    if invalid:
        raise ValueError(
            f"Found {len(invalid)} unreadable COCO images; first: {invalid[0]}"
        )
    return available, missing


def _normalize(vectors: np.ndarray) -> np.ndarray:
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Encoder output must be a finite rank-2 matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise ValueError("Encoder produced a zero embedding")
    return values / norms


def validate_vectors(path: Path, expected_rows: int) -> np.ndarray:
    vectors = np.load(path, mmap_mode="r", allow_pickle=False)
    if vectors.shape != (expected_rows, DIMENSION):
        raise ValueError(
            f"{path} must have shape ({expected_rows}, {DIMENSION}); "
            f"got {vectors.shape}"
        )
    if vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError(f"{path} must contain finite float32 values")
    max_error = float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1.0)))
    if max_error > 1e-3:
        raise ValueError(
            f"{path} must be L2-normalized; max norm error is {max_error:.6g}"
        )
    return vectors


def _atomic_no_replace(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    try:
        os.link(source, destination)
    except FileExistsError:
        raise FileExistsError(f"Refusing to overwrite {destination}") from None
    except OSError:
        created = False
        try:
            with destination.open("xb") as target, source.open("rb") as origin:
                created = True
                shutil.copyfileobj(origin, target)
        except BaseException:
            if created and destination.exists():
                destination.unlink()
            raise
    source.unlink()


def _write_or_validate_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = np.load(path, allow_pickle=False)
        if (
            existing.shape != values.shape
            or existing.dtype != values.dtype
            or not np.array_equal(existing, values)
        ):
            raise FileExistsError(
                f"Existing official sidecar differs; refusing to overwrite {path}"
            )
        return
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with temporary.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        _atomic_no_replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_or_validate_bytes(path: Path, contents: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != contents:
            raise FileExistsError(
                f"Existing official source-derived file differs; refusing to "
                f"overwrite {path}"
            )
        return
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        temporary.write_bytes(contents)
        _atomic_no_replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _caption_jsonl_bytes(rows: Sequence[dict]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in rows
    ).encode("utf-8")


def _preprocess_image(path: Path, *, max_side: int, jpeg_quality: int) -> Image.Image:
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    width, height = image.size
    if max(width, height) > max_side:
        scale = max_side / max(width, height)
        image = image.resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.LANCZOS,
        )
    buffer = io.BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=jpeg_quality,
        subsampling=0,
    )
    buffer.seek(0)
    with Image.open(buffer) as normalized:
        return normalized.convert("RGB")


class SiglipEncoder:
    def __init__(self, *, local_files_only: bool = False) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(
            MODEL_NAME,
            local_files_only=local_files_only,
        ).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(
            MODEL_NAME,
            local_files_only=local_files_only,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME,
            local_files_only=local_files_only,
        )

    @staticmethod
    def _features(output: Any) -> Any:
        if hasattr(output, "float"):
            return output
        if getattr(output, "pooler_output", None) is not None:
            return output.pooler_output
        if isinstance(output, (tuple, list)):
            return output[0]
        return output.last_hidden_state[:, 0]

    def encode_images(
        self,
        paths: Sequence[Path],
        *,
        max_side: int,
        jpeg_quality: int,
    ) -> np.ndarray:
        images = [
            _preprocess_image(
                path,
                max_side=max_side,
                jpeg_quality=jpeg_quality,
            )
            for path in paths
        ]
        inputs = self.processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with self.torch.inference_mode():
            output = self.model.get_image_features(pixel_values=pixel_values)
        return _normalize(self._features(output).float().cpu().numpy())

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        inputs = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=64,
        ).to(self.device)
        with self.torch.inference_mode():
            output = self.model.get_text_features(**inputs)
        return _normalize(self._features(output).float().cpu().numpy())


def _matrix_identity(
    *,
    run_fingerprint: str,
    name: str,
    rows: int,
    ids: Sequence[int],
    row_source_fingerprint: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "model": MODEL_NAME,
        "dimension": DIMENSION,
        "artifact": name,
        "rows": rows,
        "ordered_ids_sha256": _sha256_json(list(map(int, ids))),
        "row_source_fingerprint": row_source_fingerprint,
        "run_fingerprint": run_fingerprint,
    }


def write_resumable_matrix(
    target: Path,
    *,
    row_count: int,
    ids: Sequence[int],
    row_sources: Sequence[Any],
    identity: dict[str, Any],
    batch_size: int,
    encode_batch: Callable[[Sequence[Any]], np.ndarray],
    manifest: dict[str, Any],
    manifest_path: Path,
) -> np.ndarray:
    if len(ids) != row_count or len(row_sources) != row_count:
        raise ValueError("IDs, row sources, and expected matrix rows must align")
    target.parent.mkdir(parents=True, exist_ok=True)
    state_path = target.with_name(f".{target.name}.state.json")
    partial_path = target.with_name(f".{target.stem}.partial.npy")
    artifact_key = str(target.relative_to(manifest_path.parent))
    recorded = manifest.setdefault("outputs", {}).get(artifact_key)

    if target.exists():
        vectors = validate_vectors(target, row_count)
        if isinstance(recorded, dict) and recorded.get("sha256"):
            if (
                recorded.get("ordered_ids_sha256")
                != identity["ordered_ids_sha256"]
                or recorded.get("row_source_fingerprint")
                != identity["row_source_fingerprint"]
            ):
                raise ValueError(f"Existing matrix row mapping differs: {target}")
            if _sha256_file(target) != recorded["sha256"]:
                raise ValueError(
                    f"Existing matrix checksum does not match manifest: {target}"
                )
            if state_path.exists():
                state = _read_json(state_path)
                if state.get("identity") != identity:
                    raise ValueError(
                        f"Unexpected resume state exists beside {target}"
                    )
                state_path.unlink()
            return vectors
        if (
            state_path.is_file()
            and not partial_path.exists()
            and _read_json(state_path).get("identity") == identity
            and int(_read_json(state_path).get("next_row", -1)) == row_count
        ):
            manifest["outputs"][artifact_key] = {
                "sha256": _sha256_file(target),
                "shape": list(vectors.shape),
                "dtype": str(vectors.dtype),
                "ordered_ids_sha256": identity["ordered_ids_sha256"],
                "row_source_fingerprint": identity["row_source_fingerprint"],
            }
            _atomic_replace_json(manifest_path, manifest)
            state_path.unlink()
            return vectors
        raise FileExistsError(
            f"Existing matrix has no matching completed pipeline record; "
            f"refusing to reuse or overwrite {target}"
        )

    if state_path.exists() != partial_path.exists():
        raise FileExistsError(
            f"Incomplete resume state for {target}; preserve it for inspection"
        )
    if state_path.exists():
        state = _read_json(state_path)
        if state.get("identity") != identity:
            raise ValueError(
                f"Resume inputs changed for {target}; refusing to reuse partial rows"
            )
        next_row = int(state.get("next_row", -1))
        if not 0 <= next_row <= row_count:
            raise ValueError(f"Invalid resume cursor in {state_path}")
        vectors = np.load(partial_path, mmap_mode="r+", allow_pickle=False)
        if vectors.shape != (row_count, DIMENSION) or vectors.dtype != np.float32:
            raise ValueError(f"Partial matrix has an unexpected shape or dtype: {partial_path}")
        vectors.flush()
    else:
        if partial_path.exists():
            raise FileExistsError(f"Partial matrix has no resume state: {partial_path}")
        vectors = np.lib.format.open_memmap(
            partial_path,
            mode="w+",
            dtype=np.float32,
            shape=(row_count, DIMENSION),
        )
        next_row = 0
        state = {"identity": identity, "next_row": 0}
        _atomic_json(state_path, state)

    while next_row < row_count:
        end = min(row_count, next_row + batch_size)
        batch = _normalize(encode_batch(row_sources[next_row:end]))
        if batch.shape != (end - next_row, DIMENSION):
            raise ValueError(
                f"Encoder returned {batch.shape}; expected "
                f"({end - next_row}, {DIMENSION})"
            )
        vectors[next_row:end] = batch
        vectors.flush()
        next_row = end
        state["next_row"] = next_row
        _atomic_replace_json(state_path, state)
        print(f"{target.name}: encoded {next_row:,}/{row_count:,} rows", flush=True)

    max_error = float(np.max(np.abs(np.linalg.norm(vectors, axis=1) - 1.0)))
    if not np.isfinite(vectors).all() or max_error > 1e-3:
        raise ValueError(
            f"Generated matrix is invalid: finite={np.isfinite(vectors).all()}, "
            f"maximum norm error={max_error:.6g}"
        )
    vectors.flush()
    del vectors
    _atomic_no_replace(partial_path, target)
    completed = np.load(target, mmap_mode="r", allow_pickle=False)
    manifest["outputs"][artifact_key] = {
        "sha256": _sha256_file(target),
        "shape": list(completed.shape),
        "dtype": str(completed.dtype),
        "ordered_ids_sha256": identity["ordered_ids_sha256"],
        "row_source_fingerprint": identity["row_source_fingerprint"],
    }
    _atomic_replace_json(manifest_path, manifest)
    state_path.unlink()
    return completed


def _ensure_index(
    path: Path,
    vectors: np.ndarray,
    *,
    manifest: dict[str, Any],
    manifest_path: Path,
    faiss_module: Any,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    key = str(path.relative_to(manifest_path.parent))
    if path.exists():
        validate_faiss_index(path, vectors, faiss_module=faiss_module)
        manifest.setdefault("outputs", {})[key] = {
            "sha256": _sha256_file(path),
            "shape": [int(vectors.shape[0]), int(vectors.shape[1])],
            "type": "IndexFlatIP",
        }
        _atomic_replace_json(manifest_path, manifest)
        return
    index = faiss_module.IndexFlatIP(int(vectors.shape[1]))
    index.add(np.ascontiguousarray(vectors, dtype=np.float32))
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        faiss_module.write_index(index, str(temporary))
        _atomic_no_replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    validate_faiss_index(path, vectors, faiss_module=faiss_module)
    manifest.setdefault("outputs", {})[key] = {
        "sha256": _sha256_file(path),
        "shape": [int(vectors.shape[0]), int(vectors.shape[1])],
        "type": "IndexFlatIP",
    }
    _atomic_replace_json(manifest_path, manifest)


def _output_locations(output_root: Path) -> dict[str, Path]:
    embedding_dir = output_root / "embeddings" / "siglip-b16"
    return {
        "embedding_dir": embedding_dir,
        "kb_img": embedding_dir / "kb_img.npy",
        "kb_ids": embedding_dir / "kb_img_ids.npy",
        "kb_txt": embedding_dir / "kb_txt.npy",
        "caption_ids": embedding_dir / "kb_txt_caption_ids.npy",
        "caption_image_ids": embedding_dir / "kb_txt_image_ids.npy",
        "val_img": embedding_dir / "val_img.npy",
        "val_ids": embedding_dir / "ids_val.npy",
        "test_img": embedding_dir / "test_1000_img.npy",
        "test_ids": embedding_dir / "ids_test_1000.npy",
        "captions": output_root / "tables" / "kb_captions.jsonl",
        "metadata": output_root / "metadata" / "kb_metadata.json",
        "image_index": output_root / "index" / "kb_img.index",
        "text_index": output_root / "index" / "kb_txt.index",
        "manifest": output_root / "manifest.json",
    }


def _save_source_file(path: Path, source: Path) -> None:
    data = source.read_bytes()
    _write_or_validate_bytes(path, data)


def run_generation(args: argparse.Namespace) -> None:
    phase1_root = args.phase1_root.resolve()
    official = load_official_inputs(phase1_root)
    cfg = load_config()
    train_root = args.train_image_dir.resolve()
    val_root = args.val_image_dir.resolve()
    image_records = (
        _image_records(official["kb_ids"], official["kb_names"], train_root, "kb")
        + _image_records(official["val_ids"], official["val_names"], train_root, "val")
        + _image_records(
            official["test_ids"],
            official["test_names"],
            val_root,
            "test_1000",
        )
    )
    file_records, missing = preflight_images(image_records)
    if missing:
        per_split: dict[str, int] = {}
        missing_set = {str(path) for path in missing}
        for row in image_records:
            if str(row["path"]) in missing_set:
                per_split[row["split"]] = per_split.get(row["split"], 0) + 1
        summary = ", ".join(f"{key}={value}" for key, value in sorted(per_split.items()))
        examples = "\n".join(f"  {path}" for path in missing[:10])
        raise FileNotFoundError(
            f"COCO image preflight failed: {len(missing)} of "
            f"{len(image_records)} required files are missing ({summary}).\n"
            f"Expected directories:\n  {train_root}\n  {val_root}\n"
            f"Missing examples:\n{examples}"
        )

    file_records_by_split = {
        split: [row for row in file_records if row["split"] == split]
        for split in ("kb", "val", "test_1000")
    }
    captions = official["captions"]
    if args.preflight_only:
        print(
            "Preflight passed: "
            f"KB={len(official['kb_ids']):,}, captions={len(captions):,}, "
            f"test={len(official['test_ids']):,}, "
            f"validation={len(official['val_ids']):,}"
        )
        print("Preflight-only requested; no artifacts or model were created.")
        return

    source_identity = {
        "phase1_root": str(phase1_root),
        "model": MODEL_NAME,
        "dimension": DIMENSION,
        "image_preprocessing": {
            "max_side": int(cfg["image"]["max_side"]),
            "jpeg_quality": int(cfg["image"]["jpeg_quality"]),
            "exif_transpose": True,
            "color_mode": "RGB",
        },
        "text_preprocessing": {
            "source_field": "caption_raw",
            "padding": "max_length",
            "truncation": True,
            "max_length": 64,
        },
        "official_ids": {
            name: _sha256_json(official[f"{name}_ids"])
            for name in ("kb", "val", "test")
        },
        "image_files": file_records,
        "caption_rows_sha256": _sha256_json(captions),
    }
    run_fingerprint = _sha256_json(source_identity)

    output_root = args.output_root.resolve()
    protected = [
        ROOT / "artifacts" / "embeddings" / "siglip-b16",
        ROOT / "experiments",
    ]
    for protected_path in protected:
        try:
            output_root.relative_to(protected_path.resolve())
        except ValueError:
            continue
        raise ValueError(
            f"Official output must not be placed inside protected path "
            f"{protected_path}"
        )
    try:
        protected_artifacts = (ROOT / "artifacts").resolve()
        protected_artifacts.relative_to(output_root)
    except ValueError:
        pass
    else:
        raise ValueError("Output root must not replace or contain the existing artifacts root")

    locations = _output_locations(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = locations["manifest"]
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        if manifest.get("run_fingerprint") != run_fingerprint:
            raise ValueError(
                f"Existing official output belongs to different inputs/configuration: "
                f"{manifest_path}"
            )
    else:
        existing = list(output_root.iterdir())
        if existing:
            raise FileExistsError(
                f"Output root is non-empty but has no pipeline manifest; refusing "
                f"to reuse or overwrite it: {output_root}"
            )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "in_progress",
            "model": MODEL_NAME,
            "dimension": DIMENSION,
            "run_fingerprint": run_fingerprint,
            "source_identity": source_identity,
            "outputs": {},
        }
        _atomic_json(manifest_path, manifest)

    ids = {
        "kb": np.asarray(official["kb_ids"], dtype=np.int64),
        "val": np.asarray(official["val_ids"], dtype=np.int64),
        "test": np.asarray(official["test_ids"], dtype=np.int64),
    }
    _write_or_validate_npy(locations["kb_ids"], ids["kb"])
    _write_or_validate_npy(locations["val_ids"], ids["val"])
    _write_or_validate_npy(locations["test_ids"], ids["test"])
    caption_ids = np.asarray(
        [row["caption_id"] for row in captions],
        dtype=np.int64,
    )
    caption_image_ids = np.asarray(
        [row["image_id"] for row in captions],
        dtype=np.int64,
    )
    _write_or_validate_npy(locations["caption_ids"], caption_ids)
    _write_or_validate_npy(locations["caption_image_ids"], caption_image_ids)
    _write_or_validate_bytes(locations["captions"], _caption_jsonl_bytes(captions))
    _save_source_file(locations["metadata"], official["metadata_path"])

    manifest["outputs"].update(
        {
            str(path.relative_to(output_root)): {
                "sha256": _sha256_file(path),
                "shape": list(np.load(path, mmap_mode="r").shape),
                "dtype": str(np.load(path, mmap_mode="r").dtype),
            }
            for path in (
                locations["kb_ids"],
                locations["val_ids"],
                locations["test_ids"],
                locations["caption_ids"],
                locations["caption_image_ids"],
            )
        }
    )
    manifest["outputs"][str(locations["captions"].relative_to(output_root))] = {
        "sha256": _sha256_file(locations["captions"]),
        "rows": len(captions),
    }
    manifest["outputs"][str(locations["metadata"].relative_to(output_root))] = {
        "sha256": _sha256_file(locations["metadata"]),
        "rows": 10_000,
    }
    _atomic_replace_json(manifest_path, manifest)

    print(
        "Preflight passed: "
        f"KB={len(ids['kb']):,}, captions={len(captions):,}, "
        f"test={len(ids['test']):,}, validation={len(ids['val']):,}"
    )
    print(f"Output root: {output_root}")

    encoder = SiglipEncoder(local_files_only=args.local_files_only)
    max_side = int(cfg["image"]["max_side"])
    jpeg_quality = int(cfg["image"]["jpeg_quality"])
    image_specs = (
        ("kb", locations["kb_img"], ids["kb"], file_records_by_split["kb"]),
        ("val", locations["val_img"], ids["val"], file_records_by_split["val"]),
        (
            "test_1000",
            locations["test_img"],
            ids["test"],
            file_records_by_split["test_1000"],
        ),
    )
    for split, target, split_ids, rows in image_specs:
        if [int(row["image_id"]) for row in rows] != list(map(int, split_ids)):
            raise ValueError(f"{split} image paths do not follow the official ID order")
        paths = [Path(row["source"]) for row in rows]
        identity = _matrix_identity(
            run_fingerprint=run_fingerprint,
            name=target.name,
            rows=len(split_ids),
            ids=split_ids,
            row_source_fingerprint=_sha256_json(rows),
        )
        write_resumable_matrix(
            target,
            row_count=len(split_ids),
            ids=split_ids,
            row_sources=paths,
            identity=identity,
            batch_size=args.image_batch_size,
            encode_batch=lambda batch_paths: encoder.encode_images(
                batch_paths,
                max_side=max_side,
                jpeg_quality=jpeg_quality,
            ),
            manifest=manifest,
            manifest_path=manifest_path,
        )
        ids_path = locations["kb_ids"] if split == "kb" else (
            locations["val_ids"] if split == "val" else locations["test_ids"]
        )
        if not np.array_equal(np.load(ids_path), split_ids):
            raise ValueError(f"{split} ID sidecar does not match vector row order")
        print(f"Generated/validated {split} image vectors: {len(split_ids):,}")

    text_identity = _matrix_identity(
        run_fingerprint=run_fingerprint,
        name=locations["kb_txt"].name,
        rows=len(captions),
        ids=caption_ids,
        row_source_fingerprint=_sha256_json(captions),
    )
    text_vectors = write_resumable_matrix(
        locations["kb_txt"],
        row_count=len(captions),
        ids=caption_ids,
        row_sources=[row["caption_raw"] for row in captions],
        identity=text_identity,
        batch_size=args.text_batch_size,
        encode_batch=encoder.encode_texts,
        manifest=manifest,
        manifest_path=manifest_path,
    )
    validate_text_caption_records(caption_ids, caption_image_ids, captions)

    import faiss

    image_vectors = validate_vectors(locations["kb_img"], len(ids["kb"]))
    if not np.array_equal(np.load(locations["kb_ids"]), ids["kb"]):
        raise ValueError("KB image IDs no longer match the official vector row order")
    _ensure_index(
        locations["image_index"],
        image_vectors,
        manifest=manifest,
        manifest_path=manifest_path,
        faiss_module=faiss,
    )
    _ensure_index(
        locations["text_index"],
        text_vectors,
        manifest=manifest,
        manifest_path=manifest_path,
        faiss_module=faiss,
    )
    manifest["status"] = "complete"
    _atomic_replace_json(manifest_path, manifest)
    print("All official SigLIP artifacts generated and validated.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate SigLIP-B/16 artifacts from the official Phase 1 inputs."
    )
    parser.add_argument(
        "--phase1-root",
        type=Path,
        default=ROOT.parent / "_official_phase1_extract" / "Phase 1 livrable",
    )
    parser.add_argument(
        "--train-image-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "images" / "train2017",
        help="COCO train2017 directory containing the official KB and validation JPEGs",
    )
    parser.add_argument(
        "--val-image-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "images" / "val2017",
        help="COCO val2017 directory containing the official test JPEGs",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "artifacts" / "official_siglip",
        help="Separate artifact root; must not point at the current release",
    )
    parser.add_argument("--image-batch-size", type=int, default=16)
    parser.add_argument("--text-batch-size", type=int, default=64)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate all source images and report paths without creating artifacts",
    )
    args = parser.parse_args()
    if args.image_batch_size < 1 or args.text_batch_size < 1:
        parser.error("batch sizes must be positive integers")
    run_generation(args)


if __name__ == "__main__":
    main()
