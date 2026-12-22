from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import socket
import ssl
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
PHASE1_ROOT = ROOT.parent / "_official_phase1_extract" / "Phase 1 livrable"
COCO_HOST = "s3.us-east-1.amazonaws.com"
COCO_BUCKET = "images.cocodataset.org"
CONNECT_TIMEOUT_SECONDS = 10.0
READ_TIMEOUT_SECONDS = 30.0
DEFAULT_WORKERS = 8
DEFAULT_RETRIES = 3
DEFAULT_BACKOFF_SECONDS = 0.5
CHUNK_SIZE = 64 * 1024


class DownloadError(Exception):
    pass


class InvalidJPEGError(DownloadError):
    pass


class HTTPStatusError(DownloadError):
    def __init__(self, status: int, reason: str) -> None:
        super().__init__(f"HTTP {status}: {reason}")
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.status in (408, 429) or self.status >= 500


@dataclass(frozen=True)
class DownloadItem:
    split: str
    image_id: int
    file_name: str
    url: str
    destination: Path

    @property
    def key(self) -> tuple[str, int]:
        return self.split, self.image_id


@dataclass
class DownloadResult:
    split: str
    image_id: int
    file_name: str
    status: str
    attempts: int = 0
    bytes_written: int = 0
    error: str | None = None


def read_ids(path: Path) -> list[int]:
    try:
        values = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read official ID file {path}: {exc}") from exc
    if not isinstance(values, list) or any(
        isinstance(value, bool) or not isinstance(value, int) or value <= 0
        for value in values
    ):
        raise ValueError(f"{path} must contain a JSON list of positive integer IDs")
    return values


def validate_splits(
    kb_ids: Sequence[int],
    val_ids: Sequence[int],
    test_ids: Sequence[int],
    *,
    expected_counts: tuple[int, int, int] = (10_000, 100, 1_000),
) -> None:
    split_values = (
        ("KB", kb_ids, expected_counts[0]),
        ("validation", val_ids, expected_counts[1]),
        ("test", test_ids, expected_counts[2]),
    )
    for label, values, expected in split_values:
        if len(values) != expected:
            raise ValueError(
                f"Official {label} IDs must contain {expected:,} rows; "
                f"found {len(values):,}"
            )
        if len(set(values)) != len(values):
            raise ValueError(f"Official {label} IDs contain duplicates")

    overlaps = (
        ("KB/validation", set(kb_ids) & set(val_ids)),
        ("KB/test", set(kb_ids) & set(test_ids)),
        ("validation/test", set(val_ids) & set(test_ids)),
    )
    for label, overlap in overlaps:
        if overlap:
            examples = sorted(overlap)[:5]
            raise ValueError(
                f"Official {label} splits overlap by {len(overlap)} IDs; "
                f"examples: {examples}"
            )


def load_official_splits(phase1_root: Path = PHASE1_ROOT) -> dict[str, list[int]]:
    kb_ids = read_ids(phase1_root / "splits" / "kb_train_ids.json")
    val_ids = read_ids(phase1_root / "splits" / "val_ids.json")
    test_ids = read_ids(phase1_root / "splits" / "test_ids_1000.json")
    validate_splits(kb_ids, val_ids, test_ids)
    return {"kb": kb_ids, "val": val_ids, "test": test_ids}


def build_download_items(
    splits: dict[str, Sequence[int]],
    *,
    train_image_dir: Path,
    val_image_dir: Path,
    limit: int | None = None,
) -> list[DownloadItem]:
    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive integer")
    records: list[DownloadItem] = []
    for label, source_split, destination in (
        ("kb", "train2017", train_image_dir),
        ("val", "train2017", train_image_dir),
        ("test", "val2017", val_image_dir),
    ):
        for raw_id in splits[label]:
            image_id = int(raw_id)
            file_name = f"{image_id:012d}.jpg"
            records.append(
                DownloadItem(
                    split=source_split,
                    image_id=image_id,
                    file_name=file_name,
                    url=(
                        f"https://{COCO_HOST}/{COCO_BUCKET}/"
                        f"{source_split}/{file_name}"
                    ),
                    destination=destination / file_name,
                )
            )
    if limit is not None:
        records = records[:limit]
    return records


def _jpeg_error(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            if image.format != "JPEG":
                return f"Expected JPEG, found {image.format or 'unknown format'}"
            image.verify()
        with Image.open(path) as image:
            image.load()
            if image.width < 1 or image.height < 1:
                return "JPEG has invalid dimensions"
    except (OSError, ValueError, SyntaxError, UnidentifiedImageError) as exc:
        return f"Invalid JPEG: {exc}"
    return None


def is_valid_jpeg(path: Path) -> bool:
    return path.is_file() and _jpeg_error(path) is None


def _stream_url(
    url: str,
    temporary_path: Path,
    *,
    connect_timeout: float,
    read_timeout: float,
) -> int:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.hostname != COCO_HOST:
        raise DownloadError(f"Refusing non-official COCO URL: {url}")
    request_path = parsed.path or "/"
    if parsed.query:
        request_path = f"{request_path}?{parsed.query}"

    connection = http.client.HTTPSConnection(
        COCO_HOST,
        timeout=connect_timeout,
        context=ssl.create_default_context(),
    )
    try:
        connection.connect()
        if connection.sock is None:
            raise DownloadError("HTTPS connection did not expose a socket")
        connection.sock.settimeout(read_timeout)
        connection.request(
            "GET",
            request_path,
            headers={
                "Accept": "image/jpeg",
                "User-Agent": "Groupe01-official-COCO-image-downloader/1.0",
            },
        )
        response = connection.getresponse()
        if response.status != 200:
            raise HTTPStatusError(response.status, response.reason)

        content_length_header = response.getheader("Content-Length")
        content_length = (
            int(content_length_header)
            if content_length_header is not None
            else None
        )
        if content_length is not None and content_length <= 0:
            raise DownloadError("HTTP response has an invalid Content-Length")

        written = 0
        with temporary_path.open("wb") as stream:
            while True:
                block = response.read(CHUNK_SIZE)
                if not block:
                    break
                stream.write(block)
                written += len(block)
            stream.flush()
            os.fsync(stream.fileno())
        if content_length is not None and written != content_length:
            raise DownloadError(
                f"Incomplete HTTP body: expected {content_length} bytes, got {written}"
            )
        return written
    finally:
        connection.close()


def _publish_verified_file(temporary_path: Path, destination: Path) -> str:
    if is_valid_jpeg(destination):
        return "skipped"
    os.replace(temporary_path, destination)
    return "downloaded"


def download_one(
    item: DownloadItem,
    *,
    retries: int = DEFAULT_RETRIES,
    connect_timeout: float = CONNECT_TIMEOUT_SECONDS,
    read_timeout: float = READ_TIMEOUT_SECONDS,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> DownloadResult:
    if item.file_name != f"{item.image_id:012d}.jpg":
        raise ValueError(f"Filename does not match requested ID: {item.file_name}")
    if item.split not in ("train2017", "val2017"):
        raise ValueError(f"Unsupported COCO split: {item.split}")
    expected_url = (
        f"https://{COCO_HOST}/{COCO_BUCKET}/{item.split}/{item.file_name}"
    )
    if item.url != expected_url:
        raise ValueError(f"URL does not match requested image: {item.url}")

    existing_error = _jpeg_error(item.destination) if item.destination.exists() else None
    if item.destination.is_file() and existing_error is None:
        return DownloadResult(
            item.split,
            item.image_id,
            item.file_name,
            "skipped",
        )

    item.destination.parent.mkdir(parents=True, exist_ok=True)
    last_error = existing_error
    invalid_response = False
    bytes_written = 0
    attempts = 0
    for attempt in range(retries + 1):
        attempts += 1
        fd, temporary_name = tempfile.mkstemp(
            dir=item.destination.parent,
            prefix=f".{item.file_name}.",
            suffix=".part",
        )
        os.close(fd)
        temporary_path = Path(temporary_name)
        try:
            bytes_written = _stream_url(
                item.url,
                temporary_path,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
            )
            jpeg_error = _jpeg_error(temporary_path)
            if jpeg_error is not None:
                invalid_response = True
                raise InvalidJPEGError(jpeg_error)
            status = _publish_verified_file(temporary_path, item.destination)
            return DownloadResult(
                item.split,
                item.image_id,
                item.file_name,
                status,
                attempts=attempts,
                bytes_written=bytes_written,
            )
        except Exception as exc:
            last_error = str(exc)
            if isinstance(exc, HTTPStatusError) and not exc.retryable:
                break
            if attempt < retries:
                sleep(backoff_seconds * (2**attempt))
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    status = "invalid" if invalid_response or existing_error is not None else "failed"
    return DownloadResult(
        item.split,
        item.image_id,
        item.file_name,
        status,
        attempts=attempts,
        bytes_written=bytes_written,
        error=last_error,
    )


def _report_key(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["split"]), int(row["image_id"])


def _previous_failure_keys(report_path: Path) -> set[tuple[str, int]]:
    if not report_path.is_file():
        return set()
    try:
        previous = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read prior download report {report_path}: {exc}") from exc
    failures: set[tuple[str, int]] = set()
    for field in ("failed", "invalid"):
        rows = previous.get(field, [])
        if not isinstance(rows, list):
            raise ValueError(f"Invalid {field} list in {report_path}")
        failures.update(_report_key(row) for row in rows)
    return failures


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def _result_row(result: DownloadResult) -> dict[str, Any]:
    return asdict(result)


def run_download(
    items: Sequence[DownloadItem],
    *,
    workers: int = DEFAULT_WORKERS,
    retries: int = DEFAULT_RETRIES,
    connect_timeout: float = CONNECT_TIMEOUT_SECONDS,
    read_timeout: float = READ_TIMEOUT_SECONDS,
    backoff_seconds: float = DEFAULT_BACKOFF_SECONDS,
    retry_failed: bool = False,
    prior_failures: set[tuple[str, int]] | None = None,
) -> list[DownloadResult]:
    if workers < 1 or retries < 0:
        raise ValueError("workers must be positive and retries cannot be negative")
    prior_failures = prior_failures or set()
    results: list[DownloadResult] = []
    pending: list[DownloadItem] = []
    for item in items:
        if is_valid_jpeg(item.destination):
            results.append(
                DownloadResult(
                    item.split,
                    item.image_id,
                    item.file_name,
                    "skipped",
                )
            )
            continue
        currently_invalid = item.destination.exists()
        if (
            retry_failed
            and prior_failures
            and item.key not in prior_failures
            and not currently_invalid
        ):
            results.append(
                DownloadResult(
                    item.split,
                    item.image_id,
                    item.file_name,
                    "not_attempted",
                    error="Not selected by --retry-failed",
                )
            )
            continue
        pending.append(item)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                download_one,
                item,
                retries=retries,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                backoff_seconds=backoff_seconds,
            )
            for item in pending
        ]
        results.extend(future.result() for future in concurrent.futures.as_completed(futures))
    results.sort(key=lambda result: (result.split, result.image_id))
    return results


def make_report(
    items: Sequence[DownloadItem],
    results: Sequence[DownloadResult],
) -> dict[str, Any]:
    result_by_key = {(result.split, result.image_id): result for result in results}
    downloaded = [
        _result_row(result) for result in results if result.status == "downloaded"
    ]
    skipped = [_result_row(result) for result in results if result.status == "skipped"]
    failed = [_result_row(result) for result in results if result.status == "failed"]
    invalid = [_result_row(result) for result in results if result.status == "invalid"]
    not_attempted = [
        _result_row(result) for result in results if result.status == "not_attempted"
    ]
    missing = []
    for item in items:
        if not is_valid_jpeg(item.destination):
            result = result_by_key.get(item.key)
            missing.append(
                {
                    "split": item.split,
                    "image_id": item.image_id,
                    "file_name": item.file_name,
                    "destination": str(item.destination),
                    "error": result.error if result else "No download result",
                }
            )
    by_split = {}
    for split in ("train2017", "val2017"):
        split_results = [result for result in results if result.split == split]
        by_split[split] = {
            "requested": sum(item.split == split for item in items),
            "downloaded": sum(result.status == "downloaded" for result in split_results),
            "skipped_valid": sum(result.status == "skipped" for result in split_results),
            "failed": sum(result.status == "failed" for result in split_results),
            "invalid": sum(result.status == "invalid" for result in split_results),
            "not_attempted": sum(
                result.status == "not_attempted" for result in split_results
            ),
            "missing": sum(
                not is_valid_jpeg(item.destination)
                for item in items
                if item.split == split
            ),
        }
    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "requested": len(items),
        "successful_downloads": downloaded,
        "skipped_valid": skipped,
        "failed": failed,
        "invalid": invalid,
        "not_attempted": not_attempted,
        "missing": missing,
        "by_split": by_split,
    }


def print_dry_run(
    items: Sequence[DownloadItem],
    *,
    retry_failed: bool = False,
    prior_failures: set[tuple[str, int]] | None = None,
) -> None:
    valid = sum(is_valid_jpeg(item.destination) for item in items)
    invalid = sum(
        item.destination.exists() and not is_valid_jpeg(item.destination)
        for item in items
    )
    missing = len(items) - valid - invalid
    candidates = missing + invalid
    prior_failures = prior_failures or set()
    if retry_failed and prior_failures:
        candidates = sum(
            (item.key in prior_failures or item.destination.exists())
            and not is_valid_jpeg(item.destination)
            for item in items
        )
    by_split = {
        split: sum(item.split == split for item in items)
        for split in ("train2017", "val2017")
    }
    print(f"Required images: {len(items):,}")
    print(f"train2017: {by_split['train2017']:,}")
    print(f"val2017: {by_split['val2017']:,}")
    print(f"Already valid (skip): {valid:,}")
    print(f"Invalid existing files (replace only after verified download): {invalid:,}")
    print(f"Estimated downloads: {candidates:,}")
    print("Estimated transfer size: unavailable without COCO per-file size metadata.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download only the professor's official COCO Phase 1 image IDs."
    )
    parser.add_argument("--phase1-root", type=Path, default=PHASE1_ROOT)
    parser.add_argument(
        "--train-image-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "images" / "train2017",
    )
    parser.add_argument(
        "--val-image-dir",
        type=Path,
        default=ROOT / "data" / "raw" / "images" / "val2017",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--connect-timeout", type=float, default=CONNECT_TIMEOUT_SECONDS)
    parser.add_argument("--read-timeout", type=float, default=READ_TIMEOUT_SECONDS)
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    parser.add_argument("--backoff-seconds", type=float, default=DEFAULT_BACKOFF_SECONDS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry only failures from the previous report (valid files are always skipped)",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.retries < 0:
        parser.error("--retries cannot be negative")
    if args.connect_timeout <= 0 or args.read_timeout <= 0:
        parser.error("timeouts must be positive")
    if args.backoff_seconds < 0:
        parser.error("--backoff-seconds cannot be negative")

    splits = load_official_splits(args.phase1_root)
    items = build_download_items(
        splits,
        train_image_dir=args.train_image_dir,
        val_image_dir=args.val_image_dir,
        limit=args.limit,
    )
    report_path = args.report or (
        args.train_image_dir.parent / "official_coco_download_report.json"
    )
    previous_failures = (
        _previous_failure_keys(report_path) if args.retry_failed else set()
    )
    if args.dry_run:
        print_dry_run(
            items,
            retry_failed=args.retry_failed,
            prior_failures=previous_failures,
        )
        return

    results = run_download(
        items,
        workers=args.workers,
        retries=args.retries,
        connect_timeout=args.connect_timeout,
        read_timeout=args.read_timeout,
        backoff_seconds=args.backoff_seconds,
        retry_failed=args.retry_failed,
        prior_failures=previous_failures,
    )
    report = make_report(items, results)
    _atomic_write_json(report_path, report)
    print(
        "Download report: "
        f"downloaded={len(report['successful_downloads']):,}, "
        f"skipped={len(report['skipped_valid']):,}, "
        f"failed={len(report['failed']):,}, "
        f"invalid={len(report['invalid']):,}, "
        f"not_attempted={len(report['not_attempted']):,}, "
        f"missing={len(report['missing']):,}"
    )
    print(f"Report saved to {report_path}")
    if report["missing"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
