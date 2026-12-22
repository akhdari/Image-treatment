from __future__ import annotations

import io
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts.download_official_coco_images import (
    DownloadItem,
    DownloadResult,
    build_download_items,
    download_one,
    is_valid_jpeg,
    run_download,
    validate_splits,
)


def jpeg_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 12), (20, 40, 60)).save(buffer, format="JPEG")
    return buffer.getvalue()


class FakeSocket:
    def __init__(self) -> None:
        self.timeouts: list[float] = []

    def settimeout(self, value: float) -> None:
        self.timeouts.append(value)


class FakeResponse:
    status = 200
    reason = "OK"

    def __init__(
        self,
        body: bytes,
        *,
        content_length: str | None = None,
        interrupt_after_first_chunk: bool = False,
        status: int = 200,
    ) -> None:
        self.body = body
        self.status = status
        self.offset = 0
        self.interrupt_after_first_chunk = interrupt_after_first_chunk
        self.read_count = 0
        self.headers = (
            {"Content-Length": content_length}
            if content_length is not None
            else {"Content-Length": str(len(body))}
        )

    def getheader(self, name: str) -> str | None:
        return self.headers.get(name)

    def read(self, size: int) -> bytes:
        self.read_count += 1
        if self.interrupt_after_first_chunk and self.read_count > 1:
            raise socket.timeout("simulated interrupted response")
        if self.offset >= len(self.body):
            return b""
        block = self.body[self.offset : self.offset + size]
        self.offset += len(block)
        return block


class FakeConnection:
    def __init__(
        self,
        response: FakeResponse | None = None,
        *,
        getresponse_error: Exception | None = None,
        timeout: float,
    ) -> None:
        self.response = response
        self.getresponse_error = getresponse_error
        self.timeout = timeout
        self.sock: FakeSocket | None = None
        self.request_args: tuple | None = None
        self.closed = False

    def connect(self) -> None:
        self.sock = FakeSocket()

    def request(self, method: str, path: str, headers: dict) -> None:
        self.request_args = (method, path, headers)

    def getresponse(self) -> FakeResponse:
        if self.getresponse_error is not None:
            raise self.getresponse_error
        assert self.response is not None
        return self.response

    def close(self) -> None:
        self.closed = True


class OfficialCocoDownloaderTests(unittest.TestCase):
    def make_item(self, root: Path, image_id: int = 74) -> DownloadItem:
        file_name = f"{image_id:012d}.jpg"
        return DownloadItem(
            split="train2017",
            image_id=image_id,
            file_name=file_name,
            url=(
                f"https://s3.us-east-1.amazonaws.com/"
                f"images.cocodataset.org/train2017/{file_name}"
            ),
            destination=root / file_name,
        )

    def test_successful_download_uses_official_url_and_verified_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            item = self.make_item(Path(directory))
            connection = FakeConnection(FakeResponse(jpeg_bytes()), timeout=3.0)
            sleeps: list[float] = []

            with patch(
                "scripts.download_official_coco_images.http.client.HTTPSConnection",
                return_value=connection,
            ) as factory:
                result = download_one(
                    item,
                    retries=0,
                    connect_timeout=3,
                    read_timeout=9,
                    sleep=sleeps.append,
                )

            self.assertEqual(result.status, "downloaded")
            self.assertEqual(result.image_id, 74)
            self.assertTrue(is_valid_jpeg(item.destination))
            self.assertEqual(
                connection.request_args[0:2],
                ("GET", "/images.cocodataset.org/train2017/000000000074.jpg"),
            )
            self.assertEqual(
                factory.call_args.args[0],
                "s3.us-east-1.amazonaws.com",
            )
            self.assertEqual(connection.timeout, 3)
            self.assertEqual(connection.sock.timeouts, [9])
            factory.assert_called_once()
            self.assertEqual(sleeps, [])

    def test_retries_temporary_timeout_with_exponential_backoff(self):
        with tempfile.TemporaryDirectory() as directory:
            item = self.make_item(Path(directory))
            first = FakeConnection(
                getresponse_error=socket.timeout("temporary timeout"),
                timeout=1,
            )
            second = FakeConnection(FakeResponse(jpeg_bytes()), timeout=1)
            sleeps: list[float] = []

            with patch(
                "scripts.download_official_coco_images.http.client.HTTPSConnection",
                side_effect=[first, second],
            ) as factory:
                result = download_one(
                    item,
                    retries=1,
                    backoff_seconds=0.25,
                    sleep=sleeps.append,
                )

            self.assertEqual(result.status, "downloaded")
            self.assertEqual(result.attempts, 2)
            self.assertEqual(sleeps, [0.25])
            self.assertEqual(factory.call_count, 2)

    def test_exhausted_timeout_reports_failure_and_leaves_no_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            item = self.make_item(Path(directory))
            connections = [
                FakeConnection(
                    getresponse_error=socket.timeout("read timeout"),
                    timeout=1,
                )
                for _ in range(2)
            ]

            with patch(
                "scripts.download_official_coco_images.http.client.HTTPSConnection",
                side_effect=connections,
            ):
                result = download_one(item, retries=1, sleep=lambda _: None)

            self.assertEqual(result.status, "failed")
            self.assertEqual(result.attempts, 2)
            self.assertFalse(item.destination.exists())
            self.assertEqual(list(item.destination.parent.iterdir()), [])

    def test_html_response_is_rejected_as_invalid_jpeg(self):
        with tempfile.TemporaryDirectory() as directory:
            item = self.make_item(Path(directory))
            connection = FakeConnection(
                FakeResponse(b"<html>not an image</html>"),
                timeout=1,
            )

            with patch(
                "scripts.download_official_coco_images.http.client.HTTPSConnection",
                return_value=connection,
            ):
                result = download_one(item, retries=0)

            self.assertEqual(result.status, "invalid")
            self.assertIn("Invalid JPEG", result.error)
            self.assertFalse(item.destination.exists())
            self.assertEqual(list(item.destination.parent.iterdir()), [])

    def test_existing_valid_jpeg_is_skipped_without_http_request(self):
        with tempfile.TemporaryDirectory() as directory:
            item = self.make_item(Path(directory))
            item.destination.write_bytes(jpeg_bytes())

            with patch(
                "scripts.download_official_coco_images.http.client.HTTPSConnection"
            ) as factory:
                result = download_one(item)

            self.assertEqual(result.status, "skipped")
            factory.assert_not_called()
            self.assertTrue(is_valid_jpeg(item.destination))

    def test_interrupted_response_never_publishes_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            item = self.make_item(Path(directory))
            response = FakeResponse(
                jpeg_bytes(),
                interrupt_after_first_chunk=True,
            )
            connection = FakeConnection(response, timeout=1)

            with patch(
                "scripts.download_official_coco_images.http.client.HTTPSConnection",
                return_value=connection,
            ):
                result = download_one(item, retries=0)

            self.assertEqual(result.status, "failed")
            self.assertFalse(item.destination.exists())
            self.assertEqual(list(item.destination.parent.iterdir()), [])

    def test_non_success_http_status_is_rejected_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            item = self.make_item(Path(directory))
            response = FakeResponse(b"not found", status=404)
            connection = FakeConnection(response, timeout=1)

            with patch(
                "scripts.download_official_coco_images.http.client.HTTPSConnection",
                return_value=connection,
            ) as factory:
                result = download_one(item, retries=3)

            self.assertEqual(result.status, "failed")
            self.assertEqual(result.attempts, 1)
            self.assertIn("HTTP 404", result.error)
            factory.assert_called_once()

    def test_retry_failed_only_retries_previous_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            failed_item = self.make_item(root, 74)
            other_item = self.make_item(root, 113)
            prior_failures = {failed_item.key}

            with patch(
                "scripts.download_official_coco_images.download_one",
                side_effect=lambda item, **kwargs: DownloadResult(
                    item.split,
                    item.image_id,
                    item.file_name,
                    "downloaded",
                    attempts=1,
                ),
            ) as download:
                results = run_download(
                    [failed_item, other_item],
                    workers=1,
                    retries=0,
                    connect_timeout=1,
                    read_timeout=1,
                    retry_failed=True,
                    prior_failures=prior_failures,
                )

            self.assertEqual(download.call_count, 1)
            download.assert_called_once_with(
                failed_item,
                retries=0,
                connect_timeout=1,
                read_timeout=1,
                backoff_seconds=0.5,
            )
            self.assertEqual(
                {result.image_id: result.status for result in results},
                {74: "downloaded", 113: "not_attempted"},
            )

    def test_official_splits_map_to_the_correct_source_and_destination(self):
        validate_splits(
            [74, 113],
            [133],
            [632],
            expected_counts=(2, 1, 1),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = build_download_items(
                {"kb": [74, 113], "val": [133], "test": [632]},
                train_image_dir=root / "train2017",
                val_image_dir=root / "val2017",
            )

        by_id = {item.image_id: item for item in items}
        self.assertEqual(by_id[74].split, "train2017")
        self.assertEqual(by_id[133].destination.parent.name, "train2017")
        self.assertEqual(by_id[632].split, "val2017")
        self.assertEqual(by_id[632].destination.parent.name, "val2017")
        self.assertEqual(
            by_id[632].url,
            "https://s3.us-east-1.amazonaws.com/"
            "images.cocodataset.org/val2017/000000000632.jpg",
        )

    def test_generated_urls_use_regional_s3_hostname_and_bucket_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = build_download_items(
                {"kb": [74], "val": [133], "test": [632]},
                train_image_dir=root / "train2017",
                val_image_dir=root / "val2017",
            )

        self.assertEqual(
            [item.url for item in items],
            [
                "https://s3.us-east-1.amazonaws.com/"
                "images.cocodataset.org/train2017/000000000074.jpg",
                "https://s3.us-east-1.amazonaws.com/"
                "images.cocodataset.org/train2017/000000000133.jpg",
                "https://s3.us-east-1.amazonaws.com/"
                "images.cocodataset.org/val2017/000000000632.jpg",
            ],
        )

    def test_duplicate_ids_and_overlapping_splits_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "KB IDs contain duplicates"):
            validate_splits(
                [74, 74],
                [113],
                [632],
                expected_counts=(2, 1, 1),
            )
        with self.assertRaisesRegex(ValueError, "KB/test splits overlap"):
            validate_splits(
                [74, 113],
                [133],
                [113],
                expected_counts=(2, 1, 1),
            )


if __name__ == "__main__":
    unittest.main()
