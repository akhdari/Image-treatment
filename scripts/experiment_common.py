from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

from kb_artifacts import load_test_ids


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = ROOT / "experiments" / "test_1000_val2017"
EXPERIMENT_ROOT = Path(
    os.environ.get("RAG_EXPERIMENT_ROOT", DEFAULT_EXPERIMENT_ROOT)
).resolve()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def split_ids(path: Path) -> set[int]:
    data = read_json(path)
    return {int(image["image_id"]) for image in data["images"]}


def read_official_test_ids(path: Path) -> list[int]:
    return load_test_ids(path)


def sha256_ids(ids) -> str:
    payload = json.dumps(sorted(int(image_id) for image_id in ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def deterministic_sample(ids, count: int, seed: int) -> list[int]:
    ordered = sorted(int(image_id) for image_id in ids)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    return ordered[:count]

