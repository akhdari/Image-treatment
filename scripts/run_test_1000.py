from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


STAGES = [
    ("split", "scripts/build_test_1000_split.py"),
    ("prepare", "scripts/prepare_test_1000.py"),
    ("metadata", "scripts/build_test_1000_metadata.py"),
    ("embeddings", "scripts/build_test_1000_embeddings.py"),
    ("verify", "scripts/verify_test_1000.py"),
    ("evaluate", "scripts/evaluate_test_1000.py"),
]


def validate_official_output_root(
    experiment_root: Path,
    legacy_root: Path,
    experiments_root: Path | None = None,
) -> None:
    experiment_root = experiment_root.resolve()
    if experiment_root == legacy_root.resolve():
        raise ValueError(
            "The official test run cannot use the legacy experiment directory; "
            "existing results must remain untouched."
        )
    experiments_root = (
        experiments_root or ROOT / "experiments"
    ).resolve()
    try:
        relative = experiment_root.relative_to(experiments_root)
    except ValueError as exc:
        raise ValueError(
            "Official experiment output must be a new directory under "
            f"{experiments_root}"
        ) from exc
    if not relative.parts:
        raise ValueError("Choose a child directory under the experiments directory")
    if experiment_root.exists() and any(experiment_root.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing experiment data in "
            f"{experiment_root}; choose a new --experiment-root."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-stage", choices=[name for name, _ in STAGES], default="split")
    parser.add_argument(
        "--official-test-ids",
        type=Path,
        help="Use professor-provided IDs and write to a new isolated experiment directory",
    )
    parser.add_argument(
        "--experiment-root",
        type=Path,
        help="Output directory for the official experiment (defaults to experiments/test_1000_official)",
    )
    args = parser.parse_args()
    environment = None
    stage_arguments: dict[str, list[str]] = {}
    if args.official_test_ids is not None:
        if args.from_stage != "split":
            raise ValueError(
                "The official test workflow must start at the split stage so "
                "the supplied IDs are validated before preparation."
            )
        experiment_root = args.experiment_root or (
            ROOT / "experiments" / "test_1000_official"
        )
        if not experiment_root.is_absolute():
            experiment_root = ROOT / experiment_root
        experiment_root = experiment_root.resolve()
        legacy_root = (ROOT / "experiments" / "test_1000_val2017").resolve()
        validate_official_output_root(experiment_root, legacy_root)
        environment = os.environ.copy()
        environment["RAG_EXPERIMENT_ROOT"] = str(experiment_root)
        stage_arguments["split"] = [
            "--official-test-ids",
            str(args.official_test_ids.resolve()),
        ]

    started = False
    for name, script in STAGES:
        if name == args.from_stage:
            started = True
        if started:
            print(f"\n=== {name} ===", flush=True)
            subprocess.run(
                [sys.executable, str(ROOT / script), *stage_arguments.get(name, [])],
                cwd=ROOT,
                check=True,
                env=environment,
            )


if __name__ == "__main__":
    main()
