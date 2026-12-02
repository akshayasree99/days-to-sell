"""Reproducible orchestration for the synthetic inventory pipeline."""

from __future__ import annotations

import argparse
import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.common.config import PROJECT_ROOT, RANDOM_SEED

LOGGER = logging.getLogger("tekion.pipeline")
PIPELINE_REPORT = PROJECT_ROOT / "docs" / "PIPELINE_RUN.md"
OUTPUT_DIRECTORIES = (
    PROJECT_ROOT / "data" / "raw",
    PROJECT_ROOT / "data" / "processed",
    PROJECT_ROOT / "data" / "console",
    PROJECT_ROOT / "models",
    PROJECT_ROOT / "docs" / "figures",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pipeline_outputs() -> list[Path]:
    files = {
        path
        for directory in OUTPUT_DIRECTORIES
        if directory.exists()
        for path in directory.rglob("*")
        if path.is_file() and path.name != "PIPELINE_RUN.md"
    }
    return sorted(files)


def _run_stage(
    name: str,
    action: Callable[[], Any],
    timings: list[tuple[str, float]],
) -> Any:
    LOGGER.info("Starting stage: %s", name)
    started = time.perf_counter()
    result = action()
    elapsed = time.perf_counter() - started
    timings.append((name, elapsed))
    LOGGER.info("Finished stage: %s (%.2fs)", name, elapsed)
    return result


def run_all(
    *,
    seed: int = RANDOM_SEED,
    n: int = 6_000,
    skip_tune: bool = False,
    fast: bool = False,
) -> dict[str, Any]:
    """Run all data, model, validation, and console stages in dependency order."""
    if n < 100:
        raise ValueError("n must be at least 100.")
    if fast:
        n = 1_500
    timings: list[tuple[str, float]] = []
    tree_count = 30 if fast else None
    fair_value_trees = 30 if fast else 220

    def generate() -> None:
        from src.common.synthetic_data import write_synthetic_data

        write_synthetic_data(n=n, seed=seed)

    _run_stage("generate", generate, timings)

    def fit_fair_value():
        from src.common.fair_value import fit_fair_value
        from src.detect.train import FAIR_VALUE_PATH, split_inventory

        inventory = pd.read_parquet(PROJECT_ROOT / "data" / "raw" / "inventory.parquet")
        training, _ = split_inventory(inventory, seed=seed)
        model = fit_fair_value(
            training,
            seed=seed,
            n_estimators=fair_value_trees,
        )
        FAIR_VALUE_PATH.parent.mkdir(parents=True, exist_ok=True)
        model.save(FAIR_VALUE_PATH)
        return model

    fair_value_model = _run_stage("fair_value", fit_fair_value, timings)

    def train_and_tune() -> None:
        from src.detect.train import run_training
        from src.detect.tune import run_tuning

        run_training(
            seed=seed,
            n_estimators=tree_count or 300,
            fair_value_model=fair_value_model,
            fair_value_trees=fair_value_trees,
        )
        run_tuning(
            seed=seed,
            skip_tune=skip_tune,
            fast=fast,
        )

    _run_stage("train_and_tune", train_and_tune, timings)

    def crossfit() -> None:
        from src.detect.crossfit import run_crossfit

        run_crossfit(seed=seed, fair_value_trees=fair_value_trees)

    _run_stage("crossfit", crossfit, timings)

    def explain() -> None:
        from src.explain.run import run_explanations

        run_explanations()

    _run_stage("explain", explain, timings)

    def fix() -> None:
        from src.fix.engine import run_fix

        run_fix()

    _run_stage("fix", fix, timings)

    def validate() -> None:
        from src.detect.validate_oof_stalls import run_oof_stall_validation
        from src.explain.validate import run_validation as validate_explanations
        from src.fix.benchmark import run_price_benchmark
        from src.fix.validate import run_fix_validation

        run_oof_stall_validation()
        validate_explanations()
        run_fix_validation()
        run_price_benchmark()

    _run_stage("validate", validate, timings)

    def export_console() -> None:
        from src.console.export import run_export

        run_export()

    _run_stage("console_export", export_console, timings)

    output_records = [
        {
            "path": str(path.relative_to(PROJECT_ROOT)),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in _pipeline_outputs()
    ]
    PIPELINE_REPORT.parent.mkdir(parents=True, exist_ok=True)
    timing_rows = "\n".join(
        f"| {name} | {seconds:.2f} |" for name, seconds in timings
    )
    output_rows = "\n".join(
        f"| `{item['path']}` | {item['size_bytes']} | `{item['sha256']}` |"
        for item in output_records
    )
    mode = "FAST SMOKE ONLY" if fast else "standard"
    PIPELINE_REPORT.write_text(
        "\n".join(
            [
                "# Pipeline run record",
                "",
                f"- Mode: **{mode}**",
                f"- Seed: `{seed}`",
                f"- Inventory rows: `{n}`",
                f"- Tuning skipped: `{skip_tune}`",
                "- Results from fast mode are not headline results.",
                "",
                "## Stage timings",
                "",
                "| Stage | Seconds |",
                "|---|---:|",
                timing_rows,
                "",
                "## Output hashes",
                "",
                "| Path | Bytes | SHA-256 |",
                "|---|---:|---|",
                output_rows,
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "seed": seed,
        "n": n,
        "fast": fast,
        "timings_seconds": dict(timings),
        "output_count": len(output_records),
        "report": str(PIPELINE_REPORT),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run_all", help="run the complete pipeline")
    run_parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    run_parser.add_argument("--n", type=int, default=6_000)
    run_parser.add_argument("--skip-tune", action="store_true")
    run_parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = run_all(
        seed=args.seed,
        n=args.n,
        skip_tune=args.skip_tune,
        fast=args.fast,
    )
    LOGGER.info("Pipeline complete: %s", result)


if __name__ == "__main__":
    main()
