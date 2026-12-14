"""
End-to-End Reproducible Pipeline Runner (NNMHA - Semester Project 12)
=====================================================================

Runs the complete experiment from scratch in one command:
  1. Generate sub-pixel accurate synthetic dataset (train/val/test)
  2. Evaluate classical OpenCV baselines
  3. Train 3-seed clean Classifier & Regressor models (seeds 42, 123, 7)
  4. Train corruption-augmented Robust Classifier & Regressor models
  5. Run full clean, multi-seed, and robustness evaluations + generate figures

Usage:
    python run_all.py
    python run_all.py --epochs 120 --seeds 42 123 7
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def run_step(cmd: list[str], title: str) -> None:
    print(f"\n{'=' * 72}\n>>> {title}\n{'=' * 72}")
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full NNMHA Project 12 pipeline.")
    parser.add_argument("--train-count", type=int, default=1600)
    parser.add_argument("--val-count", type=int, default=200)
    parser.add_argument("--test-count", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 7])
    args = parser.parse_args()

    py = sys.executable

    run_step(
        [
            py,
            "src/generate_data.py",
            "--train-count",
            str(args.train_count),
            "--val-count",
            str(args.val_count),
            "--test-count",
            str(args.test_count),
            "--seed",
            "42",
        ],
        "Step 1: Generate Sub-Pixel Accurate Dataset",
    )

    run_step(
        [py, "src/classical_baseline.py"],
        "Step 2: Evaluate Classical OpenCV Baselines",
    )

    for seed in args.seeds:
        run_step(
            [
                py,
                "-m",
                "src.train",
                "--mode",
                "classification",
                "--epochs",
                str(args.epochs),
                "--seed",
                str(seed),
            ],
            f"Step 3a: Train Clean NN Classifier (seed={seed})",
        )
        run_step(
            [
                py,
                "-m",
                "src.train",
                "--mode",
                "regression",
                "--epochs",
                str(args.epochs),
                "--seed",
                str(seed),
            ],
            f"Step 3b: Train Clean NN Regressor (seed={seed})",
        )

    run_step(
        [
            py,
            "-m",
            "src.train",
            "--mode",
            "classification",
            "--epochs",
            str(args.epochs),
            "--seed",
            "42",
            "--augment-corruptions",
        ],
        "Step 4a: Train Robust NN Classifier (Corruption-Augmented)",
    )
    run_step(
        [
            py,
            "-m",
            "src.train",
            "--mode",
            "regression",
            "--epochs",
            str(args.epochs),
            "--seed",
            "42",
            "--augment-corruptions",
        ],
        "Step 4b: Train Robust NN Regressor (Corruption-Augmented)",
    )

    run_step(
        [py, "-m", "src.evaluate", "--seeds", *[str(s) for s in args.seeds]],
        "Step 5: Run Full Evaluation, Multi-Seed & Robustness Benchmarks",
    )


if __name__ == "__main__":
    main()
