"""Run the full Tourism Experience Analytics pipeline.

Usage:
    python -m src.run_all            # pipeline + train + eval (skips EDA figures by default)
    python -m src.run_all --with-eda # also generate EDA figures
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


STEPS = [
    ("Build processed dataset", [sys.executable, "-m", "src.data_pipeline"]),
    ("Train regression model", [sys.executable, "-m", "src.train_regression"]),
    ("Train classification model", [sys.executable, "-m", "src.train_classification"]),
    ("Evaluate recommender", [sys.executable, "-m", "src.recommender"]),
]

EDA_STEP = ("Generate EDA report", [sys.executable, "-m", "src.eda"])


def run_step(name: str, cmd: list[str]) -> None:
    print(f"\n==> {name}")
    print(" ".join(cmd))
    result = subprocess.run(cmd, cwd=ROOT)
    if result.returncode != 0:
        raise SystemExit(f"Step failed ({result.returncode}): {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full project pipeline")
    parser.add_argument("--with-eda", action="store_true", help="Also generate EDA figures")
    parser.add_argument("--skip-train", action="store_true", help="Only build data + recommender eval")
    args = parser.parse_args()

    steps = list(STEPS)
    if args.skip_train:
        steps = [steps[0], steps[-1]]
    if args.with_eda:
        steps.append(EDA_STEP)

    for name, cmd in steps:
        run_step(name, cmd)
    print("\nAll steps completed.")


if __name__ == "__main__":
    main()
