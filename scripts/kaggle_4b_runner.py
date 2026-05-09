"""Self-contained Kaggle 2x T4 runner for Gemma 3 4B-IT bf16 probes, SAE, and circuit-tracer."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(cmd: list[str]) -> None:
    print(f"[kaggle_4b_runner] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute Gemma 3 4B-IT bf16 pipeline on Kaggle 2x T4."
    )
    parser.add_argument("--repo-root", default=".", help="Path to probescope checkout")
    parser.add_argument("--seeds", default="42,1337,2026")
    parser.add_argument("--skip-repro", action="store_true")
    args = parser.parse_args()

    root = Path(args.repo_root).resolve()
    py = sys.executable

    run_step([py, "-m", "probescope.cli", "data"])
    if not args.skip_repro:
        run_step([py, "-m", "probescope.cli", "repro-first", "--live", "1"])
    run_step([py, "-m", "probescope.cli", "eval", "--model", "gemma-3-4b-it", "--live", "1"])
    run_step(
        [
            py,
            "-m",
            "probescope.cli",
            "probes",
            "--model",
            "gemma-3-4b-it",
            "--seeds",
            args.seeds,
            "--live",
            "1",
        ]
    )
    run_step([py, "-m", "probescope.cli", "sae", "--model", "gemma-3-4b-it", "--live", "1"])
    run_step([py, "-m", "probescope.cli", "graph", "--model", "gemma-3-4b-it", "--live", "1"])
    run_step(
        [
            py,
            "-m",
            "probescope.cli",
            "intervene",
            "--model",
            "gemma-3-4b-it",
            "--seeds",
            args.seeds,
            "--live",
            "1",
        ]
    )
    run_step(
        [
            py,
            "-m",
            "probescope.cli",
            "compare",
            "--model",
            "gemma-3-4b-it",
            "--seeds",
            args.seeds,
            "--live",
            "1",
        ]
    )
    run_step([py, "-m", "probescope.cli", "evidence"])
    print(f"[kaggle_4b_runner] Completed artifacts under {root / 'results'}")


if __name__ == "__main__":
    main()
