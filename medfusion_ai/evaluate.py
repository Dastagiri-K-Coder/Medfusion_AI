"""CLI entrypoint for checkpoint evaluation on test split."""

from __future__ import annotations

import argparse
from pathlib import Path

from medfusion.config import PROJECT_ROOT
from medfusion.engine import run_evaluation


def evaluate_task(
    task: str,
    mode: str = "fusion",
    debug: bool = False,
    root: Path | None = None,
) -> Path:
    return run_evaluation(task=task, mode=mode, debug=debug, root=root)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate MedFusion AI checkpoint")
    parser.add_argument("--task", required=True, type=str, help="Task key from configs/tasks.yaml")
    parser.add_argument(
        "--mode",
        default="fusion",
        choices=["fusion", "single_a", "single_b"],
        help="Model architecture mode",
    )
    parser.add_argument("--debug", action="store_true", help="Evaluate debug checkpoint")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project root directory")
    args = parser.parse_args()

    evaluate_task(args.task, mode=args.mode, debug=args.debug, root=args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
