"""Configuration loading, validation, and reproducibility helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "tasks.yaml"

REQUIRED_DEFAULT_KEYS = {
    "img_size",
    "clahe",
    "backbone_a",
    "backbone_a_weights",
    "backbone_b",
    "fusion_dim",
    "dropout",
    "batch_size",
    "stage1_epochs",
    "stage2_epochs",
    "lr_stage1",
    "lr_stage2",
    "patience",
}
REQUIRED_TASK_KEYS = {"display_name", "modality", "classes", "folder_map"}


def _read_yaml(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "defaults" not in data or "tasks" not in data:
        raise ValueError(f"Invalid tasks config structure in {path}")
    return data


def list_tasks(config_path: Path | None = None) -> list[str]:
    """Return ordered list of configured task keys."""
    data = _read_yaml(config_path)
    return list(data["tasks"].keys())


def load_config(task: str, config_path: Path | None = None) -> dict[str, Any]:
    """Load and validate merged configuration for a single task."""
    data = _read_yaml(config_path)
    defaults = data["defaults"]
    tasks = data["tasks"]

    if task not in tasks:
        raise KeyError(f"Unknown task '{task}'. Available: {list(tasks.keys())}")

    merged: dict[str, Any] = {**defaults, **tasks[task], "task": task}

    missing = (REQUIRED_DEFAULT_KEYS | REQUIRED_TASK_KEYS) - set(merged.keys())
    if missing:
        raise ValueError(f"Task '{task}' missing required config keys: {sorted(missing)}")

    classes = merged["classes"]
    if not isinstance(classes, list) or len(classes) < 2:
        raise ValueError(f"Task '{task}' must define at least 2 classes.")

    folder_map = merged["folder_map"]
    if not isinstance(folder_map, dict) or not folder_map:
        raise ValueError(f"Task '{task}' must define a non-empty folder_map.")

    valid_indices = set(range(len(classes)))
    mapped_indices = set(folder_map.values())
    if not mapped_indices.issubset(valid_indices) or mapped_indices != valid_indices:
        raise ValueError(
            f"Task '{task}' folder_map indices {sorted(mapped_indices)} "
            f"must match class indices 0..{len(classes) - 1}."
        )

    for lr_key in ("lr_stage1", "lr_stage2"):
        if not isinstance(merged[lr_key], (int, float)) or isinstance(merged[lr_key], bool):
            raise TypeError(f"Task '{task}' {lr_key} must be float, got {type(merged[lr_key])}.")
        merged[lr_key] = float(merged[lr_key])

    return merged


def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
