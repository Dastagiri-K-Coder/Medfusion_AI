"""Prepare cached preprocessed PNGs, stratified/grouped manifests, and sample images."""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from tqdm import tqdm

from medfusion.config import PROJECT_ROOT, list_tasks, load_config
from medfusion.data import base_preprocess, load_rgb

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}
PERSON_RE = re.compile(r"(person\d+)", re.IGNORECASE)


def _infer_split(parts: tuple[str, ...]) -> str | None:
    for part in reversed(parts[:-1]):
        mapped = SPLIT_ALIASES.get(part.lower())
        if mapped is not None:
            return mapped
    return None


def _scan_raw_images(raw_dir: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    folder_map: dict[str, int] = {str(k): int(v) for k, v in cfg["folder_map"].items()}
    classes: list[str] = list(cfg["classes"])
    records: list[dict[str, Any]] = []
    discovered_dirs: set[str] = set()

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        if any(p.startswith(".") or p == "__MACOSX" for p in path.parts):
            continue
        rel_parts = path.relative_to(raw_dir).parts
        parent_name = path.parent.name
        discovered_dirs.add(parent_name)
        if parent_name not in folder_map:
            continue
        label_idx = folder_map[parent_name]
        records.append(
            {
                "raw_path": path,
                "label_idx": label_idx,
                "label_name": classes[label_idx],
                "shipped_split": _infer_split(rel_parts),
            }
        )

    if not records:
        raise ValueError(
            f"No matching images in {raw_dir}. Discovered folders: {sorted(discovered_dirs)}; "
            f"expected folder_map keys: {sorted(folder_map.keys())}"
        )
    return records


def _dedup_and_validate(records: list[dict[str, Any]]) -> tuple[pd.DataFrame, int, int]:
    # Sort so shipped test copies come first and survive MD5 deduplication.
    priority = {"test": 0, "val": 1, "train": 2, None: 3}
    records_sorted = sorted(records, key=lambda r: (priority[r["shipped_split"]], str(r["raw_path"])))

    seen_hashes: set[str] = set()
    kept: list[dict[str, Any]] = []
    unreadable = 0
    duplicates = 0

    for rec in records_sorted:
        path: Path = rec["raw_path"]
        try:
            _ = load_rgb(path)
        except Exception:
            unreadable += 1
            continue

        md5 = hashlib.md5(path.read_bytes()).hexdigest()
        if md5 in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(md5)
        kept.append({**rec, "md5": md5})

    return pd.DataFrame(kept), unreadable, duplicates


def _group_split_train_val(df: pd.DataFrame, val_ratio: float, seed: int) -> pd.DataFrame:
    groups = []
    for idx, row in enumerate(df.itertuples(index=False)):
        m = PERSON_RE.search(Path(row.raw_path).name)
        groups.append(m.group(1).lower() if m else f"item_{idx}")

    n_splits = max(2, int(round(1.0 / val_ratio)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(df, df["label_idx"], groups))
    out = df.copy()
    out.iloc[train_idx, out.columns.get_loc("split")] = "train"
    out.iloc[val_idx, out.columns.get_loc("split")] = "val"
    return out


def _stratified_split_indices(labels: np.ndarray, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(sss.split(np.zeros(len(labels)), labels))


def _assign_splits(df: pd.DataFrame, task: str, seed: int) -> pd.DataFrame:
    out = df.copy()
    out["split"] = out["shipped_split"].fillna("unsplit")

    has_test = (out["split"] == "test").any()
    if not has_test:
        # No shipped test set: split 70/15/15 stratified.
        idx_tr_val, idx_test = _stratified_split_indices(out["label_idx"].to_numpy(), test_size=0.15, seed=seed)
        out.iloc[idx_test, out.columns.get_loc("split")] = "test"
        tr_val_df = out.iloc[idx_tr_val].copy()
        tr_val_df["split"] = "train"
        val_frac = 0.15 / 0.85
        if task == "pneumonia":
            tr_val_df = _group_split_train_val(tr_val_df, val_frac, seed)
        else:
            tr_i, va_i = _stratified_split_indices(tr_val_df["label_idx"].to_numpy(), test_size=val_frac, seed=seed)
            tr_val_df.iloc[tr_i, tr_val_df.columns.get_loc("split")] = "train"
            tr_val_df.iloc[va_i, tr_val_df.columns.get_loc("split")] = "val"
        out.loc[tr_val_df.index, "split"] = tr_val_df["split"]
        return out

    # Shipped test set exists; merge any unsplit items into train before checking val size.
    out.loc[out["split"] == "unsplit", "split"] = "train"
    n_total = len(out)
    n_val = int((out["split"] == "val").sum())
    if n_val == 0 or (n_val / float(n_total)) < 0.05:
        out.loc[out["split"] == "val", "split"] = "train"
        tv_mask = out["split"] == "train"
        tv_df = out.loc[tv_mask].copy()
        if task == "pneumonia":
            tv_df = _group_split_train_val(tv_df, 0.15, seed)
        else:
            tr_i, va_i = _stratified_split_indices(tv_df["label_idx"].to_numpy(), test_size=0.15, seed=seed)
            tv_df.iloc[tr_i, tv_df.columns.get_loc("split")] = "train"
            tv_df.iloc[va_i, tv_df.columns.get_loc("split")] = "val"
        out.loc[tv_df.index, "split"] = tv_df["split"]
    return out


def prepare_task(task: str, root: Path | None = None) -> Path:
    """Preprocess raw images, build split manifest CSV, and export test samples."""
    base_root = Path(root) if root is not None else PROJECT_ROOT
    cfg = load_config(task)
    seed = int(cfg.get("seed", 42))
    img_size = int(cfg["img_size"])
    clahe = bool(cfg["clahe"])

    raw_dir = base_root / "data" / "raw" / task
    cache_dir = base_root / "data" / "cache" / task
    manifest_dir = base_root / "data" / "manifests"
    sample_dir = base_root / "data" / "samples" / task

    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    records = _scan_raw_images(raw_dir, cfg)
    df, unreadable, duplicates = _dedup_and_validate(records)
    df = _assign_splits(df, task=task, seed=seed)

    manifest_rows: list[dict[str, Any]] = []
    sample_counts: dict[int, int] = {}

    for idx, row in enumerate(tqdm(df.itertuples(index=False), total=len(df), desc=f"prepare:{task}", leave=False)):
        proc = base_preprocess(row.raw_path, img_size=img_size, clahe=clahe)
        rel_cache = Path("data") / "cache" / task / f"{row.split}_{idx:06d}.png"
        out_path = base_root / rel_cache
        Image.fromarray(proc).save(out_path, format="PNG")

        manifest_rows.append(
            {
                "image_path": rel_cache.as_posix(),
                "label_idx": int(row.label_idx),
                "label_name": row.label_name,
                "split": row.split,
            }
        )

        if row.split == "test" and sample_counts.get(int(row.label_idx), 0) < 2:
            cnt = sample_counts.get(int(row.label_idx), 0)
            safe_label = row.label_name.replace(" ", "_")
            shutil.copy2(out_path, sample_dir / f"{safe_label}_{cnt + 1}.png")
            sample_counts[int(row.label_idx)] = cnt + 1

    manifest_df = pd.DataFrame(manifest_rows, columns=["image_path", "label_idx", "label_name", "split"])
    manifest_path = manifest_dir / f"{task}.csv"
    manifest_df.to_csv(manifest_path, index=False)

    counts = manifest_df["split"].value_counts().to_dict()
    print(
        f"[{task}] prepared={len(manifest_df)} skipped_unreadable={unreadable} "
        f"dropped_dup={duplicates} splits={counts}"
    )
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare cached medical imaging datasets")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--task", type=str, help="Task key from configs/tasks.yaml")
    group.add_argument("--all", action="store_true", help="Prepare all configured tasks")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project root directory")
    args = parser.parse_args()

    tasks = list_tasks() if args.all else [args.task]
    for t in tasks:
        prepare_task(t, root=args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
