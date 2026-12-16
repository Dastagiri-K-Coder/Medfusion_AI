"""Image preprocessing, dataset, transforms, and DataLoader utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _scale_to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi > lo:
        scaled = (arr.astype(np.float32) - lo) / (hi - lo) * 255.0
        return np.clip(scaled, 0, 255).astype(np.uint8)
    return np.zeros(arr.shape, dtype=np.uint8)


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image file (grayscale, RGBA, or 16-bit) as an 8-bit RGB numpy array."""
    path_str = str(path)
    img = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
    if img is not None and img.size > 0:
        img = _scale_to_uint8(img)
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if img.ndim == 3:
            c = img.shape[2]
            if c == 1:
                return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
            if c == 3:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if c == 4:
                return cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)

    with Image.open(path_str) as pil_img:
        arr = np.asarray(pil_img)
        if arr.size == 0:
            raise ValueError(f"Empty image: {path_str}")
        if arr.dtype != np.uint8:
            arr = _scale_to_uint8(arr)
            pil_img = Image.fromarray(arr)
        return np.asarray(pil_img.convert("RGB"), dtype=np.uint8)


def base_preprocess(
    source: str | Path | np.ndarray,
    img_size: int = 224,
    clahe: bool = True,
) -> np.ndarray:
    """Deterministic resize + optional LAB L-channel CLAHE shared by caching and inference."""
    rgb = load_rgb(source) if not isinstance(source, np.ndarray) else _scale_to_uint8(source)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    elif rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_RGBA2RGB)

    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    if not clahe:
        return resized

    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe_op.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def build_transforms(train: bool) -> v2.Compose:
    """Build torchvision v2 runtime transforms for training or eval/inference."""
    ops: list[Any] = [v2.ToImage()]
    if train:
        ops.extend(
            [
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            ]
        )
    ops.extend(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return v2.Compose(ops)


class ManifestDataset(Dataset):
    """Dataset reading preprocessed images listed in a task manifest CSV."""

    def __init__(self, df: pd.DataFrame, root: Path, transform: v2.Compose) -> None:
        self.paths = [root / p for p in df["image_path"].tolist()]
        self.labels = [int(y) for y in df["label_idx"].tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, self.labels[idx]


def compute_class_weights(labels: list[int] | np.ndarray, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency class weights from training labels."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float32)
    safe_counts = np.maximum(counts, 1.0)
    weights = safe_counts.sum() / (float(num_classes) * safe_counts)
    return torch.tensor(weights, dtype=torch.float32)


def _stratified_cap(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df.reset_index(drop=True)
    frac = max_rows / float(len(df))
    chunks = [
        grp.sample(n=min(len(grp), max(1, int(round(len(grp) * frac)))), random_state=seed)
        for _, grp in df.groupby("label_idx")
    ]
    sampled = pd.concat(chunks, ignore_index=True)
    if len(sampled) > max_rows:
        sampled = sampled.sample(n=max_rows, random_state=seed)
    return sampled.reset_index(drop=True)


def build_dataloaders(
    task: str,
    cfg: dict[str, Any],
    root: Path | None = None,
    debug: bool = False,
    num_workers: int = 2,
) -> tuple[dict[str, DataLoader], torch.Tensor]:
    """Create train/val/test DataLoaders and train class weights from manifest CSV."""
    from medfusion.config import PROJECT_ROOT

    base_root = Path(root) if root is not None else PROJECT_ROOT
    manifest_path = base_root / "data" / "manifests" / f"{task}.csv"
    df = pd.read_csv(manifest_path)

    seed = int(cfg.get("seed", 42))
    if debug:
        parts = []
        caps = {"train": 64, "val": 18, "test": 18}
        for split, cap in caps.items():
            sub = df[df["split"] == split]
            if not sub.empty:
                parts.append(_stratified_cap(sub, cap, seed))
        df = pd.concat(parts, ignore_index=True)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    batch_size = int(cfg["batch_size"])
    if debug:
        batch_size = min(batch_size, max(4, len(train_df) // 2))

    train_ds = ManifestDataset(train_df, base_root, build_transforms(train=True))
    val_ds = ManifestDataset(val_df, base_root, build_transforms(train=False))
    test_ds = ManifestDataset(test_df, base_root, build_transforms(train=False))

    pin = torch.cuda.is_available()
    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(train_ds) > batch_size,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=num_workers,
            pin_memory=pin,
        ),
    }
    class_weights = compute_class_weights(train_df["label_idx"].to_numpy(), len(cfg["classes"]))
    return loaders, class_weights
