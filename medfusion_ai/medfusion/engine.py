"""Training, evaluation, metrics, and visualization engine."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from medfusion.config import PROJECT_ROOT, load_config, seed_everything
from medfusion.data import build_dataloaders
from medfusion.model import build_model, load_checkpoint, save_checkpoint, set_stage


def artifact_stem(task: str, mode: str, debug: bool = False) -> str:
    return f"{task}_{mode}{'_debug' if debug else ''}"


def _run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    is_train = optimizer is not None
    model.train(is_train)
    use_amp = device.type == "cuda"

    total_loss = 0.0
    total_samples = 0
    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            probs = torch.softmax(logits.detach(), dim=1)
            preds = torch.argmax(probs, dim=1)
            bs = int(targets.size(0))
            total_loss += float(loss.item()) * bs
            total_samples += bs
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    y_prob = np.concatenate(all_probs) if all_probs else np.empty((0, 0), dtype=np.float32)

    avg_loss = total_loss / max(1, total_samples)
    acc = float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0
    _, _, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "loss": avg_loss,
        "acc": acc,
        "macro_f1": float(macro_f1),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def _plot_confusion_matrix(cm: np.ndarray, classes: list[str], out_path: Path, title: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(5, len(classes) * 1.15), max(4.5, len(classes) * 0.95)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(classes)),
        yticks=np.arange(len(classes)),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_training_curves(history_csv: Path, out_path: Path, title: str) -> None:
    if not history_csv.exists():
        return
    df = pd.read_csv(history_csv)
    if df.empty:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(df["epoch"], df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["epoch"], df["val_acc"], marker="o", label="Val Acc")
    axes[1].plot(df["epoch"], df["val_macro_f1"], marker="s", label="Val Macro F1")
    axes[1].set_title("Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_training(
    task: str,
    mode: str = "fusion",
    debug: bool = False,
    root: Path | None = None,
) -> Path:
    """Execute 2-stage transfer learning and save best checkpoint + history CSV."""
    base_root = Path(root) if root is not None else PROJECT_ROOT
    cfg = load_config(task)
    seed_everything(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 0 if debug else 2
    loaders, class_weights = build_dataloaders(
        task, cfg, root=base_root, debug=debug, num_workers=num_workers
    )

    pretrained = os.environ.get("MEDFUSION_PRETRAINED", "1") != "0"
    model = build_model(cfg, num_classes=len(cfg["classes"]), mode=mode, pretrained=pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    stem = artifact_stem(task, mode, debug=debug)
    ckpt_path = base_root / "checkpoints" / f"{stem}.pt"
    history_path = base_root / "outputs" / f"{stem}_history.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)

    s1_epochs = 1 if debug else int(cfg["stage1_epochs"])
    s2_epochs = 1 if debug else int(cfg["stage2_epochs"])
    patience = int(cfg["patience"])

    best_val_f1 = -1.0
    history: list[dict[str, Any]] = []
    global_epoch = 0

    # Stage 1: train fusion/projection/head with frozen backbones.
    set_stage(model, 1)
    opt_s1 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["lr_stage1"]),
        weight_decay=1e-4,
    )
    for _ in range(s1_epochs):
        global_epoch += 1
        tr = _run_epoch(model, loaders["train"], criterion, device, optimizer=opt_s1, scaler=scaler)
        va = _run_epoch(model, loaders["val"], criterion, device)
        history.append(
            {
                "epoch": global_epoch,
                "stage": 1,
                "train_loss": tr["loss"],
                "train_acc": tr["acc"],
                "val_loss": va["loss"],
                "val_acc": va["acc"],
                "val_macro_f1": va["macro_f1"],
            }
        )
        if va["macro_f1"] > best_val_f1:
            best_val_f1 = float(va["macro_f1"])
            save_checkpoint(ckpt_path, model, cfg, task, mode, best_val_f1)

    # Stage 2: partial backbone fine-tuning with new optimizer and cosine schedule.
    set_stage(model, 2)
    opt_s2 = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["lr_stage2"]),
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=max(1, s2_epochs))
    no_improve = 0

    for _ in range(s2_epochs):
        global_epoch += 1
        tr = _run_epoch(model, loaders["train"], criterion, device, optimizer=opt_s2, scaler=scaler)
        scheduler.step()
        va = _run_epoch(model, loaders["val"], criterion, device)
        history.append(
            {
                "epoch": global_epoch,
                "stage": 2,
                "train_loss": tr["loss"],
                "train_acc": tr["acc"],
                "val_loss": va["loss"],
                "val_acc": va["acc"],
                "val_macro_f1": va["macro_f1"],
            }
        )
        if va["macro_f1"] > best_val_f1:
            best_val_f1 = float(va["macro_f1"])
            save_checkpoint(ckpt_path, model, cfg, task, mode, best_val_f1)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    pd.DataFrame(history).to_csv(history_path, index=False)
    print(f"[{stem}] best_val_macro_f1={best_val_f1:.4f} ckpt={ckpt_path}")
    return ckpt_path


def run_evaluation(
    task: str,
    mode: str = "fusion",
    debug: bool = False,
    root: Path | None = None,
) -> Path:
    """Evaluate saved checkpoint on test split and export metrics JSON and plots."""
    base_root = Path(root) if root is not None else PROJECT_ROOT
    cfg = load_config(task)
    stem = artifact_stem(task, mode, debug=debug)
    ckpt_path = base_root / "checkpoints" / f"{stem}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_checkpoint(ckpt_path, device=device)

    num_workers = 0 if debug else 2
    loaders, class_weights = build_dataloaders(
        task, cfg, root=base_root, debug=debug, num_workers=num_workers
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    te = _run_epoch(model, loaders["test"], criterion, device)

    classes: list[str] = list(cfg["classes"])
    label_indices = list(range(len(classes)))
    y_true = te["y_true"]
    y_pred = te["y_pred"]

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="weighted", zero_division=0
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls_name: {
            "precision": float(report[cls_name]["precision"]),
            "recall": float(report[cls_name]["recall"]),
            "f1": float(report[cls_name]["f1-score"]),
            "support": int(report[cls_name]["support"]),
        }
        for cls_name in classes
    }
    cm = confusion_matrix(y_true, y_pred, labels=label_indices)

    metrics = {
        "task": task,
        "display_name": cfg["display_name"],
        "modality": cfg["modality"],
        "mode": mode,
        "debug": debug,
        "best_val_f1": float(meta["best_val_f1"]),
        "test_samples": int(len(y_true)),
        "accuracy": float(te["acc"]),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }

    outputs_dir = base_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = outputs_dir / f"{stem}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    _plot_confusion_matrix(
        cm,
        classes,
        outputs_dir / f"{stem}_cm.png",
        title=f"{cfg['display_name']} ({mode}) Confusion Matrix",
    )
    _plot_training_curves(
        outputs_dir / f"{stem}_history.csv",
        outputs_dir / f"{stem}_curves.png",
        title=f"{cfg['display_name']} ({mode}) Training Curves",
    )

    print(
        f"[{stem}] acc={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} metrics={metrics_path}"
    )
    return metrics_path
