"""Smoke tests for MedFusion AI across env, data, model, and e2e stages."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def _report(name: str, ok: bool, detail: str = "") -> bool:
    status = "PASS" if ok else "FAIL"
    suffix = f" ({detail})" if detail else ""
    print(f"{status}: {name}{suffix}")
    return ok


def run_env() -> bool:
    ok = True
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    ok &= _report("python_version", sys.version_info[:2] == (3, 11), py_ver)

    packages = [
        ("torch", "torch"),
        ("torchvision", "torchvision"),
        ("timm", "timm"),
        ("pytorch_grad_cam", "grad-cam"),
        ("numpy", "numpy"),
        ("cv2", "opencv-python"),
        ("pandas", "pandas"),
        ("sklearn", "scikit-learn"),
        ("matplotlib", "matplotlib"),
        ("PIL", "Pillow"),
        ("yaml", "PyYAML"),
        ("tqdm", "tqdm"),
        ("streamlit", "streamlit"),
    ]
    versions: dict[str, str] = {}
    for mod_name, label in packages:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", "ok")
            versions[label] = str(ver)
            ok &= _report(f"import_{label}", True, str(ver))
        except Exception as exc:
            ok &= _report(f"import_{label}", False, str(exc))

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if cuda_ok else "cpu-only"
        _report("cuda_status", True, f"available={cuda_ok}, device={dev}")
    except Exception as exc:
        ok &= _report("cuda_status", False, str(exc))

    return ok


def _create_synthetic_dataset(raw_root: Path, task_key: str, classes: list[str], n_per_class: int = 8) -> None:
    rng = np.random.default_rng(42)
    task_dir = raw_root / task_key
    for cls_idx, cls_name in enumerate(classes):
        cls_dir = task_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            arr = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
            arr[:16, :16] = (cls_idx * 50 + i * 3) % 255
            if i % 3 == 0:
                img = Image.fromarray(arr, mode="L")
            elif i % 3 == 1:
                rgba = np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1)
                img = Image.fromarray(rgba, mode="RGBA")
            else:
                rgb = np.stack([arr, arr, arr], axis=-1)
                img = Image.fromarray(rgb, mode="RGB")
            prefix = f"person{i // 2}_" if task_key == "pneumonia" else ""
            img.save(cls_dir / f"{prefix}sample_{i}.png")

    # Add one duplicate and one corrupt file to test deduplication/skipping
    first_img = task_dir / classes[0] / "sample_0.png"
    if first_img.exists():
        (task_dir / classes[0] / "dup_sample_0.png").write_bytes(first_img.read_bytes())
    (task_dir / classes[0] / "corrupt.png").write_bytes(b"not_an_image")


def run_data() -> bool:
    import pandas as pd
    import torch

    from medfusion.config import load_config
    from medfusion.data import build_dataloaders
    from prepare import prepare_task

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = load_config("brain_tumor")
        _create_synthetic_dataset(root / "data" / "raw", "brain_tumor", cfg["classes"], n_per_class=8)
        manifest_path = prepare_task("brain_tumor", root=root)
        df = pd.read_csv(manifest_path)

        splits = set(df["split"].unique())
        ok &= _report("splits_created", {"train", "val", "test"}.issubset(splits), str(sorted(splits)))

        md5_by_split: dict[str, set[str]] = {}
        for split, grp in df.groupby("split"):
            hashes = set()
            for rel in grp["image_path"]:
                hashes.add(hashlib.md5((root / rel).read_bytes()).hexdigest())
            md5_by_split[split] = hashes
        overlap = (
            (md5_by_split["train"] & md5_by_split["val"])
            | (md5_by_split["train"] & md5_by_split["test"])
            | (md5_by_split["val"] & md5_by_split["test"])
        )
        ok &= _report("no_cross_split_leakage", len(overlap) == 0, f"overlap={len(overlap)}")

        cfg_small = dict(cfg)
        cfg_small["batch_size"] = 4
        loaders, _ = build_dataloaders("brain_tumor", cfg_small, root=root, num_workers=0)
        xb, yb = next(iter(loaders["train"]))
        shape_ok = tuple(xb.shape) == (4, 3, 224, 224)
        finite_ok = bool(torch.isfinite(xb).all())
        range_ok = bool(((yb >= 0) & (yb < len(cfg["classes"]))).all())
        ok &= _report("batch_shape", shape_ok, str(tuple(xb.shape)))
        ok &= _report("batch_finite", finite_ok)
        ok &= _report("labels_in_range", range_ok, f"min={int(yb.min())}, max={int(yb.max())}")

    return ok


def run_model() -> bool:
    import torch

    from medfusion.config import load_config
    from medfusion.model import build_model, load_checkpoint, save_checkpoint, set_stage

    ok = True
    cfg = load_config("brain_tumor")
    x = torch.randn(2, 3, 224, 224)

    for mode in ("fusion", "single_a", "single_b"):
        model = build_model(cfg, num_classes=len(cfg["classes"]), mode=mode, pretrained=False)
        model.train()
        set_stage(model, stage=1)
        out = model(x)
        loss = out.sum()
        loss.backward()
        shape_ok = tuple(out.shape) == (2, len(cfg["classes"]))
        ok &= _report(f"forward_backward_{mode}", shape_ok, str(tuple(out.shape)))

        # Stage 1 freeze checks
        s1_frozen = True
        if hasattr(model, "backbone_a") and model.backbone_a is not None:
            s1_frozen &= not any(p.requires_grad for p in model.backbone_a.parameters())
            s1_frozen &= not model.backbone_a.training
        if hasattr(model, "backbone_b") and model.backbone_b is not None:
            s1_frozen &= not any(p.requires_grad for p in model.backbone_b.parameters())
            s1_frozen &= not model.backbone_b.training
        ok &= _report(f"stage1_freeze_{mode}", s1_frozen)

        # Stage 2 unfreeze checks
        set_stage(model, stage=2)
        s2_ok = True
        if hasattr(model, "backbone_a") and model.backbone_a is not None:
            a_trainable = {n for n, p in model.backbone_a.named_parameters() if p.requires_grad}
            s2_ok &= bool(a_trainable) and all(
                n.startswith("features.denseblock4") or n.startswith("features.norm5") for n in a_trainable
            )
            s2_ok &= not model.backbone_a.features.conv0.weight.requires_grad
        if hasattr(model, "backbone_b") and model.backbone_b is not None:
            b_trainable = {n for n, p in model.backbone_b.named_parameters() if p.requires_grad}
            s2_ok &= bool(b_trainable) and all(
                n.startswith("blocks.5.") or n.startswith("blocks.6.") or n.startswith("conv_head") or n.startswith("bn2")
                for n in b_trainable
            )
            s2_ok &= not model.backbone_b.conv_stem.weight.requires_grad
        ok &= _report(f"stage2_freeze_{mode}", s2_ok)

    # Save & load logits parity
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "test.pt"
        model = build_model(cfg, num_classes=len(cfg["classes"]), mode="fusion", pretrained=False)
        model.eval()
        with torch.no_grad():
            logits_before = model(x)
        save_checkpoint(ckpt_path, model, cfg, "brain_tumor", "fusion", best_val_f1=0.75)
        loaded_model, meta = load_checkpoint(ckpt_path, device=torch.device("cpu"))
        with torch.no_grad():
            logits_after = loaded_model(x)
        parity = bool(torch.allclose(logits_before, logits_after, atol=1e-5))
        meta_ok = isinstance(meta["best_val_f1"], float) and meta["task"] == "brain_tumor"
        ok &= _report("save_load_logits_parity", parity)
        ok &= _report("checkpoint_metadata", meta_ok)

    return ok


def run_e2e() -> bool:
    import json

    from evaluate import evaluate_task
    from medfusion.config import load_config
    from medfusion.infer import predict_image
    from prepare import prepare_task
    from train import train_task

    ok = True
    os.environ["MEDFUSION_PRETRAINED"] = "0"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cfg = load_config("brain_tumor")
        _create_synthetic_dataset(root / "data" / "raw", "brain_tumor", cfg["classes"], n_per_class=10)

        manifest = prepare_task("brain_tumor", root=root)
        ok &= _report("e2e_prepare", manifest.exists())

        ckpt_path = train_task("brain_tumor", mode="fusion", debug=True, root=root)
        ok &= _report("e2e_train", ckpt_path.exists())

        metrics_path = evaluate_task("brain_tumor", mode="fusion", debug=True, root=root)
        metrics = json.loads(metrics_path.read_text())
        cm_path = root / "outputs" / "brain_tumor_fusion_debug_cm.png"
        curves_path = root / "outputs" / "brain_tumor_fusion_debug_curves.png"
        ok &= _report("e2e_evaluate", metrics_path.exists() and "macro_f1" in metrics and cm_path.exists() and curves_path.exists())

        sample_imgs = list((root / "data" / "samples" / "brain_tumor").glob("*.png"))
        res = predict_image(sample_imgs[0], ckpt_path)
        pred_ok = (
            res["predicted_class"] in cfg["classes"]
            and len(res["probabilities"]) == len(cfg["classes"])
            and res["heatmap_overlay"].shape == (224, 224, 3)
        )
        ok &= _report("e2e_infer_gradcam", pred_ok, res["predicted_class"])

    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="MedFusion AI smoke checks")
    parser.add_argument("stage", choices=["env", "data", "model", "e2e"])
    args = parser.parse_args()

    runners = {
        "env": run_env,
        "data": run_data,
        "model": run_model,
        "e2e": run_e2e,
    }
    passed = runners[args.stage]()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
