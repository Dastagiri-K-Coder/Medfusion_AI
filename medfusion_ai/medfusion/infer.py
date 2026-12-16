"""Single-image inference and Grad-CAM visual explanation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from medfusion.data import base_preprocess, build_transforms
from medfusion.model import MedFusionNet, load_checkpoint


def load_infer_model(
    ckpt_path: str | Path,
    device: torch.device | str | None = None,
) -> tuple[MedFusionNet, dict[str, Any]]:
    """Load trained model checkpoint for offline inference."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    return load_checkpoint(ckpt_path, device=dev)


def _target_layer_for_mode(model: MedFusionNet) -> tuple[list[torch.nn.Module], str]:
    if model.mode in {"fusion", "single_a"}:
        assert model.backbone_a is not None
        return [model.backbone_a.features.norm5], "backbone_a.features.norm5"
    assert model.backbone_b is not None
    return [model.backbone_b.bn2], "backbone_b.bn2"


def predict_with_model(
    image_source: str | Path | np.ndarray,
    model: MedFusionNet,
    meta: dict[str, Any],
    device: torch.device | str | None = None,
    target_class_idx: int | None = None,
    cam_alpha: float = 0.5,
) -> dict[str, Any]:
    """Run deterministic preprocessing, classification, and Grad-CAM using a loaded model."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    cfg = meta["config"]
    classes: list[str] = list(meta["classes"])

    t0 = time.perf_counter()
    preprocessed = base_preprocess(
        image_source,
        img_size=int(cfg["img_size"]),
        clahe=bool(cfg["clahe"]),
    )
    transform = build_transforms(train=False)
    tensor = transform(Image.fromarray(preprocessed)).unsqueeze(0).to(dev)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    cam_idx = pred_idx if target_class_idx is None else int(target_class_idx)
    target_layers, target_name = _target_layer_for_mode(model)

    with torch.enable_grad():
        cam_input = tensor.clone().detach().requires_grad_(True)
        with GradCAM(model=model, target_layers=target_layers) as cam:
            grayscale_cam = cam(
                input_tensor=cam_input,
                targets=[ClassifierOutputTarget(cam_idx)],
            )[0]

    rgb_float = preprocessed.astype(np.float32) / 255.0
    image_weight = float(np.clip(1.0 - cam_alpha, 0.1, 0.9))
    heatmap_overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True, image_weight=image_weight)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "predicted_idx": pred_idx,
        "predicted_class": classes[pred_idx],
        "cam_class": classes[cam_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {cls_name: float(probs[i]) for i, cls_name in enumerate(classes)},
        "preprocessed_image": preprocessed,
        "heatmap_overlay": heatmap_overlay,
        "gradcam_target": target_name,
        "latency_ms": float(elapsed_ms),
    }


def predict_image(
    image_source: str | Path | np.ndarray,
    ckpt_path: str | Path,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Load checkpoint and run single-image prediction with Grad-CAM overlay."""
    dev = torch.device(device) if device is not None else torch.device("cpu")
    model, meta = load_infer_model(ckpt_path, device=dev)
    return predict_with_model(image_source, model, meta, device=dev)
