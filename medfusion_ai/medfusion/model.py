"""Dual-backbone gated deep feature fusion model, stage freezing, and checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import timm
import torch
import torch.nn as nn


class MedFusionNet(nn.Module):
    """Multi-modal medical classifier supporting fusion, single_a, and single_b modes."""

    def __init__(
        self,
        backbone_a_name: str,
        backbone_b_name: str,
        num_classes: int,
        mode: str = "fusion",
        fusion_dim: int = 512,
        dropout: float = 0.3,
        pretrained: bool = True,
        backbone_a_weights: str = "imagenet",
    ) -> None:
        super().__init__()
        if mode not in {"fusion", "single_a", "single_b"}:
            raise ValueError(f"Unsupported mode: {mode}")

        self.mode = mode
        self.stage = 1
        self.backbone_a: nn.Module | None = None
        self.backbone_b: nn.Module | None = None
        self.norm_a: nn.LayerNorm | None = None
        self.norm_b: nn.LayerNorm | None = None
        self.gate: nn.Sequential | None = None

        if mode in {"fusion", "single_a"}:
            use_rad = pretrained and backbone_a_weights == "radimagenet" and backbone_a_name == "densenet121"
            if use_rad:
                self.backbone_a = timm.create_model(backbone_a_name, pretrained=False, num_classes=0)
                if not _load_radimagenet_densenet121(self.backbone_a):
                    self.backbone_a = timm.create_model(backbone_a_name, pretrained=True, num_classes=0)
            else:
                self.backbone_a = timm.create_model(backbone_a_name, pretrained=pretrained, num_classes=0)
            dim_a = int(self.backbone_a.num_features)
            self.norm_a = nn.LayerNorm(dim_a)
        else:
            dim_a = 0

        if mode in {"fusion", "single_b"}:
            self.backbone_b = timm.create_model(backbone_b_name, pretrained=pretrained, num_classes=0)
            dim_b = int(self.backbone_b.num_features)
            self.norm_b = nn.LayerNorm(dim_b)
        else:
            dim_b = 0

        in_dim = dim_a + dim_b
        if mode == "fusion":
            gate_hidden = max(32, in_dim // 16)
            self.gate = nn.Sequential(
                nn.Linear(in_dim, gate_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden, in_dim),
                nn.Sigmoid(),
            )

        self.projection = nn.Sequential(
            nn.Linear(in_dim, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.classifier = nn.Linear(fusion_dim, num_classes)

    def _stage2_modules_a(self) -> list[nn.Module]:
        assert self.backbone_a is not None
        return [self.backbone_a.features.denseblock4, self.backbone_a.features.norm5]

    def _stage2_modules_b(self) -> list[nn.Module]:
        assert self.backbone_b is not None
        return [self.backbone_b.blocks[-2], self.backbone_b.blocks[-1], self.backbone_b.conv_head, self.backbone_b.bn2]

    def _apply_freeze_modes(self, training: bool) -> None:
        if self.backbone_a is not None:
            self.backbone_a.eval()
            if training and self.stage == 2:
                for mod in self._stage2_modules_a():
                    mod.train(True)
        if self.backbone_b is not None:
            self.backbone_b.eval()
            if training and self.stage == 2:
                for mod in self._stage2_modules_b():
                    mod.train(True)

    def train(self, mode: bool = True) -> MedFusionNet:
        super().train(mode)
        self._apply_freeze_modes(training=mode)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: list[torch.Tensor] = []
        if self.backbone_a is not None and self.norm_a is not None:
            fa = self.norm_a(self.backbone_a(x))
            feats.append(fa)
        if self.backbone_b is not None and self.norm_b is not None:
            fb = self.norm_b(self.backbone_b(x))
            feats.append(fb)

        fused = torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]
        if self.gate is not None:
            fused = fused * self.gate(fused)
        proj = self.projection(fused)
        return self.classifier(proj)


def _load_radimagenet_densenet121(backbone: nn.Module) -> bool:
    """Load Lab-Rasool/RadImageNet DenseNet121.pt weights into a timm densenet121 backbone."""
    try:
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(repo_id="Lab-Rasool/RadImageNet", filename="DenseNet121.pt")
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        remapped = {
            k.replace("backbone.0.", "features.", 1): v
            for k, v in sd.items()
            if k.startswith("backbone.0.")
        }
        backbone.load_state_dict(remapped, strict=True)
        return True
    except Exception as exc:
        print(f"Warning: RadImageNet load failed ({exc}); falling back to ImageNet.")
        return False


def set_stage(model: MedFusionNet, stage: int) -> None:
    """Configure stage 1 (frozen backbones) or stage 2 (partial top-block unfreeze)."""
    if stage not in {1, 2}:
        raise ValueError(f"Stage must be 1 or 2, got {stage}")
    model.stage = stage

    for backbone in (model.backbone_a, model.backbone_b):
        if backbone is not None:
            backbone.requires_grad_(False)
            backbone.eval()

    if stage == 2:
        if model.backbone_a is not None:
            for mod in model._stage2_modules_a():
                mod.requires_grad_(True)
        if model.backbone_b is not None:
            for mod in model._stage2_modules_b():
                mod.requires_grad_(True)

    model._apply_freeze_modes(training=model.training)


def build_model(
    cfg: dict[str, Any],
    num_classes: int,
    mode: str = "fusion",
    pretrained: bool = True,
) -> MedFusionNet:
    """Instantiate MedFusionNet from task configuration."""
    return MedFusionNet(
        backbone_a_name=str(cfg["backbone_a"]),
        backbone_b_name=str(cfg["backbone_b"]),
        num_classes=num_classes,
        mode=mode,
        fusion_dim=int(cfg["fusion_dim"]),
        dropout=float(cfg["dropout"]),
        pretrained=pretrained,
        backbone_a_weights=str(cfg.get("backbone_a_weights", "imagenet")),
    )


def save_checkpoint(
    path: str | Path,
    model: MedFusionNet,
    cfg: dict[str, Any],
    task: str,
    mode: str,
    best_val_f1: float,
) -> Path:
    """Save model weights and plain-Python metadata checkpoint."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": dict(cfg),
        "task": str(task),
        "classes": list(cfg["classes"]),
        "mode": str(mode),
        "best_val_f1": float(best_val_f1),
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[MedFusionNet, dict[str, Any]]:
    """Load checkpoint offline (pretrained=False, weights_only=True) and return (model, metadata)."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    cfg = ckpt["config"]
    classes = ckpt["classes"]
    mode = ckpt["mode"]
    model = build_model(cfg, num_classes=len(classes), mode=mode, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    meta = {
        "config": cfg,
        "task": ckpt["task"],
        "classes": classes,
        "mode": mode,
        "best_val_f1": float(ckpt["best_val_f1"]),
    }
    return model, meta
