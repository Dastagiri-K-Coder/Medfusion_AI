"""Streamlit multi-modal medical image analysis and Grad-CAM demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from medfusion.config import PROJECT_ROOT, list_tasks, load_config
from medfusion.infer import load_infer_model, predict_with_model


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--debug", action="store_true", help="Load *_debug checkpoints and metrics")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project root directory")
    args, _ = parser.parse_known_args()
    return args


@st.cache_resource
def _cached_model(ckpt_path_str: str) -> tuple[Any, dict[str, Any]]:
    return load_infer_model(ckpt_path_str, device="cpu")


def _stem(task: str, mode: str, debug: bool) -> str:
    return f"{task}_{mode}{'_debug' if debug else ''}"


def _list_samples(root: Path, task: str) -> list[Path]:
    sample_dir = root / "data" / "samples" / task
    if not sample_dir.exists():
        return []
    return sorted([p for p in sample_dir.iterdir() if p.is_file()])


def _load_metrics(root: Path, stem: str) -> dict[str, Any] | None:
    path = root / "outputs" / f"{stem}_metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    args = _parse_args()
    root = Path(args.root)
    debug = bool(args.debug)

    st.set_page_config(page_title="MedFusion AI (27ECEBPB07)", layout="wide")
    st.title("AI-Based Multi-Modal Medical Image Analysis")
    st.warning("Research demo only — NOT for clinical diagnosis or medical decision-making.")

    tasks = list_tasks()
    task_labels = {t: f"{load_config(t)['display_name']} ({load_config(t)['modality']})" for t in tasks}

    with st.sidebar:
        selected_task = st.selectbox("Diagnostic Task", tasks, format_func=lambda k: task_labels[k])
        mode = st.selectbox("Model Mode", ["fusion", "single_a", "single_b"])
        if debug:
            st.info("Debug mode active (`*_debug` artifacts)")

    cfg = load_config(selected_task)
    stem = _stem(selected_task, mode, debug)
    ckpt_path = root / "checkpoints" / f"{stem}.pt"

    tab_infer, tab_perf = st.tabs(["Prediction & Grad-CAM", "Performance & Metrics"])

    with tab_infer:
        samples = _list_samples(root, selected_task)
        source_choice = st.radio(
            "Image Input",
            ["Upload Image", "Sample Image"] if samples else ["Upload Image"],
            horizontal=True,
        )

        image_input: np.ndarray | None = None
        if source_choice == "Upload Image":
            uploaded = st.file_uploader("Upload MRI / X-Ray / CT Scan", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
            if uploaded is not None:
                with Image.open(uploaded) as img:
                    image_input = np.asarray(img)
        else:
            sample_path = st.selectbox(
                "Choose Sample",
                samples,
                format_func=lambda p: p.name,
                key=f"sample_{selected_task}",
            )
            if sample_path is not None:
                with Image.open(sample_path) as img:
                    image_input = np.asarray(img)

        if not ckpt_path.exists():
            st.error(f"Checkpoint not found: `{ckpt_path.relative_to(root)}`")
        elif image_input is not None:
            model, meta = _cached_model(str(ckpt_path))
            result = predict_with_model(image_input, model, meta, device="cpu")

            col_scan, col_cam = st.columns(2)
            with col_scan:
                st.image(result["preprocessed_image"], caption="Preprocessed Scan (CLAHE)", width="stretch")
            with col_cam:
                cam_note = (
                    "Grad-CAM (DenseNet-121 branch)"
                    if mode == "fusion"
                    else f"Grad-CAM ({result['gradcam_target']})"
                )
                st.image(result["heatmap_overlay"], caption=cam_note, width="stretch")

            m1, m2, m3 = st.columns(3)
            m1.metric("Prediction", result["predicted_class"])
            m2.metric("Confidence", f"{result['confidence'] * 100:.2f}%")
            m3.metric("CPU Latency", f"{result['latency_ms']:.1f} ms")

            prob_df = pd.DataFrame(
                [{"Class": k, "Probability": v} for k, v in result["probabilities"].items()]
            ).sort_values("Probability", ascending=False)
            st.bar_chart(prob_df.set_index("Class"))

    with tab_perf:
        metrics = _load_metrics(root, stem)
        if metrics is None:
            st.info(f"No evaluation metrics found for `{stem}` yet.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            c2.metric("Macro Precision", f"{metrics['macro_precision']:.4f}")
            c3.metric("Macro Recall", f"{metrics['macro_recall']:.4f}")
            c4.metric("Macro F1", f"{metrics['macro_f1']:.4f}")

            per_cls = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
            st.subheader("Per-Class Metrics")
            st.dataframe(per_cls, width="stretch")

            cm_path = root / "outputs" / f"{stem}_cm.png"
            curves_path = root / "outputs" / f"{stem}_curves.png"
            p1, p2 = st.columns(2)
            if cm_path.exists():
                p1.image(str(cm_path), caption="Confusion Matrix", width="stretch")
            if curves_path.exists():
                p2.image(str(curves_path), caption="Training Curves", width="stretch")


if __name__ == "__main__":
    main()
