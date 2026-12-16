"""Interactive Streamlit UI for MedFusion AI multi-modal medical image analysis."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from medfusion.config import PROJECT_ROOT, list_tasks, load_config
from medfusion.infer import load_infer_model, predict_with_model

TASK_ICONS = {
    "brain_tumor": "🧠",
    "pneumonia": "🫁",
    "bone_fracture": "🦴",
    "knee_oa": "🦵",
    "kidney_stone": "🫘",
}

MODE_SHORT = {
    "fusion": "fusion — Dual-Backbone Fusion",
    "single_a": "single_a — DenseNet-121",
    "single_b": "single_b — EfficientNet-B0",
}

MODE_LABELS = {
    "fusion": "MedFusionNet · Dual-Backbone Gated Fusion (RadImageNet DenseNet-121 + EfficientNet-B0)",
    "single_a": "MedFusionNet · Single-A Ablation (RadImageNet DenseNet-121)",
    "single_b": "MedFusionNet · Single-B Ablation (EfficientNet-B0)",
}

CUSTOM_CSS = """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0f766e 100%);
        padding: 1.3rem 1.6rem;
        border-radius: 14px;
        color: #f8fafc;
        border: 1px solid rgba(255, 255, 255, 0.12);
        margin-bottom: 0.9rem;
    }
    .hero-title { font-size: 1.65rem; font-weight: 700; margin: 0; letter-spacing: -0.02em; }
    .hero-sub { font-size: 0.92rem; color: #cbd5e1; margin-top: 0.35rem; margin-bottom: 0; }
    .badge-row { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 0.7rem; }
    .pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.12);
        color: #e2e8f0;
        border: 1px solid rgba(255, 255, 255, 0.15);
    }
    .pred-banner {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        background: rgba(15, 118, 110, 0.12);
        border: 1px solid rgba(20, 184, 166, 0.45);
        margin-top: 0.5rem;
        margin-bottom: 0.9rem;
    }
    .pred-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; opacity: 0.85; }
    .pred-value { font-size: 1.55rem; font-weight: 700; margin-top: 0.15rem; }
    .disclaimer-bar {
        font-size: 0.82rem;
        padding: 0.55rem 0.9rem;
        border-radius: 8px;
        background: rgba(245, 158, 11, 0.12);
        border-left: 4px solid #f59e0b;
        margin-bottom: 1rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.22);
        padding: 0.75rem 0.95rem;
        border-radius: 10px;
    }
</style>
"""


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


def _load_all_metrics(root: Path, debug: bool) -> pd.DataFrame:
    out_dir = root / "outputs"
    if not out_dir.exists():
        return pd.DataFrame()
    rows = []
    for path in sorted(out_dir.glob("*_metrics.json")):
        is_dbg = "_debug_" in path.name
        if is_dbg != debug:
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "Task": d.get("display_name", d["task"]),
                "Key": d["task"],
                "Modality": d.get("modality", ""),
                "Mode": d["mode"],
                "Accuracy": round(float(d["accuracy"]), 4),
                "Macro Precision": round(float(d["macro_precision"]), 4),
                "Macro Recall": round(float(d["macro_recall"]), 4),
                "Macro F1": round(float(d["macro_f1"]), 4),
                "Test Samples": int(d.get("test_samples", 0)),
            }
        )
    return pd.DataFrame(rows)


def _image_to_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    args = _parse_args()
    root = Path(args.root)
    debug = bool(args.debug)

    st.set_page_config(
        page_title="MedFusion AI · Multi-Modal Diagnostics",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    tasks = list_tasks()
    task_cfgs = {t: load_config(t) for t in tasks}
    task_labels = {
        t: f"{TASK_ICONS.get(t, '🩻')} {task_cfgs[t]['display_name']} ({task_cfgs[t]['modality']})"
        for t in tasks
    }

    with st.sidebar:
        st.markdown("## 🩺 MedFusion AI")
        st.caption("Project `27ECEBPB07` · Multi-Modal Deep Feature Fusion")
        selected_task = st.selectbox("Diagnostic Task", tasks, format_func=lambda k: task_labels.get(k, k), key="selected_task")
        cfg = task_cfgs[selected_task]

        available_modes = [
            m for m in ("fusion", "single_a", "single_b")
            if (root / "checkpoints" / f"{_stem(selected_task, m, debug)}.pt").exists()
        ]
        mode_options = available_modes or ["fusion", "single_a", "single_b"]
        mode = st.selectbox(
            "Model Architecture",
            mode_options,
            format_func=lambda m: MODE_SHORT.get(m, m),
            key=f"mode_{selected_task}",
        )

        st.divider()
        st.markdown("**Explainability Controls**")
        cam_target_choice = st.selectbox(
            "Grad-CAM Target Class",
            ["Auto (Predicted)", *cfg["classes"]],
            key=f"cam_cls_{selected_task}",
        )
        cam_alpha = st.slider("Heatmap Overlay Opacity", min_value=0.15, max_value=0.85, value=0.50, step=0.05)
        show_original = st.toggle("Show Original Input Scan", value=True)
        if debug:
            st.info("Debug mode active (`*_debug` artifacts)")

        stem = _stem(selected_task, mode, debug)
        ckpt_path = root / "checkpoints" / f"{stem}.pt"
        ckpt_size_mb = ckpt_path.stat().st_size / (1024 * 1024) if ckpt_path.exists() else 0.0

        st.divider()
        st.markdown("**Active Checkpoint & Specs**")
        st.markdown(
            f"- **Model Class:** `MedFusionNet`\n"
            f"- **Checkpoint:** `checkpoints/{stem}.pt`"
            + (f" (`{ckpt_size_mb:.1f} MB`)" if ckpt_path.exists() else " *(missing)*")
            + f"\n- **Modality:** `{cfg['modality']}`\n"
            f"- **Classes ({len(cfg['classes'])}):** {', '.join(cfg['classes'])}\n"
            f"- **Input:** `{cfg['img_size']}×{cfg['img_size']}` + CLAHE\n"
            f"- **Backbone A:** `{cfg['backbone_a']}` ({cfg.get('backbone_a_weights', 'imagenet')})\n"
            f"- **Backbone B:** `{cfg['backbone_b']}`"
        )

    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-title">{TASK_ICONS.get(selected_task, '🩺')} {cfg['display_name']} Analysis</div>
            <div class="hero-sub">{MODE_LABELS.get(mode, mode)}</div>
            <div class="badge-row">
                <span class="pill">Modality: {cfg['modality']}</span>
                <span class="pill">Classes: {len(cfg['classes'])}</span>
                <span class="pill">Checkpoint: {stem}.pt</span>
                <span class="pill">CLAHE + Grad-CAM</span>
            </div>
        </div>
        <div class="disclaimer-bar">
            ⚠️ <strong>Research Demo Only:</strong> Automated predictions and Grad-CAM heatmaps are for academic evaluation and <strong>must not</strong> be used for clinical diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_infer, tab_perf, tab_arch = st.tabs(
        ["🔬 Prediction & Grad-CAM", "📊 Benchmark & Ablation", "🧠 Architecture & Registry"]
    )

    with tab_infer:
        samples = _list_samples(root, selected_task)
        source_options = ["Sample Image", "Upload Image"] if samples else ["Upload Image"]

        ctrl_left, ctrl_right = st.columns([1.15, 2.0])
        with ctrl_left:
            source_choice = st.radio("Scan Source", source_options, index=0, horizontal=True)

        image_input: np.ndarray | None = None
        source_name = "uploaded_scan"
        with ctrl_right:
            if source_choice == "Upload Image":
                uploaded = st.file_uploader(
                    "Upload MRI / X-Ray / CT Scan",
                    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                )
                if uploaded is not None:
                    source_name = uploaded.name
                    with Image.open(uploaded) as img:
                        image_input = np.asarray(img)
            else:
                sample_path = st.selectbox(
                    "Choose Sample Scan",
                    samples,
                    format_func=lambda p: p.name,
                    key=f"sample_{selected_task}",
                )
                if sample_path is not None:
                    source_name = sample_path.name
                    with Image.open(sample_path) as img:
                        image_input = np.asarray(img)

        target_idx = None if cam_target_choice == "Auto (Predicted)" else cfg["classes"].index(cam_target_choice)

        if not ckpt_path.exists():
            st.error(f"Checkpoint not found: `{ckpt_path.relative_to(root)}`")
        elif image_input is not None:
            model, meta = _cached_model(str(ckpt_path))
            result = predict_with_model(
                image_input,
                model,
                meta,
                device="cpu",
                target_class_idx=target_idx,
                cam_alpha=cam_alpha,
            )

            conf_pct = result["confidence"] * 100.0
            conf_tier = "High Confidence" if conf_pct >= 80 else ("Moderate Confidence" if conf_pct >= 55 else "Low Confidence")

            cam_caption = (
                f"Grad-CAM ({'DenseNet-121 branch' if mode == 'fusion' else result['gradcam_target']} · target: {result['cam_class']})"
            )
            if show_original:
                c_orig, c_clahe, c_cam = st.columns(3)
                c_orig.image(image_input, caption=f"Original ({source_name})", width="stretch")
                c_clahe.image(result["preprocessed_image"], caption="CLAHE Preprocessed (224×224)", width="stretch")
                c_cam.image(result["heatmap_overlay"], caption=cam_caption, width="stretch")
            else:
                c_clahe, c_cam = st.columns(2)
                c_clahe.image(result["preprocessed_image"], caption="CLAHE Preprocessed (224×224)", width="stretch")
                c_cam.image(result["heatmap_overlay"], caption=cam_caption, width="stretch")

            st.markdown(
                f"""
                <div class="pred-banner">
                    <div class="pred-label">Primary Model Prediction · {conf_tier}</div>
                    <div class="pred-value">{result['predicted_class']} ({conf_pct:.2f}%)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Prediction", result["predicted_class"])
            m2.metric("Confidence", f"{conf_pct:.2f}%")
            m3.metric("CPU Latency", f"{result['latency_ms']:.1f} ms")

            prob_rows = sorted(
                [{"Class": k, "Probability": v, "Confidence (%)": round(v * 100.0, 2)} for k, v in result["probabilities"].items()],
                key=lambda r: r["Probability"],
                reverse=True,
            )
            prob_df = pd.DataFrame(prob_rows)

            ch_col, tbl_col = st.columns([1.4, 1.0])
            with ch_col:
                st.subheader("Class Probability Distribution")
                st.bar_chart(prob_df.set_index("Class")[["Probability"]])
            with tbl_col:
                st.subheader("Prediction Details")
                st.dataframe(prob_df[["Class", "Confidence (%)"]], width="stretch", hide_index=True)

                report_payload = {
                    "task": selected_task,
                    "mode": mode,
                    "checkpoint": f"checkpoints/{stem}.pt",
                    "source": source_name,
                    "predicted_class": result["predicted_class"],
                    "cam_target_class": result["cam_class"],
                    "confidence": round(result["confidence"], 6),
                    "latency_ms": round(result["latency_ms"], 2),
                    "gradcam_target": result["gradcam_target"],
                    "probabilities": result["probabilities"],
                }
                dl1, dl2 = st.columns(2)
                dl1.download_button(
                    "Download JSON",
                    data=json.dumps(report_payload, indent=2),
                    file_name=f"{selected_task}_{mode}_prediction.json",
                    mime="application/json",
                    width="stretch",
                )
                dl2.download_button(
                    "Download Grad-CAM",
                    data=_image_to_png_bytes(result["heatmap_overlay"]),
                    file_name=f"{selected_task}_{mode}_gradcam.png",
                    mime="image/png",
                    width="stretch",
                )

            if len(available_modes) > 1:
                with st.expander("⚖️ Compare Fusion vs Single-Backbone Ablations on This Scan"):
                    comp_cols = st.columns(len(available_modes))
                    for col, m_name in zip(comp_cols, available_modes):
                        m_ckpt = root / "checkpoints" / f"{_stem(selected_task, m_name, debug)}.pt"
                        m_model, m_meta = _cached_model(str(m_ckpt))
                        m_res = predict_with_model(
                            image_input, m_model, m_meta, device="cpu", target_class_idx=target_idx, cam_alpha=cam_alpha
                        )
                        col.markdown(f"**`{m_name}`**")
                        col.image(m_res["heatmap_overlay"], caption=f"{m_res['predicted_class']} ({m_res['confidence']*100:.1f}%)", width="stretch")
                        col.caption(f"Latency: {m_res['latency_ms']:.1f} ms")

            if samples:
                with st.expander(f"🗂️ Batch Preview All {len(samples)} Samples for {cfg['display_name']}"):
                    if st.button("Run Batch Sample Check", key=f"batch_{selected_task}_{mode}"):
                        batch_rows = []
                        for s_path in samples:
                            with Image.open(s_path) as s_img:
                                s_arr = np.asarray(s_img)
                            s_res = predict_with_model(s_arr, model, meta, device="cpu", cam_alpha=cam_alpha)
                            batch_rows.append(
                                {
                                    "Sample": s_path.name,
                                    "Predicted": s_res["predicted_class"],
                                    "Confidence (%)": round(s_res["confidence"] * 100.0, 2),
                                    "Latency (ms)": round(s_res["latency_ms"], 1),
                                }
                            )
                        st.dataframe(pd.DataFrame(batch_rows), width="stretch", hide_index=True)
        else:
            st.info("Upload a medical scan above to run inference and Grad-CAM.")

    with tab_perf:
        metrics = _load_metrics(root, stem)
        if metrics is None:
            st.info(f"No evaluation metrics found for `{stem}` yet.")
        else:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            c2.metric("Macro Precision", f"{metrics['macro_precision']:.4f}")
            c3.metric("Macro Recall", f"{metrics['macro_recall']:.4f}")
            c4.metric("Macro F1", f"{metrics['macro_f1']:.4f}")
            c5.metric("Test Samples", f"{metrics.get('test_samples', '-')}")

            per_cls = pd.DataFrame.from_dict(metrics["per_class"], orient="index")
            st.subheader("Per-Class Test Breakdown")
            st.dataframe(per_cls, width="stretch")

            cm_path = root / "outputs" / f"{stem}_cm.png"
            curves_path = root / "outputs" / f"{stem}_curves.png"
            p1, p2 = st.columns(2)
            if cm_path.exists():
                p1.image(str(cm_path), caption="Test Confusion Matrix", width="stretch")
            if curves_path.exists():
                p2.image(str(curves_path), caption="Two-Stage Training Curves", width="stretch")

        all_df = _load_all_metrics(root, debug=debug)
        if not all_df.empty:
            st.divider()
            st.subheader("All Evaluated Tasks & Ablation Comparison")
            st.dataframe(all_df, width="stretch", hide_index=True)

            fusion_df = all_df[all_df["Mode"] == "fusion"].set_index("Task")[["Accuracy", "Macro F1"]]
            if not fusion_df.empty:
                st.bar_chart(fusion_df)

    with tab_arch:
        st.subheader("Saved Model Checkpoints Registry")
        ckpt_dir = root / "checkpoints"
        if ckpt_dir.exists():
            ckpt_rows = [
                {
                    "Checkpoint File": f"medfusion_ai/checkpoints/{p.name}",
                    "Size (MB)": round(p.stat().st_size / (1024 * 1024), 2),
                }
                for p in sorted(ckpt_dir.glob("*.pt"))
                if ("_debug" in p.name) == debug
            ]
            if ckpt_rows:
                st.dataframe(pd.DataFrame(ckpt_rows), width="stretch", hide_index=True)

        st.subheader("Dual-Backbone Gated Feature Fusion")
        st.markdown(
            """
            1. **Preprocessing:** Converts grayscale, RGBA, or 16-bit medical scans to 8-bit RGB (`224×224`) and applies deterministic **CLAHE** (`clipLimit=2.0`, `8×8`) on the LAB L-channel.
            2. **Transfer Learning Backbones (`MedFusionNet` in `medfusion/model.py`):**
               - **Backbone A:** `densenet121` initialized with **RadImageNet** (`1.35M+` CT/MRI/US scans, `1024-d`).
               - **Backbone B:** `efficientnet_b0` (`1280-d`).
            3. **Gated Fusion Head:** `LayerNorm` on each branch → concat (`2304-d`) → sigmoid attention gate (`2304 → 144 → 2304`) → `Linear(2304→512) + BatchNorm1d + SiLU + Dropout` → classifier.
            4. **Two-Stage FP32 Training:** Stage 1 trains the fusion head with frozen `eval()` backbones; Stage 2 unfreezes top layers (`denseblock4`, `norm5` & `blocks[-2:]`, `conv_head`, `bn2`) with cosine annealing.
            5. **Important Notes:**
               - In `fusion` mode, Grad-CAM visualizes `backbone_a.features.norm5` (DenseNet-121 branch).
               - Near-100% scores on `kidney_stone` reflect adjacent CT slices from the same patient across splits; MD5 deduplication removes exact byte-identical duplicates only.
            """
        )


if __name__ == "__main__":
    main()
