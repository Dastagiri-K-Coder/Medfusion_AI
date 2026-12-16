<div align="center">

# 🩺 MedFusion AI
### AI-Based Multi-Modal Medical Image Analysis and Disease Classification Using Deep Feature Fusion and Transfer Learning

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.5](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![timm](https://img.shields.io/badge/timm-1.0.11-blueviolet)](https://github.com/huggingface/pytorch-image-models)
[![Streamlit](https://img.shields.io/badge/Streamlit-Demo_App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Project ID](https://img.shields.io/badge/Project-27ECEBPB07-0F766E)](#team)

**One unified, config-driven PyTorch pipeline across MRI, X-Ray, and CT imaging — combining RadImageNet DenseNet-121 and EfficientNet-B0 with gated deep feature fusion, Grad-CAM explainability, and an interactive Streamlit diagnostic demo.**

> ⚠️ **Disclaimer:** *Research and educational prototype only — **not** validated or intended for clinical diagnosis.*

</div>

---

## 📋 Overview

Medical imaging tasks span distinct modalities (**MRI**, **X-Ray**, **CT**) and heterogeneous resolutions, bit depths, and class distributions. **MedFusion AI** standardizes preprocessing, training, evaluation, and explainable inference behind a single YAML configuration (`medfusion_ai/configs/tasks.yaml`):

- **Deterministic Medical Preprocessing:** Converts grayscale, RGBA, and 16-bit scans to 8-bit RGB, resizes to `224×224`, and enhances local contrast via **CLAHE** (`clipLimit=2.0`, `8×8` grid) on the LAB luminance channel.
- **Dual-Backbone Gated Feature Fusion:** Pairs domain-pretrained **RadImageNet DenseNet-121** (`1024-d`) with **ImageNet EfficientNet-B0** (`1280-d`) through `LayerNorm`, channel concatenation (`2304-d`), a learnable **squeeze-style sigmoid feature gate** (`2304 → 144 → 2304`), and a `512-d` `BatchNorm1d + SiLU + Dropout` projection head.
- **Two-Stage Transfer Learning (FP32):**
  - **Stage 1:** Trains the fusion gate and classifier head while keeping both backbones frozen in `eval()` mode (preventing BatchNorm drift).
  - **Stage 2:** Unfreezes top semantic blocks (`features.denseblock4`, `features.norm5` on DenseNet-121; `blocks[-2:]`, `conv_head`, `bn2` on EfficientNet-B0) with cosine annealing and early stopping on validation macro F1.
- **Leakage-Aware Data Pipeline:** Drops unreadable files, removes exact duplicates by MD5 (preserving shipped test splits), merges tiny validation sets (`<5%`), and groups `pneumonia` splits by `person<N>` patient ID.
- **Explainable Inference:** Generates **Grad-CAM** overlays alongside class probabilities in under `500 ms` per scan on CPU.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A["Input Scan (MRI / X-Ray / CT)"] --> B["RGB + Resize 224x224 + LAB CLAHE"]
    B --> C["Backbone A: RadImageNet DenseNet-121 (1024-d)"]
    B --> D["Backbone B: EfficientNet-B0 (1280-d)"]
    C --> E["LayerNorm"]
    D --> F["LayerNorm"]
    E --> G["Concat (2304-d)"]
    F --> G
    G --> H["Sigmoid Feature Gate (2304 -> 144 -> 2304)"]
    G --> I["Element-wise Gating"]
    H --> I
    I --> J["Linear(2304->512) + BN + SiLU + Dropout"]
    J --> K["Task Head -> Class Probabilities"]
    C -. "features.norm5" .-> L["Grad-CAM Heatmap Overlay"]
```

---

## 🧬 Supported Tasks & Datasets

| Task Key | Condition | Modality | Classes | Kaggle Dataset |
|---|---|---|---|---|
| `brain_tumor` | Brain Tumour | MRI | `glioma`, `meningioma`, `notumor`, `pituitary` | [brain-tumor-mri-dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) |
| `pneumonia` | Pneumonia | X-Ray | `NORMAL`, `PNEUMONIA` | [chest-xray-pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |
| `bone_fracture` | Bone Fracture | X-Ray | `fractured`, `not fractured` | [fracture-multi-region-x-ray-data](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data) |
| `knee_oa` | Knee Osteoarthritis | X-Ray | `Grade 0` – `Grade 4` (KL) | [kneeoa](https://www.kaggle.com/datasets/tommyngx/kneeoa) |
| `kidney_stone` | Kidney Stone / Cyst / Tumor | CT | `Cyst`, `Normal`, `Stone`, `Tumor` | [ct-kidney-dataset](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone) |

---

## 📊 Experimental Results (Colab T4 GPU, FP32)

All 5 tasks and `single_a` / `single_b` ablations were trained in FP32 on an NVIDIA Tesla T4 (`15 GB` VRAM) and evaluated on held-out test splits:

| Task | Mode | Accuracy | Macro Precision | Macro Recall | Macro F1 | Best Val Macro F1 |
|---|---|---:|---:|---:|---:|---:|
| **`brain_tumor`** | **`fusion`** | **0.9375** | **0.9413** | **0.9363** | **0.9356** | 0.9853 |
| `brain_tumor` | `single_a` (RadImageNet DenseNet-121) | 0.5720 | 0.5557 | 0.5711 | 0.5518 | 0.6576 |
| `brain_tumor` | `single_b` (EfficientNet-B0) | 0.9356 | 0.9404 | 0.9344 | 0.9338 | 0.9757 |
| `pneumonia` | `fusion` | 0.8657 | 0.9017 | 0.8238 | 0.8439 | 0.9594 |
| `pneumonia` | `single_a` (RadImageNet DenseNet-121) | 0.7848 | 0.7706 | 0.7784 | 0.7737 | 0.8003 |
| **`pneumonia`** | **`single_b` (EfficientNet-B0)** | **0.9094** | **0.9244** | **0.8849** | **0.8990** | 0.9500 |
| `bone_fracture` | `fusion` | 0.8942 | 0.9050 | 0.9035 | 0.8942 | 0.9922 |
| `knee_oa` | `fusion` | 0.6298 | 0.6275 | 0.6696 | 0.6394 | 0.5978 |
| `kidney_stone` | `fusion` | 0.9994 | 0.9988 | 0.9997 | 0.9992 | 1.0000 |

<details>
<summary><b>View Confusion Matrices & Training Curves</b></summary>

| Brain Tumour (Fusion) | Pneumonia (Fusion) |
|---|---|
| ![Brain Tumour CM](medfusion_ai/outputs/brain_tumor_fusion_cm.png) | ![Pneumonia CM](medfusion_ai/outputs/pneumonia_fusion_cm.png) |
| ![Brain Tumour Curves](medfusion_ai/outputs/brain_tumor_fusion_curves.png) | ![Pneumonia Curves](medfusion_ai/outputs/pneumonia_fusion_curves.png) |

| Bone Fracture (Fusion) | Knee OA (Fusion) | Kidney Stone (Fusion) |
|---|---|---|
| ![Bone Fracture CM](medfusion_ai/outputs/bone_fracture_fusion_cm.png) | ![Knee OA CM](medfusion_ai/outputs/knee_oa_fusion_cm.png) | ![Kidney Stone CM](medfusion_ai/outputs/kidney_stone_fusion_cm.png) |

</details>

### Key Observations & Limitations
- **Ablation Findings:** Dual-backbone `fusion` improved performance on `brain_tumor` (`0.9356` vs `0.9338` / `0.5518` macro F1), whereas `single_b` (`EfficientNet-B0`, `0.8990`) outperformed `fusion` (`0.8439`) on `pneumonia`.
- **Grad-CAM Scope:** In `fusion` mode, Grad-CAM explains the DenseNet-121 branch (`backbone_a.features.norm5`).
- **Dataset Leakage Caveat:** Adjacent CT slices from the same patient (`kidney_stone`) or augmented near-duplicates (`bone_fracture`) can inflate validation/test scores because MD5 deduplication removes exact byte-identical files only.

---

## 🚀 Quickstart

### 1. Local Setup (CPU / Offline Demo)
```bash
git clone https://github.com/Dastagiri-K-Coder/Medfusion_AI.git
cd Medfusion_AI/medfusion_ai

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Obtain Trained Checkpoints
Place the trained `*.pt` weights (`brain_tumor_fusion.pt`, `pneumonia_fusion.pt`, `bone_fracture_fusion.pt`, `knee_oa_fusion.pt`, `kidney_stone_fusion.pt`) into `medfusion_ai/checkpoints/` — either by running [medfusion_ai/train_colab_kaggle.ipynb](medfusion_ai/train_colab_kaggle.ipynb) on a free Colab T4 GPU (`~30 min`) or extracting your `results_bundle.zip` into `medfusion_ai/`:
```bash
unzip results_bundle.zip -d medfusion_ai/
```

### 3. Launch the Streamlit App
```bash
cd medfusion_ai
streamlit run app.py
```
Select any of the 5 tasks, upload a scan or pick a bundled sample from `data/samples/`, and inspect the CLAHE-preprocessed scan, Grad-CAM overlay, class probabilities, and test performance metrics offline (`~220–465 ms` per prediction on CPU).

---

## 🛠️ CLI & GPU Training Workflow

### Smoke Tests
```bash
cd medfusion_ai
python smoke.py env     # Python 3.11, imports, CUDA availability
python smoke.py data    # Preprocessing, MD5 dedup, split leakage & tensor checks
python smoke.py model   # Forward/backward, Stage 1/2 freezing, checkpoint parity
python smoke.py e2e     # End-to-end prepare -> train -> evaluate -> Grad-CAM
```

### Train & Evaluate on Colab / Kaggle GPU
Use [medfusion_ai/train_colab_kaggle.ipynb](medfusion_ai/train_colab_kaggle.ipynb) (configured for T4 GPU in FP32 with automatic Google Drive backup) or run via CLI:
```bash
pip install -r requirements-gpu.txt
python prepare.py --all
python train.py --task brain_tumor --mode fusion
python evaluate.py --task brain_tumor --mode fusion
```

---

## 📁 Repository Structure

```text
Disease_Detection/
├── README.md
├── implementation_plan.md
├── task.md
└── medfusion_ai/
    ├── configs/tasks.yaml          # Unified task, model, and training hyperparameters
    ├── medfusion/
    │   ├── config.py               # Config merging, validation, seeding
    │   ├── data.py                 # RGB/16-bit loading, CLAHE, v2 transforms, DataLoaders
    │   ├── model.py                # MedFusionNet (RadImageNet DenseNet-121 + EfficientNet-B0)
    │   ├── engine.py               # 2-stage FP32 trainer, evaluator, metrics & plot exports
    │   └── infer.py                # Deterministic inference + Grad-CAM overlay
    ├── prepare.py                  # Deduplication, patient-grouped splits, PNG caching
    ├── train.py                    # Training CLI (--task, --mode, --debug)
    ├── evaluate.py                 # Evaluation CLI (--task, --mode, --debug)
    ├── app.py                      # Streamlit multi-modal demo & metrics viewer
    ├── smoke.py                    # 4-stage verification suite
    ├── train_colab_kaggle.ipynb    # Ready-to-run Colab T4 GPU notebook
    ├── data/samples/               # Curated test scans per task for offline demo
    └── outputs/                    # Test metrics JSONs, confusion matrices, training curves
```

---

## 👥 Team

**Course:** B.Tech ECE · Year IV · Sem VIII · Section B (`2026–2027`) · **Project ID:** `27ECEBPB07`

| S.No | Name | Roll Number |
|---|---|---|
| 1 | **Naddimulla Thasil** | `24755A0442` |
| 2 | **P. Sumanth** | `24755A0447` |
| 3 | **K. Siva Prasad** | `24755A0429` |
