# MedFusion AI — Multi-Modal Medical Image Classification

**Project ID:** 27ECEBPB07 · B.Tech ECE IV-VIII-B · 2026–27  
**Team:** Naddimulla Thasil (24755A0442), P. Sumanth (24755A0447), K. Siva Prasad (24755A0429)

Config-driven PyTorch framework combining **RadImageNet DenseNet-121** (`backbone_a`) and **EfficientNet-B0** (`backbone_b`) via gated deep feature fusion across MRI, X-Ray, and CT scans, with Grad-CAM explainability and a Streamlit demo.

> **Disclaimer:** Research and educational demo only — **not** for clinical diagnosis or medical use.

---

## 1. Setup

### Local (CPU / Laptop, Python 3.11)
```bash
cd medfusion_ai
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python smoke.py env
```

### Colab / Kaggle GPU
```bash
pip install -q -r requirements-gpu.txt
```

---

## 2. Datasets (`configs/tasks.yaml`)

| Task Key | Modality | Classes | Kaggle Dataset |
|---|---|---|---|
| `brain_tumor` | MRI | `glioma`, `meningioma`, `notumor`, `pituitary` | https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset |
| `pneumonia` | X-Ray | `NORMAL`, `PNEUMONIA` | https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia |
| `bone_fracture` | X-Ray | `fractured`, `not fractured` | https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data |
| `knee_oa` | X-Ray | `Grade 0` – `Grade 4` (`0`–`4`) | https://www.kaggle.com/datasets/tommyngx/kneeoa |
| `kidney_stone` | CT | `Cyst`, `Normal`, `Stone`, `Tumor` | https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone |

Download each dataset into `data/raw/<task_key>/` (e.g., via `kagglehub.dataset_download(...)` or `kaggle datasets download`).

---

## 3. Commands

### Verification Smoke Tests
```bash
python smoke.py env
python smoke.py data
python smoke.py model
python smoke.py e2e
```

### Prepare, Train, and Evaluate
```bash
# Prepare single task or all tasks
python prepare.py --task brain_tumor
python prepare.py --all

# Train & evaluate (fusion mode)
python train.py --task brain_tumor --mode fusion
python evaluate.py --task brain_tumor --mode fusion

# Debug pass (<=100 stratified samples, 1 epoch per stage)
python train.py --task brain_tumor --mode fusion --debug
python evaluate.py --task brain_tumor --mode fusion --debug

# Ablation runs (on brain_tumor and pneumonia)
python train.py --task brain_tumor --mode single_a && python evaluate.py --task brain_tumor --mode single_a
python train.py --task brain_tumor --mode single_b && python evaluate.py --task brain_tumor --mode single_b
python train.py --task pneumonia --mode single_a && python evaluate.py --task pneumonia --mode single_a
python train.py --task pneumonia --mode single_b && python evaluate.py --task pneumonia --mode single_b
```

### Streamlit Demo
```bash
# Full checkpoints
streamlit run app.py

# Debug checkpoint
streamlit run app.py -- --debug
```

---

## 4. Results (Colab T4 GPU, FP32)

| Task | Mode | Accuracy | Macro Precision | Macro Recall | Macro F1 | Best Val Macro F1 |
|---|---|---|---|---|---|---|
| `brain_tumor` | `fusion` | **0.9375** | **0.9413** | **0.9363** | **0.9356** | 0.9853 |
| `brain_tumor` | `single_a` (RadImageNet DenseNet-121) | 0.5720 | 0.5557 | 0.5711 | 0.5518 | 0.6576 |
| `brain_tumor` | `single_b` (EfficientNet-B0) | 0.9356 | 0.9404 | 0.9344 | 0.9338 | 0.9757 |
| `pneumonia` | `fusion` | 0.8657 | 0.9017 | 0.8238 | 0.8439 | 0.9594 |
| `pneumonia` | `single_a` (RadImageNet DenseNet-121) | 0.7848 | 0.7706 | 0.7784 | 0.7737 | 0.8003 |
| `pneumonia` | `single_b` (EfficientNet-B0) | **0.9094** | **0.9244** | **0.8849** | **0.8990** | 0.9500 |
| `bone_fracture` | `fusion` | 0.8942 | 0.9050 | 0.9035 | 0.8942 | 0.9922 |
| `knee_oa` | `fusion` | 0.6298 | 0.6275 | 0.6696 | 0.6394 | 0.5978 |
| `kidney_stone` | `fusion` | 0.9994 | 0.9988 | 0.9997 | 0.9992 | 1.0000 |

- **Ablation Summary:** Dual-backbone `fusion` outperformed both single backbones on `brain_tumor` (`0.9356` vs `0.9338` / `0.5518` macro F1), whereas `single_b` (`EfficientNet-B0`, `0.8990`) outperformed `fusion` (`0.8439`) on `pneumonia`.

---

## 5. Notes & Limitations
- **Grad-CAM Scope:** In `fusion` mode, Grad-CAM visualizes `backbone_a.features.norm5` (DenseNet-121 branch) only.
- **Potential Leakage:** CT kidney slices from one patient may appear across splits, and the bone fracture dataset may include augmented near-copies; MD5 deduplication removes exact file duplicates only.
