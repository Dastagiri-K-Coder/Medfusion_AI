# Spec: Multi-Modal Medical Image Classification (Deep Feature Fusion + Transfer Learning)

Project 27ECEBPB07 · B.Tech ECE IV-VIII-B · 2026–27
Team: Naddimulla Thasil (24755A0442), P. Sumanth (24755A0447), K. Siva Prasad (24755A0429)

One config-driven PyTorch pipeline covers 5 tasks (MRI, X-ray, CT), reporting Accuracy, Precision, Recall and F1, with Grad-CAM and a Streamlit demo.

## 1. Tasks and datasets (kaggle.com/datasets/…)

| key | modality | classes | dataset slug |
|---|---|---|---|
| brain_tumor | MRI | glioma, meningioma, notumor, pituitary | masoudnickparvar/brain-tumor-mri-dataset |
| pneumonia | X-Ray | NORMAL, PNEUMONIA | paultimothymooney/chest-xray-pneumonia |
| bone_fracture | X-Ray | fractured, not fractured | bmadushanirodrigo/fracture-multi-region-x-ray-data |
| knee_oa | X-Ray | Grade 0–4 (KL) | tommyngx/kneeoa |
| kidney_stone | CT | Cyst, Normal, Stone, Tumor | nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone |

## 2. Layout

```text
medfusion_ai/
  configs/tasks.yaml
  medfusion/  __init__.py config.py data.py model.py engine.py infer.py
  prepare.py train.py evaluate.py app.py smoke.py
  requirements.txt requirements-gpu.txt
  data/{raw,cache,manifests,samples}/  checkpoints/  outputs/
```

Imports go one way: `config` ← `data`, `model` ← `engine`, `infer` ← root scripts. `engine` and `infer` never import each other.

## 3. Dependencies

`requirements.txt` (local, Python 3.11):

```text
torch==2.5.1
torchvision==0.20.1
timm==1.0.11
grad-cam==1.5.4
numpy<2
opencv-python<4.11
pandas
scikit-learn
matplotlib
Pillow
PyYAML
tqdm
streamlit
huggingface_hub<1.0
```

`requirements-gpu.txt` (Colab/Kaggle): `timm==1.0.11`, `grad-cam==1.5.4`, and `huggingface_hub<1.0` only. Keep the preinstalled torch and NumPy.

## 4. Config

`defaults` are merged into each task. Write learning rates as decimals: PyYAML reads `1e-3` as a string.

```yaml
defaults: {img_size: 224, clahe: true, backbone_a: densenet121, backbone_a_weights: radimagenet,
  backbone_b: efficientnet_b0, fusion_dim: 512, dropout: 0.3, batch_size: 32,
  stage1_epochs: 2, stage2_epochs: 6, lr_stage1: 0.001, lr_stage2: 0.0001, patience: 3}
tasks:
  brain_tumor:
    display_name: Brain Tumour
    modality: MRI
    classes: [glioma, meningioma, notumor, pituitary]
    folder_map: {glioma: 0, meningioma: 1, notumor: 2, pituitary: 3}
  # other 4 tasks: same shape
```

`folder_map` maps raw folder names to class indices. Set it after listing the downloaded folders (Knee OA names may not match the class labels).

## 5. Data (`data.py`, `prepare.py`)

- `load_rgb`: grayscale, RGBA or 16-bit (min-max scaled) to 8-bit RGB.
- `base_preprocess`: `load_rgb` → resize to img_size → `cv2` CLAHE (clip 2.0, grid 8×8) on the LAB L channel. It is deterministic and shared by caching and inference.
- `prepare.py` runs `base_preprocess` once per image, saves PNGs to `data/cache/<task>/`, and writes `data/manifests/<task>.csv` (`image_path,label_idx,label_name,split`, relative paths). It copies a few test images to `data/samples/<task>/`.
- Splits: skip unreadable files; drop exact duplicates by MD5 (keep the test copy). Keep a shipped test set. With no test set, split 70/15/15 stratified. If val is missing or under 5% of the data, merge it into train and carve 15% again (the pneumonia set ships only 16 val images).
- Pneumonia: group train/val by the `person<N>` filename ID so one patient is not in both.
- Runtime transforms (torchvision v2): train adds horizontal flip and small affine (±10°, 5% shift, 0.9–1.1 scale); all splits convert to float and ImageNet-normalize.
- Loaders: `drop_last=True` for train (BatchNorm), 2 workers, inverse-frequency class weights from train.

## 6. Model (`model.py`)

- Backbones: `timm.create_model(name, pretrained=…, num_classes=0)`, stored directly as `backbone_a` (1024-d) and `backbone_b` (1280-d). When `backbone_a_weights: radimagenet`, initialize `backbone_a` (`densenet121`) with `Lab-Rasool/RadImageNet` (`DenseNet121.pt`) radiology weights via `huggingface_hub<1.0` (falling back to ImageNet if unavailable).
- Fusion: LayerNorm each → concat (2304) → multiply by gate `Linear(2304,144)-ReLU-Linear(144,2304)-Sigmoid` → `Linear(2304,512)-BatchNorm1d-SiLU-Dropout` → `Linear(512,C)`.
- `single_a` / `single_b`: build one backbone; LayerNorm → projection → head, no gate.
- Stage 1: freeze backbones and keep them in `eval()` so BatchNorm statistics do not drift.
- Stage 2: unfreeze A `features.denseblock4`, `features.norm5`; B `blocks[-2:]`, `conv_head`, `bn2`. Other backbone layers stay frozen and in `eval()`.
- `build_model`, `save_checkpoint` and `load_checkpoint` live here. Loading uses `pretrained=False` (works offline) and `torch.load(..., weights_only=True)`.
- Checkpoint: state dict, merged config, task key, class names, mode, best val F1 (plain `float`).

## 7. Training, evaluation, inference

- AdamW, weighted cross-entropy, FP32 (`use_amp = False`, avoiding T4 FP16 overflow with RadImageNet DenseNet-121). Stage 2 gets a new optimizer and cosine schedule. Early stop and keep the best checkpoint by val macro F1.
- Files: `checkpoints/<task>_<mode>.pt`, plus `_debug` for debug runs. Outputs use the same stem: history CSV, metrics JSON (accuracy, macro/weighted P/R/F1, per class), confusion matrix PNG, training curves PNG.
- Grad-CAM target: `backbone_a.features.norm5` (`backbone_b.bn2` for single_b). In fusion mode the heatmap explains only the DenseNet branch; say so in the report.
- App: task selector, upload or sample image, preprocessed scan beside heatmap, prediction and probabilities, performance tab. Cache models with `st.cache_resource`.

## 8. Report notes

- Ablation: fusion vs single_a vs single_b on brain_tumor and pneumonia. Report the result as measured; fusion may not win.
- Possible leakage: CT slices from one patient can land in different splits, and the fracture set may contain augmented near-copies. MD5 removes only exact copies. State this as a limitation and treat near-100% scores with suspicion.
- Research demo only, not for clinical use (show this in the app).

## 9. Team

1: config, data, model. 2: engine, train, evaluate, GPU runs. 3: datasets, prepare, infer, app, report.
