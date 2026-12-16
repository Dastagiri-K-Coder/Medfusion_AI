# Build Checklist (27ECEBPB07). Details: `implementation_plan.md` (§)

## Agent rules
- Read the spec once. Open only the files the current phase needs.
- Write each file once, complete. Fix errors with targeted edits, not rewrites.
- Do not print or summarize written files. Never read `data/`, `checkpoints/` or weights into context.
- Keep output short: `pip -q`, no per-batch logs, on failure show the last 20 lines.
- No extra features, docs or tests. Commit and tick boxes after each gate. Start a fresh session per phase.

## P0 Setup
- [x] Create the layout (§2), venv, requirements files (§3); install.
- [x] `smoke.py` with stages `env | data | model | e2e`, printing one PASS/FAIL line per check.
- [x] Gate: `python smoke.py env` (imports, versions, CUDA).

## P1 Config
- [x] `configs/tasks.yaml` (§4) and `config.py`: `load_config(task)` (merge, validate keys, `len(classes)`, `backbone_a_weights`), `seed_everything`.
- [x] Gate: all 5 tasks load; learning rates are floats.

## P2 Data (can run in parallel with P3)
- [x] `data.py`, `prepare.py --task <key>|--all [--root DIR]` (§5).
- [x] Gate: `python smoke.py data` on generated images: shape `(B,3,224,224)`, finite, labels in range, no file in two splits.

## P3 Model (can run in parallel with P2)
- [x] `model.py` (§6, including RadImageNet `DenseNet121.pt` loader for `backbone_a`).
- [x] Gate: `python smoke.py model`: all 3 modes forward/backward, freeze stages correct, save then load gives identical logits.

## P4 Engine and inference
- [x] `engine.py`, `infer.py` (§7).
- [x] `train.py` and `evaluate.py`: `--task`, `--mode fusion|single_a|single_b`, `--debug` (stratified ≤100 images, 1 epoch per stage), `--root`.
- [x] Gate: `python smoke.py e2e`: synthetic data in a temp root through prepare → train → evaluate → predict + Grad-CAM. No dataset download needed.
- [x] Download brain_tumor, set `folder_map`, prepare, run a debug train on real data.

## P5 App (build while P6 trains)
- [x] `app.py` (§7), tested with the debug checkpoint (add a `--debug` app argument).

## P6 Train on Colab/Kaggle GPU
- [ ] Download datasets there, straight to `data/raw/<key>/`; install `requirements-gpu.txt`.
- [ ] Per task: set `folder_map` → prepare → check split counts → train → evaluate → copy results to Drive or notebook output. Order: brain_tumor, pneumonia, bone_fracture, knee_oa, kidney_stone.
- [ ] Ablation: single_a and single_b on brain_tumor and pneumonia.
- [ ] Gate: 5 fusion checkpoints and 5 metrics JSONs exist.

## P7 Ship
- [ ] Copy `checkpoints/`, `outputs/`, `data/samples/` to the laptop.
- [ ] 2 sample predictions per task, each under 2 s on CPU after model load; heatmaps look anatomically plausible.
- [x] `README.md`: setup, dataset links, commands, results table.
- [ ] Gate: restart offline, `streamlit run app.py` works for all 5 tasks.
