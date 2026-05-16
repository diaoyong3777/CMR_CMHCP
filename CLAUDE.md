# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

CMR (Cross-Modal Retrieval) research codebase — deep hashing for image-text retrieval using CLIP (ViT-B/32) as the backbone. The model learns compact binary hash codes that enable fast Hamming-distance search across modalities.

## Commands

```bash
# Train (single stage, see config.py stages dict for which are enabled)
python main.py --mode=train --hash_model=MLP --dataset=coco2017 --hash_dim=16

# Train with overrides
python main.py --mode=train --hash_model=MLP --dataset=coco2017 --hash_dim=16 --epochs=5

# Test (evaluate mAP on query/retrieval split, save eval.pkl + app model)
python main.py --mode=test --hash_model=MLP --dataset=coco2017 --hash_dim=16

# Evaluate saved results (offline from eval.pkl)
python main.py --mode=eval --result_dir=results/temp/MLP-coco2017-[16]bit111

# Batch experiments (sweeps models/datasets/bit-widths via run.sh)
bash run.sh

# Summarize experiment xlsx files into a comparison spreadsheet
python summarize_train_xlsx.py --root results/ablation_results/stage3

# Run ablation hyperparameter sweeps
python ablation_experiments.py

# Launch web demo (Flask app on port 5000)
cd app && python CMRAPP.py
```

### Dependencies

PyTorch, pandas, Flask (web app), openpyxl (Excel export), scipy, PIL. The project uses a local copy of CLIP (`clip/` directory) — no pip-installable `clip` package is needed.

## Architecture

### Model (`model.py`)

**`CMRModel`** — top-level model:
- **`MultiLabelClassifier`**: CLIP ViT-B/32 encoder + image/text `MLPLayer` adapters. CLIP encodes images and text → adapters project 512-dim CLIP features to `label_dim` (24/80/21 depending on dataset) for multi-label classification.
- **`LabelProjector`**: `MultiOutputLayer` that maps multi-label predictions to hash code dimensions (e.g., 16-bit, 32-bit). Produces continuous values later binarized via `sign()`.
- `encode_image()`, `encode_text()`, `encode_label()` are the main inference methods.
- `to_binary()`: `x > 0` thresholding to `int8`.

**`MultiOutputLayer`**: Single input → `ModuleDict` of parallel `nn.Linear` layers, one per target dimension in `hash_dim_list`. Enables multi-bit training in one forward pass.

**`MLPLayer`**: Configurable MLP with dropout and activation (relu/gelu/tanh/identity).

**`DCHMT`**: Alternative hash module — per-bit 2-class softmax projection (from paper).

### Training Pipeline (`trainer.py`)

Multi-stage curriculum, each stage trains different parameter subsets:

| Stage | Trains | Loss |
|-------|--------|------|
| 1 | Adapter only | EuclideanLoss (image→label, text→label) |
| 2 | CLIP top layers + adapter | EuclideanLoss |
| 3 | LabelProjector only | SupConLoss + InfoNCELoss + QuantizationLoss (on label→hash) |
| 4 | All parameters | SupConLoss + InfoNCELoss + QuantizationLoss (on image/text hash codes) |

Stages can be run sequentially via `train_stage=0` (the pipeline in `main.py` chains enabled stages, each loading the previous stage's best checkpoint) or individually.

**Optimizer**: Custom `BertAdam` (`optimization.py`) — AdamW variant with warmup + cosine/linear/constant schedule, decoupled weight decay, per-step LR scheduling via `schedule_fct(progress, warmup)`.

### Loss Functions (`loss.py`)

- **`EuclideanLoss`** — MSE between predicted class scores and multi-hot labels (stages 1-2)
- **`SupConLoss`** — Supervised contrastive loss: pulls together samples sharing at least one label
- **`InfoNCELoss`** — Symmetric cross-modal InfoNCE (image↔text)
- **`QuantizationLoss`** — L1 or L2 penalty pushing continuous codes toward ±1
- **`PairwiseNLLLoss`** — Pairwise logistic/NLL loss with configurable semantic similarity (same/relative/jaccard/cosine)
- **`BCELoss`** — Binary cross-entropy with optional class weighting

### Configuration (`config.py`)

`Config` is a `@dataclass` with `__post_init__` that auto-derives paths from `dataset` + `hash_model` + `hash_dim_list`. `from_cli(args)` class-method merges CLI overrides onto defaults. Key config groups: data paths/splits, training hyperparameters per stage (LRs, warmup, batch size, beta2), loss weights, evaluation settings.

### Data Loading (`load_data_to_clip.py`)

- `CMRDateset`: Loads from pickle files containing `indexs` (image paths), `captions`, `labels`. Applies CLIP-standard preprocessing (Resize→CenterCrop→ToTensor→Normalize with CLIP mean/std).
- `split_data()`: Random permutation → query set (first N), retrieval set (remainder), training set (subset of retrieval).
- Uses a local CLIP tokenizer (`clip/simple_tokenizer.py`) — not HuggingFace.

### Evaluation (`evaluation_metric.py`)

- `evaluate_map()`: Extracts hash codes from model, computes Image-to-Text and Text-to-Image mAP via Hamming distance sorting.
- `evaluate_metric()`: Offline evaluation from a saved `.pkl` file — computes mAP@K, Precision@K, Recall@K, and PR curves.
- `save_eval_data()`: Saves query/retrieval hash codes + labels to a pickle for later offline evaluation.
- `calc_map_k()` / `calc_hamming_dist()`: Traditional per-query mAP computation (GPU-based, used during training validation).

### Web App (`app/`)

Flask application for interactive cross-modal retrieval demo:
- `CMRAPP.py`: Flask routes for search (image upload, text query, hash lookup) and database info.
- `hash_database.py`: `HashDatabase` class manages model loading, hash code generation for entire datasets, persistence to pickle, and Hamming/cosine-distance search.

### Experiment Framework (`ablation_experiments.py`)

Pattern for hyperparameter sweeps: define `BASE` config dict + list of `EXPS` overrides, iterate creating `Config` instances and running `run_pipeline()`. Results saved per-experiment as Excel workbooks, then summarized with `summarize_train_xlsx.py`.

### Key Path Conventions

- Data pickle files: `pkl_dataset/{dataset}.pkl`
- Image directories: `/hy-tmp/{dataset}` (Linux server path — adjust for local use)
- Results: `results/temp/{hash_model}-{dataset}-{hash_dim_list}bit111/`
- Each result dir contains: `train_test.log`, `stage{N}_train.xlsx` (metrics/summary/config sheets), `checkpoints/`, `eval.pkl`
- Web app model: `app/app_model/{hash_model}_{dataset}_{hash_dim}bit_{db_type}_model.pth`
- Database files: `app/database/`

## Notes

- Image directory paths in config (`/hy-tmp/...`) are hardcoded for a Linux server. When running locally on Windows, override via CLI args or change in `config._setup_dataset()`.
- The codebase is primarily designed for single-GPU training (no DDP/FSDP).
- Model checkpoints save the entire model object via `torch.save(state, path)` — not just `state_dict`. Loading requires the same Python environment.
- `BertAdam` and checkpoint loading use `torch.load` with `weights_only=False` — this is intentional for loading full model objects.
- The `play/` directory contains experimental/utility scripts (TensorBoard tests, logging tests, etc.) — not part of the core pipeline.
