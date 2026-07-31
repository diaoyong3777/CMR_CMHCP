# CMHCP

[English](README.md) | [简体中文](README_zh-CN.md)

CMHCP (**C**ross-**M**odal **H**ashing via **C**lassification and **P**rojection) is a supervised image-text hashing framework. It uses CLIP ViT-B/32 to encode both modalities, decomposes hash encoding into semantic classification and label projection, and performs Image-to-Text and Text-to-Image retrieval in a shared Hamming space.

## Method

| Stage | Training objective |
| --- | --- |
| Stage 1 | Train the CLIP encoders and modality-specific classification adapters to produce continuous multi-label predictions |
| Stage 2 | Train the shared label projector independently using ground-truth multi-hot labels |
| Stage 3 | Calibrate the label projector on the complete encoding path so that it adapts to continuous multi-label predictions |

Inference requires no ground-truth labels: each input is classified, projected, and quantized into a binary code.

## Scope

This is a research implementation developed alongside the CMHCP paper. The paper experiment scripts and mAP@ALL evaluation pipeline are the maintained reproducibility path. Dataset construction and unified comparison evaluation are maintained separately; the demo and auxiliary modules are provided as references and may continue to evolve.

## Installation

The reported experiments used Python 3.10, PyTorch 2.5.1, and CUDA 12.1. The pinned requirements target a Linux/CUDA environment.

```bash
conda create -n cmhcp python=3.10 -y
conda activate cmhcp
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

## Data

Place the preprocessed datasets at:

```text
pkl_dataset/mirflickr25k.pkl
pkl_dataset/nuswide.pkl
pkl_dataset/coco2017.pkl
```

Set the corresponding image directories through `images_dir` in `config.py`.

## Quick Start

```bash
# Three-stage training
python main.py --mode=train --dataset=mirflickr25k --hash_dim=16

# Test a Stage 3 checkpoint and generate eval_16bit.pkl
python main.py --mode=test --dataset=mirflickr25k --hash_dim=16 \
  --result_dir=results/temp/MLP-mirflickr25k-16bit_seed0

# Compute mAP, precision, recall, and PR curves
python main.py --mode=eval --dataset=mirflickr25k --hash_dim=16 \
  --result_dir=results/temp/MLP-mirflickr25k-16bit_seed0
```

Supported datasets are `mirflickr25k`, `nuswide`, `coco2017`, `nuswideR20k`, and `coco2017R20k`.

## Paper Experiments

```bash
python -m paper_experiments.run_main_results
python -m paper_experiments.run_stage_ablation
python -m paper_experiments.run_hyperparameter_analysis

# Run all experiments, or only inspect the scheduled commands
python -m paper_experiments.run_all
python -m paper_experiments.run_all --dry-run

# Summarize the main results
python summarize_train_xlsx.py --root results/paper/main_results
```

See `paper_experiments/README.md` for experiment-specific settings.

## Optional Demo

The current web demo targets MIRFlickr-25K. Prepare the dataset, its image directory, and a compatible Stage 3 checkpoint before building the retrieval database.

```bash
python app/hash_database.py
python app/CMRAPP.py
```

## Project Structure

- `main.py`, `config.py`: command-line entry point and configuration.
- `model.py`, `loss.py`, `trainer.py`: model, objectives, and three-stage training.
- `evaluation_metric.py`: retrieval metrics and PR-curve evaluation.
- `paper_experiments/`: paper experiment entry points.
- `app/`: optional retrieval demo.

Model checkpoints (`*.pt`, `*.pth`, and `*.ckpt`) are excluded from Git and can be distributed through GitHub Releases.
