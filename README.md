**English** | [简体中文](README.zh-CN.md)

# CMHCP

CMHCP (Cross-Modal Hashing via Classification and Projection) is a supervised cross-modal hashing project for image-text retrieval. It uses CLIP ViT-B/32 to extract image and text features, decomposes hash encoding into semantic classification and label projection, and performs Image-to-Text and Text-to-Image retrieval in a shared Hamming space.

## Before You Start

This project was developed from scratch as a research codebase and may therefore contain exploratory or redundant components.

Raw-dataset construction and unified comparison evaluation are maintained separately and are not included in this package.

The core experimental code and the reported mAP@ALL results are reproducible. Other modules, functions, and results are provided for reference and may be refined in future versions.

## Method Overview

| Stage | Training objective |
| --- | --- |
| Stage 1 | Train the CLIP encoders and modality-specific classification adapters to produce continuous multi-label predictions. |
| Stage 2 | Independently train the shared label projector using ground-truth multi-hot labels. |
| Stage 3 | Calibrate the label projector along the complete classification-projection path so that it adapts to continuous multi-label predictions. |

Ground-truth labels are not required at inference. Each input is processed through classification and projection, and the resulting representation is quantized into a binary code.

## Repository Structure

- `main.py`: Entry point for training, testing, and offline evaluation.

- `config.py`: Configuration of datasets, training stages, hyperparameters, and output paths.

- `load_data_to_clip.py`: Data loading, fixed data splits, and DataLoader construction.

- `trainer.py`: Three-stage training, validation, and checkpoint management.

- `model.py`, `loss.py`: Model and loss-function implementations.

- `evaluation_metric.py`: Evaluation of mAP, precision, recall, and PR curves.

- `paper_experiments/`: Scripts for the main experiments, ablation studies, and hyperparameter analysis reported in the paper.

- `app/`: Cross-modal retrieval demo.

## Environment

The following commands target Linux with CUDA 12.1.

```bash
# Use the Tsinghua conda mirror. You may instead use the default conda channels.
# conda config --add channels defaults
# conda config --remove-key channels
# conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
# conda config --set show_channel_urls yes
# conda config --show channels

# Use the Alibaba Cloud pip mirror.
# pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/
# pip config list

# Optional cache cleanup.
# conda clean -a -y
# pip cache purge

# Create the environment. The environment name "cmr" may be changed.
conda create -n cmr python=3.10 -y --override-channels -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
conda activate cmr

# PyTorch 2.5.1 + CUDA 12.1
# Official pip wheels (downloads may be slower in some regions):
# pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121

# Shanghai Jiao Tong University mirror:
# pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu121/

# Alibaba Cloud mirror (recommended):
# pip install -f https://mirrors.aliyun.com/pytorch-wheels/cu121/ "torch==2.5.1+cu121" "torchvision==0.20.1+cu121" "torchaudio==2.5.1+cu121"

# Common packages used by the unified framework and baselines:
# pip install pyyaml tqdm ftfy regex numpy scipy pillow scikit-learn tensorboard openpyxl pytorch-metric-learning pandas flask flask_cors requests

# Install all dependencies from requirements.txt:
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple -f https://mirrors.aliyun.com/pytorch-wheels/cu121/

# Export the current environment:
# pip freeze > requirements.txt

# Remove the environment:
# conda deactivate
# conda remove -n cmr --all -y

# Optional cache cleanup:
conda clean -a -y
# pip cache purge
```

The environment does not need to be identical in every detail. If an existing PyTorch environment is available, install any missing dependencies reported by the program and then verify the reproduced results.

## Data

The preprocessed datasets are expected at:

```text
pkl_dataset/mirflickr25k.pkl
pkl_dataset/nuswide.pkl
pkl_dataset/coco2017.pkl
```

The default image directories, relative to the project root, are `raw_dataset/mirflickr25k`, `raw_dataset/nuswide`, and `raw_dataset/coco2017`. The two `R20k` variants reuse the corresponding base datasets. Place the raw images in these directories or update `images_dir` in `config.py`.

The default split uses random seed 0. The query set contains 5,000 samples; the training set contains 10,000 samples selected from the retrieval set; and all remaining samples form the retrieval set. Each `R20k` variant limits the retrieval set to 20,000 samples.

## Running CMHCP

CLIP weights are downloaded to the local cache automatically. See `config.py` for additional configuration options. The command-line arguments shown below have default values and may be omitted when appropriate.

```bash
# Three-stage training
python main.py --mode=train --dataset=mirflickr25k --hash_dim=16

# Load the Stage 3 checkpoint, run testing, and generate eval_16bit.pkl
python main.py --mode=test --dataset=mirflickr25k --hash_dim=16 \
  --result_dir=results/temp/MLP-mirflickr25k-16bit_seed0

# Compute offline metrics, including mAP and PR, from eval_16bit.pkl
python main.py --mode=eval --dataset=mirflickr25k --hash_dim=16 \
  --result_dir=results/temp/MLP-mirflickr25k-16bit_seed0
```

## Paper Experiments

The scripts used for the paper experiments are located in `paper_experiments/`:

```bash
python -m paper_experiments.run_main_results
python -m paper_experiments.run_stage_ablation
python -m paper_experiments.run_hyperparameter_analysis
```

Run all experiment groups or inspect the scheduled commands without starting training:

```bash
python -m paper_experiments.run_all
python -m paper_experiments.run_all --dry-run
```

These scripts currently set `DELETE_PTH_AFTER_EXP = 1`, which deletes model checkpoints after each experiment. Set it to `0` before running if checkpoints should be retained. Summarize the results with:

```bash
python summarize_train_xlsx.py --root results/paper/main_results
```

## Web Demo

The current Web Demo supports MIRFlickr-25K only:

```bash
# Running main.py with --mode=test saves the model under app/app_model.
python app/hash_database.py  # Build the retrieval database.
python app/CMRAPP.py         # Start the application on port 5000 by default.
```

When the demo is running on a remote server, the service can be accessed locally through SSH port forwarding:

```powershell
# On first use, install the OpenSSH client in an Administrator PowerShell.
Add-WindowsCapability -Online -Name OpenSSH.Client~~~~0.0.1.0

# Temporarily add OpenSSH to PATH for the current PowerShell session.
# Skip this line if `ssh -V` already works.
$env:Path += ";C:\Windows\System32\OpenSSH"

# Forward local port 5000 to the remote Flask service on port 5000.
# SSH_PORT is the server's SSH login port and is separate from the Flask port.
ssh -L 5000:127.0.0.1:5000 -p SSH_PORT SSH_USER@SSH_HOST
```
