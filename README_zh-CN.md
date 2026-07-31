# CMHCP

[English](README.md) | [简体中文](README_zh-CN.md)

CMHCP（**C**ross-**M**odal **H**ashing via **C**lassification and **P**rojection）是一个监督式图文跨模态哈希框架。该方法使用 CLIP ViT-B/32 编码图像和文本，将哈希编码分解为语义分类与标签投影，并在共享汉明空间中完成图像到文本和文本到图像检索。

## 方法

| 阶段 | 训练目标 |
| --- | --- |
| Stage 1 | 训练 CLIP 编码器和模态专属分类适配器，生成连续多标签预测 |
| Stage 2 | 使用真实多热标签独立训练共享标签投影器 |
| Stage 3 | 在完整编码路径上校准标签投影器，使其适应连续多标签预测 |

推理时不需要真实标签，只需依次完成分类、投影和量化即可生成二值码。

## 项目范围

本仓库是与 CMHCP 论文同步开发的研究实现。论文实验脚本和 mAP@ALL 评价流程是当前维护的复现路径。数据集构建与统一对比评价由其他仓库维护；演示和辅助模块仅供参考，后续仍可能继续完善。

## 安装

论文实验使用 Python 3.10、PyTorch 2.5.1 和 CUDA 12.1。锁定的依赖主要面向 Linux/CUDA 环境。

```bash
conda create -n cmhcp python=3.10 -y
conda activate cmhcp
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

## 数据

将预处理后的数据集放置在：

```text
pkl_dataset/mirflickr25k.pkl
pkl_dataset/nuswide.pkl
pkl_dataset/coco2017.pkl
```

在 `config.py` 中通过 `images_dir` 设置相应的图像目录。

## 快速开始

```bash
# 三阶段训练
python main.py --mode=train --dataset=mirflickr25k --hash_dim=16

# 测试 Stage 3 检查点并生成 eval_16bit.pkl
python main.py --mode=test --dataset=mirflickr25k --hash_dim=16 \
  --result_dir=results/temp/MLP-mirflickr25k-16bit_seed0

# 计算 mAP、Precision、Recall 和 PR 曲线
python main.py --mode=eval --dataset=mirflickr25k --hash_dim=16 \
  --result_dir=results/temp/MLP-mirflickr25k-16bit_seed0
```

支持的数据集包括 `mirflickr25k`、`nuswide`、`coco2017`、`nuswideR20k` 和 `coco2017R20k`。

## 论文实验

```bash
python -m paper_experiments.run_main_results
python -m paper_experiments.run_stage_ablation
python -m paper_experiments.run_hyperparameter_analysis

# 运行全部实验，或仅检查调度命令
python -m paper_experiments.run_all
python -m paper_experiments.run_all --dry-run

# 汇总主实验结果
python summarize_train_xlsx.py --root results/paper/main_results
```

具体实验设置见 `paper_experiments/README.md`。

## 可选演示

当前 Web Demo 面向 MIRFlickr-25K。构建检索数据库前，需要准备相应数据集、图像目录和兼容的 Stage 3 检查点。

```bash
python app/hash_database.py
python app/CMRAPP.py
```

## 项目结构

- `main.py`、`config.py`：命令行入口与配置。
- `model.py`、`loss.py`、`trainer.py`：模型、损失和三阶段训练。
- `evaluation_metric.py`：检索指标与 PR 曲线评价。
- `paper_experiments/`：论文实验入口。
- `app/`：可选检索演示。

模型权重（`*.pt`、`*.pth` 和 `*.ckpt`）不纳入 Git，可通过 GitHub Releases 发布。
