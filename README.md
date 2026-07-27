# CMRCP

CMRCP 是一个图文跨模态检索研究项目。项目使用 CLIP ViT-B/32 作为图像和文本骨干编码器，并学习紧凑的二值哈希码，使图像和文本能够在同一哈希空间中通过汉明距离进行快速检索。

## 项目目标

- 将图像和文本映射到统一语义空间。
- 通过多标签语义监督学习哈希码。
- 在 Image-to-Text 和 Text-to-Image 两个方向评估检索性能。
- 支持论文主实验、阶段消融、超参数分析和 Flask Web Demo。

## 环境依赖

项目主要依赖：

- Python
- PyTorch / torchvision
- pandas
- openpyxl
- scipy
- Pillow
- Flask / flask-cors

项目内置本地 CLIP 代码在 `clip/` 目录，不需要额外安装 pip 版 `clip` 包。本地常用 Conda 环境为 `common`。

## 数据与路径

数据 pickle 默认放在：

```bash
pkl_dataset/{dataset}.pkl
```

支持的数据集名称：

- `flickr25k`（`mirflickr25k` 的实验脚本别名）
- `mirflickr25k`
- `nuswide`
- `nuswideR20k`
- `coco2017`
- `coco2017R20k`

默认图片目录是 Linux 服务器路径：

```bash
/hy-tmp/{dataset}
```

如果在 Windows 本地运行，需要在 `config.py` 中调整 `images_dir`，或通过配置对象覆盖数据路径。

## 训练流程

当前最终版本使用三阶段训练：

| Stage | 训练内容 | 说明 |
| --- | --- | --- |
| 1 | CLIP + Adapter 多标签语义适配 | 学习图像/文本到多标签语义向量的映射 |
| 2 | LabelProjector 标签哈希码本学习 | 将标签语义映射到哈希空间 |
| 3 | 图文预测分布下的哈希空间校准 | 加载 Stage 1 和 Stage 2，校准图文哈希码 |

当前论文实验收束配置：

- Stage 1：`clip_lr=1e-5, adapter_lr=1e-3`
- Stage 2：`LabelProjector_lr=1e-2`
- Stage 3：COCO 使用 `clip_lr=0, adapter_lr=1e-4, LabelProjector_lr=1e-1`
- Stage 3：Flickr/NUS-WIDE 使用 `clip_lr=0, adapter_lr=1e-4, LabelProjector_lr=1e-4`

## 常用命令

训练默认三阶段：

```bash
python main.py --mode=train --hash_model=MLP --dataset=coco2017 --hash_dim=16
```

单独指定训练轮数：

```bash
python main.py --mode=train --hash_model=MLP --dataset=coco2017 --hash_dim=16 --epochs=5
```

测试模型并保存离线评估数据和 App 模型：

```bash
python main.py --mode=test --hash_model=MLP --dataset=coco2017 --hash_dim=16
```

基于已保存的 `eval_*.pkl` 做离线评估：

```bash
python main.py --mode=eval --result_dir=results/temp/MLP-coco2017-16bit_seed1
```

汇总训练结果：

```bash
python summarize_train_xlsx.py --root results/paper/main_results
```

## 论文实验

论文相关脚本集中在 `paper_experiments/`。

主实验：

```bash
python -m paper_experiments.run_main_results
```

阶段消融：

```bash
python -m paper_experiments.run_stage_ablation
```

超参数分析：

```bash
python -m paper_experiments.run_hyperparameter_analysis
```

超参数分析默认在 `flickr25k-16bit` 上运行，并且只训练一次共享 Stage 1。后续每组 `tp` / `wq` / `m` 实验复用 `shared_stage1/classifier_best_model.pth`，避免重复训练第一阶段。

## Web Demo【只完善了mirflickr25k】

测试阶段会保存 App 模型到：

```bash
app/app_model/
```

生成数据库：

```bash
python app/hash_database.py
```

启动 Web Demo：

```bash
python app/CMRAPP.py
```

转发云服务器端口到本地

```bash
Add-WindowsCapability -Online -Name OpenSSH.Client~~~~0.0.1.0
$env:Path += ";C:\Windows\System32\OpenSSH"
ssh -L 5000:127.0.0.1:5000 -p 46141 root@i-2.gpushare.com
```

也可以先 `cd app` 后分别运行 `python hash_database.py` 和 `python CMRAPP.py`。默认端口为 `5000`。

## 代码结构

- `config.py`：全局配置、数据路径、结果路径和 App 路径派生。
- `main.py`：训练、测试、离线评估入口。
- `trainer.py`：三阶段训练、验证、模型保存和训练日志导出。
- `model.py`：CMRModel、MultiLabelClassifier、LabelProjector 等模型定义。
- `loss.py`：InfoNCE、监督对比、量化损失等损失函数。
- `load_data_to_clip.py`：数据集读取、CLIP tokenizer、数据划分和 DataLoader。
- `evaluation_metric.py`：mAP、Precision、Recall、PR 曲线等评估逻辑。
- `paper_experiments/`：论文主实验、阶段消融和超参数分析脚本。
- `app/`：Flask 跨模态检索 Demo。
- `play/`：实验性辅助脚本，不属于核心训练管线。

## 注意事项

- 项目主要按单 GPU 训练设计，没有 DDP/FSDP 流程。
- 检查点保存的是完整模型对象，而不是单独的 `state_dict`。
- 加载检查点时使用 `torch.load(..., weights_only=False)` 是为了兼容完整对象保存方式。
- 大规模实验前先确认 `result_dir`，避免覆盖已有结果。
- `项目日志.md` 记录研究过程和最新实验判断；论文撰写或继续实验前建议先看该文件。
