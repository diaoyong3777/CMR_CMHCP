# CLAUDE.md

本文件是 Claude Code 在本仓库中工作的项目指南。Codex 对应读取 `AGENTS.md`；两份文件建议保持内容同步，只在开头说明服务对象不同。

## 关于 dy

- 用户名：刁勇，学号：2025110450。
- 身份：软件工程研究生，课题方向为跨模态检索。
- 默认使用中文回复，除非上下文或刁勇明确要求其他语言。

## 协作约定

- 默认使用中文回复，除非上下文或用户明确要求其他语言。
- 非简单任务先给出简短计划或检查清单，再逐步执行。
- 尽量少改源代码，只修改完成任务所必需的部分；避免无关重构、整文件格式化和无关文件改动。
- 非必要不要一次性做大范围代码改动；复杂优化应拆成小步，每步说明目的和验证结果。
- 优先沿用项目现有结构、命名、训练流程和工具链。
- 代码应简洁、高效、易读；同样功能优先选择更简单的实现，同时保持可读性。
- 代码注释可以使用中文，关键节点应保留必要中文注释；只解释流程节点、复杂逻辑、边界条件或不明显的设计取舍。
- `项目日志.md` 记录项目最新进展，后续工作前应优先阅读，并据此衔接当前任务。
- `论文.md` 与项目息息相关，可视为项目大纲和最终产出目标；但项目持续更新，论文内容可能存在时间差，科研实时进展以 `项目日志.md` 为准。
- 做实验、训练或评估前，先确认数据路径、模型路径、结果目录和运行环境，尤其注意本项目默认图片目录是 Linux 服务器路径。

## 项目概览

CMR（Cross-Modal Retrieval）是一个图文跨模态检索研究项目，使用 CLIP（ViT-B/32）作为骨干网络，并学习紧凑的二值哈希码，用于通过汉明距离进行快速跨模态检索。

核心目标：图像和文本经过模型编码后映射到同一哈希空间，使相同或相关语义的样本在二值码空间中距离更近。

## 常用命令

```bash
# 训练：单阶段或按 config.py 中 stages 配置执行
python main.py --mode=train --hash_model=MLP --dataset=coco2017 --hash_dim=16

# 训练并覆盖部分参数
python main.py --mode=train --hash_model=MLP --dataset=coco2017 --hash_dim=16 --epochs=5

# 测试：评估 query/retrieval split 上的 mAP，并保存 eval.pkl 和 app 模型
python main.py --mode=test --hash_model=MLP --dataset=coco2017 --hash_dim=16

# 离线评估：基于已保存的 eval.pkl 计算指标
python main.py --mode=eval --result_dir=results/temp/MLP-coco2017-[16]bit111

# 批量实验：通过 run.sh 扫描模型、数据集、bit 位等配置
bash run.sh

# 汇总实验 xlsx 文件到对比表
python summarize_train_xlsx.py --root results/ablation_results/stage3

# 运行消融实验
python ablation_experiments.py

# 启动 Flask Web Demo，默认端口 5000
cd app && python CMRAPP.py
```

## 依赖说明

主要依赖包括 PyTorch、pandas、Flask、openpyxl、scipy、PIL/Pillow。项目内置了本地 CLIP 代码（`clip/` 目录），不需要安装 pip 版 `clip` 包。

## 代码结构

### 模型：`model.py`

**`CMRModel`** 是顶层模型，主要包含：

- **`MultiLabelClassifier`**：CLIP ViT-B/32 编码器 + 图像/文本 `MLPLayer` 适配器。CLIP 先将图像和文本编码为 512 维特征，适配器再映射到 `label_dim`（不同数据集对应 24/80/21）用于多标签分类。
- **`LabelProjector`**：基于 `MultiOutputLayer`，将多标签预测映射到不同哈希维度，例如 16-bit、32-bit。输出连续值，后续通过符号函数或阈值二值化。
- `encode_image()`、`encode_text()`、`encode_label()` 是主要推理入口。
- `to_binary()` 使用 `x > 0` 阈值生成 `int8` 二值码。

其他模块：

- **`MultiOutputLayer`**：单输入对应多个并行 `nn.Linear` 输出层，每个输出层对应 `hash_dim_list` 中的一个哈希维度，支持一次训练多种 bit 位。
- **`MLPLayer`**：可配置 MLP，支持 dropout 和 relu/gelu/tanh/identity 激活。
- **`DCHMT`**：另一种哈希模块，每个 bit 使用 2 类 softmax 投影，来自相关论文思路。

### 训练流程：`trainer.py`

训练采用多阶段课程式流程，不同阶段训练不同参数：

| 阶段 | 训练对象 | 损失函数 |
| --- | --- | --- |
| 1 | Adapter | EuclideanLoss（image -> label，text -> label） |
| 2 | CLIP 顶层 + Adapter | EuclideanLoss |
| 3 | LabelProjector | SupConLoss + InfoNCELoss + QuantizationLoss（label -> hash） |
| 4 | LabelProjector（冻结阶段 2 分类器） | SupConLoss + InfoNCELoss + QuantizationLoss（image/text hash codes） |

`train_stage=0` 时，`main.py` 会按 `config.py` 中 `stages` 字典顺序串联启用的阶段，并在阶段之间加载上一阶段最佳检查点。也可以单独运行指定阶段。

优化器使用自定义 **`BertAdam`**（`optimization.py`），属于 AdamW 变体，支持 warmup、cosine/linear/constant 调度、解耦 weight decay，以及按 step 更新学习率。

### 损失函数：`loss.py`

- **`EuclideanLoss`**：预测类别分数与 multi-hot 标签之间的 MSE，主要用于阶段 1 和阶段 2。
- **`SupConLoss`**：监督对比损失，将共享至少一个标签的样本拉近。
- **`InfoNCELoss`**：对称跨模态 InfoNCE，用于图像和文本对齐。
- **`QuantizationLoss`**：L1 或 L2 量化损失，将连续码推向 -1/+1。
- **`PairwiseNLLLoss`**：成对 logistic/NLL 损失，可配置 same/relative/jaccard/cosine 等语义相似度。
- **`BCELoss`**：二元交叉熵，支持类别权重。

### 配置：`config.py`

`Config` 是 `@dataclass`，通过 `__post_init__()` 自动根据 `dataset`、`hash_model` 和 `hash_dim` 派生数据路径、结果目录、检查点路径、评估文件路径和 App 相关路径。外部只需要配置 `hash_dim`；它可以是单个数字，也可以是 bit 数组，内部会自动规范化为 `hash_dim_list` 供训练循环使用。

`Config.from_cli(args)` 会把命令行中显式传入的非空参数覆盖到默认配置上。

重点配置组：

- 数据路径与划分：`pkl_file`、`images_dir`、`query_num`、`train_num`、`retrieval_num`
- 训练超参：各阶段学习率、batch size、warmup、epochs、beta2
- 损失权重：`loss_weights`、`w_text`、`temperature`、`quant_mode`
- 评估设置：`map_klist`、`precision_klist`、`recall_klist`、`d_type`
- App 设置：`app_model_path`、`db_file`、`metadata_file`、`db_type`

### 数据加载：`load_data_to_clip.py`

- `CMRDataset`：从 pickle 文件读取 `indexs`、`captions`、`labels`，并应用 CLIP 标准图像预处理（Resize -> CenterCrop -> ToTensor -> Normalize）。
- `split_data()`：随机打乱后划分 query set、retrieval set 和 training set，其中 training set 是 retrieval set 的子集。
- 使用本地 CLIP tokenizer（`clip/simple_tokenizer.py`），不是 HuggingFace tokenizer。

注意：类名已统一为 `CMRDataset`。

### 评估：`evaluation_metric.py`

- `evaluate_map()`：从模型提取图像/文本哈希码，通过汉明距离排序计算 Image-to-Text 和 Text-to-Image mAP。
- `evaluate_metric()`：基于保存的 `.pkl` 离线计算 mAP@K、Precision@K、Recall@K 和 PR 曲线。
- `save_eval_data()`：保存 query/retrieval 的哈希码和标签，供离线评估使用。
- `calc_map_k()` / `calc_hamming_dist()`：训练验证时使用的传统 per-query mAP 与汉明距离计算。

### Web App：`app/`

Flask 交互式跨模态检索 Demo：

- `CMRAPP.py`：提供图片上传、文本查询、哈希检索、数据库信息等路由。
- `hash_database.py`：`HashDatabase` 负责加载模型、生成全库哈希码、持久化数据库，并支持汉明距离或余弦距离检索。

### 实验框架：`ablation_experiments.py`

消融实验的基本模式是定义 `BASE` 配置字典和 `EXPS` 覆盖列表，循环创建 `Config` 并运行 `run_pipeline()`。实验结果保存为 Excel 工作簿，可再用 `summarize_train_xlsx.py` 汇总。

## 路径约定

- 数据 pickle：`pkl_dataset/{dataset}.pkl`
- 图片目录：`/hy-tmp/{dataset}`，这是 Linux 服务器路径；Windows 本地运行时需要通过命令行参数或 `config._setup_dataset()` 调整。
- 训练结果：`results/temp/{hash_model}-{dataset}-{hash_dim}bit_seed{seed}/`
- 结果目录常见文件：`train_test.log`、`stage{N}_train.xlsx`、`checkpoints/`、`eval.pkl`
- Web App 模型：`app/app_model/{hash_model}_{dataset}_{hash_dim}bit_{db_type}_model.pth`
- Web App 数据库：`app/database/`

## 注意事项

- 本项目主要按单 GPU 训练设计，没有 DDP/FSDP 流程。
- 默认图片路径硬编码为 `/hy-tmp/...`，在 Windows 本地运行训练或测试通常需要修改或覆盖 `images_dir`。
- 检查点保存的是完整模型对象，而不只是 `state_dict`。加载时需要相同或兼容的 Python 代码环境。
- `BertAdam` 和检查点加载中使用 `torch.load(..., weights_only=False)` 是为了加载完整对象，不要随意改成只加载权重。
- `play/` 目录主要是实验性或辅助脚本，例如 TensorBoard 测试、日志测试等，不属于核心训练管线。
- 做大规模实验前，先确认 `result_dir`，避免覆盖已有结果。
