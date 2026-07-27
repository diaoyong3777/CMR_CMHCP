# 论文实验

这个目录放论文正式实验入口。脚本风格沿用外部 `ablation_experiments.py`：顶部集中配置 `ROOT`、`DELETE_PTH_AFTER_EXP`、`BASE`、`EXPS`，下面直接循环运行，方便临时打开或关闭实验组。

探索性网格和临时补实验仍可直接用根目录的 `ablation_experiments.py`。如果某个探索结果要写进论文，再整理进本目录对应脚本。

## 一键运行全部实验

下面的命令会按“主实验 → 阶段消融 → 超参数分析”的顺序自动运行三个脚本，不需要在前一个结束后手动执行下一个：

```bash
python -m paper_experiments.run_all
```

三个脚本使用独立子进程运行，前一个结束后才会启动下一个。默认任一脚本失败就停止；如果希望记录失败并继续运行后续脚本，可以使用：

```bash
python -m paper_experiments.run_all --continue-on-error
```

只检查执行顺序、不启动训练：

```bash
python -m paper_experiments.run_all --dry-run
```

## 当前三阶段

| Stage | Meaning |
| --- | --- |
| Stage 1 | CLIP + Adapter 多标签语义适配 |
| Stage 2 | LabelProjector 标签哈希码本学习 |
| Stage 3 | 图文预测分布下的哈希空间校准 |

当前收束版本：

- Stage 1：`clip_lr=1e-5, adapter_lr=1e-3`
- Stage 2：`LabelProjector_lr=1e-2`
- Stage 3：COCO 用 `clip_lr=0, adapter_lr=1e-4, LabelProjector_lr=1e-1`
- Stage 3：Flickr/NUS-WIDE 用 `clip_lr=0, adapter_lr=1e-4, LabelProjector_lr=1e-4`

## 阶段消融

COCO-16bit 三条路线：

- `3`：只跑 Stage 3
- `1-3`：Stage 1 + Stage 3
- `1-2-3`：完整三阶段

```bash
python -m paper_experiments.run_stage_ablation
```

## 超参数分析

默认使用 `flickr25k-16bit`，新版三阶段配置，扫描：

- `tp`: 当前固定 `m=0、wq=0.1`，在 Flickr-16bit 上扫描 `0.1~2.0`（步长 `0.1`）；已有 `0.07、10` 作为两端参照
- `wq`: `0, 0.001, 0.01, 0.1, 1`
- `m`: `-1, -0.5, 0, 0.5, 1`

因为所有超参数实验都在同一数据集和 bit 上比较，Stage 1 只需要训练一次。脚本会先生成：

```bash
results/paper/hyperparameter_analysis/flickr25k_16bit/shared_stage1/classifier_best_model.pth
```

后续每组 `tp` / `wq` / `m` 只训练 Stage 2 和 Stage 3，并复用这个共享分类器。

```bash
python -m paper_experiments.run_hyperparameter_analysis
```

## 主实验

3 个数据集 × 3 种 bit，共 9 个实验。

```bash
python -m paper_experiments.run_main_results
```

如果空间紧张，可以把对应脚本顶部的 `DELETE_PTH_AFTER_EXP = 0` 改成 `1`，每个实验结束后会删除该实验目录下的 `.pth` 权重文件。
