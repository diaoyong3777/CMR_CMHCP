# 论文实验

这个目录放论文正式实验入口，和探索性的 `ablation_experiments.py` 分开。

当前论文流程已经从旧 `1-2-3-4` 简化为新三阶段：

| Stage | Meaning |
| --- | --- |
| Stage 1 | CLIP + Adapter 多标签语义适配 |
| Stage 2 | LabelProjector 标签哈希码本学习 |
| Stage 3 | 图文预测分布下的哈希空间校准 |

## 主实验

主实验固定当前最佳 config，运行 3 个数据集 × 3 种 bit：

```bash
python -m paper_experiments.run_main_results --dry-run
```

确认配置没问题后正式运行：

```bash
python -m paper_experiments.run_main_results
```

只跑部分数据集或 bit：

```bash
python -m paper_experiments.run_main_results \
  --datasets coco2017 \
  --bits 64
```

默认学习率按数据集区分：

| Dataset | Stage 2 projector lr | Stage 3 clip lr | Stage 3 adapter lr | Stage 3 projector lr |
| --- | --- | --- | --- | --- |
| `flickr25k` | `1e-3` | `1e-8` | `1e-3` | `1e-6` |
| `nuswide` | `1e-3` | `1e-8` | `1e-3` | `1e-6` |
| `coco2017` | `1e-1` | `0` | `0` | `1e-1` |

其中 `flickr25k` 和 `nuswide` 的 Stage 3 设置对应项目日志旧写法中的
`else=3-6-8`：结合网格实验结果，按
`adapter=1e-3、projector=1e-6、clip=1e-8` 理解。

## 超参数分析

超参数分析只扫描两组变量：

- `tp`: `0.01, 0.07, 0.7, 1, 7`
- `wq`: `0, 0.001, 0.01, 0.1, 1`

默认在 `flickr25k`、`16bit` 上运行，用低成本实验先看趋势。先预览：

```bash
python -m paper_experiments.run_hyperparameter_analysis --dry-run
```

只扫 `tp`：

```bash
python -m paper_experiments.run_hyperparameter_analysis \
  --only tp
```

只扫 `wq`：

```bash
python -m paper_experiments.run_hyperparameter_analysis \
  --only wq
```

换数据集或 bit：

```bash
python -m paper_experiments.run_hyperparameter_analysis \
  --dataset coco2017 \
  --bit 64
```

## 阶段消融

当前阶段消融只比较两条新三阶段路线：

- `1-3`：跳过 Stage 2 标签码本预训练，Stage 3 从随机初始化的 LabelProjector 直接做图文校准；
- `1-2-3`：完整三阶段流程。

默认使用 `coco2017 + 16bit`。对 COCO 来说，Stage 2 和 Stage 3 都只训练
`LabelProjector`，学习率均为 `1e-1`。

先预览配置，不启动训练：

```bash
python -m paper_experiments.run_stage_ablation --dry-run
```

正式运行：

```bash
python -m paper_experiments.run_stage_ablation
```

只跑单个变体：

```bash
python -m paper_experiments.run_stage_ablation --only 1-3
```

临时切换数据集或 bit：

```bash
python -m paper_experiments.run_stage_ablation \
  --dataset flickr25k \
  --bit 64
```
