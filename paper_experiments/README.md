# 论文实验

这个目录放论文正式实验入口，和探索性的 `ablation_experiments.py` 分开。

当前原则：论文实验入口和探索脚本分开；正式脚本优先写得直接、清楚。
主实验和超参数分析都把关键配置放在脚本顶部，方便后续改参数和查来源。

## 命名

目录名用 `paper_experiments`，主要有两个好处：

1. 一眼能看出这是论文实验
2. 适合直接作为 Python package 导入

阶段消融的变体命名：

| Variant | Stages | Meaning |
| --- | --- | --- |
| `4` | 4 | 传统端到端对照，Stage4 直接训练 20 epoch，学习率为 `-5-3-1` |
| `1-4` | 1-4 | 只做 Adapter 预热，然后直接哈希校准 |
| `1-3-4` | 1-3-4 | Adapter 预热 + 标签投影 + 哈希校准 |
| `2-4` | 2-4 | 无 Stage1，Stage2 直接分类微调，然后哈希校准 |
| `2-3-4` | 2-3-4 | 无 Stage1，Stage2 直接分类微调 + 标签投影 + 哈希校准 |
| `1-2-4` | 1-2-4 | 分类两阶段完整，但不做标签投影 |
| `1-2-3-4` | 1-2-3-4 | 完整流程 |

## 运行方式

### 主实验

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

| Dataset | Stage 3 projector lr | Stage 4 clip lr | Stage 4 adapter lr | Stage 4 projector lr |
| --- | --- | --- | --- | --- |
| `flickr25k` | `1e-3` | `1e-8` | `1e-3` | `1e-6` |
| `nuswide` | `1e-3` | `1e-8` | `1e-3` | `1e-6` |
| `coco2017` | `1e-1` | `0` | `0` | `1e-1` |

其中 `flickr25k` 和 `nuswide` 的 Stage 4 设置对应项目日志最后的
`else=3-6-8`：结合网格实验结果，按
`adapter=1e-3、projector=1e-6、clip=1e-8` 理解。

### 超参数分析

超参数分析只扫描两组变量：

- `tp`: `0.01, 0.07, 0.1, 0.7, 1, 1.3, 2, 10`
- `wq`: `0.001, 0.01, 0.1, 1, 10`

默认在 `coco2017`、`64bit` 上运行。先预览：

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
  --dataset flickr25k \
  --bit 64
```

### 阶段消融

先预览配置，不启动训练：

```bash
python -m paper_experiments.run_stage_ablation --dry-run
```

运行默认的 COCO 16bit 阶段消融：

```bash
python -m paper_experiments.run_stage_ablation
```

只跑部分变体：

```bash
python -m paper_experiments.run_stage_ablation --only 4 1-2-3-4
```

临时切到 Flickr 做同一组阶段消融：

```bash
python -m paper_experiments.run_stage_ablation --dataset flickr25k
```

默认论文消融使用 `coco2017 + 16bit`；如果切换数据集，脚本会自动使用
该数据集当前最佳 Stage3/Stage4 配置。

