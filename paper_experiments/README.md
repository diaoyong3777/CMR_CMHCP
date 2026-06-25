# 论文实验

这个目录放论文正式实验入口，和探索性的 `ablation_experiments.py` 分开。

当前原则：每个论文实验脚本尽量自包含。也就是说，阶段消融相关的
stage 配置、变体组合和运行逻辑都先放在 `run_stage_ablation.py` 里。
等后续主结果或超参数脚本出现明显重复时，再抽公共模块。

## 命名

目录名用 `paper_experiments`，主要有两个好处：

1. 一眼能看出这是论文实验
2. 适合直接作为 Python package 导入

阶段消融的变体命名：

| Variant | Stages | Meaning |
| --- | --- | --- |
| `adapter_warmup_proj` | 1-3 | 先做适配器预热，再做标签投影 |
| `direct_cls_proj` | 2-3 | 直接分类微调，再做标签投影 |
| `two_step_cls_proj` | 1-2-3 | 适配器预热 + 分类微调 + 标签投影 |
| `full_calibrated` | 1-2-3-4 | 完整流程，外加最终哈希校准 |

## 运行方式

先预览配置，不启动训练：

```bash
python -m paper_experiments.run_stage_ablation --dry-run
```

运行默认的 COCO-R20k 16bit 阶段消融：

```bash
python -m paper_experiments.run_stage_ablation
```

只跑部分变体：

```bash
python -m paper_experiments.run_stage_ablation --only two_step_cls_proj full_calibrated
```

调整数据集、bit 位数和关键学习率：

```bash
python -m paper_experiments.run_stage_ablation \
  --dataset coco2017R20k \
  --hash-dim 16 \
  --stage3-lr 1e-2 \
  --stage4-lr 1e-5
```

