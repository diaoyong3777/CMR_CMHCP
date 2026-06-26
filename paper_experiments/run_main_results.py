from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from copy import deepcopy
from pathlib import Path


# 让脚本无论从哪里执行，都能导入项目根目录下的 config.py / main.py。
# 推荐运行方式：
#   python -m paper_experiments.run_main_results --dry-run
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402


# ==================== 1. 主实验要跑什么 ====================

# 主实验就是论文结果表的主体：
#   3 个数据集 × 3 种哈希码长度 = 9 组完整训练。
DATASETS = ["flickr25k", "nuswide", "coco2017"]
HASH_BITS = [16, 32, 64]


# 每个数据集当前采用的最佳关键配置。
# 后续如果重新调参，只需要优先改这里，不用到训练逻辑里翻。
#
# 来自项目日志最新结论：
#   3阶段：coco 用 1e-1，其他数据集用 1e-3；
#   4阶段：coco 冻结分类器，只训 projector=1e-1；
#   4阶段：flickr/nuswide 使用 clip=1e-8、adapter=1e-3、projector=1e-6。
# 日志最后写的 else=3-6-8，结合前面的网格实验，这里按
# adapter=1e-3、projector=1e-6、clip=1e-8 理解。
BEST_CONFIG = {
    "flickr25k": {
        "stage3_lr": 1e-3,
        "stage4_clip_lr": 1e-8,
        "stage4_adapter_lr": 1e-3,
        "stage4_projector_lr": 1e-6,
    },
    "nuswide": {
        "stage3_lr": 1e-3,
        "stage4_clip_lr": 1e-8,
        "stage4_adapter_lr": 1e-3,
        "stage4_projector_lr": 1e-6,
    },
    "coco2017": {
        "stage3_lr": 1e-1,
        "stage4_clip_lr": 0,
        "stage4_adapter_lr": 0,
        "stage4_projector_lr": 1e-1,
    },
}


# 论文实验中固定不变的公共设置。
# 这些值写在脚本里，是为了避免 config.py 默认值以后变化时影响论文结果。
COMMON_CONFIG = {
    "seed": 0,
    "hash_model": "MLP",
    "query_num": 5000,
    "train_num": 10000,
    "retrieval_num": None,
    "batch_size": 64,
    "loss_weights": [1, 0, 0.1],  # [SupCon权重, InfoNCE权重, 量化损失权重]
    "temperature": 0.7,
    "temperature_end": None,
    "learnable_temperature": False,
    "temperature_lr": 0,
    "quant_mode": "l2",
    "w_text": 1,
    "dropout": 0.0,
    "valid_d_type": "hamming",
    "d_type": "hamming",
    "need_tensorboard": False,
    "need_valid_loss": True,
    "save_model": True,
    "save_just_best": True,
    "save_bincode": True,
}


# ==================== 2. 训练阶段配置 ====================

def make_stages(dataset: str, epochs: int) -> dict:
    """生成完整四阶段训练配置。

    这里不做复杂封装，只把四个阶段按训练顺序写清楚：
    1. 先训练 Adapter，让 CLIP 特征能预测多标签语义；
    2. 再小学习率微调 CLIP + Adapter；
    3. 用真实标签训练 LabelProjector，建立标签到哈希空间的映射；
    4. 冻结分类器，只校准 LabelProjector，使其适配真实图文预测分布。
    """

    best = BEST_CONFIG[dataset]

    return {
        1: {
            "enable": 1,
            "load_pretrained_model": False,
            "epochs": epochs,
            "validate_freq": 1,
            "adapter_lr": 1e-3,
            "batch_size": 64,
            "warmup_proportion": 0.02,
            "b2": 0.99,
        },
        2: {
            "enable": 1,
            "load_pretrained_model": True,
            "epochs": epochs,
            "validate_freq": 1,
            "clip_lr": 1e-5,
            "adapter_lr": 1e-5,
            "batch_size": 64,
            "warmup_proportion": 0.02,
            "b2": 0.99,
        },
        3: {
            "enable": 1,
            "load_pretrained_model": True,
            "epochs": epochs,
            "validate_freq": 1,
            "LabelProjector_lr": best["stage3_lr"],
            "mAP_mode": "both",
            "batch_size": 64,
            "warmup_proportion": 0.02,
            "b2": 0.99,
            "temperature": COMMON_CONFIG["temperature"],
        },
        4: {
            "enable": 1,
            "load_pretrained_model": True,
            "epochs": epochs,
            "validate_freq": 1,
            # Stage 4 是最终哈希校准。
            # coco 仍然冻结分类器；flickr/nuswide 根据最新实验小幅解冻分类器。
            "clip_lr": best["stage4_clip_lr"],
            "adapter_lr": best["stage4_adapter_lr"],
            "LabelProjector_lr": best["stage4_projector_lr"],
            "mAP_mode": "real",
            "batch_size": 64,
            "warmup_proportion": 0.02,
            "b2": 0.99,
            # 先验证 epoch 0，可以保留 Stage 3 已经很好的结果，
            # 避免 Stage 4 如果负优化时把最佳点漏掉。
            "initial_validate": True,
            "temperature": COMMON_CONFIG["temperature"],
        },
    }


def make_config(dataset: str, bit: int, result_dir: Path, stages: dict) -> Config:
    """把上面的普通字典转换成项目已有 Config。"""

    config_values = deepcopy(COMMON_CONFIG)
    return Config(
        mode="train",
        dataset=dataset,
        hash_dim=bit,
        result_dir=str(result_dir),
        stages=stages,
        **config_values,
    )


# ==================== 3. 执行逻辑 ====================

def print_preview(index: int, total: int, dataset: str, bit: int, result_dir: Path, stages: dict) -> None:
    """打印实验配置，dry-run 时用来检查是否符合预期。"""

    best = BEST_CONFIG[dataset]
    print("\n" + "=" * 72)
    print(f"主实验 [{index}/{total}]")
    print(f"dataset: {dataset}")
    print(f"hash_bit: {bit}")
    print(f"result_dir: {result_dir}")
    print(f"stage3_lr: {best['stage3_lr']}")
    print(
        "stage4_lr: "
        f"clip={best['stage4_clip_lr']}, "
        f"adapter={best['stage4_adapter_lr']}, "
        f"projector={best['stage4_projector_lr']}"
    )
    print("stages:")
    for stage_id, stage_cfg in stages.items():
        print(f"  Stage {stage_id}: {stage_cfg}")
    print("=" * 72)


def run_one_experiment(index: int, total: int, args: argparse.Namespace, dataset: str, bit: int) -> None:
    """运行单个 dataset + bit 实验。"""

    stages = make_stages(dataset, args.epochs)
    result_dir = Path(args.root) / f"{dataset}_{bit}bit"
    print_preview(index, total, dataset, bit, result_dir, stages)

    if args.dry_run:
        return

    # 只有真正训练时才导入 main.run_pipeline。
    # 这样 dry-run 可以很快完成，也不会提前初始化训练环境。
    from main import run_pipeline

    config = make_config(dataset, bit, result_dir, stages)
    start_time = datetime.datetime.now()
    run_pipeline(config, config.stages)
    print(f"完成 {dataset}_{bit}bit，耗时: {datetime.datetime.now() - start_time}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行论文主实验：3数据集 × 3比特。")
    parser.add_argument("--root", default="results/paper/main_results")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--bits", type=int, nargs="+", default=HASH_BITS)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sleep-seconds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    total = len(args.datasets) * len(args.bits)
    index = 0
    for dataset in args.datasets:
        for bit in args.bits:
            index += 1
            run_one_experiment(index, total, args, dataset, bit)

            # 长时间连续训练时，稍微停一下，给系统和显存清理一点缓冲时间。
            if not args.dry_run and args.sleep_seconds > 0 and index < total:
                time.sleep(args.sleep_seconds)


if __name__ == "__main__":
    main()
