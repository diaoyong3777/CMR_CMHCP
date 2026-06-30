from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from copy import deepcopy
from pathlib import Path


# 推荐运行方式：
#   python -m paper_experiments.run_stage_ablation --dry-run
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402


DATASETS = ["coco2017"]
VARIANTS = ["1-3", "1-2-3"]


# 和论文主实验保持同一组数据集特化学习率。
# coco 的 Stage 2 / Stage 3 都只训练 LabelProjector，学习率均为 1e-1。
BEST_CONFIG = {
    "flickr25k": {
        "stage2_projector_lr": 1e-3,
        "stage3_clip_lr": 1e-8,
        "stage3_adapter_lr": 1e-3,
        "stage3_projector_lr": 1e-6,
    },
    "nuswide": {
        "stage2_projector_lr": 1e-3,
        "stage3_clip_lr": 1e-8,
        "stage3_adapter_lr": 1e-3,
        "stage3_projector_lr": 1e-6,
    },
    "coco2017": {
        "stage2_projector_lr": 1e-1,
        "stage3_clip_lr": 0,
        "stage3_adapter_lr": 0,
        "stage3_projector_lr": 1e-1,
    },
}


COMMON_CONFIG = {
    "seed": 0,
    "hash_model": "MLP",
    "query_num": 5000,
    "train_num": 10000,
    "retrieval_num": None,
    "batch_size": 64,
    "loss_weights": [1, 0, 0.1],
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


def make_stage1(epochs: int) -> dict:
    """新 Stage 1：CLIP + Adapter 多标签分类训练。"""

    return {
        "enable": 1,
        "load_pretrained_model": False,
        "epochs": epochs,
        "validate_freq": 1,
        "clip_lr": 1e-5,
        "adapter_lr": 1e-3,
        "batch_size": 64,
        "warmup_proportion": 0.02,
        "b2": 0.99,
    }


def make_stage2(dataset: str, epochs: int) -> dict:
    """新 Stage 2：用真实标签训练 LabelProjector 标签哈希码本。"""

    best = BEST_CONFIG[dataset]
    return {
        "enable": 1,
        "load_pretrained_model": True,
        "epochs": epochs,
        "validate_freq": 1,
        "LabelProjector_lr": best["stage2_projector_lr"],
        "mAP_mode": "both",
        "batch_size": 64,
        "warmup_proportion": 0.02,
        "b2": 0.99,
        "temperature": COMMON_CONFIG["temperature"],
    }


def make_stage3(dataset: str, epochs: int, *, load_stage2_projector: bool) -> dict:
    """新 Stage 3：图文预测分布下的哈希空间校准。"""

    best = BEST_CONFIG[dataset]
    return {
        "enable": 1,
        "load_pretrained_model": True,
        "load_stage2_projector": load_stage2_projector,
        "epochs": epochs,
        "validate_freq": 1,
        "clip_lr": best["stage3_clip_lr"],
        "adapter_lr": best["stage3_adapter_lr"],
        "LabelProjector_lr": best["stage3_projector_lr"],
        "mAP_mode": "real",
        "batch_size": 64,
        "warmup_proportion": 0.02,
        "b2": 0.99,
        # 只有完整 1-2-3 才需要把 Stage 2 已训练好的 projector 作为 epoch 0 记录下来。
        "initial_validate": load_stage2_projector,
        "temperature": COMMON_CONFIG["temperature"],
    }


def make_stages(dataset: str, epochs: int, variant: str) -> dict:
    if variant == "1-3":
        return {
            1: make_stage1(epochs),
            3: make_stage3(dataset, epochs, load_stage2_projector=False),
        }
    if variant == "1-2-3":
        return {
            1: make_stage1(epochs),
            2: make_stage2(dataset, epochs),
            3: make_stage3(dataset, epochs, load_stage2_projector=True),
        }
    raise ValueError(f"Unknown ablation variant: {variant}")


def make_config(dataset: str, bit: int, result_dir: Path, stages: dict) -> Config:
    config_values = deepcopy(COMMON_CONFIG)
    return Config(
        mode="train",
        dataset=dataset,
        hash_dim=bit,
        result_dir=str(result_dir),
        stages=stages,
        **config_values,
    )


def print_preview(
    index: int,
    total: int,
    dataset: str,
    bit: int,
    variant: str,
    result_dir: Path,
    stages: dict,
) -> None:
    best = BEST_CONFIG[dataset]
    print("\n" + "=" * 72)
    print(f"阶段消融 [{index}/{total}]")
    print(f"variant: {variant}")
    print(f"dataset: {dataset}")
    print(f"hash_bit: {bit}")
    print(f"result_dir: {result_dir}")
    print(f"stage2_projector_lr: {best['stage2_projector_lr']}")
    print(
        "stage3_lr: "
        f"clip={best['stage3_clip_lr']}, "
        f"adapter={best['stage3_adapter_lr']}, "
        f"projector={best['stage3_projector_lr']}"
    )
    print("stages:")
    for stage_id, stage_cfg in stages.items():
        print(f"  Stage {stage_id}: {stage_cfg}")
    print("=" * 72)


def run_one_experiment(index: int, total: int, args: argparse.Namespace, variant: str) -> None:
    stages = make_stages(args.dataset, args.epochs, variant)
    result_dir = Path(args.root) / f"{args.dataset}_{args.bit}bit_{variant}"
    print_preview(index, total, args.dataset, args.bit, variant, result_dir, stages)

    if args.dry_run:
        return

    from main import run_pipeline

    config = make_config(args.dataset, args.bit, result_dir, stages)
    start_time = datetime.datetime.now()
    run_pipeline(config, config.stages)
    print(f"完成 {variant}，耗时: {datetime.datetime.now() - start_time}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行论文阶段消融：1-3 与 1-2-3。")
    parser.add_argument("--root", default="results/paper/stage_ablation")
    parser.add_argument("--dataset", choices=DATASETS, default="coco2017")
    parser.add_argument("--bit", "--hash-dim", dest="bit", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--only", nargs="+", choices=VARIANTS, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sleep-seconds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    variants = args.only or VARIANTS
    total = len(variants)
    for index, variant in enumerate(variants, start=1):
        run_one_experiment(index, total, args, variant)

        if not args.dry_run and args.sleep_seconds > 0 and index < total:
            time.sleep(args.sleep_seconds)


if __name__ == "__main__":
    main()
