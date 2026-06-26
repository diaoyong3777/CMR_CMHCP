from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from copy import deepcopy
from pathlib import Path


# 推荐运行方式：
#   python -m paper_experiments.run_hyperparameter_analysis --dry-run
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config  # noqa: E402


# ==================== 1. 超参数实验要扫什么 ====================

DATASETS = ["flickr25k", "nuswide", "coco2017"]

# dy 指定的温度系数 tp 扫描范围。
# 先用 flickr25k + 16bit 低成本看趋势，不在 COCO 上一次性铺太多实验。
TP_VALUES = [0.01, 0.07, 0.7, 1, 7]

# dy 指定的量化损失权重 wq 扫描范围。
WQ_VALUES = [0, 0.001, 0.01, 0.1, 1]


# 超参数分析需要有一个“基准最佳配置”，然后每次只改一个变量。
# 这里和主实验保持一致：不同数据集使用各自当前最优的 Stage 3/4 设置。
#
# 来自项目日志最新结论：
#   3阶段：coco 用 1e-1，其他数据集用 1e-3；
#   4阶段：coco 用 clip=0、adapter=0、projector=1e-1；
#   4阶段：flickr/nuswide 用 clip=1e-8、adapter=1e-3、projector=1e-6。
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


# ==================== 2. 训练配置生成 ====================

def value_name(value: float) -> str:
    """把浮点数变成适合目录名的字符串。

    例如：
    - 0.01 -> 0p01
    - 1e-05 -> 1em05
    """

    return f"{value:g}".replace(".", "p").replace("-", "m")


def make_stages(dataset: str, epochs: int, temperature: float) -> dict:
    """生成完整四阶段训练配置。

    超参数分析为了变量干净，每个 tp / wq 都从 Stage 1 重新训练。
    这样代价更高，但结论更好解释：每组结果只对应当前这一组配置。
    如果后续想省时间，可以再改成加载公共 Stage 2 checkpoint。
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
            "temperature": temperature,
        },
        4: {
            "enable": 1,
            "load_pretrained_model": True,
            "epochs": epochs,
            "validate_freq": 1,
            "clip_lr": best["stage4_clip_lr"],
            "adapter_lr": best["stage4_adapter_lr"],
            "LabelProjector_lr": best["stage4_projector_lr"],
            "mAP_mode": "real",
            "batch_size": 64,
            "warmup_proportion": 0.02,
            "b2": 0.99,
            "initial_validate": True,
            "temperature": temperature,
        },
    }


def make_config(
    dataset: str,
    bit: int,
    result_dir: Path,
    stages: dict,
    loss_weights: list[float],
    temperature: float,
) -> Config:
    """把普通字典转换成项目已有 Config。"""

    config_values = deepcopy(COMMON_CONFIG)
    config_values["loss_weights"] = loss_weights
    config_values["temperature"] = temperature

    return Config(
        mode="train",
        dataset=dataset,
        hash_dim=bit,
        result_dir=str(result_dir),
        stages=stages,
        **config_values,
    )


# ==================== 3. 实验列表与执行 ====================

def build_experiments(args: argparse.Namespace) -> list[dict]:
    """根据 --only 生成需要运行的超参数实验。"""

    experiments = []

    if args.only in ["all", "tp"]:
        for tp in TP_VALUES:
            experiments.append(
                {
                    "name": f"tp_{value_name(tp)}",
                    "kind": "tp",
                    "value": tp,
                    "temperature": tp,
                    "loss_weights": [1, 0, 0.1],
                }
            )

    if args.only in ["all", "wq"]:
        for wq in WQ_VALUES:
            experiments.append(
                {
                    "name": f"wq_{value_name(wq)}",
                    "kind": "wq",
                    "value": wq,
                    "temperature": COMMON_CONFIG["temperature"],
                    "loss_weights": [1, 0, wq],
                }
            )

    return experiments


def print_preview(index: int, total: int, args: argparse.Namespace, exp: dict, result_dir: Path, stages: dict) -> None:
    """打印实验配置，dry-run 时用来检查是否符合预期。"""

    best = BEST_CONFIG[args.dataset]
    print("\n" + "=" * 72)
    print(f"超参数实验 [{index}/{total}]")
    print(f"type: {exp['kind']}")
    print(f"value: {exp['value']}")
    print(f"dataset: {args.dataset}")
    print(f"hash_bit: {args.bit}")
    print(f"result_dir: {result_dir}")
    print(f"stage3_lr: {best['stage3_lr']}")
    print(
        "stage4_lr: "
        f"clip={best['stage4_clip_lr']}, "
        f"adapter={best['stage4_adapter_lr']}, "
        f"projector={best['stage4_projector_lr']}"
    )
    print(f"temperature: {exp['temperature']}")
    print(f"loss_weights: {exp['loss_weights']}")
    print("stages:")
    for stage_id, stage_cfg in stages.items():
        print(f"  Stage {stage_id}: {stage_cfg}")
    print("=" * 72)


def run_one_experiment(index: int, total: int, args: argparse.Namespace, exp: dict) -> None:
    """运行单个超参数实验。"""

    stages = make_stages(args.dataset, args.epochs, exp["temperature"])
    result_dir = Path(args.root) / f"{args.dataset}_{args.bit}bit" / exp["name"]
    print_preview(index, total, args, exp, result_dir, stages)

    if args.dry_run:
        return

    from main import run_pipeline

    config = make_config(
        dataset=args.dataset,
        bit=args.bit,
        result_dir=result_dir,
        stages=stages,
        loss_weights=exp["loss_weights"],
        temperature=exp["temperature"],
    )
    start_time = datetime.datetime.now()
    run_pipeline(config, config.stages)
    print(f"完成 {exp['name']}，耗时: {datetime.datetime.now() - start_time}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行论文超参数分析：tp 和 wq。")
    parser.add_argument("--root", default="results/paper/hyperparameter_analysis")
    parser.add_argument("--dataset", choices=DATASETS, default="flickr25k")
    parser.add_argument("--bit", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument(
        "--only",
        choices=["all", "tp", "wq"],
        default="all",
        help="all=同时扫描 tp 和 wq；tp=只扫温度；wq=只扫量化损失权重。",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sleep-seconds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.chdir(PROJECT_ROOT)

    experiments = build_experiments(args)
    total = len(experiments)
    for index, exp in enumerate(experiments, start=1):
        run_one_experiment(index, total, args, exp)

        if not args.dry_run and args.sleep_seconds > 0 and index < total:
            time.sleep(args.sleep_seconds)


if __name__ == "__main__":
    main()
