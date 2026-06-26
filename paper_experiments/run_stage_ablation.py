from __future__ import annotations

import argparse
import datetime
import os
import sys
import time
from copy import deepcopy
from pathlib import Path


# 允许从项目根目录外执行：
#   python -m paper_experiments.run_stage_ablation
# 否则直接导入 config.py 时可能找不到项目根目录。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config, normalize_hash_dim  # noqa: E402


# ==================== 1. 论文实验锁定配置 ====================

# 阶段消融论文表默认使用 COCO + 16bit。
# 但脚本允许临时切到 flickr/nuswide 做验证，例如：
#   python -m paper_experiments.run_stage_ablation --dataset flickr25k
DEFAULT_STAGE_ABLATION_DATASET = "coco2017"
STAGE_ABLATION_HASH_DIM = "16"

# 不同数据集采用项目日志中的当前最佳配置。
# COCO：冻结分类器，只训 LabelProjector；
# flickr/nuswide：Stage4 小幅解冻分类器，按日志 else=3-6-8 理解为
# adapter=1e-3、projector=1e-6、clip=1e-8。
DATASET_STAGE_CONFIG = {
    "flickr25k": dict(stage3_lr=1e-3, stage4_clip_lr=1e-8, stage4_adapter_lr=1e-3, stage4_projector_lr=1e-6),
    "nuswide": dict(stage3_lr=1e-3, stage4_clip_lr=1e-8, stage4_adapter_lr=1e-3, stage4_projector_lr=1e-6),
    "coco2017": dict(stage3_lr=1e-1, stage4_clip_lr=0, stage4_adapter_lr=0, stage4_projector_lr=1e-1),
}

# “4” 变体用于模拟传统端到端训练：不做前置阶段，直接在真实图文检索目标上联合优化。
# 这里的 (-5-3-1) 表示 clip=1e-5、adapter=1e-3、projector=1e-1，训练 20 epoch。
END_TO_END_STAGE4 = dict(clip_lr=1e-5, adapter_lr=1e-3, projector_lr=1e-1, epochs=20)


# 阶段消融公共基础配置。
# 注意：这里不放 stages，它们由具体实验变体决定。
# dataset/hash_dim 仍通过 argparse 进入 Config。
# dataset 默认是 coco2017，但允许临时切到 flickr25k/nuswide；
# hash_dim 仍固定为 16bit，因为阶段消融表只需要一个 bit 设置。
#
# 这里显式写出来的字段，后续即使 config.py 默认值改了，也不会影响本脚本。
# 这样做的目的不是完全摆脱 Config，而是锁住论文实验中最容易影响结果的关键项。
BASE = dict(
    seed=0,
    hash_model="MLP",
    # 损失权重为 [w_supcon, w_infonce, w_quant]。
    # 本脚本只做阶段消融，不做损失函数消融，因此固定这组权重。
    loss_weights=[1, 0, 0.1],
    batch_size=64,
    # 关闭温度调度和可学习温度，保证阶段消融只比较训练流程差异。
    temperature_end=None,
    temperature_schedule="cosine",
    learnable_temperature=False,
    temperature_lr=0,
    # 量化形式先固定；如果后续要分析量化，再单独放到超参数脚本里。
    quant_mode="l2",
    w_text=1,
    dropout=0.0,
    valid_d_type="hamming",
    d_type="hamming",
    need_tensorboard=False,
    need_valid_loss=True,
    # 必须保存中间模型，因为后续阶段会加载前面阶段的 checkpoint。
    save_model=True,
    save_just_best=True,
    save_bincode=True,
)


# 数据划分也在论文脚本中显式锁定。
# 默认论文消融用 COCO；其他数据集用于临时验证，保持同样 query/train 设置。
DATASET_SPLITS = {
    "flickr25k": dict(query_num=5000, train_num=10000, retrieval_num=None),
    "nuswide": dict(query_num=5000, train_num=10000, retrieval_num=None),
    "coco2017": dict(query_num=5000, train_num=10000, retrieval_num=None),
}


# 变体名用于结果目录和 --only 参数。
# 直接用数字命名，目录名就等于训练阶段序列，最省心也最容易对表。
VARIANT_LABELS = {
    "4": "4",
    "1-4": "1-4",
    "1-3-4": "1-3-4",
    "2-4": "2-4",
    "2-3-4": "2-3-4",
    "1-2-4": "1-2-4",
    "1-2-3-4": "1-2-3-4",
}


# ==================== 2. 阶段配置模板 ====================

def make_stage1_adapter_warmup() -> dict:
    """Stage 1：只训练图像/文本 Adapter。

    目的：冻结 CLIP 主干，让轻量适配器先学会从 CLIP 特征预测多标签语义。
    这一阶段的指标是分类指标，不直接作为最终检索结论。
    """

    return dict(
        enable=1,
        load_pretrained_model=False,
        epochs=5,
        validate_freq=1,
        adapter_lr=1e-3,
        batch_size=64,
        warmup_proportion=0.02,
        b2=0.99,
    )


def make_stage2_from_stage1() -> dict:
    """Stage 2：加载 Stage 1 分类器后继续微调 CLIP + Adapter。"""

    return dict(
        enable=1,
        load_pretrained_model=True,
        epochs=5,
        validate_freq=1,
        clip_lr=1e-5,
        adapter_lr=1e-5,
        batch_size=64,
        warmup_proportion=0.02,
        b2=0.99,
    )


def make_stage2_direct_cls() -> dict:
    """直接分类微调对照组。

    这个变体跳过 Stage 1，不加载预热 checkpoint。
    adapter_lr 设为 1e-3，是为了让从零开始的 Adapter 有足够学习强度。
    因此论文中应解释为 DirectCls，而不是简单的 w/o Stage1。
    """

    return dict(
        enable=1,
        load_pretrained_model=False,
        epochs=5,
        validate_freq=1,
        clip_lr=1e-5,
        adapter_lr=1e-3,
        batch_size=64,
        warmup_proportion=0.02,
        b2=0.99,
    )


def make_stage4_end_to_end() -> dict:
    """传统端到端对照：直接训练 Stage 4，连续 20 epoch。

    这个变体不加载 Stage 1/2/3 checkpoint，相当于让分类器和投影器在
    真实图文哈希目标上一起学习，用来对照分阶段训练是否真的有帮助。
    """

    return dict(
        enable=1,
        load_pretrained_model=False,
        epochs=END_TO_END_STAGE4["epochs"],
        validate_freq=1,
        clip_lr=END_TO_END_STAGE4["clip_lr"],
        adapter_lr=END_TO_END_STAGE4["adapter_lr"],
        LabelProjector_lr=END_TO_END_STAGE4["projector_lr"],
        mAP_mode="real",
        batch_size=64,
        warmup_proportion=0.02,
        b2=0.99,
        initial_validate=True,
        temperature=0.7,
    )


def make_stage3_label_projection(lr: float) -> dict:
    """Stage 3：使用真实标签训练 LabelProjector。

    mAP_mode="both" 会同时记录两类指标：
    - label_mAP：真实标签码本本身的哈希结构；
    - real_mAP：图文预测标签经过投影后的真实检索能力。
    """

    return dict(
        enable=1,
        load_pretrained_model=True,
        epochs=5,
        validate_freq=1,
        LabelProjector_lr=lr,
        mAP_mode="both",
        batch_size=64,
        warmup_proportion=0.02,
        b2=0.99,
        temperature=0.7,
    )


def make_stage4_hash_calibration(stage_cfg: dict) -> dict:
    """Stage 4：最终哈希校准。

    不同数据集的 Stage4 解冻策略不同：
    - COCO：冻结 CLIP/Adapter，只调整 LabelProjector；
    - flickr/nuswide：小幅解冻 CLIP 和 Adapter。
    目的：用真实图文预测语义向量来校准标签投影器，缓解
    “真实标签输入”和“图文预测标签输入”之间的分布差异。
    """

    return dict(
        enable=1,
        load_pretrained_model=True,
        epochs=5,
        validate_freq=1,
        clip_lr=stage_cfg["stage4_clip_lr"],
        adapter_lr=stage_cfg["stage4_adapter_lr"],
        LabelProjector_lr=stage_cfg["stage4_projector_lr"],
        mAP_mode="real",
        batch_size=64,
        warmup_proportion=0.02,
        b2=0.99,
        initial_validate=True,
        temperature=0.7,
    )


# ==================== 3. 阶段消融变体 ====================

def make_result_dir(root: str, dataset: str, hash_dim_tag: str, variant: str) -> str:
    # 目录名包含 dataset / bit / variant，后续看结果时能直接反查实验来源。
    return str(Path(root) / f"{dataset}_{hash_dim_tag}bit_{variant}")


def build_experiments(args: argparse.Namespace) -> list[dict]:
    """构造阶段消融的七个实验变体。

    这里故意把变体定义放在本脚本里，而不是抽到公共配置文件：
    打开 run_stage_ablation.py 就能直接看到阶段消融表的全部实验来源。
    """

    dataset = args.dataset
    hash_dim_tag = "-".join(str(bit) for bit in normalize_hash_dim(args.hash_dim))
    stage_cfg = DATASET_STAGE_CONFIG[dataset]

    return [
        dict(
            name="4",
            label=VARIANT_LABELS["4"],
            result_dir=make_result_dir(args.root, dataset, hash_dim_tag, "4"),
            stages={
                4: make_stage4_end_to_end(),
            },
            pretrained_stage_aliases={},
        ),
        dict(
            name="1-4",
            label=VARIANT_LABELS["1-4"],
            result_dir=make_result_dir(args.root, dataset, hash_dim_tag, "1-4"),
            stages={
                1: make_stage1_adapter_warmup(),
                4: make_stage4_hash_calibration(stage_cfg),
            },
            # Stage4 默认读取 Stage2 分类器和 Stage3 投影器。
            # 1-4 没有 Stage2/3，因此都从 Stage1 checkpoint 起步：
            # 分类器用 Stage1 训练结果，投影器则使用 Stage1 checkpoint 中的随机初始化状态。
            pretrained_stage_aliases={2: 1, 3: 1},
        ),
        dict(
            name="1-3-4",
            label=VARIANT_LABELS["1-3-4"],
            result_dir=make_result_dir(args.root, dataset, hash_dim_tag, "1-3-4"),
            stages={
                1: make_stage1_adapter_warmup(),
                3: make_stage3_label_projection(stage_cfg["stage3_lr"]),
                4: make_stage4_hash_calibration(stage_cfg),
            },
            # 1-3-4 没有 Stage2，因此 Stage3/4 需要的“Stage2 分类器”
            # 都映射到 Stage1 checkpoint。
            pretrained_stage_aliases={2: 1},
        ),
        dict(
            name="2-4",
            label=VARIANT_LABELS["2-4"],
            result_dir=make_result_dir(args.root, dataset, hash_dim_tag, "2-4"),
            stages={
                # 无 Stage1 预热，所以 Stage2 的 adapter_lr 稍高。
                2: make_stage2_direct_cls(),
                4: make_stage4_hash_calibration(stage_cfg),
            },
            # 2-4 没有 Stage3，Stage4 的投影器从 Stage2 checkpoint 中的随机初始化状态起步。
            pretrained_stage_aliases={3: 2},
        ),
        dict(
            name="2-3-4",
            label=VARIANT_LABELS["2-3-4"],
            result_dir=make_result_dir(args.root, dataset, hash_dim_tag, "2-3-4"),
            stages={
                # 直接从 Stage 2 开始训练分类器，不加载 Stage 1 checkpoint。
                # 因为少了 Stage1 预热，make_stage2_direct_cls() 里 adapter_lr 会更高。
                2: make_stage2_direct_cls(),
                3: make_stage3_label_projection(stage_cfg["stage3_lr"]),
                4: make_stage4_hash_calibration(stage_cfg),
            },
            pretrained_stage_aliases={},
        ),
        dict(
            name="1-2-4",
            label=VARIANT_LABELS["1-2-4"],
            result_dir=make_result_dir(args.root, dataset, hash_dim_tag, "1-2-4"),
            stages={
                1: make_stage1_adapter_warmup(),
                2: make_stage2_from_stage1(),
                4: make_stage4_hash_calibration(stage_cfg),
            },
            # 1-2-4 没有 Stage3，Stage4 的投影器从 Stage2 checkpoint 中的随机初始化状态起步。
            pretrained_stage_aliases={3: 2},
        ),
        dict(
            name="1-2-3-4",
            label=VARIANT_LABELS["1-2-3-4"],
            result_dir=make_result_dir(args.root, dataset, hash_dim_tag, "1-2-3-4"),
            stages={
                # 完整流程，用来检验 Stage 4 哈希校准是否带来收益。
                1: make_stage1_adapter_warmup(),
                2: make_stage2_from_stage1(),
                3: make_stage3_label_projection(stage_cfg["stage3_lr"]),
                4: make_stage4_hash_calibration(stage_cfg),
            },
            pretrained_stage_aliases={},
        ),
    ]


def build_config(args: argparse.Namespace, exp: dict) -> Config:
    """把一个实验变体转换成项目已有的 Config。"""

    config_dict = deepcopy(BASE)
    config_dict.update(DATASET_SPLITS[args.dataset])
    config_dict["dataset"] = args.dataset
    config_dict["hash_dim"] = args.hash_dim
    config_dict["stages"] = deepcopy(exp["stages"])

    config = Config(
        mode="train",
        result_dir=exp["result_dir"],
        **config_dict,
    )

    # 部分跳阶段实验需要改写前序 checkpoint 的来源。
    aliases = exp.get("pretrained_stage_aliases") or {}
    if aliases:
        config.pretrained_model_paths = dict(config.pretrained_model_paths)
        for target_stage, source_stage in aliases.items():
            config.pretrained_model_paths[target_stage] = config.stage_model_paths[source_stage]

    return config


# ==================== 4. 执行逻辑与命令行参数 ====================

def print_config_preview(exp: dict, config: Config, index: int, total: int) -> None:
    """打印 dry-run 信息，方便训练前检查路径和阶段配置。"""

    print("\n" + "=" * 72)
    print(f"Experiment: {exp['name']} ({exp['label']}) [{index}/{total}]")
    print(f"dataset: {config.dataset}")
    print(f"hash_dim: {config.hash_dim}")
    print(f"hash_dim_list: {config.hash_dim_list}")
    print(f"result_dir: {config.result_dir}")
    print(f"pretrained_model_paths: {config.pretrained_model_paths}")
    print("stages:")
    for stage_id, stage_cfg in config.stages.items():
        print(f"  Stage {stage_id}: {stage_cfg}")
    print("=" * 72)


def run_experiments(args: argparse.Namespace) -> None:
    """顺序执行阶段消融实验。"""

    os.chdir(PROJECT_ROOT)

    experiments = build_experiments(args)
    only = set(args.only) if args.only else None
    selected = [exp for exp in experiments if only is None or exp["name"] in only]

    if not selected:
        raise ValueError("没有选中任何实验，请检查 --only 参数。")

    for index, exp in enumerate(selected, start=1):
        config = build_config(args, exp)
        print_config_preview(exp, config, index, len(selected))

        if args.dry_run:
            continue

        # 延迟导入训练入口，保证 --dry-run 不依赖完整训练环境。
        from main import run_pipeline

        start_time = datetime.datetime.now()
        run_pipeline(config, config.stages)
        elapsed = datetime.datetime.now() - start_time
        print(f"完成 {exp['name']}, 耗时: {elapsed}")

        if args.sleep_seconds > 0 and index < len(selected):
            time.sleep(args.sleep_seconds)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行论文阶段消融实验。")
    parser.add_argument("--root", default=f"results/paper/stage_ablation")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_STAGE_CONFIG),
        default=DEFAULT_STAGE_ABLATION_DATASET,
        help="阶段消融默认使用 coco2017；也可临时切到 flickr25k/nuswide 验证。",
    )
    parser.add_argument(
        "--hash-dim",
        choices=[STAGE_ABLATION_HASH_DIM],
        default=STAGE_ABLATION_HASH_DIM,
        help="阶段消融固定使用 16bit。",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help=f"只运行指定变体。可选值: {', '.join(VARIANT_LABELS)}",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sleep-seconds", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_experiments(args)


if __name__ == "__main__":
    main()
