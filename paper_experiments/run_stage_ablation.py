# 论文阶段消融实验：coco2017-16bit
import datetime
import os
import sys
import time
from glob import glob
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config
from main import run_pipeline


ROOT = "results/paper/stage_ablation"
DELETE_PTH_AFTER_EXP = 1

BASE = dict(
    seed=0,
    dataset="coco2017",
    hash_dim_list=[16],
    loss_weights=[1, 0, 0.1],
    pos_margin=0.1,
)

EXPS = [
    dict(
        name="coco16_stage3_only",
        stages={
            3: dict(
                enable=1, load_pretrained_model=False, load_stage2_projector=False,
                epochs=15, validate_freq=1,
                clip_lr=1e-5, adapter_lr=1e-3, LabelProjector_lr=1e-2,
                mAP_mode="real", batch_size=64, warmup_proportion=0.02,
                b2=0.99, initial_validate=False, temperature=0.4,
            ),
        },
    ),
    dict(
        name="coco16_stage1_stage3",
        stages={
            1: dict(
                enable=1, load_pretrained_model=False, epochs=5, validate_freq=1,
                clip_lr=1e-5, adapter_lr=1e-3,LabelProjector_lr=0,
                batch_size=64, warmup_proportion=0.02, b2=0.99,
            ),
            3: dict(
                enable=1, load_pretrained_model=True, load_stage2_projector=False,
                epochs=10, validate_freq=1,
                clip_lr=0, adapter_lr=0, LabelProjector_lr=1e-2,
                mAP_mode="real", batch_size=64, warmup_proportion=0.02,
                b2=0.99, initial_validate=False, temperature=0.4,
            ),
        },
    ),
    dict(
        name="coco16_stage1_stage2_stage3",
        stages={
            1: dict(
                enable=1, load_pretrained_model=False, epochs=5, validate_freq=1,
                clip_lr=1e-5, adapter_lr=1e-3,LabelProjector_lr=0,
                batch_size=64, warmup_proportion=0.02, b2=0.99,
            ),
            2: dict(
                enable=1, load_pretrained_model=True, epochs=5, validate_freq=1,
                clip_lr=0, adapter_lr=0,LabelProjector_lr=1e-2, mAP_mode="both",
                batch_size=64, warmup_proportion=0.02, b2=0.99, temperature=0.4,
            ),
            3: dict(
                enable=1, load_pretrained_model=True, load_stage2_projector=True,
                epochs=5, validate_freq=1,
                clip_lr=0, adapter_lr=0, LabelProjector_lr=1e-1,
                mAP_mode="real", batch_size=64, warmup_proportion=0.02,
                b2=0.99, initial_validate=True, temperature=0.4,
            ),
        },
    ),
]


def delete_pth_files(exp_dir):
    for pth in glob(os.path.join(exp_dir, "*.pth")):
        try:
            os.remove(pth)
            print(f"Deleted weight: {pth}")
        except OSError as exc:
            print(f"Failed to delete {pth}: {exc}")


for i, exp_config in enumerate(EXPS):
    exp_config = exp_config.copy()
    name = exp_config.pop("name")
    config_dict = {**BASE, **exp_config}

    print("\n" + "=" * 60)
    print(f"实验: {name} [{i + 1}/{len(EXPS)}]")
    print(f"配置: {config_dict}")
    print("=" * 60)

    config = Config(mode="train", result_dir=f"{ROOT}/{name}", **config_dict)
    config.log_dir = f"{ROOT}/stage_ablation.log"

    start_time = datetime.datetime.now()
    run_pipeline(config, config.stages)
    print(f"完成 {name}, 耗时: {datetime.datetime.now() - start_time}")

    if DELETE_PTH_AFTER_EXP:
        delete_pth_files(config.result_dir)
    time.sleep(5)
