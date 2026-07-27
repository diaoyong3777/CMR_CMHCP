# 论文超参数实验：支持多个数据集-bit 任务，每个任务共享 Stage 1
import datetime
import os
import sys
import time
from copy import deepcopy
from glob import glob
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Config
from main import run_pipeline


ROOT = "results/paper/hyperparameter_analysis"
DELETE_PTH_AFTER_EXP = 1
FORCE_STAGE1 = 0

BASE = dict(
    seed=0,
    loss_weights=[1, 0, 0.1],
    pos_margin=0.1,
    stages={
        2: dict(
            enable=1, load_pretrained_model=True, epochs=5, validate_freq=1,
            clip_lr=0, adapter_lr=0, LabelProjector_lr=1e-2,
            mAP_mode="real", batch_size=64, warmup_proportion=0.02,
            b2=0.99, temperature=0.4,
        ),
        3: dict(
            enable=1, load_pretrained_model=True, epochs=5, validate_freq=1,
            clip_lr=0, adapter_lr=0, LabelProjector_lr=1e-4,
            mAP_mode="real", batch_size=64, warmup_proportion=0.02,
            b2=0.99, initial_validate=0, temperature=0.4,
        ),
    },
)

# 每项是一个独立任务；添加多项后会依次执行全部 TASKS × EXPS。
TASKS = [
    # ("mirflickr25k", 64),
    ("mirflickr25k", 16),
    # ("coco2017", 16),
    # ("coco2017", 64),
]

SHARED_STAGE1 = {
    1: dict(
        enable=1, load_pretrained_model=False, epochs=5, validate_freq=1,
        clip_lr=1e-5, adapter_lr=1e-3, LabelProjector_lr=0,
        batch_size=64, warmup_proportion=0.02, b2=0.99,
    ),
}

M_VALUES = [-1,-0.9,-0.8,-0.7,-0.6,-0.5,-0.4,-0.3,-0.2,-0.1,0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]
TP_VALUES = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]
WQ_VALUES = [0, 0.001, 0.01, 0.1, 1]



def value_name(value):
    return f"{value:g}".replace(".", "p").replace("-", "m")


EXPS = []
# 完整论文实验
for margin in M_VALUES:
    EXPS.append(dict(name=f"m_{value_name(margin)}", pos_margin=margin))

for tp in TP_VALUES:
    stages = deepcopy(BASE["stages"])
    stages[2]["temperature"] = tp
    stages[3]["temperature"] = tp
    EXPS.append(dict(name=f"tp_{value_name(tp)}", temperature=tp, stages=stages))

for wq in WQ_VALUES:
    EXPS.append(dict(name=f"wq_{value_name(wq)}", loss_weights=[1, 0, wq]))


def delete_pth_files(exp_dir):
    for pth in glob(os.path.join(exp_dir, "*.pth")):
        try:
            os.remove(pth)
            print(f"Deleted weight: {pth}")
        except OSError as exc:
            print(f"Failed to delete {pth}: {exc}")


run_index, total = 0, len(TASKS) * len(EXPS)
for dataset, bit in TASKS:
    task_base = {**BASE, "dataset": dataset, "hash_dim_list": [bit]}
    shared_root = f"{ROOT}/{dataset}_{bit}bit"
    shared_stage1_path = f"{shared_root}/shared_stage1/classifier_best_model.pth"

    if FORCE_STAGE1 or not os.path.exists(shared_stage1_path):
        shared_config = {**task_base, "stages": SHARED_STAGE1}
        config = Config(mode="train", result_dir=f"{shared_root}/shared_stage1", **shared_config)
        config.log_dir = f"{ROOT}/hyperparameter_analysis.log"

        print("\n" + "=" * 60)
        print(f"实验: {dataset}-{bit}bit/shared_stage1")
        print(f"配置: {config}")
        print("=" * 60)

        start_time = datetime.datetime.now()
        run_pipeline(config, config.stages)
        print(f"完成 {dataset}-{bit}bit/shared_stage1, 耗时: {datetime.datetime.now() - start_time}")
    else:
        print(f"共享 Stage 1 已存在，跳过训练: {shared_stage1_path}")

    for exp_config in EXPS:
        run_index += 1
        exp_config = exp_config.copy()
        name = exp_config.pop("name")
        result_dir = f"{shared_root}/{name}"
        config_dict = {**task_base, **exp_config, "pretrained_model_paths": {1: shared_stage1_path}}

        print("\n" + "=" * 60)
        print(f"实验: {dataset}-{bit}bit/{name} [{run_index}/{total}]")
        print(f"配置: {config_dict}")
        print("=" * 60)

        config = Config(mode="train", result_dir=result_dir, **config_dict)
        config.log_dir = f"{ROOT}/hyperparameter_analysis.log"

        start_time = datetime.datetime.now()
        run_pipeline(config, config.stages)
        print(f"完成 {dataset}-{bit}bit/{name}, 耗时: {datetime.datetime.now() - start_time}")

        if DELETE_PTH_AFTER_EXP:
            delete_pth_files(config.result_dir)
        time.sleep(5)
