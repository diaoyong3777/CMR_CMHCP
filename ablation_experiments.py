# 消融实验
import datetime
import os
import time
from copy import deepcopy
from glob import glob

from config import Config
from main import run_pipeline


ROOT = "results/ablation_results/flickr_stage3_lr"
DELETE_PTH_AFTER_EXP = 0
PRETRAINED_DIR = f"{ROOT}/f64_c0_a0_p4"  # 已完成 Stage 1/2 的实验目录


BASE = dict(
    seed=0,
    dataset="mirflickr25k",
    loss_weights=[1, 0, 0.1],  # 损失权重 [w_supcon, w_infonce, w_quant]
    pos_margin=0.1,
    temperature_end=None,
    learnable_temperature=False,
    temperature_lr=0,
    quant_mode="l2",
    pretrained_model_paths={
        1: f"{PRETRAINED_DIR}/classifier_best_model.pth",
                            # 2: f"{PRETRAINED_DIR}/projector_best_model.pth"
                            },
    stages={
        # 1: dict(enable=1, load_pretrained_model=False, epochs=5, validate_freq=1, clip_lr=1e-5, adapter_lr=1e-3, LabelProjector_lr=0, batch_size=64, warmup_proportion=0.02, b2=0.99),
        2: dict(enable=1, load_pretrained_model=True, epochs=5, validate_freq=1, clip_lr=0, adapter_lr=0, LabelProjector_lr=1e-2, mAP_mode="real", batch_size=64, warmup_proportion=0.02, b2=0.99, temperature=0.4),
        3: dict(enable=1, load_pretrained_model=True, epochs=5, validate_freq=1, clip_lr=0, adapter_lr=0, LabelProjector_lr=1e-4, mAP_mode="real", batch_size=64, warmup_proportion=0.02, b2=0.99, initial_validate=0, temperature=0.4),
    },
)


EXPS = [

    dict(name="f64_c0_a0_p4", hash_dim_list=[32], clip_lr=0, adapter_lr=0, LabelProjector_lr=1e-4),
    # dict(name="f16_c0_a0_p4", hash_dim_list=[16], clip_lr=0, adapter_lr=0, LabelProjector_lr=1e-4),

    # dict(name="f16_c0_a0_p3", hash_dim_list=[16], clip_lr=0, adapter_lr=0, LabelProjector_lr=1e-3),
    # dict(name="f16_c0_a2_p4", hash_dim_list=[16], clip_lr=0, adapter_lr=1e-2, LabelProjector_lr=1e-4),
    # dict(name="f16_c0_a3_p4", hash_dim_list=[16], clip_lr=0, adapter_lr=1e-3, LabelProjector_lr=1e-4),
    # dict(name="f16_c0_a4_p4", hash_dim_list=[16], clip_lr=0, adapter_lr=1e-4, LabelProjector_lr=1e-4),
    # dict(name="f16_c0_a5_p4", hash_dim_list=[16], clip_lr=0, adapter_lr=1e-5, LabelProjector_lr=1e-4),

    # dict(name="f16_c0_a2_p3", hash_dim_list=[16], clip_lr=0, adapter_lr=1e-2, LabelProjector_lr=1e-3),
    # dict(name="f16_c0_a3_p3", hash_dim_list=[16], clip_lr=0, adapter_lr=1e-3, LabelProjector_lr=1e-3),
    # dict(name="f16_c0_a4_p3", hash_dim_list=[16], clip_lr=0, adapter_lr=1e-4, LabelProjector_lr=1e-3),
    # dict(name="f16_c0_a5_p3", hash_dim_list=[16], clip_lr=0, adapter_lr=1e-5, LabelProjector_lr=1e-3),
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
    config_dict = {**deepcopy(BASE), **exp_config}
    config_dict["stages"][3].update(
        clip_lr=config_dict.pop("clip_lr"),
        adapter_lr=config_dict.pop("adapter_lr"),
        LabelProjector_lr=config_dict.pop("LabelProjector_lr"),
    )

    print("\n" + "=" * 60)
    print(f"实验: {name} [{i + 1}/{len(EXPS)}]")
    print(f"配置: {config_dict}")
    print("=" * 60)

    config = Config(
        mode="train",
        result_dir=f"{ROOT}/{name}",
        **config_dict,
    )
    config.log_dir = f"{ROOT}/ablation.log"

    start_time = datetime.datetime.now()
    run_pipeline(config, config.stages)
    print(f"完成 {name}, 耗时: {datetime.datetime.now() - start_time}")

    if DELETE_PTH_AFTER_EXP:
        delete_pth_files(config.result_dir)

    time.sleep(5)
