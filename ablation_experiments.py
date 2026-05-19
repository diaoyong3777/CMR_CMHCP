# 消融实验 - Stage 4 NUSWIDE（冻结 CLIP / 冻结 adapter+projector / 全参数）
from math import sqrt

from config import Config
from trainer import Trainer
import datetime
import os
import time
import torch
import numpy as np
from glob import glob

ROOT = "results/ablation_results/pk"
DELETE_PTH_AFTER_EXP = False


BASE = dict(
    temperature = 1,
    loss_weights = [1,0.1,0],  # 损失权重[w_supcon,w_infonce,w_quant]
    stages = {
    1: dict(enable=True, load_pretrained_model=False, epochs=5, validate_freq=1, adapter_lr=1e-3, batch_size=128,
            warmup_proportion=0.02, b2=0.99),
    3: dict(enable=False, load_pretrained_model=True, epochs=5, validate_freq=1, LabelProjector_lr=1e-3,
            use_real_mAP=False, batch_size=128, warmup_proportion=0.02, b2=0.99),
    4: dict(enable=True, load_pretrained_model=True, epochs=5, validate_freq=1, clip_lr=1e-5, adapter_lr=0,
            LabelProjector_lr=0, use_real_mAP=True, batch_size=128, warmup_proportion=0.2, b2=0.99),
})


EXPS = [
    # ===== 只训 CLIP =====
    dict(name="flickr_16bit", dataset="flickr25k", hash_dim_list=[16,32,64]),
    # dict(name="nuswide_16bit", dataset="nuswide", hash_dim_list=[16,32,64]),
    # dict(name="coco_16bit", dataset="coco2017", hash_dim_list=[16,32,64]),
    # dict(name="flickr_32bit", dataset="flickr25k", hash_dim_list=[32]),
    # dict(name="nuswide_32bit", dataset="nuswide", hash_dim_list=[32]),
    # dict(name="coco_32bit", dataset="coco2017", hash_dim_list=[32]),
    # dict(name="flickr_64bit", dataset="flickr25k", hash_dim_list=[64]),
    # dict(name="nuswide_64bit", dataset="nuswide", hash_dim_list=[64]),
    # dict(name="coco_64bit", dataset="coco2017", hash_dim_list=[64]),

]


def delete_pth_files(exp_dir):
    for pth in glob(os.path.join(exp_dir, "*.pth")):
        try:
            os.remove(pth)
            print(f"Deleted weight: {pth}")
        except Exception as e:
            print(f"Failed to delete {pth}: {e}")


for i, exp_config in enumerate(EXPS):
    name = exp_config.pop("name")
    config_dict = {**BASE, **exp_config}

    print("\n" + "=" * 60)
    print(f"实验: {name} [{i + 1}/{len(EXPS)}]")
    print(f"配置: {config_dict}")
    print("=" * 60)

    config = Config(
        mode="train",
        result_dir=f"{ROOT}/{name}",

        **config_dict
    )
    # 统一记录日志
    config.log_dir = f"{ROOT}/ablation.log"

    start_time = datetime.datetime.now()
    from main import run_pipeline
    # stage == 0, 则是依次训练所有阶段
    if config.train_stage == 0:
        run_pipeline(config, config.stages)
    else:
        trainer = Trainer(config)
        trainer.train()
        trainer.finalize()
        # 显式删除对象
        del trainer
        # 清理 PyTorch GPU 缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"完成 {name}, 耗时: {datetime.datetime.now() - start_time}")

    if DELETE_PTH_AFTER_EXP:
        delete_pth_files(config.result_dir)

    time.sleep(5)
