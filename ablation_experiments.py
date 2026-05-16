# 消融实验 - Stage 4 NUSWIDE（冻结 CLIP / 冻结 adapter+projector / 全参数）
from math import sqrt

from config import Config
from trainer import Trainer
import datetime
import time
import torch
import numpy as np

ROOT = "results/ablation_results/stage4"

# 预训练模型路径（Stage 1 分类器 + Stage 3 标签投影器）
PRETRAIN_DIR = "results/temp/MLP-nuswide-[16]bit111"

BASE = dict(
    dataset="nuswide",
    hash_dim_list=[16],
    train_stage=4,
    need_tensorboard=False,
    save_model=False,
    # Stage 4 加载预训练的 Stage1 & Stage3 模型
    load_pretrained_model=True,
    pretrained_model_paths={
        1: f"{PRETRAIN_DIR}/classifier_pre_best_model.pth",
        3: f"{PRETRAIN_DIR}/projector_best_model.pth",
    },
    # Stage 4 评估用真实 mAP
    use_real_mAP=True,
    batch_size=128,
    epochs=5,
    validate_freq=1,
    warmup_proportion=0.02,
    b2=0.99,
)

EXPS = [
    # ===== 只训 CLIP =====
    dict(name="nuswide、5-0-0、", clip_lr=1e-5, adapter_lr=0, LabelProjector_lr=0),
    dict(name="nuswide、4-0-0、", clip_lr=1e-4, adapter_lr=0, LabelProjector_lr=0),

    # ===== 只训 adapter + projector（冻结 CLIP）====
    dict(name="nuswide、0-6-6、", clip_lr=0, adapter_lr=1e-6, LabelProjector_lr=1e-6),
    dict(name="nuswide、0-5-5、", clip_lr=0, adapter_lr=1e-5, LabelProjector_lr=1e-5),
    dict(name="nuswide、0-4-4、", clip_lr=0, adapter_lr=1e-4, LabelProjector_lr=1e-4),
    dict(name="nuswide、0-3-3、", clip_lr=0, adapter_lr=1e-3, LabelProjector_lr=1e-3),
    dict(name="nuswide、0-2-2、", clip_lr=0, adapter_lr=1e-2, LabelProjector_lr=1e-2),

    # ===== 全参数 =====
    dict(name="nuswide、5-3-3、", clip_lr=1e-5, adapter_lr=1e-3, LabelProjector_lr=1e-3),
]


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

    time.sleep(5)
