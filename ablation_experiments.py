# 消融实验
from config import Config
from trainer import Trainer
import datetime
import os
import time
import torch
from copy import deepcopy
from glob import glob

ROOT = "results/ablation_results/fast1"
DELETE_PTH_AFTER_EXP = 1

# ROOT = "results/ablation_results/final"
# DELETE_PTH_AFTER_EXP = 0


BASE = dict(
    seed = 0,
    loss_weights=[1, 0, 0.1],  # 损失权重[w_supcon,w_infonce,w_quant]
    # supcon_similarity_type="relative",  # SupCon正样本权重：relative, relative_sum, jaccard, jaccard+1
    # hash_dim=16,
    temperature_end = None,
    learnable_temperature = False,
    temperature_lr = 0,
    quant_mode = 'l2',
    stages = {
    # 1: dict(enable=1, load_pretrained_model=False, epochs=5, validate_freq=1, adapter_lr=1e-3,batch_size=64,warmup_proportion=0.02, b2=0.99),
    # 2: dict(enable=1, load_pretrained_model=True, epochs=5, validate_freq=1,clip_lr=1e-5, adapter_lr=1e-5,batch_size=64, warmup_proportion=0.02, b2=0.99),
    # 3: dict(enable=1, load_pretrained_model=True, epochs=5, validate_freq=1, LabelProjector_lr=1e-3,mAP_mode="both",batch_size=64, warmup_proportion=0.02, b2=0.99,temperature=0.7),
    4: dict(
        enable=1,
        load_pretrained_model=True,
        epochs=5,
        validate_freq=1,
        # clip_lr=1e-7,
        # adapter_lr=1e-5,
        # LabelProjector_lr=1e-5,
        mAP_mode="real",
        batch_size=64,
        warmup_proportion=0.02,
        b2=0.99,
        initial_validate=0,
        temperature=0.7,
    ),
    },
    pretrained_model_paths = {
        2: f"results/ablation_results/final/flickr25k_64bit/classifier_best_model.pth",
        3: f"results/ablation_results/final/flickr25k_64bit/projector_best_model.pth",
    }
)



EXPS = [
    # dict(name="flickr25k_16bit", dataset="flickr25k", hash_dim=16, ),
    # dict(name="nuswide_16bit", dataset="nuswide", hash_dim=16, ),
    # dict(name="coco2017_16bit", dataset="coco2017", hash_dim=16, ),
    # dict(name="flickr25k_64bit", dataset="flickr25k", hash_dim=64,),
    # dict(name="nuswide_64bit", dataset="nuswide", hash_dim=64, ),
    # dict(name="coco2017_64bit", dataset="coco2017", hash_dim=64, ),
    # dict(name="flickr25k_32bit", dataset="flickr25k", hash_dim=32, pretrained_model_paths={2: f"{ROOT}/flickr25k_16bit/classifier_best_model.pth",},),
    # dict(name="nuswide_32bit", dataset="nuswide", hash_dim=32, pretrained_model_paths={2: f"{ROOT}/nuswide_16bit/classifier_best_model.pth",},),
    # dict(name="coco2017_32bit", dataset="coco2017", hash_dim=32, pretrained_model_paths={2: f"{ROOT}/coco2017_16bit/classifier_best_model.pth",},),
    # dict(name="flickr25k_64bit", dataset="flickr25k", hash_dim=64, pretrained_model_paths={2: f"{ROOT}/flickr25k_16bit/classifier_best_model.pth",},),
    # dict(name="nuswide_64bit", dataset="nuswide", hash_dim=64, pretrained_model_paths={2: f"{ROOT}/nuswide_16bit/classifier_best_model.pth",},),
    # dict(name="coco2017_64bit", dataset="coco2017", hash_dim=64, pretrained_model_paths={2: f"{ROOT}/coco2017_16bit/classifier_best_model.pth",},),



    # dict(name="c1e-1", dataset="flickr25k", hash_dim=64, clip_lr=1e-1, adapter_lr=0,LabelProjector_lr=0),
    # dict(name="c1e-2", dataset="flickr25k", hash_dim=64, clip_lr=1e-2, adapter_lr=0,LabelProjector_lr=0),
    # dict(name="c1e-3", dataset="flickr25k", hash_dim=64, clip_lr=1e-3, adapter_lr=0,LabelProjector_lr=0),
    # dict(name="c1e-4", dataset="flickr25k", hash_dim=64, clip_lr=1e-4, adapter_lr=0,LabelProjector_lr=0),
    # dict(name="c1e-5", dataset="flickr25k", hash_dim=64, clip_lr=1e-5, adapter_lr=0,LabelProjector_lr=0),
    # dict(name="c1e-6", dataset="flickr25k", hash_dim=64, clip_lr=1e-6, adapter_lr=0,LabelProjector_lr=0),
    # dict(name="c1e-7", dataset="flickr25k", hash_dim=64, clip_lr=1e-7, adapter_lr=0,LabelProjector_lr=0),
    # dict(name="c1e-8", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=0,LabelProjector_lr=0),
    # dict(name="c1e-9", dataset="flickr25k", hash_dim=64, clip_lr=1e-9, adapter_lr=0,LabelProjector_lr=0),
    # dict(name="c1e-10", dataset="flickr25k", hash_dim=64, clip_lr=1e-10, adapter_lr=0,LabelProjector_lr=0),


    # dict(name="a1e-1p1e-1", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-1,LabelProjector_lr=1e-1),
    # dict(name="a1e-1p1e-2", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-1,LabelProjector_lr=1e-2),
    # dict(name="a1e-1p1e-3", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-1,LabelProjector_lr=1e-3),
    # dict(name="a1e-1p1e-4", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-1,LabelProjector_lr=1e-4),
    # dict(name="a1e-1p1e-5", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-1,LabelProjector_lr=1e-5),
    # dict(name="a1e-1p1e-6", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-1,LabelProjector_lr=1e-6),
    #
    # dict(name="a1e-2p1e-1", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-2,LabelProjector_lr=1e-1),
    # dict(name="a1e-2p1e-2", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-2,LabelProjector_lr=1e-2),
    # dict(name="a1e-2p1e-3", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-2,LabelProjector_lr=1e-3),
    # dict(name="a1e-2p1e-4", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-2,LabelProjector_lr=1e-4),
    # dict(name="a1e-2p1e-5", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-2,LabelProjector_lr=1e-5),
    # dict(name="a1e-2p1e-6", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-2,LabelProjector_lr=1e-6),
    #
    # dict(name="a1e-3p1e-1", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-3,LabelProjector_lr=1e-1),
    # dict(name="a1e-3p1e-2", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-3,LabelProjector_lr=1e-2),
    # dict(name="a1e-3p1e-3", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-3,LabelProjector_lr=1e-3),
    # dict(name="a1e-3p1e-4", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-3,LabelProjector_lr=1e-4),
    dict(name="a1e-3p1e-5", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-3,LabelProjector_lr=1e-5),
    dict(name="a1e-3p1e-6", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-3,LabelProjector_lr=1e-6),
    #
    # dict(name="a1e-4p1e-1", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-4, LabelProjector_lr=1e-1),
    # dict(name="a1e-4p1e-2", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-4, LabelProjector_lr=1e-2),
    # dict(name="a1e-4p1e-3", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-4, LabelProjector_lr=1e-3),
    # dict(name="a1e-4p1e-4", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-4, LabelProjector_lr=1e-4),
    dict(name="a1e-4p1e-5", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-4, LabelProjector_lr=1e-5),
    dict(name="a1e-4p1e-6", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-4, LabelProjector_lr=1e-6),
    #
    # dict(name="a1e-5p1e-1", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-5, LabelProjector_lr=1e-1),
    # dict(name="a1e-5p1e-2", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-5, LabelProjector_lr=1e-2),
    # dict(name="a1e-5p1e-3", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-5, LabelProjector_lr=1e-3),
    # dict(name="a1e-5p1e-4", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-5, LabelProjector_lr=1e-4),
    # dict(name="a1e-5p1e-5", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-5, LabelProjector_lr=1e-5),
    # dict(name="a1e-5p1e-6", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-5, LabelProjector_lr=1e-6),
    #
    # dict(name="a1e-6p1e-1", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-6, LabelProjector_lr=1e-1),
    # dict(name="a1e-6p1e-2", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-6, LabelProjector_lr=1e-2),
    # dict(name="a1e-6p1e-3", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-6, LabelProjector_lr=1e-3),
    # dict(name="a1e-6p1e-4", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-6, LabelProjector_lr=1e-4),
    # dict(name="a1e-6p1e-5", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-6, LabelProjector_lr=1e-5),
    # dict(name="a1e-6p1e-6", dataset="flickr25k", hash_dim=64, clip_lr=1e-8, adapter_lr=1e-6, LabelProjector_lr=1e-6),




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
    config_dict = {**deepcopy(BASE), **exp_config}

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
