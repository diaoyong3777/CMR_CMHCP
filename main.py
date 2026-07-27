import torch

from trainer import Trainer
from config import Config
from evaluation_metric import evaluate_metric, save_eval_excel
import argparse

# 可以临时指定配置,否则默认为config的全局项目配置
def get_args():
    """命令行参数"""
    parser = argparse.ArgumentParser()
    # 模式选择
    parser.add_argument("--mode", default=None, choices=["train", "test", "eval"],help="运行模式: 训练 或 测试 或 评估")
    # 核心参数选择
    parser.add_argument("--hash_model", default=None, choices=["MLP", "DCHMT", "NEW"], help="哈希模块选择")
    parser.add_argument("--dataset", default=None, choices=["mirflickr25k", "coco2017", "coco2017R20k", "nuswide", "nuswideR20k"],help="数据集选择")
    parser.add_argument("--hash_dim", default=None, help="哈希码维度，例如 16 或 16,32")
    parser.add_argument("--clip_model_path", type=str, default=None, help="CLIP本地权重路径；不传则自动下载/使用缓存的ViT-B/32")

    # 训练参数
    parser.add_argument("--train_stage", type=int, default=None, choices=[0, 1, 2, 3], help="训练阶段；0表示按stages顺序执行")
    parser.add_argument("--result_dir", type=str, default=None, help="训练结果以及后续测评路径")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--validate_freq", type=float, default=None, help="验证频率")
    parser.add_argument("--temperature", type=float, default=None, help="SupCon/InfoNCE温度系数")
    parser.add_argument("--temperature_end", type=float, default=None, help="阶段内温度终点；不传则固定使用temperature")
    parser.add_argument("--temperature_schedule", default=None, choices=["linear", "cosine"], help="阶段内温度变化方式")
    parser.add_argument("--learnable_temperature", action=argparse.BooleanOptionalAction, default=None, help="是否学习SupCon/InfoNCE温度系数")
    parser.add_argument("--temperature_lr", type=float, default=None, help="可学习温度参数的学习率")
    parser.add_argument("--load_pretrained_model", action=argparse.BooleanOptionalAction, default=None, help="是否加载前序阶段模型")
    parser.add_argument("--initial_validate", action=argparse.BooleanOptionalAction, default=None, help="训练前执行 epoch 0 初始验证")
    parser.add_argument("--need_valid_loss", action=argparse.BooleanOptionalAction, default=None, help="记录验证集loss")
    parser.add_argument("--mAP_mode", default=None, choices=["label", "real", "both"], help="mAP评估模式：label / real / both")
    parser.add_argument("--supcon_similarity_type", default=None, choices=["relative", "relative_sum", "jaccard", "jaccard+1"], help="SupCon正样本权重类型")

    # 测试参数
    parser.add_argument("--test_model", default=None, help="测试时指定模型路径 (默认用最好的)")

    return parser.parse_args()

def run_pipeline(base_config, stages):
    from copy import deepcopy
    import torch
    for stage_id, stage_cfg in stages.items():
        enable = stage_cfg.get("enable", True)
        if not enable:
            print(f"⏭️ 跳过 Stage {stage_id}")
            continue
        print(f"🚀 训练 Stage {stage_id}")
        cfg = deepcopy(base_config)
        cfg.train_stage = stage_id
        # 覆盖参数
        for k, v in stage_cfg.items():
            if k != "enable":
                setattr(cfg, k, v)
        trainer = Trainer(cfg)
        trainer.train()
        trainer.finalize()

        del trainer
        torch.cuda.empty_cache()


if __name__ == '__main__':
    # 获取命令行参数
    args = get_args()
    # 初始化配置
    config = Config.from_cli(args)

    # 训练或测试
    if config.mode == "train":
        # 开始训练
        # stage == 0, 则是依次训练所有阶段
        if config.train_stage == 0:
            run_pipeline(config, config.stages)
        else:
            # 单独训练某个阶段时，也应用该阶段的默认配置。
            stage_id = config.train_stage
            # 命令行显式参数优先于阶段默认值，例如 --epochs 20。
            cli_overrides = {
                key for key, value in vars(args).items() if value is not None
            }
            stage_cfg = {
                key: value
                for key, value in config.stages.get(stage_id, {}).items()
                if key not in cli_overrides
            }
            run_pipeline(config, {
                stage_id: stage_cfg,
            })
    elif config.mode == "test":
        config.train_stage = 3
        config.mAP_mode = "real"
        # 初始化训练器
        trainer = Trainer(config)
        # 测试模型
        trainer.test(ckpt_path=config.test_model)
    elif config.mode == "eval":
        config.train_stage = 0
        # 评估模型
        print("evaluating...")
        results = evaluate_metric(eval_source=config.eval_filepath,
                                  map_klist=config.map_klist,
                                  precision_klist=config.precision_klist,
                                  recall_klist=config.recall_klist,
                                  pr_rlist=config.pr_rlist,
                                  d_type=config.d_type)
        print(results)
        # 保存评估结果到excel中
        save_eval_excel(results, config.eval_xlsx_path, map_klist=config.map_klist, precision_klist=config.precision_klist, recall_klist=config.recall_klist)

