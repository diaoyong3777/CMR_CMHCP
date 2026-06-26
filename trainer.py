import numpy as np
import torchvision.transforms
import random

from load_data_to_clip import CMRDataset, CMRDataLoader, split_data
from model import CMRModel
from loss import InfoNCELoss, QuantizationLoss, SupConLoss, PairwiseCosineMarginLoss, HardPositiveSupConLoss, EuclideanLoss, SupervisedEuclideanLoss, PairwiseNLLLoss, BCELoss
from evaluation_metric import evaluate_map, save_eval_data

import datetime
import math
import os
import torch
import pickle
import scipy.io as scio  # 用于读取.mat格式的MATLAB文件
from tqdm import tqdm
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from optimization import BertAdam  # 自定义的优化器，基于BERT的Adam优化器

import shutil
from torch.utils.tensorboard import SummaryWriter
import atexit
import logging
import pandas as pd

class Trainer:
    def __init__(self,config):
        # 配置
        self.config = config
        # 创建保存目录
        os.makedirs(self.config.result_dir, exist_ok=True)
        print(f"✅ See result at: {self.config.result_dir}")
        # ============ 日志配置 ============
        logging.basicConfig(
            level=logging.INFO,  # 输出 INFO 以上的日志【我们自己决定，避免其他第三方库的日志信息混入】
            format='%(asctime)s | %(levelname)s | %(message)s',  # 日志格式
            datefmt='%Y-%m-%d %H:%M:%S',  # 时间格式
            handlers=[
                logging.StreamHandler(),  # 控制台输出
                logging.FileHandler(self.config.log_dir, mode='a', encoding='utf-8')  # 追加到日志文件
            ]
        )
        logging.info("=" * 60)
        logging.info(f"           ===== {self.config.hash_model}-{self.config.dataset}-{self.config.hash_dim_list}bit =====")
        logging.info("=" * 60)
        seed = self.config.seed
        logging.info(f"✅ 随机种子设置为 {seed}")
        def setup_seed():
            """设置所有随机种子"""
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)  # 多GPU时使用

            # 确保CuDNN的确定性（可能会牺牲一些性能）
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        setup_seed()
        # 消耗部分随机数
        n = 1
        for _ in range(n):
            n1 = random.random()
            n2 = np.random.random()
            n3 = torch.rand(1)
            if torch.cuda.is_available():
                n4 = torch.rand(1, device='cuda')
            logging.info(f"消耗部分随机数{n1},{n2},{n3},{n4}")

        logging.info(f"✅ See result at: {self.config.result_dir}")
        logging.info(self.config)



        # ============ 训练监测 ============
        if self.config.need_tensorboard:
            # TensorBoard可视化文件目录
            tensorboard_dir = self.config.tensorboard_dir
            # 清除历史记录, 监控最新训练信息
            if self.config.mode == 'train' and os.path.exists(tensorboard_dir):
                shutil.rmtree(tensorboard_dir)
            # 创建 SummaryWriter
            self.writer = SummaryWriter(tensorboard_dir)
            # logging.info(f"✅ TensorBoard writer created at: {tensorboard_dir}")
        else:
            self.writer = None



        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 时间戳(年月日时分秒)
        self.start_datetime = datetime.datetime.now()
        logging.info(f"开始时间: {self.start_datetime.strftime('%Y-%m-%d_%H:%M:%S')}")

        # ============ 训练器初始化加载 ============
        # 1. 加载数据
        self.monitor_dataloader = None
        self.query_dataloader,self.retrieval_dataloader,self.train_dataloader,= self.load_data(
            self.config.pkl_file,
            self.config.images_dir,
            self.config.batch_size,
        )
        # 2. 加载模型
        self.model = None
        # 3. 优化器 & 调度器【训练时设置】
        self.optimizer = None
        self.scheduler = None

        # ============ 训练状态追踪 ============
        self.checkpoint_dir = self.config.checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)


        # 训练统计
        self.epoch = 0
        self.best_map_i2t = {d: 0 for d in self.config.hash_dim_list}
        self.best_map_t2i = {d: 0 for d in self.config.hash_dim_list}
        self.best_map_i2t_epoch = {d: 0 for d in self.config.hash_dim_list}
        self.best_map_t2i_epoch = {d: 0 for d in self.config.hash_dim_list}
        self.best_avg_map = {d: 0 for d in self.config.hash_dim_list}
        self.best_epoch = {d: 0 for d in self.config.hash_dim_list}
        self.map_i2t_list = {d: [] for d in self.config.hash_dim_list}
        self.map_t2i_list = {d: [] for d in self.config.hash_dim_list}
        self.label_map_i2t_list = {d: [] for d in self.config.hash_dim_list}
        self.label_map_t2i_list = {d: [] for d in self.config.hash_dim_list}
        self.best_label_avg_map = {d: 0 for d in self.config.hash_dim_list}
        self.best_label_epoch = {d: 0 for d in self.config.hash_dim_list}
        self.best_label_overall_avg_map = 0
        self.best_label_overall_epoch = 0
        self.best_overall_avg_map = 0
        self.best_overall_epoch = 0
        self.train_epoch_list = []
        self.valid_epoch_list = []
        self.train_loss_list = []
        self.valid_loss_list = []
        self.clip_lr_list = []
        self.adapter_lr_list = []
        self.LabelProjector_lr_list = []
        self.LogitScale_lr_list = []
        self.temperature_progress = 0.0
        self.epoch_temperature_trace = []
        self.best_acc_epoch = 0
        self.best_sample_acc_img = 0
        self.best_sample_acc_txt = 0
        self.best_sample_acc_avg = 0
        self.sample_acc_img_list = []
        self.sample_acc_txt_list = []

        # 缓冲区
        self.ihbuf = {} # 图像哈希码缓冲区
        self.thbuf = {} # 文本哈希码缓冲区
        self.lbuf = {} # 标签缓冲区
        self.lhbuf = {} # 标签哈希码缓冲区

        # # ============ 收尾处理【有点耗费显存, 不采纳】 ============
        # self._finalized = False  # 标记是否已经收尾
        # atexit.register(self.finalize)  # 注册到程序退出时执行

    # 加载数据
    def load_data(self,pkl_file, images_dir, batch_size = 64):
        logging.info("=====load_data=====")
        # 加载数据
        # captions = scio.loadmat("mat_dataset/coco/caption.mat")["caption"][0]  # 加载文本描述数据
        # indexs = scio.loadmat("mat_dataset/coco/index.mat")["index"]  # 加载图像路径索引
        # labels = scio.loadmat("mat_dataset/coco/label.mat")["category"]  # 加载标签数据
        # data = {
        #     "indexs": indexs,
        #     "captions": captions,
        #     "labels": labels
        # }
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)
        data = {
            "indexs": data["indexs"],
            "captions": data["captions"],
            "labels": data["labels"]
        }
        # 加载监控数据【数据未打乱前】
        monitor_data = {
            "indexs": [data["indexs"][i] for i in range(3)],
            "captions": [data["captions"][i] for i in range(3)],
            "labels": [data["labels"][i] for i in range(3)]
        }
        monitor_dataset = CMRDataset(monitor_data, images_dir=images_dir, is_train=False)
        self.monitor_dataloader = CMRDataLoader(monitor_dataset, batch_size, is_train=False, num_workers=0)

        # 划分查询集、检索集、训练集
        data = split_data(data, query_num=self.config.query_num, train_num=self.config.train_num, retrieval_num=self.config.retrieval_num ,seed=self.config.seed)
        # 打印数据集划分情况
        logging.info(f"query_data: {len(data['query_data']['indexs'])}")
        logging.info(f"train_data: {len(data['train_data']['indexs'])}")
        logging.info(f"retrieval_data: {len(data['retrieval_data']['indexs'])}")
        logging.info(f'第一个训练样本: {data["train_data"]["captions"][0]}')
        # 分别创建Dataset
        query_dataset = CMRDataset(data["query_data"], images_dir=images_dir, is_train=False)
        retrieval_dataset = CMRDataset(data["retrieval_data"], images_dir=images_dir, is_train=False)
        train_dataset = CMRDataset(data["train_data"], images_dir=images_dir, is_train=True)
        # 分别创建Dataloader
        num_workers = self.config.num_workers
        query_dataloader = CMRDataLoader(query_dataset, batch_size, is_train=False, num_workers=num_workers)
        retrieval_dataloader = CMRDataLoader(retrieval_dataset, batch_size, is_train=False, num_workers=num_workers)
        train_dataloader = CMRDataLoader(train_dataset, batch_size, is_train=True, seed=self.config.seed, num_workers=num_workers)
        return query_dataloader, retrieval_dataloader, train_dataloader

    # 加载模型
    def load_model(self):
        logging.info("=====load_model=====")
        self.model = CMRModel(config=self.config)

        # if self.writer is not None:
        #     # tensorboard可视化模型计算图【在CLIP转为32位前做可视化，避免32位的转换也加入计算图中】
        #     # 图像
        #     image = torch.ones((1, 3, 224, 224), device=self.device)
        #     # 文本（可经过tokenizer）
        #     # text = clip.tokenize(["dog"]).to(device)
        #     text = torch.ones((1, 77), dtype=torch.long, device=self.device)
        #     output1, _ = model.clip(image, text)
        #     self.writer.add_graph(model, [image, text])

        self.model.float()  # 确保模型参数为float类型
        self.model = self.model.to(self.device)

    # 加载优化器
    def load_optimizer(self):
        """
        微调CLIP
        哈希层和CLIP微调层使用不同学习率
        """
        logging.info("=== setup_optimizer ===")
        # 冻结模块
        for p in self.model.parameters():
            p.requires_grad = False

        adapter_params = (list(self.model.MultiLabelClassifier.image_adapter.parameters())
                       + list(self.model.MultiLabelClassifier.text_adapter.parameters()))

        param_groups = []

        if self.config.train_stage == 1:
            # 解冻哈希模块
            for p in adapter_params:
                p.requires_grad = True
            param_groups += [{'params': adapter_params, 'lr': self.config.adapter_lr, 'name': 'adapter'}]

        elif self.config.train_stage == 2:
            # ⚠️ 改为：只解冻 CLIP 的高层及投影层，冻结底层
            # 定义需要解冻的关键词列表（根据 ViT-B/32 的命名）
            # unfreeze_keywords = [
            #     "visual.proj",  # 视觉投影层
            #     "text_projection",  # 文本投影层
            #     "ln_final",  # 最后一层的 LayerNorm
            #     "resblocks.11",  # 最后一个 Transformer block
            #     "resblocks.10",  # 可选：再多解冻一层，增强拟合能力
            #     # 如果效果还不够，可以继续加 "resblocks.9"，但一般11+10足够
            # ]
            # clip_params = []
            # # 遍历 CLIP 模型里所有参数
            # for name, param in self.model.MultiLabelClassifier.clip.named_parameters():
            #     if any(k in name for k in unfreeze_keywords):
            #         param.requires_grad = True
            #         clip_params.append(param)
            #     else:
            #         param.requires_grad = False
            for p in self.model.MultiLabelClassifier.clip.parameters():
                p.requires_grad = True
            # Adapter 依然全部解冻
            for p in adapter_params:
                p.requires_grad = True
            param_groups += [
                {'params': self.model.MultiLabelClassifier.clip.parameters(), 'lr': self.config.clip_lr, 'name': 'clip'},  # 关键：降低学习率
                {'params': adapter_params, 'lr': self.config.adapter_lr, 'name': 'adapter'}
            ]

        elif self.config.train_stage == 3:
            for p in self.model.LabelProjector.parameters():
                p.requires_grad = True
            param_groups +=[
                {'params': self.model.LabelProjector.parameters(), 'lr': self.config.LabelProjector_lr,'name':'LabelProjector'}, # label_mlp
            ]

        elif self.config.train_stage == 4:
            # 第 4 阶段沿用 stage 3 的调度方式，仍然交给 Adam 的 cosine 学习率策略。
            clip_params = list(self.model.MultiLabelClassifier.clip.parameters())
            for p in clip_params:
                p.requires_grad = self.config.clip_lr != 0
            for p in adapter_params:
                p.requires_grad = self.config.adapter_lr != 0
            for p in self.model.LabelProjector.parameters():
                p.requires_grad = self.config.LabelProjector_lr != 0
            param_groups +=[
                {'params': clip_params, 'lr': self.config.clip_lr, 'name': 'clip'},
                {'params': adapter_params, 'lr': self.config.adapter_lr, 'name': 'adapter'},
                {'params': self.model.LabelProjector.parameters(), 'lr': self.config.LabelProjector_lr, 'name': 'LabelProjector'},# label_mlp
            ]

        logit_scale_params = list(self.model.LogitScale.parameters())
        for p in logit_scale_params:
            p.requires_grad = False
        if self.config.learnable_temperature and self.config.train_stage in {3, 4}:
            for p in logit_scale_params:
                p.requires_grad = True
            param_groups += [{
                'params': logit_scale_params,
                'lr': self.config.temperature_lr,
                'name': 'LogitScale',
            }]

        self.optimizer = BertAdam(
            param_groups, # 要调节的参数组
            warmup=self.config.warmup_proportion,  # warmup比例
            schedule='warmup_cosine',  # stage4 也改回和 stage3 一样的 cosine 调度
            b1=0.9, b2=self.config.b2, e=1e-8,  # Adam超参数
            t_total=len(self.train_dataloader) * self.config.epochs,  # 总训练步数
            # weight_decay=0.01, #self.config.weight_decay,  # 权重衰减
            # max_grad_norm=1.0  # 梯度裁剪阈值
        )

        # ------------------------
        #   打印可训练参数
        # ------------------------
        logging.info("🔥 可训练参数列表:")
        total_params = 0
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                logging.info(f" - {name} : {param.numel()} 个参数")
                total_params += param.numel()
        logging.info(f"🔥 可训练参数总数: {total_params:,}")

        return

    # 加载学习率调度器
    def load_scheduler(self):
        """
        配置学习率调度策略：线性预热 + 余弦退火
        作用：训练初期线性增加学习率（预热），然后余弦下降
        好处：避免初期训练不稳定，后期精细调整
        """
        if self.config.epochs <= 2:
            logging.info("Epoch 太少，不使用 scheduler，保持固定学习率")
            return None

        # ==================== 1. 计算预热轮数 ====================
        # 预热次数 = 总epoch的10%，但至少预热1次，占用2个epoch
        warmup_epochs = max(int(self.config.epochs * 0.1), 1)

        # ==================== 2. 创建线性预热调度器 ====================
        # 作用：训练初期，学习率从初始lr的1%线性增加到100%
        # 原理：lr = start_lr × (start_factor + (end_factor - start_factor) × epoch/warmup_epochs)
        # 示例：初始lr=0.001 → 第0轮: 0.00001 → 第warmup轮: 0.001
        warmup_scheduler = LinearLR(
            self.optimizer,  # 要调节的优化器
            start_factor=0.01,  # 起始倍率：初始lr的1%
            end_factor=1.0,  # 结束倍率：初始lr的100%
            total_iters=warmup_epochs  # 预热持续轮数
        )

        # ==================== 3. 创建余弦退火调度器 ====================
        # 作用：预热结束后，学习率按余弦函数下降
        # 原理：lr = η_min + 0.5 × (初始lr - η_min) × (1 + cos(π × epoch/T_max))
        # 特点：平滑下降，适合模型后期精细调整
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,  # 要调节的优化器
            T_max=self.config.epochs - warmup_epochs - 1,  # 余弦周期长度（总epoch - 预热epoch）
            eta_min=1e-8  # 最小学习率
        )

        # ==================== 4. 组合调度器 ====================
        # SequentialLR：按顺序执行多个调度器
        # 工作流程：前warmup_epochs轮用LinearLR，之后用CosineAnnealingLR
        scheduler = SequentialLR(
            self.optimizer,  # 要调节的优化器
            schedulers=[warmup_scheduler, cosine_scheduler],  # 调度器列表
            milestones=[warmup_epochs]  # 切换点：在第warmup_epochs轮后切换
        )

        # 打印调度器信息
        logging.info(f"✅ 加载调度器: 线性预热{warmup_epochs}次 + 余弦退火{self.config.epochs - warmup_epochs-1}次")
        if self.config.train_stage == 1:
            logging.info(f"   label_mlp_lr: {self.config.label_mlp_lr * 0.01:.2e} → {self.config.label_mlp_lr:.2e} → {1e-8}")
        elif self.config.train_stage == 2:
            logging.info(f"   clip_lr: {self.config.clip_lr * 0.01:.2e} → {self.config.clip_lr:.2e} → {1e-8}")
            logging.info(f"   adapter_lr: {self.config.adapter_lr * 0.01:.2e} → {self.config.adapter_lr:.2e} → {1e-8}")
        logging.info(f"   调度策略: [1-{warmup_epochs+1}]轮: 线性增长 → [{warmup_epochs+1}-{self.config.epochs}]轮: 余弦下降")

        return scheduler

    # 计算总损失【不需要提前创建损失对象，运行速度并不会提升】
    def compute_loss(self, output_dict,labels):
        """
        计算总损失
        """
        loss_dict = {}

        # 总损失
        [w_supcon,w_infonce,w_quant] = self.config.loss_weights
        use_learnable_temperature = self.config.learnable_temperature and self.config.train_stage in {3, 4}
        if use_learnable_temperature:
            logit_scale = self.model.LogitScale()
            temperature = 1.0 / logit_scale
            loss_dict["temperature"] = temperature
            loss_dict["logit_scale"] = logit_scale
        else:
            temperature = self.config.temperature
            if self.config.temperature_end is not None and self.config.train_stage in {3, 4}:
                if self.config.temperature <= 0 or self.config.temperature_end <= 0:
                    raise ValueError("temperature and temperature_end must be positive")
                if self.config.temperature_schedule not in ["linear", "cosine"]:
                    raise ValueError("temperature_schedule must be 'linear' or 'cosine'")

                progress = min(max(float(self.temperature_progress), 0.0), 1.0)
                if self.config.temperature_schedule == "cosine":
                    progress = 0.5 * (1.0 - math.cos(math.pi * progress))
                temperature = self.config.temperature + (self.config.temperature_end - self.config.temperature) * progress
                loss_dict["temperature"] = torch.tensor(temperature, device=self.device)
        mode = self.config.quant_mode
        supcon_similarity_type = self.config.supcon_similarity_type
        if self.config.train_stage == 1:
            images = output_dict["image_class"]
            texts = output_dict["text_class"]
            w_text = self.config.w_text
            # 临时恢复旧逻辑：adapter 输出直接按 0/1 语义向量回归。
            loss_img = ((images - labels.float()) ** 2).mean()
            loss_txt = ((texts - labels.float()) ** 2).mean()
            loss = loss_img + w_text * loss_txt
            loss_dict["image_mse_loss"] = loss_img
            loss_dict["text_mse_loss"] = loss_txt

        elif self.config.train_stage == 2:
            images = output_dict["image_class"]
            texts = output_dict["text_class"]
            w_text = self.config.w_text
            # 临时恢复旧逻辑：adapter 输出直接按 0/1 语义向量回归。
            loss_img = ((images - labels.float()) ** 2).mean()
            loss_txt = ((texts - labels.float()) ** 2).mean()
            loss = loss_img + w_text * loss_txt
            loss_dict["image_mse_loss"] = loss_img
            loss_dict["text_mse_loss"] = loss_txt
            # # 约束
            # for d in self.config.hash_dim_list:
            #     images = output_dict["image_hash"][d]
            #     texts = output_dict["text_hash"][d]
            #     features = torch.cat([images, texts], dim=0)  # [2N, D]
            #     labels_concat = torch.cat([labels, labels], dim=0)  # [2N, C]
            #     loss_supcon = SupConLoss(temperature=temperature)(features, labels_concat)
            #     loss_infonce = InfoNCELoss(temperature=temperature)(images, texts)
            #     loss_quant = QuantizationLoss(mode=mode)(images, ) + QuantizationLoss(mode=mode)(texts, )
            #     loss += w_supcon * loss_supcon + w_infonce * loss_infonce + w_quant * loss_quant


        elif self.config.train_stage == 3:
            loss = 0
            for d in self.config.hash_dim_list:
                # 直接原始标签压缩
                labels_hash = output_dict["label_hash"][d]

                # loss += 5 * PairwiseNLLLoss(similarity_type='relative')(self.lhbuf[d], self.lbuf, labels_hash, labels)

                # loss_supcon = SupConLoss(temperature=temperature,similarity_type=supcon_similarity_type,)(labels_hash, labels)
                # loss_supcon = PairwiseCosineMarginLoss()(labels_hash, labels)
                loss_supcon = HardPositiveSupConLoss(temperature=temperature)(labels_hash, labels)
                loss_infonce = InfoNCELoss(temperature=temperature)(labels_hash, labels_hash)
                loss_quant = QuantizationLoss(mode=mode)(labels_hash)
                loss += w_supcon * loss_supcon + w_infonce * loss_infonce + w_quant * loss_quant
                # if d == self.config.collab_dim:
                #     loss += 5*(w_supcon*loss_supcon + w_infonce*loss_infonce + w_quant*loss_quant)
                # else:
                #     loss += w_supcon * loss_supcon + w_infonce * loss_infonce + w_quant * loss_quant

            # # 协同损失：所有比特向128对齐
            # if self.config.collab_dim is not None:
            #     target_dim = self.config.collab_dim  # 128
            #     dims = self.config.hash_dim_list
            #     for d in dims:
            #         if d != target_dim:  # 128不需要对自己对齐
            #             # 获取当前维度向128对齐的权重
            #             loss += 0.05 * EuclideanLoss()(output_dict["label_collab"][d],output_dict["label_collab"][target_dim].detach())




        elif self.config.train_stage == 4:
            loss = 0
            for d in self.config.hash_dim_list:
                images = output_dict["image_hash"][d]
                texts = output_dict["text_hash"][d]

                # # 模态间
                # loss += 5*PairwiseNLLLoss(similarity_type='relative')(self.ihbuf[d], self.lbuf, texts, labels)
                # loss += 5*PairwiseNLLLoss(similarity_type='relative')(self.thbuf[d], self.lbuf, images, labels)
                # # 模态内
                # loss += 0.005*PairwiseNLLLoss(similarity_type='relative')(self.ihbuf[d], self.lbuf, images, labels)
                # loss += 0.005*PairwiseNLLLoss(similarity_type='relative')(self.thbuf[d], self.lbuf, texts, labels)

                features = torch.cat([images, texts], dim=0)  # [2N, D]
                labels_concat = torch.cat([labels, labels], dim=0)  # [2N, C]
                # loss_supcon = SupConLoss(temperature=temperature,similarity_type=supcon_similarity_type,)(features, labels_concat)
                # loss_supcon = PairwiseCosineMarginLoss()(features, labels_concat)
                loss_supcon = HardPositiveSupConLoss(temperature=temperature)(features, labels_concat)
                loss_infonce = InfoNCELoss(temperature=temperature)(images, texts)
                loss_quant = QuantizationLoss(mode=mode)(images) + QuantizationLoss(mode=mode)(texts)
                # bincode = torch.sign(images + texts)
                # loss_quant = QuantizationLoss(mode=mode)(images,bincode) + QuantizationLoss(mode=mode)(texts,bincode)
                loss += w_supcon * loss_supcon + w_infonce * loss_infonce + w_quant * loss_quant


                # if d == self.config.collab_dim:
                #     loss += 5*(w_supcon*loss_supcon + w_infonce*loss_infonce + w_quant*loss_quant)
                # else:
                #     loss += w_supcon*loss_supcon + w_infonce*loss_infonce + w_quant*loss_quant

            # # 协同损失：所有比特向128对齐
            # if self.config.collab_dim is not None:
            #     target_dim = self.config.collab_dim  # 128
            #     dims = self.config.hash_dim_list
            #     for d in dims:
            #         if d != target_dim:  # 128不需要对自己对齐
            #             # 获取当前维度向128对齐的权重
            #             loss += 0.005 * EuclideanLoss()(output_dict["image_collab"][d],output_dict["image_collab"][target_dim].detach())
            #             loss += 0.005 * EuclideanLoss()(output_dict["text_collab"][d],output_dict["text_collab"][target_dim].detach())

        loss_dict["total_loss"] = loss

        return loss_dict

    def _predict_class(self, logits):
        # MSE 旧逻辑下，分类输出按 0/1 语义向量解释。
        threshold = 0.5
        return (logits > threshold).float()

    def _get_fractional_validation_schedule(self, num_batches, validate_freq, epoch):
        """Return batch checkpoints for validate_freq values smaller than one epoch."""
        if validate_freq >= 1:
            return {}

        schedule = {}
        fraction = validate_freq
        eps = 1e-9
        while fraction < 1.0 + eps:
            progress = min(fraction, 1.0)
            batch_idx = min(num_batches, max(1, math.ceil(num_batches * progress)))
            schedule.setdefault(batch_idx, epoch - 1 + progress)
            fraction += validate_freq

        schedule[num_batches] = float(epoch)

        return schedule

    def _tensorboard_step(self):
        return int(round(float(self.epoch) * 1000))

    # 训练一个epoch
    def train_one_epoch(self,epoch, validation_schedule=None):
        # 训练模式
        self.model.train()
        if self.config.train_stage == 4 and self.config.adapter_lr == 0:
            # Adapter 不训练时固定 dropout/BN 行为；adapter_lr>0 时保持 train 模式。
            self.model.MultiLabelClassifier.eval()
        validation_schedule = validation_schedule or {}
        self.epoch_temperature_trace = []
        # 初始化损失
        epoch_loss = {}
        # 初始化准确率
        bit_correct_img = 0
        bit_correct_txt = 0
        bit_total = 0
        sample_correct_img = 0
        sample_correct_txt = 0
        sample_total = 0
        # 遍历训练集
        for step, (idxs, images, texts, labels) in enumerate(tqdm(self.train_dataloader, desc=f"Epoch {epoch}", leave=True)):
            # 数据转移到GPU
            images = images.to(self.device)
            texts = texts.to(self.device)
            labels = labels.to(self.device)
            if (self.config.temperature_end is not None
                    and not self.config.learnable_temperature
                    and self.config.train_stage in {3, 4}):
                total_steps = self.config.epochs * len(self.train_dataloader)
                global_step = (epoch - 1) * len(self.train_dataloader) + step
                self.temperature_progress = global_step / max(total_steps - 1, 1)
            # 前向传播
            output_dict = self.model(images, texts, labels)
            # # 计算 accuracy
            with torch.no_grad():
                img_pred = self._predict_class(output_dict["image_class"])
                txt_pred = self._predict_class(output_dict["text_class"])
                # ===== bit accuracy =====
                bit_correct_img += (img_pred == labels).sum().item()
                bit_correct_txt += (txt_pred == labels).sum().item()
                bit_total += labels.numel()
                # ===== sample accuracy =====
                sample_correct_img += (img_pred == labels).all(dim=1).sum().item()
                sample_correct_txt += (txt_pred == labels).all(dim=1).sum().item()
                sample_total += labels.size(0)
            # # 更新缓冲区
            # if self.config.train_stage == 3:
            #     for d in self.config.hash_dim_list:
            #         self.lhbuf[d][idxs] = output_dict["label_hash"][d].detach()
            # if self.config.train_stage == 4:
            #     for d in self.config.hash_dim_list:
            #         self.ihbuf[d][idxs] = output_dict["image_hash"][d].detach()
            #         self.thbuf[d][idxs] = output_dict["text_hash"][d].detach()
            if step == len(self.train_dataloader) - 1:
                output_dict_print = output_dict
                output_dict_print["label"] = labels
            # 计算损失
            loss_dict = self.compute_loss(output_dict, labels)
            # 反向传播
            self.optimizer.zero_grad()  # 清空梯度
            loss_dict["total_loss"].backward()  # 计算梯度
            self.optimizer.step()  # 更新参数
            # 累积 epoch loss（detach，避免显存泄漏）【把 Tensor 从计算图中“摘”下来，只保留数值，不再参与反向传播。】
            if self.config.learnable_temperature and self.config.train_stage in {3, 4}:
                with torch.no_grad():
                    max_logit_scale = math.log(1.0 / 0.7)
                    self.model.LogitScale.logit_scale.clamp_(max=max_logit_scale)
                # 记录该 batch 更新后的实际 tp，用来观察可学习温度的变化轨迹。
                tp_before_step = loss_dict["temperature"].detach().item()
                tp_after_step = 1.0 / self.model.LogitScale().detach().item()
                self.epoch_temperature_trace.append(tp_after_step)

            for k, v in loss_dict.items():

                if k not in epoch_loss:
                    epoch_loss[k] = 0

                epoch_loss[k] += v.detach().item()

            batch_idx = step + 1
            if batch_idx in validation_schedule:
                self.epoch = validation_schedule[batch_idx]
                logging.info(
                    f"--- In-epoch validation at epoch {self.epoch:.4g} "
                    f"({batch_idx}/{len(self.train_dataloader)} batches) ---"
                )
                self.validate()
                self.model.train()
                if self.config.train_stage == 4 and self.config.adapter_lr == 0:
                    self.model.MultiLabelClassifier.eval()
                self.epoch = epoch

        # 打印数据流
        dim = self.config.hash_dim_list[0]
        logging.info(f"output_dict['image_class'][0]: {output_dict_print['image_class'][0]}")
        logging.info(f"output_dict['text_class'][0]: {output_dict_print['text_class'][0]}")
        logging.info(f"output_dict['label'][0]: {output_dict_print['label'][0]}")
        logging.info(f"output_dict['image_hash'][{dim}][0]: {output_dict_print['image_hash'][dim][0]}")
        logging.info(f"output_dict['text_hash'][{dim}][0]: {output_dict_print['text_hash'][dim][0]}")
        logging.info(f"output_dict['label_hash'][{dim}][0]: {output_dict_print['label_hash'][dim][0]}")

        # # 计算准确率
        bit_acc_img = bit_correct_img / bit_total
        bit_acc_txt = bit_correct_txt / bit_total
        bit_acc_avg = (bit_acc_img + bit_acc_txt) / 2
        sample_acc_img = sample_correct_img / sample_total
        sample_acc_txt = sample_correct_txt / sample_total
        sample_acc_avg = (sample_acc_img + sample_acc_txt) / 2
        logging.info(
            f"Epoch {epoch} ==train== "
            f"bit_total: {bit_total:.4f}, "
            f"bit_correct_img: {bit_correct_img:.4f}, "
            f"bit_correct_txt: {bit_correct_txt:.4f}, "
            f"sample_total: {sample_total:.4f}, "
            f"sample_correct_img: {sample_correct_img:.4f}, "
            f"sample_correct_txt: {sample_correct_txt:.4f}, "
        )
        logging.info(
            f"Epoch {epoch} ==train== "
            f"bit_acc_img: {bit_acc_img:.4f}, "
            f"bit_acc_txt: {bit_acc_txt:.4f}, "
            f"bit_acc_avg: {bit_acc_avg:.4f}, "
            f"sample_acc_img: {sample_acc_img:.4f}, "
            f"sample_acc_txt: {sample_acc_txt:.4f} "
            f"sample_acc_avg: {sample_acc_avg:.4f}"
        )

        # 求 epoch 平均损失
        num_batches = len(self.train_dataloader)
        avg_loss = {k: v / num_batches for k, v in epoch_loss.items()}
        # 记录损失（epoch 级）
        self.train_epoch_list.append(epoch)
        self.train_loss_list.append(avg_loss)
        logging.info(f"Epoch {epoch} train average loss: {avg_loss['total_loss']:.4f}")
        if self.config.learnable_temperature and self.config.train_stage in {3, 4} and self.epoch_temperature_trace:
            tp_values = self.epoch_temperature_trace
            logging.info(
                f"[tp_trace] epoch={epoch} "
                f"start={tp_values[0]:.6f} "
                f"end={tp_values[-1]:.6f} "
                f"min={min(tp_values):.6f} "
                f"max={max(tp_values):.6f} "
                f"mean={sum(tp_values) / len(tp_values):.6f}"
            )
            tp_values_text = ", ".join(f"{v:.6f}" for v in tp_values)
            logging.info(f"[tp_trace_batches] epoch={epoch} values=[{tp_values_text}]")

        # 梯度监控
        self.log_grad_norms()

        if self.writer is not None:
            # TensorBoard记录损失（epoch 级）
            for k, v in avg_loss.items():
                self.writer.add_scalar(f"Loss/{k}", v, self._tensorboard_step())
            # tensorboard记录模型权重和梯度
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.writer.add_histogram(f"Weights/{name}", param, self._tensorboard_step())
                if param.grad is not None:
                    self.writer.add_histogram(f"Grads/{name}", param.grad, self._tensorboard_step())

        if not self.config.save_just_best:
            path = os.path.join(self.checkpoint_dir, f"stage{self.config.train_stage}_model_epoch_{self.epoch}.pth")
            self.save_model(path)
            logging.info(f"💾 Model saved to {path}")

        return

    # 训练
    def train(self):
        epochs = self.config.epochs
        validate_freq = self.config.validate_freq
        self.load_model()

        def get_path(stage):
            if stage in self.config.pretrained_model_paths:
                return self.config.pretrained_model_paths[stage]
            return self.config.stage_model_paths[stage]

        # ======== Stage 1: 多标签分类 ========
        if self.config.train_stage == 1:
            logging.info("Stage 1: 多标签分类-适配器训练")
            if self.config.load_pretrained_model:
                path = get_path(3)
                self.load_trained_model(path,"LabelProjector")
        # ========= Stage 2: 多标签分类整体微调 =========
        elif self.config.train_stage == 2:
            logging.info("Stage 2: 多标签分类-整体训练")
            # 加载 Stage 1 训练好的模型
            if self.config.load_pretrained_model:
                path = get_path(1)
                self.load_trained_model(path)
        # ========= Stage 3: 标签映射 =========
        elif self.config.train_stage == 3:
            logging.info("Stage 3: 标签映射")
            # 加载 Stage 2 训练好的模型
            if self.config.load_pretrained_model:
                path = get_path(2)
                self.load_trained_model(path, "MultiLabelClassifier")
                # ===== 添加这行：冻结分类器的 BatchNorm 行为 =====
                self.model.MultiLabelClassifier.eval()
            # # 随机初始化标签缓冲区
            # self.lbuf = self.train_dataloader.dataset.getAllLabel().float().to(self.device, non_blocking=True)
            # self.lhbuf = {
            #     d: torch.randn(self.config.train_num, d).to(self.device, non_blocking=True)
            #     for d in self.config.hash_dim_list
            # }
        elif self.config.train_stage == 4:
            logging.info("Stage 4: 图文哈希空间校准")
            if self.config.load_pretrained_model:
                # 正式第 4 阶段沿用阶段 2 的分类器，并从阶段 3 的标签投影器继续校准。
                path2 = get_path(2)
                self.load_trained_model(path2, "MultiLabelClassifier")
                path3 = get_path(3)
                self.load_trained_model(path3, "LabelProjector")
                if self.config.learnable_temperature:
                    self.load_trained_model(path3, "LogitScale")
            # # 随机初始化图像哈希码缓冲区，形状[训练样本数, 位数]
            # self.ihbuf = {
            #     d: torch.randn(self.config.train_num, d).to(self.device, non_blocking=True)
            #     for d in self.config.hash_dim_list
            # }
            # # 随机初始化文本哈希码缓冲区
            # self.thbuf = {
            #     d: torch.randn(self.config.train_num, d).to(self.device, non_blocking=True)
            #     for d in self.config.hash_dim_list
            # }
            # # 随机初始化标签缓冲区
            # self.lbuf = self.train_dataloader.dataset.getAllLabel().float().to(self.device, non_blocking=True)


        # 打印每个模块的参数初始情况
        logging.info("打印每个模块的部分参数初始情况")
        logging.info(f"[clip] {next(self.model.MultiLabelClassifier.clip.parameters()).flatten()[:3]}")
        logging.info(f"[adapter] {next(self.model.MultiLabelClassifier.image_adapter.parameters()).flatten()[:3]}")
        logging.info(f"[projector] {next(self.model.LabelProjector.parameters()).flatten()[:3]}")
        logging.info(f"[logit_scale] {self.model.LogitScale.logit_scale.detach().item():.6f}")
        # LogitScale 内部存的是 log(1 / tp)，这里额外打印实际进入 loss 的 tp，避免误读。
        logit_scale_value = self.model.LogitScale().detach().item()
        logging.info(
            f"[temperature] config={self.config.temperature:.6f}, "
            f"learnable={self.config.learnable_temperature}, "
            f"effective={1.0 / logit_scale_value:.6f}, "
            f"logit_scale_exp={logit_scale_value:.6f}"
        )

        # 构造 optimizer
        self.load_optimizer()
        if (self.config.temperature_end is not None
                and not self.config.learnable_temperature
                and self.config.train_stage in {3, 4}):
            logging.info(
                f"temperature schedule: {self.config.temperature} -> "
                f"{self.config.temperature_end} ({self.config.temperature_schedule})"
            )

        # 初始模型
        if self.config.save_model:
            path = self.config.stage_model_paths[self.config.train_stage]
            self.save_model(path)

        if self.config.initial_validate:
            self.epoch = 0.0
            logging.info("--- Initial validation at epoch 0.0 before training ---")
            self.validate()
            self.model.train()
            if self.config.train_stage == 4 and self.config.adapter_lr == 0:
                self.model.MultiLabelClassifier.eval()

        # 循环训练所有epoch
        for epoch in range(1, epochs + 1):
            logging.info(f"===========Stage {self.config.train_stage} - Training epoch: {epoch}/{epochs}=============")
            self.epoch = epoch  # 记录当前epoch
            # 记录学习率变化
            lr_record = {
                "clip": self.clip_lr_list,
                "adapter": self.adapter_lr_list,
                "LabelProjector": self.LabelProjector_lr_list,
                "LogitScale": self.LogitScale_lr_list,
            }
            # ===== 添加：记录当前epoch开始时的学习率 =====
            if hasattr(self.optimizer, 'get_lr'):
                current_lrs = self.optimizer.get_lr()
                logging.info(f"📈 Epoch {epoch} 开始时的学习率【按batch更新】:")
                for i, (group, lr) in enumerate(zip(self.optimizer.param_groups, current_lrs)):
                    name = group.get("name", f"group_{i}")
                    logging.info(f"   - {name}: {lr:.8f}")
                    # 记录到对应list
                    if name in lr_record:
                        lr_record[name].append(lr)

            # 训练一个epoch
            if validate_freq <= 0:
                raise ValueError("validate_freq must be positive")

            validation_schedule = self._get_fractional_validation_schedule(
                len(self.train_dataloader),
                validate_freq,
                epoch,
            )

            self.train_one_epoch(epoch, validation_schedule=validation_schedule)
            # 验证条件：第一个 epoch、最后一个 epoch、或者按频率验证
            if validate_freq >= 1 and (epoch == 1 or epoch == epochs or epoch % validate_freq == 0):
                self.epoch = epoch
                self.validate()
        logging.info("Finished training!!!")


    # 验证集损失
    def compute_val_loss(self):
        # 评估模式
        self.model.eval()
        epoch = self.epoch
        # 初始化损失
        epoch_loss = {}
        # 禁用梯度计算，进一步节省内存
        with torch.no_grad():
            # 遍历数据集
            for idxs, images, texts, labels in tqdm(self.query_dataloader, desc=f"Compute_Valid_Loss", position=0, leave=True):
                # 数据转移到GPU
                images = images.to(self.device)
                texts = texts.to(self.device)
                labels = labels.to(self.device)
                # 前向传播
                output_dict = self.model(images, texts,labels)
                # 计算损失
                loss_dict = self.compute_loss(output_dict, labels)
                for k, v in loss_dict.items():
                    if k not in epoch_loss:
                        epoch_loss[k] = 0
                    epoch_loss[k] += v.detach().item()

        # 求 epoch 平均损失
        num_batches = len(self.query_dataloader)
        avg_loss = {k: v / num_batches for k, v in epoch_loss.items()}
        # 记录损失（epoch 级）
        self.valid_loss_list.append(avg_loss)
        logging.info(f"Epoch {epoch} valid_avg_loss: {avg_loss['total_loss']:.4f}")
        # TensorBoard记录损失（epoch 级）
        if self.writer is not None:
            for k, v in avg_loss.items():
                self.writer.add_scalar(f"Valid_Loss/{k}", v, self._tensorboard_step())

        return

    # 监控模型输出性能
    def monitor_model(self):
        """
        监控模型输出性能
        """
        # 评估模式
        self.model.eval()
        with torch.no_grad():
            epoch = self.epoch
            # 选择几个图文,监测模型在不同阶段如何处理
            # select = [0,1,2]
            select = [0,]
            # 组成一个小批量
            idxs_list,images_list, texts_list, labels_list = zip(*[self.monitor_dataloader.dataset[idx] for idx in select])
            idxs, images, texts, labels = list(idxs_list), torch.stack(images_list), torch.stack(texts_list), torch.stack(labels_list)
            # 数据转移到GPU
            images = images.to(self.device)
            texts = texts.to(self.device)
            # 前向传播
            output_dict = self.model(images, texts)
            # 标签压缩
            # 移回CPU用于传递给tensorboard
            image_class = output_dict["image_class"].detach().cpu()
            text_class = output_dict["text_class"].detach().cpu()
            image_hash = output_dict["image_hash"][16].detach().cpu()
            text_hash = output_dict["text_hash"][16].detach().cpu()
            labels = labels.detach().cpu()
            # tensorboard检测图文输出效果
        for i, idx in enumerate(idxs):
            # 图片【global_step=0，原始的图文只需要记录一次即可】
            self.writer.add_images(f"sample_images_{i}", self.monitor_dataloader.dataset.getImage(idx)[1].unsqueeze(0),global_step=0)
            # 文本
            self.writer.add_text(f"sample_text_{i}", self.monitor_dataloader.dataset.getText(idx)[1], global_step=0)
            # 标签
            self.writer.add_text(f"sample_label_{i}", f'[{", ".join(f"{x}" for x in labels[i].tolist())}]', global_step=0)
            # 图片实值特征
            self.writer.add_text(f"sample_image_{i}_class",
                                 f'[{", ".join(f"{x:.3f}" for x in image_class[i].tolist())}]',global_step=epoch)
            # 文本实值特征
            self.writer.add_text(f"sample_text_{i}_class",
                                 f'[{", ".join(f"{x:.3f}" for x in text_class[i].tolist())}]', global_step=epoch)
            # 图片标签哈希码
            self.writer.add_text(f"sample_image_{i}_class_bincode",
                                 f'[{", ".join(f"{x}" for x in self._predict_class(image_class[i]).int().tolist())}]',global_step=epoch)
            # 文本标签哈希码
            self.writer.add_text(f"sample_text_{i}_class_bincode",
                                 f'[{", ".join(f"{x}" for x in self._predict_class(text_class[i]).int().tolist())}]',global_step=epoch)
            # 图片实值特征
            self.writer.add_text(f"sample_image_{i}_stage3_hash",
                                 f'[{", ".join(f"{x:.3f}" for x in image_hash[i].tolist())}]',global_step=epoch)
            # 文本实值特征
            self.writer.add_text(f"sample_text_{i}_stage3_hash",
                                 f'[{", ".join(f"{x:.3f}" for x in text_hash[i].tolist())}]', global_step=epoch)
            # 图片二值哈希码
            self.writer.add_text(f"sample_image_{i}_stage3_bincode",
                                 f'[{", ".join(f"{x}" for x in self.model.to_binary(image_hash[i]).tolist())}]',global_step=epoch)
            # 文本二值哈希码
            self.writer.add_text(f"sample_text_{i}_stage3_bincode",
                                 f'[{", ".join(f"{x}" for x in self.model.to_binary(text_hash).tolist())}]', global_step=epoch)
            # tensorboard记录模型输出的实值特征直方图
            # TensorBoard 的直方图会把你传入的 tensor 切分成若干个 bin（默认 30 个 bin），然后统计每个 bin 里的元素个数。
            # 它不会直接画你每个元素的“点”，而是显示每个 bin 的 频率分布。【有点类似于概率密度分布】
            self.writer.add_histogram(f"Hash/images_{i}", image_hash[i], epoch)
            self.writer.add_histogram(f"Hash/texts_{i}", text_hash[i], epoch)
        # 3D展示, 实用性不高【projector选项卡查看】
        resize = torchvision.transforms.Resize((224, 224))
        self.writer.add_embedding(mat=image_hash,
                                  metadata=[f"img{i}" for i in range(len(image_hash))],
                                  label_img=torch.stack(
                                      [resize(self.monitor_dataloader.dataset.getImage(idx)[1]) for idx in idxs]),
                                  global_step=epoch, tag="ImageHash")
        self.writer.add_embedding(mat=text_hash,
                                  metadata=[f"txt{i}" for i in range(len(text_hash))],
                                  global_step=epoch, tag="TextHash")

    # 监控模型对于自定义图文对的输出性能
    def monitor_custom_pair(self):
        """
        监控自定义图文对（人工 anchor / probe）

        用途：
        - 不属于训练数据分布
        - 用于观察模型在训练过程中
          对“固定语义”的跨模态对齐情况
        - 典型示例：("./cat.jpg", "cat")

        监控内容：
        - 图像 / 文本原始输入
        - 连续哈希表示（sign 前）
        - 二值哈希码（sign 后）
        - 可选：分布直方图
        """
        self.model.eval()
        epoch = self.epoch

        with torch.no_grad():
            # ===== 1. 读取自定义图文 =====
            img_path = "./cake.jpg"
            text_str = "food"
            img, raw_img, _ = self.monitor_dataloader.dataset.getMyImage(img_path)
            txt, raw_txt = self.monitor_dataloader.dataset.getMyText(text_str)
            # 增加 batch 维度
            img = img.unsqueeze(0).to(self.device)
            txt = txt.unsqueeze(0).to(self.device)
            # ===== 2. 前向传播 =====
            output_dict = self.model(img, txt)
            img_h = output_dict["image_hash"][16].detach().cpu()
            txt_h = output_dict["text_hash"][16].detach().cpu()
            img_b = self.model.to_binary(img_h)
            txt_b = self.model.to_binary(txt_h)

        # ===== 3. TensorBoard 记录 =====
        # 原始输入（只记录一次即可）
        self.writer.add_images("custom/image",raw_img.unsqueeze(0),global_step=0)
        self.writer.add_text("custom_text",raw_txt,global_step=0)
        # 连续哈希（随 epoch 变化）
        self.writer.add_text("custom_image_hash",", ".join(f"{x:.3f}" for x in img_h[0][:16]),global_step=epoch)
        self.writer.add_text("custom_text_hash",", ".join(f"{x:.3f}" for x in txt_h[0][:16]),global_step=epoch)
        # 二值哈希码
        self.writer.add_text("custom_image_bincode",", ".join(map(str, img_b[0].tolist())),global_step=epoch)
        self.writer.add_text("custom_text_bincode",", ".join(map(str, txt_b[0].tolist())),global_step=epoch)
        # 分布直方图
        self.writer.add_histogram("custom/image_hash_hist",img_h,global_step=epoch)
        self.writer.add_histogram("custom/text_hash_hist",txt_h,global_step=epoch)

    def validate(self):
        logging.info("===Valid===")
        self.model.eval()
        # 验证集损失【可选】
        if self.config.need_valid_loss:
            self.compute_val_loss()

        if self.config.train_stage == 1 or self.config.train_stage == 2:

            # 验证集精度
            bit_correct_img = 0
            bit_correct_txt = 0
            bit_total = 0
            sample_correct_img = 0
            sample_correct_txt = 0
            sample_total = 0
            # 遍历训练集
            for idxs, images, texts, labels in tqdm(self.query_dataloader, desc=f" ==valid== ", position=0,leave=True):
                # 数据转移到GPU
                images = images.to(self.device)
                texts = texts.to(self.device)
                labels = labels.to(self.device)
                # 前向传播
                output_dict = self.model(images,texts)
                # 计算 accuracy
                with torch.no_grad():
                    img_pred = self._predict_class(output_dict["image_class"])
                    txt_pred = self._predict_class(output_dict["text_class"])
                    # ===== bit accuracy =====
                    bit_correct_img += (img_pred == labels).sum().item()
                    bit_correct_txt += (txt_pred == labels).sum().item()
                    bit_total += labels.numel()
                    # ===== sample accuracy =====
                    sample_correct_img += (img_pred == labels).all(dim=1).sum().item()
                    sample_correct_txt += (txt_pred == labels).all(dim=1).sum().item()
                    sample_total += labels.size(0)
            bit_acc_img = bit_correct_img / bit_total
            bit_acc_txt = bit_correct_txt / bit_total
            sample_acc_img = sample_correct_img / sample_total
            sample_acc_txt = sample_correct_txt / sample_total
            sample_acc_avg = (sample_acc_img + sample_acc_txt) / 2
            logging.info(
                f" ==valid== " 
                f"bit_total: {bit_total:.4f}, "
                f"bit_correct_img: {bit_correct_img:.4f}, "
                f"bit_correct_txt: {bit_correct_txt:.4f}, "
                f"sample_total: {sample_total:.4f}, "
                f"sample_correct_img: {sample_correct_img:.4f}, "
                f"sample_correct_txt: {sample_correct_txt:.4f}, "
            )
            logging.info(
                f" ==valid== "
                f"bit_acc_img: {bit_acc_img:.4f}, "
                f"bit_acc_txt: {bit_acc_txt:.4f}, "
                f"sample_acc_img: {sample_acc_img:.4f}, "
                f"sample_acc_txt: {sample_acc_txt:.4f}, "
                f"sample_acc_avg: {sample_acc_avg:.4f} "
            )

            # 记录指标随着 epoch 的变化
            self.valid_epoch_list.append(self.epoch)
            self.sample_acc_img_list.append(sample_acc_img)
            self.sample_acc_txt_list.append(sample_acc_txt)

            # 独立更新最佳指标
            if sample_acc_img > self.best_sample_acc_img:
                self.best_sample_acc_img = sample_acc_img
            if sample_acc_txt > self.best_sample_acc_txt:
                self.best_sample_acc_txt = sample_acc_txt
            # 检查是否是平均最佳模型
            if sample_acc_avg > self.best_sample_acc_avg:
                self.best_acc_epoch = self.epoch
                self.best_sample_acc_avg = sample_acc_avg
                logging.info(f" 🎉当前最佳模型-epoch {self.best_acc_epoch}! average_acc: {self.best_sample_acc_avg:.6f}")
                path = self.config.stage_model_paths[self.config.train_stage]
                self.save_model(path)
                logging.info(f"💾 Model {path} Updated")
            else:
                logging.info(f" 最佳模型-epoch {self.best_acc_epoch}! average_acc: {self.best_sample_acc_avg:.6f}")

            if self.writer is not None:

                # mAP 记录到tensorboard
                self.writer.add_scalar("Valid_acc/img", sample_acc_img, self._tensorboard_step())
                self.writer.add_scalar("Valid_acc/txt", sample_acc_txt, self._tensorboard_step())
                self.writer.add_scalar("Valid_acc/avg", sample_acc_avg, self._tensorboard_step())
                # 监控模型输出性能
                self.monitor_model()
                self.monitor_custom_pair()
        elif self.config.train_stage == 3 or self.config.train_stage == 4:
            if self.config.train_stage == 3:
                mAP_mode = getattr(self.config, "mAP_mode", "label")
                if mAP_mode not in ["label", "real", "both"]:
                    raise ValueError(f"Unknown mAP_mode: {mAP_mode}")

                old_config_mode = getattr(self.config, "mAP_mode", "label")
                old_model_mode = getattr(self.model.config, "mAP_mode", old_config_mode)
                results = None

                try:
                    if mAP_mode in ["label", "both"]:
                        self.config.mAP_mode = "label"
                        self.model.config.mAP_mode = "label"
                        logging.info(f"=== Stage {self.config.train_stage} label_mAP ===")

                        with torch.no_grad():
                            label_results = evaluate_map(
                                self.model,
                                self.query_dataloader,
                                self.retrieval_dataloader,
                                self.device,
                                d_type=self.config.valid_d_type,
                            )

                        label_overall_avg_map = 0
                        for dim, res in label_results.items():
                            map_i2t = res["map_i2t"]
                            map_t2i = res["map_t2i"]
                            avg_map = (map_i2t + map_t2i) / 2

                            self.label_map_i2t_list[dim].append(map_i2t)
                            self.label_map_t2i_list[dim].append(map_t2i)
                            logging.info(f"[label_mAP] {dim} bit Image-to-Text mAP: {map_i2t}")
                            logging.info(f"[label_mAP] {dim} bit Text-to-Image mAP: {map_t2i}")
                            logging.info(f"[label_mAP] {dim} bit average mAP: {avg_map}")
                            label_overall_avg_map += avg_map

                            if avg_map > self.best_label_avg_map[dim]:
                                self.best_label_epoch[dim] = self.epoch
                                self.best_label_avg_map[dim] = avg_map
                                logging.info(f" 🎉 当前{dim}bit最佳label_mAP epoch {self.epoch}! average_label_mAP: {avg_map:.6f}")
                            else:
                                logging.info(f" {dim}bit最佳label_mAP epoch {self.best_label_epoch[dim]}! average_label_mAP: {self.best_label_avg_map[dim]:.6f}")

                            if self.writer is not None:
                                self.writer.add_scalar(f"{dim}_label_mAP/Image-to-Text", map_i2t, self._tensorboard_step())
                                self.writer.add_scalar(f"{dim}_label_mAP/Text-to-Image", map_t2i, self._tensorboard_step())
                                self.writer.add_scalar(f"{dim}_label_mAP/avg_map", avg_map, self._tensorboard_step())

                        label_overall_avg_map = label_overall_avg_map / len(self.config.hash_dim_list)
                        if label_overall_avg_map > self.best_label_overall_avg_map:
                            self.best_label_overall_avg_map = label_overall_avg_map
                            self.best_label_overall_epoch = self.epoch
                            logging.info("=== Label Overall ===")
                            logging.info(f" label_overall_avg_mAP: {label_overall_avg_map:.6f}")
                            logging.info(f" 🎉 当前总体最佳label_mAP epoch {self.epoch}! label_overall_avg_mAP: {self.best_label_overall_avg_map:.6f}")
                            if mAP_mode == "label":
                                path = self.config.stage_model_paths[self.config.train_stage]
                                self.save_model(path)
                                logging.info(f"💾 Model {path} Updated")
                        else:
                            logging.info(f"总体最佳label_mAP epoch {self.best_label_overall_epoch}! label_overall_avg_mAP: {self.best_label_overall_avg_map:.6f}")

                    if mAP_mode in ["real", "both"]:
                        self.config.mAP_mode = "real"
                        self.model.config.mAP_mode = "real"
                        logging.info(f"=== Stage {self.config.train_stage} real mAP ===")

                        with torch.no_grad():
                            results = evaluate_map(
                                self.model,
                                self.query_dataloader,
                                self.retrieval_dataloader,
                                self.device,
                                d_type=self.config.valid_d_type,
                            )
                finally:
                    self.config.mAP_mode = old_config_mode
                    self.model.config.mAP_mode = old_model_mode
            else:
                # 评估模型二进制哈希码的mAP
                with torch.no_grad():
                    results = evaluate_map(self.model, self.query_dataloader, self.retrieval_dataloader, self.device, d_type=self.config.valid_d_type,)
            # 记录指标随着 epoch 的变化
            self.valid_epoch_list.append(self.epoch)
            if results is not None:
                overall_avg_map = 0
                for dim, res in results.items():
                    map_i2t = res["map_i2t"]
                    map_t2i = res["map_t2i"]
                    avg_map = (map_i2t + map_t2i) / 2

                    self.map_i2t_list[dim].append(map_i2t)
                    self.map_t2i_list[dim].append(map_t2i)
                    logging.info(f"{dim} bit Image-to-Text mAP: {map_i2t}")
                    logging.info(f"{dim} bit Text-to-Image mAP: {map_t2i}")
                    logging.info(f"{dim} bit average mAP: {avg_map}")

                    # 独立更新最佳指标
                    if map_i2t > self.best_map_i2t[dim]:
                        self.best_map_i2t_epoch[dim] = self.epoch
                        self.best_map_i2t[dim] = map_i2t
                    if map_t2i > self.best_map_t2i[dim]:
                        self.best_map_t2i_epoch[dim] = self.epoch
                        self.best_map_t2i[dim] = map_t2i
                    # 检查是否是平均最佳模型
                    avg_map = (map_i2t + map_t2i) / 2
                    overall_avg_map += avg_map
                    if avg_map > self.best_avg_map[dim] + 0.0:  # 有提升
                        self.best_epoch[dim] = self.epoch
                        self.best_avg_map[dim] = avg_map
                        logging.info(f" 🎉当前{dim}bit最佳模型-epoch {self.epoch}! average_mAP: {self.best_avg_map[dim]:.6f}")

                    else:
                        logging.info(f" {dim}bit最佳模型-epoch {self.best_epoch[dim]}! average_mAP: {self.best_avg_map[dim]:.6f}")

                    if self.writer is not None:
                        # mAP 记录到tensorboard
                        self.writer.add_scalar(f"{dim}_mAP/Image-to-Text", map_i2t, self._tensorboard_step())
                        self.writer.add_scalar(f"{dim}_mAP/Text-to-Image", map_t2i, self._tensorboard_step())
                        self.writer.add_scalar(f"{dim}_mAP/avg_map", avg_map, self._tensorboard_step())
                overall_avg_map = overall_avg_map / len(self.config.hash_dim_list)
                if overall_avg_map > self.best_overall_avg_map:
                    self.best_overall_avg_map = overall_avg_map
                    self.best_overall_epoch = self.epoch
                    logging.info("=== Overall ===")
                    logging.info(f" overall_avg_mAP: {overall_avg_map:.6f}")
                    logging.info(f" 🎉当前总体最佳模型-epoch {self.epoch}! overall_avg_mAP: {self.best_overall_avg_map:.6f}")
                    path = self.config.stage_model_paths[self.config.train_stage]
                    self.save_model(path)
                else:
                    logging.info(f"总体最佳模型-epoch {self.best_overall_epoch}! overall_avg_mAP: {self.best_overall_avg_map:.6f}")
        # 监控模型输出性能
        # self.monitor_model()
        # self.monitor_custom_pair()

    # 保存模型
    def save_model(self, path):
        if not self.config.save_model:
            return
        # 状态字典
        state = {
            "meta":{
                "config": self.config,
            },
            "model": self.model,  # 整个模型
        }
        torch.save(state, path)

    # 加载训练好的模型
    def load_trained_model(self, ckpt_path, module=None):
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        if module is not None:
            setattr(self.model, module, getattr(checkpoint["model"], module))
        else:
            self.model = checkpoint["model"]
        self.model.config = self.config
        self.model.to(self.device)
        logging.info(f"📂 load_trained_model from {ckpt_path}")


    # 测试
    def test(self, ckpt_path):
        logging.info("===== Test =====")
        # 1. 加载模型
        self.load_model()
        def get_path(stage):
            if stage in self.config.pretrained_model_paths:
                return self.config.pretrained_model_paths[stage]
            return self.config.stage_model_paths[stage]
        path4 = ckpt_path if ckpt_path else get_path(4)
        self.load_trained_model(path4)
        self.model.eval()
        # 先计算一次 mAP，供日志和 app 模型 meta 使用
        results = evaluate_map(
            self.model,
            self.query_dataloader,
            self.retrieval_dataloader,
            self.device,
            d_type=self.config.valid_d_type,
        )
        map_i2t = None
        map_t2i = None
        for dim, res in results.items():
            map_i2t = res["map_i2t"]
            map_t2i = res["map_t2i"]
            avg_map = (map_i2t + map_t2i) / 2
            logging.info(f"{dim} bit Image-to-Text mAP: {map_i2t}")
            logging.info(f"{dim} bit Text-to-Image mAP: {map_t2i}")
            logging.info(f"{dim} bit average mAP: {avg_map}")
        # ================ 保存离线评估数据 ==================
        meta = save_eval_data(
            self.query_dataloader,
            self.retrieval_dataloader,
            self.model,
            self.device,
            binary=self.config.save_bincode,
            filepath=self.config.eval_filepath,
            compat_filepath=self.config.eval_compat_filepath,
        )
        logging.info(f"离线评估数据已保存")
        logging.info("===meta===")
        for k, v in meta.items():
            logging.info(f"{k}: {v}")
        # ================ 保存app模型 ==================
        state = {
            "meta": {
                "mapi2t": map_i2t,
                "mapt2i": map_t2i,
            },
            "model": self.model,  # 整个模型
        }
        app_model_path = os.path.join("app", self.config.app_model_path)
        os.makedirs(os.path.dirname(app_model_path), exist_ok=True)
        torch.save(state, app_model_path)
        logging.info(f"💾 app_model saved to {self.config.app_model_path}")

    # 保存训练详细信息到excel中
    def save_train_excel(self):
        """
        将训练 / 验证过程中的指标保存为 Excel
        设计原则：
        1. epoch 是唯一时间轴
        2. train / valid 各自只在“真实存在”的 epoch 填值
        3. 不存在的值统一用 NaN（方便画图）
        """

        save_path = f"{self.config.result_dir}/stage{self.config.train_stage}_train.xlsx"

        # =========================
        # 1. 用 dict 暂存每个 epoch 的数据
        #    key   : epoch
        #    value : 各类指标
        # =========================
        records = {}

        def init_epoch(epoch):
            """如果 epoch 不存在，初始化一行（先全是 NaN）"""
            if epoch not in records:
                records[epoch] = {
                    "epoch": epoch,
                    # lr
                    "clip_lr": np.nan,
                    "adapter_lr": np.nan,
                    # metrics
                    "sample_acc_img": np.nan,
                    "sample_acc_txt": np.nan,
                    "sample_acc_avg": np.nan,
                }
                # 多bit mAP
                for d in self.config.hash_dim_list:
                    records[epoch][f"mAP_i2t_{d}"] = np.nan
                    records[epoch][f"mAP_t2i_{d}"] = np.nan
                    records[epoch][f"mAP_avg_{d}"] = np.nan
                    records[epoch][f"label_mAP_i2t_{d}"] = np.nan
                    records[epoch][f"label_mAP_t2i_{d}"] = np.nan
                    records[epoch][f"label_mAP_avg_{d}"] = np.nan
                loss_keys = self.train_loss_list[0].keys() if self.train_loss_list else []
                for k in loss_keys:
                    records[epoch][f"train_{k}"] = np.nan
                    records[epoch][f"valid_{k}"] = np.nan

        # =========================
        # 2. 填充 train 指标
        # =========================
        from itertools import zip_longest
        # zip() 会取 最短长度。改用 zip_longest自动补 NaN
        for epoch, loss_dict, clip_lr, adapter_lr, LabelProjector_lr, LogitScale_lr in zip_longest(
                self.train_epoch_list,
                self.train_loss_list,
                self.clip_lr_list,
                self.adapter_lr_list,
                self.LabelProjector_lr_list,
                self.LogitScale_lr_list,
                fillvalue=np.nan
        ):
            init_epoch(epoch)
            for k, v in loss_dict.items():
                records[epoch][f"train_{k}"] = v
            records[epoch]["clip_lr"] = clip_lr
            records[epoch]["adapter_lr"] = adapter_lr
            records[epoch]["LabelProjector_lr"] = LabelProjector_lr
            if self.config.learnable_temperature or self.LogitScale_lr_list:
                records[epoch]["LogitScale_lr"] = LogitScale_lr

        # =========================
        # 3. 填充 valid / mAP 指标
        #    （支持 epoch=0）
        # =========================
        for i, (epoch, vloss_dict, sample_acc_img, sample_acc_txt) in enumerate(zip_longest(
                self.valid_epoch_list,
                self.valid_loss_list,
                self.sample_acc_img_list,
                self.sample_acc_txt_list,
                fillvalue=np.nan
        )):
            init_epoch(epoch)
            if self.config.need_valid_loss:
                for k, v in vloss_dict.items():
                    records[epoch][f"valid_{k}"] = v

            for d in self.config.hash_dim_list:

                if i < len(self.map_i2t_list[d]):
                    map_i2t = self.map_i2t_list[d][i]
                    map_t2i = self.map_t2i_list[d][i]

                    records[epoch][f"mAP_i2t_{d}"] = map_i2t
                    records[epoch][f"mAP_t2i_{d}"] = map_t2i
                    records[epoch][f"mAP_avg_{d}"] = (map_i2t + map_t2i) / 2

                if i < len(self.label_map_i2t_list[d]):
                    label_map_i2t = self.label_map_i2t_list[d][i]
                    label_map_t2i = self.label_map_t2i_list[d][i]

                    records[epoch][f"label_mAP_i2t_{d}"] = label_map_i2t
                    records[epoch][f"label_mAP_t2i_{d}"] = label_map_t2i
                    records[epoch][f"label_mAP_avg_{d}"] = (label_map_i2t + label_map_t2i) / 2

            records[epoch]["sample_acc_img"] = sample_acc_img
            records[epoch]["sample_acc_txt"] = sample_acc_txt
            records[epoch]["sample_acc_avg"] = (sample_acc_img + sample_acc_txt) / 2

        # =========================
        # 4. 转成 DataFrame 并排序
        # =========================
        df_metrics = (
            pd.DataFrame(list(records.values()))
            .sort_values("epoch")
            .reset_index(drop=True)
        )

        # =========================
        # 5. Summary（全局信息）
        # =========================
        summary_dict = {}

        # 基本信息
        summary_dict["final_epoch"] = self.epoch
        summary_dict["training_time"] = str(datetime.datetime.now() - self.start_datetime)

        summary_dict[f"final_acc_img"] = self.sample_acc_img_list[-1] if self.sample_acc_img_list else None
        summary_dict[f"final_acc_txt"] = self.sample_acc_txt_list[-1] if self.sample_acc_txt_list else None

        summary_dict[f"best_acc_epoch"] = self.best_acc_epoch
        summary_dict[f"best_sample_acc_avg"] = self.best_sample_acc_avg

        summary_dict[f"best_sample_acc_img"] = self.best_sample_acc_img
        summary_dict[f"best_sample_acc_txt"] = self.best_sample_acc_txt
        # 各bit指标
        for dim in self.config.hash_dim_list:
            final_i2t = self.map_i2t_list[dim][-1] if self.map_i2t_list[dim] else None
            final_t2i = self.map_t2i_list[dim][-1] if self.map_t2i_list[dim] else None

            summary_dict[f"final_map_i2t_{dim}"] = final_i2t
            summary_dict[f"final_map_t2i_{dim}"] = final_t2i

            summary_dict[f"best_epoch_{dim}"] = self.best_epoch[dim]
            summary_dict[f"best_avg_map_{dim}"] = self.best_avg_map[dim]

            summary_dict[f"best_map_i2t_epoch_{dim}"] = self.best_map_i2t_epoch[dim]
            summary_dict[f"best_map_i2t_{dim}"] = self.best_map_i2t[dim]

            summary_dict[f"best_map_t2i_epoch_{dim}"] = self.best_map_t2i_epoch[dim]
            summary_dict[f"best_map_t2i_{dim}"] = self.best_map_t2i[dim]

            final_label_i2t = self.label_map_i2t_list[dim][-1] if self.label_map_i2t_list[dim] else None
            final_label_t2i = self.label_map_t2i_list[dim][-1] if self.label_map_t2i_list[dim] else None
            summary_dict[f"final_label_mAP_i2t_{dim}"] = final_label_i2t
            summary_dict[f"final_label_mAP_t2i_{dim}"] = final_label_t2i
            summary_dict[f"best_label_mAP_epoch_{dim}"] = self.best_label_epoch[dim] if self.label_map_i2t_list[dim] else None
            summary_dict[f"best_label_mAP_avg_{dim}"] = self.best_label_avg_map[dim] if self.label_map_i2t_list[dim] else None

        has_label_mAP = any(self.label_map_i2t_list[d] for d in self.config.hash_dim_list)
        summary_dict["best_label_mAP_overall_epoch"] = self.best_label_overall_epoch if has_label_mAP else None
        summary_dict["best_label_mAP_overall_avg"] = self.best_label_overall_avg_map if has_label_mAP else None


        # 转 DataFrame
        df_summary = pd.DataFrame(
            summary_dict.items(),
            columns=["key", "value"]
        )

        # =========================
        # 6. Config（配置信息）
        # =========================
        config_dict = vars(self.config)
        df_config = pd.DataFrame({
            "key": list(config_dict.keys()),
            "value": list(config_dict.values())
        })

        # =========================
        # 7. 写入 Excel（3个 Sheet）
        # =========================
        with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
            df_metrics.to_excel(writer, sheet_name="metrics_by_epoch", index=False)
            df_summary.to_excel(writer, sheet_name="summary", index=False)
            df_config.to_excel(writer, sheet_name="config", index=False)

        logging.info(f"📊 训练过程已保存到 Excel: {save_path}")

    # 整个训练验证阶段的收尾
    def finalize(self):
        """
        训练结束收尾函数：
        1. 记录训练耗时
        2. 保存训练指标到 Excel
        3. 关闭 TensorBoard writer
        4. 输出日志分隔线
        """
        logging.info(f"开始时间: {self.start_datetime.strftime('%Y-%m-%d_%H:%M:%S')}")
        end_datetime = datetime.datetime.now()
        logging.info(f"训练结束时间: {end_datetime.strftime('%Y-%m-%d_%H:%M:%S')}")
        logging.info(f"训练总耗时: {end_datetime - self.start_datetime}")
        if self.config.train_stage == 1 or self.config.train_stage == 2:
            logging.info(f"最佳 acc_img: {self.best_sample_acc_img}")
            logging.info(f"最佳 acc_txt: {self.best_sample_acc_txt}")
            logging.info(f"最佳epoch: {self.best_acc_epoch}, 最佳平均acc: {self.best_sample_acc_avg}")

        elif self.config.train_stage == 3 or self.config.train_stage == 4:
            mAP_mode = getattr(self.config, "mAP_mode", "real")
            is_label_projector_stage = self.config.train_stage == 3
            if is_label_projector_stage and mAP_mode in ["label", "both"]:
                logging.info(f"最佳label_mAP epoch: {self.best_label_epoch}, 最佳label平均mAP: {self.best_label_avg_map}")
                logging.info(f"最佳label总体epoch: {self.best_label_overall_epoch}, 最佳label总体平均mAP: {self.best_label_overall_avg_map}")
            if not is_label_projector_stage or mAP_mode in ["real", "both"]:
                logging.info(f"最佳Image-to-Text epoch: {self.best_map_i2t_epoch} mAP: {self.best_map_i2t}")
                logging.info(f"最佳Text-to-Image epoch: {self.best_map_t2i_epoch} mAP: {self.best_map_t2i}")
                logging.info(f"最佳epoch: {self.best_epoch}, 最佳平均mAP: {self.best_avg_map}")
                logging.info(f"最佳总体epoch: {self.best_overall_epoch}, 最佳总体平均mAP: {self.best_overall_avg_map}")

        # 保存训练详情到 Excel
        self.save_train_excel()

        # 关闭 TensorBoard writer
        if self.writer is not None:
            self.writer.close()

        # 日志分隔线
        logging.info("=" * 60 + "\n\n\n")

    # 梯度监控（按具体层）
    def log_grad_norms(self):
        """
        监控关键层的梯度，使用 grad.abs().mean() 作为主要指标。
        目标层：
          - CLIP visual.proj / ln_final（跨模态对齐核心）
          - Adapter 的两个线性层（linear_0, linear_final）
          - LabelProjector 投影层
        """
        targets = {
            # --- CLIP 最后投影层 ---
            "CLIP_visual.proj":  "visual.proj",
            "CLIP_text_projection":  "text_projection",
            "CLIP_ln_final":     "ln_final",
            # --- Adapter 线性层（image）---
            "img_linear_0":      "image_adapter.mlp.mlp.linear_0",
            "img_linear_final":  "image_adapter.mlp.mlp.linear_final",
            # --- Adapter 线性层（text）---
            "txt_linear_0":      "text_adapter.mlp.mlp.linear_0",
            "txt_linear_final":  "text_adapter.mlp.mlp.linear_final",
            # --- LabelProjector ---
            "LabelProjector":    "LabelProjector.mo.layers",
            "LogitScale":        "LogitScale.logit_scale",
        }

        parts = []
        for label, pattern in targets.items():
            g_mean = 0.0
            g_norm2 = 0.0
            count = 0
            for name, param in self.model.named_parameters():
                if pattern in name and param.grad is not None:
                    g = param.grad
                    g_mean += g.abs().sum().item()
                    g_norm2 += g.norm().item() ** 2
                    count += param.numel()
            if count > 0:
                avg_abs = g_mean / count
                total_norm = g_norm2 ** 0.5
                parts.append(f"{label}: avg={avg_abs:.2e}  norm2={total_norm:.4f}")

        if parts:
            logging.info(f"--- 梯度监控 Epoch {self.epoch} ---")
            for p in parts:
                logging.info(f"  {p}")
            logging.info("-" * 40)


if __name__ == '__main__':
    pass
    # pkl_dataset = "./pkl_dataset/flickr25k.pkl"
    # images_dir = "./raw_dataset/mirflickr25k"
    # # 加载数据
    # with open(pkl_dataset, "rb") as f:
    #     data = pickle.load(f)
    # # 划分查询集、检索集、训练集
    # data = split_data(data, seed=0)
    # # 分别创建Dataset
    # query_dataset = CMRDataset(data["query_data"], images_dir=images_dir, is_train=False)
    # retrieval_dataset = CMRDataset(data["retrieval_data"], images_dir=images_dir, is_train=False)
    # train_dataset = CMRDataset(data["train_data"], images_dir=images_dir, is_train=True)
    # # 分别创建Dataloader
    # batch_size = 2
    # query_dataloader = CMRDataLoader(query_dataset,batch_size, is_train=False)
    # retrieval_dataloader = CMRDataLoader(retrieval_dataset,batch_size, is_train=False)
    # train_dataloader = CMRDataLoader(train_dataset,batch_size, is_train=True)
    #
    # # 创建模型
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model = CMRModel(device=device)
    #
    # # 前向传播
    # for i,(idxs,images, texts, labels) in enumerate(train_dataloader):
    #     if i == 0 or i == 1:
    #         print(images.size(), texts.size(), labels.size())
    #         print(idxs[0])
    #         print(images[0])
    #         print(texts[0])
    #
    #         images,texts = model(images.to(device), texts.to(device))
    #
    #         print(idxs[0])
    #         print(images[0])
    #         print(texts[0])
    #     if i == 2:
    #         break
