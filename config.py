from dataclasses import dataclass, field
import os


def normalize_hash_dim(hash_dim):
    """将外部传入的 hash_dim 统一转换成 bit 列表。

    外部只保留 hash_dim 这一个配置入口，但允许两种常用写法：
    - 单 bit：16
    - 多 bit：[16, 32] 或命令行字符串 "16,32"

    当前项目内部仍有不少训练逻辑按 hash_dim_list 遍历 bit。
    因此这里不把内部逻辑全部重写，而是在 Config 初始化时自动派生。
    """

    if isinstance(hash_dim, int):
        hash_dim_list = [hash_dim]
    elif isinstance(hash_dim, str):
        text = hash_dim.strip()
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        hash_dim_list = [item.strip() for item in text.split(",") if item.strip()]
    else:
        hash_dim_list = list(hash_dim)

    if not hash_dim_list:
        raise ValueError("hash_dim must not be empty")

    hash_dim_list = [int(bit) for bit in hash_dim_list]
    if any(bit <= 0 for bit in hash_dim_list):
        raise ValueError(f"hash_dim must be positive, got {hash_dim_list}")

    return hash_dim_list


# 项目配置
@dataclass
class Config:
    """参数配置类"""

    # ============ 数据配置 ============
    dataset: str = "mirflickr25k" # 数据集：mirflickr25k, coco2017, nuswide

    pkl_file: str = field(init=False) # 不直接初始化，后续根据数据集动态生成。
    images_dir: str = field(init=False)
    label_dim: int = field(init=False) # 标签维度：24, 80, 21

    # 数据划分
    query_num: int | None = None # 查询集数量【其余检索集】
    train_num: int | None = None # 训练集数量【检索集的子集】
    retrieval_num: int | None = None # 检索集数量 None表示使用剩余所有数据
    num_workers: int = 10  # 数据加载线程数【稍大,太大不行】

    # ============ 模式 ============【train：训练。test：测试给定检查点模型mAP 并生成训练时的记录信息 和 用于评估的数据字典pkl。eval评估模型各种指标】
    mode: str = "train"  # "train" or "test" or "eval"

    # ============ 训练次数控制 ============
    train_stage: int = 0  # 训练阶段：1, 2, 3, 0；0 表示按 stages 顺序执行
    stages: dict | None = None  # None 时根据数据集生成默认三阶段配置
    epochs: int = 10  # 训练轮次：10, 20, 30, 40, 50, 100
    validate_freq: float = 3  # validate frequency; >=1 means every N epochs, 0<N<1 means fractions such as 0.5 epoch

    # ============ 核心调优参数 ============
    hash_model: str = 'MLP' # 哈希模块：MLP, DCHMT,VotingHash,VotingHashConv
    clip_model_path: str | None = None  # CLIP本地权重路径；None时使用ViT-B/32自动下载/缓存
    hash_dim: int | str | list = 16  # 外部哈希维度入口：可传 16、[16, 32] 或 "16,32"
    hash_dim_list: list | None = None   # 兼容外部实验脚本直接传 hash_dim_list=[16]
    collab_dim: int = None # 协同码维度
    batch_size: int = 64  # 批量大小：16, 32, 64, 128（结合数据集、epoch、显存）【小一点好】

    temperature: float = 0.4  # InfoNCE温度：0.07, 0.7, 1【小了大了反而变差】
    temperature_end: float | None = None  # 阶段内温度终点；None表示固定使用temperature
    temperature_schedule: str = "cosine"  # 阶段内温度变化方式：linear, cosine
    learnable_temperature: bool = False  # 是否按 CLIP 风格学习 logit scale；False 时保持旧代码固定温度行为
    temperature_lr: float = 0  # 可学习温度参数的学习率
    margin: float = 4  # CE margin：0, 1, 10,100, sqrt(2dim)【拉远负样本距离】
    pos_margin: float = 0.1  # HardPositiveSupConLoss 的正样本难例阈值 m
    quant_mode: str = 'l2'  # 量化模式：'l1', 'l2'
    supcon_similarity_type: str = "relative"  # SupCon正样本权重：relative, relative_sum, jaccard, jaccard+1
    loss_weights: list = field(default_factory=lambda: [1,0,0.1])  # 损失权重[w_supcon,w_infonce,w_quant]
    w_text: float = 1 # 文本权重
    dropout: float = 0.  # Dropout：0.1, 0.2, 0.3, 0.4, 0.5【小一点好】

    clip_lr: float = 1e-6  # 学习率：1e-5, 3e-5, 5e-5, 1e-4【小】
    adapter_lr: float = 1e-6  # 学习率：1e-4, 3e-4, 5e-4, 1e-3【中】
    LabelProjector_lr: float = 1e-4  # 学习率：1e-4, 3e-4, 5e-4, 1e-3【中】
    warmup_proportion: float = 0.02  # 预热比例：0.1, 0.2, 0.3, 0.4, 0.5【小】
    weight_decay: float = 1e-2  # 权重衰减： 1e-2, 1e-3, 1e-4【小】
    b2: float = 0.999  # AdamW的beta2
    # use_scheduler: bool = True  # 是否使用学习率调度器【epochs大的时候再开比较好】

    # ============ 训练监控配置 ============
    mAP_mode: str = "real"  # mAP评估模式：label=标签码本，real=真实图文检索，both=3阶段同时验证两者
    valid_d_type: str = "hamming"  # 验证时的距离类型【hamming, cosine, euclidean,rel】
    initial_validate: bool = False  # 是否在训练前记录 epoch 0 的初始验证结果
    need_tensorboard: bool = False  # 是否需要tensorboard
    need_valid_loss: bool = True  # 是否需要记录验证损失【分析过拟合】
    save_model: bool = True  # 是否保存模型
    save_just_best: bool = True  # 是否只保存最佳模型

    # ============ 文件配置 ============
    # 训练
    result_dir: str | None = None  # 结果保存路径
    log_dir: str = field(init=False)  # 日志保存路径
    tensorboard_dir: str = field(init=False)  # tensorboard保存路径
    checkpoint_dir: str = field(init=False) # 检查点保存路径
    stage_model_paths: dict | None = None # 每个阶段的模型路径
    load_pretrained_model: bool = False # 是否加载前面阶段预训练的模型
    pretrained_model_paths: dict = field(default_factory=dict) # 预训练模型路径


    # 测试
    test_model: str | None = None # 测试模型路径
    eval_filepath: str = field(init=False) # 离线评估数据保存路径【用于评估】
    eval_compat_filepath: str = field(init=False) # 旧版 eval.pkl 兼容路径
    save_bincode: bool = True # 是否保存为二值哈希码pkl
    # 评估
    eval_xlsx_path: str = field(init=False) # 离线评估结果保存路径

    # ============评估配置 ===========
    # None 表示计算 ALL
    map_klist: int | list | None = field(default_factory=lambda: [1,5,10,20,30,40,50,100,None]) # mAP@topklist
    precision_klist: int | list | None = field(default_factory=lambda: [1,5,10,20,30,40,50,100,None]) # P@topklist
    recall_klist: int | list | None = field(default_factory=lambda: [1,5,10,20,30,40,50,100,None]) # R@topklist
    # None 表示默认取 0.1, 0.2, ..., 1.0 共 10 个 recall 采样点
    pr_rlist: list | None = None # PR曲线rlist # PR 曲线的 recall 采样点
    d_type: str = "hamming" # 评估时的距离类型 【hamming, cosine, euclidean,rel】

    # ============ 随机种子 ============
    seed: int = 0


    # ============ app【相对于app目录下】 ===============
    # app_model_path: str = f"./app/app_model/best_model.pth"  # app模型路径【将不错的模型复制到app_model下充当app模型】
    app_model_path:str = field(init=False)    # app模型路径【将不错的模型复制到app_model下充当app模型】
    db_dir: str = "./database" # 数据库目录
    db_file: str = field(init=False) # 数据库文件
    metadata_file: str = field(init=False) # 数据库元数据文件
    db_type: str = "hash" # 数据库类型【real, hash】


    @classmethod
    def from_cli(cls, args):
        """
        类方法 = “在还没创建对象之前，决定怎么创建对象”
            从命令行参数（argparse.Namespace）构造 Config 对象
            - 命令行参数只覆盖用户显式指定的配置
            - 未在命令行中出现的参数，继续使用 Config 中的默认值
            Args:
                args: argparse.Namespace 对象
                      例如：Namespace(dataset='coco2017', epochs=20, hash_dim=None, ...)
            Returns:
                Config: 根据命令行参数覆盖后的配置实例
            """
        # 将非None的命令行参数转为字典
        kwargs = {
            k: v for k, v in vars(args).items() if v is not None
        }
        if "hash_dim" in kwargs:
            kwargs["hash_dim"] = normalize_hash_dim(kwargs["hash_dim"])
        # 使用字典创建 Config 实例
        return cls(**kwargs)


    # dataclass 自动 __init__ 之后自动调用 __post_init__()
    def __post_init__(self):
        self._setup_hash_dim()
        self._setup_dataset()
        self._setup_stages()
        self._setup_paths()
        # self.setup_seed()

    def _setup_hash_dim(self):
        if self.hash_dim_list is None:
            self.hash_dim_list = normalize_hash_dim(self.hash_dim)
        else:
            self.hash_dim_list = normalize_hash_dim(self.hash_dim_list)
        # hash_dim 保留为主 bit，供 App、单 bit 文件名和旧逻辑使用；
        # 完整 bit 列表放在内部字段 hash_dim_list 中供训练循环使用。
        self.hash_dim = self.hash_dim_list[0]

    def _hash_dim_tag(self):
        if len(self.hash_dim_list) == 1:
            return str(self.hash_dim_list[0])
        return "-".join(str(bit) for bit in self.hash_dim_list)

    # 数据集调整
    def _setup_dataset(self):
        if self.dataset in ["mirflickr25k"]:
            self.pkl_file = "pkl_dataset/mirflickr25k.pkl"
            self.images_dir = "/hy-tmp/mirflickr25k"
            self.label_dim = 24
            self.query_num = self.query_num or 5000
            self.train_num = self.train_num or 10000
            self.retrieval_num = None
        elif self.dataset in ["nuswide", "nuswideR20k"]:
            self.pkl_file = "pkl_dataset/nuswide.pkl"
            self.images_dir = "/hy-tmp/nuswide"
            self.label_dim = 21
            self.query_num = self.query_num or 5000
            self.train_num = self.train_num or 10000
            # R20k 表示仅限制检索集大小，数据源仍复用原始 nuswide
            self.retrieval_num = 20000 if self.dataset == "nuswideR20k" else None
        elif self.dataset in ["coco2017", "coco2017R20k"]:
            self.pkl_file = "pkl_dataset/coco2017.pkl"
            self.images_dir = "/hy-tmp/coco2017"
            self.label_dim = 80
            self.query_num = self.query_num or 5000
            self.train_num = self.train_num or 10000
            # R20k 表示仅限制检索集大小，数据源仍复用原始 coco2017
            self.retrieval_num = 20000 if self.dataset == "coco2017R20k" else None
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

    def _setup_stages(self):
        """外部没有提供 stages 时，根据数据集生成默认三阶段配置。"""
        if self.stages is not None:
            return

        # COCO 使用较大的 Stage 3 projector 学习率，其余数据集默认使用 1e-4。
        stage3_projector_lr = {
            "coco2017": 1e-1,
            "coco2017R20k": 1e-1,
        }.get(self.dataset, 1e-4)

        self.stages = {
            1: dict(
                enable=1,
                load_pretrained_model=False,
                epochs=5,
                validate_freq=1,
                clip_lr=1e-5,
                LabelProjector_lr=0,
                adapter_lr=1e-3,
                batch_size=64,
                warmup_proportion=0.02,
                b2=0.99,
            ),
            2: dict(
                enable=1,
                load_pretrained_model=True,
                epochs=5,
                validate_freq=1,
                clip_lr=0,
                adapter_lr=0,
                LabelProjector_lr=1e-2,
                mAP_mode="both",
                batch_size=64,
                warmup_proportion=0.02,
                b2=0.99,
                temperature=0.4,
            ),
            3: dict(
                enable=1,
                load_pretrained_model=True,
                epochs=5,
                validate_freq=1,
                clip_lr=0,
                adapter_lr=0,
                LabelProjector_lr=stage3_projector_lr,
                mAP_mode="real",
                batch_size=64,
                warmup_proportion=0.02,
                b2=0.99,
                initial_validate=True,
                temperature=0.4,
            ),
        }

    # 根据数据集和哈希比特数 动态生成路径
    def _setup_paths(self):
        # 命令行未明确指定，则自动生成
        if self.result_dir is None:
            self.result_dir = f"results/temp/{self.hash_model}-{self.dataset}-{self._hash_dim_tag()}bit_seed{self.seed}"
        # 训练
        self.log_dir = f"{self.result_dir}/train_test.log"
        self.tensorboard_dir = f"{self.result_dir}/stage{self.train_stage}_tensorboard"
        self.checkpoint_dir = f"{self.result_dir}/checkpoints"
        if self.stage_model_paths is None:
            self.stage_model_paths = {
                1: f"{self.result_dir}/classifier_best_model.pth",
                2: f"{self.result_dir}/projector_best_model.pth",
                3: f"{self.result_dir}/entity_best_model.pth",
            }
        # 预训练模型路径
        if self.pretrained_model_paths is None:
            self.pretrained_model_paths = self.stage_model_paths

        # 测试
        # 命令行未传入 or 传入是None时 自动生成
        if self.test_model is None:
            self.test_model = self.stage_model_paths[3]
        self.eval_filepath = f"{self.result_dir}/eval_{self.hash_dim}bit.pkl"
        self.eval_compat_filepath = f"{self.result_dir}/eval.pkl"
        # 评估
        self.eval_xlsx_path = f"{self.result_dir}/eval_{self.hash_dim}bit.xlsx"
        # app
        self.app_model_path = os.path.join("app_model", f"{self.hash_model}_{self.dataset}_{self.hash_dim}bit_{self.db_type}_model.pth")
        self.db_file = os.path.join(self.db_dir, f"{self.hash_model}_{self.dataset}_{self.hash_dim}bit_{self.db_type}_db.pkl")
        self.metadata_file = os.path.join(self.db_dir, f"{self.hash_model}_{self.dataset}_{self.hash_dim}bit__{self.db_type}_meta.json")

    # 【全局固定，但是当需要局部分阶段复杂分析时不再被固定，随机应该在每个trainer里固定】
    # def setup_seed(self):
    #     """设置所有随机种子"""
    #     import random
    #     import numpy as np
    #     import torch
    #
    #     random.seed(self.seed)
    #     np.random.seed(self.seed)
    #     torch.manual_seed(self.seed)
    #     torch.cuda.manual_seed(self.seed)
    #     torch.cuda.manual_seed_all(self.seed)  # 多GPU时使用
    #
    #     # 确保CuDNN的确定性（可能会牺牲一些性能）
    #     torch.backends.cudnn.deterministic = True
    #     torch.backends.cudnn.benchmark = False
    #
    #     print(f"✅ 随机种子已设置为: {self.seed}")


