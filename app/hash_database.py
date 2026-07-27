# app/hash_database.py
import os                    # 操作系统接口模块，用于文件路径操作
import pickle               # Python对象序列化模块，用于保存和加载二进制数据
import torch                # PyTorch深度学习框架
import numpy as np          # 数值计算库，用于处理数组和矩阵运算
from tqdm import tqdm       # 进度条显示库，用于显示处理进度
import json                 # JSON数据处理模块，用于保存元数据
from PIL import Image       # Python图像处理库
import base64               # Base64编码模块，用于将二进制数据转为文本
from io import BytesIO      # 内存字节流处理模块
import datetime             # 日期时间模块，用于记录时间戳
from torchvision import transforms               # PyTorch图像变换模块
# 导入项目中的模块
import sys                  # 系统相关功能模块

# 固定路径基准，保证既能在项目根目录运行，也能 cd app 后运行。
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from load_data_to_clip import CMRDataset, CMRDataLoader, split_data  # 从项目导入数据加载相关类
from model import CMRModel  # 从项目导入跨模态检索模型类
from config import Config   # 从项目导入配置类


# 哈希数据库管理类：负责生成、保存、加载和搜索图像-文本的哈希码数据库

def resolve_app_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(APP_DIR, path)


def resolve_project_path(path):
    if os.path.isabs(path):
        return path
    return os.path.join(PROJECT_ROOT, path)


class HashDatabase:
    """哈希数据库生成和管理类"""

    # 类的初始化方法：创建HashDatabase对象时的构造函数
    def __init__(self, config=None):
        """
        初始化哈希数据库

        参数:
            config: 配置对象，包含数据集、哈希维度等设置。如果为None则使用默认配置
            device: 计算设备（CPU或GPU）。默认自动选择（优先GPU）
        """
        self.mapt2i = None
        self.mapi2t = None
        if config is None:                     # 如果没有传入配置对象
            self.config = Config()             # 使用默认配置创建Config对象
        else:                                  # 如果传入了配置对象
            self.config = config               # 使用传入的配置

        # 选择计算设备：如果有GPU用GPU，否则用CPU
        self.device =  torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 初始化模型（此时还未加载权重）
        self.model = None                      # 模型实例，后续会初始化
        self._init_model()                     # 调用内部方法初始化模型结构

        # 数据库存储路径
        self.db_dir = resolve_app_path(self.config.db_dir)             # 数据库文件存储目录
        os.makedirs(self.db_dir, exist_ok=True)  # 创建目录（如果不存在）

        # 数据库文件路径（根据数据集和哈希维度动态生成文件名）
        self.db_file = resolve_app_path(self.config.db_file)
        self.metadata_file = resolve_app_path(self.config.metadata_file)

        # 数据库内容（初始化为空）
        self.image_hash_codes = None           # 图像哈希码，形状为[样本数, 哈希维度]
        self.text_hash_codes = None            # 文本哈希码，形状为[样本数, 哈希维度]
        self.image_paths = None                # 图像文件路径列表，长度等于样本数
        self.texts = None                      # 文本描述列表，长度等于样本数
        self.labels = None                     # 标签矩阵，形状为[样本数, 标签类别数]，多标签用0/1表示
        self.db_type = None                     # 是否为二值哈希码（real表示实数特征，hash表示二值哈希码）
        self.generation_time = None            # 数据库生成时间

    # =========================构建数据库=========================

    # 初始化模型结构（不加载权重）
    def _init_model(self):
        """初始化模型"""
        print(f"初始化模型，设备: {self.device}")
        self.model = CMRModel(config=self.config)  # 创建模型实例
        self.model.eval()                       # 设置为评估模式（不计算梯度，关闭Dropout等训练专用层）

    # 加载训练好的模型权重
    def load_trained_model(self, model_path):
        """
        加载训练好的模型权重

        参数:
            model_path: 模型权重文件路径（model.pth"）
        """
        if not os.path.exists(model_path):      # 检查模型文件是否存在
            raise FileNotFoundError(f"模型文件不存在: {model_path}")  # 不存在则抛出异常

        print(f"加载模型: {model_path}")
        # 加载模型检查点文件
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)  # map_location指定加载到哪个设备
        self.model = checkpoint["model"]
        self.model.to(self.device)
        self.model.config = self.config
        self.model.eval()
        print("模型加载完成")
        self.mapi2t = checkpoint["meta"]["mapi2t"]
        self.mapt2i = checkpoint["meta"]["mapt2i"]


    # 为整个数据集生成哈希码数据库【db.pkl文件】
    def generate_database(self, pkl_file=None, images_dir=None, batch_size=256, db_type="hash"):
        """
        为整个数据集生成哈希码数据库（dataset-level 对齐）

        Returns:
            image_hash_codes: [N, D]
            text_hash_codes:  [N, D]
        """
        # ---------- 路径与配置 ----------
        pkl_file = resolve_project_path(pkl_file or self.config.pkl_file)
        images_dir = resolve_project_path(images_dir or self.config.images_dir)
        self.db_type = db_type

        if not os.path.exists(pkl_file):
            raise FileNotFoundError(f"数据文件不存在: {pkl_file}")

        print(f"数据集文件: {pkl_file}")
        print(f"图像目录: {images_dir}")
        print(f"数据库类型: {db_type}")

        # ---------- 加载数据 ----------
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)

        dataset = CMRDataset(data, images_dir=images_dir, is_train=False)
        dataloader = CMRDataLoader(
            dataset,
            batch_size=batch_size,
            is_train=False,
            num_workers=8
        )

        # ---------- 推理 ----------
        self.model.eval()
        num_samples = len(dataset)

        img_buffer = None
        txt_buffer = None
        label_buffer = None
        image_paths = [None] * num_samples
        texts = [None] * num_samples

        with torch.no_grad():
            for idxs, images, texts_batch, labels in tqdm(dataloader, desc="生成哈希码"):
                idxs = idxs.long()

                images = images.to(self.device)
                texts_batch = texts_batch.to(self.device)

                output_dict = self.model(images, texts_batch)
                img_hash = output_dict['image_hash'][self.config.hash_dim]
                txt_hash = output_dict['text_hash'][self.config.hash_dim]

                # 延迟初始化（以真实输出为准）
                if img_buffer is None:
                    dim = img_hash.size(1)
                    lbl_dim = labels.size(1)

                    img_buffer = torch.empty(num_samples, dim, dtype=img_hash.dtype)
                    txt_buffer = torch.empty(num_samples, dim, dtype=txt_hash.dtype)
                    label_buffer = torch.empty(num_samples, lbl_dim, dtype=labels.dtype)

                # dataset-level 写回
                img_buffer[idxs] = img_hash.cpu()
                txt_buffer[idxs] = txt_hash.cpu()
                label_buffer[idxs] = labels.cpu()

                # 元数据按 index 对齐
                for i in idxs.tolist():
                    image_paths[i] = dataset.getImagePath(i)
                    texts[i] = dataset.getText(i)[1]

        # ---------- numpy 化 ----------
        self.image_hash_codes = img_buffer.numpy()
        self.text_hash_codes = txt_buffer.numpy()
        self.labels = label_buffer.numpy()
        self.image_paths = image_paths
        self.texts = texts

        # ---------- 二值化 ----------
        if db_type == "hash":
            self.image_hash_codes = (self.image_hash_codes > 0).astype(np.int8)
            self.text_hash_codes = (self.text_hash_codes > 0).astype(np.int8)

        print("数据库生成完成!")
        print(f"样本数: {num_samples}")
        print(f"哈希码形状: {self.image_hash_codes.shape}")

        return self.image_hash_codes, self.text_hash_codes

    # 保存数据库到文件
    def save_database(self):
        """保存数据库到文件"""
        print(f"保存数据库到: {self.db_file}")
        self.generation_time = str(datetime.datetime.now())  # 更新生成时间
        # 保存哈希数据和元数据
        db_data = {                                       # 创建数据库数据字典
            'image_hash_codes': self.image_hash_codes,    # 图像哈希码numpy
            'text_hash_codes': self.text_hash_codes,      # 文本哈希码numpy
            'image_paths': self.image_paths,              # 图像路径list
            'texts': self.texts,                          # 文本描述list
            'labels': self.labels,                        # 标签numpy

            'dataset': self.config.dataset,               # 数据集名称
            'num_samples': len(self.image_paths),          # 样本数量
            'hash_dim': self.config.hash_dim,             # 哈希维度
            'db_type': self.db_type,                    # 数据库类型
            'generation_time': self.generation_time,  # 生成时间

            'hamming_mapi2t': self.mapi2t,
            'hamming_mapt2i': self.mapt2i,
        }

        with open(self.db_file, 'wb') as f:               # 以二进制写入模式打开文件
            pickle.dump(db_data, f)                       # 使用pickle保存数据

        # 保存元数据为JSON（便于查看）
        metadata = {                                      # 创建元数据字典
            'dataset': self.config.dataset,               # 数据集名称
            'num_samples': len(self.image_paths),         # 样本数量
            'hash_dim': self.config.hash_dim,             # 哈希维度
            'db_type': self.db_type,                        # 数据库类型
            'image_hash_shape': self.image_hash_codes.shape,  # 图像哈希码形状
            'text_hash_shape': self.text_hash_codes.shape,    # 文本哈希码形状
            'label_shape': self.labels.shape if self.labels is not None else None,  # 标签形状
            'generation_time': str(datetime.datetime.now()),  # 生成时间
            'hamming_mapi2t': self.mapi2t,
            'hamming_mapt2i': self.mapt2i,
        }

        with open(self.metadata_file, 'w', encoding='utf-8') as f:  # 以写入模式打开JSON文件
            json.dump(metadata, f, indent=2, ensure_ascii=False)  # 保存JSON，indent=2美化格式

        print("数据库保存完成")

    # 从文件加载数据库
    def load_database(self, db_file=None):
        """
        从文件加载数据库

        参数:
            db_file: 数据库文件路径，默认使用自动生成的路径

        返回:
            self（当前对象），便于链式调用
        """
        db_file = db_file or self.db_file                 # 优先使用传入的路径，否则用默认路径

        if not os.path.exists(db_file):                   # 检查文件是否存在
            raise FileNotFoundError(f"数据库文件不存在: {db_file}")  # 不存在则抛出异常

        print(f"加载数据库: {db_file}")

        with open(db_file, 'rb') as f:                    # 以二进制读取模式打开文件
            db_data = pickle.load(f)                      # 加载pickle数据

        # 将加载的数据赋值给对象属性
        self.image_hash_codes = db_data['image_hash_codes']  # 图像哈希码
        self.text_hash_codes = db_data['text_hash_codes']    # 文本哈希码
        self.image_paths = db_data['image_paths']          # 图像路径
        self.texts = db_data['texts']                      # 文本描述
        self.labels = db_data['labels']         # 标签（使用get方法，如果没有则返回None）
        self.db_type = db_data['db_type']           # 是否二值化
        self.generation_time = db_data['generation_time']  # 生成时间

        print(f"数据库加载完成")
        print(f"图像数量: {len(self.image_paths)}")
        print(f"哈希码形状: {self.image_hash_codes.shape}")

        return self                                       # 返回self以便链式调用

    # 获取数据库信息
    def get_database_info(self):
        """获取数据库信息"""
        if self.image_hash_codes is None:               # 检查数据库是否已加载
            return {"status": "empty", "message": "数据库未加载"}  # 返回空状态

        info = {                                        # 创建信息字典
            "status": "loaded",                         # 状态：已加载
            "dataset": self.config.dataset,             # 数据集名称
            "hash_dim": self.config.hash_dim,           # 哈希维度
            "num_samples": len(self.image_paths),       # 样本数量
            "db_type": self.db_type,                # 是否二值化
            "image_hash_shape": self.image_hash_codes.shape,  # 图像哈希码形状
            "text_hash_shape": self.text_hash_codes.shape,    # 文本哈希码形状
            "database_file": self.db_file,               # 数据库文件路径
            'generation_time': self.generation_time   # 生成时间
        }

        return info                                    # 返回信息字典

    # =======================CMR检索===========================

    # 从图像文件计算哈希码
    def compute_hash_from_image(self, image):
        """
        计算图像哈希码，支持PIL.Image对象或文件路径

        参数:
            image: PIL.Image对象 或 图像文件路径（str）

        返回:
            哈希码: 一维 numpy 数组
        """
        # 如果传入的是路径，则先打开
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"图像文件不存在: {image}")
            image = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            image = image.convert("RGB")
        else:
            raise TypeError("image必须是PIL.Image对象或文件路径字符串")

        # ---- 图像预处理 ----
        transform = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711)
            ),
        ])
        # 应用变换，添加批次维度[1,3,224,224]，移到设备
        image_tensor = transform(image).unsqueeze(0).to(self.device)  # [1,3,224,224]
        # ---- 模型# 计算哈希码（不计算梯度） ----
        with torch.no_grad():
            image_hash_dict = self.model.encode_image(image_tensor)
        image_hash = image_hash_dict[self.config.hash_dim]
        image_hash_np = image_hash.cpu().numpy().flatten() # 从GPU移到CPU，转为numpy，展平为一维

        if self.db_type == 'hash': # 如果需要二值化
            image_hash_np = (image_hash_np > 0).astype(np.int8)
        return image_hash_np # 返回哈希码

    # 从文本计算哈希码
    def compute_hash_from_text(self, text):
        """
        从文本计算哈希码
        参数:
            text: 文本字符串（如"一只在草地上奔跑的狗"）
        返回:
            文本哈希码（一维numpy数组）
        """
        # 使用CLIP的tokenizer（从项目模块导入）
        from load_data_to_clip import tokenize

        text_tensor = tokenize([text]).to(self.device)   # 分词并转为张量，tokenize自动添加批次维度，移到设备
        # 计算哈希码
        with torch.no_grad():
            text_hash_dict = self.model.encode_text(text_tensor)  # 使用模型编码文本

        text_hash = text_hash_dict[self.config.hash_dim]
        text_hash_np = text_hash.cpu().numpy().flatten()  # 转为numpy一维数组

        if self.db_type == 'hash':                               # 如果需要二值化
            text_hash_np = (text_hash_np > 0).astype(np.int8)

        return text_hash_np

    # 检索
    def search(self, query_hash, topk=5, modality='text'):
        """
        统一的搜索函数

        参数:
            query_hash: 查询哈希码（图像或文本）
            top_k: 返回前K个结果
            modality: 检索模态，'text'或'image'

        返回:
            搜索结果列表
        """

        # 确定目标数据
        if modality == 'text':
            target_hashes = self.text_hash_codes
            target_items = self.texts
        else:  # modality == 'image'
            target_hashes = self.image_hash_codes
            target_items = self.image_paths

        # 计算距离
        query_hash = np.array(query_hash).reshape(1, -1)

        if self.db_type == 'hash': # 汉明距离
            distances = np.sum(query_hash != target_hashes, axis=1)
        else: # 余弦距离
            query_norm = np.linalg.norm(query_hash, axis=1, keepdims=True)
            target_norm = np.linalg.norm(target_hashes, axis=1, keepdims=True)
            query_norm = np.maximum(query_norm, 1e-8)
            target_norm = np.maximum(target_norm, 1e-8)
            cosine_sim = (query_hash / query_norm) @ (target_hashes / target_norm).T
            distances = 1 - cosine_sim.flatten()
            # # 欧氏距离
            # diff = target_hashes - query_hash  # broadcast
            # distances = np.linalg.norm(diff, axis=1)

        # 获取前K个结果
        top_indices = np.argsort(distances)[:topk]

        # 构建结果
        results = []
        for idx in top_indices:
            result = {
                'index': int(idx),
                'distance': float(distances[idx]),
                'item': target_items[idx],
                'labels': self.labels[idx].tolist() if self.labels is not None else []
            }

            # 如果是图像路径，添加缩略图
            if modality == 'image' and os.path.exists(target_items[idx]):
                result['thumbnail'] = self._generate_thumbnail(target_items[idx])

            results.append(result)

        return results

    # 生成缩略图
    def _generate_thumbnail(self, image_path):
        """生成缩略图的私有方法"""
        try:
            img = Image.open(image_path)
            img.thumbnail((256, 256))
            buffered = BytesIO()
            img.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            return f"data:image/jpeg;base64,{img_str}"
        except Exception as e:
            print(f"生成缩略图失败 {image_path}: {e}")
            return None


def create_database(hash_model,dataset,hash_dim,db_type):
    """
    创建哈希数据库
    """
    # 配置
    config = Config(
        hash_model=hash_model,
        dataset=dataset,  # 数据集名称
        hash_dim=hash_dim,  # 哈希维度
        db_type=db_type,
    )

    # 创建数据库对象
    db = HashDatabase(config=config)

    # 加载模型权重
    model_path = resolve_app_path(config.app_model_path)
    db.load_trained_model(model_path)

    # 生成数据库
    pkl_file = resolve_project_path(config.pkl_file)
    images_dir = resolve_project_path(config.images_dir)
    db.generate_database(pkl_file,images_dir,db_type=db_type)
    db.save_database()


# 使用示例
if __name__ == "__main__":
    # 固定生成当前 app 使用的数据库
    create_database("MLP", "mirflickr25k", 16, "hash")
