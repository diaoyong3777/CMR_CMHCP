# 导入PyTorch深度学习框架
import torch
# 从torch.utils.data中导入Dataset和DataLoader类，用于数据加载
from torch.utils.data import Dataset, DataLoader
# 导入random模块，用于生成随机数
import random
import numpy as np

# 导入pickle模块，用于Python对象的序列化和反序列化操作
import pickle
# 导入os模块，提供与操作系统交互的功能，如文件和目录操作
import os
# 导入PIL库中的Image模块，用于图像处理操作
from PIL import Image
# 图像预处理
from torchvision.transforms import Compose, Resize, RandomCrop, CenterCrop, ToTensor, Normalize, InterpolationMode
from typing import Union, List  # 类型注解
from clip.simple_tokenizer import SimpleTokenizer as Tokenizer # 需要用到CLIP的分词器和词汇表，本load文件放到clip目录外
# 创建分词器实例【整个文件就创建这一个】
_tokenizer = Tokenizer()

# CLIP的文本分词函数【文本=>ID序列】【修改truncate=True允许截断】
def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = True):
    # 如果输入是单个字符串，转换为列表
    if isinstance(texts, str):
        texts = [texts]

    # 获取特殊token的ID
    sot_token = _tokenizer.encoder["<|startoftext|>"]  # 文本开始标记
    eot_token = _tokenizer.encoder["<|endoftext|>"]  # 文本结束标记

    # 对每个文本进行分词，并添加特殊标记【文本=>ID序列=>加了开始结束的ID序列】
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]

    result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    # 填充结果张量
    for i, tokens in enumerate(all_tokens):
        # 检查是否超过上下文长度
        if len(tokens) > context_length:
            if truncate:
                # 截断并确保最后一个token是EOT
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                # 不截断则报错
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")

        # 将token序列复制到结果张量中
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result  # 返回分词结果【多个文本 × 77个序列】

# Dataset
class CMRDataset(Dataset):
    def __init__(self, data, images_dir, is_train=True, image_resolution=224, context_length=77):
        self.images_dir = images_dir
        self.is_train = is_train
        self.context_length = context_length
        # 加载数据
        self.images = data["indexs"]
        self.texts = data["captions"]
        self.labels = data["labels"]
        self.to_tensor = ToTensor()
        # 图像预处理
        self.transform = Compose(
            ([Resize(image_resolution, interpolation=InterpolationMode.BICUBIC),
            RandomCrop(image_resolution)]
            if is_train
            else [Resize(image_resolution, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(image_resolution)])
            # ([Resize(image_resolution, interpolation=InterpolationMode.BICUBIC),
            #   RandomCrop(image_resolution)]
            #  if is_train
            #  else [Resize((image_resolution, image_resolution), interpolation=Image.BICUBIC),  # 直接缩到224×224
            # ])
            + [ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
        ])


    def __len__(self):
        return len(self.images)

    def getImagePath(self, idx):
        return os.path.join(self.images_dir, self.images[idx].strip())

    def getTrainImage(self, idx):
        image_path = self.getImagePath(idx)
        image = Image.open(image_path).convert("RGB")
        return self.transform(image)

    # 获取图片和路径
    def getImage(self, idx):
        image_path = self.getImagePath(idx)
        image = Image.open(image_path).convert("RGB")
        raw_image = self.to_tensor(image)
        image = self.transform(image)
        return image,raw_image,image_path
    # 获取文本
    def getText(self, idx):
        text = self.texts[idx]
        # 新版 pkl 的 captions 是二维结构：
        # self.texts[idx] 取出的是当前图片对应的描述列表，如 [caption1, caption2, ...]
        if isinstance(text, np.ndarray):
            text = text.tolist()
        # 多个描述固定取第一条，保持原实验逻辑不变
        if isinstance(text, (list, tuple)):
            text = text[0] if len(text) > 0 else ""
        # 兜底转成字符串，保证 tokenize 输入稳定
        text = str(text)
        raw_text = text
        # tokenize 返回 [1, context_length]，这里只有单条文本，取第 0 条
        text = tokenize(text, context_length=self.context_length)[0]
        return text, raw_text
    # 获取标签
    def getLabel(self, idx):
        label = self.labels[idx]
        # 新版 pkl 的 labels 是二维 np.ndarray: [样本数, 标签维度]
        # self.labels[idx] 取出的是当前样本的一维 multi-hot 标签
        label = torch.as_tensor(label, dtype=torch.float).view(-1)
        return label
    # 一次性获取所有样本的标签
    def getAllLabel(self):
        labels = torch.as_tensor(np.asarray(self.labels), dtype=torch.float)
        return labels
    # 处理给定图文
    def getMyImage(self, image_path):
        image = Image.open(image_path).convert("RGB")
        raw_image = self.to_tensor(image)
        image = self.transform(image)
        return image, raw_image, image_path
    def getMyText(self, text):
        raw_text = text
        text = tokenize(text, context_length=self.context_length)[0]
        return text, raw_text

    # 获取一个样本
    def __getitem__(self, idx):
        image = self.getTrainImage(idx)
        text,raw_text = self.getText(idx)
        label = self.getLabel(idx)
        return  idx,image, text, label

# 随机划分数据集为查询集、训练集和检索集【一部分查询，剩余检索，训练从检索集中取一部分】【5000、10000】
def split_data(data, query_num=5000, train_num=10000, retrieval_num=None, seed=None):
    # 生成随机排列的索引，用于打乱数据集
    rng = np.random.default_rng(seed)
    random_index = rng.permutation(len(data["indexs"]))
    # 划分索引范围
    # 查询集：前query_num个
    query_index = random_index[: query_num]
    # 检索集：从query_num开始到结束（包含训练集）
    if retrieval_num is None:
        retrieval_index = random_index[query_num:]
    else:
        retrieval_index = random_index[query_num: query_num + retrieval_num]
    # 训练集：从query_num开始，取train_num个
    train_index = random_index[query_num: query_num + train_num]
    # print(query_index[0:10])
    # 使用列表推导式提取子集
    data = {
        "query_data": {
            "indexs": [data["indexs"][i] for i in query_index],
            "captions": [data["captions"][i] for i in query_index],
            "labels": [data["labels"][i] for i in query_index]
        },
        "retrieval_data": {
            "indexs": [data["indexs"][i] for i in retrieval_index],
            "captions": [data["captions"][i] for i in retrieval_index],
            "labels": [data["labels"][i] for i in retrieval_index]
        },
        "train_data": {
            "indexs": [data["indexs"][i] for i in train_index],
            "captions": [data["captions"][i] for i in train_index],
            "labels": [data["labels"][i] for i in train_index]
        }
    }

    return data

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)

# 加载pkl数据到CLIP
def CMRDataLoader(dataset,batch_size,is_train,seed=None, num_workers=0):
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    # 创建数据加载器
    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers, # 设置数据加载的线程数
        pin_memory=torch.cuda.is_available(),  # 使用锁页内存，加速GPU传输
        shuffle=True if is_train else False,  #  # 训练集，每个 epoch 开始时打乱数据顺序
        # 固定随机性
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator
    )
    return dataloader



# 当前脚本文件中做测试
if __name__ == '__main__':
    pkl_dataset = "./pkl_dataset/mirflickr25k.pkl"
    images_dir = "./raw_dataset/mirflickr25k"
    # pkl_dataset = "./pkl_dataset/coco2017.pkl"
    # images_dir = "C:\\Users\\dy\\Desktop\\CMR_BASE\\dataset\\raw_dataset\\coco2017"
    # pkl_dataset = "./pkl_dataset/nuswide.pkl"
    # images_dir = "C:\\Users\\dy\\Desktop\\CMR_BASE\\dataset\\raw_dataset\\nuswide"
    # 加载数据
    with open(pkl_dataset, "rb") as f:
        data = pickle.load(f)
    # 划分查询集、检索集、训练集
    data = split_data(data, seed=0)
    # 分别创建Dataset
    query_dataset = CMRDataset(data["query_data"], images_dir=images_dir, is_train=False)
    retrieval_dataset = CMRDataset(data["retrieval_data"], images_dir=images_dir, is_train=False)
    train_dataset = CMRDataset(data["train_data"], images_dir=images_dir, is_train=True)
    # 分别创建Dataloader
    batch_size = 32
    query_dataloader = CMRDataLoader(query_dataset,batch_size, is_train=False)
    retrieval_dataloader = CMRDataLoader(retrieval_dataset,batch_size, is_train=False)
    train_dataloader = CMRDataLoader(train_dataset,batch_size, is_train=True)


    for i,(idxs,images, texts, labels) in enumerate(query_dataloader):
        if i == 0:
            print(images.size(), texts.size(), labels.size())
            print(idxs[0])
            print(images[0])
            print(texts[0])
            print(query_dataset.getImage(0))
            print(query_dataset.getText(0))
            print(query_dataset.getLabel(0))
            print(query_dataset.getAllLabel().size(),query_dataset.getAllLabel()[0:10])
        if i == 1000:
            break

# D:\Anaconda3\envs\common\python.exe C:\Users\dy\Desktop\CMR_BASE\load_data_to_clip.py
# torch.Size([32, 3, 224, 224]) torch.Size([32, 77]) torch.Size([32, 24])
# tensor(0)
# tensor([[[ 0.6895,  0.6895,  0.6895,  ..., -0.6536, -0.5806, -0.6098],
#          [ 0.6895,  0.6895,  0.6895,  ..., -0.6682, -0.6974, -0.6244],
#          [ 0.6895,  0.6895,  0.6895,  ..., -0.5952, -0.6828, -0.7412],
#          ...,
#          [ 0.6895,  0.6895,  0.6895,  ..., -1.0769, -0.9748, -0.6098],
#          [ 0.6895,  0.6895,  0.6895,  ..., -1.0039, -0.9456, -0.6244],
#          [ 0.6895,  0.6895,  0.6895,  ..., -0.7266, -1.0477, -0.7704]],
#
#         [[ 0.7242,  0.7242,  0.7242,  ..., -0.9117, -0.8516, -0.8967],
#          [ 0.7242,  0.7242,  0.7242,  ..., -0.9417, -0.9867, -0.8816],
#          [ 0.7242,  0.7242,  0.7242,  ..., -0.8516, -0.9867, -1.0317],
#          ...,
#          [ 0.7242,  0.7242,  0.7242,  ..., -1.4069, -1.3169, -0.8816],
#          [ 0.7242,  0.7242,  0.7242,  ..., -1.3319, -1.3019, -0.9117],
#          [ 0.7242,  0.7242,  0.7242,  ..., -1.0167, -1.3919, -1.0767]],
#
#         [[ 0.8092,  0.8092,  0.8092,  ..., -0.4990, -0.4422, -0.4706],
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.5133, -0.5559, -0.4706],
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.4422, -0.5417, -0.5986],
#          ...,
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.8261, -0.7266, -0.4564],
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.7834, -0.7408, -0.4848],
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.5417, -0.8545, -0.5986]]])
# tensor([49406, 49407,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0], dtype=torch.int32)
# (tensor([[[ 0.6895,  0.6895,  0.6895,  ..., -0.6536, -0.5806, -0.6098],
#          [ 0.6895,  0.6895,  0.6895,  ..., -0.6682, -0.6974, -0.6244],
#          [ 0.6895,  0.6895,  0.6895,  ..., -0.5952, -0.6828, -0.7412],
#          ...,
#          [ 0.6895,  0.6895,  0.6895,  ..., -1.0769, -0.9748, -0.6098],
#          [ 0.6895,  0.6895,  0.6895,  ..., -1.0039, -0.9456, -0.6244],
#          [ 0.6895,  0.6895,  0.6895,  ..., -0.7266, -1.0477, -0.7704]],
#
#         [[ 0.7242,  0.7242,  0.7242,  ..., -0.9117, -0.8516, -0.8967],
#          [ 0.7242,  0.7242,  0.7242,  ..., -0.9417, -0.9867, -0.8816],
#          [ 0.7242,  0.7242,  0.7242,  ..., -0.8516, -0.9867, -1.0317],
#          ...,
#          [ 0.7242,  0.7242,  0.7242,  ..., -1.4069, -1.3169, -0.8816],
#          [ 0.7242,  0.7242,  0.7242,  ..., -1.3319, -1.3019, -0.9117],
#          [ 0.7242,  0.7242,  0.7242,  ..., -1.0167, -1.3919, -1.0767]],
#
#         [[ 0.8092,  0.8092,  0.8092,  ..., -0.4990, -0.4422, -0.4706],
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.5133, -0.5559, -0.4706],
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.4422, -0.5417, -0.5986],
#          ...,
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.8261, -0.7266, -0.4564],
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.7834, -0.7408, -0.4848],
#          [ 0.8092,  0.8092,  0.8092,  ..., -0.5417, -0.8545, -0.5986]]]), './raw_dataset/mirflickr25k\\mirflickr/im397.jpg')
# tensor([49406, 49407,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
#             0,     0,     0,     0,     0,     0,     0], dtype=torch.int32)
# tensor([0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
#        dtype=torch.int8)
# torch.Size([5000, 24]) tensor([[0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
#         [1, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
#         [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0],
#         [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#         [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
#         [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#         [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#         [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
#         [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0],
#         [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1]])
