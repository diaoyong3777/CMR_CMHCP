import numpy as np

from config import Config
import math
import torch
from PIL import Image
from numpy import dtype
from torch import nn
import clip
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from torch.utils.tensorboard import SummaryWriter
import shutil

# 定义复杂的哈希层类（DCHMT论文中的主要哈希方法）【一组二维输出的softmax】
class DCHMT(nn.Module):
    """
    复杂的哈希层，使用两阶段全连接层和softmax生成哈希码。
    """
    def __init__(self,hash_dim=16):
        super(DCHMT, self).__init__()  # 调用父类nn.Module的初始化方法
        self.fc = nn.Linear(512,128)
        # 每个哈希比特对应一个2分类问题（正负）
        self.hash_list = nn.ModuleList([nn.Linear(128, 2) for _ in range(hash_dim)])

    # 前向传播函数
    def forward(self, data):
        embed = self.fc(data)  # 第一层线性变换
        embed = torch.relu(embed)  # ReLU激活函数，引入非线性
        # 为每个哈希比特计算softmax概率分布
        softmax_list = [torch.softmax(item(embed), dim=-1) for item in self.hash_list]
        hash = torch.cat(softmax_list, dim=-1)
        return hash  # 返回两倍哈希码维度的概率分布

# 特征加权
class GatedWeight(nn.Module):
    """门控机制的特征加权"""

    def __init__(self, input_dim=512, bottleneck_dim=128):
        super().__init__()
        self.gate_network = nn.Sequential(
            nn.Linear(input_dim, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, input_dim),
            nn.Sigmoid()  # 输出0-1的权重
        )
        self.weight_scale = nn.Parameter(torch.ones(1))  # 可学习的缩放因子

    def forward(self, x):
        weights = self.gate_network(x) * self.weight_scale
        weighted_x = x * weights
        return weighted_x


# 定义多层感知机(MLP)层，用于特征变换
class MLPLayer(nn.Module):
    """
    LND - LND or ND - ND
    """

    def __init__(self, dim_list,  # 参数1：维度列表，如[512, 1024, 256]表示输入512维，中间1024维，输出256维
                 dropout=0.,  # 参数2：dropout率，防止过拟合，0表示不使用
                 activation='relu'):  # 参数3：激活函数类型，可选relu或gelu
        super().__init__()

        # 根据参数选择激活函数
        if activation == 'relu':
            self.activation_layer = nn.ReLU()
        elif activation == 'gelu':
            self.activation_layer = nn.GELU()
        elif activation == 'tanh':
            self.activation_layer = nn.Tanh()
        else:
            self.activation_layer = nn.Identity() # y = x

        # 创建序列容器，用于按顺序存放网络层
        self.mlp = nn.Sequential()

        # 循环创建隐藏层（不包括最后一层）
        # 例如dim_list=[512,1024,256]时，i从0到0（len=3，range(1)）
        for i in range(len(dim_list) - 2):
            _in = dim_list[i]  # 当前层输入维度
            _out = dim_list[i + 1]  # 当前层输出维度

            # 添加线性层
            self.mlp.add_module(f"linear_{i}", nn.Linear(_in, _out))
            # 添加激活函数层
            self.mlp.add_module(f"activate_{i}", self.activation_layer)
            # 添加dropout层
            self.mlp.add_module(f"dropout_{i}", nn.Dropout(p=dropout))

        # 添加最终的输出层（没有激活函数和dropout）
        self.mlp.add_module(f"linear_final", nn.Linear(dim_list[-2], dim_list[-1]))

    # 前向传播函数
    def forward(self, x):  # 输入x可以是任意形状，只要最后一维匹配dim_list[0]
        return self.mlp(x)  # 数据流：x -> 线性层1 -> 激活 -> dropout -> ... -> 线性层n -> 输出



# 多标签分类器
class MultiLabelClassifier(nn.Module):
    def __init__(self, in_dim, out_dim, dropout, clip_model_path=None):
        super().__init__()
        clip_name_or_path = clip_model_path or "ViT-B/32"
        self.clip, _ = clip.load(clip_name_or_path)
        self.clip.float() # clip默认fp16,可以改为32数值更稳定,不改也能兼0.容后面的哈希模块
        self.image_adapter = nn.ModuleDict({
            'mlp': MLPLayer([512, 2048, out_dim], dropout=dropout, activation='relu'),
            # 'mlp1': MLPLayer([512, 2048, 512],dropout=0.5,activation='gelu'),
            # 'mlp2': MLPLayer([512, 2048, 512],dropout=0.5,activation='gelu'),
            # 'mlp3': MLPLayer([512, 128, out_dim],dropout=0.5,activation='gelu'),
            # 'ln1': nn.LayerNorm(512),
            # 'ln2': nn.LayerNorm(512),
            # 'ln3': nn.LayerNorm(512)
        })
        # self.text_adapter = self.image_adapter
        self.text_adapter = nn.ModuleDict({
            'mlp': MLPLayer([512, 2048, out_dim], dropout=dropout, activation='relu'),
            # 'mlp1': MLPLayer([512, 2048, 512], dropout=0.5, activation='gelu'),
            # 'mlp2': MLPLayer([512, 2048, 512], dropout=0.5, activation='gelu'),
            # 'mlp3': MLPLayer([512, 256, out_dim], dropout=0.5, activation='gelu'),
            # 'ln1': nn.LayerNorm(512),
            # 'ln2': nn.LayerNorm(512),
            # 'ln3': nn.LayerNorm(512)
        })

    def forward_adapter(self, x, adapter):
        # x = x + adapter["mlp1"](adapter["ln1"](x))
        # x = x + adapter["mlp2"](adapter["ln2"](x))
        # x = adapter["mlp3"](adapter["ln3"](x))
        x = adapter["mlp"](x)
        # x = torch.sigmoid(x)
        return x

    def forward(self, image, text):
        image = self.clip.encode_image(image)
        text = self.clip.encode_text(text)
        image = self.forward_adapter(image, self.image_adapter)
        text = self.forward_adapter(text, self.text_adapter)
        return image, text


# 多头输出
class MultiOutputLayer(nn.Module):
    """
        多输出层：同一个输入特征生成多个不同维度的输出
        例子：输入 (B, 512) → {16: (B,16), 32: (B,32), 64: (B,64)}
    """
    def __init__(self, in_dim=512, out_dim_list=None,activation=None):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim_list = out_dim_list
        # 为每个输出维度创建一个线性层
        self.layers = nn.ModuleDict({
            str(d): nn.Linear(in_dim, d)
            for d in out_dim_list
        })
        # 根据参数选择激活函数
        if activation == 'relu':
            self.activation_layer = nn.ReLU()
        elif activation == 'gelu':
            self.activation_layer = nn.GELU()
        elif activation == 'tanh':
            self.activation_layer = nn.Tanh()
        else:
            self.activation_layer = nn.Identity()  # y = x

    def forward(self, x):
        outputs = {}
        for d in self.out_dim_list:
            outputs[d] = self.activation_layer(self.layers[str(d)](x))
        return outputs

# 协同投影层：多输入各自投影到统一维度空间
class CollabProjector(nn.Module):
    """
        将不同维度的输入各自投影到协同维度空间
        例子：输入 {16: (B,16), 32: (B,32), 64: (B,64)} → {16: (B,128), 32: (B,128), 64: (B,128)}
    """
    def __init__(self, in_dim_list=None, out_dim=128):
        super().__init__()
        self.in_dim_list = in_dim_list
        layers = {}
        for d in in_dim_list:
            if d == out_dim:
                # 维度相同，使用恒等映射
                layers[str(d)] = nn.Identity()
            else:
                # 维度不同，需要投影
                layers[str(d)] = nn.Linear(d, out_dim)
        self.layers = nn.ModuleDict(layers)

    def forward(self, inputs):
        return {d: self.layers[str(d)](inputs[d]) for d in self.in_dim_list}


# 标签投影层（含多比特协同）
class LabelProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.mo = MultiOutputLayer(config.label_dim, out_dim_list=config.hash_dim_list, activation=None)
        # 协同投影器：将各比特哈希码投影到协同空间
        if config.collab_dim is not None:
            self.collab_projector = CollabProjector(
                in_dim_list=config.hash_dim_list,
                out_dim=config.collab_dim,
            )

    def forward(self, x):
        output = {}
        output["hash_code"] = self.mo(x)
        if self.config.collab_dim is not None:
            output["collab_code"] = self.collab_projector(output["hash_code"])
        return output


# CLIP+Hash模型
class LogitScale(nn.Module):
    """
    CLIP 风格的可学习温度模块。
    实际学习的是 log(1 / temperature)，前向返回 exp(logit_scale)。
    """

    def __init__(self, temperature=1.0):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / temperature))

    def forward(self):
        return self.logit_scale.exp()


class CMRModel(nn.Module):
    def __init__(self,config):
        super(CMRModel,self).__init__()
        self.config = config
        self.MultiLabelClassifier = MultiLabelClassifier(512, config.label_dim, config.dropout, config.clip_model_path)
        self.LabelProjector = LabelProjector(config)
        self.LogitScale = LogitScale(config.temperature)

    def _project_class_logits(self, class_logits):
        class_prob = torch.sigmoid(class_logits)
        return self.LabelProjector(class_prob)

    # 图片哈希码
    def encode_image(self, image):
        image = self.MultiLabelClassifier.clip.encode_image(image)
        image = self.MultiLabelClassifier.forward_adapter(image, self.MultiLabelClassifier.image_adapter)
        image = self.LabelProjector(image)["hash_code"]
        return image
    # 文本哈希码
    def encode_text(self, text):
        text = self.MultiLabelClassifier.clip.encode_text(text)
        text = self.MultiLabelClassifier.forward_adapter(text, self.MultiLabelClassifier.text_adapter)
        text = self.LabelProjector(text)["hash_code"]
        return text
    # 标签哈希码
    def encode_label(self, label):
        output_dict = {}
        output_dict['label_hash'] = self.LabelProjector(label)["hash_code"]
        return output_dict
    # 获取图片和文本的哈希码
    def forward(self, image, text, label=None):
        output_dict = {}  # 初始化输出字典，用于存储所有中间结果
        if image is not None:
            output_dict['image_class'], output_dict['text_class'] = self.MultiLabelClassifier(image, text)
            output_image = self.LabelProjector(output_dict['image_class'])
            output_text = self.LabelProjector(output_dict['text_class'])
            output_dict['image_hash'] = output_image["hash_code"]
            output_dict['text_hash'] = output_text["hash_code"]
            if self.config.collab_dim is not None:
                output_dict['image_collab'] = output_image["collab_code"]
                output_dict['text_collab'] = output_text["collab_code"]
        if label is not None:
            output_label = self.LabelProjector(label)
            output_dict['label_hash'] = output_label["hash_code"]
            if self.config.collab_dim is not None:
                output_dict['label_collab'] =output_label["collab_code"]
        return output_dict
    # 将连续哈希表示量化为 {-1, +1} 二值码，零值归入 +1。
    def to_binary(self, x):
        return torch.where(
            x >= 0,
            torch.ones_like(x, dtype=torch.int8),
            -torch.ones_like(x, dtype=torch.int8),
        )





if __name__ == '__main__':
    # 查看clip模型参数
    model = CMRModel()
    # unfreeze_keywords = ["conv1", "text_projection", "visual.proj", "positional_embedding"]
    unfreeze_keywords = ["con", "text_projection", "visual.proj", "ln_final", ]
    clip_unfreeze = []
    # 遍历CLIP 模型里所有参数的名字和对应的 tensor
    for name, param in model.clip.named_parameters():
        print(name)
        # 如果当前参数名涉及到解冻列表的名称，则解冻【模糊匹配】
        if any(k in name for k in unfreeze_keywords):
            param.requires_grad = True
            clip_unfreeze.append(name)
        else:
            param.requires_grad = False
    # 打印出所有解冻的参数名
    print(clip_unfreeze)

    pass
    # # 可视化计算图【改为32位会导致可视化混乱】
    # # # 在创建SummaryWriter之前删除旧的日志目录
    # log_dir = 'model_graph'
    # if os.path.exists(log_dir):
    #     shutil.rmtree(log_dir)  # 删除整个目录
    #
    # # 创建TensorBoard writer
    # writer = SummaryWriter(log_dir)
    # # 创建模型实例
    # device = "cuda" if torch.cuda.is_available() else "cpu"
    # model = CMRModel(device=device, hash_dim=16)
    # # 图像
    # image = torch.ones((1, 3, 224, 224), device=device)
    # # 文本（可经过tokenizer）
    # # text = clip.tokenize(["dog"]).to(device)
    # text = torch.ones((1,77),  dtype=torch.long ,device=device)
    # # 由于Lazy buffer（惰性缓冲）机制, 需要前向传播一次才能真正加载出来
    # output1,_ = model.clip(image, text)
    # print(output1)
    # writer.add_graph(model, [image, text])
    # writer.close()
    #
    # print("模型参数列表:")
    # total_params = 0
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(f" - {name} : {param.numel()} 个参数")
    #         total_params += param.numel()
    # print(f"模型参数总数: {total_params:,}")
    #
    # print(f"TensorBoard日志已保存到 {log_dir}/")
    # print(f"启动TensorBoard: tensorboard --logdir={log_dir}")
