import torch
import torch.nn as nn
import torch.nn.functional as F

# BCE损失（Binary Cross Entropy Loss）
class BCELoss(nn.Module):
    """
    Binary Cross Entropy Loss (with logits, weighted)
    输入：
        feature: (N, C) 模型输出（未经过 sigmoid 的原始特征）
        target : (N, C) 二值标签 {0,1}
    ------------------------------------------------------------
    数学定义：
    1. 概率映射：
        p = sigmoid(feature)
          = 1 / (1 + exp(-feature))
    ------------------------------------------------------------
    2. 标准 BCE 形式：
        L = - [ y log(p) + (1 - y) log(1 - p) ]
    ------------------------------------------------------------
    3. 等价稳定形式（实际实现）：
        L = max(f, 0) - f*y + log(1 + exp(-|f|))
        其中 f = feature
    ------------------------------------------------------------
    4. 加权形式（处理类别不平衡）：
        L = - [ w_pos * y log(p) + (1 - y) log(1 - p) ]
        其中：
            w_pos = 正样本权重（pos_weight）
    ------------------------------------------------------------
    5. 本质：
        BCEWithLogits = sigmoid + BCE 的数值稳定实现
        与标准 BCE 完全等价，但避免 log(0) 和数值溢出
        并支持 pos_weight 对正样本加权
    ------------------------------------------------------------
    """

    def __init__(self,
                 reduction='mean',
                 pos_weight=None,          # 👉 手动设置正样本权重
                 dynamic_pos_weight=False  # 👉 是否根据 batch 自动计算
                 ):
        super().__init__()

        if reduction not in ['mean', 'sum', 'none', 'batch_mean']:
            raise ValueError("Invalid reduction type")

        self.reduction = reduction

        # register_buffer：保证在 cuda / cpu 自动同步
        if pos_weight is not None:
            self.register_buffer('pos_weight', pos_weight)
        else:
            self.pos_weight = None

        self.dynamic_pos_weight = dynamic_pos_weight

    def forward(self, feature, target):
        """
        feature: (N, C)
        target : (N, C)
        """

        # ===== 1. 计算 pos_weight（可选：动态）=====
        if self.dynamic_pos_weight:
            # 正负样本统计（按类别）
            pos = target.sum(dim=0)               # [C]
            neg = target.size(0) - pos            # [C]

            # 避免除0
            pos_weight = neg / (pos + 1e-6)       # [C]
        else:
            pos_weight = self.pos_weight

        # ===== 2. element-wise BCE (stable) =====
        loss = F.binary_cross_entropy_with_logits(
            feature,
            target,
            reduction='none',
            pos_weight=pos_weight
        )

        # ===== 3. reduction =====
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'batch_mean':
            # 每个样本先 sum，再对 batch 平均（推荐）
            return loss.sum(dim=1).mean()
        elif self.reduction == 'none':
            return loss


torch.manual_seed(0)
# ===== target =====
t = torch.tensor([1., 0., 1.])
# ===== 初始化 =====
z_l2 = torch.tensor([0.1 , 0.2, -0.1]).requires_grad_(True)
z_l1 = z_l2.clone().detach().requires_grad_(True)

lr = 0.01
steps = 1000

traj_l2 = []
traj_l1 = []

for step in range(steps):

    # ===== L2 =====
    loss_l2 = ((z_l2 - t) ** 2).sum()
    loss_l2.backward()

    with torch.no_grad():
        z_l2 -= lr * z_l2.grad
        z_l2.grad.zero_()

    # ===== L1 =====
    loss_l1 = BCELoss()(z_l1,t)
    loss_l1.backward()

    with torch.no_grad():
        z_l1 -= lr * z_l1.grad
        z_l1.grad.zero_()

    traj_l2.append(z_l2.detach().clone())
    traj_l1.append(z_l1.detach().clone())


# ===== 打印最终结果 =====
print("target:", t)
print("L2:", z_l2)
print("L1:", z_l1)


