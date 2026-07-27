import torch
import torch.nn as nn
import torch.nn.functional as F

# 对称 InfoNCE 损失
class InfoNCELoss(nn.Module):
    """
    对称 InfoNCE 损失

    数学公式：
        S_ij = sim(v_i, t_j) = v_i·t_j / (||v_i||·||t_j||)

        L_img→txt = -1/N Σ_i log[ exp(S_ii/τ) / Σ_j exp(S_ij/τ) ]
        L_txt→img = -1/N Σ_i log[ exp(S_ii/τ) / Σ_j exp(S_ji/τ) ]
        L_total = (L_img→txt + L_txt→img) / 2
    """

    def __init__(self, temperature=1.0):
        super().__init__()
        # 温度系数
        self.tau = temperature

    def forward(self, image_features, text_features):
        # 归一化：v_i = v_i / ||v_i||, t_j = t_j / ||t_j||
        v_norm = F.normalize(image_features, dim=-1)  # [N, D]
        t_norm = F.normalize(text_features, dim=-1)  # [N, D]

        # 计算相似度矩阵：S_ij = v_i·t_j
        S = torch.matmul(v_norm, t_norm.t())  # [N, N]
        # 应用温度系数
        logits = S / self.tau  # [N, N]

        # 标签：对角线是正样本
        N = image_features.shape[0]
        labels = torch.arange(N, device=image_features.device)

        # InfoNCE 损失可由交叉熵损失实现
        # 图像到文本损失：每行是 v_i 对所有 t_j 的相似度
        loss_i2t = F.cross_entropy(logits, labels)  # 行方向
        # 文本到图像损失：每行是 t_i 对所有 v_j 的相似度
        loss_t2i = F.cross_entropy(logits.t(), labels)  # 列方向

        # 对称损失
        loss = (loss_i2t + loss_t2i) / 2
        return loss

# 监督对比损失（Supervised Contrastive Loss, SupCon）
class SupConLoss(nn.Module):
    """
    监督对比损失（SupCon），支持不同的多标签语义相似度。

    Args:
        temperature: 温度系数
        similarity_type:
            - 'relative': 共享至少一个标签即为正样本，权重为1（默认，保持原始行为）
            - 'relative_sum': relative 的分子求和版本，把正样本集合当成一个整体
            - 'jaccard' : 使用 Jaccard 相似度作为正样本权重
            - 'jaccard+1': 正样本权重为 1 + Jaccard，负样本仍为0

    数学公式：
        对于样本 i，其正样本权重为 w_ij：
            relative: w_ij = 1(|y_i ∩ y_j| > 0)
            jaccard : w_ij = |y_i ∩ y_j| / |y_i ∪ y_j|
            jaccard+1: w_ij = 1 + Jaccard(y_i, y_j), if |y_i ∩ y_j| > 0 else 0

        L_i = - 1/Σ_j w_ij * Σ_j w_ij * log [ exp(sim(z_i, z_j)/τ) / Σ_{k≠i} exp(sim(z_i, z_k)/τ) ]
        L = 1/N * Σ_i L_i
    """

    def __init__(self, temperature=1.0, similarity_type="relative"):
        super().__init__()
        if similarity_type not in ["relative", "relative_sum", "jaccard", "jaccard+1"]:
            raise ValueError("similarity_type must be 'relative', 'relative_sum', 'jaccard', or 'jaccard+1'")
        self.tau = temperature
        self.similarity_type = similarity_type

    def _compute_semantic_weight(self, labels):
        """
        根据多标签计算正样本权重矩阵。

        Args:
            labels: 多热标签 [N, C]
        """
        labels = labels.float()
        intersection = torch.matmul(labels, labels.t())  # [N, N]

        if self.similarity_type in ["relative", "relative_sum"]:
            # 共享至少一个标签，就认为语义相关。
            weight = (intersection > 0).float()
        elif self.similarity_type in ["jaccard", "jaccard+1"]:
            label_sum = labels.sum(dim=1)
            union = label_sum.unsqueeze(1) + label_sum.unsqueeze(0) - intersection
            jaccard = torch.where(
                union > 0,
                intersection / union,
                torch.zeros_like(intersection)
            )
            if self.similarity_type == "jaccard":
                weight = jaccard
            else:
                # 只给正样本加1，负样本保持0，避免把无关样本加入正样本集合。
                weight = torch.where(intersection > 0, jaccard + 1.0, torch.zeros_like(jaccard))

        # 自己和自己不参与 SupCon 的正样本集合。
        weight.fill_diagonal_(0)
        return weight

    def forward(self, features, labels):
        """
        Args:
            features: 特征向量 [N, D]
            labels: 多热标签 [N, C]
        """
        # 批量大小为0【一般不会出现】
        if features.shape[0] == 0:
            return torch.tensor(0.0, device=features.device)

        # 特征归一化：z_i = z_i / ||z_i||
        z = F.normalize(features, dim=1)  # [N, D]

        # 相似度矩阵：sim(i, j) = z_i · z_j
        sim = torch.matmul(z, z.t()) / self.tau  # [N, N]

        # 获取样本数和设备
        N = labels.shape[0]
        device = labels.device

        # 构造正样本权重：relative为0/1，jaccard为连续权重。
        weight = self._compute_semantic_weight(labels)  # [N, N]

        # 求分母：对所有 k ≠ i
        sim = sim - sim.max(dim=1, keepdim=True)[0]  # ⭐ 防止 exp overflow【计算时相当于分子分母会同时减，结果等价】
        logits_exp = torch.exp(sim) * (1 - torch.eye(N, device=device)) # 计算所有样本的exp(相似度), 排除自身：对角线置0 【eye单位矩阵】
        denom = logits_exp.sum(dim=1, keepdim=True)  # [N, 1] # 求和：对每行求和，得到除自己的所有样本的exp(相似度)之和
        weight_sum = weight.sum(dim=1)

        if self.similarity_type == "relative_sum":
            # 分子求和版本：把所有正样本的 exp(sim) 合成一个正样本集合概率。
            # 与默认 SupCon 相比，它会把更大梯度分给当前更相似的正样本。
            pos_exp = (logits_exp * weight).sum(dim=1)
            loss_per_sample = -(torch.log(pos_exp + 1e-12) - torch.log(denom.squeeze(1) + 1e-12))
            mask_has_pos = (weight_sum > 0).float()
            return (loss_per_sample * mask_has_pos).sum() / (mask_has_pos.sum() + 1e-12)

        # 计算损失
        # sim(i,j) - log(分母_i) # 这等于 log[exp(sim(i,j))/分母_i]【批量为1分母为0, 1e-12防止log 0】
        log_prob = sim - torch.log(denom + 1e-12)
        # weight * log_prob：只取正样本位置的值，Jaccard模式下标签越重合权重越大
        # .sum(dim=1)：对每行求和，得到每个样本所有正样本的log_prob之和
        # weight.sum(dim=1)：每行正样本权重之和，relative模式下等价于正样本数量|P(i)|
        mean_log_prob_pos = (weight * log_prob).sum(dim=1) / (weight_sum + 1e-12)

        # 只对有正样本的 anchor 求平均，避免无正样本样本把loss人为压低。
        mask_has_pos = (weight_sum > 0).float()
        loss = -(mean_log_prob_pos * mask_has_pos).sum() / (mask_has_pos.sum() + 1e-12)
        return loss


class PairwiseCosineMarginLoss(nn.Module):
    """
    简单的成对余弦 margin loss：
    - 正样本相似度低于 pos_margin 时才拉近，越远梯度越大。
    - 负样本相似度高于 neg_margin 时才推远，越近梯度越大。
    """

    def __init__(self, pos_margin=1, neg_margin=-1, neg_weight=1.0):
        super().__init__()
        self.pos_margin = pos_margin
        self.neg_margin = neg_margin
        self.neg_weight = neg_weight

    def forward(self, features, labels):
        if features.shape[0] == 0:
            return features.sum() * 0.0

        z = F.normalize(features, dim=1)
        sim = torch.matmul(z, z.t())

        labels = labels.float()
        overlap = torch.matmul(labels, labels.t())

        N = labels.shape[0]
        eye = torch.eye(N, device=labels.device, dtype=torch.bool)
        pos_mask = (overlap > 0) & ~eye
        neg_mask = (overlap == 0) & ~eye

        # 正样本只在不够近时产生梯度，负样本只在太近时产生梯度。
        pos_loss_matrix = F.relu(self.pos_margin - sim).pow(2)
        neg_loss_matrix = F.relu(sim - self.neg_margin).pow(2)

        pos_loss = pos_loss_matrix[pos_mask].mean() if pos_mask.any() else sim.new_tensor(0.0)
        neg_loss = neg_loss_matrix[neg_mask].mean() if neg_mask.any() else sim.new_tensor(0.0)

        return pos_loss + self.neg_weight * neg_loss


class HardPositiveSupConLoss(nn.Module):
    """
    保留 SupCon 的 softmax 框架，但把额外目标概率优先补给更远的正样本。
    目标：正样本只拉近，且越远拉力越大；负样本仍通过 softmax 分母被推远。
    """

    def __init__(self, temperature=1.0, pos_margin=0.7):
        super().__init__()
        self.tau = temperature
        self.pos_margin = pos_margin

    def forward(self, features, labels):
        if features.shape[0] == 0:
            return torch.tensor(0.0, device=features.device)

        z = F.normalize(features, dim=1)
        sim = torch.matmul(z, z.t())
        logits = sim / self.tau

        labels = labels.float()
        overlap = torch.matmul(labels, labels.t())

        N = labels.shape[0]
        eye = torch.eye(N, device=labels.device, dtype=torch.bool)
        pos_mask = (overlap > 0) & ~eye

        logits = logits.masked_fill(eye, -1e9)
        prob = torch.softmax(logits, dim=1)
        log_prob = torch.log_softmax(logits, dim=1)

        pos_weight = pos_mask.float()
        pos_prob = (prob.detach() * pos_weight).sum(dim=1, keepdim=True)
        remain = 1.0 - pos_prob

        # 困难度只作为目标分布使用，不让它自身反传，避免目标追着特征一起动。
        hardness = F.relu(self.pos_margin - sim.detach()).pow(2) * pos_weight
        hard_dist = hardness / (hardness.sum(dim=1, keepdim=True) + 1e-12)

        target = prob.detach() * pos_weight + remain * hard_dist
        loss_per_sample = -(target * log_prob).sum(dim=1)

        valid = pos_mask.any(dim=1)
        if not valid.any():
            # 保留零梯度计算图，避免该损失单独使用时 backward() 失败。
            return sim.sum() * 0.0
        return loss_per_sample[valid].mean()

# 量化损失
class QuantizationLoss(nn.Module):
    """
    Quantization Loss (Flexible Version)

    功能：
    1. 支持 L1 / L2
    2. 支持三种量化目标：
        - 默认以 0 为阈值生成 {-1, +1} 目标
        - 自定义 q_fn(z)
        - 外部传入 target code b
    3. 支持多种 reduction 策略：
        - 'mean'       : 全局平均
        - 'sum'        : 全局求和
        - 'batch_mean' : sum(dim=1).mean()  【推荐】
        - 'none'       : 不做归约

    参数：
        mode: 'l1' or 'l2'
        q_fn: 自定义量化函数
        reduction: 归约方式
    """

    def __init__(self, mode='l2', q_fn=None, reduction='mean'):
        super().__init__()

        if mode not in ['l1', 'l2']:
            raise ValueError("mode must be 'l1' or 'l2'")

        if reduction not in ['mean', 'sum', 'batch_mean', 'none']:
            raise ValueError("Invalid reduction type")

        self.mode = mode
        self.q_fn = q_fn
        self.reduction = reduction

    def forward(self, z, target=None):
        """
        z: (N, d) 连续特征
        target: (N, d) 可选，外部给定离散编码
        """
        # ===== 1. 确定量化目标 b =====
        if target is not None:
            b = target.detach()
        else:
            if self.q_fn is None:
                # 与最终 x >= 0 的二值化规则保持一致，避免 sign(0)=0 产生三值目标。
                b = torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z)).detach()
            else:
                b = self.q_fn(z).detach()
        diff = z - b
        # ===== 2. 计算逐元素 loss =====
        if self.mode == 'l1':
            loss = diff.abs()
        elif self.mode == 'l2':
            loss = diff ** 2
        # ===== 3. reduction =====
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        elif self.reduction == 'batch_mean':
            # 👉 你认可的最优结构
            return loss.sum(dim=1).mean()
        elif self.reduction == 'none':
            return loss


# 平方欧氏距离损失
class EuclideanLoss(nn.Module):
    """
    Squared Euclidean Distance Loss

    计算两批向量的平方欧氏距离均值：
        L = (1/N) * Σ ||x_i - y_i||^2
    """
    def forward(self, x, y):
        return ((x - y)**2).sum(dim=1).mean()

# 监督欧氏距离损失
class SupervisedEuclideanLoss(nn.Module):
    """
    带标签的欧氏距离损失（监督版，多标签友好）
    输入：
        features: [N, D] 特征向量
        labels:   [N, C] 多热标签向量
        margin:   负样本 margin
    公式：
        L = 1/(N*(N-1)) sum_{i!=j} [
            s_ij * ||z_i - z_j||^2 + (1-s_ij) * max(0, m - ||z_i - z_j||)^2
        ]
    """
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, features, labels):
        N = features.size(0)  # 获取批次大小
        if N < 2:  # 边界检查
            return torch.tensor(0.0, device=features.device)

        # 计算每个样本之间的距离矩阵【利用广播机制】
        diff = features.unsqueeze(1) - features.unsqueeze(0)  # [N, N, D]
        dist = diff.norm(p=2, dim=2)  # ||z_i - z_j||_2

        # 相关性矩阵: s_ij = 1 if share >=1 label else 0
        sim = (labels.float() @ labels.float().t()) > 0
        sim = sim.float()
        sim.fill_diagonal_(0)  # i==j 不计入

        # 正样本损失
        pos_loss = (sim * dist**2).sum()
        # 负样本损失
        neg_loss = ((1 - sim).fill_diagonal_(0) * torch.clamp(self.margin - dist, min=0)**2).sum()

        # 归一化 N(N-1)
        loss = (pos_loss + neg_loss) / (N * (N - 1))
        return loss


# 成对负对数似然损失（Pairwise Negative Log-Likelihood Loss）
class PairwiseNLLLoss(nn.Module):
    """
    Pairwise Negative Log-Likelihood Loss (Pairwise Logistic Loss)

    目标：
        让模型预测的相似度概率 σ(Ω_ij) 拟合语义相似度 S_ij

    数学形式：
        Ω_ij = sim(x_i, y_j) / τ

        L_ij = - S_ij * Ω_ij + log(1 + exp(Ω_ij))
             = BCEWithLogits(Ω_ij, S_ij)

    支持语义定义：
        - 'same'     : 标签完全一致（严格匹配）
        - 'relative' : 是否有标签重叠（推荐）
        - 'jaccard'  : Jaccard 相似度（连续）
        - 'cosine'   : 标签余弦相似度（连续）

    特点：
        - 支持跨模态 / 双分支
        - 支持 multi-label
        - 支持语义软化（s_floor）
    """

    def __init__(self,
                 tau=1,
                 similarity_type='relative',
                 s_floor=0.0):
        super().__init__()

        self.tau = tau
        self.similarity_type = similarity_type
        self.s_floor = s_floor

    # =========================================================
    # 特征相似度 Ω
    # =========================================================
    def feature_similarity(self, x, y):
        """
        Ω_ij = (z_i · z_j) / τ
        """
        x = F.normalize(x, dim=1)
        y = F.normalize(y, dim=1)

        omega = (x @ y.T) / self.tau

        # 防止数值溢出
        return omega.clamp(-50, 50)

    # =========================================================
    # 语义相似度 S
    # =========================================================
    def semantic_similarity(self, labels_x, labels_y):
        """
        输出 S ∈ [0,1], shape = [N, M]
        """

        # -------- 1. 完全一致 --------
        if self.similarity_type == 'same':
            return (
                (labels_x.unsqueeze(1) == labels_y.unsqueeze(0))
                .all(dim=-1)
                .float()
            )

        # -------- 2. 是否相关（推荐）--------
        elif self.similarity_type == 'relative':
            labels_x = labels_x.float()
            labels_y = labels_y.float()

            intersection = labels_x @ labels_y.T

            return (intersection > 0).float()

        # -------- 3. Jaccard --------
        elif self.similarity_type == 'jaccard':
            labels_x = labels_x.float()
            labels_y = labels_y.float()

            intersection = labels_x @ labels_y.T
            union = (
                labels_x.sum(1, keepdim=True)
                + labels_y.sum(1).unsqueeze(0)
                - intersection
            )

            return torch.where(
                union > 0,
                intersection / union,
                torch.zeros_like(intersection)
            )

        # -------- 4. Cosine --------
        # 对 multi-hot 标签来说，原始 cosine 已经在 [0,1]
        elif self.similarity_type == 'cosine':
            a = F.normalize(labels_x.float(), dim=1)
            b = F.normalize(labels_y.float(), dim=1)

            return a @ b.T

        else:
            raise ValueError(f"Unknown similarity_type: {self.similarity_type}")

    # =========================================================
    # 语义映射（防止弱正样本被推远）
    # =========================================================
    def map_similarity(self, S):
        """
        S ∈ [0,1] → 调整为：
            0 保持 0
            (0,1] → [s_floor, 1]
        """
        if self.s_floor <= 0:
            return S

        S_map = torch.where(
            S > 0,
            self.s_floor + (1 - self.s_floor) * S,
            S
        )

        return S_map.clamp(0, 1)

    # =========================================================
    # forward
    # =========================================================
    def forward(self,
                x, labels_x,
                y=None, labels_y=None):
        """
        Args:
            x : [N, d]
            labels_x : [N, C] 或 [N]

            y : [M, d]
            labels_y : [M, C] 或 [M]
        """

        # -------- self-pairwise --------
        if y is None:
            y = x
            labels_y = labels_x
            self_mode = True
        else:
            self_mode = False
            if labels_y is None:
                labels_y = labels_x

        # -------- 1. 特征相似度 --------
        omega = self.feature_similarity(x, y)

        # -------- 2. 语义相似度 --------
        S = self.semantic_similarity(labels_x, labels_y)

        # -------- 3. 语义校准 --------
        S = self.map_similarity(S)

        # -------- 4. Pairwise Logistic Loss --------
        loss_matrix = -S * omega + F.softplus(omega)

        # -------- 5. 去掉 self 对角线 --------
        if self_mode:
            mask = ~torch.eye(
                x.size(0),
                dtype=torch.bool,
                device=x.device
            )
            loss_matrix = loss_matrix[mask]

        return loss_matrix.mean()

# KL散度（Kullback-Leibler Divergence）
class KLDivergenceLoss(nn.Module):
    """
    KL散度损失
        D_KL(P || Q) = Σ_i P_i log(P_i / Q_i)
    其中：
        P : 真实概率分布
        Q : 预测概率分布
    """
    def __init__(self, eps=1e-12):
        super().__init__()
        self.eps = eps  # 防止 log(0)

    def forward(self, p, q):
        """
        Args:
            p : 真实概率分布 [B, C]
            q : 预测概率分布 [B, C]
        Returns:
            kl_loss : 标量
        """
        # 防止 log(0)
        p = p.clamp(min=self.eps)
        q = q.clamp(min=self.eps)
        # KL散度
        kl = p * torch.log(p / q)  # [N, C]
        # 对类别求和
        kl = kl.sum(dim=1)  # [N]
        # batch平均
        loss = kl.mean()
        return loss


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
                 pos_weight=None,
                 dynamic_pos_weight=False  # 👉 是否根据 batch 自动计算
                 ):
        super().__init__()

        if reduction not in ['mean', 'sum', 'none', 'batch_mean']:
            raise ValueError("Invalid reduction type")

        self.reduction = reduction

        # register_buffer：保证在 cuda / cpu 自动同步
        if pos_weight is not None:
            if not torch.is_tensor(pos_weight):
                pos_weight = torch.tensor(pos_weight, dtype=torch.float)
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
            if pos_weight is not None:
                pos_weight = pos_weight.to(device=target.device, dtype=feature.dtype)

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


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 构造一个小 batch
    # 3 个样本，每个特征维度 D=3
    features = torch.tensor([
        [1.0, 0.0, 0.0],  # 样本0
        [0.0, 1.0, 0.0],  # 样本1 与0同类
        [0.0, 0.0, 1.0],  # 样本2
    ], device=device)

    # 标签: 0和1同类
    labels = torch.tensor([[0,0,1,1],[0,0,1,0],[1,0,0,0]], device=device)


    # 计算损失
    loss_info = InfoNCELoss()(features, features)
    loss_supcon = SupConLoss()(features, labels)
    loss_supcon_jaccard = SupConLoss(similarity_type="jaccard")(features, labels)
    try:
        SupConLoss(similarity_type="binary")
    except ValueError as e:
        invalid_supcon_msg = str(e)
    loss_quant = QuantizationLoss()(features)
    loss_euclidean = EuclideanLoss()(features, features)
    loss_se = SupervisedEuclideanLoss(margin=1.0)(features, labels)
    loss_pair = PairwiseNLLLoss(tau=1.0)(features, labels,features, labels)
    loss_pair_self = PairwiseNLLLoss(tau=1.0)(features, labels)
    p = torch.tensor([[0.7, 0.2, 0.1],])
    q = torch.tensor([[0.6, 0.3, 0.1],])
    loss_kl = KLDivergenceLoss()(p, q)

    print(f"InfoNCE Loss: {loss_info.item()}") # \ln(\frac{e}{2+e}) = 0.5514447689056396
    print(f"SupCon Loss: {loss_supcon.item()}") # -2\ln(\frac{1}{2}) / 3 = 0.4620981216430664
    print(f"SupCon Loss (Jaccard): {loss_supcon_jaccard.item()}") # 使用 Jaccard 相似度加权
    print(f"SupCon invalid similarity_type check: {invalid_supcon_msg}")
    print(f"Quantization Loss: {loss_quant.item()}") # 2 / 3 = 0.6666666865348816
    print(f"Euclidean Loss: {loss_euclidean.item()}") # 0
    print(f"Supervised Euclidean Loss: {loss_se.item()}") # 2 / 3 = 0.6666666269302368
    print(f"Pairwise NLL Loss: {loss_pair.item()}") # ((3*(ln(e+1)-1)+ln(2)*6)/(9)) = 0.5665186643600464
    print(f"Pairwise NLL Loss Self: {loss_pair_self.item()}") # ((ln(2)*6)/(6)) = 0.6931471824645996
    print(f"KL Divergence Loss: {loss_kl.item()}") # 0.7ln(0.7/0.6)+0.2ln(0.2/0.3)+0 = 0.026812419295310974


