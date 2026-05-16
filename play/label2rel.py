import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm


class MLP(nn.Module):
    def __init__(self,hash_dim=16):
        super().__init__()
        self.fc1 = nn.Linear(5, 100)
        self.fc2 = nn.Linear(100, 30)
        self.fc3 = nn.Linear(30, 3)
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        # x = self.tanh(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

class MLP_recon(nn.Module):
    def __init__(self,hash_dim=16):
        super().__init__()
        self.fc1 = nn.Linear(3, 100)
        self.fc2 = nn.Linear(100, 90)
        self.fc3 = nn.Linear(90, 5)
        self.fc4 = nn.Linear(5, 5)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.relu(x)
        x = self.fc4(x)
        return x

# 监督对比损失（Supervised Contrastive Loss, SupCon）
class SupConLoss(nn.Module):
    """
    监督对比损失（SupCon）
    数学公式：
        对于样本 i，其正样本集合为：P(i) = { j | y_j = y_i, j ≠ i }
        L_i = - 1/|P(i)| * Σ_{j∈P(i)} log [ exp(sim(z_i, z_j)/τ) / Σ_{k≠i} exp(sim(z_i, z_k)/τ) ]
        L = 1/N * Σ_i L_i
    """

    def __init__(self, temperature=1.0):
        super().__init__()
        self.tau = temperature

    def forward(self, features, labels):
        """
        Args:
            features: 特征向量 [N, D]
            labels: 类别标签 [N]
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

        # 构造正样本掩码：mask[i, j] = 1 if y_i == y_j and i != j
        mask = torch.matmul(labels.float(), labels.float().t())>0# labels: [N, C], multi-hot # mask: [N, N]
        mask = mask.float() # 转为float用于后续计算
        mask.fill_diagonal_(0) # 对角线[i, i]表示"自己和自己"，需要排除

        # 求分母：对所有 k ≠ i
        sim = sim - sim.max(dim=1, keepdim=True)[0]  # ⭐ 防止 exp overflow【计算时相当于分子分母会同时减，结果等价】
        logits_exp = torch.exp(sim) * (1 - torch.eye(N, device=device)) # 计算所有样本的exp(相似度), 排除自身：对角线置0 【eye单位矩阵】
        denom = logits_exp.sum(dim=1, keepdim=True)  # [N, 1] # 求和：对每行求和，得到除自己的所有样本的exp(相似度)之和

        # 计算损失
        # sim(i,j) - log(分母_i) # 这等于 log[exp(sim(i,j))/分母_i]【批量为1分母为0, 1e-12防止log 0】
        log_prob = sim - torch.log(denom + 1e-12)
        # mask * log_prob：只取正样本位置的值，负样本位置为0
        # .sum(dim=1)：对每行求和，得到每个样本所有正样本的log_prob之和
        # mask.sum(dim=1)：每行的正样本数量|P(i)|, 相除：得到平均log概率【# 没有正样本|P(i)|=0 , 1e-12防止除0】
        mean_log_prob_pos = (mask * log_prob).sum(dim=1) / ((mask>0).sum(dim=1) + 1e-12)

        # 损失：对 batch 取平均
        loss = -mean_log_prob_pos.mean()
        return loss
# 量化损失
class QuantizationLoss(nn.Module):
    """
    量化损失模块（Quantization Loss）
    网络输出 h_i ∈ R^K，目标是二值化 ±1。
    L2 量化损失:
        L_quant = (1 / (N*K)) * Σ_i Σ_k (|h_ik| - 1)^2
    L1 量化损失:
        L_quant = (1 / (N*K)) * Σ_i Σ_k ||h_ik| - 1|
    """

    def __init__(self, mode='l2'):
        super().__init__()
        if mode not in ['l1', 'l2']:
            raise ValueError("mode must be 'l1' or 'l2'")
        self.mode = mode

    def forward(self, h):
        if self.mode == 'l2':
            return ((h.abs() - 1) ** 2).mean()
        else:  # 'l1'
            return (h.abs() - 1).abs().mean()
# 普通欧氏距离损失
class EuclideanLoss(nn.Module):
    """
    普通欧氏距离损失（无标签 / 弱监督）
    计算两批向量的平方欧氏距离均值：
        L = (1/N) * sum_i ||z_i^I - z_i^T||_2^2
    """
    def forward(self, z1, z2):
        return ((z1 - z2)**2).sum(dim=1).mean()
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
        sim = labels.float() @ labels.float().t()
        sim = sim.float()
        sim.fill_diagonal_(0)  # i==j 不计入

        # 正样本损失
        pos_loss = (sim * dist**2).sum()
        # 负样本损失
        neg_loss = ((1 - sim).fill_diagonal_(0) * torch.clamp(self.margin - dist, min=0)**2).sum()

        # 归一化 N(N-1)
        loss = (pos_loss + neg_loss) / (N * (N - 1))
        return loss


class PairwiseLogisticLoss(nn.Module):
    """
    Pairwise Logistic Loss (类似很多深度哈希论文)

    Sij = 1  相似
    Sij = 0  不相似

    Ωij = h_i · h_j

    L = - [ Sij * Ωij - log(1 + exp(Ωij)) ]
    """

    def forward(self, features, labels):

        # 相似矩阵
        S = (labels @ labels.T > 0).float()

        # 内积相似度
        Omega = features @ features.T

        loss = -(S * Omega - torch.log(1 + torch.exp(Omega)))

        # 不计算对角线
        mask = 1 - torch.eye(features.size(0), device=features.device)

        loss = (loss * mask).mean()

        return loss

# 设置随机种子
#     torch.manual_seed(42)

labels = [[1,1,0,0,0],
          [0,1,1,0,0],
          [0,0,0,1,1],
          [1,0,0,0,0],
          [1,1,1,0,0],]
labels = torch.tensor(labels).float()

model = MLP()
model_recon = MLP_recon()

def train(lr,epochs,tp,w_quant):
    optimizer = torch.optim.Adam(
        [
            {'params': model.parameters(), 'lr': lr},  # CLIP微调层
            {'params': model_recon.parameters(), 'lr': lr}  # 哈希层
        ],
    )
    for i in range(epochs):
        labels_hash = model(labels)
        loss = SupConLoss(tp)(labels_hash, labels) + w_quant*(i/epochs)*QuantizationLoss()(labels_hash)
        print("loss: ",loss)
        labels_recon = model_recon(labels_hash)
        loss_recon = EuclideanLoss()(labels, labels_recon)
        # print("loss_recon: ",loss_recon)
        loss = loss + 0*loss_recon
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 计算梯度
        optimizer.step()  # 更新参数

        if i % 1 == 0:
            labels_hash = model(labels)
            hash_code = torch.sign(labels_hash)
            labels_recon = model_recon(labels_hash)
            # print(labels)
            if i % 20 == 0:
                print(labels_hash)
                print(hash_code)
            # print(labels_recon)
            q_i = hash_code
            q_t = hash_code
            q_l = labels
            r_i = hash_code
            r_t = hash_code
            r_l = labels
            mapi2t = calc_map_k(q_i, r_t, q_l, r_l, k=None)
            # mapt2i = calc_map_k(q_t, r_i, q_l, r_l, k=None)
            print(mapi2t)
            # print(mapt2i)





def calc_hamming_dist(B1, B2):
    q = B2.shape[1]
    if len(B1.shape) < 2:
        B1 = B1.unsqueeze(0)
    distH = 0.5 * (q - B1.mm(B2.t()))
    return distH

def calc_map_k(qB, rB, query_label, retrieval_label, k=None):
    # qB: {-1,+1}^{mxq}
    # rB: {-1,+1}^{nxq}
    # sim: {0, 1}^{mxn}
    num_query = query_label.shape[0]
    map = 0.
    GND = (query_label.mm(retrieval_label.t()) > 0).type(torch.float).squeeze().cuda(non_blocking=True)
    if k is None:
        k = retrieval_label.shape[0]
    for iter in range(num_query):
        # gnd = (query_label[iter].unsqueeze(0).mm(retrieval_label.t()) > 0).type(torch.float).squeeze().cuda(non_blocking=True)
        gnd = GND[iter, :].cuda(non_blocking=True)
        tsum = torch.sum(gnd)
        if tsum == 0:
            continue
        hamm = calc_hamming_dist(qB[iter, :], rB)
        _, ind = torch.sort(hamm)
        ind.squeeze_()
        gnd = gnd[ind]
        total = min(k, int(tsum))
        # count = torch.arange(1, total + 1).type(torch.float).to(gnd.device)
        count = torch.arange(1, total + 1).type(torch.float).cuda(non_blocking=True)
        tindex = torch.nonzero(gnd)[:total].squeeze().type(torch.float) + 1.0
        map += torch.mean(count / tindex).cuda(non_blocking=True)
    map = map / num_query
    return map

train(0.001, 100, 2, 0.05)


model = nn.Linear(5,3)
optimizer = torch.optim.Adam(model.parameters(),lr=1e-4)

for i in range(0):

    h = model(labels)

    S = (labels @ labels.T >0).float()*2-1
    H = torch.tanh(h)

    sim = H @ H.T / 3

    loss = ((sim - S)**2).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    labels_hash = torch.tanh(model(labels))
    hash_code = torch.sign(labels_hash)

    # print(labels)
    print(labels_hash)
    # print(hash_code)
    q_i = hash_code
    q_t = hash_code
    q_l = labels
    r_i = hash_code
    r_t = hash_code
    r_l = labels
    mapi2t = calc_map_k(q_i, r_t, q_l, r_l, k=None)
    # mapt2i = calc_map_k(q_t, r_i, q_l, r_l, k=None)
    print(mapi2t)
    # print(mapt2i)