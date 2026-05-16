# 导入需要的库
import torch  # PyTorch深度学习框架
import numpy as np  # NumPy数值计算库
from tqdm import tqdm  # 显示进度条的库

# 获取整个数据集经过模型的输出
import torch
from tqdm import tqdm

def get_all_hashs(dataloader, model, device):
    """
    获取数据集中所有样本的哈希码和标签（全 tensor 版本，支持 GPU）
    参数:
        dataloader: 数据加载器
        model: 模型
        device: 计算设备（"cuda" 或 "cpu"）
    返回:
        img_hashs: 所有图像的哈希码，形状 [样本数, 哈希码维度], tensor
        txt_hashs: 所有文本的哈希码，形状 [样本数, 哈希码维度], tensor
        labels: 所有样本的标签，形状 [样本数, 标签数], tensor
    """
    model.eval()  # 设置模型为评估模式（不计算梯度，关闭 Dropout 等）

    # 创建空列表存储每个批次结果
    img_hashs_list = []
    txt_hashs_list = []
    labels_list = []

    with torch.no_grad():  # 不计算梯度
        for idxs, images, texts, batch_labels in tqdm(dataloader, desc="Extracting hash features"):
            # 移动数据到指定设备
            images = images.to(device)
            texts = texts.to(device)
            batch_labels = batch_labels.to(device)

            # 前向传播获取哈希码
            img_hashs, txt_hashs = model(images, texts)

            # 将每个批次的结果添加到列表
            img_hashs_list.append(img_hashs)  # tensor 保留在 GPU
            txt_hashs_list.append(txt_hashs)
            labels_list.append(batch_labels)

    # 拼接所有批次，得到整个数据集的哈希码和标签
    img_hashs = torch.cat(img_hashs_list, dim=0)  # 沿着 batch 维度拼接
    txt_hashs = torch.cat(txt_hashs_list, dim=0)
    labels = torch.cat(labels_list, dim=0)

    return img_hashs, txt_hashs, labels

# 转为二进制哈希码
def to_binary(x):
    # 如果是 DCHMT 这种每个比特有 2 个输出，可以用 argmax
    # binary_x = x.view(x.size(0), -1, 2).argmax(dim=-1)

    # 简单阈值二值化：大于0为1，小于等于0为0
    binary_x = (x > 0)
    return binary_x

# 计算查询集的每个样本对于检索集的距离
def calc_distance(query: torch.Tensor, retrieval: torch.Tensor, binary=False):
    """
    计算查询样本与检索样本之间的距离 (PyTorch tensor版本)
    参数:
        query: 查询样本特征，形状 [n_query, feat_dim]
        retrieval: 检索样本特征，形状 [n_retrieval, feat_dim]
        binary: 是否为二值特征
            True  -> 汉明距离 (0/1 二值特征)
            False -> 余弦距离 (实值特征)
    返回:
        距离矩阵，形状 [n_query, n_retrieval]
    """
    if binary:
        # =============================
        # 汉明距离（用于二值特征0/1）
        # =============================
        # 使用numpy防止显存爆炸
        device = query.device
        query_np = query.cpu().numpy()  # [n_query, feat_dim]
        retrieval_np = retrieval.cpu().numpy()  # [n_retrieval, feat_dim]
        # 计算汉明距离矩阵
        hamming_dist = np.logical_xor(query_np[:, None, :], retrieval_np[None, :, :]).sum(axis=2)
        return torch.from_numpy(hamming_dist).to(device) # 转回tensor

    else:
        # =============================
        # 余弦距离（用于实值特征）
        # cosine_dist = 1 - cosine_sim
        # =============================
        # L2 归一化【加一个很小的数（1e-8）就是为了避免除 0，同时对正常向量几乎没有影响】
        query_norm = query / (query.norm(dim=1, keepdim=True) + 1e-8)  # [n_query, feat_dim]
        retrieval_norm = retrieval / (retrieval.norm(dim=1, keepdim=True) + 1e-8)  # [n_retrieval, feat_dim]
        # 计算余弦相似度矩阵
        cosine_sim = query_norm @ retrieval_norm.T  # [n_query, n_retrieval]
        # 限制范围 [-1,1] 防止浮点数计算导致数值误差
        cosine_sim = cosine_sim.clamp(-1.0, 1.0)
        # 返回余弦距离
        cosine_dist = 1.0 - cosine_sim
        return cosine_dist


# 计算mAP
def calculate_map(query_hashs, query_labels, retrieval_hashs, retrieval_labels, topk=0, binary=False):
    """
        用Tensor版本计算mAP
        参数:
            query_hashs: [n_query, feat_dim] 查询特征
            query_labels: [n_query, n_labels] 查询标签
            retrieval_hashs: [n_retrieval, feat_dim] 检索特征
            retrieval_labels: [n_retrieval, n_labels] 检索标签
            topk: 取前topk个检索结果计算mAP，0表示取全部
            binary: 是否为二值特征
        返回:
            map: 平均精度均值
    """
    # 获取查询集的样本数
    num_query = query_hashs.shape[0]
    # 如果topk为0，则默认k为检索集的大小
    if topk == 0:
        topk = retrieval_hashs.shape[0]

    # 批量计算相关性矩阵（所有查询一次性计算）
    # 形状：[n_query, n_retrieval] 【.float()以支持CUDA矩阵乘法】
    relevance_matrix = (query_labels.float() @ retrieval_labels.float().T > 0)
    # print("相关性矩阵：", relevance_matrix)

    # 批量计算距离矩阵（所有查询一次性计算）
    # 形状：[n_query, n_retrieval]
    distance_matrix = calc_distance(query_hashs, retrieval_hashs, binary=binary)
    # print("距离矩阵：", distance_matrix)

    # 批量处理：获取每个查询的前topk索引
    # argsort会返回排序后的索引，我们取前topk个
    topk_indices = torch.argsort(distance_matrix, dim=1)[:, :topk]  # 形状：[n_query, topk]
    # print("前topk索引：", topk_indices)

    # 批量获取前topk的相关性
    # 创建一个索引数组用于高级索引【"花式索引"】【arrage新创建的tensor及时移动到设备上】
    row_indices = torch.arange(num_query, device=query_hashs.device).unsqueeze(1)  # 形状：[n_query, 1]
    # 获取每个查询前topk结果的相关性
    topk_relevance = relevance_matrix[row_indices, topk_indices]  # 形状：[n_query, topk]
    # print("前topk相关性：", topk_relevance)

    # ============================================
    # 循环每个查询
    total_ap = 0
    for i in range(num_query):
        relevance = topk_relevance[i]  # 当前查询前topk的相关性

        # 如果没有相关样本，AP=0，不必往下计算
        num_relevant = relevance.sum().item()
        if num_relevant == 0:
            continue

        # 找到相关样本的位置（排名）
        hit_positions = (relevance == 1).nonzero(as_tuple=True)[0] + 1  # 从1开始

        # 计算每个相关样本的精度
        ideal_ranks = torch.arange(1, len(hit_positions) + 1, device=query_hashs.device)
        precisions = ideal_ranks.float() / hit_positions.float()
        # 计算平均精度
        ap = precisions.mean().item()

        total_ap += ap

    # 计算mAP
    map_value = total_ap / num_query
    return map_value

# 评估模型mAP
def evaluate_map(model, query_loader, retrieval_loader, device, topk=50, binary=False):
    """
    评估模型的检索性能

    参数:
        model: 训练好的模型
        query_loader: 查询集的数据加载器
        retrieval_loader: 检索集的数据加载器
        device: 计算设备
        topk: 计算mAP@topk
        binary: 是否为哈希码（需要二值化）

    返回:
        map_i2t: Image-to-Text的mAP
        map_t2i: Text-to-Image的mAP
    """
    # 1. 获取查询集的所有哈希特征和标签
    tqdm.write("提取查询集哈希特征...")
    q_i, q_t, q_l = get_all_hashs(query_loader, model, device)

    # 2. 获取检索集的所有特征和标签
    tqdm.write("提取检索集哈希特征...")
    r_i, r_t, r_l = get_all_hashs(retrieval_loader, model, device)

    # 3. 如果是哈希码任务，进行二值化
    if binary:
        q_i, q_t = to_binary(q_i), to_binary(q_t)
        r_i, r_t = to_binary(r_i), to_binary(r_t)

    # 4. 计算两个方向的mAP
    print("计算Image-to-Text mAP...")
    map_i2t = calculate_map(q_i, q_l, r_t, r_l, topk, binary)

    print("计算Text-to-Image mAP...")
    map_t2i = calculate_map(q_t, q_l, r_i, r_l, topk, binary)

    return map_i2t, map_t2i

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q_i = torch.tensor([[1, 0, 1],
                        [0, 1, 0]], device=device)
    q_l = torch.tensor([[1, 0],
                        [0, 1]], device=device)

    r_t = torch.tensor([[1, 0, 0],
                        [0, 1, 1],
                        [0, 1, 0]], device=device)
    r_l = torch.tensor([[1, 0],
                        [0, 1],
                        [1, 1]], device=device)
    map_i2t = calculate_map(q_i, q_l, r_t, r_l, topk=3, binary=True)
    print(map_i2t) # 11/12=0.9166666865348816

