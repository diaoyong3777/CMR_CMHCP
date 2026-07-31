# 导入需要的库
import os
import pickle
import shutil

import torch  # PyTorch深度学习框架
import numpy as np  # NumPy数值计算库
from tqdm import tqdm  # 显示进度条的库
import pandas as pd


# 获取整个数据集经过模型的输出
def get_all_hashs(dataloader, model, model_device):
    """
    获取数据集中所有样本的哈希码和标签

    返回:
        img_hashs: 所有图像的哈希码，形状 [样本数, 哈希码维度]
        txt_hashs: 所有文本的哈希码，形状 [样本数, 哈希码维度]
        labels: 所有样本的标签，形状 [样本数, 标签数]
    """
    model.eval()  # 设置模型为评估模式（关闭 Dropout / BN 等）
    num_samples = len(dataloader.dataset)
    # 延迟初始化缓冲区（看到第一个 batch 才知道真实维度）
    # 初始化缓冲区为字典
    img_buffer = {}
    text_buffer = {}
    labels_buffer = None

    # torch.no_grad() 表示不计算梯度，节省内存和计算时间
    with torch.no_grad():
        # 每个 batch: idxs(样本在 dataset 中的索引), images(图像), texts(文本), labels(标签)
        for idxs, images, texts, labels in tqdm(dataloader):
            idxs = idxs.long()  # 强制转为torch.int64用于索引
            # 数据移动到设备
            images = images.to(model_device)
            texts = texts.to(model_device)
            # labels = 2 * labels - 1  # {0,1} → {-1,1}
            labels = labels.to(model_device).float()
            output_dict = model(images, texts, labels)
            # output_dict = {}  # 初始化输出字典，用于存储所有中间结果
            # output_dict['image_class'], output_dict['text_class'] = model.MultiLabelClassifier(images, texts)
            # output_dict['image_hash'] = model.LabelProjector(output_dict['image_class'])
            # output_dict['text_hash'] = model.LabelProjector(output_dict['text_class'])
            # # 将连续预测值量化为0-1二进制标签
            # # output_dict['image_hash'] = model.LabelProjector((output_dict['image_class'] > 0.5).float())
            # # output_dict['text_hash'] = model.LabelProjector((output_dict['text_class'] > 0.5).float())
            map_mode = getattr(model.config, "mAP_mode", "label")
            if map_mode == "both":
                raise ValueError("mAP_mode='both' should be handled by validate(); evaluate_map only accepts label or real.")
            if map_mode == "real":
                img_hashs = output_dict['image_hash']
                txt_hashs = output_dict['text_hash']
            elif map_mode == "label":
                img_hashs = output_dict['label_hash']
                txt_hashs = output_dict['label_hash']
            else:
                raise ValueError(f"Unknown mAP_mode: {map_mode}")
            # 初始化缓冲区（只在第一个batch时初始化）
            if not img_buffer:  # 如果字典为空

                # 为每个比特位初始化缓冲区
                for bit in img_hashs.keys():
                    img_dim = img_hashs[bit].shape[1]
                    txt_dim = txt_hashs[bit].shape[1]

                    img_buffer[bit] = torch.empty((num_samples, img_dim), dtype=img_hashs[bit].dtype)
                    text_buffer[bit] = torch.empty((num_samples, txt_dim), dtype=txt_hashs[bit].dtype)
                lbl_dim = labels.shape[1]
                labels_buffer = torch.empty((num_samples, lbl_dim), dtype=labels.dtype)

            # 写入 buffer
            for bit in img_hashs.keys():
                img_buffer[bit][idxs] = img_hashs[bit].cpu()
                text_buffer[bit][idxs] = txt_hashs[bit].cpu()

            labels_buffer[idxs] = labels.cpu()

        # 转 numpy
        img_buffers = {k: v.numpy() for k, v in img_buffer.items()}
        txt_buffers = {k: v.numpy() for k, v in text_buffer.items()}
        labels = labels_buffer.numpy()
        # print(img_buffers[16][0])

        return img_buffers, txt_buffers, labels

# 将输入转为二值哈希码
def to_binary(x, model=None):
    """
    将输入转为二值哈希码（numpy.int8）
    支持 numpy / torch
    """
    x = torch.as_tensor(x)

    if model is not None and hasattr(model, 'to_binary'):
        x = model.to_binary(x) # 使用模型特定的转换方法
    else:
        x = (x >= 0)

    return x.cpu().numpy().astype(np.int8) # 明确转换为int8类型

# 计算查询集的每个样本对于检索集的距离
def calc_distance(query, retrieval, d_type="cosine"):
    """
    计算查询样本与检索样本之间的距离
    参数:
        query: 查询样本的特征，形状 [查询数, 特征维度]
        retrieval: 检索样本的特征，形状 [检索数, 特征维度]
        d_type: 距离类型
            - "cosine"   : 余弦距离（实值特征，CLIP/embedding）
            - "euclidean": 欧氏距离（实值特征）
            - "hamming"  : 汉明距离（二值特征）
    返回:
        距离矩阵，形状 [查询数, 检索数]
    """
    if d_type == "hamming":
        # ============================================
        # 计算汉明距离（用于二值特征±1 or 01）
        # 汉明距离：两个向量对应位置不同的数量
        # query[:, None, :] != retrieval[None, :, :]：
        #   广播后比较，得到 [n_query, n_retrieval, feat_dim] 的布尔数组
        #   True表示对应位置不同，False表示相同
        #
        # np.sum(..., axis=2)：
        #   在第2个维度（特征维度）上求和，统计不同的位数
        #   结果形状：[n_query, n_retrieval]
        # ============================================
        # return np.sum(query[:, None, :] != retrieval[None, :, :], axis=2)
        # ============================================
        # 快速汉明距离（用于二值特征±1 or 01）完全等价
        # 利用恒等式：
        # d = 不同位数 = [ (相同 + 不同) - (相同 - 不同) ]/ 2
        # 支持两种输入：
        # - {0,1}
        # - {-1,+1}
        # ============================================
        # 一行自动兼容：如果有0就转成±1
        if query.min() == 0:
            query = 2 * query - 1
            retrieval = 2 * retrieval - 1
        # astype(np.int32)乘法时升精度. 避免 int8 × int8 → 仍然用 int8 存储, int8范围是 [-128, 127]
        return (query.shape[1] - query.astype(np.int32) @ retrieval.astype(np.int32).T) // 2
    elif d_type == "cosine":
        # ============================================
        # 余弦距离（用于实值特征）
        # 公式：1 - (q·r) / (||q||·||r||)
        # 余弦距离 = 1 - 余弦相似度
        # 范围：[0, 2]，0表示完全相同，2表示完全相反
        # ============================================
        # 归一化
        query_norm = np.linalg.norm(query, axis=1, keepdims=True)
        retrieval_norm = np.linalg.norm(retrieval, axis=1, keepdims=True)
        # 防止除0
        query_norm = np.maximum(query_norm, 1e-8)
        retrieval_norm = np.maximum(retrieval_norm, 1e-8)
        # 计算余弦相似度
        cosine_sim = (query / query_norm) @ (retrieval / retrieval_norm).T
        # 限制范围，防止浮点数计算的数值误差
        cosine_sim = np.clip(cosine_sim, -1.0, 1.0)
        # 返回余弦距离
        cosine_dist = 1 - cosine_sim
        return cosine_dist
    elif d_type == "euclidean":
        # ============================================
        # 欧氏距离（用于实值特征）
        # 公式：||q - r||_2 = sqrt( sum_k (q_k - r_k)^2 )
        # 计算方式说明：
        # query[:, None, :] - retrieval[None, :, :]：
        #   利用广播机制，得到
        #   [n_query, n_retrieval, dim] 的差值张量
        # np.linalg.norm(..., axis=2)：
        #   在特征维度 dim 上计算 L2 范数
        #   得到每个 query 与每个 retrieval 之间的欧氏距离
        # 输出形状：
        #   [n_query, n_retrieval]
        # ============================================
        # return np.linalg.norm(query[:, None, :] - retrieval[None, :, :],axis=2)

        # ============================================
        # 快速欧氏距离（用于实值特征）完全等价
        # 利用恒等式：
        # ||x - y||^2 = ||x||^2 + ||y||^2 - 2x^Ty
        # ============================================
        q_norm2 = np.sum(query ** 2, axis=1, keepdims=True) # [Nq, 1]
        r_norm2 = np.sum(retrieval ** 2, axis=1, keepdims=True).T # [1, Nr]
        dist2 = q_norm2 + r_norm2 - 2 * (query @ retrieval.T) # [Nq, Nr]
        # 数值稳定,防止浮点数计算出极小负数
        dist2 = np.maximum(dist2, 0.0)
        return np.sqrt(dist2)
    elif d_type == "rel":
        # ============================================
        # 相关距离（用于类别标签）
        # 公式：d = label_dim - qr
        return query.shape[1] - (query @ retrieval.T)


# 计算mAP【相比传统方法更快(相关矩阵计算)更准(np比torch更精准)】
def calculate_map(query_hashs, query_labels, retrieval_hashs, retrieval_labels, topk=None, d_type="hamming"):
    num_query = query_hashs.shape[0]
    if topk is None: topk = retrieval_hashs.shape[0] # 如果topk为0，则默认为检索集的大小
    if topk > retrieval_hashs.shape[0]: # 如果topk大于检索集大小，则调整为检索集大小
        topk = retrieval_hashs.shape[0]
        print("topk大于检索集大小，调整为检索集大小：", topk)
    topk = int(topk) # 确保topk为整数
    # 批量计算相关性矩阵（所有查询一次性计算）
    # 形状：[n_query, n_retrieval]
    relevance_matrix = (query_labels @ retrieval_labels.T > 0).astype(np.float32)
    # print("相关性矩阵：", relevance_matrix)

    # 批量计算距离矩阵（所有查询一次性计算）
    # 形状：[n_query, n_retrieval]
    distance_matrix = calc_distance(query_hashs, retrieval_hashs, d_type=d_type)
    # print("距离矩阵：", distance_matrix)

    # 批量处理：获取每个查询的前topk索引
    # argsort会返回排序后的索引，我们取前topk个
    topk_indices = np.argsort(distance_matrix, axis=1, kind='stable')[:, :topk]  # 形状：[n_query, topk]
    # print("前topk索引：", topk_indices)

    # 批量获取前topk的相关性
    # 创建一个索引数组用于高级索引【"花式索引"】
    row_indices = np.arange(num_query)[:, None]  # 形状：[n_query, 1]
    # 获取每个查询前topk结果的相关性
    topk_relevance = relevance_matrix[row_indices, topk_indices]  # 形状：[n_query, topk]
    # print("前topk相关性：", topk_relevance)

    # ============================================
    # 循环每个查询
    total_ap = 0
    for i in range(num_query):
        relevance = topk_relevance[i]  # 当前查询前topk的相关性

        # 如果没有相关样本，AP=0，不必往下计算
        num_relevant = np.sum(relevance)
        if num_relevant == 0:
            continue

        # 找到相关样本的位置（排名）
        hit_positions = np.where(relevance == 1)[0] + 1  # 从1开始

        # 计算每个相关样本的精度
        ideal_ranks = np.arange(1, len(hit_positions) + 1)
        precisions = ideal_ranks / hit_positions
        # 计算平均精度
        ap = np.mean(precisions)

        total_ap += ap
    # 计算mAP
    map = total_ap / num_query
    return map

# 计算mAP【相比传统方法更快(相关矩阵计算)更准(np比torch更精准)】【模块化，批量计算】
def calculate_map1(query_hashs, query_labels, retrieval_hashs, retrieval_labels, topk=None, d_type="hamming"):
    num_retrieval = retrieval_hashs.shape[0]
    if topk is None or topk > num_retrieval:
        topk = num_retrieval
        print(f"topk调整为：{topk}")

    # 计算相关性矩阵topk_relevance
    topk_relevance = calc_topk_relevance1(query_hashs, query_labels, retrieval_hashs, retrieval_labels, topk=topk, d_type=d_type, batch_size=128)

    # ===========================
    # 计算 AP、mAP
    # ===========================
    # topk_relevance: [Q, K]，每个位置是否命中（0/1）
    # Step 1️⃣：累计命中数（到当前位置为止命中了多少个）
    # cumsum_hits[q, k] = 第 q 个 query 在前 k 个中命中数量
    cumsum_hits = np.cumsum(topk_relevance, axis=1)

    # Step 2️⃣：构造排名位置（1-based）
    # positions = [1, 2, 3, ..., K]
    positions = np.arange(1, topk + 1)

    # Step 3️⃣：计算每个位置的 precision@k
    # precision_at_k[q, k] = 前 k 个中命中数 / k
    precision_at_k = cumsum_hits / positions

    # Step 4️⃣：只保留“命中位置”的 precision
    # 👉 非命中位置（rel=0）不参与 AP 计算
    # 👉 命中位置（rel=1）保留对应 precision
    precision_on_hits = precision_at_k * topk_relevance

    # Step 5️⃣：统计每个 query 的相关样本数
    num_relevant = np.sum(topk_relevance, axis=1)  # [Q]

    # Step 6️⃣：计算 AP（只对命中位置取平均）
    # 使用 np.divide 优雅处理除0问题：
    # - where=num_relevant!=0 → 只在有正样本时计算
    # - 否则输出 0
    ap = np.divide(
        np.sum(precision_on_hits, axis=1),  # 分子：所有命中位置的 precision 之和
        num_relevant,  # 分母：命中数量
        out=np.zeros_like(num_relevant, dtype=float),
        where=num_relevant != 0
    )

    # Step 7️⃣：mAP = 所有 query 的 AP 平均
    return np.mean(ap)


# 评估模型mAP
def evaluate_map(model, query_loader, retrieval_loader, device, topk=None, d_type="hamming"):
    """
    评估模型的检索性能

    参数:
        model: 训练好的模型
        query_loader: 查询集的数据加载器
        retrieval_loader: 检索集的数据加载器
        device: 计算设备
        topk: 计算mAP@topk
        d_type: 距离类型

    返回:
        map_i2t: Image-to-Text的mAP
        map_t2i: Text-to-Image的mAP
    """
    # 1. 获取查询集的所有哈希特征和标签
    tqdm.write("提取查询集哈希特征...")
    q_i_dict, q_t_dict, q_l = get_all_hashs(query_loader, model, device)

    # 2. 获取检索集的所有特征和标签
    tqdm.write("提取检索集哈希特征...")
    r_i_dict, r_t_dict, r_l = get_all_hashs(retrieval_loader, model, device)

    results = {}

    # 遍历所有 bit
    for bit in q_i_dict.keys():

        q_i = q_i_dict[bit]
        q_t = q_t_dict[bit]
        r_i = r_i_dict[bit]
        r_t = r_t_dict[bit]

        # 3. 如果是哈希码任务，进行二值化
        if d_type == "hamming":
            q_i, q_t = to_binary(q_i, model), to_binary(q_t, model)
            r_i, r_t = to_binary(r_i, model), to_binary(r_t, model)

        print(f"===== {bit} bit =====")

        # 4. 计算两个方向的mAP
        print("计算Image-to-Text mAP...")
        # map_i2t = calculate_map1(q_i, q_l, r_t, r_l, topk, d_type)
        # 传统方法
        map_i2t = calc_map_k(torch.tensor(q_i).to("cuda").float(), torch.tensor(r_t).to("cuda").float(), torch.tensor(q_l).to("cuda"), torch.tensor(r_l).to("cuda"))

        print("计算Text-to-Image mAP...")
        # map_t2i = calculate_map1(q_t, q_l, r_i, r_l, topk, d_type)
        # 传统方法
        map_t2i = calc_map_k(torch.tensor(q_t).to("cuda").float(), torch.tensor(r_i).to("cuda").float(), torch.tensor(q_l).to("cuda"), torch.tensor(r_l).to("cuda"))

        results[bit] = {
            "map_i2t": map_i2t,
            "map_t2i": map_t2i
        }

    return results


# 【传统计算mAP两件套】
def calc_hamming_dist(query_codes, retrieval_codes):
    """计算汉明距离矩阵，兼容 {0,1} 和 {-1,+1} 两种二值码。"""
    retrieval_codes = torch.as_tensor(retrieval_codes)
    query_codes = torch.as_tensor(query_codes, device=retrieval_codes.device)

    if retrieval_codes.ndim != 2:
        raise ValueError("retrieval_codes must have shape [num_retrieval, bit].")
    if query_codes.ndim == 1:
        query_codes = query_codes.unsqueeze(0)
    elif query_codes.ndim != 2:
        raise ValueError("query_codes must have shape [bit] or [num_query, bit].")
    if query_codes.shape[1] != retrieval_codes.shape[1]:
        raise ValueError("query_codes and retrieval_codes must have the same bit length.")
    if retrieval_codes.shape[1] == 0:
        raise ValueError("hash bit length must be positive.")

    # CUDA 不支持整数矩阵乘法；float32 对常用哈希长度的整数点积是精确的。
    code_dtype = torch.promote_types(query_codes.dtype, retrieval_codes.dtype)
    if not code_dtype.is_floating_point:
        code_dtype = torch.float32
    query_codes = query_codes.to(dtype=code_dtype)
    retrieval_codes = retrieval_codes.to(dtype=code_dtype)

    def normalize_codes(codes, name):
        is_zero_one = torch.all((codes == 0) | (codes == 1))
        if is_zero_one:
            return codes * 2 - 1

        is_pm_one = torch.all((codes == -1) | (codes == 1))
        if is_pm_one:
            return codes

        raise ValueError(f"{name} must contain only {{0,1}} or {{-1,+1}} codes.")

    query_codes = normalize_codes(query_codes, "query_codes")
    retrieval_codes = normalize_codes(retrieval_codes, "retrieval_codes")

    bit = retrieval_codes.shape[1]
    return 0.5 * (bit - query_codes.mm(retrieval_codes.t()))
def calc_map_k(qB, rB, query_label, retrieval_label, k=None):
    num_query = query_label.shape[0]
    # 哈希距离仍使用原 dtype；仅将 AP 除法与跨 query 累计提升为 float64。
    map_value = torch.zeros((), dtype=torch.float64, device=qB.device)
    if k is None:
        k = retrieval_label.shape[0]
    for i in tqdm(range(num_query)):
        gnd = (query_label[i].unsqueeze(0).mm(retrieval_label.t()) > 0).type(torch.float).squeeze()
        tsum = torch.sum(gnd)
        if tsum == 0:
            continue
        hamm = calc_hamming_dist(qB[i, :], rB)
        # stable=True稳定排序
        _, ind = torch.sort(hamm,stable=True)
        ind.squeeze_()
        gnd = gnd[ind]
        total = min(k, int(tsum))
        count = torch.arange(1, total + 1, dtype=torch.float64, device=gnd.device)
        tindex = torch.nonzero(gnd)[:total].flatten().to(torch.float64) + 1.0
        map_value += torch.mean(count / tindex)
    return (map_value / num_query).item()



# ============= 离线哈希评估 ==============

# 保存评估数据
def save_eval_data(query_dataloader, retrieval_dataloader , model, model_device, binary=False, filepath="eval.pkl", compat_filepath=None):
    # 1. 获取查询集的所有哈希特征和标签
    tqdm.write("提取查询集哈希特征...")
    q_i_dict, q_t_dict, q_l = get_all_hashs(query_dataloader, model, model_device)

    # 2. 获取检索集的所有特征和标签
    tqdm.write("提取检索集哈希特征...")
    r_i_dict, r_t_dict, r_l = get_all_hashs(retrieval_dataloader, model, model_device)

    # 遍历所有 bit
    meta = {}
    for bit in q_i_dict.keys():
        q_i = q_i_dict[bit]
        q_t = q_t_dict[bit]
        r_i = r_i_dict[bit]
        r_t = r_t_dict[bit]

        # 3. 二值化
        if binary:
            q_i, q_t = to_binary(q_i,model), to_binary(q_t,model)
            r_i, r_t = to_binary(r_i,model), to_binary(r_t,model)


        # 4. 整理成字典
        eval_data = {
            "q_i": q_i,
            "q_t": q_t,
            "q_l": q_l,
            "r_i": r_i,
            "r_t": r_t,
            "r_l": r_l,
            "meta": {
                "num_query": q_i.shape[0],
                "num_retrieval": r_i.shape[0],
                "hash_bits": q_i.shape[1],
                "binary": binary,
                "label_dim": q_l.shape[1],
            }
        }

        # 5. 保存到文件。单 bit 主输出使用 eval_{bit}bit.pkl，避免不同 bit 互相覆盖。
        root, ext = os.path.splitext(filepath)
        if root.endswith(f"_{bit}bit"):
            bit_filepath = filepath
        else:
            bit_filepath = f"{root}_{bit}bit{ext or '.pkl'}"
        os.makedirs(os.path.dirname(bit_filepath) or ".", exist_ok=True)
        with open(bit_filepath, "wb") as f:
            pickle.dump(eval_data, f)

        if compat_filepath is not None:
            os.makedirs(os.path.dirname(compat_filepath) or ".", exist_ok=True)
            shutil.copyfile(bit_filepath, compat_filepath)

        meta[bit] = {**eval_data["meta"], "filepath": bit_filepath}
    # 返回保存信息
    return meta

# 加载评估数据
def load_eval_data(filepath="eval.pkl"):
    if not os.path.exists(filepath) and os.path.basename(filepath) == "eval.pkl":
        eval_dir = os.path.dirname(filepath) or "."
        candidates = [
            os.path.join(eval_dir, name)
            for name in os.listdir(eval_dir)
            if name.startswith("eval_") and name.endswith("bit.pkl")
        ] if os.path.isdir(eval_dir) else []

        if len(candidates) == 1:
            filepath = candidates[0]
        elif len(candidates) > 1:
            raise FileNotFoundError(
                f"{filepath} not found, and multiple bit eval files exist: {candidates}"
            )

    with open(filepath, "rb") as f:
        eval_data = pickle.load(f)
        # print(eval_data["meta"])
    return eval_data


# 计算topk的相关性矩阵【各指标评估前提】
def calc_topk_relevance(query_hashs, query_labels, retrieval_hashs, retrieval_labels, topk=None, d_type="hamming"):
    """
    根据特征距离排序，返回每个 query 的前 K 个检索结果是否相关
    Args:
        query_hashs      : [N_query, D] 查询集特征
        query_labels     : [N_query, C] 查询集标签（multi-hot）
        retrieval_hashs  : [N_retrieval, D] 检索集特征
        retrieval_labels : [N_retrieval, C] 检索集标签
        topk             : 取前 K 个结果，None 表示整个检索集（Top-All）
        binary           : True 用汉明距离，False 用余弦距离
    Returns:
        ranked_relevance : [N_query, K]
            排序后的相关性矩阵（按距离从近到远，值为 0/1）
            - P@K / mAP@K 用前 K
            - Recall / PR 必须用 topk=None
    """
    num_query = query_hashs.shape[0]
    num_retrieval = retrieval_hashs.shape[0]
    if topk is None or topk > num_retrieval:
        topk = num_retrieval
        print(f"topk调整为：{topk}")
    # 计算相关性矩阵 [n_query, n_retrieval]
    relevance_matrix = (query_labels @ retrieval_labels.T > 0).astype(np.float32)
    # 计算距离矩阵[n_query, n_retrieval]
    distance_matrix = calc_distance(query_hashs, retrieval_hashs, d_type=d_type)
    # 批量处理：获取每个查询的前topk索引【默认快排，也可以稳定kind='stable'】
    topk_indices = np.argsort(distance_matrix, axis=1, kind='stable')[:, :topk]  # 形状：[n_query, topk]
    # 批量获取前topk的相关性
    # 创建一个索引数组用于高级索引【"花式索引"】
    row_indices = np.arange(num_query)[:, None]  # 形状：[n_query, 1]
    # 获取每个查询前topk结果的相关性
    topk_relevance = relevance_matrix[row_indices, topk_indices]  # 形状：[n_query, topk]
    return topk_relevance

# 计算topk的相关性矩阵【各指标评估前提】【减少一次性内存消耗版本】
def calc_topk_relevance1(query_hashs, query_labels, retrieval_hashs, retrieval_labels, topk=None, d_type="hamming", batch_size=128):
    """
    分批计算topk相关性矩阵，避免一次性计算大矩阵
    Args:
        batch_size: 每次处理的查询样本数
    """
    num_query = query_hashs.shape[0]
    num_retrieval = retrieval_hashs.shape[0]

    if topk is None or topk > num_retrieval:
        topk = num_retrieval
        print(f"topk调整为：{topk}")

    # 预计算检索集的标签矩阵（可以复用）
    retrieval_labels_t = retrieval_labels.T  # [C, N_retrieval]

    # 分批处理
    all_topk_relevance = []

    for i in tqdm(range(0, num_query, batch_size)):
        end = min(i + batch_size, num_query)
        batch_query_hashs = query_hashs[i:end]
        batch_query_labels = query_labels[i:end]

        # 计算当前批次的距离矩阵 [batch_size, N_retrieval]
        distance_matrix = calc_distance(
            batch_query_hashs, retrieval_hashs, d_type=d_type
        )

        # 获取前topk索引 [batch_size, topk]
        topk_indices = np.argsort(distance_matrix, axis=1)[:, :topk]

        # 批量计算相关性
        batch_relevance = (batch_query_labels @ retrieval_labels_t > 0).astype(np.float32)

        # 提取topk相关性
        row_indices = np.arange(end - i)[:, None]
        batch_topk_relevance = batch_relevance[row_indices, topk_indices]

        all_topk_relevance.append(batch_topk_relevance)

    # 拼接所有批次结果
    ranked_relevance = np.vstack(all_topk_relevance)
    return ranked_relevance

# 计算P@topk
def calc_precision_topk(topk_relevance, topk=None):
    """
    计算 P@K，可以输入单个数字或数组，支持 topk=None 表示全量

    Args:
        topk_relevance: [N_query, max_k]，每行是一个查询的前 max_k 相关性 (0/1)
        topk: int 或 list/array 或 None，None 表示全量

    Returns:
        list: 每个 k 的 P@k
    """
    topk_relevance = np.asarray(topk_relevance)
    n_query, max_k = topk_relevance.shape

    # 统一 topk 为列表
    if topk is None or np.isscalar(topk):
        topk = [topk]
    else:
        topk = list(topk)

    precisions = []
    for k in topk:
        if k is None:  # 全量
            k = max_k
        if k > max_k:
            k = max_k
            print("k大于max_k，调整为max_k：", k)
        # 每行前 k 个相关性求平均
        p = np.mean(np.sum(topk_relevance[:, :k], axis=1) / k)
        precisions.append(p)
    return precisions


# 计算R@topk【注意，当涉及召回率时，必须给出完整的相关性矩阵，因为需要知道 query 在整个检索集的相关样本总数】
def calc_recall_topk(full_relevance, topk=None):
    """
    计算 R@K，可以输入单个数字或数组，支持 topk=None 表示全量

    Args:
        full_relevance: [N_query, N_retrieval] 必须包含完整检索集（不能截断），每行是整个检索集针对一个查询的相关性 (0/1)
        topk: int 或 list/array 或 None，None 表示全量

    Returns:
        list: 每个 k 的 R@k
    """
    full_relevance = np.asarray(full_relevance)
    n_query, max_k = full_relevance.shape

    # 每个查询的相关样本总数
    total_relevant_per_query = np.sum(full_relevance, axis=1)
    total_relevant_per_query = np.maximum(total_relevant_per_query, 1e-8)  # 防止除0

    # 统一 topk 为列表
    if topk is None or np.isscalar(topk):
        topk = [topk]
    else:
        topk = list(topk)

    recalls = []
    for k in topk:
        if k is None:  # 全量
            k = max_k
        if k > max_k:
            k = max_k
            print("k大于max_k，调整为max_k：", k)
        # 每行前 k 个相关性求和 / 总相关样本数
        r = np.mean(np.sum(full_relevance[:, :k], axis=1) / total_relevant_per_query)
        recalls.append(r)
    return recalls


# 计算PR曲线【返回所有P@topk、R@topk】
def calc_pr_all(full_relevance):
    """
    计算 PR 曲线 (precision 和 recall 列表)

    Args:
        full_relevance: [N_query, N_retrieval] 必须包含完整检索集（不能截断），每行是整个检索集针对一个查询的相关性 (0/1)

    Returns:
        precision_curve: [max_k]，平均每个位置的 Precision
        recall_curve: [max_k]，平均每个位置的 Recall
    """
    full_relevance = np.asarray(full_relevance)
    n_query, max_k = full_relevance.shape

    # 每个查询的相关样本总数
    total_relevant_per_query = np.sum(full_relevance, axis=1)
    total_relevant_per_query = np.maximum(total_relevant_per_query, 1e-8)  # 避免除0

    # 累积相关样本数量
    cum_hits = np.cumsum(full_relevance, axis=1)  # [n_query, max_k]

    # Precision@k = 累积相关数 / 当前排名k
    ranks = np.arange(1, max_k + 1)
    precision_curve = cum_hits / ranks  # 广播除法 [n_query, max_k]

    # Recall@k = 累积相关数 / 总相关样本数
    recall_curve = cum_hits / total_relevant_per_query[:, None]

    # 平均每个位置
    precision_curve = np.mean(precision_curve, axis=0)
    recall_curve = np.mean(recall_curve, axis=0)
    # precision_curve = [P@1, P@2, ..., P@max_k]
    # recall_curve    = [R@1, R@2, ..., R@max_k]
    return precision_curve, recall_curve


# 计算PR曲线【给定R返回P】
def calc_pr_curve(full_relevance, recall_points=None):
    """
    计算固定召回率点的平均 Precision

    参数:
        full_relevance: [N_query, N_retrieval] 必须包含完整检索集（不能截断），每行是整个检索集针对一个查询的相关性 (0/1)
        recall_points: list 或 np.ndarray，可选，固定召回率点，如 np.linspace(0.1, 1.0, 10)

    返回:
        precision_points: np.ndarray, 对应 recall 点的平均精度
        recall_points: np.ndarray, 固定召回率点
    """
    num_query = full_relevance.shape[0]
    topk = full_relevance.shape[1]

    if recall_points is None:
        recall_points = np.linspace(0.1, 1.0, 10)  # 默认 0.1,0.2,...,1.0

    precision_accum = np.zeros_like(recall_points, dtype=np.float32)

    # # 遍历每个查询
    for i in range(num_query):
        relevance = full_relevance[i]
        total_relevant = np.sum(relevance)
        if total_relevant == 0:
            continue  # 无相关样本，该查询跳过

        # 累计相关数
        cum_rel = np.cumsum(relevance)
        # 每个位置的 recall 和 precision
        recall = cum_rel / total_relevant
        precision = cum_rel / (np.arange(topk) + 1)

        # 遍历每个给定recall
        for j, r in enumerate(recall_points):
            # 在求出的数组中找出第一个 满足给定recall 的位置，拿到这个位置的precision
            idx = np.searchsorted(recall, r, side='left')
            if idx >= topk:  # 超出当前查询最大 recall
                idx = topk - 1
            precision_accum[j] += precision[idx] # 累积不同查询在给定recall的 precision

    # 平均 precision
    precision_points = precision_accum / num_query
    return precision_points, recall_points

# 计算mAP@topk
def calc_hamming_radius_pr(query_hashs, query_labels, retrieval_hashs, retrieval_labels, radius_list=None, batch_size=128):
    """
    Compute Hash Lookup PR by sweeping Hamming radius.

    For each query and radius r, returned samples are those with
    Hamming distance <= r. Precision is set to 0 when no sample is returned.
    """
    if query_hashs.shape[1] != retrieval_hashs.shape[1]:
        raise ValueError("query_hashs and retrieval_hashs must have the same hash bit length.")

    hash_bits = query_hashs.shape[1]
    if radius_list is None:
        radius_list = np.arange(hash_bits + 1, dtype=np.int32)
    else:
        radius_list = np.asarray(radius_list, dtype=np.int32)

    if radius_list.size == 0:
        raise ValueError("radius_list must not be empty.")
    if np.any(radius_list < 0) or np.any(radius_list > hash_bits):
        raise ValueError(f"radius_list must be in [0, {hash_bits}].")

    num_query = query_hashs.shape[0]
    retrieval_labels_t = retrieval_labels.T
    precision_sum = np.zeros(radius_list.shape[0], dtype=np.float64)
    recall_sum = np.zeros(radius_list.shape[0], dtype=np.float64)

    # 分批计算距离矩阵，避免一次性构造 [N_query, N_retrieval] 占用过多内存。
    for start in tqdm(range(0, num_query, batch_size)):
        end = min(start + batch_size, num_query)
        batch_query_hashs = query_hashs[start:end]
        batch_query_labels = query_labels[start:end]

        distance_matrix = calc_distance(batch_query_hashs, retrieval_hashs, d_type="hamming")
        relevance_matrix = (batch_query_labels @ retrieval_labels_t > 0)
        total_relevant = np.sum(relevance_matrix, axis=1).astype(np.float64)

        for idx, radius in enumerate(radius_list):
            retrieved_matrix = distance_matrix <= radius
            retrieved_count = np.sum(retrieved_matrix, axis=1).astype(np.float64)
            relevant_retrieved = np.sum(retrieved_matrix & relevance_matrix, axis=1).astype(np.float64)

            precision = np.divide(
                relevant_retrieved,
                retrieved_count,
                out=np.zeros_like(relevant_retrieved, dtype=np.float64),
                where=retrieved_count > 0,
            )
            recall = np.divide(
                relevant_retrieved,
                total_relevant,
                out=np.zeros_like(relevant_retrieved, dtype=np.float64),
                where=total_relevant > 0,
            )

            precision_sum[idx] += np.sum(precision)
            recall_sum[idx] += np.sum(recall)

    precision_curve = precision_sum / num_query
    recall_curve = recall_sum / num_query
    return precision_curve, recall_curve, radius_list


def calc_map_topk(topk_relevance, topk=None):
    """
    计算 mAP@K，可以输入单个数字或数组，支持 topk=None 表示全量

    Args:
        topk_relevance: [N_query, max_k]，每行是一个查询的前 max_k 相关性 (0/1)
        topk: int 或 list/array 或 None，None 表示全量

    Returns:
        list: 每个 k 的 mAP@k
    """
    topk_relevance = np.asarray(topk_relevance)
    n_query, max_k = topk_relevance.shape

    # 统一 topk 为列表
    if topk is None or np.isscalar(topk):
        topk = [topk]
    else:
        topk = list(topk)

    maps = []
    for k in topk:
        if k is None:  # 全量
            k = max_k
        if k > max_k:
            k = max_k
            print("k大于max_k，调整为max_k：", k)

        total_ap = np.float64(0.0)
        for i in range(n_query):
            relevance = topk_relevance[i, :k]
            # 分母按 min(K, M_i) 计算，其中 M_i 是完整检索集中的相关样本数。
            total_relevant = np.sum(topk_relevance[i])
            denominator = min(k, total_relevant)
            if denominator == 0:
                continue
            # 命中位置（从1开始计数）# 找到相关样本的位置（排名）
            hit_positions = np.where(relevance == 1)[0] + 1
            # 计算每个相关样本命中位置上的精度。
            ideal_ranks = np.arange(1, len(hit_positions) + 1, dtype=np.float64)
            precisions = ideal_ranks / hit_positions.astype(np.float64, copy=False)
            ap = np.sum(precisions, dtype=np.float64) / np.float64(denominator)
            total_ap += ap
        # 计算mAP
        maps.append(total_ap / np.float64(n_query))
    return maps


# 评估模型P@topk、R@topk、mAP@topk、PR曲线
def evaluate_metric(eval_source, map_klist=None, precision_klist=None, recall_klist=None, pr_rlist=None, d_type="hamming",):
    # 根据类型决定如何获取 eval_data【文件路径or数据字典】
    if isinstance(eval_source, str):
        eval_data = load_eval_data(eval_source)
    else:
        eval_data = eval_source
    results = {}
    q_i, q_t, q_l = eval_data["q_i"], eval_data["q_t"], eval_data["q_l"]
    r_i, r_t, r_l = eval_data["r_i"], eval_data["r_t"], eval_data["r_l"]
    # 评估数据集的基本信息
    results["query_num"] = q_i.shape[0]
    results["relevance_num"] = r_i.shape[0]
    results["hash_bits"] = q_i.shape[1]
    results["label_dim"] = q_l.shape[1]
    is_binary = bool(eval_data.get("meta", {}).get("binary", False))
    if "meta" in eval_data and "binary" in eval_data["meta"]:
        results["type"] = "hash" if is_binary else "real"
    results["d_type"] = d_type
    # i 2 t
    topk_relevance1 = calc_topk_relevance1(q_i, q_l, r_t, r_l, topk=None, d_type=d_type) # 返回整个相关性矩阵用于后续计算 [query_num, retrieval_num]
    precision1 = calc_precision_topk(topk_relevance1, precision_klist)
    recall1 = calc_recall_topk(topk_relevance1, recall_klist)
    p_curve1,r_curve = calc_pr_curve(topk_relevance1, pr_rlist)
    results['mAP_i2t'] = calc_map_topk(topk_relevance1, map_klist)
    # # 方法等效可验证
    # map_i2t = calculate_map(q_i, q_l, r_t, r_l, topk=None, d_type=d_type)
    # print("mAP_i2t:", map_i2t)
    # t 2 i
    topk_relevance2 = calc_topk_relevance1(q_t, q_l, r_i, r_l, topk=None, d_type=d_type)
    precision2 = calc_precision_topk(topk_relevance2, precision_klist)
    recall2 = calc_recall_topk(topk_relevance2, recall_klist)
    p_curve2,r_curve = calc_pr_curve(topk_relevance2, pr_rlist)
    results['mAP_t2i'] = calc_map_topk(topk_relevance2, map_klist)
    # # 方法等效可验证
    # map_t2i = calculate_map(q_t, q_l, r_i, r_l, topk=None, d_type=d_type)
    # print("mAP_t2i:", map_t2i)
    # average
    results["precision"] = [(p1 + p2) / 2 for p1, p2 in zip(precision1, precision2)]
    results["recall"] = [(r1 + r2) / 2 for r1, r2 in zip(recall1, recall2)]
    p_curve = (p_curve1 + p_curve2) / 2
    results["pr_curve"] = (p_curve, r_curve)

    if d_type == "hamming" and is_binary:
        radius_p1, radius_r1, radius_list = calc_hamming_radius_pr(q_i, q_l, r_t, r_l)
        radius_p2, radius_r2, _ = calc_hamming_radius_pr(q_t, q_l, r_i, r_l, radius_list=radius_list)
        results["hamming_radius_pr"] = {
            "radius": radius_list,
            "precision_i2t": radius_p1,
            "recall_i2t": radius_r1,
            "precision_t2i": radius_p2,
            "recall_t2i": radius_r2,
            "precision": (radius_p1 + radius_p2) / 2,
            "recall": (radius_r1 + radius_r2) / 2,
        }
    return results


# 保存评估结果到excel中
def save_eval_excel(results,save_path,map_klist=None,precision_klist=None,recall_klist=None):
    """
    将 evaluate_metric 的结果保存为 Excel（三张表）
    - summary      : 全量指标（ALL）
    - topk_metrics : TopK 指标（以 k 为行，缺失补 NaN）
    - pr_curve     : PR 曲线

    参数:
        results: evaluate_metric 返回的 dict
        save_path: xlsx 保存路径
        map_klist / precision_klist / recall_klist: 对应的 k 列表
    """

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # ==========================================================
    # 1️⃣ summary 表（ALL 指标，只存标量）
    # ==========================================================
    summary_data = {
        "query_num": results["query_num"],
        "retrieval_num": results["relevance_num"],
        "hash_bits": results["hash_bits"],
        "label_dim": results["label_dim"],
        "type": results["type"] if "type" in results else "",
        "d_type": results["d_type"],
    }

    df_summary = pd.DataFrame([summary_data])

    # ==========================================================
    # 2️⃣ topk_metrics 表（以 k 为基准，取并集）【当k不全为none时才会构建这张表】
    # ==========================================================
    map_klist = map_klist or [None]
    precision_klist = precision_klist or [None]
    recall_klist = recall_klist or [None]

    # 所有出现过的 k（并集）
    all_k_set = set(map_klist) | set(precision_klist) | set(recall_klist)
    # 把 None 去掉，排序数字
    all_k = sorted(k for k in all_k_set if k is not None)
    # 如果集合里有 None，则放到最后
    if None in all_k_set:
        all_k.append(None)

    rows = []
    for k in all_k:
        row = {"k": k}

        # mAP
        if k in map_klist:
            idx = map_klist.index(k)
            row["mAP_i2t"] = results["mAP_i2t"][idx]
            row["mAP_t2i"] = results["mAP_t2i"][idx]
            row["mAP_avg"] = (row["mAP_i2t"] + row["mAP_t2i"]) / 2
        else:
            row["mAP_i2t"] = np.nan
            row["mAP_t2i"] = np.nan
            row["mAP_avg"] = np.nan

        # Precision / Recall（平均）
        row["precision"] = (
            results["precision"][precision_klist.index(k)]
            if k in precision_klist else np.nan
        )
        row["recall"] = (
            results["recall"][recall_klist.index(k)]
            if k in recall_klist else np.nan
        )

        rows.append(row)

    df_topk = pd.DataFrame(rows)

    # ==========================================================
    # 3️⃣ PR 曲线表
    # ==========================================================
    p_curve, r_curve = results["pr_curve"]
    df_pr = pd.DataFrame({
        "recall": r_curve,
        "precision": p_curve
    })

    radius_pr = results.get("hamming_radius_pr")
    if radius_pr is not None:
        df_radius_pr = pd.DataFrame({
            "radius": radius_pr["radius"],
            "recall": radius_pr["recall"],
            "precision": radius_pr["precision"],
            "recall_i2t": radius_pr["recall_i2t"],
            "precision_i2t": radius_pr["precision_i2t"],
            "recall_t2i": radius_pr["recall_t2i"],
            "precision_t2i": radius_pr["precision_t2i"],
        })

    # ==========================================================
    # 4️⃣ 写入 Excel（三张表）
    # ==========================================================
    with pd.ExcelWriter(save_path, engine="openpyxl") as writer:
        df_summary.to_excel(writer, sheet_name="summary", index=False)
        df_topk.to_excel(writer, sheet_name="topk_metrics", index=False)
        df_pr.to_excel(writer, sheet_name="pr_curve", index=False)
        if radius_pr is not None:
            df_radius_pr.to_excel(writer, sheet_name="hamming_radius_pr", index=False)

    print(f"[OK] 详细评估结果已保存到: {save_path}")



if __name__ == '__main__':

    q_i = np.array([[1, 0],
                    [0, 1]])
    q_t = np.array([[1, 0],
                    [0, 1]])
    q_l = np.array([[1],
                    [1]])
    r_i = np.array([[1, 0],
                    [1, 1],
                    [0, 0]])
    r_t = np.array([[1, 0],
                    [1, 1],
                    [0, 0]])
    r_l = np.array([[1],
                    [0],
                    [0]])
    eval_data = {"q_i": q_i, "q_t": q_t, "q_l": q_l, "r_i": r_i, "r_t": r_t, "r_l": r_l, "meta":{"binary":True}}
    results = evaluate_metric(eval_data,map_klist=None,precision_klist=None,recall_klist=None,pr_rlist=None,d_type="hamming")
    print(results)

    # / usr / local / bin / python3 / root / CMR_BASE / evaluation_metric.py
    # 0.6666666666666666
    # 0.6666666666666666[np.float32(0.33333334)][np.float32(1.0)](
    #     array([0.5, 0.6666667, 0.6666667, 0.6666667, 0.6666667, 0.6666667,
    #            0.6666667, 0.6666667, 0.6666667, 0.6666667, 0.6666667],
    #           dtype=float32), array([0., 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.]))

    print(to_binary(np.array([-1, 0.5, 4])))
    map_i2t = calculate_map(q_i, q_l, r_t, r_l, topk=None, d_type="hamming")
    print(map_i2t)

    # [0 1 1]
    # 0.6666666666666666
