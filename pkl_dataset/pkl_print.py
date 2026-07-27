import pickle  # 导入pickle模块，用于加载序列化数据
import pprint  # 导入美观打印模块，可以自动截断长数据并添加省略号
# 打开数据集文件
import numpy as np


BYTE_BIT_COUNTS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)


def count_related_samples(label_matrix):
    """统计每个样本与多少其它样本共享至少一个标签。"""
    labels_bool = label_matrix.astype(bool)
    sample_num, class_num = labels_bool.shape
    word_num = (sample_num + 63) // 64
    bit_masks = np.left_shift(np.uint64(1), np.arange(64, dtype=np.uint64))

    # 每个类别对应一个样本集合 bitset，避免构造 N x N 相关矩阵。
    class_bitsets = np.zeros((class_num, word_num), dtype=np.uint64)
    for class_idx in range(class_num):
        sample_idxs = np.flatnonzero(labels_bool[:, class_idx])
        word_idxs = sample_idxs // 64
        bit_idxs = sample_idxs % 64
        np.bitwise_or.at(class_bitsets[class_idx], word_idxs, bit_masks[bit_idxs])

    unique_labels, inverse = np.unique(labels_bool.astype(np.uint8), axis=0, return_inverse=True)
    related_count_by_pattern = np.zeros(len(unique_labels), dtype=np.int64)

    for pattern_idx, label_pattern in enumerate(unique_labels):
        class_idxs = np.flatnonzero(label_pattern)
        if len(class_idxs) == 0:
            continue
        related_bits = np.bitwise_or.reduce(class_bitsets[class_idxs], axis=0)
        related_count_by_pattern[pattern_idx] = BYTE_BIT_COUNTS[related_bits.view(np.uint8)].sum()

    related_with_self = related_count_by_pattern[inverse]
    related_without_self = np.maximum(related_with_self - 1, 0)
    return related_with_self, related_without_self


path = "mirflickr25k.pkl"
# path = "nuswide.pkl"
path = "coco2017.pkl"
with open(path, "rb") as f:  # 二进制读模式
    data = pickle.load(f)  # 加载数据

print("=" * 60)
print(f"数据类型: {type(data)}")  # 显示是字典、列表等


# 创建pprint对象，设置参数
pp = pprint.PrettyPrinter(
    indent=2,           # 缩进2个空格
    width=80,           # 每行最大宽度80字符
    depth=1,            # 最大嵌套深度1层（超过会显示...）
    compact=True,       # 紧凑模式
    sort_dicts=False    # 不排序字典键（保持原始顺序）
)

# 打印数据 - pprint会自动处理长数据，添加省略号
print("=" * 10 + "使用pprint美观打印（会自动添加省略号）:" + "=" * 10)
pp.pprint(data)  # 这是关键！会自动截断过长的列表/字典
# 字典
print("data.keys()",data.keys())
print("indexs.length",len(data["indexs"]))
print("captions.length",len(data["captions"]))
print("labels.length",len(data["labels"]))
print(data["labels"][0].shape)
# 打印具体内容
print("=" * 10 + "打印具体内容" + "=" * 10)
print(data["indexs"][6:8])
print(data["captions"][6:8])
data["labels"] = [arr.astype(np.int8) for arr in data["labels"]]
print(data["labels"][6:8])

print(data["captions"][0])


# 方法1：利用已有的int8类型标签直接求和
avg_ones = np.mean([arr.sum() for arr in data["labels"]])
print(f"每个样本平均有 {avg_ones:.4f} 个1（标签）")

# 方法2：更高效的做法（避免列表推导，直接矩阵化）
# 如果所有标签向量长度一致，可以拼接成矩阵再计算
label_matrix = np.vstack(data["labels"])  # shape: (num_samples, num_classes)
avg_ones_v2 = label_matrix.sum(axis=1).mean()
print(f"每个样本平均有 {avg_ones_v2:.4f} 个1（标签）")

# 额外统计信息（通常也很有用）
label_sums = label_matrix.sum(axis=1)
print(f"最小1个数: {label_sums.min()}")
print(f"最大1个数: {label_sums.max()}")
print(f"中位数1个数: {np.median(label_sums):.1f}")
print(f"1个数的分布:")
for k in range(int(label_sums.min()), int(label_sums.max())+1):
    count = (label_sums == k).sum()
    if count > 0:
        print(f"  {k}个标签: {count}个样本 ({100*count/len(label_sums):.2f}%)")

# 每个类别被标注为1的次数（类别频率）
class_freq = label_matrix.sum(axis=0)
print(f"\n每个类别的平均正样本数: {class_freq.mean():.2f}")
print(f"最少正样本的类别: {class_freq.min():.0f}个正样本")
print(f"最多正样本的类别: {class_freq.max():.0f}个正样本")

# 计算每个样本的标签数量（有多少个1）
labels_array = np.array([arr.astype(np.int8) for arr in data["labels"]])
ones_per_sample = np.sum(labels_array, axis=1)  # 每个样本的1的个数

print("=" * 60)
print("标签统计信息:")
print(f"总样本数: {len(ones_per_sample)}")
print(f"总标签类别数: {labels_array.shape[1]}")
print(f"每个样本平均标签数: {np.mean(ones_per_sample):.2f}")
print(f"标签数标准差: {np.std(ones_per_sample):.2f}")
print(f"最少标签数: {np.min(ones_per_sample)}")
print(f"最多标签数: {np.max(ones_per_sample)}")
print(f"中位数标签数: {np.median(ones_per_sample):.1f}")

# 可选：查看标签分布情况
unique, counts = np.unique(ones_per_sample, return_counts=True)
print("\n标签数量分布（前10个）:")
for u, c in zip(unique[:10], counts[:10]):
    print(f"  {u}个标签: {c}个样本")

related_with_self, related_without_self = count_related_samples(labels_array)
print("\n相关样本统计（两个样本共享至少一个标签即认为相关）:")
print(f"每个样本平均相关样本数（不含自身）: {related_without_self.mean():.2f}")
print(f"每个样本平均相关样本数（含自身）: {related_with_self.mean():.2f}")
print(f"相关样本数标准差（不含自身）: {related_without_self.std():.2f}")
print(f"最少相关样本数（不含自身）: {related_without_self.min()}")
print(f"最多相关样本数（不含自身）: {related_without_self.max()}")
print(f"中位数相关样本数（不含自身）: {np.median(related_without_self):.1f}")
print(f"平均相关比例（不含自身）: {100 * related_without_self.mean() / max(len(labels_array) - 1, 1):.2f}%")
