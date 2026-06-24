import math
import sys
import time
import unicodedata

import torch
import torch.nn as nn

sys.stdout.reconfigure(encoding="utf-8")
torch.set_printoptions(precision=6, sci_mode=False)

# 固定单线程，让不同 C 的耗时对比更稳定。
torch.set_num_threads(1)


INPUT_DIM = 10
HIDDEN_DIM = 10
TRAIN_NUM = 10
PRED_THRESHOLD = 0.5
MAX_EPOCHS = 5000
MILESTONES = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
WATCH_EPOCHS = {0, 1, 2, 10, 100, 1000, 5000}
TABLE_WIDTH = 128

# 两组都先用 lr=1，方便直接看 C 变大本身带来的变化。
LR_BY_C = {
    10: 1.0,
    1000: 1.0,
}


class Net10_10_C(nn.Module):
    """项目 MLPLayer 的极简版：10 -> ReLU(10) -> C。"""

    def __init__(self, class_dim, use_sigmoid=False):
        super().__init__()
        self.fc1 = nn.Linear(INPUT_DIM, HIDDEN_DIM)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(HIDDEN_DIM, class_dim)
        self.use_sigmoid = use_sigmoid

    def forward(self, x):
        h = self.relu(self.fc1(x))
        out = self.fc2(h)
        if self.use_sigmoid:
            out = torch.sigmoid(out)
        return out


def build_model(class_dim, use_sigmoid):
    """固定模型初始化；nn.Linear 默认就是 Kaiming uniform 风格初始化。"""
    torch.manual_seed(0)
    return Net10_10_C(class_dim, use_sigmoid=use_sigmoid)


def make_dataset(class_dim, positives_per_sample):
    """造 10 条随机样本，标签只按“每条有 k 个 1”生成。

    第 i 条样本的正标签从 i * k 开始连续放 k 个 1，超过 C 就取模。
    这样没有教师模型，也没有额外隐藏规则；只服务当前这个小实验。
    """
    if not 1 <= positives_per_sample <= class_dim:
        raise ValueError("positives_per_sample 必须在 [1, class_dim] 内")

    generator = torch.Generator().manual_seed(123)
    x = torch.randn(TRAIN_NUM, INPUT_DIM, generator=generator)

    target = torch.zeros(TRAIN_NUM, class_dim)
    offset = torch.arange(positives_per_sample)
    for sample_idx in range(TRAIN_NUM):
        pos_index = (sample_idx * positives_per_sample + offset) % class_dim
        target[sample_idx, pos_index] = 1.0

    return x, target


def get_lr(class_dim):
    if class_dim not in LR_BY_C:
        raise ValueError(f"未配置 C={class_dim} 的学习率")
    return LR_BY_C[class_dim]


def mse_mean(pred, target):
    """对 batch 和 C 两个维度一起取 mean，观察维度变大时的训练变化。"""
    return ((pred - target) ** 2).mean()


def display_width(text):
    width = 0
    for char in str(text):
        width += 2 if unicodedata.east_asian_width(char) in ("F", "W") else 1
    return width


def pad_cell(value, width, align="right"):
    text = str(value)
    padding = max(width - display_width(text), 0)
    if align == "left":
        return text + " " * padding
    return " " * padding + text


def print_row(values, widths, aligns=None):
    if aligns is None:
        aligns = ["right"] * len(values)
    cells = [pad_cell(value, width, align) for value, width, align in zip(values, widths, aligns)]
    print(" ".join(cells))


def format_loss(value):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "发散"
    return f"{value:.6f}"


def format_number(value, digits=4, none_text="无0标签"):
    if value is None:
        return none_text
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "发散"
    return f"{value:.{digits}f}"


def format_percent(value):
    if value is None:
        return "无0标签"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "发散"
    return f"{value * 100:7.2f}"


def format_sci(value):
    if value is None:
        return "不适用"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "发散"
    return f"{value:.2e}"


def preview_values(tensor, max_items=8):
    values = tensor.detach().cpu().flatten()[:max_items].tolist()
    return "[" + ", ".join(f"{v:.3f}" for v in values) + "]"


def preview_indices(indices, max_items=10):
    items = indices.detach().cpu().flatten()[:max_items].tolist()
    suffix = "" if indices.numel() <= max_items else "..."
    return str(items) + suffix


def calc_metrics(pred, target):
    """几个直观指标：逐位、整条、真实 1 是否过阈值、模型整体预测了多少个 1。"""
    pred_label = (pred >= PRED_THRESHOLD).float()
    correct = pred_label.eq(target)
    pos_mask = target == 1
    neg_mask = target == 0

    pos_total = pos_mask.sum().item()
    neg_total = neg_mask.sum().item()
    pos_correct = (pred_label[pos_mask] == 1).sum().item() if pos_total > 0 else 0

    return {
        "bit_acc": correct.float().mean().item(),
        "sample_acc": correct.all(dim=1).float().mean().item(),
        "pos_acc": pos_correct / pos_total if pos_total else None,
        "pred_one_rate": pred_label.mean().item(),
        "pos_mean": pred[pos_mask].mean().item() if pos_total > 0 else None,
        "neg_mean": pred[neg_mask].mean().item() if neg_total > 0 else None,
    }


def evaluate(model, x, target):
    model.eval()
    with torch.no_grad():
        pred = model(x)
        loss = mse_mean(pred, target).item()
        metrics = calc_metrics(pred, target)
    model.train()
    return pred, loss, metrics


def calc_grad_stats(model, x, target):
    """只观察当前梯度大小，不更新参数。"""
    model.zero_grad(set_to_none=True)
    pred = model(x)
    loss = mse_mean(pred, target)
    loss.backward()
    stats = {
        "fc1_grad": model.fc1.weight.grad.detach().abs().mean().item(),
        "fc2_grad": model.fc2.weight.grad.detach().abs().mean().item(),
    }
    model.zero_grad(set_to_none=True)
    return stats


def make_sample_watch(epoch, pred, target, sample_idx=0):
    pred0 = pred[sample_idx]
    target0 = target[sample_idx]
    pos_index = torch.where(target0 == 1)[0]
    neg_index = torch.where(target0 == 0)[0]
    top_count = min(max(int(target0.sum().item()), 1), 10)
    top_value, top_index = torch.topk(pred0, k=top_count)

    pos_mean = pred0[pos_index].mean().item() if pos_index.numel() > 0 else None
    neg_mean = pred0[neg_index].mean().item() if neg_index.numel() > 0 else None
    return {
        "epoch": epoch,
        "target_pos": preview_indices(pos_index),
        "top_index": preview_indices(top_index),
        "top_value": preview_values(top_value),
        "pos_mean": pos_mean,
        "neg_mean": neg_mean,
    }


def train_one_setting(class_dim, positives_per_sample, use_sigmoid):
    train_x, train_target = make_dataset(class_dim, positives_per_sample)
    model = build_model(class_dim, use_sigmoid)
    optimizer = torch.optim.SGD(model.parameters(), lr=get_lr(class_dim))

    records = []
    watches = []
    train_elapsed = 0.0

    for epoch in range(MAX_EPOCHS + 1):
        if epoch in MILESTONES:
            pred, loss, metrics = evaluate(model, train_x, train_target)
            grad_stats = calc_grad_stats(model, train_x, train_target)
            records.append((epoch, loss, metrics, grad_stats))
            if epoch in WATCH_EPOCHS:
                watches.append(make_sample_watch(epoch, pred, train_target, sample_idx=0))

        if epoch == MAX_EPOCHS:
            break

        start_time = time.perf_counter()
        optimizer.zero_grad()
        loss = mse_mean(model(train_x), train_target)
        loss.backward()
        optimizer.step()
        train_elapsed += time.perf_counter() - start_time

    return records, watches, train_elapsed


def print_fixed_sample_preview():
    x, _target = make_dataset(10, 1)
    print(f"固定随机样本预览：x[0] = {preview_values(x[0], max_items=10)}")


def print_target_preview(class_dim, positives_per_sample):
    _x, target = make_dataset(class_dim, positives_per_sample)
    print(f"样本0真实为1的位置（最多10个）：{preview_indices(torch.where(target[0] == 1)[0])}")


def print_setting_header(class_dim, positives_per_sample, use_sigmoid):
    model_name = "10-ReLU-10-C + Sigmoid" if use_sigmoid else "10-ReLU-10-C"
    density = positives_per_sample / class_dim
    lr = get_lr(class_dim)
    print("\n" + "=" * TABLE_WIDTH)
    print(
        f"模型：{model_name} | C={class_dim} | 每样本 {positives_per_sample} 个 1 "
        f"| 标签密度={density:.2%} | loss=MSE mean | lr={lr:g} | 样本数={TRAIN_NUM}"
    )
    print("=" * TABLE_WIDTH)
    print(f"口径：固定用 {PRED_THRESHOLD:g} 阈值判断 0/1；不使用选 k。")
    print_target_preview(class_dim, positives_per_sample)
    print_row(
        ["epoch", "loss", "逐位准确率%", "整条全对%", "真实1判对%", "预测为1比例%", "真实1均值", "真实0均值", "10->10梯度", "10->C梯度"],
        [6, 10, 13, 12, 12, 14, 12, 12, 12, 12],
    )


def print_records(records):
    for epoch, loss, metrics, grad_stats in records:
        print_row(
            [
                epoch,
                format_loss(loss),
                format_percent(metrics["bit_acc"]),
                format_percent(metrics["sample_acc"]),
                format_percent(metrics["pos_acc"]),
                format_percent(metrics["pred_one_rate"]),
                format_number(metrics["pos_mean"]),
                format_number(metrics["neg_mean"]),
                format_sci(grad_stats["fc1_grad"]),
                format_sci(grad_stats["fc2_grad"]),
            ],
            [6, 10, 13, 12, 12, 14, 12, 12, 12, 12],
        )


def print_watches(watches):
    print("\n样本监控：只看第 0 条；top 位置只用于观察输出，不参与准确率计算。")
    widths = [6, 24, 30, 68, 12, 12]
    print_row(["epoch", "真实为1的位置", "当前分数最高的位置", "这些位置的输出值", "真实1均值", "真实0均值"], widths)
    for item in watches:
        print_row(
            [
                item["epoch"],
                item["target_pos"],
                item["top_index"],
                item["top_value"],
                format_number(item["pos_mean"]),
                format_number(item["neg_mean"]),
            ],
            widths,
        )


def run_group(group_name, settings, use_sigmoid):
    print("\n" + "#" * TABLE_WIDTH)
    print(group_name)
    print("#" * TABLE_WIDTH)

    summary = []
    for class_dim, positives_per_sample in settings:
        print_setting_header(class_dim, positives_per_sample, use_sigmoid)
        records, watches, elapsed = train_one_setting(class_dim, positives_per_sample, use_sigmoid)
        print_records(records)
        print_watches(watches)

        final_loss, final_metrics = records[-1][1], records[-1][2]
        summary.append((class_dim, positives_per_sample, use_sigmoid, elapsed, final_loss, final_metrics))
        print(f"\n训练耗时：{elapsed:.4f}s")

    return summary


def find_summary_row(summary, class_dim, positives_per_sample, use_sigmoid):
    for row in summary:
        row_class_dim, row_positives, row_sigmoid, *_ = row
        if row_class_dim == class_dim and row_positives == positives_per_sample and row_sigmoid == use_sigmoid:
            return row
    raise ValueError("找不到对应实验结果")


def make_hint(metrics):
    values = [v for v in metrics.values() if isinstance(v, float)]
    if any(math.isnan(v) or math.isinf(v) for v in values):
        return "数值发散"
    if metrics["sample_acc"] >= 0.999:
        return "整条已全对"
    if metrics["pos_acc"] is not None and metrics["pos_acc"] < 0.5 and metrics["pos_mean"] < PRED_THRESHOLD:
        return "真实1还没抬过0.5"
    if metrics["pred_one_rate"] > 0.8:
        return "预测1偏多"
    if metrics["pred_one_rate"] < 0.01 and metrics["pos_acc"] == 0:
        return "几乎全判0"
    return "还在拟合"


def print_basic_summary_table(title, rows):
    print("\n" + "=" * TABLE_WIDTH)
    print(title)
    print("=" * TABLE_WIDTH)
    widths = [6, 12, 10, 8, 9, 10, 13, 12, 12, 14, 14]
    print_row(
        ["C", "每样本1个数", "标签密度", "lr", "耗时s", "loss", "逐位准确率%", "整条全对%", "真实1判对%", "预测为1比例%", "一句话判断"],
        widths,
    )

    for class_dim, positives_per_sample, _use_sigmoid, elapsed, loss, metrics in rows:
        print_row(
            [
                class_dim,
                positives_per_sample,
                f"{positives_per_sample / class_dim:.1%}",
                f"{get_lr(class_dim):g}",
                f"{elapsed:.4f}",
                format_loss(loss),
                format_percent(metrics["bit_acc"]),
                format_percent(metrics["sample_acc"]),
                format_percent(metrics["pos_acc"]),
                format_percent(metrics["pred_one_rate"]),
                make_hint(metrics),
            ],
            widths,
        )


def print_sigmoid_compare_table(summary):
    print("\n" + "=" * TABLE_WIDTH)
    print("问题3：C=1000 时，最后加 Sigmoid 是否有帮助？")
    print("=" * TABLE_WIDTH)
    widths = [12, 10, 18, 20, 18, 20, 12]
    print_row(
        ["每样本1个数", "标签密度", "线性整条全对%", "Sigmoid整条全对%", "线性真实1判对%", "Sigmoid真实1判对%", "简单判断"],
        widths,
    )

    for positives_per_sample in [1, 10, 100, 500, 1000]:
        linear = find_summary_row(summary, 1000, positives_per_sample, use_sigmoid=False)
        sigmoid = find_summary_row(summary, 1000, positives_per_sample, use_sigmoid=True)
        _, _, _, _, _linear_loss, linear_metrics = linear
        _, _, _, _, _sigmoid_loss, sigmoid_metrics = sigmoid

        linear_score = linear_metrics["sample_acc"]
        sigmoid_score = sigmoid_metrics["sample_acc"]
        if sigmoid_score > linear_score + 0.01:
            hint = "Sigmoid更好"
        elif linear_score > sigmoid_score + 0.01:
            hint = "线性更好"
        else:
            hint = "差不多"

        print_row(
            [
                positives_per_sample,
                f"{positives_per_sample / 1000:.1%}",
                format_percent(linear_metrics["sample_acc"]),
                format_percent(sigmoid_metrics["sample_acc"]),
                format_percent(linear_metrics["pos_acc"]),
                format_percent(sigmoid_metrics["pos_acc"]),
                hint,
            ],
            widths,
        )


def print_summary(summary):
    print("\n" + "=" * TABLE_WIDTH)
    print("最终汇总说明")
    print("=" * TABLE_WIDTH)
    print("逐位准确率：把所有标签位置逐个算对错；稀疏标签下它可能被大量 0 抬高。")
    print("整条全对：一条样本的 C 个位置必须全部对，最严格，也最接近“这个样本标签预测对了吗”。")
    print("真实1判对：只看真实标签为 1 的位置有没有超过 0.5；防止模型全预测 0 还显得准确率很高。")
    print("预测为1比例：模型整体有多少位置被判成 1；用来识别“几乎全判0”或“全判1”。")

    c10_rows = [row for row in summary if row[0] == 10]
    c1000_linear_rows = [row for row in summary if row[0] == 1000 and not row[2]]
    print_basic_summary_table("问题1：C=10 时，标签从稀疏到稠密会怎样？", c10_rows)
    print_basic_summary_table("问题2：C=1000 线性输出时，标签密度会怎样影响训练？", c1000_linear_rows)
    print_sigmoid_compare_table(summary)


if __name__ == "__main__":
    c10_settings = [(10, 1), (10, 5), (10, 10)]
    c1000_settings = [(1000, 1), (1000, 10), (1000, 100), (1000, 500), (1000, 1000)]

    all_summary = []
    print("=" * TABLE_WIDTH)
    print("grad2：服务项目阶段1分类子任务的小实验")
    print("=" * TABLE_WIDTH)
    print("目的：看类别维度 C 变大、标签更稀疏、最后加 Sigmoid，会不会让训练更慢或更难学。")
    print("结构：Linear(10,10) -> ReLU -> Linear(10,C)，对应项目 MLPLayer 的极简版。")
    print("数据：10 条随机样本；标签直接按每条样本有几个 1 生成，不使用教师模型。")
    print("初始化：使用 PyTorch Linear 默认初始化，也就是 Kaiming uniform 风格；不手动把最后一层清零。")
    print(f"准确率口径：固定用 {PRED_THRESHOLD:g} 阈值判断 0/1；不使用选 k。")
    print(f"学习率设置：C=10 用 {get_lr(10):g}；C=1000 用 {get_lr(1000):g}。")
    print_fixed_sample_preview()

    all_summary += run_group("第一组：C=10，观察 1/5/10 个正标签的密度影响", c10_settings, use_sigmoid=False)
    all_summary += run_group("第二组：C=1000，线性输出，观察维度和密度影响", c1000_settings, use_sigmoid=False)
    all_summary += run_group("第三组：C=1000，输出接 Sigmoid，观察激活函数影响", c1000_settings, use_sigmoid=True)
    print_summary(all_summary)

    print("\n" + "=" * TABLE_WIDTH)
    print("读表提醒")
    print("=" * TABLE_WIDTH)
    print("1. 初始准确率偶尔不为 0 是随机初始化碰巧过阈值，不代表模型已经学会。")
    print("2. 训练初期真实1判对下降，常见原因是模型先把随机误判为 1 的位置压下去，不等于学坏。")
    print("3. 稀疏标签重点看：整条全对、真实1判对、预测为1比例。只看逐位准确率容易被大量 0 骗高。")
    print("4. 两个梯度列越小，说明这一层这一步改得越慢；C=1000 时重点看 10->C 梯度。")
    print("5. 全 1 标签没有 0 标签，所以真实0均值显示为“无0标签”，这是正常情况。")
