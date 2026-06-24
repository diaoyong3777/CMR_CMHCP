import sys
import time

import torch
import torch.nn as nn

sys.stdout.reconfigure(encoding="utf-8")
torch.set_printoptions(precision=6, sci_mode=False)


class Stage1LikeNet(nn.Module):
    """模仿一阶段分类：5 -> 5 -> C。

    这里故意不用 ReLU / bias，目的是把问题压到最简单：
    只观察“输出维度 C 变大以后，mean loss 会如何影响梯度和训练步数”。
    """

    def __init__(self, class_dim):
        super().__init__()
        self.fc1 = nn.Linear(5, 5, bias=False)
        self.fc2 = nn.Linear(5, class_dim, bias=False)

    def forward(self, x):
        h = self.fc1(x)
        out = self.fc2(h)
        return out


def make_data(class_dim, positives_per_sample, batch_size=4):
    """构造一个固定的小 batch。

    x:
        形状 [batch_size, 5]，表示 4 个样本，每个样本 5 维输入。

    target:
        形状 [batch_size, C]，表示多标签分类目标。
        C=4   时，每个样本放 2 个 1；
        C=100 时，每个样本放 50 个 1。

    注意：
        这里让 C=4 和 C=100 都保持 50% 的正标签比例，
        这样更像是在问“维度变多本身，会不会让 mean 学得更慢”。
    """
    torch.manual_seed(123)
    x = torch.randn(batch_size, 5)

    target = torch.zeros(batch_size, class_dim)
    for i in range(batch_size):
        # 每个样本放固定数量的 1；步长 7 是为了让正标签位置分散一点。
        index = (i + torch.arange(positives_per_sample) * 7) % class_dim
        target[i, index] = 1.0

    return x, target


def build_model(class_dim):
    """固定模型初始化，保证 C=4 / C=100 的实验可复现。"""
    torch.manual_seed(0)
    return Stage1LikeNet(class_dim)


def mse_mean(pred, target):
    """只使用 mean：对 batch 维度和 C 个输出维度一起平均。"""
    return ((pred - target) ** 2).mean()


def split_mse(pred, target):
    """把误差拆成整体、正标签位置、负标签位置三部分。"""
    diff2 = (pred - target) ** 2
    pos_mask = target == 1
    neg_mask = target == 0
    return {
        "all": diff2.mean().item(),
        "pos": diff2[pos_mask].mean().item(),
        "neg": diff2[neg_mask].mean().item(),
    }


def grad_abs_mean(layer):
    return layer.weight.grad.detach().abs().mean().item()


def one_step_snapshot(class_dim, positives_per_sample):
    """只反向传播一次，观察初始时每个位置的梯度有多大。"""
    x, target = make_data(class_dim, positives_per_sample)
    model = build_model(class_dim)

    pred = model(x)
    pred.retain_grad()
    loss = mse_mean(pred, target)
    loss.backward()

    pos_grad = pred.grad[target == 1].abs().mean().item()
    neg_grad = pred.grad[target == 0].abs().mean().item()

    return {
        "loss": loss.item(),
        "pos_logit_grad": pos_grad,
        "neg_logit_grad": neg_grad,
        "fc1_grad": grad_abs_mean(model.fc1),
        "fc2_grad": grad_abs_mean(model.fc2),
    }


def preview_vector(tensor, max_dim=12):
    """长向量只展示前 max_dim 个数，避免 C=100 时刷屏。"""
    values = tensor[:max_dim].detach().cpu().tolist()
    return "[" + ", ".join(f"{v:.3f}" for v in values) + "]"


def make_prediction_preview(pred, target, max_dim=12):
    """拿第 0 个样本做直观预览：输出是否逐渐靠近 target。"""
    pred0 = pred[0].detach()
    target0 = target[0].detach()
    pos_mask = target0 == 1
    neg_mask = target0 == 0

    return {
        "target_head": preview_vector(target0, max_dim=max_dim),
        "pred_head": preview_vector(pred0, max_dim=max_dim),
        "pos_pred_mean": pred0[pos_mask].mean().item(),
        "neg_pred_mean": pred0[neg_mask].mean().item(),
    }


def train_fixed_steps(class_dim, positives_per_sample, lr=0.5, max_steps=2000):
    """固定学习率训练若干步，并记录少量里程碑。

    耗时说明：
        elapsed_train 只累加 optimizer.zero_grad() / forward / backward / step 的时间。
        它不包含最终 print 的时间，也尽量不包含里程碑处额外算指标和预览的时间。

    为什么还要记录预览：
        单看 loss 不够直观。这里每到一个 milestone，就拿第 0 个样本的输出
        pred[0] 和 target[0] 做对比，看输出值是否从随机值逐渐靠近 0/1 标签。
    """
    x, target = make_data(class_dim, positives_per_sample)
    model = build_model(class_dim)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    milestones = {0, 1, 10, 50, 200, 1000, max_steps}
    records = []
    elapsed_train = 0.0

    for step in range(max_steps + 1):
        if step in milestones:
            with torch.no_grad():
                pred = model(x)
                preview = make_prediction_preview(pred, target)
                metrics = split_mse(pred, target)
                records.append(
                    (
                        step,
                        metrics["all"],
                        metrics["pos"],
                        metrics["neg"],
                        preview,
                    )
                )

        if step == max_steps:
            break

        start_time = time.perf_counter()
        optimizer.zero_grad()
        loss = mse_mean(model(x), target)
        loss.backward()
        optimizer.step()
        elapsed_train += time.perf_counter() - start_time

    return records, elapsed_train


def print_data_table(settings):
    print("\n" + "=" * 96)
    print("输入和标签长什么样")
    print("=" * 96)

    for class_dim, positives_per_sample in settings:
        x, target = make_data(class_dim, positives_per_sample)
        print(f"\nC={class_dim}，x.shape={tuple(x.shape)}，target.shape={tuple(target.shape)}")
        print(f"每个样本正标签数：{positives_per_sample}，正标签比例：{positives_per_sample / class_dim:.2%}")
        print(f"x[0] = {preview_vector(x[0], max_dim=5)}")
        print(f"target[0] 前 12 维 = {preview_vector(target[0], max_dim=12)}")
        pos_index = torch.where(target[0] == 1)[0]
        print(f"target[0] 为 1 的位置前 20 个 = {pos_index[:20].tolist()}")


def print_one_step_table(settings):
    print("\n" + "=" * 96)
    print("单步梯度：mean 会把每个输出元素的梯度除以 C")
    print("=" * 96)
    print(
        f"{'C':>6} {'正标签数':>8} {'loss':>12} "
        f"{'正logit梯度':>14} {'负logit梯度':>14} {'W1梯度':>12} {'W2梯度':>12}"
    )

    for class_dim, positives_per_sample in settings:
        stat = one_step_snapshot(class_dim, positives_per_sample)
        print(
            f"{class_dim:>6} {positives_per_sample:>8} {stat['loss']:>12.6f} "
            f"{stat['pos_logit_grad']:>14.8f} {stat['neg_logit_grad']:>14.8f} "
            f"{stat['fc1_grad']:>12.8f} {stat['fc2_grad']:>12.8f}"
        )


def print_training_table(settings):
    print("\n" + "=" * 96)
    print("固定学习率 SGD 小训练：看同样步数下每类标签是否学得一样快")
    print("=" * 96)

    for class_dim, positives_per_sample in settings:
        records, elapsed = train_fixed_steps(class_dim, positives_per_sample)
        print(f"\nC={class_dim}，每个样本 {positives_per_sample} 个正标签，用 mean")
        print(f"训练耗时 {elapsed:.3f}s：只统计 2000 次 zero_grad/forward/backward/step，不统计打印时间")
        print(f"{'step':>6} {'all_mse':>12} {'pos_mse':>12} {'neg_mse':>12} {'pos均值':>10} {'neg均值':>10}")
        for step, all_mse, pos_mse, neg_mse, preview in records:
            print(
                f"{step:>6} {all_mse:>12.6f} {pos_mse:>12.6f} {neg_mse:>12.6f} "
                f"{preview['pos_pred_mean']:>10.4f} {preview['neg_pred_mean']:>10.4f}"
            )

        print("\n第 0 个样本的输出片段：target[0] vs pred[0]")
        print(f"target[0] 前 12 维：{records[0][4]['target_head']}")
        for step, _, _, _, preview in records:
            print(f"step {step:>4} pred[0] 前 12 维：{preview['pred_head']}")


if __name__ == "__main__":
    settings = [
        (4, 2),
        (100, 50),
    ]

    print_data_table(settings)
    print_one_step_table(settings)
    print_training_table(settings)

    print("\n" + "=" * 96)
    print("我的判断")
    print("=" * 96)
    print("C=100 每步计算量肯定更大，但在这个小模型里主要不是瓶颈。")
    print("真正要注意的是 mean：每个输出元素的梯度会除以 C。")
    print("所以 C=100 的单个标签更新会比 C=4 小很多；同学习率下，单个标签可能需要更多步。")
    print("但因为 C=100 这里有 50 个正标签，隐藏层会同时收到很多标签的合力，整体梯度不一定简单变小。")
