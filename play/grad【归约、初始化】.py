import copy
import sys

import torch
import torch.nn as nn

sys.stdout.reconfigure(encoding="utf-8")
torch.set_printoptions(precision=6, sci_mode=False)


class Stage1LikeNet(nn.Module):
    """模仿一阶段分类：5 -> 5 -> C。"""

    def __init__(self, class_dim, init_mode):
        super().__init__()
        self.fc1 = nn.Linear(5, 5, bias=False)
        self.fc2 = nn.Linear(5, class_dim, bias=False)
        self._init_weight(init_mode)

    def _init_weight(self, init_mode):
        if init_mode == "kaiming":
            return
        if init_mode == "constant":
            with torch.no_grad():
                self.fc1.weight.fill_(0.1)
                self.fc2.weight.fill_(0.1)
            return
        raise ValueError("init_mode 只能是 kaiming 或 constant")

    def forward(self, x):
        h = self.fc1(x)
        out = self.fc2(h)
        return out


class Stage4LikeNet(nn.Module):
    """模仿四阶段对齐：5 -> 5 -> C -> 2。"""

    def __init__(self, class_dim, init_mode):
        super().__init__()
        self.fc1 = nn.Linear(5, 5, bias=False)
        self.fc2 = nn.Linear(5, class_dim, bias=False)
        self.fc3 = nn.Linear(class_dim, 2, bias=False)
        self._init_weight(init_mode)

    def _init_weight(self, init_mode):
        if init_mode == "kaiming":
            return
        if init_mode == "constant":
            with torch.no_grad():
                self.fc1.weight.fill_(0.1)
                self.fc2.weight.fill_(0.1)
                self.fc3.weight.fill_(0.1)
            return
        raise ValueError("init_mode 只能是 kaiming 或 constant")

    def forward(self, x):
        h = self.fc1(x)
        c = self.fc2(h)
        out = self.fc3(c)
        return out


def euclidean_loss(pred, target, reduction):
    """平方欧氏距离；batch_mean 对齐项目里原来的 EuclideanLoss 写法。"""
    loss_each = (pred - target) ** 2

    if reduction == "mean":
        return loss_each.mean()
    if reduction == "batch_mean":
        return loss_each.sum(dim=1).mean()
    raise ValueError("reduction 只能是 mean 或 batch_mean")


def make_input(batch_size=4):
    return torch.tensor(
        [
            [1.0, 0.5, -0.5, 0.2, -0.1],
            [0.3, -0.7, 0.9, -0.4, 0.8],
            [-0.2, 0.4, 0.6, -0.9, 0.1],
            [0.7, -0.3, -0.8, 0.5, 0.2],
        ],
        dtype=torch.float32,
    )


def make_label_target(batch_size, class_dim):
    """一阶段分类目标：每个样本有两个正标签，其余为 0。"""
    target = torch.zeros(batch_size, class_dim)
    for i in range(batch_size):
        target[i, i % class_dim] = 1.0
        target[i, (i + 3) % class_dim] = 1.0
    return target


def make_hash_target(batch_size):
    """四阶段对齐目标：简单模拟 2 维哈希/对齐目标。"""
    return torch.tensor(
        [
            [1.0, -1.0],
            [-1.0, 1.0],
            [1.0, 1.0],
            [-1.0, -1.0],
        ],
        dtype=torch.float32,
    )[:batch_size]


def grad_abs_mean(layer):
    return layer.weight.grad.detach().abs().mean().item()


def run_once(model, x, target, reduction):
    net = copy.deepcopy(model)
    pred = net(x)
    loss = euclidean_loss(pred, target, reduction)
    loss.backward()
    return loss.item(), [grad_abs_mean(layer) for layer in net.children()]


def print_stage1_table(class_dims, init_modes, reductions):
    print("\n" + "=" * 92)
    print("模型一：5 -> 5 -> C，模仿一阶段分类，loss = 输出和标签的平方欧氏距离")
    print("=" * 92)

    x = make_input()
    for init_mode in init_modes:
        print(f"\n初始化：{init_mode}")
        for reduction in reductions:
            print(f"\nreduction：{reduction}")
            print(f"{'C':>6} {'loss':>12} {'W1(5->5)':>14} {'W2(5->C)':>14}")
            for class_dim in class_dims:
                target = make_label_target(x.size(0), class_dim)
                torch.manual_seed(0)
                model = Stage1LikeNet(class_dim, init_mode)
                loss, grads = run_once(model, x, target, reduction)
                print(f"{class_dim:>6} {loss:>12.6f} {grads[0]:>14.8f} {grads[1]:>14.8f}")


def print_stage4_table(class_dims, init_modes, reductions):
    print("\n" + "=" * 92)
    print("模型二：5 -> 5 -> C -> 2，模仿四阶段对齐，loss = 输出和 2 维目标的平方欧氏距离")
    print("=" * 92)

    x = make_input()
    target = make_hash_target(x.size(0))
    for init_mode in init_modes:
        print(f"\n初始化：{init_mode}")
        for reduction in reductions:
            print(f"\nreduction：{reduction}")
            print(f"{'C':>6} {'loss':>12} {'W1(5->5)':>14} {'W2(5->C)':>14} {'W3(C->2)':>14}")
            for class_dim in class_dims:
                torch.manual_seed(0)
                model = Stage4LikeNet(class_dim, init_mode)
                loss, grads = run_once(model, x, target, reduction)
                print(
                    f"{class_dim:>6} {loss:>12.6f} "
                    f"{grads[0]:>14.8f} {grads[1]:>14.8f} {grads[2]:>14.8f}"
                )


if __name__ == "__main__":
    class_dims = [5, 20, 80, 10000]
    init_modes = ["kaiming", "constant"]
    reductions = ["mean", "batch_mean"]

    print_stage1_table(class_dims, init_modes, reductions)
    print_stage4_table(class_dims, init_modes, reductions)

    print("\n" + "=" * 92)
    print("看表提示")
    print("=" * 92)
    print("模型一输出维度是 C，所以 batch_mean 相比 mean 会把 loss 和梯度放大 C 倍。")
    print("模型二输出维度是 2，所以 batch_mean 相比 mean 只会放大 2 倍；C 只是中间层宽度。")
