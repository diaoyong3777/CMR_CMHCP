import torch
import torch.nn as nn

# 为了打印得更清楚
torch.set_printoptions(precision=6, sci_mode=False)


# =========================================================
# 1. 定义一个小网络：4 => 4 => 4 => C => 2
# =========================================================
class TinyNet(nn.Module):
    def __init__(self, c_dim=3, weight_value=0.1):
        super().__init__()

        # bias=False 是为了先把问题简化，只观察权重 W 的梯度
        # fc1: x -> a, 4 => 4
        self.fc1 = nn.Linear(4, 4, bias=False)

        # fc2: a -> b, 4 => 4
        self.fc2 = nn.Linear(4, 4, bias=False)

        # fc3: b -> c, 4 => C
        self.fc3 = nn.Linear(4, c_dim, bias=False)

        # fc4: c -> d, C => 2
        self.fc4 = nn.Linear(c_dim, 2, bias=False)

        # 为了方便观察维度变化带来的影响，
        # 这里把所有权重都初始化成同一个值 0.1
        # 如果用随机初始化，数字会有随机波动，不方便小白观察规律
        with torch.no_grad():
            for layer in [self.fc1, self.fc2, self.fc3, self.fc4]:
                layer.weight.fill_(weight_value)

    def forward(self, x):
        # x: 输入，形状 [batch_size, 4]
        a = self.fc1(x)   # a: [batch_size, 4]
        b = self.fc2(a)   # b: [batch_size, 4]
        c = self.fc3(b)   # c: [batch_size, C]
        d = self.fc4(c)   # d: [batch_size, 2]
        return a, b, c, d


# =========================================================
# 2. 打印梯度统计信息
# =========================================================
def print_grad_stats(name, grad):
    """
    name: 名字，比如 W1 x->a
    grad: 梯度张量
    """

    if grad is None:
        print(f"{name}: grad is None")
        return

    # 有符号平均值：可能正负抵消
    signed_mean = grad.mean().item()

    # 绝对值平均值：更适合看“平均每个参数的梯度大小”
    abs_mean = grad.abs().mean().item()

    # RMS：均方根，也常用来看梯度尺度
    rms = grad.pow(2).mean().sqrt().item()

    # 最大绝对值：看有没有某些梯度特别大
    max_abs = grad.abs().max().item()

    print(
        f"{name:<12} "
        f"shape={tuple(grad.shape)}, "
        f"mean={signed_mean:.6f}, "
        f"abs_mean={abs_mean:.6f}, "
        f"rms={rms:.6f}, "
        f"max_abs={max_abs:.6f}"
    )


# =========================================================
# 3. 跑一次实验
# =========================================================
def run_once(c_dim=3, reduction="sum", show_values=False):
    """
    c_dim: 中间那层 c 的维度，比如 3、2、5
    reduction:
        "sum"  表示 loss = d.sum()，也就是 d1 + d2
        "mean" 表示 loss = d.mean()
    show_values:
        是否打印 x,a,b,c,d 的具体数值
    """

    print("\n" + "=" * 80)
    print(f"当前结构: 4 => 4 => 4 => {c_dim} => 2")

    # 输入 x，注意 PyTorch 里的 Linear 默认输入形状是 [batch_size, feature_dim]
    # 这里 batch_size=1，feature_dim=4
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)

    # 创建网络
    net = TinyNet(c_dim=c_dim, weight_value=0.1)

    # 前向传播
    a, b, c, d = net(x)

    # =====================================================
    # 注意：
    # a,b,c,d 都不是叶子节点，默认不会保存 .grad
    # 如果你想看 dL/da, dL/db, dL/dc, dL/dd，
    # 必须调用 retain_grad()
    # =====================================================
    a.retain_grad()
    b.retain_grad()
    c.retain_grad()
    d.retain_grad()

    # 定义损失
    if reduction == "sum":
        # L = d1 + d2
        loss = d.sum()
    elif reduction == "mean":
        # L = (d1 + d2) / 2
        loss = d.mean()
    else:
        raise ValueError("reduction 只能是 'sum' 或 'mean'")

    # 反向传播
    loss.backward()

    # 打印前向结果
    print(f"loss = {loss.item():.6f}")

    if show_values:
        print("\n前向传播的值：")
        print("x =", x.detach())
        print("a =", a.detach())
        print("b =", b.detach())
        print("c =", c.detach())
        print("d =", d.detach())

    # =====================================================
    # 4. 打印每层输出的梯度
    # =====================================================
    print("\n[每层输出的梯度，也就是 dL/dx, dL/da, dL/db, dL/dc, dL/dd]")
    print_grad_stats("x.grad", x.grad)
    print_grad_stats("a.grad", a.grad)
    print_grad_stats("b.grad", b.grad)
    print_grad_stats("c.grad", c.grad)
    print_grad_stats("d.grad", d.grad)

    # =====================================================
    # 5. 打印每层权重 W 的梯度
    # =====================================================
    print("\n[每层权重 W 的梯度，重点看 abs_mean]")
    print_grad_stats("W1 x->a", net.fc1.weight.grad)
    print_grad_stats("W2 a->b", net.fc2.weight.grad)
    print_grad_stats("W3 b->c", net.fc3.weight.grad)
    print_grad_stats("W4 c->d", net.fc4.weight.grad)

    # 返回一些结果，方便最后汇总
    return {
        "c_dim": c_dim,
        "loss": loss.item(),
        "W1_abs_mean": net.fc1.weight.grad.abs().mean().item(),
        "W2_abs_mean": net.fc2.weight.grad.abs().mean().item(),
        "W3_abs_mean": net.fc3.weight.grad.abs().mean().item(),
        "W4_abs_mean": net.fc4.weight.grad.abs().mean().item(),
    }


# =========================================================
# 6. 分别测试 C=2, C=3, C=5
# =========================================================
results = []

for C in [2, 3, 5,100]:
    result = run_once(
        c_dim=C,
        reduction="sum",
        show_values=(C == 3)  # 只在 C=3 时打印具体 x,a,b,c,d
    )
    results.append(result)


# =========================================================
# 7. 汇总不同 C 下，每层 W 的平均梯度大小
# =========================================================
print("\n" + "=" * 80)
print("汇总：不同 C 下，每层 W 的 abs_mean，也就是平均每个权重的梯度大小")
print("=" * 80)

print(f"{'C':<6} {'loss':<12} {'W1_abs':<12} {'W2_abs':<12} {'W3_abs':<12} {'W4_abs':<12}")

for r in results:
    print(
        f"{r['c_dim']:<6} "
        f"{r['loss']:<12.6f} "
        f"{r['W1_abs_mean']:<12.6f} "
        f"{r['W2_abs_mean']:<12.6f} "
        f"{r['W3_abs_mean']:<12.6f} "
        f"{r['W4_abs_mean']:<12.6f}"
    )