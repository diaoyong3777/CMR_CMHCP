import torch
import torch.nn as nn

# 固定随机种子，保证每次结果一致
torch.manual_seed(0)


# =========================
# 定义网络
# =========================
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()

        # 4 => 4
        self.layer1 = nn.Linear(100, 100, bias=False)

        # 4 => 4
        self.layer2 = nn.Linear(100, 100, bias=False)

        # 4 => 3
        self.layer3 = nn.Linear(100, 200, bias=False)

        # 3 => 2
        self.layer4 = nn.Linear(200, 16, bias=False)

    def forward(self, x):

        a = self.layer1(x)
        b = self.layer2(a)
        c = self.layer3(b)
        d = self.layer4(c)

        return a, b, c, d


# 创建模型
model = SimpleNet()


# =========================
# 输入数据
# =========================

# 输入维度是4
x = torch.randn(1, 100)

print("输入 x:")
print(x)


# =========================
# 前向传播
# =========================

a, b, c, d = model(x)

print("\n输出 d:")
print(d)


# =========================
# 定义loss
# =========================

# 最简单：
# 把最终输出全部加起来

loss = d.sum()

print("\nLoss:")
print(loss.item())


# =========================
# 反向传播
# =========================

loss.backward()


# =========================
# 查看每层梯度
# =========================

print("\n=========================")
print("每层梯度统计")
print("=========================")

layers = [
    ("layer1", model.layer1),
    ("layer2", model.layer2),
    ("layer3", model.layer3),
    ("layer4", model.layer4),
]

for name, layer in layers:

    # 取出梯度
    grad = layer.weight.grad

    # 平均绝对梯度（最推荐观察）
    grad_mean = grad.abs().mean().item()

    # 最大梯度
    grad_max = grad.abs().max().item()

    print(f"\n{name}")

    print("梯度矩阵:")
    print(grad)

    print(f"平均绝对梯度: {grad_mean:.6f}")

    print(f"最大梯度: {grad_max:.6f}")