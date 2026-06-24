import argparse
import math
import sys
import time
import unicodedata

sys.stdout.reconfigure(encoding="utf-8")


DEFAULT_X = [0.1, 0.2, 0.3, 0.4, 0.5, 0.15, 0.25, 0.35, 0.45, 0.55]
DEFAULT_TARGET = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

X = DEFAULT_X[:]
TARGET = DEFAULT_TARGET[:]
INIT_W = 0.1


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
    print(" ".join(cells), flush=True)


def format_float(value, digits=6):
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "发散"
    return f"{value:.{digits}f}"


def parse_float_list(text):
    """解析命令行里的逗号分隔数字，例如：0.1,0.2,0.3。"""
    values = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    if not values:
        raise ValueError("列表不能为空")
    return values


def configure_data(args):
    global X, TARGET

    X = parse_float_list(args.x) if args.x else DEFAULT_X[:]
    TARGET = parse_float_list(args.target) if args.target else DEFAULT_TARGET[:]
    if len(X) != len(TARGET):
        raise ValueError(f"x 和 target 数量必须一致：当前 len(x)={len(X)}，len(target)={len(TARGET)}")


def mean(values):
    return sum(values) / len(values)


def sigmoid(value):
    # 分支写法可以避免 value 很大或很小时 exp 溢出。
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def model_output(w, x, use_sigmoid):
    y = w * x
    output = sigmoid(y) if use_sigmoid else y
    return y, output


def all_outputs(w, use_sigmoid):
    return [model_output(w, x, use_sigmoid)[1] for x in X]


def format_outputs(w, use_sigmoid):
    return "[" + ", ".join(f"{output:.6f}" for output in all_outputs(w, use_sigmoid)) + "]"


def mse_loss(w, use_sigmoid):
    return mean([(output - t) ** 2 for output, t in zip(all_outputs(w, use_sigmoid), TARGET)])


def base_best_w():
    """基础模型全量 MSE 的解析最优解。"""
    return sum(x * t for x, t in zip(X, TARGET)) / sum(x * x for x in X)


def sigmoid_best_w(left=-100.0, right=100.0, iterations=240):
    """Sigmoid 模型没有这里需要的简单闭式解，用一维三分搜索给出近似参考。"""
    for _ in range(iterations):
        m1 = left + (right - left) / 3
        m2 = right - (right - left) / 3
        if mse_loss(m1, use_sigmoid=True) < mse_loss(m2, use_sigmoid=True):
            right = m2
        else:
            left = m1
    return (left + right) / 2


def best_w(use_sigmoid):
    return sigmoid_best_w() if use_sigmoid else base_best_w()


def calc_grad(w, x, t, use_sigmoid):
    y, output = model_output(w, x, use_sigmoid)
    loss = (output - t) ** 2

    if use_sigmoid:
        # z=sigmoid(y), L=(z-t)^2, dL/dw=2(z-t)z(1-z)x。
        grad = 2 * (output - t) * output * (1 - output) * x
    else:
        # y=wx, L=(y-t)^2, dL/dw=2(y-t)x。
        grad = 2 * (output - t) * x

    return y, output, loss, grad


def print_intro(use_sigmoid, lr, steps):
    model_name = "sigmoid 模型：z=sigmoid(wx)" if use_sigmoid else "基础模型：y=wx"
    output_name = "z" if use_sigmoid else "y"
    opt_w = best_w(use_sigmoid)
    sample_count = len(X)

    print()
    print("=" * 132)
    print(model_name)
    print("=" * 132)
    print(f"x={X}，t={TARGET}，w 初始={INIT_W:g}，lr={lr:g}")
    print(f"初始{output_name}输出：{format_outputs(INIT_W, use_sigmoid)}，初始全量 MSE={mse_loss(INIT_W, use_sigmoid):.6f}")
    print(f"最优解参考：w*={opt_w:.6f}，最优{output_name}输出={format_outputs(opt_w, use_sigmoid)}，最优全量 MSE={mse_loss(opt_w, use_sigmoid):.6f}")
    if use_sigmoid and abs(opt_w) > 99:
        print("提示：Sigmoid 参考最优落在搜索边界附近，说明这个目标下最优趋势可能在很大的 |w| 区域。")
    print(f"训练次数：{steps} 次，{sample_count} 个样本循环训练 {steps / sample_count:.1f} 轮")


def train_one(use_sigmoid, lr, steps, sleep):
    w = INIT_W
    output_name = "z" if use_sigmoid else "y"
    sample_count = len(X)
    output_width = max(48, sample_count * 10 + 2)

    print_intro(use_sigmoid, lr, steps)
    if use_sigmoid:
        widths = [6, 8, 10, 10, 10, 8, 10, 12, 10, output_width]
        header = ["第几次", "x", "更新前w", "y", "z", "t", "L", "g=dL/dw", "新w", f"更新后模型{sample_count}个z输出"]
    else:
        widths = [6, 8, 10, 10, 8, 10, 12, 10, output_width]
        header = ["第几次", "x", "更新前w", "y", "t", "L", "g=dL/dw", "新w", f"更新后模型{sample_count}个y输出"]
    print_row(header, widths)

    for step in range(1, steps + 1):
        sample_idx = (step - 1) % len(X)
        x = X[sample_idx]
        t = TARGET[sample_idx]

        old_w = w
        y, output, loss, grad = calc_grad(old_w, x, t, use_sigmoid)
        w = old_w - lr * grad

        if use_sigmoid:
            row = [
                step,
                format_float(x, 2),
                format_float(old_w),
                format_float(y),
                format_float(output),
                format_float(t, 1),
                format_float(loss),
                format_float(grad),
                format_float(w),
                format_outputs(w, use_sigmoid),
            ]
        else:
            row = [
                step,
                format_float(x, 2),
                format_float(old_w),
                format_float(y),
                format_float(t, 1),
                format_float(loss),
                format_float(grad),
                format_float(w),
                format_outputs(w, use_sigmoid),
            ]
        print_row(row, widths)

        if sleep > 0:
            time.sleep(sleep)


def parse_args():
    parser = argparse.ArgumentParser(description="grad3：单参数 y=wx 与 sigmoid(wx) 的在线梯度更新表")
    parser.add_argument("--lr", type=float, default=1, help="学习率")
    parser.add_argument("--base-lr", type=float, default=None, help="基础模型单独学习率；不填则使用 --lr")
    parser.add_argument("--sigmoid-lr", type=float, default=100, help="Sigmoid 模型单独学习率；不填则使用 --lr")
    parser.add_argument("--x", type=str, default=None, help="手动指定 x，例如：0.1,0.2,0.3")
    parser.add_argument("--target", type=str, default=None, help="手动指定标签，例如：1,0,0")
    parser.add_argument("--steps", type=int, default=200, help="更新次数；默认 200 次")
    parser.add_argument("--sleep", type=float, default=0.0, help="每行输出后的暂停秒数")
    parser.add_argument(
        "--mode",
        choices=["both", "base", "sigmoid"],
        default="both",
        help="输出基础模型、Sigmoid 模型，或二者对照",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    configure_data(args)
    base_lr = args.lr if args.base_lr is None else args.base_lr
    sigmoid_lr = args.lr if args.sigmoid_lr is None else args.sigmoid_lr
    if args.mode in ("both", "base"):
        train_one(use_sigmoid=False, lr=base_lr, steps=args.steps, sleep=args.sleep)
    if args.mode in ("both", "sigmoid"):
        train_one(use_sigmoid=True, lr=sigmoid_lr, steps=args.steps, sleep=args.sleep)
