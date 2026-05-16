import pandas as pd
import re


# 输入输出文件
INPUT = "results/ablation_results/stage4/summary_stage4_stage4_train.xlsx"
OUTPUT = INPUT.replace(".xlsx", "_look.xlsx")


def parse_name(name):
    """
    解析实验名，兼容两种格式:
      - 单LR: bs16_lr0.001_ep10 -> (bs, lr, None, None, ep)
      - 三LR: bs64_lr[5-6-6]_ep10 -> (bs, 1e-5, 1e-6, 1e-6, ep)
    """
    bs = int(re.search(r"bs(\d+)", name).group(1))
    ep = int(re.search(r"ep(\d+)", name).group(1))

    # 三LR格式: lr[X-Y-Z]
    m3 = re.search(r"lr\[(\d+)-(\d+)-(\d+)\]", name)
    if m3:
        clr = 10 ** (-int(m3.group(1)))
        alr = 10 ** (-int(m3.group(2)))
        plr = 10 ** (-int(m3.group(3)))
        return bs, clr, alr, plr, ep

    # 单LR格式: lr0.001 或 lr1e-3
    m1 = re.search(r"lr([0-9e\.\-]+)", name)
    if m1:
        lr = float(m1.group(1))
        return bs, lr, None, None, ep

    raise ValueError(f"无法解析: {name}")


def build_pivot_table(df, mode="metric"):
    """
    构建透视表
    mode: "metric" - 取最大值及对应epoch, "time" - 取原始值
    """
    data = {}  # {bs: {lr_key: {ep: value}}}

    for col in df.columns:
        try:
            parsed = parse_name(col)
        except:
            print(f"跳过: {col}")
            continue

        bs, clr, alr, plr, ep = parsed
        is_triple = (alr is not None and plr is not None)

        if is_triple:
            # 三LR: lr_key = "[5-6-6]"
            lr_key = f"[{int(-__import__('math').log10(clr))}-{int(-__import__('math').log10(alr))}-{int(-__import__('math').log10(plr))}]"
        else:
            lr_key = clr  # 单LR用数值

        series = df[col].dropna()
        if len(series) == 0:
            continue

        if mode == "metric":
            value = f"{series.max():.4f}(ep{series.idxmax()})"
        else:
            value = df[col].iloc[0]

        data.setdefault(bs, {}).setdefault(lr_key, {})[ep] = value

    # 转为DataFrame, lr_key为行索引, epoch为列
    return {bs: pd.DataFrame(d).T.sort_index() for bs, d in data.items()}


def main():
    print(f"读取: {INPUT}")

    df_metric = pd.read_excel(INPUT, sheet_name="avg_metric", index_col=0)
    df_time = pd.read_excel(INPUT, sheet_name="training_time", index_col=0)

    metric_tables = build_pivot_table(df_metric, "metric")
    time_tables = build_pivot_table(df_time, "time")

    print(f"输出: {OUTPUT}")
    with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
        for bs, table in metric_tables.items():
            table.to_excel(writer, sheet_name=f"bs{bs}")
        for bs, table in time_tables.items():
            table.to_excel(writer, sheet_name=f"T_bs{bs}")

    print("完成")


if __name__ == "__main__":
    main()
