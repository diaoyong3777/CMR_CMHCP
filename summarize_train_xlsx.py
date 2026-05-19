# 汇总某个大目录下多个子目录下train.xlsx的mAP数据和训练时间
import argparse
import pandas as pd
import os
from glob import glob

# -------- CLI --------
parser = argparse.ArgumentParser()
parser.add_argument("--root", type=str, default="results/ablation_results/stage4")
xlsx_name = "stage4_train.xlsx"
# metric1, metric2 = "sample_acc_img", "sample_acc_txt"
metric1, metric2 = "mAP_i2t_16", "mAP_t2i_16"

DELETE_PTH = False   # 权重清理默认放在 ablation_experiments.py 中做
args = parser.parse_args()

ROOT = args.root
OUT = os.path.join(
    ROOT,
    f"summary_{ROOT.split('/')[-1]}_{xlsx_name}"
    # f"summary_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
)


full_tables = []
avg_tables = []
time_tables = []
config_tables = []   # ✅ 新增：收集所有config

# -------- 主循环 --------
for exp_dir in sorted(glob(os.path.join(ROOT, "*"))):
    name = os.path.basename(exp_dir)
    train_xlsx = os.path.join(exp_dir, xlsx_name)

    if not os.path.exists(train_xlsx):
        continue

    # ---- mAP ----
    try:
        df = pd.read_excel(train_xlsx, sheet_name="metrics_by_epoch")
        # df = df[["epoch", "mAP_i2t_16", "mAP_t2i_16"]]

        df = df[["epoch", metric1, metric2]]
        df["avg"] = (df[metric1] + df[metric2]) / 2

        full_tables.append(
            df.rename(columns={
                metric1: f"{name}_{metric1}",
                metric2: f"{name}_{metric2}",
                "avg": f"{name}_avg",
            }).set_index("epoch")
        )

        avg_tables.append(
            df[["epoch", "avg"]]
            .rename(columns={"avg": name})
            .set_index("epoch")
        )
    except Exception as e:
        print(f"⚠️ 读取 metrics_by_epoch 失败: {train_xlsx}，跳过，错误: {e}")

    # ---- training time ----
    summary_df = pd.read_excel(train_xlsx, sheet_name="summary")
    t_row = summary_df.loc[summary_df["key"] == "training_time", "value"]
    t = t_row.values[0]
    time_tables.append(pd.DataFrame({name: [t]}))

    # -------- config --------
    config_df = pd.read_excel(train_xlsx, sheet_name="config")
    config_df.columns = [c.lower() for c in config_df.columns]

    if "key" in config_df.columns:
        config_df = config_df.rename(columns={"key": "param"})

    config_df["exp"] = name  # 标记属于哪个实验
    config_tables.append(config_df)

    # ---- 删除所有 pth ----
    if DELETE_PTH:
        from glob import glob, escape
        pth_files = glob(os.path.join(escape(exp_dir), "*.pth"))

        for pth in pth_files:
            try:
                os.remove(pth)
                print(f"🗑️ 已删除: {pth}")
            except Exception as e:
                print(f"⚠️ 删除失败: {pth}, 错误: {e}")

# -------- 汇总 --------
final_full = pd.concat(full_tables, axis=1)
final_avg = pd.concat(avg_tables, axis=1)
final_time = pd.concat(time_tables, axis=1)
final_config = pd.concat(config_tables, axis=0).pivot(index="param", columns="exp", values="value") if config_tables else pd.DataFrame()

# -------- 写出 --------
with pd.ExcelWriter(OUT, engine="openpyxl") as writer:
    final_full.to_excel(writer, sheet_name="full_metric")
    final_avg.to_excel(writer, sheet_name="avg_metric")
    final_time.to_excel(writer, sheet_name="training_time")
    final_config.to_excel(writer, sheet_name="all_config")

print(f"🎉 汇总完成: {OUT}")
