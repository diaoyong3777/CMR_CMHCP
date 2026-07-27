# 汇总实验目录下各阶段 stage*_train.xlsx 的指标、训练时间和配置
import argparse
import os
import re
from glob import glob

import pandas as pd


STAGE_FILE_RE = re.compile(r"stage(\d+)_train\.xlsx$")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="results/paper/main_results")
    # parser.add_argument("--root", type=str, default="results/paper/hyperparameter_analysis")
    # parser.add_argument("--root", type=str, default="results/paper/stage_ablation")
    parser.add_argument(
        "--stage",
        type=int,
        nargs="*",
        default=None,
        help="只汇总指定阶段；不传则自动汇总发现的全部阶段，例如 --stage 2 3",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 xlsx 路径；不传则保存到 root/summary_<root>_all_stages.xlsx",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印将要汇总的文件，不写出 xlsx",
    )
    parser.add_argument(
        "--metric",
        nargs="+",
        choices=["all", "mAP", "label_mAP", "sample_acc"],
        default=["all"],
        help="选择汇总指标；默认 all。可指定 mAP 或 label_mAP。",
    )
    return parser.parse_args()


def discover_stage_files(root, stages=None):
    # 递归扫描，兼容 root、root/实验名、root/stage名/实验名 等目录组织
    stage_filter = set(stages) if stages else None
    candidates = glob(os.path.join(root, "**", "stage*_train.xlsx"), recursive=True)

    stage_files = {}
    for path in sorted(set(candidates)):
        match = STAGE_FILE_RE.match(os.path.basename(path))
        if not match:
            continue
        stage = int(match.group(1))
        if stage_filter is not None and stage not in stage_filter:
            continue
        stage_files.setdefault(stage, []).append(path)

    return dict(sorted(stage_files.items()))


def exp_name_from_path(root, path):
    parent = os.path.dirname(path)
    if os.path.abspath(parent) == os.path.abspath(root):
        return os.path.basename(os.path.abspath(root))
    return os.path.basename(parent)


def has_values(df, columns):
    return df[list(columns)].notna().any().any()


def metric_pairs(df, metric_filter=None):
    # 自动扫描当前 Excel 里真实存在的指标；某一类指标不存在时直接跳过，不报错。
    pairs = []

    metric_filter = set(metric_filter or ["all"])
    include_all = "all" in metric_filter

    for prefix in ["label_mAP", "mAP"]:
        if not include_all and prefix not in metric_filter:
            continue

        i2t_dims = {}
        t2i_dims = {}
        for col in df.columns:
            i2t_match = re.fullmatch(rf"{re.escape(prefix)}_i2t_(\d+)", str(col))
            t2i_match = re.fullmatch(rf"{re.escape(prefix)}_t2i_(\d+)", str(col))
            if i2t_match:
                i2t_dims[i2t_match.group(1)] = col
            if t2i_match:
                t2i_dims[t2i_match.group(1)] = col

        for dim in sorted(i2t_dims.keys() & t2i_dims.keys(), key=int):
            left_col = i2t_dims[dim]
            right_col = t2i_dims[dim]
            if has_values(df, (left_col, right_col)):
                pairs.append((f"{prefix}_{dim}", left_col, right_col, f"{prefix}_avg_{dim}"))

    if pairs:
        return pairs

    if (
        (include_all or "sample_acc" in metric_filter)
        and {"sample_acc_img", "sample_acc_txt"}.issubset(df.columns)
        and has_values(
            df, ("sample_acc_img", "sample_acc_txt")
        )
    ):
        return [("sample_acc", "sample_acc_img", "sample_acc_txt", "sample_acc_avg")]

    return []


def read_training_time(train_xlsx):
    try:
        summary_df = pd.read_excel(train_xlsx, sheet_name="summary")
        t_row = summary_df.loc[summary_df["key"] == "training_time", "value"]
        return t_row.values[0] if len(t_row) > 0 else None
    except Exception as e:
        print(f"[WARN] 读取 summary 失败: {train_xlsx}，错误: {e}")
        return None


def read_config(train_xlsx, exp_name):
    try:
        config_df = pd.read_excel(train_xlsx, sheet_name="config")
        config_df.columns = [str(c).lower() for c in config_df.columns]
        if "key" in config_df.columns:
            config_df = config_df.rename(columns={"key": "param"})
        if "param" not in config_df.columns or "value" not in config_df.columns:
            print(f"[WARN] config 缺少 param/value 列: {train_xlsx}")
            return None
        config_df["exp"] = exp_name
        return config_df[["param", "value", "exp"]]
    except Exception as e:
        print(f"[WARN] 读取 config 失败: {train_xlsx}，错误: {e}")
        return None


def format_metric_summary(values, epochs):
    # 先按汇总表规则保留 4 位小数，再取并列最优中最早出现的 epoch。
    compact = pd.DataFrame(
        {
            "epoch": epochs,
            "value": pd.to_numeric(values, errors="coerce").round(4),
        }
    ).dropna(subset=["value"])
    if compact.empty:
        return None

    first_value = compact.iloc[0]["value"]
    best_value = compact["value"].max()
    best_epoch = compact.loc[compact["value"] == best_value, "epoch"].iloc[0]
    if isinstance(best_epoch, float) and best_epoch.is_integer():
        best_epoch = int(best_epoch)

    if first_value == best_value:
        return f"{best_value:.4f}({best_epoch})"
    return f"{first_value:.4f}-{best_value:.4f}({best_epoch})"


def summarize_stage(root, stage, files, metric_filter=None):
    # 单个阶段内部按实验名横向拼表，便于直接比较不同实验曲线
    full_tables = []
    avg_tables = []
    time_tables = []
    config_tables = []
    compact_rows = {}

    for train_xlsx in sorted(files):
        exp_name = exp_name_from_path(root, train_xlsx)

        try:
            df = pd.read_excel(train_xlsx, sheet_name="metrics_by_epoch")
        except Exception as e:
            print(f"[WARN] 读取 metrics_by_epoch 失败: {train_xlsx}，跳过指标，错误: {e}")
            df = None

        if df is not None:
            pairs = metric_pairs(df, metric_filter)
            if not pairs:
                print(f"[WARN] 未找到可汇总指标列: {train_xlsx}")
            elif "epoch" not in df.columns:
                print(f"[WARN] metrics_by_epoch 缺少 epoch 列: {train_xlsx}")
            else:
                full_df = df[["epoch"]].copy()
                avg_df = df[["epoch"]].copy()
                compact_metrics = []
                for metric_name, left_col, right_col, avg_col in pairs:
                    avg_series = (df[left_col] + df[right_col]) / 2
                    full_df[f"{exp_name}_{left_col}"] = df[left_col]
                    full_df[f"{exp_name}_{right_col}"] = df[right_col]
                    full_df[f"{exp_name}_{avg_col}"] = avg_series
                    avg_df[f"{exp_name}_{metric_name}"] = avg_series
                    compact_value = format_metric_summary(avg_series, df["epoch"])
                    if compact_value is not None:
                        compact_metrics.append((metric_name, compact_value))

                full_tables.append(full_df.set_index("epoch"))
                avg_tables.append(avg_df.set_index("epoch"))
                if compact_metrics:
                    # 常见情况只有一个指标，直接保留简洁数值；多个指标时显式标注名称。
                    compact_rows[exp_name] = (
                        compact_metrics[0][1]
                        if len(compact_metrics) == 1
                        else "; ".join(
                            f"{metric_name}: {value}"
                            for metric_name, value in compact_metrics
                        )
                    )

        training_time = read_training_time(train_xlsx)
        time_tables.append(pd.DataFrame({exp_name: [training_time]}))

        config_df = read_config(train_xlsx, exp_name)
        if config_df is not None:
            config_tables.append(config_df)

    final_full = pd.concat(full_tables, axis=1) if full_tables else pd.DataFrame()
    final_avg = pd.concat(avg_tables, axis=1) if avg_tables else pd.DataFrame()
    final_time = pd.concat(time_tables, axis=1) if time_tables else pd.DataFrame()
    final_config = (
        pd.concat(config_tables, axis=0)
        .pivot_table(index="param", columns="exp", values="value", aggfunc="first")
        if config_tables
        else pd.DataFrame()
    )

    # 指标表统一保留 4 位小数；训练时间和配置表保持原始内容
    final_full = final_full.round(4)
    final_avg = final_avg.round(4)
    compact_column = pd.Series(
        compact_rows,
        name=f"stage{stage}",
        dtype="object",
    )
    compact_column.index.name = "name"

    return (
        {
            f"s{stage}_full_metric": final_full,
            f"s{stage}_avg_metric": final_avg,
            f"s{stage}_training_time": final_time,
            f"s{stage}_all_config": final_config,
        },
        compact_column,
    )


def main():
    args = parse_args()
    root = args.root
    output = args.output or os.path.join(
        root,
        f"summary_{os.path.basename(os.path.abspath(root))}_all_stages.xlsx",
    )

    stage_files = discover_stage_files(root, args.stage)
    if not stage_files:
        stage_msg = "全部阶段" if args.stage is None else f"阶段 {args.stage}"
        print(f"未在 {root} 下发现 {stage_msg} 的 stage*_train.xlsx，未生成汇总文件")
        return

    print("将汇总以下文件：")
    for stage, files in stage_files.items():
        print(f"  Stage {stage}: {len(files)} 个文件")
        for path in files:
            print(f"    - {path}")

    if args.dry_run:
        print("dry-run 完成，未写出 xlsx")
        return

    sheets = {}
    compact_columns = []
    for stage, files in stage_files.items():
        stage_sheets, compact_column = summarize_stage(
            root, stage, files, args.metric
        )
        sheets.update(stage_sheets)
        compact_columns.append(compact_column)

    compact_summary = pd.concat(compact_columns, axis=1)
    compact_summary.index.name = "name"
    sheets["compact_summary"] = compact_summary

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name[:31])

        # 简表固定在最后一个 sheet，冻结表头和名称列并限制列宽，便于快速核对。
        compact_sheet = writer.sheets["compact_summary"]
        compact_sheet.freeze_panes = "B2"
        compact_sheet.auto_filter.ref = compact_sheet.dimensions
        for cells in compact_sheet.columns:
            max_length = max(
                len(str(cell.value)) if cell.value is not None else 0
                for cell in cells
            )
            compact_sheet.column_dimensions[cells[0].column_letter].width = min(
                max(max_length + 2, 12),
                60,
            )

    print(f"汇总完成: {output}")


if __name__ == "__main__":
    main()
