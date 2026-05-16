from copy import deepcopy
from pathlib import Path
import datetime
import time

import pandas as pd
import torch

from config import Config
from main import run_pipeline


ROOT = Path("results/ablation_results/stage134_tp07_w1010")
WORK_DIR = ROOT / "_work"
OUT_FILE = ROOT / "stage134_tp07_w1010_all_results.xlsx"
LOG_FILE = ROOT / "ablation.log"

DATASETS = ("flickr25k", "coco2017", "nuswide")
HASH_DIMS = (16, 32, 64)
STAGE_IDS = (1, 3, 4)

TEMPERATURE = 0.7
LOSS_WEIGHTS = [1, 0.1, 0]

# Keep model saving on during one experiment because later stages load stage 1/3.
# The .pth files are removed after each experiment to keep disk usage low.
CLEAN_PTH_AFTER_EACH_EXP = True
CLEAN_STAGE_XLSX_AFTER_COLLECT = True
SLEEP_SECONDS = 5


def build_stages(config):
    stages = {}
    for stage_id in STAGE_IDS:
        stage_cfg = deepcopy(config.stages[stage_id])
        stage_cfg["enable"] = True
        stages[stage_id] = stage_cfg
    return stages


def make_config(dataset, hash_dim):
    config = Config(
        mode="train",
        dataset=dataset,
        hash_model="MLP",
        hash_dim=hash_dim,
        hash_dim_list=[hash_dim],
        train_stage=0,
        result_dir=str(WORK_DIR),
        temperature=TEMPERATURE,
        loss_weights=LOSS_WEIGHTS,
        need_tensorboard=False,
        save_model=True,
        save_just_best=True,
    )
    config.stages = build_stages(config)
    config.log_dir = str(LOG_FILE)
    return config


def read_stage_excel(exp_name, dataset, hash_dim, stage_id):
    path = WORK_DIR / f"stage{stage_id}_train.xlsx"
    if not path.exists():
        print(f"[WARN] missing stage excel: {path}")
        return None

    metrics = pd.read_excel(path, sheet_name="metrics_by_epoch")
    metrics.insert(0, "stage", stage_id)
    metrics.insert(0, "hash_dim", hash_dim)
    metrics.insert(0, "dataset", dataset)
    metrics.insert(0, "exp", exp_name)

    summary = pd.read_excel(path, sheet_name="summary")
    summary.insert(0, "stage", stage_id)
    summary.insert(0, "hash_dim", hash_dim)
    summary.insert(0, "dataset", dataset)
    summary.insert(0, "exp", exp_name)

    config_df = pd.read_excel(path, sheet_name="config")
    config_df.insert(0, "stage", stage_id)
    config_df.insert(0, "hash_dim", hash_dim)
    config_df.insert(0, "dataset", dataset)
    config_df.insert(0, "exp", exp_name)

    return metrics, summary, config_df


def collect_experiment(exp_name, dataset, hash_dim, tables):
    for stage_id in STAGE_IDS:
        stage_tables = read_stage_excel(exp_name, dataset, hash_dim, stage_id)
        if stage_tables is None:
            continue
        metrics, summary, config_df = stage_tables
        tables["metrics"].append(metrics)
        tables["summary"].append(summary)
        tables["config"].append(config_df)

        best_row = {
            "exp": exp_name,
            "dataset": dataset,
            "hash_dim": hash_dim,
            "stage": stage_id,
        }
        for _, row in summary.iterrows():
            best_row[str(row["key"])] = row["value"]
        tables["best"].append(best_row)


def write_master_excel(tables):
    ROOT.mkdir(parents=True, exist_ok=True)
    metrics = pd.concat(tables["metrics"], ignore_index=True) if tables["metrics"] else pd.DataFrame()
    summary = pd.concat(tables["summary"], ignore_index=True) if tables["summary"] else pd.DataFrame()
    config_df = pd.concat(tables["config"], ignore_index=True) if tables["config"] else pd.DataFrame()
    best = pd.DataFrame(tables["best"])

    with pd.ExcelWriter(OUT_FILE, engine="openpyxl") as writer:
        best.to_excel(writer, sheet_name="best_summary", index=False)
        metrics.to_excel(writer, sheet_name="metrics_by_epoch", index=False)
        summary.to_excel(writer, sheet_name="summary_long", index=False)
        config_df.to_excel(writer, sheet_name="config_long", index=False)

    print(f"[OK] master excel updated: {OUT_FILE}")


def load_existing_tables():
    if not OUT_FILE.exists():
        return {
            "metrics": [],
            "summary": [],
            "config": [],
            "best": [],
        }

    return {
        "metrics": [pd.read_excel(OUT_FILE, sheet_name="metrics_by_epoch")],
        "summary": [pd.read_excel(OUT_FILE, sheet_name="summary_long")],
        "config": [pd.read_excel(OUT_FILE, sheet_name="config_long")],
        "best": pd.read_excel(OUT_FILE, sheet_name="best_summary").to_dict("records"),
    }


def completed_experiments(tables):
    return {
        (row["dataset"], int(row["hash_dim"]))
        for row in tables["best"]
        if int(row["stage"]) == 4
    }


def is_inside(path, root):
    path = path.resolve()
    root = root.resolve()
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def cleanup_after_collect():
    if CLEAN_PTH_AFTER_EACH_EXP and WORK_DIR.exists():
        for path in WORK_DIR.rglob("*.pth"):
            if path.is_file() and is_inside(path, WORK_DIR):
                path.unlink()

    if CLEAN_STAGE_XLSX_AFTER_COLLECT:
        for stage_id in STAGE_IDS:
            path = WORK_DIR / f"stage{stage_id}_train.xlsx"
            if path.exists() and is_inside(path, WORK_DIR):
                path.unlink()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    tables = load_existing_tables()
    completed = completed_experiments(tables)

    experiments = [
        (dataset, hash_dim)
        for dataset in DATASETS
        for hash_dim in HASH_DIMS
    ]

    for idx, (dataset, hash_dim) in enumerate(experiments, start=1):
        if (dataset, hash_dim) in completed:
            print(f"[SKIP] {dataset}_{hash_dim}bit already exists in {OUT_FILE}")
            continue

        exp_name = f"{dataset}_{hash_dim}bit"
        config = make_config(dataset, hash_dim)

        print("\n" + "=" * 80)
        print(f"[{idx}/{len(experiments)}] {exp_name}")
        print(f"stages={STAGE_IDS}, temperature={TEMPERATURE}, loss_weights={LOSS_WEIGHTS}")
        print(f"work_dir={WORK_DIR}")
        print("=" * 80)

        start_time = datetime.datetime.now()
        cleanup_after_collect()
        run_pipeline(config, config.stages)
        elapsed = datetime.datetime.now() - start_time

        collect_experiment(exp_name, dataset, hash_dim, tables)
        write_master_excel(tables)
        cleanup_after_collect()

        print(f"[DONE] {exp_name}, elapsed: {elapsed}")
        time.sleep(SLEEP_SECONDS)


if __name__ == "__main__":
    main()
