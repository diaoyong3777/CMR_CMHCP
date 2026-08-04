"""按顺序运行 paper_experiments 下的三个正式实验脚本。"""

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_MODULES = [
    ("超参数分析", "paper_experiments.run_hyperparameter_analysis"),
    ("阶段消融", "paper_experiments.run_stage_ablation"),
    ("主实验", "paper_experiments.run_main_results"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="依次运行超参数分析、阶段消融和论文主实验")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="某个脚本失败后继续运行后续脚本；默认立即停止",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印将执行的命令，不启动训练",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    failures = []

    for index, (name, module) in enumerate(EXPERIMENT_MODULES, start=1):
        command = [sys.executable, "-m", module]
        print("\n" + "=" * 70, flush=True)
        print(f"[{index}/{len(EXPERIMENT_MODULES)}] 开始{name}: {' '.join(command)}", flush=True)
        print("=" * 70, flush=True)

        if args.dry_run:
            continue

        result = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        if result.returncode == 0:
            print(f"[{index}/{len(EXPERIMENT_MODULES)}] {name}运行完成", flush=True)
            continue

        failures.append((name, result.returncode))
        print(f"{name}运行失败，退出码: {result.returncode}", file=sys.stderr, flush=True)
        if not args.continue_on_error:
            return result.returncode

    if failures:
        details = ", ".join(f"{name}(退出码 {code})" for name, code in failures)
        print(f"全部脚本已调度，但以下任务失败: {details}", file=sys.stderr)
        return 1

    if args.dry_run:
        print("\n执行顺序检查完成，未启动训练。", flush=True)
    else:
        print("\n三个论文实验脚本均已运行完成。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
