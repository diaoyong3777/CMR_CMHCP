import argparse
import sys
from collections import defaultdict
from pathlib import Path


# 默认清理目录，可通过命令行 --target 覆盖
TARGET_DIR = r"./results/"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="删除指定目录下的 .pth 权重文件")
    parser.add_argument(
        "--target",
        default=TARGET_DIR,
        help="要清理的根目录，默认 ./results/",
    )
    parser.add_argument(
        "--keyword",
        "-k",
        action="append",
        default=[],
        help="只删除目录名包含该关键词的 .pth 文件，可重复传入",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只预览将要删除的文件，不真正删除",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="跳过确认，直接删除",
    )
    return parser.parse_args()


def match_keywords(path: Path, keywords: list[str]) -> bool:
    if not keywords:
        return True

    # 只匹配目录层级，避免文件名偶然包含关键词导致误删
    dir_parts = [part.lower() for part in path.parent.parts]
    keywords = [keyword.lower() for keyword in keywords]
    return any(keyword in part for keyword in keywords for part in dir_parts)


def main() -> int:
    args = parse_args()
    target = Path(args.target).expanduser().resolve()

    if not target.exists():
        print(f"路径不存在: {target}", file=sys.stderr)
        return 1

    # 递归查找目录下所有 .pth 文件，并按目录关键词过滤
    files = sorted(
        p for p in target.rglob("*.pth")
        if p.is_file() and match_keywords(p, args.keyword)
    )
    if not files:
        print("未找到符合条件的 .pth 文件")
        return 0

    # 先按目录分组打印出来，方便确认是否命中正确实验目录
    grouped_files = defaultdict(list)
    for path in files:
        grouped_files[path.parent].append(path)

    print(f"找到 {len(files)} 个 .pth 文件：")
    for directory, paths in sorted(grouped_files.items()):
        print(f"\n目录: {directory}")
        for path in paths:
            print(f"  - {path.name}")

    if args.dry_run:
        print("\n当前是预览模式，未执行删除")
        return 0

    if not args.yes:
        reply = input("确认删除？[y/N]: ").strip().lower()
    else:
        reply = "yes"

    if reply not in {"y", "yes"}:
        print("已取消")
        return 0

    # 逐个删除，失败就继续处理下一个
    deleted = 0
    for path in files:
        try:
            path.unlink()
            deleted += 1
            print(f"已删除: {path}")
        except OSError as exc:
            print(f"删除失败: {path} ({exc})", file=sys.stderr)

    print(f"完成，共删除 {deleted} 个 .pth 文件")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
