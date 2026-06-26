from pathlib import Path
import sys


# 把要清理的目录写在这里，改这一行就行
TARGET_DIR = r"C:\Users\dy\Desktop\CMR_BASE\results\temp"


def main() -> int:
    target = Path(TARGET_DIR).expanduser().resolve()

    if not target.exists():
        print(f"路径不存在: {target}", file=sys.stderr)
        return 1

    # 递归查找目录下所有 .pth 文件
    files = sorted(p for p in target.rglob("*.pth") if p.is_file())
    if not files:
        print("未找到 .pth 文件")
        return 0

    # 先打印出来，避免误删
    print(f"找到 {len(files)} 个 .pth 文件：")
    for path in files:
        print(path)

    reply = input("确认删除？[y/N]: ").strip().lower()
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
