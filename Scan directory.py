"""
目录扫描工具
============
输入文件夹路径，输出所有文件名、类型和目录结构

使用方法:
1. 修改下方的 TARGET_DIR 为你要扫描的目录
2. 运行脚本
"""

import os
from pathlib import Path
from collections import defaultdict

# ==================== 配置 ====================
# 修改这里为你要扫描的目录
TARGET_DIR = r"D:\PythonProject3"

# 是否显示文件内容预览（针对 .py 文件）
SHOW_PREVIEW = False
PREVIEW_LINES = 10

# 要忽略的目录
IGNORE_DIRS = {'.git', '__pycache__', '.idea', 'node_modules', '.venv', 'venv',
               'env', '.eggs', '*.egg-info', 'dist', 'build', '.tox', '.pytest_cache'}

# 要忽略的文件
IGNORE_FILES = {'.gitignore', '.DS_Store', 'Thumbs.db'}


def scan_directory(root_path):
    """
    扫描目录并返回文件信息
    """
    root_path = Path(root_path)

    if not root_path.exists():
        print(f"❌ 路径不存在: {root_path}")
        return None

    if not root_path.is_dir():
        print(f"❌ 不是目录: {root_path}")
        return None

    # 统计信息
    stats = {
        'total_files': 0,
        'total_dirs': 0,
        'by_extension': defaultdict(list),
        'all_files': [],
        'tree': []
    }

    # 遍历目录
    for dirpath, dirnames, filenames in os.walk(root_path):
        # 过滤忽略的目录
        dirnames[:] = [d for d in dirnames if d not in IGNORE_DIRS and not d.endswith('.egg-info')]

        rel_path = Path(dirpath).relative_to(root_path)
        depth = len(rel_path.parts)

        # 添加目录到树
        if depth > 0:
            indent = "│   " * (depth - 1) + "├── "
            stats['tree'].append(f"{indent}{Path(dirpath).name}/")
            stats['total_dirs'] += 1

        # 处理文件
        for filename in sorted(filenames):
            if filename in IGNORE_FILES:
                continue

            filepath = Path(dirpath) / filename
            rel_filepath = filepath.relative_to(root_path)

            # 获取扩展名
            ext = filepath.suffix.lower() if filepath.suffix else '(无扩展名)'

            # 获取文件大小
            try:
                size = filepath.stat().st_size
            except:
                size = 0

            # 记录文件信息
            file_info = {
                'name': filename,
                'path': str(rel_filepath),
                'full_path': str(filepath),
                'extension': ext,
                'size': size
            }

            stats['all_files'].append(file_info)
            stats['by_extension'][ext].append(file_info)
            stats['total_files'] += 1

            # 添加到树
            file_indent = "│   " * depth + "├── "
            stats['tree'].append(f"{file_indent}{filename}")

    return stats


def format_size(size):
    """格式化文件大小"""
    if size < 1024:
        return f"{size} B"
    elif size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    else:
        return f"{size / (1024 * 1024):.1f} MB"


def print_results(stats, root_path):
    """打印扫描结果"""
    print("=" * 70)
    print(f"目录扫描结果: {root_path}")
    print("=" * 70)

    # 1. 基本统计
    print(f"\n📊 基本统计:")
    print(f"   总文件数: {stats['total_files']}")
    print(f"   总目录数: {stats['total_dirs']}")

    # 2. 按扩展名统计
    print(f"\n📁 按文件类型统计:")
    print("-" * 50)

    sorted_exts = sorted(stats['by_extension'].items(),
                         key=lambda x: len(x[1]), reverse=True)

    for ext, files in sorted_exts:
        total_size = sum(f['size'] for f in files)
        print(f"   {ext:15s}: {len(files):4d} 个文件 ({format_size(total_size)})")

    # 3. 目录树
    print(f"\n🌳 目录结构:")
    print("-" * 50)
    print(f"{Path(root_path).name}/")
    for line in stats['tree'][:100]:  # 限制显示前100行
        print(line)
    if len(stats['tree']) > 100:
        print(f"   ... 还有 {len(stats['tree']) - 100} 行")

    # 4. Python 文件列表（重点）
    py_files = stats['by_extension'].get('.py', [])
    if py_files:
        print(f"\n🐍 Python 文件列表 ({len(py_files)} 个):")
        print("-" * 50)
        for f in sorted(py_files, key=lambda x: x['path']):
            print(f"   {f['path']}")

    # 5. 其他重要文件
    important_exts = ['.md', '.rst', '.txt', '.yml', '.yaml', '.json', '.cfg', '.ini', '.toml']
    print(f"\n📄 配置/文档文件:")
    print("-" * 50)
    for ext in important_exts:
        files = stats['by_extension'].get(ext, [])
        for f in files:
            print(f"   {f['path']}")


def export_to_file(stats, root_path, output_file='directory_scan_result.txt'):
    """导出结果到文件"""
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"目录扫描结果: {root_path}\n")
        f.write("=" * 70 + "\n\n")

        # 所有文件列表
        f.write("所有文件列表:\n")
        f.write("-" * 50 + "\n")
        for file_info in sorted(stats['all_files'], key=lambda x: x['path']):
            f.write(f"{file_info['extension']:10s} | {file_info['path']}\n")

        # 目录树
        f.write("\n\n目录结构:\n")
        f.write("-" * 50 + "\n")
        f.write(f"{Path(root_path).name}/\n")
        for line in stats['tree']:
            f.write(line + "\n")

    print(f"\n✅ 结果已导出到: {output_file}")


def show_python_file_preview(stats, max_files=5):
    """显示 Python 文件的内容预览"""
    py_files = stats['by_extension'].get('.py', [])

    if not py_files:
        return

    print(f"\n📝 Python 文件内容预览 (前 {max_files} 个):")
    print("=" * 70)

    for f in py_files[:max_files]:
        print(f"\n--- {f['path']} ---")
        try:
            with open(f['full_path'], 'r', encoding='utf-8') as file:
                lines = file.readlines()[:PREVIEW_LINES]
                for i, line in enumerate(lines, 1):
                    print(f"{i:3d} | {line.rstrip()}")
                if len(lines) == PREVIEW_LINES:
                    print("    | ...")
        except Exception as e:
            print(f"    无法读取: {e}")


# ==================== 主程序 ====================

if __name__ == "__main__":
    print("🔍 开始扫描目录...")
    print(f"   目标: {TARGET_DIR}\n")

    # 扫描目录
    stats = scan_directory(TARGET_DIR)

    if stats:
        # 打印结果
        print_results(stats, TARGET_DIR)

        # 导出到文件
        export_to_file(stats, TARGET_DIR)

        # 显示预览（可选）
        if SHOW_PREVIEW:
            show_python_file_preview(stats)

        print("\n" + "=" * 70)
        print("✅ 扫描完成!")
        print("=" * 70)