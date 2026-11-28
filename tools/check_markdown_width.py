#!/usr/bin/env python3
"""Markdown 行宽检查：防止文档出现超长行，避免 diff 噪声与 Agent 读取困难。

按**显示宽度**计量（东亚宽字符算 2 列），因为中文文档的「字符数」会低估实际宽度。

已有文档可能存在超长行。为让检查能从今天起生效而不必先重排全部历史文档，
支持基线豁免：``--write-baseline`` 把当前全部超长行记入基线，之后只对
**新增**的超长行报错。基线以行内容哈希记录，因此行号漂移不会误报。

无法避免的长行（长 URL、宽表格）可用行尾注释 ``<!-- md-width-ok -->`` 单行豁免。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

BASELINE_VERSION = 1
DEFAULT_MAX_WIDTH = 120
ALLOW_MARKER = "<!-- md-width-ok -->"
#: 扫描时跳过的目录。``agent_space`` 存放 Agent 的临时测试文件与草稿文档，
#: 其中难免有超长行，不应让这类临时内容阻塞 lint-docs。
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    "output",
    "agent_space",
}


def display_width(line: str) -> int:
    """按显示列计算宽度：East Asian Wide/Fullwidth 记 2 列。"""
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in line)


def line_fingerprint(line: str) -> str:
    """行内容指纹。用 strip 后的内容，避免尾随空白变化导致基线失效。"""
    return hashlib.sha1(line.strip().encode("utf-8")).hexdigest()[:16]


def iter_markdown_files(roots: list[Path]) -> list[Path]:
    """收集待检查的 Markdown 文件。"""
    found: list[Path] = []
    for root in roots:
        if root.is_file():
            found.append(root)
            continue
        for path in sorted(root.rglob("*.md")):
            if SKIP_DIRS.intersection(path.parts):
                continue
            found.append(path)
    return sorted(set(found))


def scan_file(path: Path, max_width: int) -> list[tuple[int, int, str, str]]:
    """扫描单个文件，返回 [(行号, 显示宽度, 指纹, 行内容), ...]。"""
    violations: list[tuple[int, int, str, str]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return violations
    for lineno, line in enumerate(text.splitlines(), 1):
        if ALLOW_MARKER in line:
            continue
        width = display_width(line)
        if width > max_width:
            violations.append((lineno, width, line_fingerprint(line), line))
    return violations


def load_baseline(path: Path) -> dict[str, set[str]]:
    """读取基线：``{相对路径: {行指纹, ...}}``。文件不存在时视为空基线。"""
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if data.get("version") != BASELINE_VERSION:
        return {}
    return {k: set(v) for k, v in data.get("files", {}).items()}


def dump_baseline(path: Path, files: dict[str, list[str]], max_width: int) -> None:
    """写出基线文件（键排序，便于 diff）。"""
    payload = {
        "version": BASELINE_VERSION,
        "max_width": max_width,
        "note": "历史文档的超长行豁免清单。用 tools/check_markdown_width.py --write-baseline 更新。",
        "files": {k: sorted(set(v)) for k, v in sorted(files.items()) if v},
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _relative(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def main(argv: list[str] | None = None) -> int:
    """命令行入口，返回退出码（0 通过 / 1 发现超长行）。"""
    parser = argparse.ArgumentParser(description="Markdown 行宽检查")
    parser.add_argument("paths", nargs="*", default=["."], help="检查路径（默认当前目录）")
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH, help="最大显示列宽")
    parser.add_argument("--baseline", default=".markdown-width-baseline.json", help="基线文件")
    parser.add_argument("--write-baseline", action="store_true", help="重写基线后退出")
    args = parser.parse_args(argv)

    roots = [Path(p) for p in (args.paths or ["."])]
    base_dir = Path(".")
    baseline_path = Path(args.baseline)

    files = iter_markdown_files(roots)

    if args.write_baseline:
        collected: dict[str, list[str]] = {}
        for path in files:
            for _lineno, _width, fingerprint, _line in scan_file(path, args.max_width):
                collected.setdefault(_relative(path, base_dir), []).append(fingerprint)
        dump_baseline(baseline_path, collected, args.max_width)
        total = sum(len(v) for v in collected.values())
        print(f"已写入基线：{baseline_path}（{len(collected)} 个文件，{total} 行豁免）")
        return 0

    baseline = load_baseline(baseline_path)
    failures = 0
    for path in files:
        rel = _relative(path, base_dir)
        exempt = baseline.get(rel, set())
        for lineno, width, fingerprint, line in scan_file(path, args.max_width):
            if fingerprint in exempt:
                continue
            failures += 1
            preview = line.strip()
            if len(preview) > 80:
                preview = preview[:77] + "..."
            print(f"{rel}:{lineno}: 行宽 {width} > {args.max_width} 显示列：{preview}")

    if failures:
        print(
            f"\n共 {failures} 处超长行。请在语义边界处换行；"
            f"确需保留的长行可在行尾加 {ALLOW_MARKER}。"
        )
        return 1
    print(f"Markdown 行宽检查通过（{len(files)} 个文件，上限 {args.max_width} 显示列）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
