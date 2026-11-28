#!/usr/bin/env python3
"""commit-msg 钩子：校验提交信息符合 Conventional Commits（AGENTS.md §5）。

不做「猜意图」的自动改写，只做拒绝 + 提示：提交信息是给人看的记录，
让工具代笔会削弱它作为决策日志的价值。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# 与 AGENTS.md §5 的类型清单保持一致
TYPES = ("feat", "fix", "refactor", "perf", "test", "docs", "chore", "build", "ci", "style", "revert")

PATTERN = re.compile(
    r"^(?P<type>" + "|".join(TYPES) + r")"
    r"(?:\((?P<scope>[a-z0-9][a-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<subject>.+)$"
)

# 允许直接放行的提交（合并 / 修复历史）
ALLOW_PREFIXES = ("Merge ", "Revert ", "fixup! ", "squash! ", "amend! ")

HELP = """提交信息不符合 Conventional Commits。

格式：<type>(<scope>): <subject>

  <type>  必填，取值：{types}
  <scope> 可选，小写，如 mesh、solver、cli
  !       可选，表示破坏性变更
  <subject> 必填，一句话说明做了什么

示例：
  feat(mesh): 实现结构化 1D 网格生成
  fix(solver): 修正边界面散射到 -1 索引的问题
  docs: 补充 DATA_MODEL 中 1D 体积约定
""".format(types=" | ".join(TYPES))


def first_meaningful_line(text: str) -> str:
    """取第一条非空、非注释行（git 会把注释行放在消息末尾）。"""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return ""


def main(argv: list[str] | None = None) -> int:
    """校验 commit message 文件，返回退出码。"""
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("用法：check_commit_msg.py <COMMIT_MSG_FILE>", file=sys.stderr)
        return 2

    path = Path(args[0])
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"无法读取提交信息文件：{exc}", file=sys.stderr)
        return 2

    subject = first_meaningful_line(text)
    if not subject:
        print("提交信息为空。", file=sys.stderr)
        return 1

    if subject.startswith(ALLOW_PREFIXES):
        return 0

    match = PATTERN.match(subject)
    if not match:
        print(HELP, file=sys.stderr)
        print(f"实际提交信息：{subject}", file=sys.stderr)
        return 1

    body_subject = match.group("subject").strip()
    if not body_subject:
        print("提交信息缺少 subject。", file=sys.stderr)
        return 1
    if body_subject.endswith("。"):
        print("提示：subject 建议不加句号（中文提交同样适用）。", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
