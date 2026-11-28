"""命令行入口：参数解析、串联、退出码。

M0 阶段只有 ``--version``；``run`` / ``check-mesh`` 待 ``case/`` 与 ``solver/`` 落地后接入，
在此之前不提供占位子命令，避免把「能跑但什么都没做」当成已实现。
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from pycfd import __version__


def build_parser() -> argparse.ArgumentParser:
    """构造参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="pycfd",
        description="基于 PyTorch 的有限体积 CFD 求解器",
    )
    parser.add_argument("--version", action="version", version=f"pycfd {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主函数，返回进程退出码。"""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
