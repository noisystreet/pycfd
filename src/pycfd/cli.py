"""命令行入口：参数解析、串联、退出码。

已接入：``--version``、``mesh check``、``mesh info``。
``run <case>`` 待 ``case/`` 与 ``solver/`` 落地后接入 —— 在此之前不提供占位子命令，
避免把「能跑但什么都没做」当成已实现。

依赖方向：cli 位于最上层，可以 import ``mesh`` / ``case`` / ``solver``；反向不允许
（AGENTS.md §2.1）。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pycfd import __version__
from pycfd.core.errors import PyCfdError
from pycfd.mesh.check import check_mesh
from pycfd.mesh.unstructured import UnstructuredMesh


def build_parser() -> argparse.ArgumentParser:
    """构造参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="pycfd",
        description="基于 PyTorch 的有限体积 CFD 求解器",
    )
    parser.add_argument("--version", action="version", version=f"pycfd {__version__}")

    subcommands = parser.add_subparsers(dest="command", metavar="<command>")

    # 用子命令组而不是平铺的 check-mesh：网格侧后续能力（信息统计、格式转换）
    # 都归到 mesh 下，不占用顶层命名空间。
    mesh = subcommands.add_parser("mesh", help="网格校验与统计")
    actions = mesh.add_subparsers(dest="mesh_action", metavar="<action>")

    check = actions.add_parser("check", help="读取网格并跑全部几何自检")
    _add_load_options(check)
    check.add_argument(
        "--strict",
        action="store_true",
        help="首个问题即失败；默认收集全部问题后一次性报告",
    )
    check.set_defaults(handler=_cmd_mesh_check)

    info = actions.add_parser("info", help="打印网格规模与总体积")
    _add_load_options(info)
    info.set_defaults(handler=_cmd_mesh_info)

    return parser


def _add_load_options(parser: argparse.ArgumentParser) -> None:
    """``mesh`` 各子命令共用的读取参数。"""
    parser.add_argument("path", help="网格文件路径（当前支持 CGNS）")
    parser.add_argument("--device", default="cpu", help="cpu / cuda / cuda:N（默认 cpu）")
    parser.add_argument("--dtype", default="float64", help="float64 / float32（默认 float64）")


def _load_mesh(args: argparse.Namespace) -> UnstructuredMesh:
    """按命令行参数读取网格。

    函数内 import：``loaders`` 会拉起 numpy，VTK 则在它内部按需导入。放在这里
    可以避免「只查 ``--version``」也要付出这些导入开销。
    """
    from pycfd.core.runtime import Runtime
    from pycfd.mesh.loaders import load_cgns

    return load_cgns(args.path, Runtime.from_spec(args.dtype, args.device))


def _cmd_mesh_check(args: argparse.Namespace) -> int:
    """跑全部几何自检；任一问题即返回非零退出码。"""
    mesh = _load_mesh(args)
    problems = check_mesh(mesh, strict=args.strict)
    if problems:
        print(f"网格校验未通过（{len(problems)} 项）：", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1

    n_interior = mesh.faces.n_interior
    print(
        f"网格校验通过：{len(mesh.cells)} 单元 / {len(mesh.faces)} 面"
        f"（内部 {n_interior}）/ {len(mesh.patches)} 边界分组"
    )
    return 0


def _cmd_mesh_info(args: argparse.Namespace) -> int:
    """打印网格规模与总体积。不做校验 —— 想验就显式跑 ``mesh check``。"""
    mesh = _load_mesh(args)
    n_faces = len(mesh.faces)
    n_interior = mesh.faces.n_interior
    total_volume = float(mesh.cells.volume.sum().item())

    print(f"单元数      {len(mesh.cells)}")
    print(f"面数        {n_faces}")
    print(f"内部面      {n_interior}")
    print(f"边界面      {n_faces - n_interior}")
    print(f"边界分组    {len(mesh.patches)}")
    print(f"总体积      {total_volume:.6e} m^3")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主函数，返回进程退出码。

    退出码：0 成功；1 校验未通过或运行期错误；2 为 argparse 自身的用法错误。
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    handler = getattr(args, "handler", None)
    if handler is None:
        # 无参数、或 ``mesh`` 后没跟动作：打印帮助并成功返回。
        parser.print_help()
        return 0

    try:
        return int(handler(args))
    except PyCfdError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
