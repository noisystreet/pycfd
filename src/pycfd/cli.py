"""命令行入口：参数解析、串联、退出码。

已接入：``--version``、``mesh check``、``mesh info``、``run <case>``。

依赖方向：cli 位于最上层，可以 import ``mesh`` / ``case`` / ``solver``；反向不允许
（AGENTS.md §2.1）。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING

from pycfd import __version__
from pycfd.core.errors import CaseError, PyCfdError
from pycfd.mesh.check import check_mesh
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.unstructured import UnstructuredMesh

if TYPE_CHECKING:
    from pycfd.case.schema import Case
    from pycfd.solver.state import Conserved
    from pycfd.solver.time.integrate import StepCallback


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

    run = subcommands.add_parser("run", help="按算例文件推进并写出结果")
    run.add_argument("case", help="算例 TOML 路径")
    run.add_argument("--cfl", type=float, default=None, help="覆盖算例里的 CFL")
    run.add_argument("--t-end", type=float, default=None, dest="t_end", help="覆盖算例里的 t_end")
    run.add_argument(
        "--max-steps", type=int, default=None, dest="max_steps", help="覆盖算例里的 max_steps"
    )
    run.set_defaults(handler=_cmd_run)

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


def _make_step_callback(case: Case, mesh: UnstructuredMesh, every: int) -> StepCallback:
    """构造「每 N 步写一个 ``.vtu``」的回调。

    写盘逻辑只能由 cli 注入 —— ``solver/`` 不认识 `postprocess/`（AGENTS §2.1），
    ``integrate`` 只提供 ``on_step`` 这个挂载点。
    """
    from pycfd.postprocess import FieldSelection, write_vtu
    from pycfd.solver.eos import IdealGas

    eos = IdealGas(gamma=case.physics.gamma)
    selection = FieldSelection(names=case.output.fields, gamma=case.physics.gamma)

    def dump(step: int, _t: float, state: Conserved) -> None:
        if step % every:
            return
        write_vtu(
            case.output.dir / f"{case.name}_{step:06d}.vtu",
            mesh,
            state,
            eos.primitive(state),
            selection,
        )

    return dump


def _resolve_output_format(case: Case, mesh: StructuredMesh | UnstructuredMesh) -> str:
    """决定实际写出的场格式，并拒绝不可能的组合。

    两种容器**互不支持**对方的格式：

    - ``StructuredMesh`` 没有单元顶点连接 → 写不出 ``.vtu``
    - ``UnstructuredMesh`` 没有逻辑维度 ``shape`` → VTK StructuredGrid 写不出 ``.vts``

    所以 ``format`` 不是「想要什么」，而是「网格类型允许什么」。不匹配时直接报错，
    而不是悄悄换成另一种 —— 那会让用户以为配置生效了。
    """
    structured = isinstance(mesh, StructuredMesh)
    fmt = case.output.format
    if fmt == "both":
        return "vts" if structured else "vtu"
    if structured and fmt == "vtu":
        raise CaseError(
            f'{case.source}: [output] format = "vtu" 但网格是结构化的：'
            'StructuredMesh 不保留单元顶点连接，写不出 .vtu。请改 "vts" 或 "both"'
        )
    if not structured and fmt == "vts":
        raise CaseError(
            f'{case.source}: [output] format = "vts" 但网格是非结构的：'
            'VTK StructuredGrid 需要逻辑维度，非结构网格没有。请改 "vtu" 或 "both"'
        )
    return fmt


def _cmd_run(args: argparse.Namespace) -> int:
    """跑一个算例：解析 → 网格 → 初场 → 推进 → 写结果。

    各步骤都在函数内 import，理由同 ``_load_mesh``：只查 ``--version`` 时不该
    付出 torch / pyvista 的导入开销。

    ``--cfl`` / ``--t-end`` / ``--max-steps`` 三个覆盖项是给调试用的 —— 想先用
    小步长快跑一遍看是否稳定，不必改算例文件。
    """
    from pycfd.case import build_boundary_regions, build_initial, build_mesh, load_case
    from pycfd.core.runtime import Runtime
    from pycfd.mesh.structured import StructuredMesh
    from pycfd.mesh.unstructured import UnstructuredMesh
    from pycfd.postprocess import FieldSelection, write_residual_csv, write_vts
    from pycfd.solver.eos import IdealGas
    from pycfd.solver.time.integrate import IntegrateOptions, integrate

    case = load_case(args.case)
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)
    regions = build_boundary_regions(case, mesh)
    conserved = build_initial(case, mesh, runtime)

    t_end = args.t_end if args.t_end is not None else case.time.t_end
    if t_end is None:
        raise CaseError(
            f"{case.source}: [time] 没有 t_end；run 需要显式时长"
            "（加 --t-end，或在算例里给出 t_end）"
        )

    options = IntegrateOptions(
        gamma=case.physics.gamma,
        cfl=args.cfl if args.cfl is not None else case.time.cfl,
        t_end=t_end,
        max_steps=args.max_steps if args.max_steps is not None else case.time.max_steps,
        residual_tol=case.time.residual_tol,
        scheme=case.time.scheme,
        reconstruction=case.numerics.reconstruction,
        limiter=case.numerics.limiter,
    )
    # 每 N 步输出一次场快照（写盘逻辑由 _make_step_callback 注入）
    every = case.output.every
    on_step = (
        _make_step_callback(case, mesh, every)
        if every is not None and isinstance(mesh, UnstructuredMesh)
        else None
    )

    final, report = integrate(
        conserved,
        mesh.faces,
        options,
        # MUSCL 需要 StructuredMesh.shape；一阶路径下 mesh 可为 None
        mesh=mesh if isinstance(mesh, StructuredMesh) else None,
        boundary_regions=regions,
        on_step=on_step,
    )

    # 非结构的场输出走 on_step 逐帧写 .vtu；这里说明末态有没有写、写到哪
    out_format = _resolve_output_format(case, mesh)
    field_line = "（未配置 [output].every；非结构网格不写末态场）"
    if out_format == "vts" and isinstance(mesh, StructuredMesh):
        primitive = IdealGas(gamma=case.physics.gamma).primitive(final)
        vts_path = write_vts(
            case.output.dir / f"{case.name}.vts",
            mesh,
            final,
            primitive,
            FieldSelection(names=case.output.fields, gamma=case.physics.gamma),
        )
        field_line = str(vts_path)
    elif every is not None:
        field_line = f"每 {every} 步一帧 → {case.output.dir}/"

    print(f"算例        {case.name}（{case.source}）")
    shape_text = f"shape={mesh.shape} / " if isinstance(mesh, StructuredMesh) else ""
    print(f"网格        {shape_text}{len(mesh.cells)} 单元 / {len(mesh.faces)} 面")
    print(f"推进        {report.steps} 步，t = {report.time:.6g} / {t_end:.6g}")
    print(f"残差 RMS    {report.residual_rms:.6e}（相对首步 {report.relative_residual:.3e}）")
    # 中性表述：瞬态算例（Sod 等）残差不趋于零是正常的，稳态算例才有收敛含义。
    # 这里只报「是否达到判据」，不替用户下「结果好坏」的结论。
    reached = "达到" if report.converged else "未达到"
    print(f"收敛判据    {reached} residual_tol={case.time.residual_tol:g}")
    print(f"场          {field_line}")

    if case.output.residual_csv:
        csv_path = write_residual_csv(case.output.dir / "residual.csv", report.history)
        print(f"残差曲线    {csv_path}")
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
