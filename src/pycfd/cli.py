"""命令行入口：参数解析、串联、退出码。

已接入：``--version``、``mesh check``、``mesh info``、``run <case>``。

依赖方向：cli 位于最上层，可以 import ``mesh`` / ``case`` / ``solver``；反向不允许
（AGENTS.md §2.1）。
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pycfd import __version__
from pycfd.core.errors import CaseError, PyCfdError
from pycfd.mesh.check import check_mesh
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.unstructured import UnstructuredMesh

if TYPE_CHECKING:
    from pycfd.case.schema import Case
    from pycfd.postprocess.residual import ResidualLog
    from pycfd.solver.state import Conserved
    from pycfd.solver.time.integrate import IntegrationReport, StepCallback

    #: 残差画图函数（``postprocess.plot_residual``）；单独起名是为了在
    #: ``_plot_quietly`` 里当参数传，避免每步重复 import。
    PlotFn = Callable[..., Path]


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
    run.add_argument(
        "--t-end",
        type=float,
        default=None,
        dest="t_end",
        help="覆盖算例里的 t_end（单位 s；有 [freestream] 时按物理秒，内部除以 t_ref）",
    )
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


@dataclass(frozen=True, slots=True)
class _Frame:
    """一帧场输出：``(步号, 物理时间, 文件路径)``。

    带步号是为了判断「末态是不是已经被 ``every`` 写过」。同一个时刻写两帧，在
    ``series.pvd`` 里就是两条 ``timestep`` 相同的记录 —— ParaView 会当成两个不同
    的时间点，内容却一模一样。
    """

    step: int
    time: float
    path: Path


def _make_step_callback(
    case: Case,
    mesh: UnstructuredMesh | None,
    every: int | None,
    frames: list[_Frame],
    log: ResidualLog | None,
    plot_every: int,
) -> StepCallback:
    """构造每步的输出回调：残差增量写盘 + 周期性出图 + 每 N 步写 ``.vtu``。

    写盘逻辑只能由 cli 注入 —— ``solver/`` 不认识 `postprocess/`（AGENTS §2.1），
    ``integrate`` 只提供 ``on_step`` 这个挂载点。

    Args:
        every: 每多少步落一帧流场；``None`` 表示不落帧（只记残差）。
        plot_every: 每多少步刷新一次残差图。与 ``every`` 分开是因为没有逐帧输出时
            仍然要能看到残差曲线。
    """
    from pycfd.postprocess import FieldSelection, plot_residual, write_vtu
    from pycfd.solver.eos import IdealGas

    eos = IdealGas(gamma=case.physics.gamma)
    # 写盘的时间一律是**物理秒**（有 [freestream] 时乘 t_ref = 1/U_ref），与算例里
    # [time].t_end 的写法同口径：residual.csv 的 time 列与 series.pvd 的 timestep
    # 都取自这里，别处不要再换算。
    time_scale = case.scales.time if case.scales is not None else 1.0
    # 默认输出**有量纲**量（Pa / K / m·s⁻¹）：求解器内部一律无量纲（ADR 0003），
    # 但用户打开 ParaView 时看到的是物理量。算例没给 [freestream] 时 case.scales
    # 为 None（参考量无从推导，如纯无量纲的 Sod），自动退回内部无量纲值。
    selection = FieldSelection(
        names=case.output.fields, gamma=case.physics.gamma, scales=case.scales
    )

    def dump(step: int, t: float, state: Conserved, residual_rms: float) -> None:
        t = t * time_scale  # 求解器口径 t* → 物理秒
        if log is not None:
            log.append(step, t, residual_rms)
            if step % plot_every == 0:
                _plot_quietly(case, log, plot_residual)
        if every is None or mesh is None or step % every:
            return
        path = write_vtu(
            case.output.dir / f"{case.name}_{step:06d}.vtu",
            mesh,
            state,
            eos.primitive(state),
            selection,
        )
        frames.append(_Frame(step=step, time=t, path=path))

    return dump


def _plot_quietly(case: Case, log: ResidualLog, plot: PlotFn) -> None:
    """刷新残差图；**失败不许中断推进**。

    matplotlib 是可选依赖，缺了算例也该继续算 —— 不能因为画不出图就把几十分钟的
    推进扔掉。第一次失败时警告一次，之后静默（避免每 500 步刷一屏）。
    """
    if getattr(_plot_quietly, "_warned", False):
        return
    try:
        plot(case.output.dir / "residual.png", log.steps, title=case.name)
    except Exception as exc:
        _plot_quietly._warned = True  # type: ignore[attr-defined]
        print(f"警告        残差图未生成（{type(exc).__name__}: {exc}），算例继续")


def _finish_residual_log(case: Case, log: ResidualLog) -> None:
    """收尾残差日志并把产出路径报给用户。

    CSV 是**每步增量写**的，所以这里只关闭句柄 —— 再拿 ``report.history`` 回灌一遍
    等于把运行期间已经写好的文件整个重写，既浪费又可能因中途被 kill 而丢掉已有内容。
    """
    csv_path = log.close()
    print(f"残差曲线    {csv_path}（{len(log.steps)} 步，增量写）")
    png = case.output.dir / "residual.png"
    if png.exists():
        print(f"残差图片    {png}")


def _with_progress(on_step: StepCallback | None, max_steps: int | None) -> StepCallback | None:
    """把「每 N 步打一行进度」套在已有的 ``on_step`` 外层。

    长算例（几万步、几十分钟）只看结束时报的那一行残差，等于**没有趋势**：
    既判断不了「还在下降吗」，也判断不了「卡住了吗」。所以运行中按总步数分 10 档
    打一行 ``步/t/残差``；``max_steps`` 未知（按 ``t_end`` 推进）时退回每 1000 步。

    注意 ``t`` 是**伪时间**：局部时间步长下它按最慢单元推进，不能当物理时间读。
    """
    total = max_steps
    every = max(1, total // 10) if total else 1000

    def report(step: int, t: float, _state: Conserved, residual_rms: float) -> None:
        if step % every:
            return
        suffix = f"/{total}" if total else ""
        print(f"  步 {step:>7}{suffix}  t={t:.4e}  残差={residual_rms:.4e}", flush=True)

    if on_step is None:
        return report

    def both(step: int, t: float, state: Conserved, residual_rms: float) -> None:
        report(step, t, state, residual_rms)
        on_step(step, t, state, residual_rms)

    return both


def _resolve_output_format(case: Case, mesh: StructuredMesh | UnstructuredMesh) -> str:
    """决定实际写出的场格式，并拒绝不可能的组合。

    两种容器**互不支持**对方的格式：

    - ``StructuredMesh`` 没有单元顶点连接 → 写不出 ``.vtu``
    - ``UnstructuredMesh`` 没有逻辑维度 ``shape`` → VTK StructuredGrid 写不出 ``.vts``

    所以 ``format`` 不是「想要什么」，而是「网格类型允许什么」。不匹配时直接报错，
    而不是悄悄换成另一种 —— 那会让用户以为配置生效了。

    附带校验非结构网格是否带原始几何（``points`` / ``cell_nodes`` / ``cell_types``）：
    缺了它 ``write_vtu`` 会抛 ``ValueError``，而那时已经跑完整个算例了。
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
    if isinstance(mesh, UnstructuredMesh) and mesh.points is None:
        # 几何缺失时 ``write_vtu`` 会抛 ValueError，那已经晚了一步 —— 推进几千步才
        # 发现「没有场可写」是最浪费的失败方式。
        raise CaseError(
            f"{case.source}: [output] format = {fmt!r} 但网格没有保留原始几何"
            "（points / cell_nodes / cell_types），写不出 .vtu。"
            "只有 CGNS 文件读入的网格带这些信息"
        )
    return fmt


def _resolve_every(case: Case) -> int | None:
    """合并 ``[time] output_interval`` 与 ``[output] every`` —— 两者是同一件事。

    ``output_interval`` 早于 ``[output] every`` 存在，但 CLI 一直只读后者，于是
    「文档写着每 N 步输出、实际只写末态」。现在让两者都生效，并且**不静默择一**：
    同时给出不同值时直接报错 —— 猜一个会让用户以为自己设的是另一个。

    Returns:
        每 N 步写一帧的间隔；``None`` 表示只写末态。
    """
    from_legacy = case.time.output_interval
    from_output = case.output.every
    if from_legacy is not None and from_output is not None and from_legacy != from_output:
        raise CaseError(
            f"{case.source}: [time] output_interval = {from_legacy} 与 "
            f"[output] every = {from_output} 冲突。两处控制同一件事（每 N 步写一帧），"
            "只保留一处"
        )
    return from_output if from_output is not None else from_legacy


def _prepare_frame_output(
    case: Case, mesh: StructuredMesh | UnstructuredMesh
) -> tuple[StepCallback, list[_Frame], ResidualLog | None]:
    """准备每步输出：残差日志（始终）+ 逐帧流场（按配置）。

    把这段从 ``_cmd_run`` 里抽出来，一是让主流程保持「解析 → 构建 → 推进 → 写出」的
    可读长度，二是让这条与网格类型耦合的报错逻辑只有一个出口。

    Returns:
        ``(回调, 帧列表, 残差日志)``。日志在没配 ``residual_csv`` 时是 ``None``。

    Raises:
        CaseError: 配了逐帧输出但网格是结构化的（逐帧 ``.vts`` 未实现）。
    """
    from pycfd.postprocess import ResidualLog

    every = _resolve_every(case)
    frames: list[_Frame] = []
    log = ResidualLog(case.output.dir / "residual.csv") if case.output.residual_csv else None
    if every is not None and not isinstance(mesh, UnstructuredMesh):
        raise CaseError(
            f"{case.source}: 每 {every} 步输出一帧（[output] every 或 "
            "[time] output_interval）但网格是结构化的："
            "逐帧 .vts 输出尚未实现（见 docs/CASE_FORMAT.md §10）。"
            "去掉该键只用末态 .vts，或改用非结构网格"
        )
    # 没有逐帧输出时也要能看残差趋势，于是另给一个画图间隔：按总步数分 10 档。
    plot_every = every if every is not None else max(1, (case.time.max_steps or 1000) // 10)
    frames_mesh = mesh if isinstance(mesh, UnstructuredMesh) else None
    callback = _make_step_callback(case, frames_mesh, every, frames, log, plot_every)
    return callback, frames, log


def _write_outputs(
    case: Case,
    mesh: StructuredMesh | UnstructuredMesh,
    final: Conserved,
    report: IntegrationReport,
    frames: list[_Frame],
) -> str:
    """写出末态场与（必要时）时序索引，返回打印用的说明行。

    非结构网格的末态**总是**写一帧：否则「跑了 200 步，输出目录里什么都没有」，
    而结构化网格一直都有末态 ``.vts`` —— 同一个 ``run`` 有两种行为说不过去。

    ``every`` 恰好整除总步数时，末态已经由 ``on_step`` 写过，这里复用那一帧，
    不重复写同一时刻。
    """
    from pycfd.postprocess import FieldSelection, write_pvd, write_vts, write_vtu
    from pycfd.solver.eos import IdealGas

    primitive = IdealGas(gamma=case.physics.gamma).primitive(final)
    # 时间与时间列同一口径：有 [freestream] 时写物理秒（t = t* · t_ref）。
    time_scale = case.scales.time if case.scales is not None else 1.0
    # 默认输出**有量纲**量（Pa / K / m·s⁻¹）：求解器内部一律无量纲（ADR 0003），
    # 但用户打开 ParaView 时看到的是物理量。算例没给 [freestream] 时 case.scales
    # 为 None（参考量无从推导，如纯无量纲的 Sod），自动退回内部无量纲值。
    selection = FieldSelection(
        names=case.output.fields, gamma=case.physics.gamma, scales=case.scales
    )

    if isinstance(mesh, StructuredMesh):
        return str(
            write_vts(case.output.dir / f"{case.name}.vts", mesh, final, primitive, selection)
        )

    if frames and frames[-1].step == report.steps:
        final_path = frames[-1].path
    else:
        final_path = write_vtu(
            case.output.dir / f"{case.name}.vtu", mesh, final, primitive, selection
        )
        frames.append(_Frame(step=report.steps, time=report.time * time_scale, path=final_path))

    if not case.output.pvd:
        return str(final_path)
    pvd_path = write_pvd(
        case.output.dir / "series.pvd", [(frame.time, frame.path) for frame in frames]
    )
    return f"{final_path}（共 {len(frames)} 帧，索引 {pvd_path}）"


def _install_compile(case: Case) -> None:
    """按 ``[numerics] compile`` 装 ``torch.compile``。**必须在 integrate 之前调用**。

    抽成函数是因为内联进 ``_cmd_run`` 会把那个函数顶过 lizard 的 100 行阈值。
    ``torch.compile`` 是惰性的（首次调用才编译），所以这里只换绑定、不花时间；
    真正编译发生在第一级 RK。
    """
    from pycfd.solver.torch_compile import install as install_torch_compile

    compiled = install_torch_compile(case.numerics.compile)
    if compiled:
        print(f"torch.compile: 已编译 {len(compiled)} 个热路径函数（首次调用时生成 graph）")


def _resolve_t_end(case: Case, override: float | None) -> float:
    """解析推进时长，统一成求解器口径的 ``t*``。

    ``--t-end`` 与算例文件同口径：写**秒**，有 ``[freestream]`` 时除以
    ``t_ref = 1/U_ref``。``case.time.t_end`` 已经在 ``load_case`` 里换算过，这里只处理
    命令行覆盖，避免「算例按秒、命令行按 t*」的错配。

    Raises:
        CaseError: 算例没给 ``t_end``，且命令行也没给 ``--t-end``。
    """
    if override is not None:
        if case.scales is None:
            return override
        return case.scales.to_nondimensional_time(override)
    if case.time.t_end is None:
        raise CaseError(
            f"{case.source}: [time] 没有 t_end；run 需要显式时长"
            "（加 --t-end，或在算例里给出 t_end）"
        )
    return case.time.t_end


def _time_summary(case: Case, report: IntegrationReport, t_end: float) -> str:
    """推进时长那一行：有 ``[freestream]`` 时同时给出 ``t*`` 与物理秒。

    算例里 ``t_end`` 写的是秒而求解器内部是 ``t*``，只打一个数会让人对不上
    「我写的 1.4e-4 s 跑到哪了」。
    """
    text = f"t* = {report.time:.6g} / {t_end:.6g}"
    if case.scales is None:
        return text
    start = case.scales.to_dimensional_time(report.time)
    stop = case.scales.to_dimensional_time(t_end)
    return f"{text}（物理 t = {start:.6g} s / {stop:.6g} s）"


def _cmd_run(args: argparse.Namespace) -> int:
    """跑一个算例：解析 → 网格 → 初场 → 推进 → 写结果。

    各步骤都在函数内 import，理由同 ``_load_mesh``：只查 ``--version`` 时不该
    付出 torch / pyvista 的导入开销。

    ``--cfl`` / ``--t-end`` / ``--max-steps`` 三个覆盖项是给调试用的 —— 想先用
    小步长快跑一遍看是否稳定，不必改算例文件。
    """
    from pycfd.case import (
        build_boundary_regions,
        build_dirichlet_nodes,
        build_initial,
        build_mesh,
        build_viscous_model,
        load_case,
    )
    from pycfd.core.runtime import Runtime
    from pycfd.mesh.structured import StructuredMesh
    from pycfd.solver.time.integrate import IntegrateOptions, integrate

    case = load_case(args.case)
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)
    regions = build_boundary_regions(case, mesh)
    conserved = build_initial(case, mesh, runtime)
    _install_compile(case)

    t_end = _resolve_t_end(case, args.t_end)

    max_steps = args.max_steps if args.max_steps is not None else case.time.max_steps
    options = IntegrateOptions(
        gamma=case.physics.gamma,
        cfl=args.cfl if args.cfl is not None else case.time.cfl,
        t_end=t_end,
        max_steps=max_steps,
        residual_tol=case.time.residual_tol,
        scheme=case.time.scheme,
        reconstruction=case.numerics.reconstruction,
        limiter=case.numerics.limiter,
        gradient=case.numerics.gradient,
        # 以下每个字段都必须**在这里**接线：解析了、容器有、但漏传即静默忽略，
        # 而测试都在 integrate 层直接构造 options，全绿也拦不住。详见 CHANGELOG。
        flux=case.numerics.flux,
        # 粘性模型同时决定残差里的粘性通量与显式扩散的步长上限。
        viscous=build_viscous_model(case),
        local_stepping=case.time.local_stepping,
        omega=case.time.omega,
        jacobian_every=case.time.jacobian_every,
        cfl_ramp_start=case.time.cfl_ramp_start,
        cfl_ramp_end=case.time.cfl_ramp_end,
        cfl_ramp_steps=case.time.cfl_ramp_steps,
        max_update_fraction=case.numerics.max_update_fraction,
        dirichlet=build_dirichlet_nodes(case, mesh),  # 钉住无滑移壁的节点速度
    )
    # 格式与网格类型不匹配时**在推进前**报错：跑完几千步才发现写不出场太浪费。
    _resolve_output_format(case, mesh)

    # 每 N 步输出一次场快照 + 残差日志（写盘逻辑由 _make_step_callback 注入）。
    on_step, frames, residual_log = _prepare_frame_output(case, mesh)
    on_step = _with_progress(on_step, max_steps)

    final, report = integrate(
        conserved,
        mesh.faces,
        options,
        # 两种网格都要传：结构化的 MUSCL 用 shape 做逐轴差分，非结构用单元中心与
        # 体积做 Green–Gauss 梯度。一阶路径不看这个参数。
        mesh=mesh,
        boundary_regions=regions,
        on_step=on_step,
    )

    field_line = _write_outputs(case, mesh, final, report, frames)

    print(f"算例        {case.name}（{case.source}）")
    # ADR 0003 §3.2：参考量由物性推出，改动 [freestream] 会隐式改变所有无量纲参数的
    # 解释，不打日志就无法核对。没有 [freestream] 的算例数值本身已是无量纲值，不打印。
    if case.scales is not None:
        print(f"            {case.scales.summary()}")
    shape_text = f"shape={mesh.shape} / " if isinstance(mesh, StructuredMesh) else ""
    print(f"网格        {shape_text}{len(mesh.cells)} 单元 / {len(mesh.faces)} 面")
    print(f"推进        {report.steps} 步，{_time_summary(case, report, t_end)}")
    print(f"残差 RMS    {report.residual_rms:.6e}（相对首步 {report.relative_residual:.3e}）")
    # 中性表述：瞬态算例（Sod 等）残差不趋于零是正常的，稳态算例才有收敛含义。
    # 这里只报「是否达到判据」，不替用户下「结果好坏」的结论。
    reached = "达到" if report.converged else "未达到"
    print(f"收敛判据    {reached} residual_tol={case.time.residual_tol:g}")
    # 方案 F（ADR 0006 §5 D5）要求「不许静默」：开了限幅就必须把被压制的规模打出来，
    # 否则「跑满步数」与「真的收敛」在输出上完全分不开。
    if case.numerics.max_update_fraction is not None:
        print(
            f"解增量限幅  max_update_fraction={case.numerics.max_update_fraction:g}  "
            f"被缩放 {report.limited_cells} 单元·步  最小因子 {report.min_update_factor:.3e}"
        )
    print(f"场          {field_line}")

    if residual_log is not None:
        _finish_residual_log(case, residual_log)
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
