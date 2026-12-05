"""显式时间积分循环（无量纲）。

把 :func:`pycfd.solver.time.rk4.rk4_step` 与 :func:`pycfd.solver.time.cfl.cfl_dt`
串成「推进到 ``t_end``」。

本模块**不认识算例配置**：参数由调用方从 `Case` 取出后传入，``solver/`` 不反向
依赖 ``case/``（AGENTS §2.1）。这也是为什么参数打包成 :class:`IntegrateOptions`
而不是直接摊开 —— 五个标量平铺会撞上函数参数个数上限。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch

from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces
from pycfd.mesh.unstructured import UnstructuredMesh
from pycfd.solver.assemble import FaceStates, FaceStatesFn
from pycfd.solver.bc import (
    BoundaryRegion,
    DirichletNodes,
    GhostJacobianFn,
    GhostStatesFn,
    apply_dirichlet,
    make_ghost_jacobian_fn,
    make_ghost_states_fn,
)
from pycfd.solver.flux import DEFAULT_FLUX, resolve_flux
from pycfd.solver.limiters import LimiterFn, resolve_limiter
from pycfd.solver.linalg.lusgs import BlockLusgs, build_plan
from pycfd.solver.operator import ExplicitOperator
from pycfd.solver.reconstruct import muscl_face_states, muscl_face_states_unstructured
from pycfd.solver.state import Conserved, Residual
from pycfd.solver.time.cfl import IMPLICIT_MAX_CFL, SCHEME_MAX_CFL, cfl_dt, cfl_dt_per_cell
from pycfd.solver.time.euler import ImplicitEuler, ImplicitOptions
from pycfd.solver.time.rk4 import rk4_step
from pycfd.solver.time.ssp_rk3 import ssp_rk3_step
from pycfd.solver.viscous import ViscousModel, ViscousOperator

#: 单步推进函数的统一签名：``(状态, 面拓扑, *, gamma, dt) -> (新状态, 起始残差)``。
_Stepper = Callable[..., "tuple[Conserved, Residual]"]


@dataclass(frozen=True, slots=True)
class IntegrateOptions:
    """推进参数。

    Attributes:
        residual_tol: 相对残差判据。``None`` 表示不按残差提前退出，只按时间/步数。
    """

    gamma: float
    cfl: float
    t_end: float
    max_steps: int | None = None
    residual_tol: float | None = None
    #: 时间推进格式。默认 rk4；带强间断的算例（Sod 等）应显式给 ssp_rk3。
    scheme: str = "rk4"
    #: 空间重构。``muscl`` 必须在 ``integrate`` 时传 ``mesh``（重构要用 shape）。
    reconstruction: str = "first_order"
    #: 限制器，仅 ``reconstruction = "muscl"`` 时生效。
    limiter: str = "minmod"
    #: 非结构网格的梯度格式：``green_gauss``（默认）或 ``lsq``（逆距离加权最小二乘）。
    #: 结构化网格走逐轴差分，**不看这个字段**（`case/parse.py` 对「结构化 + 显式给
    #: gradient」直接报错，避免「配了但不生效」）。
    gradient: str = "lsq"
    #: 粘性模型。``None`` 表示纯 Euler；给出时它**同时**影响残差（粘性通量）与步长
    #: （显式扩散限制）。这两个必须一起生效：只加通量不限步长会在细网格上必炸，
    #: 只限步长不加通量则是在白算慢。
    viscous: ViscousModel | None = None
    #: 局部时间步长（local time stepping）。``True`` 时每个单元按自己的
    #: ``V_i / Σ(|u·n|+a)_f A_f`` 走各自的步，远场大单元不再被边界层密单元拖慢。
    #:
    #: **只用于稳态问题**：各单元推进的物理时间不同，**时间精度丢失**。稳态解与路径
    #: 无关，所以最终的稳态仍可与文献比较；但任何依赖瞬态的过程（激波传播、涡脱落）
    #: **不能**用它 —— 那会得到一条不存在的「时间」轨迹。
    local_stepping: bool = False
    #: 无粘数值通量：``DEFAULT_FLUX``（hllc）或 ``"roe"``。未知名字在 ``integrate``
    #: 入口报错而不回退 —— 「配了某种格式却静默走另一种」是最难查的一类问题。
    flux: str = DEFAULT_FLUX
    #: 隐式（``scheme="euler"``）的伪时间 CFL。``None`` 时沿用 ``cfl``。
    #:
    #: 显式格式的 ``cfl`` 有稳定上限（≤ 2），隐式没有；两者同名但不是一回事，
    #: 所以把「显式稳定界」与「伪时间步大小」拆开表达。
    pseudo_cfl: float | None = None
    #: 隐式每多少个伪时间步重建一次 Jacobian（modified Newton）。
    #:
    #: 平板细网格实测重建一次 255 ms（f32）而一步 LU-SGS 只要 82 ms，每步都重建会
    #: 让隐式毫无收益；取 5–20 较合理（ADR 0005 §8.4）。显式路径不看该字段。
    jacobian_every: int = 1
    #: 隐式的过松弛参数 ``ω``（Blazek 式 6.52/6.58，经典 ``1 < ω < 2``）。
    #:
    #: 提供隐式耗散：给定时把对流谱半径 ``½ω·σ`` 加进块对角，使大 CFL 下对角占优。
    #: ``None`` = 不开（行为与之前逐位一致）。显式路径不看该字段。
    omega: float | None = None
    #: 边界面 ghost 状态与逐面 ``∂q_ghost/∂q_owner``。
    #:
    #: 给出时隐式 Jacobian 的边界面块按**真 ghost** 线性化，而不是恒为零梯度
    #: （见 :class:`pycfd.solver.jacobian.BoundaryGhost`）。两者都依赖当前状态，
    #: 所以在每步重建 Jacobian 时现算。显式路径不读这两个字段。
    ghost_states_fn: GhostStatesFn | None = None
    ghost_jacobian_fn: GhostJacobianFn | None = None
    #: 隐式伪时间的 **CFL 爬坡**：从 ``cfl_ramp_start`` 几何增长到 ``cfl_ramp_end``，
    #: 用 ``cfl_ramp_steps`` 步走完，之后固定在上限。
    #:
    #: 默认 ``0.01 → 10``、1000 步。冷启动直接给大 CFL 会在边界层前缘单元炸掉
    #: （实测 399k 平板：``cfl=5`` 20 步内出 ``rho < 0``），爬坡是稳态推进的标准做法。
    #: ``cfl_ramp_steps <= 0`` 关闭，退回 ``cfl`` 定值。显式格式不读这三个字段 ——
    #: 它的 CFL 有稳定上限（≤2），爬过去只会发散而不是加速。
    cfl_ramp_start: float = 0.01
    cfl_ramp_end: float = 10.0
    cfl_ramp_steps: int = 1000
    #: 方案 F（ADR 0006 §5 D5）：单步解增量的相对变化上限。``None`` = 关闭。
    #: 只在隐式（``scheme="euler"``）生效 —— 显式路径没有 ``ΔU`` 可缩放。
    max_update_fraction: float | None = None
    #: 钉住的节点（格点型的 Dirichlet 边界节点）。``None`` = 不钉。
    #:
    #: 格点型的无滑移壁**必须**用它：边界节点就在壁面上，法向差商的距离为 0，
    #: 壁面剪切不能靠 ghost 镜像提供（见 :class:`pycfd.solver.bc.DirichletNodes`）。
    #: 每步推进后把它们的动量改回壁面速度、同时扣掉对应动能（保持内能不变）。
    dirichlet: DirichletNodes | None = None


@dataclass(frozen=True, slots=True)
class IntegrationReport:
    """推进结果摘要。

    Attributes:
        residual_rms: 最后一步起始残差的 RMS（``sqrt(mean(dU/dt^2))``）。
        relative_residual: ``residual_rms`` 与本步序列首步 RMS 之比；
            首步为 0 时记 0.0（均匀场没有可比较的相对量）。
    """

    steps: int
    time: float
    residual_rms: float
    relative_residual: float
    converged: bool
    #: 每步的 ``(t, 残差 RMS)``，供 `postprocess/` 画残差曲线。
    #: 用 tuple 而非 list：报告本身是 frozen 容器，内部不该留可变对象。
    history: tuple[tuple[float, float], ...] = ()
    #: 方案 F（`max_update_fraction`）累计被缩放的单元·步数；关闭时为 0。
    limited_cells: int = 0
    #: 全程最小缩放因子；从未缩放为 1.0。比 1 小多少 = 限幅最狠的那一步压了多少。
    min_update_factor: float = 1.0


def _rms(tensor: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(tensor * tensor)))


def _resolve_stepper(scheme: str) -> _Stepper:
    """按名字取单步推进函数。

    **未知名字直接报错，绝不回退到默认格式。** 配置里写了某种格式却静默走另一种，
    是最难查的一类问题：结果看着完全正常，只是不是你以为的那个格式算出来的。
    """
    steppers: dict[str, _Stepper] = {"rk4": rk4_step, "ssp_rk3": ssp_rk3_step}
    try:
        return steppers[scheme]
    except KeyError:
        raise ValueError(f"未知的时间格式 {scheme!r}；已实现：{sorted(steppers)}") from None


def _update_stats(stepper: _Stepper) -> tuple[int, float]:
    """方案 F 的统计：只有隐式 stepper 提供 ``update_stats``。

    显式 stepper 是普通函数（``rk4_step`` / ``ssp_rk3_step``），没有可挂状态的属性，
    所以这里用 ``getattr`` 探测，而不是给显式路径也塞一个恒零的实现。
    """
    stats = getattr(stepper, "update_stats", None)
    return stats if stats is not None else (0, 1.0)


def _notify(
    on_step: StepCallback | None, step: int, t: float, state: Conserved, residual_rms: float
) -> None:
    """``on_step`` 是可选的每步回调：有就调、没有就跳过。"""
    if on_step is not None:
        on_step(step, t, state, residual_rms)


def _reconstruct(
    conserved: Conserved,
    mesh: StructuredMesh | UnstructuredMesh,
    faces: Faces,
    limiter: LimiterFn,
    gradient: str,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按网格类型分派重构实现。

    两条路径的**接口**相同（面状态、顺序一致，边界面两侧取 owner 值），差别只在
    斜率怎么来：结构化用逐轴差分（要逻辑索引 ``shape``），非结构用梯度重构（只要
    面几何与单元中心）。``gradient`` 只影响非结构这一侧的梯度算子，结构化路径不用。

    ``gamma`` 两条路径都传：重构状态可能组出非正的密度或压力（限制器只约束守恒量），
    需要就地退回一阶（`:func:`pycfd.solver.reconstruct.guard_positive_states`）。
    """
    if isinstance(mesh, StructuredMesh):
        return muscl_face_states(conserved, mesh, faces, limiter=limiter, gamma=gamma)
    return muscl_face_states_unstructured(
        conserved, mesh, faces, limiter=limiter, gradient=gradient, gamma=gamma
    )


def _build_face_states(
    options: IntegrateOptions,
    mesh: StructuredMesh | UnstructuredMesh | None,
    faces: Faces,
    regions: Sequence[BoundaryRegion] | None,
) -> FaceStates:
    """按配置构造面状态来源（内部重构 + 边界 ghost）。

    两者都缺省时返回空的 :class:`FaceStates`，``assemble`` 会走一阶 / 零梯度 ——
    与未引入这些能力前的行为完全一致。
    """
    interior: FaceStatesFn | None = None
    if options.reconstruction != "first_order":
        if options.reconstruction != "muscl":
            raise ValueError(
                f"未知的重构格式 {options.reconstruction!r}；已实现：['first_order', 'muscl']"
            )
        if mesh is None:
            raise ValueError(
                "reconstruction = 'muscl' 需要 mesh：结构化网格用 shape 做逐轴差分，"
                "非结构网格用单元中心与体积求梯度。"
                "调用 integrate(..., mesh=mesh)，或把 reconstruction 改回 first_order"
            )
        limiter = resolve_limiter(options.limiter)
        if options.gradient not in ("green_gauss", "lsq"):
            raise ValueError(f"未知的梯度格式 {options.gradient!r}；已实现：['green_gauss', 'lsq']")
        gradient = options.gradient
        n_interior = faces.n_interior

        def muscl_states(conserved: Conserved) -> tuple[torch.Tensor, torch.Tensor]:
            left, right = _reconstruct(conserved, mesh, faces, limiter, gradient, options.gamma)
            return left[:n_interior], right[:n_interior]

        interior = muscl_states

    ghost = make_ghost_states_fn(regions, faces, options.gamma) if regions is not None else None
    return FaceStates(interior=interior, ghost=ghost)


#: 每步回调：``(步号, 当前时间, 当前状态)``。
#:
#: 由调用方注入写盘、打印或统计逻辑 —— ``solver/`` 不认识 `postprocess/`（AGENTS §2.1），
#: 所以「每 N 步输出一次场」只能通过回调实现，不能在求解器里直接调 writer。
#: 每步回调：``(step, t, state, residual_rms)``。
#:
#: 残差是**收敛的唯一判据**，所以必须随每步一起给出去 —— 否则想在运行中看残差趋势
#: 只能自己重算（或等跑完）。局部时间步长下 ``t`` 是伪时间，单看步数没有物理意义。
StepCallback = Callable[[int, float, Conserved, float], None]


def _build_viscous_operator(
    options: IntegrateOptions,
    mesh: StructuredMesh | UnstructuredMesh | None,
    faces: Faces,
    ghost: GhostStatesFn | None,
) -> ViscousOperator | None:
    """把 ``options.viscous`` 包成算子；``None`` 时返回 ``None``（纯 Euler）。

    Raises:
        ValueError: 配了粘性却没给 ``mesh`` —— 粘性通量需要单元几何（体积与中心）。
    """
    if options.viscous is None:
        return None
    if mesh is None:
        raise ValueError(
            "配置了粘性模型但没有 mesh：粘性通量需要单元几何（体积与面插值权重）。"
            "调用 integrate(..., mesh=mesh)"
        )
    return ViscousOperator(
        faces=faces,
        cells=mesh.cells,
        model=options.viscous,
        gamma=options.gamma,
        ghost=ghost,
        gradient_method=options.gradient,
    )


def _ramp_cfl(options: IntegrateOptions, step: int, implicit: bool) -> float | None:
    """第 ``step`` 步该用的 CFL；``None`` 表示不覆盖，沿用 ``options.cfl``。

    只在隐式伪时间推进上启用：显式格式的 CFL 有稳定上限（≤ 2），爬过去是发散而不是
    加速，所以返回 ``None`` 让调用方保持原值。

    **几何插值**而不是线性：``0.01 → 10`` 跨了三个量级，线性插值会让前 90% 的步数都
    停在 1 以下，白白浪费；几何每步乘固定比例 ``(end/start)^(1/steps)``，起步慢、
    随后迅速抬升，正好对应「先站稳再加速」。

    ``pseudo_cfl`` 给出时也不爬坡 —— 那是调用方对隐式步长的显式覆盖，优先于 ramp。
    """
    if not implicit or options.pseudo_cfl is not None:
        return None
    if options.cfl_ramp_steps <= 0:
        return None
    if options.cfl_ramp_start <= 0.0 or options.cfl_ramp_end <= 0.0:
        return None
    steps = options.cfl_ramp_steps
    if step >= steps:
        return options.cfl_ramp_end
    ratio = options.cfl_ramp_end / options.cfl_ramp_start
    return options.cfl_ramp_start * ratio ** (step / steps)


def _pin(state: Conserved, pinned: DirichletNodes | None) -> Conserved:
    """把 Dirichlet 节点的动量复位；``None`` 时原样返回（零开销）。

    放在 ``stepper`` 之后而不是残差里，是为了不动 ``assemble`` 与各 stepper 的契约 ——
    钉住的节点本来就不该演化，等价于把它们的 ``dU/dt`` 置零。
    """
    return state if pinned is None else apply_dirichlet(state, pinned)


def _step_sizes(
    options: IntegrateOptions,
    state: Conserved,
    faces: Faces,
    max_cfl: float,
    remaining: float,
    implicit: bool,
) -> tuple[float, float | torch.Tensor]:
    """算本步步长。

    Args:
        implicit: 走隐式（``scheme="euler"``）。它带来两个额外语义：

            1. **恒用逐单元步长** —— LU-SGS 的块对角要按各单元自己的 ``Δτ`` 构造，
               且稳态伪时间推进本来就该让密单元少走、远场大单元多走；
            2. **Δτ 不再计入粘性扩散限制**（``viscous=None``）。Blazek 3rd ed §6.2.4
               明确要求省略 ——「the viscous eigenvalue should be omitted, since the
               viscous terms are already contained in the implicit operator」。粘性刚度
               已经通过 ``jacobian._viscous_stiffness`` 进了块对角，再拿它限 Δτ 等于
               **双重保守**，白白把步长压小一两个量级。

    Returns:
        ``(dt_advance, dt_step)``。``dt_advance`` 用于累加 ``t`` —— 局部时间步长时取
        **最慢单元**的值（``t`` 只有收尾判断的语义）；``dt_step`` 直接交给 stepper，
        标量（全场同步）或 ``(n_cells,)`` 张量（逐单元）。
    """
    # 隐式的粘性已在算子里，不再限步长；显式的局部步长仍要它（否则细网格必炸）。
    limit_viscous = None if implicit else options.viscous

    if implicit or options.local_stepping:
        # 逐单元步长：先逐元素夹到 remaining，保证谁都不越过终点。
        dt_cell = cfl_dt_per_cell(
            state,
            faces,
            gamma=options.gamma,
            cfl=options.cfl,
            max_cfl=max_cfl,
            viscous=limit_viscous,
        ).clamp(max=remaining)
        return float(dt_cell.min()), dt_cell

    dt = min(
        cfl_dt(
            state,
            faces,
            gamma=options.gamma,
            cfl=options.cfl,
            max_cfl=max_cfl,
            viscous=options.viscous,
        ),
        remaining,
    )
    return dt, dt


def _prepare_stepper(
    options: IntegrateOptions,
    faces: Faces,
    conserved: Conserved,
    viscous: ViscousOperator | None,
) -> tuple[_Stepper, float, IntegrateOptions]:
    """按 ``scheme`` 选单步推进器，并返回生效的 CFL 上限与参数。

    隐式分支单独抽出来，是因为 ``integrate`` 的主体已经贴着 lizard 的 100 行上限 ——
    把选型与参数改写（伪时间 CFL）塞进主循环会让一个"读起来线性"的推进循环变长，
    而这段逻辑本身是**与循环无关的初始化**。

    Args:
        options: 推进参数。
        faces: 面拓扑。
        conserved: 初始守恒量（隐式要它来建扫描计划）。

    Returns:
        ``(stepper, max_cfl, options)``。隐式时 ``options.cfl`` 已被换成伪时间 CFL。

    Raises:
        ValueError: ``jacobian_every < 1``，或 ``scheme`` 未知（由 ``_resolve_stepper`` 抛）。
    """
    if options.scheme != "euler":
        return _resolve_stepper(options.scheme), SCHEME_MAX_CFL[options.scheme], options

    if options.jacobian_every < 1:
        raise ValueError(f"jacobian_every 必须 >= 1，收到 {options.jacobian_every}")
    stepper: _Stepper = ImplicitEuler(
        lusgs=BlockLusgs(
            faces=faces,
            plan=build_plan(faces, conserved.volume),
            volume=conserved.volume,
            n_cells=len(conserved),
        ),
        options=ImplicitOptions(
            gamma=options.gamma,
            flux=resolve_flux(options.flux),
            jacobian_every=options.jacobian_every,
            viscous=viscous,
            omega=options.omega,
            ghost_states_fn=options.ghost_states_fn,
            ghost_jacobian_fn=options.ghost_jacobian_fn,
            max_update_fraction=options.max_update_fraction,
        ),
    )
    # 隐式不受显式稳定界约束，``cfl`` 在这里按**伪时间** CFL 解释。
    effective = options
    if options.pseudo_cfl is not None:
        effective = replace(options, cfl=options.pseudo_cfl)
    return stepper, IMPLICIT_MAX_CFL, effective


def integrate(
    conserved: Conserved,
    faces: Faces,
    options: IntegrateOptions,
    *,
    mesh: StructuredMesh | UnstructuredMesh | None = None,
    boundary_regions: Sequence[BoundaryRegion] | None = None,
    on_step: StepCallback | None = None,
) -> tuple[Conserved, IntegrationReport]:
    """推进到 ``options.t_end``。

    Args:
        conserved: 初始守恒量。
        faces: 面拓扑。
        options: 推进参数。

    Returns:
        ``(末态, 报告)``。

    Note:
        收尾用 ``remaining = t_end - t`` 而不是 ``t < t_end``：浮点累加会让 ``t`` 略小
        于 ``t_end`` 而永不退出；末步 ``dt`` 被夹到 ``remaining``，不会越过终点。
    """
    face_states = _build_face_states(options, mesh, faces, boundary_regions)
    # 边界面 Jacobian 按真 ghost 线性化：把 ghost 状态与它对自己 owner 的逐面偏导
    # 一起交给隐式 stepper。必须在 _prepare_stepper **之前** —— stepper 把 options
    # 存下来在每步读，晚于它替换就等于没传。
    if boundary_regions is not None:
        options = replace(
            options,
            ghost_states_fn=face_states.ghost,
            ghost_jacobian_fn=make_ghost_jacobian_fn(boundary_regions, faces, options.gamma),
        )
    viscous = _build_viscous_operator(options, mesh, faces, face_states.ghost)
    # 隐式算子要粘性模型才能把粘性刚度加进块对角，所以 stepper 必须在 viscous 之后建。
    stepper, max_cfl, options = _prepare_stepper(options, faces, conserved, viscous)
    implicit = options.scheme == "euler"
    # 空间算子在这里构造一次：面状态与粘性算子都是「一次性准备、每步复用」的东西，
    # 而粘性**通量**仍在每次 residual 时按当时的状态重算（见 ExplicitOperator）。
    operator = ExplicitOperator(
        faces=faces,
        gamma=options.gamma,
        face_states=face_states,
        viscous=viscous,
        flux=resolve_flux(options.flux),
    )

    state = conserved
    t = 0.0
    steps = 0
    first_rms: float | None = None
    current_rms = 0.0
    converged = False
    records: list[tuple[float, float]] = []

    while True:
        remaining = options.t_end - t
        if remaining <= 0.0:
            break
        if options.max_steps is not None and steps >= options.max_steps:
            break

        # CFL 爬坡：隐式伪时间按步数几何抬升，显式格式 _ramp_cfl 返回 None 保持定值。
        ramped = _ramp_cfl(options, steps, implicit)
        step_options = options if ramped is None else replace(options, cfl=ramped)
        dt_advance, dt_step = _step_sizes(step_options, state, faces, max_cfl, remaining, implicit)
        if dt_advance <= 0.0:
            break

        state, residual = stepper(state, operator, dt=dt_step)
        state = _pin(state, options.dirichlet)
        t += dt_advance
        steps += 1
        current_rms = _rms(residual.dudt)
        records.append((t, current_rms))

        _notify(on_step, steps, t, state, current_rms)

        if first_rms is None:
            first_rms = current_rms
        if (
            options.residual_tol is not None
            and first_rms > 0.0
            and current_rms / first_rms < options.residual_tol
        ):
            converged = True
            break

    relative = 0.0 if not first_rms else current_rms / first_rms
    limited_cells, min_factor = _update_stats(stepper)
    return state, IntegrationReport(
        steps=steps,
        time=t,
        residual_rms=current_rms,
        relative_residual=relative,
        converged=converged,
        history=tuple(records),
        limited_cells=limited_cells,
        min_update_factor=min_factor,
    )
