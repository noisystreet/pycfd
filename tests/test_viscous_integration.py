"""粘性链路的端到端测试：粘性模型 → 残差 → 步长 → 推进。

分三层，各自钉住一件容易静默出错的事：

1. **粘性步长**：``dt_visc ∝ Δx²``，且 ``Re → ∞`` 时退化为对流步长。只加通量不限步长
   会让粘性算例在细网格上必炸。
2. **端到端演化**：均匀流 + 双无滑移壁面 → 速度衰减、剖面出现剪切、无 nan。
3. **Euler 路径不受影响**：``viscous=None`` 时结果与不接粘性完全一致。
"""

from __future__ import annotations

import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.bc import BoundaryRegion
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time.cfl import cfl_dt
from pycfd.solver.time.integrate import IntegrateOptions, integrate
from pycfd.solver.viscosity import SUTHERLAND_AIR, Sutherland
from pycfd.solver.viscous import ViscousModel

_GAMMA = 1.4
_PR = 0.72


def _model(reynolds: float) -> ViscousModel:
    return ViscousModel(
        reynolds=reynolds,
        prandtl=_PR,
        gamma=_GAMMA,
        sutherland=Sutherland.from_dimensions(SUTHERLAND_AIR, 300.0),
    )


def _uniform_1d(n: int, *, speed: float = 1.0) -> tuple[StructuredMesh, Conserved]:
    """1D 网格 + 均匀流（``rho = 1``、``T = 1``、``u = speed``）。"""
    mesh = build_structured((n,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    length = len(mesh.cells)
    zero = torch.zeros(length, dtype=mesh.cells.volume.dtype)
    prim = Primitive(
        rho=torch.ones_like(zero),
        vel=torch.stack([torch.full_like(zero, speed), zero, zero], dim=1),
        p=torch.full_like(zero, 1.0 / _GAMMA),
        T=torch.ones_like(zero),
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)
    return mesh, conserved


def test_viscous_dt_scales_with_spacing_squared() -> None:
    """网格加密一倍，粘性步长降为 1/4 —— 这是 ``Δt ∝ Δx²`` 的直接证据。

    1D 网格上 ``Δx = V/A = 1/n``，n 从 8 到 16 时 ``Δx`` 减半、``Δx²`` 降到 1/4。
    Re 取小值让粘性成为限制项（Re 大 100 倍时 dt_visc 也大 100 倍，会被对流限制盖住）。
    """
    model = _model(reynolds=1.0)  # Re 小 ⇒ 粘性主导
    coarse_mesh, coarse = _uniform_1d(8)
    fine_mesh, fine = _uniform_1d(16)

    dt_coarse = cfl_dt(coarse, coarse_mesh.faces, gamma=_GAMMA, cfl=0.5, viscous=model)
    dt_fine = cfl_dt(fine, fine_mesh.faces, gamma=_GAMMA, cfl=0.5, viscous=model)

    assert abs(dt_coarse / dt_fine - 4.0) < 1e-9


def test_large_reynolds_returns_convective_dt() -> None:
    """``Re → ∞`` 时粘性限制消失，``dt`` 回到对流值 —— 否则 Euler 算例会被无谓拖慢。"""
    mesh, conserved = _uniform_1d(16)
    inviscid = cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.5)
    nearly_inviscid = cfl_dt(
        conserved, mesh.faces, gamma=_GAMMA, cfl=0.5, viscous=_model(reynolds=1.0e12)
    )

    assert nearly_inviscid == inviscid


def test_viscous_dt_is_smaller_than_convective() -> None:
    """Re 小时粘性限制确实更紧 —— 这正是"只算对流必炸"的定量说明。"""
    mesh, conserved = _uniform_1d(16)
    inviscid = cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.5)
    viscous = cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.5, viscous=_model(reynolds=1.0))

    assert viscous < inviscid


def _regions(mesh: StructuredMesh, kind: str) -> tuple[BoundaryRegion, ...]:
    """给每个 patch 配同类型条件（``make_ghost_states_fn`` 要求全覆盖）。"""
    return tuple(BoundaryRegion(kind=kind, face_index=patch.face_index) for patch in mesh.patches)


def test_uniform_stream_decays_against_no_slip_walls() -> None:
    """端到端：均匀流 + 双无滑移壁面 → 速度衰减、剖面出现剪切、无 nan。

    物理上这是「突然静止的两块平板夹住运动流体」。没有粘性通量时速度**不会变**
    （Euler 的壁面只约束法向，切向照抄），所以"速度确实下降了"就是粘性链路打通的证据。
    """
    mesh, conserved = _uniform_1d(16)
    options = IntegrateOptions(
        gamma=_GAMMA,
        cfl=0.4,
        t_end=0.05,
        scheme="rk4",
        viscous=_model(reynolds=20.0),
    )

    final, report = integrate(
        conserved,
        mesh.faces,
        options,
        mesh=mesh,
        boundary_regions=_regions(mesh, "wall_no_slip"),
    )

    assert report.steps > 0
    assert torch.isfinite(final.q).all()

    eos = IdealGas(gamma=_GAMMA)
    velocity = eos.primitive(final).vel[:, 0]
    assert float(velocity.abs().max()) < 1.0, "无滑移壁面必须让速度衰减"

    # 剖面呈剪切：两端（贴壁）比中间慢。1D 16 单元取 0 与 7/8 号单元比较。
    assert float(velocity[0]) <= float(velocity[8]) + 1e-12


def test_euler_path_keeps_tangential_velocity_along_slip_wall() -> None:
    """``viscous=None`` 时，沿滑移壁的**切向**速度不衰减 —— Euler 行为未被重构改变。

    场景必须选对：1D 网格里 ``u_x`` 就是法向速度，两端壁面必然把它挡住（那是物理的），
    什么也证明不了。这里用 2D：``u_x`` 沿 x 流动，x 两端是 ``outlet``（可自由流出），
    y 两端是**滑移**壁 —— 对 ``u_x`` 而言是切向，无粘时不该产生任何阻力。

    若误用 ``wall_no_slip``，HLLC 的迎风耗散会把它拖慢；那是边界选错，不是粘性在起作用。
    """
    mesh = build_structured((4, 4), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    n = len(mesh.cells)
    zero = torch.zeros(n, dtype=mesh.cells.volume.dtype)
    prim = Primitive(
        rho=torch.ones_like(zero),
        vel=torch.stack([torch.ones_like(zero), zero, zero], dim=1),
        p=torch.full_like(zero, 1.0 / _GAMMA),
        T=torch.ones_like(zero),
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)
    regions = tuple(
        BoundaryRegion(kind="outlet", face_index=patch.face_index, pressure=1.0 / _GAMMA)
        if patch.name.startswith("x")
        else BoundaryRegion(kind="wall", face_index=patch.face_index)
        for patch in mesh.patches
    )
    options = IntegrateOptions(gamma=_GAMMA, cfl=0.4, t_end=0.02, scheme="rk4")

    final, _ = integrate(conserved, mesh.faces, options, mesh=mesh, boundary_regions=regions)

    velocity = IdealGas(gamma=_GAMMA).primitive(final).vel[:, 0]
    assert torch.allclose(velocity, torch.ones_like(velocity), atol=1e-10)


def _quiescent_1d(n: int) -> tuple[StructuredMesh, Conserved]:
    """1D 静止均匀流（``u = 0``、``T = 1``、``p = 1/gamma``）—— 纯导热的初始条件。"""
    mesh = build_structured((n,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    length = len(mesh.cells)
    zero = torch.zeros(length, dtype=mesh.cells.volume.dtype)
    prim = Primitive(
        rho=torch.ones_like(zero),
        vel=torch.stack([zero, zero, zero], dim=1),
        p=torch.full_like(zero, 1.0 / _GAMMA),
        T=torch.ones_like(zero),
    )
    return mesh, IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)


def _total_energy(conserved: Conserved) -> float:
    return float((conserved.q[:, 4] * conserved.volume).sum())


def test_isothermal_wall_removes_heat() -> None:
    """等温壁（比流体冷）必须把热量**吸走**：总能量下降，近壁温度降低。

    这是等温壁与绝热壁唯一的行为差别，也是 ``temperature`` 字段真的生效的证据。
    """
    mesh, conserved = _quiescent_1d(16)
    regions = tuple(
        BoundaryRegion(kind="wall_no_slip", face_index=patch.face_index, temperature=0.8)
        for patch in mesh.patches
    )
    options = IntegrateOptions(
        gamma=_GAMMA, cfl=0.4, t_end=0.5, scheme="rk4", viscous=_model(reynolds=10.0)
    )
    initial_energy = _total_energy(conserved)

    final, _ = integrate(conserved, mesh.faces, options, mesh=mesh, boundary_regions=regions)

    assert _total_energy(final) < initial_energy
    temperature = IdealGas(gamma=_GAMMA).primitive(final).T
    # 近壁被冷壁拉到 1 以下，中心基本未受影响（扩散还没到中心）
    assert float(temperature[0]) < 0.99
    assert float(temperature[8]) > float(temperature[0])
    assert torch.isfinite(final.q).all()


def test_adiabatic_wall_conserves_energy() -> None:
    """绝热壁（不给 ``temperature``）：静止流体里没有热流，总能量必须守恒。

    与上一条成对：同一初始场、同一网格，只差一个 ``temperature`` 字段。粘性耗散在
    完全静止的场里为零，所以能量变化只可能来自壁面热流。
    """
    mesh, conserved = _quiescent_1d(16)
    regions = _regions(mesh, "wall_no_slip")
    options = IntegrateOptions(
        gamma=_GAMMA, cfl=0.4, t_end=0.5, scheme="rk4", viscous=_model(reynolds=10.0)
    )
    initial_energy = _total_energy(conserved)

    final, _ = integrate(conserved, mesh.faces, options, mesh=mesh, boundary_regions=regions)

    assert abs(_total_energy(final) - initial_energy) / initial_energy < 1e-10


def test_linear_temperature_profile_is_approximately_steady() -> None:
    """等温壁之间的线性温度场应**近似保持**：相对 ``L∞`` 漂移 < 2e-4。

    这个场景同时检查三件事：等温壁的 ghost 构造、内部导热通量、以及壁面通量的自洽性。

    它**不是**收敛性测试，也不能当收敛性用 —— 两个原因：

    1. ``mu_hat(T_hat)`` 随温度变化 ⇒ ``k`` 不是常数 ⇒ 精确稳态满足 ``k(T)·dT/dx = C``，
       剖面本来就不是严格直线。这份偏差与网格无关。
    2. 一阶空间格式下离散误差与上面那份物理偏差同量级（实测都落在 5e-5 附近）。

    真正修掉的是一个 bug：等温壁最初把 ghost 压力按 ``p = rho·R*·T`` 从温度反推，于是
    壁面出现虚假压力阶跃 → 产生 ``max|u| ~ 2e-4`` 的假流动 → 温度场被对流污染，
    相对误差高达 **4.7e-2** 且不随网格收敛。改成「压力零梯度、密度由 EOS 反推」后
    误差降到 5.5e-5、假流动降到 9e-9。这条测试就是为了钉住那个修复。
    """
    delta = 1e-3
    mesh, _ = _uniform_1d(16)
    x = mesh.cells.center[:, 0]
    zero = torch.zeros_like(x)
    temperature = 1.0 - delta + 2.0 * delta * x
    prim = Primitive(
        rho=1.0 / temperature,
        vel=torch.stack([zero, zero, zero], dim=1),
        p=torch.full_like(x, 1.0 / _GAMMA),
        T=temperature,
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)
    regions = tuple(
        BoundaryRegion(
            kind="wall_no_slip",
            face_index=patch.face_index,
            temperature=1.0 - delta if patch.name.endswith("min") else 1.0 + delta,
        )
        if patch.name in ("x_min", "x_max")
        else BoundaryRegion(kind="symmetry", face_index=patch.face_index)
        for patch in mesh.patches
    )
    options = IntegrateOptions(
        gamma=_GAMMA, cfl=0.4, t_end=0.2, scheme="rk4", viscous=_model(reynolds=10.0)
    )

    final, _ = integrate(conserved, mesh.faces, options, mesh=mesh, boundary_regions=regions)

    drift = float((IdealGas(gamma=_GAMMA).primitive(final).T - temperature).abs().max())
    assert drift / (2.0 * delta) < 2.0e-4
    # 假流动必须被压到可忽略：否则温度场会被对流污染，上面的漂移就不只是离散误差。
    assert float(IdealGas(gamma=_GAMMA).primitive(final).vel.abs().max()) < 1.0e-6


def test_constant_viscosity_preserves_linear_temperature_exactly() -> None:
    """常数粘度下，等温壁之间的线性温度场是**精确**稳态：漂移应在机器精度量级。

    与 ``test_linear_temperature_profile_is_approximately_steady`` 成对：那条用 Sutherland，
    因为 ``k(T)`` 变化只能做到 5e-5；这条把 ``mu_hat`` 固定为 1，``k`` 成常数，于是
    「净面通量精确抵消」这一性质可以被逐个单元地验证到 1e-12。

    这是本框架下能给出的最强导热验证 —— 它不依赖解析解的截断误差，也不被
    ``k(T)`` 的物理非线性掩盖。
    """
    delta = 1e-3
    mesh, _ = _uniform_1d(16)
    x = mesh.cells.center[:, 0]
    zero = torch.zeros_like(x)
    temperature = 1.0 - delta + 2.0 * delta * x
    prim = Primitive(
        rho=1.0 / temperature,
        vel=torch.stack([zero, zero, zero], dim=1),
        p=torch.full_like(x, 1.0 / _GAMMA),
        T=temperature,
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)
    regions = tuple(
        BoundaryRegion(
            kind="wall_no_slip",
            face_index=patch.face_index,
            temperature=1.0 - delta if patch.name.endswith("min") else 1.0 + delta,
        )
        if patch.name in ("x_min", "x_max")
        else BoundaryRegion(kind="symmetry", face_index=patch.face_index)
        for patch in mesh.patches
    )
    options = IntegrateOptions(
        gamma=_GAMMA, cfl=0.4, t_end=0.2, scheme="rk4", viscous=_model(reynolds=10.0)
    )

    # _model 用 Sutherland；这里换成常数粘度（mu_hat ≡ 1）。
    constant = ViscousModel(reynolds=10.0, prandtl=0.72, gamma=_GAMMA, sutherland=None)
    options = IntegrateOptions(gamma=_GAMMA, cfl=0.4, t_end=0.2, scheme="rk4", viscous=constant)
    final, _ = integrate(conserved, mesh.faces, options, mesh=mesh, boundary_regions=regions)

    drift = float((IdealGas(gamma=_GAMMA).primitive(final).T - temperature).abs().max())
    assert drift / (2.0 * delta) < 1.0e-11
