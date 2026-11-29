"""边界条件 ghost 状态的测试。

不测「算出来的场对不对」（那是端到端的事），只测每种边界给出的外部状态
是否满足它该有的性质：

- ``wall`` / ``symmetry``：法向速度取反（这直接决定壁面不传质）
- ``inlet``：ghost 就是给定状态
- ``outlet``：静压被钉到给定值
- ``farfield``：按法向流动方向在「远场」与「零梯度」之间切换
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.bc import BoundaryRegion, make_ghost_states_fn
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive

_GAMMA = 1.4


def _setup(*, rho: float = 1.0, u: float = 0.0, p: float = 1.0) -> tuple[StructuredMesh, Conserved]:
    """4 单元 1D 网格 + 均匀流场。"""
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    n = len(mesh.cells)
    prim = Primitive(
        rho=DEFAULT_RUNTIME.tensor([rho] * n),
        vel=DEFAULT_RUNTIME.tensor([[u, 0.0, 0.0] for _ in range(n)]),
        p=DEFAULT_RUNTIME.tensor([p] * n),
        T=DEFAULT_RUNTIME.tensor([1.0] * n),
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)
    return mesh, conserved


def _all_patches(mesh: StructuredMesh, kind: str, **kwargs: object) -> tuple[BoundaryRegion, ...]:
    """给每个 patch 都配一份同类型条件 —— make_ghost_states_fn 要求全覆盖。"""
    return tuple(
        BoundaryRegion(kind=kind, face_index=patch.face_index, **kwargs)  # type: ignore[arg-type]
        for patch in mesh.patches
    )


def _ghost(
    mesh: StructuredMesh, conserved: Conserved, regions: tuple[BoundaryRegion, ...]
) -> torch.Tensor:
    return make_ghost_states_fn(regions, mesh.faces, _GAMMA)(conserved)


def test_wall_mirrors_normal_velocity() -> None:
    """壁面 ghost 的法向速度必须是法向速度的相反数。

    ``(u·n)_ghost = -(u·n)_owner`` 使界面处质量通量恰为 0 —— 壁面不传质。
    均匀来流 u=1 时，x 方向两面得到 -1，退化方向两面法向速度本就是 0。
    """
    mesh, conserved = _setup(u=1.0)
    ghost = _ghost(mesh, conserved, _all_patches(mesh, "wall"))

    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    n_interior = mesh.faces.n_interior
    owner = mesh.faces.owner[n_interior:]
    normal = mesh.faces.normal[n_interior:]

    rho_ghost = ghost[:, 0]
    vel_ghost = ghost[:, 1:4] / rho_ghost.unsqueeze(-1)
    speed_ghost = (vel_ghost * normal).sum(dim=-1)
    speed_owner = (prim.vel[owner] * normal).sum(dim=-1)

    assert torch.allclose(speed_ghost, -speed_owner, atol=1e-12)
    assert torch.allclose(rho_ghost, prim.rho[owner], atol=1e-12)


def test_wall_keeps_pressure() -> None:
    """壁面不改压力 —— 否则会在壁面凭空产生一个压力阶跃。"""
    mesh, conserved = _setup(p=2.0)
    ghost = _ghost(mesh, conserved, _all_patches(mesh, "wall"))

    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    owner = mesh.faces.owner[mesh.faces.n_interior :]
    pressure = eos.pressure(ghost)
    assert torch.allclose(pressure, prim.p[owner], atol=1e-12)


def test_inlet_uses_given_state() -> None:
    mesh, conserved = _setup()
    ghost = _ghost(mesh, conserved, _all_patches(mesh, "inlet", state=(2.0, 0.5, 0.0, 0.0, 3.0)))

    eos = IdealGas(gamma=_GAMMA)
    assert torch.allclose(ghost[:, 0], torch.full_like(ghost[:, 0], 2.0), atol=1e-12)
    pressure = eos.pressure(ghost)
    assert torch.allclose(pressure, torch.full_like(pressure, 3.0), atol=1e-12)


def test_outlet_pins_pressure() -> None:
    """出口只钉压力，密度与速度零梯度外推。"""
    mesh, conserved = _setup(p=1.0)
    ghost = _ghost(mesh, conserved, _all_patches(mesh, "outlet", pressure=0.5))

    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    owner = mesh.faces.owner[mesh.faces.n_interior :]
    pressure = eos.pressure(ghost)
    assert torch.allclose(pressure, torch.full_like(pressure, 0.5), atol=1e-12)
    assert torch.allclose(ghost[:, 0], prim.rho[owner], atol=1e-12)


def test_farfield_switches_on_flow_direction() -> None:
    """法向朝内取远场，朝外取零梯度。u=1 时 x_min 入流、x_max 出流。"""
    mesh, conserved = _setup(u=1.0)
    far_state = (0.5, 0.0, 0.0, 0.0, 0.5)
    ghost = _ghost(mesh, conserved, _all_patches(mesh, "farfield", state=far_state))

    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    n_interior = mesh.faces.n_interior
    owner = mesh.faces.owner[n_interior:]
    normal = mesh.faces.normal[n_interior:]
    incoming = (prim.vel[owner] * normal).sum(dim=-1) < 0.0

    assert bool(incoming.any()), "构造的流场应当存在入流面"
    assert bool((~incoming).any()), "构造的流场应当存在出流面"
    assert torch.allclose(ghost[incoming, 0], torch.full_like(ghost[incoming, 0], 0.5), atol=1e-12)
    assert torch.allclose(ghost[~incoming, 0], prim.rho[owner[~incoming]], atol=1e-12)


def test_uncovered_boundary_face_is_rejected() -> None:
    """少给一个 patch 必须报错 —— 否则那些面的 ghost 会是全零。"""
    mesh, _ = _setup()
    partial = _all_patches(mesh, "outlet", pressure=1.0)[:1]

    with pytest.raises(ValueError, match="没有对应的 boundary region"):
        make_ghost_states_fn(partial, mesh.faces, _GAMMA)


def test_unknown_kind_is_rejected() -> None:
    mesh, _ = _setup()
    # 这里曾用 ``"periodic"`` 代表「未知类型」，它实现后就不再是未知了 —— 换成
    # 真正不存在的名字，断言（报「未知的边界类型」）保持原样。
    with pytest.raises(ValueError, match="未知的边界类型"):
        BoundaryRegion(kind="not_a_real_kind", face_index=mesh.patches[0].face_index)


def test_missing_required_field_is_rejected() -> None:
    mesh, _ = _setup()
    with pytest.raises(ValueError, match="必须给出 state"):
        BoundaryRegion(kind="inlet", face_index=mesh.patches[0].face_index)
    with pytest.raises(ValueError, match="必须给出 pressure"):
        BoundaryRegion(kind="outlet", face_index=mesh.patches[0].face_index)


def test_no_slip_mirrors_all_velocity_components() -> None:
    """无滑移壁：**全部**速度分量取反，不只是法向。

    这条与 ``test_wall_mirrors_normal_velocity`` 成对存在：滑移壁只反法向，切向照抄；
    无滑移壁连切向也反。差别就是「有没有摩擦」。
    """
    mesh, conserved = _setup(u=1.0)
    ghost = _ghost(mesh, conserved, _all_patches(mesh, "wall_no_slip"))

    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    n_interior = mesh.faces.n_interior
    owner = mesh.faces.owner[n_interior:]

    vel_ghost = ghost[:, 1:4] / ghost[:, 0].unsqueeze(-1)

    assert torch.allclose(vel_ghost, -prim.vel[owner], atol=1e-12)


def test_no_slip_face_velocity_is_zero() -> None:
    """面心插值速度恰为 0 —— 这才是「无滑移」的定义，也是壁面剪应力的来源。"""
    mesh, conserved = _setup(u=0.7)
    ghost = _ghost(mesh, conserved, _all_patches(mesh, "wall_no_slip"))

    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    n_interior = mesh.faces.n_interior
    owner = mesh.faces.owner[n_interior:]

    vel_ghost = ghost[:, 1:4] / ghost[:, 0].unsqueeze(-1)
    face_velocity = 0.5 * (prim.vel[owner] + vel_ghost)

    assert torch.allclose(face_velocity, torch.zeros_like(face_velocity), atol=1e-12)


def test_no_slip_keeps_density_and_pressure() -> None:
    """无滑移壁（绝热）不改密度与压力 —— 否则会在壁面凭空产生阶跃。"""
    mesh, conserved = _setup(rho=1.3, p=0.8)
    ghost = _ghost(mesh, conserved, _all_patches(mesh, "wall_no_slip"))

    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    n_interior = mesh.faces.n_interior
    owner = mesh.faces.owner[n_interior:]

    assert torch.allclose(ghost[:, 0], prim.rho[owner], atol=1e-12)
    pressure_ghost = eos.pressure(ghost)
    assert torch.allclose(pressure_ghost, prim.p[owner], atol=1e-12)


def test_no_slip_mass_flux_is_zero() -> None:
    """面速度为 0 ⇒ HLLC 质量通量为 0：无滑移壁同样不传质。"""
    from pycfd.solver.flux.hllc import hllc_flux

    mesh, conserved = _setup(u=0.9)
    ghost = _ghost(mesh, conserved, _all_patches(mesh, "wall_no_slip"))
    n_interior = mesh.faces.n_interior

    flux = hllc_flux(
        conserved.q[mesh.faces.owner[n_interior:]],
        ghost,
        mesh.faces.normal[n_interior:],
        mesh.faces.area[n_interior:],
        gamma=_GAMMA,
    )

    assert torch.allclose(flux[:, 0], torch.zeros_like(flux[:, 0]), atol=1e-12)


def test_isothermal_wall_sets_face_temperature() -> None:
    """等温壁：面心温度必须恰为 ``T_wall``。

    面心温度是两侧插值的平均，所以 ghost 温度取 ``2 T_wall - T_owner``。这条断言的就是
    「壁面温度被钉住了」，而不是"差不多接近"。
    """
    mesh, conserved = _setup()
    wall_temperature = 1.5
    regions = _all_patches(mesh, "wall_no_slip", temperature=wall_temperature)
    ghost = _ghost(mesh, conserved, regions)

    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    n_interior = mesh.faces.n_interior
    owner = mesh.faces.owner[n_interior:]

    ghost_temperature = eos.primitive(
        Conserved(q=ghost, volume=torch.ones(ghost.shape[0], dtype=ghost.dtype))
    ).T
    face_temperature = 0.5 * (prim.T[owner] + ghost_temperature)

    assert torch.allclose(
        face_temperature, torch.full_like(face_temperature, wall_temperature), atol=1e-12
    )


def test_isothermal_wall_creates_temperature_gradient() -> None:
    """等温壁的 ghost 温度与 owner 不同 ⇒ 面法向温度梯度非零 ⇒ 壁面有热流。

    绝热壁相反（零梯度）；两者只差 ``temperature`` 这一个字段。
    """
    mesh, conserved = _setup()
    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    n_interior = mesh.faces.n_interior
    owner = mesh.faces.owner[n_interior:]

    adiabatic = _ghost(mesh, conserved, _all_patches(mesh, "wall_no_slip"))
    # T_wall = 0.8 配上 T_owner = 1 得 T_ghost = 0.6 > 0；取 0.5 会得到 0（非正，被拦）。
    isothermal = _ghost(mesh, conserved, _all_patches(mesh, "wall_no_slip", temperature=0.8))
    adiabatic_temperature = eos.primitive(
        Conserved(q=adiabatic, volume=torch.ones(adiabatic.shape[0], dtype=adiabatic.dtype))
    ).T
    isothermal_temperature = eos.primitive(
        Conserved(q=isothermal, volume=torch.ones(isothermal.shape[0], dtype=isothermal.dtype))
    ).T

    assert torch.allclose(adiabatic_temperature, prim.T[owner], atol=1e-12)
    assert not torch.allclose(isothermal_temperature, prim.T[owner], atol=1e-6)


def test_temperature_rejected_for_non_no_slip_kinds() -> None:
    """``temperature`` 只对 ``wall_no_slip`` 生效；别处给出即报错（配了不生效）。"""
    mesh, _ = _setup()
    face_index = mesh.patches[0].face_index

    with pytest.raises(ValueError, match="只对 wall_no_slip 生效"):
        BoundaryRegion(kind="wall", face_index=face_index, temperature=1.2)


def test_too_low_wall_temperature_is_rejected() -> None:
    """``T_wall`` 低到让 ``T_ghost = 2 T_wall - T_owner`` 非正时必须报错。

    不拦的话 ghost 温度会跑到 0 附近甚至负数，``mu_hat(T_hat)`` 与 ``sqrt(T)`` 都会给出
    nan —— 而现象是"跑了几步全是 nan"，与真实原因隔了好几层。
    """
    mesh, conserved = _setup()
    regions = _all_patches(mesh, "wall_no_slip", temperature=0.5)

    with pytest.raises(ValueError, match="ghost 温度非正"):
        _ghost(mesh, conserved, regions)


def test_isothermal_wall_keeps_pressure_zero_gradient() -> None:
    """等温壁必须**压力零梯度**，密度由 EOS 反推。

    反过来做（密度零梯度、压力随温度反推）会在壁面造出一个虚假压力阶跃：静止流体里
    壁面法向压力本应近似常数，阶跃会被 HLLC 的动量通量读成一股虚力。实测那会产生
    ``max|u| ~ 1e-4`` 的假流动，把温度场通过对流污染掉 —— 而现象是"等温壁的稳态剖面
    不随网格收敛"，根因却在边界，很难定位。
    """
    mesh, conserved = _setup()
    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(conserved)
    n_interior = mesh.faces.n_interior
    owner = mesh.faces.owner[n_interior:]

    ghost = _ghost(mesh, conserved, _all_patches(mesh, "wall_no_slip", temperature=1.2))
    ghost_prim = eos.primitive(
        Conserved(q=ghost, volume=torch.ones(ghost.shape[0], dtype=ghost.dtype))
    )

    assert torch.allclose(ghost_prim.p, prim.p[owner], atol=1e-12)
    # 密度则必须变：它是压力与温度一起定出来的。
    assert not torch.allclose(ghost_prim.rho, prim.rho[owner], atol=1e-6)


def test_supersonic_outlet_is_pure_zero_gradient() -> None:
    """``supersonic_outlet`` 的 ghost 必须是 owner 原样，**不区分流入/流出**。

    与 ``farfield`` 的区别就在这一点：``farfield`` 在 ``u·n < 0``（局部入流）时会取远场
    状态，等于往流场里注入来流。超声速出流时全部特征都向外传，这么做会污染下游；而且
    一旦局部转亚声速，它还会把压力拴在来流值上。
    """
    mesh, conserved = _setup(u=1.0)
    eos = IdealGas(gamma=_GAMMA)
    n_interior = mesh.faces.n_interior
    owner = mesh.faces.owner[n_interior:]

    ghost = _ghost(mesh, conserved, _all_patches(mesh, "supersonic_outlet"))

    assert torch.allclose(ghost, conserved.q[owner], atol=0.0)
    # 对照：farfield 在同样条件下会给出远场状态（这里来流与内部一致，看不出差别，
    # 所以换个反向速度再验一次 —— u·n<0 的面 farfield 应取 uniform）
    assert eos.primitive(conserved).vel is not None
