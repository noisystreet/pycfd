"""残差装配的测试（无量纲，一阶）。

核心断言是**均匀静止流场的残差必须为零**。闭合网格上每个单元的面积分要恰好抵消，
任何一处符号、法向朝向或分段写错都会留下非零净通量 —— 这条测试比逐项比对数值
更能抓住装配错误，因为它不依赖具体算例。

其次验证**间断处两侧残差符号相反**（一侧失质量、一侧得质量），这是守恒性的直接体现。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.solver.assemble import ViscousFluxes, assemble
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive

_GAMMA = 1.4


def _t(values: list[float] | list[list[float]]) -> torch.Tensor:
    return DEFAULT_RUNTIME.tensor(values)


def _uniform(
    n_cells: int,
    volume: torch.Tensor,
    *,
    rho: float = 1.0,
    p: float = 1.0,
) -> Conserved:
    """静止均匀流场。"""
    prim = Primitive(
        rho=_t([rho] * n_cells),
        vel=_t([[0.0, 0.0, 0.0] for _ in range(n_cells)]),
        p=_t([p] * n_cells),
        T=_t([1.0] * n_cells),
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, volume)


def test_uniform_flow_has_zero_residual() -> None:
    """均匀静止流场：闭合面积分必须抵消，残差为零。

    这条同时覆盖内部面（散射 +F/−F）与边界面（两侧 p·n 抵消）两条路径。
    """
    mesh = build_structured((4, 3, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    residual = assemble(conserved, mesh.faces, gamma=_GAMMA)

    assert torch.allclose(residual.dudt, torch.zeros_like(residual.dudt), atol=1e-12)


def test_uniform_flow_with_nonzero_velocity_also_has_zero_residual() -> None:
    """均匀但对流：内部面与边界面都要传递一致的物理通量，净残差仍为零。"""
    mesh = build_structured((5,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    velocity = 0.4
    prim = Primitive(
        rho=_t([1.0] * 5),
        vel=_t([[velocity, 0.0, 0.0] for _ in range(5)]),
        p=_t([1.0] * 5),
        T=_t([1.0] * 5),
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)

    residual = assemble(conserved, mesh.faces, gamma=_GAMMA)

    assert torch.allclose(residual.dudt, torch.zeros_like(residual.dudt), atol=1e-12)


def test_interface_produces_opposite_mass_residuals() -> None:
    """Sod 间断：高压侧失质量、低压侧得质量。"""
    mesh = build_structured((2,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    prim = Primitive(
        rho=_t([1.0, 0.125]),
        vel=_t([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        p=_t([1.0, 0.1]),
        T=_t([1.0, 0.125]),
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)

    residual = assemble(conserved, mesh.faces, gamma=_GAMMA)

    assert float(residual.dudt[0, 0]) < 0.0, "左侧应失质量"
    assert float(residual.dudt[1, 0]) > 0.0, "右侧应得质量"


def test_uniform_flow_momentum_residual_is_zero_in_all_components() -> None:
    """三个动量分量都要为零 —— 防止只检查 x 方向而漏掉法向配置错误。"""
    mesh = build_structured((2, 2, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    residual = assemble(conserved, mesh.faces, gamma=_GAMMA)

    for component in range(1, 4):
        assert torch.allclose(
            residual.dudt[:, component], torch.zeros_like(residual.dudt[:, component]), atol=1e-12
        ), f"动量分量 {component} 的残差不为零"


def test_residual_shape_matches_state() -> None:
    mesh = build_structured((3,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    residual = assemble(conserved, mesh.faces, gamma=_GAMMA)

    assert residual.dudt.shape == conserved.q.shape
    assert residual.dudt.dtype == conserved.q.dtype


def test_viscous_flux_reaches_interior_and_boundary_faces() -> None:
    """粘性通量必须**同时**加到内部面与边界面。

    用一个人为构造的通量来钉住接线：只在质量分量放 1，于是每个单元收到的残差就是
    「流出面的代数计数」。内部面成对散射（owner +1、neighbor -1），边界面只作用于 owner。

    这条测试专门防一个隐蔽错误：**只接内部面**。那样壁面摩擦会整块消失，而残差仍然
    守恒 —— 光看"有没有跑挂"是发现不了的。
    """
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)
    n_faces = len(mesh.faces)
    n_interior = mesh.faces.n_interior

    flux = torch.zeros((n_faces, 5), dtype=conserved.q.dtype)
    flux[:, 0] = 1.0  # 每个面都"流出"单位质量

    residual = assemble(
        conserved,
        mesh.faces,
        gamma=_GAMMA,
        viscous=ViscousFluxes(flux=flux),
    )

    # 质量残差 = -acc/V，acc = (流出面数 - 流入面数)
    expected_acc = torch.zeros(len(mesh.cells), dtype=conserved.q.dtype)
    expected_acc.index_add_(
        0, mesh.faces.owner[:n_interior], torch.ones(n_interior, dtype=conserved.q.dtype)
    )
    expected_acc.index_add_(
        0,
        mesh.faces.neighbor[:n_interior],
        -torch.ones(n_interior, dtype=conserved.q.dtype),
    )
    expected_acc.index_add_(
        0,
        mesh.faces.owner[n_interior:],
        torch.ones(n_faces - n_interior, dtype=conserved.q.dtype),
    )
    expected = -expected_acc / mesh.cells.volume

    assert torch.allclose(residual.dudt[:, 0], expected, atol=1e-12)


def test_viscous_flux_row_count_is_checked() -> None:
    """行数与面数不符时必须报错，而不是静默错位。

    粘性通量与面必须**同序**；若长度对不上，切片会静默截断或越界，
    表现成"某个面没有粘性"这种极难定位的偏差。
    """
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)
    too_short = torch.zeros((len(mesh.faces) - 1, 5), dtype=conserved.q.dtype)

    with pytest.raises(ValueError, match="行数必须等于面数"):
        assemble(
            conserved,
            mesh.faces,
            gamma=_GAMMA,
            viscous=ViscousFluxes(flux=too_short),
        )


def test_viscous_fluxes_reject_wrong_component_count() -> None:
    """分量数不对在**构造期**就报错 —— 那时候还能指出是谁传错了。"""
    with pytest.raises(ValueError, match="必须是"):
        ViscousFluxes(flux=torch.zeros((3, 4)))


def test_uniform_flow_with_constant_viscosity_still_has_zero_residual() -> None:
    """均匀流 + 真实粘性通量：残差仍为零（粘性只响应梯度）。

    这条是把 ``viscous_flux`` 真正接进装配后的守恒性检查：均匀场没有梯度，粘性通量应
    全为零，残差与纯 Euler 一致。非零就意味着粘性项在均匀场上凭空造出了通量。
    """
    from pycfd.solver.viscosity import SUTHERLAND_AIR, Sutherland
    from pycfd.solver.viscous import ViscousModel, viscous_flux

    mesh = build_structured((4, 3, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)
    prim = IdealGas(gamma=_GAMMA).primitive(conserved)
    model = ViscousModel(
        reynolds=1.0e2,
        prandtl=0.72,
        gamma=_GAMMA,
        sutherland=Sutherland.from_dimensions(SUTHERLAND_AIR, 300.0),
    )

    flux = viscous_flux(prim, mesh.faces, mesh.cells, model)
    residual = assemble(conserved, mesh.faces, gamma=_GAMMA, viscous=ViscousFluxes(flux=flux))

    assert torch.allclose(residual.dudt, torch.zeros_like(residual.dudt), atol=1e-14)
