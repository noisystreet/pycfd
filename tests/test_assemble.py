"""残差装配的测试（无量纲，一阶）。

核心断言是**均匀静止流场的残差必须为零**。闭合网格上每个单元的面积分要恰好抵消，
任何一处符号、法向朝向或分段写错都会留下非零净通量 —— 这条测试比逐项比对数值
更能抓住装配错误，因为它不依赖具体算例。

其次验证**间断处两侧残差符号相反**（一侧失质量、一侧得质量），这是守恒性的直接体现。
"""

from __future__ import annotations

import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.solver.assemble import assemble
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
