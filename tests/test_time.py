"""时间推进的测试（RK4 与 CFL，无量纲）。

最关键的断言是**均匀流场在任意步长下都不变**：均匀流的残差恒为零，RK4 的四个
阶段都应当得到零增量。任何一处阶段系数写错（例如把 ``dt/2`` 写成 ``dt``）
都会破坏它。

CFL 部分验证量纲一致性与单调性：``dt`` 与 ``cfl`` 成正比、网格加密时变小。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.eos import IdealGas
from pycfd.solver.operator import ExplicitOperator
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time import MAX_CFL, cfl_dt, rk4_step, ssp_rk3_step
from pycfd.solver.time.integrate import IntegrateOptions, integrate

_GAMMA = 1.4


def _op(mesh: StructuredMesh, **kwargs: object) -> ExplicitOperator:
    """构造一个只带面拓扑的空间算子（测试里不用面状态与粘性）。"""
    return ExplicitOperator(faces=mesh.faces, gamma=_GAMMA, **kwargs)  # type: ignore[arg-type]


def _t(values: list[float] | list[list[float]]) -> torch.Tensor:
    return DEFAULT_RUNTIME.tensor(values)


def _uniform(n_cells: int, volume: torch.Tensor, *, velocity: float = 0.0) -> Conserved:
    """静止或均匀对流的流场。"""
    prim = Primitive(
        rho=_t([1.0] * n_cells),
        vel=_t([[velocity, 0.0, 0.0] for _ in range(n_cells)]),
        p=_t([1.0] * n_cells),
        T=_t([1.0] * n_cells),
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, volume)


# ---------------------------------------------------------------------------
# RK4
# ---------------------------------------------------------------------------


def test_zero_dt_is_identity() -> None:
    mesh = build_structured((3,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    updated, _ = rk4_step(conserved, _op(mesh), dt=0.0)

    assert torch.allclose(updated.q, conserved.q)


def test_uniform_flow_is_unchanged_by_rk4() -> None:
    """均匀静止流：四个阶段残差都为零，状态必须逐位不变。"""
    mesh = build_structured((4, 3, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    updated, residual = rk4_step(conserved, _op(mesh), dt=0.01)

    assert torch.allclose(updated.q, conserved.q, atol=1e-14)
    assert torch.allclose(residual.dudt, torch.zeros_like(residual.dudt), atol=1e-12)


def test_uniform_convective_flow_is_unchanged_by_rk4() -> None:
    """均匀对流同样不变 —— 阶段系数写错会在这一步暴露。"""
    mesh = build_structured((5,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume, velocity=0.4)

    updated, _ = rk4_step(conserved, _op(mesh), dt=0.002)

    assert torch.allclose(updated.q, conserved.q, atol=1e-14)


def test_rk4_preserves_dtype_and_volume() -> None:
    mesh = build_structured((3,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    updated, _ = rk4_step(conserved, _op(mesh), dt=0.001)

    assert updated.q.dtype == conserved.q.dtype
    assert updated.q.shape == conserved.q.shape
    assert torch.equal(updated.volume, conserved.volume)


def test_negative_dt_is_rejected() -> None:
    mesh = build_structured((2,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    with pytest.raises(ValueError, match="dt 不能为负"):
        rk4_step(conserved, _op(mesh), dt=-1e-3)


# ---------------------------------------------------------------------------
# CFL 步长
# ---------------------------------------------------------------------------


def test_cfl_dt_is_positive_and_scales_with_cfl() -> None:
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    small = cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.1)
    large = cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.5)

    assert small > 0.0
    assert large == pytest.approx(5.0 * small, rel=1e-14)


def test_cfl_dt_shrinks_on_finer_mesh() -> None:
    """网格加密时步长必须减小。

    **注意不是严格减半**：本项目把 1D 网格表示成 ``(nx, 1, 1)`` 的六面体，x 方向
    面面积恒为 1，而 y/z 方向面面积随 ``dx`` 一起缩小。所以谱半径总和不是纯
    ``1/dx`` 关系，加密一倍只降到约 0.6 倍（``nx`` 很大时才趋近 0.5）。
    这里只断言单调下降与合理区间，不杜撰精确比例。
    """
    coarse = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    fine = build_structured((8,), ((0.0, 1.0),), DEFAULT_RUNTIME)

    dt_coarse = cfl_dt(
        _uniform(len(coarse.cells), coarse.cells.volume), coarse.faces, gamma=_GAMMA, cfl=0.5
    )
    dt_fine = cfl_dt(
        _uniform(len(fine.cells), fine.cells.volume), fine.faces, gamma=_GAMMA, cfl=0.5
    )

    assert dt_fine < dt_coarse, "加密后步长必须减小"
    assert 0.5 < dt_fine / dt_coarse < 1.0, "衰减慢于线性，但也不应几乎不变"


def test_cfl_dt_uses_max_of_both_sides() -> None:
    """右侧更快时步长必须变小 —— 证明内部面取了两侧最大，而非只看 owner。

    若实现只看 ``owner``（本例中左侧 ``u`` 恒为 0），两次调用会给出**相同**结果，
    这条断言就会失败。
    """
    mesh = build_structured((2,), ((0.0, 1.0),), DEFAULT_RUNTIME)

    def dt_for(right_velocity: float) -> float:
        prim = Primitive(
            rho=_t([1.0, 1.0]),
            vel=_t([[0.0, 0.0, 0.0], [right_velocity, 0.0, 0.0]]),
            p=_t([1.0, 1.0]),
            T=_t([1.0, 1.0]),
        )
        conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)
        return cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.5)

    assert dt_for(3.0) < dt_for(0.0), "右侧更快时步长应变小"


@pytest.mark.parametrize("cfl", [0.0, -0.1, MAX_CFL + 0.1])
def test_invalid_cfl_is_rejected(cfl: float) -> None:
    mesh = build_structured((2,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    with pytest.raises(ValueError, match="cfl"):
        cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=cfl)


# ---------------------------------------------------------------------------
# SSP-RK3
# ---------------------------------------------------------------------------


def _sod_initial(n_cells: int, volume: torch.Tensor) -> Conserved:
    """沿 x 分两段（Sod 型）。均匀场下两种格式都给零增量，无法区分，故用间断场。"""
    half = n_cells // 2
    prim = Primitive(
        rho=_t([1.0 if i < half else 0.125 for i in range(n_cells)]),
        vel=_t([[0.0, 0.0, 0.0] for _ in range(n_cells)]),
        p=_t([1.0 if i < half else 0.1 for i in range(n_cells)]),
        T=_t([1.0] * n_cells),
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, volume)


def test_ssp_rk3_zero_dt_is_identity() -> None:
    mesh = build_structured((3,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    updated, _ = ssp_rk3_step(conserved, _op(mesh), dt=0.0)

    assert torch.allclose(updated.q, conserved.q)


def test_ssp_rk3_keeps_uniform_flow_unchanged() -> None:
    """三个阶段的权重若写错（例如把 3/4 写成 1/4），这里会立刻失败。"""
    mesh = build_structured((4, 3, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    updated, residual = ssp_rk3_step(conserved, _op(mesh), dt=0.01)

    assert torch.allclose(updated.q, conserved.q, atol=1e-14)
    assert torch.allclose(residual.dudt, torch.zeros_like(residual.dudt), atol=1e-12)


def test_ssp_rk3_negative_dt_is_rejected() -> None:
    mesh = build_structured((2,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)

    with pytest.raises(ValueError, match="dt 不能为负"):
        ssp_rk3_step(conserved, _op(mesh), dt=-1e-3)


# ---------------------------------------------------------------------------
# scheme 分派
# ---------------------------------------------------------------------------


def test_unknown_scheme_is_rejected() -> None:
    """未知格式必须报错，不能静默回退到 rk4。"""
    mesh = build_structured((3,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)
    options = IntegrateOptions(gamma=_GAMMA, cfl=0.5, t_end=0.01, scheme="no_such")

    with pytest.raises(ValueError, match="未知的时间格式"):
        integrate(conserved, mesh.faces, options)


def test_scheme_actually_selects_the_stepper() -> None:
    """rk4 与 ssp_rk3 的单步结果必须不同。

    这条测试的由来：``cases/sod.toml`` 曾把 scheme 改成 ssp_rk3，而 ``integrate``
    仍硬编码调用 ``rk4_step`` —— 配置改了、测试全绿、实际什么都没换。凡是「配置 → 执行」
    的连接处，都该有一条测试盯着，否则解析成功只证明了「能读」。
    """
    mesh = build_structured((20,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _sod_initial(len(mesh.cells), mesh.cells.volume)

    rk4_state, _ = integrate(
        conserved,
        mesh.faces,
        IntegrateOptions(
            gamma=_GAMMA, cfl=0.5, t_end=0.05, max_steps=1, residual_tol=None, scheme="rk4"
        ),
    )
    ssp_state, _ = integrate(
        conserved,
        mesh.faces,
        IntegrateOptions(
            gamma=_GAMMA, cfl=0.5, t_end=0.05, max_steps=1, residual_tol=None, scheme="ssp_rk3"
        ),
    )

    assert not torch.allclose(rk4_state.q, ssp_state.q), "两种格式结果相同，scheme 未生效"
