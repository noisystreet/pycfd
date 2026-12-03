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
from pycfd.mesh.cells import Cells
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces
from pycfd.solver.eos import IdealGas
from pycfd.solver.operator import ExplicitOperator
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time import MAX_CFL, cfl_dt, rk4_step, ssp_rk3_step
from pycfd.solver.time.cfl import _cell_spacing
from pycfd.solver.time.integrate import IntegrateOptions, integrate
from pycfd.solver.viscosity import SUTHERLAND_AIR, Sutherland
from pycfd.solver.viscous import ViscousModel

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


def test_cell_spacing_handles_cell_never_on_owner_side() -> None:
    """单元从不出现在 ``owner`` 侧时，``Δx`` 不能退化成 ``V`` 本身。

    ``_cell_spacing`` 一度只按 ``owner`` 聚合 ``max_area``：这类单元 ``max_area`` 保持 0，
    兜底把它换成 1.0（单位 m²）⇒ ``Δx = V``，粘性步长按 ``V²`` 算、比真实值小若干量级。

    CGNS 的面-单元方向**不保证**每个单元都出现在 ``owner`` 侧，所以这是合法拓扑下的真实
    缺陷，不是畸形网格：272,232 单元的双椭球网格里恰好有 1 个这样的单元，它把全局 dt
    压低约 24 倍、逐单元 dt 跨度拉到 1.9e6，症状只是「推进莫名很慢」。
    """
    dtype = DEFAULT_RUNTIME.tensor([0.0]).dtype
    # 两个单元 + 一张内部面：owner = 0、neighbor = 1 ⇒ 单元 1 从不出现在 owner 侧
    faces = Faces(
        owner=torch.tensor([0]),
        neighbor=torch.tensor([1]),
        area=torch.tensor([0.25], dtype=dtype),
        normal=torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype),
        center=torch.tensor([[0.5, 0.0, 0.0]], dtype=dtype),
        is_boundary=torch.tensor([False]),
    )
    cells = Cells(
        volume=torch.tensor([1.0, 1.0], dtype=dtype),
        center=torch.tensor([[0.25, 0.0, 0.0], [0.75, 0.0, 0.0]], dtype=dtype),
    )
    conserved = Conserved(q=torch.zeros((2, 5), dtype=dtype), volume=cells.volume)

    spacing = _cell_spacing(conserved, faces)

    # 两个单元的最大面面积都是 0.25 ⇒ Δx = 1.0 / 0.25 = 4.0
    assert float(spacing[0]) == pytest.approx(4.0)
    assert float(spacing[1]) == pytest.approx(4.0), "只按 owner 聚合会让这里退化成 V/1.0 = 1.0"


def test_viscous_dt_also_scales_with_cfl() -> None:
    """粘性步长限制也必须随 ``cfl`` 缩放，不能只让对流项乘。

    对照 SU2 的 ``SetTime_Step``::

        dt_visc = LocalCFL * K_v * Vol*Vol / Max_Lambda_Visc
        Local_Delta_Time = min(Local_Delta_Time, dt_visc)

    CFL 乘在**整个分式**上，对流与粘性共用同一个 CFL。曾经只给对流项乘 ``cfl``，
    粘性项不乘 —— 于是调 ``cfl`` 时粘性限制纹丝不动，等效于把粘性那一路的 CFL 硬编码成 1,
    用户以为自己在收緊步长，实际只收紧了一半。

    用 ``Re = 1``（ν 很大）让粘性主导，这样断言直接反映粘性项的缩放。
    """
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform(len(mesh.cells), mesh.cells.volume)
    model = ViscousModel(
        reynolds=1.0,
        prandtl=0.72,
        gamma=_GAMMA,
        sutherland=Sutherland.from_dimensions(SUTHERLAND_AIR, 300.0),
    )

    low = cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.1, viscous=model)
    high = cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.5, viscous=model)

    # Re = 1 时粘性限制远紧于对流限制，所以 dt 应当**完全**由它决定 ⇒ 严格成正比
    assert high == pytest.approx(low * 5.0, rel=1e-12)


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


def test_cfl_ramp_grows_geometrically_and_clamps() -> None:
    """默认 0.01 → 10 / 1000 步，几何增长，走完后固定在上限。"""
    from pycfd.solver.time.integrate import IntegrateOptions, _ramp_cfl

    options = IntegrateOptions(gamma=1.4, cfl=100.0, t_end=1.0)

    assert _ramp_cfl(options, 0, True) == pytest.approx(0.01)
    assert _ramp_cfl(options, 1000, True) == pytest.approx(10.0)
    assert _ramp_cfl(options, 500, True) == pytest.approx(0.01 * (10.0 / 0.01) ** 0.5)
    # 越过区间后固定在上限，不会继续涨
    assert _ramp_cfl(options, 5000, True) == pytest.approx(10.0)

    # 几何插值：每一步的**增长比例**恒定（线性插值的比例是递减的）
    first = _ramp_cfl(options, 0, True)
    second = _ramp_cfl(options, 1, True)
    mid = _ramp_cfl(options, 500, True)
    nxt = _ramp_cfl(options, 501, True)
    assert first is not None and second is not None and mid is not None and nxt is not None
    assert second / first == pytest.approx(nxt / mid)


def test_cfl_ramp_is_ignored_for_explicit_and_when_disabled() -> None:
    """显式格式 / cfl_ramp_steps=0 / 给了 pseudo_cfl 时都不爬坡。"""
    from pycfd.solver.time.integrate import IntegrateOptions, _ramp_cfl

    options = IntegrateOptions(gamma=1.4, cfl=0.9, t_end=1.0)

    # 显式格式的 CFL 有稳定上限，爬过去是发散而不是加速
    assert _ramp_cfl(options, 10, False) is None
    # 关闭
    assert (
        _ramp_cfl(IntegrateOptions(gamma=1.4, cfl=0.9, t_end=1.0, cfl_ramp_steps=0), 10, True)
        is None
    )
    # pseudo_cfl 是调用方对隐式步长的显式覆盖，优先于 ramp
    assert (
        _ramp_cfl(IntegrateOptions(gamma=1.4, cfl=0.9, t_end=1.0, pseudo_cfl=5.0), 10, True) is None
    )


def test_cfl_ramp_rejects_inverted_range() -> None:
    """``end < start`` 是配错了，配置层就该拒。"""
    from pycfd.solver.time.integrate import IntegrateOptions, _ramp_cfl

    # 起止反了：_ramp_cfl 会算出递减序列，所以只做区间合法性由 schema 兜底 ——
    # 这里验证它不会崩，只是给出递减值（schema 层的拒绝由 test_case_physics 覆盖）。
    inverted = IntegrateOptions(
        gamma=1.4, cfl=1.0, t_end=1.0, cfl_ramp_start=10.0, cfl_ramp_end=0.01
    )
    assert _ramp_cfl(inverted, 0, True) == pytest.approx(10.0)
    assert _ramp_cfl(inverted, 1000, True) == pytest.approx(0.01)
