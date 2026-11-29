"""斜率限制器与 MUSCL 重构的测试。

核心断言是**线性场必须精确**：MUSCL 对线性分布在界面处应给出两单元值的精确中点。
这一条同时验证三件事 —— reshape 的单元顺序、面方向的轴判定、法向符号。任何一处错，
左右值都会偏离中点，而不是「差一点点」。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.solver.eos import IdealGas
from pycfd.solver.limiters import LIMITERS, minmod, resolve_limiter, van_albada, van_leer
from pycfd.solver.reconstruct import guard_positive_states, muscl_face_states
from pycfd.solver.state import Conserved, Primitive

_GAMMA = 1.4


def _t(values: list[float] | list[list[float]]) -> torch.Tensor:
    return DEFAULT_RUNTIME.tensor(values)


def _uniform_state(n_cells: int, volume: torch.Tensor) -> Conserved:
    prim = Primitive(
        rho=_t([1.0] * n_cells),
        vel=_t([[0.0, 0.0, 0.0] for _ in range(n_cells)]),
        p=_t([1.0] * n_cells),
        T=_t([1.0] * n_cells),
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, volume)


def _linear_state(n_cells: int, volume: torch.Tensor, *, step: float = 1.0) -> Conserved:
    """rho 沿 x 线性递增，其余量取常数。"""
    prim = Primitive(
        rho=_t([1.0 + step * i for i in range(n_cells)]),
        vel=_t([[0.0, 0.0, 0.0] for _ in range(n_cells)]),
        p=_t([1.0] * n_cells),
        T=_t([1.0] * n_cells),
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, volume)


# ---------------------------------------------------------------------------
# 限制器
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(LIMITERS))
def test_limiter_reduces_to_central_difference_on_linear_field(name: str) -> None:
    """局部线性（back == fwd）时必须返回该斜率。

    这条保证「一阶 → MUSCL」在光滑区是同一个格式，否则差异无法归因到限制器。
    """
    limiter = resolve_limiter(name)
    a = _t([1.0, -2.0, 0.5])
    assert torch.allclose(limiter(a, a.clone()), a, atol=1e-12)


@pytest.mark.parametrize("name", sorted(LIMITERS))
def test_limiter_zeroes_at_local_extremum(name: str) -> None:
    """异号（局部极值）必须返回 0 —— 该处退化为一阶，这正是防过冲的机制。"""
    limiter = resolve_limiter(name)
    a = _t([1.0, -1.0, 2.0])
    b = _t([-1.0, 1.0, -2.0])
    assert torch.equal(limiter(a, b), torch.zeros_like(a))


def test_minmod_picks_smaller_magnitude() -> None:
    assert torch.allclose(minmod(_t([2.0, 3.0]), _t([1.0, 5.0])), _t([1.0, 3.0]))


def test_van_leer_and_van_albada_are_symmetric() -> None:
    """``phi(a,b) == phi(b,a)``：与扫描方向无关。"""
    a = _t([1.0, 2.0, 0.4])
    b = _t([3.0, 1.5, 2.2])
    for func in (van_leer, van_albada):
        assert torch.allclose(func(a, b), func(b, a), atol=1e-12)


def test_resolve_limiter_rejects_unknown() -> None:
    """未知限制器必须报错，不能静默回退 —— 否则「换了没变化」会被误读成「没用」。"""
    with pytest.raises(ValueError, match="未知的限制器"):
        resolve_limiter("superbee")


# ---------------------------------------------------------------------------
# MUSCL 重构
# ---------------------------------------------------------------------------


def test_muscl_is_exact_on_linear_field() -> None:
    """线性场：两侧斜率都完整的界面，左右值应等于相邻单元值的精确中点。

    同时验证 reshape 的单元顺序、面方向的轴判定、法向符号 —— 任一处出错，
    左右值都不会落在中点上。

    只验证**中间**的界面：单元 0 与末单元缺一侧差分，斜率刻意退化为 0（一阶）。
    这个降阶是有意为之 —— 单侧差分会把边界噪声放大，而 MUSCL 的收益主要在内部。
    界面两侧允许取值不同（否则就不需要 Riemann 求解器了），所以这里不能要求
    边界单元也给出中点。
    """
    mesh = build_structured((5,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _linear_state(len(mesh.cells), mesh.cells.volume)

    q_left, q_right = muscl_face_states(conserved, mesh, mesh.faces, limiter=minmod)

    n_int = mesh.faces.n_interior
    rho = conserved.q[:, 0]
    inner = slice(1, n_int - 1)
    expected = (0.5 * (rho[:n_int] + rho[1 : n_int + 1]))[inner]
    assert torch.allclose(q_left[:n_int, 0][inner], expected, atol=1e-10)
    assert torch.allclose(q_right[:n_int, 0][inner], expected, atol=1e-10)


def test_muscl_keeps_uniform_field_unchanged() -> None:
    """均匀场：斜率为 0，重构值必须等于原值（含边界面）。"""
    mesh = build_structured((4, 3, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    conserved = _uniform_state(len(mesh.cells), mesh.cells.volume)

    q_left, q_right = muscl_face_states(conserved, mesh, mesh.faces, limiter=minmod)

    assert torch.allclose(q_left, conserved.q[mesh.faces.owner], atol=1e-12)
    assert torch.allclose(q_right, q_left, atol=1e-12)


def test_muscl_does_not_create_new_extrema_at_discontinuity() -> None:
    """间断处重构值必须落在相邻两单元值之间 —— 限制器的核心保证。"""
    mesh = build_structured((6,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    prim = Primitive(
        rho=_t([1.0, 1.0, 1.0, 0.125, 0.125, 0.125]),
        vel=_t([[0.0, 0.0, 0.0] for _ in range(6)]),
        p=_t([1.0, 1.0, 1.0, 0.1, 0.1, 0.1]),
        T=_t([1.0] * 6),
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)

    q_left, _ = muscl_face_states(conserved, mesh, mesh.faces, limiter=minmod)

    n_int = mesh.faces.n_interior
    rho = conserved.q[:, 0]
    lower = torch.minimum(rho[:n_int], rho[1 : n_int + 1])
    upper = torch.maximum(rho[:n_int], rho[1 : n_int + 1])
    left = q_left[:n_int, 0]
    assert bool((left >= lower - 1e-12).all()), "重构值低于相邻最小值（产生新极小）"
    assert bool((left <= upper + 1e-12).all()), "重构值高于相邻最大值（产生新极大）"


# ---------------------------------------------------------------------------
# 重构后的正性回退
# ---------------------------------------------------------------------------

#: 一个「压力为负」的守恒态：``E < ½|m|²/ρ`` 且动量非零，p = (γ-1)(E-½|m|²/ρ) < 0。
_NONPHYSICAL = [1.0, 2.0, 0.0, 0.0, 1.0]


def _pressure_of(state: torch.Tensor) -> torch.Tensor:
    """由守恒量算压力 —— 测试里自己算，避免依赖被测模块的私有函数。"""
    rho = state[:, 0]
    mom = state[:, 1:4]
    return (_GAMMA - 1.0) * (state[:, 4] - 0.5 * (mom * mom).sum(dim=1) / rho)


def test_guard_scales_nonphysical_side_onto_the_positivity_boundary() -> None:
    """越界的一侧被**连续**缩到正性边界上，另一侧逐位不动。

    注意不是「换回单元平均值」：θ 应落在 (0, 1) 开区间 —— 这正是与早期二值版本的区别
    （旧版会把整侧压成 center，白白降阶）。
    """
    q_left = _t([_NONPHYSICAL])
    q_right = _t([[1.0, 0.0, 0.0, 0.0, 2.5]])  # p = 1，合法
    left_center = _t([[1.0, 0.0, 0.0, 0.0, 2.0]])
    right_center = _t([[1.0, 0.0, 0.0, 0.0, 2.2]])

    left, right = guard_positive_states(q_left, q_right, left_center, right_center, gamma=_GAMMA)

    assert torch.equal(right, q_right)
    assert bool((_pressure_of(left) >= 0.0).all()), "缩放后压力必须非负"
    assert not torch.equal(left, left_center), "不应被压回单元平均值（那是旧版二值行为）"
    theta = (left[0, 1] - left_center[0, 1]) / (q_left[0, 1] - left_center[0, 1])
    assert 0.0 < float(theta) < 1.0


def test_guard_handles_nonpositive_density() -> None:
    """密度非正同样要被缩掉 —— 否则 ``p`` 的公式本身就会给出 inf/nan。"""
    q_left = _t([[0.0, 0.0, 0.0, 0.0, 1.0]])
    q_right = _t([[1.0, 0.0, 0.0, 0.0, 2.5]])
    left_center = _t([[1.0, 0.0, 0.0, 0.0, 2.0]])
    right_center = _t([[1.0, 0.0, 0.0, 0.0, 2.2]])

    left, _ = guard_positive_states(q_left, q_right, left_center, right_center, gamma=_GAMMA)

    assert float(left[0, 0]) > 0.0
    assert bool(torch.isfinite(left).all())


def test_guard_is_identity_when_states_are_physical() -> None:
    """合法状态必须逐位不变 —— 缩放只在越界时生效，不改动正常重构。

    这条抓过一个真 bug：凸二次的**两个根都为负**时，可行域其实是整段 [0, 1]，
    早期实现却无条件取 ``lower``，于是合规状态被钳到 θ=0、整侧被抹平。
    """
    q_left = _t([[1.0, 0.5, 0.0, 0.0, 2.6], [0.8, -0.2, 0.1, 0.0, 2.1]])
    q_right = _t([[1.0, 0.4, 0.0, 0.0, 2.5], [1.2, 0.3, 0.0, 0.0, 2.9]])
    left_center = _t([[1.0, 0.4, 0.0, 0.0, 2.5], [1.0, 0.0, 0.0, 0.0, 2.4]])
    right_center = _t([[1.0, 0.5, 0.0, 0.0, 2.6], [1.0, 0.1, 0.0, 0.0, 2.5]])

    left, right = guard_positive_states(q_left, q_right, left_center, right_center, gamma=_GAMMA)

    assert torch.equal(left, q_left)
    assert torch.equal(right, q_right)


def test_muscl_with_gamma_matches_without_on_benign_field() -> None:
    """温和场里正性回退**不该**触发：给不给 ``gamma`` 结果必须相同。

    这条钉住「新机制不改变既有结果」—— 否则 Sod 那类基线的 L1 会无声漂移。
    """
    mesh = build_structured((8,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _linear_state(len(mesh.cells), mesh.cells.volume)

    plain = muscl_face_states(conserved, mesh, mesh.faces, limiter=minmod)
    guarded = muscl_face_states(conserved, mesh, mesh.faces, limiter=minmod, gamma=_GAMMA)

    assert torch.equal(plain[0], guarded[0])
    assert torch.equal(plain[1], guarded[1])
