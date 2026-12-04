"""Van Leer (1982) 通量向量分裂的数值性质。

**核心判据是一致性** ``f⁺(U) + f⁻(U) = F(U)``（亚声速分裂式，式 4.66/4.67）。它比
"跑个算例看着差不多"强得多：写错符号、把法向动量系数 ``((γ−1)V ± 2c)/γ`` 记错、
漏掉切向分量 —— 任何一条都会让这条测试失败。

**第二条关键判据是分支选择用面马赫数** ``Mn = M_L⁺ + M_R⁻``（式 4.62），而不是各侧
自己的 ``M``。两者在 ``M_L ≥ 1`` 而 ``M_R < 1``（激波处最典型）时结果不同：

- 教科书：``Mn = 2.54 − 0.17 = 2.37 ≥ 1`` ⇒ 通量 = ``F(U_L)``（纯上风）；
- 若误用各侧 ``M``：``f⁻(U_R)`` 仍走亚声速分支、不为零 ⇒ 混入下风贡献。

``test_supersonic_face_takes_upwind_flux_only`` 就是钉这一条 —— 它在本实现的第一版
**失败过**，当时的错误被误当成"FVS 的固有性质"。

其余几条钉住"能当通量用"的必要条件：两侧同状态时等于物理通量、通量与面积成正比、
极端状态下不产生 nan/inf。**没有**断言耗散量大小与精度对比 —— 那属于算例级验证。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.solver.flux._core import physical_flux, side_state
from pycfd.solver.flux.van_leer import _split_mach, _subsonic_split, van_leer_flux

GAMMA = 1.4


def _q(
    rho: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    p: torch.Tensor,
) -> torch.Tensor:
    """原始量 → 守恒量 ``[rho, rho*u, rho*v, rho*w, E]``（无量纲）。"""
    energy = p / (GAMMA - 1.0) + 0.5 * rho * (u * u + v * v + w * w)
    return torch.stack([rho, rho * u, rho * v, rho * w, energy], dim=-1)


def _subsonic_case(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """随机**亚声速**状态（``|M| < 0.9``）+ 随机单位法向（法向不沿轴，抓切向分量写法错误）。"""
    generator = torch.Generator().manual_seed(2024)
    rho = torch.rand(n, generator=generator, dtype=torch.float64) + 0.5
    p = torch.rand(n, generator=generator, dtype=torch.float64) + 0.5
    sound = torch.sqrt(GAMMA * p / rho)
    axial = (torch.rand(n, generator=generator, dtype=torch.float64) - 0.5) * 1.8 * sound
    lateral = (torch.rand((n, 2), generator=generator, dtype=torch.float64) - 0.5) * 0.5
    q = _q(rho, axial, lateral[:, 0], lateral[:, 1], p)
    normal = torch.randn((n, 3), generator=generator, dtype=torch.float64)
    normal = normal / normal.norm(dim=-1, keepdim=True)
    return q, normal


def test_subsonic_split_is_consistent_with_physical_flux() -> None:
    """``f⁺(U) + f⁻(U) == F(U)``，在 ``|M| < 1`` 的状态上逐面成立。"""
    q, normal = _subsonic_case(512)
    side = side_state(q, normal, GAMMA)

    assert bool((side.un / side.a).abs().max() < 1.0), "样本必须全在亚声速区"

    total = _subsonic_split(side, normal, GAMMA, 1.0) + _subsonic_split(side, normal, GAMMA, -1.0)
    expected = physical_flux(side, normal)
    assert torch.allclose(total, expected, rtol=1e-12, atol=1e-13)


def test_face_mach_is_split_sum() -> None:
    """``Mn = M_L⁺ + M_R⁻``（式 4.62）：``M_L ≥ 1``、``M_R < 1`` 时仍应 ≥ 1。"""
    mach = torch.tensor([2.54, 0.17, -2.54, -0.17, 0.0], dtype=torch.float64)
    plus = _split_mach(mach, 1.0)
    minus = _split_mach(mach, -1.0)
    # M⁺：超声速取 M 本身；亚声速取 ¼(M+1)²
    assert float(plus[0]) == pytest.approx(2.54)  # M = 2.54 ≥ 1
    assert float(plus[1]) == pytest.approx(0.25 * 1.17**2)  # |M| < 1
    assert float(plus[2]) == 0.0  # M ≤ −1 → 0
    # M⁻：对称
    assert float(minus[2]) == pytest.approx(-2.54)
    assert float(minus[3]) == pytest.approx(-0.25 * (-1.17) ** 2)
    assert float(minus[0]) == 0.0

    face_mach = float(_split_mach(torch.tensor([2.54], dtype=torch.float64), 1.0)[0]) + float(
        _split_mach(torch.tensor([0.17], dtype=torch.float64), -1.0)[0]
    )
    assert face_mach >= 1.0, f"超声速 + 亚声速的组合应判为超声速面，实测 Mn={face_mach}"


def test_supersonic_face_takes_upwind_flux_only() -> None:
    """``Mn ≥ 1`` 时整条通量 = ``F(U_L)``，**下风状态完全不参与**（式 4.68）。

    早期实现拿各侧 ``M`` 判超声速，这里会得到 ``F(U_L) + f⁻(U_R)``（≈99.3% 的 F(U_L)），
    本测试当场抓到了偏差。
    """
    unit = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64)
    area = torch.ones(1, dtype=torch.float64)
    zeros = torch.zeros(1, dtype=torch.float64)
    left = _q(
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([3.0], dtype=torch.float64),
        zeros,
        zeros,
        torch.tensor([1.0], dtype=torch.float64),
    )  # M ≈ 2.54
    right_a = _q(
        torch.tensor([0.2], dtype=torch.float64),
        torch.tensor([0.1], dtype=torch.float64),
        zeros,
        zeros,
        torch.tensor([0.05], dtype=torch.float64),
    )  # M ≈ 0.17
    right_b = right_a * 1.0 + 0.3  # 明显不同的下风状态

    expected = physical_flux(side_state(left, unit, GAMMA), unit) * area.unsqueeze(-1)
    for right in (right_a, right_b):
        flux = van_leer_flux(left, right, unit, area, gamma=GAMMA)
        assert torch.allclose(flux, expected, rtol=1e-12, atol=1e-13)


def test_uniform_state_reproduces_physical_flux() -> None:
    """两侧同状态 ⇒ 通量就是物理通量（FVS 的耗散只来自状态差，均匀场上为零）。"""
    q, normal = _subsonic_case(64)
    area = torch.rand(64, dtype=torch.float64) + 0.5
    flux = van_leer_flux(q, q, normal, area, gamma=GAMMA)
    expected = physical_flux(side_state(q, normal, GAMMA), normal) * area.unsqueeze(-1)
    assert torch.allclose(flux, expected, rtol=1e-12, atol=1e-13)


def test_flux_scales_with_area() -> None:
    """通量与面积成正比（``assemble`` 依赖这个口径，返回值已乘面积）。"""
    q_left, normal = _subsonic_case(32)
    q_right, _ = _subsonic_case(32)
    unit_area = torch.ones(32, dtype=torch.float64)
    scaled = torch.full((32,), 3.5, dtype=torch.float64)

    base = van_leer_flux(q_left, q_right, normal, unit_area, gamma=GAMMA)
    scaled_flux = van_leer_flux(q_left, q_right, normal, scaled, gamma=GAMMA)
    assert torch.allclose(scaled_flux, base * 3.5, rtol=1e-13)


@pytest.mark.parametrize("rho", [1e-8, 1.0, 1e4])
def test_flux_is_finite_for_extreme_states(rho: float) -> None:
    """近真空到致密都要给出有限通量 —— 分裂式里含 ``c = sqrt(γp/ρ)``，写错就会 nan。"""
    n = 8
    zeros = torch.zeros(n, dtype=torch.float64)
    q_left = _q(
        torch.full((n,), rho, dtype=torch.float64),
        torch.full((n,), 5.0, dtype=torch.float64),
        zeros,
        zeros,
        torch.full((n,), rho * 1e-3, dtype=torch.float64),
    )
    q_right = _q(
        torch.full((n,), rho * 2.0, dtype=torch.float64),
        torch.full((n,), 5.5, dtype=torch.float64),
        zeros,
        zeros,
        torch.full((n,), rho * 2e-3, dtype=torch.float64),
    )
    normal = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64).repeat(n, 1)
    area = torch.ones(n, dtype=torch.float64)

    flux = van_leer_flux(q_left, q_right, normal, area, gamma=GAMMA)
    assert torch.isfinite(flux).all()
