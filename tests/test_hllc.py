"""HLLC 通量的测试（一阶，无量纲）。

三类断言各有分工：**均匀场**验证通量公式本身没错；**对称性**验证 HLLC 对左右
互换一致（公式里任何一处左右混用都会破坏它）；**接触间断与 Sod 间断**验证
波速估计正确 —— 波速算错时前两类仍会通过，只有间断类测试抓得住。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.solver.flux.hllc import face_states, hllc_flux

_GAMMA = 1.4


def _t(values: list[float] | list[list[float]]) -> torch.Tensor:
    return DEFAULT_RUNTIME.tensor(values)


def _state(rho: float, vel: tuple[float, float, float], p: float) -> torch.Tensor:
    """``(rho, vel, p)`` → ``(1, 5)`` 守恒量。"""
    speed_squared = sum(v * v for v in vel)
    energy = p / (_GAMMA - 1.0) + 0.5 * rho * speed_squared
    return _t([[rho, rho * vel[0], rho * vel[1], rho * vel[2], energy]])


def test_uniform_state_recovers_physical_flux() -> None:
    """两侧相同时，HLLC 必须退化为物理通量 ``F·n·A``。"""
    rho, un, p, area = 1.0, 0.5, 1.0, 2.0
    q = _state(rho, (un, 0.0, 0.0), p)
    normal = _t([[1.0, 0.0, 0.0]])

    flux = hllc_flux(q, q, normal, _t([area]), gamma=_GAMMA)

    energy = p / (_GAMMA - 1.0) + 0.5 * rho * un * un
    expected = _t([[rho * un, rho * un * un + p, 0.0, 0.0, (energy + p) * un]]) * area
    assert torch.allclose(flux, expected)


def test_swapping_sides_and_flipping_normal_negates_flux() -> None:
    """``F(qL, qR, n) == -F(qR, qL, -n)`` —— 任何左右混用都会破坏这条。"""
    left = _state(1.0, (0.3, 0.1, 0.0), 1.0)
    right = _state(0.125, (0.0, 0.0, 0.0), 0.1)
    normal = _t([[1.0, 0.0, 0.0]])
    area = _t([1.5])

    forward = hllc_flux(left, right, normal, area, gamma=_GAMMA)
    backward = hllc_flux(right, left, -normal, area, gamma=_GAMMA)

    assert torch.allclose(forward, -backward)


def test_contact_discontinuity_carries_only_pressure() -> None:
    """速度为零、压力相同时，界面只传递压力：质量与能量通量为零。"""
    left = _state(1.0, (0.0, 0.0, 0.0), 1.0)
    right = _state(0.125, (0.0, 0.0, 0.0), 1.0)
    normal = _t([[1.0, 0.0, 0.0]])

    flux = hllc_flux(left, right, normal, _t([1.0]), gamma=_GAMMA)

    assert float(flux[0, 0].abs()) < 1e-12, "质量通量应为 0"
    assert float(flux[0, 4].abs()) < 1e-12, "能量通量应为 0"
    assert float(flux[0, 1]) == pytest.approx(1.0, rel=1e-12), "动量通量应为 p"
    assert float(flux[0, 2].abs()) < 1e-12


def test_sod_interface_flux_points_rightward() -> None:
    """Sod 初值间断：高压侧向低压侧输运，三个通量都应为正。"""
    left = _state(1.0, (0.0, 0.0, 0.0), 1.0)
    right = _state(0.125, (0.0, 0.0, 0.0), 0.1)
    normal = _t([[1.0, 0.0, 0.0]])

    flux = hllc_flux(left, right, normal, _t([1.0]), gamma=_GAMMA)

    assert float(flux[0, 0]) > 0.0, "质量应向右输运"
    assert float(flux[0, 1]) > 0.0, "动量应向右输运"
    assert float(flux[0, 4]) > 0.0, "能量应向右输运"
    assert float(flux[0, 2].abs()) < 1e-12, "切向动量应为 0"


def test_oblique_normal_uses_projected_velocity() -> None:
    """法向取 45 度时，法向速度是 ``(u+v)/sqrt(2)``；切向分量不进入质量通量。"""
    speed = 0.5
    q = _state(1.0, (speed, speed, 0.0), 1.0)
    root2 = 2.0**0.5
    normal = _t([[1.0 / root2, 1.0 / root2, 0.0]])

    flux = hllc_flux(q, q, normal, _t([1.0]), gamma=_GAMMA)

    expected_mass = 1.0 * (speed + speed) / root2
    assert float(flux[0, 0]) == pytest.approx(expected_mass, rel=1e-12)


def test_face_states_picks_owner_and_neighbor() -> None:
    q = _t([[1.0, 0.0, 0.0, 0.0, 2.5], [3.0, 0.0, 0.0, 0.0, 7.5]])
    owner = _t([0])
    neighbor = _t([1])

    left, right = face_states(q, owner, neighbor)

    assert float(left[0, 0]) == 1.0
    assert float(right[0, 0]) == 3.0


def test_face_states_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="q 必须是"):
        face_states(
            _t([[1.0, 0.0, 0.0, 0.0]]),
            _t([0]),
            _t([0]),
        )


def test_face_states_rejects_boundary_sentinel() -> None:
    """``neighbor == -1`` 必须报错 —— 负索引会静默取到最后一个单元。

    DATA_MODEL §6 把这条列为「三个易错点」之首；这里在入口拦住，
    否则它只会表现为一次静默的错值（Sod 上就是激波位置轻微偏移）。
    """
    q = _t([[1.0, 0.0, 0.0, 0.0, 2.5], [3.0, 0.0, 0.0, 0.0, 7.5]])

    with pytest.raises(ValueError, match="边界面哨兵"):
        face_states(q, _t([0, 1]), _t([1, -1]))
