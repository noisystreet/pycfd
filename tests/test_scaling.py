"""无量纲化参考量的测试（[ADR 0003](../../docs/adr/0003-nondimensional-formulation.md) §6）。

核心断言是**来流必须归一成 ``rho* = 1``、``T* = 1``、``p* = 1/gamma``**。这三条不只是
自检 —— 它们正好钉住 ADR §2.2 定下的 ``R* = 1/gamma``：若按 asimu 源码取
``R* = U_ref^2/T_ref``（互为倒数），用 ``rho* = p*/(R* T*)`` 会算出
``1/(gamma^2 R)``，相关测试立刻失败。
"""

from __future__ import annotations

import math

import pytest

from pycfd.core.scaling import REFERENCE_LENGTH, ReferenceScales

_GAMMA = 1.4
_GAS_CONSTANT = 287.0
_P_INF = 101325.0
_T_INF = 288.15


def _air() -> ReferenceScales:
    """标准空气来流（海平面量级）。"""
    return ReferenceScales.from_freestream(
        pressure=_P_INF,
        temperature=_T_INF,
        gamma=_GAMMA,
        gas_constant=_GAS_CONSTANT,
    )


def test_reference_length_is_one() -> None:
    assert _air().length == REFERENCE_LENGTH
    assert REFERENCE_LENGTH == 1.0


def test_velocity_reference_is_freestream_sound_speed() -> None:
    ref = _air()
    expected = math.sqrt(_GAMMA * _GAS_CONSTANT * _T_INF)
    assert ref.velocity == pytest.approx(expected, rel=1e-15)


def test_pressure_reference_is_gamma_times_freestream() -> None:
    """``p_ref = rho_ref * U_ref^2 = gamma * p_inf``。"""
    assert _air().pressure == pytest.approx(_GAMMA * _P_INF, rel=1e-14)


def test_freestream_normalizes_to_unit_density_and_temperature() -> None:
    ref = _air()
    assert ref.to_nondimensional_density(ref.density) == pytest.approx(1.0, rel=1e-15)
    assert ref.to_nondimensional_temperature(_T_INF) == pytest.approx(1.0, rel=1e-15)


def test_freestream_nondimensional_pressure_is_one_over_gamma() -> None:
    """``p*_inf = 1/gamma``，与 asimu 的算例参数一致。"""
    assert _air().to_nondimensional_pressure(_P_INF) == pytest.approx(1.0 / _GAMMA, rel=1e-14)


def test_nondimensional_gas_constant_is_reciprocal_gamma() -> None:
    """``R* = R * T_ref / U_ref^2`` 恒等于 ``1/gamma``。"""
    assert _air().nondimensional_gas_constant == pytest.approx(1.0 / _GAMMA, rel=1e-14)


def test_eos_is_self_consistent_at_freestream() -> None:
    """用 ``rho* = p*/(R* T*)`` 反算来流必须得 1。

    这条是 ADR §2.2 那处分歧的守门员：若 ``R*`` 取成 ``U_ref^2/T_ref``，
    这里会得到 ``1/(gamma^2 R)`` 而不是 1。
    """
    ref = _air()
    rho_star = ref.to_nondimensional_pressure(_P_INF) / (
        ref.nondimensional_gas_constant * ref.to_nondimensional_temperature(_T_INF)
    )
    assert rho_star == pytest.approx(1.0, rel=1e-14)


def test_time_reference_is_length_over_velocity() -> None:
    ref = _air()
    assert ref.time == pytest.approx(REFERENCE_LENGTH / ref.velocity, rel=1e-15)


def test_energy_reference_equals_pressure_reference() -> None:
    """能量密度与压力同量纲（``rho_ref U_ref^2``）。"""
    ref = _air()
    assert ref.energy_density == ref.pressure


@pytest.mark.parametrize(
    ("to_nondim", "to_dim", "value"),
    [
        ("to_nondimensional_pressure", "to_dimensional_pressure", 101325.0),
        ("to_nondimensional_density", "to_dimensional_density", 1.225),
        ("to_nondimensional_velocity", "to_dimensional_velocity", 340.0),
        ("to_nondimensional_time", "to_dimensional_time", 1.5e-3),
        ("to_nondimensional_energy", "to_dimensional_energy", 2.5e5),
        ("to_nondimensional_temperature", "to_dimensional_temperature", 300.0),
    ],
)
def test_round_trip_is_lossless(to_nondim: str, to_dim: str, value: float) -> None:
    """SI → 无量纲 → SI 必须无损（ADR §6 要求 < 1e-14）。"""
    ref = _air()
    back = getattr(ref, to_dim)(getattr(ref, to_nondim)(value))
    assert back == pytest.approx(value, rel=1e-14)


def test_summary_mentions_every_reference() -> None:
    """ADR §3.2 要求 `case/` 在日志中打印完整参考量。"""
    text = _air().summary()
    for key in ("L_ref", "U_ref", "T_ref", "rho_ref", "p_ref", "t_ref", "R*"):
        assert key in text, f"摘要缺少 {key}：{text}"


@pytest.mark.parametrize(
    "override",
    [
        {"pressure": 0.0},
        {"pressure": -1.0},
        {"temperature": 0.0},
        {"gamma": 1.0},
        {"gamma": 0.9},
        {"gas_constant": 0.0},
    ],
)
def test_invalid_freestream_is_rejected(override: dict[str, float]) -> None:
    """非法来流必须在构造期拒绝，而不是留到求解时产生 nan。"""
    params: dict[str, float] = {
        "pressure": _P_INF,
        "temperature": _T_INF,
        "gamma": _GAMMA,
        "gas_constant": _GAS_CONSTANT,
    }
    params.update(override)
    with pytest.raises(ValueError):
        ReferenceScales.from_freestream(**params)


def test_flux_scales_are_three_distinct_references() -> None:
    """通量三分量尺度互不相等 —— 统一乘 ``p_ref`` 会把质量与能量还原错。"""
    ref = _air()
    mass, momentum, energy = ref.flux_scales

    assert mass == pytest.approx(ref.density * ref.velocity, rel=1e-15)
    assert momentum == pytest.approx(ref.pressure, rel=1e-15)
    assert energy == pytest.approx(ref.density * ref.velocity**3, rel=1e-15)
    assert len({mass, momentum, energy}) == 3, "三个尺度必须互不相同，否则这个契约没意义"


def test_residual_scales_are_flux_scales_over_length() -> None:
    """``dU/dt`` 的尺度 = 通量尺度 / ``L_ref``。

    由 ``dU/dt = -(1/V)∮F·n dA`` 推得：``[U]/t = [F]·L²/L³ = [F]/L``。
    """
    ref = _air()
    for residual, flux in zip(ref.residual_scales, ref.flux_scales, strict=True):
        assert residual == pytest.approx(flux / ref.length, rel=1e-15)
