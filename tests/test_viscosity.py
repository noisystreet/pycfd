"""Sutherland 无量纲化的测试。

核心断言是**归一化自洽**与**与有量纲公式等价**：前者钉住 ``μ̂(1) = 1``（来流粘度为 1，
与 ``ρ̂_∞ = T̂_∞ = 1`` 同级），后者钉住「无量纲推导没有漏项」—— 用独立写一遍的有量纲
Sutherland 在多个温度点上逐点比对，任何 ``S/T_suth`` 之类的写错都会立刻暴露。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.solver.viscosity import SUTHERLAND_AIR, Sutherland

#: 温度参考与有量纲 Sutherland 的「定义点」故意取不同值：
#: 归一化后 ``μ_suth`` 与 ``T_suth`` 都应当被消掉，只留 ``S* = S / T_ref``。
_T_REF = 300.0
_T_SUTH = 273.15
_MU_SUTH = 1.716e-5


def _dimensional_mu(temperature: float, sutherland: float = SUTHERLAND_AIR) -> float:
    """有量纲 Sutherland（SI），独立实现，作为参照。"""
    return (
        _MU_SUTH
        * (temperature / _T_SUTH) ** 1.5
        * (_T_SUTH + sutherland)
        / (temperature + sutherland)
    )


@pytest.mark.parametrize("temperature_ref", [200.0, 300.0, 1000.0])
def test_free_stream_viscosity_is_normalised_to_one(temperature_ref: float) -> None:
    """``μ̂(T̂=1) = 1`` —— 来流粘度归一化为 1，与 ``ρ̂_∞ = T̂_∞ = 1`` 同级自洽。"""
    model = Sutherland.from_dimensions(SUTHERLAND_AIR, temperature_ref)

    value = model(DEFAULT_RUNTIME.tensor([1.0]))

    assert float(value[0]) == pytest.approx(1.0, rel=1e-15)


def test_ratio_is_sutherland_over_reference_temperature() -> None:
    """``S*`` 的分母是 ``T_ref``（= T_∞），不是 ``T_suth``。"""
    model = Sutherland.from_dimensions(SUTHERLAND_AIR, _T_REF)

    assert model.sutherland_ratio == pytest.approx(SUTHERLAND_AIR / _T_REF, rel=1e-15)


@pytest.mark.parametrize("temperature", [150.0, 250.0, _T_REF, 600.0, 1500.0])
def test_matches_dimensional_sutherland(temperature: float) -> None:
    """与有量纲公式逐点等价：``μ_dim(T) / μ_dim(T_ref) == μ̂(T / T_ref)``。

    这条钉住「无量纲化没有漏项」。若把 ``S*`` 写成 ``S/T_suth``，这里会在除 ``T = T_ref``
    之外的每个点失败。
    """
    model = Sutherland.from_dimensions(SUTHERLAND_AIR, _T_REF)
    expected = _dimensional_mu(temperature) / _dimensional_mu(_T_REF)

    got = model(DEFAULT_RUNTIME.tensor([temperature / _T_REF]))

    assert float(got[0]) == pytest.approx(expected, rel=1e-12)


def test_viscosity_grows_with_temperature() -> None:
    """单调递增 —— 空气的粘度随温度上升，这是模型的基本定性行为。"""
    model = Sutherland.from_dimensions(SUTHERLAND_AIR, _T_REF)
    grid = DEFAULT_RUNTIME.tensor([0.5, 0.75, 1.0, 1.5, 2.0, 3.0])

    values = model(grid)

    assert bool((values[1:] > values[:-1]).all())


def test_temperature_dependence_is_measurable() -> None:
    """300 K 下 ``T̂`` 从 0.5 到 2 的粘度变化约 2.9 倍 —— 常数粘度的失真量级。

    这个数字写进测试是为了让「为什么必须用 Sutherland」有个可核对的量，而不是一句判断。
    """
    model = Sutherland.from_dimensions(SUTHERLAND_AIR, _T_REF)

    values = model(DEFAULT_RUNTIME.tensor([0.5, 2.0]))

    assert float(values[1] / values[0]) == pytest.approx(2.9, rel=0.05)


@pytest.mark.parametrize("temperature", [0.0, -0.1, -5.0])
def test_nonpositive_temperature_is_rejected(temperature: float) -> None:
    """非正温度必须报错 —— ``T̂^{3/2}`` 对负数是 nan，且负 T 意味着负 p/ρ。"""
    model = Sutherland.from_dimensions(SUTHERLAND_AIR, _T_REF)

    with pytest.raises(ValueError, match="无量纲温度必须为正"):
        model(DEFAULT_RUNTIME.tensor([1.0, temperature]))


def test_rejects_nonpositive_parameters() -> None:
    """``S`` 与 ``T_ref`` 都必须为正，否则 ``S*`` 无意义。"""
    with pytest.raises(ValueError, match="都必须为正"):
        Sutherland.from_dimensions(0.0, _T_REF)
    with pytest.raises(ValueError, match="都必须为正"):
        Sutherland.from_dimensions(SUTHERLAND_AIR, -1.0)


def test_preserves_shape_dtype_and_device() -> None:
    """与输入同形状 / dtype / device —— 数值路径里会被直接喂单元数组。"""
    model = Sutherland.from_dimensions(SUTHERLAND_AIR, _T_REF)
    field = torch.full((2, 3), 1.2, dtype=torch.float32)

    out = model(field)

    assert out.shape == field.shape
    assert out.dtype == field.dtype
    assert out.device == field.device
