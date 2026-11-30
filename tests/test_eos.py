"""状态容器与理想气体 EOS 的测试（无量纲口径）。

口径见 [ADR 0003](../../docs/adr/0003-nondimensional-formulation.md)。

最关键的断言是**来流状态**：``rho* = 1``、``T* = 1``、``p* = 1/gamma``、``a* = 1``。
``a* = 1`` 直接反映「``U_ref = a_inf``」这条参考量约定；``T* = 1`` 反映
``R* = 1/gamma``（若取 ``gamma*R`` 会得 ``gamma^2 R``）。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.solver import eos as eos_mod
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import N_VARS, Conserved, Primitive, Residual, SolverState

_GAMMA = 1.4


def _scalar(values: list[float] | list[list[float]]) -> torch.Tensor:
    """一维或二维的 float 字面量 → 契约 dtype/device 的张量。"""
    return DEFAULT_RUNTIME.tensor(values)


def _vectors(rows: list[list[float]]) -> torch.Tensor:
    return DEFAULT_RUNTIME.tensor(rows)


def _freestream_primitive(n_cells: int = 1) -> Primitive:
    """来流：``rho* = 1``、``u* = 0``、``p* = 1/gamma``、``T* = 1``。"""
    return Primitive(
        rho=_scalar([1.0] * n_cells),
        vel=_vectors([[0.0, 0.0, 0.0] for _ in range(n_cells)]),
        p=_scalar([1.0 / _GAMMA] * n_cells),
        T=_scalar([1.0] * n_cells),
    )


# ---------------------------------------------------------------------------
# EOS：无量纲气体常数与来流自洽性
# ---------------------------------------------------------------------------


def test_gas_constant_is_reciprocal_gamma() -> None:
    """``R* = 1/gamma``（ADR §2.2）。"""
    assert IdealGas(gamma=_GAMMA).gas_constant == pytest.approx(1.0 / _GAMMA, rel=1e-15)


@pytest.mark.parametrize("gamma", [1.0, 0.5, -1.4])
def test_invalid_gamma_is_rejected(gamma: float) -> None:
    with pytest.raises(ValueError, match="gamma"):
        IdealGas(gamma=gamma)


def test_freestream_temperature_and_sound_speed_are_unity() -> None:
    """来流 ``T* = 1``、``a* = 1`` —— 无量纲化是否生效的直接判据。"""
    eos = IdealGas(gamma=_GAMMA)
    prim = eos.primitive(eos.conserved_from_primitive(_freestream_primitive(), _scalar([1.0])))

    assert torch.allclose(prim.T, _scalar([1.0]))
    assert torch.allclose(eos.sound_speed(prim.rho, prim.p), _scalar([1.0]))


def test_freestream_energy_matches_analytic() -> None:
    """``E* = p*/(gamma-1) = 1/(gamma(gamma-1))``。"""
    eos = IdealGas(gamma=_GAMMA)
    cons = eos.conserved_from_primitive(_freestream_primitive(), _scalar([1.0]))

    expected = 1.0 / (_GAMMA * (_GAMMA - 1.0))
    assert torch.allclose(cons.q[:, 4], _scalar([expected]))


def test_primitive_round_trip_is_lossless() -> None:
    """``primitive → conserved → primitive`` 必须还原（含非零速度）。"""
    eos = IdealGas(gamma=_GAMMA)
    prim = Primitive(
        rho=_scalar([1.2, 0.8]),
        vel=_vectors([[3.0, -1.5, 0.25], [0.0, 2.0, -0.5]]),
        p=_scalar([1.5, 0.7]),
        T=_scalar([0.0, 0.0]),  # 占位：conserved_from_primitive 不使用 T
    )
    back = eos.primitive(eos.conserved_from_primitive(prim, _scalar([1.0, 2.0])))

    assert torch.allclose(back.rho, prim.rho)
    assert torch.allclose(back.vel, prim.vel)
    assert torch.allclose(back.p, prim.p)


def test_conserved_component_order_is_contract() -> None:
    """分量顺序固定为 ``[rho, rho*u, rho*v, rho*w, E]``（DATA_MODEL §5.1）。"""
    eos = IdealGas(gamma=_GAMMA)
    prim = Primitive(
        rho=_scalar([2.0]),
        vel=_vectors([[3.0, 5.0, 7.0]]),
        p=_scalar([1.0]),
        T=_scalar([1.0]),
    )
    q = eos.conserved_from_primitive(prim, _scalar([1.0])).q

    assert q.shape == (1, N_VARS)
    assert torch.allclose(q[0, 0], _scalar([2.0]))  # rho
    assert torch.allclose(q[0, 1:4], _scalar([6.0, 10.0, 14.0]))  # rho*u, rho*v, rho*w


def test_non_positive_density_is_rejected() -> None:
    """密度非正必须报错，而不是算出 inf/nan 污染整场。"""
    eos = IdealGas(gamma=_GAMMA)
    q = _scalar([[0.0, 0.0, 0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="rho"):
        eos.pressure(q)


def test_positivity_check_is_on_by_default() -> None:
    """默认必须开启 —— 关掉它是对性能的显式取舍，不能是默认行为。"""
    assert eos_mod.POSITIVITY_CHECKS is True


def test_positivity_check_can_be_disabled_for_hot_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """关掉开关后不再读回（性能路径），但开关恢复后校验立刻回来。

    前者钉住「关掉确实生效」，后者钉住「关掉不是永久副作用」—— 两条缺一条，
    这个开关都可能悄悄变成「一直关着」。
    """
    gas = IdealGas(gamma=_GAMMA)
    q = _scalar([[0.0, 0.0, 0.0, 0.0, 1.0]])

    with monkeypatch.context() as patch:
        patch.setattr(eos_mod, "POSITIVITY_CHECKS", False)
        gas.pressure(q)  # 不抛：校验被跳过（结果不是物理的，但不会拦）

    with pytest.raises(ValueError, match="rho"):
        gas.pressure(q)  # 开关恢复后立刻报错


# ---------------------------------------------------------------------------
# 容器的构造期校验
# ---------------------------------------------------------------------------


def test_conserved_rejects_wrong_var_count() -> None:
    with pytest.raises(ValueError, match="q 必须是"):
        Conserved(q=_scalar([[1.0, 0.0, 0.0, 0.0]]), volume=_scalar([1.0]))


def test_conserved_rejects_volume_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="volume 期望"):
        Conserved(q=_scalar([[1.0, 0.0, 0.0, 0.0, 2.5]]), volume=_scalar([1.0, 1.0]))


def test_conserved_rejects_dtype_mismatch() -> None:
    """dtype 必须显式一致 —— 混用 f32/f64 是静默精度损失的来源。"""
    q = _scalar([[1.0, 0.0, 0.0, 0.0, 2.5]])
    with pytest.raises(ValueError, match="dtype"):
        Conserved(q=q, volume=torch.ones(1, dtype=torch.float32))


def test_primitive_rejects_wrong_velocity_shape() -> None:
    with pytest.raises(ValueError, match="vel 期望"):
        Primitive(
            rho=_scalar([1.0]),
            vel=_scalar([1.0, 0.0]),
            p=_scalar([1.0]),
            T=_scalar([1.0]),
        )


def test_residual_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="dudt 必须是"):
        Residual(dudt=_scalar([[1.0, 2.0]]))


def test_solver_state_rejects_negative_step() -> None:
    cons = Conserved(q=_scalar([[1.0, 0.0, 0.0, 0.0, 2.5]]), volume=_scalar([1.0]))
    with pytest.raises(ValueError, match="step"):
        SolverState(conserved=cons, step=-1, time=0.0, dt=0.0, residual_norm={})
