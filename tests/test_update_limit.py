"""方案 F（``max_update_fraction``）的测试：限幅行为、关闭时的逐位不变、统计口径。

对应 ADR 0006 §5 D5：「先按比例缩放该点 ΔU、再记账、降到底才报错」，且**默认关闭、
关闭时逐位不变**。四类断言各管一件事：

1. 未配置与显式 ``None`` 逐位一致 ⇒ 引入本机制没有改变任何既有结果；
2. 阈值宽松时不误触发 ⇒ 正常算例的缩放因子恒为 1；
3. 人为把一个单元打坏 ⇒ 该点 ΔU 被压住，一步之后 ρ 与 p 仍为正；
4. 统计不静默 ⇒ 报告里能读到被缩放的单元·步数与最小因子（ADR 要求「不许静默」）。

实现口径见 :meth:`pycfd.solver.time.euler.ImplicitEuler._limit_update`。
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time.integrate import IntegrateOptions, integrate

GAMMA = 1.4


def _mesh(n: int) -> StructuredMesh:
    return build_structured((n,), ((0.0, 1.0),), DEFAULT_RUNTIME)


def _state(
    mesh: StructuredMesh,
    *,
    rho: list[float] | None = None,
    u: float = 3.0,
    p: list[float] | None = None,
) -> Conserved:
    """由原始量构造守恒量；``T`` 按 ``T = p/ρ``（``R = 1`` 的无量纲口径）给。"""
    n = len(mesh.cells)
    rhos = rho if rho is not None else [1.0] * n
    pressures = p if p is not None else [1.0] * n
    tensor = DEFAULT_RUNTIME.tensor
    prim = Primitive(
        rho=tensor(rhos),
        vel=tensor([[u, 0.0, 0.0] for _ in range(n)]),
        p=tensor(pressures),
        T=tensor([pi / ri for ri, pi in zip(rhos, pressures, strict=True)]),
    )
    return IdealGas(gamma=GAMMA).conserved_from_primitive(prim, mesh.cells.volume)


def _options(*, max_steps: int = 1, **kwargs: object) -> IntegrateOptions:
    """隐式推进的公共选项。

    ``cfl_ramp_steps = 0`` 必须显式给：默认爬坡会从 0.01 起步，``ΔU`` 太小，
    限幅根本不会被触发，测出来的「未触发」是假阳性。
    """
    return IntegrateOptions(
        gamma=GAMMA,
        cfl=2.0,
        t_end=1.0,
        max_steps=max_steps,
        residual_tol=None,
        scheme="euler",
        cfl_ramp_steps=0,
        **kwargs,  # type: ignore[arg-type]
    )


def test_unconfigured_matches_explicit_none() -> None:
    """未配置 ``max_update_fraction`` 与显式 ``None`` 必须逐位一致，且计数为 0、因子为 1。"""
    mesh = _mesh(8)
    state = _state(mesh, u=3.0)

    implicit = _options(max_steps=10)
    explicit_none = replace(implicit, max_update_fraction=None)

    a_state, a_report = integrate(state, mesh.faces, implicit)
    b_state, b_report = integrate(state, mesh.faces, explicit_none)

    assert torch.equal(a_state.q, b_state.q), "关闭限幅时结果变了 —— 破坏「逐位不变」的承诺"
    assert a_report.limited_cells == 0
    assert a_report.min_update_factor == 1.0
    assert b_report.limited_cells == 0


def test_loose_threshold_never_triggers() -> None:
    """阈值 10.0（远超任何合理变化）时不得误触发：正常算例的因子应恒为 1。"""
    n = 16
    rho = [1.0 + 0.01 * math.sin(2.0 * math.pi * i / n) for i in range(n)]
    p = [1.0 + 0.01 * math.cos(2.0 * math.pi * i / n) for i in range(n)]
    mesh = _mesh(n)
    state = _state(mesh, rho=rho, p=p, u=1.0)

    _, report = integrate(state, mesh.faces, _options(max_steps=5, max_update_fraction=10.0))

    assert report.limited_cells == 0, f"宽松阈值下仍触发了 {report.limited_cells} 次限幅"
    assert report.min_update_factor == 1.0


def test_bad_single_cell_is_limited_and_keeps_positivity() -> None:
    """把一个单元的密度压到 1/1000：该点 ΔU 必须被压住，且一步后 ρ>0、p>0 仍成立。

    ``ratio`` 取 ``ρ`` 与内能 ``e`` 的相对变化最大值，所以因子同时约束了 ``e``：
    ``e_new ≥ (1 − f)·e_old > 0`` ⇒ ``p = (γ−1)e`` 为正，这条不依赖夹值。
    """
    mesh = _mesh(8)
    rho = [1.0] * 8
    rho[0] = 1.0e-3
    state = _state(mesh, rho=rho, u=3.0)

    final, report = integrate(state, mesh.faces, _options(max_update_fraction=0.05))

    assert report.limited_cells >= 1, "打坏一个单元却没有触发限幅"
    assert 0.0 < report.min_update_factor < 1.0, (
        f"最小缩放因子应为 (0, 1)，实测 {report.min_update_factor}"
    )

    prim = IdealGas(gamma=GAMMA).primitive(final)
    assert bool((prim.rho > 0).all()), f"密度出现非正：min={float(prim.rho.min())}"
    assert bool((prim.p > 0).all()), f"压力出现非正：min={float(prim.p.min())}"
    assert torch.isfinite(final.q).all()


def test_tiny_fraction_still_keeps_positivity() -> None:
    """阈值取 1e-3（比 SU2 的 0.2 严格 200 倍）也必须守住正性，且因子允许被直接置 0。"""
    mesh = _mesh(8)
    rho = [1.0] * 8
    rho[0] = 1.0e-6
    state = _state(mesh, rho=rho, u=5.0)

    final, report = integrate(state, mesh.faces, _options(max_update_fraction=1.0e-3))

    assert report.limited_cells >= 1
    assert 0.0 <= report.min_update_factor < 1.0
    prim = IdealGas(gamma=GAMMA).primitive(final)
    assert bool((prim.rho > 0).all())
    assert bool((prim.p > 0).all())
    assert torch.isfinite(final.q).all()
