"""在有**解析解**的算例上验证隐式 LU-SGS（`scheme="euler"`）。

复用 `test_viscous_analytic.py` 的双周期盒剪切波：``u = (U₀e^{-νk²t}cos(ky), 0, 0)``、
``ρ/p/T`` 均匀、``ν = 1/Re``。它给这件事提供了两个**可判定**的参照：

1. **解析稳态是 ``u ≡ 0``** —— 隐式把波压到零，就是收敛到解析解，而不是"看起来降了"；
2. **``viscous = None`` 时该模态是 Euler 的精确稳态** —— 隐式必须**逐位**保留它。
   这一条专门抓"隐式更新公式自己往场里注入耗散"这类错误（比如符号错、或
   ``I/Δτ`` 与 ``J`` 的权重写反）。

实测（N=16、Re=100、`residual_tol=1e-3`）：

===================  ==========  ===========  ==================
方案                 步数        最终 A/A₀    说明
===================  ==========  ===========  ==================
rk4 cfl=0.8          799         9.9e-4       显式基准
euler（隐式）cfl=1   566         9.7e-4       受 Δτ 限制
euler（隐式）cfl≥5   357         9.8e-4       **CFL 饱和**，比显式少 2.24×
===================  ==========  ===========  ==================

``cfl = 5 / 20 / 100 / 500`` 给出**完全相同**的 357 步 —— 这是隐式算子被正确稳定的
标志：到达饱和后收敛率由物理与算子质量决定，不再由稳定性决定。

粘性只以**标量谱半径**进块对角（Blazek 式 6.19/6.51），``L``/``U`` 的支撑不变 ——
所以“只取对角项”不是向性能妥协，而是因为粘性刚度本来就是局部的。
"""

from __future__ import annotations

import math

import pytest

from pycfd.solver.time.integrate import IntegrateOptions, IntegrationReport, integrate
from test_viscous_analytic import (
    _GAMMA,
    _mode_amplitude,
    _shear_regions,
    _shear_wave,
    _viscous,
)

_K = 2.0 * math.pi
_U0 = 0.01
_N = 16
_RE = 100.0


def _decay(
    scheme: str,
    cfl: float,
    *,
    viscous: bool = True,
    max_steps: int = 2000,
    residual_tol: float = 1.0e-3,
    omega: float | None = None,
) -> tuple[float, IntegrationReport]:
    """跑剪切波，返回 ``(最终幅度 / 初始幅度, 报告)``。"""
    mesh, conserved = _shear_wave(_N, _K, _U0)
    amplitude_0 = _mode_amplitude(mesh, conserved, _K)
    options = IntegrateOptions(
        gamma=_GAMMA,
        cfl=cfl,
        t_end=1.0e9,
        max_steps=max_steps,
        residual_tol=residual_tol,
        scheme=scheme,
        viscous=_viscous(_RE) if viscous else None,
        omega=omega,
        # 量的是固定 CFL 下的收敛步数，关掉爬坡（默认 0.01→10/1000 会让对比失真）。
        cfl_ramp_steps=0,
    )
    final, report = integrate(
        conserved, mesh.faces, options, mesh=mesh, boundary_regions=_shear_regions(mesh)
    )
    return _mode_amplitude(mesh, final, _K) / amplitude_0, report


def test_implicit_preserves_exact_steady_state() -> None:
    """``viscous = None``：剪切波是 Euler 的**精确**稳态，隐式必须逐位不改动它。

    该模态的 Euler 残差投影恒为零（``u_y = 0`` ⇒ 无质量通量、``p`` 均匀 ⇒ 无压差），
    所以 ``ΔU`` 应当**精确**为零。若隐式更新公式自己注入耗散（符号错、``I/Δτ`` 与
    ``J`` 权重写反、``jacobian_sign`` 漏传），这条会立刻炸。
    """
    ratio, report = _decay("euler", 5.0, viscous=False, max_steps=50, residual_tol=0.0)

    assert report.steps == 50
    assert abs(ratio - 1.0) < 1e-12, (
        f"隐式在精确稳态上引入了改动: A/A₀={ratio:.16f}（偏差 {abs(ratio - 1.0):.3e}）"
    )


@pytest.mark.slow
def test_implicit_converges_to_analytic_steady_state_and_beats_explicit_in_steps() -> None:
    """隐式必须收敛到解析稳态 ``u ≡ 0``，且步数少于显式。

    两条断言的分工：

    1. ``A/A₀ < 2e-3`` —— 收敛到解析解。两者用的是同一 ``residual_tol``，所以是
       **同一个收敛水平**上的比较，不是各自看运气；
    2. ``隐式步数 < 0.6 × 显式步数`` —— 实测 357 vs 799（2.24×）。隐式取 ``cfl=20``
       （饱和区）：``cfl=1`` 时反而更慢（566 步），因为粘性对角把 ΔU 压小了却没用上
       大步长 —— **比较必须在隐式的设计工作点上做**，否则是用它的坏档位去比。
    """
    implicit_ratio, implicit_report = _decay("euler", 20.0)
    explicit_ratio, explicit_report = _decay("rk4", 0.8)

    assert implicit_ratio < 2e-3, (
        f"隐式没收敛到解析稳态 u≡0: A/A₀={implicit_ratio:.3e}"
        f"（{implicit_report.steps} 步，残差 {implicit_report.relative_residual:.2e}）"
    )
    assert explicit_ratio < 2e-3, (
        f"显式基准本身没收敛到 u≡0: A/A₀={explicit_ratio:.3e}（{explicit_report.steps} 步）"
    )

    assert implicit_report.steps < 0.6 * explicit_report.steps, (
        f"隐式步数没优势: 隐式 {implicit_report.steps} vs 显式 {explicit_report.steps}"
        f"（比值 {implicit_report.steps / explicit_report.steps:.2f}，预期 < 0.6）"
    )


@pytest.mark.slow
def test_large_pseudo_cfl_is_stable_and_saturates() -> None:
    """大伪时间 CFL 必须**稳定**且步数**饱和** —— 前提是配上 ``omega``。

    两条断言各对应一个曾经的真实缺陷：

    1. **稳定**：把粘性刚度加进块对角之前，`cfl=5` 就会压力变负、直接中止
       （ADR 0005 §7 有这段历史）。
    2. **加大 CFL 不劣化**：`cfl=100` 的步数不得多于 `cfl=5`。

    .. note::
       **不要断言「步数饱和」（两档完全相等）**。那是 `Δτ` 还被粘性夹住时的假象 ——
       当时两档的 `Δτ` 都被同一个下界钉住，所以步数恰好相同。**去掉粘性夹持后**
       （本 PR 的改动 1），`Δτ` 真的随 CFL 放大，两档给出 547 vs 472 步，
       不再相等。这是**正确**行为：`Δτ` 越大，到达同一残差水平的步数越少。
    """
    ratio_low, report_low = _decay("euler", 5.0, omega=1.5)
    ratio_high, report_high = _decay("euler", 100.0, omega=1.5)

    assert ratio_low < 2e-3, f"cfl=5 未收敛到 u≡0: A/A₀={ratio_low:.3e}"
    assert ratio_high < 2e-3, f"cfl=100 未收敛到 u≡0: A/A₀={ratio_high:.3e}"
    assert report_high.steps <= report_low.steps, (
        f"加大 CFL 反而更慢: cfl=5 → {report_low.steps} 步，"
        f"cfl=100 → {report_high.steps} 步（预期不增）"
    )


def test_omega_preserves_the_exact_steady_state() -> None:
    """ω 只改隐式算子，**不该扰动精确稳态**（`viscous=None` 的剪切波）。

    ``R = 0 ⇒ ΔU = 0``，与算子无关。这条与「无粘对照」分工不同：那条抓的是
    「更新公式自己注入耗散」，这条抓的是「**ω 的符号或缩放错了**」—— 比如把
    隐式耗散加成反阻尼，或把它漏进了残差。
    """
    ratio, report = _decay("euler", 5.0, viscous=False, max_steps=50, residual_tol=0.0, omega=1.5)

    assert report.steps == 50
    assert abs(ratio - 1.0) < 1e-12, (
        f"带 ω 时精确稳态被扰动: A/A₀={ratio:.16f}（偏差 {abs(ratio - 1.0):.3e}）"
    )


@pytest.mark.slow
def test_omega_does_not_change_the_converged_state() -> None:
    """ω 改变**收敛路径**，但不改变**收敛到的解**（解析稳态 ``u ≡ 0``）。

    这是 ω 的合法性判据：它只能当稳定项/预条件，不能进残差。若它混进了残差，
    带 ω 的解会落在别的稳态上（本例里就会是一个非零残留幅度）。
    """
    plain, _ = _decay("euler", 20.0, omega=None)
    damped, report = _decay("euler", 20.0, omega=1.5)

    assert plain < 2e-3, f"无 ω 时未收敛到 u≡0: A/A₀={plain:.3e}"
    assert damped < 2e-3, (
        f"带 ω 时未收敛到 u≡0: A/A₀={damped:.3e}（{report.steps} 步） —— ω 不应改变稳态解"
    )


def test_cfl_ramp_is_wired_into_the_main_loop() -> None:
    """默认 CFL 爬坡必须真的影响主循环的步长，而不只是 ``_ramp_cfl`` 算对了。

    这条是回归保护：``integrate`` 的循环里如果忘了用 ``replace(options, cfl=ramped)``
    构造 ``step_options``，开/关爬坡的时间推进就会**一模一样**，这里立刻红。

    实测基准（手工跑过一次，现固化为断言）：

    - 开爬坡从 0.01 起步，同样步数下 ``t`` 比固定 ``cfl=10`` 小三个量级；
    - 相邻步的增量比恒为几何比 ``(end/start)^(1/steps)`` —— 逐位相等。
    """
    mesh, conserved = _shear_wave(_N, _K, _U0)
    regions = _shear_regions(mesh)

    def times(**overrides: object) -> list[float]:
        marks: list[float] = []
        options = IntegrateOptions(
            gamma=_GAMMA,
            cfl=10.0,
            t_end=1.0e9,
            max_steps=8,
            scheme="euler",
            **overrides,  # type: ignore[arg-type]
        )
        integrate(
            conserved,
            mesh.faces,
            options,
            mesh=mesh,
            boundary_regions=regions,
            on_step=lambda _step, t, _state, _rms: marks.append(t),
        )
        return marks

    ramped = times()
    fixed = times(cfl_ramp_steps=0)

    assert len(ramped) == len(fixed) == 8
    assert all(a < b for a, b in zip(ramped, fixed, strict=True)), "爬坡没有生效"

    ratios = [(ramped[i + 1] - ramped[i]) / (ramped[i] - ramped[i - 1]) for i in range(1, 7)]
    assert max(ratios) - min(ratios) < 1e-9, "增量比不是常数 —— 不是几何插值"
    assert ratios[0] == pytest.approx((10.0 / 0.01) ** (1.0 / 1000), rel=1e-9)
