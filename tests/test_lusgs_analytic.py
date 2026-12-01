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


def test_large_pseudo_cfl_is_stable_and_saturates() -> None:
    """粘性算例上大伪时间 CFL 必须**稳定**，且步数**饱和**。

    两条断言各对应一个曾经的真实缺陷：

    1. **稳定**：把粘性刚度加进块对角之前，`cfl=5` 就会压力变负、直接中止
       （ADR 0005 §7 有这段历史）。现在 `cfl=5` 与 `cfl=100` 都必须跑通。
    2. **饱和**：两者必须给出**相同**步数。若步数随 CFL 一直下降，说明还在靠放大步长
       "蹭"收敛，而不是真正稳定 —— 那种情况下继续加大 CFL 迟早重新发散。
    """
    ratio_low, report_low = _decay("euler", 5.0)
    ratio_high, report_high = _decay("euler", 100.0)

    assert ratio_low < 2e-3, f"cfl=5 未收敛到 u≡0: A/A₀={ratio_low:.3e}"
    assert ratio_high < 2e-3, f"cfl=100 未收敛到 u≡0: A/A₀={ratio_high:.3e}"
    assert report_low.steps == report_high.steps, (
        f"步数未饱和: cfl=5 → {report_low.steps} 步，cfl=100 → {report_high.steps} 步"
    )
