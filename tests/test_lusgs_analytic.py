"""在有**解析解**的算例上验证隐式 LU-SGS（`scheme="euler"`）。

复用 `test_viscous_analytic.py` 的双周期盒剪切波：``u = (U₀e^{-νk²t}cos(ky), 0, 0)``、
``ρ/p/T`` 均匀、``ν = 1/Re``。它给这件事提供了两个**可判定**的参照：

1. **解析稳态是 ``u ≡ 0``** —— 隐式把波压到零，就是收敛到解析解，而不是"看起来降了"；
2. **``viscous = None`` 时该模态是 Euler 的精确稳态** —— 隐式必须**逐位**保留它。
   这一条专门抓"隐式更新公式自己往场里注入耗散"这类错误（比如符号错、或
   ``I/Δτ`` 与 ``J`` 的权重写反）。

实测（N=16）：

===================  ==========  ===========  ==================
方案                 步数        最终 A/A₀    说明
===================  ==========  ===========  ==================
rk4 cfl=0.8          799         9.9e-4       显式基准
euler（隐式）cfl=1   389         9.4e-4       少 2.05× 步数
===================  ==========  ===========  ==================

.. warning::
   **隐式在粘性算例上目前只能取 cfl ≈ 1**：`:func:`pycfd.solver.jacobian.build` 只对
   **无粘**通量求导，粘性项没有进入隐式算子。实测 cfl=5 及以上会发散（压力变负）。
   所以下面的「少 2 倍步数」是**一阶后向 Euler 相对 RK4 的稳定性优势**，不是大 CFL 的
   加速。补上粘性 Jacobian 才能放开 CFL —— 那是独立的一步。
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
    2. ``隐式步数 < 0.7 × 显式步数`` —— 实测 389 vs 799（2.05×）。留到 0.7 是因为这个
       比值取决于格式的**稳定域**（后向 Euler 对刚性粘性模态比 RK4 更能压），不是
       实现细节，不该随重构剧烈抖动。
    """
    implicit_ratio, implicit_report = _decay("euler", 1.0)
    explicit_ratio, explicit_report = _decay("rk4", 0.8)

    assert implicit_ratio < 2e-3, (
        f"隐式没收敛到解析稳态 u≡0: A/A₀={implicit_ratio:.3e}"
        f"（{implicit_report.steps} 步，残差 {implicit_report.relative_residual:.2e}）"
    )
    assert explicit_ratio < 2e-3, (
        f"显式基准本身没收敛到 u≡0: A/A₀={explicit_ratio:.3e}（{explicit_report.steps} 步）"
    )

    assert implicit_report.steps < 0.7 * explicit_report.steps, (
        f"隐式步数没优势: 隐式 {implicit_report.steps} vs 显式 {explicit_report.steps}"
        f"（比值 {implicit_report.steps / explicit_report.steps:.2f}，预期 < 0.7）"
    )


@pytest.mark.parametrize("cfl", [5.0, 20.0])
def test_large_pseudo_cfl_on_viscous_case_is_known_broken(cfl: float) -> None:
    """记录**已知限制**：粘性算例上大伪时间 CFL 会发散，因为隐式算子缺粘性 Jacobian。

    这条测试不是"证明实现正确"，而是把当前的边界钉住：
    ``jacobian.build`` 只对无粘通量求导，粘性刚度不在算子里，于是 ``I/Δτ`` 一旦被
    放大（大 CFL）就没有任何东西能压住它。日后补上粘性 Jacobian 时，**这条应当失败**
    —— 那时把它删掉并换成正向的「大 CFL 可用」用例。
    """
    with pytest.raises(ValueError, match="非正"):
        _decay("euler", cfl, max_steps=200, residual_tol=0.0)
