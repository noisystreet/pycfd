"""四阶 Runge-Kutta 时间推进（无量纲）。

经典 RK4：

.. math::

    \\begin{aligned}
    k_1 &= R(U^n) \\\\
    k_2 &= R(U^n + \\tfrac{dt}{2}k_1) \\\\
    k_3 &= R(U^n + \\tfrac{dt}{2}k_2) \\\\
    k_4 &= R(U^n + dt\\,k_3) \\\\
    U^{n+1} &= U^n + \\tfrac{dt}{6}\\left(k_1 + 2k_2 + 2k_3 + k_4\\right)
    \\end{aligned}

**这不是 SSP-RK**。4 阶 4 级的强稳定性保持格式不存在，经典 RK4 在强间断附近不保
单调。选它是因为：本项目当前的空间离散是**一阶**，数值耗散已经足以抑制振荡，
RK4 的时间精度不会成为瓶颈。**若将来引入 MUSCL 限制器，应换成 SSP-RK3
（Shu–Osher）**，否则限制器的单调性会被时间推进抵消。

每步需要 4 次残差评估。低存储版本（Williamson）可把内存从 4N 降到 2N，
一阶格式下不值得增加复杂度，暂不采用。
"""

from __future__ import annotations

import torch

from pycfd.solver.operator import SpatialOperator
from pycfd.solver.state import Conserved, Residual
from pycfd.solver.time.step_size import as_column, check_nonnegative


def _shifted(base: Conserved, increment: torch.Tensor, factor: float | torch.Tensor) -> Conserved:
    """``U + factor * increment``，体积保持不变。``factor`` 可为逐单元列向量。"""
    return Conserved(q=base.q + factor * increment, volume=base.volume)


def rk4_step(
    conserved: Conserved,
    operator: SpatialOperator,
    *,
    dt: float | torch.Tensor,
) -> tuple[Conserved, Residual]:
    """推进一个 RK4 步。

    Args:
        conserved: 当前守恒量（无量纲）。
        operator: 空间算子（:class:`~pycfd.solver.operator.SpatialOperator`）。
            每个阶段都会调一次它的 ``residual`` —— 粘性通量因此按**该阶段的状态**
            重算，语义与重构前一致。
        dt: 无量纲时间步长，须 ``>= 0``。可为标量（全场同步），也可为
            ``(n_cells,)`` 张量（局部时间步长，各单元走自己的步）。

    Returns:
        ``(新状态, k1)``。``k1`` 是本步起始处的残差，供监控收敛用 ——
        它不是 ``(U^{n+1} - U^n)/dt``，后者是四点加权平均。

    Raises:
        ValueError: ``dt`` 为负。
    """
    check_nonnegative(dt)

    dt_col = as_column(dt)
    half = 0.5 * dt_col
    k1 = operator.residual(conserved)
    k2 = operator.residual(_shifted(conserved, k1.dudt, half))
    k3 = operator.residual(_shifted(conserved, k2.dudt, half))
    k4 = operator.residual(_shifted(conserved, k3.dudt, dt_col))

    weighted = (k1.dudt + 2.0 * k2.dudt + 2.0 * k3.dudt + k4.dudt) * (dt_col / 6.0)
    updated = Conserved(q=conserved.q + weighted, volume=conserved.volume)
    return updated, k1
