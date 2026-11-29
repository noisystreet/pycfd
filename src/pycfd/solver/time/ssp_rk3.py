"""三阶强稳定性保持 Runge-Kutta（Shu–Osher，SSP-RK3）。

.. math::

    \\begin{aligned}
    u^{(1)} &= u^n + dt\\,L(u^n) \\\\
    u^{(2)} &= \\tfrac34 u^n + \\tfrac14 u^{(1)} + \\tfrac14 dt\\,L(u^{(1)}) \\\\
    u^{n+1} &= \\tfrac13 u^n + \\tfrac23 u^{(2)} + \\tfrac23 dt\\,L(u^{(2)})
    \\end{aligned}

**与经典 RK4 的关键差别**：SSP 格式保持前向 Euler 的强稳定性 —— 只要 Euler 在
``dt`` 下不产生新极值，SSP-RK3 同样不会。这正是带限制器的 MUSCL 需要的：非 SSP 的
经典 RK4 会在间断附近造出新的极值，把限制器压住的振荡又放回来。

代价：
- 每步 **3 次**残差评估（RK4 是 4 次），单步更便宜；
- 但 CFL 上限约 **1**（RK4 约 2.8），步数更多。

等步长下 RK4 的总残差评估次数是 ``4 × dt_total/(2.8·dt_cfl)``，SSP-RK3 是
``3 × dt_total/(1.0·dt_cfl)`` —— 后者反而更多。所以选它的理由不是效率，而是
**单调性**；在一阶空间离散下空间误差主导，时间阶数本就不是瓶颈。
"""

from __future__ import annotations

import torch

from pycfd.solver.operator import SpatialOperator
from pycfd.solver.state import Conserved, Residual
from pycfd.solver.time.step_size import as_column, check_nonnegative


def ssp_rk3_step(
    conserved: Conserved,
    operator: SpatialOperator,
    *,
    dt: float | torch.Tensor,
) -> tuple[Conserved, Residual]:
    """推进一个 SSP-RK3 步。

    Args:
        conserved: 当前守恒量（无量纲）。
        operator: 空间算子；每个阶段调一次 ``residual``（粘性通量按该阶段状态重算）。
        dt: 无量纲时间步长，须 ``>= 0``。可为标量，也可为 ``(n_cells,)`` 张量
            （局部时间步长）。

    Returns:
        ``(新状态, k1)``。``k1`` 是本步起始处的残差，供监控收敛用 ——
        它不是 ``(U^{n+1} - U^n)/dt``（后者是三个阶段的加权组合）。

    Raises:
        ValueError: ``dt`` 为负。
    """
    check_nonnegative(dt)
    dt = as_column(dt)

    volume = conserved.volume
    q0 = conserved.q

    k1 = operator.residual(conserved)
    stage1 = Conserved(q=q0 + dt * k1.dudt, volume=volume)

    k2 = operator.residual(stage1)
    stage2 = Conserved(
        q=0.75 * q0 + 0.25 * stage1.q + 0.25 * dt * k2.dudt,
        volume=volume,
    )

    k3 = operator.residual(stage2)
    # (1/3)u^n + (2/3)u^(2) + (2/3)dt·L(u^(2)) —— 同乘 3 再除，少两次乘法
    updated = Conserved(
        q=(q0 + 2.0 * stage2.q + 2.0 * dt * k3.dudt) / 3.0,
        volume=volume,
    )
    return updated, k1
