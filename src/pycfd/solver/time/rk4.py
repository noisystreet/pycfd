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

from pycfd.mesh.topology import Faces
from pycfd.solver.assemble import FaceStates, assemble
from pycfd.solver.state import Conserved, Residual
from pycfd.solver.viscous import ViscousOperator


def _shifted(base: Conserved, increment: torch.Tensor, factor: float) -> Conserved:
    """``U + factor * increment``，体积保持不变。"""
    return Conserved(q=base.q + factor * increment, volume=base.volume)


def rk4_step(
    conserved: Conserved,
    faces: Faces,
    *,
    gamma: float,
    dt: float,
    face_states: FaceStates | None = None,
    viscous: ViscousOperator | None = None,
) -> tuple[Conserved, Residual]:
    """推进一个 RK4 步。

    Args:
        conserved: 当前守恒量（无量纲）。
        faces: 面拓扑，须满足「内部面在前」。
        gamma: 比热比。
        dt: 无量纲时间步长，须 ``>= 0``。
        face_states: 面状态来源；``None`` 走一阶 / 零梯度。
        viscous: 粘性算子；``None`` 表示纯 Euler。每个阶段都会重算它的通量 ——
            梯度随状态变，跨阶段复用会静默引入时间误差。

    Returns:
        ``(新状态, k1)``。``k1`` 是本步起始处的残差，供监控收敛用 ——
        它不是 ``(U^{n+1} - U^n)/dt``，后者是四点加权平均。

    Raises:
        ValueError: ``dt`` 为负。
    """
    if not dt >= 0.0:
        raise ValueError(f"dt 不能为负，收到 {dt!r}")

    def residual(state: Conserved) -> Residual:
        """一个阶段的残差；粘性通量按**该阶段的状态**重算。"""
        return assemble(
            state,
            faces,
            gamma=gamma,
            face_states=face_states,
            viscous=None if viscous is None else viscous.fluxes(state),
        )

    half = 0.5 * dt
    k1 = residual(conserved)
    k2 = residual(_shifted(conserved, k1.dudt, half))
    k3 = residual(_shifted(conserved, k2.dudt, half))
    k4 = residual(_shifted(conserved, k3.dudt, dt))

    weighted = (k1.dudt + 2.0 * k2.dudt + 2.0 * k3.dudt + k4.dudt) * (dt / 6.0)
    updated = Conserved(q=conserved.q + weighted, volume=conserved.volume)
    return updated, k1
