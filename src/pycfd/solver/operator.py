"""空间算子的协议与显式实现（ADR 0004 §5）。

**为什么要有这一层**：显式与隐式都需要「给定状态，算出 ``dU/dt``」这个操作 ——
显式每步算 4 次（RK4）/ 3 次（SSP-RK3），隐式的牛顿迭代每个迭代步也要算一次。
在 ADR 0004 之前，这个操作被内嵌在 ``rk4_step`` / ``ssp_rk3_step`` 内部，没有可复用的
名字，于是 M3 若直接另写一个 ``integrate_implicit``，主循环（残差判据、``on_step``、
``remaining`` 收尾、报告组装）会被复制一份，之后任何修正都要改两遍。

本模块只做一件事：把那次 ``assemble`` 调用及其依赖（面拓扑、比热比、面状态、粘性
算子）打包成一个**幂等**的 ``residual``。时间推进原语改为消费它。

.. note::
   ``apply_jacobian`` **刻意不在此定义**。ADR 0004 §5 的草图画了它，但**显式实现只能
   ``raise NotImplementedError``** —— 加一个永远不可用的方法，换来的是 lint 与覆盖率
   噪音。``Protocol`` 是结构性的，M3 需要时补一个方法不会破坏已有实现。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pycfd.mesh.topology import Faces
from pycfd.solver.assemble import FaceStates, assemble
from pycfd.solver.flux import FluxFn, hllc_flux
from pycfd.solver.state import Conserved, Residual
from pycfd.solver.viscous import ViscousOperator


class SpatialOperator(Protocol):
    """「状态 → 残差」算子。

    实现必须是**幂等**的：隐式的牛顿迭代会对不同状态反复调用，任何跨调用的内部缓存
    都会让「同一个状态给出不同残差」，那是最难查的一类错误。
    """

    def residual(self, state: Conserved) -> Residual:
        """组装一次 ``dU/dt``。"""
        ...


@dataclass(frozen=True, slots=True)
class ExplicitOperator:
    """显式路径的空间算子：把 ``assemble`` 与它的全部依赖打包。

    Attributes:
        faces: 面拓扑，须满足「内部面在前」。
        gamma: 比热比。
        face_states: 面状态来源；``None`` 走一阶 / 零梯度。
        viscous: 粘性算子；``None`` 表示纯 Euler。
        flux: 无粘数值通量实现。默认 :func:`hllc_flux`；换成 :func:`roe_flux`
            由 ``IntegrateOptions.flux`` 决定（见 docs/theory/unstructured_fvm.md §10）。
    Note:
        **粘性通量按传入的状态重算**（``viscous.fluxes(state)``），不在构造时缓存。
        梯度随状态变，跨阶段复用会静默引入时间误差 —— 这一点从前写在 ``rk4_step``
        的注释里，移到此处后语义不变。
    """

    faces: Faces
    gamma: float
    face_states: FaceStates | None = None
    viscous: ViscousOperator | None = None
    flux: FluxFn = hllc_flux

    def residual(self, state: Conserved) -> Residual:
        """组装一次 ``dU/dt``。

        调用 ``assemble`` 的参数与 ADR 0004 重构前的内联闭包**逐位等价** —— 那是这次
        重构的唯一验收标准（见 ADR §6 步骤 2）。
        """
        return assemble(
            state,
            self.faces,
            gamma=self.gamma,
            face_states=self.face_states,
            viscous=None if self.viscous is None else self.viscous.fluxes(state),
            flux=self.flux,
        )
