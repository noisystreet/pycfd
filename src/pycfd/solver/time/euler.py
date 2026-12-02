"""后向 Euler 伪时间推进（M3；ADR 0005）。

稳态求解的经典隐式写法：每个伪时间步解一次

.. math::

    \\Big(\\frac{I}{\\Delta\\tau} + \\frac{\\partial R}{\\partial U}\\Big)\\Delta U = -R

然后 ``U ← U + ΔU``。``Δτ`` 由 CFL 与谱半径给出（逐单元），所以密单元走得少、远场大
单元走得多 —— 这与显式的局部时间步长同源，因此**同样只适用于稳态问题**。

一次双扫就是一步的量：文献里「4–6 次扫」说的是把 LU-SGS 当**多重网格平滑器**时每个
粗网格层扫几次；伪时间推进里每个伪时间步只做一次前扫 + 一次后扫。

.. warning::
   **不保证正性**。``ΔU`` 可能让某些单元出现负密度/负压 —— 与显式路径一致，由下一步
   :func:`pycfd.solver.time.cfl.cfl_dt_per_cell` 的非正压检查中止。若在强梯度算例上
   撞到这个，减小 ``cfl`` 或提高 ``omega``（增加隐式耗散），而不是关掉检查。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.solver.bc import GhostJacobianFn, GhostStatesFn
from pycfd.solver.flux import FluxFn, hllc_flux
from pycfd.solver.jacobian import BlockJacobian, BoundaryGhost, Damping
from pycfd.solver.jacobian import build as build_jacobian
from pycfd.solver.linalg.lusgs import BlockLusgs
from pycfd.solver.state import Conserved, Residual
from pycfd.solver.viscous import ViscousOperator


@dataclass(frozen=True, slots=True)
class ImplicitOptions:
    """隐式步进器的算子旋钮。

    打包成对象而不是平铺参数，是为了守住 lizard 的参数个数上限（6）；这些旋钮也**必须
    一起看** —— 少给 ``viscous`` 会让粘性算例回到「大 CFL 必炸」，少给 ``omega`` 会让
    强梯度算例回到「CFL 卡在个位数」。

    Attributes:
        gamma: 比热比。
        flux: 无粘通量。**必须与残差装配用的一致** —— 不一致不会报错，只会让收敛变慢
            （Jacobian 与残差不匹配）。
        jacobian_every: 每多少个伪时间步重建一次 Jacobian（modified Newton）。
        viscous: 粘性算子；给出时把粘性刚度以谱半径形式加进块对角。
        omega: 过松弛参数（Blazek 6.52/6.58 的 ``ω``，经典 ``1 < ω < 2``）。给出时把
            对流谱半径 ``½ω·σ`` 也加进块对角，提供隐式耗散。``None`` = 不开。
    """

    gamma: float
    flux: FluxFn = hllc_flux
    jacobian_every: int = 1
    viscous: ViscousOperator | None = None
    omega: float | None = None
    #: 边界面 ghost 状态与逐面 ``∂q_ghost/∂q_owner``（由 ``integrate`` 从
    #: ``boundary_regions`` 装配后传进来）。给出时边界面块按**真 ghost** 线性化。
    ghost_states_fn: GhostStatesFn | None = None
    ghost_jacobian_fn: GhostJacobianFn | None = None

    def __post_init__(self) -> None:
        if self.jacobian_every < 1:
            raise ValueError(f"jacobian_every 必须 >= 1，收到 {self.jacobian_every}")
        if self.omega is not None and not self.omega > 0.0:
            raise ValueError(f"omega 必须 > 0（经典范围 1 < ω < 2），收到 {self.omega!r}")


class ImplicitEuler:
    """后向 Euler 伪时间步进器。

    与显式 stepper 的签名一致（``(state, operator, *, dt) -> (state, residual)``），
    因此 :func:`pycfd.solver.time.integrate.integrate` 的主循环、收敛判据、``on_step``
    回调与报告组装都**只有一份**（ADR 0004 §4 的初衷）。

    Attributes:
        lusgs: 块 LU-SGS 求解器（持有扫描计划）。
        options: 算子旋钮。

    Note:
        **Jacobian 缓存**：``options.jacobian_every > 1`` 时沿用上一次的 ``∂R/∂U``
        （modified Newton）。平板细网格实测重建一次 255 ms（f32）而一步 LU-SGS 只要
        82 ms，每步都重建会让隐式毫无收益（ADR 0005 §8.4）。
    """

    __slots__ = ("_age", "_jacobian", "lusgs", "options")

    lusgs: BlockLusgs
    options: ImplicitOptions
    _jacobian: BlockJacobian | None
    _age: int

    def __init__(self, *, lusgs: BlockLusgs, options: ImplicitOptions) -> None:
        self.lusgs = lusgs
        self.options = options
        self._jacobian = None
        self._age = 0

    def step(
        self, state: Conserved, operator: object, *, dt: torch.Tensor | float
    ) -> tuple[Conserved, Residual]:
        """推进一步，返回 ``(新状态, 本步起始残差)``。

        Args:
            state: 当前守恒量。
            operator: 空间算子，只需有 :meth:`residual`（
                :class:`pycfd.solver.operator.ExplicitOperator`）。
            dt: ``(n_cells,)`` 伪时间步长（标量会被展成同值张量）。

        Returns:
            ``(U + ΔU, R(U))``。返回的残差是**本步起始**的，与显式 stepper 的口径一致
            （``integrate`` 用它做收敛判据与历史记录）。
        """
        residual_fn = getattr(operator, "residual")  # noqa: B009 — 结构化协议，避免循环导入
        residual: Residual = residual_fn(state)
        tau = self._as_tensor(dt)
        opts = self.options
        self._age += 1
        if self._jacobian is None or self._age % opts.jacobian_every == 0:
            # 边界面按**真 ghost** 线性化：ghost 值与它对自己 owner 的逐面偏导都依赖
            # 当前状态，所以在这里现算，而不是建 options 时算一次。
            ghost = None
            if opts.ghost_states_fn is not None and opts.ghost_jacobian_fn is not None:
                ghost = BoundaryGhost(
                    states=opts.ghost_states_fn(state),
                    gradient=opts.ghost_jacobian_fn(state),
                )
            self._jacobian = build_jacobian(
                state,
                self.lusgs.faces,
                gamma=opts.gamma,
                flux=opts.flux,
                damping=Damping(viscous=opts.viscous, omega=opts.omega),
                ghost=ghost,
            )
        delta = self.lusgs.solve(self._jacobian, residual, tau, jacobian_sign=-1.0)
        return Conserved(q=state.q + delta, volume=state.volume), residual

    def _as_tensor(self, dt: torch.Tensor | float) -> torch.Tensor:
        """把伪时间步长统一成 ``(n_cells,)`` 张量。

        ``integrate`` 的标量分支会给 ``float``，而 LU-SGS 的块对角需要逐单元 ``Δτ``
        ——这里展开成同值张量，语义等同（全场同一步长）。
        """
        if isinstance(dt, torch.Tensor):
            return dt
        volume = self.lusgs.volume
        return torch.full(
            (self.lusgs.n_cells,), float(dt), dtype=volume.dtype, device=volume.device
        )

    def __call__(
        self, state: Conserved, operator: object, *, dt: torch.Tensor | float
    ) -> tuple[Conserved, Residual]:
        """让实例本身满足 ``_Stepper`` 的调用约定（``integrate`` 直接调它）。"""
        return self.step(state, operator, dt=dt)
