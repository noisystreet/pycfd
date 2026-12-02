"""理想气体状态方程（无量纲，[ADR 0003](../../docs/adr/0003-nondimensional-formulation.md)）。

无量纲化后取 ``R* = 1/gamma``（ADR §2.2），于是状态方程与声速的形式与有量纲时**逐字相同**：

.. math::

    p^* = (\\gamma-1)\\left(E^* - \\tfrac{1}{2}\\rho^*|\\mathbf u^*|^2\\right),\\qquad
    a^* = \\sqrt{\\frac{\\gamma p^*}{\\rho^*}},\\qquad
    T^* = \\frac{p^*}{\\rho^* R^*} = \\frac{\\gamma p^*}{\\rho^*}

``R* = 1/gamma`` 与「来流 ``rho* = T* = 1``、``p* = 1/gamma``」自洽：
把来流值代入 ``T*`` 得 ``gamma * (1/gamma) / 1 = 1``。若取成 ``gamma*R``（``asimu``
源码里的写法，与 ``1/gamma`` 互为倒数），来流温度会算出 ``gamma^2 R`` 而不是 1。

**全部函数都是纯函数、无状态**，可脱离完整求解流程单点验证。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.solver.state import Conserved, Primitive

#: 热路径正性校验开关。**默认开启，行为与引入该开关之前完全一致。**
#:
#: 关掉它的唯一理由是性能：``rho()`` / ``primitive()`` 每一步会被调用 ~38 次
#: （3 个 RK 级 × 各级内的 EOS 调用），而每次 ``(values > 0).all()`` 都是一趟
#: D2H 读回 + 隐式同步。平板细网格算例实测每步 107 次读回中有 38 次来自这里
#: （见 ``agent_space/plate/find_host_readbacks.py``）。
#:
#: **关掉后没有替代网**：非正密度会让 ``T = γp/ρ`` 变成 inf/nan，最终在
#: ``cfl.cfl_dt_per_cell`` 的非正压力检查处才暴露（那条检查每步都跑，不受本开关
#: 影响）。所以只在「输入已确认可信、并且愿意用性能换校验」的批量算例里关。
#:
#: 改它应该显式、可见：``pycfd.solver.eos.POSITIVITY_CHECKS = False``，
#: 不要藏在模块导入副作用里。
POSITIVITY_CHECKS: bool = True


@dataclass(frozen=True, slots=True)
class IdealGas:
    """无量纲理想气体。

    Attributes:
        gamma: 比热比，须 ``> 1``。

    Note:
        无量纲下 ``R*`` 不是独立参数 —— 它由 ``R* = 1/gamma`` 唯一确定，
        所以这里只有 ``gamma`` 一个字段。有量纲的气体常数由
        :class:`pycfd.core.ReferenceScales` 在还原时负责。

    Raises:
        ValueError: ``gamma <= 1`` 或非有限。
    """

    gamma: float

    def __post_init__(self) -> None:
        if not self.gamma > 1.0:
            raise ValueError(f"gamma 必须 > 1，收到 {self.gamma!r}")

    @property
    def gas_constant(self) -> float:
        """无量纲气体常数 ``R* = 1/gamma``。"""
        return 1.0 / self.gamma

    def pressure(self, q: torch.Tensor) -> torch.Tensor:
        """由守恒量算静压 ``p* = (gamma-1)(E* - 0.5 rho* |u*|^2)``。

        Args:
            q: ``(n_cells, 5)``，分量顺序 ``[rho, rho*u, rho*v, rho*w, E]``。

        Returns:
            ``(n_cells,)`` 静压。

        Raises:
            ValueError: 存在非正密度 —— 那会让速度算出无穷，属于调用方应先做的
                正性修正（DATA_MODEL §6 的正性约束），不在这里静默 clamp。
        """
        rho = q[:, 0]
        _require_positive(rho, "rho")
        vel = q[:, 1:4] / rho.unsqueeze(-1)
        kinetic = 0.5 * rho * (vel * vel).sum(dim=-1)
        return (self.gamma - 1.0) * (q[:, 4] - kinetic)

    def sound_speed(self, rho: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """声速 ``a* = sqrt(gamma p* / rho*)``。

        来流处应恰好为 1（因为 ``U_ref = a_inf``）—— 这是无量纲化是否生效的
        一个直接判据。
        """
        _require_positive(rho, "rho")
        return torch.sqrt(self.gamma * p / rho)

    def primitive(self, conserved: Conserved) -> Primitive:
        """守恒量 → 原始量。

        Args:
            conserved: 无量纲守恒量容器。

        Returns:
            与输入同 device/dtype 的原始量。
        """
        q = conserved.q
        rho = q[:, 0]
        _require_positive(rho, "rho")
        vel = q[:, 1:4] / rho.unsqueeze(-1)
        p = self.pressure(q)
        # T* = p* / (rho* R*) ，而 R* = 1/gamma
        temperature = self.gamma * p / rho
        return Primitive(rho=rho, vel=vel, p=p, T=temperature)

    def conserved_from_primitive(self, prim: Primitive, volume: torch.Tensor) -> Conserved:
        """原始量 → 守恒量（初始化用）。

        Args:
            prim: 原始量容器，须为无量纲口径。
            volume: ``(n_cells,)``，与 ``prim`` 同 device/dtype。

        Returns:
            :class:`Conserved`，分量顺序 ``[rho, rho*u, rho*v, rho*w, E]``。
        """
        rho = prim.rho
        momentum = rho.unsqueeze(-1) * prim.vel
        kinetic = 0.5 * rho * (prim.vel * prim.vel).sum(dim=-1)
        energy = prim.p / (self.gamma - 1.0) + kinetic
        q = torch.cat([rho.unsqueeze(-1), momentum, energy.unsqueeze(-1)], dim=1)
        return Conserved(q=q, volume=volume)


class PositivityChecksDisabled:
    """``with`` 块内临时关掉正性检查。

    用于 ``vmap`` / ``jacrev`` 内部：那里的 ``bool((values > 0.0).all())`` 会被
    functorch 抓成「data-dependent control flow」而直接报错。正性在残差路径上已经
    查过一遍，线性化再查一次没有意义 —— 它只影响报错时机，不影响数值。
    """

    _previous: bool = True

    def __enter__(self) -> None:
        global POSITIVITY_CHECKS
        self._previous = POSITIVITY_CHECKS
        POSITIVITY_CHECKS = False  # pyright: ignore[reportConstantRedefinition]

    def __exit__(self, *_exc: object) -> None:
        global POSITIVITY_CHECKS
        POSITIVITY_CHECKS = self._previous  # pyright: ignore[reportConstantRedefinition]


def _require_positive(values: torch.Tensor, name: str) -> None:
    """密度必须为正；否则速度/温度会算出 inf 或 nan 并污染整场。

    受模块级 :data:`POSITIVITY_CHECKS` 控制（默认开启）。关掉它只是省掉一次
    D2H 读回，**不会**把非正密度变合法。
    """
    if not POSITIVITY_CHECKS:
        return
    if not bool((values > 0.0).all()):
        worst = int(values.argmin().item())
        raise ValueError(
            f"{name} 存在非正值：最差下标 {worst} 的值为 {float(values[worst].item()):.6e}。"
            "求解器应在推进后做正性修正，而不是让这里静默 clamp。"
        )
