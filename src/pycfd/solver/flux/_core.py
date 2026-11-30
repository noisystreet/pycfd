"""通量实现共用的派生量与 HLLE 兜底（无量纲）。

HLLC 与 Roe 都需要三件同样的东西：

1. 「守恒量 → 密度 / 速度 / 压力 / 法向速度 / 声速」（:class:`Side`）；
2. 分母保护；
3. **正性兜底**：两者都不保证星区压力为正，出问题的面退回 HLLE。

抽到这里的理由是第 3 条：两份 HLLE 拷贝迟早在系数上漂移（``F_L·S_R - F_R·S_L``
这个顺序错过一次就够查一下午），而兜底逻辑又恰恰是「平时不跑、出问题才跑」的代码，
最不容易被测试覆盖到。

本模块只做张量运算，不含任何 Python 逐单元循环（AGENTS §2.3）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

#: 分母保护的下限。正常流场不会触发；只在两侧状态完全相同且速度恰好使某个
#: 特征速度重合时兜底，避免 0/0 产生 nan 污染整场。
EPS = 1e-30


@dataclass(frozen=True, slots=True)
class Side:
    """一侧状态的派生量。

    打包成容器是为了避免通量函数参数过多（lizard 上限 6），同时让「这一侧」的
    概念在代码里显式可见。
    """

    q: torch.Tensor
    rho: torch.Tensor
    vel: torch.Tensor
    p: torch.Tensor
    un: torch.Tensor
    a: torch.Tensor


def side_state(q: torch.Tensor, normal: torch.Tensor, gamma: float) -> Side:
    """守恒量 → 该侧派生量（密度、速度、压力、法向速度、声速）。"""
    rho = q[:, 0]
    vel = q[:, 1:4] / rho.unsqueeze(-1)
    kinetic = 0.5 * rho * (vel * vel).sum(dim=-1)
    p = (gamma - 1.0) * (q[:, 4] - kinetic)
    un = (vel * normal).sum(dim=-1)
    a = torch.sqrt(gamma * p / rho)
    return Side(q=q, rho=rho, vel=vel, p=p, un=un, a=a)


def safe_denominator(values: torch.Tensor) -> torch.Tensor:
    """把接近 0 的分母换成一个同号小数，避免 inf/nan。"""
    sign = torch.where(values < 0.0, -torch.ones_like(values), torch.ones_like(values))
    return torch.where(values.abs() > EPS, values, sign * EPS)


def physical_flux(side: Side, normal: torch.Tensor) -> torch.Tensor:
    """物理通量 ``F·n = [rho un, rho un u + p n, (E+p) un]``（未乘面积）。"""
    mass = side.rho * side.un
    momentum = (
        side.rho.unsqueeze(-1) * side.un.unsqueeze(-1) * side.vel + side.p.unsqueeze(-1) * normal
    )
    energy = (side.q[:, 4] + side.p) * side.un
    return torch.cat([mass.unsqueeze(-1), momentum, energy.unsqueeze(-1)], dim=1)


def hlle_flux(
    q_left: torch.Tensor,
    q_right: torch.Tensor,
    flux_left: torch.Tensor,
    flux_right: torch.Tensor,
    s_left: torch.Tensor,
    s_right: torch.Tensor,
) -> torch.Tensor:
    """HLLE 通量（未乘面积），用作正性兜底。

    ``F = (S_R·F_L - S_L·F_R + S_L·S_R·(U_R - U_L)) / (S_R - S_L)``

    **系数别配错**：是 ``F_L`` 乘 ``S_R``、``F_R`` 乘 ``S_L``。第一版写成
    ``F_R·S_R - F_L·S_L``，数值上仍「看起来像通量」，只有拿独立参照逐分量比对
    才会暴露 —— 见 ``tests/test_positivity.py`` 的 ``_hlle_reference``。
    """
    gap = s_right - s_left
    return (
        flux_left * s_right.unsqueeze(-1)
        - flux_right * s_left.unsqueeze(-1)
        + (s_left * s_right).unsqueeze(-1) * (q_right - q_left)
    ) / safe_denominator(gap).unsqueeze(-1)
