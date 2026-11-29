"""HLLC 近似黎曼解（无量纲，一阶）。

按 Toro 的 HLLC 构造：把 Riemann 扇区拆成两支声波 + 中间的接触波，星区状态由
Rankine–Hugoniot 关系给出。相比 HLLE 只在两支波之间取平均，HLLC 恢复了对接触
间断的分辨能力 —— 这对 Sod 激波管的接触面位置至关重要。

**一阶**：左右状态直接取相邻单元的守恒量，不做重构。因此接口只看两个状态，
重构（MUSCL）将来加在调用方，本函数不变。

所有量为无量纲（[ADR 0003](../../../docs/adr/0003-nondimensional-formulation.md)）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.solver.state import N_VARS

#: 分母保护的下限。正常流场不会触发；只在两侧状态完全相同且速度恰好使某个
#: 特征速度重合时兜底，避免 0/0 产生 nan 污染整场。
_EPS = 1e-30


@dataclass(frozen=True, slots=True)
class _Side:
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


def _side(q: torch.Tensor, normal: torch.Tensor, gamma: float) -> _Side:
    """守恒量 → 该侧派生量（密度、速度、压力、法向速度、声速）。"""
    rho = q[:, 0]
    vel = q[:, 1:4] / rho.unsqueeze(-1)
    kinetic = 0.5 * rho * (vel * vel).sum(dim=-1)
    p = (gamma - 1.0) * (q[:, 4] - kinetic)
    un = (vel * normal).sum(dim=-1)
    a = torch.sqrt(gamma * p / rho)
    return _Side(q=q, rho=rho, vel=vel, p=p, un=un, a=a)


def _safe(values: torch.Tensor) -> torch.Tensor:
    """把接近 0 的分母换成一个同号小数，避免 inf/nan。"""
    sign = torch.where(values < 0.0, -torch.ones_like(values), torch.ones_like(values))
    return torch.where(values.abs() > _EPS, values, sign * _EPS)


def _physical_flux(side: _Side, normal: torch.Tensor) -> torch.Tensor:
    """物理通量 ``F·n = [rho un, rho un u + p n, (E+p) un]``（未乘面积）。"""
    mass = side.rho * side.un
    momentum = (
        side.rho.unsqueeze(-1) * side.un.unsqueeze(-1) * side.vel + side.p.unsqueeze(-1) * normal
    )
    energy = (side.q[:, 4] + side.p) * side.un
    return torch.cat([mass.unsqueeze(-1), momentum, energy.unsqueeze(-1)], dim=1)


def _star_state(
    side: _Side, s_k: torch.Tensor, s_m: torch.Tensor, normal: torch.Tensor
) -> torch.Tensor:
    """HLLC 星区守恒量 ``U*_K``。

    法向速度取接触波速 ``S_M``，切向速度保持不变。
    """
    factor = side.rho * (s_k - side.un) / _safe(s_k - s_m)
    tangential = side.vel - side.un.unsqueeze(-1) * normal
    vel_star = s_m.unsqueeze(-1) * normal + tangential
    specific_energy = side.q[:, 4] / side.rho + (s_m - side.un) * (
        s_m + side.p / _safe(side.rho * (s_k - side.un))
    )
    return torch.cat(
        [
            factor.unsqueeze(-1),
            factor.unsqueeze(-1) * vel_star,
            (factor * specific_energy).unsqueeze(-1),
        ],
        dim=1,
    )


def hllc_flux(
    q_left: torch.Tensor,
    q_right: torch.Tensor,
    normal: torch.Tensor,
    area: torch.Tensor,
    *,
    gamma: float,
) -> torch.Tensor:
    """HLLC 数值通量（已乘面积）。

    Args:
        q_left: ``(n_faces, 5)``，``owner`` 一侧的守恒量。
        q_right: ``(n_faces, 5)``，``neighbor`` 一侧的守恒量。
        normal: ``(n_faces, 3)``，单位法向，方向为 ``owner → neighbor``。
        area: ``(n_faces,)``，面面积。
        gamma: 比热比。

    Returns:
        ``(n_faces, 5)``，已乘面积的数值通量，分量顺序与 ``Conserved`` 一致。
        ``owner`` 得 ``+flux``、``neighbor`` 得 ``-flux``（DATA_MODEL §6）。

    Note:
        波速用 **Davis** 估计（``S_L = min(un_L - a_L, un_R - a_R)`` 等）：
        比 Roe 平均稳健，不需要额外算一次特征分解，代价是接触面略厚一点。
        一阶格式下这点差异远小于格式本身的耗散。
    """
    left = _side(q_left, normal, gamma)
    right = _side(q_right, normal, gamma)

    s_left = torch.minimum(left.un - left.a, right.un - right.a)
    s_right = torch.maximum(left.un + left.a, right.un + right.a)

    numerator = (
        right.p
        - left.p
        + left.rho * left.un * (s_left - left.un)
        - right.rho * right.un * (s_right - right.un)
    )
    denominator = left.rho * (s_left - left.un) - right.rho * (s_right - right.un)
    s_middle = numerator / _safe(denominator)

    flux_left = _physical_flux(left, normal)
    flux_right = _physical_flux(right, normal)
    star_left = _star_state(left, s_left, s_middle, normal)
    star_right = _star_state(right, s_right, s_middle, normal)

    # 分支顺序必须是 S_L → S_M → S_R（Toro 的四区划分）：
    #   S_L >= 0        → F_L
    #   0 > S_L, S_M>=0 → F*_L
    #   0 > S_M, S_R>=0 → F*_R
    #   S_R < 0         → F_R
    # 写成 S_L → S_R → S_M 会让「S_R >= 0 但 S_M < 0」的亚声速区被误判成纯右通量，
    # 实测后果是 Sod 间断的质量通量算成 0、且左右互换不对称。
    flux = torch.where(
        (s_left >= 0.0).unsqueeze(-1),
        flux_left,
        torch.where(
            (s_middle >= 0.0).unsqueeze(-1),
            flux_left + s_left.unsqueeze(-1) * (star_left - q_left),
            torch.where(
                (s_right >= 0.0).unsqueeze(-1),
                flux_right + s_right.unsqueeze(-1) * (star_right - q_right),
                flux_right,
            ),
        ),
    )
    # ---- 正性 fallback：HLLC → HLLE ----
    # HLLC 不保证「星区压力为正」。二阶重构把面状态推向强膨胀/近真空时，S_M 可能落到
    # 让 p* 变负的位置，通量随之失去正性 —— 这正是 `forestage` 上二阶 MUSCL 失稳的一个
    # 候选机制（docs/theory/unstructured_fvm.md §8）。这里逐面检查，只对出问题的面退回
    # HLLE：HLLE 对 Euler 严格保正（Einfeldt 类波速 + CFL 条件），代价是这些面的接触
    # 间断被抹厚。全局面改用 HLLE 会牺牲 Sod 这类算例的接触面分辨率，所以按面选择。
    star_pressure_left = left.p + left.rho * (s_left - left.un) * (s_middle - left.un)
    star_pressure_right = right.p + right.rho * (s_right - right.un) * (s_middle - right.un)
    gap = s_right - s_left
    fallback = (star_pressure_left <= 0.0) | (star_pressure_right <= 0.0) | (gap <= _EPS)

    # HLLE：F = (S_R·F_L - S_L·F_R + S_L·S_R·(U_R - U_L)) / (S_R - S_L)。
    # **系数别配错**：是 F_L 乘 S_R、F_R 乘 S_L。第一版写成 F_R·S_R - F_L·S_L，
    # 数值上仍「看起来像通量」，只有拿独立参照逐分量比对才会暴露 —— 见
    # tests/test_positivity.py 的 _hlle_reference。
    hlle = (
        flux_left * s_right.unsqueeze(-1)
        - flux_right * s_left.unsqueeze(-1)
        + (s_left * s_right).unsqueeze(-1) * (q_right - q_left)
    ) / _safe(gap).unsqueeze(-1)
    flux = torch.where(fallback.unsqueeze(-1), hlle, flux)

    result: torch.Tensor = flux * area.unsqueeze(-1)
    return result


def face_states(
    q: torch.Tensor, owner: torch.Tensor, neighbor: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 ``owner`` / ``neighbor`` 取出面两侧的状态（一阶，无重构）。

    Args:
        q: ``(n_cells, 5)`` 单元守恒量。
        owner: ``(n_faces,)`` 主单元编号。
        neighbor: ``(n_faces,)`` 邻单元编号（边界面须已排除 ``-1``）。

    Returns:
        ``(q_left, q_right)``，均为 ``(n_faces, 5)``。
    """
    if q.ndim != 2 or q.shape[1] != N_VARS:
        raise ValueError(f"q 必须是 (n_cells, {N_VARS})，收到 {tuple(q.shape)}")
    # 负索引会静默取到「最后一个单元」：边界面的 neighbor == -1 若漏了掩码，
    # 通量就把末单元的状态当成外部状态，不报错、不崩溃，只是结果悄悄错。
    # 这类错误在 Sod 上只表现为激波位置轻微偏移，极难回溯，所以在入口拦住。
    sentinel = int((neighbor < 0).sum().item())
    if sentinel:
        raise ValueError(
            f"neighbor 含 {sentinel} 个 -1（边界面哨兵）。负索引会静默取到最后一个单元，"
            "必须先用 faces.is_boundary 掩出内部面再调用。"
        )
    return q[owner], q[neighbor]
