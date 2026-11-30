"""HLLC 近似黎曼解（无量纲，一阶）。

按 Toro 的 HLLC 构造：把 Riemann 扇区拆成两支声波 + 中间的接触波，星区状态由
Rankine–Hugoniot 关系给出。相比 HLLE 只在两支波之间取平均，HLLC 恢复了对接触
间断的分辨能力 —— 这对 Sod 激波管的接触面位置至关重要。

**一阶**：左右状态直接取相邻单元的守恒量，不做重构。因此接口只看两个状态，
重构（MUSCL）将来加在调用方，本函数不变。

所有量为无量纲（[ADR 0003](../../../docs/adr/0003-nondimensional-formulation.md)）。
"""

from __future__ import annotations

import torch

from pycfd.solver.flux._core import (
    EPS,
    Side,
    hlle_flux,
    physical_flux,
    safe_denominator,
    side_state,
)
from pycfd.solver.state import N_VARS


def _star_state(
    side: Side, s_k: torch.Tensor, s_m: torch.Tensor, normal: torch.Tensor
) -> torch.Tensor:
    """HLLC 星区守恒量 ``U*_K``。

    法向速度取接触波速 ``S_M``，切向速度保持不变。
    """
    factor = side.rho * (s_k - side.un) / safe_denominator(s_k - s_m)
    tangential = side.vel - side.un.unsqueeze(-1) * normal
    vel_star = s_m.unsqueeze(-1) * normal + tangential
    specific_energy = side.q[:, 4] / side.rho + (s_m - side.un) * (
        s_m + side.p / safe_denominator(side.rho * (s_k - side.un))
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
    left = side_state(q_left, normal, gamma)
    right = side_state(q_right, normal, gamma)

    s_left = torch.minimum(left.un - left.a, right.un - right.a)
    s_right = torch.maximum(left.un + left.a, right.un + right.a)

    numerator = (
        right.p
        - left.p
        + left.rho * left.un * (s_left - left.un)
        - right.rho * right.un * (s_right - right.un)
    )
    denominator = left.rho * (s_left - left.un) - right.rho * (s_right - right.un)
    s_middle = numerator / safe_denominator(denominator)

    flux_left = physical_flux(left, normal)
    flux_right = physical_flux(right, normal)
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
    fallback = (star_pressure_left <= 0.0) | (star_pressure_right <= 0.0) | (gap <= EPS)

    # HLLE 兜底：公式与「系数别配错」的说明见 _core.hlle_flux —— HLLC 与 Roe
    # 用同一份实现，避免两份拷贝在系数上漂移。
    hlle = hlle_flux(q_left, q_right, flux_left, flux_right, s_left, s_right)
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
