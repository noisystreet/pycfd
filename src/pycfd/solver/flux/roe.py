"""Roe 近似黎曼解（无量纲，一阶 + Harten 熵修正）。

按 Roe（1981）的通量差分分裂：在面中心取 Roe 平均态，把左右状态之差投影到
特征向量上，按 ``|λ_k| α_k r_k`` 加权扣除。相比 HLLC（只有两支声波 + 接触波），
Roe 保留了完整的四族特征波，**对接触间断与剪切层的数值耗散更小** —— 这也是它在
边界层类算例上常被选用的原因。

.. math::

    F = \\tfrac12 (F_L + F_R) - \\tfrac12 \\sum_k |\\lambda_k| \\alpha_k r_k

## 为什么必须带熵修正

Roe 格式有两个结构性缺陷，**不是实现 bug**：

1. **膨胀激波（sonic point / rarefaction shock）**：当某族特征值跨过 0 时，
   ``|λ_k|`` 在 λ=0 处不可微，格式会收敛到一个违反熵条件的解 —— 表现为本该是
   光滑膨胀扇的地方出现一道激波。经典例子是 ``p_L/p_R = 10`` 的纯膨胀。
2. **不保正**：强膨胀/近真空下中间态可能给出负密度或负压力。

本实现对第 1 条用 **Harten 熵修正**：

.. math::

    |\\lambda| \\rightarrow
    \\begin{cases} |\\lambda|, & |\\lambda| \\ge \\delta \\\\
    \\dfrac{\\lambda^2 + \\delta^2}{2\\delta}, & |\\lambda| < \\delta \\end{cases}
    \\qquad \\delta = \\epsilon\\,(|\\tilde u_n| + \\tilde a)

**对所有特征值统一施加（含接触波 ``λ₂``）。** 理论上熵修正只针对声波（膨胀激波），
但 Roe 在 ``|λ₂| → 0`` 时接触面完全无耗散、会产生非物理振荡，工程实现对它一并给
``δ`` 作补偿。**这个选择不能随手改**：平板 M3 边界层实测，仅修正声波会让 `T_wall`
从 2.428 掉到 2.135（−12%）、`δ99` 从 3.74 降到 2.96 mm —— 壁温对剪切层数值耗散
极敏感。``tests/test_roe.py::test_entropy_fix_also_damps_contact_wave`` 钉住了现状。

第 2 条用 **HLLE 兜底**（与 HLLC 共用 :func:`pycfd.solver.flux._core.hlle_flux`），
逐面检查三条判据：Roe 平均态失效（``ã²`` 相对两侧声速平方过小）、结果非有限、
**耗散项远超物理通量量级**（近真空下 ``α ∝ 1/ã²`` 会膨胀到 1e20，只查 ``isfinite``
抓不住）。

## 参数与口径

所有量为无量纲（[ADR 0003](../../../docs/adr/0003-nondimensional-formulation.md)）：
``T* = γp*/ρ*``、``a* = √(γp*/ρ*)``、``H* = (E*+p*)/ρ*``。

Roe 平均（``√ρ`` 加权）：

.. math::

    \\tilde\\rho = \\sqrt{\\rho_L\\rho_R},\\quad
    \\tilde u = \\frac{\\sqrt{\\rho_L}u_L + \\sqrt{\\rho_R}u_R}{\\sqrt{\\rho_L}+\\sqrt{\\rho_R}},
    \\quad \\tilde H \\text{ 同式},\\quad
    \\tilde a^2 = (\\gamma-1)\\bigl(\\tilde H - \\tfrac12|\\tilde u|^2\\bigr)

**注意 ``ρ̃`` 用几何平均 ``√(ρ_Lρ_R)``**，而速度/焓的权重用 ``√ρ_L+√ρ_R`` ——
两者不是同一个平均，混用会让 ``α₁`` 的量纲悄悄错掉（通量表面正常、只在接触面
附近偏几个百分点）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.solver.flux._core import (
    EPS,
    Side,
    hlle_flux,
    physical_flux,
    safe_denominator,
    side_state,
)

#: Harten 熵修正系数 ``ε``。``0`` 表示**关闭**修正（只用于测试对照）。
#:
#: 取 ``0.1`` 是常见值：太小压不住膨胀激波，太大则把接触面抹厚、白丢 Roe 的优势。
ROE_ENTROPY_EPS = 0.1


@dataclass(frozen=True, slots=True)
class _RoeAverage:
    """Roe 平均态：密度、速度、总焓、声速、法向速度。"""

    rho: torch.Tensor
    vel: torch.Tensor
    enthalpy: torch.Tensor
    a: torch.Tensor
    a2: torch.Tensor
    un: torch.Tensor


def _roe_average(left: Side, right: Side, normal: torch.Tensor, gamma: float) -> _RoeAverage:
    """两侧状态 → Roe 平均态。

    ``ρ̃ = √(ρ_Lρ_R)``（几何平均）与速度/焓的 ``√ρ`` 权重是两件事，见模块文档。
    """
    sqrt_left = torch.sqrt(left.rho)
    sqrt_right = torch.sqrt(right.rho)
    weight = safe_denominator(sqrt_left + sqrt_right)

    velocity = (sqrt_left.unsqueeze(-1) * left.vel + sqrt_right.unsqueeze(-1) * right.vel) / (
        weight.unsqueeze(-1)
    )
    h_left = (left.q[:, 4] + left.p) / left.rho
    h_right = (right.q[:, 4] + right.p) / right.rho
    enthalpy = (sqrt_left * h_left + sqrt_right * h_right) / weight

    a2 = (gamma - 1.0) * (enthalpy - 0.5 * (velocity * velocity).sum(dim=-1))
    # 近真空时 a2 <= 0：这里不 clamp 成「假声速」，而是让调用方退回 HLLE。
    a = torch.sqrt(torch.clamp(a2, min=EPS))
    un = (velocity * normal).sum(dim=-1)
    return _RoeAverage(
        rho=sqrt_left * sqrt_right, vel=velocity, enthalpy=enthalpy, a=a, a2=a2, un=un
    )


def _harten(lam: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """Harten 熵修正后的 ``|λ|``。

    远离声速点（``|λ| >= δ``）时**逐位退化为** ``|λ|`` —— 这一点有测试钉住：
    否则修正会无谓地增加全场耗散，把 Roe 的优势抹掉。
    """
    magnitude = lam.abs()
    quadratic = 0.5 * (lam * lam + delta * delta) / safe_denominator(delta)
    return torch.where(magnitude >= delta, magnitude, quadratic)


def _needs_fallback(
    usable: torch.Tensor,
    flux: torch.Tensor,
    dissipation: torch.Tensor,
    flux_left: torch.Tensor,
    flux_right: torch.Tensor,
) -> torch.Tensor:
    """逐面判断是否需要退回 HLLE。

    三条判据：Roe 平均态失效、结果非有限、**耗散项远超物理通量量级**。
    第三条专治近真空：``α ∝ 1/ã²`` 会把耗散放大到 `1e20`，通量仍"有限"，
    只查 ``isfinite`` 抓不住。
    """
    reference = flux_left.abs().max(dim=-1).values + flux_right.abs().max(dim=-1).values
    runaway = dissipation.abs().max(dim=-1).values > 10.0 * torch.clamp(reference, min=EPS)
    return (~usable) | ~torch.isfinite(flux).all(dim=-1) | runaway


def roe_flux(
    q_left: torch.Tensor,
    q_right: torch.Tensor,
    normal: torch.Tensor,
    area: torch.Tensor,
    *,
    gamma: float,
    entropy_fix: float = ROE_ENTROPY_EPS,
) -> torch.Tensor:
    """Roe 数值通量（已乘面积，含 Harten 熵修正与 HLLE 正性兜底）。

    Args:
        q_left: ``(n_faces, 5)``，``owner`` 一侧的守恒量。
        q_right: ``(n_faces, 5)``，``neighbor`` 一侧的守恒量。
        normal: ``(n_faces, 3)``，单位法向，方向为 ``owner → neighbor``。
        area: ``(n_faces,)``，面面积。
        gamma: 比热比。
        entropy_fix: Harten 修正系数 ``ε``；``0`` 表示关闭（仅供测试对照）。

    Returns:
        ``(n_faces, 5)``，已乘面积的数值通量；``owner`` 得 ``+flux``、``neighbor``
        得 ``-flux``（DATA_MODEL §6）。

    Note:
        ``entropy_fix = 0`` 时本函数就是**经典 Roe**，在跨声速膨胀上会给违反熵条件的
        解 —— 保留这个开关是为了让 ``tests/test_roe.py`` 能证明「修正确实在起作用」，
        而不是靠注释声称。
    """
    if entropy_fix < 0.0:
        raise ValueError(f"entropy_fix 必须 >= 0，收到 {entropy_fix!r}")

    left = side_state(q_left, normal, gamma)
    right = side_state(q_right, normal, gamma)
    flux_left = physical_flux(left, normal)
    flux_right = physical_flux(right, normal)

    roe = _roe_average(left, right, normal, gamma)
    # 相对判据而不是 ``a2 > 1e-30`` 这种绝对阈值：近真空（ρ ~ 1e-6、a2 ~ 1e-20）时
    # 绝对阈值仍判「可用」，而 α ∝ 1/ã² 会把通量放大到 1e20 量级。
    a2_scale = torch.maximum(left.a * left.a, right.a * right.a)
    usable = roe.a2 > 1e-12 * torch.clamp(a2_scale, min=EPS)

    lam_slow = roe.un - roe.a
    lam_mid = roe.un
    lam_fast = roe.un + roe.a
    delta = entropy_fix * (roe.un.abs() + roe.a)
    # **对所有特征值统一施加**（含接触波 λ₂）。理论上熵修正只针对声波（膨胀激波），
    # 但 Roe 在 |λ₂|→0 时接触面**完全无耗散**，会产生非物理振荡；工程实现普遍对它
    # 也给 δ 作为补偿。这个选择**不是无关细节**：平板 M3 边界层实测，仅修正声波会让
    # T_wall 从 2.428 掉到 2.135（−12%）、δ99 从 3.74 降到 2.96 mm —— 壁温对剪切层
    # 耗散极敏感。见 docs/theory/unstructured_fvm.md §10.2。
    abs_slow = _harten(lam_slow, delta)
    abs_mid = _harten(lam_mid, delta)
    abs_fast = _harten(lam_fast, delta)

    drho = right.rho - left.rho
    dp = right.p - left.p
    dun = right.un - left.un
    dvel = right.vel - left.vel
    # 切向速度跳变：法向分量扣掉，剩下的就是两族切向波携带的部分。
    dvel_tangential = dvel - dun.unsqueeze(-1) * normal

    two_a2 = 2.0 * safe_denominator(roe.a2)
    alpha_slow = (dp - roe.rho * roe.a * dun) / two_a2
    alpha_fast = (dp + roe.rho * roe.a * dun) / two_a2
    alpha_mid = drho - dp / safe_denominator(roe.a2)

    mass = abs_slow * alpha_slow + abs_mid * alpha_mid + abs_fast * alpha_fast
    momentum = (
        abs_slow.unsqueeze(-1) * alpha_slow.unsqueeze(-1) * (roe.vel - roe.a.unsqueeze(-1) * normal)
        + abs_mid.unsqueeze(-1)
        * (alpha_mid.unsqueeze(-1) * roe.vel + roe.rho.unsqueeze(-1) * dvel_tangential)
        + abs_fast.unsqueeze(-1)
        * alpha_fast.unsqueeze(-1)
        * (roe.vel + roe.a.unsqueeze(-1) * normal)
    )
    energy = (
        abs_slow * alpha_slow * (roe.enthalpy - roe.a * roe.un)
        + abs_mid
        * (
            alpha_mid * 0.5 * (roe.vel * roe.vel).sum(dim=-1)
            + roe.rho * (roe.vel * dvel_tangential).sum(dim=-1)
        )
        + abs_fast * alpha_fast * (roe.enthalpy + roe.a * roe.un)
    )
    dissipation = torch.cat([mass.unsqueeze(-1), momentum, energy.unsqueeze(-1)], dim=1)
    flux = 0.5 * (flux_left + flux_right) - 0.5 * dissipation

    # ---- 正性兜底：Roe → HLLE ----
    # Einfeldt 波速（把 Roe 平均声速并进 Davis 估计）：比纯 Davis 更紧，且保正。
    s_left = torch.minimum(left.un - left.a, roe.un - roe.a)
    s_right = torch.maximum(right.un + right.a, roe.un + roe.a)
    hlle = hlle_flux(q_left, q_right, flux_left, flux_right, s_left, s_right)
    fallback = _needs_fallback(usable, flux, dissipation, flux_left, flux_right)
    flux = torch.where(fallback.unsqueeze(-1), hlle, flux)

    result: torch.Tensor = flux * area.unsqueeze(-1)
    return result
