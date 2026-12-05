"""Van Leer (1982) 通量向量分裂（Flux Vector Splitting）。

**与路线图里的「Hanel–Van Leer」是什么关系**：文献把这一族统称 *Van Leer/Hanel scheme*
（AUSMV 家族的前身，见 Mississippi State 的 AUSM 综述 §6.5）。本模块实现的是其中
**Van Leer (1982) 的标准分裂**：质量/动量/能量三分量都有闭式，且满足

    f⁺(U) + f⁻(U) = F(U)          （一致性）

这条性质正是它的可验证点 —— ``tests/test_flux_van_leer.py`` 用随机状态逐面钉住它，
不靠注释声称。Hänel 对能量项/质量项的进一步改进（Imperial 那篇论文的式 4.11）没有
取到原文，所以**没有**在这里实现；要严格 Hanel 变体需要原始文献，别照名字猜。

**为什么值得加这一档**：FVS 的耗散比 Roe 大得多（Roe 在接触面上无耗散），而
``dual_ellipsoid`` 那个算例反复崩在"激波旁扁单元 + 残差方向错"上 —— 更强的耗散是
唯一的"不动隐式算子"的判别实验。代价也明确：Van Leer (1982) 在边界层里误差偏大
（N91-21073 的原话是 "it causes undesirably high errors in boundary layers"），
所以它适合当"能不能跑通"的探针，不适合当最终格式。

符号约定与其它通量一致：``normal`` 由 owner 指向 neighbor，返回**已乘面积**的
``(n_faces, 5)``；``owner`` 得 ``+flux``、``neighbor`` 得 ``-flux``（DATA_MODEL §6）。
"""

from __future__ import annotations

import torch

from pycfd.solver.flux._core import Side, physical_flux, side_state

#: 超声速判据：(s·M) ≥ 1 时该侧贡献整个物理通量。与 ``|M| < 1`` 严格互斥，
#: M = ±1 落在超声速一侧 —— Van Leer 分裂在声速点连续，两种取法给出同一个值。
_SONIC = 1.0


def _split_mach(mach: torch.Tensor, sign: float) -> torch.Tensor:
    """分裂马赫数 ``M⁺`` / ``M⁻``（Blazek 3rd ed. 式 4.63 / 4.64）。

    ``sign = +1`` 得 ``M⁺``：``|M| < 1`` 取 ``¼(M+1)²``；``M ≥ 1`` 取 ``M``；否则 0。
    ``sign = -1`` 得 ``M⁻``：``|M| < 1`` 取 ``-¼(M−1)²``；``M ≤ −1`` 取 ``M``；否则 0。

    这两个量有两处用途，**不要混用**：

    1. ``Mn = M_L⁺ + M_R⁻``（式 4.62）是**面**对流马赫数，决定整条通量走超声速分支
       还是亚声速分支；
    2. 亚声速分支里 ``f±_mass`` 用的是**各侧**的 ``M``（式 4.67）。

    早期实现只在第 2 处用了 ``M``，第 1 处却拿各侧的 ``M`` 判超声速 —— 结果是
    ``M_L ≥ 1`` 而 ``M_R < 1``（激波处最典型）时，``f⁻(U_R)`` 仍走亚声速分支、不为零，
    于是**混进了下风贡献**，迎风性被破坏。教科书用的是 ``Mn``。
    """
    subsonic = sign * 0.25 * (mach + sign) ** 2
    if sign > 0:
        return torch.where(
            mach >= _SONIC,
            mach,
            torch.where(mach.abs() < 1.0, subsonic, torch.zeros_like(mach)),
        )
    return torch.where(
        mach <= -_SONIC,
        mach,
        torch.where(mach.abs() < 1.0, subsonic, torch.zeros_like(mach)),
    )


def _subsonic_split(side: Side, normal: torch.Tensor, gamma: float, sign: float) -> torch.Tensor:
    """亚声速分裂通量 ``f±``（式 4.66 / 4.67，未乘面积）。

    调用方负责保证**该侧** ``|M| < 1`` —— 由 :func:`_split_flux` 逐侧分段后保证。
    **不能**用 ``|Mn| < 1`` 代替：``Mn = M_L⁺ + M_R⁻`` 小于 1 时单侧仍可能 ``|M| ≥ 1``
    （``M_L = 0.9``、``M_R = 1.5`` ⇒ ``Mn = 0.9025``），此时按 (4.64) 该侧 ``M⁻ ≡ 0``，
    套闭式会给出 ``−¼ρc(M−1)² ≠ 0`` 的下风贡献。
    """
    mach = side.un / side.a
    speed_squared = (side.vel * side.vel).sum(dim=-1)
    tangential_squared = speed_squared - side.un * side.un

    # f±_mass = ±¼ ρ c (M ± 1)²                                （式 4.67）
    mass = sign * 0.25 * side.rho * side.a * (mach + sign) ** 2
    # 动量：f±_mass [ n(−V ± 2c)/γ + v ]                        （式 4.66）
    # 写成 mass·v + mass·((−V±2c)/γ)·n；其中 (−V±2c)/γ = ((γ−1)V ± 2c)/γ − V
    normal_coefficient = ((gamma - 1.0) * side.un + sign * 2.0 * side.a) / gamma
    momentum = mass.unsqueeze(-1) * side.vel + (
        (mass * (normal_coefficient - side.un)).unsqueeze(-1) * normal
    )
    # 能量：f±_mass [((γ−1)V ± 2c)²/(2(γ²−1)) + (|v|² − V²)/2]  （式 4.67）
    acoustic = (gamma - 1.0) * side.un + sign * 2.0 * side.a
    energy = mass * (acoustic * acoustic / (2.0 * (gamma * gamma - 1.0)) + 0.5 * tangential_squared)
    return torch.cat([mass.unsqueeze(-1), momentum, energy.unsqueeze(-1)], dim=1)


def _split_flux(side: Side, normal: torch.Tensor, gamma: float, sign: float) -> torch.Tensor:
    """**该侧**完整分段的 ``f±``（未乘面积）：|M| < 1 用闭式，否则整块物理通量 / 零。

    ``sign = +1`` 给 ``f⁺``，``sign = -1`` 给 ``f⁻``，分段即式 (4.63)/(4.64)：

    * ``M ≥ +1``：``f⁺ = F(U)``（``f⁻ = 0``）；
    * ``M ≤ −1``：``f⁻ = F(U)``（``f⁺ = 0``）；
    * ``|M| < 1``：式 (4.66)/(4.67) 的闭式。

    **为什么必须逐侧判**：式 (4.66)/(4.67) 以 ``|Mn| < 1`` 为前提，但 ``Mn = M_L⁺ + M_R⁻``
    小于 1 推不出单侧 ``|M| < 1``。``M_L = 0.9``、``M_R = 1.5`` 时 ``Mn = 0.9025``，
    按 (4.64) 应有 ``M_R⁻ = 0``（下风侧不贡献），逐侧分段正是保证这一点。
    只在 ``|M| < 1`` 的那一侧套闭式，等价于把 ``f±_mass = ρ c M±`` 的通式按 (4.63)/(4.64)
    展开 —— 不引入任何新公式。

    实测依据（Sod，400 单元，MUSCL+minmod，``t = 0.2``）：只在两侧都套闭式时，稀疏波
    尾端声速点（``x ≈ 0.5012``，``M = 1.019``）出现单单元跳变 ``|Δρ| = 0.091``；
    改为逐侧分段后该点跳变消失，全场最大跳变回到激波处（``|Δρ| = 0.049``，与 HLLC
    的 0.051 同量级）。
    """
    mach = side.un / side.a
    subsonic = _subsonic_split(side, normal, gamma, sign)
    zeros = torch.zeros_like(subsonic)
    if sign > 0:
        return torch.where(
            (mach >= _SONIC).unsqueeze(-1),
            physical_flux(side, normal),
            torch.where((mach <= -_SONIC).unsqueeze(-1), zeros, subsonic),
        )
    return torch.where(
        (mach <= -_SONIC).unsqueeze(-1),
        physical_flux(side, normal),
        torch.where((mach >= _SONIC).unsqueeze(-1), zeros, subsonic),
    )


def van_leer_flux(
    q_left: torch.Tensor,
    q_right: torch.Tensor,
    normal: torch.Tensor,
    area: torch.Tensor,
    *,
    gamma: float,
) -> torch.Tensor:
    """Van Leer 分裂通量：``F = f⁺(U_L) + f⁻(U_R)``，已乘面积。

    Args:
        q_left: ``(n_faces, 5)``，owner 一侧的守恒量。
        q_right: ``(n_faces, 5)``，neighbor 一侧的守恒量。
        normal: ``(n_faces, 3)``，单位法向，方向为 owner → neighbor。
        area: ``(n_faces,)``，面面积。
        gamma: 比热比。

    Returns:
        ``(n_faces, 5)``，已乘面积。

    Note:
        与 Roe / HLLC 不同，FVS 的耗散是**内建**的（来自分裂本身），不需要熵修正。代价是
        接触面与边界层过度耗散 —— Blazek 3rd ed. §4.3 明确写：Van Leer 分裂在 Euler 上
        表现很好，但配 Navier-Stokes 时「动量与能量方程的 splitting error 会抹平边界层，
        并给出不准确的驻点与壁温」。

        它不读取 ``entropy_fix`` 之类的开关；签名与 :data:`pycfd.solver.flux.FluxFn`
        兼容（多出的可选参数只有 Roe 有）。
    """
    left = side_state(q_left, normal, gamma)
    right = side_state(q_right, normal, gamma)

    mach_left = left.un / left.a
    mach_right = right.un / right.a
    # 式 (4.62)：面马赫数 —— 只用来选「整条通量走上风物理通量」的分支。
    mach_face = _split_mach(mach_left, 1.0) + _split_mach(mach_right, -1.0)

    # 两侧各自按 (4.63)/(4.64) 分段后再相加，不直接套 (4.67) 的闭式：
    # |Mn| < 1 不保证单侧 |M| < 1（见 _split_flux 的说明）。
    split = _split_flux(left, normal, gamma, 1.0) + _split_flux(right, normal, gamma, -1.0)
    # 式 (4.68)：面超声速时整个通量取上风侧的物理通量。
    flux = torch.where(
        (mach_face >= _SONIC).unsqueeze(-1),
        physical_flux(left, normal),
        torch.where(
            (mach_face <= -_SONIC).unsqueeze(-1),
            physical_flux(right, normal),
            split,
        ),
    )
    result: torch.Tensor = flux * area.unsqueeze(-1)
    return result
