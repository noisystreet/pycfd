"""CFL 步长估计（无量纲）。

显式格式的步长上限由谱半径决定：

.. math::

    dt = \\mathrm{CFL}\\cdot\\min_i
    \\frac{V_i}{\\sum_{f\\in\\mathrm{faces}(i)}\\big(|u\\cdot n| + a\\big)_f A_f}

谱半径取面**两侧的最大值**，不是只看 ``owner`` —— ``owner`` 只是编号较小的单元，
与「速度较大」无关；单侧取值会在间断处低估步长，直接表现为该处 CFL 超限。
"""

from __future__ import annotations

import warnings

import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.viscous import ViscousModel

#: 各时间格式的 CFL 上限（保守值）。
#:
#: SSP-RK3 的强稳定界与一次 Euler 相同（≈1）；经典 RK4 对线性对流的稳定界约 2.8，
#: 叠加一阶空间离散的耗散后取 2.0。**上限必须按格式区分** —— 用 RK4 的 2.0 去校验
#: SSP-RK3，会放过 ``cfl = 1.5`` 这种必然发散的配置。
SCHEME_MAX_CFL: dict[str, float] = {
    "euler": 1.0,
    "ssp_rk3": 1.0,
    "rk4": 2.0,
}

#: 未指定格式时的默认上限（按 RK4，保持既有调用点行为）。
MAX_CFL: float = SCHEME_MAX_CFL["rk4"]

#: 隐式（``scheme="euler"``）伪时间步的 CFL 上限。
#:
#: 隐式推进**不受显式稳定界约束**（``SCHEME_MAX_CFL["euler"] = 1.0`` 是给显式一次
#: Euler 用的，两者同名但不是一回事）。这个上限只用于挡住明显写错的配置，不是稳定性
#: 判据 —— 文献实测伪时间推进的 CFL 取 10–20 即足够，过大反而使残差停在 1e-6 量级
#: 到不了机器零（ADR 0005 §9）。
IMPLICIT_MAX_CFL: float = 1.0e4

#: 显式扩散的安全系数：``dt_visc = C * Δx^2 / (2 ν)``。
#:
#: 一维显式扩散的稳定界是 ``ν dt / Δx^2 <= 1/2``，即 ``dt <= Δx^2/(2ν)``。取 ``C = 0.5``
#: 留一半余量：多维时各方向的限制会叠加（三维可达 1/6），而这里只按体积立方根估一个
#: ``Δx``，本来就偏乐观。宁可让粘性算例多走几步，也不要它"跑三步就 nan"。
VISCOUS_SAFETY: float = 0.5


def _spectral_area(
    prim: Primitive,
    cells: torch.Tensor,
    normal: torch.Tensor,
    area: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """给定单元集合，算 ``(|u·n| + a) * A``。"""
    velocity = prim.vel[cells]
    convective = (velocity * normal).sum(dim=-1).abs()
    sound = torch.sqrt(gamma * prim.p[cells] / prim.rho[cells])
    return (convective + sound) * area


def cfl_dt(
    conserved: Conserved,
    faces: Faces,
    *,
    gamma: float,
    cfl: float,
    max_cfl: float = MAX_CFL,
    viscous: ViscousModel | None = None,
) -> float:
    """按 CFL 数估计显式步长。

    Args:
        conserved: 当前守恒量（无量纲）。
        faces: 面拓扑，须满足「内部面在前」。
        gamma: 比热比。
        cfl: CFL 数，须落在 ``(0, MAX_CFL]``。
        viscous: 粘性模型；给出时取「对流 + 粘性」两个限制的**较小值**。

    Note:
        粘性限制是 ``dt <= C·Δx²/(2ν)``，其中 ``ν = μ/ρ`` 取当前温度下的无量纲运动粘度，
        ``Δx`` 取 ``V/max(A_f)``（见 :func:`_cell_spacing`）。**只算对流限制会让粘性算例
        必炸**：细网格上 ``dt_visc ∝ Δx²`` 会比对流的 ``dt ∝ Δx`` 小一到几个量级。

    Returns:
        标量步长 ``dt``（无量纲，单位 ``t_ref``）。

    Raises:
        ValueError: ``cfl`` 越界；或当前状态的密度/压力非正（见下）。
    """
    return float(
        cfl_dt_per_cell(
            conserved, faces, gamma=gamma, cfl=cfl, max_cfl=max_cfl, viscous=viscous
        ).min()
    )


def cfl_dt_per_cell(
    conserved: Conserved,
    faces: Faces,
    *,
    gamma: float,
    cfl: float,
    max_cfl: float = MAX_CFL,
    viscous: ViscousModel | None = None,
) -> torch.Tensor:
    """每个单元**各自**的 CFL 步长上限（局部时间步长用）。

    与 :func:`cfl_dt` 的唯一区别是**不取全场最小值**。各单元按自己的 ``V_i`` 与谱半径和
    得到各自的 ``dt_i``，于是远场的大单元可以走比边界层密单元大得多的步。

    **只适用于稳态问题**：每个单元推进的物理时间不同，时间精度丢失。稳态解与路径无关，
    所以最终的稳态仍然可比较；但**任何依赖瞬态的过程（激波传播、涡脱落）都不能用它**。

    Returns:
        ``(n_cells,)``，无量纲步长上限。``cfl_dt(...)`` 等于本函数结果的最小值。
    """
    if not 0.0 < cfl <= max_cfl:
        raise ValueError(f"cfl 必须落在 (0, {max_cfl}]，收到 {cfl!r}")

    prim = IdealGas(gamma=gamma).primitive(conserved)
    nonpositive_pressure = prim.p <= 0.0
    if bool(nonpositive_pressure.any()):
        worst = int(prim.p.argmin().item())
        worst_p = float(prim.p[worst].item())
        worst_rho = float(prim.rho[worst].item())
        count = int(nonpositive_pressure.sum().item())
        raise ValueError(
            f"推进前出现非正压力：{count} 个单元，最差为单元 {worst}"
            f"（ρ = {worst_rho:.6e}，p = {worst_p:.6e}）。"
            "上一步更新已产生非物理状态；负压会让声速变成 nan、dt 静默塌缩，"
            "因此在这里中止而不是继续推进（参见 docs/theory/unstructured_fvm.md §8）。"
        )
    n_interior = faces.n_interior
    owner = faces.owner

    spectral = _spectral_area(prim, owner, faces.normal, faces.area, gamma)
    if n_interior:
        neighbor = faces.neighbor[:n_interior]
        right = _spectral_area(
            prim,
            neighbor,
            faces.normal[:n_interior],
            faces.area[:n_interior],
            gamma,
        )
        spectral = torch.cat([torch.maximum(spectral[:n_interior], right), spectral[n_interior:]])

    total = torch.zeros_like(conserved.volume)
    total.index_add_(0, owner, spectral)
    # **内部面两侧都要累加**。Blazek 3rd ed §6.1.4 Eq. (6.20)/(6.21)：
    #   (Λ̂_c)_I = Σ_{J=1}^{N_F} (|v·n| + c) ΔS，其中 J 遍历「该控制体的**所有**面」
    # —— 与该面把本单元记成 owner 还是 neighbor 无关。只加到 owner 侧会让每个单元的
    # 谱半径和少算约一半，dt 偏大约 2 倍（不够保守）；更严重的是，某个从不出现在 owner
    # 侧的单元会得到 total = 0，被下面的兜底换成 1.0，dt 反而塌缩若干量级。
    # spectral[:n_interior] 已是 max(左, 右)，两侧共用同一个值（通量雅可比谱半径对称）。
    if n_interior:
        total.index_add_(0, faces.neighbor[:n_interior], spectral[:n_interior])
    safe_total = torch.where(total > 0.0, total, torch.ones_like(total))
    dt_conv = cfl * (conserved.volume / safe_total)
    if viscous is None:
        return dt_conv
    # 粘性限制也要乘 cfl —— SU2 的写法是 dt_visc = LocalCFL*K_v*Vol²/Max_Lambda_Visc，
    # CFL 乘在整个分式上（对流与粘性共用同一个 CFL），不是只乘对流那一项。
    return torch.minimum(dt_conv, cfl * _viscous_dt_per_cell(conserved, faces, prim, viscous))


def _cell_spacing(conserved: Conserved, faces: Faces) -> torch.Tensor:
    """单元特征长度 ``Δx_i = V_i / max_f A_f``。

    **不能用 ``V^(1/3)``**：那等于假设单元是立方体。1D 网格上 ``V = A·Δx``，真实
    ``Δx = V/A``，而 ``V^(1/3)`` 会把它放大（实测 16 单元的 1D 网格上放大约 2.5 倍）；
    2D 同理。后果是粘性步长被高估，等到真正发散才发现，而不是在这里保守。

    ``V/max_A`` 在立方体上等于边长、在 1D 上精确、在薄片上等于厚度 —— 三种常见形状都对。

    **内部面必须同时按 owner 与 neighbor 聚合**。一个单元完全可能一条面都不做 owner
    （它所有的面都把邻居当 owner）—— 这在拓扑上合法，CGNS 的面-单元方向不保证每个单元
    都出现在 ``owner`` 侧。只聚合 ``owner`` 时这类单元的 ``max_area`` 保持 0，下面的兜底
    会把它换成 1.0（单位 m²），于是 ``Δx = V`` 本身：粘性步长按 ``V²`` 算，比真实值小
    若干量级。实测（272,232 单元的双椭球网格里恰好有 1 个这种单元）全局 dt 被压低约
    24 倍、逐单元 dt 跨度达 1.9e6 —— 整个算例被一个单元绑架，且症状只是"推进莫名很慢"。
    """
    owner = faces.owner
    n_interior = faces.n_interior
    max_area = torch.zeros_like(conserved.volume)
    # ``index_reduce_`` 带一条 "in beta" 的 UserWarning。功能正确（amax 已稳定多年），但
    # 本函数**每步都调**，不静默的话 CLI 会把警告刷满屏，反而掩盖真正的告警。
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="index_reduce.*in beta", category=UserWarning)
        max_area.index_reduce_(0, owner, faces.area, "amax")
        if n_interior:
            max_area.index_reduce_(0, faces.neighbor[:n_interior], faces.area[:n_interior], "amax")
    safe_area = torch.where(max_area > 0.0, max_area, torch.ones_like(max_area))
    return conserved.volume / safe_area


def _viscous_dt_per_cell(
    conserved: Conserved, faces: Faces, prim: Primitive, viscous: ViscousModel
) -> torch.Tensor:
    """显式扩散步长上限 ``C·Δx²/(2ν)``，**逐单元**。

    ``ν = mu_hat(T_hat) / (Re * rho_hat)`` —— ``Re`` 在分母：它**越大**（粘性越小），
    允许的步长越大，Euler 极限下这条限制自动消失。
    """
    kinematic = viscous.dynamic_viscosity(prim.T) / (viscous.reynolds * prim.rho)
    spacing = _cell_spacing(conserved, faces)
    return VISCOUS_SAFETY * spacing * spacing / (2.0 * kinematic)
