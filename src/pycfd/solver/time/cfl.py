"""CFL 步长估计（无量纲）。

显式格式的步长上限由谱半径决定：

.. math::

    dt = \\mathrm{CFL}\\cdot\\min_i
    \\frac{V_i}{\\sum_{f\\in\\mathrm{faces}(i)}\\big(|u\\cdot n| + a\\big)_f A_f}

谱半径取面**两侧的最大值**，不是只看 ``owner`` —— ``owner`` 只是编号较小的单元，
与「速度较大」无关；单侧取值会在间断处低估步长，直接表现为该处 CFL 超限。
"""

from __future__ import annotations

import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive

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
) -> float:
    """按 CFL 数估计显式步长。

    Args:
        conserved: 当前守恒量（无量纲）。
        faces: 面拓扑，须满足「内部面在前」。
        gamma: 比热比。
        cfl: CFL 数，须落在 ``(0, MAX_CFL]``。

    Returns:
        标量步长 ``dt``（无量纲，单位 ``t_ref``）。

    Raises:
        ValueError: ``cfl`` 越界；或当前状态的密度/压力非正（见下）。
    """
    if not 0.0 < cfl <= max_cfl:
        raise ValueError(f"cfl 必须落在 (0, {max_cfl}]，收到 {cfl!r}")

    prim = IdealGas(gamma=gamma).primitive(conserved)
    # ``primitive`` 只校验密度为正。压力为负时 ``a = sqrt(γp/ρ)`` 是 nan，谱半径被污染，
    # 下面的 ``total > 0.0`` 判 False 会让该单元退化成 ``V/1``，dt 于是从 ~5e-4 静默塌到
    # 与单元体积同量级（实测 1.6e-6）—— 表现为「还在跑，但时间不再推进」，比直接报错难查得多。
    # 走到这里说明**上一步更新**已经产生了非物理状态，继续推进没有意义，所以 fail fast。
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
        # 内部面取两侧最大，边界面保持 owner 侧
        spectral = torch.cat([torch.maximum(spectral[:n_interior], right), spectral[n_interior:]])

    total = torch.zeros_like(conserved.volume)
    total.index_add_(0, owner, spectral)
    # 孤立单元（总和为 0）没有步长限制，用 1 避免除零；它本身会被几何自检拦住。
    safe_total = torch.where(total > 0.0, total, torch.ones_like(total))
    return float(cfl * (conserved.volume / safe_total).min())
