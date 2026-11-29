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
        ValueError: ``cfl`` 越界。
    """
    if not 0.0 < cfl <= max_cfl:
        raise ValueError(f"cfl 必须落在 (0, {max_cfl}]，收到 {cfl!r}")

    prim = IdealGas(gamma=gamma).primitive(conserved)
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
