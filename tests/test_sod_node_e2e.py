"""Sod 激波管在**格点型**（node-centered）网格下的端到端回归。

与 ``test_sod_e2e.py`` 用的是同一份算例（``tests/data/sod.toml``）、同一套通量与时间
推进 —— 唯一的差别是中间插了一步 :func:`pycfd.mesh.dual.build_dual_mesh`，把未知量从
单元形心搬到节点上。这条测试要钉住的是：

1. **整条链路能跑通**：算例 → 网格 → 对偶 → 初场 → 边界 → 推进 → 与精确解比 L1。
   ``assemble`` / ``cfl`` / ``bc`` / ``muscl`` / ``ssp_rk3`` 全部没有为格点型改过一行，
   它们只认 ``Faces`` 契约 —— 这一条本身就是「对偶网格表达成 ``StructuredMesh``」
   这个设计决定的验收。
2. **物理量仍然正确**：``ρ_min`` / ``p_min`` 必须落在精确解的右态附近，而不是「不崩就行」。
3. **退化方向确实被钉住了**：1D 对偶网格是 ``(nx+1, 2, 2)``，y/z 各两层，靠
   ``check_boundaries`` 按 ``case.mesh.dim`` 自动补 ``symmetry`` 零通量化。若那两层
   发散了，``ρ``/``p`` 的极值会立刻掉出来。

已知代价（不在断言里，但要记住）：1D 对偶化后 DOF 是 ``4(nx+1)``，本例 1604 对 400，
每步成本约 4 倍；步数 762 对 701（1.09 倍）。精度基本持平 —— 格点型的收益在边界节点
落在壁面上、以及节点被相邻单元共享，不在全场 L1。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from pycfd.case import build_boundary_regions, build_initial, build_mesh, load_case
from pycfd.core.runtime import Runtime
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Primitive
from pycfd.solver.time.integrate import IntegrateOptions, integrate
from sod_exact import sod_exact

SOD_TOML = Path(__file__).resolve().parent / "data" / "sod.toml"

#: 整个模块标 ``slow``：单跑约 23s，且求解器切到格点型之后，``test_sod_e2e.py``
#: 跑的**就是同一条**格点型 Sod —— 本地 ``just check``（默认 ``-m "not slow"``）
#: 没必要付两遍。CI 的 ``slow`` job（``just test-slow``）会跑到它。
pytestmark = pytest.mark.slow


@dataclass(frozen=True, slots=True)
class _SodRun:
    """一次格点型 Sod 推进的结果。"""

    primitive: Primitive
    rho_exact: torch.Tensor
    steps: int
    n_nodes: int


@pytest.fixture(scope="module")
def node_sod() -> _SodRun:
    """跑一次格点型 Sod（400 单元 → 401×2×2 节点），供本模块所有用例共享。"""
    case = load_case(SOD_TOML)
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)

    node_mesh = build_mesh(case, runtime)
    assert isinstance(node_mesh, StructuredMesh), "sod 算例必须是结构化网格"
    # **这就是切换的验收点**：build_mesh 现在直接返回格点型对偶网格。
    assert node_mesh.shape == (401, 2, 2), "build_mesh 必须返回节点数形状，而不是单元数"
    assert node_mesh.points is None, "对偶网格的顶点不是节点，不该带 points"

    regions = build_boundary_regions(case, node_mesh)
    conserved = build_initial(case, node_mesh, runtime)
    t_end = case.time.t_end
    assert t_end is not None

    options = IntegrateOptions(
        gamma=case.physics.gamma,
        cfl=case.time.cfl,
        t_end=t_end,
        residual_tol=None,
        scheme=case.time.scheme,
        reconstruction=case.numerics.reconstruction,
        limiter=case.numerics.limiter,
        flux="hllc",
    )
    final, report = integrate(
        conserved, node_mesh.faces, options, mesh=node_mesh, boundary_regions=regions
    )
    assert report.steps > 0, "积分器没有推进任何一步"
    assert report.time == pytest.approx(t_end, rel=1e-12)

    primitive = IdealGas(gamma=case.physics.gamma).primitive(final)
    x = node_mesh.cells.center[:, 0]
    exact = [sod_exact(float(xi), t_end) for xi in x]
    rho_exact = torch.tensor([value[0] for value in exact], dtype=primitive.rho.dtype)
    return _SodRun(
        primitive=primitive,
        rho_exact=rho_exact,
        steps=report.steps,
        n_nodes=len(node_mesh.cells),
    )


def test_node_centered_sod_matches_exact_solution(node_sod: _SodRun) -> None:
    """密度 L1 与格心型同量级（阈值沿用 ``test_sod_e2e.py`` 的一阶口径 ``< 0.03``）。

    **不因换到格点型而放宽阈值** —— 放宽等于承认精度退化，而实测是持平的。
    """
    l1 = float((node_sod.primitive.rho - node_sod.rho_exact).abs().mean())

    assert l1 < 0.03, f"格点型 Sod 的密度 L1 误差 {l1:.4f} 超出一阶格式预期"


def test_node_centered_sod_stays_physical(node_sod: _SodRun) -> None:
    """密度与压力必须落在精确解右态附近，且全场有限。

    只看「没崩」是不够的：``p`` 若被抹到 0.15 也能跑完，但那是错的。SoD 的右态是精确
    常数（``ρ = 0.125``、``p = 0.1``），最小值必须贴着它。
    """
    prim = node_sod.primitive

    assert bool(torch.isfinite(prim.rho).all())
    assert bool(torch.isfinite(prim.p).all())
    assert float(prim.rho.min()) >= 0.125 - 1e-9, f"ρ_min={float(prim.rho.min())} 低于精确解右态"
    assert float(prim.p.min()) >= 0.1 - 1e-9, f"p_min={float(prim.p.min())} 低于精确解右态"
    assert float(prim.rho.max()) <= 1.0 + 1e-9, f"ρ_max={float(prim.rho.max())} 超过初始左态"


def test_degenerate_directions_evolve_identically(node_sod: _SodRun) -> None:
    """退化方向（y/z）的两层必须给出**同一个**解。

    1D 网格展开成六面体后，y/z 各两层靠 ``symmetry`` 零通量化。它们若出现实质差异，
    说明边界条件没作用到那些面上（或对偶面积算错），而这在 1D 剖面图里**看不出来** ——
    只有按层比才会暴露。

    **不能断言逐位相等**：两层的面在 ``index_add_`` 里的累加顺序不同，浮点加法不满足
    结合律，762 步 SSP-RK3 之后实测差到 ``5.6e-07``（相对 ``ρ_max`` 约 5.6e-07）。
    这是舍入，不是物理差异 —— 所以用相对容差，而不是 ``== 0``。
    """
    rho = node_sod.primitive.rho.reshape(401, 2, 2)
    scale = float(node_sod.primitive.rho.max())

    across_y = float((rho[:, 1, :] - rho[:, 0, :]).abs().max())
    across_z = float((rho[:, :, 1] - rho[:, :, 0]).abs().max())

    assert across_y < 1e-5 * scale, f"y 向两层偏差 {across_y:.3e}（相对 {across_y / scale:.3e}）"
    assert across_z < 1e-5 * scale, f"z 向两层偏差 {across_z:.3e}（相对 {across_z / scale:.3e}）"
