"""Sod 激波管端到端（算例 → 网格 → 初场 → RK4 → 与精确解比 L1）。

这是 M1 的核心验收：前面每个模块的单测都只证明了「自身自洽」，只有把
通量、装配、时间推进、算例解析串起来并与**解析解**比对，才能说明它们解对了
方程。误差阈值按**一阶**格式定 —— 一阶 HLLC 在 400 单元上对 Sod 的接触间断
抹平明显，L1 在 1e-2 量级是正常的；若换成 MUSCL 应当显著下降，这也是将来
引入限制器后可以直接复用的回归基线。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pycfd.case import (
    build_boundary_regions,
    build_initial,
    build_mesh,
    check_boundaries,
    load_case,
)
from pycfd.core.runtime import Runtime
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.eos import IdealGas
from pycfd.solver.time.integrate import IntegrateOptions, integrate
from sod_exact import sod_exact

# 测试夹具跟随测试走（见 tests/data/sod.toml 的文件头注释）
SOD_TOML = Path(__file__).resolve().parent / "data" / "sod.toml"


def _run_sod(flux: str = "hllc") -> tuple[torch.Tensor, torch.Tensor, int]:
    """跑一遍 Sod，返回 ``(rho_numeric, rho_exact, steps)``。"""
    case = load_case(SOD_TOML)
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)
    assert isinstance(mesh, StructuredMesh), "sod 算例必须是结构化网格"
    regions = build_boundary_regions(case, mesh)
    conserved = build_initial(case, mesh, runtime)

    t_end = case.time.t_end
    assert t_end is not None, "tests/data/sod.toml 必须提供 t_end"

    options = IntegrateOptions(
        gamma=case.physics.gamma,
        cfl=case.time.cfl,
        t_end=t_end,
        residual_tol=None,
        scheme=case.time.scheme,
        reconstruction=case.numerics.reconstruction,
        limiter=case.numerics.limiter,
        flux=flux,
    )
    final, report = integrate(conserved, mesh.faces, options, mesh=mesh, boundary_regions=regions)

    assert report.steps > 0, "积分器没有推进任何一步"
    assert report.time == pytest.approx(t_end, rel=1e-12)

    prim = IdealGas(gamma=case.physics.gamma).primitive(final)
    x = mesh.cells.center[:, 0]
    exact = [sod_exact(float(xi), t_end) for xi in x]
    rho_exact = torch.tensor([e[0] for e in exact], dtype=prim.rho.dtype)
    return prim.rho, rho_exact, report.steps


def test_sod_with_roe_matches_exact_solution() -> None:
    """Roe 在一阶下也要对上精确解 —— 熵修正与正性兜底不能以「耗散变大」为代价。

    阈值与 HLLC 一致（``< 0.03``），不因换格式而放宽。
    """
    rho_numeric, rho_exact, _ = _run_sod("roe")

    l1 = float((rho_numeric - rho_exact).abs().mean())
    assert l1 < 0.03, f"Roe 的密度 L1 误差 {l1:.4f} 超出一阶格式预期"


def test_roe_is_not_worse_than_hllc_on_sod() -> None:
    """Roe 的接触间断分辨率不应显著差于 HLLC。

    只要求「不更差 1.5 倍」，不要求严格更优：一阶格式的差异本身很小，
    写死「Roe 必须更准」会在无关重构上回归时误报。
    """
    rho_hllc, exact, _ = _run_sod("hllc")
    rho_roe, _, _ = _run_sod("roe")

    l1_hllc = float((rho_hllc - exact).abs().mean())
    l1_roe = float((rho_roe - exact).abs().mean())
    assert l1_roe < 1.5 * l1_hllc, f"Roe L1={l1_roe:.4f} 显著差于 HLLC L1={l1_hllc:.4f}"


def test_sod_density_matches_exact_solution() -> None:
    """密度 L1 误差在一阶格式的合理范围内。"""
    rho_numeric, rho_exact, _ = _run_sod()

    l1 = float((rho_numeric - rho_exact).abs().mean())
    assert l1 < 0.03, f"密度 L1 误差 {l1:.4f} 超出一阶格式预期"


def test_sod_solution_stays_physical() -> None:
    """密度与压力必须保持正 —— 强间断算例最容易在这里出负值。"""
    case = load_case(SOD_TOML)
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)
    assert isinstance(mesh, StructuredMesh), "sod 算例必须是结构化网格"
    regions = build_boundary_regions(case, mesh)
    conserved = build_initial(case, mesh, runtime)

    t_end = case.time.t_end
    assert t_end is not None, "tests/data/sod.toml 必须提供 t_end"
    options = IntegrateOptions(
        gamma=case.physics.gamma,
        cfl=case.time.cfl,
        t_end=t_end,
        residual_tol=None,
        scheme=case.time.scheme,
        reconstruction=case.numerics.reconstruction,
        limiter=case.numerics.limiter,
    )
    final, _ = integrate(conserved, mesh.faces, options, mesh=mesh, boundary_regions=regions)

    assert bool((final.q[:, 0] > 0.0).all()), "密度出现非正值"
    prim = IdealGas(gamma=case.physics.gamma).primitive(final)
    assert bool((prim.p > 0.0).all()), "压力出现非正值"


def test_sod_boundary_condition_table_covers_all_patches() -> None:
    """边界表必须覆盖全部 patch，退化方向补 symmetry。"""
    from pycfd.mesh.boundary import BoundaryKind

    case = load_case(SOD_TOML)
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)

    resolved = check_boundaries(case, mesh)
    names = {spec.name for spec in resolved}
    assert names == {patch.name for patch in mesh.patches}

    by_name = {spec.name: spec.kind for spec in resolved}
    assert by_name["x_min"] is BoundaryKind.OUTLET
    assert by_name["x_max"] is BoundaryKind.OUTLET
    assert by_name["y_min"] is BoundaryKind.SYMMETRY
    assert by_name["z_max"] is BoundaryKind.SYMMETRY
