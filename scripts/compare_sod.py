"""Sod 激波管数值解 vs 解析解对比图。

用法（在仓库根）： ``PYTHONPATH=src python -m scripts.compare_sod``
或直接： ``PYTHONPATH=src python scripts/compare_sod.py``

这是**验证 / 诊断脚本**，不是库能力：
- 它绑定在 ``tests/data/sod.toml``（测试夹具）与 Toro 解析解上，换算例就失效；
- 解析解在 ``tests/sod_exact.py``（仅对那一组初值成立），因此本脚本位于
  ``scripts/`` 而非 ``src/pycfd/`` —— 包内代码依赖测试资产是方向倒挂。

输出写到 ``output/``（已被 .gitignore 覆盖），不会污染仓库。
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 无 DISPLAY 环境必须显式指定非交互后端

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))

from pycfd.case import build_boundary_regions, build_initial, build_mesh, load_case  # noqa: E402
from pycfd.core.runtime import Runtime  # noqa: E402
from pycfd.solver.eos import IdealGas  # noqa: E402
from pycfd.solver.time.integrate import IntegrateOptions, integrate  # noqa: E402
from sod_exact import sod_exact  # noqa: E402

CASE_PATH = REPO / "tests" / "data" / "sod.toml"
OUT_PATH = REPO / "output" / "sod_comparison.png"


def main() -> int:
    case = load_case(CASE_PATH)
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)
    regions = build_boundary_regions(case, mesh)
    conserved = build_initial(case, mesh, runtime)

    t_end = case.time.t_end
    assert t_end is not None, "tests/data/sod.toml 必须提供 t_end"

    options = IntegrateOptions(
        gamma=case.physics.gamma,
        cfl=case.time.cfl,
        t_end=t_end,
        residual_tol=case.time.residual_tol,
        # 必须显式传：漏掉任何一项都会静默回到默认格式，画出来的不是算例配置的东西
        scheme=case.time.scheme,
        reconstruction=case.numerics.reconstruction,
        limiter=case.numerics.limiter,
    )
    final, report = integrate(
        conserved, mesh.faces, options, mesh=mesh, boundary_regions=regions
    )

    primitive = IdealGas(gamma=case.physics.gamma).primitive(final)
    x = mesh.cells.center[:, 0].cpu().numpy()
    exact_at_cells = [sod_exact(float(xi), t_end) for xi in x]
    xs = np.linspace(0.0, 1.0, 2000)
    exact_smooth = [sod_exact(float(xi), t_end) for xi in xs]

    panels = [
        ("Density  $\\rho$", primitive.rho.cpu().numpy(), 0),
        ("Velocity  $u$", primitive.vel[:, 0].cpu().numpy(), 1),
        ("Pressure  $p$", primitive.p.cpu().numpy(), 2),
    ]

    # 图例与标题一律由配置拼出。硬编码过一次，换格式后图上写着「1st order / RK4」，
    # 而实际跑的是 MUSCL + ssp_rk3 —— 图片比文字更容易被当权威，写错代价更大。
    recon = case.numerics.reconstruction
    recon_label = f"MUSCL + {case.numerics.limiter}" if recon == "muscl" else "1st order"
    numeric_label = f"Numerical ({recon_label}, HLLC, {case.time.scheme})"

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    for axis, (title, numeric, slot) in zip(axes, panels, strict=True):
        exact_cells = np.array([entry[slot] for entry in exact_at_cells])
        exact_fine = np.array([entry[slot] for entry in exact_smooth])
        l1 = float(np.abs(numeric - exact_cells).mean())

        axis.plot(x, numeric, "o", ms=2.6, color="tab:blue", label=numeric_label)
        axis.plot(xs, exact_fine, "-", lw=1.5, color="tab:red", label="Exact (Toro)")
        axis.set_title(f"{title}    L1 = {l1:.4f}")
        axis.set_xlabel("x")
        axis.set_ylabel(title.split()[0])
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8, loc="best")

    fig.suptitle(
        f"Sod shock tube  |  {len(mesh.cells)} cells, {numeric_label}, "
        f"CFL={case.time.cfl}, t = {report.time:.3f}, {report.steps} steps",
        fontsize=11,
    )
    fig.tight_layout()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=130, bbox_inches="tight")

    print(f"steps      = {report.steps}")
    print(f"time       = {report.time}")
    print(f"residual   = {report.residual_rms:.6e} (relative {report.relative_residual:.3e})")
    for title, numeric, slot in panels:
        exact_cells = np.array([entry[slot] for entry in exact_at_cells])
        print(f"L1 {title:18s} = {float(np.abs(numeric - exact_cells).mean()):.6f}")
    print(f"saved      = {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
