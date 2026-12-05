"""封闭域守恒性测试（docs/TESTING.md §4）。

无粘封闭系统里，**质量与总能量**对时间严格守恒：内部面的通量成对抵消，边界面上
法向通量为零。这条测试对 ``assemble`` 的散射掩码（``neighbor == -1``）极度敏感 ——
掩码写错时边界面通量会被计入两次或漏计，差异在几十步内就超出 1e-12。

**为什么动量单列一条**：四壁 ``wall``（滑移）只约束**法向**速度，壁面**压力**仍给流体
净冲量，总动量本就不守恒。只有全周期边界（没有实体壁面）时三个守恒量才同时成立。
两条测试各自声明它承诺什么，避免用「动量没守住」去误报一个正确的实现。

阈值按 TESTING §4 取 **1e-12 相对量**（f64）。若这里只能过 1e-6，说明边界或散射有
真实泄漏 —— 那要修实现，不是放宽阈值。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pycfd.case import load_case
from pycfd.case.build import build_boundary_regions, build_initial, build_mesh
from pycfd.core.runtime import Runtime
from pycfd.solver.state import Conserved
from pycfd.solver.time.integrate import IntegrateOptions, integrate

#: 守恒量的相对漂移上限（TESTING §4）。
_TOL = 1e-12

_BASE = """\
schema_version = 1
name = "{name}"

[compute]
device = "cpu"
dtype = "float64"

[mesh]
kind = "structured"
dim = 2
nx = 16
ny = 16
x_min = 0.0
x_max = 1.0
y_min = 0.0
y_max = 1.0

[physics]
model = "euler"
gamma = 1.4

[initial]
kind = "piecewise"
split = 0.5
[initial.left]
rho = 1.0
u = 0.0
p = 1.0
[initial.right]
rho = 0.5
u = 0.0
p = 0.8

{boundaries}

[time]
scheme = "ssp_rk3"
cfl = 0.5
t_end = 2.0

[numerics]
flux = "hllc"
reconstruction = "first_order"

[output]
dir = "out"
format = "vts"
"""

_WALL_BOUNDARIES = """\
[boundary.x_min]
kind = "wall"
[boundary.x_max]
kind = "wall"
[boundary.y_min]
kind = "wall"
[boundary.y_max]
kind = "wall"
"""

_PERIODIC_BOUNDARIES = """\
[boundary.x_min]
kind = "periodic"
pair = "x_max"
[boundary.x_max]
kind = "periodic"
pair = "x_min"
[boundary.y_min]
kind = "periodic"
pair = "y_max"
[boundary.y_max]
kind = "periodic"
pair = "y_min"
"""


def _run(tmp_path: Path, name: str, boundaries: str) -> tuple[Conserved, Conserved]:
    """跑完算例，返回 ``(初态, 末态)``。"""
    source = tmp_path / f"{name}.toml"
    source.write_text(
        _BASE.format(name=name, boundaries=boundaries),
        encoding="utf-8",
    )
    case = load_case(source)
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)
    regions = build_boundary_regions(case, mesh)
    initial = build_initial(case, mesh, runtime)

    t_end = case.time.t_end
    if t_end is None:
        raise ValueError("守恒测试的算例必须给出 [time].t_end")
    options = IntegrateOptions(
        gamma=case.physics.gamma,
        cfl=case.time.cfl,
        t_end=t_end,
        max_steps=case.time.max_steps,
        residual_tol=None,
        scheme=case.time.scheme,
        reconstruction=case.numerics.reconstruction,
        limiter=case.numerics.limiter,
        gradient=case.numerics.gradient,
    )
    final, _report = integrate(initial, mesh.faces, options, mesh=mesh, boundary_regions=regions)
    return initial, final


def _integrals(state: Conserved) -> tuple[float, torch.Tensor, float]:
    """``(总质量, 总动量矢量, 总能量)``，均按单元体积加权。"""
    weighted = state.q * state.volume.unsqueeze(-1)
    totals = weighted.sum(dim=0)
    return float(totals[0]), totals[1:4].clone(), float(totals[4])


def _drift(before: float, after: float) -> float:
    """相对漂移；初值为 0 时退回绝对差（否则除零掩盖问题）。"""
    if before == 0.0:
        return abs(after)
    return abs(after - before) / abs(before)


def test_wall_box_conserves_mass_and_energy(tmp_path: Path) -> None:
    """四壁滑移壁的封闭盒：质量与总能量必须守恒到 1e-12。

    **不测动量**：滑移壁只约束法向速度，壁面压力仍会给流体净冲量 —— 动量不守恒是
    正确的物理，不是缺陷（见模块文档）。
    """
    initial, final = _run(tmp_path, "wall_box", _WALL_BOUNDARIES)

    mass0, _mom0, energy0 = _integrals(initial)
    mass1, _mom1, energy1 = _integrals(final)

    assert _drift(mass0, mass1) < _TOL, (
        f"质量相对漂移 {_drift(mass0, mass1):.3e} > {_TOL:.0e}；"
        "多半是边界面通量被重复计入或漏计（检查 assemble 的 neighbor == -1 掩码）"
    )
    assert _drift(energy0, energy1) < _TOL, (
        f"总能量相对漂移 {_drift(energy0, energy1):.3e} > {_TOL:.0e}；"
        "滑移壁上能量通量应为零（只有压力做功，成对抵消）"
    )


def test_periodic_box_conserves_all_three(tmp_path: Path) -> None:
    """全周期盒：质量、动量、能量三量都必须守恒到 1e-12。

    周期边界没有实体壁面，也就没有壁面冲量 —— 于是动量守恒也成立。这条比壁面版更严，
    同时顺带验证 2D 的周期面配对（``match_periodic_faces`` 在 2D 的平移配对）。
    """
    initial, final = _run(tmp_path, "periodic_box", _PERIODIC_BOUNDARIES)

    mass0, mom0, energy0 = _integrals(initial)
    mass1, mom1, energy1 = _integrals(final)

    assert _drift(mass0, mass1) < _TOL, f"质量相对漂移 {_drift(mass0, mass1):.3e} 超限"

    momentum_drift = float(torch.abs(mom1 - mom0).max())
    assert momentum_drift < _TOL, (
        f"总动量漂移 {momentum_drift:.3e} > {_TOL:.0e}（初值 {mom0.tolist()}）；"
        "周期域没有壁面冲量，动量必须守恒 —— 若这里超限，先查周期配对是否配错面"
    )
    assert _drift(energy0, energy1) < _TOL, f"总能量相对漂移 {_drift(energy0, energy1):.3e} 超限"


@pytest.mark.slow
def test_initial_field_is_nonuniform(tmp_path: Path) -> None:
    """守卫：初场必须非均匀，否则上面两条守恒测试会平凡通过。

    均匀静止场任何边界条件都「守恒」，那种测试没有区分力 —— 这条断言把「初场真的
    在演化」钉住，防止有人把 piecewise 改成 uniform 而守恒测试仍然绿灯。
    """
    initial, final = _run(tmp_path, "guard", _WALL_BOUNDARIES)
    assert not torch.allclose(initial.q, final.q), "场没有演化，守恒测试失去意义"
