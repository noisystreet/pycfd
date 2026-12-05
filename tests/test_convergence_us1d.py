"""1D 等熵声波脉冲的收敛阶测试（格式阶数验证）。

**为什么需要它**：`test_sod_e2e.py` 里的 Sod 含间断，L1 误差只有 ``h^0.5~1`` 阶 ——
测不出二阶格式的阶。本测试用**光滑**解（等熵右行高斯波包），才能验证 ``muscl``
确实优于 ``first_order``。

**误差底（改 ε 前必读）**：解析解是**线性化**声波，而算的是**非线性** Euler，
非线性误差 ``O(ε²)`` 会构成误差底。ε 必须小到让 ``ε²`` 低于待测误差，否则观测阶被压平：

===========  =========  ==========================  ====================
ε            误差底     nx=640 时 muscl 的 L1        观测阶（320→640）
===========  =========  ==========================  ====================
``1e-2``     ``1e-4``   ``4e-5``（被底盖住）          ``0.14`` ← 假的
``1e-4``     ``1e-8``   ``4e-8``（远高于底）          ``1.79``
===========  =========  ==========================  ====================

所以 ``_EPS`` 写死为 ``1e-4``。调大它会让 ``test_observed_order_matches_scheme`` 的
阶数断言失效 —— 那不是实现退化，而是测量本身失效。

**边界**：``periodic`` 未实现（CASE_FORMAT §7），改用 ``inlet`` / ``outlet``。波包中心
``x=0.3``、``σ=0.08``，在 ``x=0`` 与 ``x=1`` 处的振幅分别是 ``e^-14`` 与 ``e^-76``，
数值上等于零 —— 定值边界条件因此恰好等于精确边界值，不引入反射误差。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pycfd.case import load_case
from pycfd.case.build import build_boundary_regions, build_initial, build_mesh
from pycfd.case.schema import Case
from pycfd.core.runtime import Runtime
from pycfd.solver.time.integrate import IntegrateOptions, integrate

_GAMMA = 1.4
_RHO0 = 1.0
_P0 = 1.0
#: 声速 ``c = sqrt(γ p/ρ)``；等熵右行波整体以 c 平移。
_C = math.sqrt(_GAMMA * _P0 / _RHO0)

#: 扰动振幅。**不要调大** —— 见模块文档的误差底表。
_EPS = 1e-4
#: 波包中心与宽度：贴着左边界起步，``t_end`` 后仍未触到任一侧边界。
_X0 = 0.3
_SIGMA = 0.08
#: 对比时刻：波包右移 ``c·t ≈ 0.296``，中心到 x≈0.596，两侧余量充足。
_T_END = 0.25

_CASE = """\
schema_version = 1
name = "conv_{recon}_{nx}"

[compute]
device = "cpu"
dtype = "float64"

[mesh]
kind = "structured"
dim = 1
nx = {nx}
x_min = 0.0
x_max = 1.0

[physics]
model = "euler"
gamma = {gamma}

[initial]
kind = "file"
path = "q{nx}.npz"

[boundary.x_min]
kind = "inlet"
[boundary.x_min.state]
rho = 1.0
u = 0.0
p = 1.0

[boundary.x_max]
kind = "outlet"
p = 1.0

[time]
scheme = "ssp_rk3"
cfl = 0.5
t_end = {t_end}

[numerics]
flux = "hllc"
reconstruction = "{recon}"
{limiter_line}

[output]
dir = "out"
format = "vts"
fields = ["rho"]
"""


def _exact_rho(x: np.ndarray, t: float) -> np.ndarray:
    """等熵右行波的精确密度：``ρ = ρ0 + ε·g(x - c t)``。"""
    g = _EPS * np.exp(-((((x - _C * t) - _X0) / _SIGMA) ** 2))
    return _RHO0 + g


def _initial_q(x: np.ndarray) -> np.ndarray:
    """``t=0`` 的守恒量。线性化右行波：``ρ' = εg``、``u' = cεg``、``p' = γεg``。"""
    g = _EPS * np.exp(-(((x - _X0) / _SIGMA) ** 2))
    rho = _RHO0 + g
    u = _C * g
    p = _P0 + _GAMMA * g
    q = np.zeros((x.size, 5))
    q[:, 0] = rho
    q[:, 1] = rho * u
    q[:, 4] = p / (_GAMMA - 1.0) + 0.5 * rho * u * u
    return q


def _build_case(tmp_path: Path, nx: int, recon: str, limiter: str | None) -> Case:
    """把初场写进 ``.npz`` 并落算例文件；全部落在 ``tmp_path``，测试必须自带。"""
    # 初场按**节点**给：求解器已切到格点型，``mesh`` 是 ``(nx+1, 2, 2)``，节点数
    # ``4(nx+1)``。1D 剖面在退化方向（y/z 各 2 层）重复 —— 与节点编号 ``k 最快``
    # （``id = k + 2*(j + 2*i)``）一致，所以同一个 ``i`` 的 4 个节点连续排列，
    # 用 ``np.repeat`` 即可对上。
    x = np.arange(nx + 1) / nx
    np.savez(tmp_path / f"q{nx}.npz", q=np.repeat(_initial_q(x), 4, axis=0))
    source = tmp_path / f"case_{recon}_{nx}.toml"
    source.write_text(
        _CASE.format(
            recon=recon,
            nx=nx,
            gamma=_GAMMA,
            t_end=_T_END,
            limiter_line=f'limiter = "{limiter}"' if limiter else "",
        ),
        encoding="utf-8",
    )
    return load_case(source)


def _run(case: Case) -> tuple[np.ndarray, np.ndarray]:
    """跑完整个算例，返回 ``(x, rho)``。走 API 而不是 CLI，省掉进程与文件往返。"""
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)
    regions = build_boundary_regions(case, mesh)
    state = build_initial(case, mesh, runtime)
    # ``[time].t_end`` 在 schema 里是可选（缺省时靠 CLI 的 --t-end 补），
    # 而 IntegrateOptions 要求确定值 —— 本文件的算例模板总是给出它。
    t_end = case.time.t_end
    if t_end is None:
        raise ValueError("收敛测试的算例必须显式给出 [time].t_end")
    options = IntegrateOptions(
        gamma=case.physics.gamma,
        cfl=case.time.cfl,
        t_end=t_end,
        max_steps=case.time.max_steps,
        residual_tol=case.time.residual_tol,
        scheme=case.time.scheme,
        reconstruction=case.numerics.reconstruction,
        limiter=case.numerics.limiter,
        gradient=case.numerics.gradient,
    )
    final, _report = integrate(state, mesh.faces, options, mesh=mesh, boundary_regions=regions)
    x = mesh.cells.center[:, 0].detach().cpu().numpy()
    rho = final.q[:, 0].detach().cpu().numpy()
    return x, rho


def _l1(x: np.ndarray, rho: np.ndarray) -> float:
    """``L1`` 离散范数：``Σ|ρ - ρ_exact| / n``。"""
    return float(np.sum(np.abs(rho - _exact_rho(x, _T_END))) / x.size)


def _error(tmp_path: Path, nx: int, recon: str, limiter: str | None) -> float:
    x, rho = _run(_build_case(tmp_path, nx, recon, limiter))
    return _l1(x, rho)


@pytest.mark.slow
def test_muscl_beats_first_order(tmp_path: Path) -> None:
    """**阻塞门禁**：二阶重构的误差必须显著小于一阶。

    断的是**误差比**而不是观测阶：``nx=80→160`` 落在渐近区之前，单段阶数波动大
    （实测 ``first 0.63→0.74``、``muscl 1.54→1.55``），写 ``p > 1.5`` 容易 flaky；
    而两格式的误差比很稳（``nx=160`` 处约 7.8），断 ``> 3`` 既有区分力又不误报。

    若有人改坏重构（斜率算错、limiter 失效、面状态装反），比值会塌到 1 附近。
    """
    e_first = _error(tmp_path, 160, "first_order", None)
    e_minmod = _error(tmp_path, 160, "muscl", "minmod")

    assert e_first > 0.0 and e_minmod > 0.0
    ratio = e_first / e_minmod
    assert ratio > 3.0, (
        f"muscl 相对 first_order 的误差优势只有 {ratio:.2f}×（期望 > 3）"
        f"：e_first={e_first:.4e}, e_muscl={e_minmod:.4e}。"
        "多半是重构/限制器路径出了问题，而不是测量噪声。"
    )


def test_muscl_error_decreases_under_refinement(tmp_path: Path) -> None:
    """**阻塞门禁**：加密一倍，误差必须下降（排除「误差不收敛」的实现错误）。"""
    e80 = _error(tmp_path, 80, "muscl", "van_leer")
    e160 = _error(tmp_path, 160, "muscl", "van_leer")
    assert e160 < e80, f"加密后误差未下降：e(80)={e80:.4e}, e(160)={e160:.4e}"


@pytest.mark.slow
def test_observed_order_matches_scheme(tmp_path: Path) -> None:
    """**非阻塞（CI ``slow`` job）**：报实测收敛阶，验证一阶→1、二阶→2。

    与上面两条的区别：这里跑满 5 档网格并**测量阶数**，输出可核对数值。
    标 ``slow`` 是因为总量约 40 秒，不值得挡每个 PR；但它是唯一能发现
    「格式悄悄降阶」的信号（误差比测试只能发现塌到一阶）。
    """
    grids = (40, 80, 160, 320, 640)
    cases = {
        "first_order": ("first_order", None),
        "muscl+minmod": ("muscl", "minmod"),
        "muscl+van_leer": ("muscl", "van_leer"),
    }

    measured: dict[str, list[float]] = {}
    for name, (recon, limiter) in cases.items():
        measured[name] = [_error(tmp_path, nx, recon, limiter) for nx in grids]

    # 最后一段（320→640）最接近渐近区，用它判阶。
    orders = {
        name: math.log(errs[-2] / errs[-1]) / math.log(2.0) for name, errs in measured.items()
    }

    for name, errs in measured.items():
        print(f"{name:16s} " + "  ".join(f"{e:.4e}" for e in errs) + f"   p={orders[name]:.3f}")

    # 一阶：观测阶应在 1 附近（实测 0.91）。
    assert 0.7 < orders["first_order"] < 1.3, (
        f"first_order 观测阶 {orders['first_order']:.3f} 偏离 1"
    )
    # 二阶：必须明显高于一阶（实测 1.79 / 1.74；受限制器极值退化影响，不到 2）。
    for name in ("muscl+minmod", "muscl+van_leer"):
        assert orders[name] > 1.5, f"{name} 观测阶 {orders[name]:.3f} 未明显优于一阶"
