"""隐式后向 Euler 伪时间推进（`scheme="euler"`，ADR 0005 §8–§9）。

测的是「接进 `integrate()` 之后」的行为，而不是 LU-SGS 内部（那部分在
`tests/test_lusgs.py`）。

**注意残差不是单调下降的**：全透射边界 + 局部扰动会先产生声波瞬变，头几步 ``||R||``
可能上升（显式 `rk4` 也一样，实测 5.13e-1 → 8.4e-1）。所以判据一律用「跑到给定步数后
的残差」，不用「每一步都变小」。

**这个文件抓到过一处真 bug**：初版把方程写成 ``(I/Δτ + J)ΔU = -R``，而向后 Euler 的
正确形式是 ``(I/Δτ - J)ΔU = R``。两者在 ``Δτ→∞`` 时一致，``Δτ→0`` 时符号相反（前者
退化成 ``U - ΔτR``，倒着走），表现为残差单调上升但不报错。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time.integrate import IntegrateOptions, IntegrationReport, integrate

_GAMMA = 1.4

#: 实测（f64，36 单元，600 步）：cfl=5 收敛到 4.2e-7，cfl=50 到 2.0e-8。
#: 阈值取 1e-5，留两个量级余量，避免测试对迭代细节过敏。
_CONVERGED = 1.0e-5


def _perturbed() -> tuple[StructuredMesh, Conserved]:
    """均匀流 + 一个单元扰动：稳态解是均匀流，长时间后残差应趋于 0。"""
    mesh = build_structured((6, 6), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    n = len(mesh.cells)
    rho = [1.0] * n
    p = [1.0] * n
    vel = [[1.0, 0.0, 0.0] for _ in range(n)]
    rho[7] = 1.2
    p[7] = 1.1
    prim = Primitive(
        rho=DEFAULT_RUNTIME.tensor(rho),
        vel=DEFAULT_RUNTIME.tensor(vel),
        p=DEFAULT_RUNTIME.tensor(p),
        T=DEFAULT_RUNTIME.tensor([pi / ri for ri, pi in zip(rho, p, strict=True)]),
    )
    return mesh, IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)


def _run(
    mesh: StructuredMesh, state: Conserved, **kwargs: object
) -> tuple[Conserved, IntegrationReport]:
    defaults: dict[str, object] = {
        "gamma": _GAMMA,
        "cfl": 5.0,
        "t_end": 1.0e9,
        "max_steps": 600,
        "scheme": "euler",
        # 这些用例量的是**给定 CFL 下**步进器的收敛性，所以关掉 CFL 爬坡
        # （默认 0.01→10/1000 步会让「cfl=50 也能 600 步收敛」这类断言失真）。
        "cfl_ramp_steps": 0,
    }
    defaults.update(kwargs)
    options = IntegrateOptions(**defaults)  # type: ignore[arg-type]
    return integrate(state, mesh.faces, options, mesh=mesh)


@pytest.mark.slow
@pytest.mark.parametrize("cfl", [1.0, 5.0, 20.0, 50.0])
def test_implicit_converges_at_several_cfl(cfl: float) -> None:
    """各档伪时间 CFL 都必须把残差压到 1e-5 以下。

    这一条是符号约定的总闸：``(I/Δτ + J)ΔU = -R`` 的错版在任何 CFL 下都不收敛。
    """
    mesh, state = _perturbed()
    _, report = _run(mesh, state, cfl=cfl)

    assert report.steps == 600
    assert report.residual_rms < _CONVERGED, (
        f"cfl={cfl} 未收敛：{report.history[0][1]:.3e} → {report.residual_rms:.3e}"
    )


@pytest.mark.slow
def test_implicit_accepts_cfl_above_explicit_limit() -> None:
    """隐式不受显式稳定界约束：cfl=20 必须能跑，而显式 euler 上限仍是 1。"""
    mesh, state = _perturbed()
    _, report = _run(mesh, state, cfl=20.0)
    assert report.steps == 600

    from pycfd.solver.time.cfl import IMPLICIT_MAX_CFL, SCHEME_MAX_CFL

    assert SCHEME_MAX_CFL["euler"] == 1.0, "显式 euler 的稳定界不该被隐式放开"
    assert SCHEME_MAX_CFL["euler"] < IMPLICIT_MAX_CFL


@pytest.mark.slow
def test_pseudo_cfl_overrides_cfl() -> None:
    """``pseudo_cfl`` 给出时应取代 ``cfl``，而不是叠加。"""
    mesh, state = _perturbed()
    _, report_a = _run(mesh, state, cfl=5.0, pseudo_cfl=20.0)
    _, report_b = _run(mesh, state, cfl=20.0)
    assert report_a.residual_rms == pytest.approx(report_b.residual_rms, rel=1e-12)


def test_jacobian_every_must_be_positive() -> None:
    """0 或负数要在推进前报错，不能静默退回每步重建。"""
    mesh, state = _perturbed()
    with pytest.raises(ValueError, match="jacobian_every"):
        _run(mesh, state, jacobian_every=0)


def test_frozen_jacobian_still_converges() -> None:
    """``jacobian_every=50``（冻结 Jacobian）仍应收敛。

    冻结只影响收敛**速率**，不影响方向的正确性 —— 若方向错了，残差会一直升。
    """
    mesh, state = _perturbed()
    _, report = _run(mesh, state, jacobian_every=50)
    assert report.residual_rms < _CONVERGED, f"冻结 Jacobian 后不收敛：{report.residual_rms:.3e}"


def test_explicit_path_unaffected_by_new_fields() -> None:
    """新字段只对隐式生效：显式 rk4 在两种写法下必须逐位一致。"""
    mesh, state = _perturbed()
    base = IntegrateOptions(gamma=_GAMMA, cfl=0.4, t_end=1.0e9, max_steps=5, scheme="rk4")
    with_new = IntegrateOptions(
        gamma=_GAMMA,
        cfl=0.4,
        t_end=1.0e9,
        max_steps=5,
        scheme="rk4",
        pseudo_cfl=99.0,
        jacobian_every=7,
    )
    a, _ = integrate(state, mesh.faces, base, mesh=mesh)
    b, _ = integrate(state, mesh.faces, with_new, mesh=mesh)
    assert torch.equal(a.q, b.q), "显式路径被新字段影响了"
