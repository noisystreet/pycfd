"""保正相关的两层：通量的 HLLC→HLLE fallback，与 ``cfl_dt`` 的非物理状态防御。

背景（`docs/theory/unstructured_fvm.md` §8）：二阶 MUSCL 在 `forestage` 上 t ≈ 0.017
失稳。诊断出两条独立的缺口，这里各钉一条测试：

1. **通量层**：HLLC 不保证星区压力为正。二阶重构把面状态推向强膨胀时，``p*`` 可能变负，
   通量随之失去正性。修法是逐面判定后改走 HLLE（对 Euler 严格保正）。
2. **步长层**：``cfl_dt`` 用 ``sqrt(γp/ρ)`` 算声速；``p < 0`` 时它变成 nan，谱半径被污染，
   dt 静默塌缩到与单元体积同量级（实测 1.6e-6）—— 表现为「还在跑但时间不推进」。
   现在改成 fail fast。
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.solver.eos import IdealGas
from pycfd.solver.flux.hllc import hllc_flux
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time.cfl import cfl_dt

_GAMMA = 1.4


def _t(values: list[float] | list[list[float]]) -> torch.Tensor:
    return DEFAULT_RUNTIME.tensor(values)


def _hlle_reference(
    q_left: torch.Tensor,
    q_right: torch.Tensor,
    normal: torch.Tensor,
    area: torch.Tensor,
    gamma: float,
) -> torch.Tensor:
    """独立实现的 HLLE 通量（Davis 波速），用作 fallback 的参照。

    刻意不复用被测模块的内部函数：参照实现与被测实现共享代码时，两者一起错就测不出来。
    """

    def side(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rho = q[:, 0]
        vel = q[:, 1:4] / rho.unsqueeze(-1)
        kinetic = 0.5 * rho * (vel * vel).sum(dim=-1)
        p = (gamma - 1.0) * (q[:, 4] - kinetic)
        un = (vel * normal).sum(dim=-1)
        a = torch.sqrt(gamma * p / rho)
        return vel, p, un, a

    vel_l, p_l, un_l, a_l = side(q_left)
    vel_r, p_r, un_r, a_r = side(q_right)
    s_l = torch.minimum(un_l - a_l, un_r - a_r)
    s_r = torch.maximum(un_l + a_l, un_r + a_r)

    def physical(
        vel: torch.Tensor, p: torch.Tensor, un: torch.Tensor, q: torch.Tensor
    ) -> torch.Tensor:
        mass = q[:, 0] * un
        momentum = q[:, 0].unsqueeze(-1) * un.unsqueeze(-1) * vel + p.unsqueeze(-1) * normal
        energy = (q[:, 4] + p) * un
        return torch.cat([mass.unsqueeze(-1), momentum, energy.unsqueeze(-1)], dim=1)

    flux_l = physical(vel_l, p_l, un_l, q_left)
    flux_r = physical(vel_r, p_r, un_r, q_right)
    hlle = (
        flux_l * s_r.unsqueeze(-1)
        - flux_r * s_l.unsqueeze(-1)
        + (s_l * s_r).unsqueeze(-1) * (q_right - q_left)
    ) / (s_r - s_l).unsqueeze(-1)
    return hlle * area.unsqueeze(-1)


#: 强膨胀面：左侧稠密静止（ρ=1, p=1），右侧稀疏且高速外流（ρ=0.1, u=10, p=1e-3）。
#: 两侧**都是物理状态**（右侧 E = p/(γ-1) + ½ρu² = 5.0025），但 HLLC 的星区压力算出来
#: 是 p* = -0.106 —— 这正是不保正的具体体现。数值由 2026-11-29 的扫描确定。
_EXPANSION_LEFT = [1.0, 0.0, 0.0, 0.0, 2.5]
_EXPANSION_RIGHT = [0.1, 1.0, 0.0, 0.0, 5.0025]


def test_hllc_falls_back_to_hlle_on_strong_expansion() -> None:
    """星区压力非正的面必须走 HLLE，且与该参照实现一致。"""
    normal = _t([[1.0, 0.0, 0.0]])
    area = _t([1.0])
    q_left = _t([_EXPANSION_LEFT])
    q_right = _t([_EXPANSION_RIGHT])

    flux = hllc_flux(q_left, q_right, normal, area, gamma=_GAMMA)
    expected = _hlle_reference(q_left, q_right, normal, area, _GAMMA)

    assert bool(torch.isfinite(flux).all()), "强膨胀面不能给出 nan/inf"
    assert torch.allclose(flux, expected, rtol=1e-12, atol=1e-14)


def test_hllc_keeps_contact_resolution_on_benign_face() -> None:
    """正常面上**不**回退 —— 否则会白白抹厚接触间断（Sod 的接触面分辨率靠这里）。"""
    normal = _t([[1.0, 0.0, 0.0]])
    area = _t([1.0])
    q_left = _t([[1.0, 0.0, 0.0, 0.0, 2.5]])
    q_right = _t([[0.125, 0.0, 0.0, 0.0, 0.25]])

    flux = hllc_flux(q_left, q_right, normal, area, gamma=_GAMMA)
    hlle = _hlle_reference(q_left, q_right, normal, area, _GAMMA)

    # Sod 初值上 HLLC 与 HLLE 的差别必须可测（否则「没回退」这条断言无意义）。
    assert not torch.allclose(flux, hlle, rtol=1e-6)
    assert bool(torch.isfinite(flux).all())


def _uniform_conserved(n_cells: int, volume: torch.Tensor) -> Conserved:
    prim = Primitive(
        rho=_t([1.0] * n_cells),
        vel=_t([[0.0, 0.0, 0.0] for _ in range(n_cells)]),
        p=_t([1.0] * n_cells),
        T=_t([1.0] * n_cells),
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, volume)


def test_cfl_dt_rejects_nonpositive_pressure() -> None:
    """推进前发现负压必须立刻报错，而不是让 dt 静默塌缩。

    这条对应实测现象：负压出现后 ``sqrt(γp/ρ)`` 变 nan，谱半径被污染，dt 从 ~5e-4
    掉到 1.6e-6，「还在跑但时间不再推进」。报错信息要能定位到单元与数值。
    """
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform_conserved(len(mesh.cells), mesh.cells.volume)
    broken = conserved.q.clone()
    broken[2, 4] = -1.0  # 该单元 E 变负 → p < 0

    with pytest.raises(ValueError, match="非正压力") as excinfo:
        cfl_dt(replace(conserved, q=broken), mesh.faces, gamma=_GAMMA, cfl=0.5)

    message = str(excinfo.value)
    assert "单元 2" in message
    assert "p =" in message


def test_cfl_dt_accepts_physical_state() -> None:
    """健康状态照常返回正值步长（防止上面那条把正常路径也拦掉）。"""
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _uniform_conserved(len(mesh.cells), mesh.cells.volume)

    dt = cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.5)

    assert 0.0 < dt < 1.0
