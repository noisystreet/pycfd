"""局部时间步长（local time stepping）的不变量。

局部时间步长让每个单元按自己的 ``V_i / Σ(|u·n|+a)_f A_f`` 走步，用于**稳态**加速。
它引入两个必须守住的性质：

1. ``cfl_dt_per_cell(...).min()`` 必须**逐位等于** ``cfl_dt(...)`` —— 后者是前者的
   标量口径，两条路径不能给出不同的「全场最小步长」，否则 CFL 门禁与实际推进脱节；
2. **当所有单元的 ``dt`` 相同时，张量 ``dt`` 与标量 ``dt`` 的推进必须逐位相同** ——
   这是「向量化没有改变 RK 格式」的证据。均匀网格 + 均匀流恰好满足这个前提。

第 2 条是本次改动最容易被写错的地方：``dt`` 为 ``(n_cells,)`` 时要变成 ``(n_cells,1)``
才能广播到 ``(n_cells,5)``；若漏了 ``unsqueeze``，要么静默广播错维、要么直接报错。
"""

from __future__ import annotations

import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.eos import IdealGas
from pycfd.solver.operator import ExplicitOperator
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time import cfl_dt
from pycfd.solver.time.cfl import cfl_dt_per_cell
from pycfd.solver.time.rk4 import rk4_step
from pycfd.solver.time.ssp_rk3 import ssp_rk3_step

_GAMMA = 1.4


def _setup() -> tuple[StructuredMesh, Conserved]:
    """**均匀**网格 + **均匀**流：此时全场 ``dt_i`` 相同，可用于验证张量路径。"""
    mesh = build_structured((6, 6), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    n = len(mesh.cells)
    prim = Primitive(
        rho=DEFAULT_RUNTIME.tensor([1.0] * n),
        vel=DEFAULT_RUNTIME.tensor([[1.0, 0.0, 0.0] for _ in range(n)]),
        p=DEFAULT_RUNTIME.tensor([1.0] * n),
        T=DEFAULT_RUNTIME.tensor([1.0] * n),
    )
    return mesh, IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)


def test_per_cell_min_equals_scalar_dt() -> None:
    """``cfl_dt_per_cell(...).min()`` 必须逐位等于 ``cfl_dt(...)``。

    两条路径若给出不同的「全场最小步长」，CFL 门禁与真实推进就脱节了 ——
    而那种脱节只在细网格上通过「某步突然发散」暴露。
    """
    mesh, conserved = _setup()

    scalar = cfl_dt(conserved, mesh.faces, gamma=_GAMMA, cfl=0.4)
    per_cell = cfl_dt_per_cell(conserved, mesh.faces, gamma=_GAMMA, cfl=0.4)

    assert per_cell.shape == (len(mesh.cells),)
    assert torch.equal(per_cell.min(), torch.tensor(scalar, dtype=per_cell.dtype)), (
        f"标量 {scalar!r} 与逐单元最小值 {float(per_cell.min())!r} 不一致"
    )


def test_uniform_dt_tensor_matches_scalar_exactly() -> None:
    """全场同值时，张量 ``dt`` 与标量 ``dt`` 的推进必须逐位相同。

    这直接验证 ``_as_column`` 的 ``unsqueeze(-1)`` 没把广播搞错 —— 若维度错了，
    要么结果完全不同，要么直接抛广播错误。
    """
    mesh, conserved = _setup()
    op = ExplicitOperator(faces=mesh.faces, gamma=_GAMMA)
    dt = 0.01

    scalar_state, scalar_k1 = rk4_step(conserved, op, dt=dt)
    tensor_dt = torch.full((len(mesh.cells),), dt, dtype=conserved.q.dtype)
    tensor_state, tensor_k1 = rk4_step(conserved, op, dt=tensor_dt)

    assert torch.equal(scalar_state.q, tensor_state.q), "RK4：张量 dt 与标量 dt 结果不同"
    assert torch.equal(scalar_k1.dudt, tensor_k1.dudt)

    s3_state, _ = ssp_rk3_step(conserved, op, dt=dt)
    t3_state, _ = ssp_rk3_step(conserved, op, dt=tensor_dt)
    assert torch.equal(s3_state.q, t3_state.q), "SSP-RK3：张量 dt 与标量 dt 结果不同"


def test_negative_dt_tensor_is_rejected() -> None:
    """任一分量为负即拒绝（张量路径也要有 ``dt >= 0`` 的守卫）。"""
    mesh, conserved = _setup()
    op = ExplicitOperator(faces=mesh.faces, gamma=_GAMMA)
    bad = torch.full((len(mesh.cells),), 0.01, dtype=conserved.q.dtype)
    bad[3] = -1e-6

    for step in (rk4_step, ssp_rk3_step):
        try:
            step(conserved, op, dt=bad)
        except ValueError:
            continue
        raise AssertionError(f"{step.__name__} 接受了含负分量的 dt")
