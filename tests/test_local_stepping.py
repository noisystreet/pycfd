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
from pycfd.solver.time.integrate import IntegrateOptions, integrate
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


def _nonuniform_flow(mesh: StructuredMesh) -> Conserved:
    """``u = 1 + x`` 的剪切流：残差非零，且逐单元 ``dt`` 互不相同。

    均匀流在均匀网格上残差恒为 0，LTS 与全局步长会给出一模一样的末态，
    那样的对照测不出任何东西。
    """
    n = len(mesh.cells)
    ones = DEFAULT_RUNTIME.tensor([1.0] * n)
    x = mesh.cells.center[:, 0]
    prim = Primitive(
        rho=ones,
        vel=torch.stack([1.0 + x, torch.zeros_like(x), torch.zeros_like(x)], dim=-1),
        p=ones,
        T=ones,
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)


def test_per_cell_dt_is_not_uniform_on_structured_mesh() -> None:
    """前提检查：这张网格的逐单元 ``dt`` 确实不同（否则下一条测试无意义）。"""
    mesh, _ = _setup()
    dt = cfl_dt_per_cell(_nonuniform_flow(mesh), mesh.faces, gamma=_GAMMA, cfl=0.4)

    assert float(dt.max()) > float(dt.min()) * 1.001, "逐单元 dt 几乎相同，无法区分两条路径"


def test_integrate_local_stepping_changes_state() -> None:
    """``integrate`` 的 LTS 分支必须真的改变推进结果。

    接线（``cli`` → ``IntegrateOptions``）由 ``test_cli.py`` 负责；这里守住
    「``local_stepping=True`` 确实走了逐单元 ``dt``」—— 若 ``_step_sizes`` 里的分支
    被改成永远返回标量，端到端仍然「能跑」，只是加速消失。
    """
    mesh, _ = _setup()
    conserved = _nonuniform_flow(mesh)
    base: dict[str, object] = {
        "gamma": _GAMMA,
        "cfl": 0.4,
        "t_end": 10.0,
        "max_steps": 5,
        "residual_tol": None,
        "scheme": "rk4",
    }

    global_state, global_report = integrate(
        conserved,
        mesh.faces,
        IntegrateOptions(**base, local_stepping=False),  # type: ignore[arg-type]
        mesh=mesh,
    )
    lts_state, lts_report = integrate(
        conserved,
        mesh.faces,
        IntegrateOptions(**base, local_stepping=True),  # type: ignore[arg-type]
        mesh=mesh,
    )

    assert global_report.steps == lts_report.steps == 5
    assert not torch.equal(global_state.q, lts_state.q), "LTS 与全局步长末态相同 —— 分支没生效"
    # ``report.time`` 两条路径**不可横向比较**：dt_i 依赖状态，两条轨迹不同，
    # 各自的「最慢单元」也就不同（实测 LTS 侧略大）。要比较速度只能比
    # 「到同一残差的步数 × 每步墙钟」，不能比 time。
