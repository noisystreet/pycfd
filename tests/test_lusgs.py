"""块 LU-SGS 的正确性（`solver/linalg/lusgs.py`）。

**为什么用「串行参考实现」对账，而不是对精确解**：LU-SGS 是 ``A = D+L+U`` 的近似分解，
``(D+L)D^{-1}(D+U) = A + L D^{-1} U``，**对任何非平凡矩阵都不精确**。所以「与精确解
一致」不能当判据。可判的是**实现是否忠实于该分解**——于是这里写一份逐单元循环的
串行参考（`_serial_lusgs`，与向量化实现完全独立），两者必须在 1e-10 内相等。
它能同时验证：块符号、`1/V` 放哪一侧、层的扫描方向、`b = -R`。
"""

from __future__ import annotations

import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.assemble import assemble
from pycfd.solver.jacobian import build as build_jacobian
from pycfd.solver.linalg.lusgs import BlockLusgs, build_plan
from pycfd.solver.state import Conserved

GAMMA = 1.4


def chain(n_cells: int, dtype: torch.dtype = torch.float64) -> tuple[Faces, torch.Tensor]:
    """1D 单元链，体积非均匀（暴露 `1/V` 放错侧的错误）。"""
    owner = torch.cat([torch.arange(n_cells - 1), torch.tensor([0, n_cells - 1])])
    neighbor = torch.cat([torch.arange(1, n_cells), torch.full((2,), -1, dtype=torch.int64)])
    n_faces = owner.numel()
    normal = torch.zeros(n_faces, 3, dtype=dtype)
    normal[:, 0] = 1.0
    faces = Faces(
        owner=owner,
        neighbor=neighbor,
        area=torch.ones(n_faces, dtype=dtype),
        normal=normal,
        center=torch.zeros(n_faces, 3, dtype=dtype),
        is_boundary=neighbor == -1,
    )
    return faces, torch.linspace(0.5, 1.5, n_cells, dtype=dtype)


def triangle_fan(dtype: torch.dtype = torch.float64) -> tuple[Faces, torch.Tensor]:
    """三个单元两两相邻（K3）：必然产生 1 条并列面。"""
    owner = torch.tensor([0, 1, 0], dtype=torch.int64)
    neighbor = torch.tensor([1, 2, 2], dtype=torch.int64)
    normal = torch.zeros(3, 3, dtype=dtype)
    normal[:, 0] = 1.0
    faces = Faces(
        owner=owner,
        neighbor=neighbor,
        area=torch.ones(3, dtype=dtype),
        normal=normal,
        center=torch.zeros(3, 3, dtype=dtype),
        is_boundary=torch.zeros(3, dtype=torch.bool),
    )
    return faces, torch.ones(3, dtype=dtype)


def _state(n_cells: int, volume: torch.Tensor) -> Conserved:
    torch.manual_seed(3)
    q = torch.tensor([1.0, 0.5, 0.0, 0.0, 2.5], dtype=volume.dtype).repeat(n_cells, 1)
    q += 0.05 * torch.randn(n_cells, 5, dtype=volume.dtype)
    q[:, 0] = q[:, 0].abs() + 0.5
    return Conserved(q=q, volume=volume)


def _serial_lusgs(
    dense: torch.Tensor, diag: torch.Tensor, b: torch.Tensor, levels: list[int]
) -> torch.Tensor:
    """逐单元循环的参考实现（只用于 n 很小的情况）。

    Args:
        dense: ``(5n, 5n)`` 完整 Jacobian ``∂R/∂U``。
        diag: ``(n,5,5)`` 块对角（含伪时间项）。
        b: ``(n,5)`` 右端 ``-R``。
        levels: 每个单元的层号。

    Returns:
        ``(n,5)``。
    """
    n = diag.shape[0]
    order = sorted(range(n), key=lambda i: (levels[i], i))
    dense = dense.clone()

    def block(i: int, j: int) -> torch.Tensor:
        return dense[i * 5 : (i + 1) * 5, j * 5 : (j + 1) * 5]

    star = torch.zeros_like(b)
    for pos, i in enumerate(order):
        acc = b[i].clone()
        for j in order[:pos]:
            acc -= block(i, j) @ star[j]
        star[i] = torch.linalg.solve(diag[i], acc)

    out = torch.zeros_like(b)
    for pos in range(len(order) - 1, -1, -1):
        i = order[pos]
        acc = diag[i] @ star[i]
        for j in order[pos + 1 :]:
            acc -= block(i, j) @ out[j]
        out[i] = torch.linalg.solve(diag[i], acc)
    return out


def _run(n_cells: int, dt_value: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)
    jac = build_jacobian(state, faces, gamma=GAMMA)
    residual = assemble(state, faces, gamma=GAMMA)

    def residual_flat(qflat: torch.Tensor) -> torch.Tensor:
        inner = Conserved(q=qflat.reshape(n_cells, 5), volume=volume)
        return assemble(inner, faces, gamma=GAMMA).dudt.reshape(-1)

    dense = torch.func.jacrev(residual_flat)(state.q.reshape(-1))

    dt = torch.full((n_cells,), dt_value, dtype=volume.dtype)
    eye = torch.eye(5, dtype=volume.dtype)
    d = jac.diag + eye.unsqueeze(0) / dt.unsqueeze(1).unsqueeze(2)

    plan = build_plan(faces, volume)
    solver = BlockLusgs(faces=faces, plan=plan, volume=volume, n_cells=n_cells)
    got = solver.solve(jac, residual, dt)
    want = _serial_lusgs(dense, d, -residual.dudt, plan.levels.tolist())
    return got, want, plan.levels


def test_vectorized_matches_serial_reference() -> None:
    """核心用例：向量化分层实现 == 逐单元串行参考。

    ``dt`` 取两种量级：伪时间项极弱（J 主导）与极强（D 主导），
    两者都会走到不同的数值分支。
    """
    for n_cells in (2, 4, 7):
        for dt_value in (1.0e-3, 1.0e3):
            got, want, _ = _run(n_cells, dt_value)
            torch.testing.assert_close(got, want, rtol=1e-10, atol=1e-13)


def test_tiny_dt_reduces_to_diagonal_inverse() -> None:
    """``dt → 0`` 时 ``D ≈ I/dt``，解退化到 ``ΔU ≈ dt·b``（与邻块无关）。

    这条把 ``b = -R`` 与 ``D^{-1}`` 的耦合单独钉住：符号反了会只差一个负号，
    而上面的对账用例与参考实现共用同一约定，抓不到。
    """
    n_cells = 4
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)
    jac = build_jacobian(state, faces, gamma=GAMMA)
    residual = assemble(state, faces, gamma=GAMMA)
    dt = torch.full((n_cells,), 1.0e-14, dtype=volume.dtype)

    plan = build_plan(faces, volume)
    solver = BlockLusgs(faces=faces, plan=plan, volume=volume, n_cells=n_cells)
    got = solver.solve(jac, residual, dt)

    want = dt.unsqueeze(1) * (-residual.dudt)
    torch.testing.assert_close(got, want, rtol=1e-6, atol=0.0)


def test_plan_uses_every_face_in_both_sweeps() -> None:
    """每条内部面都要在**前扫与后扫各出现一次**（L 与 U 都遍历全部面）。

    容易写错成「两个方向分摊面集」，那样每步只累加一半耦合，收敛率会静默变差。
    """
    n_cells = 9
    faces, volume = chain(n_cells)
    plan = build_plan(faces, volume)

    expected = list(range(faces.n_interior))
    forward_faces = [f for group in plan.forward for f in group.faces.tolist()]
    backward_faces = [f for group in plan.backward for f in group.faces.tolist()]

    assert sorted(forward_faces) == expected
    assert sorted(backward_faces) == expected
    assert plan.n_ties == 0


def test_ties_are_reported_not_dropped() -> None:
    """K3 邻接图含 3 环 ⇒ 必有并列面，且求解仍给出有限值。"""
    faces, volume = triangle_fan()
    n_cells = 3
    state = _state(n_cells, volume)
    jac = build_jacobian(state, faces, gamma=GAMMA)
    residual = assemble(state, faces, gamma=GAMMA)
    dt = torch.ones(n_cells, dtype=volume.dtype)

    plan = build_plan(faces, volume)
    assert plan.n_ties == 1, "K3 应恰有 1 条并列面"

    solver = BlockLusgs(faces=faces, plan=plan, volume=volume, n_cells=n_cells)
    out = solver.solve(jac, residual, dt)
    assert torch.isfinite(out).all()
