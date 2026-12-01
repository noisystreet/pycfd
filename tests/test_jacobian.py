"""块 Jacobian 与残差装配的一致性（`solver/jacobian.py`）。

这是 M3 的**验收判据**（`docs/ARCHITECTURE.md` §8：「jacrev vs 解析 Jacobian 自校验
通过」）。做法是把散射出来的块用 :func:`pycfd.solver.jacobian.apply` 做一次 matvec，
与「对整残差做 ``jacrev`` 得到的稠密 Jacobian」相乘的结果逐项比对。

为什么必须比对**乘完的结果**而不是比对块本身：块里的**符号**与**除体积的位置**各自
都可能错，两者还能互相抵消一半 —— 只有 matvec 才把 owner/neighbor 两侧、体积比、
``R = -acc/V`` 这三处一次性串起来。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.assemble import assemble
from pycfd.solver.jacobian import apply, build
from pycfd.solver.state import Conserved

GAMMA = 1.4


def chain(n_cells: int, dtype: torch.dtype = torch.float64) -> tuple[Faces, torch.Tensor]:
    """1D 单元链 + 体积，体积取非均匀值以暴露「体积除错地方」这类错误。"""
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
    # 非均匀体积：若 apply 把 /V 放错侧，这一项立刻暴露。
    volume = torch.linspace(0.5, 1.5, n_cells, dtype=dtype)
    return faces, volume


def _state(n_cells: int, volume: torch.Tensor) -> Conserved:
    torch.manual_seed(7)
    q = torch.tensor([1.0, 0.5, 0.0, 0.0, 2.5], dtype=volume.dtype).repeat(n_cells, 1)
    q += 0.02 * torch.randn(n_cells, 5, dtype=volume.dtype)
    q[:, 0] = q[:, 0].abs() + 0.5
    return Conserved(q=q, volume=volume)


def test_apply_matches_dense_jacrev() -> None:
    n_cells = 6
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)
    jac = build(state, faces, gamma=GAMMA)

    def residual_flat(qflat: torch.Tensor) -> torch.Tensor:
        inner = Conserved(q=qflat.reshape(n_cells, 5), volume=volume)
        return assemble(inner, faces, gamma=GAMMA).dudt.reshape(-1)

    dense = torch.func.jacrev(residual_flat)(state.q.reshape(-1))

    torch.manual_seed(11)
    for _ in range(3):
        delta = torch.randn(n_cells, 5, dtype=volume.dtype)
        got = apply(jac, delta, faces, volume).reshape(-1)
        want = dense @ delta.reshape(-1)
        torch.testing.assert_close(got, want, rtol=1e-8, atol=1e-12)


def test_diag_equals_dense_diagonal_blocks() -> None:
    n_cells = 5
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)
    jac = build(state, faces, gamma=GAMMA)

    def residual_flat(qflat: torch.Tensor) -> torch.Tensor:
        inner = Conserved(q=qflat.reshape(n_cells, 5), volume=volume)
        return assemble(inner, faces, gamma=GAMMA).dudt.reshape(-1)

    dense = torch.func.jacrev(residual_flat)(state.q.reshape(-1))
    for cell in range(n_cells):
        want = dense[cell * 5 : (cell + 1) * 5, cell * 5 : (cell + 1) * 5]
        torch.testing.assert_close(jac.diag[cell], want, rtol=1e-8, atol=1e-12)


def test_build_rejects_wrong_block_shape() -> None:
    """块形状错了要在构造期炸，而不是在 LU-SGS 里变成静默错位。"""
    from pycfd.solver.jacobian import BlockJacobian

    good = torch.zeros(3, 5, 5, dtype=torch.float64)
    with pytest.raises(ValueError, match="5, 5"):
        BlockJacobian(
            diag=good,
            left=good,
            right=good,
            boundary_owner=torch.zeros(2, 5, 4, dtype=torch.float64),
        )


def test_viscous_stiffness_is_positive_and_scales_with_inverse_reynolds() -> None:
    """粘性刚度的两条不变量：**非负**、且与 ``1/Re`` 成正比。

    这是加进块对角的那个标量（Blazek 6.19/6.51 的谱半径近似）。符号在 ``diag`` 里
    要取负，所以这个函数的返回值必须是**正的量级** —— 若它自己带了负号，就会在
    ``diag -= s`` 处翻成正的，把阻尼变成反阻尼（实测表现为大 CFL 立刻发散）。
    """
    from pycfd.solver.jacobian import _viscous_stiffness
    from pycfd.solver.viscous import ViscousModel

    n_cells = 6
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)

    def stiffness(reynolds: float) -> torch.Tensor:
        model = ViscousModel(reynolds=reynolds, prandtl=0.72, gamma=GAMMA)
        return _viscous_stiffness(state, faces, model=model, gamma=GAMMA)

    slow = stiffness(100.0)
    fast = stiffness(200.0)

    assert slow.shape == (n_cells,)
    assert bool((slow > 0.0).all()), "粘性刚度必须为正量级（符号由 diag -= 负责）"
    torch.testing.assert_close(slow, 2.0 * fast, rtol=1e-12, atol=0.0)
