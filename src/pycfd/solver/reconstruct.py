"""MUSCL 面状态重构（Toro ch. 13）。

一阶格式直接把单元平均值当界面值用。MUSCL 先在单元内构造受限线性分布，再在界面处
取左右极限：

.. math::

    u_{i+1/2}^{L} = u_i + \\tfrac12 \\phi_i \\, \\Delta_i, \\qquad
    u_{i+1/2}^{R} = u_{i+1} - \\tfrac12 \\phi_{i+1} \\Delta_{i+1}

其中 :math:`\\Delta_i` 是受限斜率（见 :mod:`pycfd.solver.limiters`）。

**必须配 SSP 时间推进**：MUSCL + 限制器保证的是「重构这一步不产生新极值」，
经典 RK4 在下一步就可能把它破坏掉。`case/parse.py` 对 `muscl` + 非 SSP 格式
有校验，`solver/time/ssp_rk3.py` 的模块文档给了理由。

实现说明：

- 单元编号是 ``i*ny*nz + j*nz + k``（**k 最快**，见 `StructuredMesh`），因此
  ``q.reshape(nx, ny, nz, nv)`` 与内存布局一致，不需要像 `postprocess` 那样重排。
- 边界单元缺一侧差分，斜率为 0，自然退化为一阶 —— 与零梯度边界是一致的。
- 面方向由法向的最大分量轴与符号确定，不依赖 ``index(i,j,k)`` 反查。
"""

from __future__ import annotations

import torch

from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces
from pycfd.solver.limiters import LimiterFn
from pycfd.solver.state import Conserved


def _grid_view(q: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    """``(n_cells, nv)`` → ``(nx, ny, nz, nv)``。

    补齐到三维：1D 视为 ``(nx,1,1)``、2D 视为 ``(nx,ny,1)``，与
    ``build_structured`` 的展开方式一致。
    """
    nx, ny, nz = (*shape, 1, 1)[:3] if len(shape) < 3 else shape
    return q.reshape(nx, ny, nz, q.shape[1])


def _axis_slopes(grid: torch.Tensor, limiter: LimiterFn) -> torch.Tensor:
    """逐轴受限斜率，形状 ``(nx, ny, nz, 3, nv)``。

    某一轴只有 1 个单元（退化方向）时该轴斜率恒为 0；边界单元缺一侧差分，
    同样得 0 —— 两者都使该处退化为一阶，这是刻意的保守选择。
    """
    slopes: list[torch.Tensor] = []
    for axis in range(3):
        count = grid.shape[axis]
        if count < 2:
            slopes.append(torch.zeros_like(grid))
            continue

        back = torch.zeros_like(grid)
        fwd = torch.zeros_like(grid)
        here = [slice(None)] * 4
        prev = [slice(None)] * 4
        nxt = [slice(None)] * 4
        here[axis] = slice(1, None)
        prev[axis] = slice(None, -1)
        nxt[axis] = slice(1, None)

        back[tuple(here)] = grid[tuple(here)] - grid[tuple(prev)]  # u_i - u_{i-1}
        fwd[tuple(prev)] = grid[tuple(nxt)] - grid[tuple(prev)]  # u_{i+1} - u_i
        slopes.append(limiter(back, fwd))
    return torch.stack(slopes, dim=3)


def muscl_face_states(
    conserved: Conserved,
    mesh: StructuredMesh,
    faces: Faces,
    *,
    limiter: LimiterFn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MUSCL 重构后的面左右状态，顺序与 ``faces`` 一致（内部面在前）。

    Args:
        conserved: 当前守恒量。
        mesh: 提供逻辑维度与单元编号顺序。
        faces: 面拓扑，须满足「内部面在前」。
        limiter: 斜率限制器（``minmod`` / ``van_leer`` / ``van_albada``）。

    Returns:
        ``(q_left, q_right)``，均为 ``(n_faces, 5)``。边界面两侧都取 owner 的值，
        与 ``assemble`` 的零梯度边界保持一致。
    """
    q = conserved.q
    n_vars = q.shape[1]
    slopes = _axis_slopes(_grid_view(q, mesh.shape), limiter).reshape(-1, 3, n_vars)

    normal = faces.normal
    axis = normal.abs().argmax(dim=1)
    sign = torch.gather(normal, 1, axis.unsqueeze(1)).squeeze(1).sign()

    n_interior = faces.n_interior
    owner = faces.owner[:n_interior]
    neighbor = faces.neighbor[:n_interior]
    axis_i = axis[:n_interior]
    sign_i = sign[:n_interior].unsqueeze(1)

    # 面法向从 owner 指向 neighbor：owner 侧的界面值沿 +sign 方向外推，
    # neighbor 侧沿 -sign 方向外推。
    left_inner = q[owner] + 0.5 * sign_i * slopes[owner, axis_i]
    right_inner = q[neighbor] - 0.5 * sign_i * slopes[neighbor, axis_i]

    boundary_owner = faces.owner[n_interior:]
    edge = q[boundary_owner]
    return (
        torch.cat([left_inner, edge]),
        torch.cat([right_inner, edge]),
    )
