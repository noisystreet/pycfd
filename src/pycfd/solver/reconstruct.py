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
from pycfd.mesh.unstructured import UnstructuredMesh
from pycfd.solver.gradient import cell_gradient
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


def _limited_psi(
    delta: torch.Tensor,
    neighbor_diff: torch.Tensor,
    cell: torch.Tensor,
    n_cells: int,
    limiter: LimiterFn,
) -> torch.Tensor:
    """每个单元的限幅因子 ``(n_cells, n_vars)``。

    记号：``delta`` 是线性外推在面法向上的增量 ``∇q_c · (x_f − x_c)``，
    ``neighbor_diff`` 是「邻单元值 − 本单元值」。两者之比

    .. math:: r_f = \\frac{q_d - q_c}{\\nabla q_c \\cdot (x_f - x_c)}

    衡量「外推会不会冲出邻单元」。r ≥ 1 表示外推到面心仍未越过邻单元值，可以放心
    取 1；r < 1 说明会越界，按限制器收紧；r < 0（面心方向与变化方向相反，即局部
    极值）三个限制器都返回 0，退化为该面的一阶。

    三个限制器都以 ``phi(r) = limiter(1, r)`` 的形式复用：``limiter(1, r)`` 恰好
    得到各自在 ``r`` 处的「限制曲线」值 —— ``minmod`` 给 ``min(1, r)``，
    ``van_leer`` 给 ``2r/(1+r)``，``van_albada`` 给 ``r(1+r)/(1+r^2)``。这样非结构
    路径与结构化路径共用同一份限制器实现，不需要第二份公式。

    逐单元取所有面上**最严**的因子（Barth–Jespersen 的做法），保证同一单元在整个
    面上用同一个因子；逐面各取一个因子会让相邻面的重构互相矛盾。
    """
    one = torch.ones_like(delta)
    degenerate = delta == 0.0
    ratio = neighbor_diff / torch.where(degenerate, one, delta)
    psi_face = limiter(one, ratio).clamp(0.0, 1.0)
    # delta 恰为 0（该方向无变化）时比值无意义：置 1 表示「这一面不额外收紧」，
    # 增量本身是 0，不会放大任何东西。
    psi_face = torch.where(degenerate, one, psi_face)

    psi = torch.ones((n_cells, delta.shape[1]), dtype=delta.dtype, device=delta.device)
    psi.scatter_reduce_(0, cell.unsqueeze(1).expand_as(psi_face), psi_face, reduce="amin")
    return psi


def muscl_face_states_unstructured(
    conserved: Conserved,
    mesh: UnstructuredMesh,
    faces: Faces,
    *,
    limiter: LimiterFn,
    gradient: str = "green_gauss",
) -> tuple[torch.Tensor, torch.Tensor]:
    """非结构网格的 MUSCL 面状态，顺序与 ``faces`` 一致（内部面在前）。

    与结构化版本的差别只在「斜率怎么来」：结构化靠逐轴差分（需要逻辑索引），
    非结构靠 Green–Gauss 梯度（只需要面几何，见 :mod:`pycfd.solver.gradient`），
    再按面方向投影出增量。限幅、边界退化、SSP 要求三者与结构化路径完全一致。

    Args:
        conserved: 当前守恒量。
        mesh: 提供单元中心与体积（面几何来自 ``faces``）。
        faces: 面拓扑，须满足「内部面在前」。
        limiter: ``minmod`` / ``van_leer`` / ``van_albada``。
        gradient: 梯度格式 ``green_gauss``（默认）或 ``lsq``，见
            :func:`pycfd.solver.gradient.cell_gradient`。

    Returns:
        ``(q_left, q_right)``，均为 ``(n_faces, 5)``。边界面两侧都取 owner 的值，
        与 ``assemble`` 的零梯度边界一致。

    Note:
        **离散极值原理只在 ``minmod`` 下严格成立**：``min(1, r)`` 使增量不超过邻单元
        差值，重构值必落在 ``[q_c, q_d]`` 内。``van_leer`` / ``van_albada`` 在
        ``r < 1`` 时给出比 ``minmod`` 更大的因子（更锐利），因此允许轻微越界。这是
        与结构化路径相同的取舍，不是非结构特有的缺陷。
    """
    q = conserved.q
    n_cells = q.shape[0]
    n_interior = faces.n_interior

    if n_interior == 0:
        edge = q[faces.owner]
        return edge, edge

    grad = cell_gradient(q, faces, mesh.cells, method=gradient)
    owner = faces.owner[:n_interior]
    neighbor = faces.neighbor[:n_interior]
    center = faces.center[:n_interior]

    # 面心相对两侧单元中心的位置向量；两个方向上都要外推到**同一个**面心。
    delta_left = (grad[owner] * (center - mesh.cells.center[owner]).unsqueeze(2)).sum(dim=1)
    delta_right = (grad[neighbor] * (center - mesh.cells.center[neighbor]).unsqueeze(2)).sum(dim=1)
    neighbor_diff = q[neighbor] - q[owner]

    psi_left = _limited_psi(delta_left, neighbor_diff, owner, n_cells, limiter)
    psi_right = _limited_psi(delta_right, -neighbor_diff, neighbor, n_cells, limiter)

    left_inner = q[owner] + psi_left[owner] * delta_left
    right_inner = q[neighbor] + psi_right[neighbor] * delta_right

    edge = q[faces.owner[n_interior:]]
    return (
        torch.cat([left_inner, edge]),
        torch.cat([right_inner, edge]),
    )
