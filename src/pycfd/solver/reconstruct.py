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


#: 正性下限。ADR 0003 已把压力/密度归一化到 O(1)，所以这里用绝对小量就够 —— 它的
#: 作用只是避开「恰好 0」带来的声速 0 与除零，不是物理真空判据。
_FLOOR = 1e-12


def _positive_scaling(state: torch.Tensor, center: torch.Tensor, gamma: float) -> torch.Tensor:
    """把 ``state`` 沿 ``center → state`` 的方向缩到密度与压力都不低于下限。

    返回 ``center + θ(state - center)``，其中 θ ∈ [0, 1] 是满足约束的**最大值**；
    θ = 1 时原样返回输入（逐位相同，不做任何算术），这样合规路径零开销、零扰动。

    约束写成二次多项式求解而不是迭代：``p ≥ 0`` 与 ``2ρE - |m|² ≥ 0`` 同号
    （``p = (γ-1)/(2ρ) · (2ρE - |m|²)``），而乘上 ``2ρ`` 之后它恰好是 θ 的**二次**
    多项式，根有闭式解。一次求根、无循环，符合 AGENTS §2.3。

    ``gamma`` 用于把压力下限折算成 ``2ρE - |m|²`` 的同一量纲：
    ``p ≥ p_floor ⟺ 2ρE - |m|² ≥ 2ρ · p_floor/(γ-1)``，右端含 ρ（随 θ 线性），
    移到左边后仍是 θ 的二次式，求根方式不变。
    """
    delta = state - center
    rho_c = center[:, 0]
    mom_c = center[:, 1:4]
    energy_c = center[:, 4]
    d_rho = delta[:, 0]
    d_mom = delta[:, 1:4]
    d_energy = delta[:, 4]

    # 压力下限折成 (2ρE - |m|²) 的余量：k = p_floor/(γ-1)，约束为 f(θ) - 2kρ(θ) ≥ 0。
    margin = _FLOOR / (gamma - 1.0)

    quad_a = 2.0 * d_rho * d_energy - (d_mom * d_mom).sum(dim=1)
    quad_b = (
        2.0 * (rho_c * d_energy + d_rho * energy_c)
        - 2.0 * (mom_c * d_mom).sum(dim=1)
        - 2.0 * margin * d_rho
    )
    quad_c = 2.0 * rho_c * energy_c - (mom_c * mom_c).sum(dim=1) - 2.0 * margin * rho_c

    discriminant = quad_b * quad_b - 4.0 * quad_a * quad_c
    sqrt_disc = torch.sqrt(torch.clamp(discriminant, min=0.0))
    safe_a = torch.where(quad_a != 0.0, quad_a, torch.ones_like(quad_a))
    root_1 = (-quad_b - sqrt_disc) / (2.0 * safe_a)
    root_2 = (-quad_b + sqrt_disc) / (2.0 * safe_a)
    lower = torch.minimum(root_1, root_2)
    upper = torch.maximum(root_1, root_2)

    # f(0) = quad_c > 0（单元平均值是物理的）。可行区从 θ=0 出发的右端：
    #   凸（a > 0）：f 在两根之外为正 → 只有 lower > 0 时才受限（θ = lower）；
    #                两根都 < 0 或 lower ≤ 0 都表示 [0, 1] 全程可行（θ = 1）。
    #   凹（a < 0）：f 在两根之内为正，且 0 必在区间内 → 右端是 upper。
    #   线性（a = 0）：只剩 b < 0 的情况。
    # 早期版本对凸情形直接取 lower，结果「两根都负」的合规状态被钳到 0、整侧被抹平 ——
    # 由 test_guard_is_identity_when_states_are_physical 抓出。
    linear = torch.where(
        quad_b < 0.0,
        quad_c / torch.where(quad_b < 0.0, -quad_b, torch.ones_like(quad_b)),
        torch.full_like(quad_b, float("inf")),
    )
    theta_pressure = torch.where(
        quad_a > 0.0,
        torch.where(lower > 0.0, lower, torch.ones_like(lower)),
        upper,
    )
    theta_pressure = torch.where(quad_a == 0.0, linear, theta_pressure)
    # 无实根且 a > 0 → 恒正，不约束（a < 0 且无实根与 f(0) > 0 矛盾，不会出现）。
    theta_pressure = torch.where(
        discriminant < 0.0, torch.ones_like(theta_pressure), theta_pressure
    )

    d_rho_negative = torch.where(d_rho < 0.0, d_rho, torch.ones_like(d_rho))
    theta_density = torch.where(
        d_rho < 0.0, (_FLOOR - rho_c) / d_rho_negative, torch.ones_like(d_rho)
    )

    theta = torch.minimum(theta_pressure, theta_density).clamp(0.0, 1.0)
    scaled = center + theta.unsqueeze(1) * delta
    return torch.where((theta < 1.0).unsqueeze(1), scaled, state)


def guard_positive_states(
    q_left: torch.Tensor,
    q_right: torch.Tensor,
    left_center: torch.Tensor,
    right_center: torch.Tensor,
    *,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把密度或压力非正的重构面状态**连续**缩到正性边界上。

    **为什么需要**：限制器保证的是**守恒量**落在相邻单元的区间内，而
    :math:`p = (\\gamma-1)(E - \\tfrac12\\rho|V|^2)` 是它们的非线性组合 —— 各自有界
    并不蕴含 ``p > 0``。梯度越准（尤其边界单元），拐角处的重构越锐，这个缺口越容易
    暴露：`forestage` 上二阶 MUSCL 在 t ≈ 0.017 就在凹角附近越界。

    **为什么是缩放而不是“退一阶”**：早期版本把越界的那一侧整体换成单元平均值（二值
    跳变），代价是越界单元的白白降阶。这里改为取最大 θ 使状态**刚好**落在正性边界上
    （Zhang–Shu 型 scaling limiter 的标量版）：越界轻微时 θ 接近 1、精度几乎不损失；
    越界严重时 θ 趋近 0、退化为单元平均值。两侧互不影响。

    Args:
        q_left / q_right: 面两侧的重构状态，``(n_faces, 5)``。
        left_center / right_center: 对应单元的块平均值，同形状。
        gamma: 比热比（保留形参，见 :func:`_positive_scaling`）。

    Returns:
        修正后的 ``(q_left, q_right)``：密度与压力均不低于 ``_FLOOR``；合规的侧逐位不变。
    """
    return (
        _positive_scaling(q_left, left_center, gamma),
        _positive_scaling(q_right, right_center, gamma),
    )


def muscl_face_states(
    conserved: Conserved,
    mesh: StructuredMesh,
    faces: Faces,
    *,
    limiter: LimiterFn,
    gamma: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MUSCL 重构后的面左右状态，顺序与 ``faces`` 一致（内部面在前）。

    Args:
        conserved: 当前守恒量。
        mesh: 提供逻辑维度与单元编号顺序。
        faces: 面拓扑，须满足「内部面在前」。
        limiter: 斜率限制器（``minmod`` / ``van_leer`` / ``van_albada``）。
        gamma: 给定时对重构状态做正性回退（见 :func:`guard_positive_states`）；
            ``None`` 表示不检查，保持旧行为。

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

    if gamma is not None:
        left_inner, right_inner = guard_positive_states(
            left_inner, right_inner, q[owner], q[neighbor], gamma=gamma
        )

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

    逐单元取所有面、**所有变量**上最严的因子（Barth–Jespersen 的单元级 + Zhang–Shu 的
    跨变量统一缩放）。两条都必要：

    - 逐面各取一个因子 → 相邻面的重构互相矛盾；
    - 逐变量各取一个因子 → 面值不再是「两单元守恒态的凸组合」。而
      :math:`p=(\\gamma-1)(E-|m|^2/(2\\rho))` 中 :math:`|m|^2/(2\\rho)` 是 :math:`(m,\\rho)`
      的**凸**函数，故 :math:`p` 是**凹**函数，只有凸组合才能保证 :math:`p>0`。
      实测反例见 `docs/theory/unstructured_fvm.md` §8.3：forestage 台阶肩部两个单元的
      平均压力是 +0.47 / +0.66，逐变量限幅却把左侧面值外推到 p = **-0.58**，直接导致
      每步都出现负压。

    Returns:
        ``(n_cells, 1)`` —— 单列，按变量广播。返回形状本身就是契约：若哪天又变回
        逐变量，这里会变成 ``(n_cells, n_vars)``，测试会立刻失败。
    """
    one = torch.ones_like(delta)
    degenerate = delta == 0.0
    ratio = neighbor_diff / torch.where(degenerate, one, delta)
    psi_face = limiter(one, ratio).clamp(0.0, 1.0)
    # delta 恰为 0（该方向无变化）时比值无意义：置 1 表示「这一面不额外收紧」，
    # 增量本身是 0，不会放大任何东西。
    psi_face = torch.where(degenerate, one, psi_face)

    # **跨变量取同一个因子**（Zhang–Shu 的 unified scaling）。逐变量各取一个因子会让
    # U_face = U_c + ψ_var·Δ_var 的每个分量用不同插值比例，于是面值不再是「两单元的
    # 凸组合」；而 p = (γ-1)(E - |m|²/(2ρ)) 里那一项是 (m, ρ) 的凸函数、p 因而是凹函数，
    # 凸组合才保正。forestage 台阶肩部（Mach 4.2 强膨胀 + 凸角）实测：单元平均 p 是
    # +0.47 / +0.66，逐变量限幅却把左侧面值外推到 p = -0.58。
    psi_face = psi_face.amin(dim=1, keepdim=True)
    psi = torch.ones((n_cells, 1), dtype=delta.dtype, device=delta.device)
    psi.scatter_reduce_(0, cell.unsqueeze(1), psi_face, reduce="amin")
    return psi


def muscl_face_states_unstructured(
    conserved: Conserved,
    mesh: UnstructuredMesh,
    faces: Faces,
    *,
    limiter: LimiterFn,
    gradient: str = "green_gauss",
    gamma: float | None = None,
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
        gamma: 给定时对重构状态做正性回退（见 :func:`guard_positive_states`）；
            ``None`` 表示不检查。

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

    # TODO(边界梯度): 这里没有 ghost 可传 —— ``_reconstruct`` 只收到 mesh/faces，边界
    # 语义在 `bc.py`。于是贴壁单元仍走 ``face_values`` 的缺省（零梯度）口径，梯度约为
    # 精确值的一半，近壁重构因此偏耗散。粘性路径（`viscous.py`）已经接通
    # ``cell_gradient(..., ghost=...)``，MUSCL 这条还差把 ghost 传进
    # ``integrate._build_face_states`` → ``_reconstruct``。见 `docs/TODO.md`。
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

    if gamma is not None:
        left_inner, right_inner = guard_positive_states(
            left_inner, right_inner, q[owner], q[neighbor], gamma=gamma
        )

    edge = q[faces.owner[n_interior:]]
    return (
        torch.cat([left_inner, edge]),
        torch.cat([right_inner, edge]),
    )
