"""块 LU-SGS 求解器（M3，ADR 0005）。

解线性系统 ``(1/Δτ·I + ∂R/∂U) ΔU = -R``，其中 ``R = dU/dt``（:class:`Residual`）。
用对称 Gauss-Seidel 分裂 ``A = D + L + U``：

.. math::

    (D + L)\\,D^{-1}(D + U)\\,\\Delta U = -R
    \\iff
    \\begin{cases}
      (D + L)\\,\\Delta U^{\\star} = -R \\\\
      (D + U)\\,\\Delta U = D\\,\\Delta U^{\\star}
    \\end{cases}

``D`` 是 **5×5 块对角**（:attr:`BlockJacobian.diag` 加伪时间项 ``I/Δτ``），``L`` / ``U``
是面级邻块。块对角用批量线性求解，不做标量 LU-SGS 的谱半径近似 —— 文献实测精确块
收敛率更好（ADR 0005 §8.3）。

**双扫为什么按层进行**：前扫处理某单元要用已算出的 ``ΔU``，本质串行；而 AGENTS §2.3
禁止逐单元循环。按 BFS 层号分批后，同层内无依赖、一层一次批量运算，外层循环次数是
**网格直径**而不是单元数。选分层而非文献主流的多色方案，理由见 ADR 0005 §8.1
（多色在 2 色时信息只传播 1–2 跳，是平滑器不是求解器）。

.. warning::
   **并列面**（同一层的两个相邻单元之间的面）没有确定的前后关系，不参与双扫。本实现
   **不静默丢弃**：扫完后补一次 Jacobi（同层、用同一份旧增量），并把
   :attr:`SweepPlan.n_ties` 暴露出来。该补扫是近似，会拉低收敛率。平板细网格实测
   ``n_ties = 0``（`agent_space/probe_ties_plate.py`），故不触发。

.. note::
   两处曾经写错、由 `tests/test_lusgs.py` 抓到的点，改这里之前先读一遍：

   1. **每层的分组必须覆盖该层的全部单元**，不能只覆盖「本层有面的单元」—— 否则最低层
      （没有任何更低邻居）永远不会被前扫赋值，后扫里 ``D·ΔU*`` 取到 0，整层静默变 0。
   2. **target 取哪一端由层号比较决定，不是由「哪一侧是 owner」决定** —— 1D 链上
      owner 恰好全是低层，按 owner 分会把整个前扫分空。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.jacobian import BlockJacobian
from pycfd.solver.linalg.sparse import layer_schedule
from pycfd.solver.state import N_VARS, Residual


def _solve_blocks(d: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """批量解 ``(k,5,5) x = (k,5)``。

    集中包一层的原因：``torch.linalg.solve`` 在当前 torch stub 里的返回类型是 Unknown，
    直接调用会让 basedpyright 在每处调用点报 ``reportUnknownMemberType``。
    """
    return torch.linalg.solve(d, rhs)  # type: ignore[reportUnknownMemberType]


@dataclass(frozen=True, slots=True)
class _Group:
    """一层的批量运算单元。

    Attributes:
        cells: ``(k,)`` 本层要更新的**全部**单元（未必都有面）。
        faces: ``(m,)`` 本层涉及的面下标。
        source: ``(m,)`` 每条面取已知增量的单元。
        slot: ``(m,)`` 该面的 target 在 ``cells`` 里的位置。
        inv_volume: ``(k,)`` ``1 / V_cell``。
        from_neighbor: ``(m,)`` bool，``source`` 是该面的 neighbor 侧
            （决定用 ``right`` 块并取负）。
    """

    cells: torch.Tensor
    faces: torch.Tensor
    source: torch.Tensor
    slot: torch.Tensor
    inv_volume: torch.Tensor
    from_neighbor: torch.Tensor

    @property
    def is_empty(self) -> bool:
        """本层没有要更新的单元。"""
        return int(self.cells.numel()) == 0


@dataclass(frozen=True, slots=True)
class _Topology:
    """构建扫描计划需要的静态拓扑（打包以避开参数个数上限）。"""

    owner: torch.Tensor
    neighbor: torch.Tensor
    level_owner: torch.Tensor
    level_neighbor: torch.Tensor
    volume: torch.Tensor
    cells_by_level: tuple[torch.Tensor, ...]
    rank: torch.Tensor
    n_levels: int


@dataclass(frozen=True, slots=True)
class SweepPlan:
    """与状态无关的扫描计划（初始化一次，Newton 迭代内反复使用）。

    Attributes:
        levels: ``(n_cells,)`` 层号。
        forward: 长度 ``n_levels``，前扫按升序用。
        backward: 长度 ``n_levels``，后扫按降序用。
        tie_faces: ``(n_ties,)`` 并列面下标。
        n_levels: 层数。
    """

    levels: torch.Tensor
    forward: tuple[_Group, ...]
    backward: tuple[_Group, ...]
    tie_faces: torch.Tensor
    n_levels: int

    @property
    def n_ties(self) -> int:
        """并列面数量。非零意味着本求解器带近似（见模块文档的 warning）。"""
        return int(self.tie_faces.numel())


def _dedupe(cells: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """去重并给出每个元素在去重表里的位置。

    不用 ``torch.unique``：它的返回类型在 stub 里是 Unknown，会污染下游类型检查。
    """
    order = torch.argsort(cells, stable=True)
    sorted_cells = cells[order]
    is_head = torch.ones(sorted_cells.numel(), dtype=torch.bool, device=cells.device)
    if sorted_cells.numel() > 1:
        is_head[1:] = sorted_cells[1:] != sorted_cells[:-1]
    starts = torch.cumsum(is_head.to(torch.int64), dim=0) - 1
    slot = torch.empty_like(starts)
    slot[order] = starts
    return sorted_cells[is_head], slot


def _level_cells(
    levels: torch.Tensor, n_levels: int
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """按层号把**全部单元**分组，并给出每个单元在其层内的位置。

    Returns:
        ``(cells_by_level, rank)``。``cells_by_level[ℓ]`` 是第 ``ℓ`` 层的单元（升序），
        ``rank[i]`` 是单元 ``i`` 在 ``cells_by_level[levels[i]]`` 里的下标。
    """
    n_cells = levels.numel()
    order = torch.argsort(levels, stable=True)
    counts = torch.bincount(levels, minlength=n_levels)
    starts = torch.cumsum(counts, dim=0) - counts
    rank = torch.empty(n_cells, dtype=torch.int64, device=levels.device)
    rank[order] = torch.arange(n_cells, device=levels.device) - starts[levels[order]]
    return tuple(torch.split(order, [int(c) for c in counts])), rank


def _build_sweep(topo: _Topology, *, pick_higher: bool) -> tuple[_Group, ...]:
    """按扫描方向分组。

    **每条面都参与两个方向**，区别只在 target 取哪一端；每层的 ``cells`` 取该层全部
    单元（含无面的单元），否则最低层永远不会被赋值（见模块文档的 note）。

    Args:
        topo: 静态拓扑。
        pick_higher: ``True`` 时 target 取层号**较高**的一端（前扫：用已更新的低层值）；
            ``False`` 时取较低端（后扫：用已更新高层值）。

    Returns:
        长度 ``n_levels`` 的元组。
    """
    lo = topo.level_owner
    ln = topo.level_neighbor
    owner_is_target = (lo > ln) if pick_higher else (lo < ln)

    target = torch.where(owner_is_target, topo.owner, topo.neighbor)
    source = torch.where(owner_is_target, topo.neighbor, topo.owner)
    level_of_target = torch.where(owner_is_target, lo, ln)
    slot_all = topo.rank[target]

    order = torch.argsort(level_of_target, stable=True)
    counts = torch.bincount(level_of_target[order], minlength=topo.n_levels)
    buckets = tuple(torch.split(order, [int(c) for c in counts]))

    groups: list[_Group] = []
    for level_idx, idx in enumerate(buckets):
        cells = topo.cells_by_level[level_idx]
        groups.append(
            _Group(
                cells=cells,
                faces=idx,
                source=source[idx],
                slot=slot_all[idx],
                inv_volume=1.0 / topo.volume[cells],
                from_neighbor=owner_is_target[idx],
            )
        )
    return tuple(groups)


def build_plan(faces: Faces, volume: torch.Tensor) -> SweepPlan:
    """由面拓扑构建扫描计划。

    Args:
        faces: 面拓扑，须满足「内部面在前」。
        volume: ``(n_cells,)`` 单元体积。

    Returns:
        :class:`SweepPlan`。
    """
    n_cells = int(volume.numel())
    schedule = layer_schedule(faces, n_cells)
    levels = schedule.levels
    n_levels = max(schedule.n_levels, 1)
    cells_by_level, rank = _level_cells(levels, n_levels)

    n_interior = faces.n_interior
    owner = faces.owner[:n_interior]
    neighbor = faces.neighbor[:n_interior]
    topo = _Topology(
        owner=owner,
        neighbor=neighbor,
        level_owner=levels[owner],
        level_neighbor=levels[neighbor],
        volume=volume,
        cells_by_level=cells_by_level,
        rank=rank,
        n_levels=n_levels,
    )
    all_interior = torch.arange(n_interior, device=faces.owner.device)
    return SweepPlan(
        levels=levels,
        forward=_build_sweep(topo, pick_higher=True),
        backward=_build_sweep(topo, pick_higher=False),
        tie_faces=all_interior[topo.level_owner == topo.level_neighbor],
        n_levels=n_levels,
    )


def _face_blocks(group: _Group, jac: BlockJacobian, sign: float = 1.0) -> torch.Tensor:
    """每条面的 ``∂R_target / ∂U_source``（含符号与 ``1/V_target``）。

    ``source`` 在 neighbor 侧 ⇒ ``∂R_owner/∂q_neighbor = -J_R / V_owner``；
    ``source`` 在 owner 侧 ⇒ ``∂R_neighbor/∂q_owner = +J_L / V_neighbor``。
    """
    scale = sign * group.inv_volume[group.slot].unsqueeze(1).unsqueeze(2)
    blocks = torch.where(
        group.from_neighbor.unsqueeze(1).unsqueeze(2),
        -jac.right[group.faces],
        jac.left[group.faces],
    )
    return blocks * scale


def _delta_at(
    group: _Group, x: torch.Tensor, jac: BlockJacobian, sign: float = 1.0
) -> torch.Tensor:
    """本层各单元收到的 ``Σ ∂R/∂U_source · ΔU_source``，``(k,5)``。"""
    acc = torch.zeros(group.cells.numel(), N_VARS, dtype=x.dtype, device=x.device)
    if group.faces.numel():
        contrib = torch.einsum("mij,mj->mi", _face_blocks(group, jac, sign), x[group.source])
        acc.index_add_(0, group.slot, contrib)
    return acc


@dataclass(frozen=True, slots=True)
class BlockLusgs:
    """块 LU-SGS。构造期算好扫描计划，:meth:`solve` 每次 Newton 迭代调一次。

    Attributes:
        faces: 面拓扑。
        plan: 扫描计划。
        volume: ``(n_cells,)`` 单元体积（并列面补扫要用）。
        n_cells: 单元数。

    Note:
        **块是存下来的**（非 matrix-free）。平板细网格 f64 约 550 MB（ADR 0005 §8.4）。
    """

    faces: Faces
    plan: SweepPlan
    volume: torch.Tensor
    n_cells: int

    def solve(
        self,
        jac: BlockJacobian,
        residual: Residual,
        dt: torch.Tensor,
        *,
        jacobian_sign: float = 1.0,
    ) -> torch.Tensor:
        """算一次 ``ΔU``（一次 LU-SGS 双扫）。

        解的是 ``(σ·J + I/Δτ) ΔU = -σ·R``，其中 ``σ = jacobian_sign``、``J = ∂R/∂U``。

        Args:
            jac: 线性化点处的块 Jacobian。
            residual: 同一点的残差 ``dU/dt``。
            dt: ``(n_cells,)`` 伪时间步长。
            jacobian_sign: 算子里 ``J`` 的符号。**稳态伪时间推进必须传 ``-1``**，
                因为向后 Euler 的正确形式是 ``(I/Δτ - J)ΔU = R``（见下）。

        Note:
            **符号为什么不能省**：两条推导差一个负号，而两条都能"看起来合理"：

            - 稳态 Newton（``R(U+ΔU)=0``）：``J ΔU = -R``；
            - 伪时间积分（``dU/dt = R``）：``(I/Δτ - J) ΔU = R``。

            两者在 ``Δτ→∞`` 时一致，但 ``Δτ→0`` 时后者退化为 ``ΔU = +Δτ R``
            （显式 Euler，正方向），而前者退化为 ``ΔU = -Δτ R``（**倒着走**）。
            用错符号不会报错，只会让残差单调上升 —— `tests/test_euler_implicit.py`
            的收敛用例就是靠这个把初版的错招出来的。

            ``σ = -1`` 时：``(-J + I/Δτ)ΔU = R`` ⇔ ``(I/Δτ - J)ΔU = R`` ✓。

            单次调用只是**一次**双扫。伪时间推进每个伪时间步做一次就够；文献里
            「4–6 次扫」是指把 LU-SGS 当多重网格平滑器时的用量（ADR 0005 §9）。
        """
        eye = torch.eye(N_VARS, dtype=jac.diag.dtype, device=jac.diag.device)
        d = jacobian_sign * jac.diag + eye.unsqueeze(0) / dt.unsqueeze(1).unsqueeze(2)
        b = -jacobian_sign * residual.dudt

        x = self._forward(b, d, jac, jacobian_sign)
        self._backward(x, d, jac, jacobian_sign)
        self._tie_correction(x, d, jac, jacobian_sign)
        return x

    def _forward(
        self, b: torch.Tensor, d: torch.Tensor, jac: BlockJacobian, sign: float
    ) -> torch.Tensor:
        x = torch.zeros_like(b)
        for group in self.plan.forward:
            if group.is_empty:
                continue
            rhs = b[group.cells] - _delta_at(group, x, jac, sign)
            x[group.cells] = _solve_blocks(d[group.cells], rhs)
        return x

    def _backward(self, x: torch.Tensor, d: torch.Tensor, jac: BlockJacobian, sign: float) -> None:
        for group in reversed(self.plan.backward):
            if group.is_empty:
                continue
            current = torch.einsum("mij,mj->mi", d[group.cells], x[group.cells])
            rhs = current - _delta_at(group, x, jac, sign)
            x[group.cells] = _solve_blocks(d[group.cells], rhs)

    def _tie_correction(
        self, x: torch.Tensor, d: torch.Tensor, jac: BlockJacobian, sign: float
    ) -> None:
        """并列面的 Jacobi 补扫：两侧都用**同一份**旧增量。

        同层相邻单元之间没有先后关系，只能滞后一次。只在 ``n_ties > 0`` 时执行。
        """
        tie = self.plan.tie_faces
        if tie.numel() == 0:
            return
        old = x.clone()
        owner = self.faces.owner[tie]
        neighbor = self.faces.neighbor[tie]

        to_owner = torch.einsum("mij,mj->mi", -sign * jac.right[tie], old[neighbor]) / (
            self.volume[owner].unsqueeze(1)
        )
        to_neighbor = torch.einsum("mij,mj->mi", sign * jac.left[tie], old[owner]) / (
            self.volume[neighbor].unsqueeze(1)
        )

        acc_owner = torch.zeros_like(x)
        acc_neighbor = torch.zeros_like(x)
        acc_owner.index_add_(0, owner, to_owner)
        acc_neighbor.index_add_(0, neighbor, to_neighbor)

        cells_owner = _dedupe(owner)[0]
        cells_neighbor = _dedupe(neighbor)[0]
        cur_owner = torch.einsum("mij,mj->mi", d[cells_owner], old[cells_owner])
        x[cells_owner] = _solve_blocks(d[cells_owner], cur_owner - acc_owner[cells_owner])
        cur_neighbor = torch.einsum("mij,mj->mi", d[cells_neighbor], old[cells_neighbor])
        x[cells_neighbor] = _solve_blocks(
            d[cells_neighbor], cur_neighbor - acc_neighbor[cells_neighbor]
        )
