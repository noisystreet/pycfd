"""稀疏结构：单元→面 CSR 与分层扫描序（block-LU-SGS 的前置）。

**这一层为什么存在**：LU-SGS 的前扫/后扫本质是**顺序**算法 —— 处理单元 ``i`` 时要用
已经算出的 ``ΔU_j``（``j`` 在扫描序里先于 ``i``）。AGENTS §2.3 禁止逐单元 Python 循环，
而在 399k 单元上逐单元调度 GPU kernel 也不可行。解法是把单元按依赖关系**分层**：

- 同层单元之间没有「谁先谁后」的约束 ⇒ 一层可以整体批量处理；
- 层与层之间严格有序 ⇒ 外层循环次数等于**网格直径**（平板细网格约 255），不是单元数。

代价是每扫一次要 ``n_levels`` 次 kernel 启动；收益是没有任何逐单元循环。

**并列面（tie）**：BFS 分层下，同一层的两个单元之间若有面，则这条面既不属前扫也不属
后扫（无先后关系）。这对结构化网格恒为空（层号 = ``i+j+k`` 严格单调），但对一般
非结构网格可能存在。本模块**不静默丢弃**它们：并列面数量与下标都暴露出来
（:attr:`LayerSchedule.n_ties` / ``tie_faces``），由调用方决定是接受近似还是换序。

.. note::
   分层是**初始化期**的一次性工作，不在时间步内。其中 ``tolist()`` 与
   ``nonzero`` 会产生主机-设备往返，这在 DATA_MODEL §7.3「拓扑常驻」的允许范围内 ——
   该约束针对的是时间步内的反复迁移。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.mesh.topology import Faces


@dataclass(frozen=True, slots=True)
class CellFaces:
    """单元→面的 CSR（每个单元关联的全部面，含边界面）。

    Attributes:
        indptr: ``(n_cells + 1,)`` int64，行指针；单元 ``i`` 的面为
            ``face_index[indptr[i]:indptr[i+1]]``。
        face_index: ``(n_incident,)`` int64，面下标，指向同一个 :class:`Faces`。

    Note:
        同一单元可能在数组里出现两条记录（作为 owner 与 neighbor 各一次），
        顺序不保证。需要「面在谁的一侧」时要结合 ``faces.owner`` 判断。
    """

    indptr: torch.Tensor
    face_index: torch.Tensor

    def __post_init__(self) -> None:
        if self.indptr.ndim != 1 or self.face_index.ndim != 1:
            raise ValueError("indptr / face_index 必须是一维")
        if self.indptr.numel() < 2:
            raise ValueError("indptr 至少要有 2 项（n_cells + 1）")
        if int(self.indptr[-1]) != self.face_index.numel():
            raise ValueError(
                f"indptr 末项 {int(self.indptr[-1])} 与 face_index 长度 "
                f"{self.face_index.numel()} 不一致"
            )

    @property
    def n_cells(self) -> int:
        """单元数。"""
        return int(self.indptr.numel() - 1)


@dataclass(frozen=True, slots=True)
class LayerSchedule:
    """分层扫描序。

    Attributes:
        levels: ``(n_cells,)`` int64，每个单元的层号（0 起）。
        n_levels: 层数（``levels.max() + 1``）。
        lower: 长度 ``n_levels`` 的元组，第 ``ℓ`` 项是**前扫**时该层要用的面下标 ——
            这些面的 owner 在第 ``ℓ`` 层、neighbor 在更早的层（``ΔU`` 已知）。
        upper: 同上，**后扫**用：owner 在第 ``ℓ`` 层、neighbor 在更后的层。
        tie_faces: ``(n_ties,)`` int64，同层面下标（既不在 ``lower`` 也不在 ``upper``）。
        n_ties: ``tie_faces`` 的长度。

    Note:
        ``lower`` / ``upper`` 互斥且不覆盖 ``tie_faces``：三者并起来恰好是全部内部面。
        这个不变量由 ``__post_init__`` 之外的单测钉住（需要 ``Faces``，故不在构造期查）。
    """

    levels: torch.Tensor
    n_levels: int
    lower: tuple[torch.Tensor, ...]
    upper: tuple[torch.Tensor, ...]
    tie_faces: torch.Tensor

    def __post_init__(self) -> None:
        if len(self.lower) != self.n_levels or len(self.upper) != self.n_levels:
            raise ValueError(
                f"lower/upper 的长度必须等于 n_levels={self.n_levels}，"
                f"收到 {len(self.lower)} / {len(self.upper)}"
            )

    @property
    def n_ties(self) -> int:
        """并列面数量。"""
        return int(self.tie_faces.numel())


def incident_faces(faces: Faces, n_cells: int) -> CellFaces:
    """由面拓扑构建单元→面的 CSR。

    Args:
        faces: 面拓扑，须满足「内部面在前、边界面 ``neighbor == -1``」。
        n_cells: 单元数（:class:`Faces` 不含此信息，由调用方给）。

    Returns:
        :class:`CellFaces`。

    Note:
        边界面只登记到 ``owner`` 一侧 —— ``neighbor == -1`` 不能参与散射
        （DATA_MODEL §6 易错点 1）。
    """
    n_faces = len(faces)
    n_interior = faces.n_interior
    face_ids = torch.arange(n_faces, device=faces.owner.device)
    rows = torch.cat([faces.owner, faces.neighbor[:n_interior]])
    cols = torch.cat([face_ids, face_ids[:n_interior]])

    order = torch.argsort(rows, stable=True)
    sorted_rows = rows[order]
    face_index = cols[order]
    counts = torch.bincount(sorted_rows, minlength=n_cells)
    indptr = torch.zeros(n_cells + 1, dtype=torch.int64, device=faces.owner.device)
    indptr[1:] = torch.cumsum(counts, dim=0)
    return CellFaces(indptr=indptr, face_index=face_index)


def _bfs_levels(n_cells: int, owner: torch.Tensor, neighbor: torch.Tensor) -> torch.Tensor:
    """广度优先分层：层号 = 到起点的最短跳数。

    循环次数是 **BFS 层数**（网格直径），不是单元数 —— 这是能满足 AGENTS §2.3 的关键。
    每个连通分量各跑一次，故外层还有一个随**分量数**的循环。

    Returns:
        ``(n_cells,)`` int64，未访问到的单元为 -1（孤立单元会被置 0）。
    """
    device = owner.device
    levels = torch.full((n_cells,), -1, dtype=torch.int64, device=device)
    start = 0
    while start < n_cells:
        levels[start] = 0
        frontier = torch.tensor([start], dtype=torch.int64, device=device)
        level = 0
        while frontier.numel():
            in_frontier = torch.zeros(n_cells, dtype=torch.bool, device=device)
            in_frontier[frontier] = True
            # 邻接是通过面表达的：面的一端在 frontier 里，另一端就与本层相邻。
            touch = in_frontier[owner] | in_frontier[neighbor]
            cand = torch.cat([owner[touch], neighbor[touch]])
            cand = cand[levels[cand] < 0]
            if cand.numel() == 0:
                break
            level += 1
            # 去重不用 ``torch.unique``（其返回类型在 stub 里是 Unknown，会污染下游）；
            # 用「先置位再取回」的掩码，只有布尔与 ``nonzero``，类型明确。
            fresh = torch.zeros(n_cells, dtype=torch.bool, device=device)
            fresh[cand] = True
            fresh &= levels < 0
            frontier = torch.nonzero(fresh, as_tuple=True)[0]
            levels[frontier] = level
        unvisited = torch.nonzero(levels < 0, as_tuple=True)[0]
        if unvisited.numel() == 0:
            break
        start = int(unvisited[0])
    return levels


def _group_by_level(
    level_of_face: torch.Tensor, face_ids: torch.Tensor, n_levels: int
) -> tuple[torch.Tensor, ...]:
    """把面下标按层号分桶，返回长度 ``n_levels`` 的元组。

    用一次排序 + ``torch.split`` 完成，避免逐层布尔掩码扫描（那是 ``n_levels`` 次
    全量比较）。空层返回空张量而不是 ``None``，调用方不必处理两种情形。
    """
    order = torch.argsort(level_of_face, stable=True)
    sorted_ids = face_ids[order]
    counts = torch.bincount(level_of_face[order], minlength=n_levels)
    # 注意 ``torch.split`` 第二参数要的是**段长**，不是累积边界。
    # ``counts.tolist()`` 在 stub 里是 ``list[Unknown]``，显式取 int 保持类型明确。
    sizes = [int(c) for c in counts]
    return tuple(torch.split(sorted_ids, sizes))


def layer_schedule(faces: Faces, n_cells: int) -> LayerSchedule:
    """构建分层扫描序。

    Args:
        faces: 面拓扑。
        n_cells: 单元数。

    Returns:
        :class:`LayerSchedule`。``lower[ℓ]`` 的面在**前扫**处理第 ``ℓ`` 层时使用
        （neighbor 层号更小，``ΔU`` 已算出）；``upper[ℓ]`` 供**后扫**。
    """
    n_interior = faces.n_interior
    owner = faces.owner[:n_interior]
    neighbor = faces.neighbor[:n_interior]
    levels = _bfs_levels(n_cells, owner, neighbor)
    if levels.numel() == 0:
        empty = torch.empty(0, dtype=torch.int64, device=faces.owner.device)
        return LayerSchedule(levels=levels, n_levels=0, lower=(), upper=(), tie_faces=empty)

    level_owner = levels[owner]
    level_neighbor = levels[neighbor]
    lower_mask = level_neighbor < level_owner
    upper_mask = level_neighbor > level_owner
    tie_mask = ~(lower_mask | upper_mask)

    n_levels = int(levels.max()) + 1
    face_ids = torch.arange(n_interior, device=faces.owner.device)
    lower = _group_by_level(level_owner[lower_mask], face_ids[lower_mask], n_levels)
    upper = _group_by_level(level_owner[upper_mask], face_ids[upper_mask], n_levels)
    return LayerSchedule(
        levels=levels,
        n_levels=n_levels,
        lower=lower,
        upper=upper,
        tie_faces=face_ids[tie_mask],
    )
