"""单元→面 CSR 与分层扫描序的不变量（`solver/linalg/sparse.py`）。

分层扫描是 block-LU-SGS 能避开逐单元循环的前提（AGENTS §2.3），所以它的**覆盖性**
必须由测试钉住：前扫面、后扫面、并列面三者并起来要恰好是全部内部面 —— 漏掉任何一条
都意味着线性求解器少算了一个耦合，而那不会报错，只会让收敛变慢。
"""

from __future__ import annotations

import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.linalg.sparse import incident_faces, layer_schedule


def chain(n_cells: int, dtype: torch.dtype = torch.float64) -> Faces:
    """1D 单元链：``n_cells-1`` 条内部面 + 两端边界面（内部面在前）。"""
    owner = torch.cat([torch.arange(n_cells - 1), torch.tensor([0, n_cells - 1])])
    neighbor = torch.cat([torch.arange(1, n_cells), torch.full((2,), -1, dtype=torch.int64)])
    n_faces = owner.numel()
    normal = torch.zeros(n_faces, 3, dtype=dtype)
    normal[:, 0] = 1.0
    return Faces(
        owner=owner,
        neighbor=neighbor,
        area=torch.ones(n_faces, dtype=dtype),
        normal=normal,
        center=torch.zeros(n_faces, 3, dtype=dtype),
        is_boundary=neighbor == -1,
    )


def test_csr_covers_every_face_once_per_incident_cell() -> None:
    n_cells = 6
    faces = chain(n_cells)
    csr = incident_faces(faces, n_cells)

    assert csr.n_cells == n_cells
    # 每条内部面登记两次（owner + neighbor），每条边界面登记一次。
    expected = len(faces) + faces.n_interior
    assert csr.face_index.numel() == expected

    # 行长度 = 每个单元的面数；1D 链内部单元 2 条，两端单元 1 内部 + 1 边界。
    lengths = (csr.indptr[1:] - csr.indptr[:-1]).tolist()
    assert lengths == [2] * n_cells

    # 每个单元的面列表里，必须包含它的左右邻居所在的面。
    for cell in range(n_cells):
        start, stop = int(csr.indptr[cell]), int(csr.indptr[cell + 1])
        got = set(csr.face_index[start:stop].tolist())
        want = set()
        for f in range(len(faces)):
            if int(faces.owner[f]) == cell or int(faces.neighbor[f]) == cell:
                want.add(f)
        assert got == want


def test_layer_schedule_partitions_all_interior_faces() -> None:
    n_cells = 10
    faces = chain(n_cells)
    schedule = layer_schedule(faces, n_cells)

    collected = [f for group in schedule.lower for f in group.tolist()]
    collected += [f for group in schedule.upper for f in group.tolist()]
    collected += schedule.tie_faces.tolist()

    assert sorted(collected) == list(range(faces.n_interior))


def test_chain_has_no_ties_and_monotone_levels() -> None:
    n_cells = 12
    faces = chain(n_cells)
    schedule = layer_schedule(faces, n_cells)

    # BFS 分层下 1D 链是严格单调的，不应有并列面。
    assert schedule.n_ties == 0
    assert schedule.n_levels == n_cells
    levels = schedule.levels
    assert levels.tolist() == list(range(n_cells))
    # 前扫/后扫各占一半方向：面 k 连接单元 k 与 k+1。
    assert sum(len(g) for g in schedule.lower) + sum(len(g) for g in schedule.upper) == (
        faces.n_interior
    )


def test_layer_schedule_single_cell_is_degenerate_but_valid() -> None:
    faces = chain(1)
    schedule = layer_schedule(faces, 1)
    assert schedule.levels.tolist() == [0]
    assert schedule.n_levels == 1
    assert schedule.n_ties == 0
