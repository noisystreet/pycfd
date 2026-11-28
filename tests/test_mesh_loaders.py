"""网格 IO 的拓扑构造测试（docs/DATA_MODEL.md §4）。

``build_faces_from_cells`` 刻意与 VTK 解耦，因此可以用**手算网格**精确验证：
体积、面积、法向、内部面数量都能一眼核对。

CGNS 文件读取路径不在本文件覆盖 —— 它依赖外部文件与 VTK。这里只保证
「给定点坐标 + 单元连接」后拓扑与几何是对的，这是最容易出错的一层。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pycfd.core.errors import MeshError
from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.check import (
    check_boundary_faces_are_last,
    check_cell_volumes,
    check_face_areas,
    check_face_orientation,
    check_neighbor_matches_is_boundary,
    check_normal_is_unit,
    check_total_volume,
)
from pycfd.mesh.loaders import build_faces, build_faces_from_cells

# 单位立方体 [0,1]^3，顶点编号按 VTK hexahedron 顺序：
# 底面 0-1-2-3 逆时针，顶面 4-5-6-7 逆时针
CUBE_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)

SINGLE_HEX = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)

# 两个并排立方体（x ∈ [0,1] 与 [1,2]），共享 x=1 平面
TWO_HEX_POINTS = np.vstack(
    [CUBE_POINTS, np.array([[2.0, 0.0, 0.0], [2.0, 1.0, 0.0], [2.0, 0.0, 1.0], [2.0, 1.0, 1.0]])]
)
TWO_HEX_CELLS = np.array(
    [
        [0, 1, 2, 3, 4, 5, 6, 7],
        [1, 8, 9, 2, 5, 10, 11, 6],  # 底面 1→8→9→2，顶面 5→10→11→6
    ],
    dtype=np.int64,
)


def test_single_hex_volume_is_one() -> None:
    """单个单位立方体：体积 1，形心 (0.5, 0.5, 0.5)。"""
    _, cells = build_faces_from_cells(CUBE_POINTS, SINGLE_HEX, "hexahedron", DEFAULT_RUNTIME)
    assert torch.allclose(cells.volume, torch.ones(1, dtype=torch.float64))
    assert torch.allclose(cells.center[0], DEFAULT_RUNTIME.tensor([0.5, 0.5, 0.5]))


def test_single_hex_has_six_boundary_faces() -> None:
    """单单元网格的六个面全是边界（neighbor = -1）。"""
    faces, _ = build_faces_from_cells(CUBE_POINTS, SINGLE_HEX, "hexahedron", DEFAULT_RUNTIME)
    assert len(faces) == 6
    assert bool(faces.is_boundary.all())
    assert faces.n_interior == 0
    assert torch.allclose(faces.area, torch.ones(6, dtype=torch.float64))


def test_single_hex_normals_point_outward() -> None:
    """边界面法向必须朝外：与「面心 − 单元形心」方向一致（点积为正）。"""
    faces, cells = build_faces_from_cells(CUBE_POINTS, SINGLE_HEX, "hexahedron", DEFAULT_RUNTIME)
    delta = faces.center - cells.center[faces.owner]
    outward = (faces.normal * delta).sum(dim=-1)
    assert bool((outward > 0).all())


def test_two_hexes_share_exactly_one_interior_face() -> None:
    """两个相邻立方体应共用 1 个内部面，其余 10 个为边界。

    面总数 11 = 2×6 − 1（共享面被两边各数一次，去重后只算一次）。
    """
    faces, cells = build_faces_from_cells(
        TWO_HEX_POINTS, TWO_HEX_CELLS, "hexahedron", DEFAULT_RUNTIME
    )
    assert len(faces) == 11
    assert faces.n_interior == 1
    assert torch.allclose(cells.volume, torch.ones(2, dtype=torch.float64))


def test_interior_face_normal_follows_owner_to_neighbor() -> None:
    """内部面法向必须由 owner 指向 neighbor（此处为 +x）。"""
    faces, _ = build_faces_from_cells(TWO_HEX_POINTS, TWO_HEX_CELLS, "hexahedron", DEFAULT_RUNTIME)
    assert torch.allclose(faces.normal[0], DEFAULT_RUNTIME.tensor([1.0, 0.0, 0.0]))


def test_two_hexes_total_volume_is_two() -> None:
    """总体积守恒：两个立方体合计 2。"""
    _, cells = build_faces_from_cells(TWO_HEX_POINTS, TWO_HEX_CELLS, "hexahedron", DEFAULT_RUNTIME)
    check_total_volume(cells, expected=2.0)


def test_all_geometric_checks_pass_on_built_mesh() -> None:
    """构造出的网格应直接通过全部几何自检 —— 这是 loader 的验收口径。"""
    faces, cells = build_faces_from_cells(
        TWO_HEX_POINTS, TWO_HEX_CELLS, "hexahedron", DEFAULT_RUNTIME
    )
    check_cell_volumes(cells)
    check_face_areas(faces)
    check_normal_is_unit(faces)
    check_face_orientation(faces, cells)
    check_boundary_faces_are_last(faces)
    check_neighbor_matches_is_boundary(faces)


def test_tetrahedron_volume_is_one_sixth() -> None:
    """单个四面体：体积 = 1/6（单位三棱锥）。"""
    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    cell = np.array([[0, 1, 2, 3]], dtype=np.int64)
    faces, cells = build_faces_from_cells(points, cell, "tetra", DEFAULT_RUNTIME)
    assert len(faces) == 4
    assert torch.allclose(cells.volume, DEFAULT_RUNTIME.tensor([1.0 / 6.0]))


def test_unknown_cell_kind_is_rejected() -> None:
    """未知单元类型必须报错并列出已知类型。"""
    with pytest.raises(MeshError, match="不支持的单元类型"):
        build_faces_from_cells(CUBE_POINTS, SINGLE_HEX, "dodecahedron", DEFAULT_RUNTIME)


def test_empty_mesh_is_rejected() -> None:
    """零单元网格必须报错，而不是返回一堆空张量。"""
    empty = np.zeros((0, 8), dtype=np.int64)
    with pytest.raises(MeshError, match="没有任何单元"):
        build_faces_from_cells(CUBE_POINTS, empty, "hexahedron", DEFAULT_RUNTIME)


def test_duplicated_cell_is_rejected_before_topology() -> None:
    """重复导入的单元必须在拓扑构造前被拒绝。

    两个完全相同的单元不会触发「非流形面」判定（每个面仍只被 2 个单元共用），
    而是被当成「两个单元完全贴合」—— 体积翻倍且全部几何自检仍然通过。
    这是最隐蔽的一类静默错误，所以入口处先做唯一性检查。
    """
    duplicated = np.vstack([SINGLE_HEX, SINGLE_HEX])
    with pytest.raises(MeshError, match="存在重复单元"):
        build_faces_from_cells(CUBE_POINTS, duplicated, "hexahedron", DEFAULT_RUNTIME)


def test_faces_are_ordered_interior_first() -> None:
    """内部面必须排在前面 —— 否则 Faces.n_interior 的切片语义失效。"""
    faces, _ = build_faces_from_cells(TWO_HEX_POINTS, TWO_HEX_CELLS, "hexahedron", DEFAULT_RUNTIME)
    n_interior = faces.n_interior
    assert not bool(faces.is_boundary[:n_interior].any())
    assert bool(faces.is_boundary[n_interior:].all())


# ---------------------------------------------------------------------------
# 混合单元类型（真实算例里 TET / WEDGE / HEX 混用是常态）
# ---------------------------------------------------------------------------

# 一个四面体 + 一个棱柱，共享三角形面 {0,1,2}
MIXED_POINTS = np.array(
    [
        [0.0, 0.0, 0.0],  # 0 ┐
        [1.0, 0.0, 0.0],  # 1 ├ 共享三角面
        [0.0, 1.0, 0.0],  # 2 ┘
        [0.0, 0.0, 1.0],  # 3 ┐
        [1.0, 0.0, 1.0],  # 4 ├ 棱柱顶面
        [0.0, 1.0, 1.0],  # 5 ┘
        [0.0, 0.0, -1.0],  # 6 四面体顶点（朝下）
    ],
    dtype=np.float64,
)

# 棱柱 6 顶点、四面体 4 顶点；后两列是补齐位，按 _n_vertices 规则不参与。
# 注意四面体的顶点顺序必须是 [0,2,1,6] 而非 [0,1,2,6]：VTK 约定要求第 4 个点位于
# 底面 0-1-2 的右手侧（+z），否则有向体积为负 —— 旧实现用几何定向把这个错误掩盖了。
MIXED_CELLS = np.array(
    [
        [0, 2, 1, 6, 0, 0],
        [0, 1, 2, 3, 4, 5],
    ],
    dtype=np.int64,
)
MIXED_KINDS = np.array(["tetra", "wedge"], dtype="<U16")


def test_mixed_cells_share_one_triangle_face() -> None:
    """四面体与棱柱可以共用同一个三角面。

    面数 = 4（四面体）+ 5（棱柱）− 1（共享面去重）= 8。
    """
    faces, _ = build_faces(MIXED_POINTS, MIXED_CELLS, MIXED_KINDS, DEFAULT_RUNTIME)
    assert len(faces) == 8
    assert faces.n_interior == 1


def test_mixed_cells_volume_is_sum_of_parts() -> None:
    """体积分别为 1/6（四面体）与 1/2（棱柱）。"""
    _, cells = build_faces(MIXED_POINTS, MIXED_CELLS, MIXED_KINDS, DEFAULT_RUNTIME)
    assert torch.allclose(cells.volume, DEFAULT_RUNTIME.tensor([1.0 / 6.0, 0.5]))


def test_mixed_cells_pass_all_geometric_checks() -> None:
    """混合网格同样要通过全部几何自检 —— 这是 loader 的验收口径。"""
    faces, cells = build_faces(MIXED_POINTS, MIXED_CELLS, MIXED_KINDS, DEFAULT_RUNTIME)
    check_cell_volumes(cells)
    check_face_areas(faces)
    check_normal_is_unit(faces)
    check_face_orientation(faces, cells)
    check_boundary_faces_are_last(faces)
    check_neighbor_matches_is_boundary(faces)
    check_total_volume(cells, expected=2.0 / 3.0)


def test_padding_does_not_distort_triangle_geometry() -> None:
    """三角形面的补齐位不得改变其面积。

    补齐用首顶点重复 → 零面积三角形，求和时被忽略；
    若改用 -1 填充，``points[-1]`` 会静默取到最后一个点，面积就算错了。
    """
    faces, _ = build_faces(MIXED_POINTS, MIXED_CELLS, MIXED_KINDS, DEFAULT_RUNTIME)
    interior = ~faces.is_boundary
    # 共享面是直角边为 1 的直角三角形 → 面积 0.5
    assert torch.allclose(faces.area[interior], DEFAULT_RUNTIME.tensor([0.5]))


def test_mixed_cell_kinds_are_reported_for_unknown_vtk_type() -> None:
    """未知类型仍要报错并列出合法取值（混合不等于放行一切）。"""
    kinds = np.array(["tetra", "dodecahedron"], dtype="<U16")
    cells = np.array([[0, 1, 2, 3, 0, 0], [0, 1, 2, 3, 4, 5]], dtype=np.int64)
    with pytest.raises(MeshError, match="不支持的单元类型"):
        build_faces(MIXED_POINTS, cells, kinds, DEFAULT_RUNTIME)
