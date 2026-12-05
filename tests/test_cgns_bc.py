"""CGNS 边界条件映射的测试（合成网格，不依赖外部 CGNS 文件）。

重点不是「能不能读」，而是**方向别搞反**：BC 的顶点范围 → 单元范围 → 局部面号
这条链上任何一环偏移，都会得到「面数看着对、位置全错」的 patch —— 那种错误在
求解时表现为边界条件加到了内部面上，极难回溯。因此这里断言面心的几何坐标。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pycfd.core.errors import MeshError
from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.boundary import BoundaryKind
from pycfd.mesh.cgns_bc import (
    _element_span,
    _faces_in_span,
    _kind_of,
    _match_vertices,
    _RawBC,
    _structured_cell_ids,
    _structured_face_ids,
)
from pycfd.mesh.loaders import FaceIndex, _build_faces_with_map, _structured_cell_nodes
from pycfd.mesh.topology import Faces


def _box(nx: int, ny: int, nz: int) -> tuple[Faces, FaceIndex]:
    """造一个规则长方体，返回 ``(faces, index)``。

    顶点按 ``i + ni*(j + nj*k)`` 排列（与 loaders 的 ``point_id`` 一致），
    坐标为整数格点，因此「x 最小面」的面心 x 必须恰好是 0。
    """
    ni, nj, nk = nx + 1, ny + 1, nz + 1
    # 顶点编号必须与 loaders 的 point_id(i,j,k) = i + ni*(j + nj*k) 一致，即 i 变化最快。
    # 直接用 meshgrid(...).ravel() 得到的是 k 最快，顶点会错位 —— 实测这条让面心
    # 落在 0.5/1.5 而不是坐标平面上。
    idx = np.arange(ni * nj * nk)
    i = idx % ni
    j = (idx // ni) % nj
    k = idx // (ni * nj)
    points = np.stack([i, j, k], axis=1).astype(np.float64)
    cell_nodes = _structured_cell_nodes(ni, nj, nk)
    kinds = np.full(cell_nodes.shape[0], "hexahedron", dtype="<U16")
    # 用私有实现是为了拿到 FaceIndex —— 公开的 build_faces 只返回容器
    faces, _cells, index, _topology = _build_faces_with_map(
        points, cell_nodes, kinds, DEFAULT_RUNTIME
    )
    return faces, index


def _axis_of(ids: np.ndarray, faces: Faces) -> np.ndarray:
    """这些面心的坐标（用于断言它们确实落在某个坐标平面上）。"""
    return faces.center[torch.as_tensor(ids)].numpy()


# ---------------------------------------------------------------------------
# 方向映射：面数与几何位置都要对
# ---------------------------------------------------------------------------


def test_x_min_bc_yields_one_layer_on_x_zero_plane() -> None:
    nx, ny, nz = 3, 2, 4
    faces, index = _box(nx, ny, nz)
    bc = _RawBC(
        name="dom-1", family="wall", location="Vertex", point_range=(1, 1, 1, 1, ny + 1, nz + 1)
    )

    ids = _structured_face_ids(
        bc,
        cell_local=index.cell_local,
        cell_dims=(nx, ny, nz),
        vertex_dims=(nx + 1, ny + 1, nz + 1),
    )

    assert len(ids) == ny * nz, "x-min 面应覆盖 ny*nz 个面"
    assert np.allclose(_axis_of(ids, faces)[:, 0], 0.0), "面心 x 坐标必须是 0"


def test_x_max_bc_lands_on_x_equals_nx_plane() -> None:
    nx, ny, nz = 3, 2, 4
    faces, index = _box(nx, ny, nz)
    bc = _RawBC(
        name="dom-2",
        family="wall",
        location="Vertex",
        point_range=(nx + 1, 1, 1, nx + 1, ny + 1, nz + 1),
    )

    ids = _structured_face_ids(
        bc,
        cell_local=index.cell_local,
        cell_dims=(nx, ny, nz),
        vertex_dims=(nx + 1, ny + 1, nz + 1),
    )

    assert len(ids) == ny * nz
    assert np.allclose(_axis_of(ids, faces)[:, 0], float(nx))


def test_k_min_and_k_max_land_on_opposite_planes() -> None:
    nx, ny, nz = 2, 3, 5
    faces, index = _box(nx, ny, nz)
    dims = {"cell_dims": (nx, ny, nz), "vertex_dims": (nx + 1, ny + 1, nz + 1)}

    bottom = _RawBC(
        name="b", family="symm", location="Vertex", point_range=(1, 1, 1, nx + 1, ny + 1, 1)
    )
    top = _RawBC(
        name="t",
        family="symm",
        location="Vertex",
        point_range=(1, 1, nz + 1, nx + 1, ny + 1, nz + 1),
    )

    bottom_ids = _structured_face_ids(bottom, cell_local=index.cell_local, **dims)
    top_ids = _structured_face_ids(top, cell_local=index.cell_local, **dims)

    assert len(bottom_ids) == nx * ny
    assert len(top_ids) == nx * ny
    assert np.allclose(_axis_of(bottom_ids, faces)[:, 2], 0.0)
    assert np.allclose(_axis_of(top_ids, faces)[:, 2], float(nz))
    assert not set(bottom_ids.tolist()) & set(top_ids.tolist()), "底面与顶面不能重叠"


def test_partial_range_covers_only_requested_span() -> None:
    """只给 y 的一部分顶点范围时，只应取对应那一部分单元。"""
    nx, ny, nz = 2, 10, 2
    faces, index = _box(nx, ny, nz)
    bc = _RawBC(name="part", family="in", location="Vertex", point_range=(1, 1, 1, 1, 5, nz + 1))

    ids = _structured_face_ids(
        bc,
        cell_local=index.cell_local,
        cell_dims=(nx, ny, nz),
        vertex_dims=(nx + 1, ny + 1, nz + 1),
    )

    # 顶点 y ∈ [1, 5] → 单元 y ∈ [0, 3] 共 4 层；x 固定一层；z 全 2 层
    assert len(ids) == 4 * nz
    assert np.allclose(_axis_of(ids, faces)[:, 0], 0.0)


# ---------------------------------------------------------------------------
# 错误路径：宁可报错，不要给一份位置错误的 patch
# ---------------------------------------------------------------------------


def test_point_range_without_degenerate_axis_is_rejected() -> None:
    """没有任何方向退化为常量 → 不是边界面，必须报错。"""
    _faces, index = _box(2, 2, 2)
    bc = _RawBC(name="x", family="wall", location="Vertex", point_range=(1, 1, 1, 2, 2, 2))

    with pytest.raises(MeshError, match="没有任何方向退化"):
        _structured_face_ids(
            bc, cell_local=index.cell_local, cell_dims=(2, 2, 2), vertex_dims=(3, 3, 3)
        )


def test_interior_plane_is_rejected() -> None:
    """固定在内部层（既不是 1 也不是顶点数）→ 不能当边界。"""
    _faces, index = _box(4, 2, 2)
    bc = _RawBC(name="x", family="wall", location="Vertex", point_range=(2, 1, 1, 2, 3, 3))

    with pytest.raises(MeshError, match="既不是 1 也不是顶点数"):
        _structured_face_ids(
            bc, cell_local=index.cell_local, cell_dims=(4, 2, 2), vertex_dims=(5, 3, 3)
        )


def test_wrong_point_range_length_is_rejected() -> None:
    _faces, index = _box(2, 2, 2)
    bc = _RawBC(name="x", family="wall", location="Vertex", point_range=(1, 2))

    with pytest.raises(MeshError, match="需要 6 个"):
        _structured_face_ids(
            bc, cell_local=index.cell_local, cell_dims=(2, 2, 2), vertex_dims=(3, 3, 3)
        )


# ---------------------------------------------------------------------------
# 单元编号约定与 family → kind
# ---------------------------------------------------------------------------


def test_structured_cell_ids_use_k_fastest_order() -> None:
    """与 ``loaders._structured_cell_nodes`` 的展开顺序一致：**k 最快**。

    这一条若挂，说明两处索引约定漂移了 —— 那会让 BC 静默落到别的单元上。
    """
    dims = (2, 3, 4)
    assert int(_structured_cell_ids(np.array([0]), np.array([0]), np.array([0]), dims)[0]) == 0
    assert int(_structured_cell_ids(np.array([0]), np.array([0]), np.array([1]), dims)[0]) == 1
    assert int(_structured_cell_ids(np.array([0]), np.array([1]), np.array([0]), dims)[0]) == 4
    assert int(_structured_cell_ids(np.array([1]), np.array([0]), np.array([0]), dims)[0]) == 12


def test_structured_cell_ids_reject_out_of_range() -> None:
    dims = (2, 3, 4)
    with pytest.raises(MeshError, match="越界"):
        _structured_cell_ids(np.array([2]), np.array([0]), np.array([0]), dims)


@pytest.mark.parametrize(
    ("family", "expected"),
    [
        ("wall", BoundaryKind.WALL),
        ("symm", BoundaryKind.SYMMETRY),
        ("in", BoundaryKind.INLET),
        ("out", BoundaryKind.OUTLET),
        ("farfield", BoundaryKind.FARFIELD),
        ("WALL", BoundaryKind.WALL),
    ],
)
def test_family_names_map_to_kinds(family: str, expected: BoundaryKind) -> None:
    bc = _RawBC(name="bc", family=family, location="Vertex", point_range=())
    assert _kind_of(bc) is expected


def test_unknown_family_yields_none_instead_of_defaulting_to_wall() -> None:
    """认不出就返回 ``None`` —— 既不报错、也**绝不**静默当成 wall。

    这条在语义上比「报错」更强：报错只保证不会错用，而 ``None`` 把判定权交给
    算例 TOML（``case/build.py`` 遇到 ``kind is None`` 且未配置会直接报错）。
    为什么不再报错：各导出器的 family 命名差异极大（ICEM 的 ``FAR`` vs Pointwise 的
    ``farfield``），让网格层猜属于启发式；配置才是唯一真源。
    """
    bc = _RawBC(name="bc", family="mystery_zone", location="Vertex", point_range=())
    assert _kind_of(bc) is None


# ---------------------------------------------------------------------------
# 非结构路径：元素编号范围 → 面元素顶点 → 全局面号
# ---------------------------------------------------------------------------


def test_element_span_requires_two_values() -> None:
    """非结构 BC 的 PointRange 是元素编号范围，只有 2 个值。"""
    bc = _RawBC(name="x", family="in", location="FaceCenter", point_range=(1, 2, 3, 4, 5, 6))
    with pytest.raises(MeshError, match="需要 2 个"):
        _element_span(bc)


def test_match_vertices_converts_one_based_to_zero_based() -> None:
    """CGNS 顶点编号是 1-based，而键表是 0-based —— 差一会全盘错位。"""
    lookup = {(0, 1, 2): 42}
    block = np.array([[1, 2, 3]], dtype=np.int64)
    assert _match_vertices(block, lookup, name="b").tolist() == [42]


def test_match_vertices_is_order_insensitive() -> None:
    """面元素的顶点列出次序不可依赖，必须排序后再匹配。"""
    lookup = {(0, 1, 2): 7}
    block = np.array([[3, 1, 2]], dtype=np.int64)
    assert _match_vertices(block, lookup, name="b").tolist() == [7]


def test_match_vertices_reports_unmatched_element() -> None:
    """匹配不上要报错并指出是第几个面，便于定位。"""
    with pytest.raises(MeshError, match="找不到匹配"):
        _match_vertices(np.array([[9, 8, 7]], dtype=np.int64), {}, name="b")


def test_faces_in_span_crosses_multiple_element_sets() -> None:
    """范围跨两个元素集时逐集求交集 —— mix.cgns 的 OUT 就是这种情况。"""
    lookup = {(0, 1, 2): 10, (1, 2, 3): 11, (0, 1, 2, 3): 20, (1, 2, 3, 4): 21}
    element_sets = [
        ("tri", 1, 2, 3, np.array([1, 2, 3, 2, 3, 4], dtype=np.int64)),
        ("quad", 3, 4, 4, np.array([1, 2, 3, 4, 2, 3, 4, 5], dtype=np.int64)),
    ]
    ids = _faces_in_span((1, 4), element_sets, lookup, name="b")
    assert ids.tolist() == [10, 11, 20, 21]


def test_faces_in_span_can_take_a_sub_range() -> None:
    """只取范围内的一部分元素，不能整集全给。"""
    lookup = {(0, 1, 2): 10, (1, 2, 3): 11, (2, 3, 4): 12}
    element_sets = [("quad", 1, 3, 3, np.array([1, 2, 3, 2, 3, 4, 3, 4, 5], dtype=np.int64))]
    ids = _faces_in_span((2, 3), element_sets, lookup, name="b")
    assert ids.tolist() == [11, 12]


def test_faces_in_span_rejects_disjoint_range() -> None:
    element_sets = [("set", 1, 2, 3, np.zeros(6, dtype=np.int64))]
    with pytest.raises(MeshError, match="不与任何面元素集相交"):
        _faces_in_span((99, 100), element_sets, {}, name="b")


def test_patches_from_sets_builds_one_patch_per_named_set() -> None:
    """ICEM 式布局：每个具名面元素集 → 一个 patch，**节点名即 patch 名**。

    这是「按名字直取」的核心单元测试（不需要 CGNS 文件）：给两组四边形连接性，
    应当得到两个 patch，面号由顶点集合反查。``kind`` 走 ``_kind_from_label``：
    认得的名字填上，认不出的留 ``None``（网格层不猜，交给算例 TOML）。
    """
    from pycfd.mesh.cgns_bc import _patches_from_sets

    # 顶点编号在 CGNS 里是 1-based；lookup 的键是升序 0-based 顶点元组。
    quad_a = np.array([1, 2, 3, 4], dtype=np.int64)
    quad_b = np.array([2, 5, 6, 3], dtype=np.int64)
    element_sets = [
        ("FAR", 1, 1, 4, quad_a),
        ("WALL", 2, 2, 4, quad_b),
    ]
    lookup = {(0, 1, 2, 3): 7, (1, 2, 4, 5): 9}

    patches = _patches_from_sets(element_sets, lookup)

    assert [patch.name for patch in patches] == ["FAR", "WALL"]
    assert patches[0].face_index.tolist() == [7]
    assert patches[1].face_index.tolist() == [9]
    assert patches[0].kind is None, "FAR 不在已知名字表里，网格层不该猜"
    assert patches[1].kind is BoundaryKind.WALL
