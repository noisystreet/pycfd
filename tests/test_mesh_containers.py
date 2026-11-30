"""网格容器测试：`StructuredMesh` / `UnstructuredMesh` 与边界分组校验。

这两个容器是 ``solver/`` 唯一能看见的网格形态（DATA_MODEL §4.5），因此这里只测
**契约本身**：索引映射、形状一致性、边界分组自洽。几何正确性由
``test_mesh_geometry.py`` 与 ``test_mesh_loaders.py`` 覆盖。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.mesh.boundary import BoundaryKind, BoundaryPatch
from pycfd.mesh.cells import Cells
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces
from pycfd.mesh.unstructured import UnstructuredMesh


def _faces(n: int) -> Faces:
    """n 张面，几何量取占位值：容器测试不关心面积与法向。"""
    return Faces(
        owner=torch.zeros(n, dtype=torch.int64),
        neighbor=torch.zeros(n, dtype=torch.int64),
        area=torch.ones(n, dtype=torch.float64),
        normal=torch.zeros((n, 3), dtype=torch.float64),
        center=torch.zeros((n, 3), dtype=torch.float64),
        is_boundary=torch.zeros(n, dtype=torch.bool),
    )


def test_n_interior_is_cached_but_consistent_with_is_boundary() -> None:
    """``n_interior`` 在构造期算好（热路径零 D2H 同步），但它必须与 ``is_boundary`` 一致。

    这个缓存是个陷阱：``Faces`` 是 frozen，张量却仍可原地改。若有人构造后
    原地翻转 ``is_boundary``，缓存会静默失真 —— 这条断言是那种改法的报警器。
    """
    n, n_boundary = 10, 3
    is_boundary = torch.zeros(n, dtype=torch.bool)
    is_boundary[n - n_boundary :] = True
    faces = Faces(
        owner=torch.zeros(n, dtype=torch.int64),
        neighbor=torch.zeros(n, dtype=torch.int64),
        area=torch.ones(n, dtype=torch.float64),
        normal=torch.zeros((n, 3), dtype=torch.float64),
        center=torch.zeros((n, 3), dtype=torch.float64),
        is_boundary=is_boundary,
    )

    assert faces.n_interior == n - n_boundary
    assert faces.n_interior == int((~faces.is_boundary).sum())
    assert isinstance(faces.n_interior, int)


def _cells(n: int) -> Cells:
    """n 个单元，体积恒为 1（正性由 check.py 负责，这里只需形状对）。"""
    return Cells(
        volume=torch.ones(n, dtype=torch.float64),
        center=torch.zeros((n, 3), dtype=torch.float64),
    )


def _patch(name: str, face_index: list[int]) -> BoundaryPatch:
    return BoundaryPatch(
        name=name,
        kind=BoundaryKind.WALL,
        face_index=torch.tensor(face_index, dtype=torch.int64),
    )


def _structured(shape: tuple[int, ...]) -> StructuredMesh:
    n_cells = 1
    for extent in shape:
        n_cells *= extent
    return StructuredMesh(faces=_faces(0), cells=_cells(n_cells), shape=shape)


# ---------------------------------------------------------------------------
# StructuredMesh：逻辑索引
# ---------------------------------------------------------------------------


def test_structured_1d_index_is_identity() -> None:
    """1D 下全局编号就是 i 本身。"""
    mesh = _structured((4,))
    assert mesh.dim == 1
    assert [mesh.index(i) for i in range(4)] == [0, 1, 2, 3]


def test_structured_1d_rejects_j_and_k() -> None:
    """1D 网格传 j / k 是调用方错误，必须报错而不是静默忽略。"""
    mesh = _structured((4,))
    with pytest.raises(IndexError):
        mesh.index(0, j=1)
    with pytest.raises(IndexError):
        mesh.index(0, k=1)


def test_structured_2d_index_is_k_fastest() -> None:
    """2D：id = j + ny*i，即 y 变化最快（与 build_structured 的单元排序一致）。"""
    mesh = _structured((3, 2))
    assert mesh.dim == 2
    assert mesh.index(0, 0) == 0
    assert mesh.index(0, 1) == 1
    assert mesh.index(2, 0) == 4
    assert mesh.index(2, 1) == 5


def test_structured_3d_index_is_k_fastest() -> None:
    """3D：id = k + nz*(j + ny*i)，即 z 变化最快。"""
    mesh = _structured((2, 2, 2))
    assert mesh.index(1, 1, 1) == 7
    assert mesh.index(0, 1, 0) == 2
    assert mesh.index(0, 0, 1) == 1


def test_structured_index_out_of_range_raises() -> None:
    """越界必须报错，否则会静默取到别的单元的数据。"""
    mesh = _structured((3, 2))
    with pytest.raises(IndexError):
        mesh.index(3, 0)
    with pytest.raises(IndexError):
        mesh.index(0, 2)
    with pytest.raises(IndexError):
        mesh.index(-1)


def test_structured_shape_must_match_cell_count() -> None:
    """shape 乘积与单元数不符是构造期错误。"""
    with pytest.raises(ValueError):
        StructuredMesh(faces=_faces(0), cells=_cells(5), shape=(3, 2))


def test_structured_rejects_dim_out_of_range() -> None:
    """只支持 1D / 2D / 3D。"""
    with pytest.raises(ValueError):
        StructuredMesh(faces=_faces(0), cells=_cells(1), shape=(1, 1, 1, 1))


def test_structured_rejects_non_positive_extent() -> None:
    """任一维为 0 意味着空网格，不接受。"""
    with pytest.raises(ValueError):
        StructuredMesh(faces=_faces(0), cells=_cells(0), shape=(0,))


# ---------------------------------------------------------------------------
# UnstructuredMesh：字段与默认值
# ---------------------------------------------------------------------------


def test_unstructured_len_is_cell_count() -> None:
    mesh = UnstructuredMesh(faces=_faces(0), cells=_cells(7))
    assert len(mesh) == 7


def test_unstructured_patches_default_to_empty() -> None:
    """CGNS 的 BC 树尚未读取，因此默认允许空 patch 列表。"""
    mesh = UnstructuredMesh(faces=_faces(0), cells=_cells(1))
    assert mesh.patches == ()


# ---------------------------------------------------------------------------
# 边界分组校验（边界条件重复施加是静默错误，必须挡住）
# ---------------------------------------------------------------------------


def test_patches_accept_disjoint_face_sets() -> None:
    patches = (_patch("left", [0, 1]), _patch("right", [2]))
    mesh = UnstructuredMesh(faces=_faces(3), cells=_cells(1), patches=patches)
    assert len(mesh.patches) == 2


def test_patches_reject_duplicate_name() -> None:
    """同名 patch 会让算例的 [boundary.<name>] 无法唯一定位。"""
    patches = (_patch("wall", [0]), _patch("wall", [1]))
    with pytest.raises(ValueError):
        UnstructuredMesh(faces=_faces(2), cells=_cells(1), patches=patches)


def test_patches_reject_out_of_range_face() -> None:
    """面编号越界指向不存在的面。"""
    patches = (_patch("wall", [2]),)
    with pytest.raises(ValueError):
        UnstructuredMesh(faces=_faces(2), cells=_cells(1), patches=patches)


def test_patches_reject_face_in_two_patches() -> None:
    """同一张面出现在两个 patch 会重复施加边界条件。"""
    patches = (_patch("left", [0]), _patch("right", [0]))
    with pytest.raises(ValueError):
        UnstructuredMesh(faces=_faces(2), cells=_cells(1), patches=patches)
