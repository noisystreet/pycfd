"""网格容器与几何度量测试（docs/DATA_MODEL.md §4）。

用**可手算的**单位立方体做基准：体积 1、每个面面积 1、法向沿坐标轴。
这样「算对没算对」不依赖参考实现，可以直接核对。

重点覆盖三个静默失效点：
1. 内部面 ``neighbor == -1`` 若不切片，会散射到最后一个单元；
2. 法向方向写反（显式推进仍「看起来能跑」）；
3. 非规则单元的形心不等于顶点平均。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.errors import MeshError
from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.cells import Cells
from pycfd.mesh.check import (
    check_boundary_faces_are_last,
    check_cell_volumes,
    check_face_areas,
    check_face_orientation,
    check_neighbor_matches_is_boundary,
    check_normal_is_unit,
    check_total_volume,
)
from pycfd.mesh.metrics import cell_volume_from_faces, polygon_area_normal_center
from pycfd.mesh.topology import Faces


def _t(data: object) -> torch.Tensor:
    """用默认 Runtime 构造张量（统一 dtype/device）。"""
    return DEFAULT_RUNTIME.tensor(data)


def _faces_from_quads(
    quads: list[list[int]],
    coords: torch.Tensor,
    owner: list[int],
    neighbor: list[int],
) -> Faces:
    """由四边形顶点编号构造 Faces，几何量按契约计算。"""
    verts = coords[_t(quads)]  # (nf, 4, 3)
    area, normal, center = polygon_area_normal_center(verts)
    neighbor_t = _t(neighbor)
    return Faces(
        owner=_t(owner),
        neighbor=neighbor_t,
        area=area,
        normal=normal,
        center=center,
        is_boundary=neighbor_t < 0,
    )


# 单位立方体 [0,1]^3 的 8 个顶点，编号 = i + 2*j + 4*k
CUBE_COORDS = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 1.0],
    [0.0, 1.0, 1.0],
]

# 6 个面，顶点按「从外看逆时针」排列 —— 因此面积向量朝外
CUBE_QUADS = [
    [0, 4, 7, 3],  # x-
    [1, 2, 6, 5],  # x+
    [0, 1, 5, 4],  # y-
    [2, 3, 7, 6],  # y+
    [0, 3, 2, 1],  # z-
    [4, 5, 6, 7],  # z+
]

# 每个面的外法向，用于核对符号
CUBE_OUTWARD = [
    (-1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, -1.0),
    (0.0, 0.0, 1.0),
]


def _single_cube() -> tuple[Faces, Cells]:
    """单立方体网格：6 个边界面，1 个单元。"""
    coords = _t(CUBE_COORDS)
    faces = _faces_from_quads(CUBE_QUADS, coords, owner=[0] * 6, neighbor=[-1] * 6)
    volume = cell_volume_from_faces(faces, n_cells=1)
    cells = Cells(volume=volume, center=_t([[0.5, 0.5, 0.5]]))
    return faces, cells


# ---------------------------------------------------------------------------
# 面几何
# ---------------------------------------------------------------------------


def test_face_area_is_one_for_unit_cube() -> None:
    """单位立方体每个面面积都是 1。"""
    faces, _ = _single_cube()
    assert torch.allclose(faces.area, torch.ones(6, dtype=torch.float64))


def test_face_normals_point_outward() -> None:
    """法向必须与已知外法向一致 —— 检验顶点绕序约定。"""
    faces, _ = _single_cube()
    expected = _t([list(n) for n in CUBE_OUTWARD])
    assert torch.allclose(faces.normal, expected)


def test_face_center_is_geometric_centroid() -> None:
    """单位立方体的第 0 个面（x=0 平面）面心应为 (0, 0.5, 0.5)。"""
    faces, _ = _single_cube()
    assert torch.allclose(faces.center[0], _t([0.0, 0.5, 0.5]))


def test_triangle_and_quad_share_one_code_path() -> None:
    """三角形面走同一函数：面积应为 0.5（半个单位正方形）。"""
    coords = _t([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    area, normal, _ = polygon_area_normal_center(coords.unsqueeze(0))
    assert area.shape == (1,)
    assert torch.allclose(area, _t([0.5]))
    assert torch.allclose(normal[0], _t([0.0, 0.0, 1.0]))


def test_degenerate_face_yields_zero_normal_not_nan() -> None:
    """退化面（三点共线）面积为 0，法向为零向量而不是 NaN。"""
    coords = _t([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    area, normal, _ = polygon_area_normal_center(coords.unsqueeze(0))
    assert torch.allclose(area, _t([0.0]))
    assert not torch.isnan(normal).any()


# ---------------------------------------------------------------------------
# 单元体积
# ---------------------------------------------------------------------------


def test_volume_of_unit_cube_is_one() -> None:
    """散度定理算出的单位立方体体积必须是 1。"""
    _, cells = _single_cube()
    assert torch.allclose(cells.volume, torch.ones(1, dtype=torch.float64))


def test_two_cells_split_one_internal_face() -> None:
    """两单元共享一个内部面：体积各为 1，内部面的 neighbor 指向第二个单元。

    这条直接检验「边界面 neighbor=-1 必须切片」，否则 -1 会散射到最后一个单元，
    让 cell1 的体积被多算。
    """
    coords = _t(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [2.0, 0.0, 1.0],
            [2.0, 1.0, 1.0],
        ]
    )
    quads = [
        [1, 2, 6, 5],  # 内部面 x=1，normal 指向 +x
        [0, 4, 7, 3],  # cell0 x-
        [0, 1, 5, 4],  # cell0 y-
        [2, 3, 7, 6],  # cell0 y+
        [0, 3, 2, 1],  # cell0 z-
        [4, 5, 6, 7],  # cell0 z+
        [8, 9, 11, 10],  # cell1 x+
        [1, 8, 10, 5],  # cell1 y-
        [9, 2, 6, 11],  # cell1 y+
        [1, 2, 9, 8],  # cell1 z-
        [5, 10, 11, 6],  # cell1 z+
    ]
    owner = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    neighbor = [1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]

    faces = _faces_from_quads(quads, coords, owner=owner, neighbor=neighbor)
    volume = cell_volume_from_faces(faces, n_cells=2)

    assert torch.allclose(volume, torch.ones(2, dtype=torch.float64))
    assert faces.n_interior == 1
    # 内部面法向由 owner 指向 neighbor：+x
    assert torch.allclose(faces.normal[0], _t([1.0, 0.0, 0.0]))


# ---------------------------------------------------------------------------
# 自检：必须真的能报错
# ---------------------------------------------------------------------------


def test_checks_pass_on_valid_mesh() -> None:
    """合法网格上所有自检都应通过。"""
    faces, cells = _single_cube()
    check_cell_volumes(cells)
    check_face_areas(faces)
    check_normal_is_unit(faces)
    check_face_orientation(faces, cells)
    check_boundary_faces_are_last(faces)
    check_neighbor_matches_is_boundary(faces)
    check_total_volume(cells, expected=1.0)


def test_check_detects_non_positive_volume() -> None:
    """非正体积必须报错，且消息含单元编号。"""
    cells = Cells(volume=_t([1.0, -0.5]), center=_t([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    with pytest.raises(MeshError, match="非正体积"):
        check_cell_volumes(cells)


def test_check_detects_reversed_internal_normal() -> None:
    """内部面法向反号必须被捕获 —— 这是「看起来能跑」的典型错误。"""
    coords = _t(CUBE_COORDS)
    faces = _faces_from_quads(CUBE_QUADS, coords, owner=[0] * 6, neighbor=[-1] * 6)
    # 立方体 x- 面的外法向是 -x；把 neighbor 放在 +x 侧，该法向便与
    # 「owner → neighbor」相反 —— 正是要检测的错误情形。
    reversed_face = Faces(
        owner=_t([0]),
        neighbor=_t([1]),
        area=faces.area[0:1],
        normal=faces.normal[0:1],
        center=faces.center[0:1],
        is_boundary=_t([False]),
    )
    cells = Cells(volume=_t([1.0, 1.0]), center=_t([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    with pytest.raises(MeshError, match="法向方向错误"):
        check_face_orientation(reversed_face, cells, strict_geometric=True)


def test_check_accepts_correctly_oriented_internal_normal() -> None:
    """方向正确的内部面必须放行。

    与上一条互为对照：只有「该报错的报错、该放行的放行」，这条检查才可信。
    若只测「会报错」，一个恒抛异常的假检查也能通过测试。
    """
    coords = _t(CUBE_COORDS)
    faces = _faces_from_quads(CUBE_QUADS, coords, owner=[0] * 6, neighbor=[-1] * 6)
    correct = Faces(
        owner=_t([0]),
        neighbor=_t([1]),
        area=faces.area[0:1],
        normal=-faces.normal[0:1],  # 翻成 +x，与 owner→neighbor 同向
        center=faces.center[0:1],
        is_boundary=_t([False]),
    )
    cells = Cells(volume=_t([1.0, 1.0]), center=_t([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    check_face_orientation(correct, cells, strict_geometric=True)


def test_check_detects_boundary_face_not_last() -> None:
    """边界面跑到内部面区间必须被捕获（性能契约被破坏）。"""
    coords = _t(CUBE_COORDS)
    faces = _faces_from_quads(CUBE_QUADS, coords, owner=[0] * 6, neighbor=[-1] * 6)
    bad = Faces(
        owner=faces.owner,
        neighbor=_t([-1, 1, -1, -1, -1, -1]),
        area=faces.area,
        normal=faces.normal,
        center=faces.center,
        is_boundary=_t([False, True, False, False, False, False]),
    )
    with pytest.raises(MeshError, match="面排序违反"):
        check_boundary_faces_are_last(bad)


def test_check_detects_is_boundary_mismatch() -> None:
    """is_boundary 与 neighbor 不同步必须被捕获（冗余字段的保险）。"""
    coords = _t(CUBE_COORDS)
    faces = _faces_from_quads(CUBE_QUADS, coords, owner=[0] * 6, neighbor=[-1] * 6)
    bad = Faces(
        owner=faces.owner,
        neighbor=faces.neighbor,
        area=faces.area,
        normal=faces.normal,
        center=faces.center,
        is_boundary=_t([False] * 6),
    )
    with pytest.raises(MeshError, match="is_boundary 与 neighbor 不一致"):
        check_neighbor_matches_is_boundary(bad)


def test_check_detects_wrong_total_volume() -> None:
    """总体积与期望不符必须报错（读错拓扑的主要判据）。"""
    _, cells = _single_cube()
    with pytest.raises(MeshError, match="总体积不符"):
        check_total_volume(cells, expected=2.0)


def test_faces_rejects_bad_shape() -> None:
    """容器自身要做形状校验，避免形状错误流到求解器里才炸。"""
    with pytest.raises(ValueError, match="normal 期望 shape"):
        Faces(
            owner=_t([0]),
            neighbor=_t([-1]),
            area=_t([1.0]),
            normal=_t([[1.0, 0.0]]),
            center=_t([[0.0, 0.0, 0.0]]),
            is_boundary=_t([True]),
        )
