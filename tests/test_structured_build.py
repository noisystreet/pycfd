"""结构化网格生成器（``build_structured``）的测试。

用可手算的规则网格做基准：体积、面数、patch 面数都能一眼核对。

**体积断言是关键**：顶点编号与单元连接一旦错位，几何不会报错，而是静默算错
（元测里就踩过 —— 顶点顺序取成 k 最快，面心落在 0.5/1.5 而不是坐标平面上）。
"""

from __future__ import annotations

import pytest

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.check import check_mesh
from pycfd.mesh.loaders import build_structured


def test_1d_volume_and_face_counts() -> None:
    """10 单元 1D：体积 1，内部面 9，边界面 2 + 4×10。"""
    mesh = build_structured((10,), ((0.0, 1.0),), DEFAULT_RUNTIME)

    assert len(mesh.cells) == 10
    assert abs(float(mesh.cells.volume.sum()) - 1.0) < 1e-12
    assert mesh.faces.n_interior == 9
    assert len(mesh.faces) - mesh.faces.n_interior == 42


def test_2d_volume_and_face_counts() -> None:
    """4×3 的 2D 网格：体积 2，内部面 9+8=17，边界面 6+8+24=38。"""
    mesh = build_structured((4, 3), ((0.0, 1.0), (0.0, 2.0)), DEFAULT_RUNTIME)

    assert len(mesh.cells) == 12
    assert abs(float(mesh.cells.volume.sum()) - 2.0) < 1e-12
    assert mesh.faces.n_interior == 17
    assert len(mesh.faces) - mesh.faces.n_interior == 38


def test_3d_unit_cube() -> None:
    mesh = build_structured((2, 2, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)

    assert len(mesh.cells) == 8
    assert abs(float(mesh.cells.volume.sum()) - 1.0) < 1e-12
    assert mesh.faces.n_interior == 12
    assert len(mesh.faces) - mesh.faces.n_interior == 24


@pytest.mark.parametrize("shape", [(10,), (4, 3), (2, 2, 2)])
def test_patches_cover_all_boundary_faces(shape: tuple[int, ...]) -> None:
    """六组 patch 必须正好覆盖全部边界面，不重不漏。

    ``validate_patches`` 会挡住重叠，这里再断言「合计等于总数」——
    只挡重叠而不查漏，少切一组 patch 也能通过。
    """
    bounds = tuple((0.0, 1.0) for _ in shape)
    mesh = build_structured(shape, bounds, DEFAULT_RUNTIME)

    assert [p.name for p in mesh.patches] == [
        "x_min",
        "x_max",
        "y_min",
        "y_max",
        "z_min",
        "z_max",
    ]
    total = sum(len(p) for p in mesh.patches)
    assert total == len(mesh.faces) - mesh.faces.n_interior


@pytest.mark.parametrize("shape", [(10,), (4, 3), (2, 2, 2)])
def test_generated_mesh_passes_self_check(shape: tuple[int, ...]) -> None:
    bounds = tuple((0.0, 1.0) for _ in shape)
    assert check_mesh(build_structured(shape, bounds, DEFAULT_RUNTIME)) == ()


def test_1d_index_matches_generation() -> None:
    """1D 下 ``index(i)`` 就是全局编号，且单元中心沿 x 等间距递增。"""
    mesh = build_structured((5,), ((0.0, 1.0),), DEFAULT_RUNTIME)

    assert [mesh.index(i) for i in range(5)] == [0, 1, 2, 3, 4]
    xs = mesh.cells.center[:, 0].tolist()
    assert xs == sorted(xs), "单元中心应随 i 单调递增，否则编号与几何错位"
    assert abs(xs[1] - xs[0] - 0.2) < 1e-12


def test_shape_longer_than_three_is_rejected() -> None:
    with pytest.raises(ValueError, match="1 / 2 / 3"):
        build_structured((2, 2, 2, 2), ((0.0, 1.0),) * 4, DEFAULT_RUNTIME)


def test_bounds_length_must_match_shape() -> None:
    with pytest.raises(ValueError, match="bounds 长度"):
        build_structured((4, 3), ((0.0, 1.0),), DEFAULT_RUNTIME)


def test_non_positive_extent_is_rejected() -> None:
    with pytest.raises(ValueError, match="max 必须大于 min"):
        build_structured((4,), ((1.0, 1.0),), DEFAULT_RUNTIME)


def test_non_positive_shape_is_rejected() -> None:
    with pytest.raises(ValueError, match="必须 >= 1"):
        build_structured((0,), ((0.0, 1.0),), DEFAULT_RUNTIME)
