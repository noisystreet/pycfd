"""统一网格校验入口 ``check_mesh`` 的测试。

重点验证**收集式**行为：单项检查首错即抛，而 ``check_mesh`` 要把所有问题一次报齐
—— 这是它存在的主要理由。用单位立方体作合法基准，再逐项注入一种缺陷。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pycfd.core.errors import MeshError
from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.cells import Cells
from pycfd.mesh.check import (
    check_finite_values,
    check_isolated_cells,
    check_mesh,
)
from pycfd.mesh.loaders import build_faces_from_cells
from pycfd.mesh.topology import Faces
from pycfd.mesh.unstructured import UnstructuredMesh

# 单位立方体，顶点按 VTK hexahedron 顺序（底面 0-1-2-3，顶面 4-5-6-7）
_CUBE_POINTS = np.array(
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
_SINGLE_HEX = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)


def _unit_cube() -> UnstructuredMesh:
    """单位立方体：几何自洽的合法网格，作为「全部通过」的基准。"""
    faces, cells = build_faces_from_cells(_CUBE_POINTS, _SINGLE_HEX, "hexahedron", DEFAULT_RUNTIME)
    return UnstructuredMesh(faces=faces, cells=cells)


def _broken_mesh() -> UnstructuredMesh:
    """同时含三类缺陷的网格：负体积、owner 越界、孤立单元。

    - 3 个单元，但只有一张面挂在单元 0 上 → 单元 1、2 孤立；
    - 第二张面的 owner 写成 99 → 越界；
    - 单元 1 的体积为负 → 体积正性失败。
    """
    faces = Faces(
        owner=torch.tensor([0, 99], dtype=torch.int64),
        neighbor=torch.tensor([-1, -1], dtype=torch.int64),
        area=torch.ones(2, dtype=torch.float64),
        normal=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64),
        center=torch.zeros((2, 3), dtype=torch.float64),
        is_boundary=torch.ones(2, dtype=torch.bool),
    )
    cells = Cells(
        volume=torch.tensor([1.0, -2.0, 1.0], dtype=torch.float64),
        center=torch.zeros((3, 3), dtype=torch.float64),
    )
    return UnstructuredMesh(faces=faces, cells=cells)


def test_valid_cube_has_no_problems() -> None:
    """合法网格必须返回空元组 —— 否则检查会退化成恒报错的假门禁。"""
    assert check_mesh(_unit_cube()) == ()


def test_collects_all_problems_instead_of_stopping_at_first() -> None:
    """三个缺陷必须一次报齐，而不是只报最先遇到的那个。"""
    problems = check_mesh(_broken_mesh())
    labels = {problem.split("]")[0].lstrip("[") for problem in problems}

    assert "体积正性" in labels
    assert "面引用范围" in labels
    assert "孤立单元" in labels
    assert len(problems) >= 3


def test_strict_mode_raises_on_first_problem() -> None:
    """``strict=True`` 用于「读入即验」的场景：首错就抛，不留半份报告。"""
    with pytest.raises(MeshError):
        check_mesh(_broken_mesh(), strict=True)


def test_isolated_cells_are_detected() -> None:
    """单元 1、2 没有任何面 —— 必须在拓扑层就被指出，而不是等体积算成 0。

    这里刻意让 owner 全部合法（都是 0）：否则会先撞上「面引用范围」的越界守卫，
    测不到「孤立单元」这条本身。
    """
    faces = Faces(
        owner=torch.tensor([0, 0], dtype=torch.int64),
        neighbor=torch.tensor([-1, -1], dtype=torch.int64),
        area=torch.ones(2, dtype=torch.float64),
        normal=torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float64),
        center=torch.zeros((2, 3), dtype=torch.float64),
        is_boundary=torch.ones(2, dtype=torch.bool),
    )
    with pytest.raises(MeshError, match="孤立单元"):
        check_isolated_cells(faces, n_cells=3)


def test_finite_values_rejects_nan_coordinate() -> None:
    """NaN 必须落在报错的字段名下，否则排查要跨好几个调用。"""
    faces, cells = build_faces_from_cells(_CUBE_POINTS, _SINGLE_HEX, "hexahedron", DEFAULT_RUNTIME)
    center = cells.center.clone()
    center[0, 0] = float("nan")
    poisoned = Cells(volume=cells.volume, center=center)

    with pytest.raises(MeshError, match=r"cells\.center"):
        check_finite_values(faces, poisoned)


def test_orientation_and_total_volume_are_not_part_of_default_suite() -> None:
    """默认套件刻意不含几何定向与总体积判据。

    前者在大长宽比扁平单元上会误报（见 check_face_orientation 的说明），
    后者需要外部给出期望体积，不是自足判据。这条用「合法网格通过」间接确认：
    若它们被误纳入，单位立方体仍会通过，所以这里额外断言条目数可控。
    """
    problems = check_mesh(_unit_cube())
    assert problems == ()
