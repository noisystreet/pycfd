"""网格缩放的测试（``mesh/transform.py``）。

重点是**按维度缩放**：长度 ×s、面积 ×s²、体积 ×s³，法向不动。
少乘一次方不会报错，只会让 CFL 步长偏大或体积失去意义，所以这里逐项钉住比值。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.transform import scale_mesh

_FACTOR = 1e-3  # mm -> m


def _mesh() -> object:
    return build_structured((3, 2), ((0.0, 1.0), (0.0, 2.0)), DEFAULT_RUNTIME)


def test_scale_mesh_preserves_ratios_per_dimension() -> None:
    """体积 ×s³、面积 ×s²、中心 ×s，且法向逐位不变。"""
    mesh = _mesh()
    scaled = scale_mesh(mesh, _FACTOR)  # type: ignore[arg-type]

    assert torch.allclose(scaled.cells.volume, mesh.cells.volume * _FACTOR**3)  # type: ignore[attr-defined]
    assert torch.allclose(scaled.cells.center, mesh.cells.center * _FACTOR)  # type: ignore[attr-defined]
    assert torch.allclose(scaled.faces.area, mesh.faces.area * _FACTOR**2)  # type: ignore[attr-defined]
    assert torch.allclose(scaled.faces.center, mesh.faces.center * _FACTOR)  # type: ignore[attr-defined]
    # 法向是单位向量，缩放后仍是单位向量 —— 乘了因子会让 ‖n‖ 变成 s 或 1/s
    assert torch.equal(scaled.faces.normal, mesh.faces.normal)  # type: ignore[attr-defined]


def test_scale_mesh_keeps_topology_unchanged() -> None:
    """缩放只改几何量：面/单元编号、patch 面号、形状都不动。"""
    mesh = _mesh()
    scaled = scale_mesh(mesh, _FACTOR)  # type: ignore[arg-type]

    assert torch.equal(scaled.faces.owner, mesh.faces.owner)  # type: ignore[attr-defined]
    assert torch.equal(scaled.faces.neighbor, mesh.faces.neighbor)  # type: ignore[attr-defined]
    assert scaled.shape == mesh.shape  # type: ignore[attr-defined]
    assert len(scaled.patches) == len(mesh.patches)  # type: ignore[attr-defined]
    for before, after in zip(mesh.patches, scaled.patches, strict=True):  # type: ignore[attr-defined]
        assert before.name == after.name
        assert torch.equal(before.face_index, after.face_index)


def test_scale_mesh_identity_returns_same_object() -> None:
    """``factor == 1.0`` 时原样返回，不做无谓复制。"""
    mesh = _mesh()
    assert scale_mesh(mesh, 1.0) is mesh  # type: ignore[arg-type]


@pytest.mark.parametrize("factor", [0.0, -1e-3])
def test_scale_mesh_rejects_non_positive(factor: float) -> None:
    """零或负因子会让体积与面积失去意义，必须报错。"""
    mesh = _mesh()
    with pytest.raises(ValueError, match="scale 必须 > 0"):
        scale_mesh(mesh, factor)  # type: ignore[arg-type]


def test_scale_mesh_preserves_total_volume_ratio() -> None:
    """总体积的比值也必须是 s³ —— 防止只缩了部分单元。"""
    mesh = _mesh()
    scaled = scale_mesh(mesh, _FACTOR)  # type: ignore[arg-type]

    before = float(mesh.cells.volume.sum())  # type: ignore[attr-defined]
    after = float(scaled.cells.volume.sum())  # type: ignore[attr-defined]
    assert after == pytest.approx(before * _FACTOR**3, rel=1e-12)
