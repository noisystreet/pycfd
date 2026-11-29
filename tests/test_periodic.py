"""``periodic`` 边界：几何配对与 ghost 状态。

周期边界的本质是「对侧 patch 上几何对应的单元就是我的邻居」。测试分三层：

1. **几何配对**（:func:`pycfd.mesh.boundary.match_periodic_faces`）—— 面数是否等、
   形心平移后是否重合、法向是否反向、是否一一对应；
2. **ghost 取值**（``_ghost_for``）—— 必须取对侧单元的状态，而不是零梯度或镜像；
3. **接线**（``build_boundary_regions``）—— ``[boundary.<name>].pair`` 是否真的被
   解析成 ``pair_owner``。

第 2 层是重点：零梯度与周期在**均匀场**下给出完全相同的 ghost，只有非均匀场才能
区分二者 —— 所以这里刻意用沿 x 线性变化的密度。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pycfd.case import load_case
from pycfd.case.build import build_boundary_regions, build_mesh
from pycfd.core.runtime import DEFAULT_RUNTIME, Runtime
from pycfd.mesh.boundary import match_periodic_faces
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.bc import BoundaryRegion, _ghost_for
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive

_GAMMA = 1.4


def _mesh(n: int = 4) -> StructuredMesh:
    """``n`` 单元 1D 网格：两端各一张面，是测周期的最小场景。"""
    return build_structured((n,), ((0.0, 1.0),), DEFAULT_RUNTIME)


def _patch_faces(mesh: StructuredMesh, name: str) -> torch.Tensor:
    for patch in mesh.patches:
        if patch.name == name:
            return patch.face_index
    raise AssertionError(f"网格没有 patch {name!r}；现有 {[p.name for p in mesh.patches]}")


def _linear_density_field(mesh: StructuredMesh) -> Conserved:
    """沿 x 线性分布的密度：单元 i 的 ``ρ = 1 + i``。

    用非均匀场是刻意的 —— 均匀场下「周期」与「零梯度」的 ghost 无法区分。
    """
    n = len(mesh.cells)
    prim = Primitive(
        rho=DEFAULT_RUNTIME.tensor([1.0 + float(i) for i in range(n)]),
        vel=DEFAULT_RUNTIME.tensor([[0.0, 0.0, 0.0] for _ in range(n)]),
        p=DEFAULT_RUNTIME.tensor([1.0] * n),
        T=DEFAULT_RUNTIME.tensor([1.0] * n),
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)


def test_match_periodic_faces_pairs_opposite_ends() -> None:
    """1D 网格两端互为周期：每张面配到对侧那张面。"""
    mesh = _mesh()
    a = _patch_faces(mesh, "x_min")
    b = _patch_faces(mesh, "x_max")

    paired = match_periodic_faces(mesh.faces, a, b, tolerance=1e-9)

    assert paired.shape == a.shape
    # 1D 网格每端只有一张面，配对结果必须就是对侧那一张。
    assert torch.equal(paired, b)


def test_match_periodic_faces_rejects_unequal_counts() -> None:
    """两侧面数不等直接报错，不做「能配多少配多少」的降级。"""
    mesh = _mesh()
    a = _patch_faces(mesh, "x_min")
    b = torch.cat([_patch_faces(mesh, "x_max"), _patch_faces(mesh, "y_min")])

    with pytest.raises(ValueError, match="面数必须相等"):
        match_periodic_faces(mesh.faces, a, b, tolerance=1e-9)


def test_match_periodic_faces_rejects_nonpositive_tolerance() -> None:
    mesh = _mesh()
    a = _patch_faces(mesh, "x_min")
    b = _patch_faces(mesh, "x_max")

    with pytest.raises(ValueError, match="tolerance 必须 > 0"):
        match_periodic_faces(mesh.faces, a, b, tolerance=0.0)


def test_periodic_ghost_takes_opposite_cell() -> None:
    """``x_min`` 的 ghost 必须等于 ``x_max`` 内侧单元的状态。

    这是周期与零梯度的分水岭：零梯度会给 ``x_min`` 自己的 owner 状态（``ρ = 1``），
    而周期给的是对侧单元（``ρ = 4``）。
    """
    mesh = _mesh(4)
    conserved = _linear_density_field(mesh)

    a = _patch_faces(mesh, "x_min")
    b = _patch_faces(mesh, "x_max")
    paired = match_periodic_faces(mesh.faces, a, b, tolerance=1e-9)
    pair_owner = mesh.faces.owner[paired]

    region = BoundaryRegion(kind="periodic", face_index=a, pair_owner=pair_owner)
    ghost = _ghost_for(
        region, conserved, IdealGas(gamma=_GAMMA), mesh.faces.owner[a], mesh.faces.normal[a]
    )

    expected = conserved.q[mesh.faces.owner[b]]
    assert torch.allclose(ghost, expected)
    # 反向确认：这不是零梯度（自己的 owner 状态）
    own = conserved.q[mesh.faces.owner[a]]
    assert not torch.allclose(ghost, own), "ghost 退化成了零梯度 —— 配对没生效"


def test_periodic_region_requires_pair_owner() -> None:
    """``periodic`` 缺 ``pair_owner`` 是配置错误，不能悄悄退化成零梯度。"""
    mesh = _mesh()
    with pytest.raises(ValueError, match="必须给出 pair_owner"):
        BoundaryRegion(kind="periodic", face_index=_patch_faces(mesh, "x_min"))


def test_non_periodic_region_rejects_pair_owner() -> None:
    """其它边界类型给 ``pair_owner`` 是误配 —— 它不会失效，而是根本不该存在。"""
    mesh = _mesh()
    with pytest.raises(ValueError, match="只对 periodic 生效"):
        BoundaryRegion(
            kind="wall",
            face_index=_patch_faces(mesh, "x_min"),
            pair_owner=torch.zeros(1, dtype=torch.long),
        )


def test_periodic_pair_owner_length_must_match_face_count() -> None:
    mesh = _mesh()
    face_index = _patch_faces(mesh, "x_min")
    with pytest.raises(ValueError, match="等长"):
        BoundaryRegion(
            kind="periodic",
            face_index=face_index,
            pair_owner=torch.zeros(3, dtype=torch.long),  # 1 张面却给了 3 个 owner
        )


_CASE = """\
schema_version = 1
name = "periodic_wire"

[mesh]
kind = "structured"
dim = 1
nx = 4
x_min = 0.0
x_max = 1.0

[physics]
model = "euler"
gamma = 1.4

[initial]
kind = "uniform"
[initial.state]
rho = 1.0
u = 0.0
p = 1.0

[boundary.x_min]
kind = "periodic"
pair = "x_max"

[boundary.x_max]
kind = "periodic"
pair = "x_min"

[time]
scheme = "rk4"
cfl = 0.5
t_end = 0.01

[numerics]
flux = "hllc"
reconstruction = "first_order"

[output]
dir = "out"
format = "vts"
"""


def test_build_boundary_regions_fills_pair_owner(tmp_path: Path) -> None:
    """端到端：``[boundary.x_min].pair`` 必须真的变成 ``pair_owner``。

    这条测的是接线而不是算法 —— 若 ``case/`` 忘了传 ``pair_owner``，
    ``BoundaryRegion`` 的 ``__post_init__`` 会拦下，但更早的失败方式是
    干脆没走到构造（例如 ``periodic`` 不在 ``_M1_SUPPORTED`` 里）。
    """
    source = tmp_path / "case.toml"
    source.write_text(_CASE, encoding="utf-8")
    case = load_case(source)

    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)
    regions = build_boundary_regions(case, mesh)

    periodic = [region for region in regions if region.kind == "periodic"]
    assert len(periodic) == 2, f"期望两端都是 periodic，实际 {[(r.kind) for r in regions]}"
    for region in periodic:
        assert region.pair_owner is not None
        assert region.pair_owner.shape == region.face_index.shape
