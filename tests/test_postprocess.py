"""postprocess 的写出测试。

VTS 部分做**往返**验证：写完再读回，确认单元数、字段名与数值都对。只断言
「文件存在」是不够的 —— 写坏的 VTK 文件同样存在，而且在 ParaView 里才会暴露。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.postprocess import FieldSelection, write_residual_csv, write_vts
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive

_GAMMA = 1.4


def _fields(n_cells: int, volume: torch.Tensor) -> tuple[Conserved, Primitive]:
    """构造一个简单的线性分布场，便于检查数值是否错位。"""
    prim = Primitive(
        rho=DEFAULT_RUNTIME.tensor([1.0 + 0.1 * i for i in range(n_cells)]),
        vel=DEFAULT_RUNTIME.tensor([[0.5 * i, 0.0, 0.0] for i in range(n_cells)]),
        p=DEFAULT_RUNTIME.tensor([1.0] * n_cells),
        T=DEFAULT_RUNTIME.tensor([1.0] * n_cells),
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, volume), prim


# ---------------------------------------------------------------------------
# 残差 CSV
# ---------------------------------------------------------------------------


def test_write_residual_csv_writes_header_and_rows(tmp_path: Path) -> None:
    history = [(0.0, 1.0), (0.05, 0.25), (0.1, 0.0625)]

    path = write_residual_csv(tmp_path / "residual.csv", history)

    assert path.is_file()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "step,time,residual_rms"
    assert len(lines) == len(history) + 1
    assert lines[1].split(",")[0] == "0"
    assert lines[3].split(",")[0] == "2"


def test_write_residual_csv_creates_parent_dirs(tmp_path: Path) -> None:
    nested = tmp_path / "a" / "b" / "residual.csv"

    write_residual_csv(nested, [(0.0, 1.0)])

    assert nested.is_file()


def test_write_residual_csv_handles_empty_history(tmp_path: Path) -> None:
    path = write_residual_csv(tmp_path / "empty.csv", [])

    assert path.read_text(encoding="utf-8").splitlines() == ["step,time,residual_rms"]


# ---------------------------------------------------------------------------
# VTS
# ---------------------------------------------------------------------------


def test_field_selection_rejects_unknown_field() -> None:
    with pytest.raises(ValueError, match="不支持的字段"):
        FieldSelection(names=("rho", "bogus"))


def test_write_vts_roundtrip(tmp_path: Path) -> None:
    """写完读回：单元数、字段名、数值都要对得上。"""
    pv = pytest.importorskip("pyvista")

    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved, prim = _fields(len(mesh.cells), mesh.cells.volume)

    path = write_vts(
        tmp_path / "field.vts",
        mesh,
        conserved,
        prim,
        FieldSelection(names=("rho", "u", "p")),
    )

    grid = pv.read(str(path))
    assert grid.n_cells == 4
    assert set(grid.cell_data.keys()) == {"rho", "u", "p"}
    rho = grid.cell_data["rho"]
    assert rho[0] == pytest.approx(1.0)
    assert rho[3] == pytest.approx(1.3)


def test_write_vts_mach_requires_no_solver_import(tmp_path: Path) -> None:
    """``Mach`` 由 ``gamma`` 与 ``Primitive`` 现算，不依赖 ``solver.eos``。"""
    pv = pytest.importorskip("pyvista")

    mesh = build_structured((3,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved, prim = _fields(len(mesh.cells), mesh.cells.volume)

    path = write_vts(
        tmp_path / "mach.vts",
        mesh,
        conserved,
        prim,
        FieldSelection(names=("Mach",), gamma=_GAMMA),
    )

    grid = pv.read(str(path))
    # u=0 处 Mach 必为 0；单元 1 的 rho=1.1（_fields 的线性分布），故 a=sqrt(1.4/1.1)
    assert grid.cell_data["Mach"][0] == pytest.approx(0.0)
    assert grid.cell_data["Mach"][1] == pytest.approx(0.5 / (1.4 / 1.1) ** 0.5, rel=1e-12)


def test_write_vts_2d_mesh(tmp_path: Path) -> None:
    """2D 网格：退化方向应补出厚度，单元数保持 nx*ny。"""
    pv = pytest.importorskip("pyvista")

    mesh = build_structured((3, 2), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    conserved, prim = _fields(len(mesh.cells), mesh.cells.volume)

    path = write_vts(tmp_path / "field2d.vts", mesh, conserved, prim, FieldSelection())

    grid = pv.read(str(path))
    assert grid.n_cells == 6
    # x 方向节点范围应覆盖 [0, 1]（origin 由首单元中心回退半个间距得到）
    assert grid.bounds[0] == pytest.approx(0.0)
    assert grid.bounds[1] == pytest.approx(1.0)


def test_write_vts_field_alignment(tmp_path: Path) -> None:
    """字段必须与单元位置对齐。

    ``build_structured`` 的单元顺序是第 2 维最快，而 StructuredGrid 的 cell 编号
    恒为 x 最快。不重排的话场值会张冠李戴，**而且不会报任何错** —— 图上有数据、
    形状也对，只有数值错位。这条用 x/y 的已知函数反查，专门钉住它。
    """
    pv = pytest.importorskip("pyvista")

    mesh = build_structured((3, 2), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    centers = mesh.cells.center
    rho = 1.0 + centers[:, 0] + 2.0 * centers[:, 1]
    prim = Primitive(
        rho=rho,
        vel=DEFAULT_RUNTIME.tensor([[0.0, 0.0, 0.0]] * len(mesh.cells)),
        p=DEFAULT_RUNTIME.tensor([1.0] * len(mesh.cells)),
        T=DEFAULT_RUNTIME.tensor([1.0] * len(mesh.cells)),
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)

    path = write_vts(tmp_path / "align.vts", mesh, conserved, prim, FieldSelection(names=("rho",)))

    grid = pv.read(str(path))
    got_rho = grid.cell_data["rho"]
    got_centers = grid.cell_centers().points
    for center, value in zip(got_centers, got_rho, strict=True):
        expected = 1.0 + center[0] + 2.0 * center[1]
        assert value == pytest.approx(expected, rel=1e-9)
