"""postprocess 的写出测试。

VTS / VTU 部分都做**往返**验证：写完再读回，确认单元数、顶点数、字段名与数值
都对得上。只断言「文件存在」不够 —— 写坏的 VTK 文件同样存在，而且在 ParaView 里
才会暴露。VTS 用几何次序重排、VTU 用单元→顶点连接拼装，两者错位都**不会报错**，
所以断言要能反查到位。
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.core.scaling import ReferenceScales
from pycfd.mesh.cells import Cells
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.topology import Faces
from pycfd.mesh.unstructured import UnstructuredMesh
from pycfd.postprocess import (
    FieldSelection,
    write_pvd,
    write_residual_csv,
    write_vts,
    write_vtu,
)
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


def test_fields_are_dimensional_when_scales_given(tmp_path: Path) -> None:
    """给出 ``scales`` 时输出**有量纲**量：每个量乘自己的参考量，``Mach`` 不变。

    这是 ``cli`` 的默认口径 —— 求解器内部一律无量纲（ADR 0003），但用户打开
    ParaView 时看到的应该是 Pa / K / m·s⁻¹。不给 ``scales`` 时仍是内部无量纲值，
    用于没有 ``[freestream]`` 的纯无量纲算例（如 Sod）。
    """
    pv = pytest.importorskip("pyvista")

    mesh = build_structured((3,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved, prim = _fields(len(mesh.cells), mesh.cells.volume)
    scales = ReferenceScales.from_freestream(
        pressure=1000.0, temperature=250.0, gamma=_GAMMA, gas_constant=287.0
    )
    names = ("rho", "u", "p", "T", "E", "Mach")

    dim_path = write_vts(
        tmp_path / "dim.vts",
        mesh,
        conserved,
        prim,
        FieldSelection(names=names, gamma=_GAMMA, scales=scales),
    )
    raw_path = write_vts(
        tmp_path / "raw.vts",
        mesh,
        conserved,
        prim,
        FieldSelection(names=names, gamma=_GAMMA),
    )

    dim = pv.read(str(dim_path)).cell_data
    raw = pv.read(str(raw_path)).cell_data

    # 逐量乘**自己的**参考量：能量密度与压力同尺度，速度与密度各不同
    assert dim["rho"][0] == pytest.approx(1.0 * scales.density)
    assert dim["u"][1] == pytest.approx(0.5 * scales.velocity, rel=1e-12)
    assert dim["p"][0] == pytest.approx(1.0 * scales.pressure)
    assert dim["T"][0] == pytest.approx(1.0 * scales.temperature)
    assert dim["E"][0] == pytest.approx(float(raw["E"][0]) * scales.energy_density, rel=1e-12)

    # Mach 是无量纲比值：换算前后必须逐位相同
    assert np.array_equal(dim["Mach"], raw["Mach"])

    # 不给 scales ⇒ 逐位保持旧的无量纲行为
    assert raw["rho"][0] == pytest.approx(1.0)
    assert raw["u"][1] == pytest.approx(0.5)
    assert raw["p"][0] == pytest.approx(1.0)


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


# ---------------------------------------------------------------------------
# VTU（非结构网格）
# ---------------------------------------------------------------------------

#: VTK 单元类型码：10 = 四面体，12 = 六面体。
_VTK_TET = 10
_VTK_HEX = 12

#: 单位立方体的 8 个顶点，按 VTK hexahedron 的顶点顺序（底面逆时针 → 顶面）。
_HEX_CORNERS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
)


def _unstructured(
    points: np.ndarray, cell_nodes: np.ndarray, cell_types: np.ndarray
) -> UnstructuredMesh:
    """构造只带几何的非结构网格。

    面拓扑留空：写出器只读 ``points`` / ``cell_nodes`` / ``cell_types``，
    造面的工作量换不来任何额外覆盖。
    """
    n_cells = len(cell_nodes)
    return UnstructuredMesh(
        faces=Faces(
            owner=torch.zeros(0, dtype=torch.int64),
            neighbor=torch.zeros(0, dtype=torch.int64),
            area=torch.zeros(0, dtype=torch.float64),
            normal=torch.zeros((0, 3), dtype=torch.float64),
            center=torch.zeros((0, 3), dtype=torch.float64),
            is_boundary=torch.zeros(0, dtype=torch.bool),
        ),
        cells=Cells(
            volume=torch.ones(n_cells, dtype=torch.float64),
            center=torch.zeros((n_cells, 3), dtype=torch.float64),
        ),
        points=torch.as_tensor(points, dtype=torch.float64),
        cell_nodes=torch.as_tensor(cell_nodes, dtype=torch.int64),
        cell_types=torch.as_tensor(cell_types, dtype=torch.int64),
    )


def _two_hex() -> UnstructuredMesh:
    """两个单位六面体沿 x 相邻，形心 x = 0.5 与 1.5。"""
    points = np.vstack([_HEX_CORNERS, _HEX_CORNERS + np.array([1.0, 0.0, 0.0])])
    nodes = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]])
    return _unstructured(points, nodes, np.full(2, _VTK_HEX))


def test_write_vtu_roundtrip(tmp_path: Path) -> None:
    """写完读回：顶点数、单元数、类型码、几何范围与场值都要对得上。

    ``.vtu`` 比 ``.vts`` 多一层风险：单元→顶点连接是写入方拼的，拼错时文件照样
    能打开，只是单元形状或场值错位。所以这里按**形心坐标**反查场值，而不是只看
    数组长度。
    """
    pv = pytest.importorskip("pyvista")
    mesh = _two_hex()
    prim = Primitive(
        rho=DEFAULT_RUNTIME.tensor([1.5, 2.5]),  # = 1 + 形心 x
        vel=DEFAULT_RUNTIME.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        p=DEFAULT_RUNTIME.tensor([1.0, 1.0]),
        T=DEFAULT_RUNTIME.tensor([1.0, 0.5]),
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)

    path = write_vtu(
        tmp_path / "field.vtu", mesh, conserved, prim, FieldSelection(names=("rho", "p"))
    )

    grid = pv.read(str(path))
    assert grid.n_cells == 2
    assert grid.n_points == 16
    assert set(grid.cell_data.keys()) == {"rho", "p"}
    assert np.unique(grid.celltypes).tolist() == [_VTK_HEX]
    for center, value in zip(grid.cell_centers().points, grid.cell_data["rho"], strict=True):
        assert value == pytest.approx(1.0 + center[0])
    # bounds = (xmin, xmax, ymin, ymax, zmin, zmax)
    assert grid.bounds[0] == pytest.approx(0.0)
    assert grid.bounds[1] == pytest.approx(2.0)
    assert grid.bounds[3] == pytest.approx(1.0)
    assert grid.bounds[5] == pytest.approx(1.0)


def test_write_vtu_handles_padded_mixed_cells(tmp_path: Path) -> None:
    """混合单元：四面体用 ``-1`` 补齐到 8 列，补齐位不能被当成顶点编号。

    ``cell_nodes`` 是等宽数组，短单元靠 ``-1`` 占位。补齐位一旦被写进连接表，
    VTK 会把不存在的顶点拉进来 —— 单元形状「看着像样」，形心却是错的。
    """
    pv = pytest.importorskip("pyvista")
    tetra = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    points = np.vstack([tetra, _HEX_CORNERS + np.array([3.0, 0.0, 0.0])])
    nodes = np.array([[0, 1, 2, 3, -1, -1, -1, -1], [4, 5, 6, 7, 8, 9, 10, 11]])
    mesh = _unstructured(points, nodes, np.array([_VTK_TET, _VTK_HEX]))
    conserved, prim = _fields(2, mesh.cells.volume)

    path = write_vtu(tmp_path / "mixed.vtu", mesh, conserved, prim, FieldSelection(names=("rho",)))

    grid = pv.read(str(path))
    assert grid.n_cells == 2
    assert np.unique(grid.celltypes).tolist() == [_VTK_TET, _VTK_HEX]
    # 四面体的 4 个顶点都在 [0,1]^3 内，形心必是 (0.25, 0.25, 0.25)
    assert grid.cell_centers().points[0] == pytest.approx([0.25, 0.25, 0.25])


def test_write_vtu_rejects_mesh_without_geometry(tmp_path: Path) -> None:
    """没有原始几何的网格必须明确拒绝，不能写出一个打不开的 ``.vtu``。"""
    mesh = replace(_two_hex(), points=None)
    conserved, prim = _fields(2, mesh.cells.volume)

    with pytest.raises(ValueError, match="没有保留原始几何"):
        write_vtu(tmp_path / "bad.vtu", mesh, conserved, prim, FieldSelection())


# ---------------------------------------------------------------------------
# PVD（时序索引）
# ---------------------------------------------------------------------------


def test_write_pvd_lists_frames_with_relative_paths(tmp_path: Path) -> None:
    """``file`` 是相对索引目录的路径：整个输出目录搬走也要能打开。"""
    out = tmp_path / "out"
    frames = [(0.0, out / "sod_000000.vtu"), (0.05, out / "sod_000010.vtu")]

    path = write_pvd(out / "series.pvd", frames)

    root = ElementTree.parse(path).getroot()
    assert root.tag == "VTKFile"
    assert root.get("type") == "Collection"
    entries = root.findall("./Collection/DataSet")
    assert [entry.get("file") for entry in entries] == ["sod_000000.vtu", "sod_000010.vtu"]
    assert [entry.get("part") for entry in entries] == ["0", "0"]
    assert [float(entry.get("timestep", "nan")) for entry in entries] == [0.0, 0.05]


def test_write_pvd_keeps_small_distinct_timesteps(tmp_path: Path) -> None:
    """相邻小步长不能被格式化成同一个字符串，否则 ParaView 认为两帧同时刻。"""
    frames = [(0.0, tmp_path / "a_000000.vtu"), (1e-5, tmp_path / "a_000001.vtu")]

    path = write_pvd(tmp_path / "series.pvd", frames)

    entries = ElementTree.parse(path).getroot().findall("./Collection/DataSet")
    times = [float(entry.get("timestep", "nan")) for entry in entries]
    assert times[0] != times[1]
    assert times[1] == pytest.approx(1e-5)


def test_write_pvd_handles_frames_in_subdirectory(tmp_path: Path) -> None:
    """帧收在子目录时 ``file`` 要带相对前缀，否则 ParaView 找不到文件。"""
    frames = [(0.1, tmp_path / "out" / "frames" / "a_000010.vtu")]

    path = write_pvd(tmp_path / "out" / "series.pvd", frames)

    entry = ElementTree.parse(path).getroot().find("./Collection/DataSet")
    assert entry is not None
    assert entry.get("file") == "frames/a_000010.vtu"


def test_write_pvd_empty_frames_writes_empty_collection(tmp_path: Path) -> None:
    """空序列写出合法的空集合，不静默跳过（跳过会让调用方以为写过）。"""
    path = write_pvd(tmp_path / "empty.pvd", [])

    root = ElementTree.parse(path).getroot()
    assert root.findall("./Collection/DataSet") == []
