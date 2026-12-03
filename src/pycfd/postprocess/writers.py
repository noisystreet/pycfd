"""VTK 写出（结构化网格 → ``.vts``）。

本模块只消费 ``mesh`` 与 ``solver.state`` 的容器（ARCHITECTURE §3.2），
**不 import 求解函数，也不 import ``solver.eos``** —— 原始量由调用方用 EOS 算好后
以 :class:`Primitive` 传入。这样 `postprocess/` 就不会因为「顺手算一下 p」而把
物性公式复制成第二份：两处公式不一致是静默错误的高发区，而且查起来极慢。

代价是调用方要多传一个 ``Primitive``；收益是 `tests/test_architecture.py` 的
依赖方向规则可以被机器校验，而不是靠自觉。

pyvista 是可选依赖：函数内 import，缺失时抛
:class:`~pycfd.core.errors.MissingOptionalDependency` 并给出安装提示。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from pycfd.core.errors import MissingOptionalDependency
from pycfd.core.scaling import ReferenceScales
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.unstructured import UnstructuredMesh
from pycfd.solver.state import Conserved, Primitive

#: 可写出的字段名，与 CASE_FORMAT §10 的 ``[output].fields`` 合法项一致。
_SUPPORTED: tuple[str, ...] = ("rho", "u", "v", "w", "p", "T", "Mach", "E")


@dataclass(frozen=True, slots=True)
class FieldSelection:
    """要写出的字段与所需物性参数。

    ``gamma`` 只有 ``Mach`` 需要（``a = sqrt(gamma * p / rho)``）。它由调用方显式
    给出，而不是从 `solver` 里取——见模块文档对依赖边界的说明。

    Attributes:
        names: 要写出的字段名，合法项见 ``_SUPPORTED``。
        gamma: 比热比，仅 ``Mach`` 用。
        scales: 无量纲化参考量（:class:`pycfd.core.scaling.ReferenceScales`）。
            **给出时输出有量纲量**，这是 ``cli`` 的默认口径：求解器内部一律无量纲
            （ADR 0003），但用户打开 ParaView 时看到的应该是 Pa / K / m·s⁻¹。
            ``None`` 表示直接写内部无量纲值 —— 只在算例没有 ``[freestream]``
            （参考量无从推导，如纯无量纲的 Sod 激波管）时才会发生。

    各字段在给出 ``scales`` 后的单位：

    ========== ==========================================
    ``rho``    kg/m³      （``× rho_ref``）
    ``u/v/w``  m/s        （``× U_ref``）
    ``p``      Pa         （``× p_ref = γ p∞``）
    ``T``      K          （``× T_ref``）
    ``E``      J/m³       （能量密度，``× p_ref``）
    ``Mach``   无量纲     （比值，换算前后相同）
    ========== ==========================================
    """

    names: tuple[str, ...] = ("rho", "u", "p")
    gamma: float = 1.4
    scales: ReferenceScales | None = None

    def __post_init__(self) -> None:
        unknown = [name for name in self.names if name not in _SUPPORTED]
        if unknown:
            raise ValueError(f"不支持的字段 {unknown}；合法项：{list(_SUPPORTED)}")


def _to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """张量转 numpy。显式走 CPU，避免 cuda 张量上 ``.numpy()`` 直接失败。"""
    return tensor.detach().cpu().numpy()


def _axis_spacing(mesh: StructuredMesh) -> tuple[float, float, float]:
    """从单元中心推各方向间距。

    用 ``(max - min) / (n - 1)``，**不用** ``np.unique`` 的相邻差：
    ``build_structured`` 对「同一坐标」算出的中心存在 1e-17 量级的浮点噪声，
    ``unique`` 会把它们当成不同的值，于是相邻差变成近 0 而不是网格间距。
    端点差除以间隔数对这类噪声不敏感。

    退化方向（该轴只有 1 个单元）没有邻居可测，取 1.0 作为可视化厚度 ——
    那里本就没有物理意义，只是让 VTK 单元有非零体积，否则 ParaView 里看不见。
    """
    centers = _to_numpy(mesh.cells.center)
    shape = mesh.shape + (1,) * (3 - len(mesh.shape))
    spacing: list[float] = []
    for axis in range(3):
        count = shape[axis]
        if count >= 2:
            values = centers[:, axis]
            spacing.append(float((values.max() - values.min()) / (count - 1)))
        else:
            spacing.append(1.0)
    return (spacing[0], spacing[1], spacing[2])


def _xfastest_order(mesh: StructuredMesh) -> np.ndarray:
    """``mesh.cells`` 顺序 → VTK StructuredGrid（**x 最快**）顺序的置换。

    StructuredGrid 的单元编号由 ``dimensions`` 决定，恒为 x 最快；而
    ``build_structured`` 的 ``cells.center`` 是 **k 最快**（见 ``StructuredMesh``）。
    两者不一致时直接塞数组会让场值张冠李戴 —— 图看起来「有数据」，数值却错位，
    而且不会报错。

    归一化基准取**单元中心的最小值**而非 ``origin``：``(c - min) / spacing`` 恰好
    是整数索引，不会出现 ``rint(0.5)`` 这类银行家舍入的边界情况。
    """
    shape = mesh.shape + (1,) * (3 - len(mesh.shape))
    spacing = np.array(_axis_spacing(mesh))
    centers = _to_numpy(mesh.cells.center)
    base = centers.min(axis=0)
    index = np.rint((centers - base) / spacing).astype(np.int64)
    linear = index[:, 0] + shape[0] * index[:, 1] + shape[0] * shape[1] * index[:, 2]
    return np.argsort(linear)


def _field_arrays(
    conserved: Conserved, primitive: Primitive, selection: FieldSelection
) -> dict[str, np.ndarray]:
    """按选择构造 ``名字 -> 数组``；只算被选中的，避免无谓的 sqrt。

    ``selection.scales`` 给出时按各自的参考量还原成有量纲（单位见
    :class:`FieldSelection` 的表）。``Mach`` 是无量纲比值，用还原前的量算即可 ——
    换算前后一致，因为 ``p_ref / rho_ref`` 恰为 ``U_ref²``。
    """
    velocity = _to_numpy(primitive.vel)
    rho = _to_numpy(primitive.rho)
    pressure = _to_numpy(primitive.p)
    temperature = _to_numpy(primitive.T)
    energy = _to_numpy(conserved.q[:, 4])
    # 先算 Mach：只有它不受还原影响
    mach = np.sqrt((velocity**2).sum(axis=1)) / np.sqrt(selection.gamma * pressure / rho)

    scales = selection.scales
    if scales is not None:
        # 逐量乘**自己的**参考量：能量与压力的尺度相同但速度不同，不能统一乘一个数
        rho = rho * scales.density
        velocity = velocity * scales.velocity
        pressure = pressure * scales.pressure
        temperature = temperature * scales.temperature
        energy = energy * scales.energy_density

    available: dict[str, np.ndarray] = {
        "rho": rho,
        "u": velocity[:, 0],
        "v": velocity[:, 1],
        "w": velocity[:, 2],
        "p": pressure,
        "T": temperature,
        "E": energy,
        "Mach": mach,
    }
    return {name: available[name] for name in selection.names}


def write_vts(
    path: Path,
    mesh: StructuredMesh,
    conserved: Conserved,
    primitive: Primitive,
    selection: FieldSelection,
) -> Path:
    """把单元中心场写成 ``.vts``（VTK StructuredGrid）。

    Args:
        path: 输出文件路径，父目录不存在时自动创建。
        mesh: 提供形状与单元中心。
        conserved: 提供 ``E`` 分量。
        primitive: 提供 ``rho`` / ``vel`` / ``p`` / ``T``。
        selection: 要写出的字段。

    Returns:
        实际写入的路径。

    Raises:
        MissingOptionalDependency: 未安装 pyvista。
    """
    try:
        import pyvista as pv
    except ImportError as exc:
        raise MissingOptionalDependency("pyvista", extra="post") from exc

    shape = mesh.shape + (1,) * (3 - len(mesh.shape))
    spacing = _axis_spacing(mesh)
    origin = _to_numpy(mesh.cells.center).min(axis=0) - 0.5 * np.array(spacing)

    # 用 StructuredGrid 而不是 ImageData：``.vts`` 是 VTK 的 XML StructuredGrid 格式，
    # 而 ImageData 只能存 ``.vti`` —— pyvista 会直接以「invalid extension」拒绝。
    # 节点顺序必须是 **x 最快**，这与 mesh 的约定（**k 最快**）不同；因此这里既按
    # x 最快生成节点，也把 cell_data 按 ``_xfastest_order`` 重排 —— 两处都不能偷懒。
    nx, ny, nz = shape
    i = np.arange(nx + 1)
    j = np.arange(ny + 1)
    k = np.arange(nz + 1)
    # 节点序号 = ix + (nx+1)*iy + (nx+1)*(ny+1)*iz，即 **x 变化最快**：
    # xs 用 tile（每个 x 值反复出现），zs 用 repeat（每个 z 值连续成块）。
    xs = np.tile(i, (ny + 1) * (nz + 1))
    ys = np.tile(np.repeat(j, nx + 1), nz + 1)
    zs = np.repeat(k, (nx + 1) * (ny + 1))
    points = np.column_stack(
        [
            origin[0] + xs * spacing[0],
            origin[1] + ys * spacing[1],
            origin[2] + zs * spacing[2],
        ]
    )

    grid = pv.StructuredGrid()
    grid.points = points
    grid.dimensions = (nx + 1, ny + 1, nz + 1)
    order = _xfastest_order(mesh)
    for name, values in _field_arrays(conserved, primitive, selection).items():
        grid.cell_data[name] = values[order]

    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(path))
    return path


def write_vtu(
    path: Path,
    mesh: UnstructuredMesh,
    conserved: Conserved,
    primitive: Primitive,
    selection: FieldSelection,
) -> Path:
    """把非结构网格的单元中心场写成 ``.vtu``。

    需要容器保留原始几何（``points`` / ``cell_nodes`` / ``cell_types``）。只保留
    ``faces`` / ``cells`` 的网格无法反推单元顶点，这里明确拒绝而不是写出一份残缺的
    文件 —— 一个打不开的 ``.vtu`` 比没有更浪费时间。

    Args:
        path: 输出文件路径，父目录不存在时自动创建。
        mesh: 带几何的非结构网格（来自 ``load_cgns``）。
        conserved: 提供 ``E`` 分量。
        primitive: 提供 ``rho`` / ``vel`` / ``p`` / ``T``。
        selection: 要写出的字段。

    Returns:
        实际写入的路径。

    Raises:
        ValueError: 网格没有保留原始几何。
        MissingOptionalDependency: 未安装 pyvista。
    """
    if mesh.points is None or mesh.cell_nodes is None or mesh.cell_types is None:
        raise ValueError(
            "该 UnstructuredMesh 没有保留原始几何（points / cell_nodes / cell_types），"
            "无法写 .vtu；只有 load_cgns 读出的网格才带这些信息"
        )

    try:
        import pyvista as pv
    except ImportError as exc:
        raise MissingOptionalDependency("pyvista", extra="post") from exc

    points = _to_numpy(mesh.points)
    nodes = _to_numpy(mesh.cell_nodes)
    types = _to_numpy(mesh.cell_types)

    # pyvista 的三参数版要 VTK 扁平格式：每个单元前面带「节点数」这一项
    inside = nodes >= 0
    counts = inside.sum(axis=1)
    if bool(inside.all()):
        # 等长单元（如纯六面体）：加一列 count 后整体展平，无需逐单元循环
        flat = np.hstack((counts[:, None], nodes)).ravel().astype(np.int32)
    else:
        # 混合类型时各单元长度不同，只能逐个拼接
        flat = np.concatenate(
            [
                np.concatenate(([int(count)], row[: int(count)]))
                for count, row in zip(counts, nodes, strict=True)
            ]
        ).astype(np.int32)

    grid = pv.UnstructuredGrid(flat, types.astype(np.uint8), points)
    for name, values in _field_arrays(conserved, primitive, selection).items():
        grid.cell_data[name] = values

    path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(path))
    return path
