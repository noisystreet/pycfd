"""网格 IO：CGNS 读取与「单元→面」拓扑构造。

本模块是 AGENTS.md §2.3 所称的 **IO 适配层**：允许使用 numpy，因为它只负责
「把外部文件搬进契约容器」，不参与时间步内的数值路径。构造完成后立即转成
torch 张量，求解器看不到 numpy。

两层分离（重要）：

1. :func:`build_faces_from_cells` —— 纯数组的拓扑构造，**不依赖 VTK**，可单测。
2. :func:`load_cgns` —— 只负责把文件读成「点坐标 + 单元连接」，再交给上一层。

这样拓扑算法可以用手算的小网格验证，而读取部分换任何格式都不影响它。

依赖策略：VTK / pyvista 属可选依赖，在**函数内** import，缺失时抛
:class:`MissingOptionalDependency`（AGENTS.md §2.5）。
"""

# pyright: reportMissingImports=false
# pyright: reportAttributeAccessIssue=false
# VTK 不发布类型存根，其对象方法（GetPoints / IsA / GetDimensions …）无法静态校验。
# 这里按文件关闭这两条规则，范围仅限本模块；拼错方法名由
# tests/test_mesh_loaders.py 的真实网格用例暴露，而不是靠类型检查。

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pycfd.core.errors import IoError, MeshError, MissingOptionalDependency
from pycfd.core.runtime import Runtime
from pycfd.mesh.boundary import BoundaryKind, BoundaryPatch
from pycfd.mesh.cells import Cells
from pycfd.mesh.metrics import (
    cell_centroid_from_faces,
    cell_volume_from_faces,
)
from pycfd.mesh.topology import Faces

#: 各单元类型的面连接（**局部**顶点编号）。绕序不保证朝外 ——
#: 方向由 ``build_faces_from_cells`` 按几何自动修正，所以这里只需保证
#: 每个面是一圈有序顶点。编号遵循 VTK 的单元定义。
LOCAL_FACES: dict[str, tuple[tuple[int, ...], ...]] = {
    "hexahedron": (
        (0, 4, 7, 3),
        (1, 2, 6, 5),
        (0, 1, 5, 4),
        (3, 7, 6, 2),
        (0, 3, 2, 1),
        (4, 5, 6, 7),
    ),
    "tetra": ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)),
    "wedge": ((0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)),
    "pyramid": ((0, 1, 2, 3), (0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0)),
}

#: VTK 单元类型编号 → 本模块认识的单元名。
VTK_CELL_NAMES: dict[int, str] = {
    10: "tetra",
    12: "hexahedron",
    13: "wedge",
    14: "pyramid",
}


@dataclass(frozen=True, slots=True)
class Mesh:
    """一套网格：面拓扑、单元几何、边界分组。"""

    faces: Faces
    cells: Cells
    patches: tuple[BoundaryPatch, ...]

    def __len__(self) -> int:
        """单元数。"""
        return len(self.cells)


def build_faces_from_cells(
    points: np.ndarray,
    cell_nodes: np.ndarray,
    cell_kind: str,
    runtime: Runtime,
) -> tuple[Faces, Cells]:
    """由「点坐标 + 单元→节点连接」构造面拓扑与单元几何。

    算法（全局去重，非逐单元）：

    1. 按单元类型展开出全部面，得到 ``(n_raw_faces, n_nodes_per_face)``；
    2. 对每张面的顶点编号**排序**后作为键，重复键即同一个面；
    3. 出现 2 次的为内部面（两个相邻单元），出现 1 次的为边界面；
    4. 用**几何**修正法向：内部面须由 owner 指向 neighbor，边界面须朝外；
    5. 重排为「内部面在前、边界面在后」。

    第 4 步依赖「先用顶点均值近似单元中心」—— 这一步只用于判定朝向，
    最终的体积与形心仍由面几何严格算出，因此近似不会污染几何量。

    Args:
        points: ``(n_points, 3)`` 点坐标。
        cell_nodes: ``(n_cells, n_nodes_per_cell)``，每行是该单元的顶点编号。
        cell_kind: ``LOCAL_FACES`` 的键之一。
        runtime: 决定输出张量的 dtype/device。

    Returns:
        ``(faces, cells)``。

    Raises:
        MeshError: 单元类型未知、面出现 3 次以上（非流形）、或出现零体积单元。
    """
    if cell_kind not in LOCAL_FACES:
        raise MeshError(
            f"不支持的单元类型 {cell_kind!r}；已知类型：{', '.join(sorted(LOCAL_FACES))}"
        )
    local = np.asarray(LOCAL_FACES[cell_kind], dtype=np.int64)
    n_cells = cell_nodes.shape[0]
    if n_cells == 0:
        raise MeshError("网格没有任何单元")

    # 重复单元会让每个面都被当成「内部面」、体积翻倍，而所有几何自检仍然通过 ——
    # 这是最隐蔽的一类错误，必须在入口拒绝。典型来源是同一网格被重复导入。
    n_unique = np.unique(cell_nodes, axis=0).shape[0]
    if n_unique != n_cells:
        raise MeshError(
            f"存在重复单元：{n_cells} 个单元中只有 {n_unique} 个唯一连接。"
            "常见原因：同一网格被重复导入。"
        )

    # 1. 展开全部面（原始面，未去重）
    raw_face_nodes = cell_nodes[:, local]  # (nc, nfpc, nvpf)
    nvpf = raw_face_nodes.shape[2]
    flat_nodes = raw_face_nodes.reshape(-1, nvpf)
    raw_owner = np.repeat(np.arange(n_cells, dtype=np.int64), local.shape[0])

    # 2. 排序后的顶点编号作面键，去重
    keys = np.sort(flat_nodes, axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    if counts.max() > 2:
        worst = int(counts.argmax())
        raise MeshError(
            f"存在非流形面：唯一面 {worst} 被 {int(counts[worst])} 个单元共用（最多应为 2）。"
            "常见原因：单元连接存在重复单元，或单元类型判定错误。"
        )

    # 3. 按唯一面分组，取每组的第一/第二个原始面
    order = np.argsort(inverse, kind="stable")
    starts = np.searchsorted(inverse[order], np.arange(counts.size))
    first = order[starts]
    is_interior = counts == 2
    second = np.where(is_interior, order[np.minimum(starts + 1, order.size - 1)], -1)

    owner = raw_owner[first]
    neighbor = np.where(is_interior, raw_owner[second], -1)

    # 4. 用原始绕序（不是排序后的键）算几何，再按几何修正朝向
    face_vertices = points[flat_nodes[first]]
    area, normal, center = _face_geometry(face_vertices)

    prov_center = points[cell_nodes].mean(axis=1)  # 临时单元中心，仅用于定向
    _orient_normals(normal, center, owner, neighbor, prov_center, is_interior)

    # 5. 重排：内部面在前
    faces, cells = _assemble(
        faces_inputs=(area, normal, center, owner, neighbor),
        is_interior=is_interior,
        runtime=runtime,
        n_cells=n_cells,
    )
    return faces, cells


def _face_geometry(
    face_vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """算面积/单位法向/面心（numpy 版本，IO 期一次性计算）。"""
    fan = face_vertices[:, 0:1, :]
    edge_a = face_vertices[:, 1:-1, :] - fan
    edge_b = face_vertices[:, 2:, :] - fan
    tri_vec = 0.5 * np.cross(edge_a, edge_b)

    area_vec = tri_vec.sum(axis=1)
    area = np.sqrt((area_vec * area_vec).sum(axis=1))
    safe_area = np.where(area > 0, area, 1.0)
    normal = area_vec / safe_area[:, None]

    tri_center = (fan + face_vertices[:, 1:-1, :] + face_vertices[:, 2:, :]) / 3.0
    tri_area = np.sqrt((tri_vec * tri_vec).sum(axis=2))
    weight = tri_area.sum(axis=1)
    safe_weight = np.where(weight > 0, weight, 1.0)
    center = (tri_center * tri_area[:, :, None]).sum(axis=1) / safe_weight[:, None]
    return area, normal, center


def _orient_normals(
    normal: np.ndarray,
    center: np.ndarray,
    owner: np.ndarray,
    neighbor: np.ndarray,
    prov_center: np.ndarray,
    is_interior: np.ndarray,
) -> None:
    """原地修正法向朝向（DATA_MODEL §4.4）。"""
    # 内部面：normal 必须由 owner 指向 neighbor
    if bool(is_interior.any()):
        idx = np.nonzero(is_interior)[0]
        delta = prov_center[neighbor[idx]] - prov_center[owner[idx]]
        dot = (normal[idx] * delta).sum(axis=1)
        flip = dot < 0
        normal[idx[flip]] *= -1.0

    # 边界面：normal 必须朝外，即背离 owner 中心
    if bool((~is_interior).any()):
        idx = np.nonzero(~is_interior)[0]
        delta = center[idx] - prov_center[owner[idx]]
        dot = (normal[idx] * delta).sum(axis=1)
        flip = dot < 0
        normal[idx[flip]] *= -1.0


def _assemble(
    faces_inputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    is_interior: np.ndarray,
    runtime: Runtime,
    n_cells: int,
) -> tuple[Faces, Cells]:
    """把 numpy 结果转成 torch 容器，并重排为「内部面在前」。

    重排不是装饰：``Faces.n_interior`` 与残差装配的无掩码切片都依赖这个顺序
    （DATA_MODEL §4.1 的性能契约）。``np.unique`` 的输出顺序不保证内部面在前，
    所以这里必须显式拼接，不能依赖输入顺序。
    """
    area, normal, center, owner, neighbor = faces_inputs
    perm = np.concatenate([np.nonzero(is_interior)[0], np.nonzero(~is_interior)[0]])

    neighbor_sorted = neighbor[perm]
    faces = Faces(
        owner=runtime.tensor(owner[perm]),
        neighbor=runtime.tensor(neighbor_sorted),
        area=runtime.tensor(area[perm]),
        normal=runtime.tensor(normal[perm]),
        center=runtime.tensor(center[perm]),
        is_boundary=runtime.tensor(neighbor_sorted < 0),
    )
    volume = cell_volume_from_faces(faces, n_cells)
    centroid = cell_centroid_from_faces(faces, volume, n_cells)
    return faces, Cells(volume=volume, center=centroid)


def load_cgns(path: str | Path, runtime: Runtime) -> Mesh:
    """读取单 zone CGNS 网格。

    几何一律经 VTK 读取（同时支持 HDF5 与 ADF 两种容器）。
    **BC 读不到就明确说读不到** —— 不假装成全是 wall。

    Args:
        path: CGNS 文件路径。
        runtime: 决定输出 dtype/device。

    Returns:
        :class:`Mesh`。``patches`` 可能为空（当 BC 不可读时）。

    Raises:
        IoError: 文件不存在、无法读取、或含多个 zone（多 zone 合并尚未实现）。
        MissingOptionalDependency: 未安装 pyvista/vtk。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise IoError(f"网格文件不存在：{file_path}")

    points, cell_nodes, cell_kind, _zone_name = _read_zone_via_vtk(file_path)
    faces, cells = build_faces_from_cells(points, cell_nodes, cell_kind, runtime)
    return Mesh(faces=faces, cells=cells, patches=())


def _read_zone_via_vtk(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    """用 VTK 读出单 zone 的点坐标与单元连接。"""
    try:
        import vtk
    except ImportError as exc:  # pragma: no cover - 环境相关
        raise MissingOptionalDependency("pyvista", extra="post") from exc

    reader = vtk.vtkCGNSReader()
    reader.SetFileName(str(path))
    reader.EnableAllBases()
    # vtkAlgorithm.Update() 在 Python 绑定里返回 None（不是状态码），
    # 不能用 `!= 1` 判断成功与否 —— 那样条件恒为真，会把可读的文件也判成失败。
    # 读取失败时输出为空，由下面的 zone 收集兜住。
    reader.Update()

    bases = reader.GetOutput()
    zones = _collect_zones(bases)
    if not zones:
        raise IoError(f"CGNS 文件中没有可用的 zone：{path}")
    if len(zones) > 1:
        raise IoError(
            f"CGNS 含 {len(zones)} 个 zone，多 zone 合并尚未实现：{path}。"
            "请先用工具合并为单 zone，或等待多 zone 支持。"
        )

    grid, zone_name = zones[0]
    points = _vtk_to_numpy(grid.GetPoints().GetData()).astype(np.float64, copy=False)

    if grid.IsA("vtkStructuredGrid"):
        dims = [0, 0, 0]
        grid.GetDimensions(dims)
        cell_nodes = _structured_cell_nodes(*dims)
        return points, cell_nodes, "hexahedron", zone_name

    if grid.IsA("vtkUnstructuredGrid"):
        kind, cell_nodes = _unstructured_cell_nodes(grid)
        return points, cell_nodes, kind, zone_name

    raise IoError(f"不支持的 zone 类型 {grid.GetClassName()}（仅支持结构/非结构网格）")


def _collect_zones(obj: object) -> list[tuple[object, str]]:
    """把 MultiBlockDataSet 里的 zone 收集成 (grid, name) 列表。"""
    import vtk

    zones: list[tuple[object, str]] = []
    if isinstance(obj, vtk.vtkMultiBlockDataSet):
        for i in range(obj.GetNumberOfBlocks()):
            zones.extend(_collect_zones(obj.GetBlock(i)))
    elif isinstance(obj, (vtk.vtkStructuredGrid, vtk.vtkUnstructuredGrid)):
        zones.append((obj, obj.GetClassName()))
    return zones


def _vtk_to_numpy(array: object) -> np.ndarray:
    """把 vtkDataArray 转成 numpy（形状 (n,3) 的点坐标）。"""
    n_tuples = int(array.GetNumberOfTuples())  # type: ignore[attr-defined]
    n_comp = int(array.GetNumberOfComponents())  # type: ignore[attr-defined]
    from_vtk = vtk_to_numpy_module()
    data = from_vtk(array)  # type: ignore[arg-type]
    return np.asarray(data).reshape(n_tuples, n_comp)


def vtk_to_numpy_module() -> object:
    """延迟取 ``vtk.util.numpy_support.vtk_to_numpy``，避免模块级 import VTK。"""
    from vtk.util.numpy_support import vtk_to_numpy

    return vtk_to_numpy


def _structured_cell_nodes(ni: int, nj: int, nk: int) -> np.ndarray:
    """结构化 dims → 单元连接的 hexahedron 顶点编号（向量化）。"""
    if min(ni, nj, nk) < 2:
        raise MeshError(f"结构化网格每维至少 2 个点，收到 dims=({ni},{nj},{nk})")

    def point_id(i: np.ndarray, j: np.ndarray, k: np.ndarray) -> np.ndarray:
        return i + ni * (j + nj * k)

    ii, jj, kk = np.meshgrid(np.arange(ni - 1), np.arange(nj - 1), np.arange(nk - 1), indexing="ij")
    ii = ii.ravel()
    jj = jj.ravel()
    kk = kk.ravel()
    # VTK hexahedron 顶点顺序：底面逆时针 0..3，顶面逆时针 4..7
    corners = (
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    )
    return np.stack([point_id(ii + di, jj + dj, kk + dk) for di, dj, dk in corners], axis=1).astype(
        np.int64
    )


def _unstructured_cell_nodes(grid: object) -> tuple[str, np.ndarray]:
    """非结构网格 → (单元类型名, 单元连接)。仅支持单一单元类型。"""
    import vtk

    n_cells = int(grid.GetNumberOfCells())  # type: ignore[attr-defined]
    types = {int(grid.GetCellType(c)) for c in range(n_cells)}  # type: ignore[attr-defined]
    if len(types) != 1:
        names = sorted(VTK_CELL_NAMES.get(t, str(t)) for t in types)
        raise MeshError(f"混合单元类型暂不支持：{names}。请先统一单元类型。")
    vtk_type = types.pop()
    if vtk_type not in VTK_CELL_NAMES:
        raise MeshError(f"不支持的 VTK 单元类型 {vtk_type}；已知：{sorted(VTK_CELL_NAMES)}")
    kind = VTK_CELL_NAMES[vtk_type]

    carray = grid.GetCells()  # type: ignore[attr-defined]
    connectivity = _vtk_to_numpy(carray.GetConnectivityArray()).ravel().astype(np.int64)
    offsets = _vtk_to_numpy(carray.GetOffsetsArray()).ravel().astype(np.int64)

    per_cell = np.diff(offsets)
    expected = per_cell[0]
    if not bool((per_cell == expected).all()):
        raise MeshError("单元顶点数不一致，无法按统一类型解释（可能是混合单元）")
    cell_nodes = connectivity.reshape(n_cells, int(expected))
    # VTK 的单元顶点编号与 CGNS 一致，均是 0-based
    del vtk
    return kind, cell_nodes


def face_patch_from_indices(
    name: str, kind: BoundaryKind, face_index: Sequence[int], runtime: Runtime
) -> BoundaryPatch:
    """由面编号列表构造 patch（供 BC 读取与测试使用）。"""
    return BoundaryPatch(
        name=name,
        kind=kind,
        face_index=runtime.tensor(list(face_index)),
    )


__all__ = [
    "LOCAL_FACES",
    "VTK_CELL_NAMES",
    "Mesh",
    "build_faces_from_cells",
    "face_patch_from_indices",
    "load_cgns",
]
