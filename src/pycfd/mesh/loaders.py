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
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from pycfd.core.errors import IoError, MeshError, MissingOptionalDependency
from pycfd.core.runtime import Runtime
from pycfd.mesh.boundary import BoundaryKind, BoundaryPatch
from pycfd.mesh.cells import Cells
from pycfd.mesh.cgns_bc import read_patches as read_bc_patches
from pycfd.mesh.metrics import (
    cell_centroid_from_faces,
    cell_volume_from_faces,
)
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces
from pycfd.mesh.unstructured import UnstructuredMesh

#: 各单元类型的面连接（**局部**顶点编号），绕序统一**朝外**。
#:
#: 这个「统一朝外」是硬约定：`_match_faces` 让 owner 取编号较小的单元、面绕序取
#: owner 那一侧，于是绕序法向天然指向 neighbor —— 不需要再用几何中心去纠正方向
#: （那在长宽比极大的扁平单元上会失效）。
#:
#: 顶点编号遵 VTK 单元定义。绕序已逐面用标准单元坐标验证过（单位立方体 /
#: 四面体 / 三棱柱 / 四棱锥）；wedge 与 pyramid 曾沿用相反约定导致全部朝内。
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
    "wedge": ((2, 1, 0), (4, 5, 3), (1, 4, 3, 0), (2, 5, 4, 1), (0, 3, 5, 2)),
    "pyramid": ((3, 2, 1, 0), (1, 4, 0), (2, 4, 1), (3, 4, 2), (0, 4, 3)),
}

#: VTK 单元类型编号 → 本模块认识的单元名。
VTK_CELL_NAMES: dict[int, str] = {
    10: "tetra",
    12: "hexahedron",
    13: "wedge",
    14: "pyramid",
}

#: 单个单元的最大局部面数（hexahedron 6；wedge/pyramid 5；tetra 4）。
#: 用于「(单元, 局部面号) → 全局面号」查找表的宽度。
MAX_LOCAL_FACES: int = max(len(faces) for faces in LOCAL_FACES.values())


def build_faces(
    points: np.ndarray,
    cell_nodes: np.ndarray,
    cell_kinds: np.ndarray,
    runtime: Runtime,
) -> tuple[Faces, Cells]:
    """由「点坐标 + 单元→节点连接 + 单元类型」构造面拓扑与单元几何。

    算法（全局去重，非逐单元）与各参数含义见 :func:`_build_faces_with_map`。

    Args:
        points: ``(n_points, 3)`` 点坐标。
        cell_nodes: ``(n_cells, max_vertices)``，按类型对齐后补齐。
        cell_kinds: ``(n_cells,)`` 单元类型名，取值须在 ``LOCAL_FACES`` 内。
        runtime: 决定输出张量的 dtype/device。

    Returns:
        ``(faces, cells)``。

    Raises:
        MeshError: 单元类型未知、存在重复单元、或面出现 3 次以上（非流形）。
    """
    faces, cells, _index, _topology = _build_faces_with_map(points, cell_nodes, cell_kinds, runtime)
    return faces, cells


def build_faces_with_topology(
    points: np.ndarray,
    cell_nodes: np.ndarray,
    cell_kinds: np.ndarray,
    runtime: Runtime,
) -> tuple[Faces, Cells, FaceTopology]:
    """同 :func:`build_faces`，额外返回面 → 顶点连接。

    面 → 顶点是 median-dual 对偶（``mesh/dual.py::build_dual_mesh_unstructured``）
    的必要输入，而 ``Faces`` 不存它 —— 构造期算完就丢了。这里把它带出来，供需要
    按「边」聚合的消费者使用。

    Args:
        points: ``(n_points, 3)`` 点坐标。
        cell_nodes: ``(n_cells, max_vertices)`` 单元→节点连接。
        cell_kinds: ``(n_cells,)`` 单元类型名。
        runtime: 决定输出张量的 dtype/device。

    Returns:
        ``(faces, cells, topology)``。
    """
    faces, cells, _index, topology = _build_faces_with_map(points, cell_nodes, cell_kinds, runtime)
    return faces, cells, topology


def _build_faces_with_map(
    points: np.ndarray,
    cell_nodes: np.ndarray,
    cell_kinds: np.ndarray,
    runtime: Runtime,
) -> tuple[Faces, Cells, FaceIndex, FaceTopology]:
    """``build_faces`` 的实现，额外返回「(单元, 局部面号) → 全局面号」映射与面拓扑。

    为什么需要它：CGNS 的边界条件给的是「单元 + 该单元的哪个局部面」
    （结构化用 PointRange 顶点范围，非结构用 ParentElementsPosition），
    而 ``Faces`` 只存 ``owner`` / ``neighbor``，没有局部面号。

    返回的映射表形状 ``(n_cells, MAX_LOCAL_FACES)``，``-1`` 表示该单元不存在
    这个局部面（例如四面体只有 4 个）。

    算法（全局去重，非逐单元）：

    1. 按单元类型分组，用各自的局部面模板展开出全部面；
    2. 三角形面补齐到最长面（**用该面首顶点填充**，不是 -1）；
    3. 对每张面的顶点编号排序后作为键，重复键即同一个面；
    4. 出现 2 次的为内部面，1 次的为边界面；
    5. 法向由绕序决定（模板统一朝外，且 owner 取编号较小侧）；
    6. 重排为「内部面在前、边界面在后」。

    补齐位的选择很关键：重复该面的首顶点会在扇形三角化里产生零面积三角形，
    对面积 / 法向 / 面心的求和均无影响；而若用 -1 填充，``points[-1]`` 会静默
    取到**最后一个点**，把面几何算错。
    """
    n_cells = _validate_cells(cell_nodes, cell_kinds)
    flat_nodes, raw_owner, real_len, raw_local = _expand_face_nodes(cell_nodes, cell_kinds)
    first, second, owner, neighbor, is_interior = _match_faces(flat_nodes, raw_owner, real_len)

    # 直接用 owner 侧的绕序算几何：模板统一朝外，且 `_match_faces` 保证面绕序取
    # 编号较小的那个单元，所以绕序法向天然由 owner 指向 neighbor。
    # 不再用几何中心纠正方向 —— 那在长宽比极大的扁平单元上会失效。
    area, normal, center = _face_geometry(points[flat_nodes[first]])

    # 绕序自检：同一张内部面在两侧单元下的绕序必须严格反向（面积向量点积 ≈ -1）。
    # 这是不依赖几何中心的强判据 —— 形心连线在长宽比极大的扁平单元上会误判。
    if bool(is_interior.any()):
        partner = second[is_interior]
        _, partner_normal, _ = _face_geometry(points[flat_nodes[partner]])
        agree = (normal[is_interior] * partner_normal).sum(axis=1)
        worst = float(agree.max().item())
        if worst > -0.999:
            k = int(agree.argmax().item())
            face_index = int(np.nonzero(is_interior)[0][k])
            raise MeshError(
                f"内部面绕序不一致：面 {face_index} 两侧绕序的面积向量点积={worst:.6f}"
                "（应为 -1，即两侧严格反向）。常见原因：局部面模板的顶点顺序"
                "与单元类型不匹配。"
            )

    faces, cells, perm = _assemble(
        faces_inputs=(area, normal, center, owner, neighbor),
        is_interior=is_interior,
        runtime=runtime,
        n_cells=n_cells,
    )
    match = _FaceMatch(first=first, second=second, is_interior=is_interior, perm=perm)
    index = FaceIndex(
        cell_local=_build_cell_local_map(n_cells, raw_owner, raw_local, match),
        boundary_by_vertices=_boundary_vertex_lookup(flat_nodes, real_len, match),
    )
    # 面 → 顶点：取 owner 侧绕序（`first` 已保证来自 owner 那侧），再按 `perm`
    # 重排成「内部面在前」，行序因此与 `faces` 逐行对应。
    topology = FaceTopology(
        nodes=np.ascontiguousarray(flat_nodes[first][perm]),
        sizes=np.ascontiguousarray(real_len[first][perm]),
    )
    return faces, cells, index, topology


def _validate_cells(cell_nodes: np.ndarray, cell_kinds: np.ndarray) -> int:
    """校验单元数组，返回单元数。

    Raises:
        ValueError: ``cell_kinds`` 长度与单元数不符。
        MeshError: 空网格、单元类型未知、或存在重复单元。
    """
    n_cells = int(cell_nodes.shape[0])
    if n_cells == 0:
        raise MeshError("网格没有任何单元")
    if cell_kinds.shape != (n_cells,):
        raise ValueError(f"cell_kinds 期望 shape=({n_cells},)，收到 {cell_kinds.shape}")

    known = sorted(LOCAL_FACES)
    unknown = sorted({str(kind) for kind in np.unique(cell_kinds)} - set(known))
    if unknown:
        raise MeshError(f"不支持的单元类型 {unknown}；已知类型：{', '.join(known)}")

    # 重复单元会让每个面都被当成「内部面」、体积翻倍，而所有几何自检仍然通过 ——
    # 这是最隐蔽的一类错误，必须在入口拒绝。典型来源是同一网格被重复导入。
    n_unique = np.unique(cell_nodes, axis=0).shape[0]
    if n_unique != n_cells:
        raise MeshError(
            f"存在重复单元：{n_cells} 个单元中只有 {n_unique} 个唯一连接。"
            "常见原因：同一网格被重复导入。"
        )
    return n_cells


def _expand_face_nodes(
    cell_nodes: np.ndarray, cell_kinds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按单元类型分组展开出全部原始面，并补齐到最长面。

    Returns:
        ``(flat_nodes, raw_owner, real_len)``：``flat_nodes`` 为 ``(n_raw_faces, widest)``，
        每行是一张面的顶点编号（短面含补齐位）；``raw_owner`` 是对应的单元编号；
        ``real_len`` 是每张面的**真实顶点数**。
    """
    node_blocks: list[np.ndarray] = []
    owner_blocks: list[np.ndarray] = []
    len_blocks: list[np.ndarray] = []
    local_blocks: list[np.ndarray] = []
    for kind in np.unique(cell_kinds):
        name = str(kind)
        mask = cell_kinds == kind
        faces = LOCAL_FACES[name]
        local = _local_faces_array(name)
        conn = cell_nodes[mask][:, : _n_vertices(name)]
        raw = conn[:, local]  # (m, n_faces_per_cell, n_vertices_per_face)
        node_blocks.append(raw.reshape(-1, raw.shape[2]))
        owner_blocks.append(np.repeat(np.nonzero(mask)[0], local.shape[0]))
        len_blocks.append(np.tile([len(face) for face in faces], int(mask.sum())))
        # 局部面号：与 owner_blocks 同序推进，供 BC 映射使用（见 _build_cell_local_map）
        local_blocks.append(np.tile(np.arange(local.shape[0]), int(mask.sum())))

    # 补齐到最长面：重复首顶点 → 零面积三角形，几何能直接用
    widest = max(block.shape[1] for block in node_blocks)
    flat_nodes = np.vstack(
        [
            block
            if block.shape[1] == widest
            else np.concatenate(
                [block, np.repeat(block[:, :1], widest - block.shape[1], axis=1)], axis=1
            )
            for block in node_blocks
        ]
    )
    return (
        flat_nodes,
        np.concatenate(owner_blocks),
        np.concatenate(len_blocks).astype(np.int64),
        np.concatenate(local_blocks).astype(np.int64),
    )


def _match_faces(
    flat_nodes: np.ndarray, raw_owner: np.ndarray, real_len: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按面键去重，返回 ``(first, second, owner, neighbor, is_interior)``。

    ``first`` 是每个唯一面在原始面数组中的**代表序号**，且保证它来自 ``owner``
    那一侧的单元 —— 因为局部面模板统一朝外，用该侧绕序算出的法向就自然由
    owner 指向 neighbor，不需要任何几何定向。``second`` 是同一张面在另一侧的
    原始序号（边界面为 -1），供调用方做绕序一致性自检。

    Raises:
        MeshError: 存在被 3 个及以上单元共用的面（非流形）。
    """
    # 面键只能用**真实顶点**：补齐位是各自的首顶点，不同单元补法不同，
    # 会让同一张面在三角面与四边形面共存时得到不同键（实测面数 8 → 9）。
    # 这里把补齐位置为哨兵 -1，排序后再比较。
    keys = flat_nodes.copy()
    keys[np.arange(flat_nodes.shape[1])[None, :] >= real_len[:, None]] = -1
    keys = np.sort(keys, axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    if counts.max() > 2:
        worst = int(counts.argmax())
        raise MeshError(
            f"存在非流形面：唯一面 {worst} 被 {int(counts[worst])} 个单元共用（最多应为 2）。"
            "常见原因：单元连接存在重复单元，或单元类型判定错误。"
        )

    order = np.argsort(inverse, kind="stable")
    starts = np.searchsorted(inverse[order], np.arange(counts.size))
    first = order[starts]
    is_interior = counts == 2
    second = np.where(is_interior, order[np.minimum(starts + 1, order.size - 1)], -1)

    cell_a = raw_owner[first]
    cell_b = np.where(is_interior, raw_owner[second], -1)

    # owner 取编号较小的单元，面绕序也取该侧：模板统一朝外，于是绕序法向
    # 天然由 owner 指向 neighbor。这一步就地替代了用几何中心做的定向。
    swap = is_interior & (cell_b < cell_a)
    owner = np.where(swap, cell_b, cell_a)
    neighbor = np.where(is_interior, np.where(swap, cell_a, cell_b), -1)
    # swap 时 first/second 必须**整体**对调：只换 first 会让两者指向同一个原始面，
    # 绕序自检就退化成同一向量自点积，恒得 +1 的假报警（实测 votex_street 面 546915）。
    prev_first = first
    first = np.where(swap, second, first)
    second = np.where(swap, prev_first, second)
    return first, second, owner, neighbor, is_interior


def _n_vertices(kind: str) -> int:
    """该单元类型的顶点数（由局部面模板的最大索引推出）。"""
    return max(max(face) for face in LOCAL_FACES[kind]) + 1


def _local_faces_array(kind: str) -> np.ndarray:
    """把某类型的局部面模板补齐成 ``(n_faces_per_cell, max_vertices_per_face)``。

    ``wedge`` / ``pyramid`` **同时含三角面与四边形面**，各面长度不齐 ——
    直接 ``np.asarray(..., dtype=int64)`` 会失败（numpy 不支持不规则嵌套），
    这是实测报错暴露出来的：棱柱就是混合面边的单元。

    补齐位填**该面首顶点的局部索引**：顶点重复后在扇形三角化里产生零面积三角形，
    对面积 / 法向 / 面心都没有影响。
    """
    faces = LOCAL_FACES[kind]
    widest = max(len(face) for face in faces)
    out = np.empty((len(faces), widest), dtype=np.int64)
    for row, face in enumerate(faces):
        out[row, : len(face)] = face
        out[row, len(face) :] = face[0]
    return out


def build_faces_from_cells(
    points: np.ndarray,
    cell_nodes: np.ndarray,
    cell_kind: str,
    runtime: Runtime,
) -> tuple[Faces, Cells]:
    """单一单元类型的便利包装（所有单元共用同一个 kind）。"""
    kinds = np.full(cell_nodes.shape[0], cell_kind, dtype="<U16")
    return build_faces(points, cell_nodes, kinds, runtime)


def _face_geometry(
    face_vertices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """算面积/单位法向/面心（numpy 版本，IO 期一次性计算）。

    几何**一律按 ``float64`` 计算，与目标精度无关**。理由不是「更保险」，而是
    量级所迫：``cell_centroid_from_faces`` 用「以坐标原点为锥顶」的散度公式，
    单项 ``|x|·A ≈ 6e-8`` 而合成量 ``V·C ≈ 5e-13``，相消约 5e3 倍。若这步走
    float32，形心绝对误差可达 ``~1e-4`` —— 与单元尺寸同量级，``|d|``、``d̂``
    以及全部非正交修正随之失效（见 docs/DATA_MODEL.md §4.2）。

    几何只在建网时算一次、不进时间步，用 f64 的代价是一次性的。
    """
    face_vertices = np.asarray(face_vertices, dtype=np.float64)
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


def _assemble(
    faces_inputs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    is_interior: np.ndarray,
    runtime: Runtime,
    n_cells: int,
) -> tuple[Faces, Cells, np.ndarray]:
    """把 numpy 结果转成 torch 容器，并重排为「内部面在前」。

    重排不是装饰：``Faces.n_interior`` 与残差装配的无掩码切片都依赖这个顺序
    （DATA_MODEL §4.1 的性能契约）。``np.unique`` 的输出顺序不保证内部面在前，
    所以这里必须显式拼接，不能依赖输入顺序。

    Returns:
        ``(faces, cells, perm)``。``perm`` 是重排索引，满足
        ``faces.field[k] == raw_field[perm[k]]``，BC 映射需要它反查全局面号。
    """
    area, normal, center, owner, neighbor = faces_inputs
    perm = np.concatenate([np.nonzero(is_interior)[0], np.nonzero(~is_interior)[0]])

    neighbor_sorted = neighbor[perm]

    # 体积/形心必须**在 f64 下算完再降精度**，不能直接用目标精度的 faces：
    # `cell_*_from_faces` 的散度公式单项 (|x|·A ≈ 6e-8) 比合成量 (V·C ≈ 5e-13)
    # 大五个数量级，f32 的舍入经此相消放大到 ~1e-4 —— 与单元尺寸同量级，
    # 形心失真后 |d| / d̂ / 全部非正交修正随之失效（docs/DATA_MODEL.md §4.2）。
    # 在 CPU 上算：几何本就来自 numpy，且只在建网时执行一次。
    heavy = Faces(
        owner=torch.as_tensor(owner[perm], dtype=torch.int64),
        neighbor=torch.as_tensor(neighbor_sorted, dtype=torch.int64),
        area=torch.as_tensor(area[perm], dtype=torch.float64),
        normal=torch.as_tensor(normal[perm], dtype=torch.float64),
        center=torch.as_tensor(center[perm], dtype=torch.float64),
        is_boundary=torch.as_tensor(neighbor_sorted < 0),
    )
    volume = cell_volume_from_faces(heavy, n_cells)
    centroid = cell_centroid_from_faces(heavy, volume, n_cells)

    faces = Faces(
        owner=runtime.tensor(owner[perm]),
        neighbor=runtime.tensor(neighbor_sorted),
        area=runtime.tensor(area[perm]),
        normal=runtime.tensor(normal[perm]),
        center=runtime.tensor(center[perm]),
        is_boundary=runtime.tensor(neighbor_sorted < 0),
    )
    return faces, Cells(volume=runtime.tensor(volume), center=runtime.tensor(centroid)), perm


class FaceTopology(NamedTuple):
    """面 → 顶点连接。

    ``Faces`` 只存 ``owner`` / ``neighbor``（单元级关系），没有顶点信息 —— 那是
    网格构造期的中间量。但 **median-dual 对偶**（格点型非结构）必须按「边」聚合
    子面，而边只能由面的顶点绕序得到，所以这里把它显式带出来。

    Attributes:
        nodes: ``(n_faces, widest)`` int64，每张面的顶点编号；短面用**该面首顶点**
            补齐（重复首顶点在扇形三角化里产生零面积三角形，对面积/法向/面心无影响；
            用 ``-1`` 补会让 ``points[-1]`` 静默取到末点）。绕序为 ``Faces`` 的
            owner 侧，且行序与 ``Faces`` 一致（内部面在前）。
        sizes: ``(n_faces,)`` int64，每张面的**真实**顶点数（去掉补齐位）。
    """

    nodes: np.ndarray
    sizes: np.ndarray


class _FaceMatch(NamedTuple):
    """``_match_faces`` 的去重结果与重排索引。

    打包在一起是为了让反查只需一个参数 —— 分开传会撞上 lizard 的参数个数上限（>6）。
    """

    first: np.ndarray
    second: np.ndarray
    is_interior: np.ndarray
    perm: np.ndarray


class FaceIndex(NamedTuple):
    """拓扑构造期产出的两种反查表，供 CGNS 的 BoundaryPatch 映射使用。

    CGNS 有两种定位边界面的方式，两种都备好，调用方不必重算拓扑：

    - **结构化**给「单元 + 该单元的哪个局部面」（``PointRange`` + ``GridLocation=Vertex``），
      用 ``cell_local`` 反查。
    - **非结构**给面元素的顶点连接（``GridLocation=FaceCenter`` 的元素集），用
      ``boundary_by_vertices`` 按顶点集合反查。这条路径**不依赖** CGNS 的局部面编号：
      CGNS 与 VTK 的单元面顺序不同，逐类型手写映射表错一次就是全盘错位。
    """

    cell_local: np.ndarray
    boundary_by_vertices: dict[tuple[int, ...], int]


def _global_of_unique(match: _FaceMatch) -> np.ndarray:
    """唯一面序号 → 重排后的全局面号。"""
    n_unique = int(match.first.size)
    global_of_unique = np.empty(n_unique, dtype=np.int64)
    global_of_unique[match.perm] = np.arange(n_unique, dtype=np.int64)
    return global_of_unique


def _build_cell_local_map(
    n_cells: int,
    raw_owner: np.ndarray,
    raw_local: np.ndarray,
    match: _FaceMatch,
) -> np.ndarray:
    """构造「(单元, 局部面号) → 全局面号」查找表。

    形状 ``(n_cells, MAX_LOCAL_FACES)``，``-1`` 表示该单元没有这个局部面。
    内部面在 owner 与 neighbor 两侧都登记 —— CGNS 的 ParentElementsPosition
    给出的是「该面所属单元 + 局部面号」，两侧都可能被引用。
    """
    global_of_unique = _global_of_unique(match)

    table = np.full((n_cells, MAX_LOCAL_FACES), -1, dtype=np.int64)
    table[raw_owner[match.first], raw_local[match.first]] = global_of_unique

    if bool(match.is_interior.any()):
        idx = np.nonzero(match.is_interior)[0]
        table[raw_owner[match.second[idx]], raw_local[match.second[idx]]] = global_of_unique[idx]
    return table


def _boundary_vertex_lookup(
    flat_nodes: np.ndarray,
    real_len: np.ndarray,
    match: _FaceMatch,
) -> dict[tuple[int, ...], int]:
    """边界面「顶点集合（升序）→ 全局面号」。

    非结构 CGNS 的 BC 指向面元素集，而 ``ElementConnectivity`` 是顶点编号 ——
    用顶点集合匹配是**唯一无歧义**的落点方式。

    这里是面级的 Python 循环（不是单元级，且只在初始化期跑一次）。
    """
    lookup: dict[tuple[int, ...], int] = {}
    global_of_unique = _global_of_unique(match)
    for unique_id in np.nonzero(~match.is_interior)[0]:
        raw = int(match.first[unique_id])
        vertices = flat_nodes[raw][: int(real_len[raw])]
        lookup[tuple(sorted(int(v) for v in vertices))] = int(global_of_unique[unique_id])
    return lookup


def load_cgns(
    path: str | Path, runtime: Runtime, *, read_boundary: bool = True
) -> UnstructuredMesh:
    """读取单 zone CGNS 网格，并（可选）解析边界条件。

    几何一律经 VTK 读取（同时支持 HDF5 与 ADF 两种容器）；**边界条件只有 h5py
    能读**，且仅支持 HDF5 容器 —— ADF 文件请传 ``read_boundary=False``。
    **BC 读不到就明确说读不到**，不假装成全是 wall。

    Args:
        path: CGNS 文件路径。
        runtime: 决定输出 dtype/device。
        read_boundary: 是否解析 ZoneBC。几何校验场景可关掉，避开「只看几何
            也要求 h5py + HDF5 容器」这个无关约束。

    Returns:
        :class:`UnstructuredMesh`。``read_boundary=False`` 或文件没有 ZoneBC 时
        ``patches`` 为空元组。

    Raises:
        IoError: 文件不存在、无法读取、或含多个 zone（多 zone 合并尚未实现）。
        MissingOptionalDependency: 未安装 pyvista/vtk；需读 BC 时未装 h5py。
        MeshError: BC 与网格不自洽（如 family 名无法判定类型）。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise IoError(f"网格文件不存在：{file_path}")

    points, cell_nodes, cell_kinds, zone_name, cell_dims = _read_zone_via_vtk(file_path)
    faces, cells, index, topology = _build_faces_with_map(points, cell_nodes, cell_kinds, runtime)

    patches: tuple[BoundaryPatch, ...] = ()
    if read_boundary:
        patches = read_bc_patches(
            file_path,
            zone_name,
            cell_local=index.cell_local,
            boundary_by_vertices=index.boundary_by_vertices,
            cell_dims=cell_dims,
        )

    # 保留原始几何：写 .vtu 需要单元→顶点连接，而 Faces/Cells 只存面与体积，
    # 无法反推。丢掉这一步会让非结构网格永远画不出场。
    return UnstructuredMesh(
        faces=faces,
        cells=cells,
        patches=patches,
        points=runtime.tensor(points),
        cell_nodes=runtime.tensor(np.ascontiguousarray(cell_nodes, dtype=np.int64)),
        cell_types=runtime.tensor(_cell_type_codes(cell_kinds)),
        face_nodes=runtime.tensor(topology.nodes),
        face_node_count=runtime.tensor(topology.sizes),
    )


#: 本模块单元名 → VTK 类型码（``VTK_CELL_NAMES`` 的反查）。
_NAME_TO_VTK: dict[str, int] = {name: code for code, name in VTK_CELL_NAMES.items()}


def _cell_type_codes(kinds: np.ndarray) -> np.ndarray:
    """单元类型名数组 → VTK 类型码数组。未识别的类型直接报错，不猜。"""
    codes = np.zeros(kinds.shape[0], dtype=np.int64)
    for name, code in _NAME_TO_VTK.items():
        codes[kinds == name] = code
    unknown = sorted({str(k) for k in np.unique(kinds)} - set(_NAME_TO_VTK))
    if unknown:
        raise MeshError(f"未知单元类型 {unknown}；已知：{sorted(_NAME_TO_VTK)}")
    return codes


def _read_zone_via_vtk(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, tuple[int, int, int] | None]:
    """用 VTK 读出单 zone 的点坐标、单元连接，以及（结构化时）单元尺寸。

    第五个返回值是 ``(ncx, ncy, ncz)``，非结构 zone 为 ``None`` —— BC 映射需要
    它才能把顶点范围换算成单元范围。
    """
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
        cell_kinds = np.full(cell_nodes.shape[0], "hexahedron", dtype="<U16")
        cell_dims = (dims[0] - 1, dims[1] - 1, dims[2] - 1)
        return points, cell_nodes, cell_kinds, zone_name, cell_dims

    if grid.IsA("vtkUnstructuredGrid"):
        cell_kinds, cell_nodes = _unstructured_cell_nodes(grid)
        return points, cell_nodes, cell_kinds, zone_name, None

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


def _unstructured_cell_nodes(grid: object) -> tuple[np.ndarray, np.ndarray]:
    """非结构网格 → (逐单元类型名, 补齐后的单元连接)。**支持混合单元类型**。

    VTK 与 CGNS 的单元顶点编号都是 0-based，无需偏移。

    补齐列用**该单元首顶点**填充，而不是 -1：``points[-1]`` 会静默取到最后一个点，
    把面几何与临时单元中心都算错。首顶点重复只会让临时中心略偏，仍在单元内部，
    不影响法向判定。
    """
    n_cells = int(grid.GetNumberOfCells())  # type: ignore[attr-defined]
    if n_cells == 0:
        raise MeshError("网格没有任何单元")

    types = _vtk_to_numpy(grid.GetCellTypesArray()).ravel().astype(np.int64)  # type: ignore[attr-defined]
    unique_types, inverse = np.unique(types, return_inverse=True)
    unknown = [int(t) for t in unique_types if int(t) not in VTK_CELL_NAMES]
    if unknown:
        raise MeshError(f"不支持的 VTK 单元类型 {unknown}；已知：{sorted(VTK_CELL_NAMES)}")
    names = np.array([VTK_CELL_NAMES[int(t)] for t in unique_types], dtype="<U16")
    cell_kinds = names[inverse]

    carray = grid.GetCells()  # type: ignore[attr-defined]
    connectivity = _vtk_to_numpy(carray.GetConnectivityArray()).ravel().astype(np.int64)
    offsets = _vtk_to_numpy(carray.GetOffsetsArray()).ravel().astype(np.int64)

    per_cell = np.diff(offsets)
    starts = offsets[:-1]
    max_nv = int(per_cell.max())

    # 逐列向量化填充：最多 max_nv 次操作（hex 为 8），不逐单元循环。
    # k=0 时每单元都有效，所以先填好第 0 列，后续缺位直接引用它。
    cell_nodes = np.empty((n_cells, max_nv), dtype=np.int64)
    for k in range(max_nv):
        valid = per_cell > k
        cell_nodes[valid, k] = connectivity[starts[valid] + k]
        cell_nodes[~valid, k] = cell_nodes[~valid, 0]
    return cell_kinds, cell_nodes


def face_patch_from_indices(
    name: str, kind: BoundaryKind, face_index: Sequence[int], runtime: Runtime
) -> BoundaryPatch:
    """由面编号列表构造 patch（供 BC 读取与测试使用）。"""
    return BoundaryPatch(
        name=name,
        kind=kind,
        face_index=runtime.tensor(list(face_index)),
    )


#: 结构化六面体在 6 个方向上的局部面号，与 ``LOCAL_FACES["hexahedron"]`` 一致：
#: 0/1 = x-min/x-max，2/3 = y-min/y-max，4/5 = z-min/z-max。
_AXIS_MIN_LOCAL_FACE = (0, 2, 4)
_AXIS_MAX_LOCAL_FACE = (1, 3, 5)
_AXIS_NAMES = ("x", "y", "z")


def build_structured(
    shape: tuple[int, ...],
    bounds: tuple[tuple[float, float], ...],
    runtime: Runtime,
    *,
    default_kind: BoundaryKind = BoundaryKind.WALL,
) -> StructuredMesh:
    """均匀结构化网格：1D / 2D / 3D。

    内部一律展开成**六面体**：1D 视为 ``(nx, 1, 1)``、2D 视为 ``(nx, ny, 1)``。
    这样面拓扑、几何度量、几何自检全部复用三维那一套，不必为低维再写一份
    （AGENTS「宁可少一个功能，不要多一份重复实现」）。

    代价要说清：退化方向也会产生边界面，因此 1D 网格同样有 6 组 patch。
    对 1D 问题，非主方向物理上等价于无限大平板，算例里配 ``symmetry`` 即可。

    Args:
        shape: 每维单元数，``(nx,)`` / ``(nx, ny)`` / ``(nx, ny, nz)``，每维 ``>= 1``。
        bounds: 每维 ``(min, max)``，长度须与 ``shape`` 一致，且 ``max > min``。
        runtime: 决定 dtype/device。
        default_kind: 生成 patch 用的边界类型。**只是占位** —— 边界条件的权威
            来源是算例 TOML 的 ``[boundary.<name>]``（DATA_MODEL §4.3）。

    Returns:
        :class:`StructuredMesh`。``patches`` 按 ``x_min`` / ``x_max`` / ``y_min`` …
        命名，与 CASE_FORMAT §4.1 的坐标键一致。

    Raises:
        ValueError: ``shape`` / ``bounds`` 的维度或取值不合法。
    """
    if not 1 <= len(shape) <= 3:
        raise ValueError(f"shape 长度必须是 1 / 2 / 3，收到 {len(shape)}")
    if len(bounds) != len(shape):
        raise ValueError(f"bounds 长度须与 shape 一致（{len(shape)}），收到 {len(bounds)}")
    if any(n < 1 for n in shape):
        raise ValueError(f"shape 每一维必须 >= 1，收到 {shape}")
    for axis, (low, high) in enumerate(bounds):
        if not high > low:
            raise ValueError(f"第 {axis} 维 bounds={bounds[axis]} 非法：max 必须大于 min")

    # 补齐到三维：缺的维取 1 个单元、范围 (0, 1)。显式写出类型，避免被推成变长元组。
    cell_counts: tuple[int, int, int] = (
        shape[0],
        shape[1] if len(shape) > 1 else 1,
        shape[2] if len(shape) > 2 else 1,
    )
    extents: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        bounds[0],
        bounds[1] if len(bounds) > 1 else (0.0, 1.0),
        bounds[2] if len(bounds) > 2 else (0.0, 1.0),
    )

    points, cell_nodes = _uniform_hex_grid(cell_counts, extents)
    kinds = np.full(cell_nodes.shape[0], "hexahedron", dtype="<U16")
    faces, cells, index, _topology = _build_faces_with_map(points, cell_nodes, kinds, runtime)
    patches = _directional_patches(cell_counts, index.cell_local, default_kind, runtime)

    # 顶点坐标随网格带走：格点型（node-centered）的对偶网格构造要以顶点为锚
    # （mesh/dual.py），而这一步之后再没有别的机会拿到它 —— `cells.center` 是形心，
    # 由它反推顶点只在均匀直角网格上才碰巧成立。
    return StructuredMesh(
        faces=faces,
        cells=cells,
        shape=shape,
        patches=patches,
        points=runtime.tensor(points),
    )


def _uniform_hex_grid(
    cells: tuple[int, int, int],
    extents: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    """规则格点 → ``(顶点坐标, 单元连接)``。

    顶点编号 **i 最快**（``i + ni*(j + nj*k)``），与 ``_structured_cell_nodes``
    的 ``point_id`` 一致 —— 两者不一致会让单元取到错顶点，几何整体错乱。
    """
    nx, ny, nz = cells
    ni, nj, nk = nx + 1, ny + 1, nz + 1
    xs = np.linspace(extents[0][0], extents[0][1], ni)
    ys = np.linspace(extents[1][0], extents[1][1], nj)
    zs = np.linspace(extents[2][0], extents[2][1], nk)

    index = np.arange(ni * nj * nk)
    i = index % ni
    j = (index // ni) % nj
    k = index // (ni * nj)
    points = np.stack([xs[i], ys[j], zs[k]], axis=1).astype(np.float64)
    return points, _structured_cell_nodes(ni, nj, nk)


def _directional_patches(
    cells: tuple[int, int, int],
    cell_local: np.ndarray,
    kind: BoundaryKind,
    runtime: Runtime,
) -> tuple[BoundaryPatch, ...]:
    """按 6 个方向切出边界面。"""
    patches: list[BoundaryPatch] = []
    for axis in range(3):
        for suffix, table, plane in (
            ("min", _AXIS_MIN_LOCAL_FACE, 0),
            ("max", _AXIS_MAX_LOCAL_FACE, cells[axis] - 1),
        ):
            patches.append(
                BoundaryPatch(
                    name=f"{_AXIS_NAMES[axis]}_{suffix}",
                    kind=kind,
                    face_index=runtime.tensor(
                        _plane_face_ids(cells, axis, plane, table[axis], cell_local)
                    ),
                )
            )
    return tuple(patches)


def _plane_face_ids(
    cells: tuple[int, int, int],
    axis: int,
    plane: int,
    local_face: int,
    cell_local: np.ndarray,
) -> list[int]:
    """某一方向上的一层单元 → 该层每单元指定局部面的全局面号。"""
    nx, ny, nz = cells
    i, j, k = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
    coords = (i.ravel(), j.ravel(), k.ravel())
    # 单元行号与 _structured_cell_nodes 同序：k 最快
    cell_ids = coords[2] + nz * (coords[1] + ny * coords[0])
    layer = cell_ids[coords[axis] == plane]

    face_ids = cell_local[layer, local_face]
    missing = int(np.count_nonzero(face_ids < 0))
    if missing:
        raise MeshError(f"{_AXIS_NAMES[axis]} 方向 plane={plane} 上有 {missing} 个单元没有边界面")
    return [int(v) for v in face_ids]


__all__ = [
    "LOCAL_FACES",
    "VTK_CELL_NAMES",
    "UnstructuredMesh",
    "build_faces",
    "build_faces_from_cells",
    "build_structured",
    "face_patch_from_indices",
    "load_cgns",
]
