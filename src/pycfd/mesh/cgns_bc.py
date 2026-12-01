"""读 CGNS 的 ZoneBC 树并转成 mesh 层的 ``BoundaryPatch``。

**只有 h5py 能读 BC**：VTK 9.6 的 ``vtkCGNSReader`` 不暴露任何 BC API
（``GetNumberOfBCDataArrays`` / ``GetBCDataArray`` 之类根本不存在，实测确认）。
ADF 容器的 CGNS 连 h5py 也读不了，属已知限制。

两条路径按 zone 类型区分，定位方式完全不同：

- **结构化**：BC 给顶点范围（``PointRange`` + ``GridLocation=Vertex``），映射到
  「单元 + 该单元哪个方向的局部面」。
- **非结构**：BC 给面元素编号范围（``GridLocation=FaceCenter``），该范围指向 zone 下的
  ``Elements_t`` 面元素集（TRI_3 / QUAD_4）。这里**按顶点集合匹配**落到全局面号，
  刻意不走 ``ParentElementsPosition`` —— CGNS 与 VTK 的单元面编号顺序不同，
  逐类型手写映射表错一次就是全盘错位，而顶点集合匹配无歧义。

按 **family 名**聚合 patch 而不是按 BC 名：一个算例的边界条件是按物理含义分的
（wall / symm / inlet），而 BC 名常是 ``dom-1`` 这类无语义编号。
"""

# pyright: reportAttributeAccessIssue=false
# pyright: reportIndexIssue=false
# pyright: reportOperatorIssue=false
# h5py 不发布类型存根，Group / Dataset 的 __contains__、__getitem__ 与属性访问都无法
# 静态校验；它还是可选依赖（函数内 import），静态分析本就看不到。范围仅限本模块 ——
# 与 loaders.py 对 VTK 的处理同一理由。真正的错误由 tests/ 的真实网格用例暴露。

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from pycfd.core.errors import IoError, MeshError, MissingOptionalDependency
from pycfd.mesh.boundary import BoundaryKind, BoundaryPatch

#: family 名（小写）→ 边界类型。
#:
#: **这里只做「认得就填、认不得就留空」的机械映射，不做语义猜测**：判不出时
#: :func:`_kind_of` 返回 ``None``，由算例 TOML 的 ``[boundary.<name>].kind`` 显式给出。
#: 名字推断在 ICEM / Pointwise / 各类导出器之间差异很大（``FAR`` vs ``farfield``），
#: 靠猜会静默把远场当壁面；宁可少填，让配置成为唯一答案。
_FAMILY_TO_KIND: dict[str, BoundaryKind] = {
    "wall": BoundaryKind.WALL,
    "symm": BoundaryKind.SYMMETRY,
    "symmetry": BoundaryKind.SYMMETRY,
    "in": BoundaryKind.INLET,
    "inlet": BoundaryKind.INLET,
    "inflow": BoundaryKind.INLET,
    "out": BoundaryKind.OUTLET,
    "outlet": BoundaryKind.OUTLET,
    "outflow": BoundaryKind.OUTLET,
    "farfield": BoundaryKind.FARFIELD,
    "far_field": BoundaryKind.FARFIELD,
    "periodic": BoundaryKind.PERIODIC,
}

#: 结构化单元在「某个方向为常量」时，对应本项目 ``LOCAL_FACES["hexahedron"]``
#: 的哪个局部面（索引即 VTK 的 hexahedron 面顺序）。
#: 0: i-min, 1: i-max, 2: j-min, 3: j-max, 4: k-min, 5: k-max
_AXIS_MIN_LOCAL = (0, 2, 4)
_AXIS_MAX_LOCAL = (1, 3, 5)


@dataclass(frozen=True, slots=True)
class _RawBC:
    """一条 BC 的原始读入结果，尚未映射到面编号。"""

    name: str
    family: str | None
    location: str
    point_range: tuple[int, ...]

    @property
    def label(self) -> str:
        """用于 patch 名与报错的标识：优先 family，退回 BC 名。"""
        return self.family or self.name


@dataclass
class _Aggregate:
    """按 family 聚合的中间态。``kind=None`` 表示网格层认不出该 family。"""

    kind: BoundaryKind | None
    faces: list[np.ndarray] = field(default_factory=list)


def read_patches(
    path: str | Path,
    zone_name: str,
    *,
    cell_local: np.ndarray,
    boundary_by_vertices: dict[tuple[int, ...], int],
    cell_dims: tuple[int, int, int] | None,
) -> tuple[BoundaryPatch, ...]:
    """读单 zone 的 ZoneBC，返回按 family 聚合的边界分组。

    Args:
        path: CGNS 文件路径（须为 HDF5 容器）。
        zone_name: zone 名，须与网格几何所用的 zone 一致。
        cell_local: ``(n_cells, MAX_LOCAL_FACES)``，``(单元, 局部面号) → 全局面号``，
            ``-1`` 表示该单元没有这个局部面。结构化 zone 用它反查。
        boundary_by_vertices: ``边界面顶点集合（升序，0-based）→ 全局面号``。
            非结构 zone 用它反查。
        cell_dims: 结构化的单元尺寸 ``(ncx, ncy, ncz)``；非结构传 ``None``。

    Returns:
        边界分组元组；没有 ZoneBC 时为空元组（**不假装成全是 wall**）。

    Raises:
        MissingOptionalDependency: 未安装 h5py。
        IoError: 文件或 zone 不存在，或容器不是 HDF5。
        MeshError: BC 与网格不自洽（面缺失、family 名无法判定类型、找不到面元素集）。
    """
    try:
        import h5py
    except ImportError as exc:
        raise MissingOptionalDependency("h5py", extra="post") from exc

    file_path = Path(path)
    if not file_path.is_file():
        raise IoError(f"网格文件不存在：{file_path}")
    if not _is_hdf5(file_path):
        raise IoError(
            f"CGNS 容器不是 HDF5（可能是 ADF），无法读取边界条件：{file_path}。"
            "h5py 只支持 HDF5 容器；请用 cgnsconvert 转成 HDF5 后重试。"
        )

    with h5py.File(file_path, "r") as handle:
        zone = _find_zone(handle, zone_name)
        if "ZoneBC" not in zone:
            return ()

        raw_bcs = _read_zone_bc(zone["ZoneBC"])
        if not raw_bcs:
            return ()

        # 非结构路径还要继续读 zone 下的 Elements_t，必须在文件关闭前做完 ——
        # 把 zone 带到 with 块外再用会得到 Invalid group id（实测踩到）。
        if cell_dims is None:
            return _unstructured_patches(raw_bcs, zone, boundary_by_vertices=boundary_by_vertices)

    return _structured_patches(raw_bcs, cell_local=cell_local, cell_dims=cell_dims)


def _is_hdf5(path: Path) -> bool:
    """按魔数判断是否为 HDF5 容器（ADF 的魔数是 'ADF Database'）。"""
    with path.open("rb") as handle:
        head = handle.read(8)
    return head.startswith(b"\x89HDF\r\n\x1a\n")


def _attr_text(node: object, key: str) -> str:
    """读 CGNS 节点在 HDF5 attrs 里的字符串元数据（如 ``label``）。"""
    value = node.attrs.get(key)  # type: ignore[attr-defined]
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    return str(value)


def _group_keys(node: object) -> list[str]:
    """取 HDF5 group 的键列表。

    本模块里 h5py 是**可选依赖**（函数内 import），所以节点一律标注为 ``object``。
    直接 ``for x in node`` 会被类型检查判为「object 不可迭代」，而写
    ``node.keys()`` 又触发 ruff SIM118。把这一步收敛到一个 helper，两边的限制同时避开，
    也不必在每个调用点写 ``type: ignore``。
    """
    return list(node.keys())


def _find_base(handle: object) -> object:
    """定位 CGNS 的 Base 节点。

    **名字不固定**：实测同一套网格，原始 ADF 转成 HDF5（`cgnsconvert -h`）后 base 名
    是 `BASE#1` 而不是 `Base`。按名字取会让「格式转换成功但边界仍读不出」这种半通状态
    出现，所以这里按**结构**识别：含 `Zone_t` 子节点的顶层 group 就是 base。
    """
    for name in _group_keys(handle):
        node = handle[name]  # type: ignore[index]
        if not hasattr(node, "keys"):
            continue
        if any(_attr_text(node[key], "label") == "Zone_t" for key in _group_keys(node)):
            return node
    raise IoError("CGNS 中找不到含 Zone_t 的 Base 节点；文件可能不是有效的 CGNS")


def _find_zone(handle: object, zone_name: str) -> object:
    """在 Base 下定位 zone 节点。

    VTK 报出的 zone 名是**它自己的类名**（``vtkStructuredGrid``），而 CGNS 里的
    zone 节点名是 ``blk-1`` 这类名字，两者对不上 —— 这是实测踩到的：几何读取
    不用这个名字所以一直没暴露，接 BC 才撞上。

    当前只支持单 zone（多 zone 在几何读取阶段已报错），因此名字对不上时回退到
    唯一的 ``Zone_t``；有多个则明确报错而不是猜。
    """
    base = _find_base(handle)
    base_keys = _group_keys(base)
    if zone_name in base_keys:
        return base[zone_name]  # type: ignore[index]

    candidates = [k for k in base_keys if _attr_text(base[k], "label") == "Zone_t"]  # type: ignore[index]
    if len(candidates) == 1:
        return base[candidates[0]]  # type: ignore[index]
    raise IoError(
        f"CGNS 中无法确定 zone：VTK 报出的名字是 {zone_name!r}，"
        f"而 CGNS 里有 {len(candidates)} 个 Zone_t（{candidates}）。"
    )


def _text_of(node: object, key: str = " data") -> str:
    """读 CGNS 的字符型 `` data`` 节点并解码。"""
    raw = np.asarray(node[key][()])  # type: ignore[index]
    return bytes(raw.ravel().astype("uint8")).decode("utf-8", "replace").rstrip("\x00 ")


def _span_from_list(values: np.ndarray, name: str) -> tuple[int, int]:
    """把 ``PointList`` 折成 ``(min, max)`` 区间，并校验它确实连续。

    CGNS 的 ``PointRange`` 是矩形范围，``PointList`` 是显式编号列表。上游下游都按
    「区间」处理，所以这里折成区间 —— 但只有**编号连续**时折算才等价。不连续就报错，
    而不是悄悄取 min/max 把中间不属于该 BC 的面一并圈进来。
    """
    if values.size == 0:
        raise MeshError(f"BC {name!r} 的 PointList 为空")
    low, high = int(values.min()), int(values.max())
    if values.size != high - low + 1:
        raise MeshError(
            f"BC {name!r} 的 PointList 不连续（{values.size} 项，范围 {low}..{high}）："
            "当前实现只支持连续编号区间"
        )
    return low, high


def _read_zone_bc(zone_bc: object) -> list[_RawBC]:
    """遍历 ZoneBC 下每条 BC，取回名称、family、GridLocation 与编号区间。

    支持两种编号写法：

    - ``PointRange``：矩形范围，结构化 zone 的常见形式
    - ``PointList``：显式列表，非结构 zone 常见；仅接受**连续**编号（见
      :func:`_span_from_list`）

    实测：`TransientForeStage` 的 ICEM 导出用的是 ``PointList`` + ``FaceCenter``，
    而旧实现只认 ``PointRange``，于是所有 BC 被静默跳过、``patches`` 返回空 ——
    文件读得进、边界全丢，属于最难发现的一类失败。
    """
    collected: list[_RawBC] = []
    for name in zone_bc:  # type: ignore[attr-defined]
        node = zone_bc[name]  # type: ignore[index]
        if not hasattr(node, "keys"):
            continue
        if "PointRange" in node:
            span = tuple(int(v) for v in np.asarray(node["PointRange"][" data"][()]).ravel())
        elif "PointList" in node:
            span = _span_from_list(np.asarray(node["PointList"][" data"][()]).ravel(), str(name))
        else:
            # 两条都没有：无法定位到面（例如只给了 FamilySpecified）
            continue
        family = _text_of(node["FamilyName"]) if "FamilyName" in node else None
        location = _text_of(node["GridLocation"]) if "GridLocation" in node else ""
        collected.append(
            _RawBC(
                name=str(name),
                family=family or None,
                location=location,
                point_range=span,
            )
        )
    return collected


#: CGNS 面元素类型 → 每个元素的顶点数（5 = TRI_3，7 = QUAD_4）。
#: 其余类型（10 = TETRA_4、13 = PENTA_6、12 = HEXA_8 …）是体单元，不是边界面。
_FACE_ELEMENTS: dict[int, int] = {5: 3, 7: 4}


def _unstructured_patches(
    raw_bcs: list[_RawBC],
    zone: object,
    *,
    boundary_by_vertices: dict[tuple[int, ...], int],
) -> tuple[BoundaryPatch, ...]:
    """非结构 zone：BC 的元素编号范围 → 面元素顶点 → 全局面号。"""
    element_sets = _read_face_element_sets(zone)
    if not element_sets:
        raise MeshError(
            "非结构 zone 有 ZoneBC 但找不到面元素集（Elements_t 中类型为 TRI_3 / QUAD_4 的集合），"
            "无法把 BC 落到具体面上。"
        )

    aggregates: dict[str, _Aggregate] = {}
    try:
        for bc in raw_bcs:
            if bc.location != "FaceCenter":
                raise MeshError(
                    f"BC {bc.name!r} 的 GridLocation 是 {bc.location!r}，"
                    "非结构 zone 需要 'FaceCenter'"
                )
            faces = _faces_in_span(
                _element_span(bc), element_sets, boundary_by_vertices, name=bc.name
            )
            _accumulate(aggregates, bc, faces)
    except MeshError as exc:
        # ICEM 式布局：ZoneBC 的 PointRange 落在另一套编号，与本仓的
        # 「元素范围 → 面顶点」不相容。这类文件的**边界本身就是具名 Elements_t**
        # （FAR / WALL / SYMM1 …），直接按集合名建 patch 即可。
        # 只对这一种失败回退，别的 MeshError 照常抛。
        if "不与任何面元素集相交" not in str(exc):
            raise
        patches = _patches_from_sets(element_sets, boundary_by_vertices)
        if not patches:
            raise
        return patches

    return _to_patches(aggregates)


def _patches_from_sets(
    element_sets: list[tuple[str, int, int, int, np.ndarray]],
    lookup: dict[tuple[int, ...], int],
) -> tuple[BoundaryPatch, ...]:
    """每个具名面元素集 → 一个 patch（节点名即 patch 名）。

    这是 ICEM 一类导出器的原生布局：``FAR`` / ``WALL`` / ``OUT`` / ``SYMM1`` …
    各自是一个 ``Elements_t``。体单元集（``FLUID``）已在
    :func:`_read_face_element_sets` 里按元素类型过滤掉了。

    ``kind`` 由 :func:`_kind_from_label` 查表，查不到就是 ``None`` —— 网格层不猜，
    由算例 TOML 的 ``[boundary.<name>].kind`` 决定。
    """
    patches: list[BoundaryPatch] = []
    for set_name, _start, _end, n_verts, connectivity in element_sets:
        count = connectivity.size // n_verts
        if count == 0:
            continue
        faces = _match_vertices(connectivity.reshape(count, n_verts), lookup, name=set_name)
        patches.append(
            BoundaryPatch(
                name=set_name,
                kind=_kind_from_label(set_name),
                face_index=_to_int64_tensor(faces),
            )
        )
    return tuple(patches)


def _read_face_element_sets(
    zone: object,
) -> list[tuple[str, int, int, int, np.ndarray]]:
    """读 zone 下所有面元素集，返回 ``(节点名, start, end, n_verts, connectivity)``。

    节点名一并带回来：ICEM 这类导出器把每条边界写成 zone 级的 ``Elements_t``，
    **节点名就是边界名**（``FAR`` / ``WALL`` / ``SYMM1`` …）。名字以前被丢弃了，
    于是「按名字直接建 patch」那条路只能重新遍历 zone —— 实测那条路会拿到 tuple
    并抛 TypeError，所以改成在这里一次取够。
    """
    sets: list[tuple[str, int, int, int, np.ndarray]] = []
    for key in zone:  # type: ignore[attr-defined]
        node = zone[key]  # type: ignore[index]
        if not hasattr(node, "keys") or _attr_text(node, "label") != "Elements_t":
            continue
        if "ElementRange" not in node or "ElementConnectivity" not in node:
            continue
        n_verts = _FACE_ELEMENTS.get(int(np.asarray(node[" data"][()]).ravel()[0]))
        if n_verts is None:
            continue
        bounds = np.asarray(node["ElementRange"][" data"][()]).ravel()
        connectivity = np.asarray(node["ElementConnectivity"][" data"][()]).ravel()
        sets.append(
            (
                str(key),
                int(bounds[0]),
                int(bounds[1]),
                n_verts,
                connectivity.astype(np.int64),
            )
        )
    return sets


def _element_span(bc: _RawBC) -> tuple[int, int]:
    """非结构 BC 的 PointRange 是元素编号范围（含端点，1-based）。"""
    if len(bc.point_range) != 2:
        raise MeshError(
            f"BC {bc.name!r} 的 PointRange 有 {len(bc.point_range)} 个值，"
            "非结构 zone 需要 2 个（元素编号范围）"
        )
    return bc.point_range[0], bc.point_range[1]


def _faces_in_span(
    span: tuple[int, int],
    element_sets: list[tuple[str, int, int, int, np.ndarray]],
    lookup: dict[tuple[int, ...], int],
    *,
    name: str,
) -> np.ndarray:
    """把一段元素编号范围落到全局面号上。

    范围可能跨越多个元素集 —— 实测 mix.cgns 的 OUT 就同时覆盖 tri_OUT 与 quad_OUT，
    因此逐集求交集，而不是假定一条 BC 只对应一个集合。
    """
    first, last = span
    pieces: list[np.ndarray] = []
    for _set_name, start, end, n_verts, connectivity in element_sets:
        lo = max(first, start)
        hi = min(last, end)
        if lo > hi:
            continue
        offset = lo - start
        count = hi - lo + 1
        block = connectivity[offset * n_verts : (offset + count) * n_verts]
        pieces.append(_match_vertices(block.reshape(count, n_verts), lookup, name=name))

    if not pieces:
        raise MeshError(f"BC {name!r} 的元素范围 [{first}, {last}] 不与任何面元素集相交")
    return np.concatenate(pieces)


def _match_vertices(
    block: np.ndarray, lookup: dict[tuple[int, ...], int], *, name: str
) -> np.ndarray:
    """按顶点集合把面元素匹配到全局面号。

    CGNS 的顶点编号是 1-based，本项目内部是 0-based，这里统一减一。顶点集合取
    升序元组作键 —— 面元素的顶点列出次序不可依赖，形状相同而顺序不同的面
    必须归一到同一个键。
    """
    ids = np.empty(block.shape[0], dtype=np.int64)
    for row in range(block.shape[0]):
        key = tuple(sorted(int(v) - 1 for v in block[row]))
        face = lookup.get(key)
        if face is None:
            raise MeshError(
                f"BC {name!r} 的第 {row} 个面元素 {key} 在网格边界面上找不到匹配。"
                "常见原因：该面不在边界上，或顶点编号基准不一致。"
            )
        ids[row] = face
    return ids


def _structured_patches(
    raw_bcs: list[_RawBC],
    *,
    cell_local: np.ndarray,
    cell_dims: tuple[int, int, int],
) -> tuple[BoundaryPatch, ...]:
    """结构化 zone：顶点范围 → (单元, 局部面号) → 全局面号。"""
    vertex_dims: tuple[int, int, int] = (
        cell_dims[0] + 1,
        cell_dims[1] + 1,
        cell_dims[2] + 1,
    )  # 顶点数 = 单元数 + 1

    aggregates: dict[str, _Aggregate] = {}
    for bc in raw_bcs:
        if bc.location != "Vertex":
            raise MeshError(
                f"BC {bc.name!r} 的 GridLocation 是 {bc.location!r}，结构化 zone 需要 'Vertex'"
            )
        faces = _structured_face_ids(
            bc, cell_local=cell_local, cell_dims=cell_dims, vertex_dims=vertex_dims
        )
        _accumulate(aggregates, bc, faces)

    return _to_patches(aggregates)


def _accumulate(aggregates: dict[str, _Aggregate], bc: _RawBC, faces: np.ndarray) -> None:
    """把一条 BC 的面并入对应 family 的聚合。"""
    kind = _kind_of(bc)
    entry = aggregates.setdefault(bc.label, _Aggregate(kind=kind))
    if entry.kind is not kind:
        raise MeshError(
            f"family {bc.label!r} 对应了多种边界类型：{entry.kind} 与 {kind}。"
            "同一 family 的物理含义必须一致。"
        )
    entry.faces.append(faces)


def _to_patches(aggregates: dict[str, _Aggregate]) -> tuple[BoundaryPatch, ...]:
    """聚合结果 → BoundaryPatch 元组。"""
    return tuple(
        BoundaryPatch(
            name=name,
            kind=aggregate.kind,
            face_index=_to_int64_tensor(
                np.concatenate(aggregate.faces) if aggregate.faces else np.empty(0)
            ),
        )
        for name, aggregate in aggregates.items()
    )


def _structured_face_ids(
    bc: _RawBC,
    *,
    cell_local: np.ndarray,
    cell_dims: tuple[int, int, int],
    vertex_dims: tuple[int, int, int],
) -> np.ndarray:
    """把一个顶点范围的 BC 映射成全局面号数组。

    ``PointRange`` 是 1-based 的 ``(i1, j1, k1, i2, j2, k2)`` 顶点范围。恰好有一个
    方向退化为常量时，它表示该方向的一个整面：常量在 1 侧取 min 面、在 ``n_vertex``
    侧取 max 面。其余两维给出单元范围 ``[lo-1, hi-1]``。
    """
    if len(bc.point_range) != 6:
        raise MeshError(
            f"BC {bc.name!r} 的 PointRange 有 {len(bc.point_range)} 个值，结构化 zone 需要 6 个"
        )

    lo = [bc.point_range[0], bc.point_range[1], bc.point_range[2]]
    hi = [bc.point_range[3], bc.point_range[4], bc.point_range[5]]

    axis = next((d for d in range(3) if lo[d] == hi[d]), None)
    if axis is None:
        raise MeshError(
            f"BC {bc.name!r} 的 PointRange 没有任何方向退化：对于结构化 zone，这既不是"
            "边界面也不是已支持的内部面。"
        )

    fixed = lo[axis]
    n_vertex = vertex_dims[axis]
    if fixed == 1:
        local_face = _AXIS_MIN_LOCAL[axis]
        plane_index = 0
    elif fixed == n_vertex:
        local_face = _AXIS_MAX_LOCAL[axis]
        plane_index = cell_dims[axis] - 1
    else:
        raise MeshError(
            f"BC {bc.name!r} 在 {axis} 方向的固定值是 {fixed}，既不是 1 也不是顶点数"
            f" {n_vertex}：位于域内部的面不能当作边界条件。"
        )

    ranges = []
    for d in range(3):
        if d == axis:
            ranges.append((plane_index, plane_index + 1))
        else:
            # 顶点 [lo, hi] 对应单元 [lo-1, hi-2]（0-based，含端点）：单元 j 覆盖
            # 顶点 j..j+1，必须整体落在该顶点范围内，因此右端取 hi-1（开区间）。
            # 写成 hi 会多出整整一层单元 —— 实测 lidcavity 上就是这条越界报错。
            ranges.append((lo[d] - 1, hi[d] - 1))
    ii, jj, kk = np.meshgrid(
        np.arange(*ranges[0]), np.arange(*ranges[1]), np.arange(*ranges[2]), indexing="ij"
    )
    cells = _structured_cell_ids(ii.ravel(), jj.ravel(), kk.ravel(), cell_dims)
    faces = cell_local[cells, local_face]
    missing = int(np.count_nonzero(faces < 0))
    if missing:
        raise MeshError(
            f"BC {bc.name!r} 映射时有 {missing} 个单元在该方向没有边界面。"
            "常见原因：网格单元顺序与 CGNS 的 i/j/k 约定不一致。"
        )
    return faces.astype(np.int64)


def _structured_cell_ids(
    i: np.ndarray, j: np.ndarray, k: np.ndarray, cell_dims: tuple[int, int, int]
) -> np.ndarray:
    """(i, j, k) → 单元行号。**必须与 ``loaders._structured_cell_nodes`` 同序**。

    后者用 ``np.meshgrid(..., indexing="ij").ravel()`` 展开单元，C 顺序意味着
    **k 最快**；CGNS 自身按 i 最快编号，两者不同，容易静默错位。这里复现的是
    本项目内部的顺序，因此与 ``cell_local`` 的行号一致。
    """
    ncx, ncy, ncz = cell_dims
    if np.any(i >= ncx) or np.any(j >= ncy) or np.any(k >= ncz):
        raise MeshError(
            f"BC 的单元范围越界：({i.max()}, {j.max()}, {k.max()}) 超出 单元尺寸 {cell_dims}"
        )
    return (k + ncz * (j + ncy * i)).astype(np.int64)


def _kind_from_label(label: str) -> BoundaryKind | None:
    """family/节点名 → 边界类型；查不到返回 ``None``（**不猜**）。

    精确匹配优先，失败再按前缀匹配并取最长命中（``SYMM1`` → ``symm``，
    且不会被 ``in`` 抢走 ``inflow``）。
    """
    key = label.strip().lower()
    kind = _FAMILY_TO_KIND.get(key)
    if kind is not None:
        return kind
    prefixed = [name for name in _FAMILY_TO_KIND if key.startswith(name)]
    if prefixed:
        return _FAMILY_TO_KIND[max(prefixed, key=len)]
    return None


def _kind_of(bc: _RawBC) -> BoundaryKind | None:
    """由 family 名查表；**查不到就返回 ``None``，不猜、也不报错**。

    为什么不再猜测也不报错：

    - 各导出器的 family 命名差异很大（ICEM 的 ``FAR`` / ``SYMM1`` vs Pointwise 的
      ``farfield`` / ``symmetry``）。靠名字猜有**静默猜错**的风险 —— 把远场当壁面
      不会报错，只会让解看起来「外边界怪怪的」。
    - 更关键的是：本仓的**数值路径本来就不看** ``BoundaryPatch.kind`` ——
      ``case/build.py::build_boundary_regions`` 用的是算例 TOML 里的
      ``[boundary.<name>].kind``。所以网格层猜出来的 kind 只是「参考信息」。

    于是分工是：网格层只如实报告它**认得**的（精确匹配 → 前缀匹配，前缀匹配用来
    兜住 ``SYMM1`` 这类带序号的名字），认不得就留空；真正的判定权在配置文件。
    """
    return _kind_from_label(bc.label)


def _to_int64_tensor(values: np.ndarray) -> torch.Tensor:
    """把面编号数组转成 int64 张量（与 ``Faces`` 索引的 dtype 约定一致）。"""
    return torch.from_numpy(np.ascontiguousarray(values, dtype=np.int64))
