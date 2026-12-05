r"""格点型（node-centered）对偶网格构造。

把**格心型**网格（未知量在单元形心，``docs/DATA_MODEL.md`` §4.2）转换成格点型所需的
**对偶网格**：未知量落在节点上，控制体是以节点为中心的「对偶体积」，其表面由对偶面
（相邻两节点之间的内界面）与物理边界上的半面片组成。

## 为什么转换后下游一行不改

残差装配的公式

.. math::

    \frac{dU_i}{dt} = -\frac{1}{V_i}\sum_{f\in\mathrm{faces}(i)} (F\cdot n)_f A_f

对「单元」与「对偶控制体」**是同一个式子** —— 只是 ``i`` 从单元换成节点、``V_i`` 换成
对偶体积、``f`` 换对偶面。所以本模块直接产出一个
:class:`pycfd.mesh.structured.StructuredMesh`，其 ``faces`` / ``cells`` 装的是**对偶**
拓扑与几何：``assemble`` / ``viscous`` / ``cfl`` / ``jacobian`` / ``linalg`` 都不需要
改动，因为它们只认 ``Faces`` 契约（内部面在前、边界面 ``neighbor == -1``，见
``docs/DATA_MODEL.md`` §4.1），不认「单元」这个词。

反过来说：**下游任何按 `n_cells` 语义做的特判，都是这次重构漏掉的地方。**

## 几何口径（一律在 ``float64`` 下算完再降到目标 dtype）

设三轴节点坐标 ``X[i] / Y[j] / Z[k]``（由原网格顶点坐标去重得到），节点在对偶方向上
占的跨度为

.. math::

    s_i = \begin{cases}
    \tfrac{1}{2}(x_1 - x_0), & i = 0 \\
    \tfrac{1}{2}(x_{i+1} - x_{i-1}), & 0 < i < n \\
    \tfrac{1}{2}(x_n - x_{n-1}), & i = n
    \end{cases}

即**边界节点只占半格** —— 对偶控制体被计算域边界截断。这不是近似，而是格点型的定义：
边界节点就在物理边界上，再往外没有它的那一半。

- 对偶体积：``V(i,j,k) = s_i · s_j · s_k``。实际取值**由对偶面几何用散度定理反算**
  （:func:`pycfd.mesh.metrics.cell_volume_from_faces`），再与上式比对，比对不上直接报错。
  这样「残差用的面几何」与「除的体积」出自同一套数据 —— 两者各算一套会让守恒性出现
  微小失配（``docs/DATA_MODEL.md`` §4.2 的精度约定就是为此而设）。
- 对偶面：``x`` 向内部面位于 ``(X[i]+X[i+1])/2``，面积 ``s_j · s_k``，法向 ``+x``
  （从 owner=``i`` 指向 neighbor=``i+1``）；边界面位于 ``X[0]`` / ``X[n]``，法向朝外。
  ``y`` / ``z`` 同理。

## 局限（明确记录，不静默降级）

只支持**直角张量积**结构化网格，即 :func:`pycfd.mesh.loaders.build_structured` 的产出。
曲线坐标或非结构网格（CGNS）需要 median-dual 构造，本模块**直接报错**而不是给出错误
几何 —— 对偶体积算错不会让网格「看起来坏掉」，只会让所有残差除以一个错的体积，
而残差仍然守恒、曲线仍然平滑，是最难回溯的一类缺陷。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from pycfd.mesh.boundary import BoundaryKind, BoundaryPatch
from pycfd.mesh.cells import Cells
from pycfd.mesh.metrics import cell_volume_from_faces
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces

#: 几何一律在这个 dtype 下算完再降（DATA_MODEL §4.2 精度约定）。
_WORK_DTYPE = torch.float64

#: 体积自洽校验的相对容差。散度定理与张量积公式在浮点下只差舍入，
#: 留两个数量级余量以覆盖 f64 在细网格上的累加误差。
_VOLUME_RTOL = 1e-12

#: 轴名，与 ``docs/CASE_FORMAT.md`` §4.1 的坐标键一致。
_AXIS_NAMES: tuple[str, str, str] = ("x", "y", "z")

#: 把 ``(i, j, k)`` 轴序重排成「以某轴为主轴」的三维序。
#: ``axis=0`` 保持 ``(i,j,k)``；``axis=1`` 需要 ``(j,k,i)``；``axis=2`` 需要 ``(k,i,j)``。
_AXIS_PERM: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


@dataclass(frozen=True, slots=True)
class _FaceBlock:
    """拼进统一 :class:`Faces` 之前的一批同构面。

    Attributes:
        owner: ``(n,)`` int64。
        neighbor: ``(n,)`` int64，边界面为 ``-1``。
        area: ``(n,)`` 浮点（工作 dtype）。
        normal: ``(n, 3)`` 浮点（工作 dtype）。
        center: ``(n, 3)`` 浮点（工作 dtype）。
        is_boundary: 本块是否全部是边界面。
    """

    owner: torch.Tensor
    neighbor: torch.Tensor
    area: torch.Tensor
    normal: torch.Tensor
    center: torch.Tensor
    is_boundary: bool


def _axis_coordinates(points: torch.Tensor, axis: int, count: int) -> torch.Tensor:
    """取某轴上的唯一坐标（升序），并校验数量等于该轴的节点数。

    只接受**直角张量积**网格：节点位置可写成三个一维坐标的张量积。曲线坐标网格
    不满足这一点，唯一值数量必然对不上 —— 此时报错，而不是把一条曲线当成直线
    算出错的面积。

    Args:
        points: ``(n_points, 3)`` 顶点坐标。
        axis: 0 / 1 / 2。
        count: 该轴应有的节点数（单元数 + 1）。

    Returns:
        ``(count,)``，工作 dtype。

    Raises:
        ValueError: 唯一值数量与 ``count`` 不符 —— 该网格不是直角张量积，
            ``build_dual_mesh`` 需要的几何锚点不存在。
    """
    values = torch.unique(points[:, axis].to(_WORK_DTYPE))
    if values.numel() != count:
        raise ValueError(
            f"{_AXIS_NAMES[axis]} 轴的唯一坐标数为 {values.numel()}，但节点数应为 {count}。"
            "本模块只支持直角张量积结构化网格（build_structured 的产出）；"
            "曲线坐标 / 非结构网格需要 median-dual 构造，尚未实现"
        )
    return values


def _node_spans(coords: torch.Tensor) -> torch.Tensor:
    """每个节点在对偶方向上占的跨度（边界节点占半格）。

    Args:
        coords: ``(n,)`` 升序节点坐标，``n >= 2``。

    Returns:
        ``(n,)`` 跨度；``sum()`` 恰等于该方向的域长度。

    Raises:
        ValueError: 节点数小于 2。
    """
    n = int(coords.numel())
    if n < 2:
        raise ValueError(f"每个方向至少要有 2 个节点，收到 {n}")
    deltas = coords[1:] - coords[:-1]
    if bool((deltas <= 0).any()):
        raise ValueError("节点坐标必须严格递增：存在重复或倒序的坐标")
    spans = torch.empty_like(coords)
    spans[0] = 0.5 * deltas[0]
    spans[-1] = 0.5 * deltas[-1]
    if n > 2:
        spans[1:-1] = 0.5 * (deltas[:-1] + deltas[1:])
    return spans


def _node_ids(shape: tuple[int, int, int]) -> torch.Tensor:
    """节点编号网格 ``nid = k + nk*(j + nj*i)``（**k 最快**）。

    与 :class:`pycfd.mesh.structured.StructuredMesh` 的全局编号约定一致，也与
    ``build_structured`` 的单元排序同源 —— 两者若漂移，``index()`` 会静默指向
    错误的单元。

    Args:
        shape: ``(ni, nj, nk)`` 节点数。

    Returns:
        ``(ni, nj, nk)`` int64。
    """
    ni, nj, nk = shape
    i = torch.arange(ni, dtype=torch.int64).view(ni, 1, 1)
    j = torch.arange(nj, dtype=torch.int64).view(1, nj, 1)
    k = torch.arange(nk, dtype=torch.int64).view(1, 1, nk)
    return k + nk * (j + nj * i)


def _unit_normal(n: int, axis: int, sign: float, like: torch.Tensor) -> torch.Tensor:
    """``(n, 3)`` 的坐标轴单位法向。"""
    normal = torch.zeros((n, 3), dtype=like.dtype, device=like.device)
    normal[:, axis] = sign
    return normal


def _stack_center(components: dict[int, torch.Tensor], expected: int) -> torch.Tensor:
    """把「按轴向存放的坐标分量」拼成 ``(n, 3)`` 的面心 / 节点坐标。

    Args:
        components: 轴号 → 张量，三者的元素个数必须相同。
        expected: 期望的元素个数（拼好后的行数）。

    Returns:
        ``(expected, 3)``，分量顺序恒为 ``(x, y, z)``。
    """
    planes: list[torch.Tensor] = []
    for axis in range(3):
        flat = components[axis].reshape(-1)
        if flat.numel() != expected:
            raise ValueError(f"轴 {axis} 的分量长度 {flat.numel()} 与期望 {expected} 不一致")
        planes.append(flat)
    return torch.stack(planes, dim=-1)


def _interior_block(
    axis: int,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    spans: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ids: torch.Tensor,
) -> _FaceBlock:
    """某方向上全部**内部**对偶面（相邻两节点之间的界面）。

    内部面法向取 ``+e_axis``：owner 是主轴索引较小的一侧，于是
    ``normal · (center[neighbor] - center[owner]) > 0`` 自动成立
    （``docs/DATA_MODEL.md`` §4.4 的方向约定）。
    """
    a = axis
    b = (axis + 1) % 3
    c = (axis + 2) % 3
    ids_abc = ids.permute(_AXIS_PERM[axis])
    na, nb, nc = ids_abc.shape
    coords_a, coords_b, coords_c = coords[a], coords[b], coords[c]
    span_b, span_c = spans[b], spans[c]

    owner = ids_abc[:-1].reshape(-1)
    n_planes = na - 1
    area = (span_b.view(1, nb, 1) * span_c.view(1, 1, nc)).expand(n_planes, nb, nc).reshape(-1)
    mid = 0.5 * (coords_a[:-1] + coords_a[1:])
    components = {
        a: mid.view(n_planes, 1, 1).expand(n_planes, nb, nc),
        b: coords_b.view(1, nb, 1).expand(n_planes, nb, nc),
        c: coords_c.view(1, 1, nc).expand(n_planes, nb, nc),
    }
    return _FaceBlock(
        owner=owner,
        neighbor=ids_abc[1:].reshape(-1),
        area=area,
        normal=_unit_normal(owner.numel(), axis, 1.0, area),
        center=_stack_center(components, n_planes * nb * nc),
        is_boundary=False,
    )


def _boundary_block(
    axis: int,
    last: bool,
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    spans: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ids: torch.Tensor,
) -> _FaceBlock:
    """某方向某一端上的**边界**对偶面（落在物理边界上的半面片）。

    边界节点本身就在物理边界上，所以对偶控制体在这一侧只有半个格子 —— 面积用
    ``spans`` 的边界半格值，而不是相邻两节点间距的一半之外再加什么。

    Args:
        axis: 0 / 1 / 2。
        last: ``False`` 取轴起点（``min`` 端），``True`` 取终点（``max`` 端）。
        coords: 三轴节点坐标。
        spans: 三轴节点跨度。
        ids: :func:`_node_ids` 的节点编号网格。
    """
    a = axis
    b = (axis + 1) % 3
    c = (axis + 2) % 3
    ids_abc = ids.permute(_AXIS_PERM[axis])
    nb, nc = ids_abc.shape[1], ids_abc.shape[2]
    coords_a, coords_b, coords_c = coords[a], coords[b], coords[c]
    span_b, span_c = spans[b], spans[c]
    plane = -1 if last else 0

    owner = ids_abc[plane].reshape(-1)
    area = (span_b.view(nb, 1) * span_c.view(1, nc)).reshape(-1)
    components = {
        a: coords_a[plane].expand(nb, nc),
        b: coords_b.view(nb, 1).expand(nb, nc),
        c: coords_c.view(1, nc).expand(nb, nc),
    }
    n = owner.numel()
    return _FaceBlock(
        owner=owner,
        neighbor=torch.full((n,), -1, dtype=torch.int64, device=owner.device),
        area=area,
        # 边界法向**朝外**：起点端为 -e_axis，终点端为 +e_axis。
        normal=_unit_normal(n, axis, 1.0 if last else -1.0, area),
        center=_stack_center(components, nb * nc),
        is_boundary=True,
    )


def _concat(blocks: Sequence[_FaceBlock]) -> Faces:
    """把若干面块按给定顺序拼成一个 :class:`Faces`（工作 dtype，不降精度）。

    **调用方负责顺序**：内部面块必须全部排在边界面块之前，否则 ``n_interior``
    切片会切错（``docs/DATA_MODEL.md`` §4.1 的性能契约）。
    """
    owner = torch.cat([block.owner for block in blocks])
    flags: list[torch.Tensor] = []
    for block in blocks:
        flag = torch.full(
            (block.owner.numel(),), block.is_boundary, dtype=torch.bool, device=owner.device
        )
        flags.append(flag)
    is_boundary = torch.cat(flags)
    return Faces(
        owner=owner,
        neighbor=torch.cat([block.neighbor for block in blocks]),
        area=torch.cat([block.area for block in blocks]),
        normal=torch.cat([block.normal for block in blocks]),
        center=torch.cat([block.center for block in blocks]),
        is_boundary=is_boundary,
    )


def _cast_faces(faces: Faces, dtype: torch.dtype) -> Faces:
    """把面的浮点字段降到目标 dtype（索引与布尔字段保持不变）。"""
    return Faces(
        owner=faces.owner,
        neighbor=faces.neighbor,
        area=faces.area.to(dtype),
        normal=faces.normal.to(dtype),
        center=faces.center.to(dtype),
        is_boundary=faces.is_boundary,
    )


def _volume_tolerance(coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> float:
    """体积自洽校验的相对容差，随坐标量级放大。

    散度定理 ``V = (1/3)Σ (x_f·n_f)·A_f`` 里单项 ``|x_f|·A_f`` 比合成量 ``V`` 大
    ``|x|/h`` 倍（DATA_MODEL §4.2 的「严重相消」），所以浮点相对误差的量级是
    ``eps·|x|/h`` 而**不是** ``eps``。

    用固定 ``1e-12`` 会把远离原点的**合法**网格判成几何错误 —— 实测 40 单元 1D：
    ``x∈[1000,1001]`` 已达 ``4.5e-12``、``x∈[1e6,1e6+1]`` 达 ``4.7e-09``。而
    ``tests/test_mesh_geometry_precision.py`` 恰恰要求支持 ``|x|/单元尺度 ≳ 1e3``。

    真正的几何错误（面积少算一半、法向反号）误差是 O(1)，远高于任何一条这样的
    容差线，所以放宽不会漏报。

    Args:
        coords: 三轴节点坐标（工作 dtype，升序）。

    Returns:
        相对容差，恒 ``>= _VOLUME_RTOL``。
    """
    magnitude = max(float(coords[axis].abs().max()) for axis in range(3))
    spacing = min(float((coords[axis][1:] - coords[axis][:-1]).min()) for axis in range(3))
    eps = float(torch.finfo(_WORK_DTYPE).eps)
    # 64 倍余量：实测误差是 ~eps·|x|/h 的 1/2（1e6 那一档 4.7e-9 vs 8.9e-9 上界）。
    return max(_VOLUME_RTOL, 64.0 * eps * (magnitude / spacing))


def _check_volumes(volume: torch.Tensor, analytic: torch.Tensor, rtol: float) -> None:
    """散度定理反算的对偶体积必须与张量积公式一致。

    这是本模块**唯一的自检**，也是最有价值的一条：它同时验证了「面积是否算对」
    「法向是否定向正确」「每个节点的面是否闭合」。三者中任一写错，体积都会偏，
    而残差仍然守恒 —— 不设这道闸就只能靠肉眼看流场。

    Args:
        volume: 散度定理算出的 ``(n,)`` 体积。
        analytic: 张量积公式给出的 ``(n,)`` 体积。
        rtol: 相对容差，见 :func:`_volume_tolerance`。
    """
    if volume.numel() != analytic.numel():
        raise ValueError(f"对偶体积长度 {volume.numel()} 与解析值长度 {analytic.numel()} 不一致")
    if bool((analytic <= 0).any()):
        raise ValueError("解析对偶体积存在非正值：节点坐标或跨度算错了")
    rel = (volume - analytic).abs() / analytic
    worst = float(rel.max()) if rel.numel() else 0.0
    if worst > rtol:
        idx = int(rel.argmax())
        raise ValueError(
            f"对偶体积与张量积解析值不一致：最大相对误差 {worst:.3e} > {rtol:.3e}"
            f"（节点 {idx}：散度定理 {float(volume[idx]):.12e} "
            f"vs 解析 {float(analytic[idx]):.12e}）。"
            "面几何、法向定向或闭合性之一写错了"
        )


def _node_centers(
    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    node_shape: tuple[int, int, int],
) -> torch.Tensor:
    """节点坐标 ``(n_nodes, 3)``，按 k 最快编号排列。

    与 :func:`_node_ids` 同序（``(i,j,k)`` 的 C 序展平），所以 ``reshape(-1)`` 就是
    节点编号顺序，不需要额外排序。
    """
    return _stack_center(
        {
            0: coords[0].view(-1, 1, 1).expand(node_shape),
            1: coords[1].view(1, -1, 1).expand(node_shape),
            2: coords[2].view(1, 1, -1).expand(node_shape),
        },
        node_shape[0] * node_shape[1] * node_shape[2],
    )


def _boundary_patches(
    interior: Sequence[_FaceBlock],
    boundary: Sequence[tuple[str, _FaceBlock]],
    device: torch.device,
) -> tuple[BoundaryPatch, ...]:
    """6 组边界 patch，命名与 ``build_structured`` 一致（``x_min`` … ``z_max``）。

    名字必须对齐：算例 TOML 的 ``[boundary.<name>]`` 是按名字匹配的，改名等于让所有
    现有算例配置失效。``kind`` 只是占位 —— 权威来源是 TOML（DATA_MODEL §4.3），
    与 ``build_structured`` 里 ``default_kind`` 的角色相同。
    """
    offset = sum(block.owner.numel() for block in interior)
    patches: list[BoundaryPatch] = []
    for name, block in boundary:
        count = block.owner.numel()
        patches.append(
            BoundaryPatch(
                name=name,
                kind=BoundaryKind.WALL,
                face_index=torch.arange(offset, offset + count, dtype=torch.int64, device=device),
            )
        )
        offset += count
    return tuple(patches)


def build_dual_mesh(mesh: StructuredMesh) -> StructuredMesh:
    """由格心型结构化网格造出**格点型**对偶网格。

    返回的 :class:`StructuredMesh` 在类型上与输入同构，但语义完全变了：

    - ``faces`` 是**对偶面**（相邻两节点之间 / 物理边界上），仍满足「内部面在前、
      边界面 ``neighbor == -1``」；
    - ``cells.volume`` 是**对偶体积**，``cells.center`` 是**节点坐标**；
    - ``shape`` 是**节点数** ``(nx+1, ny+1, nz+1)``（1D / 2D 补齐到三维，与
      ``build_structured`` 的处理一致）；
    - ``patches`` 沿用 ``x_min`` / ``x_max`` … 的命名，因此算例 TOML 的
      ``[boundary.<name>]`` 不需要改名；
    - ``points`` 为 ``None``：对偶网格的顶点是「原单元形心 + 原面心 + 原边中点」，
      不是节点，不能拿节点坐标冒充 —— 也不该拿它再对偶化一次。

    Args:
        mesh: 格心型结构化网格，**必须带顶点坐标**（``mesh.points``）。

    Returns:
        对偶网格（``StructuredMesh``），几何已降到 ``mesh.points.dtype``。

    Raises:
        ValueError: ``mesh.points`` 为 ``None``；或网格不是直角张量积（曲线坐标 /
            非结构）；或对偶体积与解析值不符。

    Note:
        ``volume`` 加和等于原网格的总体积 —— 对偶网格是原域的**分割**而不是重采样，
        因此全域守恒量 ``Σ V_node · q_node`` 仍然是域上的积分。这一条由
        ``tests/test_dual.py`` 钉住。
    """
    points = mesh.points
    if points is None:
        raise ValueError(
            "该 StructuredMesh 没有顶点坐标（points），无法构造对偶网格。"
            "顶点位置无法由 cells.center 反推（center 是形心，不是顶点平均），"
            "所以这里不猜。请用 build_structured 生成网格，或在加载时填充 points"
        )

    cells_shape: tuple[int, int, int] = (
        mesh.shape[0],
        mesh.shape[1] if len(mesh.shape) > 1 else 1,
        mesh.shape[2] if len(mesh.shape) > 2 else 1,
    )
    node_shape: tuple[int, int, int] = (
        cells_shape[0] + 1,
        cells_shape[1] + 1,
        cells_shape[2] + 1,
    )

    coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = (
        _axis_coordinates(points, 0, node_shape[0]),
        _axis_coordinates(points, 1, node_shape[1]),
        _axis_coordinates(points, 2, node_shape[2]),
    )
    spans: tuple[torch.Tensor, torch.Tensor, torch.Tensor] = (
        _node_spans(coords[0]),
        _node_spans(coords[1]),
        _node_spans(coords[2]),
    )
    ids = _node_ids(node_shape)

    interior = [_interior_block(axis, coords, spans, ids) for axis in range(3)]
    boundary: list[tuple[str, _FaceBlock]] = []
    for axis in range(3):
        for last in (False, True):
            suffix = "max" if last else "min"
            block = _boundary_block(axis, last, coords, spans, ids)
            boundary.append((f"{_AXIS_NAMES[axis]}_{suffix}", block))

    faces = _concat([*interior, *(block for _, block in boundary)])

    n_nodes = node_shape[0] * node_shape[1] * node_shape[2]
    volume = cell_volume_from_faces(faces, n_nodes)
    analytic = (
        spans[0].view(-1, 1, 1) * spans[1].view(1, -1, 1) * spans[2].view(1, 1, -1)
    ).reshape(-1)
    _check_volumes(volume, analytic, _volume_tolerance(coords))

    dtype = points.dtype
    return StructuredMesh(
        faces=_cast_faces(faces, dtype),
        cells=Cells(
            volume=volume.to(dtype),
            center=_node_centers(coords, node_shape).to(dtype),
        ),
        shape=node_shape,
        patches=_boundary_patches(interior, boundary, points.device),
        points=None,
    )


__all__ = ["build_dual_mesh"]
