"""几何自检（docs/DATA_MODEL.md §4.4）。

这些检查的价值在于**报错信息**：只抛 ``MeshError("网格无效")`` 等于没报错。
每条检查都给出最差单元/面的编号与具体数值，否则大网格上根本无从定位。

自检可以直接判定读取正确与否 —— 不需要跑求解器。这也是 CGNS loader 能被
独立验证的原因（见 ``loaders.py``）。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import torch

from pycfd.core.errors import MeshError
from pycfd.mesh.boundary import BoundaryPatch
from pycfd.mesh.cells import Cells
from pycfd.mesh.topology import Faces

#: 法向模长与 1 的允许偏差。f64 下 1e-12 足够严格，又不会被舍入噪声触发。
_NORMAL_TOL = 1e-12


def check_cell_volumes(cells: Cells) -> None:
    """体积必须全部为正。

    Raises:
        MeshError: 存在非正体积，消息中含最差单元的编号与数值。
    """
    if cells.volume.numel() == 0:
        raise MeshError("网格没有任何单元")
    worst_index = int(cells.volume.argmin().item())
    worst = float(cells.volume[worst_index].item())
    if worst <= 0.0:
        raise MeshError(
            f"存在非正体积：最差单元 {worst_index} 的 volume={worst:.6e}。"
            "常见原因：顶点顺序导致负体积、或单元退化。"
        )


def check_face_areas(faces: Faces) -> None:
    """面积必须全部为正（零面积即退化面）。

    Raises:
        MeshError: 存在非正面积。
    """
    if faces.area.numel() == 0:
        raise MeshError("网格没有任何面")
    worst_index = int(faces.area.argmin().item())
    worst = float(faces.area[worst_index].item())
    if worst <= 0.0:
        raise MeshError(
            f"存在非正面积：最差面 {worst_index} 的 area={worst:.6e}。"
            "常见原因：重复顶点、共线顶点导致面退化。"
        )


def check_normal_is_unit(faces: Faces) -> None:
    """法向必须是单位向量。

    Raises:
        MeshError: 存在模长偏离 1 超过容差的面。
    """
    normal_length = torch.sqrt((faces.normal * faces.normal).sum(dim=-1))
    deviation = (normal_length - 1.0).abs()
    worst_index = int(deviation.argmax().item())
    worst = float(deviation[worst_index].item())
    if worst > _NORMAL_TOL:
        raise MeshError(
            f"法向未归一化：最差面 {worst_index} 的 |‖n‖-1|={worst:.3e}（容差 {_NORMAL_TOL:.0e}）。"
        )


def check_face_orientation(faces: Faces, cells: Cells, *, strict_geometric: bool = False) -> None:
    """内部面法向必须由 owner 指向 neighbor。

    **默认不跑几何判据**。``normal · (c_neighbor - c_owner) > 0`` 在长宽比极大的
    扁平单元上会失效 —— 两侧形心连线几乎落在面内，符号由数值噪声决定。实测
    mix.cgns 上 4 751 917 个内部面的绕序全部严格自洽、单元体积全为正，而该判据
    仍误报 992 个（每单元仅 1 个面，dot 中位数 -0.20）。

    绕序正确性改由 ``build_faces`` 的绕序自检保证：它比较同一张面在两侧单元
    下的面积向量（应严格反向），不依赖几何中心，对任意长宽比都成立。

    这是最容易「看起来能跑」的错误：符号写反后显式推进仍会给出非 NaN 的解，
    只是解在反向演化。所以仍需保留专项断言，只是判据换了地方。

    Args:
        faces: 面拓扑与几何。
        cells: 单元几何。
        strict_geometric: 为 ``True`` 时才启用形心连线判据。仅适用于长宽比
            温和的网格（如单元测试里的规则网格），大长宽比网格请用默认值。

    Raises:
        MeshError: ``strict_geometric=True`` 且存在方向错误的面，
            消息含最差面的编号与点积值。
    """
    if not strict_geometric:
        return

    interior = ~faces.is_boundary
    if not bool(interior.any()):
        return

    owner_center = cells.center[faces.owner[interior]]
    neighbor_center = cells.center[faces.neighbor[interior]]
    dot = (faces.normal[interior] * (neighbor_center - owner_center)).sum(dim=-1)

    worst_pos = int(dot.argmin().item())
    worst = float(dot[worst_pos].item())
    if worst <= 0.0:
        face_index = int(torch.nonzero(interior).squeeze(-1)[worst_pos].item())
        raise MeshError(
            f"内部面法向方向错误：面 {face_index} 的 normal·(c_neighbor-c_owner)={worst:.6e} ≤ 0。"
            "法向应由 owner 指向 neighbor（DATA_MODEL §4.4）。"
        )


def check_boundary_faces_are_last(faces: Faces) -> None:
    """内部面必须排在边界面之前。

    这是性能契约（DATA_MODEL §4.1）：装配时用 ``[:n_interior]`` 无掩码切片。
    顺序错了不会算错结果，但会让每次装配多生成一次布尔掩码 —— 这类退化
    不会报错，只会悄悄变慢，所以必须显式校验。

    Raises:
        MeshError: 边界面之后又出现了内部面。
    """
    is_boundary = faces.is_boundary
    if bool(is_boundary.all()) or not bool(is_boundary.any()):
        return
    n_interior = int((~is_boundary).sum().item())
    if bool(is_boundary[:n_interior].any()):
        first_bad = int(torch.nonzero(is_boundary[:n_interior]).squeeze(-1)[0].item())
        raise MeshError(
            f"面排序违反「内部面在前」：面 {first_bad} 位于内部面区间却不满足 neighbor>=0。"
            f"内部面共 {n_interior} 个，应占前 {n_interior} 个位置。"
        )


def check_neighbor_matches_is_boundary(faces: Faces) -> None:
    """``is_boundary`` 必须等价于 ``neighbor == -1``。

    两者冗余存储（DATA_MODEL §4.1）。冗余的好处是热路径少一次比较，
    代价是可能不同步 —— 所以这条检查是那一份冗余的保险。

    Raises:
        MeshError: 两者不一致。
    """
    derived = faces.neighbor < 0
    mismatch = derived != faces.is_boundary
    if bool(mismatch.any()):
        index = int(torch.nonzero(mismatch).squeeze(-1)[0].item())
        raise MeshError(
            f"is_boundary 与 neighbor 不一致：面 {index} 的 "
            f"neighbor={int(faces.neighbor[index].item())}、"
            f"is_boundary={bool(faces.is_boundary[index].item())}。"
        )


def check_total_volume(cells: Cells, expected: float, *, rtol: float = 1e-6) -> None:
    """单元体积之和必须等于域体积。

    这是**不依赖求解器**的读取正确性判据：读错拓扑（少单元、面失败）几乎
    必然让总体积偏离。

    Args:
        cells: 单元几何。
        expected: 期望的域体积（由网格或算例给出）。
        rtol: 相对容差。

    Raises:
        MeshError: 相对偏差超过 ``rtol``。
    """
    if expected <= 0.0:
        raise ValueError(f"expected 必须为正，收到 {expected}")
    total = float(cells.volume.sum().item())
    rel = abs(total - expected) / expected
    if rel > rtol:
        raise MeshError(
            f"总体积不符：Σ V={total:.10e}，期望 {expected:.10e}，相对偏差 {rel:.3e} > {rtol:.0e}。"
        )


class MeshLike(Protocol):
    """``check_mesh`` 需要的网格形状。

    用协议而非具体类型：``UnstructuredMesh`` 与 ``StructuredMesh`` 都满足，
    ``check.py`` 不必硬依赖任一容器的实现。

    属性写成 ``@property`` 而不是普通字段：两个容器都是 frozen dataclass，
    字段只读；若在协议里声明成可写，basedpyright 会判定二者不兼容。
    """

    @property
    def faces(self) -> Faces: ...

    @property
    def cells(self) -> Cells: ...

    @property
    def patches(self) -> tuple[BoundaryPatch, ...]: ...


def check_face_references(faces: Faces, n_cells: int) -> None:
    """``owner`` / ``neighbor`` 必须指向存在的单元。

    边界面 ``neighbor == -1`` 是**合法哨兵**，不参与本检查（由
    ``check_neighbor_matches_is_boundary`` 保证它与 ``is_boundary`` 一致）。

    越界引用有两种后果：``index_add_`` 直接报错，或索引恰好绕回别的单元而
    静默丢贡献。后者更危险，所以要在装配之前挡住。

    Raises:
        MeshError: 存在越界引用，消息含面编号与实际取值。
    """
    if len(faces) == 0:
        raise MeshError("网格没有任何面")

    owner_low = int(faces.owner.min())
    owner_high = int(faces.owner.max())
    if owner_low < 0 or owner_high >= n_cells:
        worst = int((faces.owner.argmin() if owner_low < 0 else faces.owner.argmax()).item())
        raise MeshError(
            f"owner 引用越界：面 {worst} 的 owner={int(faces.owner[worst].item())}，"
            f"合法范围 [0, {n_cells})"
        )

    interior = ~faces.is_boundary
    if not bool(interior.any()):
        return

    neighbor = faces.neighbor[interior]
    neighbor_low = int(neighbor.min())
    neighbor_high = int(neighbor.max())
    if neighbor_low < 0 or neighbor_high >= n_cells:
        worst = int((neighbor.argmin() if neighbor_low < 0 else neighbor.argmax()).item())
        face_index = int(torch.nonzero(interior).squeeze(-1)[worst].item())
        raise MeshError(
            f"neighbor 引用越界：面 {face_index} 的 neighbor={int(neighbor[worst].item())}，"
            f"合法范围 [0, {n_cells})"
        )


def check_isolated_cells(faces: Faces, n_cells: int) -> None:
    """每个单元至少要邻接一个面。

    孤立单元的通量恒为零、体积也无从由面几何推出。它通常意味着拓扑构造漏匹配
    ——而漏匹配的单元在后面会以「某个单元体积为 0」的形式暴露，离真因很远。

    Raises:
        MeshError: 存在孤立单元，消息含首个孤立单元的编号。
    """
    # 先守范围：``index_add_`` 遇到越界索引会抛 RuntimeError，那会中断收集式流程，
    # 把「面引用范围」已经记录的问题掩盖掉。
    if not bool(((faces.owner >= 0) & (faces.owner < n_cells)).all()):
        raise MeshError("owner 引用越界，无法统计邻接面数（见「面引用范围」）")

    interior = ~faces.is_boundary
    if bool(interior.any()):
        neighbor = faces.neighbor[interior]
        if not bool(((neighbor >= 0) & (neighbor < n_cells)).all()):
            raise MeshError("neighbor 引用越界，无法统计邻接面数（见「面引用范围」）")

    weight = torch.ones_like(faces.owner, dtype=torch.int64)
    counts = torch.zeros(n_cells, dtype=torch.int64, device=faces.owner.device)
    counts.index_add_(0, faces.owner, weight)

    if bool(interior.any()):
        counts.index_add_(0, faces.neighbor[interior], weight[interior])

    if bool((counts == 0).any()):
        first = int(torch.nonzero(counts == 0).squeeze(-1)[0].item())
        raise MeshError(f"存在孤立单元：单元 {first} 没有邻接任何面")


def check_finite_values(faces: Faces, cells: Cells) -> None:
    """几何量不得含 NaN / Inf。

    坐标一旦出现 NaN，后续所有归约都会把它继续传下去，最终报出的「最差单元」
    并不是真正的源头。在入口处拦住，报错位置才可信。

    Raises:
        MeshError: 存在非有限值，消息指出字段名与首个出问题的下标。
    """
    entries: tuple[tuple[str, torch.Tensor], ...] = (
        ("faces.area", faces.area),
        ("faces.normal", faces.normal),
        ("faces.center", faces.center),
        ("cells.volume", cells.volume),
        ("cells.center", cells.center),
    )
    for name, tensor in entries:
        if tensor.numel() == 0:
            continue
        finite = torch.isfinite(tensor)
        if bool(finite.all()):
            continue
        rows = ~finite.reshape(tensor.shape[0], -1).all(dim=1)
        index = int(torch.nonzero(rows).squeeze(-1)[0].item())
        raise MeshError(f"{name} 含 NaN/Inf：首个出问题的下标为 {index}")


def check_mesh(mesh: MeshLike, *, strict: bool = False) -> tuple[str, ...]:
    """跑全部几何与拓扑自检，返回问题清单。

    与单项检查的区别是**收集式**：单项检查首个错误就抛，大网格上只能改一处跑一次；
    这里把问题收齐后一次性返回，适合 CLI 与「读入网格后的第一道关」。

    刻意**不包含** ``check_face_orientation``（几何判据在长宽比极大的扁平单元上
    会误报，默认关闭，见该函数说明）与 ``check_total_volume``（需要外部给出期望
    体积，不是自足判据）。

    Args:
        mesh: 任何满足 :class:`MeshLike` 的网格容器。
        strict: 为 ``True`` 时首个问题即抛 ``MeshError``。

    Returns:
        问题描述元组，每条带检查项名称前缀；空元组表示全部通过。
    """
    n_cells = len(mesh.cells)
    problems: list[str] = []
    steps: tuple[tuple[str, Callable[[], None]], ...] = (
        ("几何有限性", lambda: check_finite_values(mesh.faces, mesh.cells)),
        ("体积正性", lambda: check_cell_volumes(mesh.cells)),
        ("面积正性", lambda: check_face_areas(mesh.faces)),
        ("法向归一", lambda: check_normal_is_unit(mesh.faces)),
        ("面引用范围", lambda: check_face_references(mesh.faces, n_cells)),
        ("孤立单元", lambda: check_isolated_cells(mesh.faces, n_cells)),
        ("内部面在前", lambda: check_boundary_faces_are_last(mesh.faces)),
        ("边界面标记一致", lambda: check_neighbor_matches_is_boundary(mesh.faces)),
    )

    for label, step in steps:
        try:
            step()
        except MeshError as exc:
            problems.append(f"[{label}] {exc}")
            if strict:
                raise

    return tuple(problems)
