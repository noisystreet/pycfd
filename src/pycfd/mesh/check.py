"""几何自检（docs/DATA_MODEL.md §4.4）。

这些检查的价值在于**报错信息**：只抛 ``MeshError("网格无效")`` 等于没报错。
每条检查都给出最差单元/面的编号与具体数值，否则大网格上根本无从定位。

自检可以直接判定读取正确与否 —— 不需要跑求解器。这也是 CGNS loader 能被
独立验证的原因（见 ``loaders.py``）。
"""

from __future__ import annotations

import torch

from pycfd.core.errors import MeshError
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
