"""边界分组（docs/DATA_MODEL.md §4.3）。

本模块**只做分类与几何**：确定「哪些面属于哪个 patch」以及 patch 属于哪一类。
``kind`` 对应的 ghost 构造与通量处理在 ``solver/`` —— 那属于离散格式，
与通量、重构同层，不属于网格层。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from pycfd.mesh.topology import Faces


class BoundaryKind(StrEnum):
    """边界类型。取值与 docs/CASE_FORMAT.md §7 的 ``kind`` 一致。

    继承 ``StrEnum`` 是为了 TOML 里写 ``"wall"`` 就能直接比较，
    不必在 case 层维护一张字符串到枚举的映射表。

    ``wall`` 与 ``wall_no_slip`` 是**两种不同的物理条件**，不是一个带开关的：

    - ``wall``：只约束法向速度（滑移壁）。Euler 方程的正确边界 —— 无粘时不存在切向
      应力，约束切向速度反而会凭空产生摩擦。
    - ``wall_no_slip``：约束全部速度分量（无滑移壁）。NS 方程用 —— 粘性通量需要壁面
      速度为零，才能算出非零的壁面剪应力。
    """

    WALL = "wall"
    WALL_NO_SLIP = "wall_no_slip"
    SUPERSONIC_OUTLET = "supersonic_outlet"
    FARFIELD = "farfield"
    INLET = "inlet"
    OUTLET = "outlet"
    SYMMETRY = "symmetry"
    PERIODIC = "periodic"


@dataclass(frozen=True, slots=True)
class BoundaryPatch:
    """一组同类边界面。

    Attributes:
        name: patch 名，须与算例 TOML 的 ``[boundary.<name>]`` 对应。
        kind: 边界类型；``None`` 表示**网格层认不出**（如 ICEM 的 ``FAR``），
            此时必须由算例 TOML 的 ``[boundary.<name>].kind`` 显式给出。
        face_index: ``(n_patch_faces,)`` int64，指向 ``Faces`` 的全局面编号。

    Note:
        算例解析后要做**双向核对**：TOML 里有而网格没有、或网格有而 TOML 没配，
        均为错误（CASE_FORMAT §7 第 10 条）。此校验在 ``case/``，不在本模块。

        ``kind`` 可为 ``None`` 是**有意的**：网格层只如实报告它认得的 family 名，
        不做语义猜测（猜错会把远场当壁面，且不报错）。判定权在配置文件 ——
        ``case/build.py`` 在 ``kind is None`` 且 TOML 未配置时直接报错要求显式指定。
    """

    name: str
    kind: BoundaryKind | None
    face_index: torch.Tensor

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("patch 名不能为空")
        if self.face_index.ndim != 1:
            raise ValueError(
                f"face_index 必须是 (n_patch_faces,)，收到 shape={tuple(self.face_index.shape)}"
            )

    def __len__(self) -> int:
        """该 patch 包含的面数。"""
        return int(self.face_index.shape[0])


def validate_patches(patches: Sequence[BoundaryPatch], *, n_faces: int) -> None:
    """校验一组边界分组与面拓扑自洽。

    三条不变量：

    1. patch 名唯一 —— 否则算例里的 ``[boundary.<name>]`` 无法唯一定位；
    2. 面编号落在 ``[0, n_faces)``；
    3. 同一张面不出现在两个 patch —— 否则同一张面会被重复施加边界条件。

    用 ``torch`` 的归约做检查，不对面逐个遍历（patch 内的面数可达百万级）。

    Args:
        patches: 边界分组。
        n_faces: 该网格的总面数。

    Raises:
        ValueError: 任一条不满足。
    """
    if not patches:
        return

    seen: set[str] = set()
    for patch in patches:
        if patch.name in seen:
            raise ValueError(f"patch 名重复：{patch.name!r}")
        seen.add(patch.name)

    all_faces = torch.cat([patch.face_index for patch in patches])
    if all_faces.numel() == 0:
        return

    lowest = int(all_faces.min())
    highest = int(all_faces.max())
    if lowest < 0 or highest >= n_faces:
        raise ValueError(f"patch 面编号越界：应为 [0, {n_faces})，实际 [{lowest}, {highest}]")

    # 用「排序后比较相邻元素」判重，而不是 torch.unique：后者在 torch 的类型存根里
    # 返回 partially-unknown，会触发 basedpyright 的 reportUnknownMemberType。
    # metrics.py 避开 Tensor.norm 用的是同一套理由。
    if all_faces.numel() > 1:
        ordered = torch.sort(all_faces).values
        if bool((ordered[1:] == ordered[:-1]).any()):
            raise ValueError("同一张面出现在多个 patch，会重复施加边界条件")


#: 周期配对时单次 ``cdist`` 的面数块。patch 面数可达上万，整块 ``cdist`` 会生成
#: ``na × nb`` 的距离矩阵（1e4² × 8B = 800MB）。分块把峰值压到 ``chunk × nb``。
_PERIODIC_CHUNK: int = 1024

#: 法向点积的判定阈值：周期边界两侧法向应**严格反向**（``dot = -1``）。
#: 网格不那么理想时留一点余量，但仍要求接近 -1，否则配对多半配错了。
_PERIODIC_NORMAL_DOT: float = -0.99


def match_periodic_faces(
    faces: Faces,
    face_index_a: torch.Tensor,
    face_index_b: torch.Tensor,
    *,
    tolerance: float,
) -> torch.Tensor:
    """把周期边界 A 的每个面配对到 B 上的几何对应面。

    **只支持平移周期**（不含旋转周期）：假设两块 patch 形状相同、彼此差一个平移。
    平移向量取形心均值差 —— 周期边界上这是精确的，不需要迭代求。

    配对判据三条，任一不满足即报错（不静默降级成零梯度，那会让「周期」变成
    「透射」而结果看起来正常）：

    1. 平移后形心距离 ``<= tolerance``；
    2. 两侧法向近似反向（``dot < -0.99``）；
    3. 一一对应（没有两个 A 面配到同一个 B 面）。

    Args:
        faces: 面拓扑（取 ``center`` / ``normal``）。
        face_index_a: A 侧 patch 的面全局编号。
        face_index_b: B 侧 patch 的面全局编号。
        tolerance: 平移后形心距离上限（与网格同长度单位）。

    Returns:
        ``(len(face_index_a),)`` int64，A 的每个面在 **B 侧**对应的面全局编号。

    Raises:
        ValueError: 面数不等、配对距离超限、法向不反向，或出现重复配对。
    """
    if face_index_a.shape != face_index_b.shape:
        raise ValueError(
            "周期边界两侧的面数必须相等："
            f"A 有 {int(face_index_a.numel())} 个，B 有 {int(face_index_b.numel())} 个"
        )
    if tolerance <= 0.0:
        raise ValueError(f"tolerance 必须 > 0，收到 {tolerance!r}")

    n_faces = int(face_index_a.numel())
    if n_faces == 0:
        return torch.empty(0, dtype=torch.long, device=face_index_a.device)

    center_a = faces.center[face_index_a]
    center_b = faces.center[face_index_b]
    shift = center_b.mean(dim=0) - center_a.mean(dim=0)
    target = center_a + shift

    # 分块最近邻，避免 na × nb 的完整距离矩阵。
    matches = torch.empty(n_faces, dtype=torch.long, device=center_a.device)
    for start in range(0, n_faces, _PERIODIC_CHUNK):
        stop = min(start + _PERIODIC_CHUNK, n_faces)
        distance = torch.cdist(target[start:stop], center_b)
        matches[start:stop] = distance.argmin(dim=1)

    # 不用 Tensor.norm：它在 torch 的类型存根里返回 partially-unknown，会触发
    # basedpyright 的 reportUnknownMemberType（metrics.py / boundary.py 同一套理由）。
    offset = center_b[matches] - target
    closest = (offset * offset).sum(dim=-1).sqrt()
    worst = float(closest.max())
    if worst > tolerance:
        raise ValueError(
            f"周期边界配对失败：最大形心偏差 {worst:.6e} 超过容差 {tolerance:.6e}。"
            "常见原因：两侧 patch 面数虽等但形状不同（不支持旋转周期），"
            "或网格本身不满足平移周期"
        )

    dot = (faces.normal[face_index_a] * faces.normal[face_index_b[matches]]).sum(dim=-1)
    if bool((dot > _PERIODIC_NORMAL_DOT).any()):
        bad = float(dot.max())
        raise ValueError(
            f"周期边界两侧法向未反向（最大点积 {bad:.4f}，要求 < {_PERIODIC_NORMAL_DOT}）；"
            "配对面上两个面的外法向应彼此相反"
        )

    # 一一对应：排序后比较相邻元素（不用 torch.unique，理由同 validate_patches）。
    ordered = torch.sort(matches).values
    if n_faces > 1 and bool((ordered[1:] == ordered[:-1]).any()):
        raise ValueError(
            "周期边界配对出现重复：多个 A 面配到了同一个 B 面，说明两块 patch 的几何并非一一对应"
        )

    return face_index_b[matches]
