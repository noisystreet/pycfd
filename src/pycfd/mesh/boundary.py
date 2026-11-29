"""边界分组（docs/DATA_MODEL.md §4.3）。

本模块**只做分类与几何**：确定「哪些面属于哪个 patch」以及 patch 属于哪一类。
``kind`` 对应的 ghost 构造与通量处理在 ``solver/`` —— 那属于离散格式，
与通量、重构同层，不属于网格层。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import torch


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
        kind: 边界类型。
        face_index: ``(n_patch_faces,)`` int64，指向 ``Faces`` 的全局面编号。

    Note:
        算例解析后要做**双向核对**：TOML 里有而网格没有、或网格有而 TOML 没配，
        均为错误（CASE_FORMAT §7 第 10 条）。此校验在 ``case/``，不在本模块。
    """

    name: str
    kind: BoundaryKind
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
