"""边界分组（docs/DATA_MODEL.md §4.3）。

本模块**只做分类与几何**：确定「哪些面属于哪个 patch」以及 patch 属于哪一类。
``kind`` 对应的 ghost 构造与通量处理在 ``solver/`` —— 那属于离散格式，
与通量、重构同层，不属于网格层。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import torch


class BoundaryKind(StrEnum):
    """边界类型。取值与 docs/CASE_FORMAT.md §7 的 ``kind`` 一致。

    继承 ``StrEnum`` 是为了 TOML 里写 ``"wall"`` 就能直接比较，
    不必在 case 层维护一张字符串到枚举的映射表。
    """

    WALL = "wall"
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
