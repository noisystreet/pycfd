"""面容器（docs/DATA_MODEL.md §4.1）。

这是整个求解器最核心的数据结构：残差装配、通量计算、边界处理全部建立在
「面数组 + owner/neighbor」之上，而不是「单元 × 邻居」的邻接表。

两条**性能契约**（违反不会报错，只会静默变慢或算错）：

1. **面按「内部面在前、边界面在后」排序**。这样内部面可用 ``[:n_interior]``
   无掩码切片一次处理完，不必每步生成布尔掩码。
2. **边界面 ``neighbor == -1``**。装配时若直接把 -1 传给 ``index_add_``，
   会静默散射到最后一个单元 —— 必须先按内部面切片（DATA_MODEL §6 易错点 1）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Faces:
    """面拓扑与几何。

    Attributes:
        owner: ``(n_faces,)`` int64，面的主单元编号。
        neighbor: ``(n_faces,)`` int64，面的邻单元编号；**边界面恒为 -1**。
        area: ``(n_faces,)``，单位 m²，**必须 > 0**。
        normal: ``(n_faces, 3)``，单位法向，``‖n‖ = 1``；方向见 DATA_MODEL §4.4。
        center: ``(n_faces, 3)``，单位 m，面心。
        is_boundary: ``(n_faces,)`` bool，等价于 ``neighbor == -1``。

    Note:
        ``is_boundary`` 与 ``neighbor == -1`` 冗余存储。代价是一个布尔数组，
        收益是掩码预计算：热路径上少一次比较与广播。
    """

    owner: torch.Tensor
    neighbor: torch.Tensor
    area: torch.Tensor
    normal: torch.Tensor
    center: torch.Tensor
    is_boundary: torch.Tensor

    def __post_init__(self) -> None:
        n_faces = self.owner.shape[0]
        expected: dict[str, tuple[int, ...]] = {
            "owner": (n_faces,),
            "neighbor": (n_faces,),
            "area": (n_faces,),
            "normal": (n_faces, 3),
            "center": (n_faces, 3),
            "is_boundary": (n_faces,),
        }
        for name, shape in expected.items():
            actual = tuple(getattr(self, name).shape)
            if actual != shape:
                raise ValueError(f"{name} 期望 shape={shape}，收到 {actual}")

    def __len__(self) -> int:
        """面数。"""
        return int(self.owner.shape[0])

    @property
    def n_interior(self) -> int:
        """内部面数量。

        依赖「内部面在前」的排序契约（DATA_MODEL §4.1）。用它切片取内部面，
        比每次算 ``~is_boundary`` 更快，也避免了掩码广播。
        """
        return int((~self.is_boundary).sum().item())
