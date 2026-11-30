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

from dataclasses import dataclass, field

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

        ``_n_interior`` 是构造期由 ``is_boundary`` 推出的缓存（见 ``n_interior``），
        不参与 ``__init__``。
    """

    owner: torch.Tensor
    neighbor: torch.Tensor
    area: torch.Tensor
    normal: torch.Tensor
    center: torch.Tensor
    is_boundary: torch.Tensor
    #: ``n_interior`` 的缓存（构造期算一次，见 ``__post_init__``）。
    _n_interior: int = field(default=0, init=False, repr=False)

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
        # 内部面数量在这里算一次。它被热路径当成切片边界反复读取（实测每一步 53 次），
        # 而 `(~is_boundary).sum().item()` 每次都是一趟 D2H 拷贝 + 隐式同步。
        object.__setattr__(self, "_n_interior", int((~self.is_boundary).sum().item()))

    def __len__(self) -> int:
        """面数。"""
        return int(self.owner.shape[0])

    @property
    def n_interior(self) -> int:
        """内部面数量（构造期算好，热路径零同步）。

        依赖「内部面在前」的排序契约（DATA_MODEL §4.1）。用它切片取内部面，
        比每次算 ``~is_boundary`` 更快，也避免了掩码广播。

        该值在 :meth:`__post_init__` 里缓存 —— ``Faces`` 是 frozen，但张量本身
        仍可原地改；**构造后不要再原地改 ``is_boundary``**，否则缓存会与之一致性
        失效（``tests/test_mesh_containers.py`` 有一条断言钉住二者相等）。
        """
        return self._n_interior
