"""单元容器（docs/DATA_MODEL.md §4.2）。

`Cells` 只承载几何：体积与形心。物理量不在这里 —— 它们属于 `solver/`。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class Cells:
    """单元几何。

    Attributes:
        volume: ``(n_cells,)``，单位 m³，**必须全部 > 0**。
        center: ``(n_cells, 3)``，单位 m，单元形心。

    Note:
        形心（centroid）不是顶点平均。对非规则单元两者差别显著，而梯度重构、
        面插值都依赖形心，所以构造时必须按体积一阶矩计算，不能图省事。
    """

    volume: torch.Tensor
    center: torch.Tensor

    def __post_init__(self) -> None:
        if self.volume.ndim != 1:
            raise ValueError(f"volume 必须是 (n_cells,)，收到 shape={tuple(self.volume.shape)}")
        if self.center.ndim != 2 or self.center.shape[1] != 3:
            raise ValueError(f"center 必须是 (n_cells, 3)，收到 shape={tuple(self.center.shape)}")
        if self.center.shape[0] != self.volume.shape[0]:
            raise ValueError(
                f"volume 与 center 的单元数不一致：{self.volume.shape[0]} vs {self.center.shape[0]}"
            )

    def __len__(self) -> int:
        """单元数。"""
        return int(self.volume.shape[0])
