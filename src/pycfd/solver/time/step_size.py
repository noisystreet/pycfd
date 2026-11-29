"""时间步长的形态处理（RK4 / SSP-RK3 共用）。

步长有两种形态：全场标量（同步推进），或逐单元 ``(n_cells,)`` 张量（**局部时间步长**，
用于稳态加速）。两个时间推进原语都需要同一套「变成可广播的列向量」与「非负校验」，
放在这里避免各写一份、日后漂移。
"""

from __future__ import annotations

import torch


def as_column(dt: float | torch.Tensor) -> float | torch.Tensor:
    """把逐单元 ``dt`` 变成可广播到 ``(n_cells, n_vars)`` 的列向量。

    标量**原样返回** —— 那条路径的浮点行为必须与引入局部时间步长之前逐位相同，
    任何多余的 ``unsqueeze``/``squeeze`` 都可能改变广播形状进而改变结果。

    Args:
        dt: 标量，或形状 ``(n_cells,)`` 的张量。

    Returns:
        标量原样；``(n_cells,)`` 张量返回 ``(n_cells, 1)``。

    Raises:
        ValueError: 张量既不是 1 维也不是列向量。
    """
    if not isinstance(dt, torch.Tensor):
        return dt
    if dt.ndim == 1:
        return dt.unsqueeze(-1)
    if dt.ndim == 2 and dt.shape[1] == 1:
        return dt
    raise ValueError(f"dt 张量须为 (n_cells,) 或 (n_cells, 1)，收到 {tuple(dt.shape)}")


def check_nonnegative(dt: float | torch.Tensor) -> None:
    """``dt >= 0``；张量时逐元素检查（**任何**一个负值都拒绝）。

    Args:
        dt: 待检查的步长。

    Raises:
        ValueError: 存在负值。
    """
    if isinstance(dt, torch.Tensor):
        if bool((dt < 0.0).any()):
            raise ValueError(f"dt 不能为负，最小值 {float(dt.min())!r}")
    elif not dt >= 0.0:
        raise ValueError(f"dt 不能为负，收到 {dt!r}")
