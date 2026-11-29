"""求解器状态容器（docs/DATA_MODEL.md §5）。

**所有量均为无量纲**（[ADR 0003](../../docs/adr/0003-nondimensional-formulation.md)）：
密度相对 ``rho_ref``、速度相对 ``U_ref``、压力与能量密度相对 ``p_ref = rho_ref U_ref^2``、
长度相对 ``L_ref``（故体积相对 ``L_ref^3``）。有量纲的转换只发生在 `case/`（输入）
与 `postprocess/`（输出），参考量由 :class:`pycfd.core.ReferenceScales` 持有。

容器一律 ``frozen=True, slots=True``，且**构造期**完成形状与 dtype 校验 ——
契约错误要在构造时暴露，而不是在时间步内以「某处静默错位」的形式出现。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

#: 守恒量分量数：``[rho, rho*u, rho*v, rho*w, E]``。
#: 顺序是契约（DATA_MODEL §5.1），改动需人工确认并升 ``schema_version``。
N_VARS: int = 5

#: 空间维度（速度分量数）。2D 问题也用 3 分量，``w`` 恒为 0（DATA_MODEL §4.1）。
N_DIM: int = 3


@dataclass(frozen=True, slots=True)
class Conserved:
    """守恒量（无量纲）。

    Attributes:
        q: ``(n_cells, 5)``，分量顺序 ``[rho, rho*u, rho*v, rho*w, E]``。
            无量纲下 ``rho`` 相对 ``rho_ref``，``E`` 相对 ``p_ref``。
        volume: ``(n_cells,)``，单元体积，相对 ``L_ref^3``。

    Note:
        **体积随状态走**：放在这里而不是每次从 ``Cells`` 取，是为了让残差装配、
        正性修正、输出都只需要这一个对象（DATA_MODEL §5.1）。

    Raises:
        ValueError: 形状不符，或 ``q`` 与 ``volume`` 的 dtype 不一致。
    """

    q: torch.Tensor
    volume: torch.Tensor

    def __post_init__(self) -> None:
        if self.q.ndim != 2 or self.q.shape[1] != N_VARS:
            raise ValueError(f"q 必须是 (n_cells, {N_VARS})，收到 {tuple(self.q.shape)}")
        n_cells = self.q.shape[0]
        if tuple(self.volume.shape) != (n_cells,):
            raise ValueError(f"volume 期望 shape=({n_cells},)，收到 {tuple(self.volume.shape)}")
        if self.q.dtype != self.volume.dtype:
            raise ValueError(
                f"q 与 volume 的 dtype 必须一致：{self.q.dtype} vs {self.volume.dtype}"
            )

    def __len__(self) -> int:
        """单元数。"""
        return int(self.q.shape[0])


@dataclass(frozen=True, slots=True)
class Primitive:
    """原始量（无量纲），由 EOS 从守恒量派生。

    Attributes:
        rho: ``(n_cells,)``，密度。
        vel: ``(n_cells, 3)``，速度（3 分量，2D 时 ``w = 0``）。
        p: ``(n_cells,)``，静压。
        T: ``(n_cells,)``，温度，相对 ``T_ref``。

    Note:
        **不常驻缓存**（DATA_MODEL §5.2）：按需由 ``eos.primitive()`` 计算。
        缓存需要失效管理，而失效遗漏是静默错误的主要来源。
    """

    rho: torch.Tensor
    vel: torch.Tensor
    p: torch.Tensor
    T: torch.Tensor

    def __post_init__(self) -> None:
        if self.rho.ndim != 1:
            raise ValueError(f"rho 必须是 (n_cells,)，收到 {tuple(self.rho.shape)}")
        n_cells = self.rho.shape[0]
        expected: dict[str, tuple[int, ...]] = {
            "vel": (n_cells, N_DIM),
            "p": (n_cells,),
            "T": (n_cells,),
        }
        for name, shape in expected.items():
            actual = tuple(getattr(self, name).shape)
            if actual != shape:
                raise ValueError(f"{name} 期望 shape={shape}，收到 {actual}")

    def __len__(self) -> int:
        """单元数。"""
        return int(self.rho.shape[0])


@dataclass(frozen=True, slots=True)
class Residual:
    """残差 ``dU/dt``（无量纲，已除以体积）。

    Attributes:
        dudt: ``(n_cells, 5)``，分量顺序与 :class:`Conserved` 一致。

    Note:
        与 :class:`Conserved` **是不同类型**，不能互相传参 —— 防止「把残差当状态用」
        这类静默错误（DATA_MODEL §5.3）。
    """

    dudt: torch.Tensor

    def __post_init__(self) -> None:
        if self.dudt.ndim != 2 or self.dudt.shape[1] != N_VARS:
            raise ValueError(f"dudt 必须是 (n_cells, {N_VARS})，收到 {tuple(self.dudt.shape)}")

    def __len__(self) -> int:
        """单元数。"""
        return int(self.dudt.shape[0])


@dataclass(frozen=True, slots=True)
class SolverState:
    """一次时间推进后的完整状态。

    Attributes:
        conserved: 当前守恒量。
        step: 已完成的时间步数。
        time: 无量纲物理时间 ``t*``。
        dt: 本步无量纲时间步长。
        residual_norm: L2 残差范数，如 ``{"rho": 1.2e-6, "E": 3.4e-6}``。

    Note:
        ``residual_norm`` 是**纯标量诊断**，允许是 ``dict`` —— 它是日志输出而非数值路径。
        这是 DATA_MODEL §1 铁律 2（边界只传冻结容器）的唯一例外，且只允许出现在这里。
    """

    conserved: Conserved
    step: int
    time: float
    dt: float
    residual_norm: dict[str, float]

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError(f"step 不能为负，收到 {self.step}")
        if not self.time >= 0.0:
            raise ValueError(f"time 不能为负，收到 {self.time}")
        if not self.dt >= 0.0:
            raise ValueError(f"dt 不能为负，收到 {self.dt}")
