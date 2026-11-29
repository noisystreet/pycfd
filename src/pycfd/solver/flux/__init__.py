"""数值通量（无量纲）。

每个通量实现是**纯函数**、签名一致，可脱离完整求解流程单点验证
（AGENTS.md §2.3：纯函数优先）。

当前只有一阶：左右状态直接取相邻单元的守恒量，不做重构。MUSCL 重构与限制器
在后续里程碑加入，届时本目录的接口不变（重构发生在调用方，通量仍只看到两个状态）。
"""

from __future__ import annotations

from pycfd.solver.flux.hllc import hllc_flux

__all__ = ["hllc_flux"]
