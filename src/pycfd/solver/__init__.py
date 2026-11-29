"""solver：状态容器、EOS、通量、重构、残差装配、时间推进、线代、Jacobian。

数值路径必须走 torch；不得 import numpy（见 AGENTS.md §2.3）。

**所有量均为无量纲**（[ADR 0003](../../docs/adr/0003-nondimensional-formulation.md)）：
有量纲的转换只发生在 `case/`（输入）与 `postprocess/`（输出）。
"""

from __future__ import annotations

from pycfd.solver.eos import IdealGas
from pycfd.solver.state import (
    N_DIM,
    N_VARS,
    Conserved,
    Primitive,
    Residual,
    SolverState,
)

__all__ = [
    "N_DIM",
    "N_VARS",
    "Conserved",
    "IdealGas",
    "Primitive",
    "Residual",
    "SolverState",
]
