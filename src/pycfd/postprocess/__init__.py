"""postprocess：VTU/VTS/PVD 写出、残差曲线、探针、守恒统计。

只读上游容器，不得 import solver 的求解函数，不得影响解的计算。
"""

from __future__ import annotations

from pycfd.postprocess.pvd import write_pvd
from pycfd.postprocess.residual import ResidualLog, plot_residual, write_residual_csv
from pycfd.postprocess.writers import FieldSelection, write_vts, write_vtu

__all__ = [
    "FieldSelection",
    "ResidualLog",
    "plot_residual",
    "write_pvd",
    "write_residual_csv",
    "write_vts",
    "write_vtu",
]
