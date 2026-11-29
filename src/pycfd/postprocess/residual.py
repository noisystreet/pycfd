"""残差历史的 CSV 写出。

不依赖 matplotlib，也**不依赖 solver 的类型** —— 只消费 ``(t, rms)`` 数值序列。
这样 `postprocess/` 与 `solver/` 之间只剩数据，没有类型耦合，架构测试的
「只允许消费 solver.state」约束自然满足。
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

_HEADER = ("step", "time", "residual_rms")


def write_residual_csv(path: Path, history: Sequence[tuple[float, float]]) -> Path:
    """写出残差曲线数据。

    Args:
        path: 输出路径，父目录不存在时自动创建。
        history: 每步的 ``(t, 残差 RMS)``，顺序即推进顺序。

    Returns:
        实际写入的路径。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(_HEADER)
        for step, (time, rms) in enumerate(history):
            writer.writerow([step, f"{time:.10g}", f"{rms:.6e}"])
    return path
