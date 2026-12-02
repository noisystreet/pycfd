"""残差历史的 CSV 写出。

不依赖 matplotlib，也**不依赖 solver 的类型** —— 只消费 ``(t, rms)`` 数值序列。
这样 `postprocess/` 与 `solver/` 之间只剩数据，没有类型耦合，架构测试的
「只允许消费 solver.state」约束自然满足。
"""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

from pycfd.core.errors import MissingOptionalDependency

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


class ResidualLog:
    """**边跑边写**的残差 CSV。

    :func:`write_residual_csv` 是「跑完一次写」的版本 —— 长算例（几千步、几十分钟）
    在运行期间打开输出目录只会看到空目录。这里每写一行就 ``flush``，
    ``tail -f residual.csv`` 立刻能看见趋势；配合 :func:`plot_residual` 还能每 N 步
    刷新一张图。
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("w", encoding="utf-8", newline="")
        self._writer = csv.writer(self._handle)
        self._writer.writerow(_HEADER)
        self._handle.flush()
        #: 已写入的 ``(step, t, rms)``，供画图直接用，不必回读文件。
        self.steps: list[tuple[int, float, float]] = []

    def append(self, step: int, time: float, rms: float) -> None:
        """追加一行并**立即落盘**。"""
        self._writer.writerow([step, f"{time:.10g}", f"{rms:.6e}"])
        self._handle.flush()
        self.steps.append((step, time, rms))

    def close(self) -> Path:
        self._handle.close()
        return self._path

    def __enter__(self) -> ResidualLog:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._handle.close()


def plot_residual(
    path: Path,
    steps: Sequence[tuple[int, float, float]],
    *,
    title: str = "",
) -> Path:
    """把残差历史画成半对数曲线。

    Args:
        path: PNG 输出路径，父目录不存在时自动创建。
        steps: ``(step, t, rms)`` 序列。
        title: 图标题，通常放算例名。

    Returns:
        实际写入的路径。

    Raises:
        MissingOptionalDependency: 没装 matplotlib。
        ValueError: ``steps`` 为空 —— 空图没有信息量，当作调用方错误。

    Note:
        matplotlib 是**可选依赖**：函数内 import，缺失时给出安装提示（AGENTS §2.5）。
        强制用 ``Agg`` 后端，无显示环境（服务器 / CI）也能跑。
    """
    if not steps:
        raise ValueError("plot_residual 收到空的残差序列")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - 取决于环境是否装 matplotlib
        raise MissingOptionalDependency("matplotlib") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    # 横轴用**步数**而不是伪时间 t：local_stepping 下 t 按最慢单元推进，既不能当
    # 物理时间读，也和「每 N 步一帧」对不上。三元组的中间项（时间）在这里用不到。
    iterations, _, values = zip(*steps, strict=True)
    figure, axes = plt.subplots(figsize=(8.0, 4.5), dpi=120)
    axes.semilogy(iterations, values, linewidth=1.2)
    axes.set_xlabel("iteration step")
    axes.set_ylabel("RMS residual")
    if title:
        axes.set_title(title)
    axes.grid(True, which="both", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)
    return path
