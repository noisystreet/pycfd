"""ParaView 时序索引（``.pvd``）写出。

``.pvd`` 不含数据，只是一份「物理时间 → 帧文件」的清单。没有它，逐帧输出的一堆
``<name>_000005.vtu`` 在 ParaView 里只能一帧帧手点，看不出动画；而且帧的物理时间
会丢掉 —— 只看文件名很容易把「第 5 步」读成「t = 5」。

用标准库 ``xml.etree`` 而不是字符串拼接：帧文件名里可能有空格、``&`` 或中文，
手写拼接漏转义会写出一个打不开的 ``.pvd``，而那种错误只有在 ParaView 里才暴露。
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from xml.etree import ElementTree

#: VTK XML 的集合类型标识。``part="0"`` 表示单分区（本项目当前无并行分区）。
_PVD_VERSION = "0.1"


def _format_time(time: float) -> str:
    """时间格式化成 12 位有效数字。

    用 ``.12g`` 而不是 ``str(float)``：后者会把相邻帧写成 ``0.09999999999999998``
    与 ``0.1``，看起来像两个不同时刻；也不至于像 ``:.6f`` 那样把密集小步长压成
    同一个值。
    """
    return f"{time:.12g}"


def _relative_file(path: Path, base: Path) -> str:
    """帧相对索引所在目录的路径，统一用 ``/`` 分隔。

    写相对路径而不是绝对路径：整个输出目录挪走（拷到别的机器、挂进容器）之后
    ``.pvd`` 仍然能打开。``as_posix`` 让分隔符与 VTK 的约定一致。
    """
    return Path(os.path.relpath(path, base)).as_posix()


def write_pvd(path: Path, frames: Sequence[tuple[float, Path]]) -> Path:
    """把 ``(物理时间, 帧文件路径)`` 序列写成 ``.pvd`` 索引。

    Args:
        path: 索引文件路径（通常是 ``<output.dir>/series.pvd``）；父目录不存在时
            自动创建。
        frames: 按时间升序排列的帧，第一个元素是物理时间（不是步号）。

    Returns:
        实际写入的路径。

    Note:
        空序列写出一个合法的空 ``Collection``，与
        :func:`pycfd.postprocess.write_residual_csv` 处理空历史的方式一致 ——
        静默跳过会让调用方以为已经写过。
    """
    root = ElementTree.Element(
        "VTKFile",
        {"type": "Collection", "version": _PVD_VERSION, "byte_order": "LittleEndian"},
    )
    collection = ElementTree.SubElement(root, "Collection")
    for time, frame in frames:
        ElementTree.SubElement(
            collection,
            "DataSet",
            {
                "timestep": _format_time(time),
                "group": "",
                "part": "0",
                "file": _relative_file(frame, path.parent),
            },
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    ElementTree.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path
