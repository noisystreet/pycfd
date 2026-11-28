"""段计时：为日志与性能基线提供按名称累计的耗时（docs/ARCHITECTURE.md §4.3）。

刻意不做全局单例 —— 计时器按调用点显式传递。全局计时器会让并发运行互相污染，
也会让「某段代码被计了两次」这种问题难以察觉。
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter


@dataclass(slots=True)
class Timer:
    """按名称累计耗时的简单容器（单位：秒）。

    同名段多次进入会累加，适合放在时间步循环里统计「每步装配耗时」。

    Note:
        非线程安全。单次运行内使用；跨运行复用请新建实例。
    """

    records: dict[str, float] = field(default_factory=dict)

    @contextmanager
    def section(self, name: str) -> Generator[None]:
        """统计 ``with`` 块内耗时，退出时累加到 ``name`` 名下。

        即使块内抛异常也照常记账 —— 失败的那次调用同样消耗了时间，
        漏记会让性能分析偏向「只统计成功的路径」。
        """
        start = perf_counter()
        try:
            yield
        finally:
            self.records[name] = self.records.get(name, 0.0) + (perf_counter() - start)

    def summary(self) -> str:
        """格式化为多行文本（毫秒，右对齐），按插入顺序输出。"""
        if not self.records:
            return "（无计时段）"
        width = max(len(name) for name in self.records)
        lines = [
            f"{name:<{width}}  {seconds * 1e3:9.3f} ms" for name, seconds in self.records.items()
        ]
        return "\n".join(lines)
