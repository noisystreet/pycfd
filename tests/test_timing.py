"""段计时测试（docs/ARCHITECTURE.md §4.3）。"""

from __future__ import annotations

import pytest

from pycfd.core.timing import Timer


def test_records_single_section() -> None:
    """单次进入应记录一个段，且耗时非负。"""
    timer = Timer()
    with timer.section("assemble"):
        pass
    assert set(timer.records) == {"assemble"}
    assert timer.records["assemble"] >= 0.0


def test_accumulates_repeated_sections() -> None:
    """同名段多次进入应累加而不是覆盖 —— 时间步循环里每步都进同一个段。"""
    timer = Timer()
    with timer.section("step"):
        pass
    first = timer.records["step"]
    with timer.section("step"):
        pass
    assert timer.records["step"] >= first


def test_sections_are_independent() -> None:
    """不同段互不影响。"""
    timer = Timer()
    with timer.section("a"):
        pass
    with timer.section("b"):
        pass
    assert set(timer.records) == {"a", "b"}


def test_records_even_when_body_raises() -> None:
    """块内抛异常也照常记账，否则性能统计会只覆盖成功路径。"""
    timer = Timer()
    with pytest.raises(RuntimeError), timer.section("failing"):
        raise RuntimeError("boom")
    assert "failing" in timer.records


def test_summary_mentions_section_names_and_units() -> None:
    """摘要含段名与毫秒单位，便于直接打印到日志。"""
    timer = Timer()
    with timer.section("assemble"):
        pass
    summary = timer.summary()
    assert "assemble" in summary
    assert "ms" in summary


def test_summary_on_empty_timer_is_explicit() -> None:
    """空计时器不返回空串，避免日志里出现无法判断的空白。"""
    assert Timer().summary() == "（无计时段）"
