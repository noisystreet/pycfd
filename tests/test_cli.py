"""命令行入口冒烟测试。"""

from __future__ import annotations

import pytest

from pycfd import __version__
from pycfd.cli import main


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    """``--version`` 打印版本号并以 0 退出。"""
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_arguments_prints_help() -> None:
    """无参数时打印帮助并返回 0（M0 占位行为）。"""
    assert main([]) == 0
