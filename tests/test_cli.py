"""命令行入口冒烟测试。"""

from __future__ import annotations

import pytest
import torch

from pycfd import __version__
from pycfd.cli import main
from pycfd.mesh.cells import Cells
from pycfd.mesh.topology import Faces
from pycfd.mesh.unstructured import UnstructuredMesh


def test_version_flag_prints_version(capsys: pytest.CaptureFixture[str]) -> None:
    """``--version`` 打印版本号并以 0 退出。"""
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_no_arguments_prints_help() -> None:
    """无参数时打印帮助并返回 0（M0 占位行为）。"""
    assert main([]) == 0


def _dummy_mesh() -> UnstructuredMesh:
    """一个单元、零张面的占位网格。

    CLI 测试只关心「分发与退出码」，网格缺陷由 ``test_mesh_check.py`` 覆盖；
    这里用 monkeypatch 把 ``check_mesh`` 的返回值接管，不依赖真实几何。
    """
    return UnstructuredMesh(
        faces=Faces(
            owner=torch.zeros(0, dtype=torch.int64),
            neighbor=torch.zeros(0, dtype=torch.int64),
            area=torch.zeros(0, dtype=torch.float64),
            normal=torch.zeros((0, 3), dtype=torch.float64),
            center=torch.zeros((0, 3), dtype=torch.float64),
            is_boundary=torch.zeros(0, dtype=torch.bool),
        ),
        cells=Cells(
            volume=torch.ones(1, dtype=torch.float64),
            center=torch.zeros((1, 3), dtype=torch.float64),
        ),
    )


def test_mesh_without_action_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    """``pycfd mesh`` 不带动作时打印帮助并以 0 退出。"""
    assert main(["mesh"]) == 0
    assert "mesh" in capsys.readouterr().out


def test_mesh_check_returns_zero_when_no_problems(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """校验通过 → 退出码 0，stdout 给出规模摘要。"""
    monkeypatch.setattr("pycfd.cli._load_mesh", lambda _args: _dummy_mesh())
    monkeypatch.setattr("pycfd.cli.check_mesh", lambda _mesh, **_kw: ())

    assert main(["mesh", "check", "grid.cgns"]) == 0
    assert "校验通过" in capsys.readouterr().out


def test_mesh_check_returns_one_and_reports_to_stderr(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """校验失败 → 退出码 1，问题清单走 stderr（便于与正常输出分离）。"""
    monkeypatch.setattr("pycfd.cli._load_mesh", lambda _args: _dummy_mesh())
    monkeypatch.setattr("pycfd.cli.check_mesh", lambda _mesh, **_kw: ("[体积正性] boom",))

    assert main(["mesh", "check", "grid.cgns"]) == 1
    captured = capsys.readouterr()
    assert "未通过" in captured.err
    assert "体积正性" in captured.err


def test_mesh_info_prints_counts_and_volume(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("pycfd.cli._load_mesh", lambda _args: _dummy_mesh())

    assert main(["mesh", "info", "grid.cgns"]) == 0
    out = capsys.readouterr().out
    assert "单元数" in out
    assert "总体积" in out


def test_mesh_check_missing_path_exits_with_usage_error() -> None:
    """缺位置参数时由 argparse 报用法错误（退出码 2）。"""
    with pytest.raises(SystemExit) as excinfo:
        main(["mesh", "check"])
    assert excinfo.value.code == 2
