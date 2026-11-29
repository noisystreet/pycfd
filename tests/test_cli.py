"""命令行入口冒烟测试。"""

from __future__ import annotations

from pathlib import Path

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


# ---------------------------------------------------------------------------
# run <case>
# ---------------------------------------------------------------------------

#: 小到能秒跑完的算例：8 单元、t_end=0.02。CLI 测试只关心「串联与退出码」，
#: 数值正确性由 test_sod_e2e.py 对精确解负责。
_TINY_CASE = """\
schema_version = 1
name = "tiny"

[mesh]
kind = "structured"
dim = 1
nx = 8
x_min = 0.0
x_max = 1.0

[physics]
model = "euler"
gamma = 1.4

[initial]
kind = "piecewise"
split = 0.5

[initial.left]
rho = 1.0
u = 0.0
p = 1.0

[initial.right]
rho = 0.125
u = 0.0
p = 0.1

[boundary.x_min]
kind = "outlet"
p = 1.0

[boundary.x_max]
kind = "outlet"
p = 1.0

[time]
scheme = "rk4"
cfl = 0.5
t_end = 0.02

[numerics]
flux = "hllc"
reconstruction = "first_order"

[output]
dir = "out"
format = "vts"
"""


def _write_case(tmp_path: Path, text: str = _TINY_CASE) -> Path:
    path = tmp_path / "tiny.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_run_writes_vts_and_residual_csv(tmp_path: Path) -> None:
    """``run`` 跑通，并把场与残差曲线写到 ``[output].dir``。"""
    pytest.importorskip("pyvista")
    case_path = _write_case(tmp_path)

    assert main(["run", str(case_path)]) == 0

    assert (tmp_path / "out" / "tiny.vts").is_file()
    assert (tmp_path / "out" / "residual.csv").is_file()


def test_run_reports_progress_to_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """stdout 给出步数、时间与输出路径 —— 用户要能核对「跑了什么」。"""
    pytest.importorskip("pyvista")
    case_path = _write_case(tmp_path)

    assert main(["run", str(case_path)]) == 0

    out = capsys.readouterr().out
    assert "推进" in out
    assert "残差 RMS" in out
    assert "tiny.vts" in out


def test_run_without_t_end_reports_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """只有 max_steps、没有 t_end 时必须明确报错，而不是替用户猜一个时长。"""
    case_path = _write_case(tmp_path, _TINY_CASE.replace("t_end = 0.02", "max_steps = 5"))

    assert main(["run", str(case_path)]) == 1
    assert "t_end" in capsys.readouterr().err


def test_run_accepts_t_end_override(tmp_path: Path) -> None:
    """``--t-end`` 覆盖算例里的时长，便于先用小步长快跑验证稳定性。"""
    pytest.importorskip("pyvista")
    case_path = _write_case(tmp_path)

    assert main(["run", str(case_path), "--t-end", "0.005"]) == 0
