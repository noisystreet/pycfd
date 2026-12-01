"""命令行入口冒烟测试。"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pytest
import torch

from pycfd import __version__
from pycfd.case import load_case
from pycfd.case.schema import Case
from pycfd.cli import _Frame, _resolve_every, _write_outputs, main
from pycfd.core.errors import CaseError
from pycfd.mesh.cells import Cells
from pycfd.mesh.topology import Faces
from pycfd.mesh.unstructured import UnstructuredMesh
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time.integrate import IntegrationReport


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


# ---------------------------------------------------------------------------
# 非结构场输出：末态补帧 / PVD 索引 / every 与网格类型
# ---------------------------------------------------------------------------

#: 单位立方体的 8 个顶点，按 VTK hexahedron 的顶点顺序。
_HEX_CORNERS = np.array(
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ]
)


def _hex_mesh() -> UnstructuredMesh:
    """一个单位六面体，带写 ``.vtu`` 所需的原始几何。

    宏观看 ``_write_outputs`` 的分支即可，不必跑真实 CGNS 算例；真实读入链路由
    ``test_mesh_loaders.py`` 负责。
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
            center=torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float64),
        ),
        points=torch.as_tensor(_HEX_CORNERS, dtype=torch.float64),
        cell_nodes=torch.arange(8, dtype=torch.int64).reshape(1, 8),
        cell_types=torch.full((1,), 12, dtype=torch.int64),
    )


def _case(tmp_path: Path, output_extra: str = "") -> Case:
    """解析一个小算例，``[output]`` 里追加 ``output_extra`` 指定的键。"""
    text = _TINY_CASE.replace('format = "vts"', 'format = "vtu"' + output_extra)
    return load_case(_write_case(tmp_path, text))


def _state(mesh: UnstructuredMesh) -> Conserved:
    """与网格单元数一致的均匀场。"""
    prim = Primitive(
        rho=torch.ones(1, dtype=torch.float64),
        vel=torch.zeros((1, 3), dtype=torch.float64),
        p=torch.ones(1, dtype=torch.float64),
        T=torch.ones(1, dtype=torch.float64),
    )
    return IdealGas(gamma=1.4).conserved_from_primitive(prim, mesh.cells.volume)


def _report(steps: int = 7, time: float = 0.07) -> IntegrationReport:
    return IntegrationReport(
        steps=steps,
        time=time,
        residual_rms=1e-3,
        relative_residual=1e-3,
        converged=False,
    )


def test_run_rejects_every_on_structured_mesh(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """结构化网格 + ``every`` 必须报错，不能静默只写末态。

    静默忽略会让用户以为「每 N 步一帧已经生效」，直到去翻输出目录才发现只有末态。
    """
    case_path = _write_case(
        tmp_path, _TINY_CASE.replace('format = "vts"', 'format = "vts"\nevery = 2')
    )

    assert main(["run", str(case_path)]) == 1
    err = capsys.readouterr().err
    assert "every" in err
    assert "结构化" in err


def test_write_outputs_writes_final_frame_and_pvd(tmp_path: Path) -> None:
    """非结构网格不设 ``every`` 也要写末态帧，并生成时序索引。"""
    pytest.importorskip("pyvista")
    case = _case(tmp_path)
    mesh = _hex_mesh()

    line = _write_outputs(case, mesh, _state(mesh), _report(), [])

    assert (tmp_path / "out" / "tiny.vtu").is_file()
    pvd = tmp_path / "out" / "series.pvd"
    entries = ElementTree.parse(pvd).getroot().findall("./Collection/DataSet")
    assert [entry.get("file") for entry in entries] == ["tiny.vtu"]
    assert "1 帧" in line


def test_write_outputs_reuses_frame_when_final_step_already_written(tmp_path: Path) -> None:
    """``every`` 恰好整除总步数时复用已有帧，不写同一时刻的第二个文件。"""
    pytest.importorskip("pyvista")
    case = _case(tmp_path)
    mesh = _hex_mesh()
    already = tmp_path / "out" / "tiny_000007.vtu"
    frames = [_Frame(step=7, time=0.07, path=already)]

    _write_outputs(case, mesh, _state(mesh), _report(steps=7), frames)

    assert not (tmp_path / "out" / "tiny.vtu").exists()
    entries = (
        ElementTree.parse(tmp_path / "out" / "series.pvd").getroot().findall("./Collection/DataSet")
    )
    assert [entry.get("file") for entry in entries] == ["tiny_000007.vtu"]


def test_write_outputs_skips_pvd_when_disabled(tmp_path: Path) -> None:
    """``pvd = false`` 只跳过索引，场文件照写。"""
    pytest.importorskip("pyvista")
    case = _case(tmp_path, "\npvd = false")
    mesh = _hex_mesh()

    _write_outputs(case, mesh, _state(mesh), _report(), [])

    assert (tmp_path / "out" / "tiny.vtu").is_file()
    assert not (tmp_path / "out" / "series.pvd").exists()


def test_run_rejects_gradient_on_structured_mesh(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """结构化网格 + 显式 ``gradient`` 必须报错：那条路径走逐轴差分，配了不生效。

    这是本仓一贯的取舍 —— 「配置写了但没效果」比直接报错更难查。
    """
    text = _TINY_CASE.replace(
        'reconstruction = "first_order"', 'reconstruction = "first_order"\ngradient = "lsq"'
    )

    assert main(["run", str(_write_case(tmp_path, text))]) == 1
    err = capsys.readouterr().err
    assert "只对非结构网格生效" in err


# ---------------------------------------------------------------------------
# [time] 段的接线：local_stepping 与 output_interval
# ---------------------------------------------------------------------------


def test_run_forwards_local_stepping_to_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``[time] local_stepping = true`` 必须真的到达 ``IntegrateOptions``。

    这条测的**不是**局部步长算法（见 ``test_local_stepping.py``），而是接线：
    该键曾被 ``parse`` 解析、被 ``IntegrateOptions`` 声明，却唯独漏在 ``cli`` 的
    构造参数里 —— 于是算例写 ``true``、实际跑的是全局步长，而所有测试都在
    ``integrate`` 层直接构造 options，全绿也拦不住。
    """
    pytest.importorskip("pyvista")
    case_path = _write_case(
        tmp_path, _TINY_CASE.replace("t_end = 0.02", "t_end = 0.02\nlocal_stepping = true")
    )

    import pycfd.solver.time.integrate as integrate_module
    from pycfd.solver.time.integrate import IntegrateOptions

    seen: dict[str, bool] = {}
    real = integrate_module.integrate

    def spy(
        conserved: object, faces: object, options: IntegrateOptions, **kwargs: object
    ) -> object:
        seen["local_stepping"] = options.local_stepping
        return real(conserved, faces, options, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(integrate_module, "integrate", spy)

    assert main(["run", str(case_path)]) == 0
    assert seen["local_stepping"] is True, "local_stepping 没被传进 IntegrateOptions"


def test_run_defaults_to_global_stepping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """不给该键时必须是全局步长（默认关闭，不能因为修接线就默默开启）。"""
    pytest.importorskip("pyvista")
    case_path = _write_case(tmp_path)

    import pycfd.solver.time.integrate as integrate_module
    from pycfd.solver.time.integrate import IntegrateOptions

    seen: dict[str, bool] = {}
    real = integrate_module.integrate

    def spy(
        conserved: object, faces: object, options: IntegrateOptions, **kwargs: object
    ) -> object:
        seen["local_stepping"] = options.local_stepping
        return real(conserved, faces, options, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(integrate_module, "integrate", spy)

    assert main(["run", str(case_path)]) == 0
    assert seen["local_stepping"] is False


def test_resolve_every_accepts_output_interval_alone(tmp_path: Path) -> None:
    """``[time] output_interval`` 单独出现时等价于 ``[output] every``。"""
    text = _TINY_CASE.replace("t_end = 0.02", "t_end = 0.02\noutput_interval = 3")
    case = load_case(_write_case(tmp_path, text))

    assert _resolve_every(case) == 3


def test_resolve_every_accepts_output_every_alone(tmp_path: Path) -> None:
    """只给 ``[output] every`` 时行为不变。"""
    text = _TINY_CASE.replace('format = "vts"', 'format = "vts"\nevery = 5')
    case = load_case(_write_case(tmp_path, text))

    assert _resolve_every(case) == 5


def test_resolve_every_rejects_conflicting_values(tmp_path: Path) -> None:
    """两处给不同值必须报错，而不是静默择一 —— 否则用户以为自己设的是另一处。"""
    text = _TINY_CASE.replace('format = "vts"', 'format = "vts"\nevery = 5').replace(
        "t_end = 0.02", "t_end = 0.02\noutput_interval = 3"
    )
    case = load_case(_write_case(tmp_path, text))

    with pytest.raises(CaseError, match="冲突"):
        _resolve_every(case)


def test_run_rejects_output_interval_on_structured_mesh(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """结构化网格 + ``output_interval`` 与 ``every`` 同罪：逐帧 ``.vts`` 未实现，直接报错。"""
    text = _TINY_CASE.replace("t_end = 0.02", "t_end = 0.02\noutput_interval = 2")

    assert main(["run", str(_write_case(tmp_path, text))]) == 1
    err = capsys.readouterr().err
    assert "output_interval" in err
    assert "结构化" in err


def test_run_forwards_flux_scheme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``[numerics] flux = "roe"`` 必须真的到达 ``IntegrateOptions``。

    与 ``local_stepping`` 是同一类坑：解析器放行、容器有字段、文档写了，唯独
    ``cli`` 构造 options 时漏传。这条测试专门守那一行。
    """
    pytest.importorskip("pyvista")
    case_path = _write_case(tmp_path, _TINY_CASE.replace('flux = "hllc"', 'flux = "roe"'))

    import pycfd.solver.time.integrate as integrate_module
    from pycfd.solver.time.integrate import IntegrateOptions

    seen: dict[str, str] = {}
    real = integrate_module.integrate

    def spy(
        conserved: object, faces: object, options: IntegrateOptions, **kwargs: object
    ) -> object:
        seen["flux"] = options.flux
        return real(conserved, faces, options, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(integrate_module, "integrate", spy)

    assert main(["run", str(case_path)]) == 0
    assert seen["flux"] == "roe", "flux 没被传进 IntegrateOptions"


def test_run_forwards_compile_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``[numerics] compile`` 必须真的到达 ``install()``，且默认是 ``off``。

    与 ``flux`` / ``local_stepping`` 是同一类坑：解析器放行、容器有字段、文档写了，
    唯独 ``cli`` 里漏了那一行。这里用假的 ``install`` 顶替真实现 —— 真实现会全局
    给 solver 打 ``torch.compile`` 补丁，不能进单测。
    """
    pytest.importorskip("pyvista")
    import pycfd.solver.torch_compile as compile_module

    seen: list[str] = []

    def fake_install(mode: str) -> tuple[str, ...]:
        seen.append(mode)
        return ("fake.target",) if mode != "off" else ()

    monkeypatch.setattr(compile_module, "install", fake_install)

    # 默认（不写该键）⇒ off
    assert main(["run", str(_write_case(tmp_path, _TINY_CASE))]) == 0
    assert seen[-1] == "off", "默认应当传 off 给 install()"

    # 显式 all ⇒ 原样透传
    text = _TINY_CASE.replace('flux = "hllc"', 'flux = "hllc"\ncompile = "all"')
    assert main(["run", str(_write_case(tmp_path, text))]) == 0
    assert seen[-1] == "all", 'compile = "all" 没被传进 install()'


def test_run_rejects_unknown_compile_mode(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """未知的 ``compile`` 取值必须报错，不能静默退回 ``off``。"""
    text = _TINY_CASE.replace('flux = "hllc"', 'flux = "hllc"\ncompile = "max-autotune"')

    assert main(["run", str(_write_case(tmp_path, text))]) == 1
    assert "compile" in capsys.readouterr().err


def test_run_prints_periodic_progress_with_residual(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """长算例运行中要按档打「步/t/残差」，不能只在结束时报一次。

    结束时报一行残差等于**没有趋势**：判断不了「还在降吗」，也判断不了「卡住了吗」。
    这条用例把 ``max_steps`` 设成 20（⇒ 每 2 步一行），确认至少打出 2 行、且带残差。
    """
    pytest.importorskip("pyvista")
    text = _TINY_CASE.replace("t_end = 0.02", "t_end = 2.0\nmax_steps = 20")

    assert main(["run", str(_write_case(tmp_path, text))]) == 0

    out = capsys.readouterr().out
    progress = [line for line in out.splitlines() if line.startswith("  步 ")]
    assert len(progress) >= 2, f"进度行太少（{len(progress)} 行）:\n{out}"
    assert "残差=" in progress[0]
    assert "/20" in progress[0], "有 max_steps 时应显示 step/total"
