"""``[initial] kind = "file"``（从 ``.npz`` 读守恒量）的校验测试。

**为什么需要这条路径**：``uniform`` 只能给常数，``piecewise`` 只能给阶跃。两者都
无法表达**非均匀光滑**初场，而格式阶数验证恰恰需要光滑解 —— 阶跃会让 L1 误差退化
成一阶，测不出二阶格式的阶（见 ``tests/test_convergence_us1d.py`` 的实测）。

测试覆盖：正常往返、形状不符、缺 ``q`` 键、非物理状态（负压）、文件缺失、缺 ``path``。
这些必须在 ``build_initial`` / ``load_case`` 阶段就报错：负压若漏过去，声速会变 nan、
``dt`` 静默塌缩，表现为「还在跑但时间不推进」，比直接失败难查得多。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from pycfd.case import load_case
from pycfd.case.build import build_initial, build_mesh
from pycfd.case.schema import Case
from pycfd.core.errors import CaseError
from pycfd.core.runtime import Runtime

#: ``[initial]`` 段之外的其余内容是固定脚手架；只替换 ``path``。
_CASE = """\
schema_version = 1
name = "initial_file"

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
kind = "file"
{path_line}

[boundary.x_min]
kind = "outlet"
p = 1.0

[boundary.x_max]
kind = "outlet"
p = 1.0

[time]
scheme = "rk4"
cfl = 0.5
t_end = 0.01

[numerics]
flux = "hllc"
reconstruction = "first_order"

[output]
dir = "out"
format = "vts"
"""


def _write_case(tmp_path: Path, path_line: str) -> Case:
    """写出算例文件并返回已解析的 :class:`Case`。"""
    source = tmp_path / "case.toml"
    source.write_text(_CASE.format(path_line=path_line), encoding="utf-8")
    return load_case(source)


#: 算例是 ``nx = 8`` 个单元；格点型下网格是 ``4*(8+1) = 36`` 个节点
#: （y/z 退化方向各 2 层）。初场文件按**节点**给，见 ``docs/CASE_FORMAT.md``。
_N_NODES = 4 * (8 + 1)


def _quiet_q(rows: int = _N_NODES) -> np.ndarray:
    """静止均匀态：``ρ = 1``、``p = 1`` → ``E = p / (γ - 1)``，``u = 0``。

    ``rows`` 是**节点数**，不是单元数 —— 求解器已切到格点型。
    """
    q = np.zeros((rows, 5))
    q[:, 0] = 1.0
    q[:, 4] = 1.0 / (1.4 - 1.0)
    return q


def _runtime() -> Runtime:
    return Runtime.from_spec("float64", "cpu")


def test_initial_file_roundtrip(tmp_path: Path) -> None:
    """写进 npz 的守恒量必须原样成为初场。"""
    q = _quiet_q()
    np.savez(tmp_path / "q.npz", q=q)

    case = _write_case(tmp_path, 'path = "q.npz"')
    mesh = build_mesh(case, _runtime())
    out = build_initial(case, mesh, _runtime())

    assert tuple(out.q.shape) == (_N_NODES, 5)
    assert torch.allclose(out.q, torch.tensor(q, dtype=torch.float64), rtol=0.0, atol=1e-15)


def test_initial_file_shape_mismatch_rejected(tmp_path: Path) -> None:
    """行数与网格不一致必须报错 —— 否则会在时间步内静默错位。"""
    np.savez(tmp_path / "q.npz", q=_quiet_q(rows=7))

    case = _write_case(tmp_path, 'path = "q.npz"')
    mesh = build_mesh(case, _runtime())
    with pytest.raises(CaseError, match="形状必须是"):
        build_initial(case, mesh, _runtime())


def test_initial_file_missing_q_key_rejected(tmp_path: Path) -> None:
    """npz 里没有 ``q`` 键要给明确提示，而不是 KeyError。"""
    np.savez(tmp_path / "q.npz", density=_quiet_q())

    case = _write_case(tmp_path, 'path = "q.npz"')
    mesh = build_mesh(case, _runtime())
    with pytest.raises(CaseError, match="缺少键 'q'"):
        build_initial(case, mesh, _runtime())


def test_initial_file_nonpositive_pressure_rejected(tmp_path: Path) -> None:
    """``E`` 小于动能时 p < 0，必须在构造阶段拦住。"""
    q = _quiet_q()
    q[:, 4] = -1.0  # 负内能 → 负压

    np.savez(tmp_path / "q.npz", q=q)
    case = _write_case(tmp_path, 'path = "q.npz"')
    mesh = build_mesh(case, _runtime())
    with pytest.raises(CaseError, match="非正密度或非正压力"):
        build_initial(case, mesh, _runtime())


def test_initial_file_nonfinite_rejected(tmp_path: Path) -> None:
    """``nan`` / ``inf`` 会污染整场，读入时就拒绝。"""
    q = _quiet_q()
    q[3, 0] = np.nan

    np.savez(tmp_path / "q.npz", q=q)
    case = _write_case(tmp_path, 'path = "q.npz"')
    mesh = build_mesh(case, _runtime())
    with pytest.raises(CaseError, match="nan / inf"):
        build_initial(case, mesh, _runtime())


def test_initial_file_missing_file_raises_io_error(tmp_path: Path) -> None:
    """文件不存在时报 ``IOError`` 并带上路径。"""
    case = _write_case(tmp_path, 'path = "nope.npz"')
    mesh = build_mesh(case, _runtime())
    with pytest.raises(OSError, match="无法读取初场文件"):
        build_initial(case, mesh, _runtime())


def test_initial_file_requires_path_key(tmp_path: Path) -> None:
    """``kind = "file"`` 不给 ``path`` 是配置错误。"""
    with pytest.raises(CaseError, match="缺少必填键 'path'"):
        _write_case(tmp_path, "")
