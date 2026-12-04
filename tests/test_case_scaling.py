"""``[freestream]`` 存在时的输入归一化：SI 写法必须与无量纲写法**等价**。

ADR 0003 §2.4 的判定方式：给了 ``[freestream]`` 就按 SI 读入（kg/m³、m/s、Pa），
没给就视为「数值本身已是无量纲」。这条规则的价值在于「算例里写什么单位，就得到
什么物理」—— 一旦某条路径漏了换算（例如 ``outlet`` 的 ``p``），求解器会把 8616 Pa
当成 ``p* = 8616`` 去算，表现为 CFL 塌缩或第几步发散，而不是一条能看懂的报错。

所以断言取的是**等价性**而不是「大约对」：同一个物理状态写成 SI 与写成无量纲，
``build_initial`` 产出的守恒量必须一致到浮点除法误差（相对 ``1e-12``）。
``tests/data/couette_decay.toml`` 也按这条规则改成 SI 写法，数值不变。

若把 ``_nondimensional_state`` 或 ``_nondimensional_pressure`` 删掉，本文件的
``test_*_equals_*`` 会立刻失败 —— 这是「口径被写回去」的唯一自动保护。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from pycfd.case import build_boundary_regions, build_initial, build_mesh, load_case
from pycfd.case.schema import Case
from pycfd.core.runtime import Runtime
from pycfd.solver.bc import BoundaryRegion
from pycfd.solver.state import Conserved

_GAMMA = 1.4
_GAS_CONSTANT = 287.0
_T_INF = 300.0
_P_INF = 8616.0
_MACH = 3.0

_SOUND_SPEED = math.sqrt(_GAMMA * _GAS_CONSTANT * _T_INF)
_RHO_INF = _P_INF / (_GAS_CONSTANT * _T_INF)
_U_INF = _MACH * _SOUND_SPEED
_P_LOWER = _P_INF
_P_UPPER = 0.8 * _P_INF

#: ``[initial]`` / ``[boundary.*]`` 之外的固定脚手架。
_HEADER = f"""\
schema_version = 1
name = "scaling_probe"

[mesh]
kind  = "structured"
dim   = 1
nx    = 8
x_min = 0.0
x_max = 1.0

[physics]
model        = "euler"
gamma        = {_GAMMA}
gas_constant = {_GAS_CONSTANT}
"""

_T_END_ND = 0.01
_T_REF = 1.0 / _SOUND_SPEED
_T_END_SI = _T_END_ND * _T_REF


def _tail(t_end: float) -> str:
    """``[time]`` 之后的脚手架；``t_end`` 与算例口径一致（SI 秒 / 无量纲 t*）。"""
    return f"""
[time]
scheme = "rk4"
cfl    = 0.5
t_end  = {t_end!r}

[numerics]
flux           = "hllc"
reconstruction = "first_order"

[output]
dir    = "out"
format = "vts"
"""


#: SI 写法：静压 Pa、密度 kg/m³、速度 m/s。
_FREESTREAM = f"""
[freestream]
mach        = {_MACH}
pressure    = {_P_INF}
temperature = {_T_INF}
"""

_UNIFORM_SI = f"""
[initial]
kind = "uniform"

[initial.state]
rho = {_RHO_INF!r}
u   = {_U_INF!r}
v   = 0.0
w   = 0.0
p   = {_P_INF!r}
"""

_UNIFORM_ND = """
[initial]
kind = "uniform"

[initial.state]
rho = 1.0
u   = 3.0
v   = 0.0
w   = 0.0
p   = 0.7142857142857143
"""

_INLET_OUTLET_SI = f"""
[boundary.x_min]
kind = "inlet"

[boundary.x_min.state]
rho = {_RHO_INF!r}
u   = {_U_INF!r}
v   = 0.0
w   = 0.0
p   = {_P_INF!r}

[boundary.x_max]
kind = "outlet"
p    = {_P_INF!r}
"""

_INLET_OUTLET_ND = """
[boundary.x_min]
kind = "inlet"

[boundary.x_min.state]
rho = 1.0
u   = 3.0
v   = 0.0
w   = 0.0
p   = 0.7142857142857143

[boundary.x_max]
kind = "outlet"
p    = 0.7142857142857143
"""

#: 只有两块 outlet 的阶梯初值（左右压力比 1.25），用来验 piecewise 与 ``outlet.p``。
_PIECEWISE_SI = f"""
[initial]
kind  = "piecewise"
split = 0.5

[initial.left]
rho = {_RHO_INF!r}
u   = {-_U_INF!r}
p   = {_P_LOWER!r}

[initial.right]
rho = {0.6 * _RHO_INF!r}
u   = 0.0
p   = {_P_UPPER!r}

[boundary.x_min]
kind = "outlet"
p    = {_P_LOWER!r}

[boundary.x_max]
kind = "outlet"
p    = {_P_UPPER!r}
"""

_PIECEWISE_ND = """
[initial]
kind  = "piecewise"
split = 0.5

[initial.left]
rho = 1.0
u   = -3.0
p   = 0.7142857142857143

[initial.right]
rho = 0.6
u   = 0.0
p   = 0.5714285714285714

[boundary.x_min]
kind = "outlet"
p    = 0.7142857142857143

[boundary.x_max]
kind = "outlet"
p    = 0.5714285714285714
"""


#: 拼好的算例正文（不含 ``[time]`` 之后的尾巴），供各用例复用。
_SI_BODY = _HEADER + _FREESTREAM + _UNIFORM_SI + _INLET_OUTLET_SI
_ND_BODY = _HEADER + _UNIFORM_ND + _INLET_OUTLET_ND
_SI_PIECEWISE_BODY = _HEADER + _FREESTREAM + _PIECEWISE_SI
_ND_PIECEWISE_BODY = _HEADER + _PIECEWISE_ND


def _case_at(tmp_path: Path, name: str, body: str) -> Case:
    """把 ``body`` 写成 ``<tmp>/<name>/case.toml`` 并解析。"""
    directory = tmp_path / name
    directory.mkdir()
    source = directory / "case.toml"
    source.write_text(body, encoding="utf-8")
    return load_case(source)


def _build(case: Case) -> tuple[Conserved, tuple[BoundaryRegion, ...]]:
    runtime = Runtime.from_spec(case.compute.dtype, case.compute.device)
    mesh = build_mesh(case, runtime)
    return build_initial(case, mesh, runtime), build_boundary_regions(case, mesh)


def _region(regions: tuple[BoundaryRegion, ...], name: str) -> BoundaryRegion:
    """按 patch 名取 region：``build_boundary_regions`` 只保留面号，所以用覆盖关系定位。"""
    for region in regions:
        if name == "inlet" and region.kind == "inlet":
            return region
        if name == "outlet" and region.kind == "outlet":
            return region
    raise AssertionError(f"没有 kind = {name!r} 的 boundary region")


def test_uniform_si_input_equals_nondimensional_input(tmp_path: Path) -> None:
    """``[freestream]`` + SI 初值 ≡ 无量纲初值（同为 Ma 3、T∞ 300 K、p∞ 8616 Pa）。"""
    si = _case_at(tmp_path, "si", _SI_BODY + _tail(_T_END_SI))
    nd = _case_at(tmp_path, "nd", _ND_BODY + _tail(_T_END_ND))

    q_si, _ = _build(si)
    q_nd, _ = _build(nd)

    assert torch.allclose(q_si.q, q_nd.q, rtol=1e-12, atol=0.0)


def test_piecewise_si_input_equals_nondimensional_input(tmp_path: Path) -> None:
    """``piecewise`` 的左/右状态同样走同一套换算（含负速度）。"""
    si = _case_at(tmp_path, "si", _SI_PIECEWISE_BODY + _tail(_T_END_SI))
    nd = _case_at(tmp_path, "nd", _ND_PIECEWISE_BODY + _tail(_T_END_ND))

    q_si, _ = _build(si)
    q_nd, _ = _build(nd)

    assert torch.allclose(q_si.q, q_nd.q, rtol=1e-12, atol=0.0)


def test_uniform_si_initial_normalizes_to_unit_state(tmp_path: Path) -> None:
    """来流状态归一后必须是 ``rho* = 1``、``u* = M``、``p* = 1/gamma``。"""
    case = _case_at(tmp_path, "si", _SI_BODY + _tail(_T_END_SI))
    conserved, _ = _build(case)

    rho = conserved.q[:, 0]
    momentum = conserved.q[:, 1]
    pressure = (conserved.q[:, 4] - 0.5 * momentum.pow(2) / rho) * (_GAMMA - 1.0)

    assert torch.allclose(rho, torch.ones_like(rho), rtol=1e-14)
    assert torch.allclose(momentum / rho, torch.full_like(rho, _MACH), rtol=1e-14)
    assert torch.allclose(pressure, torch.full_like(rho, 1.0 / _GAMMA), rtol=1e-14)


def test_inlet_state_is_normalized(tmp_path: Path) -> None:
    """``[boundary.inlet.state]`` 是 SI，进求解器前必须归一化 —— 否则边界会注入 8616 Pa。"""
    case = _case_at(tmp_path, "si", _SI_BODY + _tail(_T_END_SI))
    _, regions = _build(case)

    state = _region(regions, "inlet").state
    assert state is not None
    rho, u, v, w, p = state
    assert rho == pytest.approx(1.0, rel=1e-14)
    assert u == pytest.approx(_MACH, rel=1e-14)
    assert v == 0.0
    assert w == 0.0
    assert p == pytest.approx(1.0 / _GAMMA, rel=1e-14)


def test_outlet_pressure_is_normalized(tmp_path: Path) -> None:
    """``[boundary.outlet].p`` 会真的生效，必须与 ``[initial]`` 用同一套参考量。"""
    case = _case_at(tmp_path, "si", _SI_BODY + _tail(_T_END_SI))
    _, regions = _build(case)

    assert _region(regions, "outlet").pressure == pytest.approx(1.0 / _GAMMA, rel=1e-14)


def test_values_pass_through_without_freestream(tmp_path: Path) -> None:
    """没有 ``[freestream]`` 的算例（Sod 一类）：数值本身就是无量纲值，一律不缩放。"""
    case = _case_at(tmp_path, "nd", _ND_BODY + _tail(_T_END_ND))
    _, regions = _build(case)

    state = _region(regions, "inlet").state
    assert state is not None
    assert state[:2] == (1.0, 3.0)
    assert state[4] == pytest.approx(1.0 / _GAMMA, rel=1e-15)
    assert _region(regions, "outlet").pressure == pytest.approx(1.0 / _GAMMA, rel=1e-15)


def test_t_end_is_normalized_with_freestream(tmp_path: Path) -> None:
    """``[time].t_end`` 与 ``[initial]`` 同口径：写成秒，进求解器的是 ``t* = t / t_ref``。"""
    si = _case_at(tmp_path, "si", _SI_BODY + _tail(_T_END_SI))
    nd = _case_at(tmp_path, "nd", _ND_BODY + _tail(_T_END_ND))

    assert nd.time.t_end == _T_END_ND
    assert si.time.t_end is not None
    assert si.time.t_end == pytest.approx(_T_END_ND, rel=1e-12)
