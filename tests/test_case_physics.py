"""``[freestream]`` 参考量与 ``[physics]`` 粘性字段的校验测试。

两侧各管一件事，测试也分开：

- **参考量自洽**：``[freestream]`` 一旦给出，``case.scales`` 必须满足 ``T*_inf = rho*_inf =
  u*_inf = 1``、``p*_inf = R* = 1/gamma``。这几条是 ADR 0003 的定义，断言它们等于把
  定义钉进测试 —— 未来谁改 ``from_freestream`` 的参考量取值，``load_case`` 会立刻失败。
- **粘性字段不外溢**：``reynolds`` / ``sutherland`` 只对 ``navier_stokes`` 有意义。Euler
  下显式给出必须报错（本仓一贯拒绝「配了不生效」），而 ``navier_stokes`` 本身在面粘性通量
  落地前仍被拒绝 —— 这两件事分别测，避免把「字段校验」和「功能未实现」混为一谈。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pycfd.case import load_case
from pycfd.case.schema import Case
from pycfd.core.errors import CaseError
from pycfd.solver.viscosity import SUTHERLAND_AIR

#: 一个最小可解析算例：结构化 8 单元、piecewise 初场、两端 outlet。
_BASE = """
schema_version = 1
name = "case_physics"

[mesh]
kind = "structured"
dim = 1
nx = 8
x_min = 0.0
x_max = 1.0

{physics}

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

{extra}
"""

_EULER = """
[physics]
model = "euler"
gamma = 1.4
"""

_FREESTREAM = """
[freestream]
mach = 0.5
pressure = 101325.0
temperature = 300.0
"""


def _load(tmp_path: Path, *, physics: str = _EULER, extra: str = "") -> Case:
    path = tmp_path / "case.toml"
    path.write_text(_BASE.format(physics=physics, extra=extra), encoding="utf-8")
    return load_case(path)


def _load_time(tmp_path: Path, *, scheme: str, stepping: str | None) -> Case:
    """按指定 ``scheme`` / ``local_stepping`` 载入算例（``None`` 表示不写该键）。"""
    text = _BASE.format(physics=_EULER, extra="").replace('scheme = "rk4"', f'scheme = "{scheme}"')
    if stepping is not None:
        text = text.replace("t_end = 0.02", f"t_end = 0.02\nlocal_stepping = {stepping}")
    path = tmp_path / "case.toml"
    path.write_text(text, encoding="utf-8")
    return load_case(path)


@pytest.mark.parametrize(
    ("scheme", "stepping", "rejected"),
    [
        ("euler", "false", True),  # 隐式 + 显式 false：配了不生效 → 拒绝
        ("euler", "true", False),  # 隐式 + true：冗余但无害
        ("euler", None, False),  # 隐式 + 不写：默认 false，不算「显式要求」
        ("rk4", "false", False),  # 显式 + false：有意义
        ("rk4", "true", False),  # 显式 + true：局部时间步长
    ],
)
def test_local_stepping_false_is_rejected_on_implicit(
    tmp_path: Path, scheme: str, stepping: str | None, rejected: bool
) -> None:
    """隐式 LU-SGS 恒用逐单元伪时间步长，显式写 ``local_stepping = false`` 必须报错。

    依据是 ``integrate._step_sizes`` 的 ``if implicit or options.local_stepping``：
    ``implicit=True`` 时恒走逐单元分支，该开关只影响显式路径。用户写 ``false`` 是想关掉
    局部步长拿时间精度，实际拿不到 —— 本仓一贯拒绝「配了不生效」，而不是静默忽略。

    注意默认值本来就是 ``false``，所以只拦「显式写了 false」这一种；不写不算错。
    """
    if rejected:
        with pytest.raises(CaseError, match="不会生效"):
            _load_time(tmp_path, scheme=scheme, stepping=stepping)
        return

    case = _load_time(tmp_path, scheme=scheme, stepping=stepping)
    expected = stepping == "true"
    assert case.time.local_stepping is expected


def test_scales_is_none_without_freestream(tmp_path: Path) -> None:
    """没给 ``[freestream]``（Sod 类）时 ``scales`` 必须为 ``None``，即不做任何缩放。"""
    case = _load(tmp_path)

    assert case.freestream is None
    assert case.scales is None


def test_reference_scales_are_self_consistent(tmp_path: Path) -> None:
    """来流归一化后必须是 ``T* = rho* = u* = 1``、``p* = R* = 1/gamma``（ADR 0003）。"""
    case = _load(tmp_path, extra=_FREESTREAM)
    scales = case.scales
    assert scales is not None
    freestream = case.freestream
    assert freestream is not None

    gamma = case.physics.gamma
    rho_inf = freestream.pressure / (case.physics.gas_constant * freestream.temperature)

    assert scales.to_nondimensional_temperature(freestream.temperature) == pytest.approx(1.0)
    assert scales.to_nondimensional_density(rho_inf) == pytest.approx(1.0)
    assert scales.to_nondimensional_velocity(scales.velocity) == pytest.approx(1.0)
    assert scales.to_nondimensional_pressure(freestream.pressure) == pytest.approx(1.0 / gamma)
    assert scales.nondimensional_gas_constant == pytest.approx(1.0 / gamma)

    # T_ref 是派生量：只能等于 T_inf（ADR 0003 要求 R* = 1/gamma）
    assert scales.temperature == pytest.approx(freestream.temperature)


def test_mach_maps_to_free_stream_velocity(tmp_path: Path) -> None:
    """``mach`` 不参与参考量推导，只用来到算来流速度 ``u_inf = mach * a_inf``。

    这条钉住「参考量」与「来流速度」的分工：``scales.velocity`` 是声速（``u*=1`` 对应
    ``mach = 1``），所以 ``mach * a_inf`` 归一化后恰好等于 ``mach``。
    """
    case = _load(tmp_path, extra=_FREESTREAM)
    scales = case.scales
    assert scales is not None
    freestream = case.freestream
    assert freestream is not None

    u_inf = freestream.mach * scales.velocity

    assert scales.to_nondimensional_velocity(u_inf) == pytest.approx(freestream.mach)


def test_reynolds_rejected_for_euler(tmp_path: Path) -> None:
    """Euler 下给 ``reynolds`` 必须报错 —— 否则就是「配了不生效」。"""
    with pytest.raises(CaseError, match="reynolds 只对"):
        _load(
            tmp_path,
            physics='\n[physics]\nmodel = "euler"\nreynolds = 1.0e5\n',
        )


def test_sutherland_rejected_for_euler(tmp_path: Path) -> None:
    """Euler 下显式写 ``sutherland`` 也报错；默认值已内置，写它只会误导。"""
    with pytest.raises(CaseError, match="sutherland 只对"):
        _load(
            tmp_path,
            physics='\n[physics]\nmodel = "euler"\nsutherland = 110.4\n',
        )


def test_sutherland_default_is_air(tmp_path: Path) -> None:
    """不写 ``sutherland`` 时按空气默认 110.4 K —— 与 ``SUTHERLAND_AIR`` 同源。"""
    case = _load(tmp_path)

    assert case.physics.sutherland == pytest.approx(SUTHERLAND_AIR)
    assert math.isclose(case.physics.sutherland, 110.4, rel_tol=0.0, abs_tol=1e-12)


def test_navier_stokes_requires_freestream(tmp_path: Path) -> None:
    """``navier_stokes`` 缺 ``[freestream]`` 必须报错。

    Sutherland 的 ``S* = S/T_ref`` 只能由 ``T_ref = T_∞`` 定（ADR 0003），没有替代来源 ——
    所以这不是"建议给"，而是缺了就算不出粘度。
    """
    with pytest.raises(CaseError, match="freestream"):
        _load(
            tmp_path,
            physics='\n[physics]\nmodel = "navier_stokes"\nreynolds = 1.0e5\n',
        )


def test_navier_stokes_requires_reynolds(tmp_path: Path) -> None:
    """``navier_stokes`` 缺 ``reynolds`` 必须报错 —— Re 是唯一的粘性强度输入。"""
    with pytest.raises(CaseError, match="需要 reynolds"):
        _load(
            tmp_path,
            physics='\n[physics]\nmodel = "navier_stokes"\n',
            extra=_FREESTREAM,
        )


def test_navier_stokes_is_accepted_with_both_inputs(tmp_path: Path) -> None:
    """给了 ``[freestream]`` 与 ``reynolds`` 后可以解析，并产出粘性模型。"""
    from pycfd.case import build_viscous_model

    case = _load(
        tmp_path,
        physics='\n[physics]\nmodel = "navier_stokes"\nreynolds = 1.0e5\n',
        extra=_FREESTREAM,
    )

    assert case.physics.model == "navier_stokes"
    model = build_viscous_model(case)
    assert model is not None
    assert model.reynolds == pytest.approx(1.0e5)
    # S* = S / T_inf：无量纲化在 case 层完成，求解器只看见 S*
    assert model.sutherland is not None
    assert model.sutherland.sutherland_ratio == pytest.approx(SUTHERLAND_AIR / 300.0)


def test_euler_case_has_no_viscous_model(tmp_path: Path) -> None:
    """Euler 算例不产出粘性模型 —— 这是 ``viscous=None`` 一路传下去的来源。"""
    from pycfd.case import build_viscous_model

    case = _load(tmp_path)

    assert build_viscous_model(case) is None


def test_reynolds_must_be_positive(tmp_path: Path) -> None:
    """输入错误要比「尚未实现」先报出来 —— 否则用户会以为填错了数。"""
    with pytest.raises(CaseError, match="reynolds 必须 > 0"):
        _load(
            tmp_path,
            physics='\n[physics]\nmodel = "navier_stokes"\nreynolds = -1.0\n',
        )


def test_constant_viscosity_produces_no_sutherland_model(tmp_path: Path) -> None:
    """``viscosity = "constant"`` ⇒ ``ViscousModel.sutherland is None``（μ̂ ≡ 1）。

    这条通道的用途是做**可核对**的热传导验证：``mu_hat`` 常数 ⇒ ``k`` 常数 ⇒
    线性温度场是精确稳态。用 Sutherland 时 ``k`` 随温度变，精确稳态本来就不是直线。
    """
    from pycfd.case import build_viscous_model

    case = _load(
        tmp_path,
        physics=(
            '\n[physics]\nmodel = "navier_stokes"\nreynolds = 1.0e3\nviscosity = "constant"\n'
        ),
        extra=_FREESTREAM,
    )

    model = build_viscous_model(case)
    assert model is not None
    assert model.sutherland is None


def test_sutherland_is_default_and_yields_a_model(tmp_path: Path) -> None:
    """不写 ``viscosity`` 时按 Sutherland —— 粘度的温度依赖是默认行为，不是选项。"""
    from pycfd.case import build_viscous_model

    case = _load(
        tmp_path,
        physics='\n[physics]\nmodel = "navier_stokes"\nreynolds = 1.0e3\n',
        extra=_FREESTREAM,
    )

    model = build_viscous_model(case)
    assert model is not None
    assert model.sutherland is not None


def test_viscosity_rejected_for_euler(tmp_path: Path) -> None:
    """Euler 下给 ``viscosity`` 报错 —— 与 ``sutherland`` 同一套「配了不生效」规则。"""
    with pytest.raises(CaseError, match="viscosity 只对"):
        _load(
            tmp_path,
            physics='\n[physics]\nmodel = "euler"\nviscosity = "constant"\n',
        )
