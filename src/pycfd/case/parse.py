"""TOML 解析与 schema 校验（docs/CASE_FORMAT.md §13）。

校验顺序即 §13 的表序；报错消息统一带 ``文件:键路径`` 与合法值或合法范围。

**关于行号**：``tomllib`` 只在 **TOML 语法**错误时给出行号，语义错误（未知键、
越界、枚举非法）没有行号可用。消息因此以键路径定位为主 —— 伪造一个行号比不给
更糟，用户会去改一行无关的配置。

**关于未实现能力**：枚举值合法但 M1 尚未实现的组合（``muscl`` / ``roe`` /
``dual_time`` / ``navier_stokes`` / ``restart``）会抛出明确的 ``CaseError``，
而不是解析成功后在深层以别的方式失败。宁可早失败，也不要让用户以为参数生效了。
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

from pycfd.case.schema import (
    BoundarySpec,
    Case,
    ComputeConfig,
    FreestreamConfig,
    InitialConfig,
    MeshConfig,
    NumericsConfig,
    OutputConfig,
    PhysicsConfig,
    StateSpec,
    TimeConfig,
)
from pycfd.core.errors import CaseError
from pycfd.core.scaling import ReferenceScales
from pycfd.mesh.boundary import BoundaryKind
from pycfd.solver.torch_compile import COMPILE_MODES
from pycfd.solver.viscosity import SUTHERLAND_AIR

_SCHEMA_VERSION = 1

_TOP_KEYS = frozenset(
    {
        "schema_version",
        "name",
        "compute",
        "mesh",
        "physics",
        "freestream",
        "initial",
        "boundary",
        "time",
        "numerics",
        "output",
        "restart",
    }
)
_COMPUTE_KEYS = frozenset({"device", "dtype"})
_MESH_STRUCTURED_KEYS = frozenset(
    {"kind", "dim", "nx", "ny", "nz", "x_min", "x_max", "y_min", "y_max", "z_min", "z_max"}
)
_MESH_FILE_KEYS = frozenset({"kind", "path", "format", "scale"})
_PHYSICS_KEYS = frozenset(
    {"model", "gamma", "gas_constant", "reynolds", "viscosity", "sutherland", "prandtl"}
)
_FREESTREAM_KEYS = frozenset({"mach", "pressure", "temperature"})
_INITIAL_KEYS = frozenset({"kind", "state", "split", "left", "right", "path"})
_STATE_KEYS = frozenset({"rho", "u", "v", "w", "p"})
_BOUNDARY_COMMON_KEYS = frozenset({"kind", "state", "p", "pair", "temperature"})
_TIME_KEYS = frozenset(
    {
        "scheme",
        "cfl",
        "t_end",
        "max_steps",
        "residual_tol",
        "output_interval",
        "local_stepping",
        "omega",
        "jacobian_every",
        "cfl_ramp_start",
        "cfl_ramp_end",
        "cfl_ramp_steps",
    }
)
_NUMERICS_KEYS = frozenset(
    {"flux", "reconstruction", "limiter", "gradient", "compile", "max_update_fraction"}
)
_OUTPUT_KEYS = frozenset({"dir", "format", "fields", "residual_csv", "pvd", "every"})

#: M1 已实现的枚举取值。不在此集合内的合法枚举值会被明确拒绝。
_IMPLEMENTED = {
    "mesh.kind": ("structured", "file"),
    "mesh.format": ("auto", "cgns"),
    "physics.model": ("euler", "navier_stokes"),
    "initial.kind": ("uniform", "piecewise", "file"),
    "time.scheme": ("rk4", "ssp_rk3", "euler"),
    "numerics.flux": ("hllc", "roe", "van_leer"),
    "numerics.reconstruction": ("first_order", "muscl"),
}


def _fail(source: Path, where: str, message: str) -> NoReturn:
    raise CaseError(f"{source}: [{where}] {message}")


def _reject_unknown(raw: dict[str, Any], allowed: frozenset[str], where: str, source: Path) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        _fail(
            source,
            where,
            f"未知键 {unknown}；合法键：{sorted(allowed)}",
        )


def _get_float(
    raw: dict[str, Any], key: str, where: str, source: Path, default: float | None = None
) -> float:
    if key not in raw:
        if default is None:
            _fail(source, where, f"缺少必填键 {key!r}")
        return default
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(source, where, f"{key!r} 必须是数值，收到 {value!r}（{type(value).__name__}）")
    return float(value)


def _get_int(
    raw: dict[str, Any], key: str, where: str, source: Path, default: int | None = None
) -> int:
    if key not in raw:
        if default is None:
            _fail(source, where, f"缺少必填键 {key!r}")
        return default
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(source, where, f"{key!r} 必须是整数，收到 {value!r}（{type(value).__name__}）")
    return value


def _get_optional_float(raw: dict[str, Any], key: str, where: str, source: Path) -> float | None:
    """可选浮点键：缺失返回 ``None``，给了就按标量规则校验类型。

    不能用 ``_get_float(..., default=None)`` 表达「可选」——那里 ``None`` 已经被
    占用来表示「没有默认值，因此必填」。两种语义必须分开，否则 ``mu`` / ``t_end``
    这类可选键会在缺失时被误报成缺必填项。
    """
    if key not in raw:
        return None
    return _get_float(raw, key, where, source)


def _get_optional_int(raw: dict[str, Any], key: str, where: str, source: Path) -> int | None:
    """可选整数键：缺失返回 ``None``。"""
    if key not in raw:
        return None
    return _get_int(raw, key, where, source)


def _get_str(
    raw: dict[str, Any], key: str, where: str, source: Path, default: str | None = None
) -> str:
    if key not in raw:
        if default is None:
            _fail(source, where, f"缺少必填键 {key!r}")
        return default
    value = raw[key]
    if not isinstance(value, str):
        _fail(source, where, f"{key!r} 必须是字符串，收到 {value!r}（{type(value).__name__}）")
    return value


def _get_bool(
    raw: dict[str, Any], key: str, where: str, source: Path, default: bool | None = None
) -> bool:
    if key not in raw:
        if default is None:
            _fail(source, where, f"缺少必填键 {key!r}")
        return default
    value = raw[key]
    if not isinstance(value, bool):
        _fail(source, where, f"{key!r} 必须是布尔值，收到 {value!r}（{type(value).__name__}）")
    return value


def _choice(value: str, allowed: tuple[str, ...], key: str, where: str, source: Path) -> str:
    if value not in allowed:
        _fail(source, where, f"{key} 必须是 {list(allowed)} 之一，收到 {value!r}")
    return value


def _require_implemented(value: str, key: str, where: str, source: Path) -> str:
    """枚举值合法但 M1 未实现时给出明确拒绝，避免「配了却没生效」。"""
    implemented = _IMPLEMENTED.get(f"{where}.{key}")
    if implemented is not None and value not in implemented:
        _fail(
            source,
            where,
            f"{key} = {value!r} 尚未实现（M1 仅支持 {list(implemented)}）；"
            "该取值合法，但需要后续里程碑的数值内核",
        )
    return value


def _positive(value: float, key: str, where: str, source: Path) -> float:
    if not value > 0.0:
        _fail(source, where, f"{key} 必须 > 0，收到 {value!r}")
    return value


def _parse_state(raw: dict[str, Any], where: str, source: Path) -> StateSpec:
    _reject_unknown(raw, _STATE_KEYS, where, source)
    return StateSpec(
        rho=_positive(_get_float(raw, "rho", where, source), "rho", where, source),
        u=_get_float(raw, "u", where, source),
        v=_get_float(raw, "v", where, source, 0.0),
        w=_get_float(raw, "w", where, source, 0.0),
        p=_positive(_get_float(raw, "p", where, source), "p", where, source),
    )


def _parse_compute(raw: dict[str, Any], source: Path) -> ComputeConfig:
    where = "compute"
    _reject_unknown(raw, _COMPUTE_KEYS, where, source)
    device = _get_str(raw, "device", where, source, "cpu")
    dtype = _choice(
        _get_str(raw, "dtype", where, source, "float64"),
        ("float64", "float32"),
        "dtype",
        where,
        source,
    )
    return ComputeConfig(device=device, dtype=dtype)


def _parse_structured(
    raw: dict[str, Any], dim: int, source: Path
) -> tuple[tuple[int, ...], tuple[tuple[float, float], ...]]:
    """解析 ``structured`` 网格的 ``shape`` / ``bounds``。"""
    where = "mesh"
    axes: list[tuple[int, tuple[float, float]]] = []
    for axis in ("x", "y", "z")[:dim]:
        n_key = f"n{axis}"
        n = _get_int(raw, n_key, where, source)
        if n < 2:
            _fail(source, where, f"{n_key} 必须 >= 2，收到 {n}")
        lo = _get_float(raw, f"{axis}_min", where, source)
        hi = _get_float(raw, f"{axis}_max", where, source)
        if not hi > lo:
            _fail(
                source,
                where,
                f"{axis}_max 必须 > {axis}_min，收到 {axis}_max={hi!r} {axis}_min={lo!r}",
            )
        axes.append((n, (lo, hi)))
    return tuple(n for n, _ in axes), tuple(b for _, b in axes)


def _parse_mesh(raw: dict[str, Any], source: Path) -> MeshConfig:
    where = "mesh"
    kind = _get_str(raw, "kind", where, source)
    _choice(kind, ("structured", "file"), "kind", where, source)
    if kind == "file":
        _reject_unknown(raw, _MESH_FILE_KEYS, where, source)
        relative = _get_str(raw, "path", where, source)
        fmt = _choice(
            _get_str(raw, "format", where, source, "auto"),
            ("auto", "vts", "vtu", "cgns"),
            "format",
            where,
            source,
        )
        _require_implemented(fmt, "format", where, source)
        scale = _positive(_get_float(raw, "scale", where, source, 1.0), "scale", where, source)
        # 相对路径相对算例文件所在目录（CASE_FORMAT §4.2）
        return MeshConfig(
            kind="file",
            dim=0,
            shape=(),
            bounds=(),
            path=source.parent / relative,
            format=fmt,
            scale=scale,
        )

    _reject_unknown(raw, _MESH_STRUCTURED_KEYS, where, source)
    dim = _get_int(raw, "dim", where, source)
    _choice(str(dim), ("1", "2", "3"), "dim", where, source)
    shape, bounds = _parse_structured(raw, dim, source)
    return MeshConfig(kind=kind, dim=dim, shape=shape, bounds=bounds)


def _parse_physics(raw: dict[str, Any], source: Path) -> PhysicsConfig:
    where = "physics"
    _reject_unknown(raw, _PHYSICS_KEYS, where, source)
    model = _choice(
        _get_str(raw, "model", where, source), ("euler", "navier_stokes"), "model", where, source
    )
    gamma = _get_float(raw, "gamma", where, source, 1.4)
    if not gamma > 1.0:
        _fail(source, where, f"gamma 必须 > 1.0，收到 {gamma!r}")
    gas_constant = _positive(
        _get_float(raw, "gas_constant", where, source, 287.0), "gas_constant", where, source
    )
    viscosity = _choice(
        _get_str(raw, "viscosity", where, source, "sutherland"),
        ("sutherland", "constant"),
        "viscosity",
        where,
        source,
    )
    reynolds = _get_optional_float(raw, "reynolds", where, source)
    if reynolds is not None and not reynolds > 0.0:
        _fail(source, where, f"reynolds 必须 > 0，收到 {reynolds!r}")
    # 放在字段解析**之后**：先把「reynolds 写成 -1」这类输入错误报清楚，再报
    # 「navier_stokes 尚未实现」。反过来会让用户以为填错了数，其实是功能没落地。
    _require_implemented(model, "model", where, source)
    return PhysicsConfig(
        model=model,
        gamma=gamma,
        gas_constant=gas_constant,
        reynolds=reynolds,
        viscosity=viscosity,
        sutherland=_positive(
            _get_float(raw, "sutherland", where, source, SUTHERLAND_AIR),
            "sutherland",
            where,
            source,
        ),
        prandtl=_positive(
            _get_float(raw, "prandtl", where, source, 0.72), "prandtl", where, source
        ),
    )


def _parse_freestream(raw: dict[str, Any], source: Path) -> FreestreamConfig:
    where = "freestream"
    _reject_unknown(raw, _FREESTREAM_KEYS, where, source)
    return FreestreamConfig(
        mach=_positive(_get_float(raw, "mach", where, source), "mach", where, source),
        pressure=_positive(_get_float(raw, "pressure", where, source), "pressure", where, source),
        temperature=_positive(
            _get_float(raw, "temperature", where, source), "temperature", where, source
        ),
    )


def _check_viscous_fields(
    physics: PhysicsConfig,
    raw_physics: dict[str, Any],
    freestream: FreestreamConfig | None,
    source: Path,
) -> None:
    """粘性相关字段的两个方向都要管。

    **``navier_stokes``**：必须给 ``[freestream]`` 与 ``reynolds``。前者是因为
    ``S* = S/T_ref`` 只能由 ``T_ref = T_∞`` 定（ADR 0003），没有任何替代来源；后者是因为
    ``Re`` 是唯一的粘性强度输入。

    **``euler``**：显式给出 ``reynolds`` / ``sutherland`` 等于「配了不生效」—— 按本仓
    一贯做法拒绝，而不是让用户以为自己开了粘性。
    """
    if physics.model == "navier_stokes":
        if freestream is None:
            _fail(
                source,
                "physics",
                'model = "navier_stokes" 需要 [freestream]：Sutherland 的 S* = S/T_ref，'
                "而 T_ref 只能是来流温度 T_inf（ADR 0003）",
            )
        if physics.reynolds is None:
            _fail(
                source,
                "physics",
                'model = "navier_stokes" 需要 reynolds：Re 唯一确定 mu_ref，算例不再填 Pa.s 的 mu',
            )
        return
    if physics.reynolds is not None:
        _fail(
            source,
            "physics",
            'reynolds 只对 model = "navier_stokes" 生效（当前 "euler"）；删掉这一行即可',
        )
    for key in ("viscosity", "sutherland"):
        if key in raw_physics:
            _fail(
                source,
                "physics",
                f'{key} 只对 model = "navier_stokes" 生效（当前 "euler"）；'
                "Euler 没有粘性，写这些字段只会让人以为开了粘性",
            )


def _build_scales(
    freestream: FreestreamConfig | None, physics: PhysicsConfig, source: Path
) -> ReferenceScales | None:
    """由 ``[freestream]`` 推导参考量（派生量）并做自洽性断言。

    ``T_ref`` 只能是 ``T_∞``，否则 ``R* = R T_ref/U_ref²`` 不再是 ``1/gamma``。
    没有 ``[freestream]`` 的算例（Sod 等）数值本身已是无量纲值，返回 ``None``。
    """
    if freestream is None:
        return None
    scales = ReferenceScales.from_freestream(
        pressure=freestream.pressure,
        temperature=freestream.temperature,
        gamma=physics.gamma,
        gas_constant=physics.gas_constant,
    )
    _check_reference_scales(scales, physics, freestream, source)
    return scales


def _check_reference_scales(
    scales: ReferenceScales, physics: PhysicsConfig, freestream: FreestreamConfig, source: Path
) -> None:
    """参考量自洽性：来流归一化后必须是 T* = rho* = u* = 1、p* = 1/gamma、R* = 1/gamma。

    这五条在数学上由 :meth:`ReferenceScales.from_freestream` 的定义推出，写成断言是为了
    **挡住未来的改动**：谁把 ``T_ref`` 改成 ``T_suth``、或把 ``p_ref`` 改成
    ``rho U^2 / 2``，这里立刻炸，而不是等物理量静默错位几个量级才发现。

    注意它校验的是「参考量内部自洽」，**不是**「算例输入换算得对」—— 后者由
    :func:`pycfd.case.build._nondimensional_state` 与 ``_nondimensional_pressure``
    在构建张量时完成（CASE_FORMAT §5.2），并由 ``tests/test_case_scaling.py``
    用「SI 写法 ≡ 无量纲写法」逐位比对钉住。
    """
    rho_inf = freestream.pressure / (physics.gas_constant * freestream.temperature)
    expected_pressure = 1.0 / physics.gamma
    checks = (
        ("T*_inf", scales.to_nondimensional_temperature(freestream.temperature), 1.0),
        ("rho*_inf", scales.to_nondimensional_density(rho_inf), 1.0),
        ("u*_inf", scales.to_nondimensional_velocity(scales.velocity), 1.0),
        ("p*_inf", scales.to_nondimensional_pressure(freestream.pressure), expected_pressure),
        ("R*", scales.nondimensional_gas_constant, expected_pressure),
    )
    for name, got, expected in checks:
        if not math.isclose(got, expected, rel_tol=1e-12):
            _fail(
                source,
                "freestream",
                f"参考量自洽性被破坏：{name} = {got!r}，应为 {expected!r}"
                "（ADR 0003 要求 T_ref = T_inf、p_ref = gamma*p_inf、R* = 1/gamma）",
            )


def _parse_initial(raw: dict[str, Any], source: Path) -> InitialConfig:
    where = "initial"
    _reject_unknown(raw, _INITIAL_KEYS, where, source)
    kind = _choice(
        _get_str(raw, "kind", where, source),
        ("uniform", "piecewise", "file"),
        "kind",
        where,
        source,
    )
    _require_implemented(kind, "kind", where, source)

    if kind == "uniform":
        state_raw = raw.get("state")
        if not isinstance(state_raw, dict):
            _fail(source, where, 'kind = "uniform" 需要 [initial.state] 段')
        return InitialConfig(kind=kind, uniform=_parse_state(state_raw, "initial.state", source))

    if kind == "file":
        # 从 .npz 读守恒量 ``q``（(n_cells, 5)），用于需要非均匀光滑初场的场景
        # （格式阶数验证）。路径相对算例文件所在目录解析，与 [mesh].path 一致。
        path_text = _get_str(raw, "path", where, source)
        return InitialConfig(kind=kind, path=source.parent / path_text)

    split = _get_float(raw, "split", where, source)
    left_raw = raw.get("left")
    right_raw = raw.get("right")
    if not isinstance(left_raw, dict) or not isinstance(right_raw, dict):
        _fail(source, where, 'kind = "piecewise" 需要 [initial.left] 与 [initial.right] 两段')
    return InitialConfig(
        kind=kind,
        left=_parse_state(left_raw, "initial.left", source),
        right=_parse_state(right_raw, "initial.right", source),
        split=split,
    )


def _parse_boundary_spec(raw: dict[str, Any], name: str, source: Path) -> BoundarySpec:
    where = f"boundary.{name}"
    _reject_unknown(raw, _BOUNDARY_COMMON_KEYS, where, source)
    kind_text = _get_str(raw, "kind", where, source)
    try:
        kind = BoundaryKind(kind_text)
    except ValueError:
        legal = [k.value for k in BoundaryKind]
        _fail(source, where, f"kind 必须是 {legal} 之一，收到 {kind_text!r}")

    if kind in (BoundaryKind.FARFIELD, BoundaryKind.INLET):
        state_raw = raw.get("state")
        if not isinstance(state_raw, dict):
            _fail(source, where, f'kind = "{kind_text}" 需要 [boundary.{name}.state] 段')
        return BoundarySpec(
            name=name, kind=kind, state=_parse_state(state_raw, f"{where}.state", source)
        )
    if kind is BoundaryKind.OUTLET:
        pressure = _positive(_get_float(raw, "p", where, source), "p", where, source)
        return BoundarySpec(name=name, kind=kind, pressure=pressure)
    if kind is BoundaryKind.PERIODIC:
        return BoundarySpec(name=name, kind=kind, pair=_get_str(raw, "pair", where, source))
    # temperature 只对 wall_no_slip 有意义。给了却用不到 = 「配了不生效」，直接拒绝。
    temperature = _get_optional_float(raw, "temperature", where, source)
    if temperature is not None:
        if kind is not BoundaryKind.WALL_NO_SLIP:
            _fail(
                source,
                where,
                f'temperature 只对 kind = "wall_no_slip" 生效（当前 "{kind_text}"）；'
                "绝热壁请不要写这一行",
            )
        if not temperature > 0.0:
            _fail(source, where, f"temperature 必须 > 0，收到 {temperature!r}")
    return BoundarySpec(name=name, kind=kind, temperature=temperature)


def _parse_boundaries(raw: dict[str, Any], source: Path) -> tuple[BoundarySpec, ...]:
    specs = tuple(
        _parse_boundary_spec(section, name, source)
        for name, section in raw.items()
        if isinstance(section, dict)
    )
    # §13 第 11 条：periodic.pair 必须互指
    by_name = {spec.name: spec for spec in specs}
    for spec in specs:
        if spec.kind is not BoundaryKind.PERIODIC or spec.pair is None:
            continue
        other = by_name.get(spec.pair)
        if other is None:
            _fail(source, f"boundary.{spec.name}", f"pair 指向不存在的 patch {spec.pair!r}")
        if other.kind is not BoundaryKind.PERIODIC or other.pair != spec.name:
            _fail(
                source,
                f"boundary.{spec.name}",
                f"pair 必须互指：{spec.pair!r} 的 pair 是 {other.pair!r}，期望 {spec.name!r}",
            )
    return specs


def _check_local_stepping(scheme: str, raw: dict[str, Any], where: str, source: Path) -> None:
    """隐式下**显式写出** ``local_stepping = false`` 是「配了不生效」，拒绝。

    ``integrate._step_sizes`` 的分支是 ``if implicit or options.local_stepping`` ——
    LU-SGS 恒用逐单元伪时间步长（块对角要按各单元的 Δτ 构造），该开关只影响**显式**路径。
    用户写 ``false`` 是想关掉局部步长、拿时间精度或全局同步步长，实际拿不到。

    该键默认值本来就是 ``false``，所以只拦「显式写了 false」这一种；不写不算错，写 ``true``
    （隐式下冗余但无害）照常接受。

    抽成独立函数是因为内联进 :func:`_parse_time` 会把它的 CCN 顶过 lizard 的 15。
    """
    if scheme != "euler" or "local_stepping" not in raw:
        return
    if _get_bool(raw, "local_stepping", where, source, False):
        return
    _fail(
        source,
        where,
        'scheme = "euler"（隐式 LU-SGS）恒用逐单元伪时间步长，'
        "local_stepping = false 不会生效；要时间精度请改用显式 scheme（rk4 / ssp_rk3）",
    )


def _parse_time(raw: dict[str, Any], source: Path) -> TimeConfig:
    where = "time"
    _reject_unknown(raw, _TIME_KEYS, where, source)
    scheme = _choice(
        _get_str(raw, "scheme", where, source),
        ("euler", "rk4", "ssp_rk3", "dual_time"),
        "scheme",
        where,
        source,
    )
    _require_implemented(scheme, "scheme", where, source)
    cfl = _positive(_get_float(raw, "cfl", where, source), "cfl", where, source)

    t_end = _get_optional_float(raw, "t_end", where, source)
    max_steps = _get_optional_int(raw, "max_steps", where, source)
    if t_end is None and max_steps is None:
        _fail(source, where, "t_end 与 max_steps 至少给一个")
    if t_end is not None:
        _positive(t_end, "t_end", where, source)
    if max_steps is not None and max_steps <= 0:
        _fail(source, where, f"max_steps 必须 > 0，收到 {max_steps}")

    # output_interval 与 [output] every 是同一件事（每 N 步写一帧）。这里只解析，
    # 两者冲突的判定放在 cli 的 _resolve_every —— 它需要同时看到两个段。
    output_interval = _get_optional_int(raw, "output_interval", where, source)
    if output_interval is not None and output_interval <= 0:
        _fail(source, where, f"output_interval 必须 > 0，收到 {output_interval}")

    # 隐式稳定化与 Jacobian 重建间隔：两者只对 scheme = "euler" 生效，显式格式读不到。
    # 这里做**配置层**的范围校验（omega ∈ [1,2)），solver 层只检查 > 0 —— 早期小 CFL
    # 下 ω<1 也能跑，但那是「没有阻尼」，不该出现在算例文件里。
    omega = _get_optional_float(raw, "omega", where, source)
    if omega is not None and not 1.0 <= omega < 2.0:
        _fail(source, where, f"omega 必须在 [1, 2) 内，收到 {omega}")
    jacobian_every = _get_optional_int(raw, "jacobian_every", where, source)
    if jacobian_every is not None and jacobian_every <= 0:
        _fail(source, where, f"jacobian_every 必须 > 0，收到 {jacobian_every}")

    # CFL 爬坡（仅隐式伪时间）。默认 0.01 → 10 / 1000 步；cfl_ramp_steps = 0 关闭。
    ramp_start = _positive(
        _get_float(raw, "cfl_ramp_start", where, source, 0.01), "cfl_ramp_start", where, source
    )
    ramp_end = _positive(
        _get_float(raw, "cfl_ramp_end", where, source, 10.0), "cfl_ramp_end", where, source
    )
    ramp_steps = _get_int(raw, "cfl_ramp_steps", where, source, 1000)
    if ramp_steps < 0:
        _fail(source, where, f"cfl_ramp_steps 必须 >= 0，收到 {ramp_steps}")
    if ramp_end < ramp_start:
        _fail(
            source,
            where,
            f"cfl_ramp_end ({ramp_end}) 不该小于 cfl_ramp_start ({ramp_start})；"
            "要固定 CFL 请设 cfl_ramp_steps = 0",
        )

    _check_local_stepping(scheme, raw, where, source)

    return TimeConfig(
        scheme=scheme,
        cfl=cfl,
        t_end=t_end,
        max_steps=max_steps,
        residual_tol=_positive(
            _get_float(raw, "residual_tol", where, source, 1e-8), "residual_tol", where, source
        ),
        output_interval=output_interval,
        local_stepping=_get_bool(raw, "local_stepping", where, source, False),
        omega=omega,
        jacobian_every=jacobian_every if jacobian_every is not None else 1,
        cfl_ramp_start=ramp_start,
        cfl_ramp_end=ramp_end,
        cfl_ramp_steps=ramp_steps,
    )


def _parse_numerics(raw: dict[str, Any], source: Path) -> NumericsConfig:
    where = "numerics"
    _reject_unknown(raw, _NUMERICS_KEYS, where, source)
    flux = _choice(
        _get_str(raw, "flux", where, source, "hllc"),
        ("roe", "hllc", "hanel", "van_leer"),
        "flux",
        where,
        source,
    )
    _require_implemented(flux, "flux", where, source)
    reconstruction = _choice(
        _get_str(raw, "reconstruction", where, source, "first_order"),
        ("first_order", "muscl"),
        "reconstruction",
        where,
        source,
    )
    _require_implemented(reconstruction, "reconstruction", where, source)
    limiter = _choice(
        _get_str(raw, "limiter", where, source, "minmod"),
        ("minmod", "van_leer", "van_albada"),
        "limiter",
        where,
        source,
    )
    gradient = _choice(
        _get_str(raw, "gradient", where, source, "lsq"),
        ("green_gauss", "lsq"),
        "gradient",
        where,
        source,
    )
    compile_mode = _choice(
        _get_str(raw, "compile", where, source, "off"),
        COMPILE_MODES,
        "compile",
        where,
        source,
    )
    # 方案 F：缺省不读（None = 关闭）；给了就必须是正数。
    max_update = raw.get("max_update_fraction")
    if max_update is not None:
        if isinstance(max_update, bool) or not isinstance(max_update, (int, float)):
            _fail(
                source,
                where,
                f"max_update_fraction 必须是正数，收到 {max_update!r}",
            )
        max_update = float(max_update)
        if not max_update > 0.0:
            _fail(source, where, f"max_update_fraction 必须 > 0，收到 {max_update!r}")
    return NumericsConfig(
        flux=flux,
        reconstruction=reconstruction,
        limiter=limiter,
        gradient=gradient,
        compile=compile_mode,
        max_update_fraction=max_update,
    )


def _parse_output(raw: dict[str, Any], name: str, source: Path) -> OutputConfig:
    where = "output"
    _reject_unknown(raw, _OUTPUT_KEYS, where, source)
    fmt = _choice(
        _get_str(raw, "format", where, source, "vts"),
        ("vts", "vtu", "both"),
        "format",
        where,
        source,
    )
    fields_raw = raw.get("fields", ["rho", "u", "p"])
    if not isinstance(fields_raw, list) or not all(isinstance(f, str) for f in fields_raw):
        _fail(source, where, f"fields 必须是字符串数组，收到 {fields_raw!r}")
    legal_fields = ("rho", "u", "v", "w", "p", "T", "Mach", "E")
    bad = [f for f in fields_raw if f not in legal_fields]
    if bad:
        _fail(source, where, f"fields 含非法项 {bad}；合法项：{list(legal_fields)}")

    every: int | None = None
    every_raw = raw.get("every")
    if every_raw is not None:
        every = _get_int(raw, "every", where, source)
        if every <= 0:
            _fail(source, f"{where}.every", f"every 必须 > 0，收到 {every}")

    dir_text = _get_str(raw, "dir", where, source, f"output/{name}")
    return OutputConfig(
        dir=source.parent / dir_text,
        format=fmt,
        fields=tuple(fields_raw),
        residual_csv=_get_bool(raw, "residual_csv", where, source, True),
        pvd=_get_bool(raw, "pvd", where, source, True),
        every=every,
    )


def _nondimensional_time(config: TimeConfig, scales: ReferenceScales | None) -> TimeConfig:
    """把 ``[time].t_end``（SI 秒）换算成求解器口径 ``t* = t / t_ref``。

    与 ``[initial]`` / ``[boundary.*]`` 同一口径（CASE_FORMAT §5.2）：给了
    ``[freestream]`` 就按秒读入，没有则数值本身就是 ``t*``。``max_steps`` 不是时间，
    原样透传。
    """
    if scales is None or config.t_end is None:
        return config
    return replace(config, t_end=scales.to_nondimensional_time(config.t_end))


def load_case(path: str | Path) -> Case:
    """读取并校验算例文件。

    Args:
        path: TOML 文件路径。

    Returns:
        校验通过的 :class:`Case`。

    Raises:
        CaseError: 文件不存在、语法错误、未知键、缺键、枚举非法、取值越界，
            或使用了 M1 尚未实现的能力。
    """
    source = Path(path)
    if not source.is_file():
        raise CaseError(f"{source}: 算例文件不存在")
    try:
        raw = tomllib.loads(source.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise CaseError(f"{source}: TOML 解析失败：{exc}") from exc
    except UnicodeDecodeError as exc:
        raise CaseError(f"{source}: 文件不是合法 UTF-8：{exc}") from exc

    _reject_unknown(raw, _TOP_KEYS, "顶层", source)

    version = _get_int(raw, "schema_version", "顶层", source)
    if version != _SCHEMA_VERSION:
        _fail(
            source,
            "顶层",
            f"schema_version 必须是 {_SCHEMA_VERSION}，收到 {version}",
        )
    if "restart" in raw:
        _fail(source, "restart", "M1 尚未实现续算")

    name = _get_str(raw, "name", "顶层", source, source.stem)

    def section(key: str) -> dict[str, Any]:
        value = raw.get(key, {})
        if not isinstance(value, dict):
            _fail(source, key, f"{key} 必须是表（[table]），收到 {type(value).__name__}")
        return value

    time_config = _parse_time(section("time"), source)
    numerics_raw = section("numerics")
    numerics = _parse_numerics(numerics_raw, source)
    mesh_config = _parse_mesh(section("mesh"), source)
    physics_config = _parse_physics(section("physics"), source)
    freestream = _parse_freestream(section("freestream"), source) if "freestream" in raw else None
    # MUSCL 的单调性保证只在 SSP 时间推进下成立：经典 RK4 非 SSP，会在下一步
    # 引入新极值，把限制器压住的振荡放回来。在配置层拦住，而不是等结果看着不对。
    if numerics.reconstruction == "muscl" and time_config.scheme != "ssp_rk3":
        _fail(
            source,
            "numerics",
            "reconstruction = 'muscl' 必须配 scheme = 'ssp_rk3'"
            f"（当前 {time_config.scheme!r}）：经典 RK4 非 SSP，会破坏限制器的单调性",
        )
    # gradient 只影响非结构网格（结构化走逐轴差分）。显式给了却不会生效，按本仓的
    # 一贯做法直接拒绝，而不是让用户以为「换了梯度算子」。
    if "gradient" in numerics_raw and mesh_config.kind == "structured":
        _fail(
            source,
            "numerics",
            f"gradient = {numerics.gradient!r} 只对非结构网格生效；"
            '结构化网格走逐轴差分（[mesh] kind = "structured"）。'
            "要么删掉这一行，要么改用文件网格",
        )

    _check_viscous_fields(physics_config, section("physics"), freestream, source)

    scales = _build_scales(freestream, physics_config, source)
    # [time].t_end 与 [initial] / [boundary.*] 同一口径：给了 [freestream] 就按秒读入，
    # 这里换算成 t*；没有 [freestream] 时数值本身就是 t*（CASE_FORMAT §5.2）。
    time_config = _nondimensional_time(time_config, scales)

    return Case(
        name=name,
        source=source,
        compute=_parse_compute(section("compute"), source),
        mesh=mesh_config,
        physics=physics_config,
        initial=_parse_initial(section("initial"), source),
        boundaries=_parse_boundaries(section("boundary"), source),
        time=time_config,
        numerics=numerics,
        output=_parse_output(section("output"), name, source),
        freestream=freestream,
        scales=scales,
    )
