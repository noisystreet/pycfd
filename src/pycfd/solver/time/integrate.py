"""显式时间积分循环（无量纲）。

把 :func:`pycfd.solver.time.rk4.rk4_step` 与 :func:`pycfd.solver.time.cfl.cfl_dt`
串成「推进到 ``t_end``」。

本模块**不认识算例配置**：参数由调用方从 `Case` 取出后传入，``solver/`` 不反向
依赖 ``case/``（AGENTS §2.1）。这也是为什么参数打包成 :class:`IntegrateOptions`
而不是直接摊开 —— 五个标量平铺会撞上函数参数个数上限。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.state import Conserved, Residual
from pycfd.solver.time.cfl import SCHEME_MAX_CFL, cfl_dt
from pycfd.solver.time.rk4 import rk4_step
from pycfd.solver.time.ssp_rk3 import ssp_rk3_step

#: 单步推进函数的统一签名：``(状态, 面拓扑, *, gamma, dt) -> (新状态, 起始残差)``。
_Stepper = Callable[..., "tuple[Conserved, Residual]"]


@dataclass(frozen=True, slots=True)
class IntegrateOptions:
    """推进参数。

    Attributes:
        residual_tol: 相对残差判据。``None`` 表示不按残差提前退出，只按时间/步数。
    """

    gamma: float
    cfl: float
    t_end: float
    max_steps: int | None = None
    residual_tol: float | None = None
    #: 时间推进格式。默认 rk4；带强间断的算例（Sod 等）应显式给 ssp_rk3 ——
    #: 它保持单调性，为将来上 MUSCL 限制器做准备。
    scheme: str = "rk4"


@dataclass(frozen=True, slots=True)
class IntegrationReport:
    """推进结果摘要。

    Attributes:
        residual_rms: 最后一步起始残差的 RMS（``sqrt(mean(dU/dt^2))``）。
        relative_residual: ``residual_rms`` 与本步序列首步 RMS 之比；
            首步为 0 时记 0.0（均匀场没有可比较的相对量）。
    """

    steps: int
    time: float
    residual_rms: float
    relative_residual: float
    converged: bool
    #: 每步的 ``(t, 残差 RMS)``，供 `postprocess/` 画残差曲线。
    #: 用 tuple 而非 list：报告本身是 frozen 容器，内部不该留可变对象。
    history: tuple[tuple[float, float], ...] = ()


def _rms(tensor: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(tensor * tensor)))


def _resolve_stepper(scheme: str) -> _Stepper:
    """按名字取单步推进函数。

    **未知名字直接报错，绝不回退到默认格式。** 配置里写了某种格式却静默走另一种，
    是最难查的一类问题：结果看着完全正常，只是不是你以为的那个格式算出来的。
    """
    steppers: dict[str, _Stepper] = {"rk4": rk4_step, "ssp_rk3": ssp_rk3_step}
    try:
        return steppers[scheme]
    except KeyError:
        raise ValueError(f"未知的时间格式 {scheme!r}；已实现：{sorted(steppers)}") from None


def integrate(
    conserved: Conserved,
    faces: Faces,
    options: IntegrateOptions,
) -> tuple[Conserved, IntegrationReport]:
    """推进到 ``options.t_end``。

    Args:
        conserved: 初始守恒量。
        faces: 面拓扑。
        options: 推进参数。

    Returns:
        ``(末态, 报告)``。

    Note:
        循环用 ``remaining = t_end - t`` 而非 ``t < t_end`` 收尾：浮点累加会让
        ``t`` 略小于 ``t_end`` 而永不退出。末步的 ``dt`` 被夹到 ``remaining``，
        因此不会越过终点。
    """
    stepper = _resolve_stepper(options.scheme)
    max_cfl = SCHEME_MAX_CFL[options.scheme]

    state = conserved
    t = 0.0
    steps = 0
    first_rms: float | None = None
    current_rms = 0.0
    converged = False
    records: list[tuple[float, float]] = []

    while True:
        remaining = options.t_end - t
        if remaining <= 0.0:
            break
        if options.max_steps is not None and steps >= options.max_steps:
            break

        dt = min(
            cfl_dt(state, faces, gamma=options.gamma, cfl=options.cfl, max_cfl=max_cfl),
            remaining,
        )
        if dt <= 0.0:
            break

        state, residual = stepper(state, faces, gamma=options.gamma, dt=dt)
        t += dt
        steps += 1
        current_rms = _rms(residual.dudt)
        records.append((t, current_rms))

        if first_rms is None:
            first_rms = current_rms
        if (
            options.residual_tol is not None
            and first_rms > 0.0
            and current_rms / first_rms < options.residual_tol
        ):
            converged = True
            break

    relative = 0.0 if not first_rms else current_rms / first_rms
    return state, IntegrationReport(
        steps=steps,
        time=t,
        residual_rms=current_rms,
        relative_residual=relative,
        converged=converged,
        history=tuple(records),
    )
