"""数值通量（无量纲）。

每个通量实现是**纯函数**、签名一致，可脱离完整求解流程单点验证
（AGENTS.md §2.3：纯函数优先）。

当前实现：

- :func:`hllc_flux` —— HLLC（Toro），两支声波 + 接触波；
- :func:`roe_flux` —— Roe 通量差分分裂 + Harten 熵修正。

两者共享 :mod:`pycfd.solver.flux._core` 里的状态派生与 HLLE 正性兜底。
MUSCL 重构与限制器在调用方（``solver/time/integrate.py``），通量只看两个状态。
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from pycfd.solver.flux.hllc import hllc_flux
from pycfd.solver.flux.roe import roe_flux
from pycfd.solver.flux.van_leer import van_leer_flux

#: 通量函数签名：``(q_left, q_right, normal, area, *, gamma) -> (n_faces, 5)``。
#:
#: 这里用 ``Callable[..., Tensor]`` 而不是 ``Protocol``，是因为 :func:`roe_flux` 还多一个
#: 带默认值的 ``entropy_fix``，写成固定签名会让实现「不满足协议」。若将来要换
#: ``Protocol``，需先决定 ``entropy_fix`` 是否进公共接口。
FluxFn = Callable[..., torch.Tensor]

#: 名字 → 实现。``case/parse.py`` 的 ``_IMPLEMENTED["numerics.flux"]`` 与此同步，
#: 但**这里才是唯一可执行的真源**：注册表里有名字才算真能用。
FLUX_SCHEMES: dict[str, FluxFn] = {
    "hllc": hllc_flux,
    "roe": roe_flux,
    "van_leer": van_leer_flux,
}

#: 默认通量。``assemble`` 的默认值与之一致，保证既有行为逐位不变。
DEFAULT_FLUX = "hllc"


def resolve_flux(name: str) -> FluxFn:
    """按名字取通量实现。

    **未知名字直接报错，绝不回退到默认格式。** 配置里写了某种格式却静默走另一种，
    是最难查的一类问题：结果看着完全正常，只是不是你以为的那个格式算出来的。
    """
    try:
        return FLUX_SCHEMES[name]
    except KeyError:
        raise ValueError(f"未知的通量格式 {name!r}；已实现：{sorted(FLUX_SCHEMES)}") from None


__all__ = ["DEFAULT_FLUX", "FLUX_SCHEMES", "FluxFn", "hllc_flux", "resolve_flux", "roe_flux"]
