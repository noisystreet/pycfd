"""可选加速：给热路径包 ``torch.compile``（``[numerics] compile = "all"``）。

实测（平板细网格、399,168 单元、f32/cuda、cfl 0.9）：每步 145 ms → **42 ms**，
编译本身约 2 s，跑 200 步以上即回本。详见 ``CHANGELOG`` 的 ``[Unreleased]``。

## 为什么必须做三件"多余"的事

1. **别名替换**。``solver/operator.py`` 里是 ``from ...assemble import assemble``，
   只把 ``assemble.assemble`` 换掉影响不到已经绑定的那个名字。所以安装时扫
   ``sys.modules``，把所有持有原函数引用的模块属性一起换。
2. **类方法的描述符绑定**。``setattr(IdealGas, "primitive", torch.compile(...))``
   会坏掉 —— 包装对象没有 ``__get__``，``self.primitive(q)`` 不会把 ``self`` 绑进去，
   报错是 ``missing 1 required positional argument``。用 :class:`_CompiledMethod` 补回。
3. **粒度是"要么全上、要么不上"**。单编 ``eos`` 反而更慢（151 vs 145 ms/步）：
   一次 D2H 读回加三个小 kernel 被拆进独立 graph，只多了调度开销。三个目标
   一起编时有**协同效应**（单编 1.63× / 1.39× / 0.96×，合起来 3.45×），
   因为跨函数融合只在同一个 graph 里发生。所以只暴露 ``off`` / ``all``。

## 数值影响

语义不变，但**不再逐位可复现**：融合改变了浮点运算顺序，``index_add_`` 在 GPU 上
本来就是原子加。实测 100 步后 ``T_wall`` 差 0.06%。ADR 0004 的逐位基线是在 CPU 上
跑的，不受影响；但不要把 ``compile = "all"`` 用于逐位回归。
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable
from contextlib import suppress
from typing import cast

import torch

#: 被编译对象的类型。``torch.compile`` 的返回类型在存根里是 ``partially-unknown``，
#: 显式标成可调用对象，既准确也让 basedpyright 闭嘴。
_Compiled = Callable[..., object]

#: 目标名 → [(模块路径, 属性名)]；属性名含 ``.`` 表示类方法。
_TARGETS: dict[str, tuple[tuple[str, str], ...]] = {
    "eos": (
        ("pycfd.solver.eos", "IdealGas.primitive"),
        ("pycfd.solver.eos", "IdealGas.conserved_from_primitive"),
        ("pycfd.solver.eos", "IdealGas.pressure"),
    ),
    "viscous": (
        ("pycfd.solver.viscous", "ViscousOperator.fluxes"),
        ("pycfd.solver.viscous", "viscous_flux"),
    ),
    "assemble": (("pycfd.solver.assemble", "assemble"),),
}

#: ``[numerics] compile`` 的合法取值。只有 ``all`` 值得用（见模块文档第 3 条）。
COMPILE_MODES: tuple[str, ...] = ("off", "all")

#: 编译目标集合；``COMPILE_MODES`` 里的名字映射到这里。
_MODE_TARGETS: dict[str, tuple[str, ...]] = {"all": ("eos", "viscous", "assemble")}


class _CompiledMethod:
    """让 ``torch.compile`` 包的类方法仍然具备描述符绑定语义（见模块文档第 2 条）。"""

    def __init__(self, name: str, compiled: _Compiled) -> None:
        self._name = name
        self._compiled = compiled

    def __get__(self, obj: object, objtype: type | None = None) -> object:
        if obj is None:
            return self
        return types.MethodType(self._compiled, obj)


def _resolve(module_path: str, dotted: str) -> tuple[object, str, _Compiled]:
    """返回 ``(宿主对象, 末段属性名, 原值)``；``dotted`` 可带类名。"""
    module: object = __import__(module_path, fromlist=["_"])
    host: object = module
    parts = dotted.split(".")
    for part in parts[:-1]:
        host = getattr(host, part)
    return host, parts[-1], cast(_Compiled, getattr(host, parts[-1]))


def _replace_aliases(original: object, compiled: _Compiled) -> int:
    """把所有 ``from ... import original`` 的别名一并替换，返回替换处数。"""
    replaced = 0
    for module in list(sys.modules.values()):
        raw = getattr(module, "__dict__", None)
        if not isinstance(raw, dict):
            continue
        namespace = cast("dict[str, object]", raw)
        for name, value in list(namespace.items()):
            if value is original:
                setattr(module, name, compiled)
                replaced += 1
    return replaced


def _compile(fn: _Compiled) -> _Compiled:
    """``torch.compile`` 的存根返回类型是 partially-unknown，这里收敛成 :data:`_Compiled`。"""
    # torch.compile 的存根返回类型是 partially-unknown，与项目 basedpyright 配置冲突；
    # 显式收敛到 _Compiled（运行时行为不受影响）。
    compiled: _Compiled = torch.compile(fn)  # pyright: ignore[reportUnknownMemberType]
    return compiled


def install(mode: str) -> tuple[str, ...]:
    """按 ``mode`` 安装 ``torch.compile``，返回实际装上的 ``模块.属性`` 列表。

    Args:
        mode: ``"off"``（不装，返回空元组）或 ``"all"``。

    Returns:
        安装成功的 ``"<模块路径>.<属性>"`` 元组，供调用方打印。

    Note:
        ``torch.compile`` 是**惰性**的：这里只换绑定，真正编译发生在第一次调用。
        所以调用方若在计时，必须把首次调用单独计时，否则会量到几十秒编译时间。
    """
    if mode == "off":
        return ()
    if mode not in _MODE_TARGETS:
        raise ValueError(f"未知的 compile 模式 {mode!r}；可选 {COMPILE_MODES}")

    installed: list[str] = []
    for name in _MODE_TARGETS[mode]:
        for module_path, dotted in _TARGETS[name]:
            host, attr, original = _resolve(module_path, dotted)
            if getattr(original, "_pycfd_compiled", False):
                continue
            compiled = _compile(original)
            if isinstance(host, type):
                setattr(host, attr, _CompiledMethod(attr, compiled))
            else:
                setattr(host, attr, compiled)
                _replace_aliases(original, compiled)
            # 包装对象可能不可写：失去幂等标记不影响正确性，只影响重复安装时省不省事。
            with suppress(AttributeError, TypeError):
                compiled._pycfd_compiled = True  # type: ignore[attr-defined]
            installed.append(f"{module_path}.{dotted}")
    return tuple(installed)
