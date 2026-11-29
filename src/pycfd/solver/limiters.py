"""斜率限制器（Toro ch. 13）。

约定：``limiter(back, fwd)`` 返回**受限的中心差分斜率**，其中

- ``back = u_i - u_{i-1]``（后向差）
- ``fwd  = u_{i+1} - u_i``（前向差）

它不含面偏移因子 ``0.5``，由调用方在重构面值时乘。三个限制器在 ``back == fwd``
（局部线性）时都返回 ``back``，即无限制时退化为中心差分 —— 这是替换一阶格式时
「格式正确就应当一致」的自检依据。

全部为向量化纯函数：``solver/`` 内禁止逐单元 Python 循环（AGENTS §2.3）。

选择说明：

- ``minmod``：最耗散，但绝不产生新极值。带强激波的算例首选。
- ``van_leer``：对光滑区更不耗散，间断处仍严格 TVD。
- ``van_albada``：光滑区最锐利，但在某些情形下弱 TVD 性需实测确认。

三个都是 TVD 的，区别在光滑区的压缩程度。
"""

from __future__ import annotations

from collections.abc import Callable

import torch

#: 限制器函数签名：两个同形张量 → 受限斜率。
LimiterFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def minmod(back: torch.Tensor, fwd: torch.Tensor) -> torch.Tensor:
    """同号取幅值较小者，异号取 0。

    .. math:: \\mathrm{minmod}(a,b)
        = \\tfrac12\\big(\\mathrm{sgn}(a)+\\mathrm{sgn}(b)\\big)\\min(|a|,|b|)

    ``a`` 与 ``b`` 异号（局部极值）时返回 0，于是该处退化为一阶 —— 这正是
    限制器防过冲的机制。
    """
    return 0.5 * (torch.sign(back) + torch.sign(fwd)) * torch.minimum(back.abs(), fwd.abs())


def van_leer(back: torch.Tensor, fwd: torch.Tensor) -> torch.Tensor:
    """``2ab/(a+b)``，异号取 0。

    同号时 ``a+b`` 必不为零，无需额外保护；异号时用 ``where`` 直接置 0，避免
    在 ``a = -b`` 处除零。
    """
    positive = back * fwd > 0.0
    safe = torch.where(positive, back + fwd, torch.ones_like(back))
    return torch.where(positive, 2.0 * back * fwd / safe, torch.zeros_like(back))


def van_albada(back: torch.Tensor, fwd: torch.Tensor) -> torch.Tensor:
    """``ab(a+b)/(a²+b²)``，异号取 0。

    分母 ``a²+b²`` 只在 ``a=b=0`` 时为零，此时用 ``where`` 保护（并返回 0）。
    """
    positive = back * fwd > 0.0
    denominator = back * back + fwd * fwd
    safe = torch.where(positive & (denominator > 0.0), denominator, torch.ones_like(back))
    return torch.where(positive, back * fwd * (back + fwd) / safe, torch.zeros_like(back))


#: 名字 → 限制器。与 ``CASE_FORMAT`` §9 的 ``limiter`` 枚举一致。
LIMITERS: dict[str, LimiterFn] = {
    "minmod": minmod,
    "van_leer": van_leer,
    "van_albada": van_albada,
}


def resolve_limiter(name: str) -> LimiterFn:
    """按名字取限制器。

    **未知名字直接报错，不回退**：静默回退到 minmod 会让「换了限制器但结果没变」
    看起来像「这个限制器没用」，而实际是配置没生效。
    """
    try:
        return LIMITERS[name]
    except KeyError:
        raise ValueError(f"未知的限制器 {name!r}；已实现：{sorted(LIMITERS)}") from None
