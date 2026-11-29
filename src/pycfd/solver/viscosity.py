"""Sutherland 粘性模型（无量纲）。

有量纲形式（空气常用，``S = 110.4 K``）：

.. math::

    \\mu(T) = \\mu_{\\text{suth}}
             \\Big(\\frac{T}{T_{\\text{suth}}}\\Big)^{3/2}
             \\frac{T_{\\text{suth}} + S}{T + S}

## 无量纲化：只剩一个参数

按 [ADR 0003](../../../docs/adr/0003-nondimensional-formulation.md)，参考量取
``U_ref = a_∞ = √(γ R T_∞)``、``T_ref = T_∞``、``L_ref ≡ 1``，且由前两者与
``R̂ = 1/γ`` 的自洽要求，``T_ref`` **只能是** ``T_∞``（否则 ``R̂ = R T_ref/U_ref²``
不再是 ``1/γ``，``T̂_∞ = 1`` 这个归一化前提失效）。

代入 ``T = T_ref · T̂``、``μ_ref = μ(T_ref)``、``μ̂ = μ/μ_ref``：

.. math::

    \\hat\\mu(\\hat T) = \\hat T^{3/2} \\cdot \\frac{1 + S^{*}}{\\hat T + S^{*}},
    \\qquad S^{*} = \\frac{S}{T_{\\text{ref}}}

三条推论，都写成了测试：

1. **``μ̂(T̂=1) = 1``** —— 来流粘度归一化为 1，与 ``ρ̂_∞ = T̂_∞ = 1`` 同级自洽。
2. **``μ_suth`` 被完全吸收** —— 归一化后只依赖 ``S*``，所以「在哪个温度定义 μ_suth」
   不影响 ``μ̂`` 的形状。这也是为什么算例不需要填 Pa·s。
3. **``S*`` 随来流温度反向变化**：``T_∞ = 200 / 300 / 1000 K`` 时 ``S* = 0.552 / 0.368 /
   0.110``；``300 K`` 下 ``μ̂`` 从 ``T̂ = 0.5`` 到 ``2`` 变化 **2.9 倍** —— 这就是取常数
   粘度会在温差大的算例里失真的量级。

## 陷阱

- ``S^{*}`` 的分母是 ``T_ref``（= ``T_∞``），**不是** ``T_suth``。写成 ``S/T_suth`` 会让
  ``μ̂(1) ≠ 1``，而单测能立刻抓到。
- ``T̂ ≤ 0`` 时 ``T̂^{3/2}`` 对负数是 nan，必须显式拒绝而不是 clamp：负温度意味着负的
  ``p`` 或 ``ρ``，那更早就该被 ``cfl_dt`` 的正性检查拦住（本模块 fail fast 与之同风格）。
- 适用范围约 200–2000 K。``T̂ → 0`` 时 ``μ̂ → 0``（粘性消失，数值上安全但物理存疑）；
  高温段 3/2 幂律会过估。超出范围应当报警而不是静默外推 —— 目前未实现该告警。

## 与 Re 的关系（二选一，不能同时给）

``reynolds`` 本身就固定了 ``μ_ref``：``μ_ref = ρ_∞ a_∞ L_ref / Re``（``L_ref ≡ 1``）。
而 Sutherland 又给出 ``μ_ref = μ(T_∞)``。两者必须相等，所以**给 Re 等价于反推
μ_suth**；由于 ``μ̂`` 与 ``μ_suth`` 无关，配置上只需 ``Re + S + T_ref`` 三项即可自洽。
同时给 Re 与「Pa·s 的 μ」是超定，会静默二选一 —— 那正是本仓反对的「配了不生效」。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

#: 空气的 Sutherland 常数，单位 K。CASE_FORMAT 里 ``[physics].sutherland`` 的默认值。
SUTHERLAND_AIR = 110.4

#: Sutherland 模型的适用温度区间（K）。超出时物理保真度下降，但不会让数值失效。
SUTHERLAND_RANGE_K = (200.0, 2000.0)


@dataclass(frozen=True, slots=True)
class Sutherland:
    """无量纲 Sutherland 粘度模型。

    Attributes:
        sutherland_ratio: 无量纲 Sutherland 常数 ``S* = S_dim / T_ref``，须 ``> 0``。

    Note:
        只持有 ``S*`` 而不持有 ``μ_suth``：归一化把后者消掉了（见模块文档）。所以这个
        对象**不含任何有量纲量**，可以直接进 ``solver/`` 的数值路径。
    """

    sutherland_ratio: float

    def __post_init__(self) -> None:
        if not self.sutherland_ratio > 0.0:
            raise ValueError(
                f"Sutherland 常数 S* 必须 > 0，收到 {self.sutherland_ratio!r}。"
                "S* = S_dim / T_ref，检查 [physics].sutherland 与来流温度是否都为正"
            )

    @classmethod
    def from_dimensions(cls, sutherland: float, temperature_ref: float) -> Sutherland:
        """由有量纲的 ``(S, T_ref)`` 构造 —— **无量纲化就发生在这里**。

        Args:
            sutherland: 有量纲 Sutherland 常数，单位 K（空气 ``110.4``）。
            temperature_ref: 参考温度 ``T_ref = T_∞``，单位 K。

        Returns:
            ``S* = sutherland / temperature_ref`` 的模型。

        Raises:
            ValueError: 任一参数非正 / 非有限。
        """
        if not (sutherland > 0.0 and temperature_ref > 0.0):
            raise ValueError(
                f"sutherland 与 temperature_ref 都必须为正，收到 ({sutherland!r}, "
                f"{temperature_ref!r})"
            )
        return cls(sutherland_ratio=sutherland / temperature_ref)

    def __call__(self, temperature: torch.Tensor) -> torch.Tensor:
        """无量纲粘度 ``μ̂(T̂)``，与输入同 dtype/device。

        Args:
            temperature: 无量纲温度 ``T̂ = T/T_ref``，任何形状。

        Returns:
            ``μ̂ = T̂^{3/2}(1+S*)/(T̂+S*)``。

        Raises:
            ValueError: 存在非正温度（``T̂^{3/2}`` 对负数是 nan）。
        """
        if temperature.numel() and bool((temperature <= 0.0).any()):
            flat = int(torch.argmin(temperature).item())
            value = float(temperature.flatten()[flat].item())
            raise ValueError(
                f"无量纲温度必须为正：最差索引 {flat} 的 T̂ = {value:.6e}。"
                "负温度意味着负的 p 或 ρ，应由更新后的正性检查先拦住；"
                "Sutherland 不在这里 clamp"
            )
        ratio = 1.0 + self.sutherland_ratio
        return temperature.pow(1.5) * ratio / (temperature + self.sutherland_ratio)
