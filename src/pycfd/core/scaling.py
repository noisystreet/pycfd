"""无量纲化参考量（[ADR 0003](../../docs/adr/0003-nondimensional-formulation.md)）。

求解器内部一律无量纲，有量纲只出现在 `case/`（输入）与 `postprocess/`（输出）
两个边界。本模块只做**标量**换算 —— 算例里的物理量都是标量，张量还原用标量乘即可。

参考量由 `[freestream]` 推出（CASE_FORMAT §5.2）：

============= ================================================
``L_ref``     恒为 1
``U_ref``     来流声速 ``a_inf = sqrt(gamma * R * T_inf)``
``T_ref``     ``T_inf``
``rho_ref``   ``rho_inf = p_inf / (R * T_inf)``
``p_ref``     ``rho_ref * U_ref^2 = gamma * p_inf``
``t_ref``     ``L_ref / U_ref``
============= ================================================

无量纲气体常数取 ``R* = R * T_ref / U_ref^2 = 1 / gamma``，使 ``rho* = p* / (R* T*)``
与来流状态 ``rho* = 1``、``T* = 1``、``p* = 1/gamma`` 自洽。ADR §2.2 记录了这一取值
与 `asimu` 源码（互为倒数）的差异。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: 参考长度恒为 1（ADR §2.1：长度尺度由坐标自己承担，不由算例给）。
REFERENCE_LENGTH: float = 1.0


@dataclass(frozen=True, slots=True)
class ReferenceScales:
    """无量纲化参考量。

    Attributes:
        velocity: ``U_ref``，来流声速。
        temperature: ``T_ref``，来流静温。
        density: ``rho_ref``，来流密度。
        gamma: 比热比，用于推导无量纲气体常数。
        gas_constant: **有量纲**气体常数 ``R``，仅供还原使用；求解内部用 ``R*``。
        length: ``L_ref``，恒为 1。保留为字段是为了让换算公式形状统一。

    Note:
        ``[freestream]`` 里的 ``mach`` **不参与**参考量推导 —— 参考量只依赖压力、温度、
        物性。``mach`` 用于算来流速度 ``u_inf = mach * a_inf``，属初场/边界条件的范畴。

    Raises:
        ValueError: 任一字段非有限或不在合法范围（见 :meth:`from_freestream`）。
    """

    velocity: float
    temperature: float
    density: float
    gamma: float
    gas_constant: float
    length: float = REFERENCE_LENGTH

    def __post_init__(self) -> None:
        if not self.velocity > 0.0:
            raise ValueError(f"U_ref 必须为正，收到 {self.velocity!r}")
        if not self.temperature > 0.0:
            raise ValueError(f"T_ref 必须为正，收到 {self.temperature!r}")
        if not self.density > 0.0:
            raise ValueError(f"rho_ref 必须为正，收到 {self.density!r}")
        if not self.gamma > 1.0:
            raise ValueError(f"gamma 必须 > 1，收到 {self.gamma!r}")
        if not self.gas_constant > 0.0:
            raise ValueError(f"气体常数必须为正，收到 {self.gas_constant!r}")
        if not self.length > 0.0:
            raise ValueError(f"L_ref 必须为正，收到 {self.length!r}")

    @classmethod
    def from_freestream(
        cls,
        *,
        pressure: float,
        temperature: float,
        gamma: float,
        gas_constant: float,
    ) -> ReferenceScales:
        """由 `[freestream]` 的静参数与物性构造参考量。

        Args:
            pressure: 来流静压 ``p_inf``，Pa。
            temperature: 来流静温 ``T_inf``，K。
            gamma: 比热比，须 ``> 1``。
            gas_constant: 有量纲气体常数 ``R``，J/(kg·K)。

        Returns:
            参考量。``p_ref = gamma * p_inf``、``t_ref = 1 / U_ref``。

        Raises:
            ValueError: 温度/压力/气体常数非正，或 ``gamma <= 1``。
        """
        if not temperature > 0.0:
            raise ValueError(f"来流温度必须为正，收到 {temperature!r}")
        if not pressure > 0.0:
            raise ValueError(f"来流压力必须为正，收到 {pressure!r}")
        if not gas_constant > 0.0:
            raise ValueError(f"气体常数必须为正，收到 {gas_constant!r}")
        if not gamma > 1.0:
            raise ValueError(f"gamma 必须 > 1，收到 {gamma!r}")

        sound_speed = math.sqrt(gamma * gas_constant * temperature)
        density = pressure / (gas_constant * temperature)
        return cls(
            velocity=sound_speed,
            temperature=temperature,
            density=density,
            gamma=gamma,
            gas_constant=gas_constant,
        )

    @property
    def pressure(self) -> float:
        """``p_ref = rho_ref * U_ref^2 = gamma * p_inf``。"""
        return self.density * self.velocity * self.velocity

    @property
    def time(self) -> float:
        """``t_ref = L_ref / U_ref``。"""
        return self.length / self.velocity

    @property
    def energy_density(self) -> float:
        """能量密度参考与压力同量纲（``E / (rho_ref U_ref^2)``）。"""
        return self.pressure

    @property
    def nondimensional_gas_constant(self) -> float:
        """``R* = R * T_ref / U_ref^2``，恒等于 ``1 / gamma``。

        等于 ``1/gamma`` 不是巧合：``U_ref^2 = gamma R T_inf = gamma R T_ref``。
        求解器用它构造无量纲 EOS，见 ADR §2.2。
        """
        return self.gas_constant * self.temperature / (self.velocity * self.velocity)

    def to_nondimensional_pressure(self, value: float) -> float:
        """``p* = p / p_ref``。"""
        return value / self.pressure

    def to_dimensional_pressure(self, value: float) -> float:
        """``p = p* * p_ref``。"""
        return value * self.pressure

    def to_nondimensional_density(self, value: float) -> float:
        """``rho* = rho / rho_ref``。"""
        return value / self.density

    def to_dimensional_density(self, value: float) -> float:
        """``rho = rho* * rho_ref``。"""
        return value * self.density

    def to_nondimensional_velocity(self, value: float) -> float:
        """``u* = u / U_ref``。"""
        return value / self.velocity

    def to_dimensional_velocity(self, value: float) -> float:
        """``u = u* * U_ref``。"""
        return value * self.velocity

    def to_nondimensional_time(self, value: float) -> float:
        """``t* = t / t_ref``。"""
        return value / self.time

    def to_dimensional_time(self, value: float) -> float:
        """``t = t* * t_ref``。"""
        return value * self.time

    def to_nondimensional_temperature(self, value: float) -> float:
        """``T* = T / T_ref``。"""
        return value / self.temperature

    def to_dimensional_temperature(self, value: float) -> float:
        """``T = T* * T_ref``。"""
        return value * self.temperature

    def to_nondimensional_energy(self, value: float) -> float:
        """``E* = E / p_ref``（能量密度与压力同量纲）。"""
        return value / self.energy_density

    def to_dimensional_energy(self, value: float) -> float:
        """``E = E* * p_ref``。"""
        return value * self.energy_density

    @property
    def mass_flux_scale(self) -> float:
        """质量通量 ``rho*u_n`` 的还原尺度 ``rho_ref * U_ref``。"""
        return self.density * self.velocity

    @property
    def momentum_flux_scale(self) -> float:
        """动量通量 ``rho*u_n*u + p*n`` 的还原尺度 ``rho_ref * U_ref^2 = p_ref``。"""
        return self.pressure

    @property
    def energy_flux_scale(self) -> float:
        """能量通量 ``(E+p)*u_n`` 的还原尺度 ``rho_ref * U_ref^3``。"""
        return self.density * self.velocity * self.velocity * self.velocity

    @property
    def flux_scales(self) -> tuple[float, float, float]:
        """``(质量, 动量, 能量)`` 三个通量还原尺度。

        **三者互不相等，不能统一乘 ``p_ref``**。原因是 ``q`` 的分量本来就按不同
        参考量归一（``rho`` 除 ``rho_ref``、动量除 ``rho_ref U_ref``、``E`` 除 ``p_ref``），
        乘上无量纲速度后各自继承不同的尺度。还原通量/残差时必须逐分量取对应值。
        """
        return (self.mass_flux_scale, self.momentum_flux_scale, self.energy_flux_scale)

    @property
    def residual_scales(self) -> tuple[float, float, float]:
        """``(质量, 动量, 能量)`` 三个残差 ``dU/dt`` 的还原尺度。

        等于通量尺度除以 ``L_ref``：由 ``dU/dt = -(1/V)∮F·n dA`` 可知
        ``[U]/t = [F]·L^2/L^3 = [F]/L``。
        """
        return (
            self.mass_flux_scale / self.length,
            self.momentum_flux_scale / self.length,
            self.energy_flux_scale / self.length,
        )

    def summary(self) -> str:
        """人类可读的参考量摘要，供 `case/` 在日志中打印。

        ADR §3.2 要求打印完整参考量：参考量由物性推出，改动 `[freestream]` 会隐式
        改变所有无量纲参数的解释，不打日志就无法核对。
        """
        return (
            f"参考量: L_ref={self.length:.6g} U_ref={self.velocity:.6g} "
            f"T_ref={self.temperature:.6g} rho_ref={self.density:.6g} "
            f"p_ref={self.pressure:.6g} t_ref={self.time:.6g} "
            f"R*={self.nondimensional_gas_constant:.6g}"
        )
