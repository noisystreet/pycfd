"""Sod 激波管精确解（Toro, *Riemann Solvers and Numerical Methods*, ch. 4）。

只用于测试。把数值解与解析解比对，是判断「通量 + 装配 + 时间推进」三者能否
协同工作的端到端证据 —— 单看残差为零只能证明格式自洽，不能证明它解对了方程。

**不放进 `src/`**：它不是产品能力，而且这个解析解只对这一组初始条件成立。

函数返回 ``(rho, u, p)``。
"""

from __future__ import annotations

import math

State = tuple[float, float, float]

GAMMA: float = 1.4
LEFT: State = (1.0, 0.0, 1.0)
RIGHT: State = (0.125, 0.0, 0.1)
SPLIT: float = 0.5


def _sound_speed(rho: float, p: float, gamma: float) -> float:
    return math.sqrt(gamma * p / rho)


def _f(p: float, rho_k: float, p_k: float, c_k: float, gamma: float) -> float:
    """压力函数 ``f(p)``（Toro 式 4.6 / 4.7）。"""
    if p > p_k:
        a = 2.0 / ((gamma + 1.0) * rho_k)
        b = (gamma - 1.0) / (gamma + 1.0) * p_k
        return (p - p_k) * math.sqrt(a / (p + b))
    ratio = p / p_k
    return 2.0 * c_k / (gamma - 1.0) * (ratio ** ((gamma - 1.0) / (2.0 * gamma)) - 1.0)


def _df_dp(p: float, rho_k: float, p_k: float, c_k: float, gamma: float) -> float:
    """``f`` 对 ``p`` 的导数（Toro 式 4.9 / 4.10）。"""
    if p > p_k:
        a = 2.0 / ((gamma + 1.0) * rho_k)
        b = (gamma - 1.0) / (gamma + 1.0) * p_k
        return math.sqrt(a / (p + b)) * (1.0 - (p - p_k) / (2.0 * (p + b)))
    return 1.0 / (rho_k * c_k) * (p / p_k) ** (-(gamma + 1.0) / (2.0 * gamma))


def star_state(gamma: float = GAMMA) -> tuple[float, float]:
    """Newton 迭代求星区压力与速度 ``(p_star, u_star)``。"""
    rho_l, u_l, p_l = LEFT
    rho_r, u_r, p_r = RIGHT
    c_l = _sound_speed(rho_l, p_l, gamma)
    c_r = _sound_speed(rho_r, p_r, gamma)

    p = 0.5 * (p_l + p_r)
    for _ in range(200):
        fl = _f(p, rho_l, p_l, c_l, gamma)
        fr = _f(p, rho_r, p_r, c_r, gamma)
        df = _df_dp(p, rho_l, p_l, c_l, gamma) + _df_dp(p, rho_r, p_r, c_r, gamma)
        p_new = p - (fl + fr + u_r - u_l) / df
        converged = abs(p_new - p) < 1e-13 * p
        p = p_new
        if converged:
            break

    fl = _f(p, rho_l, p_l, c_l, gamma)
    fr = _f(p, rho_r, p_r, c_r, gamma)
    return p, 0.5 * (u_l + u_r) + 0.5 * (fr - fl)


def _star_density(p_s: float, p_k: float, rho_k: float, gamma: float) -> float:
    """星区密度：激波用 Rankine-Hugoniot，稀疏波用等熵关系。"""
    if p_s > p_k:
        num = p_s / p_k + (gamma - 1.0) / (gamma + 1.0)
        den = (gamma - 1.0) / (gamma + 1.0) * p_s / p_k + 1.0
        return rho_k * num / den
    return rho_k * (p_s / p_k) ** (1.0 / gamma)


def _rarefaction_left(
    rho_l: float, p_l: float, c_l: float, u_l: float, s: float, gamma: float
) -> State:
    """左侧稀疏扇内部状态。"""
    u = 2.0 / (gamma + 1.0) * (c_l + (gamma - 1.0) / 2.0 * u_l + s)
    c = 2.0 / (gamma + 1.0) * (c_l + (gamma - 1.0) / 2.0 * (u_l - s))
    return (
        rho_l * (c / c_l) ** (2.0 / (gamma - 1.0)),
        u,
        p_l * (c / c_l) ** (2.0 * gamma / (gamma - 1.0)),
    )


def _rarefaction_right(
    rho_r: float, p_r: float, c_r: float, u_r: float, s: float, gamma: float
) -> State:
    """右侧稀疏扇内部状态。"""
    u = 2.0 / (gamma + 1.0) * (-c_r + (gamma - 1.0) / 2.0 * u_r + s)
    c = 2.0 / (gamma + 1.0) * (c_r - (gamma - 1.0) / 2.0 * (u_r - s))
    return (
        rho_r * (c / c_r) ** (2.0 / (gamma - 1.0)),
        u,
        p_r * (c / c_r) ** (2.0 * gamma / (gamma - 1.0)),
    )


def _left_sample(
    s: float, p_s: float, u_s: float, c_l: float, gamma: float, rho_sl: float
) -> State:
    rho_l, u_l, p_l = LEFT
    if p_s > p_l:
        shock = u_l - c_l * math.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * p_s / p_l + (gamma - 1.0) / (2.0 * gamma)
        )
        return LEFT if s < shock else (rho_sl, u_s, p_s)
    head = u_l - c_l
    tail = u_s - c_l * (p_s / p_l) ** ((gamma - 1.0) / (2.0 * gamma))
    if s < head:
        return LEFT
    if s > tail:
        return (rho_sl, u_s, p_s)
    return _rarefaction_left(rho_l, p_l, c_l, u_l, s, gamma)


def _right_sample(
    s: float, p_s: float, u_s: float, c_r: float, gamma: float, rho_sr: float
) -> State:
    rho_r, u_r, p_r = RIGHT
    if p_s > p_r:
        shock = u_r + c_r * math.sqrt(
            (gamma + 1.0) / (2.0 * gamma) * p_s / p_r + (gamma - 1.0) / (2.0 * gamma)
        )
        return RIGHT if s > shock else (rho_sr, u_s, p_s)
    head = u_r + c_r
    tail = u_s + c_r * (p_s / p_r) ** ((gamma - 1.0) / (2.0 * gamma))
    if s > head:
        return RIGHT
    if s < tail:
        return (rho_sr, u_s, p_s)
    return _rarefaction_right(rho_r, p_r, c_r, u_r, s, gamma)


def sod_exact(x: float, t: float, gamma: float = GAMMA) -> State:
    """在 ``(x, t)`` 处采样精确解。"""
    if t <= 0.0:
        raise ValueError(f"t 必须 > 0，收到 {t!r}")

    p_s, u_s = star_state(gamma)
    c_l = _sound_speed(LEFT[0], LEFT[2], gamma)
    c_r = _sound_speed(RIGHT[0], RIGHT[2], gamma)
    rho_sl = _star_density(p_s, LEFT[2], LEFT[0], gamma)
    rho_sr = _star_density(p_s, RIGHT[2], RIGHT[0], gamma)

    s = (x - SPLIT) / t
    if s <= u_s:
        return _left_sample(s, p_s, u_s, c_l, gamma, rho_sl)
    return _right_sample(s, p_s, u_s, c_r, gamma, rho_sr)
