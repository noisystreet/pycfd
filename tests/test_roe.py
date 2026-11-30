"""Roe 通量的测试（一阶，无量纲，含 Harten 熵修正）。

五类断言各有分工，缺一不可：

- **均匀场**：耗散项必须**精确**为 0，通量退化为物理通量 —— 公式写错（例如切向
  项错位）时这一条最先红；
- **左右对称**：``F(L, R, n) = -F(R, L, -n)`` —— 特征分解里任何一处把 L/R 或法向
  方向弄反都会被抓住；
- **远离声速点**：``entropy_fix`` 必须**逐位**不改变结果（``|λ| >= δ`` 时 Harten
  修正原样返回 ``|λ|``）。这一条防的是「修正把全场耗散都抬高了，Roe 白换」；
- **声速点**：``entropy_fix`` 必须**真的**改变结果 —— 否则「带熵修正」只是一句注释；
- **强膨胀 / 近真空**：通量必须有限（Roe 不保正，靠 HLLE 兜底）。

最后一条注册表断言防的是另一类问题：``case/parse.py`` 的 ``_IMPLEMENTED`` 说支持、
而 ``FLUX_SCHEMES`` 里没有 —— 那种「配了不生效」正是 issue 里最贵的一类。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.solver.flux import FLUX_SCHEMES, resolve_flux
from pycfd.solver.flux.hllc import hllc_flux
from pycfd.solver.flux.roe import roe_flux

_GAMMA = 1.4
_NORMAL = [[1.0, 0.0, 0.0]]


def _t(values: list[float] | list[list[float]]) -> torch.Tensor:
    return DEFAULT_RUNTIME.tensor(values)


def _state(rho: float, vel: tuple[float, float, float], p: float) -> torch.Tensor:
    """``(rho, vel, p)`` → ``(1, 5)`` 守恒量。"""
    speed_squared = sum(v * v for v in vel)
    energy = p / (_GAMMA - 1.0) + 0.5 * rho * speed_squared
    return _t([[rho, rho * vel[0], rho * vel[1], rho * vel[2], energy]])


def test_uniform_state_recovers_physical_flux() -> None:
    """两侧相同时 Roe 必须**精确**退化为物理通量 ``F·n·A``（耗散项全为 0）。"""
    rho, un, p, area = 1.0, 0.5, 1.0, 2.0
    q = _state(rho, (un, 0.0, 0.0), p)

    flux = roe_flux(q, q, _t(_NORMAL), _t([area]), gamma=_GAMMA)

    energy = p / (_GAMMA - 1.0) + 0.5 * rho * un * un
    expected = _t([[rho * un, rho * un * un + p, 0.0, 0.0, (energy + p) * un]]) * area
    assert torch.allclose(flux, expected, atol=1e-14)


def test_flux_scales_linearly_with_area() -> None:
    """通量已乘面积，且对面积是线性的。"""
    left = _state(1.0, (0.4, 0.1, 0.0), 1.0)
    right = _state(0.8, (0.2, -0.05, 0.0), 0.9)
    normal = _t(_NORMAL)

    one = roe_flux(left, right, normal, _t([1.0]), gamma=_GAMMA)
    three = roe_flux(left, right, normal, _t([3.0]), gamma=_GAMMA)

    assert torch.allclose(three, 3.0 * one, atol=1e-14)


def test_left_right_symmetry() -> None:
    """``F(L, R, n) = -F(R, L, -n)``：特征分解没有把左右或法向弄反。"""
    left = _state(1.0, (0.6, 0.0, 0.0), 1.2)
    right = _state(0.7, (-0.2, 0.0, 0.0), 0.6)
    normal = _t(_NORMAL)
    flipped = _t([[-1.0, 0.0, 0.0]])

    forward = roe_flux(left, right, normal, _t([1.0]), gamma=_GAMMA)
    backward = roe_flux(right, left, flipped, _t([1.0]), gamma=_GAMMA)

    assert torch.allclose(forward, -backward, atol=1e-12)


def test_entropy_fix_is_bitwise_inactive_away_from_sonic_point() -> None:
    """``|λ| >> δ`` 时熵修正必须**逐位**不改结果。

    否则修正会无谓地抬高全场耗散，「换 Roe 更省耗散」这个前提就没了。
    """
    # 法向速度 10（声速约 1.2）：三族 |λ| 都远大于 δ = 0.1(|u_n| + a)
    left = _state(1.0, (10.0, 0.0, 0.0), 1.0)
    right = _state(1.2, (10.0, 0.0, 0.0), 1.1)

    plain = roe_flux(left, right, _t(_NORMAL), _t([1.0]), gamma=_GAMMA, entropy_fix=0.0)
    fixed = roe_flux(left, right, _t(_NORMAL), _t([1.0]), gamma=_GAMMA, entropy_fix=0.1)

    assert torch.equal(plain, fixed), "远离声速点时熵修正不该改变通量"


def test_entropy_fix_also_damps_contact_wave() -> None:
    """接触波（``λ₂ = ũₙ ≈ 0``、``Δρ ≠ 0``）处，熵修正**会**改变通量 —— 钉住现状。

    理论上熵修正只针对声波（膨胀激波），但 Roe 在 ``|λ₂| → 0`` 时接触面完全无耗散，
    会产生非物理振荡；本实现对接触波一并施加 ``δ`` 作为补偿。

    **这不是可忽略的细节**：平板 M3 边界层实测，把接触波排除在修正之外会让
    ``T_wall`` 从 2.428 掉到 2.135（−12%）。这条测试存在的意义是：一旦有人"顺理成章"
    地改成只修正声波，测试会红，逼他先看这条数字。
    """
    left = _state(1.0, (0.0, 0.0, 0.0), 1.0)
    right = _state(2.0, (0.0, 0.0, 0.0), 1.0)

    plain = roe_flux(left, right, _t(_NORMAL), _t([1.0]), gamma=_GAMMA, entropy_fix=0.0)
    fixed = roe_flux(left, right, _t(_NORMAL), _t([1.0]), gamma=_GAMMA, entropy_fix=0.1)

    assert not torch.allclose(plain, fixed), "接触波没被修正影响 —— 先看 CHANGELOG 的 12%"
    # 接触波只带质量与能量，动量分量不该被它改动（法向速度为 0，切向无跳变）。
    assert torch.allclose(plain[:, 1:4], fixed[:, 1:4], atol=1e-14)


def test_entropy_fix_changes_flux_when_sound_wave_nears_zero() -> None:
    """声波特征值贴近零（``λ₁ = ũₙ - ã ≈ -0.04``）时，修正必须真的起作用。

    构造：两侧 ``u = 1.2``、``ã ≈ 1.24`` ⇒ ``λ₁ ≈ -0.04``，而
    ``δ = 0.1(|ũₙ| + ã) ≈ 0.24``，于是 ``|λ₁| < δ`` 落在二次修正区间；同时
    ``Δp = 0.2`` 保证 ``α₁ ≠ 0`` —— 两项缺一都测不出修正是否生效。
    """
    left = _state(1.0, (1.2, 0.0, 0.0), 1.0)
    right = _state(1.0, (1.2, 0.0, 0.0), 1.2)

    plain = roe_flux(left, right, _t(_NORMAL), _t([1.0]), gamma=_GAMMA, entropy_fix=0.0)
    fixed = roe_flux(left, right, _t(_NORMAL), _t([1.0]), gamma=_GAMMA, entropy_fix=0.1)

    assert not torch.allclose(plain, fixed), "声波贴近零时熵修正没生效 —— 等于没开"


def test_strong_rarefaction_stays_finite() -> None:
    """``p_L/p_R = 10`` 的纯膨胀：通量必须有限（Roe 不保正，靠 HLLE 兜底）。"""
    left = _state(1.0, (-2.0, 0.0, 0.0), 1.0)
    right = _state(0.2, (2.0, 0.0, 0.0), 0.1)

    for fix in (0.0, 0.1):
        flux = roe_flux(left, right, _t(_NORMAL), _t([1.0]), gamma=_GAMMA, entropy_fix=fix)
        assert torch.isfinite(flux).all(), f"entropy_fix={fix} 时通量出现非有限值"


def test_negative_entropy_fix_is_rejected() -> None:
    left = _state(1.0, (0.5, 0.0, 0.0), 1.0)
    with pytest.raises(ValueError, match="entropy_fix"):
        roe_flux(left, left, _t(_NORMAL), _t([1.0]), gamma=_GAMMA, entropy_fix=-0.1)


def test_roe_and_hllc_agree_in_magnitude_on_sod_interface() -> None:
    """Sod 型间断上 Roe 与 HLLC 的质量通量量级一致（不做相等断言，只防量纲错）。"""
    left = _state(1.0, (0.0, 0.0, 0.0), 1.0)
    right = _state(0.125, (0.0, 0.0, 0.0), 0.1)
    normal = _t(_NORMAL)
    area = _t([1.0])

    roe = roe_flux(left, right, normal, area, gamma=_GAMMA)
    hllc = hllc_flux(left, right, normal, area, gamma=_GAMMA)

    assert float(roe[0, 0]) > 0.0 and float(hllc[0, 0]) > 0.0
    ratio = float(roe[0, 0] / hllc[0, 0])
    assert 0.7 < ratio < 1.3, f"质量通量比值 {ratio:.3f} 偏离 HLLC 太多，疑似量纲/系数错"


def test_registry_contains_every_scheme_allowed_by_parser() -> None:
    """``case/parse.py`` 允许的通量名必须在 ``FLUX_SCHEMES`` 里真的存在。

    这条是「配了不生效」的守门人：解析器放行、注册表没有，算例就会在运行期
    才炸（或者更糟：静默走默认格式）。
    """
    from pycfd.case.parse import _IMPLEMENTED

    allowed = set(_IMPLEMENTED["numerics.flux"])
    assert allowed <= set(FLUX_SCHEMES), (
        f"解析器放行但未注册：{sorted(allowed - set(FLUX_SCHEMES))}"
    )


def test_resolve_flux_rejects_unknown_scheme() -> None:
    """未知名字报错，绝不回退到默认格式。"""
    assert resolve_flux("roe").__name__ == "roe_flux"
    with pytest.raises(ValueError, match="未知的通量格式"):
        resolve_flux("hanel")


def test_assemble_routes_every_face_through_the_selected_flux() -> None:
    """``assemble(flux=...)`` 必须把**内部面与边界面**都交给选定的通量。

    ``assemble`` 里有两处调用点（``interior_flux`` / ``boundary_flux``）。只改一处的
    话残差仍然"看起来守恒"（边界面漏掉只是丢摩擦/透射），所以用计数桩把它钉住 ——
    这是 Roe 接入时最容易漏的一半。
    """
    from pycfd.mesh.loaders import build_structured
    from pycfd.solver.assemble import assemble
    from pycfd.solver.state import Conserved

    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    n_cells = len(mesh.cells)
    q = torch.zeros((n_cells, 5), dtype=DEFAULT_RUNTIME.dtype)
    q[:, 0] = 1.0
    q[:, 4] = 2.5  # p = 1（e = p/(gamma-1)）
    state = Conserved(q=q, volume=mesh.cells.volume)

    calls: list[int] = []
    real = hllc_flux

    def stub(*args: object, **kwargs: object) -> torch.Tensor:
        calls.append(int(args[0].shape[0]))  # type: ignore[union-attr]
        return real(*args, **kwargs)  # type: ignore[arg-type]

    assemble(state, mesh.faces, gamma=_GAMMA, flux=stub)

    assert len(calls) == 2, f"期望内部面与边界面各调用一次，实际 {len(calls)} 次：{calls}"
    assert calls[0] == mesh.faces.n_interior
    assert calls[1] == len(mesh.faces) - mesh.faces.n_interior
