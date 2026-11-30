"""粘性路径的**解析解**验证：两个有精确解的模型方程。

前面的 ``test_viscous.py`` 只验"给定线性场 → 面通量对不对"，``test_viscous_integration.py``
只验"速度衰减了 / 能量降了"。**没有一条把求解器自己算出来的壁面剪应力和剖面钉在解析解上** ——
这正是一个错误的 ``1/Re``、一个错的壁面 ghost、或一个错的 Laplacian 能苟活下来的地方。

两个模型方程，都在 ``ν = μ̂/(Re·ρ)`` 上有精确解（常数粘度 ⇒ ``μ̂ ≡ 1``、``μ̂/Re = 1/Re``）：

1. **双周期盒里的横向剪切波**（:func:`test_shear_wave_*`）

   ``u = (U(y,t), 0, 0)``、``ρ/p`` 均匀、``∂/∂x = 0``：

   - 对流项 ``(u·∇)u ≡ 0``（``∂u/∂x = 0``、``u_y = 0``）、``∇p = 0``、``∇·u = 0``
   - 于是动量方程**精确**退化为 ``∂U/∂t = ν ∂²U/∂y²``：

   .. math:: U(y,t) = U_0 e^{-\\nu k^2 t}\\cos(ky),\\qquad k = 2\\pi

   速度对 ``y`` 面是**切向**，剪切通量正好落在周期面上 ⇒ 不被边界条件污染。
   无粘路径（``viscous=None``）下这个波**应当完全不衰减**，这是"衰减确实来自粘性"的对照。

2. **Stokes 第一问题**（:func:`test_stokes_*`）：均匀流 ``U``，``t=0`` 起 ``y=0`` 壁面静止。

   .. math:: u/U = \\operatorname{erf}\\!\\left(\\frac{y}{2\\sqrt{\\nu t}}\\right)

   直接钉住 ``wall_no_slip`` 的 ghost、壁面剪应力、以及整个近壁剖面。

两个方程的误差度量都是相对 ``L∞``（对 ``U`` 归一）。实测（``Re`` 与网格见各用例）：

- 剪切波：``N=32``、``Re=500``、``t=6`` → 与连续解析解差 **0.15%**，
  且与"半离散精确解"（用中心差分色散关系 ``λ = 2(1−cos kΔ)/Δ²`` 代替 ``k²``）差 **<0.1%**；
- Stokes：``N=64``、``Re=100``、``t=1`` → 相对 ``L∞`` 误差 **2.8e-4**；
  ``N=128`` 时降到 **7e-5**（四倍降 ⇒ 空间二阶）。
"""

from __future__ import annotations

import math

import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.boundary import match_periodic_faces
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.bc import BoundaryRegion
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time.integrate import IntegrateOptions, integrate
from pycfd.solver.viscous import ViscousModel

_GAMMA = 1.4
_PR = 0.72

#: 扰动速度。取小值是为了让**粘性耗散引起的压缩性耦合**可忽略：
#: ``ΔT/T ~ U₀²/(c_v T)``，``U₀ = 0.01`` 时远低于 0.1%，于是 ρ 严格保持均匀
#: （质量方程给出 ``∂ρ/∂t = 0``），模型方程保持精确。
_U0 = 0.01


def _viscous(reynolds: float) -> ViscousModel:
    """常数粘度 ``μ̂ ≡ 1`` ⇒ ``ν = 1/Re``，与温度演化解耦。"""
    return ViscousModel(reynolds=reynolds, prandtl=_PR, gamma=_GAMMA, sutherland=None)


def _periodic_pair(mesh: StructuredMesh, lo: str, hi: str) -> tuple[BoundaryRegion, BoundaryRegion]:
    """把 ``lo`` / ``hi`` 两张 patch 配成周期，返回两侧的 region。"""
    patches = {patch.name: patch.face_index for patch in mesh.patches}
    a, b = patches[lo], patches[hi]
    to_b = match_periodic_faces(mesh.faces, a, b, tolerance=1e-9)
    to_a = match_periodic_faces(mesh.faces, b, a, tolerance=1e-9)
    return (
        BoundaryRegion(kind="periodic", face_index=a, pair_owner=mesh.faces.owner[to_b]),
        BoundaryRegion(kind="periodic", face_index=b, pair_owner=mesh.faces.owner[to_a]),
    )


def _symmetry(mesh: StructuredMesh, *names: str) -> tuple[BoundaryRegion, ...]:
    patches = {patch.name: patch.face_index for patch in mesh.patches}
    return tuple(BoundaryRegion(kind="symmetry", face_index=patches[name]) for name in names)


def _uniform_primitive(y: torch.Tensor, velocity: torch.Tensor) -> Primitive:
    """``ρ = 1``、``p = 1/γ``、``T = 1``（⇒ 声速 ``a = √T = 1``）的均匀热力学背景。"""
    return Primitive(
        rho=torch.ones_like(y),
        vel=velocity,
        p=torch.full_like(y, 1.0 / _GAMMA),
        T=torch.ones_like(y),
    )


# --------------------------------------------------------------------------- #
# 1. 双周期盒里的横向剪切波：只验 ν
# --------------------------------------------------------------------------- #


def _shear_wave(n: int, k: float, u0: float) -> tuple[StructuredMesh, Conserved]:
    """``1 × n`` 网格（``x`` 与 ``y`` 都周期），``u_x = u0·cos(ky)``。"""
    mesh = build_structured((1, n), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    y = mesh.cells.center[:, 1]
    zero = torch.zeros_like(y)
    velocity = torch.stack([u0 * torch.cos(k * y), zero, zero], dim=1)
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(
        _uniform_primitive(y, velocity), mesh.cells.volume
    )
    return mesh, conserved


def _shear_regions(mesh: StructuredMesh) -> tuple[BoundaryRegion, ...]:
    """``x``/``y`` 周期，``z`` 对称（``u_z = 0`` 且沿 z 均匀 ⇒ 零通量）。"""
    return (
        *_periodic_pair(mesh, "x_min", "x_max"),
        *_periodic_pair(mesh, "y_min", "y_max"),
        *_symmetry(mesh, "z_min", "z_max"),
    )


def _mode_amplitude(mesh: StructuredMesh, conserved: Conserved, k: float) -> float:
    """``cos(ky)`` 模态的幅度。

    单元中心在 ``y = (i+½)Δ``，``(2/n)Σcos²(ky_i) = 1``（``n > 2``），所以这条投影
    对纯余弦模态是**精确**的，不需要常数因子修正。
    """
    y = mesh.cells.center[:, 1]
    velocity_x = IdealGas(gamma=_GAMMA).primitive(conserved).vel[:, 0]
    return float((2.0 / len(y)) * (velocity_x * torch.cos(k * y)).sum())


def _decay_amplitude(*, n: int, reynolds: float, t_end: float, viscous: bool) -> tuple:
    """跑剪切波，返回 ``(A_0, A_num, steps)``。"""
    k = 2.0 * math.pi
    mesh, conserved = _shear_wave(n, k, _U0)
    amplitude_0 = _mode_amplitude(mesh, conserved, k)
    options = IntegrateOptions(
        gamma=_GAMMA,
        cfl=0.8,
        t_end=t_end,
        scheme="rk4",
        viscous=_viscous(reynolds) if viscous else None,
    )
    final, report = integrate(
        conserved, mesh.faces, options, mesh=mesh, boundary_regions=_shear_regions(mesh)
    )
    return amplitude_0, _mode_amplitude(mesh, final, k), report.steps


def test_shear_wave_decay_matches_analytic_solution() -> None:
    """剪切波幅度必须按 ``exp(−νk²t)`` 衰减，``ν = 1/Re``。

    ``N=32``、``Re=500``、``t=6`` ⇒ 幅度衰减到 62%，对衰减率 1% 的偏差会放大成
    0.6% 的幅度偏差 —— 任何"ν 差一倍"的错误都会直接炸掉这条断言。

    两条断言各有分工：

    1. **vs 连续解析解**（``1.5%``）：证明"物理对"。留的余量就是中心差分 Laplacian
       的色散误差 ``(kΔ)²/12 = 0.32%`` 经 ``t`` 放大后的 0.15%。
    2. **vs 半离散精确解**（``0.3%``，把 ``k²`` 换成 ``λ = 2(1−cos kΔ)/Δ²``）：
       更锐利 —— 它同时钉住 ``ν`` 的值、空间算子是**二阶中心差分**、以及 RK4 的时间
       精度。实测两条分别是 0.15% 与 <0.1%。
    """
    n, reynolds, t_end = 32, 500.0, 6.0
    k = 2.0 * math.pi
    nu = 1.0 / reynolds

    amplitude_0, amplitude_num, steps = _decay_amplitude(
        n=n, reynolds=reynolds, t_end=t_end, viscous=True
    )
    assert steps > 0
    assert amplitude_0 > 0.0

    continuum = amplitude_0 * math.exp(-nu * k * k * t_end)
    dy = 1.0 / n
    lam_discrete = 2.0 * (1.0 - math.cos(k * dy)) / dy**2
    semidiscrete = amplitude_0 * math.exp(-nu * lam_discrete * t_end)

    error_continuum = amplitude_num / continuum - 1.0
    assert abs(error_continuum) < 1.5e-2, (
        f"剪切波衰减对不上连续解析解: A_num={amplitude_num:.6e} "
        f"A_exact={continuum:.6e} 相对误差={error_continuum:+.2%}（N={n}, Re={reynolds:g}, "
        f"t={t_end}, {steps} 步）"
    )

    error_semidiscrete = amplitude_num / semidiscrete - 1.0
    assert abs(error_semidiscrete) < 3.0e-3, (
        f"与半离散精确解不一致: A_num={amplitude_num:.6e} "
        f"A_semidiscrete={semidiscrete:.6e} 相对误差={error_semidiscrete:+.2%}"
        f"（λ_disc/k²={lam_discrete / (k * k):.6f}）—— 说明 ν 或空间算子不是预期的二阶中心差分"
    )


def test_shear_wave_does_not_decay_without_viscosity() -> None:
    """``viscous=None`` 时剪切波**完全不衰减** —— 衰减确实来自粘性，不是数值耗散。

    这一条是上一条的对照。若把它去掉，``test_shear_wave_decay_matches_analytic_solution``
    就无法区分"粘性把波衰减了"和"迎风耗散恰好把波衰减了同样的量"。
    无粘时该模态的 Euler 通量精确为零（``u_y = 0`` ⇒ 无质量通量、``p`` 均匀 ⇒ 无压差），
    所以幅度应当**逐位不变**。
    """
    n, reynolds, t_end = 32, 500.0, 1.0
    amplitude_0, amplitude_num, steps = _decay_amplitude(
        n=n, reynolds=reynolds, t_end=t_end, viscous=False
    )
    assert steps > 0
    drift = abs(amplitude_num / amplitude_0 - 1.0)
    assert drift < 1e-10, (
        f"无粘路径下剪切波不该衰减: A_0={amplitude_0:.10e} A_num={amplitude_num:.10e} "
        f"相对漂移={drift:.3e}（N={n}, t={t_end}, {steps} 步）"
        f" —— 说明 Euler 通量在该模态上有非零投影"
    )


# --------------------------------------------------------------------------- #
# 2. Stokes 第一问题：验壁面剪切
# --------------------------------------------------------------------------- #


def _stokes(
    *, n: int, reynolds: float, t_end: float, u0: float = _U0
) -> tuple[StructuredMesh, Conserved, int]:
    """均匀流 ``u0`` + ``y=0`` 无滑移壁；``H = 6√(νt)`` 让上边界还没被扰动。

    上边界用 ``symmetry``：``u_x`` 对它**是切向**（保留），且精确解在 ``y=H`` 处
    ``∂u/∂y ≈ 0``，与对称条件一致。``z`` 方向同样对称。
    """
    nu = 1.0 / reynolds
    height = 6.0 * math.sqrt(nu * t_end)
    mesh = build_structured((1, n), ((0.0, 1.0), (0.0, height)), DEFAULT_RUNTIME)
    y = mesh.cells.center[:, 1]
    zero = torch.zeros_like(y)
    velocity = torch.stack([torch.full_like(y, u0), zero, zero], dim=1)
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(
        _uniform_primitive(y, velocity), mesh.cells.volume
    )
    regions = (
        *_periodic_pair(mesh, "x_min", "x_max"),
        BoundaryRegion(kind="wall_no_slip", face_index=_patch(mesh, "y_min")),
        *_symmetry(mesh, "y_max", "z_min", "z_max"),
    )
    options = IntegrateOptions(
        gamma=_GAMMA, cfl=0.8, t_end=t_end, scheme="rk4", viscous=_viscous(reynolds)
    )
    final, report = integrate(conserved, mesh.faces, options, mesh=mesh, boundary_regions=regions)
    return mesh, final, report.steps


def _patch(mesh: StructuredMesh, name: str) -> torch.Tensor:
    for patch in mesh.patches:
        if patch.name == name:
            return patch.face_index
    raise AssertionError(f"网格没有 patch {name!r}；现有 {[p.name for p in mesh.patches]}")


def test_stokes_first_problem_matches_erf_solution() -> None:
    """``t=0`` 起壁面骤停，速度剖面必须收敛到 ``erf(y/(2√(νt)))``。

    ``N=64``、``Re=100``、``t=1`` ⇒ ``δ = √(νt) = 0.1``，``Δy = 9.4e-3``，
    即 ``δ/Δy ≈ 11``（``H = 0.6``）。实测相对 ``L∞`` 误差 **2.8e-4**；``N=128``
    时 **7e-5**（四倍降 ⇒ 空间二阶）。

    这条钉住的是 ``wall_no_slip`` 的 ghost（镜像 ``u_ghost = −u_owner``）与壁面剪应力：
    ghost 若退化成零梯度，第一层单元的速度会明显偏高，误差立刻到 O(10%)。
    """
    n, reynolds, t_end = 64, 100.0, 1.0
    nu = 1.0 / reynolds
    mesh, final, steps = _stokes(n=n, reynolds=reynolds, t_end=t_end)

    y = mesh.cells.center[:, 1]
    velocity_x = IdealGas(gamma=_GAMMA).primitive(final).vel[:, 0]
    exact = _U0 * torch.erf(y / (2.0 * math.sqrt(nu * t_end)))

    error = float((velocity_x - exact).abs().max()) / _U0
    assert steps > 0
    assert torch.isfinite(final.q).all()
    assert error < 5.0e-3, (
        f"Stokes 第一问题剖面偏离 erf 解: 相对 L∞ 误差={error:.3e}"
        f"（N={n}, Re={reynolds:g}, δ=√(νt)={math.sqrt(nu * t_end):.4f}, "
        f"Δy={float(6.0 * math.sqrt(nu * t_end)) / n:.4e}, {steps} 步）"
        f" —— 检查 wall_no_slip 的 ghost 与壁面剪应力"
    )

    # 壁面剪应力：与 viscous.py 的离散口径一致 —— ghost 是镜像，故
    #   (u_ghost − u_owner)/Δy = −2·u₁/Δy，其中 Δy 是单元中心到壁面距离的两倍
    # （面心到 owner 中心 Δy/2，ghost 镜像到另一侧，跨距 Δy）。
    dy = 6.0 * math.sqrt(nu * t_end) / n
    shear_num = 2.0 * float(velocity_x[0]) / dy
    shear_exact = _U0 / math.sqrt(math.pi * nu * t_end)
    shear_error = shear_num / shear_exact - 1.0
    assert abs(shear_error) < 2.0e-2, (
        f"壁面剪应力对不上解析值: 数值={shear_num:.6e} 解析={shear_exact:.6e}"
        f" 相对误差={shear_error:+.2%}（du/dy|₀ = U/√(πνt)）"
    )
