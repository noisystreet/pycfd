"""面粘性通量的解析验证。

三条核心断言都用**手算解析值**对照，而不是"跑一遍看着差不多"：

1. **Couette 剪切**：``u = S·y`` 上 ``tau_xy = mu·S``，动量通量必须等于 ``-S/Re``（乘面积）。
   这条同时钉住 ``1/Re`` 的量纲和 ``tau = mu(∇u + ∇uᵀ - 2/3 div I)`` 的形状。
2. **纯导热**：线性温度上能量通量必须等于 ``-a/(Re·Pr·(γ-1))``。漏掉 ``(γ-1)`` 会偏大
   2.5 倍（空气），这条能直接抓到。
3. **均匀场通量为零**：粘性只对梯度有响应。任何非零值都说明 ``∇u`` 或 ``div`` 算错了。

``mu_hat(1) = 1`` 让这些断言可以写成纯解析式：来流温度处 ``mu = 1/Re``，不需要额外常数。
"""

from __future__ import annotations

import pytest
import torch

import pycfd.solver.viscous as viscous_module
from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.cells import Cells
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces
from pycfd.solver.bc import BoundaryRegion, make_ghost_states_fn
from pycfd.solver.eos import IdealGas
from pycfd.solver.gradient import cell_gradient
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.viscosity import SUTHERLAND_AIR, Sutherland
from pycfd.solver.viscous import (
    ViscousModel,
    _face_normal_gradient,
    _to_faces,
    viscous_flux,
)

_GAMMA = 1.4
_RE = 100.0
_PR = 0.72


def _model(reynolds: float = _RE) -> ViscousModel:
    return ViscousModel(
        reynolds=reynolds,
        prandtl=_PR,
        gamma=_GAMMA,
        sutherland=Sutherland.from_dimensions(SUTHERLAND_AIR, 300.0),
    )


def _mesh() -> StructuredMesh:
    """沿 y 分 4 层的 2D 网格：剪切与温度梯度都沿 y，面法向是 ``(0, ±1, 0)``。"""
    return build_structured((1, 4), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)


def _field(
    mesh: StructuredMesh, *, slope: float = 0.0, temperature_slope: float = 0.0
) -> Primitive:
    """构造 ``u_x = slope·y``、``T = 1 + temperature_slope·y`` 的原始量。

    ``p = rho·T/gamma`` 让状态本身是自洽的理想气体（虽然 ``viscous_flux`` 只用 vel/T）。
    """
    y = mesh.cells.center[:, 1]
    n = y.shape[0]
    vel = torch.stack([slope * y, torch.zeros_like(y), torch.zeros_like(y)], dim=1)
    temperature = 1.0 + temperature_slope * y
    rho = torch.ones(n, dtype=y.dtype, device=y.device)
    return Primitive(rho=rho, vel=vel, p=rho * temperature / _GAMMA, T=temperature)


def _upward_faces(mesh: StructuredMesh) -> torch.Tensor:
    """法向 ``(0, 1, 0)`` 的**内部**面掩码。"""
    n_interior = mesh.faces.n_interior
    return mesh.faces.normal[:n_interior, 1] > 0.5


def _uniform_stream(mesh: StructuredMesh, speed: float) -> Primitive:
    """全场均匀速度 ``u = (speed, 0, 0)``、温度 1 的原始量。

    均匀场是关键：内部面没有任何梯度，所以只要看到非零通量，它就一定来自壁面 ghost。
    """
    y = mesh.cells.center[:, 1]
    zero = torch.zeros_like(y)
    return Primitive(
        rho=torch.ones_like(y),
        vel=torch.stack([torch.full_like(y, speed), zero, zero], dim=1),
        p=torch.ones_like(y) / _GAMMA,
        T=torch.ones_like(y),
    )


def _no_slip_ghost(mesh: StructuredMesh, prim: Primitive) -> Primitive:
    """用 ``bc`` 的无滑移壁构造边界面 ghost 原始量（全部 patch 都设为壁面）。"""
    eos = IdealGas(gamma=_GAMMA)
    conserved = eos.conserved_from_primitive(prim, mesh.cells.volume)
    regions = tuple(
        BoundaryRegion(kind="wall_no_slip", face_index=patch.face_index) for patch in mesh.patches
    )
    ghost_q = make_ghost_states_fn(regions, mesh.faces, _GAMMA)(conserved)
    # volume 只是 Conserved 的必填字段；这里只借它转成 Primitive，不与物理体积有关。
    placeholder = torch.ones(ghost_q.shape[0], dtype=ghost_q.dtype, device=ghost_q.device)
    return eos.primitive(Conserved(q=ghost_q, volume=placeholder))


def test_uniform_field_gives_zero_flux() -> None:
    """均匀场：粘性只响应梯度，通量必须恒为零。"""
    mesh = _mesh()
    prim = _field(mesh)

    flux = viscous_flux(prim, mesh.faces, mesh.cells, _model())

    assert torch.allclose(flux, torch.zeros_like(flux), atol=1e-14)


def test_couette_shear_gives_expected_wall_stress() -> None:
    """Couette：``tau_xy = mu·S``，故动量 x 通量 = ``-S/Re·A``（``mu_hat(1)=1``）。"""
    slope = 1.76
    mesh = _mesh()
    prim = _field(mesh, slope=slope)
    faces = mesh.faces
    mask = _upward_faces(mesh)

    flux = viscous_flux(prim, faces, mesh.cells, _model())

    # 内部面按「内部面在前」排序：前面 n_interior 行就是内部面。
    interior = flux[: faces.n_interior]
    x_momentum = interior[mask, 1]
    area = faces.area[: faces.n_interior][mask]
    expected = -slope / _RE * area

    assert torch.allclose(x_momentum, expected, rtol=1e-10, atol=1e-12)
    # y 动量分量为零：div u = 0 且 tau_yy = -2/3 mu div = 0。
    assert torch.allclose(interior[mask, 2], torch.zeros_like(x_momentum), atol=1e-14)
    # 粘性不输运质量。
    assert torch.allclose(flux[:, 0], torch.zeros_like(flux[:, 0]), atol=0.0)


def test_conduction_gives_fourier_flux() -> None:
    """纯导热：能量通量 = ``-k ∂T/∂n``，其中 ``k = mu/(Re·Pr·(γ-1))``。

    分子 ``mu = 1/Re`` 来自 ``mu_hat(1) = 1``；分母的 ``(γ-1)`` 是这一步最容易漏的因子。
    """
    temperature_slope = 2.0
    mesh = _mesh()
    prim = _field(mesh, temperature_slope=temperature_slope)
    faces = mesh.faces
    mask = _upward_faces(mesh)

    flux = viscous_flux(prim, faces, mesh.cells, _model())

    interior = flux[: faces.n_interior]
    area = faces.area[: faces.n_interior][mask]
    # 面粘度必须用**面温度**上的 mu_hat，不是 mu_hat(1)：温度场沿 y 变化，
    # 面温度是 1.5 / 2.0 / 2.5，对应的 mu_hat 分别是 1.345 / 1.634 / 1.885。
    # 这一条同时验证了「粘度随温度变化」确实生效 —— 用常数粘度会直接失败。
    # 直接用面心几何算温度，不经过实现里的插值 —— 否则就是用实现验证自己。
    face_y = faces.center[: faces.n_interior][mask, 1]
    mu_face = _model().dynamic_viscosity(1.0 + temperature_slope * face_y)
    k = mu_face / (_RE * _PR * (_GAMMA - 1.0))
    expected = -k * temperature_slope * area

    assert torch.allclose(interior[mask, 4], expected, rtol=1e-10, atol=1e-12)


def test_flux_scaling_with_slope_sign() -> None:
    """剪切反向：**动量**通量取反，**能量**通量不变 —— 阶数不同的直接证据。

    动量通量 ``-tau·n`` 对 ``u`` 是一次（取反），能量里的 ``(tau·u)·n`` 是二次
    （两次取反抵消）。把两者都当线性处理会得到一个"看起来合理"但恒为零的耗散项，
    这条测试就是为了让那个错误立刻暴露。
    """
    mesh = _mesh()
    positive = viscous_flux(_field(mesh, slope=1.3), mesh.faces, mesh.cells, _model())
    negative = viscous_flux(_field(mesh, slope=-1.3), mesh.faces, mesh.cells, _model())

    assert torch.allclose(positive[:, 1:4], -negative[:, 1:4], rtol=1e-12, atol=1e-14)
    assert torch.allclose(positive[:, 4], negative[:, 4], rtol=1e-12, atol=1e-14)


def test_flux_scales_as_inverse_reynolds() -> None:
    """通量严格按 ``1/Re`` 缩放 —— 比「Re 大时接近零」更能定位量纲错误。

    若某个系数漏了 ``1/Re``，这里会是两个量级的偏差，而不是一个模糊的"接近零"。
    """
    mesh = _mesh()
    prim = _field(mesh, slope=1.0, temperature_slope=1.0)
    base = viscous_flux(prim, mesh.faces, mesh.cells, _model(reynolds=1.0e2))
    scaled = viscous_flux(prim, mesh.faces, mesh.cells, _model(reynolds=1.0e6))

    assert torch.allclose(scaled, base * 1.0e-4, rtol=1e-12, atol=1e-18)


def test_boundary_faces_keep_tangential_stress() -> None:
    """边界面：法向应力为零，但**切向应力保留**（owner 梯度外推）。

    均匀剪切场在竖直面上确实有 ``tau_yx``，把它当零会人为削掉壁面附近的一半剪切。
    同时钉住当前局限：法向应力为零意味着壁面**没有摩擦** —— no-slip ghost 落地后，
    这条测试要改成断言壁面应力非零。
    """
    mesh = _mesh()
    prim = _field(mesh, slope=1.3)

    flux = viscous_flux(prim, mesh.faces, mesh.cells, _model())

    n_interior = mesh.faces.n_interior
    boundary = flux[n_interior:]
    # 切向应力保留：x 法向面（n = (±1, 0, 0)）的 y 动量分量就是 tau_yx，非零。
    assert bool((boundary[:, 2].abs() > 0.0).any()), "竖直边界面上应当有切向应力"
    # 法向-法向分量（x 面 → x 动量）为零：法向导数被置零。
    x_faces = mesh.faces.normal[n_interior:, 0].abs() > 0.5
    assert torch.allclose(boundary[x_faces, 1], torch.zeros_like(boundary[x_faces, 1]), atol=0.0)


def test_momentum_and_energy_shapes_and_dtype() -> None:
    """输出形状/ dtype 与约定一致，方便直接与 HLLC 通量相加。"""
    mesh = _mesh()
    prim = _field(mesh, slope=0.5)

    flux = viscous_flux(prim, mesh.faces, mesh.cells, _model())

    assert flux.shape == (len(mesh.faces), 5)
    assert flux.dtype == prim.rho.dtype
    assert flux.device == prim.rho.device


def test_no_slip_ghost_produces_wall_friction() -> None:
    """有 no-slip ghost 时，壁面剪应力精确等于 ``mu * 2*u_c/d``。

    均匀流 ``u = (U,0,0)`` 的内部面没有任何梯度，所以通量全部来自壁面。对 y 法向的两张
    壁面，法向距离是单元中心到面心距离的两倍（``2*0.125 = 0.25``），故

        du/dn = (-U - U)/0.25 = -8U

    注意两张壁面的通量**同号**（都是 ``+8U/Re*A``）：y=0 壁的法向朝内、y=1 壁朝外，
    但两者都在阻滞 ``+x`` 方向的流动，所以对流体都是阻力。"流出为正"的口径下阻力表现为
    ``flux_x > 0``，符号一致才是对的 —— 一开始我按 ``n_y`` 乘了一次，实测立刻否掉。
    """
    speed = 2.0
    mesh = _mesh()
    prim = _uniform_stream(mesh, speed)
    ghost = _no_slip_ghost(mesh, prim)
    faces = mesh.faces
    n_interior = faces.n_interior

    flux = viscous_flux(prim, faces, mesh.cells, _model(), ghost=ghost)

    # 内部面必须是零：均匀场没有梯度，通量只可能来自壁面。
    assert torch.allclose(flux[:n_interior], torch.zeros_like(flux[:n_interior]), atol=1e-14)
    # 两张 y 壁面的阻力同号：flux_x = +8*U/Re*A
    is_y = faces.normal[n_interior:, 1].abs() > 0.5
    boundary = flux[n_interior:]
    expected = 8.0 * speed / _RE * faces.area[n_interior:][is_y]
    assert torch.allclose(boundary[is_y, 1], expected, rtol=1e-10, atol=1e-12)


def test_without_ghost_wall_friction_is_missing() -> None:
    """对照：不给 ghost 时壁面剪应力为零 —— 这就是必须做 no-slip ghost 的理由。

    同一均匀流、同一网格，只差 ``ghost`` 参数：有它时壁面有摩擦，没它时通量全零。
    把这个对比写成测试，是为了让「忘了传 ghost」这种接线错误有一个确定的失败信号。
    """
    mesh = _mesh()
    prim = _uniform_stream(mesh, 2.0)

    without = viscous_flux(prim, mesh.faces, mesh.cells, _model())

    assert torch.allclose(without, torch.zeros_like(without), atol=1e-14)


def test_ghost_is_passed_into_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    """接线回归：``ghost`` 必须传进 ``cell_gradient``，否则贴壁梯度退回半值口径。

    白盒断言，只钉「传没传」，数值精度由 ``test_gradient.py`` 那两条成对测试负责。
    没有这条，把 ``viscous_flux`` 里的 ``ghost=ghost_velocity`` 删掉**不会有任何测试
    失败**：既有的粘性断言都用均匀场（内部面梯度本就为零）或靠法向差商（由 ghost 直接
    给出），恰好绕开了「单元梯度的边界面值」这一处。
    """
    mesh = _mesh()
    prim = _uniform_stream(mesh, 2.0)
    ghost = _no_slip_ghost(mesh, prim)

    seen: list[torch.Tensor | None] = []
    real = viscous_module.cell_gradient

    def spy(
        q: torch.Tensor,
        faces: Faces,
        cells: Cells,
        *,
        method: str = "green_gauss",
        exponent: float = 3.0,
        ghost: torch.Tensor | None = None,
    ) -> torch.Tensor:
        seen.append(ghost)
        return real(q, faces, cells, method=method, exponent=exponent, ghost=ghost)

    monkeypatch.setattr(viscous_module, "cell_gradient", spy)

    viscous_flux(prim, mesh.faces, mesh.cells, _model(), ghost=ghost)

    # 速度一次、温度一次；两份 ghost 都不能是 None
    assert len(seen) == 2
    velocity_ghost, temperature_ghost = seen
    assert velocity_ghost is not None
    assert temperature_ghost is not None
    assert velocity_ghost.shape == ghost.vel.shape
    assert temperature_ghost.shape == (ghost.vel.shape[0], 1)


def _skewed_pair() -> tuple[Faces, Cells]:
    """一对**歪斜**相邻单元：中心连线与面法向不平行。

    ``d = (1, 0.5, 0)``、``n = (0, 1, 0)``，故 ``cosθ = d̂·n ≈ 0.447``。这正是非正交
    修正要处理的几何 —— 结构化正交网格上 ``cosθ = 1``，修正项恒为零，什么都测不出来。
    """
    dtype = DEFAULT_RUNTIME.tensor([0.0]).dtype
    faces = Faces(
        owner=torch.tensor([0]),
        neighbor=torch.tensor([1]),
        area=torch.tensor([1.0], dtype=dtype),
        normal=torch.tensor([[0.0, 1.0, 0.0]], dtype=dtype),
        center=torch.tensor([[0.5, 0.25, 0.0]], dtype=dtype),
        is_boundary=torch.tensor([False]),
    )
    cells = Cells(
        volume=torch.tensor([1.0, 1.0], dtype=dtype),
        center=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.5, 0.0]], dtype=dtype),
    )
    return faces, cells


def test_skewed_face_gradient_is_exact_for_linear_field() -> None:
    """歪斜网格上，线性场的法向梯度必须**精确**（这是修正的全部意义）。

    取 ``phi = 2x + 3y``，则 ``∇φ = (2,3,0)``、``∇φ·n = 3``（``n = (0,1,0)``）。

    旧的「差商除以投影距离」给出 ``(φ_R-φ_L)/(d·n) = 3.5/0.5 = 7``——高估 2.33 倍，
    正是 ``1/cos²θ``（``cosθ = 0.447``）。新的分解给出正交项 1.399 + 修正项 1.601 = 3。
    """
    faces, cells = _skewed_pair()
    field = torch.tensor([[0.0], [3.5]], dtype=torch.float64)  # φ = 2x + 3y
    grad_face = torch.tensor([[2.0, 3.0, 0.0]], dtype=torch.float64)

    got = _face_normal_gradient(field, faces, cells, grad_face=grad_face)

    assert float(got[0, 0]) == pytest.approx(3.0, rel=1e-12)


def test_skewed_correction_matters_for_vector_fields() -> None:
    """向量场同样精确 —— 逐分量走的是同一条逻辑，但广播维容易写错（曾经写错过一次）。

    速度取线性场 ``u = (2x+3y, x-4y, 0)``，则 ``∂u_b/∂n`` 对 b=0 是 3、对 b=1 是 -4。
    """
    faces, cells = _skewed_pair()
    # 单元 0 在原点，单元 1 在 (1,0.5)；u_b 在两个中心上的值
    u0 = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64)
    u1 = torch.tensor([[3.5, -1.0, 0.0]], dtype=torch.float64)  # 2+1.5=3.5, 1-2=-1
    field = torch.cat([u0, u1], dim=0)
    # 线性场的精确梯度张量：G[a,b] = ∂u_b/∂x_a
    grad_face = torch.tensor(
        [[[2.0, 1.0, 0.0], [3.0, -4.0, 0.0], [0.0, 0.0, 0.0]]], dtype=torch.float64
    )

    got = _face_normal_gradient(field, faces, cells, grad_face=grad_face)

    assert float(got[0, 0]) == pytest.approx(3.0, rel=1e-12)
    assert float(got[0, 1]) == pytest.approx(-4.0, rel=1e-12)
    assert float(got[0, 2]) == pytest.approx(0.0, abs=1e-15)


def test_orthogonal_face_has_no_nonorthogonal_correction() -> None:
    """正交几何（``d̂ ∥ n``）上修正项必须**严格为零** —— 这保证既有正交算例不受影响。

    用真实的 ``build_structured`` 网格比手搓更能说明问题：那是所有现有算例用的几何。
    """
    mesh = _mesh()
    y = mesh.cells.center[:, 1]
    zero = torch.zeros_like(y)
    vel = torch.stack([1.76 * y, zero, zero], dim=1)
    grad_face = _to_faces(cell_gradient(vel, mesh.faces, mesh.cells), mesh.faces, mesh.cells)

    got = _face_normal_gradient(vel, mesh.faces, mesh.cells, grad_face=grad_face)
    n_interior = mesh.faces.n_interior

    # 内部面上 d̂ = n，法向梯度就是纯差商：Δu_x/Δy = 1.76
    assert torch.allclose(
        got[:n_interior, 0], torch.full((n_interior,), 1.76, dtype=got.dtype), atol=1e-12
    )
    # 无 ghost 时边界面必须是 0（无粘性边界通量）
    assert torch.allclose(got[n_interior:], torch.zeros_like(got[n_interior:]), atol=0.0)


def test_viscous_flux_supports_lsq_gradient() -> None:
    """``gradient_method="lsq"`` 路径必须能跑通。

    在此之前只测试过默认的 ``green_gauss``。WLSQ 早已实现（``gradient.lsq_gradient``，
    对线性场精确、秩亏时回退 GG），但没有任何测试保证**粘性通量**这条路径接上了它 ——
    配置 ``[numerics].gradient = "lsq"`` 会通过 ``ViscousOperator.gradient_method``
    一路传到这里。

    线性场上 GG 与 LSQ 都对法向梯度精确，所以两者结果应当一致；这条断言同时说明
    「换算子不该改变已经精确的量」。
    """
    mesh = _mesh()
    prim = _field(mesh, slope=1.3, temperature_slope=1.0)
    model = _model()

    by_green_gauss = viscous_flux(prim, mesh.faces, mesh.cells, model)
    by_lsq = viscous_flux(prim, mesh.faces, mesh.cells, model, gradient_method="lsq")

    assert torch.allclose(by_lsq, by_green_gauss, rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------------------
# 薄片单元（大长宽比）—— 边界层第一层的形状
# ---------------------------------------------------------------------------


def _thin_slab(aspect: float) -> tuple[Faces, Cells]:
    """一对**极扁**的相邻单元：厚 ``h = 1/aspect``、宽 ``L = 1``，内部面在 ``y = h``。

    与 :func:`_skewed_pair` 互补：那个测「歪」（中心连线与法向不平行），这个测「扁」
    （长宽比大）。``dual_ellipsoid`` 边界层第一层是 2.9 µm 厚、长宽比 118，正是这种形状，
    而既有的粘性测试要么用均匀立方单元，要么用歪斜对，都覆盖不到它。
    """
    dtype = DEFAULT_RUNTIME.tensor([0.0]).dtype
    h = 1.0 / aspect
    width = 1.0
    faces = Faces(
        owner=torch.tensor([0]),
        neighbor=torch.tensor([1]),
        area=torch.tensor([width], dtype=dtype),
        normal=torch.tensor([[0.0, 1.0, 0.0]], dtype=dtype),
        center=torch.tensor([[0.0, h, 0.0]], dtype=dtype),
        is_boundary=torch.tensor([False]),
    )
    cells = Cells(
        volume=torch.tensor([width * h, width * h], dtype=dtype),
        center=torch.tensor([[0.0, 0.5 * h, 0.0], [0.0, 1.5 * h, 0.0]], dtype=dtype),
    )
    return faces, cells


@pytest.mark.parametrize("aspect", [1.0, 1.0e2, 1.0e3, 1.0e4])
def test_thin_slab_face_gradient_is_exact_for_linear_field(aspect: float) -> None:
    """薄片上线性场的法向梯度必须精确，且**与长宽比无关**。

    线性场 ⇒ Green–Gauss 在任意网格上都精确（散度定理），差商也精确。若薄片上出现
    ``1/h`` 量级的漂移，说明体积/面积口径或梯度装配在薄片形状上出了问题。
    """
    slope = 2.5
    faces, cells = _thin_slab(aspect)
    h = 1.0 / aspect
    field = torch.tensor([[slope * 0.5 * h], [slope * 1.5 * h]], dtype=torch.float64)
    grad_face = torch.tensor([[0.0, slope, 0.0]], dtype=torch.float64)

    got = _face_normal_gradient(field, faces, cells, grad_face=grad_face)

    assert float(got[0, 0]) == pytest.approx(slope, rel=1e-12)


@pytest.mark.parametrize("aspect", [1.0, 1.0e2, 1.0e3, 1.0e4])
def test_thin_slab_couette_flux_is_independent_of_aspect_ratio(aspect: float) -> None:
    """薄片上的 Couette 剪应力通量只由 ``μ·S`` 决定，**不随长宽比变化**。

    ``u = (S·y, 0, 0)``（切向），面法向 ``(0,1,0)`` ⇒ ``τ_xy = μ̂/Re · S``，动量 x 分量
    ``-(τ·n)_x·A = -(S/Re)·L``。几何多扁都不该改变这个值 —— 若实现里混入了 ``V`` 或
    ``1/h``，通量会随 ``aspect`` 漂移，这条会立刻报出来。
    """
    slope = 2.0
    reynolds = 50.0
    faces, cells = _thin_slab(aspect)
    h = 1.0 / aspect
    prim = Primitive(
        rho=torch.tensor([1.0, 1.0], dtype=torch.float64),
        vel=torch.tensor(
            [[slope * 0.5 * h, 0.0, 0.0], [slope * 1.5 * h, 0.0, 0.0]], dtype=torch.float64
        ),
        p=torch.tensor([1.0, 1.0], dtype=torch.float64),
        T=torch.tensor([1.0, 1.0], dtype=torch.float64),
    )

    flux = viscous_flux(prim, faces, cells, _model(reynolds))

    # 面积 A = L = 1；μ̂(T*=1) = 1 ⇒ 动量 x 分量 = -(S/Re)
    assert float(flux[0, 1]) == pytest.approx(-slope / reynolds, rel=1e-12)
    # 动量 y 分量（法向）应为 0：u_y ≡ 0，且 div 项 -2/3 μ(∇·u) 也为 0
    assert float(flux[0, 2]) == pytest.approx(0.0, abs=1e-15)
