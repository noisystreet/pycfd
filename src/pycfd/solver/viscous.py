"""面粘性通量（无量纲，一阶）。

NS 相对 Euler 多出的**通量**（`DATA_MODEL` §6 的口径：沿 ``+n`` 流出为正，已乘面积）：

.. math::

    F^{\\mathrm{vis}}_{\\mathrm{mom}}\\cdot n &= -\\tau\\cdot n \\\\
    F^{\\mathrm{vis}}_{E}\\cdot n &= -(\\tau\\cdot u)\\cdot n - k\\,\\nabla T\\cdot n

.. math::

    \\tau = \\frac{\\hat\\mu(\\hat T)}{Re}
           \\left(\\nabla u + (\\nabla u)^{T} - \\frac{2}{3}(\\nabla\\!\\cdot\\! u)I\\right),
    \\qquad
    k = \\frac{\\hat\\mu}{Re\\,Pr\\,(\\gamma-1)}

## 两个系数的来路（这两个 1/Re 与 1/(Re·Pr·(γ-1)) 是最容易写错的地方）

**应力。** ``tau`` 的尺度是 ``mu U/L``；除以压力尺度 ``p_ref = rho_ref U_ref^2`` 得
``mu_ref U_ref / (rho_ref U_ref^2 L_ref) = mu_ref/(rho_ref U_ref L_ref) = 1/Re``
（``L_ref ≡ 1``）。所以无量纲应力就是 ``tau_hat = mu_hat/Re * (...)``。

**导热。** 能量通量的尺度是 ``rho_ref U_ref^3``；``k grad T`` 的尺度是
``k_ref T_ref / L_ref``。用 ``k_ref = mu_ref c_p / Pr`` 与 ``c_p T_ref = gamma R T_ref/(gamma-1)
= U_ref^2/(gamma-1)``：

::

    (k_ref * T_ref / L_ref) / (rho_ref * U_ref^3)
        = 1/Re * 1/Pr * 1/(gamma-1)

注意这里的 ``gamma-1`` **不是**可选的：漏了它，导热项会偏大 ``(gamma-1)`` 倍（空气约 2.5 倍）。

## 数值做法：面梯度插值 + 法向梯度（含非正交修正）

单元梯度由 :func:`pycfd.solver.gradient.cell_gradient` 给出，再用与梯度模块**同一份**
投影比权重搬到面中心；随后把面梯度里**沿法向的那一列/分量**替换成面法向差商
``(phi_R - phi_L)/(Δ·n)``（over-relaxed 修正）。

为什么必须替换：只用插值梯度会在边界单元上退化 —— GG 在端部单元看到的两个边界面都取
owner 值，闭合面积分只积到一半，线性场的梯度被压成 1/2（实测 ``du/dy: 1.76 → 0.88``）。
那个误差经插值污染**相邻内部面**的应力，而内部面才是主体。替换后 Couette 应力与线性
导热通量都处处等于解析值 —— 这两条就是 ``tests/test_viscous.py`` 的断言。

已知局限（**明确记录，不静默**）：

1. **歪斜网格的精度取决于所选梯度算子**。面法向梯度已按 Ferziger–Perić 分解成
   「正交差商 + 非正交修正」，线性场在任意歪斜网格上精确（有测试）。但修正项里的
   ``∇̄φ`` 来自 ``cell_gradient``，默认是 Green–Gauss；GG 在歪斜网格上不是严格二阶
   （见 `gradient.py` 的说明）。**非结构算例可以配 ``[numerics].gradient = "lsq"``
   换成逆距离加权最小二乘**（对线性场精确、秩亏回退 GG），它会经
   :attr:`ViscousOperator.gradient_method` 一路传到这里。结构化网格禁止配该键
   （正交网格上 GG 已经够用），所以那边固定走 GG。
2. **边界面：给了 ghost 用真实差商，没有 ghost 则退化**。``integrate`` 只要拿到
   ``boundary_regions`` 就会把 ``make_ghost_states_fn`` 的结果传进
   :class:`ViscousOperator`（正常路径）。此时 ``wall_no_slip`` 的 ghost 是
   ``u_ghost = -u_owner``，法向差商非零，**壁面摩擦与壁面热流都在**；Couette 用例钉住了
   剪切应力等于解析值。只有 ``regions=None``（不配边界）时才退回「owner 梯度外推 +
   法向导数置零」，那时壁面无摩擦 —— 这是有意的降级，不是缺陷。
3. **面粘度取面温度**。``mu_hat(T_hat)`` 是高度非线性的，用面温度而非两侧平均的温度
   更自洽（面温度本身就是两侧状态的插值），但严格做法需要迭代。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.mesh.cells import Cells
from pycfd.mesh.topology import Faces
from pycfd.solver.assemble import ViscousFluxes
from pycfd.solver.bc import GhostStatesFn
from pycfd.solver.eos import IdealGas
from pycfd.solver.gradient import cell_gradient, interpolation_weight
from pycfd.solver.state import N_DIM, N_VARS, Conserved, Primitive
from pycfd.solver.viscosity import Sutherland


@dataclass(frozen=True, slots=True)
class ViscousModel:
    """粘性通量的模型参数（**全部无量纲**，可直接进数值路径）。

    Attributes:
        reynolds: ``Re = rho_ref U_ref L_ref / mu_ref``，须 ``> 0``。
        prandtl: ``Pr``，须 ``> 0``。
        gamma: 比热比，须 ``> 1``（能量通量里的 ``1/(gamma-1)``）。
        sutherland: 无量纲 Sutherland 模型 ``mu_hat(T_hat)``；``None`` 表示**常数粘度**
            ``mu_hat ≡ 1``（即 ``mu = mu_ref``）。

    Note:
        打包成对象而不是四个平铺参数，一是 ``viscous_flux`` 的参数预算，二是这四项
        **必须同时出现**：漏任何一个都会让通量静默错一个量级，而不是报错。
    """

    reynolds: float
    prandtl: float
    gamma: float
    #: ``None`` = 常数粘度（``mu_hat = 1``）。**注意这与"Pr 是不是常数"无关**：Pr 一直
    #: 是算例给的常数；随温度变的是 ``mu_hat``。所以"常数 k"要求的是常数 ``mu_hat``。
    sutherland: Sutherland | None = None

    def dynamic_viscosity(self, temperature: torch.Tensor) -> torch.Tensor:
        """无量纲动力粘度 ``mu_hat(T_hat)``；常数粘性时与温度无关，恒为 1。"""
        if self.sutherland is None:
            return torch.ones_like(temperature)
        return self.sutherland(temperature)

    def __post_init__(self) -> None:
        if not self.reynolds > 0.0:
            raise ValueError(f"Re 必须 > 0，收到 {self.reynolds!r}")
        if not self.prandtl > 0.0:
            raise ValueError(f"Pr 必须 > 0，收到 {self.prandtl!r}")
        if not self.gamma > 1.0:
            raise ValueError(f"gamma 必须 > 1，收到 {self.gamma!r}")


@dataclass(frozen=True, slots=True)
class ViscousOperator:
    """把「算一次粘性通量」所需的全部依赖打包，对外表现为 ``状态 → ViscousFluxes``。

    Attributes:
        faces: 面拓扑（内部面在前）。
        cells: 单元几何（体积与中心）。
        model: 粘性参数。
        gamma: 比热比（用于从守恒量还原温度）。
        ghost: 边界 ghost 状态函数；给出时壁面才有摩擦。
        gradient_method: 传给 :func:`cell_gradient` 的算子名。

    Note:
        做成**可调用对象**而不是一次性张量，是因为粘性通量依赖当前状态（梯度随状态变），
        RK 每个阶段都必须重算 —— 跨阶段缓存会静默引入一层时间误差，而且看不出来。
        参数打包也是必需的：``viscous_flux`` 已有 6 个参数，再往 stepper 里平铺会撞
        复杂度门禁。
    """

    faces: Faces
    cells: Cells
    model: ViscousModel
    gamma: float
    ghost: GhostStatesFn | None = None
    gradient_method: str = "green_gauss"

    def fluxes(self, conserved: Conserved) -> ViscousFluxes:
        """当前状态下的粘性面通量。"""
        eos = IdealGas(gamma=self.gamma)
        prim = eos.primitive(conserved)
        ghost_prim = None
        if self.ghost is not None:
            ghost_q = self.ghost(conserved)
            # volume 只是 Conserved 的必填字段，这里只借它转成 Primitive。
            placeholder = torch.ones(ghost_q.shape[0], dtype=ghost_q.dtype, device=ghost_q.device)
            ghost_prim = eos.primitive(Conserved(q=ghost_q, volume=placeholder))
        return ViscousFluxes(
            viscous_flux(
                prim,
                self.faces,
                self.cells,
                self.model,
                ghost=ghost_prim,
                gradient_method=self.gradient_method,
            )
        )


def viscous_flux(
    prim: Primitive,
    faces: Faces,
    cells: Cells,
    model: ViscousModel,
    *,
    ghost: Primitive | None = None,
    gradient_method: str = "green_gauss",
) -> torch.Tensor:
    """面粘性通量，``(n_faces, N_VARS)``，**已乘面积**，沿 ``+n``（owner → neighbor）。

    Args:
        prim: 单元中心原始量（无量纲），提供 ``vel`` 与 ``T``。
        faces: 面拓扑，须满足「内部面在前」。
        cells: 单元几何（体积与中心）。
        model: 粘性参数。
        ghost: 边界面外侧的原始量（``(n_boundary_faces,)``，顺序同
            ``faces.owner[n_interior:]``）。给出时边界面用**真实法向差商**
            ``(phi_ghost - phi_owner)/d``，无滑移壁因此产生剪应力；不给时边界面退回
            「法向导数置零」（无摩擦）。这是 ``wall`` 与 ``wall_no_slip`` 的分水岭。
        gradient_method: 传给 :func:`cell_gradient` 的算子名。

    Returns:
        与 ``prim.rho`` 同 dtype/device。质量分量为 **0**（粘性不输运质量）；
        动量分量为 ``-tau·n·A``、能量分量为 ``(-(tau·u)·n - k∇T·n)·A``。
        直接与 :func:`pycfd.solver.assemble.assemble` 里的 HLLC 通量**相加**即得总通量。

    Note:
        边界面（``neighbor == -1``）在没有 ``ghost`` 时用 owner 单元梯度外推、法向导数
        置零（无摩擦）；给了 ``ghost`` 则改用 ghost 与 owner 之间的差商，壁面摩擦恢复。
        ghost 单元中心按面镜像取，故法向距离是「面心到 owner 中心」的两倍。
    """
    # ghost 在这里就解开：梯度重构与下面的面心平均必须用**同一份** ghost，
    # 否则贴壁单元会拿到「面值按 ghost 平均、梯度按零梯度」两套口径。
    ghost_velocity = None if ghost is None else ghost.vel
    ghost_temperature = None if ghost is None else ghost.T.unsqueeze(1)
    # 边界面面值取 (owner + ghost)/2（见 `gradient.face_values`）：不给 ghost 时贴壁单元
    # 的 Green–Gauss 梯度会被系统性压掉一半，而那半个梯度正是非正交修正项里
    # ``∇̄φ`` 的切向部分要用的东西。
    grad_vel = cell_gradient(prim.vel, faces, cells, method=gradient_method, ghost=ghost_velocity)
    grad_temperature = cell_gradient(
        prim.T.unsqueeze(1),
        faces,
        cells,
        method=gradient_method,
        ghost=ghost_temperature,
    ).squeeze(-1)

    # 搬到面中心：与梯度模块同一份投影比权重。
    vel_face = _to_faces(prim.vel, faces, cells)
    temperature_face = _to_faces(prim.T.unsqueeze(1), faces, cells).squeeze(-1)

    # 边界面的面心值必须用 ghost 平均（_to_faces 在边界退化成取 owner）。
    if ghost is not None:
        vel_face = _average_boundary_with_ghost(vel_face, prim.vel, faces, ghost.vel)
        temperature_face = _average_boundary_with_ghost(temperature_face, prim.T, faces, ghost.T)
    grad_vel_face = _to_faces(grad_vel, faces, cells)
    grad_temperature_face = _to_faces(grad_temperature, faces, cells)

    # 关键一步：把面梯度的**法向分量**换成面法向差商。
    #
    # 差商 (φ_R-φ_L)/(Δ·n) 对线性场精确，也是壁面摩擦与壁面热流的唯一来源。上面已把
    # 边界面面值换成 (owner+ghost)/2，贴壁单元的 GG 梯度不再被压掉一半；这里的替换仍然
    # 必要 —— 它逐面保证「面梯度的法向分量」与 ghost 差商一致，而插值出来的法向分量还
    # 要再叠一层 GG 在歪斜网格上的误差（见 `gradient.py` 的已知精度限制）。
    grad_vel_face = _set_normal_derivative(
        grad_vel_face,
        _face_normal_gradient(
            prim.vel, faces, cells, grad_face=grad_vel_face, ghost=ghost_velocity
        ),
        faces.normal,
    )
    grad_temperature_face = _set_normal_derivative(
        grad_temperature_face,
        _face_normal_gradient(
            prim.T.unsqueeze(1),
            faces,
            cells,
            grad_face=grad_temperature_face,
            ghost=ghost_temperature,
        ).squeeze(-1),
        faces.normal,
    )

    # mu_hat(T_hat)/Re：面温度上的粘度。Sutherland 对非正温度会抛错，此处温度来自
    # EOS 的 p/rho，正性由求解器的正性修正保证。
    dynamic = model.dynamic_viscosity(temperature_face) / model.reynolds

    stress_dot_normal = _stress_dot_normal(grad_vel_face, dynamic, faces.normal)
    conduction = (dynamic / (model.prandtl * (model.gamma - 1.0))) * (
        grad_temperature_face * faces.normal
    ).sum(dim=-1)

    area = faces.area.unsqueeze(1)
    flux = torch.zeros((len(faces), N_VARS), dtype=prim.rho.dtype, device=prim.rho.device)
    # 通量里是 -tau·n（NS 的粘性项以 -tau 进入通量），传导项是 -k∇T·n（q = -k∇T）。
    flux[:, 1:4] = -stress_dot_normal * area
    flux[:, 4] = (-(stress_dot_normal * vel_face).sum(dim=-1) - conduction) * area[:, 0]
    return flux


def _average_boundary_with_ghost(
    face_values: torch.Tensor,
    cell_values: torch.Tensor,
    faces: Faces,
    ghost_values: torch.Tensor,
) -> torch.Tensor:
    """把**边界面**的面心值改成 ``(owner + ghost)/2``。

    :func:`_to_faces` 依赖 owner/neighbor 两侧插值，而边界面没有 neighbor，会退化成
    直接取 owner 值。于是静止无滑移壁上的面心速度 = ``u_owner`` ≠ 0，能量通量里的
    ``-(τ·u_face)·n`` 就凭空做功：壁面剪应力 τ_w 是真实的（法向差商给了正确的 τ_w），
    乘上**本应为零**的壁面速度，把动能当成对外输出抽走。

    无滑移壁的 ghost 速度是 ``-u_owner``（``bc._no_slip``），平均后恰为 0；对称面的
    ghost 只反法向分量，平均后法向为 0、切向保留 —— 两类壁都对。

    实测（四壁绝热封闭盒 + 均匀流，解析解 ``T_final = T0 + U²/2c_v``）：

    ==========  =============  ==============
    版本        T 偏差         总能量漂移
    ==========  =============  ==============
    修复前      −3.14%         +5.43%
    修复后      −0.87%         +3.33%
    ==========  =============  ==============

    两次都收敛到机器精度（残差 ~1e-15、u≡0），所以差异来自壁面通量本身。

    Args:
        face_values: ``(n_faces,)`` 或 ``(n_faces, k)``，来自 :func:`_to_faces`。
        cell_values: 对应的单元量（``(n_cells,)`` 或 ``(n_cells, k)``）。
        faces: 面拓扑，须满足「内部面在前」。
        ghost_values: 边界面 ghost 值，顺序同 ``faces.owner[n_interior:]``。

    Returns:
        与 ``face_values`` 同形的张量，仅边界面部分被替换。
    """
    n_interior = faces.n_interior
    if n_interior >= len(faces):
        return face_values
    out = face_values.clone()
    owner_boundary = faces.owner[n_interior:]
    out[n_interior:] = 0.5 * (cell_values[owner_boundary] + ghost_values)
    return out


def _face_normal_gradient(
    field: torch.Tensor,
    faces: Faces,
    cells: Cells,
    *,
    grad_face: torch.Tensor,
    ghost: torch.Tensor | None = None,
) -> torch.Tensor:
    """面法向梯度 ``(grad phi · n)_f``，含**非正交修正**。

    分解（Ferziger–Perić）：把法向梯度拆成「两点正交贡献」+「切向（非正交）修正」。

        grad(phi)·n = (phi_R - phi_L)/|d| · (n·d̂)  +  [∇̄phi - (∇̄phi·d̂)d̂]·n

    ``d = x_R - x_L`` 是两侧中心连线，``d̂`` 是其单位向量，``∇̄phi`` 是面心插值梯度。

    **为什么不能用「差商除以投影距离」**：``(phi_R-phi_L)/(d·n)`` 等价于假设 ``∇phi``
    平行于 ``n``，于是把**切向**变化也记进了法向 —— 歪斜网格上高估 ``1/cos²θ`` 倍
    （``cosθ = d̂·n``）。正交网格上 ``cosθ = 1``，两种写法完全相同。

    两条性质（都有测试）：

    1. ``d̂ ∥ n``（正交网格）时修正项恒为零，退化为纯差商 —— 与修正前的行为**一致**，
       所以既有的正交算例不受影响。
    2. 线性场在**任意歪斜**网格上都精确：代入 ``phi_R-phi_L = ∇phi·d`` 与
       ``∇̄phi = ∇phi``，两项相消后恰为 ``∇phi·n``。

    ``ghost`` 为 ``None`` 时只算内部面，边界面留 **0**（等价于零梯度 ghost，即无粘性
    边界通量）—— 与 :func:`viscous_flux` 在无 ghost 时的语义一致。

    ``field`` 是向量场（``(n_cells, 3)`` 的速度）时 ``grad_face`` 为 ``(n_faces, 3, 3)``，
    逐分量处理；是标量场（``(n_cells, 1)`` 的温度）时为 ``(n_faces, 3)``。
    """
    n_interior = faces.n_interior
    flat = field.reshape(field.shape[0], -1)
    out = torch.zeros((len(faces), *field.shape[1:]), dtype=field.dtype, device=field.device)

    if n_interior:
        owner = faces.owner[:n_interior]
        neighbor = faces.neighbor[:n_interior]
        out[:n_interior] = _normal_gradient_block(
            flat[neighbor] - flat[owner],
            cells.center[neighbor] - cells.center[owner],
            grad_face[:n_interior],
            faces.normal[:n_interior],
        )

    if ghost is not None:
        owner_boundary = faces.owner[n_interior:]
        # ghost 单元中心按面镜像：到 owner 中心的距离是「面心到 owner 中心」的两倍。
        to_ghost = 2.0 * (faces.center[n_interior:] - cells.center[owner_boundary])
        ghost_flat = ghost.reshape(ghost.shape[0], -1)
        out[n_interior:] = _normal_gradient_block(
            ghost_flat - flat[owner_boundary],
            to_ghost,
            grad_face[n_interior:],
            faces.normal[n_interior:],
        )

    return out


def _normal_gradient_block(
    delta: torch.Tensor,
    displacement: torch.Tensor,
    grad_face: torch.Tensor,
    normal: torch.Tensor,
) -> torch.Tensor:
    """一组面的 ``∇phi·n``：正交差商 + 非正交修正（见 :func:`_face_normal_gradient`）。"""
    # 用 sqrt(sum(d^2)) 而不是 Tensor.norm：后者的类型存根在 basedpyright 下返回
    # partially-unknown，会连带把下游全染成 Unknown。
    length = torch.sqrt((displacement * displacement).sum(dim=-1))
    # 零长度（退化几何）时没有可用方向：差商与修正都归零，而不是产生 inf/nan。
    safe_length = torch.where(length > 0.0, length, torch.ones_like(length))
    direction = displacement / safe_length.unsqueeze(-1)
    projection = (normal * direction).sum(dim=-1)

    # 正交贡献：(phi_R - phi_L)/|d| * (n·d̂)，沿分量维广播
    orthogonal = delta / safe_length.unsqueeze(-1) * projection.unsqueeze(-1)

    if grad_face.ndim == 2:
        # 标量场：(n_faces, 3) → 单分量（保持 (n_faces, 1) 的尾形状，与 field 一致）
        along = (grad_face * direction).sum(dim=-1)
        corrected = grad_face - along.unsqueeze(-1) * direction
        return orthogonal + (corrected * normal).sum(dim=-1).unsqueeze(-1)

    # 向量场：(n_faces, 3, 3)，[a, b] = ∂phi_b/∂x_a，逐分量做同一件事。
    # direction 必须沿**方向维**（dim=1）广播：用 unsqueeze(-1) 得到 (nf,3,1)，
    # 这样 [a, b] 处取的是 d̂_a；写成 unsqueeze(1) 会取成 d̂_b，把"沿 d̂ 的导数"
    # 错算成"对第 b 个分量的方向"，正交网格上都会冒出非零修正项。
    along = (grad_face * direction.unsqueeze(-1)).sum(dim=1)
    corrected = grad_face - along.unsqueeze(1) * direction.unsqueeze(-1)
    return orthogonal + (corrected * normal.unsqueeze(-1)).sum(dim=1)


def _set_normal_derivative(
    field: torch.Tensor, target: torch.Tensor, normal: torch.Tensor
) -> torch.Tensor:
    """把 ``field`` 沿 ``n`` 的导数替换成 ``target``，其余分量保持不变。

    对张量 ``G[a, b] = d u_b / d x_a`` 是 ``G += (target - G·n)_b * n_a``；对向量
    ``h_a = dT/dx_a`` 是 ``h += (target - h·n) * n``。两者都满足「替换后 ``·n`` 精确
    等于 ``target``」，也就是 over-relaxed 修正的标准形式。
    """
    if field.ndim == 2:
        current = (field * normal).sum(dim=-1)
        return field + (target - current).unsqueeze(-1) * normal
    current = (field * normal.unsqueeze(-1)).sum(dim=1)
    return field + (target - current).unsqueeze(1) * normal.unsqueeze(-1)


def _to_faces(field: torch.Tensor, faces: Faces, cells: Cells) -> torch.Tensor:
    """把单元量 ``(n_cells, ...)`` 搬到面中心 ``(n_faces, ...)``。

    内部面按投影比插值（非均匀网格上 ``w != 0.5``）；边界面取 owner 值，与
    「零梯度 ghost」一致。
    """
    n_interior = faces.n_interior
    flat = field.reshape(field.shape[0], -1)

    if n_interior:
        owner = faces.owner[:n_interior]
        neighbor = faces.neighbor[:n_interior]
        weight = interpolation_weight(faces, cells).unsqueeze(1)
        interior = flat[owner] + weight * (flat[neighbor] - flat[owner])
    else:
        interior = flat[:0]

    boundary = flat[faces.owner[n_interior:]]
    stacked = torch.cat([interior, boundary], dim=0)
    return stacked.reshape((-1, *field.shape[1:]))


def _stress_dot_normal(
    grad_vel: torch.Tensor, dynamic: torch.Tensor, normal: torch.Tensor
) -> torch.Tensor:
    """``tau·n``，``(n_faces, 3)``。

    ``grad_vel[..., a, b] = d u_b / d x_a``（与 ``green_gauss`` 的 ``(3, n_vars)`` 布局一致），
    所以 ``∇u + (∇u)^T`` 是 ``grad + grad^T``，散度是迹。
    """
    deviatoric = grad_vel + grad_vel.transpose(1, 2)
    divergence = grad_vel.diagonal(dim1=1, dim2=2).sum(dim=-1)
    # 对角减项做成 (n_faces, 3, 3)：``diag_embed`` 收到 (n, 3) 才返回批对角阵，
    # 直接喂 1D 会得到一个 (n, n) 方阵 —— 那是把标量当成了整矩阵。
    trace_correction = (2.0 / 3.0) * dynamic * divergence
    isotropic = torch.diag_embed(trace_correction.unsqueeze(-1).expand(-1, N_DIM))
    stress = dynamic.reshape(-1, 1, 1) * deviatoric - isotropic
    assert stress.shape[-1] == N_DIM
    return (stress * normal.unsqueeze(-1)).sum(dim=1)
