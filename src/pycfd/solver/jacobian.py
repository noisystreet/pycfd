"""块 Jacobian 装配（M3，docs/DATA_MODEL.md §8）。

**为什么不是 ``jacrev(整个 residual)``**：`docs/DATA_MODEL.md` §8 的草图是
``jacrev(vmap(residual_fn))`` 返回 ``(nc,5,5)``，但那只覆盖**块对角**。若直接对整个
残差向量求导，产出的是 ``(5·nc) × (5·nc)`` 的**稠密**矩阵，规模 O(n²)。实测
（`agent_space/probe_jacrev.py`，f64 CPU，1D 单元链）：

===========  ==================  ==========
单元数        稠密矩阵规模         耗时
===========  ==================  ==========
32           160 × 160           7.1 ms
128          640 × 640           35.9 ms
512          2560 × 2560         895.9 ms
===========  ==================  ==========

128→512 单元只放大 4 倍，耗时涨 25 倍 —— 严格 O(n²)。外推到平板细网格（399 168 单元）
是数十小时一次。**所以隐式路径不能依赖「整残差求导」。**

**实际做法**：利用本仓的面-单元散射架构（决策 D5）拆成面级一阶导数：

.. math::

    J_f^{L} = \\frac{\\partial (F\\cdot n)_f A_f}{\\partial q_L}, \\qquad
    J_f^{R} = \\frac{\\partial (F\\cdot n)_f A_f}{\\partial q_R}

每条面两个 5×5 块，代价 O(n_faces)，全程不形成全局矩阵。再由
:func:`pycfd.solver.linalg.sparse.incident_faces` 散射出块对角与邻块 ——
结构与 :func:`pycfd.solver.assemble.assemble` 同构，符号逐项对齐（见
:func:`apply` 的推导注释）。

.. warning::
   **这是「一阶 Jacobian」**：块取自**一阶**面状态（``q_L = q_owner``、
   ``q_R = q_neighbor``），不含 MUSCL 重构对邻居的依赖。这是隐式 CFD 的标准做法
   （defect correction：隐式算子用一阶近似，残差仍用高阶），代价是收敛率而非正确性
   —— 稳态解由残差决定，不受此影响。放宽这一条要等 dual-time 落地后单独评估。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.eos import IdealGas
from pycfd.solver.flux import FluxFn, hllc_flux
from pycfd.solver.flux.hllc import face_states as first_order_states
from pycfd.solver.state import N_VARS, Conserved
from pycfd.solver.viscous import ViscousModel, ViscousOperator


@dataclass(frozen=True, slots=True)
class BlockJacobian:
    """块 Jacobian：块对角 + 每条内部面的两个邻块。

    Attributes:
        diag: ``(n_cells, 5, 5)``，``∂R_i/∂U_i``（已除体积、已含符号）。
        left: ``(n_interior, 5, 5)``，``∂(F·n·A)/∂q_L``，**未除体积、未取负** ——
            这是面相量，散射方式由 :func:`apply` 决定。
        right: ``(n_interior, 5, 5)``，``∂(F·n·A)/∂q_R``。
        boundary_owner: ``(n_boundary, 5, 5)``，边界面 ``∂(F·n·A)/∂q_owner``。

    Note:
        ``left`` / ``right`` 保持面相量的原始形态（不预先除体积），因为同一条面会同时
        贡献给 owner 与 neighbor，而两侧体积不同 —— 预先除体积就得分两份存。

        ``boundary_owner`` 是 ``J_L + J_R`` 的**和**，不是 ``J_L``：零梯度 ghost 下
        ``q_R = q_L = q_owner``，两侧同时随 owner 变，只取 ``J_L`` 会漏掉一半
        （``tests/test_jacobian.py`` 的 matvec 用例就是靠这一项抓到初版的漏算）。
    """

    diag: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    boundary_owner: torch.Tensor

    def __post_init__(self) -> None:
        for name in ("diag", "left", "right", "boundary_owner"):
            t = getattr(self, name)
            if t.ndim != 3 or t.shape[1:] != (N_VARS, N_VARS):
                raise ValueError(f"{name} 必须是 (n, {N_VARS}, {N_VARS})，收到 {tuple(t.shape)}")


def _flux_one_face(
    q_left: torch.Tensor,
    q_right: torch.Tensor,
    normal: torch.Tensor,
    area: torch.Tensor,
    gamma: float,
    flux: FluxFn,
) -> torch.Tensor:
    """单条面的通量，返回 ``(5,)``。

    面通量实现按 ``(n_faces, ...)`` 批量写；这里补一维批轴再取回，好让
    ``jacrev`` 看到「5 个输入 → 5 个输出」的纯量映射。
    """
    out = flux(
        q_left.reshape(1, N_VARS),
        q_right.reshape(1, N_VARS),
        normal.reshape(1, 3),
        area.reshape(1),
        gamma=gamma,
    )
    return out[0]


def _blocks_per_face(
    q_left: torch.Tensor,
    q_right: torch.Tensor,
    normal: torch.Tensor,
    area: torch.Tensor,
    gamma: float,
    flux: FluxFn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """**单条面**的两个 5×5 块。此函数整体被 ``vmap`` 到全部面上。

    四个几何/状态参数都必须作为 ``vmap`` 的映射输入传进来，**不能靠闭包捕获整批
    张量** —— 闭包里拿到的是 ``(n_faces, ...)``，套上 vmap 后每个 lane 仍会看到全量，
    形状对不上（或更糟：静默算错）。
    """

    def flux_of_left(ql: torch.Tensor) -> torch.Tensor:
        return _flux_one_face(ql, q_right, normal, area, gamma, flux)

    def flux_of_right(qr: torch.Tensor) -> torch.Tensor:
        return _flux_one_face(q_left, qr, normal, area, gamma, flux)

    return (
        torch.func.jacrev(flux_of_left)(q_left),
        torch.func.jacrev(flux_of_right)(q_right),
    )


def _face_blocks(
    q_left: torch.Tensor,
    q_right: torch.Tensor,
    normal: torch.Tensor,
    area: torch.Tensor,
    gamma: float,
    flux: FluxFn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """批量求每条面的 ``∂(F·n·A)/∂q_L`` 与 ``∂/∂q_R``，各 ``(n,5,5)``。"""
    left, right = torch.func.vmap(_blocks_per_face, in_dims=(0, 0, 0, 0, None, None))(
        q_left, q_right, normal, area, gamma, flux
    )
    return left, right


def _viscous_stiffness(
    state: Conserved,
    faces: Faces,
    *,
    model: ViscousModel,
    gamma: float,
) -> torch.Tensor:
    """每单元的粘性刚度 ``s_i``（1/时间），加进块对角。

    按 Blazek *CFD: Principles and Applications* (3rd ed) 的 LU-SGS 配方：

    - **式 (6.19)**：粘性谱半径（逐方向）``r̂v = max(4/3, γ/Pr)·(μ/ρ)·S²/Ω``；
    - **式 (6.51)**：对角块里粘性只以 ``Āv·S ≈ r̂v`` 出现，**不进 L/U 的支撑**。

    这正是"粘性只取对角项"的标准做法，也是它能在不扩支撑的前提下压住 ``I/Δτ`` 的原因：
    粘性刚度是**局部**的（只依赖单元自己的面环），所以一个标量加到对角就够。

    换算到本仓的口径注意两件事：

    1. ``R = dU/dt`` 已除体积，故对角是 1/时间，且**粘性刚度以负号进入**
       ``∂R/∂U``（扩散是阻尼项）；
    2. ``BlockLusgs`` 用 ``jacobian_sign = -1``，即 ``d = -diag + I/Δτ``，
       于是这里的 ``-s`` 正好变成 ``d += s`` 的正阻尼。

    .. math::

        s_i = \\Big\\max\\Big(\\tfrac{4}{3}, \\tfrac{\\gamma}{Pr}\\Big)
              \\; \\nu_i \\; \\frac{\\sum_{f \\ni i} A_f^2}{V_i^2}
              \\quad\\Longrightarrow\\quad
              \\texttt{diag}_i \\mathrel{-}= s_i I

    正交立方单元上 ``Σ A²/V² = 6/Δx²``，与逐方向 ``2·r̂v/Ω`` 三个方向相加同量级。

    Args:
        state: 当前守恒量（取 ``T``、``ρ`` 与 ``volume``）。
        faces: 面拓扑。
        model: 粘性参数（``Re`` / ``Pr`` / Sutherland）。
        gamma: 比热比。

    Returns:
        ``(n_cells,)``，单位 1/时间。恒为非负。
    """
    prim = IdealGas(gamma=gamma).primitive(state)
    kinematic = model.dynamic_viscosity(prim.T) / (model.reynolds * prim.rho)
    factor = max(4.0 / 3.0, gamma / model.prandtl)

    area_squared = faces.area * faces.area
    total = torch.zeros_like(state.volume)
    total.index_add_(0, faces.owner, area_squared)
    n_interior = faces.n_interior
    if n_interior:
        total.index_add_(0, faces.neighbor[:n_interior], area_squared[:n_interior])
    return factor * kinematic * total / (state.volume * state.volume)


def _convective_stiffness(
    state: Conserved,
    faces: Faces,
    *,
    gamma: float,
) -> torch.Tensor:
    """每单元的对流谱半径刚度 ``σ_i = Σ_f (|u·n| + a)_f A_f / V_i``（1/时间）。

    Blazek 3rd ed 式 (6.58) 的 ``(r̂c)_i``：对角块里对流部分以 ``½ω·σ_i·I`` 的形式
    提供**隐式耗散**，让 LU-SGS 在大 CFL 下保持对角占优。缺了这一项，CFL 一过 5 就会
    发散（本项目实测，见 ADR 0005 §7）。

    面谱半径取**两侧最大值**（与 ``cfl.py`` 的步长估计同一口径）：``owner`` 只是编号
    较小的单元，与「速度较大」无关，单侧取值会在间断处低估。

    Note:
        这段与 :func:`pycfd.solver.time.cfl.cfl_dt_per_cell` 里的谱半径计算是同一个
        定义。没有直接复用，是因为 ``jacobian`` 被 ``time.euler`` 依赖，反过来 import
        ``time.cfl`` 会经过 ``time/__init__`` 构成循环。**两者必须一致** —— 由
        ``tests/test_jacobian.py`` 里的一条交叉断言钉住（σ 与 ``cfl/Δτ`` 相等）。

    Returns:
        ``(n_cells,)``，单位 1/时间，恒为非负。
    """
    prim = IdealGas(gamma=gamma).primitive(state)
    sonic = torch.sqrt(gamma * prim.p / prim.rho)
    owner = faces.owner
    spectral = ((prim.vel[owner] * faces.normal).sum(dim=-1).abs() + sonic[owner]) * faces.area
    n_interior = faces.n_interior
    if n_interior:
        neighbor = faces.neighbor[:n_interior]
        other = (
            (prim.vel[neighbor] * faces.normal[:n_interior]).sum(dim=-1).abs() + sonic[neighbor]
        ) * faces.area[:n_interior]
        spectral = torch.cat([torch.maximum(spectral[:n_interior], other), spectral[n_interior:]])
    total = torch.zeros_like(state.volume)
    total.index_add_(0, owner, spectral)
    # 内部面**两侧都要累加** —— 与 cfl.cfl_dt_per_cell 同一口径（Blazek §6.1.4
    # Eq. 6.20/6.21：谱半径的求和遍历「该控制体的所有面」，与 owner/neighbor 标记无关）。
    # 只加 owner 侧会让 σ_i 少算约一半，即隐式耗散只有应有的一半，LU-SGS 在大 CFL 下
    # 对角占优不足。这条与步长估计的一致性由 test_jacobian 的交叉断言守着。
    if n_interior:
        total.index_add_(0, faces.neighbor[:n_interior], spectral[:n_interior])
    return total / state.volume


@dataclass(frozen=True, slots=True)
class Damping:
    """块对角上的两项阻尼。

    打包成容器只是为了不撞 ``build`` 的参数上限（6），两者语义独立：``viscous``
    是粘性谱半径刚度，``omega`` 是对流隐式耗散。都给 ``None`` 等于不阻尼。
    """

    viscous: ViscousOperator | None = None
    omega: float | None = None


@dataclass(frozen=True, slots=True)
class BoundaryGhost:
    """边界面 ghost 状态，以及它对 owner 的依赖权重。

    ``states`` 给定时，求偏导的线性化点就是真 ghost（``(n_boundary, 5)``）；
    ``None`` 表示零梯度（``q_ghost = q_owner``）。**线性化点必须用真 ghost** ——
    只调权重而 ``q_R`` 仍取 owner 拷贝，偏导还是在错误的点上算。

    ``gradient`` 是逐面的 ``∂q_ghost/∂q_owner``（``(n_boundary, 5, 5)``）：

    - ``I`` —— ghost 跟随 owner（``supersonic_outlet`` / 零梯度）；
    - ``0`` —— ghost 是外部常量，与内部无关（``inlet`` 的固定来流）；
    - 镜像类 —— ``wall_no_slip`` / ``symmetry`` 的可逆线性变换；
    - ``periodic`` —— 恒为零矩阵（ghost 来自对侧单元）。

    ``None`` 等价于逐面都是 ``I``（零梯度）。
    """

    states: torch.Tensor | None = None
    gradient: torch.Tensor | None = None


def build(
    state: Conserved,
    faces: Faces,
    *,
    gamma: float,
    flux: FluxFn = hllc_flux,
    damping: Damping | None = None,
    ghost: BoundaryGhost | None = None,
) -> BlockJacobian:
    """装配块 Jacobian（一阶）。

    Args:
        state: 线性化点处的守恒量。
        faces: 面拓扑，须满足「内部面在前」。
        gamma: 比热比。
        flux: 无粘面的数值通量，需与残差装配用的一致，否则 Jacobian 与残差不匹配
            （收敛会变慢而不是报错 —— 这类不一致最难查）。
        viscous: 粘性算子。给出时**只把粘性刚度加到块对角**（Blazek 6.19/6.51 的
            谱半径近似），``left`` / ``right`` 仍是纯无粘的 —— 粘性通量依赖梯度，
            精确求导要把支撑扩到两跳，而谱半径近似已足够压住 ``I/Δτ``。
        omega: 过松弛参数（Blazek 6.52/6.58 的 ``ω``，经典取值 ``1 < ω < 2``）。
            给出时把对流谱半径 ``½ω·σ_i`` 也加到块对角，提供**隐式耗散**让大 CFL 下
            对角占优。``None`` = 不开，行为与之前逐位一致。
        ghost_states: 边界面外部状态 ``(n_boundary, 5)``，须与残差侧
            ``face_states.ghost(conserved)`` 给出的一致。``None`` 表示零梯度
            （``q_ghost = q_owner``）。**线性化点必须用真 ghost** —— 只改
            ``boundary_linearization`` 而对 ``q_R`` 仍取 owner 拷贝，求出的偏导
            是在错误的点上算的，对账照样不过。
        boundary_linearization: 边界面 ghost 对 owner 的依赖方式，决定
            ``∂q_ghost/∂q_owner``：

            - ``"zero_gradient"``（默认）：``q_ghost = q_owner``，故
              ``∂q_ghost/∂q_owner = I``，边界面贡献是 ``J_L + J_R``。对应
              ``supersonic_outlet`` / 无 BC 的缺省路径。
            - ``"fixed"``：ghost 由外部给定、与内部无关，``∂q_ghost/∂q_owner = 0``，
              边界面贡献只剩 ``J_L``。对应 ``inlet`` / 固定来流。

    注意 ``"fixed"`` 不是可有可无的精度修饰：残差侧在有 ``face_states.ghost`` 时
    **本来就用真 ghost**（``assemble.py``），若这里仍按零梯度，LHS 与 RHS 就是两个
    不同的 Jacobian —— modified Newton，收敛变慢而不报错。

    镜像类 ghost（``wall_no_slip`` / ``symmetry`` / ``pair``）的
    ``∂q_ghost/∂q_owner`` **非零**，需要逐面求导接口，尚未支持；
    给这类 BC 传 ``"zero_gradient"`` 会低估而非高估耦合。

    Returns:
        :class:`BlockJacobian`。

    Note:
        边界面按**零梯度**（ghost = owner 拷贝）处理，即 ``q_R = q_L = q_owner``。
        于是边界面通量对 owner 的导数必须**同时**包含对 ``q_L`` 与 ``q_R`` 两项 ——
        这是初版漏掉的地方，:func:`apply` 与 block 对账会立刻发现。

        粘性对边界面的贡献（壁面摩擦）尚未进块对角，属已知缺口。
    """
    n_interior = faces.n_interior
    q = state.q
    owner = faces.owner[:n_interior]
    neighbor = faces.neighbor[:n_interior]

    q_left, q_right = first_order_states(q, owner, neighbor)
    left, right = _face_blocks(
        q_left, q_right, faces.normal[:n_interior], faces.area[:n_interior], gamma, flux
    )

    q_owner_b = q[faces.owner[n_interior:]]
    # 线性化点：真 ghost 参与求偏导。ghost 与 owner 相同的退化情形就是零梯度。
    ghost_states = None if ghost is None else ghost.states
    q_ghost_b = q_owner_b if ghost_states is None else ghost_states
    boundary_left, boundary_right = _face_blocks(
        q_owner_b,
        q_ghost_b,
        faces.normal[n_interior:],
        faces.area[n_interior:],
        gamma,
        flux,
    )
    # ∂q_ghost/∂q_owner 逐面给出：identity = 跟随 owner（零梯度），零矩阵 = 外部常量。
    # 混合边界（一个算例里既有 inlet 又有 outlet 又有壁面）靠这些逐面 5×5 块表达。
    gradient = None if ghost is None else ghost.gradient
    if gradient is None:
        boundary_owner = boundary_left + boundary_right
    else:
        boundary_owner = boundary_left + boundary_right @ gradient

    diag = _assemble_diag(state, faces, left, right, boundary_owner)
    diag = _apply_damping(diag, state, faces, damping, gamma)
    return BlockJacobian(diag=diag, left=left, right=right, boundary_owner=boundary_owner)


def _apply_damping(
    diag: torch.Tensor,
    state: Conserved,
    faces: Faces,
    damping: Damping | None,
    gamma: float,
) -> torch.Tensor:
    """把粘性刚度与对流隐式耗散加到块对角（Blazek 6.58）。

    两项都**只**动对角 —— L/U 的支撑不变，这正是它们能在不扩支撑的前提下压住
    ``I/Δτ`` 的原因。注意负号：它们在 ``∂R/∂U`` 里是阻尼项，配合
    ``solve(jacobian_sign=-1)`` 的 ``d = -diag + I/Δτ`` 最终在 ``d`` 上成为正阻尼。
    """
    if damping is None or (damping.viscous is None and damping.omega is None):
        return diag
    eye = torch.eye(N_VARS, dtype=diag.dtype, device=diag.device)
    if damping.viscous is not None:
        viscous_scale = _viscous_stiffness(state, faces, model=damping.viscous.model, gamma=gamma)
        diag = diag - viscous_scale.unsqueeze(1).unsqueeze(2) * eye
    if damping.omega is not None:
        if not damping.omega > 0.0:
            raise ValueError(f"omega 必须 > 0（经典范围 1 < ω < 2），收到 {damping.omega!r}")
        convective = _convective_stiffness(state, faces, gamma=gamma)
        diag = diag - (0.5 * damping.omega) * convective.unsqueeze(1).unsqueeze(2) * eye
    return diag


def _assemble_diag(
    state: Conserved,
    faces: Faces,
    left: torch.Tensor,
    right: torch.Tensor,
    boundary_owner: torch.Tensor,
) -> torch.Tensor:
    """散射出 ``∂R_i/∂U_i``。

    符号由 :func:`apply` 里那段推导给出：``acc`` 在 owner 侧加 ``+flux``、neighbor 侧
    加 ``-flux``，最后 ``R = -acc / V``。对角项于是为

    .. math::

        \\frac{\\partial R_i}{\\partial U_i}
        = -\\frac{1}{V_i}\\Big(\\sum_{f:\\,i=\\mathrm{owner}} J_f^{L}
          - \\sum_{f:\\,i=\\mathrm{neighbor}} J_f^{R}\\Big)
    """
    n_interior = faces.n_interior
    owner = faces.owner[:n_interior]
    neighbor = faces.neighbor[:n_interior]
    owner_boundary = faces.owner[n_interior:]
    acc = torch.zeros(len(state), N_VARS, N_VARS, dtype=left.dtype, device=left.device)
    if owner.numel():
        acc.index_add_(0, owner, left)
        acc.index_add_(0, neighbor, -right)
    if owner_boundary.numel():
        acc.index_add_(0, owner_boundary, boundary_owner)
    return -acc / state.volume.unsqueeze(1).unsqueeze(2)


def _block_matvec(blocks: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """``(n,5,5) × (n,5) → (n,5)``，逐面/逐单元收缩。"""
    return torch.einsum("nij,nj->ni", blocks, delta)


def apply(
    jac: BlockJacobian,
    delta: torch.Tensor,
    faces: Faces,
    volume: torch.Tensor,
) -> torch.Tensor:
    """计算 ``J · ΔU``（矩阵-free 形式的 matvec）。

    用来把「散射出来的块」与「整残差 ``jacrev`` 的稠密结果」逐项对账 —— 这是 M3
    的验收判据（``ARCHITECTURE.md`` §8：「jacrev vs 解析 Jacobian 自校验」）。

    符号推导（内部面 ``f``，``o = owner``、``n = neighbor``）::

        acc_o += flux       acc_n += -flux        R_i = -acc_i / V_i
        ∂R_o/∂q_o = -J_L/V_o    ∂R_o/∂q_n = -J_R/V_o
        ∂R_n/∂q_n = +J_R/V_n    ∂R_n/∂q_o = +J_L/V_n

    Args:
        jac: :func:`build` 的产物。
        delta: ``(n_cells, 5)`` 扰动方向。
        faces: 面拓扑。
        volume: ``(n_cells,)`` 单元体积。

    Returns:
        ``(n_cells, 5)``，``J · ΔU``。
    """
    n_interior = faces.n_interior
    owner = faces.owner[:n_interior]
    neighbor = faces.neighbor[:n_interior]
    out = torch.zeros_like(delta)

    if n_interior:
        v_owner = volume[owner].unsqueeze(1)
        v_neighbor = volume[neighbor].unsqueeze(1)
        flux_owner = _block_matvec(jac.left, delta[owner])
        flux_neighbor = _block_matvec(jac.right, delta[neighbor])
        out.index_add_(0, owner, (-flux_owner - flux_neighbor) / v_owner)
        out.index_add_(0, neighbor, (flux_neighbor + flux_owner) / v_neighbor)

    owner_boundary = faces.owner[n_interior:]
    if owner_boundary.numel():
        bnd = _block_matvec(jac.boundary_owner, delta[owner_boundary])
        out.index_add_(0, owner_boundary, -bnd / volume[owner_boundary].unsqueeze(1))

    return out
