"""边界条件：ghost 状态构造。

有限体积里边界条件并不需要单独的通量格式 —— 它只是给边界面一个「外部状态」，
然后走与内部面相同的 HLLC。这样边界与内部的离散保持一致，也不会出现两套通量
实现彼此漂移。

**已实现的类型**见 ``_IMPLEMENTED_KINDS``（八种）。``periodic`` 的配对由
:func:`pycfd.mesh.boundary.match_periodic_faces` 在 ``case/`` 阶段按**几何**算出，
不依赖面号顺序 —— CGNS 的面序在两侧不保证对齐。

各类型的 ghost 语义：

- ``wall`` / ``symmetry``：法向速度取反、切向保留（滑移壁）。法向质量通量恰为 0，
  动量通量只剩压力项。
- ``wall_no_slip``：**全部**速度分量取反（无滑移壁），面心插值速度恰为 0。密度与压力
  零梯度（绝热）。这是 NS 粘性通量能算出壁面剪应的前提 —— 用滑移壁算 Couette，壁面
  摩擦恒为零。给出 ``temperature`` 即等温壁，否则绝热。
- ``inlet``：ghost 直接取给定状态。
- ``outlet``：密度与速度零梯度外推，只把静压钉到给定值。
- ``supersonic_outlet``：**纯零梯度**（ghost = owner 原样），不区分流入/流出。超声速
  出流时全部特征都向外传，边界不该施加任何外部信息 —— ``farfield`` 在局部变亚声速时
  会回落到"取远场状态"，那等于往流场里注入来流，超声速出口应当避免这一点。
- ``farfield``：法向速度朝内（``u·n < 0``）视为入流，取远场状态；否则零梯度。
  这是**简化判断** —— 严格做法要按 1D Riemann 不变量区分声波方向，亚声速出口在
  强逆压梯度下会与严格解有偏差。M1 的算例（Sod、均匀来流）都用不到这个边界。
- ``periodic``：ghost 取**对侧配对单元**的状态。两侧都是内部单元，不存在「外部」
  信息 —— 这正是周期性的含义。``pair_owner`` 在 ``case/`` 阶段由几何配对算出。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.eos import IdealGas, PositivityChecksDisabled
from pycfd.solver.state import Conserved

#: 边界面 ghost 状态：给定当前守恒量，返回 ``(n_boundary_faces, 5)``。
GhostStatesFn = Callable[[Conserved], torch.Tensor]

_IMPLEMENTED_KINDS: tuple[str, ...] = (
    "wall",
    "wall_no_slip",
    "supersonic_outlet",
    "symmetry",
    "inlet",
    "outlet",
    "farfield",
    "periodic",
)

#: 需要给定状态的类型。
_NEED_STATE: frozenset[str] = frozenset({"inlet", "farfield"})


@dataclass(frozen=True, slots=True)
class BoundaryRegion:
    """一个边界 patch 的数值条件。

    Attributes:
        kind: 边界类型，须在 ``_IMPLEMENTED_KINDS`` 内。
        face_index: ``(n_patch_faces,)``，指向 ``Faces`` 的全局面号。
        state: 无量纲 ``(rho, u, v, w, p)``；``inlet`` / ``farfield`` 必填。
        pressure: 无量纲静压；``outlet`` 必填。这两项与 ``temperature`` 一样，
            有量纲（Pa / kg·m⁻³ / m·s⁻¹）到无量纲的换算在 ``case/`` 完成 —— 求解器
            只看见无量纲量（AGENTS §2.2）。
        temperature: 壁面**无量纲**温度 ``T_hat``；``wall_no_slip`` 用。给出即等温壁，
            不给则绝热（零梯度）。有量纲 → 无量纲的换算在 ``case/`` 完成。
        pair_owner: ``(n_patch_faces,)`` int64，``periodic`` 专用：本 patch 每个面对应的
            **对侧单元**编号。ghost 直接取 ``q[pair_owner]`` —— 周期边界两侧都是内部
            单元，不存在「外部」信息，这正是周期性要表达的东西。配对由
            :func:`pycfd.mesh.boundary.match_periodic_faces` 算面号，``case/`` 把面号
            换成单元号后传进来。
    """

    kind: str
    face_index: torch.Tensor
    state: tuple[float, float, float, float, float] | None = None
    pressure: float | None = None
    temperature: float | None = None
    pair_owner: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.kind not in _IMPLEMENTED_KINDS:
            raise ValueError(f"未知的边界类型 {self.kind!r}；已实现：{list(_IMPLEMENTED_KINDS)}")
        if self.kind in _NEED_STATE and self.state is None:
            raise ValueError(f"{self.kind} 边界必须给出 state")
        if self.kind == "outlet" and self.pressure is None:
            raise ValueError("outlet 边界必须给出 pressure")
        if self.kind == "periodic":
            if self.pair_owner is None:
                raise ValueError("periodic 边界必须给出 pair_owner（配对侧单元号）")
            if self.pair_owner.shape != self.face_index.shape:
                raise ValueError(
                    "pair_owner 必须与 face_index 等长："
                    f"{tuple(self.pair_owner.shape)} vs {tuple(self.face_index.shape)}"
                )
        elif self.pair_owner is not None:
            raise ValueError(
                f"pair_owner 只对 periodic 生效，收到 kind={self.kind!r}；"
                "其它边界类型的 ghost 不来自配对单元"
            )
        if self.temperature is not None:
            if self.kind != "wall_no_slip":
                raise ValueError(
                    f"temperature 只对 wall_no_slip 生效，收到 kind={self.kind!r}。"
                    "Euler 的 wall 不传热，给温度没有意义"
                )
            if not self.temperature > 0.0:
                raise ValueError(f"壁面温度必须 > 0，收到 {self.temperature!r}")


def _pack(rho: torch.Tensor, vel: torch.Tensor, p: torch.Tensor, gamma: float) -> torch.Tensor:
    """``(rho, vel, p)`` → 守恒量 ``(n, 5)``。"""
    momentum = rho.unsqueeze(-1) * vel
    energy = p / (gamma - 1.0) + 0.5 * rho * (vel * vel).sum(dim=-1)
    return torch.cat([rho.unsqueeze(-1), momentum, energy.unsqueeze(-1)], dim=1)


@dataclass(frozen=True, slots=True)
class DirichletNodes:
    """钉住的节点（格点型的 Dirichlet 边界节点）。

    **为什么格点型需要它**：无滑移壁的剪切来自「法向差商」，而格点型的边界节点
    **就在壁面上** —— ``faces.center`` 与 ``cells.center[owner]`` 重合，距离为 0，
    「ghost 按面镜像、距离取两倍」的前提不成立。照跑会静默得到**壁面摩擦恒为 0**
    的错解（不报错、不崩、残差照降）。

    正确做法：把这个节点的速度**钉成壁面速度**，剪切改由「内部节点 ↔ 壁面节点」
    之间的常规两点差商给出 —— 那条边是**内部**对偶面，``Δ ≠ 0``。

    Attributes:
        nodes: ``(n,)`` int64，节点编号（对偶网格 ``cells`` 的下标）。
        velocity: ``(n, 3)``，无量纲壁面速度；静止壁全为 0。

    Note:
        棱/角点上的节点可能同属两个 patch（例如立方体的棱），构造方应**去重**；
        重复编号会让 :func:`apply_dirichlet` 做两次相同的赋值（结果仍对，但白算）。
    """

    nodes: torch.Tensor
    velocity: torch.Tensor

    def __post_init__(self) -> None:
        if self.nodes.ndim != 1:
            raise ValueError(f"nodes 必须是一维，收到 {tuple(self.nodes.shape)}")
        if self.nodes.dtype != torch.int64:
            raise ValueError(f"nodes 必须是 int64，收到 {self.nodes.dtype}")
        if tuple(self.velocity.shape) != (self.nodes.numel(), 3):
            raise ValueError(
                f"velocity 期望 shape=({self.nodes.numel()}, 3)，收到 {tuple(self.velocity.shape)}"
            )


def apply_dirichlet(state: Conserved, pinned: DirichletNodes) -> Conserved:
    """把钉住节点的动量改回壁面速度，并保持**内能**不变。

    **为什么必须扣动能**：直接把动量置 0 而 ``E`` 不动，等于凭空增加内能 —— 壁面节点
    升温会造出虚假压力波扫过全场。实测（Couette，400 步）：不扣动能时中心速度被
    冲到 ``0.19``（应保持 ``1.00``），扣掉动能后压力范围也从 ``[0.56, 1.31]`` 收窄到
    ``[0.77, 1.05]``。

    按 ``E ← E − ½|m|²/ρ + ½ρ|u_wall|²`` 调整：只有动能项变化，温度不动。

    Args:
        state: 当前守恒量。
        pinned: 钉住的节点与壁面速度。

    Returns:
        新的 :class:`Conserved`；``pinned.nodes`` 为空时**原样返回**（零开销）。
    """
    if pinned.nodes.numel() == 0:
        return state
    q = state.q.clone()
    rho = q[pinned.nodes, 0]
    old_momentum = q[pinned.nodes, 1:4]
    old_kinetic = 0.5 * (old_momentum * old_momentum).sum(dim=-1) / rho
    new_kinetic = 0.5 * rho * (pinned.velocity * pinned.velocity).sum(dim=-1)
    q[pinned.nodes, 1:4] = rho.unsqueeze(-1) * pinned.velocity
    q[pinned.nodes, 4] = q[pinned.nodes, 4] - old_kinetic + new_kinetic
    return Conserved(q=q, volume=state.volume)


def _reflective(
    conserved: Conserved, eos: IdealGas, owner: torch.Tensor, normal: torch.Tensor
) -> torch.Tensor:
    """滑移壁 / 对称面：法向速度取反，密度与压力保持。

    ``u_ghost = u - 2(u·n)n`` 使 ``(u·n)_ghost = -(u·n)_owner``，于是 HLLC 在
    界面处的质量通量恰为 0 —— 壁面不传质。
    """
    prim = eos.primitive(conserved)
    velocity = prim.vel[owner]
    normal_speed = (velocity * normal).sum(dim=-1)
    mirrored = velocity - 2.0 * normal_speed.unsqueeze(-1) * normal
    return _pack(prim.rho[owner], mirrored, prim.p[owner], eos.gamma)


def _no_slip(
    conserved: Conserved,
    eos: IdealGas,
    owner: torch.Tensor,
    wall_temperature: float | None = None,
) -> torch.Tensor:
    """无滑移壁：**全部**速度分量取反；温度绝热（零梯度）或等温。

    ``u_ghost = -u_owner`` 让面心插值速度恰为 0：``(u_c + u_ghost)/2 = 0``。于是面法向
    差商 ``(u_ghost - u_c)/d = -2u_c/d`` **不为零** —— 壁面剪应力因此存在。

    与 :func:`_reflective` 的差别只有一处，但后果完全不同：滑移壁只反法向分量，切向
    分量照抄，所以切向速度的法向差商为零，无摩擦。

    ``wall_temperature`` 给出时按**等温壁**构造：``p_ghost`` 取成让面心温度恰好等于
    ``T_wall`` 的值（``T_ghost = 2 T_wall - T_owner``，再由 ``p = rho R* T`` 定 ghost
    压力），于是壁面热流非零且方向正确。不给则是**绝热**壁：密度与压力零梯度，壁面
    热流为零。
    """
    prim = eos.primitive(conserved)
    if wall_temperature is None:
        return _pack(prim.rho[owner], -prim.vel[owner], prim.p[owner], eos.gamma)
    # 等温壁：面心温度 = (T_owner + T_ghost)/2 = T_wall  ⇒  T_ghost = 2 T_wall - T_owner
    ghost_temperature = 2.0 * wall_temperature - prim.T[owner]
    if bool((ghost_temperature <= 0.0).any()):
        raise ValueError(
            "等温壁的 ghost 温度非正：T_wall 太低或来流温度太高。"
            "T_ghost = 2*T_wall - T_owner 必须为正"
        )
    # **压力零梯度，密度由 EOS 反推**（ρ = γ p / T，因 R* = 1/γ）。
    #
    # 反过来做（密度零梯度、压力由 EOS 反推）在壁面造出一个**虚假压力阶跃**：
    # 静止流体里壁面法向压力本应近似常数，阶跃会被 HLLC 的动量通量读成一股虚力。
    # 实测后果是产生 max|u| ~ 1e-4 的假流动，把温度场通过对流污染掉 —— 表现为
    # "等温壁的稳态温度剖面不随网格收敛"，而根因在边界而不是离散格式。
    ghost_density = eos.gamma * prim.p[owner] / ghost_temperature
    return _pack(ghost_density, -prim.vel[owner], prim.p[owner], eos.gamma)


def _extruded(
    conserved: Conserved, eos: IdealGas, owner: torch.Tensor, pressure: float
) -> torch.Tensor:
    """出口：密度与速度零梯度外推，静压钉到给定值。"""
    prim = eos.primitive(conserved)
    pinned = torch.full_like(prim.p[owner], pressure)
    return _pack(prim.rho[owner], prim.vel[owner], pinned, eos.gamma)


def _uniform(
    conserved: Conserved, state: tuple[float, float, float, float, float], gamma: float
) -> torch.Tensor:
    """把给定状态包成 ``(1, 5)``；调用方再 ``expand`` 到该 patch 的面数。"""
    rho_value, u_value, v_value, w_value, p_value = state
    q = conserved.q
    rho = torch.full((1,), rho_value, dtype=q.dtype, device=q.device)
    vel = torch.tensor([[u_value, v_value, w_value]], dtype=q.dtype, device=q.device)
    p = torch.full((1,), p_value, dtype=q.dtype, device=q.device)
    return _pack(rho, vel, p, gamma)


#: 逐面 ``∂q_ghost/∂q_owner``：当前状态 → ``(n_boundary, N_VARS, N_VARS)``。
GhostJacobianFn = Callable[[Conserved], torch.Tensor]


def _prepare_boundary_slots(
    regions: Sequence[BoundaryRegion],
    faces: Faces,
) -> tuple[int, list[tuple[torch.Tensor, BoundaryRegion, torch.Tensor, torch.Tensor]]]:
    """校验 region 覆盖全部边界面，返回 ``(n_boundary, 逐 patch 槽位表)``。

    槽位表元素是 ``(边界面槽位, region, owner, normal)``。ghost **状态**与它的
    **雅可比**都要这份表，抽出来免得两处校验各写一遍、各漂各的。
    """
    n_interior = faces.n_interior
    n_boundary = len(faces) - n_interior

    # 全局面号 → 边界面子集内的槽位；非边界面填 -1 以便校验
    slot = torch.full((len(faces),), -1, dtype=torch.long, device=faces.owner.device)
    slot[n_interior:] = torch.arange(n_boundary, device=faces.owner.device)

    covered = torch.zeros(n_boundary, dtype=torch.bool, device=faces.owner.device)
    prepared: list[tuple[torch.Tensor, BoundaryRegion, torch.Tensor, torch.Tensor]] = []
    for region in regions:
        local = slot[region.face_index]
        if bool((local < 0).any()):
            raise ValueError(f"boundary region（kind={region.kind}）引用了非边界面")
        covered[local] = True
        prepared.append(
            (
                local,
                region,
                faces.owner[region.face_index],
                faces.normal[region.face_index],
            )
        )

    if n_boundary and not bool(covered.all()):
        missing = int((~covered).sum().item())
        raise ValueError(f"有 {missing} 张边界面没有对应的 boundary region")
    return n_boundary, prepared


def make_ghost_states_fn(
    regions: Sequence[BoundaryRegion],
    faces: Faces,
    gamma: float,
) -> GhostStatesFn:
    """把各 patch 的条件合成「当前状态 → 边界面 ghost 状态」函数。

    Args:
        regions: 覆盖**全部**边界面且互不重叠的 patch 条件。
        faces: 面拓扑，须满足「内部面在前」。
        gamma: 比热比。

    Returns:
        返回 ``(n_boundary_faces, 5)``，顺序与 ``faces.owner[n_interior:]`` 一致。

    Raises:
        ValueError: 某个 region 引用了非边界面，或边界面未被完全覆盖。
    """
    n_boundary, prepared = _prepare_boundary_slots(regions, faces)
    eos = IdealGas(gamma=gamma)

    def ghost_states(conserved: Conserved) -> torch.Tensor:
        out = torch.zeros(
            (n_boundary, conserved.q.shape[1]),
            dtype=conserved.q.dtype,
            device=conserved.q.device,
        )
        for local, region, owner, normal in prepared:
            out[local] = _ghost_for(region, conserved, eos, owner, normal)
        return out

    return ghost_states


def make_ghost_jacobian_fn(
    regions: Sequence[BoundaryRegion],
    faces: Faces,
    gamma: float,
) -> GhostJacobianFn:
    """把各 patch 的条件合成「当前状态 → ``∂q_ghost/∂q_owner``」函数。

    Returns:
        ``(n_boundary_faces, N_VARS, N_VARS)``，第 ``i`` 项是第 ``i`` 张边界面的
        ghost 对**自己 owner** 的偏导。顺序与 ``faces.owner[n_interior:]`` 一致。

    Note:
        用 **逐面** ``vmap(jacrev(...))`` 而不是对整块 ``conserved`` 求导：后者得到
        ``(n_boundary·5, n_cells·5)`` 的稠密矩阵，399k 单元的算例直接爆内存。

        成本 ``O(n_boundary · 5²)`` 靠的是「每种 BC 的 ghost 只依赖自己 owner 那一个
        单元」—— 唯一的例外是 ``periodic``：它的 ghost 是对侧配对单元的状态，对本地
        owner 的偏导**恒为零矩阵**，于是直接跳过。
    """
    n_boundary, prepared = _prepare_boundary_slots(regions, faces)
    eos = IdealGas(gamma=gamma)

    def ghost_jacobian(conserved: Conserved) -> torch.Tensor:
        q = conserved.q
        n_vars = q.shape[1]
        out = torch.zeros((n_boundary, n_vars, n_vars), dtype=q.dtype, device=q.device)
        first = torch.zeros(1, dtype=torch.long, device=q.device)

        # vmap 里面不能有数据相关的 Python 分支 —— EOS 的正性检查正是这种，
        # 所以整段关掉它（残差路径已经查过，这里只影响报错时机）。
        with PositivityChecksDisabled():
            for local, region, owner, normal in prepared:
                if region.kind == "periodic":
                    continue  # ghost 来自对侧单元，对本地 owner 的偏导为零

                def per_face(
                    q_row: torch.Tensor,
                    n_row: torch.Tensor,
                    v_row: torch.Tensor,
                    _region: BoundaryRegion = region,
                ) -> torch.Tensor:
                    single = Conserved(q=q_row.unsqueeze(0), volume=v_row.unsqueeze(0))
                    return _ghost_for(_region, single, eos, first, n_row.unsqueeze(0))[0]

                out[local] = torch.func.vmap(torch.func.jacrev(per_face))(
                    q[owner], normal, conserved.volume[owner]
                )
        return out

    return ghost_jacobian


def _ghost_for(
    region: BoundaryRegion,
    conserved: Conserved,
    eos: IdealGas,
    owner: torch.Tensor,
    normal: torch.Tensor,
) -> torch.Tensor:
    """按类型算一个 patch 的 ghost 状态。"""
    if region.kind == "periodic":
        # 周期边界：ghost 就是**对侧配对单元**的状态。两侧都是内部单元，不存在
        # 「外部」信息 —— 这正是周期性要表达的东西，不需要构造镜像状态。
        assert region.pair_owner is not None  # __post_init__ 已校验
        return conserved.q[region.pair_owner]
    if region.kind == "supersonic_outlet":
        # 纯零梯度：不给任何入流回退，超声速出流时外部信息本就不该进来。
        return conserved.q[owner]
    if region.kind == "wall_no_slip":
        return _no_slip(conserved, eos, owner, region.temperature)
    if region.kind in ("wall", "symmetry"):
        return _reflective(conserved, eos, owner, normal)
    if region.kind == "outlet":
        assert region.pressure is not None  # __post_init__ 已校验
        return _extruded(conserved, eos, owner, region.pressure)

    assert region.state is not None  # __post_init__ 已校验
    uniform = _uniform(conserved, region.state, eos.gamma).expand(owner.shape[0], -1)
    if region.kind == "inlet":
        return uniform

    # farfield：法向速度朝内是入流，取远场；朝外是出流，零梯度
    prim = eos.primitive(conserved)
    incoming = ((prim.vel[owner] * normal).sum(dim=-1) < 0.0).unsqueeze(-1)
    return torch.where(incoming, uniform, conserved.q[owner])
