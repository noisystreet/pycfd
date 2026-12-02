"""块 Jacobian 与残差装配的一致性（`solver/jacobian.py`）。

这是 M3 的**验收判据**（`docs/ARCHITECTURE.md` §8：「jacrev vs 解析 Jacobian 自校验
通过」）。做法是把散射出来的块用 :func:`pycfd.solver.jacobian.apply` 做一次 matvec，
与「对整残差做 ``jacrev`` 得到的稠密 Jacobian」相乘的结果逐项比对。

为什么必须比对**乘完的结果**而不是比对块本身：块里的**符号**与**除体积的位置**各自
都可能错，两者还能互相抵消一半 —— 只有 matvec 才把 owner/neighbor 两侧、体积比、
``R = -acc/V`` 这三处一次性串起来。
"""

from __future__ import annotations

import pytest
import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.assemble import FaceStates, assemble
from pycfd.solver.jacobian import BoundaryGhost, Damping, apply, build
from pycfd.solver.state import Conserved

GAMMA = 1.4


def chain(n_cells: int, dtype: torch.dtype = torch.float64) -> tuple[Faces, torch.Tensor]:
    """1D 单元链 + 体积，体积取非均匀值以暴露「体积除错地方」这类错误。"""
    owner = torch.cat([torch.arange(n_cells - 1), torch.tensor([0, n_cells - 1])])
    neighbor = torch.cat([torch.arange(1, n_cells), torch.full((2,), -1, dtype=torch.int64)])
    n_faces = owner.numel()
    normal = torch.zeros(n_faces, 3, dtype=dtype)
    normal[:, 0] = 1.0
    faces = Faces(
        owner=owner,
        neighbor=neighbor,
        area=torch.ones(n_faces, dtype=dtype),
        normal=normal,
        center=torch.zeros(n_faces, 3, dtype=dtype),
        is_boundary=neighbor == -1,
    )
    # 非均匀体积：若 apply 把 /V 放错侧，这一项立刻暴露。
    volume = torch.linspace(0.5, 1.5, n_cells, dtype=dtype)
    return faces, volume


def _state(n_cells: int, volume: torch.Tensor) -> Conserved:
    torch.manual_seed(7)
    q = torch.tensor([1.0, 0.5, 0.0, 0.0, 2.5], dtype=volume.dtype).repeat(n_cells, 1)
    q += 0.02 * torch.randn(n_cells, 5, dtype=volume.dtype)
    q[:, 0] = q[:, 0].abs() + 0.5
    return Conserved(q=q, volume=volume)


def test_apply_matches_dense_jacrev() -> None:
    n_cells = 6
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)
    jac = build(state, faces, gamma=GAMMA)

    def residual_flat(qflat: torch.Tensor) -> torch.Tensor:
        inner = Conserved(q=qflat.reshape(n_cells, 5), volume=volume)
        return assemble(inner, faces, gamma=GAMMA).dudt.reshape(-1)

    dense = torch.func.jacrev(residual_flat)(state.q.reshape(-1))

    torch.manual_seed(11)
    for _ in range(3):
        delta = torch.randn(n_cells, 5, dtype=volume.dtype)
        got = apply(jac, delta, faces, volume).reshape(-1)
        want = dense @ delta.reshape(-1)
        torch.testing.assert_close(got, want, rtol=1e-8, atol=1e-12)


def test_diag_equals_dense_diagonal_blocks() -> None:
    n_cells = 5
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)
    jac = build(state, faces, gamma=GAMMA)

    def residual_flat(qflat: torch.Tensor) -> torch.Tensor:
        inner = Conserved(q=qflat.reshape(n_cells, 5), volume=volume)
        return assemble(inner, faces, gamma=GAMMA).dudt.reshape(-1)

    dense = torch.func.jacrev(residual_flat)(state.q.reshape(-1))
    for cell in range(n_cells):
        want = dense[cell * 5 : (cell + 1) * 5, cell * 5 : (cell + 1) * 5]
        torch.testing.assert_close(jac.diag[cell], want, rtol=1e-8, atol=1e-12)


def test_build_rejects_wrong_block_shape() -> None:
    """块形状错了要在构造期炸，而不是在 LU-SGS 里变成静默错位。"""
    from pycfd.solver.jacobian import BlockJacobian

    good = torch.zeros(3, 5, 5, dtype=torch.float64)
    with pytest.raises(ValueError, match="5, 5"):
        BlockJacobian(
            diag=good,
            left=good,
            right=good,
            boundary_owner=torch.zeros(2, 5, 4, dtype=torch.float64),
        )


def test_viscous_stiffness_is_positive_and_scales_with_inverse_reynolds() -> None:
    """粘性刚度的两条不变量：**非负**、且与 ``1/Re`` 成正比。

    这是加进块对角的那个标量（Blazek 6.19/6.51 的谱半径近似）。符号在 ``diag`` 里
    要取负，所以这个函数的返回值必须是**正的量级** —— 若它自己带了负号，就会在
    ``diag -= s`` 处翻成正的，把阻尼变成反阻尼（实测表现为大 CFL 立刻发散）。
    """
    from pycfd.solver.jacobian import _viscous_stiffness
    from pycfd.solver.viscous import ViscousModel

    n_cells = 6
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)

    def stiffness(reynolds: float) -> torch.Tensor:
        model = ViscousModel(reynolds=reynolds, prandtl=0.72, gamma=GAMMA)
        return _viscous_stiffness(state, faces, model=model, gamma=GAMMA)

    slow = stiffness(100.0)
    fast = stiffness(200.0)

    assert slow.shape == (n_cells,)
    assert bool((slow > 0.0).all()), "粘性刚度必须为正量级（符号由 diag -= 负责）"
    torch.testing.assert_close(slow, 2.0 * fast, rtol=1e-12, atol=0.0)


def test_convective_stiffness_matches_cfl_time_step() -> None:
    """``_convective_stiffness`` 必须与 ``cfl.py`` 的谱半径**同口径**。

    ADR 0005 §7 声明两者是同一个定义（避免第二份实现悄悄漂移），这条负责钉住：
    ``σ_i = Σ(r̂c)/V_i``，而 ``cfl_dt_per_cell(cfl=1) = V_i/Σ``，故 ``σ_i == 1/Δτ_i``
    精确成立。任一侧改了「面谱半径取两侧最大值」这条口径，这里立刻失败。
    """
    from pycfd.solver.jacobian import _convective_stiffness
    from pycfd.solver.time.cfl import cfl_dt_per_cell

    n_cells = 6
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)

    sigma = _convective_stiffness(state, faces, gamma=GAMMA)
    dt = cfl_dt_per_cell(state, faces, gamma=GAMMA, cfl=1.0, max_cfl=1.0e4)
    torch.testing.assert_close(sigma, 1.0 / dt, rtol=1e-10, atol=0.0)


def test_omega_increases_the_diagonal_damping() -> None:
    """``omega`` 必须让块对角**更负**（即 ``d = -diag + I/Δτ`` 里阻尼更强）。

    符号写反会把隐式耗散变成反阻尼 —— 那正是大 CFL 立刻发散的成因，
    而且小 CFL 下看不出来。
    """
    n_cells = 5
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)

    plain = build(state, faces, gamma=GAMMA)
    damped = build(state, faces, gamma=GAMMA, damping=Damping(omega=1.5))

    delta = damped.diag - plain.diag
    # 只动对角、且是负向：对角线元素全为负，非对角元素为零。
    off = delta - torch.diag_embed(torch.diagonal(delta, dim1=1, dim2=2))
    torch.testing.assert_close(off, torch.zeros_like(off), rtol=0.0, atol=1e-14)
    assert bool((torch.diagonal(delta, dim1=1, dim2=2) < 0.0).all()), (
        "ω 应当让对角更负（正阻尼）；为正说明符号反了"
    )


def test_boundary_blocks_follow_real_ghost_states() -> None:
    """边界面必须按**真 ghost** 线性化，而不是恒为零梯度。

    ``assemble(face_states=...)`` 在有 BC 时用的是真 ghost（``assemble.py`` 里
    ``q_ghost = ghost_fn(conserved)``），而 ``build`` 原先硬编码 ``q_R = q_L = q_owner``。
    两者一旦不同，LHS 与 RHS 就不是同一个 Jacobian —— modified Newton，收敛变慢
    而不报错，属于最难查的那一类不一致。

    这里用「固定 ghost」等价 ``inlet``：外部状态与内部无关，于是真实
    ``∂R/∂q_owner`` 只含 ``J_L`` 一项，而零梯度假设会多算 ``J_R``。
    """
    n_cells = 6
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)
    fixed = torch.tensor([1.0, 0.5, 0.0, 0.0, 2.5], dtype=volume.dtype).repeat(2, 1)
    face_states = FaceStates(ghost=lambda _conserved: fixed)

    jac = build(
        state,
        faces,
        gamma=GAMMA,
        ghost=BoundaryGhost(states=fixed, gradient=torch.zeros(2, 5, 5, dtype=volume.dtype)),
    )

    def residual_flat(qflat: torch.Tensor) -> torch.Tensor:
        inner = Conserved(q=qflat.reshape(n_cells, 5), volume=volume)
        return assemble(inner, faces, gamma=GAMMA, face_states=face_states).dudt.reshape(-1)

    dense = torch.func.jacrev(residual_flat)(state.q.reshape(-1))

    torch.manual_seed(13)
    for _ in range(3):
        delta = torch.randn(n_cells, 5, dtype=volume.dtype)
        got = apply(jac, delta, faces, volume).reshape(-1)
        want = dense @ delta.reshape(-1)
        torch.testing.assert_close(got, want, rtol=1e-8, atol=1e-12)


def test_boundary_blocks_follow_mirrored_ghost_states() -> None:
    """镜像 ghost（``wall_no_slip`` / ``symmetry``）同样要进线性化。

    与 ``test_boundary_blocks_follow_real_ghost_states`` 互补：固定 ghost 只需
    ``∂q_ghost/∂q_owner = 0``，而镜像 ghost 的 ``∂q_ghost/∂q_owner`` **非零**，
    要真的把链式项 ``J_R · ∂q_ghost/∂q_owner`` 带上。
    """
    n_cells = 6
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)
    gamma = GAMMA
    owner_b = faces.owner[faces.n_interior :]

    def mirrored(conserved: Conserved) -> torch.Tensor:
        """法向速度取反、密度与压力拷贝 —— ``symmetry`` 的最小形式。"""
        s = _state_like(conserved.q[owner_b], gamma)
        rho, vel, p = s
        flipped = (
            vel
            - 2.0
            * (vel * faces.normal[faces.n_interior :]).sum(dim=-1, keepdim=True)
            * faces.normal[faces.n_interior :]
        )
        return _pack_conserved(rho, flipped, p, gamma)

    face_states = FaceStates(ghost=mirrored)

    # 逐面 ∂q_ghost/∂q_owner。镜像 ghost 逐面独立，所以只取「面 ↔ 自己 owner」的
    # 对角块；顺带验证这个前提确实成立（非对角块为零），否则 5×5 逐面表达不够用。
    def mirrored_flat(qflat: torch.Tensor) -> torch.Tensor:
        inner = Conserved(q=qflat.reshape(n_cells, 5), volume=volume)
        return mirrored(inner).reshape(-1)

    dense_ghost = torch.func.jacrev(mirrored_flat)(state.q.reshape(-1))
    gradient = torch.zeros(len(owner_b), 5, 5, dtype=volume.dtype)
    for row, cell in enumerate(owner_b.tolist()):
        block = dense_ghost[row * 5 : (row + 1) * 5]
        gradient[row] = block[:, cell * 5 : (cell + 1) * 5]
        off = block.clone()
        off[:, cell * 5 : (cell + 1) * 5] = 0.0
        assert float(off.abs().max()) < 1e-12, "镜像 ghost 不该依赖别的单元"

    jac = build(
        state,
        faces,
        gamma=gamma,
        ghost=BoundaryGhost(states=mirrored(state), gradient=gradient),
    )

    def residual_flat(qflat: torch.Tensor) -> torch.Tensor:
        inner = Conserved(q=qflat.reshape(n_cells, 5), volume=volume)
        return assemble(inner, faces, gamma=gamma, face_states=face_states).dudt.reshape(-1)

    dense = torch.func.jacrev(residual_flat)(state.q.reshape(-1))

    torch.manual_seed(17)
    for _ in range(3):
        delta = torch.randn(n_cells, 5, dtype=volume.dtype)
        got = apply(jac, delta, faces, volume).reshape(-1)
        want = dense @ delta.reshape(-1)
        torch.testing.assert_close(got, want, rtol=1e-8, atol=1e-12)


def _state_like(q: torch.Tensor, gamma: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """守恒量 → ``(rho, vel(3), p)``。测试里用，避免依赖 solver 内部命名。"""
    rho = q[:, 0]
    vel = q[:, 1:4] / rho.unsqueeze(1)
    energy = q[:, 4]
    p = (gamma - 1.0) * (energy - 0.5 * rho * (vel * vel).sum(dim=1))
    return rho, vel, p


def _pack_conserved(
    rho: torch.Tensor, vel: torch.Tensor, p: torch.Tensor, gamma: float
) -> torch.Tensor:
    """``(rho, vel, p)`` → 守恒量。"""
    kinetic = 0.5 * rho * (vel * vel).sum(dim=1)
    energy = p / (gamma - 1.0) + kinetic
    return torch.cat([rho.unsqueeze(1), rho.unsqueeze(1) * vel, energy.unsqueeze(1)], dim=1)


def test_ghost_jacobian_fn_matches_autograd() -> None:
    """``make_ghost_jacobian_fn`` 的逐面 ``vmap(jacrev)`` 与整体 autograd 一致。

    这条钉住的是一个**踩过的坑**：EOS 的正性检查里有 ``bool((values > 0).all())``，
    属于数据相关的 Python 分支，被 functorch 抓成
    「data-dependent control flow」直接报错。合成网格上的镜像测试用的是自己写的
    ghost 函数，绕过了 ``eos``，所以全绿也拦不住 —— 只有走到 ``_reflective`` /
    ``_no_slip`` 的真实路径才会炸。这里就用真实分派路径。
    """
    from pycfd.solver.bc import BoundaryRegion, make_ghost_jacobian_fn, make_ghost_states_fn

    n_cells = 6
    faces, volume = chain(n_cells)
    state = _state(n_cells, volume)
    boundary = torch.arange(faces.n_interior, len(faces))
    regions = (BoundaryRegion(kind="symmetry", face_index=boundary),)

    states_fn = make_ghost_states_fn(regions, faces, GAMMA)
    jac_fn = make_ghost_jacobian_fn(regions, faces, GAMMA)

    def ghost_flat(qflat: torch.Tensor) -> torch.Tensor:
        inner = Conserved(q=qflat.reshape(n_cells, 5), volume=volume)
        return states_fn(inner).reshape(-1)

    dense = torch.func.jacrev(ghost_flat)(state.q.reshape(-1))
    got = jac_fn(state)

    assert got.shape == (len(boundary), 5, 5)
    for row, cell in enumerate(faces.owner[faces.n_interior :].tolist()):
        want = dense[row * 5 : (row + 1) * 5, cell * 5 : (cell + 1) * 5]
        torch.testing.assert_close(got[row], want, rtol=1e-10, atol=1e-12)
        # 非对角块必须为零：逐面 5×5 表达成立的前提
        off = dense[row * 5 : (row + 1) * 5].clone()
        off[:, cell * 5 : (cell + 1) * 5] = 0.0
        assert float(off.abs().max()) < 1e-12
