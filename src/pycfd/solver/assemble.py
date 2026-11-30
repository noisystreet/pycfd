"""残差装配（无量纲，一阶）。

按 `DATA_MODEL` §6 的约定：

.. math::

    \\frac{dU_i}{dt} = -\\frac{1}{V_i}\\sum_{f\\in\\mathrm{faces}(i)} (F\\cdot n)_f A_f

符号：``owner`` 得 ``+F·n·A``、``neighbor`` 得 ``-F·n·A``；最后整体取负、再除体积。

`DATA_MODEL` §6 列的三个易错点分别由本实现的三处结构保证：

1. **边界面掩码** —— 内部面与边界面**分段**处理（靠 §4.1「内部面在前」的排序），
   不对 ``neighbor`` 做 `index_add_`，因此不存在 ``-1`` 落到末单元的问题。
2. **符号** —— ``owner`` 加、``neighbor`` 减，``dudt`` 最后统一取负。
3. **除体积的位置** —— 先散射、后除体积。反过来会为 ``owner`` / ``neighbor`` 各算
   一次除法，失去单次 `index_add_` 的收益。

粘性（NS）通量以**预计算张量**的形式并入（``viscous`` 参数）：它与无粘通量同为
「沿 ``+n`` 流出、已乘面积」，所以直接相加即可，符号与散射逻辑**完全复用**。
算粘性通量需要单元几何（梯度与面插值权重），而本函数只收 ``faces``，因此由调用方
（各 stepper）先算好 —— 这也是为什么它不在本文件里就地计算。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from pycfd.mesh.topology import Faces
from pycfd.solver.bc import GhostStatesFn
from pycfd.solver.flux import FluxFn, hllc_flux
from pycfd.solver.flux.hllc import face_states as first_order_states
from pycfd.solver.state import N_VARS, Conserved, Residual

#: 高阶重构：给定当前守恒量，返回**内部面**的左右状态 ``(n_interior, 5)``。
#:
#: 只覆盖内部面是有意的：边界面固定零梯度，重构不改变这一点。把边界也塞进来会让
#: 每个重构实现都必须重复一遍边界语义，而边界语义应当只有一处定义。
FaceStatesFn = Callable[[Conserved], "tuple[torch.Tensor, torch.Tensor]"]


@dataclass(frozen=True, slots=True)
class ViscousFluxes:
    """预计算的粘性面通量（``(n_faces, N_VARS)``，**已乘面积**，沿 ``+n`` 流出为正）。

    Attributes:
        flux: 与 ``faces`` **同序**的粘性通量；质量分量为 0（粘性不输运质量）。

    Note:
        单独包一层而不是直接传张量，是为了能在构造期校验形状 —— 行数对不对要到
        ``assemble`` 才知道，而那里已经不是"谁传错了"能定位的地方了。
        产出方是 :func:`pycfd.solver.viscous.viscous_flux`。
    """

    flux: torch.Tensor

    def __post_init__(self) -> None:
        if self.flux.ndim != 2 or self.flux.shape[1] != N_VARS:
            raise ValueError(
                f"viscous flux 必须是 (n_faces, {N_VARS})，收到 {tuple(self.flux.shape)}"
            )


@dataclass(frozen=True, slots=True)
class FaceStates:
    """面状态的来源。字段为 ``None`` 表示走一阶 / 零梯度的缺省路径。

    打包成对象而不是两个平铺参数，是因为 ``assemble`` 的调用方（各 stepper）
    自身已经占满参数预算，再拆开就会撞上「参数不得超过 6」的复杂度门禁。
    """

    #: 内部面的高阶重构。
    interior: FaceStatesFn | None = None
    #: 边界面的 ghost 状态。
    ghost: GhostStatesFn | None = None


def assemble(
    conserved: Conserved,
    faces: Faces,
    *,
    gamma: float,
    face_states: FaceStates | None = None,
    viscous: ViscousFluxes | None = None,
    flux: FluxFn = hllc_flux,
) -> Residual:
    """由守恒量与面拓扑装配残差 ``dU/dt``。

    Args:
        conserved: 当前守恒量（无量纲）。
        faces: 面拓扑，须满足「内部面在前」（DATA_MODEL §4.1）。
        gamma: 比热比。
        face_states: 面状态来源；``None`` 走一阶 / 零梯度。
        viscous: 预计算的粘性面通量；``None`` 表示纯 Euler（**默认**，原有行为逐位不变）。
        flux: 无粘数值通量实现，默认 :func:`hllc_flux`。换成 ``roe_flux`` 时粘性项
            不受影响（粘性通量由 ``viscous`` 单独提供，两者只做相加）。

    Returns:
        :class:`Residual`，与 ``conserved.q`` 同 device/dtype。

    Note:
        边界条件目前是**零梯度**（外部状态取 owner 的拷贝），即透射边界。
        对 Sod 这类波尚未抵达边界的算例足够；反射 / 入流等条件待 `solver/bc.py`
        落地后替换这里的 ghost 构造，装配逻辑本身不变。
    """
    q = conserved.q
    n_interior = faces.n_interior
    n_faces = len(faces)
    if viscous is not None and viscous.flux.shape[0] != n_faces:
        raise ValueError(
            f"viscous flux 的行数必须等于面数 {n_faces}，收到 {viscous.flux.shape[0]}。"
            "两者顺序也必须与 faces 一致（内部面在前）"
        )
    acc = torch.zeros_like(q)

    if n_interior:
        owner = faces.owner[:n_interior]
        neighbor = faces.neighbor[:n_interior]
        interior_fn = face_states.interior if face_states is not None else None
        if interior_fn is None:
            q_left, q_right = first_order_states(q, owner, neighbor)
        else:
            q_left, q_right = interior_fn(conserved)
        interior_flux = flux(
            q_left,
            q_right,
            faces.normal[:n_interior],
            faces.area[:n_interior],
            gamma=gamma,
        )
        if viscous is not None:
            interior_flux = interior_flux + viscous.flux[:n_interior]
        acc.index_add_(0, owner, interior_flux)
        acc.index_add_(0, neighbor, -interior_flux)

    if n_faces > n_interior:
        owner_boundary = faces.owner[n_interior:]
        ghost_fn = face_states.ghost if face_states is not None else None
        # ghost_fn 为 None 时走零梯度：外部状态取 owner 的拷贝。静止均匀流下两侧
        # p·n 在闭合面积分里恰好抵消，因此不会凭空给流场加力（这一条由单测钉住）。
        q_ghost = q[owner_boundary] if ghost_fn is None else ghost_fn(conserved)
        boundary_flux = flux(
            q[owner_boundary],
            q_ghost,
            faces.normal[n_interior:],
            faces.area[n_interior:],
            gamma=gamma,
        )
        # 边界面同样要加：壁面摩擦**只**存在于这里（法向差商由 ghost 给出）。
        # 漏掉这一行，壁面就变成无摩擦滑移 —— 而且残差仍然"守恒"，很难察觉。
        if viscous is not None:
            boundary_flux = boundary_flux + viscous.flux[n_interior:]
        acc.index_add_(0, owner_boundary, boundary_flux)

    dudt = -acc / conserved.volume.unsqueeze(1)
    return Residual(dudt=dudt)
