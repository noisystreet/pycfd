"""空间算子协议的不变量（ADR 0004 §6 步骤 2）。

重构的验收标准是「末态逐位一致」，但那是一次性的人工比对。这里把**不变量本身**
固化成测试，让将来的改动无法悄悄改变数值行为：

1. ``ExplicitOperator.residual`` 与直接调 ``assemble`` 必须**逐位**相同
   —— 算子只是把同一次调用搬了个位置，参数顺序、关键字都不能变；
2. 算子必须**无跨调用缓存** —— 粘性通量按传入状态重算。隐式的牛顿迭代会对不同状态
   反复调用，若某次结果被缓存，「同一状态给出不同残差」这类错误极难定位。
"""

from __future__ import annotations

import torch

from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.assemble import assemble
from pycfd.solver.eos import IdealGas
from pycfd.solver.operator import ExplicitOperator
from pycfd.solver.state import Conserved, Primitive

_GAMMA = 1.4


def _setup() -> tuple[StructuredMesh, Conserved]:
    """4x4 结构化网格 + 沿 x 线性变化的密度场（非均匀，避免平凡通过）。"""
    mesh = build_structured((4, 4), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    n = len(mesh.cells)
    x = mesh.cells.center[:, 0]
    prim = Primitive(
        rho=DEFAULT_RUNTIME.tensor([1.0 + float(v) for v in x]),
        vel=DEFAULT_RUNTIME.tensor([[0.5, 0.0, 0.0] for _ in range(n)]),
        p=DEFAULT_RUNTIME.tensor([1.0] * n),
        T=DEFAULT_RUNTIME.tensor([1.0] * n),
    )
    return mesh, IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)


def test_residual_matches_direct_assemble_bitwise() -> None:
    """``ExplicitOperator.residual`` 必须与直接 ``assemble`` 逐位相同。

    这是 ADR 0004 重构的唯一数值不变量：把 ``rk4_step`` 里的内联闭包搬进算子后，
    结果不能有任何变化。用 ``torch.equal``（不是 ``allclose``）—— 允许一点误差就等于
    允许「重构引入了数值变化」。
    """
    mesh, conserved = _setup()

    direct = assemble(conserved, mesh.faces, gamma=_GAMMA)
    via_operator = ExplicitOperator(faces=mesh.faces, gamma=_GAMMA).residual(conserved)

    assert torch.equal(direct.dudt, via_operator.dudt), (
        "算子路径与直接 assemble 不再逐位一致 —— 重构改变了数值行为"
    )


def test_operator_is_stateless_across_calls() -> None:
    """同一状态重复调用必须给相同结果；不同状态必须给不同结果。

    第二条是关键：若实现里偷偷缓存了第一次的通量，第二次换状态会返回旧值 —— 那在
    隐式迭代下就是「牛顿法不收敛」，而且极难从残差曲线看出来。
    """
    mesh, conserved = _setup()
    op = ExplicitOperator(faces=mesh.faces, gamma=_GAMMA)

    first = op.residual(conserved).dudt
    second = op.residual(conserved).dudt
    assert torch.equal(first, second), "同一状态两次调用结果不同 —— 算子带了跨调用状态"

    # 换一个明显不同的状态：把密度整体加倍
    perturbed = Conserved(
        q=conserved.q * torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0]), volume=conserved.volume
    )
    third = op.residual(perturbed).dudt
    assert not torch.equal(first, third), "换了状态残差却没变 —— 通量被缓存了"


def test_operator_passes_face_states_through() -> None:
    """``face_states`` 必须真的被转发给 ``assemble``（不能静默丢弃）。

    这里用一个「恒返回零梯度」的假面状态：若它被丢弃，``assemble`` 会走一阶路径，
    内部的左/右状态与边界 ghost 都不再受控，残差会与预期不同。用一次调用计数代替
    逐位比对，意图更直接。
    """
    mesh, conserved = _setup()
    calls: list[int] = []

    def interior(state: Conserved) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append(1)
        n = mesh.faces.n_interior
        owner = mesh.faces.owner[:n]
        left = state.q[owner]
        return left, left

    from pycfd.solver.assemble import FaceStates

    op = ExplicitOperator(
        faces=mesh.faces,
        gamma=_GAMMA,
        face_states=FaceStates(interior=interior, ghost=None),
    )
    op.residual(conserved)

    assert calls, "face_states.interior 没有被调用 —— 面状态在算子层被丢弃了"
