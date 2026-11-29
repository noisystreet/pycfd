"""由算例构建网格与初场（docs/CASE_FORMAT.md / DATA_MODEL §5）。

`case/` 是**唯一**做「配置 → 张量」转换的地方：``[initial]`` 的原始量在这里变成
:class:`Conserved`，``shape`` / ``bounds`` 在这里变成 :class:`StructuredMesh`。
``solver/`` 只接受容器，不知道 TOML 的存在（AGENTS §2.1 的依赖方向）。

**M1 的边界局限**：``assemble()`` 目前只有零梯度（透射）边界，因此本模块只放行
``outlet`` 与退化方向的 ``symmetry``；``wall`` / ``inlet`` / ``farfield`` /
``periodic`` 一律报错。让用户跑出「看起来对但边界不对」的结果，比直接失败更糟。

**退化方向的 patch**：``build_structured`` 把 1D 展开成 ``(nx,1,1)``，因此 1D 网格
也有 ``y_*`` / ``z_*`` 共 4 组 patch。这些方向物理上等价于无限大平板，本模块自动
按 ``symmetry`` 补齐，**不要求**用户在 TOML 里写它们 —— 否则每个 1D 算例都要抄
四段无意义的配置。
"""

from __future__ import annotations

import torch

from pycfd.case.schema import BoundarySpec, Case, StateSpec
from pycfd.core.errors import CaseError
from pycfd.core.runtime import Runtime
from pycfd.mesh.boundary import BoundaryKind
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.solver.bc import BoundaryRegion
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import Conserved, Primitive

#: 各维度下**非退化**的坐标轴。其余轴的 patch 视为退化方向。
_ACTIVE_AXES: dict[int, tuple[str, ...]] = {
    1: ("x",),
    2: ("x", "y"),
    3: ("x", "y", "z"),
}

#: M1 能实现的边界类型。``periodic`` 未实现 —— 它需要面配对信息，而
#: ``BoundaryPatch`` 只存面号、不存「哪张面配哪张面」，待 2D 算例真正需要时再做。
_M1_SUPPORTED: tuple[BoundaryKind, ...] = (
    BoundaryKind.WALL,
    BoundaryKind.SYMMETRY,
    BoundaryKind.INLET,
    BoundaryKind.OUTLET,
    BoundaryKind.FARFIELD,
)


def _is_degenerate(patch_name: str, dim: int) -> bool:
    """判断 patch 是否落在退化方向上。"""
    axis = patch_name.split("_", 1)[0]
    return axis not in _ACTIVE_AXES[dim]


def build_mesh(case: Case, runtime: Runtime) -> StructuredMesh:
    """按 ``[mesh]`` 构建结构化网格。

    Args:
        case: 已校验的算例。
        runtime: 决定 dtype/device。

    Returns:
        :class:`StructuredMesh`，patch 命名为 ``x_min`` / ``x_max`` / …

    Raises:
        CaseError: ``kind`` 不是 ``structured``（``parse`` 阶段已拦截，这里兜底）。
    """
    if case.mesh.kind != "structured":
        raise CaseError(f'{case.source}: [mesh] M1 只支持 kind = "structured"')
    return build_structured(case.mesh.shape, case.mesh.bounds, runtime)


def _uniform_fields(
    spec: StateSpec, n_cells: int, runtime: Runtime
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把单状态展开成 ``(rho, vel, p)`` 三个张量。"""
    rho = runtime.tensor([spec.rho] * n_cells)
    vel = runtime.tensor([[spec.u, spec.v, spec.w]] * n_cells)
    p = runtime.tensor([spec.p] * n_cells)
    return rho, vel, p


def _piecewise_fields(
    case: Case, mesh: StructuredMesh, runtime: Runtime
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """沿 x 按 ``split`` 分两段。"""
    left = case.initial.left
    right = case.initial.right
    split = case.initial.split
    if left is None or right is None or split is None:
        raise CaseError(f"{case.source}: [initial] piecewise 缺少 left / right / split")

    x = mesh.cells.center[:, 0]
    in_left = x < split

    def pick(a: float, b: float) -> torch.Tensor:
        return torch.where(in_left, runtime.tensor([a]), runtime.tensor([b]))

    rho = pick(left.rho, right.rho)
    p = pick(left.p, right.p)
    vel = torch.zeros((len(mesh.cells), 3), dtype=rho.dtype, device=rho.device)
    vel[:, 0] = pick(left.u, right.u)
    vel[:, 1] = pick(left.v, right.v)
    vel[:, 2] = pick(left.w, right.w)
    return rho, vel, p


def build_initial(case: Case, mesh: StructuredMesh, runtime: Runtime) -> Conserved:
    """按 ``[initial]`` 构造初场。

    Args:
        case: 已校验的算例。
        mesh: 与算例匹配的网格。
        runtime: 决定 dtype/device。

    Returns:
        :class:`Conserved`，与 ``mesh.cells.volume`` 一致。

    Note:
        温度由 ``T = p / rho`` 导出：无量纲化后 ``R = 1``（ADR 0003），
        算例里的 ``gas_constant`` 只在 ``[freestream]`` 归一化时才有意义。
    """
    n_cells = len(mesh.cells)
    initial = case.initial

    if initial.kind == "uniform":
        if initial.uniform is None:
            raise CaseError(f"{case.source}: [initial] uniform 缺少 [initial.state]")
        rho, vel, p = _uniform_fields(initial.uniform, n_cells, runtime)
    elif initial.kind == "piecewise":
        rho, vel, p = _piecewise_fields(case, mesh, runtime)
    else:
        raise CaseError(f"{case.source}: [initial] M1 不支持 kind = {initial.kind!r}")

    prim = Primitive(rho=rho, vel=vel, p=p, T=p / rho)
    return IdealGas(gamma=case.physics.gamma).conserved_from_primitive(prim, mesh.cells.volume)


def build_boundary_regions(case: Case, mesh: StructuredMesh) -> tuple[BoundaryRegion, ...]:
    """把校验后的边界表映射成 solver 侧的数值条件。

    Args:
        case: 已校验的算例。
        mesh: 与算例匹配的网格。

    Returns:
        覆盖全部边界面的 :class:`BoundaryRegion`，可直接交给 ``integrate``。

    Raises:
        CaseError: patch 名不匹配，或使用了未实现的边界类型（由
            :func:`check_boundaries` 抛出）。
    """
    specs = check_boundaries(case, mesh)
    patches = {patch.name: patch for patch in mesh.patches}

    regions: list[BoundaryRegion] = []
    for spec in specs:
        state = (
            None
            if spec.state is None
            else (spec.state.rho, spec.state.u, spec.state.v, spec.state.w, spec.state.p)
        )
        regions.append(
            BoundaryRegion(
                kind=spec.kind.value,
                face_index=patches[spec.name].face_index,
                state=state,
                pressure=spec.pressure,
            )
        )
    return tuple(regions)


def check_boundaries(case: Case, mesh: StructuredMesh) -> tuple[BoundarySpec, ...]:
    """双向核对 ``[boundary.*]`` 与网格 patch，返回补齐后的边界表。

    退化方向的 patch 自动补 ``symmetry``；非退化方向缺失或多余均报错
    （CASE_FORMAT §7 第 10 条）。

    Args:
        case: 已校验的算例。
        mesh: 与算例匹配的网格。

    Returns:
        覆盖**全部** patch 的边界表，顺序按 patch 名排序。

    Raises:
        CaseError: patch 名不匹配，或使用了 M1 未实现的边界类型。
    """
    configured = {spec.name: spec for spec in case.boundaries}
    present = {patch.name for patch in mesh.patches}

    extra = sorted(set(configured) - present)
    if extra:
        raise CaseError(
            f"{case.source}: [boundary] 含网格中不存在的 patch {extra}；"
            f"网格 patch 为 {sorted(present)}"
        )

    resolved: list[BoundarySpec] = []
    missing: list[str] = []
    for name in sorted(present):
        spec = configured.get(name)
        if spec is None:
            if _is_degenerate(name, case.mesh.dim):
                resolved.append(BoundarySpec(name=name, kind=BoundaryKind.SYMMETRY))
            else:
                missing.append(name)
            continue
        if spec.kind not in _M1_SUPPORTED:
            raise CaseError(
                f"{case.source}: [boundary.{name}] kind = {spec.kind.value!r} 尚未实现；"
                "M1 只有零梯度边界，仅支持 "
                f"{[k.value for k in _M1_SUPPORTED]}"
            )
        resolved.append(spec)

    if missing:
        raise CaseError(
            f"{case.source}: [boundary] 缺少 patch {missing} 的配置；"
            "每个非退化方向的 patch 都必须显式给出 kind"
        )
    return tuple(resolved)
