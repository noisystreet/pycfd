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

import numpy as np
import torch

from pycfd.case.schema import BoundarySpec, Case, StateSpec
from pycfd.core.errors import CaseError
from pycfd.core.runtime import Runtime
from pycfd.mesh.boundary import BoundaryKind, BoundaryPatch, match_periodic_faces
from pycfd.mesh.loaders import build_structured, load_cgns
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.transform import scale_mesh
from pycfd.mesh.unstructured import UnstructuredMesh
from pycfd.solver.bc import BoundaryRegion
from pycfd.solver.eos import IdealGas
from pycfd.solver.state import N_VARS, Conserved, Primitive
from pycfd.solver.viscosity import Sutherland
from pycfd.solver.viscous import ViscousModel

#: 各维度下**非退化**的坐标轴。其余轴的 patch 视为退化方向。
_ACTIVE_AXES: dict[int, tuple[str, ...]] = {
    1: ("x",),
    2: ("x", "y"),
    3: ("x", "y", "z"),
}

#: 能实现的边界类型。``periodic`` 需要面配对：``case/`` 调
#: :func:`pycfd.mesh.boundary.match_periodic_faces` 把面号配成 ``pair_owner``。
_M1_SUPPORTED: tuple[BoundaryKind, ...] = (
    BoundaryKind.WALL,
    BoundaryKind.WALL_NO_SLIP,
    BoundaryKind.SUPERSONIC_OUTLET,
    BoundaryKind.SYMMETRY,
    BoundaryKind.INLET,
    BoundaryKind.OUTLET,
    BoundaryKind.FARFIELD,
    BoundaryKind.PERIODIC,
)


def _is_degenerate(patch_name: str, dim: int) -> bool:
    """判断 patch 是否落在退化方向上。"""
    axis = patch_name.split("_", 1)[0]
    return axis not in _ACTIVE_AXES[dim]


def build_mesh(case: Case, runtime: Runtime) -> StructuredMesh | UnstructuredMesh:
    """按 ``[mesh]`` 构建网格。

    Args:
        case: 已校验的算例。
        runtime: 决定 dtype/device。

    Returns:
        ``kind = "structured"`` 时是 :class:`StructuredMesh`（patch 名为 ``x_min`` …）；
        ``kind = "file"`` 时是 :class:`UnstructuredMesh`（patch 名来自 CGNS 的 family）。

    Raises:
        CaseError: ``kind`` 未知，或 ``file`` 缺 ``path``。
        IoError: 网格文件读不出（格式不支持、容器不是 HDF5 等）。
    """
    if case.mesh.kind == "structured":
        return build_structured(case.mesh.shape, case.mesh.bounds, runtime)
    if case.mesh.kind == "file":
        if case.mesh.path is None:
            raise CaseError(f'{case.source}: [mesh] kind = "file" 缺少 path')
        loaded = load_cgns(case.mesh.path, runtime)
        # 建模单位不是米时换算（mm → m 用 scale = 0.001）
        return scale_mesh(loaded, case.mesh.scale)
    raise CaseError(f"{case.source}: [mesh] 未知的 kind = {case.mesh.kind!r}")


def _nondimensional_state(case: Case, spec: StateSpec) -> StateSpec:
    """把算例里写的**原始量** ``rho/u/v/w/p`` 归一到无量纲（CASE_FORMAT §6）。

    给了 ``[freestream]`` 就按 SI 读入（kg/m³、m/s、Pa）并除以 ``rho_ref`` /
    ``U_ref`` / ``p_ref``；**没给**则原样返回 —— 判定方式由算例文件显式决定，
    不靠数值大小推断（ADR 0003 §2.4）。

    Note:
        归一化只在这里发生一次：求解器拿到的一律是 ``rho* = 1``、``u* = M``、
        ``p* = 1/gamma`` 这类无量纲量，不会把 Pa 当 ``p*`` 用（AGENTS §2.2）。
    """
    scales = case.scales
    if scales is None:
        return spec
    return StateSpec(
        rho=scales.to_nondimensional_density(spec.rho),
        u=scales.to_nondimensional_velocity(spec.u),
        v=scales.to_nondimensional_velocity(spec.v),
        w=scales.to_nondimensional_velocity(spec.w),
        p=scales.to_nondimensional_pressure(spec.p),
    )


def _nondimensional_pressure(case: Case, value: float | None) -> float | None:
    """``[boundary.<name>].p``（``outlet`` 的静压，Pa）归一化，口径同 state。

    必须与 ``[initial]`` 用同一套参考量：``outlet`` 的 ``p`` 会真的生效，与当地
    压力不一致就会在边界凭空造出压力阶跃（CASE_FORMAT §7）。
    """
    if value is None or case.scales is None:
        return value
    return case.scales.to_nondimensional_pressure(value)


def _uniform_fields(
    spec: StateSpec, n_cells: int, runtime: Runtime
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把单状态展开成 ``(rho, vel, p)`` 三个张量。"""
    rho = runtime.tensor([spec.rho] * n_cells)
    vel = runtime.tensor([[spec.u, spec.v, spec.w]] * n_cells)
    p = runtime.tensor([spec.p] * n_cells)
    return rho, vel, p


def _piecewise_fields(
    case: Case, mesh: StructuredMesh | UnstructuredMesh, runtime: Runtime
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """沿 x 按 ``split`` 分两段。"""
    left = case.initial.left
    right = case.initial.right
    split = case.initial.split
    if left is None or right is None or split is None:
        raise CaseError(f"{case.source}: [initial] piecewise 缺少 left / right / split")
    # 有 [freestream] 时两段状态按 SI 读入，归一化后才能进 Primitive（CASE_FORMAT §6）
    left = _nondimensional_state(case, left)
    right = _nondimensional_state(case, right)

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


def build_initial(
    case: Case, mesh: StructuredMesh | UnstructuredMesh, runtime: Runtime
) -> Conserved:
    """按 ``[initial]`` 构造初场。

    Args:
        case: 已校验的算例。
        mesh: 与算例匹配的网格。
        runtime: 决定 dtype/device。

    Returns:
        :class:`Conserved`，与 ``mesh.cells.volume`` 一致。

    Note:
        ``uniform`` / ``piecewise`` 的状态按 **SI** 读入（kg/m³、m/s、Pa），有
        ``[freestream]`` 时在这里归一化；没有 ``[freestream]`` 时数值本身已是无量纲值，
        不做缩放（CASE_FORMAT §5.2）。``kind = "file"`` 是例外：``.npz`` 里存的就是
        无量纲守恒量，见 :func:`_initial_from_file`。

        温度由 ``T = p / rho`` 导出：无量纲化后 ``R = 1``（ADR 0003），
        算例里的 ``gas_constant`` 只在 ``[freestream]`` 归一化时才有意义。
    """
    n_cells = len(mesh.cells)
    initial = case.initial

    if initial.kind == "uniform":
        if initial.uniform is None:
            raise CaseError(f"{case.source}: [initial] uniform 缺少 [initial.state]")
        state = _nondimensional_state(case, initial.uniform)
        rho, vel, p = _uniform_fields(state, n_cells, runtime)
    elif initial.kind == "piecewise":
        rho, vel, p = _piecewise_fields(case, mesh, runtime)
    elif initial.kind == "file":
        return _initial_from_file(case, mesh, runtime)
    else:
        raise CaseError(f"{case.source}: [initial] 不支持 kind = {initial.kind!r}")

    prim = Primitive(rho=rho, vel=vel, p=p, T=p / rho)
    return IdealGas(gamma=case.physics.gamma).conserved_from_primitive(prim, mesh.cells.volume)


def _initial_from_file(
    case: Case, mesh: StructuredMesh | UnstructuredMesh, runtime: Runtime
) -> Conserved:
    """从 ``[initial] path`` 指向的 ``.npz`` 读守恒量。

    文件必须含键 ``q``，形状 ``(n_cells, 5)``，分量顺序 ``[rho, rho*u, rho*v, rho*w, E]``
    （DATA_MODEL §5.1）。存的是**无量纲守恒量**，不做任何归一化 —— 与 ``uniform`` /
    ``piecewise`` 走 ``[freestream]`` 归一化不同，这条路径要求调用方自己给对量纲。

    存在意义：``uniform`` / ``piecewise`` 只能表达常数与阶跃，而**格式阶数验证**
    需要非均匀的**光滑**初场（阶跃会让 L1 误差退化成一阶，测不出二阶格式的阶）。
    """
    path = case.initial.path
    if path is None:
        raise CaseError(f"{case.source}: [initial] kind = 'file' 缺少 path")

    try:
        with np.load(path) as data:
            if "q" not in data:
                raise CaseError(
                    f"{path}: 缺少键 'q'；需要形状 (n_cells, 5) 的守恒量 "
                    "[rho, rho*u, rho*v, rho*w, E]"
                )
            q = np.array(data["q"], dtype=np.float64, copy=True)
    except OSError as exc:
        raise OSError(f"{path}: 无法读取初场文件（{exc}）") from exc

    n_cells = len(mesh.cells)
    if q.shape != (n_cells, N_VARS):
        raise CaseError(
            f"{path}: q 形状必须是 ({n_cells}, {N_VARS})（与当前网格一致），收到 {q.shape}"
        )
    if not np.isfinite(q).all():
        raise CaseError(f"{path}: q 含 nan / inf")

    out = Conserved(
        q=torch.as_tensor(q, dtype=runtime.dtype, device=runtime.device),
        volume=mesh.cells.volume,
    )
    # 负压会让声速变 nan、dt 静默塌缩：在构造阶段就拒绝，别等到第 3 步才发散。
    prim = IdealGas(gamma=case.physics.gamma).primitive(out)
    if bool((prim.rho <= 0.0).any()) or bool((prim.p <= 0.0).any()):
        raise CaseError(
            f"{path}: 初场含非正密度或非正压力（ρ_min = {float(prim.rho.min()):.6e}，"
            f"p_min = {float(prim.p.min()):.6e}）"
        )
    return out


def build_boundary_regions(
    case: Case, mesh: StructuredMesh | UnstructuredMesh
) -> tuple[BoundaryRegion, ...]:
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
    tolerance = _periodic_tolerance(mesh)

    regions: list[BoundaryRegion] = []
    for spec in specs:
        # inlet / farfield 的 state 有 [freestream] 时是 SI，这里归一化一次；
        # 求解器只看见无量纲元组（AGENTS §2.2）。
        scaled = None if spec.state is None else _nondimensional_state(case, spec.state)
        state = None if scaled is None else (scaled.rho, scaled.u, scaled.v, scaled.w, scaled.p)
        pair_owner = (
            _periodic_pair_owner(case, mesh, patches, spec, tolerance)
            if spec.kind is BoundaryKind.PERIODIC
            else None
        )
        regions.append(
            BoundaryRegion(
                kind=spec.kind.value,
                face_index=patches[spec.name].face_index,
                state=state,
                pressure=_nondimensional_pressure(case, spec.pressure),
                temperature=_nondimensional_wall_temperature(case, spec),
                pair_owner=pair_owner,
            )
        )
    return tuple(regions)


def _periodic_tolerance(mesh: StructuredMesh | UnstructuredMesh) -> float:
    """周期配对的形心容差：面形心包围盒最大跨度的 ``1e-6``。

    规则周期网格上配对偏差是浮点级（相对 ~1e-16），这个阈值足够严到能抓住错配；
    放宽到 ``1e-6`` 是为了容纳「坐标写成单精度再转回双精度」的导入网格。
    """
    center = mesh.faces.center
    span = center.max(dim=0).values - center.min(dim=0).values
    scale = float(span.max())
    return max(scale, 1.0) * 1e-6


def _periodic_pair_owner(
    case: Case,
    mesh: StructuredMesh | UnstructuredMesh,
    patches: dict[str, BoundaryPatch],
    spec: BoundarySpec,
    tolerance: float,
) -> torch.Tensor:
    """算出 ``periodic`` patch 每个面对应的**对侧单元**号。

    几何配对看面（:func:`pycfd.mesh.boundary.match_periodic_faces`），而 ghost 需要的是
    状态所在的单元 —— 所以这里把「对侧面号」再映射成 ``faces.owner``。周期边界两面都是
    边界（``neighbor == -1``），状态只能从 owner 侧取。
    """
    if spec.pair is None:
        raise CaseError(
            f"{case.source}: [boundary.{spec.name}] kind = 'periodic' 必须给出 pair"
            "（指向对侧 patch 名）"
        )
    other = patches.get(spec.pair)
    if other is None:
        raise CaseError(
            f"{case.source}: [boundary.{spec.name}] 的 pair = {spec.pair!r} 不在网格 patch 中；"
            f"现有 patch 为 {sorted(patches)}"
        )
    paired = match_periodic_faces(
        mesh.faces,
        patches[spec.name].face_index,
        other.face_index,
        tolerance=tolerance,
    )
    return mesh.faces.owner[paired]


def _nondimensional_wall_temperature(case: Case, spec: BoundarySpec) -> float | None:
    """壁温归一化：有 ``[freestream]`` 时把 K 除掉 ``T_ref = T_∞``，否则原样当作 ``T̂``。

    与 CASE_FORMAT §5.2 的口径一致：给了 ``[freestream]`` 就是有量纲输入。这里是**唯一**
    一处壁温换算，求解器只看见 ``T_hat``（AGENTS §2.2 的有量纲边界）。
    """
    if spec.temperature is None:
        return None
    if case.scales is None:
        return spec.temperature
    return case.scales.to_nondimensional_temperature(spec.temperature)


def check_boundaries(
    case: Case, mesh: StructuredMesh | UnstructuredMesh
) -> tuple[BoundarySpec, ...]:
    """双向核对 ``[boundary.*]`` 与网格 patch，返回补齐后的边界表。

    两类网格的规则不同：

    - **结构化**：patch 名由坐标轴生成（``x_min`` …），退化方向自动补 ``symmetry``；
      非退化方向缺失即报错。
    - **文件网格**：patch 名来自 CGNS 的 family（``IN`` / ``WALL`` …），无法用坐标轴
      推断。TOML 给了就用 TOML 的 kind（允许覆盖），没给则沿用 CGNS 推断的 kind。
      「网格有而 TOML 没配」**不算错** —— 否则每个 CGNS 算例都要把 patch 名全抄一遍。

    Args:
        case: 已校验的算例。
        mesh: 与算例匹配的网格。

    Returns:
        覆盖**全部** patch 的边界表，顺序按 patch 名排序。

    Raises:
        CaseError: patch 名不匹配，或使用了 M1 未实现的边界类型。
    """
    structured = isinstance(mesh, StructuredMesh)
    configured = {spec.name: spec for spec in case.boundaries}
    present = {patch.name for patch in mesh.patches}
    by_name = {patch.name: patch for patch in mesh.patches}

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
            if structured and _is_degenerate(name, case.mesh.dim):
                resolved.append(BoundarySpec(name=name, kind=BoundaryKind.SYMMETRY))
            elif not structured:
                # 文件网格：只有网格层**认得** family 名时才沿用；认不得（kind=None）
                # 就当作「缺配置」——判定权在配置文件，不做名字猜测。
                inferred = by_name[name].kind
                if inferred is None:
                    missing.append(name)
                else:
                    resolved.append(BoundarySpec(name=name, kind=inferred))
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


def build_viscous_model(case: Case) -> ViscousModel | None:
    """把 ``[physics]`` + ``[freestream]`` 转成求解器侧的粘性模型。

    Args:
        case: 已校验的算例。

    Returns:
        ``model = "navier_stokes"`` 时返回 :class:`ViscousModel`；否则 ``None``（纯 Euler）。

    Note:
        ``S*`` 的无量纲化**只在这里发生一次**：``Sutherland.from_dimensions`` 接收有量纲的
        ``S`` 与 ``T_ref = T_∞``，之后求解器只看见 ``S*``。这样「有量纲」不会越过 ``case/``
        边界（AGENTS §2.2）。

    Raises:
        CaseError: ``navier_stokes`` 却缺 ``[freestream]`` 或 ``reynolds``。正常情况下
            ``parse`` 已经拦住，这里是给直接构造 ``Case`` 的调用方的兜底。
    """
    if case.physics.model != "navier_stokes":
        return None
    if case.freestream is None:
        raise CaseError(f"{case.source}: navier_stokes 需要 [freestream]（提供 T_inf）")
    if case.physics.reynolds is None:
        raise CaseError(f"{case.source}: navier_stokes 需要 reynolds")

    # "constant" 就是 mu_hat ≡ 1：给 None 让求解器走常数粘度分支。
    # Sutherland 需要 T_ref，所以只有非 constant 分支才用到 freestream.temperature。
    sutherland = (
        None
        if case.physics.viscosity == "constant"
        else Sutherland.from_dimensions(case.physics.sutherland, case.freestream.temperature)
    )
    return ViscousModel(
        reynolds=case.physics.reynolds,
        prandtl=case.physics.prandtl,
        gamma=case.physics.gamma,
        sutherland=sutherland,
    )
