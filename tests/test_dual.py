r"""格点型（node-centered）对偶网格的测试。

**为什么这些断言值得写**：对偶网格的几何算错**不会让任何东西崩掉**。体积偏一半，
残差就整体乘 2，流场仍然光滑、仍然「守恒」、仍然收敛，只是答案不对。所以这里全部
用可手算的规则网格，把解析值一条条钉死。

断言分三层：

1. **解析值**：均匀直角网格上对偶体积与面面积有闭式（内部节点 ``V_cell / 2^d``、
   边界节点减半、角点再减半）。
2. **契约**：内部面在前、边界面 ``neighbor == -1``、法向单位、内部面定向
   （``normal · (c_neighbor - c_owner) > 0``）。
3. **端到端**：把对偶网格喂给 ``assemble``，均匀流残差必须恒为 0 —— 这一条同时验证了
   「每个节点的面闭合」与「通量方向与对偶面法向一致」，是前两层之外唯一能抓到
   「面积算对了但 sign 反了」的证据。
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pycfd.core.runtime import DEFAULT_RUNTIME, Runtime
from pycfd.mesh.boundary import BoundaryKind, BoundaryPatch
from pycfd.mesh.dual import build_dual_mesh, build_dual_mesh_unstructured
from pycfd.mesh.loaders import (
    _uniform_hex_grid,
    build_faces_with_topology,
    build_structured,
)
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces
from pycfd.mesh.transform import scale_mesh
from pycfd.mesh.unstructured import UnstructuredMesh
from pycfd.solver.assemble import assemble
from pycfd.solver.state import Conserved

#: 均匀网格上的解析容差。几何在 float64 下算，只差舍入。
_TOL = 1e-12


def _dual(shape: tuple[int, ...], bounds: tuple[tuple[float, float], ...]) -> StructuredMesh:
    """建原始网格再对偶化。"""
    return build_dual_mesh(build_structured(shape, bounds, DEFAULT_RUNTIME))


def test_1d_node_count_and_shape() -> None:
    """1D 4 单元 → 5×2×2 节点（退化方向补齐到三维，与 build_structured 一致）。"""
    dual = _dual((4,), ((0.0, 1.0),))

    assert dual.shape == (5, 2, 2)
    assert len(dual.cells) == 20
    assert dual.dim == 3


def test_1d_volume_halves_at_both_ends() -> None:
    """1D 均匀：内部节点体积 = dx/4，两端 = dx/8。

    ``/4`` 来自**退化方向**（y、z）：1D 网格被展开成 ``(nx,1,1)`` 六面体，所以那两个
    方向各有 2 个节点、每个占半格，``0.5 × 0.5 = 0.25``。总和仍是域体积：
    ``3·dx/4 + 2·dx/8 = dx``。
    """
    nx = 4
    dual = _dual((nx,), ((0.0, 1.0),))
    dx = 1.0 / nx
    degen = 0.5 * 0.5

    volume = dual.cells.volume
    for i in range(nx + 1):
        expected = dx * degen * (0.5 if i in (0, nx) else 1.0)
        assert abs(float(volume[dual.index(i, 0, 0)]) - expected) < _TOL, f"节点 i={i}"


def test_2d_interior_boundary_corner_volumes() -> None:
    """2D 3×3 单元（dx=1/3, dy=2/3）：内部 ``dx·dy/2``，边界再乘 1/2。

    同样带一个退化方向（z）的 ``0.5``：2D 网格是 ``(nx,ny,1)`` 六面体。
    """
    nx, ny = 3, 3
    dual = _dual((nx, ny), ((0.0, 1.0), (0.0, 2.0)))
    dx, dy = 1.0 / nx, 2.0 / ny
    slab = dx * dy * 0.5

    def expected(i: int, j: int) -> float:
        fx = 0.5 if i in (0, nx) else 1.0
        fy = 0.5 if j in (0, ny) else 1.0
        return slab * fx * fy

    for i, j in [(0, 0), (0, 1), (1, 0), (1, 1), (nx, ny), (nx, 1), (2, 2)]:
        got = float(dual.cells.volume[dual.index(i, j, 0)])
        assert abs(got - expected(i, j)) < _TOL, f"节点 ({i},{j})"


def test_degenerate_directions_multiply_the_dof() -> None:
    """1D/2D 网格对偶化后，退化方向各多一层节点（DOF 变 2^d 倍）。

    这是「1D 也展开成 ``(nx,1,1)`` 六面体」这一既有约定的直接后果
    （``build_structured`` 的文档已写明退化方向同样生成面）。代价：1D 的节点数是
    ``4(nx+1)`` 而不是 ``nx+1``，退化方向的面必须靠 ``symmetry`` 零通量化 —— 各列
    会**逐位相同**地演化，所以答案对、算力浪费。收益：不必为 1D/2D 再写一份拓扑。

    **要消除这个倍数得改成真正的 1D/2D 容器**，那是比「格心 → 格点」更大的改动，
    不在本次范围内。这里把倍数写成断言，是为了让将来有人被 ``4(nx+1)`` 惊到时
    能立刻看到原因，而不是去怀疑对偶构造算错了。
    """
    nx = 5
    dual = _dual((nx,), ((0.0, 1.0),))
    assert len(dual.cells) == 4 * (nx + 1)
    assert dual.shape == (nx + 1, 2, 2)


def test_dual_volume_sums_to_domain_volume() -> None:
    """对偶网格是原域的**分割**，不是重采样：体积和必须不变。"""
    for shape, bounds in [
        ((10,), ((0.0, 1.0),)),
        ((4, 3), ((0.0, 1.0), (0.0, 2.0))),
        ((2, 2, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))),
    ]:
        primal = build_structured(shape, bounds, DEFAULT_RUNTIME)
        dual = build_dual_mesh(primal)
        assert abs(float(dual.cells.volume.sum()) - float(primal.cells.volume.sum())) < _TOL


def test_face_counts_match_analytic_formula() -> None:
    """面数按 ``n_a·(n_b+1)·(n_c+1)`` 逐方向累加，边界 6 组。"""
    shape = (3, 4)
    dual = _dual(shape, ((0.0, 1.0), (0.0, 1.0)))
    ni, nj, nk = dual.shape
    # 单元数 = 节点数 - 1（每方向）
    nx, ny, nz = ni - 1, nj - 1, nk - 1

    interior = nx * nj * nk + ni * ny * nk + ni * nj * nz
    boundary = 2 * nj * nk + 2 * ni * nk + 2 * ni * nj

    assert dual.faces.n_interior == interior
    assert len(dual.faces) - dual.faces.n_interior == boundary


def test_interior_faces_come_first() -> None:
    """「内部面在前」是性能契约（DATA_MODEL §4.1），装配靠 ``[:n_interior]`` 切片。"""
    dual = _dual((3, 3), ((0.0, 1.0), (0.0, 1.0)))
    n_interior = dual.faces.n_interior

    assert n_interior > 0
    assert not bool(dual.faces.is_boundary[:n_interior].any())
    assert bool(dual.faces.is_boundary[n_interior:].all())
    assert bool((dual.faces.neighbor[n_interior:] == -1).all())
    assert bool((dual.faces.neighbor[:n_interior] >= 0).all())


def test_normals_are_unit() -> None:
    """``‖n‖ = 1``（DATA_MODEL §4.1）。"""
    dual = _dual((3, 3, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))
    lengths = torch.sqrt((dual.faces.normal * dual.faces.normal).sum(dim=-1))
    assert float((lengths - 1.0).abs().max()) < _TOL


def test_interior_normal_points_from_owner_to_neighbor() -> None:
    """内部面法向从 owner 指向 neighbor（DATA_MODEL §4.4）。写反则残差整体变号。"""
    dual = _dual((3, 4, 2), ((0.0, 1.0), (0.0, 2.0), (0.0, 1.0)))
    n_interior = dual.faces.n_interior
    owner_center = dual.cells.center[dual.faces.owner[:n_interior]]
    neighbor_center = dual.cells.center[dual.faces.neighbor[:n_interior]]
    dot = (dual.faces.normal[:n_interior] * (neighbor_center - owner_center)).sum(dim=-1)

    assert float(dot.min()) > 0.0


def test_boundary_normals_point_outward() -> None:
    """边界面法向朝外。

    格点型下**不能**用 ``normal · (center_face - center_owner) > 0`` 判（节点就在边界
    面上，这个点积恰为 0 —— 见 ``test_boundary_node_sits_on_the_wall``）。改用更强的
    等价判据：每个边界面法向沿**单一坐标轴**，且指向该面上面心所在端的外侧。
    """
    dual = _dual((3, 3), ((0.0, 1.0), (0.0, 1.0)))
    n_interior = dual.faces.n_interior
    boundary_normal = dual.faces.normal[n_interior:]
    boundary_center = dual.faces.center[n_interior:]

    nonzero = boundary_normal != 0.0
    # 对偶面是坐标平面上的轴对齐面：法向必须恰好沿一个坐标轴
    assert bool((nonzero.sum(dim=-1) == 1).all())

    rows = torch.arange(boundary_normal.shape[0])
    axis_of = nonzero.to(torch.float64).argmax(dim=-1)
    position = boundary_center[rows, axis_of]
    direction = boundary_normal[rows, axis_of]

    # 面心落在端面上，法向朝域外：起点端为负、终点端为正
    assert bool(((position < _TOL) | (position > 1.0 - _TOL)).all())
    at_min = position < _TOL
    assert bool((direction[at_min] < 0.0).all())
    assert bool((direction[~at_min] > 0.0).all())


def test_boundary_node_sits_on_the_wall() -> None:
    """格点型的固有性质：边界节点的坐标就在物理边界面上。

    所以对边界面 ``normal · (c_face - c_owner) == 0``，**不是** ``> 0``。

    与 ``mesh/check.py`` 的关系（容易想反，特意记下）：现有自检**不需要为格点型改动** ——
    ``check_face_orientation`` 默认直接返回，且只检查**内部面**；``check_mesh`` 又刻意
    不包含它。所以对偶网格能通过全部现有自检。

    代价是「边界面法向朝外」在格点型下**失去了几何判据**（点积恒为 0），只能由
    「体积为正」间接保证。对偶网格是轴对齐的，可以强判，见
    ``test_boundary_normals_point_outward``；将来的通用 median-dual 没有这个便宜可占，
    那时需要另找判据（例如与「相邻内部节点 → 边界节点」方向的夹角）。
    """
    dual = _dual((3, 3), ((0.0, 1.0), (0.0, 1.0)))
    n_interior = dual.faces.n_interior
    owner_center = dual.cells.center[dual.faces.owner[n_interior:]]
    delta = dual.faces.center[n_interior:] - owner_center
    dot = (dual.faces.normal[n_interior:] * delta).sum(dim=-1)

    assert float(dot.abs().max()) < _TOL
    # 且确实有一批边界节点的法向跨度为零（角点/边上的节点在另外两个方向也在边界上）
    assert bool((delta.abs() < _TOL).any(dim=-1).all())


def test_faces_close_per_node() -> None:
    """每个节点的 ``Σ A_f n_f = 0`` —— 控制体闭合，均匀场才不会凭空产生残差。"""
    dual = _dual((4, 3, 2), ((0.0, 1.0), (0.0, 2.0), (0.0, 1.0)))
    n_nodes = len(dual.cells)
    area_vec = dual.faces.area.unsqueeze(-1) * dual.faces.normal

    acc = torch.zeros((n_nodes, 3), dtype=area_vec.dtype)
    acc.index_add_(0, dual.faces.owner, area_vec)
    interior = ~dual.faces.is_boundary
    acc.index_add_(0, dual.faces.neighbor[interior], -area_vec[interior])

    assert float(acc.abs().max()) < _TOL


def test_index_agrees_with_node_centers() -> None:
    """``index(i,j,k)`` 必须真的指向那个节点（不依赖公式的书写形式）。

    与 ``test_structured_build.test_index_agrees_with_cell_centers`` 同一手法：
    拿 ``index`` 的返回值去查 ``cells.center``。
    """
    dual = _dual((3, 3), ((0.0, 1.0), (0.0, 2.0)))
    ni, nj, _ = dual.shape

    for i in (0, 1, ni - 1):
        for j in (0, 1, nj - 1):
            center = dual.cells.center[dual.index(i, j, 0)]
            assert abs(float(center[0]) - i / 3.0) < _TOL
            assert abs(float(center[1]) - j * 2.0 / 3.0) < _TOL


def test_patches_cover_all_boundary_faces_once() -> None:
    """6 组 patch、名字沿用坐标键、且整体不重不漏。"""
    dual = _dual((3, 4), ((0.0, 1.0), (0.0, 1.0)))

    assert [p.name for p in dual.patches] == [
        "x_min",
        "x_max",
        "y_min",
        "y_max",
        "z_min",
        "z_max",
    ]
    covered = torch.cat([p.face_index for p in dual.patches])
    boundary_faces = torch.arange(dual.faces.n_interior, len(dual.faces), dtype=torch.int64)
    assert int(covered.numel()) == int(boundary_faces.numel())
    assert bool(torch.equal(torch.sort(covered).values, boundary_faces))


def test_points_are_dropped_so_dual_of_dual_is_refused() -> None:
    """对偶网格的顶点是「原单元形心 + 面心 + 边中点」，不是节点 —— 不给 points，
    再对偶化一次必须明确报错而不是拿节点坐标冒充。"""
    dual = _dual((3,), ((0.0, 1.0),))

    assert dual.points is None
    with pytest.raises(ValueError, match="points"):
        build_dual_mesh(dual)


def test_rejects_mesh_without_points() -> None:
    """没有顶点坐标时必须报错：``cells.center`` 是形心，反推不出顶点。"""
    primal = build_structured((3,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    stripped = StructuredMesh(
        faces=primal.faces, cells=primal.cells, shape=primal.shape, patches=primal.patches
    )

    assert stripped.points is None
    with pytest.raises(ValueError, match="顶点坐标"):
        build_dual_mesh(stripped)


def test_rejects_non_tensor_product_grid() -> None:
    """曲线坐标网格不是张量积，必须报错而不是把曲线当直线算面积。"""
    primal = build_structured((3, 3), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    points = primal.points
    assert points is not None
    # 沿 y 方向按 x 位置剪切：x 分量不再只取 4 个唯一值
    skewed = points.clone()
    skewed[:, 0] = skewed[:, 0] + 0.3 * skewed[:, 1]
    tampered = StructuredMesh(
        faces=primal.faces,
        cells=primal.cells,
        shape=primal.shape,
        patches=primal.patches,
        points=skewed,
    )

    with pytest.raises(ValueError, match="直角张量积"):
        build_dual_mesh(tampered)


def test_dtype_follows_runtime() -> None:
    """几何降到 f32 时形状与 dtype 契约保持一致（DATA_MODEL §3）。"""
    runtime32 = Runtime(dtype=torch.float32, device=torch.device("cpu"))
    primal = build_structured((3, 3), ((0.0, 1.0), (0.0, 1.0)), runtime32)
    dual = build_dual_mesh(primal)

    assert dual.faces.area.dtype == torch.float32
    assert dual.faces.normal.dtype == torch.float32
    assert dual.cells.volume.dtype == torch.float32
    assert dual.cells.center.dtype == torch.float32
    # 索引与布尔字段永远是 int64 / bool，不受 dtype 影响
    assert dual.faces.owner.dtype == torch.int64
    assert dual.faces.is_boundary.dtype == torch.bool
    assert abs(float(dual.cells.volume.sum()) - 1.0) < 1e-6


@pytest.mark.parametrize(("u_inf", "label"), [(0.0, "static"), (0.8, "moving")])
def test_uniform_flow_has_zero_residual_on_dual_mesh(u_inf: float, label: str) -> None:
    """均匀流在透射边界下残差恒为 0 —— 对偶网格「能用」的最强证据。

    静止与运动两种都测：静止只验证 ``Σ A n = 0``（闭合），运动还额外验证通量的
    方向一致性（``u·Σ A n`` 项），能抓到「面积对但 sign 反」这种闭合性抓不到的错。

    这是跨模块的端到端证据，所以放在这里而不是 ``test_assemble.py`` —— 断言的主语
    是对偶网格本身。
    """
    dual = _dual((4, 3), ((0.0, 1.0), (0.0, 1.0)))
    n_nodes = len(dual.cells)
    gamma = 1.4
    rho = torch.ones(n_nodes, dtype=torch.float64) * 1.2
    p = torch.ones(n_nodes, dtype=torch.float64) * (1.0 / gamma)
    vel = torch.zeros((n_nodes, 3), dtype=torch.float64)
    vel[:, 0] = u_inf

    momentum = rho.unsqueeze(-1) * vel
    energy = p / (gamma - 1.0) + 0.5 * rho * (vel * vel).sum(dim=-1)
    q = torch.cat([rho.unsqueeze(-1), momentum, energy.unsqueeze(-1)], dim=1)
    conserved = Conserved(q=q, volume=dual.cells.volume)

    residual = assemble(conserved, dual.faces, gamma=gamma)

    assert float(residual.dudt.abs().max()) < 1e-12, label


@pytest.mark.parametrize(
    ("lo", "hi"),
    [(0.0, 1.0), (1.0e3, 1.0e3 + 1.0), (1.0e6, 1.0e6 + 1.0)],
    ids=["origin", "far_1e3", "far_1e6"],
)
def test_accepts_meshes_far_from_origin(lo: float, hi: float) -> None:
    """远离原点的网格必须能通过体积自检。

    散度定理的单项 ``|x_f|·A_f`` 比合成体积大 ``|x|/h`` 倍，所以相对误差的量级是
    ``eps·|x|/h`` 而**不是** ``eps``。用固定 ``1e-12`` 会把这类**合法**网格误判成
    几何错误（实测 1e6 那一档已到 4.7e-09），而
    ``tests/test_mesh_geometry_precision.py`` 恰恰要求支持 ``|x|/单元尺度 ≳ 1e3``。
    容差必须随坐标量级走。
    """
    extent = hi - lo
    dual = build_dual_mesh(build_structured((40,), ((lo, hi),), DEFAULT_RUNTIME))

    assert abs(float(dual.cells.volume.sum()) - extent) < 1e-9 * extent


def test_scale_mesh_scales_points_of_structured_mesh() -> None:
    """``scale_mesh`` 必须同时缩放 ``StructuredMesh.points``。

    漏缩会让对偶体积错 ``factor^3``，而且**对偶构造的自检抓不到** —— 它的解析基准
    来自同一份未缩的 points，会自洽地一起错。这是最难发现的一类：几何自检全绿、
    体积和「守恒」，唯独单位是错的。
    """
    mm = build_structured((4,), ((0.0, 1.0e-3),), DEFAULT_RUNTIME)
    assert mm.points is not None
    # 只取 x 列：退化方向（y/z）的坐标是 (0,1) 区间的 0/1，与求解尺度无关
    assert abs(float(mm.points[:, 0].max()) - 1.0e-3) < 1e-18

    scaled = scale_mesh(mm, 1000.0)
    # scale_mesh 的返回类型是 Mesh = StructuredMesh | UnstructuredMesh；这里窄化一下
    assert isinstance(scaled, StructuredMesh)

    assert scaled.points is not None
    assert abs(float(scaled.points[:, 0].max()) - 1.0) < _TOL
    # 对偶网格必须与缩放后**格心网格**的体积一致。
    #
    # 注意不能用「域长 1.0 ⇒ 体积和 1.0」来断言：`scale_mesh` 会把**退化方向**也乘
    # factor（1D 网格的 y/z 从 1 变成 factor），所以缩放后的域体积是
    # `extent · factor^(d-1)` 而不是 `extent`。这是 scale_mesh 的既有语义，
    # 格心型一直如此。这里只钉住「对偶是格心的分割」这一条不变量。
    dual = build_dual_mesh(scaled)
    total = float(scaled.cells.volume.sum())
    assert abs(float(dual.cells.volume.sum()) - total) < 1e-12 * total


# ---------------------------------------------------------------------------
# 非结构 median-dual
# ---------------------------------------------------------------------------


def _unstructured_hex(
    shape: tuple[int, int], bounds: tuple[tuple[float, float], ...]
) -> UnstructuredMesh:
    """把规则六面体网格包成 ``UnstructuredMesh``（带面 → 顶点拓扑）。"""
    points, cell_nodes = _uniform_hex_grid(
        (shape[0], shape[1], 1), (bounds[0], bounds[1], (0.0, 1.0))
    )
    kinds = np.full(cell_nodes.shape[0], "hexahedron", dtype="<U16")
    faces, cells, topo = build_faces_with_topology(points, cell_nodes, kinds, DEFAULT_RUNTIME)
    return UnstructuredMesh(
        faces=faces,
        cells=cells,
        points=DEFAULT_RUNTIME.tensor(points),
        cell_nodes=DEFAULT_RUNTIME.tensor(np.ascontiguousarray(cell_nodes, dtype=np.int64)),
        face_nodes=DEFAULT_RUNTIME.tensor(topo.nodes),
        face_node_count=DEFAULT_RUNTIME.tensor(topo.sizes),
    )


def _sorted_volumes(mesh: StructuredMesh | UnstructuredMesh) -> np.ndarray:
    """按节点坐标排序后的逐点体积（两条构造路径的节点编号不同，只能按坐标对齐）。"""
    center = mesh.cells.center.detach().cpu().numpy()
    volume = mesh.cells.volume.detach().cpu().numpy()
    order = np.lexsort((center[:, 2], center[:, 1], center[:, 0]))
    return volume[order]


def _closure_error(faces: Faces, n_cells: int) -> float:
    """每个控制体的 ``Σ A_f n_f`` 最大值（闭合性）。"""
    flux = faces.area.unsqueeze(-1) * faces.normal
    acc = torch.zeros((n_cells, 3), dtype=flux.dtype)
    acc.index_add_(0, faces.owner, flux)
    interior = ~faces.is_boundary
    acc.index_add_(0, faces.neighbor[interior], -flux[interior])
    return float(acc.abs().max())


def test_median_dual_matches_structured_dual() -> None:
    """**核心交叉验证**：同一张长方体网格走两条构造路径，必须给出同一个对偶网格。

    路径 A：``build_dual_mesh``（张量积解析构造）
    路径 B：结构化 → ``UnstructuredMesh`` → ``build_dual_mesh_unstructured``（按边聚合）

    对均匀长方体网格，median-dual 的每个顶点恰好分到 ``V_cell / 8``，与张量积构造
    逐位相同 —— 所以体积序列可以按坐标排序后直接比对。任一处子面方向、边配对或
    边界半面算错，这条就会炸。
    """
    shape, bounds = (3, 3), ((0.0, 1.0), (0.0, 2.0))
    structured = build_structured(shape, bounds, DEFAULT_RUNTIME)

    dual_a = build_dual_mesh(structured)
    dual_b = build_dual_mesh_unstructured(_unstructured_hex(shape, bounds))

    assert len(dual_a.cells) == len(dual_b.cells)
    assert abs(float(dual_a.cells.volume.sum()) - float(dual_b.cells.volume.sum())) < _TOL

    volumes_a = _sorted_volumes(dual_a)
    volumes_b = _sorted_volumes(dual_b)
    assert float(np.abs(volumes_a - volumes_b).max()) < _TOL

    # 两条路径的对偶网格都必须闭合
    assert _closure_error(dual_a.faces, len(dual_a.cells)) < _TOL
    assert _closure_error(dual_b.faces, len(dual_b.cells)) < _TOL


def test_median_dual_preserves_total_volume() -> None:
    """median-dual 是原域的**分割**：总体积必须守恒（非结构没有张量积解析式可依）。"""
    mesh = _unstructured_hex((4, 3), ((0.0, 1.0), (0.0, 1.0)))
    dual = build_dual_mesh_unstructured(mesh)

    assert abs(float(dual.cells.volume.sum()) - float(mesh.cells.volume.sum())) < _TOL
    assert bool((dual.cells.volume > 0).all())


def test_median_dual_single_tetrahedron() -> None:
    """单个四面体也要能对偶化（4 个节点、6 条内部边）。

    四面体是最小的非平凡情形：4 个面、6 条边，每条边恰好被 2 个面共享 —— 边配对
    的边界条件全在这里。体积和必须等于 ``1/6``（单位直角四面体）。
    """
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    cell_nodes = np.array([[0, 1, 2, 3]])
    kinds = np.array(["tetra"], dtype="<U16")
    faces, cells, topo = build_faces_with_topology(points, cell_nodes, kinds, DEFAULT_RUNTIME)
    mesh = UnstructuredMesh(
        faces=faces,
        cells=cells,
        points=DEFAULT_RUNTIME.tensor(points),
        face_nodes=DEFAULT_RUNTIME.tensor(topo.nodes),
        face_node_count=DEFAULT_RUNTIME.tensor(topo.sizes),
    )

    dual = build_dual_mesh_unstructured(mesh)

    assert len(dual.cells) == 4
    assert abs(float(dual.cells.volume.sum()) - 1.0 / 6.0) < _TOL
    # 4 个节点的控制体把四面体分成 4 份，每份体积 = 1/24
    assert bool((dual.cells.volume - 1.0 / 24.0).abs().max() < 1e-12)
    assert dual.faces.n_interior > 0
    assert _closure_error(dual.faces, 4) < _TOL


def test_median_dual_requires_face_topology() -> None:
    """缺 ``face_nodes`` / ``face_node_count`` 时必须报错，而不是猜。"""
    mesh = _unstructured_hex((2, 2), ((0.0, 1.0), (0.0, 1.0)))
    stripped = UnstructuredMesh(
        faces=mesh.faces, cells=mesh.cells, points=mesh.points, cell_nodes=mesh.cell_nodes
    )

    assert stripped.face_nodes is None
    with pytest.raises(ValueError, match="face_nodes"):
        build_dual_mesh_unstructured(stripped)


def test_median_dual_boundary_faces_cover_physical_boundary() -> None:
    """对偶边界面的总面积必须等于原边界面的总面积。

    这是「边界半面有没有漏算/重复」的直接判据：一块边界面被它的各顶点分摊之后，
    面积之和必须还原。
    """
    mesh = _unstructured_hex((3, 3), ((0.0, 1.0), (0.0, 1.0)))
    dual = build_dual_mesh_unstructured(mesh)

    primal_boundary = float(mesh.faces.area[mesh.faces.is_boundary].sum())
    dual_boundary = float(dual.faces.area[dual.faces.is_boundary].sum())

    assert abs(primal_boundary - dual_boundary) < 1e-12


def test_median_dual_patches_remap_to_dual_faces() -> None:
    """原 patch 的面号在对偶化后失效，必须按「来源面」重新分组。"""
    mesh = _unstructured_hex((3, 3), ((0.0, 1.0), (0.0, 1.0)))
    # 给 y = 1 那一层边界打一个 patch（按原网格几何挑面）
    centers = mesh.faces.center
    on_top = torch.nonzero((centers[:, 1] > 1.0 - 1e-12) & mesh.faces.is_boundary, as_tuple=False)[
        :, 0
    ]
    tagged = UnstructuredMesh(
        faces=mesh.faces,
        cells=mesh.cells,
        patches=(BoundaryPatch(name="y_max", kind=BoundaryKind.WALL, face_index=on_top),),
        points=mesh.points,
        cell_nodes=mesh.cell_nodes,
        face_nodes=mesh.face_nodes,
        face_node_count=mesh.face_node_count,
    )

    dual = build_dual_mesh_unstructured(tagged)

    assert [p.name for p in dual.patches] == ["y_max"]
    selected = dual.patches[0].face_index
    # 选中的对偶面必须都在 y = 1 平面上
    assert bool((dual.faces.center[selected, 1] > 1.0 - 1e-12).all())
    # 且都落在对偶网格的边界面区段
    assert bool(dual.faces.is_boundary[selected].all())
