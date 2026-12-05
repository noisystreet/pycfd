"""非结构梯度（Green–Gauss）与非结构 MUSCL 的测试。

核心断言分三层：

1. **面值**：内部面必须按投影比插值，线性场上面心值等于解析值。非均匀网格上若
   把权重写死成 0.5，这条立刻失败 —— 这是最容易「看着对、其实错」的一处。
2. **梯度**：均匀场恒为 0；线性场在**内部单元**上精确（这是 Green–Gauss 的判据）。
3. **限幅**：``minmod`` 下重构值不越出相邻两单元的值区间；三个限制器在光滑
   （非线性）场上必须给出**不同**结果，否则「配置了限制器」就是假的。

边界单元的梯度偏低是**已知行为**（边界面对面值取 owner 值，即零梯度 ghost），
这里用一条 characterization 测试把它钉住，而不是假装它不存在。
"""

from __future__ import annotations

import math

import pytest
import torch

from pycfd.case import build_boundary_regions, build_initial, load_case
from pycfd.core.runtime import DEFAULT_RUNTIME
from pycfd.mesh.cells import Cells
from pycfd.mesh.loaders import build_structured
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces
from pycfd.mesh.unstructured import UnstructuredMesh
from pycfd.solver.eos import IdealGas
from pycfd.solver.gradient import cell_gradient, face_values, green_gauss, lsq_gradient
from pycfd.solver.limiters import LIMITERS, minmod, resolve_limiter
from pycfd.solver.reconstruct import _limited_psi, muscl_face_states_unstructured
from pycfd.solver.state import Conserved, Primitive
from pycfd.solver.time.integrate import IntegrateOptions, integrate

_GAMMA = 1.4


def _t(values: list[float] | list[list[float]]) -> torch.Tensor:
    return DEFAULT_RUNTIME.tensor(values)


def _column(values: list[float]) -> torch.Tensor:
    """单变量场 ``(n_cells, 1)`` —— 梯度接口按 ``(n_cells, n_vars)`` 设计。"""
    return _t([[v] for v in values])


def _wrap(mesh: StructuredMesh) -> UnstructuredMesh:
    """把结构化网格「装成」非结构网格。

    两者共用 ``Faces`` / ``Cells``：非结构重构只需要面几何与单元中心/体积，正好是
    这两样。这样可以在有解析解的 1D 算例上验证非结构路径，而不必先造一个非结构网格
    生成器（那属于另一件事）。
    """
    return UnstructuredMesh(faces=mesh.faces, cells=mesh.cells)


def _boundary_cells(faces: Faces, n_cells: int) -> torch.Tensor:
    """至少有一张边界面与之相邻的单元（布尔掩码）。"""
    mask = torch.zeros(n_cells, dtype=torch.bool)
    mask[faces.owner[faces.is_boundary]] = True
    return mask


def _end_cells_1d(faces: Faces, n_cells: int) -> torch.Tensor:
    """1D 网格里位于 x 两端的单元。

    不能用「有没有边界面」来判断：1D 网格展开成 ``(nx,1,1)`` 后，**每个**单元都有
    y/z 方向的退化边界面。这里只认法向沿 x 的边界面，才是真正的计算域端点。
    """
    ends = faces.is_boundary & (faces.normal[:, 0].abs() > 0.5)
    mask = torch.zeros(n_cells, dtype=torch.bool)
    mask[faces.owner[ends]] = True
    return mask


# ---------------------------------------------------------------------------
# 面值：投影比插值
# ---------------------------------------------------------------------------


def test_face_values_are_midpoint_on_uniform_mesh() -> None:
    """均匀网格上投影比恰为 1/2，面值即两单元平均。"""
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    q = _column([1.0, 2.0, 4.0, 8.0])

    values = face_values(q, mesh.faces, mesh.cells)

    n_int = mesh.faces.n_interior
    expected = 0.5 * (q[:n_int, 0] + q[1 : n_int + 1, 0])
    assert torch.allclose(values[:n_int, 0], expected, atol=1e-12)


def test_face_values_use_projected_weight_on_nonuniform_cells() -> None:
    """非均匀网格：面值必须落在面心的**解析值**上，而不是两单元中点。

    三单元的非均匀网格（宽度 0.5 / 0.7 / 0.8），取 ``q = 2x``。若权重写死成 0.5，
    面值会偏离解析值 —— 这条测试正是为了拦住那种退化。
    """
    faces, cells = _nonuniform_1d()
    centers = cells.center[:, 0].tolist()
    q = _column([2.0 * x for x in centers])

    values = face_values(q, faces, cells)

    # 前两个面是内部面，面心 x = 0.5 / 1.2
    assert float(values[0, 0]) == pytest.approx(2.0 * 0.5, abs=1e-12)
    assert float(values[1, 0]) == pytest.approx(2.0 * 1.2, abs=1e-12)


def _nonuniform_1d() -> tuple[Faces, Cells]:
    """宽度 0.5 / 0.7 / 0.8 的三单元一维网格（截面 1×1）。

    手写而不是用 ``build_structured``（它只造均匀网格），因为「非均匀」正是这条
    测试要覆盖的东西。内部面必须排在前面（DATA_MODEL §4.1）。
    """
    # 面：内部面 1（x=0.5）、内部面 2（x=1.2）、左边界（x=0）、右边界（x=2.0）
    centers = [[0.5, 0.0, 0.0], [1.2, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    normals = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    faces = Faces(
        owner=torch.tensor([0, 1, 0, 2], dtype=torch.int64),
        neighbor=torch.tensor([1, 2, -1, -1], dtype=torch.int64),
        area=torch.ones(4, dtype=torch.float64),
        normal=_t(normals),
        center=_t(centers),
        is_boundary=torch.tensor([False, False, True, True]),
    )
    cells = Cells(
        volume=_t([0.5, 0.7, 0.8]),
        center=_t([[0.25, 0.0, 0.0], [0.85, 0.0, 0.0], [1.6, 0.0, 0.0]]),
    )
    return faces, cells


# ---------------------------------------------------------------------------
# 梯度
# ---------------------------------------------------------------------------


def test_gradient_is_zero_for_uniform_field() -> None:
    """均匀场：闭合面积分里 ``q∮n dA = 0``，梯度必须为 0（含边界单元）。"""
    mesh = build_structured((4, 3, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    q = _column([2.5] * len(mesh.cells))

    grad = cell_gradient(q, mesh.faces, mesh.cells)

    assert grad.shape == (len(mesh.cells), 3, 1)
    assert torch.allclose(grad, torch.zeros_like(grad), atol=1e-12)


def test_gradient_is_exact_for_linear_field_on_interior_cells() -> None:
    """线性场：内部单元的 Green–Gauss 梯度必须精确等于解析梯度。

    网格取 ``(4,3,3)``：三个方向都至少要有 3 个单元，才存在「完全不与边界相邻」的
    单元（``(4,3,2)`` 里 z 只有两层，每个单元都挨着边界面）。
    """
    mesh = build_structured((4, 3, 3), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    center = mesh.cells.center
    analytic = (1.5, -2.0, 0.75)
    q = analytic[0] * center[:, 0] + analytic[1] * center[:, 1] + analytic[2] * center[:, 2] + 7.0
    q = q.unsqueeze(1)

    grad = cell_gradient(q, mesh.faces, mesh.cells)

    interior = ~_boundary_cells(mesh.faces, len(mesh.cells))
    assert int(interior.sum()) > 0, "网格里应当存在不与边界相邻的单元"
    got = grad[interior, :, 0]
    expected = torch.tensor(analytic, dtype=got.dtype).expand_as(got)
    assert torch.allclose(got, expected, atol=1e-12)


def test_gradient_exact_on_nonuniform_cells() -> None:
    """非均匀网格的中间单元：投影比插值下梯度仍精确。

    中间单元的两张面都是内部面，因此不受边界零梯度假定影响 —— 这条与上一条互补，
    区别在于这里**只有**投影比能给出精确值（写死 0.5 会得到 1.9286 而不是 2）。
    """
    faces, cells = _nonuniform_1d()
    q = _column([2.0 * x for x in cells.center[:, 0].tolist()])

    grad = cell_gradient(q, faces, cells)

    assert float(grad[1, 0, 0]) == pytest.approx(2.0, abs=1e-12)
    assert float(grad[1, 1, 0]) == pytest.approx(0.0, abs=1e-12)
    assert float(grad[1, 2, 0]) == pytest.approx(0.0, abs=1e-12)


def test_gradient_of_boundary_cell_is_known_biased() -> None:
    """已知行为（characterization）：边界单元的梯度只有精确值的一半。

    边界面没有邻单元，面值退化为 owner 值（与 ``assemble`` 的零梯度 ghost 一致）。
    对线性场这会**系统性**低估梯度，且不随网格加密而消失 —— 所以它不是噪声，而是
    一个明确的精度局限：近边界处重构偏耗散。要在那里也做到二阶，需要梯度外推或
    LSQ（见 docs/theory/unstructured_fvm.md）。

    写这条测试是为了**改边界处理时能立刻看见差异**，不是为了宣称这个值正确。
    """
    faces, cells = _nonuniform_1d()
    q = _column([2.0 * x for x in cells.center[:, 0].tolist()])

    grad = cell_gradient(q, faces, cells)

    # 单元 0：内部面 x=0.5 上 q=1.0，边界 x=0 上取 q_0=0.5 → (1.0-0.5)/0.5 = 1.0
    assert float(grad[0, 0, 0]) == pytest.approx(1.0, abs=1e-12)


def _linear_ghost_1d() -> torch.Tensor:
    """``_nonuniform_1d`` 上 ``q = 2x`` 的 ghost：边界面镜像点处的线性延续。

    边界面顺序同 ``faces.owner[n_interior:]``：左边界 owner=0（中心 0.25，面心 x=0）
    镜像到 x=-0.25；右边界 owner=2（中心 1.6，面心 x=2.0）镜像到 x=2.4。
    """
    return _column([2.0 * (-0.25), 2.0 * 2.4])


def test_boundary_face_value_uses_ghost_average() -> None:
    """给出 ``ghost`` 时，边界面面值取 ``(owner + ghost)/2`` 而非 owner 值。

    ghost 关于面心镜像，故中点正是 ``q = 2x`` 在面心上的解析值 —— 这条直接断言
    面值本身，不等梯度间接反推。
    """
    faces, cells = _nonuniform_1d()
    q = _column([2.0 * x for x in cells.center[:, 0].tolist()])

    values = face_values(q, faces, cells, ghost=_linear_ghost_1d())

    # 前两行是内部面，后两行是边界面
    assert float(values[2, 0]) == pytest.approx(2.0 * 0.0, abs=1e-12)
    assert float(values[3, 0]) == pytest.approx(2.0 * 2.0, abs=1e-12)


def test_gradient_of_boundary_cell_is_exact_with_ghost() -> None:
    """同一网格、同一线性场，给 ghost 后贴壁单元梯度**精确**（不给时只有一半）。

    与 ``test_gradient_of_boundary_cell_is_known_biased`` 成对：两者只差一个
    ``ghost`` 参数，任一侧口径被改动都会有一方失败。
    """
    faces, cells = _nonuniform_1d()
    q = _column([2.0 * x for x in cells.center[:, 0].tolist()])

    grad = cell_gradient(q, faces, cells, ghost=_linear_ghost_1d())

    # 单元 0：(1.0-0.0)/0.5 = 2.0；单元 2：(-2.4+4.0)/0.8 = 2.0
    assert float(grad[0, 0, 0]) == pytest.approx(2.0, abs=1e-12)
    assert float(grad[2, 0, 0]) == pytest.approx(2.0, abs=1e-12)


def test_ghost_shape_mismatch_is_rejected() -> None:
    """ghost 的形状对不上直接报错 —— 静默广播会给出错位但「看起来合理」的梯度。"""
    faces, cells = _nonuniform_1d()
    q = _column([2.0 * x for x in cells.center[:, 0].tolist()])

    with pytest.raises(ValueError, match="ghost 必须是"):
        face_values(q, faces, cells, ghost=_column([0.0]))


# ---------------------------------------------------------------------------
# 非结构 MUSCL
# ---------------------------------------------------------------------------


def _muscl(q_values: list[float], mesh: StructuredMesh, limiter_name: str) -> tuple:
    conserved = _conserved(q_values, mesh.cells.volume)
    states = muscl_face_states_unstructured(
        conserved, _wrap(mesh), mesh.faces, limiter=resolve_limiter(limiter_name)
    )
    return states


def _conserved(rho_values: list[float], volume: torch.Tensor) -> Conserved:
    n = len(rho_values)
    prim = Primitive(
        rho=_t(rho_values),
        vel=_t([[0.0, 0.0, 0.0] for _ in range(n)]),
        p=_t([1.0] * n),
        T=_t([1.0] * n),
    )
    return IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, volume)


@pytest.mark.parametrize("name", sorted(LIMITERS))
def test_unstructured_muscl_is_exact_on_linear_field(name: str) -> None:
    """线性场：三个限制器都必须复现精确中点（``r = 2 >= 1``，因子为 1）。"""
    mesh = build_structured((6,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    rho = [1.0 + i for i in range(len(mesh.cells))]

    q_left, q_right = _muscl(rho, mesh, name)

    n_int = mesh.faces.n_interior
    q = _column(rho)
    expected = 0.5 * (q[:n_int, 0] + q[1 : n_int + 1, 0])
    # 只取两侧单元都不在 x 两端（域端点）的界面：端点单元有 x 向边界面，梯度已知偏低
    # （见下一条 characterization 测试）。
    owner = mesh.faces.owner[:n_int]
    neighbor = mesh.faces.neighbor[:n_int]
    ends = _end_cells_1d(mesh.faces, len(mesh.cells))
    inner = ~(ends[owner] | ends[neighbor])
    assert int(inner.sum()) > 0
    assert torch.allclose(q_left[:n_int, 0][inner], expected[inner], atol=1e-10)
    assert torch.allclose(q_right[:n_int, 0][inner], expected[inner], atol=1e-10)


def test_unstructured_muscl_keeps_uniform_field() -> None:
    """均匀场：梯度为 0，重构值必须等于原值（含边界面）。"""
    mesh = build_structured((4, 3, 2), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    conserved = _conserved([1.0] * len(mesh.cells), mesh.cells.volume)

    q_left, q_right = muscl_face_states_unstructured(
        conserved, _wrap(mesh), mesh.faces, limiter=minmod
    )

    assert torch.allclose(q_left, conserved.q[mesh.faces.owner], atol=1e-12)
    assert torch.allclose(q_right, q_left, atol=1e-12)


def test_unstructured_minmod_creates_no_new_extrema() -> None:
    """``minmod`` 的离散极值原理：重构值不得越出相邻两单元的值区间。"""
    mesh = build_structured((8,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    rho = [1.0] * 4 + [0.125] * 4

    q_left, q_right = _muscl(rho, mesh, "minmod")

    q = _column(rho)
    owner = mesh.faces.owner
    neighbor = mesh.faces.neighbor
    n_int = mesh.faces.n_interior
    lo = torch.minimum(q[owner[:n_int], 0], q[neighbor[:n_int], 0])
    hi = torch.maximum(q[owner[:n_int], 0], q[neighbor[:n_int], 0])
    assert bool((q_left[:n_int, 0] >= lo - 1e-12).all())
    assert bool((q_left[:n_int, 0] <= hi + 1e-12).all())
    assert bool((q_right[:n_int, 0] >= lo - 1e-12).all())
    assert bool((q_right[:n_int, 0] <= hi + 1e-12).all())


def test_limiters_differ_where_extrapolation_would_overshoot() -> None:
    """压缩区（``0 < r < 1``）上，``minmod`` 与 ``van_albada`` 必须给出不同结果。

    注意**不能**拿光滑正弦场做这条测试：光滑区里 ``r >= 1``（外推不会越过邻单元），
    三个限制器都取 1，即退化为无限幅的中心重构 —— 那时它们本来就该完全相同。
    差异只出现在「外推会冲出邻单元」的压缩区，所以这里用一条**趋于饱和**的剖面
    （差值在拐点后迅速变小），让部分面落在 ``0 < r < 1``。

    若两者仍然相同，说明限制器名在这条路径上「配置了但没生效」。
    """
    mesh = build_structured((12,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    rho = [1.0 + math.tanh(0.8 * (i - 5.5)) for i in range(len(mesh.cells))]

    left_minmod, _ = _muscl(rho, mesh, "minmod")
    left_albada, _ = _muscl(rho, mesh, "van_albada")

    assert float((left_minmod - left_albada).abs().max()) > 1e-6
    # van_albada 在 0 < r < 1 上比 minmod 宽松（更锐利）：增量不应更小。
    q = _column(rho)
    owner = mesh.faces.owner[: mesh.faces.n_interior]
    inc_minmod = (left_minmod[: mesh.faces.n_interior] - q[owner]).abs()
    inc_albada = (left_albada[: mesh.faces.n_interior] - q[owner]).abs()
    assert float(inc_albada.mean()) >= float(inc_minmod.mean())


def test_muscl_without_mesh_is_rejected() -> None:
    """``integrate`` 的 muscl 路径缺 mesh 时必须报错，不能静默退化成一阶。"""
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    conserved = _conserved([1.0] * len(mesh.cells), mesh.cells.volume)
    options = IntegrateOptions(
        gamma=_GAMMA, cfl=0.4, t_end=0.01, reconstruction="muscl", scheme="ssp_rk3"
    )

    with pytest.raises(ValueError, match="需要 mesh"):
        integrate(conserved, mesh.faces, options)


# ---------------------------------------------------------------------------
# 端到端：非结构路径解 Sod
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_unstructured_muscl_improves_sod_accuracy() -> None:
    """同一套 1D 网格，非结构 MUSCL 必须比一阶明显更准（对精确解比 L1）。

    这条把「梯度 + 限幅 + 面状态 + 装配」串起来验证：任何一环错位，L1 都不会下降，
    或者解会出现负密度/负压。
    """
    from sod_exact import sod_exact  # 测试同目录，仅测试用

    case = load_case(_sod_toml())
    runtime = DEFAULT_RUNTIME
    mesh = build_structured(case.mesh.shape, case.mesh.bounds, runtime)
    regions = build_boundary_regions(case, mesh)
    conserved = build_initial(case, mesh, runtime)
    wrapped = _wrap(mesh)
    t_end = case.time.t_end
    assert t_end is not None

    def run(reconstruction: str, scheme: str) -> float:
        options = IntegrateOptions(
            gamma=case.physics.gamma,
            cfl=case.time.cfl,
            t_end=t_end,
            residual_tol=None,
            scheme=scheme,
            reconstruction=reconstruction,
            limiter=case.numerics.limiter,
        )
        final, _ = integrate(conserved, mesh.faces, options, mesh=wrapped, boundary_regions=regions)
        prim = IdealGas(gamma=case.physics.gamma).primitive(final)
        assert bool((prim.rho > 0.0).all()), f"{reconstruction} 密度出现非正值"
        assert bool((prim.p > 0.0).all()), f"{reconstruction} 压力出现非正值"
        exact = [sod_exact(float(xi), t_end)[0] for xi in mesh.cells.center[:, 0]]
        rho_exact = torch.tensor(exact, dtype=prim.rho.dtype)
        return float((prim.rho - rho_exact).abs().mean())

    l1_first = run("first_order", "rk4")
    l1_muscl = run("muscl", "ssp_rk3")

    assert l1_muscl < 0.6 * l1_first, (
        f"非结构 MUSCL 未明显优于一阶：{l1_muscl:.5f} vs {l1_first:.5f}"
    )
    assert l1_muscl < 0.01, f"L1 = {l1_muscl:.5f} 偏高（结构化 MUSCL 基线在 2.5e-3 量级）"


def _sod_toml() -> str:
    from pathlib import Path

    # 测试夹具在 tests/data/ 下，见该文件头注释
    return str(Path(__file__).resolve().parent / "data" / "sod.toml")


# ---------------------------------------------------------------------------
# 最小二乘（WLSQ）
# ---------------------------------------------------------------------------


def test_lsq_is_exact_on_linear_field_including_boundary_cells() -> None:
    """线性场：LSQ 在**所有**单元上精确，边界单元也不例外。

    这是它相对 GG 的关键差别：GG 的边界面只能取 owner 值（零梯度 ghost），于是边界
    单元的系统性偏低 50%（见上文的 characterization 测试）。LSQ 只对内部面建约束，
    因此没有那条错约束。
    """
    mesh = build_structured((4, 3, 3), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    center = mesh.cells.center
    analytic = (1.5, -2.0, 0.75)
    q = (
        analytic[0] * center[:, 0] + analytic[1] * center[:, 1] + analytic[2] * center[:, 2] + 7.0
    ).unsqueeze(1)

    grad = cell_gradient(q, mesh.faces, mesh.cells, method="lsq")

    expected = torch.tensor(analytic, dtype=grad.dtype).expand(len(mesh.cells), 3).unsqueeze(2)
    assert torch.allclose(grad, expected, atol=1e-10)


def test_lsq_resolved_mask_distinguishes_1d_from_3d() -> None:
    """秩判据：一维网格上 3×3 矩阵全秩亏，三维六面体网格上全可解。

    这条直接盯住我踩过的坑：LAPACK 的 ``info`` 对**数值**秩亏不可靠（实测 1D 网格上
    有 14 个单元 ``info == 0`` 却算出 4.5e14 的解）。所以判据里加了相对行列式。
    """
    mesh1 = build_structured((8,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    q1 = _column([1.0 + i for i in range(len(mesh1.cells))])
    _, resolved1 = lsq_gradient(q1, mesh1.faces, mesh1.cells)
    assert int(resolved1.sum()) == 0

    mesh3 = build_structured((4, 3, 3), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    q3 = mesh3.cells.center[:, 0].unsqueeze(1)
    _, resolved3 = lsq_gradient(q3, mesh3.faces, mesh3.cells)
    assert bool(resolved3.all())


def test_lsq_falls_back_to_green_gauss_on_1d_mesh() -> None:
    """秩亏单元必须显式回退到 GG，且不得留下 inf/nan。

    一维网格上 y/z 方向没有邻居，最小二乘无从确定那两个分量；GG 的闭合面积分仍能给出
    （那里是 0）。回退是显式的、有测试覆盖的，不是「静默降级」。
    """
    mesh = build_structured((6,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    q = _column([1.0 + 0.5 * i for i in range(len(mesh.cells))])

    fallback = cell_gradient(q, mesh.faces, mesh.cells, method="lsq")

    assert torch.isfinite(fallback).all()
    assert torch.equal(fallback, green_gauss(q, mesh.faces, mesh.cells))


def test_cell_gradient_rejects_unknown_method() -> None:
    """未知梯度格式必须报错，不回退 —— 否则「换了算子但结果没变」查不出来。"""
    mesh = build_structured((4,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    q = _column([1.0] * len(mesh.cells))

    with pytest.raises(ValueError, match="未知的梯度格式"):
        cell_gradient(q, mesh.faces, mesh.cells, method="galerkin")


def test_unstructured_muscl_actually_uses_selected_gradient() -> None:
    """重构必须真的按 ``gradient`` 换算子：两种格式的面状态不得完全相同。

    用三维网格（这样 LSQ 不会被秩判据全部回退），场取随空间变化的非线性分布。
    """
    mesh = build_structured((4, 3, 3), ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    center = mesh.cells.center
    rho = [
        1.0 + float(xi) ** 2 + 0.5 * float(yi)
        for xi, yi in zip(center[:, 0], center[:, 1], strict=True)
    ]
    conserved = _conserved(rho, mesh.cells.volume)

    left_gg, _ = muscl_face_states_unstructured(
        conserved, _wrap(mesh), mesh.faces, limiter=minmod, gradient="green_gauss"
    )
    left_lsq, _ = muscl_face_states_unstructured(
        conserved, _wrap(mesh), mesh.faces, limiter=minmod, gradient="lsq"
    )

    assert float((left_gg - left_lsq).abs().max()) > 1e-10


# ---------------------------------------------------------------------------
# 跨变量统一限幅（保正性的充分条件）
# ---------------------------------------------------------------------------


def test_limiter_factor_is_shared_across_variables() -> None:
    """限幅因子必须是 ``(n_cells, 1)`` —— 所有变量共用一个 θ。

    这不是实现细节，而是**保正性的充分条件**：面值
    ``U_c + ψ(U_unlimited - U_c)`` 只有在一个 ψ 下才是两单元的凸组合；而
    ``p = (γ-1)(E - |m|²/(2ρ))`` 里那一项对 ``(m, ρ)`` 是凸的、``p`` 因而是凹的，
    凹函数在凸组合处的值 ≥ 两端值的凸组合 > 0。

    逐变量各取 ψ 会破坏这个结构。实测（forestage 台阶肩部，Mach 4.2 强膨胀）：
    两个单元的平均压力是 +0.47 / +0.66，逐变量限幅把左侧面值外推到 **p = -0.58**，
    于是每步都出负压、dt 塌到单元体积量级。改成统一 ψ 后 200 步内 guard 一次未触发。
    """
    mesh = build_structured((5, 3), ((0.0, 1.0), (0.0, 1.0)), DEFAULT_RUNTIME)
    center = mesh.cells.center
    rho = [2.0 + float(x) for x in center[:, 0]]
    conserved = _conserved(rho, mesh.cells.volume)
    grad = cell_gradient(conserved.q, mesh.faces, mesh.cells, method="green_gauss")

    n_int = mesh.faces.n_interior
    owner = mesh.faces.owner[:n_int]
    neighbor = mesh.faces.neighbor[:n_int]
    delta = (grad[owner] * (mesh.faces.center[:n_int] - mesh.cells.center[owner]).unsqueeze(2)).sum(
        dim=1
    )
    psi = _limited_psi(
        delta, conserved.q[neighbor] - conserved.q[owner], owner, len(mesh.cells), minmod
    )

    assert psi.shape == (len(mesh.cells), 1), "限幅因子必须跨变量共享（单列后广播）"
    assert bool((psi >= 0.0).all()) and bool((psi <= 1.0).all())


def test_unified_limit_keeps_face_pressure_positive() -> None:
    """统一限幅下，重构面状态的压力不得为负（凸组合性质的直接后果）。

    场取「强膨胀 + 强剪切」的组合：左半区稠密静止，右半区稀疏高速，中间单元两侧
    差值方向不同 —— 正是逐变量限幅会失守的形状。
    """
    mesh = build_structured((6,), ((0.0, 1.0),), DEFAULT_RUNTIME)
    prim = Primitive(
        rho=_t([1.0, 1.0, 1.0, 0.2, 0.1, 0.1]),
        vel=_t([[0.0, 0, 0], [0.5, 0, 0], [2.0, 0, 0], [6.0, 0, 0], [9.0, 0, 0], [9.5, 0, 0]]),
        p=_t([1.0, 1.0, 0.9, 0.05, 0.01, 0.01]),
        T=_t([1.0] * 6),
    )
    conserved = IdealGas(gamma=_GAMMA).conserved_from_primitive(prim, mesh.cells.volume)

    left, right = muscl_face_states_unstructured(conserved, _wrap(mesh), mesh.faces, limiter=minmod)

    for state in (left, right):
        rho = state[:, 0]
        mom = state[:, 1:4]
        p = (_GAMMA - 1.0) * (state[:, 4] - 0.5 * (mom * mom).sum(dim=1) / rho)
        assert bool((rho > 0.0).all()), "面状态密度必须为正"
        assert bool((p >= 0.0).all()), "面状态压力必须非负（统一限幅的凸组合保证）"
