"""单元格梯度重构（Green–Gauss）。

非结构网格没有逻辑索引，`StructuredMesh` 那套「逐轴差分」用不上；而 MUSCL 需要
**单元格内的线性分布**，所以先要一个不假设任何特定方向的梯度。

散度定理给出 Green–Gauss 形式：

.. math::

    \\nabla q_c = \\frac{1}{V_c} \\sum_{f \\in \\mathrm{faces}(c)} q_f \\, A_f \\, n_f

面值 :math:`q_f` 由相邻两单元线性插值。**权重不能一律取 0.5** —— 那等于假设面心
落在两单元中心连线的中点，非均匀网格上不成立。这里用沿面法向的投影比

.. math::

    w = \\frac{(x_f - x_c) \\cdot n_f}{(x_d - x_c) \\cdot n_f}, \\qquad
    q_f = q_c + w \\, (q_d - q_c)

正交均匀网格上 :math:`w = 1/2`，退化为两单元平均；非均匀网格上仍能精确恢复线性场。

**边界面的面值有两种口径**：

- 缺省（``ghost=None``）取 owner 的值（零梯度）。对线性场，贴壁单元的梯度会被压掉
  一半且不随网格加密消失 —— `tests/test_gradient.py` 的 characterization 测试钉住了
  这条已知局限，`docs/theory/unstructured_fvm.md` §2.1 记了推导。
- 给出 ``ghost`` 时取 ``(owner + ghost) / 2``。**只对「关于面心镜像」的 ghost 有几何
  依据**（``wall_no_slip`` / ``wall`` / ``symmetry``）：镜像点与 owner 中心以面心为
  对称中心，中点就是该处线性分布的界面值。``inlet`` / ``farfield`` 的 ghost 是
  「外部状态」而不是「某个位置上的状态」，中点等于把来流值稀释一半 —— 那里只是
  可用的一阶外推，**不是**精确面值。
- 公式与 :func:`pycfd.solver.viscous._average_boundary_with_ghost` 相同，但两者
  消费的是不同的量：这里供**梯度重构**，那里供 ``τ·u_face`` 的面心速度。

**这条口径会把 BC 的约束注入梯度重构**：no-slip 的 ghost 中点恒等于壁面速度 0，于是
贴壁单元的梯度质量取决于当前场与 ghost 是否自洽。场不自洽时（例如初值还没发展出边界
层）梯度会被**放大**，而不是像缺省口径那样被均匀压小一半 —— 这是刻意的：壁面速度确实
就是 0，压小反而是对不自洽场的平滑掩盖。加移动壁或改初始条件时要记得这一条。

这与 ``assemble`` 的**边界通量**不冲突，两者是不同的量：那里 HLLC 的左右状态仍是
「owner 中心值 / ghost」，因为黎曼问题定义在两侧极限值上；换成中点会让壁面的
``(q_L + q_R) / 2`` 不再反对称（无滑移壁的质量通量立刻不为零，见
``test_bc.py::test_no_slip_mass_flux_is_zero``）。面值只供**梯度重构**使用。

已知精度限制：Green–Gauss 在**歪斜**（skewed）网格上不是严格二阶，要真正二阶需
最小二乘（LSQ）或梯度修正。当前先用 GG，因为它的数据依赖恰好是 `Faces` 已有的面
几何，不需要单独的邻居表；LSQ 留待有实测需求时再加（见
`docs/theory/unstructured_fvm.md`）。

全部为向量化实现：面数组 + `index_add_` 散射，无逐单元循环（AGENTS §2.3）。
"""

from __future__ import annotations

import torch

from pycfd.mesh.cells import Cells
from pycfd.mesh.topology import Faces

#: 权重退化时的兜底值：``(x_d - x_c)·n`` 接近 0 说明面法向与中心连线垂直（退化或
#: 极端歪斜），此时投影比无意义，退回「两单元等权」。
_DEGENERATE_WEIGHT = 0.5

#: 最小二乘 3×3 矩阵的**相对**行列式阈值：低于它视为秩亏，交给调用方回退。
#: 取值依据见 :func:`lsq_gradient` 的注释（实测两侧各留 7 个数量级）。
_RANK_RTOL = 1e-8


def interpolation_weight(faces: Faces, cells: Cells) -> torch.Tensor:
    """内部面的插值权重 ``w``，形状 ``(n_interior,)``。

    公开是因为面插值不止梯度在用：粘性通量要把单元上的速度/温度/梯度搬到面中心，
    与这里必须是**同一份**权重。复制一份公式等于埋一个未来会漂移的点。

    非均匀网格上 ``w != 0.5``：权重反映面心实际落在两单元中心之间的相对位置。
    钳到 ``[0, 1]`` 是为了让极端歪斜网格上的重建不发散 —— 越界意味着面心跑到了
    两中心连线之外，那种网格的 GG 已经不可信，此时宁可退化成等权。
    """
    n_interior = faces.n_interior
    if n_interior == 0:
        return torch.zeros(0, dtype=cells.center.dtype, device=cells.center.device)

    owner = faces.owner[:n_interior]
    neighbor = faces.neighbor[:n_interior]
    normal = faces.normal[:n_interior]
    center = faces.center[:n_interior]

    numerator = ((center - cells.center[owner]) * normal).sum(dim=1)
    denominator = ((cells.center[neighbor] - cells.center[owner]) * normal).sum(dim=1)
    safe = torch.where(
        denominator.abs() > 0.0, denominator, torch.full_like(denominator, _DEGENERATE_WEIGHT)
    )
    weight = numerator / safe
    return weight.clamp(0.0, 1.0)


def face_values(
    q: torch.Tensor,
    faces: Faces,
    cells: Cells,
    *,
    ghost: torch.Tensor | None = None,
) -> torch.Tensor:
    """面值 ``q_f``，形状 ``(n_faces, n_vars)``，顺序与 ``faces`` 一致。

    内部面用投影比插值；边界面取 owner 值（零梯度），或在给出 ``ghost`` 时取
    ``(owner + ghost) / 2``。这个函数独立出来是为了让测试能直接检查「面值取对了
    没有」，而不必通过梯度间接推断。

    Args:
        q: 单元平均值，``(n_cells, n_vars)``。
        faces: 面拓扑，须满足「内部面在前」（DATA_MODEL §4.1）。
        cells: 单元几何，提供中心。
        ghost: 边界面外侧的状态，``(n_boundary, n_vars)``，顺序同
            ``faces.owner[n_interior:]`` —— 与
            :func:`pycfd.solver.bc.make_ghost_states_fn` 的返回契约一致。中点等于
            「ghost 关于面心镜像」时的线性重构值；``inlet`` / ``farfield`` 的 ghost
            不代表某个位置上的状态，那里取中点只是一阶外推（详见模块文档）。

    Raises:
        ValueError: ``ghost`` 的形状与边界面数 / 变量数对不上。静默广播会给出
            「看起来合理但错位」的梯度，比直接报错难查得多。
    """
    n_interior = faces.n_interior
    owner = faces.owner[:n_interior]
    neighbor = faces.neighbor[:n_interior]

    if n_interior:
        weight = interpolation_weight(faces, cells).unsqueeze(1)
        interior = q[owner] + weight * (q[neighbor] - q[owner])
    else:
        interior = q[:0]

    boundary_owner = faces.owner[n_interior:]
    if ghost is None:
        boundary = q[boundary_owner]
    else:
        expected = (int(boundary_owner.shape[0]), int(q.shape[1]))
        if tuple(ghost.shape) != expected:
            raise ValueError(
                f"ghost 必须是 {expected}（边界面数 × 变量数，顺序同 faces.owner[n_interior:]），"
                f"收到 {tuple(ghost.shape)}"
            )
        boundary = 0.5 * (q[boundary_owner] + ghost)
    return torch.cat([interior, boundary], dim=0)


def green_gauss(
    q: torch.Tensor,
    faces: Faces,
    cells: Cells,
    *,
    ghost: torch.Tensor | None = None,
) -> torch.Tensor:
    """Green–Gauss 单元梯度，形状 ``(n_cells, 3, n_vars)``。

    Args:
        q: 单元平均值，``(n_cells, n_vars)``。
        faces: 面拓扑，须满足「内部面在前」（DATA_MODEL §4.1）。
        cells: 单元几何，提供体积。
        ghost: 边界面的外侧状态，``(n_boundary, n_vars)``；给出时边界面面值取
            ``(owner + ghost) / 2`` 而非 owner 值，见 :func:`face_values`。

    Returns:
        每个单元、每个变量、每个空间方向的梯度；与 ``q`` 同 dtype/device。

    Note:
        单位是「``q`` 的单位 / m」。``q`` 是守恒量时梯度也就是守恒量的梯度 ——
        限制器在守恒量上做，与结构化路径一致（`reconstruct.muscl_face_states`
        也是在 ``conserved.q`` 上限制）。在原始量上限制会破坏守恒量的线性保持性，
        两者不能混用。
    """
    n_cells = q.shape[0]
    n_vars = q.shape[1]

    q_face = face_values(q, faces, cells, ghost=ghost)
    # 面积向量 A_f n_f：每个面一次算好，避免在三个方向各乘一次。
    area_normal = faces.normal * faces.area.unsqueeze(1)
    contribution = area_normal.unsqueeze(2) * q_face.unsqueeze(1)

    n_interior = faces.n_interior
    acc = torch.zeros((n_cells, 3, n_vars), dtype=q.dtype, device=q.device)
    acc.index_add_(0, faces.owner, contribution)
    # 内部面对**两侧**都有贡献：owner 得 +q_f A n，neighbor 得 -q_f A n（法向由 owner
    # 指向 neighbor）。只散射 owner 会让每个单元的闭合面积分不闭合，梯度几乎处处错。
    if n_interior:
        acc.index_add_(0, faces.neighbor[:n_interior], -contribution[:n_interior])
    return acc / cells.volume.view(-1, 1, 1)


def lsq_gradient(
    q: torch.Tensor,
    faces: Faces,
    cells: Cells,
    *,
    exponent: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """逆距离加权最小二乘梯度（WLSQ），形状 ``(n_cells, 3, n_vars)``。

    按 Syrakos 等（arXiv:2111.02182）的统一框架，最小二乘族由

    .. math::

        \\nabla q_i = \\Big[\\sum_f V_f \\otimes R_f\\Big]^{-1}
                      \\sum_f V_f \\, \\Delta q_f, \\qquad
        R_f = x_j - x_i,\\quad \\Delta q_f = q_j - q_i,\\quad
        V_f = \\frac{R_f}{\\|R_f\\|^q}

    给出（该文的 ``LS(q)``）。每条「单元 $i$ → 邻单元 $j$」的约束
    :math:`\\Delta q_f \\approx R_f \\cdot \\nabla q_i` 被 :math:`1/\\|R_f\\|^q`
    加权：**越近的邻居越可信**。

    **只取内部面**（即只取共面的邻单元）。边界面没有邻单元，若把「零梯度 ghost」
    也塞进最小二乘系统，等于强行约束「沿该方向的导数为 0」—— 那正是 Green–Gauss
    在边界单元上把梯度压掉一半的原因。少几个约束比多一条错约束好。

    Args:
        q: 单元平均值，``(n_cells, n_vars)``。
        faces: 面拓扑，须满足「内部面在前」。
        cells: 单元几何，提供中心。
        exponent: 距离权重指数 ``q``。**默认 1.0**（实测口径，不是文献默认值）：
            Syrakos 等（arXiv:2111.02182）给出 q = 3 在**结构化/四边形、形状比接近 1**
            的网格上最优；但同一文献也指出 q 过大在高长宽比网格上会数值不稳定。
            双椭球 Ma=10 算例的贴壁薄片长宽比 82~118、邻居距离跨 320~390 倍，
            ``|d|^{-3}`` 下近邻权重比远邻大 ~5e7 ⇒ 法方程实质由一条近邻约束主宰，
            贴壁单元的梯度方向失真。改 q = 1 后同一算例的崩溃步从 53 推到 870、
            残差降 131 倍（archive §26.19）；二次场精度对比（`_probe_lsq_q_accuracy.py`）
            显示 q=1 与 q=3 同量级，无精度代价。

    Returns:
        ``(grad, resolved)``：``grad`` 为梯度；``resolved`` 是 ``(n_cells,)`` 布尔，
        表示该单元的 3×3 矩阵满秩、解可用。**为 False 的单元必须由调用方回退**
        （见 :func:`cell_gradient`），否则会拿到 ``inf`` / ``nan``。

    Note:
        这里的法方程形式（组装 :math:`A^TA` 而不是对 :math:`A` 做 QR/SVD）在**高长宽比
        + 大 q** 时会被舍入误差放大（该文 §8.2）。当前网格形状比接近 1，实测未出现；
        真遇到时改用 QR 或对列做缩放，而不是调小 q 蒙过去。
    """
    n_cells = q.shape[0]
    n_vars = q.shape[1]
    n_interior = faces.n_interior

    # 矩阵 A（与变量无关）与右端 b（逐变量）分开累计。
    matrix = torch.zeros((n_cells, 3, 3), dtype=q.dtype, device=q.device)
    rhs = torch.zeros((n_cells, 3, n_vars), dtype=q.dtype, device=q.device)

    if n_interior:
        owner = faces.owner[:n_interior]
        neighbor = faces.neighbor[:n_interior]
        displacement: torch.Tensor = cells.center[neighbor] - cells.center[owner]
        # 模长手写：``Tensor.norm(dim=...)`` 在 torch 的类型存根里是「部分未知」，
        # 直接用会让 basedpyright 把下游全标成 Unknown。
        distance: torch.Tensor = torch.sqrt((displacement * displacement).sum(dim=1))
        safe_distance: torch.Tensor = torch.maximum(
            distance, torch.full_like(distance, torch.finfo(q.dtype).tiny)
        )
        weight: torch.Tensor = torch.pow(safe_distance, -float(exponent))
        difference: torch.Tensor = q[neighbor] - q[owner]

        weight_col: torch.Tensor = weight.reshape(-1, 1, 1)
        outer: torch.Tensor = weight_col * displacement.unsqueeze(2) * displacement.unsqueeze(1)
        weighted: torch.Tensor = weight_col * displacement.unsqueeze(2) * difference.unsqueeze(1)

        # 同一张面对两侧单元的贡献完全相同：对 neighbor 而言 R' = -R、Δq' = -Δq，
        # 两个负号相乘抵消。所以两条 index_add_ 用的是同一份 contribution。
        matrix.index_add_(0, owner, outer)
        matrix.index_add_(0, neighbor, outer)
        rhs.index_add_(0, owner, weighted)
        rhs.index_add_(0, neighbor, weighted)

    return _solve_normal_equations(matrix, rhs)


def cell_gradient(
    q: torch.Tensor,
    faces: Faces,
    cells: Cells,
    *,
    method: str = "green_gauss",
    exponent: float = 1.0,
    ghost: torch.Tensor | None = None,
) -> torch.Tensor:
    """按名字取梯度：``green_gauss`` 或 ``lsq``，返回 ``(n_cells, 3, n_vars)``。

    ``lsq`` 下退化的单元（矩阵奇异）**回退到 Green–Gauss**：一维或准一维网格里
    某些方向根本没有邻居，最小二乘无从确定该方向的导数，而 GG 的闭合面积分仍能给出
    （该方向上为 0 或由面值决定）。混用两种算子只发生在这些单元上，且这里是显式
    回退、有测试覆盖，不是「静默降级」。

    ``ghost`` 只影响 Green–Gauss 那一半：给定时边界面面值取 ``(owner + ghost) / 2``
    而非 owner 值（见 :func:`face_values`），于是贴壁单元对线性场的梯度不再被压掉
    一半。``lsq`` 本身只取内部面、不需要边界信息，但它的秩亏回退会沿用同一份 ghost，
    否则同一批单元会在两种口径之间跳。

    Raises:
        ValueError: 未知的 ``method``。
    """
    if method == "green_gauss":
        return green_gauss(q, faces, cells, ghost=ghost)
    if method == "lsq":
        fallback = green_gauss(q, faces, cells, ghost=ghost)
        solution, resolved = lsq_gradient(q, faces, cells, exponent=exponent)
        return torch.where(resolved.view(-1, 1, 1), solution, fallback)
    raise ValueError(
        f"未知的梯度格式 {method!r}；已实现：['green_gauss', 'lsq']（见 CASE_FORMAT §9）"
    )


def _solve_normal_equations(
    matrix: torch.Tensor, rhs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """批量解 ``A G = b``（``A`` 为 ``(n,3,3)``、``b`` 为 ``(n,3,nv)``），并判秩。

    Returns:
        ``(gradient, resolved)``。``resolved`` 为 False 的单元 gradient 已被置零，
        调用方必须回退到别的算子。
    """
    n_cells = matrix.shape[0]
    # 秩判据：只看主元（``info == 0`` 那一类）**不够**。一维/准一维网格上矩阵是
    # 数值秩亏的，LAPACK 的零主元判断常常不触发（实测 Sod 的 1D 网格 400 个单元里
    # 有 14 个算出 4.5e14 的解）。所以按**相对行列式**判秩：A 的元素量纲是
    # ‖R‖^(2-q)，绝对值无意义，必须除以 ‖A‖³ 才能跨网格比较。
    #
    # 阈值 1e-8 来自实测的两个量级：3D 六面体网格（69 412 单元）上该比值
    # ∈ [0.066, 0.19]；1D 网格上那些秩亏单元 ≤ 1.4e-61。两侧各留 7 个数量级。
    #
    # 3×3 求解与行列式全部手写：torch 的类型存根对 ``linalg.det`` / ``solve_ex``
    # 标注不全，手写既能过类型检查，也把「除以 ‖A‖³」这条量纲关系摆在同一处。
    flat: torch.Tensor = matrix.reshape(n_cells, 9)
    a, b, c, d, e, f, g, h, i = flat.unbind(dim=1)

    # 伴随矩阵（代数余子式转置）的各分量。
    cof = (
        (e * i - f * h, c * h - b * i, b * f - c * e),
        (f * g - d * i, a * i - c * g, c * d - a * f),
        (d * h - e * g, b * g - a * h, a * e - b * d),
    )
    determinant: torch.Tensor = a * cof[0][0] + b * cof[1][0] + c * cof[2][0]
    scale: torch.Tensor = flat.pow(2).sum(dim=1).pow(1.5)
    resolved = determinant.abs() > _RANK_RTOL * scale

    # 齐次方程的解：G = adj(A) · b / det(A)。秩亏单元的 det 先在分母里替掉，
    # 结果随后被置零并由调用方回退 —— 绝不能让它以 inf/nan 形式流进限制器。
    safe_det: torch.Tensor = torch.where(
        resolved, determinant, torch.ones_like(determinant)
    ).reshape(-1, 1, 1)
    b0, b1, b2 = rhs.unbind(dim=1)
    adj_times = [
        cof[0][0].reshape(-1, 1) * b0
        + cof[0][1].reshape(-1, 1) * b1
        + cof[0][2].reshape(-1, 1) * b2,
        cof[1][0].reshape(-1, 1) * b0
        + cof[1][1].reshape(-1, 1) * b1
        + cof[1][2].reshape(-1, 1) * b2,
        cof[2][0].reshape(-1, 1) * b0
        + cof[2][1].reshape(-1, 1) * b1
        + cof[2][2].reshape(-1, 1) * b2,
    ]
    solution: torch.Tensor = torch.stack(adj_times, dim=1) / safe_det
    solution = torch.where(resolved.reshape(-1, 1, 1), solution, torch.zeros_like(solution))
    return solution, resolved
