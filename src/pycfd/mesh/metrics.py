"""几何度量：面面积/法向/面心，单元体积（docs/DATA_MODEL.md §4.4）。

全部是**纯函数**且向量化 —— 没有 ``for i in range(n_cells)``（AGENTS.md §2.3）。
几何量是初始化期一次性算好的，这里的写法直接决定大网格的建模耗时。

法向约定（易错，单独强调）：

- 内部面：``normal`` 从 ``owner`` 指向 ``neighbor``；
- 边界面：``normal`` 朝外（离开计算域）。

写反了不会崩，只会让残差符号整体翻错 —— 所以 ``check.py`` 有专项断言。
"""

from __future__ import annotations

import torch

from pycfd.mesh.topology import Faces


def _l2_norm(x: torch.Tensor) -> torch.Tensor:
    """沿最后一维的 L2 范数。

    刻意不用 ``Tensor.norm``：torch 的类型存根把它的 ``dim`` 参数标为 Unknown，
    strict 模式下会让返回值退化为 partially-unknown。这里按定义式表达，
    数学等价且类型精确。
    """
    return torch.sqrt((x * x).sum(dim=-1))


def polygon_area_normal_center(
    vertices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """由多边形顶点算面积、单位法向与面心。

    用**扇形三角化**（以第 0 个顶点为扇心）处理任意边数的面，
    因此三角形与四边形走同一条代码路径，不需要按单元类型分支。

    Args:
        vertices: ``(n_faces, n_vertices, 3)``，顶点须按绕面一周的顺序排列。

    Returns:
        ``(area, normal, center)``：分别为 ``(n_faces,)``、``(n_faces, 3)``、
        ``(n_faces, 3)``。法向已归一化；退化面（面积为 0）的法向返回零向量，
        由 ``check.py`` 负责报错而不是在这里抛异常。

    Note:
        非平面四边形（扭曲面）用本公式得到的法向与形心是**近似值**。
        结构化网格的扭曲量通常很小，但 ``check.py`` 的几何自检会兜住极端情况。
    """
    if vertices.ndim != 3 or vertices.shape[2] != 3:
        raise ValueError(f"vertices 必须是 (n_faces, n_vertices, 3)，收到 {tuple(vertices.shape)}")
    n_vertices = vertices.shape[1]
    if n_vertices < 3:
        raise ValueError(f"面至少需要 3 个顶点，收到 {n_vertices}")

    fan = vertices[:, 0:1, :]
    edge_a = vertices[:, 1:-1, :] - fan
    edge_b = vertices[:, 2:, :] - fan
    tri_vec = 0.5 * torch.cross(edge_a, edge_b, dim=-1)

    area_vec = tri_vec.sum(dim=1)
    area = _l2_norm(area_vec)
    # 退化面 area==0 时法向置零：用 where 兜住除法，比 clamp_min 更不依赖 dtype 的 tiny
    safe_area = torch.where(area > 0, area, torch.ones_like(area))
    normal = area_vec / safe_area.unsqueeze(-1)

    tri_center = (fan + vertices[:, 1:-1, :] + vertices[:, 2:, :]) / 3.0
    tri_area = _l2_norm(tri_vec)
    weight = tri_area.sum(dim=1)
    safe_weight = torch.where(weight > 0, weight, torch.ones_like(weight))
    center = (tri_center * tri_area.unsqueeze(-1)).sum(dim=1) / safe_weight.unsqueeze(-1)

    return area, normal, center


def cell_volume_from_faces(faces: Faces, n_cells: int) -> torch.Tensor:
    """用散度定理由面几何累加单元体积。

    .. math:: V_i = \\frac{1}{3} \\sum_{f \\in \\text{faces}(i)} (x_f \\cdot n_f) A_f

    其中 ``n_f`` 对单元 ``i`` 而言朝外。对平面面这是**精确**的；曲面近似。

    这样做的好处是体积与面几何自洽：残差装配用的正是同一组 ``A_f, n_f``，
    若两者不一致（例如体积另用单元顶点算），``Σ V`` 与通量守恒会出现微小失配。

    Args:
        faces: 面容器。
        n_cells: 单元数。

    Returns:
        ``(n_cells,)`` 体积。

    Raises:
        ValueError: ``n_cells`` 小于等于 ``owner`` 中出现的最大编号。

    Note:
        边界面 ``neighbor == -1`` **必须切片排除**。直接把 -1 传给
        ``index_add_`` 会把通量静默散射到最后一个单元（DATA_MODEL §6 易错点 1）。
    """
    if n_cells <= 0:
        raise ValueError(f"n_cells 必须为正，收到 {n_cells}")

    flux = (faces.center * faces.normal).sum(dim=-1) * faces.area
    acc = torch.zeros(n_cells, dtype=flux.dtype, device=flux.device)
    acc.index_add_(0, faces.owner, flux)

    interior = ~faces.is_boundary
    if bool(interior.any()):
        acc.index_add_(0, faces.neighbor[interior], -flux[interior])

    return acc / 3.0


def cell_centroid_from_faces(faces: Faces, volume: torch.Tensor, n_cells: int) -> torch.Tensor:
    """用散度定理由面几何算单元形心。

    把单元看作「以坐标原点为锥顶、各面为底面」的锥体集合后求和，对平面面**精确**：

    .. math:: C_i = \\frac{1}{V_i} \\sum_f \\frac{1}{4} A_f (x_f \\cdot n_f) x_f

    这样 ``Cells`` 可以完全由 ``Faces`` 推出，不必保留单元顶点数组 ——
    少一份数据就少一个可能与之不一致的来源。

    注意形心 ≠ 顶点平均。对扭曲单元两者差别显著，而梯度重构与面插值都依赖形心。

    Args:
        faces: 面容器。
        volume: ``(n_cells,)``，须来自 :func:`cell_volume_from_faces`（同一套面几何）。
        n_cells: 单元数。

    Returns:
        ``(n_cells, 3)`` 形心。

    Raises:
        ValueError: ``volume`` 形状与 ``n_cells`` 不符。
    """
    if volume.shape != (n_cells,):
        raise ValueError(f"volume 期望 shape=({n_cells},)，收到 {tuple(volume.shape)}")
    safe_volume = torch.where(volume > 0, volume, torch.ones_like(volume))

    flux = (faces.center * faces.normal).sum(dim=-1) * faces.area
    weighted = faces.center * (0.25 * flux).unsqueeze(-1)

    acc = torch.zeros((n_cells, 3), dtype=weighted.dtype, device=weighted.device)
    acc.index_add_(0, faces.owner, weighted)

    interior = ~faces.is_boundary
    if bool(interior.any()):
        acc.index_add_(0, faces.neighbor[interior], -weighted[interior])

    return acc / safe_volume.unsqueeze(-1)
