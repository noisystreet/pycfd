"""网格变换：几何量的统一缩放。

CGNS 等文件常以 mm 建模，而求解器按米的数值使用。缩放**不能只乘一个因子**：
长度、面积、体积的量纲不同，各自要乘 ``s``、``s²``、``s³``；法向是单位向量，
缩放后仍是单位向量，不动。

漏掉维度会静默算错 —— 例如只缩中心不缩面积，CFL 步长会偏大 s² 倍，表现为
「算着算着发散」，而看不出是缩放的问题。
"""

from __future__ import annotations

from dataclasses import replace

from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.unstructured import UnstructuredMesh

Mesh = StructuredMesh | UnstructuredMesh


def scale_mesh(mesh: Mesh, factor: float) -> Mesh:
    """把网格的几何量按长度因子 ``factor`` 缩放。

    Args:
        mesh: 任意网格容器。
        factor: 长度缩放因子，如 mm → m 用 ``1e-3``。须 ``> 0``。

    Returns:
        缩放后的新网格；``factor == 1.0`` 时原样返回（不复制）。

    Raises:
        ValueError: ``factor`` 非正 —— 零或负会让体积与面积失去意义。
    """
    if not factor > 0.0:
        raise ValueError(f"scale 必须 > 0，收到 {factor!r}")
    if factor == 1.0:
        return mesh

    faces = replace(
        mesh.faces,
        area=mesh.faces.area * factor**2,
        center=mesh.faces.center * factor,
    )
    cells = replace(
        mesh.cells,
        volume=mesh.cells.volume * factor**3,
        center=mesh.cells.center * factor,
    )
    # points 是坐标，要缩放；cell_nodes 是顶点**编号**，不随尺度改变。
    # 漏缩 points 会让几何与场数据差一个单位量级 —— 拓扑对、数值对，只有坐标是错的，
    # 看图时才会发现网格比实际大 1000 倍。
    #
    # **两种容器都必须缩**：格点型对偶网格（mesh/dual.py）完全以
    # ``StructuredMesh.points`` 为几何锚点，漏缩会让对偶体积错 ``factor^3``，而且
    # 对偶构造的自检**抓不到** —— 它的解析基准也来自同一份 points，会自洽地一起错。
    points = None if mesh.points is None else mesh.points * factor
    # replace 会重新跑容器的 __post_init__，形状与 dtype 校验因此仍然生效
    return replace(mesh, faces=faces, cells=cells, points=points)
