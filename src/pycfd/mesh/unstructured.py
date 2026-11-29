"""非结构网格容器（docs/DATA_MODEL.md §4.5）。

非结构网格没有逻辑索引结构：单元之间只有「面」这一层关系。因此它只持有
``Faces`` + ``Cells`` + 边界分组，不提供 ``index(i, j, k)``。

这是最通用的形态 —— CGNS 读出的任何网格（纯四面体、纯六面体、混合单元）都落在
这一层。按方向批量取面的便利由 :class:`pycfd.mesh.structured.StructuredMesh` 提供。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.mesh.boundary import BoundaryPatch, validate_patches
from pycfd.mesh.cells import Cells
from pycfd.mesh.topology import Faces


@dataclass(frozen=True, slots=True)
class UnstructuredMesh:
    """面拓扑、单元几何与边界分组。

    Attributes:
        faces: 面拓扑与几何；内部面在前（DATA_MODEL §4.1）。
        cells: 单元体积与形心。
        patches: 边界分组。CGNS 的 BC 树尚未读取，因此从文件读入时可能为空元组。

    Note:
        ``solver/`` 只见 ``faces`` / ``cells``，不区分结构与非结构 ——
        这是三模块划分成立的前提（DATA_MODEL §4.5）。
    """

    faces: Faces
    cells: Cells
    patches: tuple[BoundaryPatch, ...] = ()
    #: 写 ``.vtu`` 所需的原始几何：顶点坐标 ``(n_points, 3)``。
    #: 为 ``None`` 表示该网格无法重建体单元（例如将来由内部生成的非结构网格），
    #: 此时 :func:`pycfd.postprocess.write_vtu` 会明确拒绝而不是画出残缺网格。
    points: torch.Tensor | None = None
    #: 单元 → 顶点连接，``(n_cells, max_nodes)``，短单元用 ``-1`` 补齐。
    cell_nodes: torch.Tensor | None = None
    #: 每个单元的 VTK 类型码 ``(n_cells,)``（10=tetra, 12=hexahedron,
    #: 13=wedge, 14=pyramid）。混合单元网格必须逐单元存，不能用一个全局类型。
    cell_types: torch.Tensor | None = None

    def __post_init__(self) -> None:
        validate_patches(self.patches, n_faces=len(self.faces))

    def __len__(self) -> int:
        """单元数。"""
        return len(self.cells)
