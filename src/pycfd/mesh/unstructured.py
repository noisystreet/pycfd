"""非结构网格容器（docs/DATA_MODEL.md §4.5）。

非结构网格没有逻辑索引结构：单元之间只有「面」这一层关系。因此它只持有
``Faces`` + ``Cells`` + 边界分组，不提供 ``index(i, j, k)``。

这是最通用的形态 —— CGNS 读出的任何网格（纯四面体、纯六面体、混合单元）都落在
这一层。按方向批量取面的便利由 :class:`pycfd.mesh.structured.StructuredMesh` 提供。
"""

from __future__ import annotations

from dataclasses import dataclass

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

    def __post_init__(self) -> None:
        validate_patches(self.patches, n_faces=len(self.faces))

    def __len__(self) -> int:
        """单元数。"""
        return len(self.cells)
