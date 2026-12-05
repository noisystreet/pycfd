"""mesh：拓扑、几何度量、边界 patch 分类、网格读取、几何自检。

不得 import solver/、case/、postprocess/、cli（见 AGENTS.md §2.1）。
"""

from __future__ import annotations

from pycfd.mesh.boundary import BoundaryKind, BoundaryPatch
from pycfd.mesh.cells import Cells
from pycfd.mesh.dual import build_dual_mesh, build_dual_mesh_unstructured
from pycfd.mesh.metrics import cell_volume_from_faces, polygon_area_normal_center
from pycfd.mesh.structured import StructuredMesh
from pycfd.mesh.topology import Faces
from pycfd.mesh.unstructured import UnstructuredMesh

__all__ = [
    "BoundaryKind",
    "BoundaryPatch",
    "Cells",
    "Faces",
    "StructuredMesh",
    "UnstructuredMesh",
    "build_dual_mesh",
    "build_dual_mesh_unstructured",
    "cell_volume_from_faces",
    "polygon_area_normal_center",
]
