"""结构化网格容器（docs/DATA_MODEL.md §4.5）。

与 :class:`pycfd.mesh.unstructured.UnstructuredMesh` 的唯一区别是**逻辑索引**：
结构化网格知道自己是多少 i × j × k，因此能按 ``index(i, j, k)`` 取到全局单元编号。
按方向批量生成面、按方向取边界面都依赖这个映射。

面拓扑与几何仍以 ``Faces`` 表达 —— solver 在两边看到的是同一套东西。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from pycfd.mesh.boundary import BoundaryPatch, validate_patches
from pycfd.mesh.cells import Cells
from pycfd.mesh.topology import Faces


@dataclass(frozen=True, slots=True)
class StructuredMesh:
    """结构化网格：面拓扑、单元几何、逻辑维度与边界分组。

    Attributes:
        faces: 面拓扑与几何；内部面在前（DATA_MODEL §4.1）。
        cells: 单元体积与形心。
        shape: 逻辑维度 ``(nx,)`` / ``(nx, ny)`` / ``(nx, ny, nz)``，每维 >= 1。
        patches: 边界分组。

    Note:
        全局编号按 **k 最快**（Fortran 顺序）：``id = k + nz*(j + ny*i)``，也就是
        x 变化**最慢**。这与 ``build_structured`` 生成 ``Faces`` 时的单元排序一致；
        两者若漂移，``index()`` 会**静默**指向错误单元 —— 曾经就漂移过（``index``
        按 x 最快、builder 按 k 最快），只有两个角点碰巧对上。
        `tests/test_structured_build.py` 的 ``test_index_agrees_with_cell_centers``
        用「拿 index 的返回值去查 cells.center」的方式钉住该一致性。
    """

    faces: Faces
    cells: Cells
    shape: tuple[int, ...]
    patches: tuple[BoundaryPatch, ...] = ()
    #: 顶点坐标 ``(n_points, 3)``。只有「自己生成顶点」的构造器
    #: （:func:`pycfd.mesh.loaders.build_structured`）才会填；从文件读结构化网格时
    #: 也可以为空。
    #:
    #: 格点型（node-centered）对偶网格**必须有它**：对偶控制体的几何以顶点为锚，
    #: 而顶点位置无法由 ``cells.center`` 反推（``center`` 是体积一阶矩算出的形心，
    #: 不是顶点平均，见 :class:`pycfd.mesh.cells.Cells`）。为 ``None`` 时
    #: :func:`pycfd.mesh.dual.build_dual_mesh` 会明确拒绝，而不是猜一个出来。
    points: torch.Tensor | None = None

    def __post_init__(self) -> None:
        dim = len(self.shape)
        if dim not in (1, 2, 3):
            raise ValueError(f"shape 长度必须是 1 / 2 / 3，收到 {dim}")
        if any(n < 1 for n in self.shape):
            raise ValueError(f"shape 每一维必须 >= 1，收到 {self.shape}")

        expected = 1
        for n in self.shape:
            expected *= n
        if expected != len(self.cells):
            raise ValueError(
                f"shape={self.shape} 对应 {expected} 个单元，与 cells 的 {len(self.cells)} 个不一致"
            )

        validate_patches(self.patches, n_faces=len(self.faces))

    @property
    def dim(self) -> int:
        """空间维度（1 / 2 / 3）。"""
        return len(self.shape)

    def __len__(self) -> int:
        """单元数。"""
        return len(self.cells)

    def index(self, i: int, j: int = 0, k: int = 0) -> int:
        """逻辑索引 → 全局单元编号（k 最快）。

        Args:
            i: x 方向索引，范围 ``[0, nx)``。
            j: y 方向索引，仅在 ``dim >= 2`` 时有效。
            k: z 方向索引，仅在 ``dim == 3`` 时有效。

        Returns:
            全局单元编号。

        Raises:
            IndexError: 索引越界，或给出了该维度不存在的分量。
        """
        nx = self.shape[0]
        _require_in_range("i", i, nx)

        if self.dim == 1:
            if j != 0 or k != 0:
                raise IndexError(f"1D 网格不接受 j={j} / k={k}")
            return i

        ny = self.shape[1]
        _require_in_range("j", j, ny)
        if self.dim == 2:
            if k != 0:
                raise IndexError(f"2D 网格不接受 k={k}")
            return j + ny * i

        nz = self.shape[2]
        _require_in_range("k", k, nz)
        return k + nz * (j + ny * i)


def _require_in_range(name: str, value: int, upper: int) -> None:
    """索引必须落在 ``[0, upper)``。"""
    if not 0 <= value < upper:
        raise IndexError(f"{name}={value} 越界，合法范围 [0, {upper})")
