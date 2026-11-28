"""错误层级：pycfd 全部自定义异常的共同根。

分层的目的不是分类学，而是让调用方能**按来源**决定动作：算例写错要改 TOML、
网格无效要换网格、求解失败要看数值参数、IO 失败要看路径与依赖。这四类问题的
修复动作完全不同，混成一个异常就等于丢失信息。

约定：`core/` 之外不得定义新的异常基类；新增领域异常一律挂在 `PyCfdError` 下
（见 docs/ARCHITECTURE.md §4.2）。
"""

from __future__ import annotations

__all__ = [
    "CaseError",
    "IoError",
    "MeshError",
    "MissingOptionalDependency",
    "PyCfdError",
    "SolverError",
]


class PyCfdError(Exception):
    """全部自定义异常的基类。

    捕获 `PyCfdError` 表示「这是本库主动抛出的、有明确语义的失败」，
    与 `TypeError` / `MemoryError` 这类编程或环境错误区分开。
    """


class CaseError(PyCfdError):
    """算例文件不合法：不可解析、未知键、缺必填键、枚举非法、取值越界。

    消息必须包含 `文件:行号`、键路径与合法范围（docs/CASE_FORMAT.md §13）。
    """


class MeshError(PyCfdError):
    """网格无效：体积非正、法向反向、退化面、面排序违反内部面在前。

    报告时必须给出最差单元/面的编号与具体数值，不能只说「失败」
    （docs/DATA_MODEL.md §4.4）。
    """


class SolverError(PyCfdError):
    """求解失败：残差发散、正性修正无法完成、线性求解未收敛。"""


class IoError(PyCfdError):
    """读写失败：文件不存在、格式不支持、内容结构不符预期。

    命名沿用 docs/ARCHITECTURE.md §4.3 的约定，与本模块外的内置 `IOError`
    无关；本模块内不引用内置同名异常。
    """


class MissingOptionalDependency(PyCfdError):
    """缺少可选依赖。

    可选能力必须在**函数内** import，缺失时抛本异常并给出安装提示
    （AGENTS.md §2.5）。把安装方式写进消息，而不是让用户去翻文档。

    Args:
        package: pip 包名，如 ``"pyvista"``。
        extra: pyproject 中可选依赖组名，如 ``"post"``；给出时提示安装该 extra。
    """

    def __init__(self, package: str, *, extra: str | None = None) -> None:
        self.package = package
        self.extra = extra
        hint = f"pip install {package}" if extra is None else f"pip install 'pycfd[{extra}]'"
        super().__init__(f"缺少可选依赖 {package!r}；安装方式：{hint}")
