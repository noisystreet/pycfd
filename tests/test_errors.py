"""错误层级测试（docs/ARCHITECTURE.md §4.2）。"""

from __future__ import annotations

import pytest

from pycfd.core.errors import (
    CaseError,
    IoError,
    MeshError,
    MissingOptionalDependency,
    PyCfdError,
    SolverError,
)


@pytest.mark.parametrize(
    "error_type",
    [CaseError, MeshError, SolverError, IoError, MissingOptionalDependency],
)
def test_all_errors_derive_from_base(error_type: type[PyCfdError]) -> None:
    """所有领域异常都能被 `except PyCfdError` 统一捕获。"""
    assert issubclass(error_type, PyCfdError)


@pytest.mark.parametrize("error_type", [CaseError, MeshError, SolverError, IoError])
def test_domain_errors_are_mutually_distinct(error_type: type[PyCfdError]) -> None:
    """各领域异常之间不互为父子，否则按来源分支处理就失效了。"""
    others = {CaseError, MeshError, SolverError, IoError} - {error_type}
    assert not any(issubclass(error_type, other) for other in others)


def test_base_is_not_builtin_exception_subclass_alias() -> None:
    """基类不是 Exception 的别名 —— 捕获它不会误吞 TypeError 等编程错误。"""
    assert PyCfdError is not Exception


def test_missing_dependency_suggests_extra_install() -> None:
    """给出 extra 时提示安装整个 extra。"""
    exc = MissingOptionalDependency("pyvista", extra="post")
    message = str(exc)
    assert "pyvista" in message
    assert "pycfd[post]" in message


def test_missing_dependency_suggests_plain_install() -> None:
    """不给 extra 时提示直接装该包。"""
    exc = MissingOptionalDependency("meshio")
    assert "pip install meshio" in str(exc)


def test_missing_dependency_records_attributes() -> None:
    """包名与 extra 保留为属性，便于调用方做进一步处理。"""
    exc = MissingOptionalDependency("matplotlib", extra="post")
    assert exc.package == "matplotlib"
    assert exc.extra == "post"
