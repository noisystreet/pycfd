"""core：被所有层依赖的地基，不依赖任何领域模块。

包含 `Runtime`（dtype/device 的唯一来源）、错误层级、计时。
"""

from __future__ import annotations

from pycfd.core.errors import (
    CaseError,
    IoError,
    MeshError,
    MissingOptionalDependency,
    PyCfdError,
    SolverError,
)
from pycfd.core.runtime import DEFAULT_RUNTIME, Runtime
from pycfd.core.scaling import REFERENCE_LENGTH, ReferenceScales
from pycfd.core.timing import Timer

__all__ = [
    "DEFAULT_RUNTIME",
    "REFERENCE_LENGTH",
    "CaseError",
    "IoError",
    "MeshError",
    "MissingOptionalDependency",
    "PyCfdError",
    "ReferenceScales",
    "Runtime",
    "SolverError",
    "Timer",
]
