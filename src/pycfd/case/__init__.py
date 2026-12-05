"""case：TOML 解析、schema 校验、组装 mesh + solver 配置。不含数值算法。"""

from __future__ import annotations

from pycfd.case.build import (
    build_boundary_regions,
    build_dirichlet_nodes,
    build_initial,
    build_mesh,
    build_viscous_model,
    check_boundaries,
)
from pycfd.case.parse import load_case
from pycfd.case.schema import Case

__all__ = [
    "Case",
    "build_boundary_regions",
    "build_dirichlet_nodes",
    "build_initial",
    "build_mesh",
    "build_viscous_model",
    "check_boundaries",
    "load_case",
]
