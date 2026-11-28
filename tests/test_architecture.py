"""架构约束测试：扫描 ``src/pycfd`` 的 import 图并逐条断言依赖规则。

Python 没有模块可见性控制，**本文件是唯一的结构性防线**（AGENTS.md §2.1、
docs/ARCHITECTURE.md §3.3）。新增分层或依赖规则时必须同步在此加断言（AGENTS.md §6）。

设计要点：
- 规则表（``RULES``）与 AST 扫描器（``_scan_imports``）分离，便于单独验证。
- 为扫描器本身写「注入违例必须被捕获」的元测试。否则扫描器一旦写错，
  所有断言都会静默通过，测试变成安慰剂。
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
PACKAGE_ROOT = SRC_ROOT / "pycfd"
PACKAGE_NAME = "pycfd"

# 领域模块名（除 core 外的分层单元）
DOMAIN_MODULES = ("mesh", "solver", "postprocess", "case", "cli")


@dataclass(frozen=True)
class Rule:
    """一条依赖规则：``owner`` 前缀下的模块不得 import ``forbidden`` 前缀。

    ``allowed`` 用于给禁止项开口子（例如 postprocess 允许消费 ``solver.state``）。
    """

    owner: str
    forbidden: tuple[str, ...]
    reason: str
    allowed: tuple[str, ...] = ()


RULES: tuple[Rule, ...] = (
    Rule(
        owner="pycfd.mesh",
        forbidden=("pycfd.solver", "pycfd.case", "pycfd.postprocess", "pycfd.cli"),
        reason="几何与拓扑不应知道物理模型与算例格式（AGENTS.md §2.1）",
    ),
    Rule(
        owner="pycfd.core",
        forbidden=tuple(f"pycfd.{name}" for name in DOMAIN_MODULES),
        reason="core 是被所有层依赖的地基，反向依赖会成环（AGENTS.md §2.1）",
    ),
    Rule(
        owner="pycfd.postprocess",
        forbidden=("pycfd.solver",),
        reason="输出层不得调用求解函数，否则会长出「输出时顺手修一下」的隐式逻辑",
        allowed=("pycfd.solver.state",),
    ),
    Rule(
        owner="pycfd.solver",
        forbidden=("numpy",),
        reason="solver 数值路径必须走 torch，否则 dtype/device 契约失效（AGENTS.md §2.3）",
    ),
)


def _matches(name: str, prefix: str) -> bool:
    """``name`` 是否等于 ``prefix`` 或位于其下。"""
    return name == prefix or name.startswith(prefix + ".")


def _module_name(path: Path) -> str:
    """把包内文件路径映射为绝对模块名（``__init__.py`` 归到其所在包）。

    包根由路径中**最后一个**名为 ``PACKAGE_NAME`` 的目录确定，而非全局常量：
    元测试会在 ``tmp_path`` 下构造同构包，若锚定全局路径会算错模块名。
    """
    parts = list(path.with_suffix("").parts)
    if PACKAGE_NAME not in parts:
        raise ValueError(f"路径不在 {PACKAGE_NAME} 包内：{path}")
    rest = parts[len(parts) - 1 - parts[::-1].index(PACKAGE_NAME) + 1 :]
    if rest and rest[-1] == "__init__":
        rest.pop()
    return ".".join([PACKAGE_NAME, *rest])


def _resolve_from(node: ast.ImportFrom, module: str, *, is_package: bool) -> str:
    """把 ``from ... import ...`` 解析为绝对模块名（相对导入按 ``level`` 上溯）。"""
    if node.level == 0:
        return node.module or ""
    base = module.split(".") if is_package else module.split(".")[:-1]
    strip = node.level - 1
    if strip >= len(base):
        return ""
    if strip:
        base = base[: len(base) - strip]
    if node.module:
        base = [*base, *node.module.split(".")]
    return ".".join(base)


def _imports_of(source: str, module: str, *, is_package: bool) -> set[str]:
    """解析单个模块源码中出现的全部 import 目标（绝对模块名）。"""
    tree = ast.parse(source, filename=module)
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            resolved = _resolve_from(node, module, is_package=is_package)
            if resolved:
                found.add(resolved)
    return found


def _scan_imports(root: Path) -> dict[str, set[str]]:
    """扫描包根下所有 ``.py``，返回 ``{模块名: import 目标集合}``。"""
    imports: dict[str, set[str]] = {}
    for path in sorted(root.rglob("*.py")):
        module = _module_name(path)
        source = path.read_text(encoding="utf-8")
        imports[module] = _imports_of(source, module, is_package=path.name == "__init__.py")
    return imports


def _violations(imports: Mapping[str, set[str]], rules: Sequence[Rule]) -> list[str]:
    """返回全部违规描述；空列表表示全部通过。"""
    found: list[str] = []
    for module in sorted(imports):
        for rule in rules:
            if not _matches(module, rule.owner):
                continue
            for target in sorted(imports[module]):
                if not any(_matches(target, prefix) for prefix in rule.forbidden):
                    continue
                if any(_matches(target, prefix) for prefix in rule.allowed):
                    continue
                found.append(f"{module} -> {target}：{rule.reason}")
    return found


# ---------------------------------------------------------------------------
# 对真实源码树的断言
# ---------------------------------------------------------------------------


def test_package_skeleton_is_scanned() -> None:
    """扫描器必须真的看到各层模块，否则后续断言是空转。"""
    imports = _scan_imports(PACKAGE_ROOT)
    for name in ("pycfd", "pycfd.cli", "pycfd.core", *(f"pycfd.{m}" for m in DOMAIN_MODULES)):
        assert name in imports, f"扫描结果缺少模块 {name}"


def test_dependency_direction_is_respected() -> None:
    """依赖方向规则（AGENTS.md §2.1 / §2.3）全部通过。"""
    violations = _violations(_scan_imports(PACKAGE_ROOT), RULES)
    assert violations == [], "依赖方向违规：\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 对扫描器本身的元测试：注入违例必须被捕获
# ---------------------------------------------------------------------------


def _write_package(root: Path, files: Mapping[str, str]) -> Path:
    """在 ``root`` 下写最小包骨架（保证每个中间目录都有 ``__init__.py``）。"""
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def _violations_of_snippet(tmp_path: Path, relative: str, snippet: str) -> list[str]:
    """构造只含 ``snippet`` 的最小包并返回违规列表。"""
    files = {
        "__init__.py": "",
        "mesh/__init__.py": "",
        "solver/__init__.py": "",
        "solver/state.py": "",
        "postprocess/__init__.py": "",
        "core/__init__.py": "",
        relative: snippet,
    }
    root = _write_package(tmp_path / PACKAGE_NAME, files)
    return _violations(_scan_imports(root), RULES)


def test_scanner_detects_mesh_importing_solver(tmp_path: Path) -> None:
    """mesh 反向依赖 solver 必须被捕获。"""
    violations = _violations_of_snippet(
        tmp_path, "mesh/topology.py", "from pycfd.solver.state import Conserved\n"
    )
    assert len(violations) == 1
    assert "pycfd.mesh.topology" in violations[0]


def test_scanner_detects_relative_import_violation(tmp_path: Path) -> None:
    """相对导入（``from ..solver import ...``）同样必须被捕获。"""
    violations = _violations_of_snippet(tmp_path, "mesh/cells.py", "from ..solver import state\n")
    assert len(violations) == 1


def test_scanner_detects_core_importing_domain(tmp_path: Path) -> None:
    """core 反向依赖任何领域模块必须被捕获。"""
    violations = _violations_of_snippet(tmp_path, "core/timing.py", "import pycfd.mesh\n")
    assert len(violations) == 1


def test_scanner_detects_postprocess_importing_solver_function(tmp_path: Path) -> None:
    """postprocess 调用 solver 求解函数必须被捕获。"""
    violations = _violations_of_snippet(
        tmp_path, "postprocess/residual.py", "from pycfd.solver import assemble\n"
    )
    assert len(violations) == 1


def test_scanner_allows_postprocess_consuming_solver_state(tmp_path: Path) -> None:
    """postprocess 消费 ``solver.state`` 容器是允许的（ARCHITECTURE.md §3.2）。"""
    violations = _violations_of_snippet(
        tmp_path, "postprocess/write_vtu.py", "from pycfd.solver.state import Conserved\n"
    )
    assert violations == []


def test_scanner_detects_numpy_in_solver(tmp_path: Path) -> None:
    """solver 内 import numpy 必须被捕获（AGENTS.md §2.3）。"""
    violations = _violations_of_snippet(tmp_path, "solver/eos.py", "import numpy as np\n")
    assert len(violations) == 1
