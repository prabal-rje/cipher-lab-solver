"""The fitting side imports only the standard library, ``cipher_methods`` and pinned packages."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "benchmarks" / "paper_suite"
_THIRD_PARTY = frozenset({"numpy", "torch", "attrs", "sentencepiece", "modal"})
_OWN = ("cipher_methods", "benchmarks.paper_suite")
_LIBRARY_FORBIDDEN = ("benchmarks", "replication", "scripts", "tests")


def _module_name(path: Path) -> str:
    parts = path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _relative(module: str, is_package: bool, level: int, name: str | None) -> str:
    base = module.split(".")
    base = base if is_package else base[:-1]
    base = base[: len(base) - level + 1] if level > 1 else base
    return ".".join([*base, *([name] if name else [])])


def _dynamic_name(node: ast.Call) -> str | None:
    match node:
        case ast.Call(func=ast.Attribute(attr="import_module"), args=[first, *_]):
            pass
        case ast.Call(func=ast.Name(id="__import__"), args=[first, *_]):
            pass
        case _:
            return None
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return first.value
    return "<dynamic>"


def imported(source: str, module: str, *, is_package: bool = False) -> set[str]:
    """Return every module that a source imports, including dynamic imports."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            names.add(
                _relative(module, is_package, node.level, node.module) if node.level else name
            )
        elif isinstance(node, ast.Call) and (dynamic := _dynamic_name(node)) is not None:
            names.add(dynamic)
    return names


def fitting_side_allows(name: str) -> bool:
    root = name.split(".")[0]
    if root in sys.stdlib_module_names or root in _THIRD_PARTY:
        return True
    return any(name == own or name.startswith(f"{own}.") for own in _OWN)


def _violations(folder: Path, allows: object) -> list[str]:
    found: list[str] = []
    for path in sorted(folder.rglob("*.py")):
        module = _module_name(path)
        for name in imported(
            path.read_text("utf-8"), module, is_package=path.name == "__init__.py"
        ):
            if callable(allows) and not allows(name):
                found.append(f"{path.relative_to(ROOT)}: {name}")
    return found


def test_planted_violations_are_found() -> None:
    planted = (
        "import replication.grade\n"
        "from tests import helpers\n"
        "from ...other import work\n"
        "importlib.import_module('scripts.x')\n"
        "__import__(name)\n"
        "import numpy\n"
    )
    names = imported(planted, "benchmarks.paper_suite.data.archives")
    bad = sorted(name for name in names if not fitting_side_allows(name))
    assert bad == [
        "<dynamic>",
        "benchmarks.other",
        "replication.grade",
        "scripts.x",
        "tests",
    ]


def test_fitting_side_imports() -> None:
    assert _violations(SUITE, fitting_side_allows) == []


def test_library_imports_no_harness() -> None:
    def allows(name: str) -> bool:
        return name.split(".")[0] not in _LIBRARY_FORBIDDEN

    assert _violations(ROOT / "cipher_methods", allows) == []


def test_loaded_modules_stay_on_the_fitting_side() -> None:
    code = (
        "import importlib, pkgutil, sys\n"
        "import benchmarks.paper_suite as s\n"
        "for m in pkgutil.walk_packages(s.__path__, 'benchmarks.paper_suite.'):\n"
        "    if not m.name.endswith('modal_app.app'):\n"
        "        importlib.import_module(m.name)\n"
        "roots = ('replication', 'scripts', 'tests')\n"
        "bad = [n for n in sys.modules if n.split('.')[0] in roots]\n"
        "print(sorted(bad))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"


def evaluator_allows(name: str) -> bool:
    """The evaluator may read the fitting side but no test and no script."""
    return name.split(".")[0] not in ("tests", "scripts")


def test_evaluator_imports() -> None:
    folders = [ROOT / "replication" / "grading", ROOT / "replication" / "diagnostics"]
    found = [v for folder in folders for v in _violations(folder, evaluator_allows)]
    for path in sorted((ROOT / "replication").glob("*.py")):
        names = imported(path.read_text("utf-8"), _module_name(path))
        found += [f"{path.name}: {n}" for n in names if not evaluator_allows(n)]
    assert found == []
