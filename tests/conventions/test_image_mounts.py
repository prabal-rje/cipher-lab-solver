"""Images carry only fitting-side code of this repository, at the lock versions.

No image mounts the evaluation side (``replication``), the tests, the scripts or a
data root. The carried files are computed the way ``Image.add_local_dir`` computes
them: Modal walks every file and keeps those that the ignore matcher does not match.
"""

from __future__ import annotations

import ast
import os
import sys
import tomllib
from pathlib import Path, PurePosixPath

import modal

from benchmarks.paper_suite.modal_app.images import (
    BASELINE_SOURCES,
    DOCKERFILES,
    PINNED_PACKAGES,
    REPO_ROOT,
    SOLVER_SOURCES,
    Source,
)

MODAL_APP = REPO_ROOT / "benchmarks" / "paper_suite" / "modal_app"
CONTAINERS = REPO_ROOT / "benchmarks" / "paper_suite" / "containers"
_FITTING_SIDE = frozenset({"cipher_methods", "benchmarks/paper_suite"})
_HEADLESS = frozenset({"cryptool2_headless", "ctts_headless"})
_FORBIDDEN = frozenset({"replication", "tests", "scripts", "__pycache__"})
_CODE = frozenset({".py", ".cpp", ".cu"})


def _carried(source: Source) -> set[str]:
    root = REPO_ROOT / source.local
    keep = modal.FilePatternMatcher(*source.include)
    carried: set[str] = set()
    for folder, _, names in os.walk(root):
        for name in names:
            relative = (Path(folder) / name).relative_to(root)
            if keep(relative):
                carried.add(f"{source.remote}/{relative.as_posix()}")
    return carried


def test_images_mount_only_fitting_side_folders() -> None:
    for source in {*SOLVER_SOURCES, *BASELINE_SOURCES}:
        assert source.local in _FITTING_SIDE
        assert (REPO_ROOT / source.local).is_dir()
        assert source.remote == f"/root/{source.local}"
    for dockerfile in DOCKERFILES.values():
        for line in (CONTAINERS / dockerfile).read_text(encoding="utf-8").splitlines():
            if line.startswith("COPY ") and "--from=" not in line:
                assert line.split()[1].split("/")[0] in _HEADLESS, line


def test_carried_files_are_fitting_side_code() -> None:
    solver = set[str]().union(*map(_carried, SOLVER_SOURCES))
    baseline = set[str]().union(*map(_carried, BASELINE_SOURCES))
    for name in solver | baseline:
        path = PurePosixPath(name)
        assert path.suffix in _CODE and not _FORBIDDEN & set(path.parts), name
    assert {
        "/root/benchmarks/paper_suite/modal_app/app.py",
        "/root/benchmarks/paper_suite/solvers/lattice/readout.cpp",
        "/root/cipher_methods/fast_gpu/kernels.cu",
    } <= solver
    assert "/root/benchmarks/paper_suite/solvers/sa_worker.py" in baseline
    assert not any(name.startswith("/root/cipher_methods/") for name in baseline)


def _repo_file(module: str) -> Path | None:
    base = REPO_ROOT.joinpath(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.is_file():
            return path
    return None


def _top_level_imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module is not None and node.level == 0:
            subs = {f"{node.module}.{alias.name}" for alias in node.names}
            names |= {node.module} | {name for name in subs if _repo_file(name)}
    return names


def test_baseline_images_need_only_the_standard_library_and_modal() -> None:
    carried = [REPO_ROOT / source.local for source in BASELINE_SOURCES]
    entries = ["benchmarks.paper_suite.modal_app.app", "benchmarks.paper_suite.solvers.sa_worker"]
    seen: set[str] = set()
    while entries:
        module = entries.pop()
        if module in seen:
            continue
        seen.add(module)
        if (path := _repo_file(module)) is not None:
            assert any(path.is_relative_to(root) for root in carried), module
            parts = module.split(".")
            entries += [".".join(parts[:end]) for end in range(1, len(parts))]
            entries += sorted(_top_level_imports(path))
    roots = {name.split(".")[0] for name in seen if _repo_file(name) is None}
    assert roots - set(sys.stdlib_module_names) - {"benchmarks"} == {"modal"}


def test_pinned_packages_match_the_lock() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {package["name"]: package["version"] for package in lock["package"]}
    pins = {name: version for name, _, version in (p.partition("==") for p in PINNED_PACKAGES)}
    assert pins == {name: locked[name] for name in ("attrs", "numpy", "torch")}


def test_app_adds_no_other_files() -> None:
    for path in sorted(MODAL_APP.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "from_id" not in text and "add_local_python_source" not in text, path.name
        assert ("add_local_" in text) == (path.name == "images.py"), path.name
    tree = ast.parse((MODAL_APP / "app.py").read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "function"
    ]
    assert calls
    for call in calls:
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        include = keywords.get("include_source")
        assert isinstance(include, ast.Constant) and include.value is False
