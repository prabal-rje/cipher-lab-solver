"""Hygiene rules: no local paths, no broad excepts, no NaN JSON, no casts.

The three documents also hold no pipe table. They link only to addresses that the anonymous
export allows.
"""

from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path

from scripts.check_anonymity import DENYLIST, findings
from scripts.export_anonymous_artifact import anonymize, load_rewrites

ROOT = Path(__file__).resolve().parents[2]
_DOCS = ("README.md", "REPRODUCE.md", "DATA_SOURCES.md")
_CODE = ("benchmarks/paper_suite", "replication/grading", "replication/diagnostics", "scripts")
_LOCAL_PATH = re.compile(r"/Users/|/private/tmp")
_PIPE_ROW = re.compile(r"^[ \t]*\|.*\|[ \t]*$", re.MULTILINE)
_SKIP = frozenset({"__pycache__", ".ruff_cache", ".pytest_cache", ".hypothesis", "bin", "obj"})


def _files(relative: str) -> list[Path]:
    target = ROOT / relative
    if target.is_file():
        return [target]
    if not target.is_dir():
        return []
    return [
        p
        for p in sorted(target.rglob("*"))
        if p.is_file() and not _SKIP.intersection(p.relative_to(ROOT).parts)
    ]


def _text(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def _new_code() -> list[Path]:
    return [p for t in _CODE for p in _files(t)] + sorted((ROOT / "replication").glob("*.py"))


def test_no_local_paths() -> None:
    files = [
        *_new_code(),
        *(ROOT / "cipher_methods").rglob("*.py"),
        *(p for name in ("Makefile", *_DOCS) for p in _files(name)),
    ]
    assert [str(p.relative_to(ROOT)) for p in files if _LOCAL_PATH.search(_text(p))] == []


def _pipe_rows(text: str) -> list[int]:
    return [text.count("\n", 0, m.start()) + 1 for m in _PIPE_ROW.finditer(text)]


def test_documents_hold_no_pipe_table() -> None:
    problems = {name: _pipe_rows(_text(ROOT / name)) for name in _DOCS}
    assert {name: found for name, found in problems.items() if found} == {}


def _broad_handlers(tree: ast.AST) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.ExceptHandler)
        and (
            node.type is None
            or (isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException"))
        )
    ]


def _casts_and_nan(tree: ast.AST) -> list[int]:
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = (
                func.id
                if isinstance(func, ast.Name)
                else func.attr
                if isinstance(func, ast.Attribute)
                else ""
            )
            nan = any(
                k.arg == "allow_nan"
                and not (isinstance(k.value, ast.Constant) and k.value.value is False)
                for k in node.keywords
            )
            if name == "cast" or nan:
                lines.append(node.lineno)
    return lines


def test_planted_hygiene_violations_are_found() -> None:
    planted = ast.parse(
        "try:\n    x = 1\nexcept Exception:\n    pass\n"
        "json.dumps(x, allow_nan=True)\ny = cast(int, x)\n"
    )
    assert (_broad_handlers(planted), _casts_and_nan(planted)) == ([3], [5, 6])
    table = "Text | not a row\n| Task | Tool |\n  | --- | --- |  \n"
    assert _pipe_rows(table) == [2, 3]


def test_new_code_has_no_broad_excepts_casts_or_nan_json() -> None:
    found = {
        str(path.relative_to(ROOT)): lines
        for path in _new_code()
        if path.suffix == ".py"
        and (lines := _broad_handlers(tree := ast.parse(_text(path))) + _casts_and_nan(tree))
    }
    assert found == {}


def test_the_anonymous_export_allows_every_address_in_the_documents(tmp_path: Path) -> None:
    for name in _DOCS:
        shutil.copy(ROOT / name, tmp_path / name)
    # The export itself has no denylist file, because its documents are rewritten already.
    rules = DENYLIST.read_text(encoding="utf-8") if DENYLIST.exists() else ""
    anonymize(tmp_path, load_rewrites(rules), ())
    assert [str(finding) for finding in findings(tmp_path, ())] == []
