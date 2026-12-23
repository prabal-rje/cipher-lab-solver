"""Write the anonymous artifact: the tracked files of HEAD without the author identity.

Usage: ``python3 scripts/export_anonymous_artifact.py --out dist/anon.tar.gz``.

Steps:

1. ``git archive HEAD`` into a temporary folder (no history).
2. Rewrites: remove ``CITATION.cff``, the denylist file, the ``NOTICE`` holder line, the
   ``pyproject.toml`` authors and URLs, and each Markdown block between the two removal
   markers (``MARK_START`` and ``MARK_END``); then apply the replacements of the
   denylist file to every text file.
3. ``scripts/check_anonymity.py``: deny patterns, home folders, email addresses, Modal
   object IDs and the URL allow list.
4. ``gitleaks dir``, when ``gitleaks`` is on ``PATH``.
5. ``make check`` in a copy of the folder, with the ``.venv`` of this checkout.
6. A tar.gz file whose headers carry no user name, group name or time.

The command writes the tarball only when every step passes, and exits 1 otherwise. It
uses the standard library only.
"""

from __future__ import annotations

import argparse
import gzip
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

__all__ = [
    "MARK_END",
    "MARK_START",
    "Rewrite",
    "anonymize",
    "load_rewrites",
    "main",
    "write_tarball",
]

ROOT = Path(__file__).resolve().parents[1]
DENYLIST = Path(__file__).with_name("anonymity_denylist.toml")
_MARK = "anonymous-export: remove"
MARK_START = f"<!-- {_MARK} start -->"
MARK_END = f"<!-- {_MARK} end -->"
_BLOCK = re.compile(re.escape(MARK_START) + r".*?" + re.escape(MARK_END) + r"\n*", re.DOTALL)
_PYPROJECT = (
    re.compile(r"(?m)^authors = .*\n"),
    re.compile(r"(?ms)^\[project\.urls\]\n.*?(?:\n\n|\Z)"),
    re.compile(r"(?ms)^\[tool\.hatch\.build\.targets\.wheel\.force-include\]\n.*?(?:\n\n|\Z)"),
    re.compile(r'"/CITATION\.cff",\s*'),
)
_HOLDER = re.compile(r"(?m)^Copyright .*\n")
_TOP = "artifact"


@dataclass(frozen=True, slots=True)
class Rewrite:
    """One replacement of the denylist file (a Python regular expression)."""

    pattern: re.Pattern[str]
    replace: str


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _is_table(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def load_rewrites(text: str) -> tuple[Rewrite, ...]:
    """Read the ``[[rewrite]]`` tables of a denylist file.

    Example:
        >>> load_rewrites('[[rewrite]]\\npattern = "x+"\\nreplace = "y"')[0].replace
        'y'
    """
    raw = tomllib.loads(text).get("rewrite", [])
    if not _is_list(raw):
        raise ValueError("rewrite must be an array of tables")
    out: list[Rewrite] = []
    for table in raw:
        if not _is_table(table):
            raise ValueError("each rewrite must be a table")
        pattern, replace = table.get("pattern"), table.get("replace")
        if not isinstance(pattern, str) or not isinstance(replace, str):
            raise ValueError("each rewrite needs a pattern and a replace string")
        out.append(Rewrite(re.compile(pattern), replace))
    return tuple(out)


def _rewrite_file(path: Path, relative: str, rewrites: Sequence[Rewrite]) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return
    new = _BLOCK.sub("", text) if relative.endswith(".md") else text
    if relative == "pyproject.toml":
        for pattern in _PYPROJECT:
            new = pattern.sub("", new)
    if relative == "NOTICE":
        new = _HOLDER.sub("", new, count=1)
    for rewrite in rewrites:
        new = rewrite.pattern.sub(rewrite.replace, new)
    if new != text:
        path.write_text(new, encoding="utf-8")


def anonymize(folder: Path, rewrites: Sequence[Rewrite], removed: Sequence[str]) -> None:
    """Remove the ``removed`` files and rewrite every text file of ``folder`` in place.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     text = f"keep\\n{MARK_START}\\nx\\n{MARK_END}\\nend\\n"
        ...     _ = (Path(tmp) / "a.md").write_text(text)
        ...     _ = (Path(tmp) / "b.txt").write_text("drop me")
        ...     anonymize(Path(tmp), (), ["b.txt"])
        ...     (Path(tmp) / "a.md").read_text(), (Path(tmp) / "b.txt").exists()
        ('keep\\nend\\n', False)
    """
    for name in removed:
        (folder / name).unlink(missing_ok=True)
    for path in sorted(folder.rglob("*")):
        if path.is_file() and not path.is_symlink():
            _rewrite_file(path, path.relative_to(folder).as_posix(), rewrites)


def _mode(path: Path) -> int:
    return 0o755 if path.is_dir() or os.access(path, os.X_OK) else 0o644


def write_tarball(folder: Path, out: Path) -> None:
    """Write ``folder`` as ``artifact/`` into a tar.gz file with no user, group or time.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     (Path(tmp) / "src").mkdir()
        ...     _ = (Path(tmp) / "src" / "a.txt").write_text("a")
        ...     write_tarball(Path(tmp) / "src", Path(tmp) / "out.tar.gz")
        ...     with tarfile.open(Path(tmp) / "out.tar.gz") as tar:
        ...         [(m.name, m.uname, m.uid, m.mtime) for m in tar.getmembers()]
        [('artifact', '', 0, 0), ('artifact/a.txt', '', 0, 0)]
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = sorted(folder.rglob("*"), key=lambda p: p.relative_to(folder).as_posix())
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for path in [folder, *paths]:
            relative = path.relative_to(folder).as_posix()
            name = _TOP if relative == "." else f"{_TOP}/{relative}"
            info = tar.gettarinfo(str(path), arcname=name)
            info.uid, info.gid, info.uname, info.gname, info.mtime = 0, 0, "", "", 0
            info.mode = _mode(path)
            if info.isfile():
                with path.open("rb") as handle:
                    tar.addfile(info, handle)
            else:
                tar.addfile(info)
    with out.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(buffer.getvalue())


def _run(command: Sequence[str], cwd: Path, step: str) -> None:
    print(f"export: {step}", flush=True)
    done = subprocess.run(command, cwd=cwd, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{step} failed with exit code {done.returncode}")


def _archive(folder: Path) -> None:
    data = subprocess.run(["git", "archive", "HEAD"], cwd=ROOT, capture_output=True, check=True)
    with tarfile.open(fileobj=io.BytesIO(data.stdout), mode="r:") as tar:
        tar.extractall(folder, filter="data")


def _make_check(clean: Path, scratch: Path) -> None:
    copy = scratch / "check"
    shutil.copytree(clean, copy, symlinks=True)
    (copy / ".venv").symlink_to(ROOT / ".venv", target_is_directory=True)
    _run(["make", "check"], copy, "make check in a copy of the export")


def _export(out: Path, scratch: Path) -> None:
    clean = scratch / _TOP
    clean.mkdir()
    _archive(clean)
    removed = ["CITATION.cff", DENYLIST.relative_to(ROOT).as_posix()]
    anonymize(clean, load_rewrites(DENYLIST.read_text(encoding="utf-8")), removed)
    checker = [sys.executable, str(ROOT / "scripts" / "check_anonymity.py"), str(clean)]
    _run([*checker, "--denylist", str(DENYLIST)], ROOT, "anonymity scan")
    if (gitleaks := shutil.which("gitleaks")) is not None:
        # A relative path gives the relative fingerprints of ``.gitleaksignore``.
        _run([gitleaks, "dir", "--no-banner", "--redact", "."], clean, "gitleaks")
    else:
        print("export: gitleaks is not on PATH; the secret scan did not run")
    _make_check(clean, scratch)
    write_tarball(clean, out)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the export; return the exit code."""
    parser = argparse.ArgumentParser(prog="export_anonymous_artifact.py", description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    out: Path = args.out.resolve()
    with tempfile.TemporaryDirectory(prefix="anon-export-") as tmp:
        try:
            _export(out, Path(tmp))
        except (RuntimeError, subprocess.CalledProcessError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
