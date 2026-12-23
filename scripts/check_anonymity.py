"""Scan a folder for text that identifies the authors.

Usage: ``python3 scripts/check_anonymity.py FOLDER [--denylist FILE]``.

The scan reports each of these, with its path and line:

- a match of a deny pattern of the denylist file (the case is ignored);
- a home folder, an email address or a Modal object ID;
- a URL that does not start with an entry of ``ALLOWED_URLS``.

The exit code is 0 for a clean folder and 1 otherwise. The script uses the standard
library only, so any Python 3.12 or later can run it.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TypeGuard

__all__ = ["ALLOWED_URLS", "DENYLIST", "Finding", "deny_patterns", "findings", "main", "strings"]

DENYLIST = Path(__file__).with_name("anonymity_denylist.toml")
ALLOWED_URLS: tuple[str, ...] = (
    "http://www-i6.informatik.rwth-aachen.de/",
    "http://www.apache.org/licenses/",
    "https://archive.org/",
    "https://de-crypt.org/",
    "https://docs.astral.sh/",
    "https://en.wikisource.org/",
    "https://files.pythonhosted.org/",
    "https://fr.wikisource.org/",
    "https://gist.github.com/kylebgorman/",
    "https://gist.githubusercontent.com/kylebgorman/",
    "https://github.com/CrypToolProject/",
    "https://github.com/cltk/",
    "https://github.com/dbourdeau/cyphersolver",
    "https://github.com/gitleaks/gitleaks/releases/",
    "https://github.com/greshko/",
    "https://github.com/kpu/kenlm",
    "https://it.wikisource.org/",
    "https://pypi.org/",
    "https://raw.githubusercontent.com/dbourdeau/cyphersolver/",
    "https://wortschatz.uni-leipzig.de/",
    "https://www.apache.org/licenses/",
    "https://www.openfst.org/",
    "https://www.su.se/",
    "https://zenodo.org/records/",
)
_GENERIC: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("home folder", re.compile(r"(?:/Users|/home)/[A-Za-z][\w.-]*")),
    ("email address", re.compile(r"[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    ("Modal object ID", re.compile(r"\b(?:ap|fc|fu|im|sb|vo)-[A-Za-z0-9]{16,}\b")),
)
_URL = re.compile(r"https?://[^\s\"'<>()\[\]{}`\\]+")
_SKIP = frozenset({".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".hypothesis"})


@dataclass(frozen=True, slots=True)
class Finding:
    """One identifying match: the file, the line and the reason."""

    path: str
    line: int
    reason: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.reason}"


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def strings(value: object, name: str) -> tuple[str, ...]:
    """Return a TOML array of strings, or raise ``ValueError``.

    Example:
        >>> strings(["a", "b"], "deny")
        ('a', 'b')
    """
    if not _is_list(value) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be an array of strings")
    return tuple(str(item) for item in value)


def deny_patterns(path: Path = DENYLIST) -> tuple[re.Pattern[str], ...]:
    """Read the deny patterns of a denylist file.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     file = Path(tmp) / "deny.toml"
        ...     _ = file.write_text('deny = ["hidden name"]', encoding="utf-8")
        ...     [pattern.pattern for pattern in deny_patterns(file)]
        ['hidden name']
    """
    record = tomllib.loads(path.read_text(encoding="utf-8"))
    return tuple(re.compile(term, re.IGNORECASE) for term in strings(record.get("deny"), "deny"))


def _files(folder: Path) -> Iterator[Path]:
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if path.is_file() and not path.is_symlink() and not _SKIP.intersection(relative.parts):
            yield path


def _line_findings(
    text: str, deny: Sequence[re.Pattern[str]], allowed: Sequence[str]
) -> Iterator[str]:
    for pattern in deny:
        if pattern.search(text):
            yield f"deny pattern {pattern.pattern!r}"
    for reason, pattern in _GENERIC:
        if (match := pattern.search(text)) is not None:
            yield f"{reason} {match.group(0)!r}"
    for url in _URL.findall(text):
        if not url.startswith(tuple(allowed)):
            yield f"URL not on the allow list {url!r}"


def findings(
    folder: Path, deny: Sequence[re.Pattern[str]], allowed: Sequence[str] = ALLOWED_URLS
) -> list[Finding]:
    """Return every identifying match below ``folder``.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = (Path(tmp) / "a.md").write_text("ok\\nsee https://zenodo.org/records/1\\n")
        ...     [str(f) for f in findings(Path(tmp), (), allowed=())]
        ["a.md:2: URL not on the allow list 'https://zenodo.org/records/1'"]
    """
    out: list[Finding] = []
    for path in _files(folder):
        text = path.read_bytes().decode("utf-8", errors="replace")
        relative = path.relative_to(folder).as_posix()
        for number, line in enumerate(text.splitlines(), start=1):
            out += [Finding(relative, number, r) for r in _line_findings(line, deny, allowed)]
        names = [pattern.pattern for pattern in deny if pattern.search(relative)]
        out += [Finding(relative, 0, f"deny pattern {name!r} in the path") for name in names]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Run the scan; return the exit code."""
    parser = argparse.ArgumentParser(prog="check_anonymity.py", description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--denylist", type=Path, default=DENYLIST)
    args = parser.parse_args(argv)
    found = findings(args.folder, deny_patterns(args.denylist))
    for finding in found:
        print(finding)
    print(f"anonymity scan: {len(found)} findings in {args.folder}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
