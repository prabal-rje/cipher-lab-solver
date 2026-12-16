"""Pure-stdlib provenance, source fingerprinting, and JSON sanitization for V2 runs.

Zero ``torch`` or ``numpy`` imports so standalone ``modal`` CLI environments can import
and enforce exact code/policy/job digest verification locally and inside workers.

File map:
- Source tree & git revision: ``find_repo_root``, ``compute_source_tree_sha256``,
  ``read_git_revision``, ``is_valid_git_sha``, ``file_sha256``.
- JSON safety & canonical hashing: ``sanitize_json_value``, ``canonical_sha256``.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Final, TypeGuard

_SOURCE_ROOTS: Final[tuple[str, ...]] = ("cipher_methods", "benchmarks")
_SOURCE_SUFFIXES: Final[frozenset[str]] = frozenset({".py", ".cu"})
_HEX_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")


# === Source tree and git revision ===


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository/container root containing ``cipher_methods`` and ``benchmarks``.

    Examples:
        >>> root = find_repo_root()
        >>> (root / "cipher_methods").is_dir() and (root / "benchmarks").is_dir()
        True
    """
    base = Path(__file__).resolve().parent if start is None else start.resolve()
    for cand in (base, *base.parents):
        if (cand / "cipher_methods").is_dir() and (cand / "benchmarks").is_dir():
            return cand
    raise FileNotFoundError(f"Could not locate repo root above {base}")


def _iter_tracked_source_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for folder_name in _SOURCE_ROOTS:
        folder = repo_root / folder_name
        if not folder.is_dir():
            continue
        for path in folder.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix not in _SOURCE_SUFFIXES:
                continue
            if "__pycache__" in path.parts:
                continue
            files.append(path)
    files.sort(key=lambda p: p.relative_to(repo_root).as_posix())
    return files


def compute_source_tree_sha256(repo_root: Path | None = None) -> str:
    """Hash every ``.py`` and ``.cu`` file under ``cipher_methods/`` and ``benchmarks/``.

    Matches the exact local source upload filter in ``benchmarks/paper/v2_modal.py`` so
    uncommitted local edits immediately invalidate stale qualification receipts and
    worker code mismatches fail loudly.

    Examples:
        >>> len(compute_source_tree_sha256())
        64
    """
    root = find_repo_root() if repo_root is None else repo_root.resolve()
    hasher = hashlib.sha256()
    for path in _iter_tracked_source_files(root):
        rel = path.relative_to(root).as_posix().encode("utf-8")
        data = path.read_bytes()
        hasher.update(rel)
        hasher.update(b"\x00")
        hasher.update(str(len(data)).encode("ascii"))
        hasher.update(b"\x00")
        hasher.update(data)
        hasher.update(b"\n")
    return hasher.hexdigest()


def read_git_revision(repo_root: Path | None = None) -> tuple[str, bool]:
    """Return ``(git_head_sha, is_dirty)``; fail closed as ``('unknown', True)`` on git errors.

    Examples:
        >>> rev, dirty = read_git_revision()
        >>> isinstance(rev, str) and isinstance(dirty, bool)
        True
    """
    root = find_repo_root() if repo_root is None else repo_root.resolve()
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if head.returncode != 0:
            return "unknown", True
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if status.returncode != 0:
            return "unknown", True
        return head.stdout.strip(), bool(status.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return "unknown", True


# === JSON safety and canonical hashing ===


def _is_obj_dict(val: object) -> TypeGuard[dict[object, object]]:
    return isinstance(val, dict)


def _is_obj_seq(val: object) -> TypeGuard[list[object] | tuple[object, ...]]:
    return isinstance(val, (list, tuple))


def sanitize_json_value(value: object) -> object:
    """Recursively replace non-finite floats (NaN/Inf/-Inf) with ``None`` for strict JSON.

    Examples:
        >>> sanitize_json_value({"a": float("inf"), "b": [1.5, float("nan")]})
        {'a': None, 'b': [1.5, None]}
    """
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if _is_obj_dict(value):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if _is_obj_seq(value):
        return [sanitize_json_value(v) for v in value]
    return value


def canonical_sha256(payload: object) -> str:
    """Return deterministic SHA-256 hex over a strict JSON-serializable payload.

    Examples:
        >>> canonical_sha256({"b": 1, "a": 2}) == canonical_sha256({"a": 2, "b": 1})
        True
    """
    clean = sanitize_json_value(payload)
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def is_valid_git_sha(value: object) -> bool:
    """Return True iff ``value`` is a full 40-character lowercase hexadecimal Git SHA.

    Examples:
        >>> is_valid_git_sha("a" * 40), is_valid_git_sha("unknown")
        (True, False)
    """
    return isinstance(value, str) and len(value) == 40 and all(ch in _HEX_CHARS for ch in value)


def file_sha256(path: Path) -> str:
    """Return SHA-256 hex digest of a local file's exact bytes.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory) / "input"
        ...     path.touch()
        ...     file_sha256(path)[:8]
        'e3b0c442'
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_str_dict(val: object) -> TypeGuard[dict[str, object]]:
    if not _is_obj_dict(val):
        return False
    return all(isinstance(k, str) for k in val)


def _verify_clean_git_fields(
    raw: dict[str, object], expected_git_head: str | None, label: str
) -> None:
    if not is_valid_git_sha(expected_git_head):
        raise RuntimeError(f"{label} clean committed Git HEAD required, got {expected_git_head!r}")
    if raw.get("git_head") != expected_git_head:
        raise RuntimeError(f"{label} git_head {raw.get('git_head')!r} != {expected_git_head!r}")
    if raw.get("git_dirty") is not False:
        raise RuntimeError(f"{label} requires literal git_dirty=False")


def _load_json_dict(path: Path, label: str) -> dict[str, object]:
    if not path.is_file():
        raise RuntimeError(f"Missing {label}: {path}")
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    if not _is_str_dict(raw):
        raise RuntimeError(f"Invalid JSON object in {path}")
    return raw


def _verify_exact_fields(
    raw: dict[str, object], checks: tuple[tuple[str, object], ...], label: str
) -> None:
    for key, exp in checks:
        if raw.get(key) != exp:
            raise RuntimeError(f"{label} {key} mismatch: {raw.get(key)!r} != {exp!r}")


def verify_pack_manifest_and_bytes(
    pack_path: Path,
    *,
    expected_schema: str,
    expected_policy_hash: str | None = None,
    expected_source_tree_sha256: str | None = None,
    expected_git_head: str | None = None,
    require_clean_git: bool = True,
    expected_source_pack_sha256: str | None = None,
) -> dict[str, object]:
    """Load and verify a pack sidecar manifest against actual pack bytes and checkout.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     verify_pack_manifest_and_bytes(Path(directory) / "absent", expected_schema="v1")
        Traceback (most recent call last):
        ...
        RuntimeError: Missing pack file: ...
    """
    if not pack_path.is_file():
        raise RuntimeError(f"Missing pack file: {pack_path}")
    man_p = pack_path.with_suffix(pack_path.suffix + ".manifest.json")
    raw = _load_json_dict(man_p, "pack sidecar manifest")
    actual_bytes_sha = file_sha256(pack_path)
    if raw.get("pack_bytes_sha256") != actual_bytes_sha:
        raise RuntimeError(
            f"Pack bytes SHA-256 mismatch for {pack_path}: "
            f"manifest={raw.get('pack_bytes_sha256')!r} != actual={actual_bytes_sha!r}"
        )
    opt_checks: list[tuple[str, object]] = [("schema", expected_schema)]
    for key, exp in (
        ("policy_hash", expected_policy_hash),
        ("source_tree_sha256", expected_source_tree_sha256),
        ("source_pack_sha256", expected_source_pack_sha256),
    ):
        if exp is not None:
            opt_checks.append((key, exp))
    _verify_exact_fields(raw, tuple(opt_checks), "Pack manifest")
    if require_clean_git:
        _verify_clean_git_fields(raw, expected_git_head, "Pack manifest")
    return raw
