"""Run-folder storage: atomic JSON writes, output validation and stale moves.

File map:

- Constants: ``WORKER_REVISION`` and the run-folder layout helpers.
- Writing: ``write_bytes_atomic``, ``write_text_atomic`` and ``write_json``.
- Reading: ``read_json`` (rejects NaN and infinities) and the typed ``*_field`` readers.
- Outputs: ``output_problem``, ``move_to_stale``, ``completed_jobs``.

Outputs are never deleted. An output that fails validation moves to
``outputs/stale/`` under a new numbered name.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TypeGuard

__all__ = [
    "WORKER_REVISION",
    "as_list",
    "as_record",
    "bool_field",
    "completed_jobs",
    "float_field",
    "int_field",
    "lines_field",
    "move_to_stale",
    "output_path",
    "output_problem",
    "read_json",
    "request_path",
    "stale_matching",
    "text_field",
    "works_field",
    "write_bytes_atomic",
    "write_json",
    "write_text_atomic",
]

WORKER_REVISION = "paper-suite-1"


def request_path(run_dir: Path, job_id: str) -> Path:
    """Return the request file of a job.

    Example:
        >>> request_path(Path("run"), "main.x").as_posix()
        'run/requests/main.x.json'
    """
    return run_dir / "requests" / f"{job_id}.json"


def output_path(run_dir: Path, job_id: str) -> Path:
    """Return the output file of a job.

    Example:
        >>> output_path(Path("run"), "main.x").as_posix()
        'run/outputs/main.x.json'
    """
    return run_dir / "outputs" / f"{job_id}.json"


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write a file through a temporary file, ``fsync`` and ``os.replace``.

    A reader sees either the old file or the complete new file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text atomically (see ``write_bytes_atomic``)."""
    write_bytes_atomic(path, text.encode("utf-8"))


def write_json(path: Path, payload: object, *, indent: int | None = 2) -> None:
    """Write JSON atomically. NaN and infinities raise ``ValueError``.

    Large outputs use ``indent=None`` (one line).

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     write_json(Path(tmp) / "a.json", {"b": 1})
        ...     read_json(Path(tmp) / "a.json")
        {'b': 1}
    """
    text = json.dumps(payload, indent=indent, sort_keys=True, allow_nan=False, ensure_ascii=False)
    write_text_atomic(path, text + "\n")


def _reject_constant(name: str) -> object:
    raise ValueError(f"non-finite JSON constant {name}")


def read_json(path: Path) -> object:
    """Read JSON and reject ``NaN``, ``Infinity`` and ``-Infinity``."""
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def _is_dict(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def as_record(value: object) -> dict[str, object]:
    """Return a parsed JSON object with string keys, or raise ``ValueError``.

    Example:
        >>> as_record({"a": 1})
        {'a': 1}
    """
    if not _is_dict(value):
        raise ValueError(f"expected a JSON object, got {type(value).__name__}")
    record: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"JSON object key {key!r} is not a string")
        record[key] = item
    return record


def as_list(value: object) -> list[object]:
    """Return a parsed JSON array, or raise ``ValueError``.

    Example:
        >>> as_list([1, "a"])
        [1, 'a']
    """
    if not _is_list(value):
        raise ValueError(f"expected a JSON array, got {type(value).__name__}")
    return list(value)


def text_field(record: Mapping[str, object], key: str) -> str:
    """Return a string field of a parsed JSON object.

    Example:
        >>> text_field({"a": "x"}, "a")
        'x'
    """
    value = record.get(key)
    if not isinstance(value, str):
        raise ValueError(f"field {key!r} is not a string")
    return value


def int_field(record: Mapping[str, object], key: str) -> int:
    """Return an integer field (booleans are rejected).

    Example:
        >>> int_field({"a": 3}, "a")
        3
    """
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"field {key!r} is not an integer")
    return value


def float_field(record: Mapping[str, object], key: str) -> float:
    """Return a finite number field as a float (booleans are rejected).

    Example:
        >>> float_field({"a": 2}, "a")
        2.0
    """
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"field {key!r} is not a finite number")
    return float(value)


def bool_field(record: Mapping[str, object], key: str) -> bool:
    """Return a boolean field.

    Example:
        >>> bool_field({"a": True}, "a")
        True
    """
    value = record.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"field {key!r} is not a boolean")
    return value


def lines_field(record: Mapping[str, object], key: str) -> tuple[str, ...]:
    """Return a list-of-strings field as a tuple.

    Example:
        >>> lines_field({"a": ["x", "y"]}, "a")
        ('x', 'y')
    """
    return _strings(record.get(key), key)


def works_field(record: Mapping[str, object], key: str) -> tuple[tuple[str, ...], ...]:
    """Return a list of word lists (the reference works) as nested tuples.

    Example:
        >>> works_field({"works": [["a", "b"], ["c"]]}, "works")
        (('a', 'b'), ('c',))
    """
    return tuple(_strings(item, key) for item in as_list(record.get(key)))


def _strings(value: object, key: str) -> tuple[str, ...]:
    items = as_list(value)
    if not all(isinstance(item, str) for item in items):
        raise ValueError(f"field {key!r} is not a list of strings")
    return tuple(str(item) for item in items)


def output_problem(payload: object, *, job_id: str, config: Mapping[str, object]) -> str | None:
    """Return why an output is not a valid result of a job, or ``None`` when it is.

    A valid output is complete, has the current ``WORKER_REVISION`` and echoes the
    request ``config`` unchanged.

    Example:
        >>> good = {
        ...     "job_id": "a", "status": "complete", "worker_revision": WORKER_REVISION,
        ...     "config": {"k": 1},
        ... }
        >>> output_problem(good, job_id="a", config={"k": 1}) is None
        True
        >>> output_problem(good, job_id="a", config={"k": 2})
        'config echo differs from the request'
    """
    if not _is_dict(payload):
        return "output is not a JSON object"
    record = as_record(payload)
    if record.get("job_id") != job_id:
        return "job_id differs"
    if record.get("status") != "complete":
        return "status is not complete"
    if record.get("worker_revision") != WORKER_REVISION:
        return "worker revision differs"
    if record.get("config") != dict(config):
        return "config echo differs from the request"
    return None


def move_to_stale(run_dir: Path, path: Path) -> Path:
    """Move a file to ``outputs/stale/`` under the first free numbered name."""
    stale = run_dir / "outputs" / "stale"
    stale.mkdir(parents=True, exist_ok=True)
    index = 0
    while (target := stale / f"{path.stem}.{index}{path.suffix}").exists():
        index += 1
    os.replace(path, target)
    _fsync_dir(stale)
    return target


def completed_jobs(
    run_dir: Path, configs: Mapping[str, Mapping[str, object]]
) -> tuple[frozenset[str], tuple[tuple[str, str], ...]]:
    """Return the jobs with valid outputs, and move invalid outputs to stale.

    Returns:
        The completed job IDs and the ``(job_id, reason)`` pairs that went stale.
    """
    done: set[str] = set()
    moved: list[tuple[str, str]] = []
    for job_id, config in configs.items():
        path = output_path(run_dir, job_id)
        if not path.exists():
            continue
        try:
            problem = output_problem(read_json(path), job_id=job_id, config=config)
        except ValueError as error:
            problem = f"unreadable output: {error}"
        if problem is None:
            done.add(job_id)
            continue
        move_to_stale(run_dir, path)
        moved.append((job_id, problem))
    return frozenset(done), tuple(moved)


def stale_matching(run_dir: Path, job_ids: Iterable[str]) -> tuple[Path, ...]:
    """Move the outputs of the given jobs to stale (used by ``--force``)."""
    return tuple(
        move_to_stale(run_dir, path)
        for job_id in job_ids
        if (path := output_path(run_dir, job_id)).exists()
    )
