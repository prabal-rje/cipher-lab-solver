"""Run one CTTS or CrypTool 2 job inside its container (standard library only).

The solver images hold the solver programs (``ctts-solve``, ``ct2-hsa``) and Python,
nothing else, so this module imports the standard library only. The payload comes from
``sa_requests.sa_payload``: opaque token IDs, the reference words and the settings of
the paper's runs. A CrypTool 2 payload can hold a table of the tool (``ngram_table``) in
place of the words. The worker writes the two input files, runs the solver, checks its
output and returns it with the echoed config. Every setting is required; none has a
default here.

File map:

- ``ct2_commands`` and ``ctts_command``: the solver command lines.
- ``solver_environment``: the runtime variables of the paper's runs.
- ``output_problem``: the check of a solver output.
- ``run_sa``: one job in a temporary folder.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TypeGuard

__all__ = ["ct2_commands", "ctts_command", "output_problem", "run_sa", "solver_environment"]

_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_SCORE_FIELD = {"ctts": "best_score", "ct2": "best_cost"}
_SCORE_FLOOR = -1e300  # CrypTool 2 starts at -double.MaxValue; CTTS writes null below this.
_TAIL = 2000


def _is_record(value: object) -> TypeGuard[dict[str, object]]:
    return isinstance(value, dict)


def _finite(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _field(payload: Mapping[str, object], key: str) -> object:
    if key not in payload:
        raise ValueError(f"payload has no {key!r}")
    return payload[key]


def _text(payload: Mapping[str, object], key: str) -> str:
    value = _field(payload, key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"payload field {key!r} must be a nonempty string")
    return value


def _count(payload: Mapping[str, object], key: str) -> int:
    value = _field(payload, key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"payload field {key!r} must be a positive integer")
    return value


def _number(payload: Mapping[str, object], key: str) -> float:
    value = _field(payload, key)
    if not _finite(value):
        raise ValueError(f"payload field {key!r} must be a finite number")
    return float(value)


def _record(payload: Mapping[str, object], key: str) -> dict[str, object]:
    value = _field(payload, key)
    if not _is_record(value):
        raise ValueError(f"payload field {key!r} must be an object")
    return value


def _flag(payload: Mapping[str, object], key: str) -> bool:
    value = _field(payload, key)
    if not isinstance(value, bool):
        raise ValueError(f"payload field {key!r} must be true or false")
    return value


def ct2_commands(payload: Mapping[str, object], folder: Path) -> tuple[tuple[str, ...], ...]:
    """Return the ``ct2-hsa build-ngrams`` and ``ct2-hsa solve`` command lines.

    The n-gram tables come from the reference words in ``folder / "corpus.txt"``. With a
    table of the tool in the payload, only ``solve`` runs, and the tool also uses its own
    letter frequencies.

    Example:
        >>> settings = {
        ...     "steps": 500000, "restarts": 100, "start_temp": 15000.0,
        ...     "key_dist": "language", "homophonicity": 2, "use_nulls": True,
        ...     "null_max": 26, "keylength_factor": 1.3, "threads": 4,
        ... }
        >>> build, solve = ct2_commands(
        ...     {"lang": "it", "ngram_order": 5, "settings": settings}, Path("job")
        ... )
        >>> build[:2], solve[:2], solve[solve.index("--start-temp") + 1], solve[-1]
        (('ct2-hsa', 'build-ngrams'), ('ct2-hsa', 'solve'), '15000', '--use-nulls')
    """
    settings = _record(payload, "settings")
    lang, order = _text(payload, "lang"), str(_count(payload, "ngram_order"))
    stats = folder / "stats"
    shipped = "ngram_table" in payload
    frequencies = () if shipped else ("--unigrams-json", str(stats / f"{lang}-unigrams.json"))
    build = (
        "ct2-hsa",
        "build-ngrams",
        "--corpus",
        str(folder / "corpus.txt"),
        "--out-dir",
        str(stats),
        "--lang",
        lang,
        "--alphabet",
        _ALPHABET,
        "--max-order",
        order,
    )
    solve = (
        "ct2-hsa",
        "solve",
        "--cipher",
        str(folder / "cipher.txt"),
        "--stats-dir",
        str(stats),
        "--lang",
        lang,
        "--ngram-order",
        order,
        *frequencies,
        "--steps",
        str(_count(settings, "steps")),
        "--restarts",
        str(_count(settings, "restarts")),
        "--start-temp",
        f"{_number(settings, 'start_temp'):g}",
        "--key-dist",
        _text(settings, "key_dist"),
        "--homophonicity",
        str(_count(settings, "homophonicity")),
        "--null-max",
        str(_count(settings, "null_max")),
        "--keylength-factor",
        f"{_number(settings, 'keylength_factor'):g}",
        "--threads",
        str(_count(settings, "threads")),
        "--out-json",
        str(folder / "out.json"),
    )
    solve = (*solve, "--use-nulls") if _flag(settings, "use_nulls") else solve
    return (solve,) if shipped else (build, solve)


def ctts_command(payload: Mapping[str, object], folder: Path) -> tuple[str, ...]:
    """Return the ``ctts-solve`` command line.

    Example:
        >>> settings = {"max_homophones": 7, "seconds": 300, "threads": 3}
        >>> cmd = ctts_command({"ngram_order": 5, "settings": settings}, Path("job"))
        >>> cmd[:3], cmd[cmd.index("--seconds") + 1]
        (('ctts-solve', '--cipher', 'job/cipher.txt'), '300')
    """
    settings = _record(payload, "settings")
    return (
        "ctts-solve",
        "--cipher",
        str(folder / "cipher.txt"),
        "--corpus",
        str(folder / "corpus.txt"),
        "--ngram-order",
        str(_count(payload, "ngram_order")),
        "--max-homophones",
        str(_count(settings, "max_homophones")),
        "--seconds",
        str(_count(settings, "seconds")),
        "--threads",
        str(_count(settings, "threads")),
        "--out-key",
        str(folder / "key.txt"),
        "--out-json",
        str(folder / "out.json"),
    )


def solver_environment(solver: str) -> dict[str, str]:
    """Return the runtime variables of the paper's runs (.NET garbage collector, JVM).

    The CTTS values are those of the paper's runs: one run with 3 threads in a 4-core,
    4 GiB container.

    Example:
        >>> solver_environment("ctts")["JAVA_TOOL_OPTIONS"].split()[0]
        '-XX:+UseSerialGC'
    """
    match solver:
        case "ct2":
            return {
                "DOTNET_gcServer": "1",
                "DOTNET_GCgen0size": "0x10000000",
                "DOTNET_GCConserveMemory": "0",
            }
        case "ctts":
            options = "-XX:+UseSerialGC -XX:ActiveProcessorCount=12 -Xmx3072m -Xmn64m"
            return {"JAVA_TOOL_OPTIONS": options}
        case _:
            raise ValueError(f"unknown solver {solver!r}")


def _commands(
    payload: Mapping[str, object], solver: str, folder: Path
) -> tuple[tuple[str, ...], ...]:
    match solver:
        case "ct2":
            return ct2_commands(payload, folder)
        case "ctts":
            return (ctts_command(payload, folder),)
        case _:
            raise ValueError(f"unknown solver {solver!r}")


def _usable(value: object) -> bool:
    if not isinstance(value, str):
        return False
    return value == "#" or (len(value) == 1 and value.isascii() and value.isalpha())


def output_problem(raw: Mapping[str, object], solver: str, tokens: frozenset[str]) -> str | None:
    """Return why a solver output is unusable, or ``None`` when it is usable.

    A usable output has a finite score above -1e300, a finite nonnegative elapsed time,
    and a mapping that reads at least one cipher token as a letter or as ``#`` (null).

    Example:
        >>> raw = {"best_score": -5.0, "elapsed_seconds": 3.0, "mapping": {"T0000": "e"}}
        >>> output_problem(raw, "ctts", frozenset({"T0000"})) is None
        True
        >>> output_problem({**raw, "best_score": None}, "ctts", frozenset({"T0000"}))
        'best_score is not a finite score'
    """
    field = _SCORE_FIELD[solver]
    score = raw.get(field)
    if not _finite(score) or score <= _SCORE_FLOOR:
        return f"{field} is not a finite score"
    elapsed = raw.get("elapsed_seconds")
    if not _finite(elapsed) or elapsed < 0:
        return "elapsed_seconds is not a finite nonnegative time"
    mapping = raw.get("mapping")
    if not _is_record(mapping) or not any(_usable(mapping.get(token)) for token in tokens):
        return "mapping reads no cipher token"
    return None


def _run_checked(command: tuple[str, ...], environment: Mapping[str, str]) -> None:
    done = subprocess.run(
        command, capture_output=True, text=True, check=False, env={**os.environ, **environment}
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"{' '.join(command[:2])} exited with code {done.returncode}\n"
            f"stdout tail:\n{done.stdout[-_TAIL:]}\nstderr tail:\n{done.stderr[-_TAIL:]}"
        )


def _reject_constant(name: str) -> object:
    raise ValueError(f"solver output holds {name}")


def _write_language(payload: Mapping[str, object], folder: Path) -> None:
    """Write the reference words, or the table of the tool under the name it expects."""
    table = payload.get("ngram_table")
    if isinstance(table, bytes):
        name = f"{_text(payload, 'lang')}-{_count(payload, 'ngram_order')}gram-nocs.gz"
        (folder / "stats").mkdir()
        (folder / "stats" / name).write_bytes(table)
    else:
        words = _text(payload, "corpus_text")
        (folder / "corpus.txt").write_text(words + "\n", encoding="utf-8")


def run_sa(payload: Mapping[str, object]) -> dict[str, object]:
    """Run one job in a temporary folder; return the echoed config, times and output.

    Raises:
        ValueError: The payload is malformed.
        RuntimeError: The solver failed or wrote an unusable output.
    """
    job_id, solver = _text(payload, "job_id"), _text(payload, "solver")
    config = _record(payload, "config")
    cipher_text = _text(payload, "cipher_text")
    started = time.time()
    with tempfile.TemporaryDirectory(prefix="sa-") as tmp:
        folder = Path(tmp)
        (folder / "cipher.txt").write_text(cipher_text + "\n", encoding="utf-8")
        _write_language(payload, folder)
        environment = solver_environment(solver)
        for command in _commands(payload, solver, folder):
            _run_checked(command, environment)
        text = (folder / "out.json").read_text(encoding="utf-8")
    raw: object = json.loads(text, parse_constant=_reject_constant)
    if not _is_record(raw):
        raise RuntimeError(f"{job_id}: {solver} wrote JSON that is not an object")
    problem = output_problem(raw, solver, frozenset(cipher_text.split()))
    if problem is not None:
        raise RuntimeError(f"{job_id}: unusable {solver} output: {problem}")
    return {
        "job_id": job_id,
        "config": config,
        "solver": solver,
        "started_at": started,
        "finished_at": time.time(),
        "raw_output": raw,
    }
