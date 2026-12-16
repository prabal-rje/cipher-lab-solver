"""Stdlib-only execution worker for CrypTool 2 and CTTS inside minimal containers.

Uses zero third-party packages (no numpy/torch/sentencepiece) so it runs identically
inside Modal CPU Docker images built from ``Dockerfile.cryptool2`` and ``Dockerfile.ctts``
as well as locally when ``ct2-hsa`` or ``ctts-solve`` are installed on ``PATH``.

File map:
- Command builders: ``build_ct2_worker_commands``, ``build_ctts_worker_command``.
- Request executor: ``run_sa_request``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter
from typing import TypeGuard
from uuid import uuid4


def _is_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _req_str(req: Mapping[str, object], key: str, default: str = "") -> str:
    val = req.get(key, default)
    return str(val) if val is not None else default


def _req_int(req: Mapping[str, object], key: str, default: int) -> int:
    val = req.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    return int(val)


def _req_float(req: Mapping[str, object], key: str, default: float) -> float:
    val = req.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    return float(val)


def _req_bool(req: Mapping[str, object], key: str, default: bool = False) -> bool:
    val = req.get(key, default)
    return bool(val)


def build_ct2_worker_commands(
    request: Mapping[str, object],
    *,
    cipher_path: Path,
    corpus_path: Path,
    stats_dir: Path,
    out_json: Path,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Build ``ct2-hsa build-ngrams`` and ``ct2-hsa solve`` command tuples.

    Examples:
        >>> b, s = build_ct2_worker_commands(
        ...     {"lang": "en", "ngram_order": 5, "steps": 1000, "restarts": 2},
        ...     cipher_path=Path("/tmp/c.txt"),
        ...     corpus_path=Path("/tmp/r.txt"),
        ...     stats_dir=Path("/tmp/st"),
        ...     out_json=Path("/tmp/out.json"),
        ... )
        >>> b[:2], s[:2]
        (('ct2-hsa', 'build-ngrams'), ('ct2-hsa', 'solve'))
    """
    lang = _req_str(request, "lang", "en")
    alphabet = _req_str(request, "alphabet", "ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    ngram_order = _req_int(request, "ngram_order", 5)
    steps = _req_int(request, "steps", 500_000)
    restarts = _req_int(request, "restarts", 100)
    start_temp = _req_float(request, "start_temp", 15_000.0)
    key_dist = _req_str(request, "key_dist", "language")
    homophonicity = _req_int(request, "homophonicity", 2)
    use_nulls = _req_bool(request, "use_nulls", False)
    null_max = _req_int(request, "null_max", 2)
    keylength_factor = _req_float(request, "keylength_factor", 1.3)
    threads = _req_int(request, "threads", 4)
    use_spaces = _req_bool(request, "use_spaces", False)

    suffix = "-sp" if use_spaces else ""
    build_cmd: list[str] = [
        "ct2-hsa",
        "build-ngrams",
        "--corpus",
        str(corpus_path),
        "--out-dir",
        str(stats_dir),
        "--lang",
        lang,
        "--alphabet",
        alphabet,
        "--max-order",
        str(ngram_order),
    ]
    solve_cmd: list[str] = [
        "ct2-hsa",
        "solve",
        "--cipher",
        str(cipher_path),
        "--stats-dir",
        str(stats_dir),
        "--lang",
        lang,
        "--ngram-order",
        str(ngram_order),
        "--unigrams-json",
        str(stats_dir / f"{lang}-unigrams{suffix}.json"),
        "--steps",
        str(steps),
        "--restarts",
        str(restarts),
        "--start-temp",
        f"{start_temp:g}",
        "--key-dist",
        key_dist,
        "--homophonicity",
        str(homophonicity),
        "--null-max",
        str(null_max),
        "--keylength-factor",
        f"{keylength_factor:g}",
        "--threads",
        str(threads),
        "--out-json",
        str(out_json),
    ]
    if use_spaces:
        build_cmd.append("--use-spaces")
        solve_cmd.append("--use-spaces")
    if use_nulls:
        solve_cmd.append("--use-nulls")
    return tuple(build_cmd), tuple(solve_cmd)


def build_ctts_worker_command(
    request: Mapping[str, object],
    *,
    cipher_path: Path,
    corpus_path: Path,
    out_key: Path,
    out_json: Path,
) -> tuple[str, ...]:
    """Build the ``ctts-solve`` command tuple with structured ``--out-json``.

    Examples:
        >>> cmd = build_ctts_worker_command(
        ...     {"ngram_order": 5, "max_homophones": 7, "seconds": 10},
        ...     cipher_path=Path("/tmp/c.txt"),
        ...     corpus_path=Path("/tmp/r.txt"),
        ...     out_key=Path("/tmp/key.txt"),
        ...     out_json=Path("/tmp/out.json"),
        ... )
        >>> cmd[:3]
        ('ctts-solve', '--cipher', '/tmp/c.txt')
    """
    ngram_order = _req_int(request, "ngram_order", 5)
    max_homophones = _req_int(request, "max_homophones", 7)
    seconds = _req_int(request, "seconds", 60)
    threads = _req_int(request, "threads", 4)
    use_spaces = _req_bool(request, "use_spaces", False)
    cmd: list[str] = [
        "ctts-solve",
        "--cipher",
        str(cipher_path),
        "--corpus",
        str(corpus_path),
        "--ngram-order",
        str(ngram_order),
        "--max-homophones",
        str(max_homophones),
        "--seconds",
        str(seconds),
        "--threads",
        str(threads),
        "--out-key",
        str(out_key),
        "--out-json",
        str(out_json),
    ]
    if use_spaces:
        cmd.append("--keep-spaces")
    return tuple(cmd)


def _run_checked(cmd: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"External solver command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def _ctts_score(raw_obj: Mapping[str, object]) -> float | None:
    """Return finite numeric ``best_score`` from a CTTS output object, or ``None`` if invalid."""
    val = raw_obj.get("best_score")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _ctts_subrun_fingerprint(request: Mapping[str, object]) -> str:
    payload = {
        "solver": "ctts",
        "cipher_text": _req_str(request, "cipher_text"),
        "corpus_text": _req_str(request, "corpus_text"),
        "lang": _req_str(request, "lang"),
        "ngram_order": _req_int(request, "ngram_order", 5),
        "max_homophones": _req_int(request, "max_homophones", 7),
        "seconds": _req_int(request, "seconds", 60),
        "threads": _req_int(request, "threads", 4),
        "use_spaces": _req_bool(request, "use_spaces", False),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _has_usable_ctts_mapping(
    raw_obj: Mapping[str, object], cipher_tokens: frozenset[str]
) -> bool:
    raw_map = raw_obj.get("mapping")
    if not _is_obj_dict(raw_map):
        return False
    for tok, val in raw_map.items():
        if tok not in cipher_tokens:
            continue
        if isinstance(val, str) and (
            val == "#" or (len(val) == 1 and val.isascii() and val.isalpha())
        ):
            return True
    return False


def _finite_nonneg_elapsed(raw_obj: Mapping[str, object]) -> float | None:
    el_v = raw_obj.get("elapsed_seconds")
    if isinstance(el_v, (int, float)) and not isinstance(el_v, bool):
        f = float(el_v)
        return f if math.isfinite(f) and f >= 0.0 else None
    return None


def _is_valid_ctts_subrun(
    raw_obj: Mapping[str, object], cipher_tokens: frozenset[str]
) -> tuple[float, float] | None:
    sc = _ctts_score(raw_obj)
    el = _finite_nonneg_elapsed(raw_obj)
    if sc is None or el is None or not _has_usable_ctts_mapping(raw_obj, cipher_tokens):
        return None
    return sc, el


def _load_cached_ctts_subrun(
    cache_path: Path, expected_fp: str, cipher_tokens: frozenset[str]
) -> tuple[dict[str, object], float, float] | None:
    if not cache_path.is_file():
        return None
    try:
        env: object = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not _is_obj_dict(env) or env.get("fingerprint") != expected_fp:
        return None
    raw_obj = env.get("raw_output")
    if not _is_obj_dict(raw_obj):
        return None
    parsed = _is_valid_ctts_subrun(raw_obj, cipher_tokens)
    if parsed is None:
        return None
    return dict(raw_obj), parsed[0], parsed[1]


def _write_cached_ctts_subrun(
    cache_path: Path, fingerprint: str, raw_obj: Mapping[str, object]
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_name(f".{cache_path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    tmp.write_text(
        json.dumps(
            {"fingerprint": fingerprint, "raw_output": dict(raw_obj)},
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, cache_path)


def _execute_one_ctts_subrun(
    request: Mapping[str, object],
    *,
    work: Path,
    cipher_path: Path,
    corpus_path: Path,
    run_id: str,
    idx: int,
    cache_dir: Path | None,
    fingerprint: str,
    cipher_tokens: frozenset[str],
) -> tuple[dict[str, object], float | None, float | None]:
    cache_path = None if cache_dir is None else (cache_dir / f"run_{idx}.json")
    if cache_path is not None:
        cached = _load_cached_ctts_subrun(cache_path, fingerprint, cipher_tokens)
        if cached is not None:
            return cached
    out_key = work / f"key_{idx}.txt"
    out_json = work / f"out_{idx}.json"
    cmd = build_ctts_worker_command(
        request,
        cipher_path=cipher_path,
        corpus_path=corpus_path,
        out_key=out_key,
        out_json=out_json,
    )
    _run_checked(cmd)
    raw_obj: object = json.loads(out_json.read_text(encoding="utf-8"))
    if not _is_obj_dict(raw_obj):
        raise RuntimeError(f"Solver 'ctts' wrote non-object JSON for {run_id} (run {idx})")
    parsed = _is_valid_ctts_subrun(raw_obj, cipher_tokens)
    if parsed is not None:
        if cache_path is not None:
            _write_cached_ctts_subrun(cache_path, fingerprint, raw_obj)
        return raw_obj, parsed[0], parsed[1]
    return raw_obj, None, None


def _run_ctts_multi(
    request: Mapping[str, object],
    *,
    work: Path,
    cipher_path: Path,
    corpus_path: Path,
    run_id: str,
) -> dict[str, object]:
    """Run ``runs`` independent stochastic timed CTTS executions, keeping highest finite score.

    CTTS carries no native RNG seed, so multi-run executions are stochastic wall-clock draws.
    Every subrun must emit a finite ``best_score``, usable ``mapping``, and finite non-negative
    ``elapsed_seconds``. Valid subruns persist atomically when ``subrun_cache_dir`` is set; if
    any subrun fails validation, valid subruns remain cached and this function raises so a retry
    reruns only the missing or invalid subrun(s).
    """
    runs = max(1, _req_int(request, "runs", 1))
    raw_cdir = request.get("subrun_cache_dir")
    cache_dir = Path(raw_cdir) if isinstance(raw_cdir, str) and raw_cdir else None
    fp = _ctts_subrun_fingerprint(request) if cache_dir is not None else ""
    cipher_tokens = frozenset(_req_str(request, "cipher_text").split())
    best_obj: dict[str, object] | None = None
    best_sc: float | None = None
    scores: list[float] = []
    invalid_runs: list[int] = []
    best_idx = -1
    total_elapsed = 0.0
    for idx in range(runs):
        raw_obj, sc, el = _execute_one_ctts_subrun(
            request,
            work=work,
            cipher_path=cipher_path,
            corpus_path=corpus_path,
            run_id=run_id,
            idx=idx,
            cache_dir=cache_dir,
            fingerprint=fp,
            cipher_tokens=cipher_tokens,
        )
        if sc is None or el is None:
            invalid_runs.append(idx)
            continue
        total_elapsed += el
        scores.append(round(sc, 6))
        if best_sc is None or sc > best_sc:
            best_obj = raw_obj
            best_sc = sc
            best_idx = idx
    if invalid_runs or best_obj is None or best_sc is None or best_idx < 0:
        raise RuntimeError(
            f"Solver 'ctts' produced invalid/unscored output on subrun(s) {invalid_runs} "
            f"out of {runs} for {run_id}; valid subruns retained in cache"
        )
    if runs > 1:
        best_obj["multi_run_count"] = runs
        best_obj["multi_run_scores"] = scores
        best_obj["multi_run_selected"] = best_idx
        best_obj["selected_run_elapsed_seconds"] = best_obj.get("elapsed_seconds")
        best_obj["elapsed_seconds"] = round(total_elapsed, 3)
    return best_obj


def run_sa_request(request: Mapping[str, object]) -> dict[str, object]:
    """Execute one CrypTool 2 or CTTS request in a temporary directory and return raw JSON.

    Examples:
        >>> callable(run_sa_request)
        True
    """
    run_id = _req_str(request, "run_id")
    solver = _req_str(request, "solver")
    cipher_text = _req_str(request, "cipher_text")
    corpus_text = _req_str(request, "corpus_text")
    t0 = perf_counter()
    with tempfile.TemporaryDirectory(prefix="sa_worker_") as td:
        work = Path(td)
        cipher_path = work / "cipher.txt"
        corpus_path = work / "corpus.txt"
        out_json = work / "out.json"
        cipher_path.write_text(cipher_text + "\n", encoding="utf-8")
        corpus_path.write_text(corpus_text + "\n", encoding="utf-8")
        if solver == "ct2":
            stats_dir = work / "stats"
            stats_dir.mkdir(parents=True, exist_ok=True)
            build_cmd, solve_cmd = build_ct2_worker_commands(
                request,
                cipher_path=cipher_path,
                corpus_path=corpus_path,
                stats_dir=stats_dir,
                out_json=out_json,
            )
            _run_checked(build_cmd)
            _run_checked(solve_cmd)
            raw_obj: object = json.loads(out_json.read_text(encoding="utf-8"))
            if not _is_obj_dict(raw_obj):
                raise RuntimeError(f"Solver {solver!r} wrote non-object JSON for {run_id}")
        elif solver == "ctts":
            raw_obj = _run_ctts_multi(
                request,
                work=work,
                cipher_path=cipher_path,
                corpus_path=corpus_path,
                run_id=run_id,
            )
        else:
            raise ValueError(f"Unsupported SA solver: {solver!r}")
    wall_s = perf_counter() - t0
    return {
        "run_id": run_id,
        "solver": solver,
        "worker_wall_seconds": round(wall_s, 3),
        "raw_output": raw_obj,
    }
