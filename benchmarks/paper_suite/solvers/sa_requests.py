"""Payloads and output records of the simulated-annealing baselines (CTTS, CrypTool 2).

The solver sees opaque token IDs only (``T0000``, ``T0001``, ... over the sorted
fitting token types) and the reference words, or the n-gram table that CrypTool 2 ships;
it never sees the evaluation text. The output record maps the solver key back to the
original tokens and reads the fitting and evaluation text with it, in the span format of
the EM arms. An unseen token, or a token that the solver left without a letter, reads as
unread.

File map:

- ``CT2_SETTINGS`` and ``CTTS_SETTINGS``: the settings of the paper's runs.
- ``opaque_tokens``: token IDs and the encoded fitting text.
- ``sa_payload``: the worker payload of one request record.
- ``solver_key``: the solver mapping as readings of the original tokens.
- ``sa_output``: the output record of one finished job.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.text import Lines
from benchmarks.paper_suite.solvers.em_problem import key_json, span_rows
from benchmarks.paper_suite.solvers.lattice import visible
from benchmarks.paper_suite.solvers.lattice.visible import Reading
from benchmarks.paper_suite.spec import Corpus, Solver

__all__ = [
    "CT2_SETTINGS",
    "CTTS_SETTINGS",
    "opaque_tokens",
    "sa_output",
    "sa_payload",
    "solver_key",
]

# CrypTool 2: 100 restarts of 500,000 steps, nulls allowed, 4 threads.
CT2_SETTINGS: Final = MappingProxyType(
    {
        "steps": 500_000,
        "restarts": 100,
        "start_temp": 15_000.0,
        "key_dist": "language",
        "homophonicity": 2,
        "use_nulls": True,
        "null_max": 26,
        "keylength_factor": 1.3,
        "threads": 4,
    }
)
# CTTS: one 300 s run with 3 threads and at most 7 homophones per letter.
CTTS_SETTINGS: Final = MappingProxyType({"max_homophones": 7, "seconds": 300, "threads": 3})

_ORDERS: Final = MappingProxyType({Solver.CTTS: range(3, 7), Solver.CT2: range(3, 6)})
_LANG: Final = MappingProxyType(
    {
        Corpus.IT: "it",
        Corpus.IT_VENETIAN: "it",
        Corpus.FR: "fr",
        Corpus.EN: "en",
        Corpus.LA: "la",
        Corpus.DE: "de",
    }
)
_REPORT_FIELDS = (
    "solver",
    "ngram_order",
    "alphabet",
    "use_nulls",
    "null_max",
    "key_dist",
    "homophonicity",
    "letter_limits",
    "max_homophones",
    "seconds",
    "steps_per_restart",
    "restarts",
    "start_temperature",
    "threads",
    "requested_threads",
    "effective_threads",
    "available_processors",
    "elapsed_seconds",
    "steps_per_second",
    "updates",
    "best_cost",
    "best_restart",
    "best_score",
    "cipher_length",
    "distinct_symbols",
    "keylength",
)


def opaque_tokens(fit: Lines) -> tuple[str, dict[str, str]]:
    """Return the encoded fitting text and the map from token ID to original token.

    IDs number the sorted token types. Empty lines are dropped.

    Example:
        >>> opaque_tokens(("12 07", "", "07"))
        ('T0001 T0000\\nT0000', {'T0000': '07', 'T0001': '12'})
    """
    types = sorted({token for line in fit for token in line.split()})
    ids = {token: f"T{i:04d}" for i, token in enumerate(types)}
    lines = (" ".join(ids[token] for token in line.split()) for line in fit)
    return "\n".join(line for line in lines if line), {i: token for token, i in ids.items()}


def _settings(solver: Solver) -> Mapping[str, object]:
    match solver:
        case Solver.CT2:
            return CT2_SETTINGS
        case Solver.CTTS:
            return CTTS_SETTINGS
        case _:
            raise ValueError(f"{solver} is not an annealing baseline")


def _cipher(run_dir: Path, record: Mapping[str, object]) -> dict[str, object]:
    inputs = store.as_record(record.get("inputs"))
    cipher = store.as_record(store.read_json(run_dir / store.text_field(inputs, "cipher")))
    if not store.bool_field(cipher, "fixed"):
        raise ValueError(f"{store.text_field(record, 'job_id')}: a baseline needs a fixed cut")
    return cipher


def _language(run_dir: Path, inputs: Mapping[str, object]) -> dict[str, object]:
    """Return the reference words of a request, or its CrypTool 2 table."""
    if "ngrams" in inputs:
        return {"ngram_table": (run_dir / store.text_field(inputs, "ngrams")).read_bytes()}
    corpus = store.as_record(store.read_json(run_dir / store.text_field(inputs, "corpus")))
    words = (word for work in store.works_field(corpus, "works") for word in work)
    return {"corpus_text": " ".join(words)}


def sa_payload(run_dir: Path, record: Mapping[str, object]) -> dict[str, object]:
    """Return the self-contained worker payload of one baseline request record.

    Raises:
        ValueError: The solver is not a baseline, its LM order is not supported, or
            the cut is not fixed.
    """
    config = store.as_record(record.get("config"))
    solver = Solver(store.text_field(config, "solver"))
    settings = _settings(solver)
    order = store.int_field(config, "ngram_order")
    if order not in _ORDERS[solver]:
        raise ValueError(f"{solver} has no {order}-gram model")
    return {
        "job_id": store.text_field(record, "job_id"),
        "config": config,
        "solver": str(solver),
        "lang": _LANG[Corpus(store.text_field(config, "corpus"))],
        "ngram_order": order,
        "cipher_text": opaque_tokens(store.lines_field(_cipher(run_dir, record), "fit"))[0],
        **_language(run_dir, store.as_record(record.get("inputs"))),
        "settings": dict(settings),
    }


def solver_key(mapping: Mapping[str, object], ids: Mapping[str, str]) -> dict[str, Reading]:
    """Return the solver mapping as readings of the original tokens.

    ``#`` reads as a null and one letter as that letter in lowercase (the German table of
    CrypTool 2 also has umlauts). A token with any other value, or with no value, gets no
    entry and reads as unread.

    Example:
        >>> ids = {"T0000": "12", "T0001": "07", "T0002": "33"}
        >>> key = solver_key({"T0000": "E", "T0001": "#", "T0002": "?"}, ids)
        >>> {token: (r.text, r.role) for token, r in sorted(key.items())}
        {'07': ('', 'null'), '12': ('e', 'letter')}
    """
    key: dict[str, Reading] = {}
    for token_id, token in ids.items():
        value = mapping.get(token_id)
        if value == "#":
            key[token] = Reading("", "null")
        elif isinstance(value, str) and len(value) == 1 and value.isalpha():
            key[token] = Reading(value.lower(), "letter")
    return key


def _read(lines: Lines, key: Mapping[str, Reading]) -> tuple[visible.Passage, ...]:
    return tuple(visible.fixed(line.split(), key) for line in lines)


def sa_output(
    run_dir: Path, record: Mapping[str, object], result: Mapping[str, object]
) -> dict[str, object]:
    """Return the output record of one finished baseline job.

    The record echoes the config, keeps the report fields of the solver, and holds the
    key, the fitting token counts and the glyph spans of both texts, as for the EM arms.

    Raises:
        ValueError: The worker result belongs to another job or echoes another config.
    """
    job_id = store.text_field(record, "job_id")
    config = store.as_record(record.get("config"))
    if result.get("job_id") != job_id or result.get("config") != config:
        raise ValueError(f"{job_id}: the worker result echoes another job or config")
    cipher = _cipher(run_dir, record)
    fit, evaluated = store.lines_field(cipher, "fit"), store.lines_field(cipher, "eval")
    raw = store.as_record(result.get("raw_output"))
    key = solver_key(store.as_record(raw.get("mapping")), opaque_tokens(fit)[1])
    train = _read(fit, key)
    counts = Counter(e.code for path in train for e in path if e.reading.text is not None)
    started = store.float_field(result, "started_at")
    finished = store.float_field(result, "finished_at")
    return {
        "job_id": job_id,
        "status": "complete",
        "worker_revision": store.WORKER_REVISION,
        "config": config,
        "started_at": started,
        "finished_at": finished,
        "total_seconds": round(finished - started, 3),
        "solver_report": {field: raw[field] for field in _REPORT_FIELDS if field in raw},
        "frozen_key": key_json(tuple(sorted(key.items()))),
        "train_code_counts": dict(sorted(counts.items())),
        "train_spans": span_rows(fit, train, fixed=True),
        "eval_spans": span_rows(evaluated, _read(evaluated, key), fixed=True),
    }
