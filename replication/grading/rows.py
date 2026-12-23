"""Grade one job output: the rows of ``graded/rows.jsonl``.

File map:

- ``Graded``: the gold, the clean text and the archive index of one archive.
- Output fields: ``predicted_key`` and ``span_lists``.
- ``job_runs``: the gold runs of one job (moved onto the corrupted text for noise jobs).
- ``grade_fields``: every metric of one decoded parameter point.
- ``job_row``: the row of one fitting job.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from attrs import frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.archives import CipherText
from benchmarks.paper_suite.data.cuts import ctts_letter_capacities
from benchmarks.paper_suite.data.noise import HELDOUT_SUBSTREAM, corrupt_offsets, symbols_of
from benchmarks.paper_suite.prepare import source_text
from benchmarks.paper_suite.spec import Solver
from replication.grading.ceilings import ceiling
from replication.grading.gold import GoldArchive, GoldRun, shifted
from replication.grading.metrics import (
    SpanRow,
    boundary_f1,
    char_accuracy,
    key_scores,
    occurrence_counts,
    to_runs,
)
from replication.grading.sources import normalize

__all__ = [
    "CONFIG_FIELDS",
    "Graded",
    "grade_fields",
    "job_row",
    "job_runs",
    "predicted_key",
    "span_lists",
]

CONFIG_FIELDS = (
    "block",
    "archive",
    "solver",
    "cut",
    "effective_cut",
    "corpus",
    "noise_pct",
    "seed",
    "ablation",
    "kp",
    "lm_order",
    "ngram_order",
    "shuffle",
)


@frozen
class Graded:
    """Gold, clean ciphertext and Table B2 index of one graded archive."""

    gold: GoldArchive
    text: CipherText
    index: int


def predicted_key(output: Mapping[str, object]) -> dict[str, tuple[str | None, str | None]]:
    """Return the frozen key as ``code -> (text, role)``.

    Example:
        >>> predicted_key({"frozen_key": {"12": {"text": "a", "role": "letter"}}})
        {'12': ('a', 'letter')}
    """
    key = store.as_record(output.get("frozen_key"))
    out: dict[str, tuple[str | None, str | None]] = {}
    for code, raw in key.items():
        entry = store.as_record(raw)
        text, role = entry.get("text"), entry.get("role")
        out[code] = (
            text if isinstance(text, str) else None,
            role if isinstance(role, str) else None,
        )
    return out


def _row(raw: object) -> SpanRow:
    items = store.as_list(raw)
    start, end, code, text, role = items
    if not (
        isinstance(start, int)
        and isinstance(end, int)
        and isinstance(code, str)
        and isinstance(role, str)
    ):
        raise ValueError(f"malformed span row {items!r}")
    return start, end, code, text if isinstance(text, str) else None, role


def span_lists(value: object) -> list[list[SpanRow]]:
    """Parse the span rows of each solver line.

    Example:
        >>> span_lists([[[0, 2, "12", "a", "letter"]]])
        [[(0, 2, '12', 'a', 'letter')]]
    """
    return [[_row(row) for row in store.as_list(line)] for line in store.as_list(value)]


def job_runs(graded: Graded, noise_pct: int, seed: int) -> tuple[GoldRun, ...]:
    """Return the gold runs of a job; noise moves them onto the corrupted text."""
    gold, text = graded.gold, graded.text
    if not noise_pct:
        return gold.runs
    seen = source_text(text, noise_pct, seed, False)
    fit = gold.split == "fit"
    clean, noisy = (text.fit, seen.fit) if fit else (text.heldout, seen.heldout)
    alphabet = symbols_of(text.fit, segmented=text.segmented)
    substream = None if fit else HELDOUT_SUBSTREAM
    offsets = corrupt_offsets(
        clean, alphabet, noise_pct, seed, segmented=text.segmented, substream=substream
    )
    return shifted(gold.runs, noisy, offsets, segmented=text.segmented)


def grade_fields(
    graded: Graded, runs: Sequence[GoldRun], lines: Sequence[str], output: Mapping[str, object]
) -> dict[str, object]:
    """Grade the key and the graded-part spans of one decoded parameter point."""
    gold = graded.gold
    spans = span_lists(output.get("train_spans" if gold.split == "fit" else "eval_spans"))
    predicted = to_runs(lines, spans, [run.glyphs for run in runs], segmented=gold.segmented)
    char = char_accuracy(runs, predicted, gold.language, removal=not gold.segmented)
    key = key_scores(gold.key, gold.weights, predicted_key(output), gold.language)
    hits, total = occurrence_counts(runs, predicted, gold.language)
    fields: dict[str, object] = {
        "char_accuracy": char.accuracy,
        "char_edits": char.edits,
        "char_length": char.length,
        "removed_gold_spans": char.removed_gold_spans,
        "removed_pred_spans": char.removed_pred_spans,
        "key_accuracy": key.accuracy,
        "key_hits": key.hits,
        "key_total": key.total,
        "weighted_key": key.weighted,
        "occurrence_hits": hits,
        "occurrence_total": total,
    }
    if not gold.segmented:
        bound = boundary_f1(runs, predicted, graded.index)
        fields.update(boundary_f1=bound.f1, boundary_low=bound.low, boundary_high=bound.high)
    return fields


def _caps(words: Sequence[str], language: str) -> dict[str, int]:
    caps: dict[str, int] = {}
    for letter, slots in ctts_letter_capacities(words, max_homophones=7).items():
        folded = normalize(letter, language)
        caps[folded] = caps.get(folded, 0) + slots
    return caps


def _ceiling_fields(
    graded: Graded,
    runs: Sequence[GoldRun],
    cipher: Mapping[str, object],
    output: Mapping[str, object],
    words: Sequence[str],
    solver: Solver,
) -> dict[str, object]:
    gold = graded.gold
    lines = store.lines_field(cipher, "fit" if gold.split == "fit" else "eval")
    spans = span_lists(output.get("train_spans" if gold.split == "fit" else "eval_spans"))
    predicted = to_runs(lines, spans, [run.glyphs for run in runs], segmented=gold.segmented)
    vocabulary = frozenset(t for line in store.lines_field(cipher, "fit") for t in line.split())
    caps = _caps(words, gold.language) if solver == Solver.CTTS else None
    hits, best, total = ceiling(
        runs, predicted, gold.language, nulls=solver == Solver.CT2, caps=caps, vocabulary=vocabulary
    )
    return {"ceiling_hits": best, "ceiling_total": total, "ceiling_actual_hits": hits}


def _words(run_dir: Path, request: Mapping[str, object]) -> tuple[str, ...]:
    inputs = store.as_record(request.get("inputs"))
    corpus = store.as_record(store.read_json(run_dir / store.text_field(inputs, "corpus")))
    return tuple(word for work in store.works_field(corpus, "works") for word in work)


def _timing(output: Mapping[str, object]) -> dict[str, object]:
    names = ("fit_seconds", "total_seconds", "selected_start", "eligible_count", "mode", "device")
    out: dict[str, object] = {name: output[name] for name in names if name in output}
    starts = [store.as_record(s) for s in store.as_list(output.get("starts", []))]
    chosen = [s for s in starts if s.get("index") == output.get("selected_start")]
    if chosen:
        out.update(lower_bound=chosen[0].get("lower_bound"), val_bpg=chosen[0].get("val_bpg"))
    if "true_key" in output:
        out["true_key"] = store.as_record(output["true_key"])
    return out


def job_row(
    run_dir: Path,
    request: Mapping[str, object],
    output: Mapping[str, object],
    graded: Graded | None,
) -> dict[str, object]:
    """Return the graded row of one fitting job (effort 100: the job's own selection)."""
    config = store.as_record(request.get("config"))
    row: dict[str, object] = {
        "job_id": store.text_field(request, "job_id"),
        "kind": store.text_field(request, "kind"),
        "effort": 100,
    }
    row.update({name: config[name] for name in CONFIG_FIELDS if name in config})
    row.update(_timing(output))
    if graded is None:
        return row
    inputs = store.as_record(request.get("inputs"))
    cipher = store.as_record(store.read_json(run_dir / store.text_field(inputs, "cipher")))
    runs = job_runs(graded, store.int_field(config, "noise_pct"), store.int_field(config, "seed"))
    lines = store.lines_field(cipher, "fit" if graded.gold.split == "fit" else "eval")
    row.update(grade_fields(graded, runs, lines, output))
    solver = Solver(store.text_field(config, "solver"))
    if row["kind"] == "sa":
        words = _words(run_dir, request) if solver == Solver.CTTS else ()
        row.update(_ceiling_fields(graded, runs, cipher, output, words, solver))
    return row
