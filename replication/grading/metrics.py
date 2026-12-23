"""Shared grading metrics: character accuracy, Key %, weighted Key % and boundary F1.

File map:

- Predicted rows: ``SpanRow``, ``to_runs`` (solver lines back to graded runs).
- Readings: ``reading_of`` and ``entry_correct``.
- ``levenshtein`` and ``char_accuracy`` with symmetric removal of unvalued spans
  (``kept_rows``).
- ``key_scores``: Key % and the shared-gold weighted Key %.
- ``boundary_f1``: cut F1 with a deterministic 2,000-resample bootstrap.
- ``occurrence_counts``: exact-span element accuracy (Table C3).

Every solver is graded with the same gold and the same weights; nothing here reads a
prediction to build a weight.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import pairwise

import numpy as np
from attrs import frozen

from replication.grading.gold import GoldElement, GoldRun
from replication.grading.sources import normalize

__all__ = [
    "BOOTSTRAP_DRAWS",
    "BOOTSTRAP_SEED",
    "UNREAD",
    "BoundaryScore",
    "CharScore",
    "KeyScore",
    "Runs",
    "SpanRow",
    "boundary_f1",
    "char_accuracy",
    "entry_correct",
    "kept_rows",
    "key_scores",
    "levenshtein",
    "occurrence_counts",
    "reading_of",
    "to_runs",
]

type SpanRow = tuple[int, int, str, str | None, str]
type Runs = tuple[tuple[SpanRow, ...], ...]

UNREAD = ""
BOOTSTRAP_SEED = 20261220
BOOTSTRAP_DRAWS = 2000
_BLOCK_LETTERS = 50
_MIN_PASSAGES = 10
_NULL_ROLES = frozenset({"null", "break", "space"})


def to_runs(
    lines: Sequence[str], rows: Sequence[Sequence[SpanRow]], runs: Sequence[str], *, segmented: bool
) -> Runs:
    """Put the span rows of the solver lines on the graded runs.

    Unsegmented lines are 1,000-glyph pieces of the runs (fixed cuts space their tokens);
    segmented lines are the runs, and offsets become token offsets.

    Example:
        >>> rows = [[(0, 2, "12", "a", "letter")], [(0, 1, "3", None, "unread")]]
        >>> to_runs(["12", "3"], rows, ["123"], segmented=False)
        (((0, 2, '12', 'a', 'letter'), (2, 3, '3', None, 'unread')),)
    """
    if len(lines) != len(rows):
        raise ValueError("span rows and solver lines differ in number")
    if segmented:
        return tuple(
            _token_rows(line, line_rows) for line, line_rows in zip(lines, rows, strict=True)
        )
    out: list[list[SpanRow]] = [[] for _ in runs]
    bounds = np.cumsum([0, *map(len, runs)]).tolist()
    offset = 0
    for line, line_rows in zip(lines, rows, strict=True):
        for start, end, code, text, role in line_rows:
            r = int(np.searchsorted(bounds, offset + start, side="right")) - 1
            out[r].append((offset + start - bounds[r], offset + end - bounds[r], code, text, role))
        offset += len(line.replace(" ", ""))
    if offset != bounds[-1]:
        raise ValueError(f"solver lines hold {offset} glyphs; the graded runs hold {bounds[-1]}")
    return tuple(tuple(r) for r in out)


def _token_rows(line: str, rows: Sequence[SpanRow]) -> tuple[SpanRow, ...]:
    ends = np.cumsum([0, *map(len, line.split())]).tolist()
    index = {glyph: i for i, glyph in enumerate(ends)}
    return tuple((index[s], index[e], code, text, role) for s, e, code, text, role in rows)


def reading_of(row: SpanRow, language: str) -> str:
    """Return the graded reading of a predicted element; unread elements give ``UNREAD``.

    Example:
        >>> reading_of((0, 2, "12", "V", "letter"), "it")
        'u'
        >>> reading_of((0, 1, "3", None, "unread"), "it") == UNREAD
        True
    """
    text, role = row[3], row[4]
    if role in _NULL_ROLES:
        return ""
    if role == "letter" and text is not None:
        return normalize(text, language)
    return UNREAD


def entry_correct(
    accepted: tuple[str, ...], text: str | None, role: str | None, language: str
) -> bool:
    """Grade one key entry: a null entry accepts any null role; letters need a listed form.

    Example:
        >>> entry_correct((), "", "break", "fr"), entry_correct(("u",), "v", "letter", "it")
        (True, True)
        >>> entry_correct(("e",), None, None, "it")
        False
    """
    if not accepted:
        return role in _NULL_ROLES
    return role == "letter" and text is not None and normalize(text, language) in accepted


def levenshtein(a: str, b: str) -> int:
    """Return the edit distance of two strings (unit costs).

    Example:
        >>> levenshtein("kitten", "sitting"), levenshtein("", "ab")
        (3, 2)
    """
    if not a or not b:
        return len(a) + len(b)
    # One row of the distance table over ``b`` is two integers: bit i of ``up`` (``down``)
    # is set where the row rises (falls) by one at ``b[i]`` (Myers 1999, Hyyrö 2003).
    places: dict[str, int] = {}
    for i, ch in enumerate(b):
        places[ch] = places.get(ch, 0) | 1 << i
    full, last = (1 << len(b)) - 1, 1 << (len(b) - 1)
    up, down, distance = full, 0, len(b)
    for ch in a:
        same = places.get(ch, 0)
        level = (((same & up) + up) ^ up) | same | down  # equal to the diagonal cell
        rise, fall = down | (full & ~(level | up)), level & up
        distance += bool(rise & last) - bool(fall & last)
        rise, fall = rise << 1 | 1, fall << 1
        up, down = full & (fall | ~(level | rise)), full & level & rise
    return distance


@frozen
class CharScore:
    """Character accuracy and its counts."""

    accuracy: float
    edits: int
    length: int
    removed_gold_spans: int
    removed_pred_spans: int


def kept_rows(run: GoldRun, rows: Sequence[SpanRow]) -> tuple[SpanRow, ...]:
    """Drop each predicted element whose first glyph lies inside an unvalued gold span.

    Example:
        >>> pair = (GoldElement(0, 2, "12", "a", "letter"), GoldElement(2, 4, "34", "", "unvalued"))
        >>> rows = ((0, 2, "12", "a", "letter"), (2, 4, "34", "x", "letter"))
        >>> kept_rows(GoldRun("1234", pair, "a"), rows)
        ((0, 2, '12', 'a', 'letter'),)
    """
    spans = run.unvalued()
    return tuple(row for row in rows if not any(start <= row[0] < end for start, end in spans))


def char_accuracy(
    gold: Sequence[GoldRun], predicted: Runs, language: str, *, removal: bool = True
) -> CharScore:
    """Return ``100 * (1 - sum Lev / sum len(gold))`` over the runs.

    With ``removal``, each unvalued gold span drops, and so does each predicted element
    whose first glyph lies inside such a span.

    Example:
        >>> pair = (GoldElement(0, 2, "12", "a", "letter"), GoldElement(2, 4, "34", "", "unvalued"))
        >>> rows = ((0, 2, "12", "a", "letter"), (2, 4, "34", "x", "letter"))
        >>> char_accuracy([GoldRun("1234", pair, "a")], (rows,), "it")
        CharScore(accuracy=100.0, edits=0, length=1, removed_gold_spans=1, removed_pred_spans=1)
    """
    edits = length = gold_spans = pred_spans = 0
    for run, rows in zip(gold, predicted, strict=True):
        kept = kept_rows(run, rows) if removal else rows
        gold_spans += len(run.unvalued()) if removal else 0
        pred_spans += len(rows) - len(kept)
        edits += levenshtein("".join(reading_of(row, language) for row in kept), run.text)
        length += len(run.text)
    accuracy = 100.0 * (1.0 - edits / length) if length else 0.0
    return CharScore(accuracy, edits, length, gold_spans, pred_spans)


@frozen
class KeyScore:
    """Regular Key % and the shared-gold weighted Key %."""

    hits: int
    total: int
    accuracy: float
    weighted: float


def key_scores(
    key: Mapping[str, tuple[str, ...]],
    weights: Mapping[str, int],
    predicted: Mapping[str, tuple[str | None, str | None]],
    language: str,
) -> KeyScore:
    """Grade the frozen key entry by entry; a missing entry is wrong.

    Example:
        >>> key_scores({"1": ("a",), "2": ()}, {"1": 3, "2": 1}, {"1": ("a", "letter")}, "it")
        KeyScore(hits=1, total=2, accuracy=50.0, weighted=75.0)
    """
    right = {
        c
        for c, forms in key.items()
        if entry_correct(forms, *predicted.get(c, (None, None)), language)
    }
    total_weight = sum(weights.get(c, 0) for c in key)
    weighted = 100.0 * sum(weights.get(c, 0) for c in right) / total_weight if total_weight else 0.0
    return KeyScore(len(right), len(key), 100.0 * len(right) / len(key) if key else 0.0, weighted)


# === Boundary F1 ===


@frozen
class BoundaryScore:
    """Cut F1 with its bootstrap 95% interval (percent)."""

    f1: float
    low: float
    high: float
    units: int


def _cuts(run: GoldRun, rows: Sequence[SpanRow]) -> tuple[set[int], set[int]]:
    spans = run.unvalued()
    clear = {p for p in range(1, len(run.glyphs)) if not any(s < p < e for s, e in spans)}
    gold = {e.start for e in run.elements} & clear
    pred = {row[0] for row in rows} & clear
    return gold, pred


def _blocks(run: GoldRun) -> list[int]:
    bounds, letters = [0], 0
    for element in run.elements:
        letters += len(element.text)
        if letters >= _BLOCK_LETTERS and element.end < len(run.glyphs):
            bounds.append(element.end)
            letters = 0
    return [*bounds, len(run.glyphs)]


def _units(gold: Sequence[GoldRun], predicted: Runs) -> list[tuple[int, int, int]]:
    units: list[tuple[int, int, int]] = []
    blocks = len(gold) < _MIN_PASSAGES
    for run, rows in zip(gold, predicted, strict=True):
        cuts, guesses = _cuts(run, rows)
        bounds = _blocks(run) if blocks else [0, len(run.glyphs)]
        for lo, hi in pairwise(bounds):
            g = {p for p in cuts if lo <= p < hi}
            q = {p for p in guesses if lo <= p < hi}
            units.append((len(g & q), len(q), len(g)))
    return units


def _f1(tp: np.ndarray, pred: np.ndarray, gold: np.ndarray) -> np.ndarray:
    total = pred + gold
    return np.where(total > 0, 200.0 * tp / np.maximum(total, 1), 0.0)


def boundary_f1(gold: Sequence[GoldRun], predicted: Runs, archive_index: int) -> BoundaryScore:
    """Return the cut F1 of the predicted elements and a 2,000-resample bootstrap interval.

    The bootstrap resamples passages, or blocks of 50 gold letters when there are fewer
    than 10 passages. The seed is ``SeedSequence((20261220, archive_index))``.

    Example:
        >>> pair = (GoldElement(0, 2, "12", "a", "letter"), GoldElement(2, 4, "34", "b", "letter"))
        >>> run = GoldRun("1234", pair, "ab")
        >>> boundary_f1([run], (((0, 2, "12", "a", "letter"), (2, 4, "34", "b", "letter")),), 0).f1
        100.0
    """
    counts = np.array(_units(gold, predicted), dtype=np.int64).reshape(-1, 3)
    tp, pred, ref = counts.sum(axis=0)
    point = float(_f1(np.array(tp), np.array(pred), np.array(ref)))
    rng = np.random.default_rng(np.random.SeedSequence((BOOTSTRAP_SEED, archive_index)))
    picks = rng.integers(0, len(counts), size=(BOOTSTRAP_DRAWS, len(counts)))
    sums = counts[picks].sum(axis=1)
    draws = _f1(sums[:, 0], sums[:, 1], sums[:, 2])
    low, high = np.percentile(draws, [2.5, 97.5]).tolist()
    return BoundaryScore(point, float(low), float(high), len(counts))


def _element_correct(element: GoldElement, row: SpanRow, language: str) -> bool:
    if element.kind in ("null", "break"):
        return row[4] in _NULL_ROLES
    return reading_of(row, language) == element.text


def occurrence_counts(gold: Sequence[GoldRun], predicted: Runs, language: str) -> tuple[int, int]:
    """Count gold elements read right on exactly the same span, and the graded elements.

    Unvalued and punctuation elements are not graded.

    Example:
        >>> pair = (GoldElement(0, 1, "1", "a", "letter"), GoldElement(1, 2, "2", "", "null"))
        >>> run = GoldRun("12", pair, "a")
        >>> occurrence_counts([run], (((0, 1, "1", "a", "letter"), (1, 2, "2", "", "null")),), "it")
        (2, 2)
    """
    hits = total = 0
    for run, rows in zip(gold, predicted, strict=True):
        spans = {(row[0], row[1]): row for row in rows}
        for element in run.elements:
            if element.kind in ("unvalued", "punct"):
                continue
            total += 1
            row = spans.get((element.start, element.end))
            hits += row is not None and _element_correct(element, row, language)
    return hits, total
