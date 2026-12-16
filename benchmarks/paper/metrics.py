"""Exact pure-function benchmark grading metrics without evaluator leakage.

Implements the frozen grading contract for Section 4 and Section 5:
- Exact occurrence accuracy with nonempty/null strata and null precision/recall.
- Internal raw-glyph boundary precision, recall, and F1 (excluding ends and forced cuts).
- Character error rate (CER) preserving one unmatchable sentinel per unread prediction.
- Type and gold-frequency token-weighted key accuracy from a frozen training-decode map.
- Separate nonempty and empty cross-start consensus precision and coverage.

File map:
- Typed records: ``OccurrenceSpan``, metric records, ``GradeReport``.
- Path conversion & key freezing: ``spans_from_paths``, ``freeze_training_code_map``.
- Exact graders: ``grade_occurrences``, ``grade_boundaries``, ``grade_cer``, ``grade_key_map``,
  ``grade_consensus_pins``, ``grade_solution_paths``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Final

from attrs import define

from cipher_methods.fast_gpu.ngram import BoundaryMode

# === Constants and typed records ===

UNREAD_SENTINEL: Final[str] = "\ue000"
_UNREAD_SENTINEL: Final[str] = UNREAD_SENTINEL


@define(frozen=True, slots=True)
class OccurrenceSpan:
    """One cipher occurrence positioned in raw-glyph document coordinates.

    Examples:
        >>> OccurrenceSpan(0, 0, 2, "ab", "e").is_null
        False
        >>> OccurrenceSpan(0, 2, 4, "zz", "").is_null
        True
    """

    document: int
    start: int
    end: int
    code: str
    reading: str

    @property
    def is_null(self) -> bool:
        """Whether this occurrence carries an empty (null) reading."""
        return self.reading == ""


@define(frozen=True, slots=True)
class OccurrenceMetrics:
    """Exact occurrence accuracy across all, nonempty, and null gold events."""

    exact_accuracy: float
    matched: int
    gold_total: int
    predicted_total: int
    nonempty_accuracy: float | None
    nonempty_matched: int
    nonempty_gold: int
    null_accuracy: float | None
    null_matched: int
    null_gold: int
    null_precision: float | None
    null_recall: float | None
    predicted_null_share: float
    gold_null_share: float


@define(frozen=True, slots=True)
class BoundaryMetrics:
    """Internal raw-glyph cut precision, recall, and F1."""

    precision: float | None
    recall: float | None
    f1: float | None
    matched: int
    gold_total: int
    predicted_total: int
    applicable: bool


@define(frozen=True, slots=True)
class CerMetrics:
    """Document-summed character error rate preserving unread tokens as errors."""

    cer: float | None
    edit_errors: int
    gold_chars: int
    unread_predictions: int


@define(frozen=True, slots=True)
class KeyMetrics:
    """Type and gold-frequency token-weighted key accuracy on monosemous test codes."""

    type_accuracy: float | None
    token_weighted_accuracy: float | None
    gradable_types: int
    matched_types: int
    gradable_tokens: int
    matched_tokens: int
    ambiguous_gold_types: int
    unmapped_gold_types: int
    gold_type_coverage: float


@define(frozen=True, slots=True)
class ConsensusCalibration:
    """Precision and coverage of cross-start consensus pins split by nonempty vs empty."""

    nonempty_count: int
    nonempty_precision: float | None
    nonempty_coverage: float
    empty_count: int
    empty_precision: float | None
    empty_coverage: float
    eligible_types: int


@define(frozen=True, slots=True)
class GradeReport:
    """Unified benchmark grading summary for one decoded prediction set."""

    occurrence: OccurrenceMetrics
    boundary: BoundaryMetrics
    cer: CerMetrics
    key: KeyMetrics
    consensus: ConsensusCalibration | None = None


# === Path conversion and training-map freezing ===


def _spans_from_hidden_doc(
    doc_id: int, path: Sequence[tuple[str, str]]
) -> list[OccurrenceSpan]:
    pos = 0
    out: list[OccurrenceSpan] = []
    for code, reading in path:
        end = pos + len(code)
        out.append(OccurrenceSpan(doc_id, pos, end, code, reading))
        pos = end
    return out


def _spans_from_code_doc(
    doc_id: int,
    path: Sequence[tuple[str, str]],
    offsets: Sequence[tuple[int, int]] | None,
) -> list[OccurrenceSpan]:
    if offsets is not None:
        if len(offsets) != len(path):
            raise ValueError(
                f"Document {doc_id}: token offset count {len(offsets)} != path length {len(path)}"
            )
        return [
            OccurrenceSpan(doc_id, start, end, code, reading)
            for (code, reading), (start, end) in zip(path, offsets, strict=True)
        ]
    return _spans_from_hidden_doc(doc_id, path)


def spans_from_paths(
    paths: Sequence[Sequence[tuple[str, str]]],
    *,
    boundaries: BoundaryMode = "hidden",
    token_offsets: Sequence[Sequence[tuple[int, int]]] | None = None,
) -> tuple[OccurrenceSpan, ...]:
    """Convert solver ``(code, reading)`` paths into raw-glyph ``OccurrenceSpan`` tuples.

    Args:
        paths: Per-document sequences of ``(code, reading)`` pairs.
        boundaries: Boundary mode used by the solver (``"hidden"``, ``"codes"``, or ``"words"``).
        token_offsets: Optional per-document ``(raw_start, raw_end)`` coordinates for each token
            when ``boundaries == "codes"``.

    Returns:
        Ordered tuple of ``OccurrenceSpan`` records in raw-glyph coordinates.

    Examples:
        >>> spans = spans_from_paths([[("ab", "e"), ("c", "")]])
        >>> [(s.start, s.end, s.reading) for s in spans]
        [(0, 2, 'e'), (2, 3, '')]
    """
    if token_offsets is not None and len(token_offsets) != len(paths):
        raise ValueError(
            f"token_offsets has {len(token_offsets)} docs, expected {len(paths)}"
        )
    out: list[OccurrenceSpan] = []
    for doc_id, path in enumerate(paths):
        if boundaries == "codes":
            doc_off = None if token_offsets is None else token_offsets[doc_id]
            out.extend(_spans_from_code_doc(doc_id, path, doc_off))
        else:
            out.extend(_spans_from_hidden_doc(doc_id, path))
    return tuple(out)


def freeze_training_code_map(
    train_paths: Sequence[Sequence[tuple[str, str]]],
) -> dict[str, str]:
    """Freeze a deterministic single-valued type map strictly from training Viterbi decodes.

    Args:
        train_paths: Decoded ``(code, reading)`` paths over the training ciphertext only.

    Returns:
        Sorted mapping ``{code: majority_reading}`` (ties broken lexicographically).

    Examples:
        >>> freeze_training_code_map([[("x", "a"), ("x", "a"), ("y", "")]])
        {'x': 'a', 'y': ''}
    """
    tally: dict[str, Counter[str]] = {}
    for path in train_paths:
        for code, reading in path:
            tally.setdefault(code, Counter())[reading] += 1
    frozen: dict[str, str] = {}
    for code in sorted(tally):
        counts = tally[code]
        best_unit = min(counts, key=lambda u: (-counts[u], u))
        frozen[code] = best_unit
    return frozen


# === Exact occurrence and boundary graders ===


def _safe_ratio(num: int, den: int) -> float | None:
    return None if den == 0 else float(num) / float(den)


def grade_occurrences(
    gold: Sequence[OccurrenceSpan],
    predicted: Sequence[OccurrenceSpan],
) -> OccurrenceMetrics:
    """Compute exact occurrence accuracy across all, nonempty, and null gold occurrences.

    An occurrence matches iff ``(document, start, end, reading)`` equals a gold tuple.

    Args:
        gold: Gold occurrence spans in raw-glyph coordinates.
        predicted: Predicted occurrence spans in the same coordinates.

    Returns:
        ``OccurrenceMetrics`` with overall, nonempty, and null strata plus null P/R.

    Examples:
        >>> g = [OccurrenceSpan(0, 0, 2, "ab", "e"), OccurrenceSpan(0, 2, 4, "zz", "")]
        >>> m = grade_occurrences(g, g)
        >>> m.exact_accuracy, m.null_precision, m.null_recall
        (1.0, 1.0, 1.0)
    """
    gold_set = {(s.document, s.start, s.end, s.reading) for s in gold}
    pred_set = {(s.document, s.start, s.end, s.reading) for s in predicted}
    matched_all = len(gold_set & pred_set)

    gold_ne = {t for t in gold_set if t[3] != ""}
    gold_nu = {t for t in gold_set if t[3] == ""}
    pred_nu = {t for t in pred_set if t[3] == ""}

    ne_matched = len(gold_ne & pred_set)
    nu_matched = len(gold_nu & pred_nu)
    g_tot = len(gold_set)
    p_tot = len(pred_set)

    return OccurrenceMetrics(
        exact_accuracy=1.0 if g_tot == 0 else float(matched_all) / float(g_tot),
        matched=matched_all,
        gold_total=g_tot,
        predicted_total=p_tot,
        nonempty_accuracy=_safe_ratio(ne_matched, len(gold_ne)),
        nonempty_matched=ne_matched,
        nonempty_gold=len(gold_ne),
        null_accuracy=_safe_ratio(nu_matched, len(gold_nu)),
        null_matched=nu_matched,
        null_gold=len(gold_nu),
        null_precision=_safe_ratio(nu_matched, len(pred_nu)),
        null_recall=_safe_ratio(nu_matched, len(gold_nu)),
        predicted_null_share=0.0 if p_tot == 0 else float(len(pred_nu)) / float(p_tot),
        gold_null_share=0.0 if g_tot == 0 else float(len(gold_nu)) / float(g_tot),
    )


def _internal_cuts(
    spans: Sequence[OccurrenceSpan],
    doc_lengths: Mapping[int, int],
    forced_cuts: frozenset[tuple[int, int]],
) -> set[tuple[int, int]]:
    return {
        (s.document, s.end)
        for s in spans
        if 0 < s.end < doc_lengths.get(s.document, 0)
        and (s.document, s.end) not in forced_cuts
    }


def grade_boundaries(
    gold: Sequence[OccurrenceSpan],
    predicted: Sequence[OccurrenceSpan],
    *,
    doc_lengths: Mapping[int, int],
    forced_cuts: frozenset[tuple[int, int]] = frozenset(),
    applicable: bool = True,
) -> BoundaryMetrics:
    """Compute precision, recall, and F1 over internal raw-glyph boundaries.

    Excludes document ends and any externally supplied ``forced_cuts``.

    Args:
        gold: Gold occurrence spans in raw-glyph coordinates.
        predicted: Predicted occurrence spans in raw-glyph coordinates.
        doc_lengths: Mapping ``{document_id: raw_glyph_length}``.
        forced_cuts: Optional externally supplied ``(document_id, offset)`` cuts to exclude.
        applicable: Set False when boundaries are given directly to the solver.

    Returns:
        ``BoundaryMetrics`` with precision, recall, F1, and raw counts.

    Examples:
        >>> g = [OccurrenceSpan(0, 0, 2, "ab", "e"), OccurrenceSpan(0, 2, 4, "cd", "t")]
        >>> grade_boundaries(g, g, doc_lengths={0: 4}).f1
        1.0
    """
    if not applicable:
        return BoundaryMetrics(None, None, None, 0, 0, 0, False)
    g_cuts = _internal_cuts(gold, doc_lengths, forced_cuts)
    p_cuts = _internal_cuts(predicted, doc_lengths, forced_cuts)
    matched = len(g_cuts & p_cuts)
    prec = _safe_ratio(matched, len(p_cuts))
    rec = _safe_ratio(matched, len(g_cuts))
    total = len(g_cuts) + len(p_cuts)
    f1 = None if total == 0 else 2.0 * float(matched) / float(total)
    return BoundaryMetrics(prec, rec, f1, matched, len(g_cuts), len(p_cuts), True)


# === Sentinel-preserving CER grader ===


def _normalize_cer_text(text: str, *, unread_token: str) -> tuple[str, int]:
    """Normalize text to lowercase letters while preserving unread markers as sentinels."""
    unread = 0
    chars: list[str] = []
    pos = 0
    tok_len = len(unread_token)
    while pos < len(text):
        if tok_len > 0 and text.startswith(unread_token, pos):
            chars.append(_UNREAD_SENTINEL)
            unread += 1
            pos += tok_len
            continue
        ch = text[pos].casefold()
        if ch.isalpha():
            chars.append(ch)
        pos += 1
    return "".join(chars), unread


def levenshtein_distance(expected: str, actual: str) -> int:
    """Compute exact character-level Levenshtein edit distance between two strings.

    Examples:
        >>> levenshtein_distance("kitten", "sitting")
        3
    """
    if len(expected) < len(actual):
        expected, actual = actual, expected
    prev = list(range(len(actual) + 1))
    for i, e_ch in enumerate(expected, start=1):
        curr = [i]
        for j, a_ch in enumerate(actual, start=1):
            cost = 0 if e_ch == a_ch else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _levenshtein(expected: str, actual: str) -> int:
    return levenshtein_distance(expected, actual)


def _group_doc_readings(
    spans: Sequence[OccurrenceSpan], *, unread_token: str
) -> tuple[dict[int, str], int]:
    by_doc: dict[int, list[OccurrenceSpan]] = {}
    for sp in spans:
        by_doc.setdefault(sp.document, []).append(sp)
    out: dict[int, str] = {}
    unread_total = 0
    for doc_id, items in by_doc.items():
        ordered = sorted(items, key=lambda s: (s.start, s.end))
        joined = "".join(s.reading for s in ordered)
        norm, unread = _normalize_cer_text(joined, unread_token=unread_token)
        out[doc_id] = norm
        unread_total += unread
    return out, unread_total


def grade_cer(
    gold: Sequence[OccurrenceSpan],
    predicted: Sequence[OccurrenceSpan],
    *,
    unread_token: str = "?",
) -> CerMetrics:
    """Compute document-summed CER keeping one unmatchable sentinel per unread prediction.

    Args:
        gold: Gold occurrence spans (nulls contribute zero characters).
        predicted: Predicted occurrence spans (``unread_token`` contributes one unmatchable char).
        unread_token: Literal unread prediction marker (default ``"?"``).

    Returns:
        ``CerMetrics`` with CER (``None`` when ``gold_chars == 0``), edit errors, and counts.

    Examples:
        >>> g = [OccurrenceSpan(0, 0, 1, "x", "a")]
        >>> p = [OccurrenceSpan(0, 0, 1, "x", "?a")]
        >>> m = grade_cer(g, p)
        >>> m.edit_errors, m.gold_chars, m.cer, m.unread_predictions
        (1, 1, 1.0, 1)
    """
    gold_docs, _ = _group_doc_readings(gold, unread_token="")
    pred_docs, unread_n = _group_doc_readings(predicted, unread_token=unread_token)
    all_docs = sorted(set(gold_docs) | set(pred_docs))
    errors = 0
    gold_chars = 0
    for doc_id in all_docs:
        g_txt = gold_docs.get(doc_id, "")
        p_txt = pred_docs.get(doc_id, "")
        gold_chars += len(g_txt)
        errors += _levenshtein(g_txt, p_txt)
    cer = None if gold_chars == 0 else float(errors) / float(gold_chars)
    return CerMetrics(cer, errors, gold_chars, unread_n)


# === Key accuracy and consensus calibration ===


def _gold_code_profile(
    gold_spans: Sequence[OccurrenceSpan],
) -> tuple[dict[str, str], dict[str, int], int]:
    readings_by_code: dict[str, set[str]] = {}
    freq_by_code: Counter[str] = Counter()
    for sp in gold_spans:
        readings_by_code.setdefault(sp.code, set()).add(sp.reading)
        freq_by_code[sp.code] += 1
    monosemous: dict[str, str] = {}
    ambiguous = 0
    for code, rset in readings_by_code.items():
        if len(rset) == 1:
            monosemous[code] = next(iter(rset))
        else:
            ambiguous += 1
    return monosemous, dict(freq_by_code), ambiguous


def grade_key_map(
    gold_test_spans: Sequence[OccurrenceSpan],
    frozen_map: Mapping[str, str],
) -> KeyMetrics:
    """Grade a frozen training-decode type map on monosemous held-out gold code types.

    Codes that take multiple distinct gold readings in ``gold_test_spans`` are counted in
    ``ambiguous_gold_types`` and excluded from the single-valued denominator. Unmapped
    monosemous gold codes count as misses.

    Args:
        gold_test_spans: Gold occurrence spans on the held-out test split.
        frozen_map: Single-valued ``{code: reading}`` map frozen strictly from training decodes.

    Returns:
        ``KeyMetrics`` with type accuracy, token-weighted accuracy, and coverage diagnostics.

    Examples:
        >>> g = [OccurrenceSpan(0, 0, 1, "x", "a"), OccurrenceSpan(0, 1, 2, "x", "a"),
        ...      OccurrenceSpan(0, 2, 3, "y", "b")]
        >>> km = grade_key_map(g, {"x": "a"})
        >>> km.type_accuracy, round(km.token_weighted_accuracy or 0.0, 4)
        (0.5, 0.6667)
    """
    monosemous, freq, ambiguous = _gold_code_profile(gold_test_spans)
    gradable_types = len(monosemous)
    total_types = gradable_types + ambiguous
    matched_types = 0
    gradable_tokens = 0
    matched_tokens = 0
    unmapped = 0
    for code, truth in monosemous.items():
        cnt = freq[code]
        gradable_tokens += cnt
        if code not in frozen_map:
            unmapped += 1
        elif frozen_map[code] == truth:
            matched_types += 1
            matched_tokens += cnt
    return KeyMetrics(
        type_accuracy=_safe_ratio(matched_types, gradable_types),
        token_weighted_accuracy=_safe_ratio(matched_tokens, gradable_tokens),
        gradable_types=gradable_types,
        matched_types=matched_types,
        gradable_tokens=gradable_tokens,
        matched_tokens=matched_tokens,
        ambiguous_gold_types=ambiguous,
        unmapped_gold_types=unmapped,
        gold_type_coverage=1.0 if total_types == 0 else float(gradable_types) / float(total_types),
    )


def grade_consensus_pins(
    gold_reference_spans: Sequence[OccurrenceSpan],
    pins: Mapping[str, str],
    *,
    eligible_types: int,
) -> ConsensusCalibration:
    """Calibrate cross-start consensus pins separately for nonempty and empty readings.

    Args:
        gold_reference_spans: Gold spans defining the true monosemous key for each code.
        pins: Consensus assignments ``{code: reading}`` from ``consensus_code_pins``.
        eligible_types: Number of codes meeting consensus eligibility (e.g. ``min_count``).

    Returns:
        ``ConsensusCalibration`` with separate nonempty and empty precision and coverage.

    Examples:
        >>> g = [OccurrenceSpan(0, 0, 1, "x", "a"), OccurrenceSpan(0, 1, 2, "z", "")]
        >>> c = grade_consensus_pins(g, {"x": "a", "z": ""}, eligible_types=2)
        >>> c.nonempty_precision, c.empty_precision
        (1.0, 1.0)
    """
    monosemous, _, _ = _gold_code_profile(gold_reference_spans)
    ne_pins = {c: u for c, u in pins.items() if u != ""}
    em_pins = {c: u for c, u in pins.items() if u == ""}
    ne_ok = sum(1 for c, u in ne_pins.items() if monosemous.get(c) == u)
    em_ok = sum(1 for c in em_pins if monosemous.get(c) == "")
    denom = max(1, eligible_types)
    return ConsensusCalibration(
        nonempty_count=len(ne_pins),
        nonempty_precision=_safe_ratio(ne_ok, len(ne_pins)),
        nonempty_coverage=float(len(ne_pins)) / float(denom),
        empty_count=len(em_pins),
        empty_precision=_safe_ratio(em_ok, len(em_pins)),
        empty_coverage=float(len(em_pins)) / float(denom),
        eligible_types=eligible_types,
    )


def grade_solution_paths(
    gold_test_spans: Sequence[OccurrenceSpan],
    predicted_test_spans: Sequence[OccurrenceSpan],
    *,
    doc_lengths: Mapping[int, int],
    frozen_train_map: Mapping[str, str],
    forced_cuts: frozenset[tuple[int, int]] = frozenset(),
    boundary_applicable: bool = True,
    consensus_pins: Mapping[str, str] | None = None,
    consensus_gold_spans: Sequence[OccurrenceSpan] | None = None,
    eligible_types: int = 0,
) -> GradeReport:
    """Run the complete frozen benchmark grading suite on one decoded test prediction.

    Examples:
        >>> g = [OccurrenceSpan(0, 0, 2, "ab", "e"), OccurrenceSpan(0, 2, 4, "cd", "t")]
        >>> rep = grade_solution_paths(
        ...     g, g, doc_lengths={0: 4}, frozen_train_map={"ab": "e", "cd": "t"}
        ... )
        >>> rep.occurrence.exact_accuracy, rep.boundary.f1, rep.cer.cer
        (1.0, 1.0, 0.0)
    """
    cons = (
        None
        if consensus_pins is None
        else grade_consensus_pins(
            gold_test_spans if consensus_gold_spans is None else consensus_gold_spans,
            consensus_pins,
            eligible_types=eligible_types,
        )
    )
    return GradeReport(
        occurrence=grade_occurrences(gold_test_spans, predicted_test_spans),
        boundary=grade_boundaries(
            gold_test_spans,
            predicted_test_spans,
            doc_lengths=doc_lengths,
            forced_cuts=forced_cuts,
            applicable=boundary_applicable,
        ),
        cer=grade_cer(gold_test_spans, predicted_test_spans),
        key=grade_key_map(gold_test_spans, frozen_train_map),
        consensus=cons,
    )
