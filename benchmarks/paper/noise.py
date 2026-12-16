"""Event-level ciphertext noise corruption and alignment-safe benchmark grading.

Corrupts planted Grade-A controls by editing whole cipher-element occurrences in
train, validation, and test independently via balanced substitution, deletion, and
insertion slips, then re-rendering the observed ciphertext and exact span offsets.
Higher noise rates strictly nest all edits from lower rates under a shared seed.

File map:
- Typed records: ``SlipKind``, ``NoisySpanMeta``, ``NoisyControlBundle``,
  ``NoisyOccurrenceMetrics``, ``NoisyGradeReport``.
- Deterministic corruption: ``corrupt_control``.
- Shared noise grading: ``grade_noisy_occurrences``, ``grade_noisy_solution``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
from attrs import define

from cipher_methods.fast_gpu.ngram import BoundaryMode

from .controls import ControlDataset
from .metrics import (
    BoundaryMetrics,
    CerMetrics,
    ConsensusCalibration,
    KeyMetrics,
    OccurrenceSpan,
    grade_boundaries,
    grade_cer,
    grade_consensus_pins,
    grade_key_map,
)

# === Typed records ===

type SlipKind = Literal["intact", "substitute", "delete", "insert"]
type _EditOp = Literal["substitute", "delete", "insert"]

_EDIT_OPS: tuple[_EditOp, _EditOp, _EditOp] = ("substitute", "delete", "insert")


@define(frozen=True, slots=True)
class NoisySpanMeta:
    """Provenance of one span in a corrupted ciphertext stream (grading-only)."""

    original_index: int | None
    slip_kind: SlipKind
    intended_reading: str


@define(frozen=True, slots=True)
class NoisyControlBundle:
    """Paired clean and corrupted ``ControlDataset`` with exact surviving-span metadata."""

    clean: ControlDataset
    noisy: ControlDataset
    noise_rate_pct: int
    noise_seed: int
    train_meta: tuple[NoisySpanMeta, ...]
    val_meta: tuple[NoisySpanMeta, ...]
    test_meta: tuple[NoisySpanMeta, ...]
    test_original_total: int
    test_original_nonnull: int
    test_original_null: int
    test_intact_total: int


@define(frozen=True, slots=True)
class NoisyOccurrenceMetrics:
    """Exact occurrence metrics under deletion/insertion slips.

    ``exact_original_accuracy`` counts surviving originals matched on their observed
    span and original reading, divided by ALL original clean test occurrences
    (deletions count as misses; insertions cannot earn exact matches).
    ``exact_intact_accuracy`` restricts the denominator to uncorrupted intact events.
    """

    exact_original_accuracy: float
    original_matched: int
    original_total: int
    original_nonnull_accuracy: float | None
    original_nonnull_matched: int
    original_nonnull_total: int
    original_null_accuracy: float | None
    original_null_matched: int
    original_null_total: int
    exact_intact_accuracy: float | None
    intact_matched: int
    intact_total: int
    predicted_total: int


@define(frozen=True, slots=True)
class NoisyGradeReport:
    """Complete grading summary for one solver prediction on a noisy control."""

    occurrence: NoisyOccurrenceMetrics
    boundary: BoundaryMetrics
    cer: CerMetrics
    key: KeyMetrics
    consensus: ConsensusCalibration | None = None


# === Deterministic balanced event-level corruption ===


def _safe_ratio(num: int, den: int) -> float | None:
    return None if den == 0 else float(num) / float(den)


def _balanced_op_sequence(n_events: int, rng: np.random.Generator) -> tuple[_EditOp, ...]:
    """Generate a repeating shuffled permutation of (substitute, delete, insert)."""
    ops: list[_EditOp] = []
    while len(ops) < n_events:
        order = [int(i) for i in rng.permutation(3)]
        for idx in order:
            ops.append(_EDIT_OPS[idx])
            if len(ops) == n_events:
                break
    return tuple(ops)


def _draw_different_code(
    orig: str, vocab: Sequence[str], rng: np.random.Generator
) -> str:
    if len(vocab) <= 1:
        return orig
    alts = [c for c in vocab if c != orig]
    return alts[int(rng.integers(0, len(alts)))]


def _render_corrupted_doc(
    doc_id: int,
    events: Sequence[tuple[int, OccurrenceSpan]],
    edits: Mapping[int, tuple[_EditOp, str]],
    boundaries: BoundaryMode,
) -> tuple[str, list[OccurrenceSpan], list[NoisySpanMeta]]:
    codes_out: list[str] = []
    spans_out: list[OccurrenceSpan] = []
    meta_out: list[NoisySpanMeta] = []
    pos = 0
    for orig_idx, span in events:
        edit = edits.get(orig_idx)
        if edit is None:
            codes_out.append(span.code)
            end_pos = pos + len(span.code)
            spans_out.append(OccurrenceSpan(doc_id, pos, end_pos, span.code, span.reading))
            meta_out.append(NoisySpanMeta(orig_idx, "intact", span.reading))
            pos = end_pos
            continue
        op, drawn_code = edit
        if op == "delete":
            continue
        if op == "insert":
            codes_out.append(drawn_code)
            spans_out.append(OccurrenceSpan(doc_id, pos, pos + len(drawn_code), drawn_code, ""))
            meta_out.append(NoisySpanMeta(None, "insert", ""))
            pos += len(drawn_code)
            codes_out.append(span.code)
            end_pos = pos + len(span.code)
            spans_out.append(OccurrenceSpan(doc_id, pos, end_pos, span.code, span.reading))
            meta_out.append(NoisySpanMeta(orig_idx, "intact", span.reading))
            pos = end_pos
            continue
        codes_out.append(drawn_code)
        end_pos = pos + len(drawn_code)
        spans_out.append(OccurrenceSpan(doc_id, pos, end_pos, drawn_code, span.reading))
        meta_out.append(NoisySpanMeta(orig_idx, "substitute", span.reading))
        pos = end_pos
    text = " ".join(codes_out) if boundaries == "codes" else "".join(codes_out)
    return text, spans_out, meta_out


def _corrupt_split(
    gold_spans: Sequence[OccurrenceSpan],
    n_docs: int,
    vocab: Sequence[str],
    rate_pct: int,
    boundaries: BoundaryMode,
    rng: np.random.Generator,
) -> tuple[tuple[str, ...], tuple[OccurrenceSpan, ...], dict[int, int], tuple[NoisySpanMeta, ...]]:
    n_events = len(gold_spans)
    anchor_order = [int(i) for i in rng.permutation(n_events)]
    op_seq = _balanced_op_sequence(n_events, rng)
    # Pre-draw codes for all anchors in order so increasing rate_pct strictly nests lower rates.
    pre_drawn: list[str] = []
    for pos_in_order, anchor_idx in enumerate(anchor_order):
        op = op_seq[pos_in_order]
        if op == "substitute":
            pre_drawn.append(_draw_different_code(gold_spans[anchor_idx].code, vocab, rng))
        elif op == "insert":
            pre_drawn.append(vocab[int(rng.integers(0, len(vocab)))])
        else:
            pre_drawn.append("")
    m_edits = round((float(rate_pct) / 100.0) * float(n_events))
    edits: dict[int, tuple[_EditOp, str]] = {
        anchor_order[k]: (op_seq[k], pre_drawn[k]) for k in range(m_edits)
    }

    by_doc: dict[int, list[tuple[int, OccurrenceSpan]]] = {d: [] for d in range(n_docs)}
    for idx, sp in enumerate(gold_spans):
        by_doc.setdefault(sp.document, []).append((idx, sp))

    passages: list[str] = []
    all_spans: list[OccurrenceSpan] = []
    doc_lengths: dict[int, int] = {}
    all_meta: list[NoisySpanMeta] = []
    for doc_id in range(n_docs):
        doc_events = sorted(by_doc[doc_id], key=lambda item: (item[1].start, item[1].end))
        text, spans, meta = _render_corrupted_doc(doc_id, doc_events, edits, boundaries)
        passages.append(text)
        all_spans.extend(spans)
        doc_lengths[doc_id] = sum(len(s.code) for s in spans)
        all_meta.extend(meta)
    return tuple(passages), tuple(all_spans), doc_lengths, tuple(all_meta)


def corrupt_control(
    dataset: ControlDataset,
    *,
    noise_rate_pct: int,
    noise_seed: int = 17,
    boundaries: BoundaryMode | None = None,
) -> NoisyControlBundle:
    """Corrupt a planted ``ControlDataset`` with balanced sub/del/ins element slips.

    Args:
        dataset: Clean planted control dataset.
        noise_rate_pct: Integer corruption percentage in ``0..50``.
        noise_seed: Deterministic seed controlling anchor order, slip type, and code draws.
        boundaries: Optional boundary override for rendering (defaults to ``dataset.boundaries``).

    Returns:
        ``NoisyControlBundle`` pairing clean and corrupted datasets plus span provenance.

    Raises:
        ValueError: ``noise_rate_pct`` outside ``0..50`` or empty training vocabulary.

    Examples:
        >>> callable(corrupt_control)
        True
    """
    if not (0 <= noise_rate_pct <= 50):
        raise ValueError(f"noise_rate_pct must lie in 0..50, got {noise_rate_pct}")
    eff_bmode: BoundaryMode = dataset.boundaries if boundaries is None else boundaries
    vocab = tuple(sorted({s.code for s in dataset.train_gold}))
    if not vocab:
        raise ValueError(f"Control {dataset.name!r} has empty train_gold vocabulary")

    tr_p, tr_sp, tr_len, tr_meta = _corrupt_split(
        dataset.train_gold,
        len(dataset.train_passages),
        vocab,
        noise_rate_pct,
        eff_bmode,
        np.random.default_rng(noise_seed + 101),
    )
    va_p, va_sp, va_len, va_meta = _corrupt_split(
        dataset.val_gold,
        len(dataset.val_passages),
        vocab,
        noise_rate_pct,
        eff_bmode,
        np.random.default_rng(noise_seed + 202),
    )
    te_p, te_sp, te_len, te_meta = _corrupt_split(
        dataset.test_gold,
        len(dataset.test_passages),
        vocab,
        noise_rate_pct,
        eff_bmode,
        np.random.default_rng(noise_seed + 303),
    )
    te_orig_total = len(dataset.test_gold)
    te_orig_null = sum(1 for s in dataset.test_gold if s.is_null)
    te_orig_nonnull = te_orig_total - te_orig_null
    te_intact_total = sum(1 for m in te_meta if m.slip_kind == "intact")

    stats = {
        **dict(dataset.realized_stats),
        "noise_rate_pct": noise_rate_pct,
        "noise_seed": noise_seed,
        "noisy_train_events": len(tr_sp),
        "noisy_val_events": len(va_sp),
        "noisy_test_events": len(te_sp),
        "test_original_events": te_orig_total,
        "test_intact_events": te_intact_total,
    }
    noisy_ds = ControlDataset(
        name=f"{dataset.name}_noise{noise_rate_pct}",
        language=dataset.language,
        boundaries=eff_bmode,
        max_code_length=dataset.max_code_length,
        max_unit_length=dataset.max_unit_length,
        reference_words=dataset.reference_words,
        train_passages=tr_p,
        val_passages=va_p,
        test_passages=te_p,
        train_gold=tr_sp,
        val_gold=va_sp,
        test_gold=te_sp,
        train_doc_lengths=tr_len,
        val_doc_lengths=va_len,
        test_doc_lengths=te_len,
        true_null_rate=dataset.true_null_rate,
        true_code_weights=dataset.true_code_weights,
        split_manifest=dataset.split_manifest,
        realized_stats=stats,
    )
    return NoisyControlBundle(
        clean=dataset,
        noisy=noisy_ds,
        noise_rate_pct=noise_rate_pct,
        noise_seed=noise_seed,
        train_meta=tr_meta,
        val_meta=va_meta,
        test_meta=te_meta,
        test_original_total=te_orig_total,
        test_original_nonnull=te_orig_nonnull,
        test_original_null=te_orig_null,
        test_intact_total=te_intact_total,
    )


# === Shared noise grading ===


def grade_noisy_occurrences(
    bundle: NoisyControlBundle,
    predicted_spans: Sequence[OccurrenceSpan],
) -> NoisyOccurrenceMetrics:
    """Grade predicted observed-coordinate spans against original and intact gold events.

    Examples:
        >>> callable(grade_noisy_occurrences)
        True
    """
    pred_set = {(s.document, s.start, s.end, s.reading) for s in predicted_spans}
    orig_matched = 0
    nonnull_matched = 0
    null_matched = 0
    intact_matched = 0
    for sp, meta in zip(bundle.noisy.test_gold, bundle.test_meta, strict=True):
        if meta.original_index is None:
            continue
        hit = (sp.document, sp.start, sp.end, meta.intended_reading) in pred_set
        if not hit:
            continue
        orig_matched += 1
        if meta.intended_reading == "":
            null_matched += 1
        else:
            nonnull_matched += 1
        if meta.slip_kind == "intact":
            intact_matched += 1

    orig_tot = bundle.test_original_total
    return NoisyOccurrenceMetrics(
        exact_original_accuracy=1.0 if orig_tot == 0 else float(orig_matched) / float(orig_tot),
        original_matched=orig_matched,
        original_total=orig_tot,
        original_nonnull_accuracy=_safe_ratio(nonnull_matched, bundle.test_original_nonnull),
        original_nonnull_matched=nonnull_matched,
        original_nonnull_total=bundle.test_original_nonnull,
        original_null_accuracy=_safe_ratio(null_matched, bundle.test_original_null),
        original_null_matched=null_matched,
        original_null_total=bundle.test_original_null,
        exact_intact_accuracy=_safe_ratio(intact_matched, bundle.test_intact_total),
        intact_matched=intact_matched,
        intact_total=bundle.test_intact_total,
        predicted_total=len(pred_set),
    )


def grade_noisy_solution(
    bundle: NoisyControlBundle,
    predicted_spans: Sequence[OccurrenceSpan],
    *,
    frozen_train_map: Mapping[str, str],
    boundary_applicable: bool,
    consensus_pins: Mapping[str, str] | None = None,
    eligible_types: int = 0,
) -> NoisyGradeReport:
    """Compute exact occurrence, observed boundary F1, clean CER, planted key, and consensus.

    Examples:
        >>> callable(grade_noisy_solution)
        True
    """
    occ = grade_noisy_occurrences(bundle, predicted_spans)
    bnd = grade_boundaries(
        bundle.noisy.test_gold,
        predicted_spans,
        doc_lengths=bundle.noisy.test_doc_lengths,
        applicable=boundary_applicable,
    )
    cer = grade_cer(bundle.clean.test_gold, predicted_spans)
    key = grade_key_map(bundle.clean.test_gold, frozen_train_map)
    cons = (
        None
        if consensus_pins is None
        else grade_consensus_pins(
            bundle.clean.val_gold, consensus_pins, eligible_types=eligible_types
        )
    )
    return NoisyGradeReport(occurrence=occ, boundary=bnd, cer=cer, key=key, consensus=cons)
