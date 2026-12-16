"""Hard Grade-A decimal controls (Lampeter 6 & 7) and blind Unigram policy selector.

Implements the ratified three-way consensus Group A hard-control suite and blind
SentencePiece Unigram policy selector strictly inside ``benchmarks/paper/`` without
modifying the locked ``v1`` solver:

1. Strictly prefix-free 10-digit codebooks (``V = 122``: 98 reading + 24 null codes,
   exact mean width 4.000 in both classes, Kraft sum ``0.508573``).
2. Nested null-stream rendering (one 45%-null master schedule per key; exact prefixes
   for 15% and 30%).
3. ``build_lampeter6_control``: running author-disjoint Lampeter prose (``K_c = 8,
   K_p = 4``, uncapped reference-proportional homophony, 15% nulls, 1,700 real events).
4. ``build_lampeter7_control``: author-disjoint frequency-enriched 6-word Lampeter
   phrases (``K_c = 8, K_p = 8``, explicit ``1->8``, ``8->1``, and ``8->8`` mappings,
   nested 15%/30%/45% nulls, and 850/425 short-text degradation ladder).
5. ``select_blind_unigram_policy``: dev-pool-only selection among ``None`` (auto),
   fixed 192, and training MDL (64..256 step 32), plus the objective 1.0-point CTTS
   capacity check.

File map:
- Constants & records: width tables, target words, ``PrefixFreeCodebook``,
  ``DevPolicyStreamScore``, ``FrozenTokenizerPolicy``.
- Prefix-free codebook & homophone allocation: ``kraft_sum``, ``is_prefix_free``,
  ``build_prefix_free_decimal_codebook``, ``allocate_unit_codes``.
- Nested null rendering & phrase extraction: ``render_nested_null_stream``,
  ``extract_lampeter7_phrases``.
- Control builders: ``build_lampeter6_control``, ``build_lampeter7_control``.
- Blind tokenizer policy & directional metrics: ``select_mdl_unigram_vocab``,
  ``select_blind_unigram_policy``, ``compute_directional_metrics``.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal

import numpy as np
from attrs import define
from attrs import evolve as replace

from cipher_methods.fast_gpu.sdk import build_unit_inventory, segment_reference

from .baselines import CipherSegmenter, segment_passages, train_sentencepiece_segmenter
from .controls import (
    ControlDataset,
    SplitManifest,
    WorkRecord,
    _assign_disjoint_pools,  # pyright: ignore[reportPrivateUsage]
    _pool_words,  # pyright: ignore[reportPrivateUsage]
    _realized_planted_stats,  # pyright: ignore[reportPrivateUsage]
    _take_unit_events,  # pyright: ignore[reportPrivateUsage]
    load_histcorp_works,
)
from .data_paths import resolve_lampeter_dir
from .metrics import OccurrenceSpan, grade_boundaries

# === Constants and typed records ===

DECIMAL_ALPHABET: Final[str] = "0123456789"
READING_WIDTH_COUNTS: Final[tuple[int, ...]] = (1, 23, 21, 20, 12, 10, 6, 5)
NULL_WIDTH_COUNTS: Final[tuple[int, ...]] = (1, 5, 5, 4, 4, 2, 2, 1)
TOTAL_WIDTH_COUNTS: Final[tuple[int, ...]] = (2, 28, 26, 24, 16, 12, 8, 6)
MAX_NESTED_NULL_RATE: Final[float] = 0.45

LAMPETER7_TARGET_PAIRS: Final[tuple[tuple[str, str], ...]] = (
    ("which", "their"),
    ("before", "should"),
    ("without", "against"),
    ("occasion", "interest"),
)
LAMPETER7_WIDTH_PAIRS: Final[tuple[tuple[int, int], ...]] = (
    (2, 6),
    (3, 7),
    (2, 7),
    (1, 8),
)
LAMPETER7_WINDOW_WORDS: Final[int] = 6
LAMPETER7_REF_QUOTA: Final[int] = 390
LAMPETER7_TRAIN_QUOTA: Final[int] = 10
LAMPETER7_VAL_QUOTA: Final[int] = 4
LAMPETER7_TEST_QUOTA: Final[int] = 8

MDL_VOCAB_GRID: Final[tuple[int, ...]] = (64, 96, 128, 160, 192, 224, 256)
CTTS_CAP_EN_TARGET: Final[int] = 131
CTTS_CAP_IT_TARGET: Final[int] = 122

type BlindVocabPolicy = Literal["auto", "fixed_192", "mdl"]


@define(frozen=True, slots=True)
class PrefixFreeCodebook:
    """Strictly prefix-free decimal codebook partitioned into reading and null pools."""

    reading_by_width: Mapping[int, tuple[str, ...]]
    null_codes: tuple[str, ...]
    kraft: float

    @property
    def all_reading_codes(self) -> tuple[str, ...]:
        """Return all reading codes ordered by increasing width."""
        return tuple(
            code for w in sorted(self.reading_by_width) for code in self.reading_by_width[w]
        )


@define(frozen=True, slots=True)
class DevPolicyStreamScore:
    """Held-out dev-stream boundary F1 scores for policy selection and cap check."""

    stream_name: str
    ctts_cap_target: int
    auto_bf1: float
    fixed_192_bf1: float
    mdl_bf1: float
    mdl_vocab: int
    winner_uncapped_bf1: float
    winner_capped_bf1: float
    cap_loss_pts: float


@define(frozen=True, slots=True)
class FrozenTokenizerPolicy:
    """Result of the dev-pool-only blind Unigram policy and CTTS capacity check."""

    winning_policy: BlindVocabPolicy
    shared_ctts_cap: bool
    mean_auto_bf1: float
    mean_fixed_192_bf1: float
    mean_mdl_bf1: float
    max_cap_loss_pts: float
    stream_scores: tuple[DevPolicyStreamScore, ...]


@define(frozen=True, slots=True)
class DirectionalAccuracy:
    """Exact occurrence accuracy sliced by code width, reading width, and key directions."""

    dir_8_to_1: float | None
    dir_8_to_1_matched: int
    dir_8_to_1_total: int
    dir_1_to_8: float | None
    dir_1_to_8_matched: int
    dir_1_to_8_total: int
    dir_8_to_8: float | None
    dir_8_to_8_matched: int
    dir_8_to_8_total: int
    by_code_width: Mapping[int, tuple[int, int]]
    by_plain_width: Mapping[int, tuple[int, int]]


# === Prefix-free codebook and homophone allocation ===


def kraft_sum(width_counts: Sequence[int], alphabet_size: int = 10) -> float:
    """Compute the Kraft sum ``sum_w count[w-1] * alphabet_size**(-w)``.

    Args:
        width_counts: Number of codewords at widths ``1..len(width_counts)``.
        alphabet_size: Atomic cipher alphabet size (default 10 for decimal digits).

    Returns:
        Exact floating-point Kraft sum (must be ``<= 1.0`` for prefix-free feasibility).

    Examples:
        >>> round(kraft_sum(TOTAL_WIDTH_COUNTS, 10), 6)
        0.508573
    """
    return sum(cnt * (float(alphabet_size) ** (-w)) for w, cnt in enumerate(width_counts, start=1))


def is_prefix_free(codes: Sequence[str]) -> bool:
    """Verify that no codeword in ``codes`` is a prefix of any other codeword.

    Args:
        codes: Candidate codeword strings (must be nonempty and distinct).

    Returns:
        ``True`` when all codewords are unique, nonempty, and prefix-free.

    Examples:
        >>> is_prefix_free(["0", "12", "134"])
        True
        >>> is_prefix_free(["12", "123"])
        False
    """
    if not codes or any(not c for c in codes) or len(set(codes)) != len(codes):
        return False
    ordered = sorted(codes)
    return all(not ordered[i + 1].startswith(ordered[i]) for i in range(len(ordered) - 1))


def _has_existing_prefix(code: str, used: set[str]) -> bool:
    return any(code[:k] in used for k in range(1, len(code) + 1))


def _sample_prefix_free_width(
    width: int,
    count: int,
    used: set[str],
    rng: np.random.Generator,
    alphabet: str = DECIMAL_ALPHABET,
) -> list[str]:
    drawn: list[str] = []
    n_alpha = len(alphabet)
    for _ in range(count):
        found = ""
        for _ in range(50_000):
            idx = rng.integers(0, n_alpha, size=width)
            cand = "".join(alphabet[int(i)] for i in idx)
            if not _has_existing_prefix(cand, used):
                found = cand
                break
        if not found:
            raise RuntimeError(f"Failed to draw prefix-free code of width {width}")
        used.add(found)
        drawn.append(found)
    return drawn


def build_prefix_free_decimal_codebook(
    rng: np.random.Generator,
    *,
    reading_counts: Sequence[int] = READING_WIDTH_COUNTS,
    null_counts: Sequence[int] = NULL_WIDTH_COUNTS,
) -> PrefixFreeCodebook:
    """Build a strictly prefix-free decimal codebook split into reading and null pools.

    Args:
        rng: Explicit NumPy random generator for deterministic sampling.
        reading_counts: Number of reading codes at widths ``1..K_c``.
        null_counts: Number of null codes at widths ``1..K_c``.

    Returns:
        Validated ``PrefixFreeCodebook`` whose reading and null codes are disjoint
        and jointly prefix-free.

    Raises:
        ValueError: Width-count sequences differ in length or exceed Kraft sum 1.0.

    Examples:
        >>> cb = build_prefix_free_decimal_codebook(np.random.default_rng(101))
        >>> len(cb.all_reading_codes), len(cb.null_codes)
        (98, 24)
        >>> is_prefix_free((*cb.all_reading_codes, *cb.null_codes))
        True
    """
    if len(reading_counts) != len(null_counts):
        raise ValueError("reading_counts and null_counts must have identical width ranges")
    totals = tuple(r + n for r, n in zip(reading_counts, null_counts, strict=True))
    ksum = kraft_sum(totals, len(DECIMAL_ALPHABET))
    if ksum > 1.0:
        raise ValueError(f"Requested width counts exceed decimal Kraft sum 1.0: {ksum:.6f}")

    used: set[str] = set()
    reading_by_w: dict[int, tuple[str, ...]] = {}
    nulls: list[str] = []
    for width, (r_cnt, n_cnt) in enumerate(zip(reading_counts, null_counts, strict=True), start=1):
        drawn = _sample_prefix_free_width(width, r_cnt + n_cnt, used, rng)
        order = [int(i) for i in rng.permutation(len(drawn))]
        shuffled = [drawn[i] for i in order]
        reading_by_w[width] = tuple(shuffled[:r_cnt])
        nulls.extend(shuffled[r_cnt:])
    all_codes = tuple(c for w in sorted(reading_by_w) for c in reading_by_w[w]) + tuple(nulls)
    assert is_prefix_free(all_codes), "Constructed decimal codebook violated prefix-free invariant"
    return PrefixFreeCodebook(
        reading_by_width=MappingProxyType(reading_by_w),
        null_codes=tuple(nulls),
        kraft=ksum,
    )


def allocate_unit_codes(
    unit_counts: Mapping[str, int],
    total_codes: int,
) -> dict[str, int]:
    """Allocate ``total_codes`` across ``unit_counts`` with minimum 1 per unit.

    Uses largest-remainder proportional allocation with lexical tie-breaking.

    Args:
        unit_counts: Positive frequency weight per reading unit.
        total_codes: Total codes to distribute (must be ``>= len(unit_counts)``).

    Returns:
        Mapping from unit string to integer homophone count.

    Raises:
        ValueError: ``total_codes < len(unit_counts)`` or empty ``unit_counts``.

    Examples:
        >>> allocate_unit_codes({"e": 60, "t": 30, "z": 10}, 10)
        {'e': 5, 't': 3, 'z': 2}
    """
    units = sorted(unit_counts)
    if not units or total_codes < len(units):
        raise ValueError(f"Cannot allocate {total_codes} codes across {len(units)} units")
    extra = total_codes - len(units)
    tot = float(sum(max(0, unit_counts[u]) for u in units))
    if tot <= 0.0:
        raw = {u: float(extra) / float(len(units)) for u in units}
    else:
        raw = {u: extra * float(max(0, unit_counts[u])) / tot for u in units}
    alloc = {u: 1 + int(raw[u]) for u in units}
    rem = total_codes - sum(alloc.values())
    by_frac = sorted(units, key=lambda u: (-(raw[u] - int(raw[u])), u))
    for u in by_frac[:rem]:
        alloc[u] += 1
    return alloc


# === Nested null rendering and Lampeter 7 phrase extraction ===


def _null_event_count(n_real: int, null_rate: float) -> int:
    if null_rate <= 0.0:
        return 0
    return round(n_real * null_rate / (1.0 - null_rate))


def render_nested_null_stream(
    events: Sequence[str],
    codebook: Mapping[str, tuple[str, ...]],
    null_codes: Sequence[str],
    *,
    null_rate: float,
    hom_rng: np.random.Generator,
    null_rng: np.random.Generator,
    max_null_rate: float = MAX_NESTED_NULL_RATE,
    doc_id: int = 0,
) -> tuple[str, tuple[OccurrenceSpan, ...]]:
    """Render ciphertext with strictly nested null positions and codes up to ``max_null_rate``.

    Draws one master schedule of ``max_null_rate`` null positions and null-code choices from
    ``null_rng`` and takes its exact prefix for ``null_rate``, guaranteeing that every null
    inserted at 15% remains identical at 30% and 45% alongside identical non-null choices.

    Args:
        events: Non-null plaintext unit sequence.
        codebook: Mapping from plaintext unit to tuple of cipher spellings.
        null_codes: Tuple of null cipher spellings.
        null_rate: Requested null event fraction in ``[0.0, max_null_rate]``.
        hom_rng: RNG for non-null homophone choices.
        null_rng: Independent RNG for master null schedule.
        max_null_rate: Master upper null rate (default ``0.45``).
        doc_id: Document identifier for emitted ``OccurrenceSpan`` records.

    Returns:
        Tuple ``(raw_ciphertext, gold_spans)``.

    Raises:
        ValueError: ``null_rate`` outside ``[0.0, max_null_rate]``.

    Examples:
        >>> cb = {"a": ("0",), "b": ("12",)}
        >>> _, sp15 = render_nested_null_stream(
        ...     ["a", "b"] * 10, cb, ("34", "56"), null_rate=0.15,
        ...     hom_rng=np.random.default_rng(1), null_rng=np.random.default_rng(2),
        ... )
        >>> _, sp45 = render_nested_null_stream(
        ...     ["a", "b"] * 10, cb, ("34", "56"), null_rate=0.45,
        ...     hom_rng=np.random.default_rng(1), null_rng=np.random.default_rng(2),
        ... )
        >>> sum(s.is_null for s in sp15) < sum(s.is_null for s in sp45)
        True
    """
    if not (0.0 <= null_rate <= max_null_rate):
        raise ValueError(f"null_rate must lie in [0.0, {max_null_rate}], got {null_rate!r}")
    n_real = len(events)
    max_null = _null_event_count(n_real, max_null_rate)
    n_null = _null_event_count(n_real, null_rate)
    assert n_null <= max_null
    nulls_at: dict[int, list[str]] = {}
    if n_null > 0:
        if not null_codes:
            raise ValueError("null_codes must be non-empty when null_rate > 0")
        master_slots = null_rng.integers(0, n_real + 1, size=max_null).tolist()
        master_codes = null_rng.integers(0, len(null_codes), size=max_null).tolist()
        for slot_idx, code_idx in zip(master_slots[:n_null], master_codes[:n_null], strict=True):
            nulls_at.setdefault(int(slot_idx), []).append(null_codes[int(code_idx)])

    chunks: list[str] = []
    spans: list[OccurrenceSpan] = []
    pos = 0
    for idx in range(n_real + 1):
        for nc in nulls_at.get(idx, ()):
            chunks.append(nc)
            spans.append(OccurrenceSpan(doc_id, pos, pos + len(nc), nc, ""))
            pos += len(nc)
        if idx < n_real:
            unit = events[idx]
            opts = codebook[unit]
            code = opts[int(hom_rng.integers(0, len(opts)))]
            chunks.append(code)
            spans.append(OccurrenceSpan(doc_id, pos, pos + len(code), code, unit))
            pos += len(code)
    return "".join(chunks), tuple(spans)


def _reserve_work_windows(
    rec: WorkRecord,
    target: str,
    need: int,
    reserved: set[tuple[str, int]],
    window_size: int,
) -> list[tuple[str, ...]]:
    ws = rec.words
    n = len(ws)
    out: list[tuple[str, ...]] = []
    idx = 0
    while idx < n and len(out) < need:
        if ws[idx] != target:
            idx += 1
            continue
        lo = max(0, idx - 2)
        hi = min(n, lo + window_size)
        lo = max(0, hi - window_size)
        span_free = hi - lo == window_size and all(
            (rec.work_id, p) not in reserved for p in range(lo, hi)
        )
        if span_free:
            reserved.update((rec.work_id, p) for p in range(lo, hi))
            out.append(tuple(ws[lo:hi]))
            idx = hi
        else:
            idx += 1
    return out


def _extract_disjoint_target_windows(
    pool: Sequence[WorkRecord],
    targets: Sequence[str],
    quota_per_word: int,
    window_size: int = LAMPETER7_WINDOW_WORDS,
) -> dict[str, list[tuple[str, ...]]]:
    """Extract strictly non-overlapping work-local windows across all ``targets``."""
    target_set = frozenset(targets)
    counts = Counter(w for rec in pool for w in rec.words if w in target_set)
    # Allocate rarest targets first so frequent words never starve rarer ones.
    order = sorted(targets, key=lambda t: (counts[t], t))
    reserved: set[tuple[str, int]] = set()
    by_target: dict[str, list[tuple[str, ...]]] = {t: [] for t in targets}
    for t in order:
        for rec in pool:
            rem = quota_per_word - len(by_target[t])
            if rem <= 0:
                break
            by_target[t].extend(_reserve_work_windows(rec, t, rem, reserved, window_size))
        if len(by_target[t]) < quota_per_word:
            raise ValueError(
                f"Pool lacks {quota_per_word} disjoint windows for {t!r} "
                f"(found {len(by_target[t])})"
            )
    return by_target


def _interleave_target_windows(
    per_target: Sequence[Sequence[tuple[str, ...]]],
) -> tuple[str, ...]:
    max_len = max((len(seq) for seq in per_target), default=0)
    words: list[str] = []
    for round_idx in range(max_len):
        for seq in per_target:
            if round_idx < len(seq):
                words.extend(seq[round_idx])
    return tuple(words)


def extract_lampeter7_phrases(
    pool: Sequence[WorkRecord],
    quota_per_word: int,
    *,
    targets: Sequence[str] = tuple(w for pair in LAMPETER7_TARGET_PAIRS for w in pair),
) -> tuple[str, ...]:
    """Extract interleaved strictly non-overlapping 6-word historical phrases around targets.

    Reserves ``(work_id, pos)`` globally across all targets inside ``pool`` so no window
    crosses a work boundary or reuses any source word across targets. Interleaving
    round-robin across all eight targets ensures prefix cuts (850 and 425 non-null events)
    preserve balanced counts across lengths 5 through 8.

    Args:
        pool: Disjoint historical works for one split.
        quota_per_word: Exact number of 6-word windows extracted per target word.
        targets: Target words ordered by length.

    Returns:
        Flat tuple of words from the interleaved historical windows.

    Examples:
        >>> words = ("a", "b", "which", "c", "d", "e", "x", "y", "their", "z", "p", "q")
        >>> rec = WorkRecord("w1", "a1", "t", words)
        >>> len(extract_lampeter7_phrases([rec], 1, targets=("which", "their")))
        12
    """
    by_t = _extract_disjoint_target_windows(pool, targets, quota_per_word)
    return _interleave_target_windows([by_t[t] for t in targets])


def _split_dev_phrase_windows(
    dev_pool: Sequence[WorkRecord],
    *,
    targets: Sequence[str],
    quotas: tuple[int, int, int] = (8, 2, 3),
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Partition globally disjoint windows inside the reserved dev pool for key-400 pilots."""
    total_q = sum(quotas)
    by_t = _extract_disjoint_target_windows(dev_pool, targets, total_q)
    q_tr, q_va, _ = quotas
    tr_w = _interleave_target_windows([by_t[t][:q_tr] for t in targets])
    va_w = _interleave_target_windows([by_t[t][q_tr : q_tr + q_va] for t in targets])
    te_w = _interleave_target_windows([by_t[t][q_tr + q_va :] for t in targets])
    return tr_w, va_w, te_w


# === Control builders (Lampeter 6 and Lampeter 7) ===


def _assign_codes_to_alloc(
    alloc: Mapping[str, int],
    code_pool: Sequence[str],
    rng: np.random.Generator,
) -> dict[str, tuple[str, ...]]:
    order = [int(i) for i in rng.permutation(len(code_pool))]
    shuffled = [code_pool[i] for i in order]
    codebook: dict[str, tuple[str, ...]] = {}
    cursor = 0
    for unit in sorted(alloc):
        k = alloc[unit]
        codebook[unit] = tuple(shuffled[cursor : cursor + k])
        cursor += k
    assert cursor == len(shuffled)
    return codebook


def _unit_weights_from_codebook(
    codebook: Mapping[str, tuple[str, ...]],
    null_codes: Sequence[str],
    null_rate: float,
) -> dict[str, dict[str, float]]:
    weights: dict[str, dict[str, float]] = {
        u: {c: 1.0 / float(len(opts)) for c in opts}
        for u, opts in codebook.items()
        if opts
    }
    if null_rate > 0.0 and null_codes:
        weights[""] = {nc: 1.0 / float(len(null_codes)) for nc in null_codes}
    return weights


def _slice_rendered_prefix_by_nonnull(
    spans: Sequence[OccurrenceSpan],
    target_nonnull: int,
) -> tuple[str, tuple[OccurrenceSpan, ...]]:
    """Take exact prefix of rendered spans containing ``target_nonnull`` non-null events."""
    kept: list[OccurrenceSpan] = []
    seen_real = 0
    for sp in spans:
        kept.append(sp)
        if not sp.is_null:
            seen_real += 1
            if seen_real >= target_nonnull:
                break
    if seen_real < target_nonnull:
        raise ValueError(f"Only {seen_real} non-null spans available, need {target_nonnull}")
    ct = "".join(sp.code for sp in kept)
    return ct, tuple(kept)


def build_lampeter6_control(
    *,
    key_seed: int,
    null_rate: float = 0.15,
    split_seed: int = 20261206,
    event_counts: tuple[int, int, int] = (1700, 425, 850),
    lampeter_dir: Path | None = None,
    use_dev_pool: bool = False,
    reference_word_cap: int = 100_000,
) -> ControlDataset:
    """Build Lampeter 6: 10-digit prefix-free ``K_c=8, K_p=4`` control on running prose.

    Uses ``V = 122`` (98 uncapped reference-proportional reading codes + 24 variable-width
    null codes), exact mean width 4.000 in both classes, and Lampeter 5's plaintext events.

    Args:
        key_seed: Deterministic codebook and homophone seed (``101..106`` or dev ``400``).
        null_rate: Nested null fraction (default ``0.15``).
        split_seed: Disjoint author-group split seed (matches Lampeter 1..5).
        event_counts: Non-null event counts ``(train, val, test)``.
        lampeter_dir: Optional Lampeter corpus folder override.
        use_dev_pool: Draw cipher passages from the reserved dev pool (for key 400).
        reference_word_cap: Reference word cap (100,000 standard; 18,720 for sensitivity).

    Returns:
        Self-contained ``ControlDataset`` with ``max_code_length=8, max_unit_length=4``.

    Examples:
        >>> callable(build_lampeter6_control)
        True
    """
    resolved = resolve_lampeter_dir() if lampeter_dir is None else lampeter_dir
    works = load_histcorp_works(resolved, language="en")
    dev_w, tr_w, va_w, te_w, ref_w = _assign_disjoint_pools(
        works, seed=split_seed, counts=(6, 4, 2, 3)
    )
    full_ref = _pool_words(ref_w)[:100_000]
    units = build_unit_inventory(full_ref, max_unit_length=4, plain_units_per_length=2)
    ref_counts = Counter(u for seq in segment_reference(full_ref, units, 4) for u in seq)
    alloc = allocate_unit_codes({u: ref_counts[u] for u in units}, sum(READING_WIDTH_COUNTS))
    ref_words = full_ref[:reference_word_cap]

    key_rng = np.random.default_rng(key_seed)
    pf = build_prefix_free_decimal_codebook(key_rng)
    codebook = _assign_codes_to_alloc(alloc, pf.all_reading_codes, key_rng)

    src_tr, src_va, src_te = (
        (dev_w[:2], dev_w[2:4], dev_w[4:]) if use_dev_pool else (tr_w, va_w, te_w)
    )
    n_tr, n_va, n_te = event_counts
    tr_ev = _take_unit_events(_pool_words(src_tr), units, 4, n_tr)
    va_ev = _take_unit_events(_pool_words(src_va), units, 4, n_va)
    te_ev = _take_unit_events(_pool_words(src_te), units, 4, n_te)

    tr_ct, tr_gold = render_nested_null_stream(
        tr_ev, codebook, pf.null_codes, null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 101),
        null_rng=np.random.default_rng(key_seed + 1101),
    )
    va_ct, va_gold = render_nested_null_stream(
        va_ev, codebook, pf.null_codes, null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 202),
        null_rng=np.random.default_rng(key_seed + 1202),
    )
    te_ct, te_gold = render_nested_null_stream(
        te_ev, codebook, pf.null_codes, null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 303),
        null_rng=np.random.default_rng(key_seed + 1303),
    )
    stats = _realized_planted_stats(tr_gold, va_gold, te_gold)
    stats.update(
        {
            "planted_code_types": len(pf.all_reading_codes) + len(pf.null_codes),
            "planted_reading_codes": len(pf.all_reading_codes),
            "planted_null_codes": len(pf.null_codes),
            "max_homophony": max(alloc.values()),
            "kraft_sum": round(pf.kraft, 6),
            "prefix_free": 1,
        }
    )
    manifest = SplitManifest(
        reference_works=tuple(w.work_id for w in ref_w),
        dev_works=tuple(w.work_id for w in dev_w),
        train_works=tuple(w.work_id for w in src_tr),
        val_works=tuple(w.work_id for w in src_va),
        test_works=tuple(w.work_id for w in src_te),
    )
    tag = "dev" if use_dev_pool else "test"
    return ControlDataset(
        name=f"lampeter6_{tag}_k{key_seed}_null{round(null_rate * 100)}",
        language="en",
        boundaries="hidden",
        max_code_length=8,
        max_unit_length=4,
        reference_words=ref_words,
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(te_ct)},
        true_null_rate=float(null_rate),
        true_code_weights=_unit_weights_from_codebook(codebook, pf.null_codes, null_rate),
        split_manifest=manifest,
        realized_stats=stats,
    )


def _assign_lampeter7_codebook(
    pf: PrefixFreeCodebook,
    core_alloc: Mapping[str, int],
    *,
    key_seed: int,
    frequent_letter: str,
    rng: np.random.Generator,
) -> dict[str, tuple[str, ...]]:
    """Assign explicit asymmetric widths to the 8 long words plus an 8-digit single letter."""
    pools: dict[int, list[str]] = {w: list(codes) for w, codes in pf.reading_by_width.items()}
    for w in pools:
        perm = [int(i) for i in rng.permutation(len(pools[w]))]
        pools[w] = [pools[w][i] for i in perm]

    codebook: dict[str, tuple[str, ...]] = {}
    swap = key_seed % 2 == 0
    for (w_a, w_b), (short_c, long_c) in zip(
        LAMPETER7_TARGET_PAIRS, LAMPETER7_WIDTH_PAIRS, strict=True
    ):
        first_w, second_w = (w_b, w_a) if swap else (w_a, w_b)
        codebook[first_w] = (pools[short_c].pop(),)
        codebook[second_w] = (pools[long_c].pop(),)

    # Reserve one 8-digit code for the highest-frequency single letter (explicit 8 -> 1).
    reserved_8_to_1 = pools[8].pop()
    rem_codes = [c for w in sorted(pools) for c in pools[w]]
    rem_order = [int(i) for i in rng.permutation(len(rem_codes))]
    shuffled = [rem_codes[i] for i in rem_order]

    cursor = 0
    for unit in sorted(core_alloc):
        need = core_alloc[unit] - (1 if unit == frequent_letter else 0)
        assert need >= 0
        chunk = shuffled[cursor : cursor + need]
        cursor += need
        codebook[unit] = (reserved_8_to_1, *chunk) if unit == frequent_letter else tuple(chunk)
    assert cursor == len(shuffled)
    return codebook


def build_lampeter7_control(
    *,
    key_seed: int,
    null_rate: float = 0.15,
    train_nonnull_events: int | None = None,
    split_seed: int = 20261206,
    lampeter_dir: Path | None = None,
    use_dev_pool: bool = False,
) -> ControlDataset:
    """Build Lampeter 7: asymmetric ``K_c=8, K_p=8`` control on real 6-word Lampeter phrases.

    Admits all eight 5-to-8-letter target words via the unchanged 2% whole-word menu rule,
    explicitly plants ``1->8``, ``8->1``, and ``8->8`` in every key, applies nested nulls
    (15%/30%/45%), and supports exact prefix slicing (850 / 425 non-null events) for the
    degradation ladder while keeping validation and test ciphertext identical.

    Args:
        key_seed: Deterministic key seed (``101..103`` or dev ``400``).
        null_rate: Nested null fraction in ``[0.0, 0.45]``.
        train_nonnull_events: Optional prefix truncation count (e.g. ``850`` or ``425``).
        split_seed: Disjoint author-group split seed.
        lampeter_dir: Optional Lampeter corpus folder override.
        use_dev_pool: Use disjoint windows from the reserved dev pool (for key 400 pilot).

    Returns:
        Self-contained ``ControlDataset`` with ``max_code_length=8, max_unit_length=8``.

    Examples:
        >>> callable(build_lampeter7_control)
        True
    """
    resolved = resolve_lampeter_dir() if lampeter_dir is None else lampeter_dir
    works = load_histcorp_works(resolved, language="en")
    dev_w, tr_w, va_w, te_w, ref_w = _assign_disjoint_pools(
        works, seed=split_seed, counts=(6, 4, 2, 3)
    )
    targets = tuple(w for pair in LAMPETER7_TARGET_PAIRS for w in pair)
    ref_words = extract_lampeter7_phrases(ref_w, LAMPETER7_REF_QUOTA, targets=targets)
    units = build_unit_inventory(ref_words, max_unit_length=8, plain_units_per_length=2)
    missing_targets = [t for t in targets if t not in units]
    assert not missing_targets, f"Unchanged menu missed Lampeter 7 targets: {missing_targets}"

    if use_dev_pool:
        tr_words, va_words, te_words = _split_dev_phrase_windows(dev_w, targets=targets)
        src_tr, src_va, src_te = dev_w, dev_w, dev_w
    else:
        tr_words = extract_lampeter7_phrases(tr_w, LAMPETER7_TRAIN_QUOTA, targets=targets)
        va_words = extract_lampeter7_phrases(va_w, LAMPETER7_VAL_QUOTA, targets=targets)
        te_words = extract_lampeter7_phrases(te_w, LAMPETER7_TEST_QUOTA, targets=targets)
        src_tr, src_va, src_te = tr_w, va_w, te_w

    tr_ev = tuple(u for seq in segment_reference(tr_words, units, 8) for u in seq)
    va_ev = tuple(u for seq in segment_reference(va_words, units, 8) for u in seq)
    te_ev = tuple(u for seq in segment_reference(te_words, units, 8) for u in seq)
    ref_counts = Counter(u for seq in segment_reference(ref_words, units, 8) for u in seq)

    target_set = frozenset(targets)
    active_core = sorted(
        u for u in units if u not in target_set and (len(u) == 1 or ref_counts[u] > 0)
    )
    shadowed = tuple(u for u in units if u not in target_set and u not in active_core)
    freq_letter = max((u for u in active_core if len(u) == 1), key=lambda ch: (ref_counts[ch], ch))
    core_budget = sum(READING_WIDTH_COUNTS) - len(targets)
    core_alloc = allocate_unit_codes({u: ref_counts[u] for u in active_core}, core_budget)

    key_rng = np.random.default_rng(key_seed)
    pf = build_prefix_free_decimal_codebook(key_rng)
    codebook = _assign_lampeter7_codebook(
        pf, core_alloc, key_seed=key_seed, frequent_letter=freq_letter, rng=key_rng
    )

    tr_ct, tr_gold = render_nested_null_stream(
        tr_ev, codebook, pf.null_codes, null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 101),
        null_rng=np.random.default_rng(key_seed + 1101),
    )
    va_ct, va_gold = render_nested_null_stream(
        va_ev, codebook, pf.null_codes, null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 202),
        null_rng=np.random.default_rng(key_seed + 1202),
    )
    te_ct, te_gold = render_nested_null_stream(
        te_ev, codebook, pf.null_codes, null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 303),
        null_rng=np.random.default_rng(key_seed + 1303),
    )
    if train_nonnull_events is not None:
        tr_ct, tr_gold = _slice_rendered_prefix_by_nonnull(tr_gold, train_nonnull_events)

    stats = _realized_planted_stats(tr_gold, va_gold, te_gold)
    stats.update(
        {
            "planted_code_types": len(pf.all_reading_codes) + len(pf.null_codes),
            "planted_reading_codes": len(pf.all_reading_codes),
            "planted_null_codes": len(pf.null_codes),
            "max_homophony": max(core_alloc.values()),
            "kraft_sum": round(pf.kraft, 6),
            "prefix_free": 1,
            "ref_phrase_words": len(ref_words),
            "active_core_readings": len(active_core),
            "active_writer_readings": len(active_core) + len(targets),
            "shadowed_menu_units": json.dumps(list(shadowed)),
            "frequent_8to1_letter": freq_letter,
        }
    )
    manifest = SplitManifest(
        reference_works=tuple(w.work_id for w in ref_w),
        dev_works=tuple(w.work_id for w in dev_w),
        train_works=tuple(w.work_id for w in src_tr),
        val_works=tuple(w.work_id for w in src_va),
        test_works=tuple(w.work_id for w in src_te),
    )
    tag = "dev" if use_dev_pool else "test"
    len_tag = "" if train_nonnull_events is None else f"_n{train_nonnull_events}"
    return ControlDataset(
        name=f"lampeter7_{tag}_k{key_seed}_null{round(null_rate * 100)}{len_tag}",
        language="en",
        boundaries="hidden",
        max_code_length=8,
        max_unit_length=8,
        reference_words=ref_words,
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(te_ct)},
        true_null_rate=float(null_rate),
        true_code_weights=_unit_weights_from_codebook(codebook, pf.null_codes, null_rate),
        split_manifest=manifest,
        realized_stats=stats,
    )


# === Blind Unigram policy selector and directional metrics ===


def _glyph_entropy_nats(passages: Sequence[str]) -> float:
    counts = Counter(ch for p in passages for ch in p if not ch.isspace())
    tot = sum(counts.values())
    if tot <= 0:
        return 0.0
    return -sum((c / tot) * math.log(c / tot) for c in counts.values() if c > 0)


def _mdl_code_length(train_passages: Sequence[str], seg: CipherSegmenter) -> float:
    seg_p, _ = segment_passages(train_passages, seg)
    toks = [tok for p in seg_p for tok in p.split() if tok]
    if not toks:
        return float("inf")
    counts = Counter(toks)
    n_tok = float(len(toks))
    n_types = max(1, len(counts))
    h1 = _glyph_entropy_nats(train_passages)
    nll = -sum(c * math.log(c / n_tok) for c in counts.values())
    dict_cost = sum(len(t) * h1 + math.log(n_types) for t in counts if len(t) > 1)
    return nll + dict_cost


def select_mdl_unigram_vocab(
    train_passages: Sequence[str],
    *,
    max_width: int,
    vocab_grid: Sequence[int] = MDL_VOCAB_GRID,
) -> tuple[CipherSegmenter, int]:
    """Select the SentencePiece Unigram vocabulary minimizing training MDL over ``vocab_grid``.

    Uses strictly training ciphertext (zero validation/test or gold access).

    Args:
        train_passages: Unsegmented training ciphertext passages.
        max_width: Maximum piece width passed to SentencePiece.
        vocab_grid: Candidate vocabulary sizes (default ``64..256`` step 32).

    Returns:
        Tuple ``(winning_segmenter, requested_vocab_size)``.

    Examples:
        >>> seg, v = select_mdl_unigram_vocab(["012345" * 30], max_width=4, vocab_grid=(16, 32))
        >>> v in (16, 32) and seg.max_width == 4
        True
    """
    best_seg: CipherSegmenter | None = None
    best_req = vocab_grid[0]
    best_cost = float("inf")
    for req_v in vocab_grid:
        seg = train_sentencepiece_segmenter(
            train_passages, model_type="unigram", vocab_size=req_v, max_width=max_width
        )
        cost = _mdl_code_length(train_passages, seg)
        if cost < best_cost:
            best_cost = cost
            best_seg = seg
            best_req = req_v
    assert best_seg is not None
    return best_seg, best_req


def fit_unigram_for_policy_status(
    train_passages: Sequence[str],
    *,
    policy: BlindVocabPolicy,
    max_width: int,
    ctts_cap_target: int | None = None,
) -> tuple[CipherSegmenter, int | None, bool]:
    """Fit a train-only SentencePiece Unigram segmenter and report whether cap refit fired.

    Examples:
        >>> seg, _, refit = fit_unigram_for_policy_status(
        ...     ["012345" * 20], policy="auto", max_width=4
        ... )
        >>> seg.kind == "sp_unigram" and not refit
        True
    """
    match policy:
        case "auto":
            seg = train_sentencepiece_segmenter(
                train_passages, model_type="unigram", vocab_size=None, max_width=max_width
            )
            req_v: int | None = None
        case "fixed_192":
            seg = train_sentencepiece_segmenter(
                train_passages, model_type="unigram", vocab_size=192, max_width=max_width
            )
            req_v = 192
        case "mdl":
            seg, req_v = select_mdl_unigram_vocab(train_passages, max_width=max_width)
    if ctts_cap_target is None:
        return seg, req_v, False
    tr_seg, _ = segment_passages(train_passages, seg)
    n_emitted = len({tok for p in tr_seg for tok in p.split() if tok})
    if n_emitted <= ctts_cap_target - 1:
        return seg, req_v, False
    capped = train_sentencepiece_segmenter(
        train_passages, model_type="unigram", vocab_size=ctts_cap_target, max_width=max_width
    )
    return capped, ctts_cap_target, True


def fit_unigram_for_policy(
    train_passages: Sequence[str],
    *,
    policy: BlindVocabPolicy,
    max_width: int,
    ctts_cap_target: int | None = None,
) -> tuple[CipherSegmenter, int | None]:
    """Fit a train-only SentencePiece Unigram segmenter for ``policy`` and optional cap.

    When ``ctts_cap_target`` is provided and emitted distinct training tokens exceed
    ``ctts_cap_target - 1``, refits once at ``ctts_cap_target`` (allowing one ``<unk>`` piece).

    Args:
        train_passages: Unsegmented training ciphertext passages.
        policy: One of ``"auto"``, ``"fixed_192"``, or ``"mdl"``.
        max_width: Maximum piece length.
        ctts_cap_target: Optional ``S + 1`` nominal vocabulary limit for CTTS compatibility.

    Returns:
        Tuple ``(segmenter, requested_vocab_size)``.

    Examples:
        >>> seg, _ = fit_unigram_for_policy(["012345" * 20], policy="auto", max_width=4)
        >>> seg.kind == "sp_unigram"
        True
    """
    seg, req_v, _ = fit_unigram_for_policy_status(
        train_passages,
        policy=policy,
        max_width=max_width,
        ctts_cap_target=ctts_cap_target,
    )
    return seg, req_v


def _eval_seg_bf1(ds: ControlDataset, seg: CipherSegmenter) -> float:
    seg_p, seg_off = segment_passages(ds.test_passages, seg)
    pred_spans: list[OccurrenceSpan] = []
    for doc_id, (line, offs) in enumerate(zip(seg_p, seg_off, strict=True)):
        for tok, (st, en) in zip(line.split(), offs, strict=True):
            pred_spans.append(OccurrenceSpan(doc_id, st, en, tok, ""))
    bm = grade_boundaries(pred_spans, ds.test_gold, doc_lengths=ds.test_doc_lengths)
    assert bm.f1 is not None
    return bm.f1 * 100.0


_DEV_SLICE_WORDS: Final[int] = 4_000


def _build_disjoint_dev_stream(
    *,
    name: str,
    ref_words: tuple[str, ...],
    units: tuple[str, ...],
    ref_counts: Mapping[str, int],
    dev_tr_words: Sequence[str],
    dev_va_words: Sequence[str],
    dev_te_words: Sequence[str],
    slice_index: int,
    event_counts: tuple[int, int, int],
    width_counts_r: Sequence[int],
    width_counts_n: Sequence[int],
    null_rate: float,
    key_seed: int,
    use_lampeter4_codebook: bool = False,
) -> ControlDataset:
    """Build one strictly disjoint dev-pool stream using slice ``slice_index`` of dev words."""
    lo = slice_index * _DEV_SLICE_WORDS
    hi = lo + _DEV_SLICE_WORDS
    if hi > len(dev_tr_words) or hi > len(dev_va_words) or hi > len(dev_te_words):
        raise ValueError(f"Dev pool too short for disjoint slice {slice_index} ([{lo}:{hi}])")
    n_tr, n_va, n_te = event_counts
    tr_ev = _take_unit_events(dev_tr_words[lo:hi], units, 4, n_tr)
    va_ev = _take_unit_events(dev_va_words[lo:hi], units, 4, n_va)
    te_ev = _take_unit_events(dev_te_words[lo:hi], units, 4, n_te)

    rng = np.random.default_rng(key_seed)
    if use_lampeter4_codebook:
        # Match Lampeter 4's 2-homophone widths ({1,4} or {2,3}, 70 codes, 0% nulls).
        w_r = (0, 35, 35, 0)
        pf = build_prefix_free_decimal_codebook(rng, reading_counts=w_r, null_counts=(0, 0, 0, 0))
        alloc = {u: 2 for u in units}
    else:
        alloc = allocate_unit_codes({u: ref_counts[u] for u in units}, sum(width_counts_r))
        pf = build_prefix_free_decimal_codebook(
            rng, reading_counts=width_counts_r, null_counts=width_counts_n
        )
    codebook = _assign_codes_to_alloc(alloc, pf.all_reading_codes, rng)
    tr_ct, tr_g = render_nested_null_stream(
        tr_ev, codebook, pf.null_codes, null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 101),
        null_rng=np.random.default_rng(key_seed + 1101),
    )
    va_ct, va_g = render_nested_null_stream(
        va_ev, codebook, pf.null_codes, null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 202),
        null_rng=np.random.default_rng(key_seed + 1202),
    )
    te_ct, te_g = render_nested_null_stream(
        te_ev, codebook, pf.null_codes, null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 303),
        null_rng=np.random.default_rng(key_seed + 1303),
    )
    return ControlDataset(
        name=name,
        language="en",
        boundaries="hidden",
        max_code_length=4 if use_lampeter4_codebook else len(width_counts_r),
        max_unit_length=4,
        reference_words=ref_words,
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_g,
        val_gold=va_g,
        test_gold=te_g,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(te_ct)},
        true_null_rate=null_rate,
        true_code_weights=_unit_weights_from_codebook(codebook, pf.null_codes, null_rate),
        split_manifest=SplitManifest((), (), (), (), ()),
        realized_stats={"dev_word_slice_start": lo, "dev_word_slice_end": hi},
    )


def _build_dev_policy_streams(
    lampeter_dir: Path | None = None,
) -> tuple[tuple[str, ControlDataset, int], ...]:
    """Construct four strictly word-disjoint dev-pool streams for blind Unigram selection."""
    resolved = resolve_lampeter_dir() if lampeter_dir is None else lampeter_dir
    works = load_histcorp_works(resolved, language="en")
    dev_w, _, _, _, ref_w = _assign_disjoint_pools(works, seed=20261206, counts=(6, 4, 2, 3))
    ref_words = _pool_words(ref_w)[:100_000]
    units = build_unit_inventory(ref_words, max_unit_length=4, plain_units_per_length=2)
    ref_counts = Counter(u for seq in segment_reference(ref_words, units, 4) for u in seq)
    dev_tr = _pool_words(dev_w[:2])
    dev_va = _pool_words(dev_w[2:4])
    dev_te = _pool_words(dev_w[4:])
    return (
        (
            "dev_l4",
            _build_disjoint_dev_stream(
                name="dev_l4",
                ref_words=ref_words,
                units=units,
                ref_counts=ref_counts,
                dev_tr_words=dev_tr,
                dev_va_words=dev_va,
                dev_te_words=dev_te,
                slice_index=0,
                event_counts=(1700, 425, 850),
                width_counts_r=(0, 35, 35, 0),
                width_counts_n=(0, 0, 0, 0),
                null_rate=0.0,
                key_seed=400,
                use_lampeter4_codebook=True,
            ),
            CTTS_CAP_EN_TARGET,
        ),
        (
            "dev_l6",
            _build_disjoint_dev_stream(
                name="dev_l6",
                ref_words=ref_words,
                units=units,
                ref_counts=ref_counts,
                dev_tr_words=dev_tr,
                dev_va_words=dev_va,
                dev_te_words=dev_te,
                slice_index=1,
                event_counts=(1700, 425, 850),
                width_counts_r=READING_WIDTH_COUNTS,
                width_counts_n=NULL_WIDTH_COUNTS,
                null_rate=0.15,
                key_seed=401,
            ),
            CTTS_CAP_EN_TARGET,
        ),
        (
            "dev_ceva_like",
            _build_disjoint_dev_stream(
                name="dev_ceva_like",
                ref_words=ref_words,
                units=units,
                ref_counts=ref_counts,
                dev_tr_words=dev_tr,
                dev_va_words=dev_va,
                dev_te_words=dev_te,
                slice_index=2,
                event_counts=(2400, 400, 800),
                width_counts_r=(0, 56, 10, 4),
                width_counts_n=(0, 2, 0, 0),
                null_rate=0.15,
                key_seed=411,
            ),
            CTTS_CAP_IT_TARGET,
        ),
        (
            "dev_morosini_like",
            _build_disjoint_dev_stream(
                name="dev_morosini_like",
                ref_words=ref_words,
                units=units,
                ref_counts=ref_counts,
                dev_tr_words=dev_tr,
                dev_va_words=dev_va,
                dev_te_words=dev_te,
                slice_index=3,
                event_counts=(2400, 400, 800),
                width_counts_r=(0, 30, 75, 81),
                width_counts_n=(0, 4, 4, 4),
                null_rate=0.15,
                key_seed=412,
            ),
            CTTS_CAP_IT_TARGET,
        ),
    )


def select_blind_unigram_policy(
    *,
    lampeter_dir: Path | None = None,
) -> FrozenTokenizerPolicy:
    """Run the dev-pool-only blind Unigram policy selection and 1.0-pt CTTS cap check.

    Evaluates ``auto`` (``vocab_size=None``), ``fixed_192``, and ``mdl`` (64..256 step 32)
    on four strictly word-disjoint dev-pool streams (Lampeter 4-like, Lampeter 6-like,
    Ceva-like, and Morosini-like ~200 types) with zero evaluation-split access, applying
    the 1.0-point cap-loss rule on unrounded boundary F1 differences.

    Args:
        lampeter_dir: Optional Lampeter directory override.

    Returns:
        ``FrozenTokenizerPolicy`` recording the winning policy and ``shared_ctts_cap`` flag.

    Examples:
        >>> callable(select_blind_unigram_policy)
        True
    """
    streams = _build_dev_policy_streams(lampeter_dir=lampeter_dir)
    raw_rows: list[tuple[str, ControlDataset, int, float, float, float, int]] = []
    for sname, ds, cap_t in streams:
        seg_auto, _ = fit_unigram_for_policy(
            ds.train_passages, policy="auto", max_width=ds.max_code_length
        )
        seg_192, _ = fit_unigram_for_policy(
            ds.train_passages, policy="fixed_192", max_width=ds.max_code_length
        )
        seg_mdl, mdl_v = select_mdl_unigram_vocab(
            ds.train_passages, max_width=ds.max_code_length
        )
        raw_rows.append(
            (
                sname,
                ds,
                cap_t,
                _eval_seg_bf1(ds, seg_auto),
                _eval_seg_bf1(ds, seg_192),
                _eval_seg_bf1(ds, seg_mdl),
                mdl_v,
            )
        )

    mean_auto = sum(r[3] for r in raw_rows) / float(len(raw_rows))
    mean_192 = sum(r[4] for r in raw_rows) / float(len(raw_rows))
    mean_mdl = sum(r[5] for r in raw_rows) / float(len(raw_rows))
    best_mean = max(mean_auto, mean_192, mean_mdl)
    if best_mean - mean_auto <= 0.1:
        winner: BlindVocabPolicy = "auto"
    elif mean_mdl >= mean_192:
        winner = "mdl"
    else:
        winner = "fixed_192"

    scores: list[DevPolicyStreamScore] = []
    raw_losses: list[float] = []
    for sname, ds, cap_t, f_auto, f_192, f_mdl, mdl_v in raw_rows:
        uncapped = f_auto if winner == "auto" else (f_192 if winner == "fixed_192" else f_mdl)
        seg_cap, _ = fit_unigram_for_policy(
            ds.train_passages,
            policy=winner,
            max_width=ds.max_code_length,
            ctts_cap_target=cap_t,
        )
        capped = _eval_seg_bf1(ds, seg_cap)
        loss = uncapped - capped
        raw_losses.append(loss)
        scores.append(
            DevPolicyStreamScore(
                stream_name=sname,
                ctts_cap_target=cap_t,
                auto_bf1=round(f_auto, 4),
                fixed_192_bf1=round(f_192, 4),
                mdl_bf1=round(f_mdl, 4),
                mdl_vocab=mdl_v,
                winner_uncapped_bf1=round(uncapped, 4),
                winner_capped_bf1=round(capped, 4),
                cap_loss_pts=round(loss, 4),
            )
        )
    max_loss_raw = max(raw_losses)
    return FrozenTokenizerPolicy(
        winning_policy=winner,
        shared_ctts_cap=(max_loss_raw <= 1.0),
        mean_auto_bf1=round(mean_auto, 4),
        mean_fixed_192_bf1=round(mean_192, 4),
        mean_mdl_bf1=round(mean_mdl, 4),
        max_cap_loss_pts=round(max_loss_raw, 4),
        stream_scores=tuple(scores),
    )


def _ratio_opt(matched: int, total: int) -> float | None:
    return None if total <= 0 else float(matched) / float(total)


def compute_directional_metrics(
    predicted: Sequence[OccurrenceSpan],
    gold: Sequence[OccurrenceSpan],
) -> DirectionalAccuracy:
    """Compute exact occurrence accuracy by code width, reading length, and key directions.

    Tracks exact recovery on ``8->1`` (8-digit code to 1-letter reading), ``1->8`` (1-digit
    code to 8-letter reading), and ``8->8`` (8-digit code to 8-letter reading), plus full
    per-width histograms over non-null gold occurrences.

    Args:
        predicted: Predicted spans in raw-glyph document coordinates.
        gold: Gold spans in raw-glyph document coordinates.

    Returns:
        Frozen ``DirectionalAccuracy`` breakdown.

    Examples:
        >>> g = (OccurrenceSpan(0, 0, 8, "12345678", "e"), OccurrenceSpan(0, 8, 9, "0", "occasion"))
        >>> dm = compute_directional_metrics(g[:1], g)
        >>> dm.dir_8_to_1, dm.dir_1_to_8
        (1.0, 0.0)
    """
    pred_set = {(s.document, s.start, s.end, s.reading) for s in predicted}
    d81_m = d81_t = d18_m = d18_t = d88_m = d88_t = 0
    cw_m: Counter[int] = Counter()
    cw_t: Counter[int] = Counter()
    pw_m: Counter[int] = Counter()
    pw_t: Counter[int] = Counter()

    for sp in gold:
        if sp.is_null:
            continue
        hit = (sp.document, sp.start, sp.end, sp.reading) in pred_set
        cw = len(sp.code)
        pw = len(sp.reading)
        cw_t[cw] += 1
        pw_t[pw] += 1
        if hit:
            cw_m[cw] += 1
            pw_m[pw] += 1
        if cw == 8 and pw == 1:
            d81_t += 1
            d81_m += int(hit)
        elif cw == 1 and pw == 8:
            d18_t += 1
            d18_m += int(hit)
        elif cw == 8 and pw == 8:
            d88_t += 1
            d88_m += int(hit)

    return DirectionalAccuracy(
        dir_8_to_1=_ratio_opt(d81_m, d81_t),
        dir_8_to_1_matched=d81_m,
        dir_8_to_1_total=d81_t,
        dir_1_to_8=_ratio_opt(d18_m, d18_t),
        dir_1_to_8_matched=d18_m,
        dir_1_to_8_total=d18_t,
        dir_8_to_8=_ratio_opt(d88_m, d88_t),
        dir_8_to_8_matched=d88_m,
        dir_8_to_8_total=d88_t,
        by_code_width=MappingProxyType({w: (cw_m[w], cw_t[w]) for w in sorted(cw_t)}),
        by_plain_width=MappingProxyType({w: (pw_m[w], pw_t[w]) for w in sorted(pw_t)}),
    )


def directional_to_json(dm: DirectionalAccuracy) -> dict[str, object]:
    """Serialize ``DirectionalAccuracy`` with string map keys for clean RFC-8259 JSON.

    Examples:
        >>> g = (OccurrenceSpan(0, 0, 8, "12345678", "e"),)
        >>> directional_to_json(compute_directional_metrics(g, g))["dir_8_to_1"]
        1.0
    """
    return {
        "dir_8_to_1": None if dm.dir_8_to_1 is None else round(dm.dir_8_to_1, 4),
        "dir_8_to_1_matched": dm.dir_8_to_1_matched,
        "dir_8_to_1_total": dm.dir_8_to_1_total,
        "dir_1_to_8": None if dm.dir_1_to_8 is None else round(dm.dir_1_to_8, 4),
        "dir_1_to_8_matched": dm.dir_1_to_8_matched,
        "dir_1_to_8_total": dm.dir_1_to_8_total,
        "dir_8_to_8": None if dm.dir_8_to_8 is None else round(dm.dir_8_to_8, 4),
        "dir_8_to_8_matched": dm.dir_8_to_8_matched,
        "dir_8_to_8_total": dm.dir_8_to_8_total,
        "by_code_width": {str(k): list(v) for k, v in dm.by_code_width.items()},
        "by_plain_width": {str(k): list(v) for k, v in dm.by_plain_width.items()},
    }


def convert_to_given_codes_control(ds: ControlDataset) -> ControlDataset:
    """Return a copy of ``ds`` with whitespace inserted at exact gold code boundaries.

    Examples:
        >>> callable(convert_to_given_codes_control)
        True
    """
    if ds.boundaries == "codes":
        return ds
    tr_p = (" ".join(sp.code for sp in ds.train_gold),)
    va_p = (" ".join(sp.code for sp in ds.val_gold),)
    te_p = (" ".join(sp.code for sp in ds.test_gold),)
    return replace(
        ds,
        boundaries="codes",
        train_passages=tr_p,
        val_passages=va_p,
        test_passages=te_p,
    )
