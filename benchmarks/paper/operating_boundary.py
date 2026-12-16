"""Section 6.3 empirical operating-boundary (N/V x homophony) control suite builder.

Constructs nested training-prefix controls on disjoint Lampeter English works across
target ``N/V`` levels and homophony degrees (2 or 4 equiprobable codes per reading),
paired with whole-code shuffles and matched hidden-boundary twins.

File map:
- Configuration & records: ``OperatingBoundarySpec``, ``BoundaryCell``.
- Builders: ``build_operating_boundary_cell``, ``build_operating_boundary_grid``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
from attrs import define

from cipher_methods.fast_gpu.ngram import BoundaryMode
from cipher_methods.fast_gpu.sdk import build_unit_inventory, segment_reference

from .controls import (
    _PLANTED_ALPHABET,  # pyright: ignore[reportPrivateUsage]
    ControlDataset,
    SplitManifest,
    _assign_disjoint_pools,  # pyright: ignore[reportPrivateUsage]
    _draw_unique_code,  # pyright: ignore[reportPrivateUsage]
    _pool_words,  # pyright: ignore[reportPrivateUsage]
    _realized_planted_stats,  # pyright: ignore[reportPrivateUsage]
    load_histcorp_works,
)
from .data_paths import resolve_lampeter_dir
from .metrics import OccurrenceSpan

# === Configuration and records ===

DEFAULT_NV_TARGETS: Final[tuple[float, ...]] = (3.0, 5.0, 6.5, 8.0, 20.0)
DEFAULT_HOMOPHONIES: Final[tuple[int, ...]] = (2, 4)
DEFAULT_SHUFFLE_NV: Final[tuple[float, ...]] = (3.0, 6.5, 20.0)
DEFAULT_HIDDEN_NV: Final[tuple[float, ...]] = (5.0, 8.0)


@define(frozen=True, slots=True)
class OperatingBoundarySpec:
    """Preregistered Section 6.3 operating-boundary grid specification."""

    nv_targets: tuple[float, ...] = DEFAULT_NV_TARGETS
    homophonies: tuple[int, ...] = DEFAULT_HOMOPHONIES
    key_seeds: tuple[int, ...] = (301, 302, 303, 304, 305)
    shuffle_nv: tuple[float, ...] = DEFAULT_SHUFFLE_NV
    hidden_nv: tuple[float, ...] = DEFAULT_HIDDEN_NV
    hidden_homophony: int = 2
    val_fraction: float = 0.15
    min_val_events: int = 16
    test_events: int = 850
    num_window_slots: int = 5
    split_seed: int = 20261206


@define(frozen=True, slots=True)
class BoundaryCell:
    """One instantiated cell of the Section 6.3 operating-boundary sweep."""

    cell_id: str
    target_nv: float
    realized_train_nv: float
    homophony: int
    key_seed: int
    boundaries: BoundaryMode
    shuffled: bool
    planted_vocab_size: int
    observed_train_vocab: int
    train_events: int
    val_events: int
    dataset: ControlDataset


# === Codebook and stream builders ===


def _widths_for_rank(rank: int, homophony: int) -> tuple[int, ...]:
    if homophony == 2:
        return (1, 4) if rank % 2 == 0 else (2, 3)
    if homophony == 4:
        return (1, 2, 3, 4) if rank % 2 == 0 else (2, 2, 3, 3)
    widths_cycle = (1, 4, 2, 3)
    return tuple(widths_cycle[(rank + j) % len(widths_cycle)] for j in range(homophony))


def _build_homophonic_codebook(
    units: Sequence[str],
    *,
    homophony: int,
    rng: np.random.Generator,
) -> dict[str, tuple[str, ...]]:
    """Assign ``homophony`` unique variable-width codes (widths 1..4) per reading unit."""
    used: set[str] = set()
    perm = [int(i) for i in rng.permutation(len(units))]
    width1_needed = sum(
        sum(1 for w in _widths_for_rank(rank, homophony) if w == 1)
        for rank in range(len(units))
    )
    if width1_needed > len(_PLANTED_ALPHABET):
        raise ValueError(
            f"homophony={homophony} with {len(units)} reading units requires "
            f"{width1_needed} width-1 codes, exceeding alphabet size {len(_PLANTED_ALPHABET)}"
        )
    codebook: dict[str, tuple[str, ...]] = {}
    for rank, u_idx in enumerate(perm):
        ws = _widths_for_rank(rank, homophony)
        codebook[units[u_idx]] = tuple(_draw_unique_code(w, used, rng) for w in ws)
    return codebook


def _render_sequence(
    events: Sequence[str],
    codebook: Mapping[str, tuple[str, ...]],
    *,
    boundaries: BoundaryMode,
    rng: np.random.Generator,
    shuffle_codes: bool = False,
) -> tuple[str, tuple[OccurrenceSpan, ...]]:
    """Encode events into either spaced codes or concatenated hidden-cut glyphs."""
    pairs: list[tuple[str, str]] = []
    for unit in events:
        opts = codebook[unit]
        code = opts[int(rng.integers(0, len(opts)))]
        pairs.append((code, unit))
    if shuffle_codes:
        order = [int(i) for i in rng.permutation(len(pairs))]
        pairs = [pairs[i] for i in order]

    pos = 0
    spans: list[OccurrenceSpan] = []
    for code, unit in pairs:
        spans.append(OccurrenceSpan(0, pos, pos + len(code), code, unit))
        pos += len(code)
    text = " ".join(c for c, _ in pairs) if boundaries == "codes" else "".join(c for c, _ in pairs)
    return text, tuple(spans)


def _take_events(
    words: Sequence[str],
    units: tuple[str, ...],
    count: int,
    *,
    slot: int = 0,
    num_slots: int = 1,
) -> tuple[str, ...]:
    seqs = segment_reference(words, units, 4)
    flat = [u for seq in seqs for u in seq]
    slots = max(1, num_slots)
    slot_len = len(flat) // slots
    start = (slot % slots) * slot_len
    if start + count > len(flat) or count > slot_len:
        raise ValueError(
            f"Requested {count} events in slot {slot}/{slots} "
            f"(slot_len={slot_len}, total={len(flat)})"
        )
    return tuple(flat[start : start + count])


def build_operating_boundary_cell(
    *,
    target_nv: float,
    homophony: int,
    key_seed: int,
    boundaries: BoundaryMode = "codes",
    shuffled: bool = False,
    val_events: int | None = None,
    val_fraction: float = 0.15,
    min_val_events: int = 16,
    test_events: int = 850,
    window_slot: int | None = None,
    num_window_slots: int = 5,
    split_seed: int = 20261206,
    lampeter_dir: Path | None = None,
    generator_units: Sequence[str] | None = None,
) -> BoundaryCell:
    """Build one Section 6.3 cell with nested train/val prefixes and disjoint per-key windows.

    Training prefix length is chosen ex ante as ``round(target_nv * V_planted)`` and validation
    scales proportionally by ``val_fraction`` (default 0.15, matching the SDK default) so low-N/V
    cells never leak extra held-out text. Each key slot reads from a disjoint slice of each pool;
    unshuffled cells nest strictly across ``N/V`` within each key, while shuffled cells draw
    independent whole-code permutations at each ``N/V`` level. The generator inventory is frozen
    at ``(max_unit_length=4, plain_units_per_length=2)`` unless overridden via ``generator_units``.

    Examples:
        >>> callable(build_operating_boundary_cell)
        True
    """
    resolved_lampeter = resolve_lampeter_dir() if lampeter_dir is None else lampeter_dir
    works = load_histcorp_works(resolved_lampeter, language="en")
    dev_w, tr_w, va_w, te_w, ref_w = _assign_disjoint_pools(
        works, seed=split_seed, counts=(6, 4, 2, 3)
    )
    ref_words = _pool_words(ref_w)
    units = (
        build_unit_inventory(
            ref_words,
            max_unit_length=4,
            plain_units_per_length=2,
            plain_units_by_length=None,
        )
        if generator_units is None
        else tuple(generator_units)
    )
    planted_v = len(units) * homophony
    train_n = max(len(units), round(target_nv * float(planted_v)))
    eff_val_n = (
        val_events if val_events is not None else max(min_val_events, round(val_fraction * train_n))
    )
    slot = (key_seed - 301) % max(1, num_window_slots) if window_slot is None else window_slot

    codebook = _build_homophonic_codebook(
        units, homophony=homophony, rng=np.random.default_rng(key_seed)
    )
    tr_ev = _take_events(_pool_words(tr_w), units, train_n, slot=slot, num_slots=num_window_slots)
    va_ev = _take_events(_pool_words(va_w), units, eff_val_n, slot=slot, num_slots=num_window_slots)
    te_ev = _take_events(
        _pool_words(te_w), units, test_events, slot=slot, num_slots=num_window_slots
    )

    # Identical RNG seeds ensure smaller N/V levels are exact nested prefixes of larger ones.
    tr_ct, tr_gold = _render_sequence(
        tr_ev,
        codebook,
        boundaries=boundaries,
        rng=np.random.default_rng(key_seed + 401),
        shuffle_codes=shuffled,
    )
    va_ct, va_gold = _render_sequence(
        va_ev,
        codebook,
        boundaries=boundaries,
        rng=np.random.default_rng(key_seed + 502),
        shuffle_codes=shuffled,
    )
    te_ct, te_gold = _render_sequence(
        te_ev,
        codebook,
        boundaries=boundaries,
        rng=np.random.default_rng(key_seed + 603),
        shuffle_codes=False,
    )
    obs_v = len({s.code for s in tr_gold})
    realized_nv = float(len(tr_gold)) / float(max(1, obs_v))
    weights = {
        u: {c: 1.0 / float(len(opts)) for c in opts} for u, opts in codebook.items()
    }
    stats = {
        **_realized_planted_stats(tr_gold, va_gold, te_gold),
        "planted_vocab_size": planted_v,
        "train_events": len(tr_gold),
        "val_events": len(va_gold),
        "window_slot": slot,
        "target_nv": target_nv,
        "realized_train_nv": round(realized_nv, 4),
        "homophony": homophony,
        "shuffled": int(shuffled),
    }
    manifest = SplitManifest(
        reference_works=tuple(w.work_id for w in ref_w),
        dev_works=tuple(w.work_id for w in dev_w),
        train_works=tuple(w.work_id for w in tr_w),
        val_works=tuple(w.work_id for w in va_w),
        test_works=tuple(w.work_id for w in te_w),
    )
    kind = "shuf" if shuffled else "real"
    cell_id = f"sec63_{boundaries}_{kind}_h{homophony}_nv{target_nv:g}_k{key_seed}"
    ds = ControlDataset(
        name=cell_id,
        language="en",
        boundaries=boundaries,
        max_code_length=4,
        max_unit_length=4,
        reference_words=ref_words,
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: sum(len(s.code) for s in tr_gold)},
        val_doc_lengths={0: sum(len(s.code) for s in va_gold)},
        test_doc_lengths={0: sum(len(s.code) for s in te_gold)},
        true_null_rate=0.0,
        true_code_weights=weights,
        split_manifest=manifest,
        realized_stats=stats,
    )
    return BoundaryCell(
        cell_id=cell_id,
        target_nv=target_nv,
        realized_train_nv=realized_nv,
        homophony=homophony,
        key_seed=key_seed,
        boundaries=boundaries,
        shuffled=shuffled,
        planted_vocab_size=planted_v,
        observed_train_vocab=obs_v,
        train_events=len(tr_gold),
        val_events=len(va_gold),
        dataset=ds,
    )


def _boundary_row(
    *, target_nv: float, homophony: int, key_seed: int, boundaries: BoundaryMode, shuffled: bool
) -> dict[str, object]:
    kind = "shuf" if shuffled else "real"
    return {
        "cell_id": f"sec63_{boundaries}_{kind}_h{homophony}_nv{target_nv:g}_k{key_seed}",
        "target_nv": target_nv,
        "homophony": homophony,
        "key_seed": key_seed,
        "boundaries": boundaries,
        "shuffled": shuffled,
    }


def enumerate_operating_boundary_manifest(
    spec: OperatingBoundarySpec | None = None,
) -> tuple[dict[str, object], ...]:
    """Enumerate all planned Section 6.3 cohorts without running any fits.

    Default spec produces 90 cohorts (50 given-code real + 30 paired shuffles + 10 hidden).

    Examples:
        >>> len(enumerate_operating_boundary_manifest())
        90
    """
    cfg = OperatingBoundarySpec() if spec is None else spec
    real_rows = [
        _boundary_row(
            target_nv=nv, homophony=hom, key_seed=ks, boundaries="codes", shuffled=False
        )
        for hom in cfg.homophonies
        for nv in cfg.nv_targets
        for ks in cfg.key_seeds
    ]
    shuf_rows = [
        _boundary_row(
            target_nv=nv, homophony=hom, key_seed=ks, boundaries="codes", shuffled=True
        )
        for hom in cfg.homophonies
        for nv in cfg.shuffle_nv
        for ks in cfg.key_seeds
    ]
    hid_rows = [
        _boundary_row(
            target_nv=nv,
            homophony=cfg.hidden_homophony,
            key_seed=ks,
            boundaries="hidden",
            shuffled=False,
        )
        for nv in cfg.hidden_nv
        for ks in cfg.key_seeds
    ]
    return tuple((*real_rows, *shuf_rows, *hid_rows))
