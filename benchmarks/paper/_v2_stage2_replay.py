"""Stage 2 Option A helpers: chunk reconstruction, PR1 replay, consensus, and LM hashing.

Isolates four critical scientific and evaluation subsystems for replay:
1. Exact passage chunking & lossless path reconstruction (fixing Pallotto 74/15/45 split counts).
2. Canonical PR1 lower-bound restart-subset replay with mark-stratum balance and full-budget parity.
3. Separated lexical / mark / empty consensus reporting (primary 0.80/0.45 + 3x3 sensitivity grid).
4. Deterministic alphabet, LM transition, and work-boundary provenance hashing.

File map:
- Passage chunking & reconstruction: ``chunk_passages_with_counts``,
  ``reconstruct_chunked_paths``.
- PR1 balanced subset replay: ``compute_stage2_replay_summary``.
- Separated consensus: ``compute_separated_consensus``.
- Provenance hashing: ``compute_work_boundaries_hash``, ``compute_lm_and_alphabet_hashes``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Final

from cipher_methods.fast_gpu.hills import (
    ELIGIBLE_START_STATUSES,
    profiled_training_lower_bound,
    train_start_rank_key,
)
from cipher_methods.fast_gpu.ngram import BoundaryMode
from cipher_methods.fast_gpu.optimizer import StartSummary
from cipher_methods.fast_gpu.sdk import (
    CONSENSUS_SENSITIVITY_AGREE_GRID,
    CONSENSUS_SENSITIVITY_POSTERIOR_GRID,
    CipherSolution,
    consensus_code_pins,
)

from .replay import stratified_start_indices

_PRIMARY_AGREE: Final[float] = 0.80
_PRIMARY_POSTERIOR: Final[float] = 0.45
_GROUP_A_REPLAY_BUDGETS: Final[tuple[int, ...]] = (1, 4, 16, 32, 64)
_GROUP_B_REPLAY_BUDGETS: Final[tuple[int, ...]] = (1, 8, 24, 48, 128)
_NON_LEXICAL_READINGS: Final[frozenset[str]] = frozenset({"", "_", "#", "?"})


def _round_opt(val: float | None, digits: int = 5) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


# === Exact passage chunking and lossless path reconstruction ===


def _chunk_one_hidden(text: str, max_len: int) -> list[str]:
    clean = "".join(text.split())
    if len(clean) <= max_len:
        return [clean]
    return [clean[i : i + max_len] for i in range(0, len(clean), max_len)]


def _chunk_one_codes(text: str, max_len: int) -> list[str]:
    toks = text.split()
    if len(toks) <= max_len:
        return [" ".join(toks)]
    return [" ".join(toks[i : i + max_len]) for i in range(0, len(toks), max_len)]


def chunk_passages_with_counts(
    passages: Sequence[str],
    boundaries: BoundaryMode,
    max_len: int,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Split passages exceeding ``max_len`` while recording exact chunk counts per original passage.

    Examples:
        >>> ch, cnt = chunk_passages_with_counts(["a" * 20, "xy"], "hidden", 16)
        >>> len(ch), cnt
        (3, (2, 1))
    """
    if max_len < 16:
        raise ValueError(f"max_len must be >= 16 (got {max_len})")
    chunks: list[str] = []
    counts: list[int] = []
    for p in passages:
        parts = (
            _chunk_one_codes(p, max_len) if boundaries == "codes" else _chunk_one_hidden(p, max_len)
        )
        chunks.extend(parts)
        counts.append(len(parts))
    return tuple(chunks), tuple(counts)


def reconstruct_chunked_paths(
    chunked_paths: Sequence[Sequence[tuple[str, str]]],
    counts: Sequence[int],
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Stitch decoded chunk paths back into exact original passage boundaries.

    Examples:
        >>> reconstruct_chunked_paths([[("ab", "e")], [("cd", "t")], [("xy", "a")]], (2, 1))
        ((('ab', 'e'), ('cd', 't')), (('xy', 'a'),))
    """
    if sum(counts) != len(chunked_paths):
        raise ValueError(
            f"Chunk count mismatch: sum(counts)={sum(counts)} != len(paths)={len(chunked_paths)}"
        )
    out: list[tuple[tuple[str, str], ...]] = []
    pos = 0
    for c in counts:
        merged: list[tuple[str, str]] = []
        for chunk in chunked_paths[pos : pos + c]:
            merged.extend(chunk)
        out.append(tuple(merged))
        pos += c
    return tuple(out)


# === Canonical PR1 restart-subset replay ===


def _start_init_meta(
    idx: int, total_starts: int, *, start_kind_used: str, has_space_unit: bool
) -> tuple[float | None, float]:
    slope = (
        round(-0.5 + 5.0 * float(idx) / float(max(1, total_starts - 1)), 6)
        if start_kind_used == "width_stratified"
        else None
    )
    if has_space_unit and total_starts >= 2:
        p_mark = 0.0 if idx % 2 == 0 else 0.5
    elif has_space_unit:
        p_mark = 0.5
    else:
        p_mark = 0.0
    return slope, p_mark


def _train_rank_key_for_sol(summary: StartSummary, sol: CipherSolution) -> tuple[float, int, int]:
    return train_start_rank_key(
        summary,
        glyphs=sol.train_glyphs,
        use_lower_bound=not sol.training_order_resolved,
    )


def _select_subset_winner(sol: CipherSolution, indices: Sequence[int], selector: str) -> int:
    eligible = [
        sol.summaries[i]
        for i in indices
        if sol.summaries[i].status in ELIGIBLE_START_STATUSES
        and math.isfinite(sol.summaries[i].objective)
    ]
    if not eligible:
        raise ValueError(f"Empty eligible start subset for selector={selector!r}, k={len(indices)}")
    if selector == "training":
        return min(eligible, key=lambda s: _train_rank_key_for_sol(s, sol)).index
    val_scores = sol.val_scores
    val_ok = [s for s in eligible if val_scores is not None and math.isfinite(val_scores[s.index])]
    if not val_ok or val_scores is None:
        raise ValueError(f"No finite validation scores in subset of size {len(indices)}")
    return min(
        val_ok,
        key=lambda s: (-float(val_scores[s.index]), *_train_rank_key_for_sol(s, sol)),
    ).index


def _subset_indices_for_budget(
    n_starts: int, budget_k: int, *, stratified: bool
) -> tuple[int, ...]:
    if budget_k >= n_starts:
        return tuple(range(n_starts))
    if stratified:
        return stratified_start_indices(n_starts, budget_k)
    return tuple(range(budget_k))


def _mark_balanced_k1_indices(n_starts: int, *, stratified: bool) -> tuple[int, ...]:
    if n_starts < 2:
        return (0,)
    if not stratified:
        return (0, 1)
    mid = stratified_start_indices(n_starts, 1)[0]
    partner = mid + 1 if mid + 1 < n_starts else mid - 1
    return tuple(sorted((mid, partner)))


def _all_starts_statistics(sol: CipherSolution, val_positions: int) -> list[dict[str, object]]:
    has_space = sol.char_trie_op is not None and sol.char_trie_op.space_unit >= 0
    total = len(sol.summaries)
    denom = float(max(1, val_positions)) * math.log(2.0)
    rows: list[dict[str, object]] = []
    for s in sol.summaries:
        slope, p_mark = _start_init_meta(
            s.index, total, start_kind_used=sol.start_kind_used, has_space_unit=has_space
        )
        lb = profiled_training_lower_bound(s, sol.train_glyphs)
        vs = None if sol.val_scores is None else float(sol.val_scores[s.index])
        vs_clean = vs if (vs is not None and math.isfinite(vs)) else None
        vbpg = None if vs_clean is None else -vs_clean / denom
        rows.append(
            {
                "start_index": s.index,
                "status": s.status,
                "eligible": s.status in ELIGIBLE_START_STATUSES and math.isfinite(s.objective),
                "init_slope": slope,
                "init_p_mark": p_mark,
                "train_objective": _round_opt(s.objective, 6),
                "dual_gap_sum": _round_opt(s.dual_gap_sum, 8),
                "train_lower_bound": _round_opt(lb, 6),
                "val_score": _round_opt(vs_clean, 6),
                "val_bits_per_glyph": _round_opt(vbpg, 6),
            }
        )
    return rows


def _grade_cached(
    idx: int,
    cache: dict[int, Mapping[str, float | None]],
    grade_start: Callable[[int], Mapping[str, float | None]],
) -> Mapping[str, float | None]:
    if idx not in cache:
        cache[idx] = grade_start(idx)
    return cache[idx]


def _build_subset_curve(
    sol: CipherSolution,
    budgets: Sequence[int],
    selector: str,
    *,
    stratified: bool,
    cache: dict[int, Mapping[str, float | None]],
    grade_start: Callable[[int], Mapping[str, float | None]],
) -> list[dict[str, object]]:
    n_starts = len(sol.summaries)
    out: list[dict[str, object]] = []
    for k in budgets:
        idxs = _subset_indices_for_budget(n_starts, k, stratified=stratified)
        win = _select_subset_winner(sol, idxs, selector)
        graded = _grade_cached(win, cache, grade_start)
        out.append(
            {
                "budget_k": k,
                "subset_indices": list(idxs),
                "winner_start": win,
                "primary_metric": _round_opt(graded.get("primary"), 6),
                "graded": {mk: _round_opt(mv, 6) for mk, mv in graded.items()},
            }
        )
    return out


def compute_stage2_replay_summary(
    sol: CipherSolution,
    *,
    val_positions: int,
    reported_primary_metric: float | None,
    grade_start: Callable[[int], Mapping[str, float | None]],
    is_group_b: bool,
) -> dict[str, object]:
    """Compute canonical PR1 balanced-subset replay and assert full-budget winner parity.

    Examples:
        >>> callable(compute_stage2_replay_summary)
        True
    """
    n_starts = len(sol.summaries)
    base_b = _GROUP_B_REPLAY_BUDGETS if is_group_b else _GROUP_A_REPLAY_BUDGETS
    budgets = tuple(sorted({k for k in base_b if k <= n_starts} | {n_starts}))
    stratified = sol.start_kind_used == "width_stratified"
    cache: dict[int, Mapping[str, float | None]] = {}
    if reported_primary_metric is not None:
        cache[sol.best_start] = {"primary": reported_primary_metric}
    tr_curve = _build_subset_curve(
        sol, budgets, "training", stratified=stratified, cache=cache, grade_start=grade_start
    )
    val_curve = _build_subset_curve(
        sol, budgets, "validation", stratified=stratified, cache=cache, grade_start=grade_start
    )
    pair_idxs = _mark_balanced_k1_indices(n_starts, stratified=stratified)
    pair_vals: list[float] = []
    for pi in pair_idxs:
        gv = _grade_cached(pi, cache, grade_start).get("primary")
        if gv is not None and math.isfinite(gv):
            pair_vals.append(float(gv))
    full_entry = tr_curve[-1]
    full_win = full_entry["winner_start"]
    full_matches_best = full_win == sol.best_start
    full_metric = full_entry["primary_metric"]
    parity_ok = (
        full_matches_best
        and reported_primary_metric is not None
        and isinstance(full_metric, (int, float))
        and abs(float(full_metric) - round(float(reported_primary_metric), 6)) <= 1e-5
    )
    if not full_matches_best or not parity_ok:
        raise RuntimeError(
            f"Replay full-budget mismatch: winner={full_win} vs best={sol.best_start}, "
            f"metric={full_metric} vs reported={reported_primary_metric}"
        )
    return {
        "sampling_mode": (
            "deterministic_stratified_subset_diagnostic"
            if stratified
            else "deterministic_prefix_subset_diagnostic"
        ),
        "ranking_rule": (
            "profiled_pr1_lower_bound_v2"
            if not sol.training_order_resolved
            else "profiled_pr1_objective_v2"
        ),
        "total_starts": n_starts,
        "train_glyphs": sol.train_glyphs,
        "val_scored_positions": val_positions,
        "best_start": sol.best_start,
        "best_val_start": val_curve[-1]["winner_start"],
        "train_matches_val_winner": val_curve[-1]["winner_start"] == sol.best_start,
        "full_budget_matches_best_start": full_matches_best,
        "full_budget_grade_parity_ok": parity_ok,
        "mark_balanced_k1_indices": list(pair_idxs),
        "mark_balanced_k1_mean_primary": (
            _round_opt(sum(pair_vals) / float(len(pair_vals)), 6) if pair_vals else None
        ),
        "decoded_unique_starts": sorted(cache.keys()),
        "subset_train_curve": tr_curve,
        "subset_val_curve": val_curve,
        "all_starts": _all_starts_statistics(sol, val_positions),
    }


# === Separated lexical / mark / empty consensus reporting ===


def _split_pin_counts(pins: Mapping[str, str]) -> dict[str, int]:
    lex = sum(1 for u in pins.values() if u not in _NON_LEXICAL_READINGS)
    mark = sum(1 for u in pins.values() if u == "_")
    empty = sum(1 for u in pins.values() if u == "")
    return {
        "cons_lexical": lex,
        "cons_mark": mark,
        "cons_empty": empty,
        "cons_nonempty_incl_mark": lex + mark,
    }


def compute_separated_consensus(sol: CipherSolution) -> dict[str, object]:
    """Compute primary (0.80/0.45) and 3x3 sensitivity consensus counts separated by reading kind.

    Examples:
        >>> callable(compute_separated_consensus)
        True
    """
    primary_pins = consensus_code_pins(
        sol,
        top_k=10,
        min_agree=_PRIMARY_AGREE,
        min_posterior=_PRIMARY_POSTERIOR,
        min_count=3,
        allow_null=True,
    )
    primary_counts = _split_pin_counts(primary_pins)
    grid: dict[str, dict[str, object]] = {}
    for agree in CONSENSUS_SENSITIVITY_AGREE_GRID:
        for post in CONSENSUS_SENSITIVITY_POSTERIOR_GRID:
            key = f"agree_{agree:.2f}_post_{post:.2f}"
            pins = consensus_code_pins(
                sol,
                top_k=10,
                min_agree=agree,
                min_posterior=post,
                min_count=3,
                allow_null=True,
            )
            counts = _split_pin_counts(pins)
            grid[key] = {
                "min_agree": agree,
                "min_posterior": post,
                **counts,
            }
    return {
        **primary_counts,
        "consensus_rule": "top10_pr1_train_v2_agree080_post045",
        "consensus_primary_pins": dict(sorted(primary_pins.items())),
        "consensus_sensitivity": grid,
    }


# === Provenance hashing for Package D and Stress 1k ===


def compute_work_boundaries_hash(
    reference_words: Sequence[str],
    reference_works: Sequence[Sequence[str]] | None,
) -> str:
    """Hash work-boundary segmentation structure deterministically.

    Examples:
        >>> len(compute_work_boundaries_hash(["a", "b"], [["a"], ["b"]]))
        64
    """
    if reference_works is None:
        sig = f"continuous:{len(reference_words)}"
    else:
        lengths = ",".join(str(len(w)) for w in reference_works)
        sig = f"works:{len(reference_works)}:{lengths}"
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()


def compute_lm_and_alphabet_hashes(sol: CipherSolution) -> tuple[str | None, str | None]:
    """Return canonical ``(alphabet_hash, lm_hash)`` from a compiled Wall 2 ``CipherSolution``.

    Examples:
        >>> callable(compute_lm_and_alphabet_hashes)
        True
    """
    op = sol.char_trie_op
    if op is None:
        return None, None
    lm = op.lm
    alpha_h = hashlib.sha256("\n".join(lm.alphabet).encode("utf-8")).hexdigest()
    h = hashlib.sha256()
    h.update("\n".join(lm.alphabet).encode("utf-8"))
    h.update(repr(lm.contexts).encode("utf-8"))
    h.update(lm.char_trans.tobytes())
    h.update(lm.interior_char_trans.tobytes())
    return alpha_h, h.hexdigest()
