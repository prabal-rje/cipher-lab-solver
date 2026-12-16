"""Exact zero-refit offline replay for Section 6 restart curves and selection rules.

Given a saved multi-start cohort of ``R`` attempted starts with per-start training objectives,
validation scores, termination statuses, and evaluated metrics, computes exact expected
recovery at any subset budget ``k in {1, 5, 20, 100}`` via hypergeometric order statistics
for i.i.d. starts and exact stratified-bin order statistics across the width-slope grid for
active MDL cohorts (zero Monte Carlo variance and zero extra solver runs).

File map:
- Typed records: ``StartRecord``, ``SelectorKind``, ``ReplayBudgetPoint``, ``ReplayCurve``.
- Ranking & exact combinatorics: ``rank_starts``, ``exact_budget_expectation``,
  ``build_replay_curve``.
- Stratified MDL slope-grid replay: ``stratified_start_indices``,
  ``stratified_budget_expectation``, ``build_stratified_replay_curve``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from attrs import define

# === Typed records ===

type SelectorKind = Literal["validation", "training"]


@define(frozen=True, slots=True)
class StartRecord:
    """Saved diagnostic and metric record for one attempted start in a cohort."""

    start_index: int
    status: str
    train_objective: float
    val_score: float | None
    metric_value: float
    val_informative: bool = True


@define(frozen=True, slots=True)
class ReplayBudgetPoint:
    """Exact conditional and unconditional recovery at subset budget ``k``."""

    budget_k: int
    expected_metric_given_valid: float | None
    expected_metric_unconditional: float | None
    all_failed_prob: float
    top_rank_win_prob: float
    std_metric_given_valid: float | None = None


@define(frozen=True, slots=True)
class ReplayCurve:
    """Full restart-budget replay summary for one selector rule."""

    selector: SelectorKind
    total_starts: int
    eligible_starts: int
    points: tuple[ReplayBudgetPoint, ...]
    forced_start_index: int | None = None


# === Deterministic ranking and exact hypergeometric replay ===


def _is_eligible(rec: StartRecord, selector: SelectorKind) -> bool:
    if rec.status not in ("stationary", "capped", "uncertified"):
        return False
    if not math.isfinite(rec.train_objective):
        return False
    if selector == "validation":
        return (
            rec.val_informative
            and rec.val_score is not None
            and math.isfinite(rec.val_score)
        )
    return True


def _rank_key(rec: StartRecord, selector: SelectorKind) -> tuple[float, int, float, int]:
    not_stationary = 0 if rec.status == "stationary" else 1
    if selector == "validation" and rec.val_score is not None:
        return (-float(rec.val_score), not_stationary, -rec.train_objective, rec.start_index)
    # Highest profiled training objective first; stationarity breaks exact ties only.
    return (-rec.train_objective, not_stationary, -rec.train_objective, rec.start_index)


def rank_starts(
    records: Sequence[StartRecord], selector: SelectorKind
) -> tuple[StartRecord, ...]:
    """Return eligible starts ordered best-first under ``selector`` using frozen tie rules.

    Examples:
        >>> a = StartRecord(0, "stationary", -10.0, -5.0, 0.9)
        >>> b = StartRecord(1, "stationary", -8.0, -6.0, 0.4)
        >>> [r.start_index for r in rank_starts([a, b], "validation")]
        [0, 1]
        >>> [r.start_index for r in rank_starts([a, b], "training")]
        [1, 0]
    """
    eligible = [r for r in records if _is_eligible(r, selector)]
    eligible.sort(key=lambda r: _rank_key(r, selector))
    return tuple(eligible)


def _unforced_rank_probs(
    ranked: Sequence[StartRecord], total_starts: int, budget_k: int
) -> tuple[list[tuple[float, float]], float, float]:
    denom = float(math.comb(total_starts, budget_k))
    n_failed = total_starts - len(ranked)
    all_fail_p = float(math.comb(n_failed, budget_k)) / denom if n_failed >= budget_k else 0.0
    weighted: list[tuple[float, float]] = []
    top_p = 0.0
    for rank, rec in enumerate(ranked, start=1):
        rem = total_starts - rank
        if rem < budget_k - 1:
            break
        prob = float(math.comb(rem, budget_k - 1)) / denom
        if rank == 1:
            top_p = prob
        weighted.append((prob, rec.metric_value))
    return weighted, all_fail_p, top_p


def _forced_rank_probs(
    ranked: Sequence[StartRecord],
    total_starts: int,
    budget_k: int,
    forced_start_index: int,
) -> tuple[list[tuple[float, float]], float, float]:
    forced_pos = next(
        (i for i, rec in enumerate(ranked) if rec.start_index == forced_start_index), None
    )
    if forced_pos is None:
        if budget_k == 1:
            return [], 1.0, 0.0
        return _unforced_rank_probs(ranked, total_starts - 1, budget_k - 1)
    denom = float(math.comb(total_starts - 1, budget_k - 1))
    weighted: list[tuple[float, float]] = []
    top_p = 0.0
    for rank, rec in enumerate(ranked[:forced_pos], start=1):
        if budget_k < 2:
            break
        rem = (total_starts - 1) - rank
        if rem < budget_k - 2:
            break
        prob = float(math.comb(rem, budget_k - 2)) / denom
        if rank == 1:
            top_p = prob
        weighted.append((prob, rec.metric_value))
    forced_rem = total_starts - (forced_pos + 1)
    forced_p = (
        float(math.comb(forced_rem, budget_k - 1)) / denom
        if forced_rem >= budget_k - 1
        else 0.0
    )
    if forced_pos == 0:
        top_p = forced_p
    weighted.append((forced_p, ranked[forced_pos].metric_value))
    return weighted, 0.0, top_p


def _summarize_weighted_moments(
    weighted: Sequence[tuple[float, float]],
    *,
    budget_k: int,
    all_fail_p: float,
    top_p: float,
    failed_metric: float | None,
) -> ReplayBudgetPoint:
    valid_mass = sum(p for p, _ in weighted)
    exp_sum = sum(p * m for p, m in weighted)
    cond = None if valid_mass <= 0.0 else exp_sum / valid_mass
    if cond is None:
        std_valid: float | None = None
    else:
        var_val = sum(p * (m - cond) * (m - cond) for p, m in weighted) / valid_mass
        std_valid = math.sqrt(max(0.0, var_val))
    if all_fail_p <= 0.0:
        uncond: float | None = exp_sum
    elif failed_metric is None:
        uncond = None
    else:
        uncond = exp_sum + all_fail_p * failed_metric
    return ReplayBudgetPoint(
        budget_k=budget_k,
        expected_metric_given_valid=cond,
        expected_metric_unconditional=uncond,
        all_failed_prob=all_fail_p,
        top_rank_win_prob=top_p,
        std_metric_given_valid=std_valid,
    )


def exact_budget_expectation(
    ranked: Sequence[StartRecord],
    *,
    total_starts: int,
    budget_k: int,
    failed_metric: float | None = None,
    forced_start_index: int | None = None,
) -> ReplayBudgetPoint:
    """Compute exact expected recovery and SD for a uniform ``k``-start subset without replacement.

    For 1-based rank ``r`` among ``R = total_starts`` attempted starts (with ``F = R - len(ranked)``
    ineligible starts placed after all eligible starts), the probability that rank ``r`` wins a
    random ``k``-start draw is ``C(R - r, k - 1) / C(R, k)``. When ``forced_start_index`` is given
    (for example warm start ``0``), that start is always included and ``k - 1`` remaining starts
    are drawn uniformly without replacement from the other ``R - 1`` starts.

    Args:
        ranked: Eligible starts ordered best-first (from ``rank_starts``).
        total_starts: Total attempted starts ``R`` in the saved cohort.
        budget_k: Subset size ``k`` with ``1 <= k <= total_starts``.
        failed_metric: Optional fallback value when all ``k`` drawn starts are ineligible.
            When ``None`` (default) and ``all_failed_prob > 0``, ``expected_metric_unconditional``
            is ``None`` ("n/a") rather than silently injecting ``0.0``.
        forced_start_index: Optional start index always retained in every subset (e.g., ``0``).

    Returns:
        ``ReplayBudgetPoint`` with exact conditional/unconditional expectations and search SD.

    Examples:
        >>> recs = [StartRecord(0, "stationary", -5.0, -2.0, 1.0),
        ...         StartRecord(1, "stationary", -6.0, -4.0, 0.0)]
        >>> pt1 = exact_budget_expectation(recs, total_starts=2, budget_k=1)
        >>> pt2 = exact_budget_expectation(recs, total_starts=2, budget_k=2)
        >>> pt1.expected_metric_given_valid, pt2.expected_metric_given_valid
        (0.5, 1.0)
        >>> round(pt1.std_metric_given_valid or 0.0, 6)
        0.5
    """
    if not (1 <= budget_k <= total_starts):
        raise ValueError(f"budget_k={budget_k} must lie in 1..{total_starts}")
    if forced_start_index is None:
        weighted, all_fail_p, top_p = _unforced_rank_probs(ranked, total_starts, budget_k)
    else:
        weighted, all_fail_p, top_p = _forced_rank_probs(
            ranked, total_starts, budget_k, forced_start_index
        )
    return _summarize_weighted_moments(
        weighted,
        budget_k=budget_k,
        all_fail_p=all_fail_p,
        top_p=top_p,
        failed_metric=failed_metric,
    )


def build_replay_curve(
    records: Sequence[StartRecord],
    *,
    selector: SelectorKind,
    budgets: Sequence[int] = (1, 5, 10, 20, 100, 1_000),
    failed_metric: float | None = None,
    forced_start_index: int | None = None,
) -> ReplayCurve:
    """Compute exact zero-refit restart curves for ``budgets`` under ``selector``.

    Examples:
        >>> recs = [StartRecord(i, "stationary", -float(i), -float(i), 1.0 if i == 0 else 0.0)
        ...         for i in range(4)]
        >>> curve = build_replay_curve(recs, selector="validation", budgets=(1, 2, 4))
        >>> [round(p.expected_metric_unconditional or 0.0, 4) for p in curve.points]
        [0.25, 0.5, 1.0]
    """
    total = len(records)
    if total < 1:
        raise ValueError("records must be nonempty")
    ranked = rank_starts(records, selector)
    pts = tuple(
        exact_budget_expectation(
            ranked,
            total_starts=total,
            budget_k=k,
            failed_metric=failed_metric,
            forced_start_index=forced_start_index,
        )
        for k in budgets
        if k <= total
    )
    return ReplayCurve(
        selector=selector,
        total_starts=total,
        eligible_starts=len(ranked),
        points=pts,
        forced_start_index=forced_start_index,
    )


# === Stratified slope-grid replay for active MDL cohorts ===


def stratified_start_indices(total_starts: int, budget_k: int) -> tuple[int, ...]:
    """Return ``budget_k`` deterministic indices spanning ``0..total_starts - 1`` evenly.

    Preserves the full width-slope range ``[-0.5, 4.5]`` of active MDL starts for any
    sub-budget ``1 <= budget_k <= total_starts`` (midpoint for ``budget_k == 1``, exact
    inclusive endpoints for ``budget_k >= 2``).

    Examples:
        >>> stratified_start_indices(10, 1)
        (4,)
        >>> stratified_start_indices(10, 4)
        (0, 3, 6, 9)
        >>> len(stratified_start_indices(1000, 100))
        100
    """
    if total_starts < 1:
        raise ValueError(f"total_starts must be positive (got {total_starts})")
    if not (1 <= budget_k <= total_starts):
        raise ValueError(f"budget_k={budget_k} must lie in 1..{total_starts}")
    if budget_k == total_starts:
        return tuple(range(total_starts))
    if budget_k == 1:
        return (round((total_starts - 1) / 2.0),)
    return tuple(
        round(j * (total_starts - 1) / float(budget_k - 1)) for j in range(budget_k)
    )


def _partition_strata(
    records: Sequence[StartRecord],
    budget_k: int,
    forced_start_index: int | None,
) -> list[tuple[StartRecord, ...]]:
    n = len(records)
    strata: list[tuple[StartRecord, ...]] = []
    for j in range(budget_k):
        lo = (j * n) // budget_k
        hi = ((j + 1) * n) // budget_k
        chunk = tuple(records[lo:hi])
        if forced_start_index is not None:
            hit = next((r for r in chunk if r.start_index == forced_start_index), None)
            if hit is not None:
                chunk = (hit,)
        strata.append(chunk)
    return strata


def _other_strata_worse_prob(
    stratum_ranks: Sequence[Sequence[int]], skip_stratum: int, rank: int
) -> float:
    prob = 1.0
    for m, m_ranks in enumerate(stratum_ranks):
        if m != skip_stratum:
            prob *= sum(1 for x in m_ranks if x > rank) / float(len(m_ranks))
    return prob


def _stratum_win_weights(
    strata: Sequence[tuple[StartRecord, ...]],
    rank_of: dict[int, int],
    fail_rank: int,
) -> tuple[list[tuple[float, float]], float, float]:
    stratum_ranks = [[rank_of.get(r.start_index, fail_rank) for r in st] for st in strata]
    all_fail_p = math.prod(
        sum(1 for rk in ranks if rk >= fail_rank) / float(len(ranks)) for ranks in stratum_ranks
    )
    weighted: list[tuple[float, float]] = []
    top_p = 0.0
    for j, st in enumerate(strata):
        inv_nj = 1.0 / float(len(st))
        for rec in st:
            rk = rank_of.get(rec.start_index, fail_rank)
            if rk >= fail_rank:
                continue
            prob = inv_nj * _other_strata_worse_prob(stratum_ranks, j, rk)
            if rk == 0:
                top_p = prob
            if prob > 0.0:
                weighted.append((prob, rec.metric_value))
    return weighted, all_fail_p, top_p


def stratified_budget_expectation(
    records_in_slope_order: Sequence[StartRecord],
    selector: SelectorKind,
    *,
    budget_k: int,
    failed_metric: float | None = None,
    forced_start_index: int | None = None,
) -> ReplayBudgetPoint:
    """Compute exact expected recovery drawing one start uniformly per slope stratum.

    Partitions ``records_in_slope_order`` (ordered along the MDL width-slope grid) into
    ``budget_k`` contiguous strata covering the full ``[-0.5, 4.5]`` slope range and
    computes exact closed-form winner probabilities across the independent stratum draws.

    Examples:
        >>> recs = [StartRecord(i, "stationary", -float(i), -float(i), 1.0 if i == 0 else 0.0)
        ...         for i in range(4)]
        >>> pt = stratified_budget_expectation(recs, "validation", budget_k=2)
        >>> round(pt.expected_metric_unconditional or 0.0, 4)
        0.5
    """
    total = len(records_in_slope_order)
    if not (1 <= budget_k <= total):
        raise ValueError(f"budget_k={budget_k} must lie in 1..{total}")
    ranked = rank_starts(records_in_slope_order, selector)
    rank_of = {rec.start_index: idx for idx, rec in enumerate(ranked)}
    strata = _partition_strata(records_in_slope_order, budget_k, forced_start_index)
    weighted, all_fail_p, top_p = _stratum_win_weights(strata, rank_of, len(ranked))
    return _summarize_weighted_moments(
        weighted,
        budget_k=budget_k,
        all_fail_p=all_fail_p,
        top_p=top_p,
        failed_metric=failed_metric,
    )


def build_stratified_replay_curve(
    records_in_slope_order: Sequence[StartRecord],
    *,
    selector: SelectorKind,
    budgets: Sequence[int] = (1, 5, 10, 20, 100, 1_000),
    failed_metric: float | None = None,
    forced_start_index: int | None = None,
) -> ReplayCurve:
    """Compute exact stratified slope-grid replay curves for active MDL cohorts.

    Examples:
        >>> recs = [StartRecord(i, "stationary", -float(i), -float(i), 1.0 if i == 0 else 0.0)
        ...         for i in range(4)]
        >>> curve = build_stratified_replay_curve(recs, selector="validation", budgets=(1, 2, 4))
        >>> [round(p.expected_metric_unconditional or 0.0, 4) for p in curve.points]
        [0.25, 0.5, 1.0]
    """
    total = len(records_in_slope_order)
    if total < 1:
        raise ValueError("records_in_slope_order must be nonempty")
    ranked = rank_starts(records_in_slope_order, selector)
    pts = tuple(
        stratified_budget_expectation(
            records_in_slope_order,
            selector,
            budget_k=k,
            failed_metric=failed_metric,
            forced_start_index=forced_start_index,
        )
        for k in budgets
        if k <= total
    )
    return ReplayCurve(
        selector=selector,
        total_starts=total,
        eligible_starts=len(ranked),
        points=pts,
        forced_start_index=forced_start_index,
    )
