"""Check the optional language-model estimates and fitting schedules on tiny inputs."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest
import torch
from attrs import evolve
from hypothesis import given, settings
from hypothesis import strategies as st

from cipher_methods.fast_gpu._wall2_logspace import (
    SupportCache,
    wall2_structural_reachability,
)
from cipher_methods.fast_gpu.char_trie import (
    CompiledReadingOperator,
    build_atomic_escape_model,
    build_char_trie_lm,
    compile_reading_operator,
)
from cipher_methods.fast_gpu.ngram import (
    Smoothing,
    _mkn_discounts,  # pyright: ignore[reportPrivateUsage]
)
from cipher_methods.fast_gpu.wall2_cohort import (
    Wall2CohortConfig,
    Wall2CohortResult,
    _resolve_cohort_code_sigma,  # pyright: ignore[reportPrivateUsage]
    analyze_wall2_hills,
)
from cipher_methods.fast_gpu.wall2_model import (
    Wall2Params,
    build_wall2_runs,
    wall2_bruteforce_oracle,
)

_WORKS = (("a", "aba", "b", "aa", "a"), ("ab", "aa"))
_WORDS = tuple(word for work in _WORKS for word in work)
_UNITS = ("a", "b", "ab", "ba", "aba")
_PAGE = "0110100110"
_CODES = ("0", "1", "01", "10")


def _operator(order: int, smoothing: Smoothing, *, compact: bool) -> CompiledReadingOperator:
    lm = build_char_trie_lm(
        _WORDS, work_word_lists=_WORKS, order=order, all_histories=True, smoothing=smoothing
    )
    return compile_reading_operator(lm, _UNITS, compact_products=compact)


def _random_params(op: CompiledReadingOperator, codes: int, seed: int) -> Wall2Params:
    rng = np.random.default_rng(seed)
    theta = rng.gamma(1.0, 1.0, (codes, op.num_units))
    theta[0, rng.random(op.num_units) < 0.6] = 0.0
    weights = np.where(op.is_multi_unit, 0.5, 1.0)
    return Wall2Params(theta / theta.sum(axis=0), weights, 0.3, 0.1, 0.1, 0.02)


@given(st.lists(st.integers(1, 7), min_size=1, max_size=100))
def test_kneser_ney_discounts_fall_back_and_stay_in_range(counts: list[int]) -> None:
    discounts = _mkn_discounts(Counter({(i,): c for i, c in enumerate(counts)}))
    assert all(0.0 < d < limit for d, limit in zip(discounts, (1.0, 2.0, 3.0), strict=True))
    if not counts.count(1) or not counts.count(2):
        assert discounts == (0.75, 0.75, 0.75)


def test_unknown_smoothing_is_rejected() -> None:
    with pytest.raises(ValueError, match="smoothing"):
        build_char_trie_lm(_WORDS, order=2, smoothing="none")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("smoothing", ["fixed", "mkn"])
@pytest.mark.parametrize("order", [2, 3, 4])
def test_uncapped_models_keep_rare_histories_and_sum_to_one(
    order: int, smoothing: Smoothing
) -> None:
    lm = _operator(order, smoothing, compact=False).lm
    rare = tuple(lm.alphabet.index(c) for c in "ba"[: order - 1])
    assert rare in lm.contexts
    np.testing.assert_allclose(lm.char_trans.sum((0, 2)), 1.0, rtol=0, atol=1e-13)


@pytest.mark.parametrize("smoothing", ["fixed", "mkn"])
@pytest.mark.parametrize("order", [2, 3, 4])
def test_compact_products_give_the_same_operator(order: int, smoothing: Smoothing) -> None:
    plain = _operator(order, smoothing, compact=False)
    compact = _operator(order, smoothing, compact=True)
    assert plain.units == compact.units
    np.testing.assert_array_equal(plain.unit_slot_offsets, compact.unit_slot_offsets)
    np.testing.assert_array_equal(plain.slot_dst, compact.slot_dst)
    np.testing.assert_allclose(plain.p0, compact.p0, rtol=1e-14, atol=0)


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 10_000))
def test_packed_support_matches_enumeration(seed: int) -> None:
    op = _operator(3, "mkn", compact=True)
    escape = build_atomic_escape_model([_PAGE[:4]])
    runs, count, _ = build_wall2_runs([_PAGE[:4]], {c: i for i, c in enumerate(_CODES)}, 2, escape)
    params = _random_params(op, len(_CODES), seed)
    blocked = np.random.default_rng(seed + 1).random((count, op.num_units)) < 0.2
    tilt = np.where(blocked, math.inf, 0.0)
    exact = wall2_bruteforce_oracle(op, runs[0], count, params, tilt=tilt)
    support = SupportCache.from_operator(op)
    found = wall2_structural_reachability(op, runs, count, params, tilt=tilt, support=support)
    assert found.run_reachable == (exact.path_count > 0,)
    np.testing.assert_array_equal(found.occ_unit_reachable, exact.posterior > 0)


def test_support_of_another_operator_is_rejected() -> None:
    op, other = _operator(2, "fixed", compact=True), _operator(3, "fixed", compact=True)
    escape = build_atomic_escape_model([_PAGE])
    runs, count, _ = build_wall2_runs([_PAGE], {c: i for i, c in enumerate(_CODES)}, 2, escape)
    with pytest.raises(ValueError, match="another reading operator"):
        wall2_structural_reachability(
            op,
            runs,
            count,
            _random_params(op, len(_CODES), 1),
            support=SupportCache.from_operator(other),
        )


def test_single_glyphs_can_be_exempt_from_the_length_price() -> None:
    cfg = Wall2CohortConfig(price_constructed_only=True)
    device = torch.device("cpu")
    priced, _ = _resolve_cohort_code_sigma(("a", "bb", "aba"), 7, ("abab",), cfg, device)
    assert priced is not None
    np.testing.assert_allclose(
        priced, math.log(7) + math.log(2) * np.array([0, 2, 3]), rtol=0, atol=1e-14
    )


def _fit(cfg: Wall2CohortConfig, *, squarem: bool = False) -> Wall2CohortResult:
    op = _operator(2, "fixed", compact=False)
    escape = build_atomic_escape_model([_PAGE])
    runs, count, ids = build_wall2_runs([_PAGE], {c: i for i, c in enumerate(_CODES)}, 2, escape)
    return analyze_wall2_hills(
        op, runs, count, ids, _CODES, [_PAGE], cfg, escape_model=escape, squarem=squarem
    )


@pytest.mark.parametrize("squarem", [False, True])
def test_an_observer_sees_every_update_and_changes_nothing(squarem: bool) -> None:
    seen: list[tuple[str, int]] = []

    def watch(event: str, index: int) -> None:
        seen.append((event, index))

    cfg = Wall2CohortConfig(starts=3, max_updates=5, wave_size=2, warmup_updates=1)
    watched = _fit(evolve(cfg, observer=watch), squarem=squarem)
    silent = _fit(cfg, squarem=squarem)
    assert [i for e, i in seen if e == "update"] == [1, 2, 3, 4, 5] * 2
    assert [i for e, i in seen if e == "measured"] == [0, 2]
    assert torch.equal(watched.analysis.theta, silent.analysis.theta)


def test_fixed_sweeps_use_the_full_projection_budget() -> None:
    cfg = Wall2CohortConfig(starts=2, max_updates=3, wave_size=2, pr1_inner_steps=3, tolerance=1e9)
    early, full = _fit(cfg), _fit(evolve(cfg, fixed_sweeps=True))
    # Each update takes one more E-step after its projection sweeps. The end takes four
    # more sweeps and one certificate.
    assert early.analysis.e_steps == 3 * (1 + 1) + 1 + 1
    assert full.analysis.e_steps == 3 * (3 + 1) + 4 + 1
