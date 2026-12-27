"""Keep the learned escape rate between its floor and its limit and refuse CPU rescues.

An escape reads one glyph without a key entry. Each start below gives every letter one code.
The null unit has other codes, but the null rates are zero, so it reads nothing.

- Page ``1212``, letters read ``12``: only an escape reaches the position after the first
  glyph. At a zero escape rate that position has no mass (flag 32).
- Pages ``12341234`` and ``55``, letters read ``5``: only escapes cross the first page, four
  in a row below each ``1234``. The null unit gives ``1234`` an emission of 1 without mass,
  and the kernels take their scale from it. At a rate of ``1e-60`` the four escapes fall more
  than 500 nats below that scale, and the exponent guard stops the lane (flag 8).
"""

from __future__ import annotations

from collections import Counter
from itertools import pairwise
from random import Random

import numpy as np
import pytest
import torch
from attrs import define, evolve
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from cipher_methods.fast_gpu import BoundaryMode, CipherConfig, CipherSolution, solve_cipher
from cipher_methods.fast_gpu._wall2_squarem import (
    SquaremStats,
    SquaremWave,
    _eval_subset_objective,  # pyright: ignore[reportPrivateUsage]
    _project_candidate,  # pyright: ignore[reportPrivateUsage]
    _validate_ordinary_baselines,  # pyright: ignore[reportPrivateUsage]
)
from cipher_methods.fast_gpu._wall2_tc import (
    Wall2BatchData,
    Wall2BatchEvaluation,
    Wall2BatchParams,
    Wall2CompactOperator,
    build_wall2_compact_operator,
    prepare_wall2_batch,
    w2_tc_e_step,
)
from cipher_methods.fast_gpu.char_trie import (
    AtomicEscapeModel,
    CompiledReadingOperator,
    build_atomic_escape_model,
    build_char_trie_lm,
    compile_reading_operator,
)
from cipher_methods.fast_gpu.wall2_cohort import (
    LogspaceRescueMode,
    Wall2CohortConfig,
    Wall2CohortResult,
    Wall2RescueRefused,
    analyze_wall2_hills,
)
from cipher_methods.fast_gpu.wall2_model import Wall2Params, Wall2Run, build_wall2_runs

FLOOR = 1e-40
KERNEL_UNDERFLOW = 1e-295
CPU = torch.device("cpu")
CONFIG = Wall2CohortConfig(
    starts=1,
    max_updates=40,
    wave_size=1,
    regularization="none",
    pr1_inner_steps=0,
    fixed_sweeps=True,
    price_constructed_only=True,
    logspace_rescue="refuse",
)


@define(frozen=True, slots=True)
class Problem:
    """Pages, their single glyphs and repeated longer codes, and a two-letter language."""

    pages: tuple[str, ...]
    codes: tuple[str, ...]
    op: CompiledReadingOperator
    runs: tuple[Wall2Run, ...]
    occurrences: int
    ids: NDArray[np.int64]
    escape: AtomicEscapeModel


def _problem(*pages: str) -> Problem:
    found = Counter(p[i : i + w] for p in pages for w in range(1, 5) for i in range(len(p) - w + 1))
    kept = (code for code, count in found.items() if len(code) == 1 or count > 1)
    codes = tuple(sorted(kept, key=lambda code: (len(code), code)))
    escape = build_atomic_escape_model(pages)
    lm = build_char_trie_lm(["ab", "ba", "a", "b"], order=2, all_histories=True)
    op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True, compact_products=True)
    runs, count, ids = build_wall2_runs(pages, {c: i for i, c in enumerate(codes)}, 4, escape)
    return Problem(pages, codes, op, tuple(runs), count, ids, escape)


def _start(problem: Problem, letters: str, nulls: tuple[str, ...], escape: float) -> Wall2Params:
    op, codes = problem.op, problem.codes
    theta = np.zeros((len(codes), op.num_units), dtype=np.float64)
    theta[codes.index(letters)] = 1.0
    theta[:, op.null_unit] = 0.0
    theta[[codes.index(code) for code in nulls], op.null_unit] = 1.0 / len(nulls)
    weights = np.ones(op.num_lexical_units, dtype=np.float64)
    return Wall2Params(theta, weights, 0.0, 0.0, 0.0, escape)


def _pair_start(problem: Problem, escape: float) -> Wall2Params:
    return _start(problem, "12", ("1", "2"), escape)


def _random_start(problem: Problem, escape: float, seed: int = 1601) -> Wall2Params:
    op = problem.op
    theta = np.random.default_rng(seed).gamma(1.0, 1.0, (len(problem.codes), op.num_units))
    weights = np.where(op.is_multi_unit, 0.5, 1.0)
    return Wall2Params(theta / theta.sum(axis=0), weights, 0.0, 0.05, 0.05, escape)


def _batch(problem: Problem) -> tuple[Wall2CompactOperator, Wall2BatchData]:
    cop = build_wall2_compact_operator(problem.op, device=CPU)
    return cop, prepare_wall2_batch(problem.runs, problem.occurrences, device=CPU)


def _params(*starts: Wall2Params) -> Wall2BatchParams:
    return Wall2BatchParams.from_list(list(starts), device=CPU, lam=0.0)


def _e_step(
    problem: Problem, start: Wall2Params, rescue: LogspaceRescueMode
) -> Wall2BatchEvaluation:
    cop, batch = _batch(problem)
    return w2_tc_e_step(cop, batch, _params(start), escape_mode="on", rescue=rescue)


def _fit(
    problem: Problem, start: Wall2Params, cfg: Wall2CohortConfig, *, squarem: bool = False
) -> Wall2CohortResult:
    return analyze_wall2_hills(
        problem.op,
        problem.runs,
        problem.occurrences,
        problem.ids,
        problem.codes,
        problem.pages,
        cfg,
        escape_model=problem.escape,
        device="cpu",
        init_params_override=[start],
        squarem=squarem,
    )


def _solve(
    text: str, *, boundaries: BoundaryMode = "hidden", squarem: bool = False
) -> CipherSolution:
    config = CipherConfig(
        boundaries=boundaries,
        escape_mode="off" if boundaries == "codes" else "on",
        lm_topology="char_trie",
        mean_length_policy="mdl",
        max_code_length=2,
        max_unit_length=1,
        lm_order=2,
        starts=4,
        max_updates=40,
        seed=5,
        device="cpu",
    )
    reference = "the cat sat on the mat and the rat ran to the hat " * 4
    return solve_cipher(text, reference, config=config, squarem=squarem)


@pytest.mark.parametrize("squarem", [False, True])
def test_solver_cannot_explain_noise_by_ignoring_it(squarem: bool) -> None:
    """No key reads random digits. Without a limit, every start ignores nearly all of them."""
    fit = _solve("".join(Random(3).choices("0123456789", k=120)), squarem=squarem)
    assert len(fit.all_wall2_params) == 4
    assert max(params.rho_escape for params in fit.all_wall2_params) <= 0.05


def test_solver_ignores_each_glyph_type_with_the_same_probability() -> None:
    model = _solve("3141516" + "1121" * 12).escape_model
    assert model is not None
    unseen = "x"
    assert {model.prob(glyph) for glyph in ("1", "2", "3", "4", "5", "6", unseen)} == {1 / 7}


def test_solver_ignores_nothing_between_supplied_boundaries() -> None:
    fit = _solve("11 2 11 3 2 11 2 3 11 2 11 11 3 2 2 11", boundaries="codes")
    assert {params.rho_escape for params in fit.all_wall2_params} == {0.0}


def test_zero_escape_rate_raises_the_underflow_flag() -> None:
    problem = _problem("1212")
    assert 0 in _e_step(problem, _pair_start(problem, 0.0), "logspace").rescued_starts
    with pytest.raises(Wall2RescueRefused, match=r"flags=32 .* esc=0\.000e\+00"):
        _e_step(problem, _pair_start(problem, 0.0), "refuse")


def test_escape_rate_at_the_floor_keeps_every_position_alive() -> None:
    problem = _problem("1212")
    ev = _e_step(problem, _pair_start(problem, FLOOR), "refuse")
    assert not ev.flags.any()
    assert ev.rescued_starts == frozenset()
    assert FLOOR * problem.escape.oov_prob > KERNEL_UNDERFLOW


def test_four_forced_escapes_at_the_floor_stay_below_the_exponent_guard() -> None:
    problem = _problem("12341234", "55")
    with pytest.raises(Wall2RescueRefused, match=r"flags=8 "):
        _e_step(problem, _start(problem, "5", ("1234",), 1e-60), "refuse")
    ev = _e_step(problem, _start(problem, "5", ("1234",), FLOOR), "refuse")
    assert not ev.flags.any()
    assert ev.rescued_starts == frozenset()
    assert ev.escape_count.item() == pytest.approx(8.0)


@pytest.mark.parametrize("squarem", [False, True])
def test_fit_holds_a_falling_escape_rate_at_the_floor(squarem: bool) -> None:
    problem = _problem("1212")
    result = _fit(problem, _pair_start(problem, 0.0), CONFIG, squarem=squarem)
    assert result.all_params[0].rho_escape == FLOOR
    assert result.rescued_starts_ever == frozenset()


@pytest.mark.parametrize("squarem", [False, True])
def test_escape_cap_below_the_floor_wins(squarem: bool) -> None:
    problem = _problem("1212")
    cfg = evolve(CONFIG, max_updates=8, max_escape=1e-70, warmup_updates=0)
    result = _fit(problem, _pair_start(problem, 1e-70), cfg, squarem=squarem)
    assert result.all_params[0].rho_escape == 1e-70
    assert result.rescued_starts_ever == frozenset()


@pytest.mark.parametrize("squarem", [False, True])
def test_escape_off_stays_at_exact_zero(squarem: bool) -> None:
    problem = _problem("12122112", "2121")
    cfg = evolve(CONFIG, escape_mode="off")
    result = _fit(problem, _random_start(problem, 0.0), cfg, squarem=squarem)
    assert result.all_params[0].rho_escape == 0.0
    assert result.rescued_starts_ever == frozenset()


def test_objective_keeps_rising_while_the_floor_holds_the_rate() -> None:
    problem = _problem("12122112", "2121", "1122", "121212")
    point = _random_start(problem, 1e-35)
    one_update = evolve(CONFIG, max_updates=1, warmup_updates=0)
    objectives: list[float] = []
    rates: list[float] = []
    for _ in range(40):
        result = _fit(problem, point, one_update)
        point = result.all_params[0]
        objectives.append(result.analysis.summaries[0].objective)
        rates.append(point.rho_escape)
    assert min(rates) == rates[-1] == FLOOR
    held = rates.index(FLOOR)
    assert all(after >= before - 1e-12 for before, after in pairwise(objectives))
    assert objectives[-1] > objectives[held] + 1e-3


_RATE = st.floats(min_value=1e-40, max_value=0.05)


@given(_RATE, _RATE, _RATE, st.floats(1.0, 8.0))
def test_accelerated_step_keeps_the_escape_rate_between_floor_and_cap(
    base: float, one: float, two: float, alpha: float
) -> None:
    """A long step can point below zero. It must stop at the floor, as ordinary EM does."""
    problem = _problem("1212")
    cop, _ = _batch(problem)
    candidate = _project_candidate(
        cop,
        _params(_pair_start(problem, base)),
        _params(_pair_start(problem, one)),
        _params(_pair_start(problem, two)),
        torch.tensor([alpha], dtype=torch.float64),
        None,
        CONFIG,
        esc_free=True,
    )
    assert FLOOR <= candidate.rho_escape.item() <= CONFIG.max_escape


@settings(max_examples=25, deadline=None)
@given(
    st.lists(st.text("12", min_size=2, max_size=12), min_size=1, max_size=3),
    st.integers(0, 10_000),
)
def test_accelerated_fit_needs_no_rescue(pages: list[str], seed: int) -> None:
    problem = _problem(*pages)
    cfg = evolve(CONFIG, max_updates=60)
    result = _fit(problem, _random_start(problem, 0.02, seed), cfg, squarem=True)
    assert result.all_params[0].rho_escape >= FLOOR
    assert result.rescued_starts_ever == frozenset()


def _wave(problem: Problem, start: Wall2Params) -> SquaremWave:
    return SquaremWave([False], [0], _params(start), SquaremStats())


def test_refuse_mode_covers_the_scores_of_an_accelerated_step() -> None:
    problem = _problem("1212")
    cop, batch = _batch(problem)
    start = _pair_start(problem, 0.0)

    def score(rescue: LogspaceRescueMode) -> float:
        cfg = evolve(CONFIG, logspace_rescue=rescue)
        total = _eval_subset_objective(
            cop,
            batch,
            _params(start),
            None,
            cfg,
            sub_lanes=[0],
            wave_offset=0,
            rescued_ever=set(),
            state=_wave(problem, start),
        )
        return float(total.item())

    assert np.isfinite(score("logspace"))
    with pytest.raises(Wall2RescueRefused, match="w2_tc_e_step"):
        score("refuse")


def test_refuse_mode_covers_the_recheck_of_a_falling_score() -> None:
    """The recheck runs on the CPU, so refuse mode must stop there and name the lane."""
    problem = _problem("1212")
    cop, batch = _batch(problem)
    start = _pair_start(problem, 0.02)
    too_high = torch.tensor([1e6], dtype=torch.float64)

    def recheck(rescue: LogspaceRescueMode) -> list[int]:
        valid, _, _ = _validate_ordinary_baselines(
            cop,
            batch,
            _params(start),
            _params(start),
            too_high,
            None,
            None,
            evolve(CONFIG, logspace_rescue=rescue),
            [0],
            _wave(problem, start),
            update_idx=30,
            wave_offset=0,
            rescued_ever=set(),
        )
        return valid

    assert recheck("logspace") == [0]
    with pytest.raises(Wall2RescueRefused, match="squarem_baseline"):
        recheck("refuse")
