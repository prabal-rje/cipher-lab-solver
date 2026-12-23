"""Refuse mode stops a fit on a kernel flag; the escape floor keeps the flags away.

Each start below gives every letter one code. The null unit has other codes, but the null
rates are zero, so it reads nothing.

- Page ``1212``, letters read ``12``: only an escape reaches the position after the first
  glyph. At a zero escape rate that position has no mass (flag 32).
- Pages ``12341234`` and ``55``, letters read ``5``: only escapes cross the first page, four
  in a row below each ``1234``. The null unit gives ``1234`` an emission of 1 without mass,
  and the kernels take their scale from it. At a rate of ``1e-60`` the four escapes fall more
  than 500 nats below that scale, and the exponent guard stops the lane (flag 8).
"""

from __future__ import annotations

from itertools import pairwise

import attrs
import numpy as np
import pytest
import torch

from benchmarks.paper_suite.solvers.em_arms import JOINT, arm_switches, cohort_config
from benchmarks.paper_suite.solvers.em_arms import initial_params as start_bank
from benchmarks.paper_suite.solvers.em_problem import EmProblem, build_problem
from benchmarks.paper_suite.spec import Ablation, ArrivalMode, Inventory, Solver
from cipher_methods.fast_gpu._wall2_tc import (
    Wall2BatchEvaluation,
    Wall2BatchParams,
    build_wall2_compact_operator,
    prepare_wall2_batch,
    w2_tc_e_step,
)
from cipher_methods.fast_gpu.char_trie import EscapeMode
from cipher_methods.fast_gpu.wall2_cohort import (
    LogspaceRescueMode,
    Wall2CohortConfig,
    Wall2CohortResult,
    Wall2RescueRefused,
    analyze_wall2_hills,
)
from cipher_methods.fast_gpu.wall2_model import Wall2Params

FLOOR = 1e-40
KERNEL_UNDERFLOW = 1e-295
NO_CONSISTENCY = arm_switches(Solver.JOINT, False, Ablation.NO_CONSISTENCY)
CPU = torch.device("cpu")


def _problem(*page: str) -> EmProblem:
    works = (("ab", "ba", "a", "b"),)
    return build_problem(
        page, page, works, fixed=False, kp=1, lm_order=2, inventory=Inventory(0, 0, 0), arm=JOINT
    )


def _start(problem: EmProblem, letters: str, nulls: tuple[str, ...], escape: float) -> Wall2Params:
    op, codes = problem.op, problem.alphabet.codes
    theta = np.zeros((len(codes), op.num_units), dtype=np.float64)
    theta[codes.index(letters)] = 1.0
    theta[:, op.null_unit] = 0.0
    theta[[codes.index(code) for code in nulls], op.null_unit] = 1.0 / len(nulls)
    weights = np.ones(op.num_lexical_units, dtype=np.float64)
    return Wall2Params(theta, weights, 0.0, 0.0, 0.0, escape)


def _pair_start(problem: EmProblem, escape: float) -> Wall2Params:
    return _start(problem, "12", ("1", "2"), escape)


def _e_step(
    problem: EmProblem, start: Wall2Params, rescue: LogspaceRescueMode
) -> Wall2BatchEvaluation:
    cop = build_wall2_compact_operator(problem.op, device=CPU)
    batch = prepare_wall2_batch(problem.lattice.runs, problem.lattice.occurrences, device=CPU)
    bp = Wall2BatchParams.from_list([start], device=CPU, lam=0.0)
    return w2_tc_e_step(cop, batch, bp, escape_mode="on", rescue=rescue)


def _config(updates: int, escape_mode: EscapeMode = "on", **changes: object) -> Wall2CohortConfig:
    cfg = cohort_config(
        NO_CONSISTENCY,
        starts=1,
        updates=updates,
        seed=1601,
        wave_size=1,
        arrival_mode=ArrivalMode.AUTO,
        logspace_rescue="refuse",
    )
    return attrs.evolve(cfg, escape_mode=escape_mode, **changes)


def _random_start(problem: EmProblem, escape: float) -> Wall2Params:
    bank = start_bank(NO_CONSISTENCY, problem.op, problem.alphabet.codes, seed=1601, starts=1)
    return attrs.evolve(bank[0], rho_escape=escape)


def _fit(problem: EmProblem, start: Wall2Params, cfg: Wall2CohortConfig) -> Wall2CohortResult:
    lattice = problem.lattice
    return analyze_wall2_hills(
        problem.op,
        lattice.runs,
        lattice.occurrences,
        lattice.ids,
        problem.alphabet.codes,
        problem.fit,
        cfg,
        escape_model=problem.alphabet.escape,
        device="cpu",
        init_params_override=[start],
    )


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
    assert FLOOR * problem.alphabet.escape.oov_prob > KERNEL_UNDERFLOW


def test_four_forced_escapes_at_the_floor_stay_below_the_exponent_guard() -> None:
    problem = _problem("12341234", "55")
    with pytest.raises(Wall2RescueRefused, match=r"flags=8 "):
        _e_step(problem, _start(problem, "5", ("1234",), 1e-60), "refuse")
    ev = _e_step(problem, _start(problem, "5", ("1234",), FLOOR), "refuse")
    assert not ev.flags.any()
    assert ev.rescued_starts == frozenset()
    assert ev.escape_count.item() == pytest.approx(8.0)


def test_fit_holds_a_falling_escape_rate_at_the_floor() -> None:
    problem = _problem("1212")
    result = _fit(problem, _pair_start(problem, 0.0), _config(40))
    assert result.all_params[0].rho_escape == FLOOR
    assert result.rescued_starts_ever == frozenset()


def test_escape_cap_below_the_floor_wins() -> None:
    problem = _problem("1212")
    cfg = _config(8, max_escape=1e-70, warmup_updates=0)
    result = _fit(problem, _pair_start(problem, 1e-70), cfg)
    assert result.all_params[0].rho_escape == 1e-70
    assert result.rescued_starts_ever == frozenset()


def test_escape_off_stays_at_exact_zero() -> None:
    problem = _problem("12122112", "2121")
    result = _fit(problem, _random_start(problem, 0.0), _config(40, "off"))
    assert result.all_params[0].rho_escape == 0.0
    assert result.rescued_starts_ever == frozenset()


def test_objective_keeps_rising_while_the_floor_holds_the_rate() -> None:
    problem = _problem("12122112", "2121", "1122", "121212")
    point = _random_start(problem, 1e-35)
    one_update = _config(1, warmup_updates=0)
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
