"""True-key bound: fixed parameters, the cohort's own sweep schedule, ``theta`` never changes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from attrs import evolve

from benchmarks.paper_suite import store
from benchmarks.paper_suite.prepare import true_key_path
from benchmarks.paper_suite.solvers.em_arms import cohort_config
from benchmarks.paper_suite.solvers.em_problem import build_problem
from benchmarks.paper_suite.solvers.em_worker import EmRequest, em_payload, run_em
from benchmarks.paper_suite.solvers.true_key import (
    FixedParams,
    load_fixed_params,
    profile_fixed_params,
    save_fixed_params,
)
from benchmarks.paper_suite.spec import ArrivalMode, Block, Cut, Solver
from cipher_methods.fast_gpu.wall2_cohort import analyze_wall2_hills
from tests.differential.parity_inputs import (
    SEED,
    UPDATES,
    Run,
    as_output,
    parity_job,
    write_request,
)


def _selected(run: Run) -> FixedParams:
    best = run.result.selected_start
    folder = run.run_dir / "starts" / run.request.job_id
    return load_fixed_params((folder / f"start_{best:03d}.npz").read_bytes())


def test_zero_updates_equal_the_cohort_at_zero_updates(joint_run: Run) -> None:
    req = joint_run.request
    problem = build_problem(
        req.fit,
        req.eval,
        req.works,
        fixed=req.fixed,
        kp=req.kp,
        lm_order=req.lm_order,
        inventory=req.inventory,
        arm=req.arm,
    )
    params = _selected(joint_run).params
    theta = params.theta.copy()
    cfg = cohort_config(
        req.arm, starts=1, updates=0, seed=SEED, wave_size=1, arrival_mode=ArrivalMode.AUTO
    )
    four = profile_fixed_params(problem, params, cfg, "cpu")
    library = analyze_wall2_hills(
        problem.op,
        problem.lattice.runs,
        problem.lattice.occurrences,
        problem.lattice.ids,
        problem.alphabet.codes,
        req.fit,
        evolve(cfg, update_weights=False, update_channels=False),
        device="cpu",
        init_params_override=[params],
    )
    summary = library.analysis.summaries[0]
    assert (four.objective, four.dual_gap_sum, four.sweeps) == (
        summary.objective,
        summary.dual_gap_sum,
        4,
    )
    assert np.array_equal(params.theta, theta)


def test_true_key_job_gives_its_key_the_sweeps_of_one_fitted_start(
    joint_run: Run, tmp_path: Path
) -> None:
    job = parity_job(Solver.JOINT, Cut.HIDDEN, block=Block.TRUEKEY)
    save_fixed_params(tmp_path / true_key_path(job.job_id), _selected(joint_run))
    record = write_request(tmp_path, job)
    out = as_output(
        run_em(EmRequest.from_payload(em_payload(tmp_path, record)), device="cpu").to_json()
    )
    bound = store.as_record(out["true_key"])
    assert (out["mode"], out["config"], bound["sweeps"]) == (
        "true_key",
        record["config"],
        UPDATES + 4,
    )
    assert out["frozen_key"] == as_output(joint_run.result.to_json())["frozen_key"]
