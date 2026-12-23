"""Fake-clock simulations of the launcher against a fake Modal that bills its containers.

Each test runs ``launch.dispatch`` on a run folder with a fake clock, so hours of
simulated calls take well under a second. No test makes a Modal call.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.paper_suite import cli, cost, store
from benchmarks.paper_suite.matrix import FIXED_CUTS, em_job, sa_job
from benchmarks.paper_suite.modal_app import backend, billing, launch
from benchmarks.paper_suite.modal_app.billing import Ledger
from benchmarks.paper_suite.modal_app.launch import (
    ABORT_FRACTION,
    EXIT_ABORT,
    EXIT_BUDGET,
    EXIT_FAILED,
    Outcome,
)
from benchmarks.paper_suite.spec import (
    INVENTORY_B,
    Archive,
    Block,
    Cut,
    DecodeJob,
    Mode,
    Plan,
    Resource,
    Solver,
    is_gpu,
)
from tests.sim.fakes import Behavior, FakeClock, FakeModal, FakeWorkers, at_estimate, write_requests

ROOT = Path(__file__).resolve().parents[2]


def _smoke(run_dir: Path) -> Plan:
    """Plan the smoke run on 2 GPU and 2 CPU containers, and write its requests."""
    argv = ["plan", "--mode", "smoke", "--inventory", "150-150-150", "--max-usd", "15"]
    assert cli.main([*argv, "--run-dir", str(run_dir), "--gpus", "2", "--cpus", "2"]) == 0
    plan = cli.load_plan(run_dir)
    write_requests(run_dir, plan)
    return plan


def _dispatch(run_dir: Path, plan: Plan, fake: FakeModal) -> Outcome:
    run, scan = launch.load_run(run_dir, plan, stage=2, execute=True)
    assert scan.missing == ()
    return launch.dispatch(run, fake, FakeWorkers(), fake.clock, Ledger.of(run_dir))


def _events(run_dir: Path, kind: str) -> list[dict[str, object]]:
    return [event for event in Ledger.of(run_dir).events() if event["event"] == kind]


def _spent(run_dir: Path) -> float:
    return billing.spent_usd(Ledger.of(run_dir).events())


def _peaks(run_dir: Path) -> dict[bool, int]:
    """Return the most calls that ran at once on GPU (``True``) and on CPU (``False``)."""
    running = {True: 0, False: 0}
    peaks = {True: 0, False: 0}
    for event in Ledger.of(run_dir).events():
        if event["event"] not in ("spawn", "result", "cancel"):
            continue
        gpu = is_gpu(Resource(store.text_field(event, "resource")))
        running[gpu] += 1 if event["event"] == "spawn" else -1
        peaks[gpu] = max(peaks[gpu], running[gpu])
    return peaks


def _run_hung(run_dir: Path) -> tuple[Plan, str, FakeModal, Outcome]:
    """Three fits on one GPU and three CTTS runs, capped at their P90 sum; one fit hangs."""
    cells = ((Archive.BAGNO, Cut.HIDDEN), (Archive.LABBE, Cut.HIDDEN), (Archive.ZODIAC, Cut.GIVEN))
    fits = [em_job(Block.MAIN, archive, Solver.JOINT, cut) for archive, cut in cells]
    runs = [sa_job(Block.MAIN, Archive.BAGNO, Solver.CTTS, cut, 5) for cut in FIXED_CUTS]
    jobs = (*fits, *runs)
    plan = Plan(Mode.SMOKE, INVENTORY_B, (1601,), sum(map(billing.p90_usd, jobs)), 1, 2, jobs)
    write_requests(run_dir, plan)
    hung = fits[0].job_id
    estimate = at_estimate(plan)
    fake = FakeModal(
        FakeClock(), lambda job, n: Behavior(6000.0) if job == hung else estimate(job, n)
    )
    return plan, hung, fake, _dispatch(run_dir, plan, fake)


def test_hard_abort_at_97_percent(tmp_path: Path) -> None:
    plan, hung, fake, outcome = _run_hung(tmp_path)
    (abort,) = _events(tmp_path, "abort")
    threshold = ABORT_FRACTION * plan.max_usd
    assert outcome.code == EXIT_ABORT
    assert threshold <= store.float_field(abort, "accrued_usd") < threshold + 0.01
    assert fake.cancelled == [hung]
    assert fake.bill() <= _spent(tmp_path) <= plan.max_usd
    assert dict(outcome.failed)[hung] == "cancelled"


def test_no_spawn_after_the_abort(tmp_path: Path) -> None:
    plan, hung, fake, outcome = _run_hung(tmp_path)
    (abort,) = _events(tmp_path, "abort")
    never = {job.job_id for job in plan.jobs[1:3]}
    assert all(at <= store.float_field(abort, "at") for at, _ in fake.spawns)
    assert {job_id for _, job_id in fake.spawns} == {job.job_id for job in plan.jobs} - never
    assert {j for j, reason in outcome.failed if reason == "not dispatched: hard abort"} == never
    run, _ = launch.load_run(tmp_path, plan, stage=2)
    assert {job.job_id for job in run.todo} == never | {hung}
    assert launch.launch_problem(run, _spent(tmp_path)) is not None
    again = FakeModal(fake.clock, at_estimate(plan))
    relaunch = launch.dispatch(run, again, FakeWorkers(), again.clock, Ledger.of(tmp_path))
    assert (relaunch.spawned, again.spawns) == (0, [])


def test_admission_holds_back_a_job_whose_p90_does_not_fit(tmp_path: Path) -> None:
    jobs = tuple(sa_job(Block.MAIN, Archive.BAGNO, Solver.CTTS, cut, 5) for cut in FIXED_CUTS)
    plan = Plan(Mode.SMOKE, INVENTORY_B, (1601,), 2.5 * billing.p90_usd(jobs[0]), 1, 3, jobs)
    write_requests(tmp_path, plan)
    run, _ = launch.load_run(tmp_path, plan, stage=2)
    assert launch.launch_problem(run, 0.0) is not None
    fake = FakeModal(FakeClock(), at_estimate(plan))
    outcome = launch.dispatch(run, fake, FakeWorkers(), fake.clock, Ledger.of(tmp_path))
    held = max(job.job_id for job in jobs)
    assert (outcome.code, len(fake.spawns), _events(tmp_path, "abort")) == (EXIT_BUDGET, 2, [])
    assert outcome.failed == ((held, "not admitted: the cap leaves no room for its P90"),)


def test_resume_after_a_complete_run_dispatches_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _smoke(tmp_path)
    clock = FakeClock()
    first = _dispatch(tmp_path, plan, FakeModal(clock, at_estimate(plan)))
    assert (first.code, len(first.completed)) == (0, len(plan.jobs))
    again = FakeModal(clock, at_estimate(plan))
    second = _dispatch(tmp_path, plan, again)
    assert (second.code, second.spawned, again.spawns) == (0, 0, [])

    def no_modal(*_: object) -> Outcome:
        raise AssertionError("the launcher started the Modal app")

    monkeypatch.setattr(backend, "run_on_modal", no_modal)
    capsys.readouterr()
    assert cli.main(["run", "--run-dir", str(tmp_path), "--stage", "2", "--execute"]) == 0
    assert "nothing to dispatch" in capsys.readouterr().out


def test_one_failure_leaves_the_other_jobs_running(tmp_path: Path) -> None:
    plan = _smoke(tmp_path)
    decode = next(job for job in plan.jobs if isinstance(job, DecodeJob))
    source = decode.source_job_id
    flaky = next(job.job_id for job in plan.jobs if job.resource == Resource.CTTS and job.stage)
    estimate = at_estimate(plan)

    def behavior(job_id: str, attempt: int) -> Behavior:
        if job_id == source:
            return Behavior(250.0, ending="solver")
        if job_id == flaky and attempt == 1:
            return Behavior(100.0, ending="infrastructure")
        return estimate(job_id, attempt)

    fake = FakeModal(FakeClock(), behavior)
    outcome = _dispatch(tmp_path, plan, fake)
    assert outcome.code == EXIT_FAILED
    assert dict(outcome.failed) == {
        source: "solver: simulated solver failure",
        decode.job_id: f"blocked: {source} has no valid output",
    }
    assert set(outcome.completed) == {job.job_id for job in plan.jobs} - {source, decode.job_id}
    assert (fake.cancelled, _events(tmp_path, "cancel")) == ([], [])
    results = _events(tmp_path, "result")
    failed_at = next(store.float_field(e, "at") for e in results if e["job_id"] == source)
    spawns = _events(tmp_path, "spawn")
    in_flight = {e["job_id"] for e in spawns if store.float_field(e, "at") < failed_at}
    later = {e["job_id"] for e in results if store.float_field(e, "at") > failed_at}
    assert in_flight & later
    tries = [(e["outcome"], e["attempt"]) for e in results if e["job_id"] == flaky]
    assert tries == [("infrastructure", 1), ("complete", 2)]


def test_ledger_bounds_the_bill_on_a_mixed_wave(tmp_path: Path) -> None:
    plan = _smoke(tmp_path)
    fake = FakeModal(FakeClock(), at_estimate(plan))
    outcome = _dispatch(tmp_path, plan, fake)
    assert (outcome.code, outcome.suspects) == (0, ())
    assert _peaks(tmp_path) == {True: 2, False: 2}
    assert 1.0 <= _spent(tmp_path) / fake.bill() <= 1.05


def test_ledger_bounds_the_bill_near_the_timeout(tmp_path: Path) -> None:
    jobs = tuple(sa_job(Block.MAIN, Archive.BAGNO, Solver.CTTS, cut, 5) for cut in FIXED_CUTS)
    plan = Plan(Mode.SMOKE, INVENTORY_B, (1601,), 1.0, 1, 3, jobs)
    write_requests(tmp_path, plan)
    near, killed, restarted = (job.job_id for job in jobs)
    behaviors = {
        # The 900 s limit counts execution only, so 120 s of cold start push the call past it.
        near: Behavior(880.0, boot_s=120.0),
        killed: Behavior(1000.0, boot_s=120.0),
        restarted: Behavior(300.0, boot_s=60.0, preempt_s=200.0),
    }
    fake = FakeModal(FakeClock(), lambda job_id, _: behaviors[job_id])
    outcome = _dispatch(tmp_path, plan, fake)
    assert outcome.failed == ((killed, "timeout: simulated timeout failure"),)
    assert outcome.suspects == (restarted,)
    assert 1.0 <= _spent(tmp_path) / fake.bill() <= 1.05


def test_dry_run_eta_pools_the_gpu_functions_and_runs_the_stages_in_turn(
    tmp_path: Path,
) -> None:
    fits = [
        em_job(Block.MAIN, archive, Solver.JOINT, Cut.HIDDEN, seed=seed)
        for archive in (Archive.BAGNO, Archive.NUNZIO)
        for seed in range(4)
    ]
    assert [job.resource for job in fits] == [Resource.EM_STD] * 4 + [Resource.EM_LONG] * 4
    decode = DecodeJob("decode.x", fits[0].job_id, Archive.BAGNO, Resource.DECODE, 300.0, 2)
    plan = Plan(Mode.SMOKE, INVENTORY_B, (1601,), 1000.0, 2, 40, (*fits, decode))
    write_requests(tmp_path, plan)
    run, scan = launch.load_run(tmp_path, plan, stage=2)
    total = next(line for line in launch.dry_run_lines(run, scan, 0.0) if line.startswith("total"))
    gpu_stage = sum(cost.billed_s(job.est_fit_s) for job in fits) / 2
    assert total.split()[-1] == f"{(gpu_stage + cost.billed_s(300.0)) / 3600:.2f}"


_CLI = (
    "import json, sys\n"
    "from benchmarks.paper_suite import cli\n"
    "codes = [cli.main(json.loads(argv)) for argv in sys.argv[1:]]\n"
    "loaded = sorted(name for name in sys.modules if name.split('.')[0] == 'modal')\n"
    "print(json.dumps({'codes': codes, 'modal': loaded}))\n"
)


def test_dry_run_makes_no_modal_call(tmp_path: Path) -> None:
    run_dir = str(tmp_path)
    plan = ["plan", "--mode", "smoke", "--inventory", "150-150-150", "--max-usd", "15"]
    commands = [
        [*plan, "--run-dir", run_dir],
        ["run", "--run-dir", run_dir, "--stage", "2"],
        ["run", "--run-dir", run_dir, "--stage", "2", "--dry-run"],
        ["run", "--run-dir", run_dir, "--execute"],
        ["status", "--run-dir", run_dir],
    ]
    done = subprocess.run(
        [sys.executable, "-c", _CLI, *(json.dumps(argv) for argv in commands)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(done.stdout.splitlines()[-1]) == {
        "codes": [0, 0, 0, EXIT_FAILED, 0],
        "modal": [],
    }
    assert done.stdout.count("dry run: no Modal call was made") == 2
