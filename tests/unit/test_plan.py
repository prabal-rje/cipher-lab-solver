"""Plan shape, prices, the command-line guards and the reuse of smoke outputs."""

from __future__ import annotations

from pathlib import Path

import pytest
from attrs import evolve

from benchmarks.paper_suite import cost, store
from benchmarks.paper_suite.cli import EXIT_BUDGET, EXIT_FAILED, load_plan, main
from benchmarks.paper_suite.matrix import (
    SEEDS,
    InventoryMismatchError,
    build_plan,
    em_job,
    sa_job,
)
from benchmarks.paper_suite.modal_app.launch import load_run
from benchmarks.paper_suite.prepare import decode_request, job_config
from benchmarks.paper_suite.spec import (
    INVENTORY_A,
    INVENTORY_B,
    Archive,
    ArrivalMode,
    Block,
    Cut,
    DecodeJob,
    EmJob,
    Filters,
    Inventory,
    Job,
    Mode,
    Plan,
    Resource,
    SaJob,
    Solver,
    WarmupJob,
    Winners,
    is_gpu,
)


def _counts(jobs: tuple[Job, ...]) -> tuple[int, int]:
    gpu = sum(1 for job in jobs if is_gpu(job.resource))
    return gpu, len(jobs) - gpu


@pytest.mark.parametrize(
    ("mode", "inventory", "gpu", "cpu", "low", "high"),
    [
        (Mode.FULL_B2W, INVENTORY_B, 341, 615, 335.0, 355.0),
        (Mode.FULL_B2, INVENTORY_B, 359, 759, 360.0, 380.0),
        (Mode.FULL_A2W, INVENTORY_A, 341, 615, 190.0, 210.0),
        (Mode.SMOKE, INVENTORY_B, 31, 32, 9.0, 10.0),
    ],
)
def test_mode_counts_and_expected_cost(
    mode: Mode, inventory: Inventory, gpu: int, cpu: int, low: float, high: float
) -> None:
    plan = build_plan(mode, inventory, max_usd=475.0)
    assert _counts(plan.jobs) == (gpu, cpu)
    assert low <= cost.plan_cost(plan).expected_usd <= high


def _baseline_cells(cut: Cut) -> set[tuple[Solver, Archive, int, int]]:
    """The (solver, archive, LM order, seed) of every clean main job on one cut."""
    return {
        (job.solver, job.archive, getattr(job, "ngram_order", 0), job.seed)
        for job in build_plan(Mode.FULL_B2W, INVENTORY_B, max_usd=1e9).jobs
        if isinstance(job, EmJob | SaJob) and job.block == Block.MAIN and job.cut == cut
    }


def test_every_baseline_runs_the_small_cuts_with_its_full_settings() -> None:
    w2, unig = _baseline_cells(Cut.W2_SMALL), _baseline_cells(Cut.UNIG_SMALL)
    assert w2 == _baseline_cells(Cut.W2)
    changed = (Archive.BAGNO, Archive.LABBE)
    assert unig == {cell for cell in _baseline_cells(Cut.UNIG) if cell[1] in changed}
    assert (len(w2), len(unig)) == (168, 48)


def test_segment_before_joint_em_gets_the_small_cut_from_ten_percent_noise() -> None:
    jobs = build_plan(Mode.FULL_B2W, INVENTORY_B, max_usd=1e9).jobs
    noise = [job for job in jobs if isinstance(job, EmJob | SaJob) and job.block == Block.NOISE]
    small = {(job.solver, job.noise_pct, job.seed) for job in noise if job.cut == Cut.UNIG_SMALL}
    assert small == {(Solver.SEG, pct, seed) for pct in (10, 15) for seed in SEEDS}


def test_smoke_p90_fits_under_the_abort_threshold() -> None:
    summary = cost.plan_cost(build_plan(Mode.SMOKE, INVENTORY_B, max_usd=15.0))
    assert summary.p90_usd < 0.97 * 15.0


def test_smoke_cells_are_the_same_records_as_full_cells() -> None:
    full = {
        job.job_id: job
        for mode in (Mode.FULL_B2W, Mode.FULL_B2)
        for job in build_plan(mode, INVENTORY_B, max_usd=1e9).jobs
    }
    smoke = build_plan(Mode.SMOKE, INVENTORY_B, max_usd=15.0).jobs
    shared = [job for job in smoke if job.job_id in full]
    assert all(full[job.job_id] == job for job in shared)
    smoke_only = {job.job_id.split(".")[0] for job in smoke if job.job_id not in full}
    assert smoke_only == {"warmup", "probe", "parity"}
    assert len(shared) == 18 + 28


def _write_requests(run_dir: Path, plan: Plan) -> list[dict[str, object]]:
    """Write the request records of ``prepare``; the data fix the cut and the size."""
    records: list[dict[str, object]] = []
    for job in plan.jobs:
        match job:
            case EmJob() | SaJob():
                kind = "em" if isinstance(job, EmJob) else "sa"
                config = job_config(job, job.cut, 10_000)
                record: dict[str, object] = {"job_id": job.job_id, "kind": kind, "config": config}
            case DecodeJob():
                record = decode_request(job)
            case WarmupJob():
                continue
        store.write_json(store.request_path(run_dir, job.job_id), record)
        records.append(record)
    return records


def test_the_full_run_skips_the_smoke_jobs_of_its_folder(tmp_path: Path) -> None:
    args = ["plan", "--inventory", "150-150-150", "--run-dir", str(tmp_path)]
    assert main([*args, "--mode", "smoke", "--max-usd", "15"]) == 0
    smoke = load_plan(tmp_path)
    for record in _write_requests(tmp_path, smoke):
        job_id = str(record["job_id"])
        output = {"job_id": job_id, "status": "complete", "config": record["config"]}
        output |= {"worker_revision": store.WORKER_REVISION}
        store.write_json(store.output_path(tmp_path, job_id), output)
    assert main([*args, "--mode", "full-b2w", "--max-usd", "475"]) == 0
    full = load_plan(tmp_path)
    _write_requests(tmp_path, full)
    run, scan = load_run(tmp_path, full, stage=2)
    shared = {job.job_id for job in smoke.jobs} & {job.job_id for job in full.jobs}
    assert (len(shared), run.done, scan.invalid) == (45, shared, ())


def test_component_rates() -> None:
    assert cost.rate_per_s(Resource.EM_STD) == pytest.approx(0.00127148, abs=1e-12)
    assert cost.rate_per_s(Resource.CT2_LONG) == pytest.approx(0.00006128, abs=1e-12)
    assert cost.rate_per_s(Resource.DECODE) == pytest.approx(0.00008792, abs=1e-12)


def test_measured_nunzio_times_at_476_units() -> None:
    joint = em_job(Block.MAIN, Archive.NUNZIO, Solver.JOINT, Cut.HIDDEN)
    w2 = em_job(Block.MAIN, Archive.NUNZIO, Solver.SEG, Cut.W2)
    assert (joint.est_fit_s, w2.est_fit_s) == (5794.0, pytest.approx(2018.0))
    assert joint.resource == Resource.EM_LONG


def test_small_cuts_take_measured_times() -> None:
    nunzio = em_job(Block.MAIN, Archive.NUNZIO, Solver.SEG, Cut.W2_SMALL)
    assert nunzio.est_fit_s == pytest.approx(2114.0, abs=1.0)
    # The short segments of the small Ceva cut double the CrypTool 2 time (up to 4,475 s).
    ceva = sa_job(Block.MAIN, Archive.CEVA, Solver.CT2, Cut.W2_SMALL, 5)
    assert (ceva.est_run_s, ceva.resource) == (pytest.approx(3722.0, abs=5.0), Resource.CT2_LONG)


def test_kp1_has_one_estimate_for_both_arms_and_every_inventory() -> None:
    # A kp=1 problem holds single letters only, so the inventory changes no price.
    estimates = {
        em_job(Block.KP1, Archive.ZODIAC, solver, Cut.GIVEN, kp=1, inventory=inventory).est_fit_s
        for solver in (Solver.JOINT, Solver.PLAIN)
        for inventory in (INVENTORY_A, INVENTORY_B)
    }
    assert len(estimates) == 1


def test_inventory_guard() -> None:
    with pytest.raises(InventoryMismatchError):
        build_plan(Mode.FULL_A2W, INVENTORY_B, max_usd=475.0)
    with pytest.raises(InventoryMismatchError):
        build_plan(Mode.FULL_B2, INVENTORY_A, max_usd=475.0)


def test_part_mode_is_a_filtered_subset() -> None:
    full = {job.job_id for job in build_plan(Mode.FULL_B2W, INVENTORY_B, max_usd=1e9).jobs}
    filters = Filters(archives=frozenset({Archive.BAGNO}), seeds=frozenset({1601}))
    part = build_plan(Mode.PART, INVENTORY_B, max_usd=1e9, filters=filters).jobs
    assert part and {job.job_id for job in part} <= full
    assert all(".bagno." in job.job_id and "s1601" in job.job_id for job in part)
    with pytest.raises(ValueError, match="part mode needs a filter"):
        build_plan(Mode.PART, INVENTORY_B, max_usd=1e9)


def test_each_kp1_zodiac_joint_job_has_a_plain_em_twin(tmp_path: Path) -> None:
    args = ["plan", "--mode", "part", "--blocks", "kp1", "--archives", "zodiac"]
    args += ["--inventory", "150-150-150", "--max-usd", "5", "--run-dir", str(tmp_path)]

    def planned(*filters: str) -> list[EmJob]:
        assert main([*args, *filters]) == 0
        return [job for job in load_plan(tmp_path).jobs if isinstance(job, EmJob)]

    joint, plain = planned("--solvers", "joint"), planned("--solvers", "plain")
    ids = [f"kp1.zodiac.plain.given.k1.lm3-en.full.n00.s{seed}" for seed in SEEDS]
    # Every other field is equal: the settings, the price and the stage.
    twins = zip(ids, joint, strict=True)
    assert plain == [evolve(job, job_id=job_id, solver=Solver.PLAIN) for job_id, job in twins]
    assert {(j.starts, j.updates, j.inventory) for j in plain} == {(100, 500, INVENTORY_B)}
    assert planned() == [*joint, *plain]


def test_only_keeps_the_jobs_that_its_globs_name(tmp_path: Path) -> None:
    args = ["plan", "--mode", "part", "--inventory", "150-150-150", "--seeds", "1601"]
    args += ["--max-usd", "7", "--run-dir", str(tmp_path)]
    fits = ["--only", "main.ceva.joint.*", "--only", "abl.ceva.joint.*.no_consistency.*"]
    decode = ["--only", "decode.main.ceva.joint.*"]
    assert main([*args, *fits, *decode]) == 0
    full = {job.job_id: job for job in build_plan(Mode.FULL_B2W, INVENTORY_B, max_usd=1e9).jobs}
    kept = load_plan(tmp_path).jobs
    assert {job.job_id for job in kept} == {
        "main.ceva.joint.hidden.k4.lm3-it.full.n00.s1601",
        "abl.ceva.joint.hidden.k4.lm3-it.no_consistency.n00.s1601",
        "decode.main.ceva.joint.hidden.k4.lm3-it.full.n00.s1601",
    }
    assert all(full[job.job_id] == job for job in kept)
    assert main([*args, *fits, "--only", "main.cevaa.*"]) == EXIT_FAILED
    assert main([*args, *decode]) == EXIT_FAILED


def test_winners_resolve_cuts_and_keep_ids() -> None:
    winners = Winners(Cut.W2, Cut.PAIRS, 6, Cut.UNIG, 4)
    plain = build_plan(Mode.FULL_B2W, INVENTORY_B, max_usd=1e9).jobs
    won = build_plan(Mode.FULL_B2W, INVENTORY_B, max_usd=1e9, winners=winners).jobs
    assert [job.job_id for job in plain] == [job.job_id for job in won]
    resolved = [job for job in won if isinstance(job, EmJob | SaJob) and ".win." in job.job_id]
    assert len(resolved) == 27 and all(job.cut != Cut.WIN for job in resolved)
    ct2 = [job for job in resolved if isinstance(job, SaJob) and job.solver == Solver.CT2]
    assert {(job.cut, job.ngram_order) for job in ct2} == {(Cut.UNIG, 4)}


def test_export_and_decode_pairs() -> None:
    jobs = build_plan(Mode.FULL_B2W, INVENTORY_B, max_usd=1e9).jobs
    exports = {job.job_id for job in jobs if isinstance(job, EmJob) and job.export_starts}
    decodes = {
        job.job_id.removeprefix("decode.") for job in jobs if job.job_id.startswith("decode.")
    }
    assert exports == decodes and len(exports) == 12


def test_cli_plan_writes_and_guards(tmp_path: Path) -> None:
    args = ["plan", "--mode", "full-b2w", "--inventory", "150-150-150", "--run-dir", str(tmp_path)]
    assert main([*args, "--max-usd", "475"]) == 0
    assert (tmp_path / "plan.json").exists()
    assert main([*args, "--max-usd", "100"]) == EXIT_BUDGET
    wrong = ["plan", "--mode", "full-a2w", "--inventory", "150-150-150", "--max-usd", "475"]
    assert main([*wrong, "--run-dir", str(tmp_path / "w")]) == EXIT_BUDGET


def test_plan_arrival_mode_reaches_every_em_job_but_parity_and_probe(tmp_path: Path) -> None:
    args = ["plan", "--mode", "smoke", "--inventory", "150-150-150", "--max-usd", "15"]
    assert main([*args, "--run-dir", str(tmp_path / "a")]) == 0
    assert main([*args, "--run-dir", str(tmp_path / "r"), "--arrival-mode", "ring"]) == 0
    auto, ring = (load_plan(tmp_path / name).jobs for name in ("a", "r"))
    assert [job.job_id for job in auto] == [job.job_id for job in ring]
    modes = {
        job.block: job.arrival_mode
        for job in ring
        if isinstance(job, EmJob) and job.block not in (Block.PARITY, Block.PROBE)
    }
    assert set(modes.values()) == {ArrivalMode.RING} and len(modes) > 3
    pinned = [(a, r) for a, r in zip(auto, ring, strict=True) if a.job_id.split(".")[0] == "probe"]
    assert pinned and all(a == r for a, r in pinned)


def test_every_job_has_a_positive_estimate() -> None:
    for mode, inventory in ((Mode.FULL_B2, INVENTORY_B), (Mode.SMOKE, INVENTORY_B)):
        for job in build_plan(mode, inventory, max_usd=1e9).jobs:
            assert cost.job_seconds(job) > 0, job.job_id


def test_replace_keeps_id_stable() -> None:
    job = em_job(Block.MAIN, Archive.CEVA, Solver.JOINT, Cut.HIDDEN)
    assert evolve(job, est_fit_s=1.0).job_id == job.job_id
