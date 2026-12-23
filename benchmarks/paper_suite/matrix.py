"""The job matrix of every run mode.

File map:

- Job constructors: ``em_job``, ``sa_job``, ``decode_job``, ``warmup_job``.
- Blocks of the full matrix: main, Cosimo I, ablations, noise, ``Kp=1``, true key,
  baselines, decodes and the optional Cosimo I controls.
- ``tooldata``: the baselines again, with the language data that each tool ships.
- The smoke matrix.
- ``build_plan``, ``resolve_winners`` and the mode and inventory guard.

Job IDs depend only on the job fields, so one run folder serves every mode.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterable, Iterator
from functools import partial
from itertools import product

from attrs import evolve

from benchmarks.paper_suite import cost
from benchmarks.paper_suite.spec import (
    CTTS_EXCLUSIONS,
    HOME_CORPUS,
    INVENTORY_A,
    INVENTORY_B,
    SEGMENTED,
    UNSEGMENTED,
    Ablation,
    Archive,
    ArrivalMode,
    Block,
    Corpus,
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
)

__all__ = [
    "ABLATION_ARCHIVES",
    "CT2_ORDERS",
    "CTTS_ORDERS",
    "FIXED_CUTS",
    "NOISE_LEVELS",
    "SEEDS",
    "SMALL_CELLS",
    "SMALL_NOISE_LEVELS",
    "InventoryMismatchError",
    "build_plan",
    "check_inventory",
    "decode_job",
    "em_job",
    "resolve_winners",
    "sa_job",
    "warmup_job",
]

SEEDS: tuple[int, ...] = (1601, 1602, 1603)
FIXED_CUTS: tuple[Cut, ...] = (Cut.UNIG, Cut.W2, Cut.PAIRS)
CTTS_ORDERS: tuple[int, ...] = (4, 5, 6)
CT2_ORDERS: tuple[int, ...] = (3, 4, 5)
NOISE_LEVELS: tuple[int, ...] = (5, 10, 15)
# The cells where the small sizes change the choice of ``unig`` or ``w2``. Elsewhere, the
# small cut repeats the other cut. On Ceva, they change ``unig`` from 10% glyph errors on.
SMALL_CELLS: tuple[tuple[Archive, Cut], ...] = (
    *product(UNSEGMENTED, (Cut.W2_SMALL,)),
    *product((Archive.BAGNO, Archive.LABBE), (Cut.UNIG_SMALL,)),
)
SMALL_NOISE_LEVELS: tuple[int, ...] = (10, 15)
_FIXED_CELLS: tuple[tuple[Archive, Cut], ...] = (*product(UNSEGMENTED, FIXED_CUTS), *SMALL_CELLS)
ABLATION_ARCHIVES: tuple[Archive, ...] = (Archive.CEVA, Archive.FARNESE, Archive.BAGNO)
_BASELINES: tuple[tuple[Solver, tuple[int, ...]], ...] = (
    (Solver.CTTS, CTTS_ORDERS),
    (Solver.CT2, CT2_ORDERS),
)
_REQUIRED_INVENTORY: dict[Mode, Inventory] = {
    Mode.FULL_B2W: INVENTORY_B,
    Mode.FULL_B2: INVENTORY_B,
    Mode.FULL_A2W: INVENTORY_A,
}


class InventoryMismatchError(ValueError):
    """A full mode was planned with the wrong unit inventory."""


def check_inventory(mode: Mode, inventory: Inventory) -> None:
    """Fail when a full mode does not use its required inventory.

    Example:
        >>> check_inventory(Mode.FULL_A2W, INVENTORY_A)
        >>> check_inventory(Mode.FULL_B2W, INVENTORY_A)
        Traceback (most recent call last):
        ...
        benchmarks.paper_suite.matrix.InventoryMismatchError: full-b2w requires 150-150-150
    """
    required = _REQUIRED_INVENTORY.get(mode)
    if required is not None and inventory != required:
        raise InventoryMismatchError(f"{mode} requires {required.label()}")


def _exports(block: Block, archive: Archive, ablation: Ablation, lm_order: int, seed: int) -> bool:
    if archive not in ABLATION_ARCHIVES or ablation != Ablation.FULL:
        return False
    main_export = block == Block.MAIN and lm_order == 3
    return main_export or (block == Block.ABL and lm_order == 2 and seed == SEEDS[0])


def em_job(
    block: Block,
    archive: Archive,
    solver: Solver,
    cut: Cut,
    *,
    seed: int = SEEDS[0],
    inventory: Inventory = INVENTORY_B,
    kp: int = 4,
    lm_order: int = 3,
    corpus: Corpus | None = None,
    ablation: Ablation = Ablation.FULL,
    noise_pct: int = 0,
    starts: int = 100,
    updates: int = 500,
    arrival_mode: ArrivalMode = ArrivalMode.AUTO,
    shuffle: bool = False,
    stage: int = 1,
) -> EmJob:
    """Build one priced EM job with its stable ID.

    Example:
        >>> em_job(Block.MAIN, Archive.CEVA, Solver.JOINT, Cut.HIDDEN).job_id
        'main.ceva.joint.hidden.k4.lm3-it.full.n00.s1601'
    """
    lm_corpus = HOME_CORPUS[archive] if corpus is None else corpus
    parts = [block, archive, solver, cut, f"k{kp}", f"lm{lm_order}-{lm_corpus}", ablation]
    parts += [f"n{noise_pct:02d}", f"s{seed}"]
    parts += [arrival_mode] if arrival_mode != ArrivalMode.AUTO else []
    parts += ["shuf"] if shuffle else []
    job = EmJob(
        job_id=".".join(parts),
        block=block,
        archive=archive,
        solver=solver,
        cut=cut,
        ablation=ablation,
        kp=kp,
        lm_order=lm_order,
        corpus=lm_corpus,
        noise_pct=noise_pct,
        seed=seed,
        starts=starts,
        updates=updates,
        inventory=inventory,
        arrival_mode=arrival_mode,
        export_starts=_exports(block, archive, ablation, lm_order, seed) and solver == Solver.JOINT,
        shuffle=shuffle,
        resource=Resource.EM_STD,
        est_fit_s=0.0,
        stage=stage,
    )
    fit_s = cost.em_fit_s(job)
    return evolve(job, est_fit_s=fit_s, resource=cost.em_resource(fit_s))


def sa_job(
    block: Block,
    archive: Archive,
    solver: Solver,
    cut: Cut,
    ngram_order: int,
    *,
    seed: int = SEEDS[0],
    noise_pct: int = 0,
    stage: int = 1,
) -> SaJob:
    """Build one priced baseline job. Order 0 stands for the winning order.

    Example:
        >>> sa_job(Block.MAIN, Archive.BAGNO, Solver.CT2, Cut.W2, 5).job_id
        'main.bagno.ct2.w2.g5.n00.s1601'
    """
    order = f"g{ngram_order}" if ngram_order else "gwin"
    run_s = cost.sa_run_s(solver, archive, cut)
    return SaJob(
        job_id=f"{block}.{archive}.{solver}.{cut}.{order}.n{noise_pct:02d}.s{seed}",
        block=block,
        archive=archive,
        solver=solver,
        cut=cut,
        ngram_order=ngram_order,
        corpus=HOME_CORPUS[archive],
        noise_pct=noise_pct,
        seed=seed,
        resource=cost.sa_resource(solver, run_s),
        est_run_s=run_s,
        stage=stage,
    )


def decode_job(source: EmJob) -> DecodeJob:
    """Build the CPU decode of an EM job that exports its starts.

    Example:
        >>> source = em_job(Block.MAIN, Archive.BAGNO, Solver.JOINT, Cut.HIDDEN)
        >>> decode_job(source).job_id
        'decode.main.bagno.joint.hidden.k4.lm3-it.full.n00.s1601'
    """
    if not source.export_starts:
        raise ValueError(f"{source.job_id} does not export its starts")
    return DecodeJob(
        job_id=f"decode.{source.job_id}",
        source_job_id=source.job_id,
        archive=source.archive,
        resource=Resource.DECODE,
        est_run_s=cost.decode_run_s(source.archive),
        stage=2,
    )


def warmup_job(resource: Resource) -> WarmupJob:
    """Build one warm-up call.

    Example:
        >>> warmup_job(Resource.EM_STD).job_id
        'warmup.em_std'
    """
    return WarmupJob(f"warmup.{resource}", resource, cost.warmup_run_s(), 0)


def _home_cut(archive: Archive) -> Cut:
    return Cut.GIVEN if archive in SEGMENTED else Cut.HIDDEN


def _main(seeds: tuple[int, ...], inv: Inventory) -> Iterator[EmJob]:
    for archive, seed in product(UNSEGMENTED + SEGMENTED, seeds):
        cut = _home_cut(archive)
        yield em_job(Block.MAIN, archive, Solver.JOINT, cut, seed=seed, inventory=inv)
    for solver, (archive, cut), seed in product((Solver.SEG, Solver.PLAIN), _FIXED_CELLS, seeds):
        yield em_job(Block.MAIN, archive, solver, cut, seed=seed, inventory=inv)
    for archive, seed in product(SEGMENTED, seeds):
        yield em_job(Block.MAIN, archive, Solver.PLAIN, Cut.GIVEN, seed=seed, inventory=inv)


def _cosimo(seeds: tuple[int, ...], inv: Inventory, controls: bool) -> Iterator[EmJob]:
    for seed in seeds:
        yield em_job(
            Block.COSIMO, Archive.COSIMO, Solver.JOINT, Cut.HIDDEN, seed=seed, inventory=inv
        )
    if not controls:
        return
    for seed in seeds:
        control = partial(
            em_job,
            Block.COSIMO_CTL,
            Archive.COSIMO,
            Solver.JOINT,
            Cut.HIDDEN,
            seed=seed,
            inventory=inv,
        )
        yield control(shuffle=True)
        yield control(corpus=Corpus.FR)


def _ablation_rows(archive: Archive, seed: int, inv: Inventory) -> Iterator[EmJob]:
    row = partial(em_job, Block.ABL, archive, Solver.JOINT, Cut.HIDDEN, seed=seed, inventory=inv)
    for ablation in (a for a in Ablation if a != Ablation.FULL):
        yield row(ablation=ablation)
    yield row(lm_order=2)
    yield row(corpus=Corpus.IT_VENETIAN)
    yield row(corpus=Corpus.FR)
    yield row(noise_pct=5)
    yield row(noise_pct=10)


def _ablations(seeds: tuple[int, ...], inv: Inventory) -> Iterator[EmJob]:
    for archive in ABLATION_ARCHIVES:
        for seed in seeds:
            yield from _ablation_rows(archive, seed, inv)


def _noise(seeds: tuple[int, ...], inv: Inventory, all_cuts: bool) -> Iterator[Job]:
    ceva = Archive.CEVA
    for seed in seeds:
        yield em_job(
            Block.NOISE, ceva, Solver.JOINT, Cut.HIDDEN, seed=seed, inventory=inv, noise_pct=15
        )
    stage = 1 if all_cuts else 2
    cuts = FIXED_CUTS if all_cuts else (Cut.WIN,)
    cells = [*product(NOISE_LEVELS, cuts), *product(SMALL_NOISE_LEVELS, (Cut.UNIG_SMALL,))]
    for (pct, cut), seed in product(cells, seeds):
        seg = partial(em_job, Block.NOISE, ceva, Solver.SEG, cut, seed=seed, inventory=inv)
        yield seg(noise_pct=pct, stage=stage)
    for solver, orders in _BASELINES:
        chosen = orders if all_cuts else (0,)
        for pct, cut, order, seed in product(NOISE_LEVELS, cuts, chosen, seeds):
            yield sa_job(
                Block.NOISE, ceva, solver, cut, order, seed=seed, noise_pct=pct, stage=stage
            )


def _kp1_and_true_key(seeds: tuple[int, ...], inv: Inventory) -> Iterator[EmJob]:
    cells = (
        (Archive.ZODIAC, Solver.JOINT),
        (Archive.ZODIAC, Solver.PLAIN),
        (Archive.BORG, Solver.JOINT),
    )
    for (archive, solver), seed in product(cells, seeds):
        yield em_job(Block.KP1, archive, solver, Cut.GIVEN, seed=seed, inventory=inv, kp=1)
    for lm_order in (3, 2):
        yield em_job(
            Block.TRUEKEY, Archive.CEVA, Solver.JOINT, Cut.HIDDEN, seed=seeds[0], inventory=inv,
            lm_order=lm_order,
        )  # fmt: skip


def _baselines(seeds: tuple[int, ...], block: Block = Block.MAIN) -> Iterator[SaJob]:
    cells = [*_FIXED_CELLS, *product(SEGMENTED, (Cut.GIVEN,))]
    for solver, orders in _BASELINES:
        for (archive, cut), order, seed in product(cells, orders, seeds):
            if solver != Solver.CTTS or (archive, cut) not in CTTS_EXCLUSIONS:
                yield sa_job(block, archive, solver, cut, order, seed=seed)


def _decodes(jobs: Iterable[Job]) -> Iterator[DecodeJob]:
    for job in jobs:
        if isinstance(job, EmJob) and job.export_starts:
            yield decode_job(job)


def _full(
    seeds: tuple[int, ...], inv: Inventory, *, all_cuts: bool, cosimo_controls: bool
) -> tuple[Job, ...]:
    fits: list[Job] = [
        *_main(seeds, inv),
        *_cosimo(seeds, inv, cosimo_controls),
        *_ablations(seeds, inv),
        *_noise(seeds, inv, all_cuts),
        *_kp1_and_true_key(seeds, inv),
        *_baselines(seeds),
    ]
    return (*fits, *_decodes(fits))


def _smoke_gpu(seed: int, inv: Inventory) -> Iterator[EmJob]:
    def joint(block: Block, archive: Archive) -> partial[EmJob]:
        return partial(
            em_job, block, archive, Solver.JOINT, _home_cut(archive), seed=seed, inventory=inv
        )

    yield joint(Block.MAIN, Archive.BAGNO)()
    yield joint(Block.MAIN, Archive.LABBE)()
    yield joint(Block.MAIN, Archive.ZODIAC)()
    yield joint(Block.KP1, Archive.ZODIAC)(kp=1)
    for cut in FIXED_CUTS:
        yield em_job(Block.MAIN, Archive.BAGNO, Solver.SEG, cut, seed=seed, inventory=inv)
    yield em_job(Block.MAIN, Archive.BAGNO, Solver.PLAIN, Cut.W2, seed=seed, inventory=inv)
    yield em_job(Block.MAIN, Archive.ZODIAC, Solver.PLAIN, Cut.GIVEN, seed=seed, inventory=inv)
    bagno = joint(Block.ABL, Archive.BAGNO)
    for ablation in (a for a in Ablation if a != Ablation.FULL):
        yield bagno(ablation=ablation)
    yield bagno(lm_order=2)
    yield bagno(corpus=Corpus.IT_VENETIAN)
    yield bagno(noise_pct=5)
    yield joint(Block.TRUEKEY, Archive.CEVA)()
    yield joint(Block.PARITY, Archive.BAGNO)(arrival_mode=ArrivalMode.SAVED)
    others = [a for a in Archive if a not in (Archive.BAGNO, Archive.LABBE, Archive.ZODIAC)]
    for archive in others:
        yield joint(Block.PROBE, archive)(arrival_mode=ArrivalMode.RING, starts=24, updates=10)
    for archive in (Archive.CEVA, Archive.NUNZIO):
        yield joint(Block.PROBE, archive)(arrival_mode=ArrivalMode.SAVED, starts=24, updates=10)


def _smoke_cpu(seed: int) -> Iterator[SaJob]:
    for solver, orders in _BASELINES:
        cells = [(Archive.BAGNO, cut) for cut in FIXED_CUTS] + [(Archive.ZODIAC, Cut.GIVEN)]
        for archive, cut in cells:
            for order in orders:
                yield sa_job(Block.MAIN, archive, solver, cut, order, seed=seed)
    yield sa_job(Block.MAIN, Archive.CEVA, Solver.CTTS, Cut.UNIG, 5, seed=seed)
    yield sa_job(Block.NOISE, Archive.CEVA, Solver.CTTS, Cut.UNIG, 5, seed=seed, noise_pct=5)


def _smoke(seed: int, inv: Inventory) -> tuple[Job, ...]:
    fits: list[Job] = [*_smoke_gpu(seed, inv), *_smoke_cpu(seed)]
    warmups = [warmup_job(resource) for resource in Resource]
    return (*warmups, *fits, *_decodes(fits))


def _kept(job: Job, filters: Filters, by_id: dict[str, Job]) -> bool:
    match job:
        case EmJob() | SaJob():
            return (
                (not filters.blocks or job.block in filters.blocks)
                and (not filters.archives or job.archive in filters.archives)
                and (not filters.solvers or job.solver in filters.solvers)
                and (not filters.seeds or job.seed in filters.seeds)
            )
        case DecodeJob():
            source = by_id[job.source_job_id]
            unblocked = evolve(filters, blocks=frozenset())
            block_ok = not filters.blocks or Block.DECODE in filters.blocks
            return _kept(source, unblocked, by_id) and (block_ok or _kept(source, filters, by_id))
        case WarmupJob():
            return False


def _matches(job: Job, globs: Iterable[str]) -> bool:
    return any(fnmatch.fnmatchcase(job.job_id, glob) for glob in globs)


def _only(jobs: tuple[Job, ...], globs: frozenset[str]) -> tuple[Job, ...]:
    if not globs:
        return jobs
    kept = tuple(job for job in jobs if _matches(job, globs))
    idle = sorted(glob for glob in globs if not any(_matches(job, (glob,)) for job in kept))
    if idle:
        raise ValueError(f"the glob {idle[0]!r} matches no job")
    ids = {job.job_id for job in kept}
    # No launcher runs a decode job whose source job is outside the plan.
    lost = [job for job in kept if isinstance(job, DecodeJob) and job.source_job_id not in ids]
    if lost:
        raise ValueError(f"{lost[0].job_id} needs its source job in the plan")
    return kept


def resolve_winners(jobs: tuple[Job, ...], winners: Winners) -> tuple[Job, ...]:
    """Replace each ``win`` cut and order with the winners; job IDs stay the same."""

    def resolve(job: Job) -> Job:
        match job:
            case EmJob(cut=Cut.WIN):
                fit_s = cost.em_fit_s(evolve(job, cut=winners.seg_cut))
                return evolve(
                    job, cut=winners.seg_cut, est_fit_s=fit_s, resource=cost.em_resource(fit_s)
                )
            case SaJob(cut=Cut.WIN, solver=Solver.CTTS):
                return evolve(job, cut=winners.ctts_cut, ngram_order=winners.ctts_order)
            case SaJob(cut=Cut.WIN):
                return evolve(job, cut=winners.ct2_cut, ngram_order=winners.ct2_order)
            case _:
                return job

    return tuple(resolve(job) for job in jobs)


def _jobs_for(
    mode: Mode, inventory: Inventory, seeds: tuple[int, ...], filters: Filters, controls: bool
) -> tuple[Job, ...]:
    match mode:
        case Mode.SMOKE:
            return _smoke(seeds[0], inventory)
        case Mode.FULL_B2:
            return _full(seeds, inventory, all_cuts=True, cosimo_controls=controls)
        case Mode.FULL_B2W | Mode.FULL_A2W:
            return _full(seeds, inventory, all_cuts=False, cosimo_controls=controls)
        case Mode.PART:
            jobs = _full(seeds, inventory, all_cuts=False, cosimo_controls=controls)
            if Block.TOOLDATA in filters.blocks:
                jobs = (*jobs, *_baselines(seeds, Block.TOOLDATA))
            by_id = {job.job_id: job for job in jobs}
            kept = tuple(job for job in jobs if _kept(job, filters, by_id))
            return _only(kept, filters.only)


def _with_arrival_mode(jobs: tuple[Job, ...], arrival_mode: ArrivalMode) -> tuple[Job, ...]:
    def inherit(job: Job) -> Job:
        match job:
            case EmJob(block=Block.PARITY | Block.PROBE):
                return job
            case EmJob():
                return evolve(job, arrival_mode=arrival_mode)
            case _:
                return job

    return tuple(inherit(job) for job in jobs)


def build_plan(
    mode: Mode,
    inventory: Inventory,
    *,
    max_usd: float,
    seeds: tuple[int, ...] = SEEDS,
    filters: Filters | None = None,
    winners: Winners | None = None,
    cosimo_controls: bool = False,
    arrival_mode: ArrivalMode = ArrivalMode.AUTO,
    gpu_cap: int = 10,
    cpu_cap: int = 40,
) -> Plan:
    """Build the plan of one mode.

    Every EM job takes ``arrival_mode``, except the parity and probe jobs: their IDs name
    their own mode. The IDs of the other jobs stay the same; their configs record the mode.

    Example:
        >>> plan = build_plan(Mode.SMOKE, INVENTORY_B, max_usd=15.0)
        >>> len(plan.jobs)
        63
        >>> ring = build_plan(Mode.SMOKE, INVENTORY_B, max_usd=15.0, arrival_mode=ArrivalMode.RING)
        >>> sorted({str(j.arrival_mode) for j in ring.jobs if isinstance(j, EmJob)})
        ['ring', 'saved']
    """
    chosen = Filters() if filters is None else filters
    check_inventory(mode, inventory)
    if (mode == Mode.PART) == chosen.is_empty():
        raise ValueError("part mode needs a filter, and only part mode takes one")
    if not seeds:
        raise ValueError("at least one seed is required")
    seeds = seeds[:1] if mode == Mode.SMOKE else seeds
    jobs = _jobs_for(mode, inventory, seeds, chosen, cosimo_controls)
    if winners is not None:
        jobs = resolve_winners(jobs, winners)
    jobs = _with_arrival_mode(jobs, arrival_mode)
    ids = [job.job_id for job in jobs]
    if len(set(ids)) != len(ids):
        raise AssertionError("duplicate job IDs in the plan")
    return Plan(mode, inventory, seeds, max_usd, gpu_cap, cpu_cap, jobs)
