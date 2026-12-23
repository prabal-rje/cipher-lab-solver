"""Time estimates, Modal rates and plan cost.

File map:

- Rates: per-second component prices and the rate of each Modal function.
- Time tables: fit seconds at 268 units (``120-120-2``) and measured 476-unit values.
- Estimates: ``em_fit_s``, ``sa_run_s``, ``decode_run_s``.
- Money and time: ``billed_s``, ``job_usd``, ``job_p90_usd``, ``pooled_eta_s``,
  ``PlanCost``, ``plan_cost``.

Sources of the time tables: the measured 268-unit fits behind the cost audit of
20 December 2026, the measured Part 3 Nunzio fits at 476 units (Joint EM 5,794 s,
width-two Segment before Joint EM 2,018 s) and the measured French fits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from attrs import frozen

from benchmarks.paper_suite.modal_app.functions import FUNCTIONS
from benchmarks.paper_suite.spec import (
    INVENTORY_B,
    SEGMENTED,
    SMALL_CUT,
    Ablation,
    Archive,
    Block,
    Cut,
    DecodeJob,
    EmJob,
    Inventory,
    Job,
    Plan,
    Resource,
    SaJob,
    Solver,
    WarmupJob,
    is_gpu,
)

__all__ = [
    "CPU_CORE_PER_S",
    "CPU_P90_FACTOR",
    "FIT_GLYPHS",
    "GPU_P90_FACTOR",
    "H100_PER_S",
    "MEMORY_GIB_PER_S",
    "PlanCost",
    "billed_s",
    "decode_run_s",
    "em_fit_s",
    "em_resource",
    "job_p90_usd",
    "job_seconds",
    "job_usd",
    "plan_cost",
    "pooled_eta_s",
    "rate_per_s",
    "sa_resource",
    "sa_run_s",
    "warmup_run_s",
]

H100_PER_S = 0.001192
CPU_CORE_PER_S = 0.0000131
MEMORY_GIB_PER_S = 0.00000222

GPU_P90_FACTOR = 1.15 * 1.10
CPU_P90_FACTOR = 1.15
_BILLED_SCALE = 1.01
_BILLED_OVERHEAD_S = 12.0
_LONG_EM_S = 2400.0
_LONG_CT2_S = 3600.0

# Fitting glyphs of Table B2; decode time scales with them.
FIT_GLYPHS: dict[Archive, int] = {
    Archive.CEVA: 18_881,
    Archive.NUNZIO: 10_483,
    Archive.FARNESE: 6_411,
    Archive.ACCIAIUOLI: 6_231,
    Archive.BAGNO: 3_404,
    Archive.LABBE: 911,
    Archive.KAUDERBACH: 6_096,
    Archive.ZODIAC: 408,
    Archive.BORG: 10_812,
    Archive.COPIALE: 18_273,
    Archive.COSIMO: 7_098,
}

# Fit seconds at 268 units, 100 starts, 500 updates.
_JOINT_268: dict[Archive, float] = {
    Archive.CEVA: 1322.0,
    Archive.NUNZIO: 2974.0,
    Archive.FARNESE: 419.0,
    Archive.ACCIAIUOLI: 825.0,
    Archive.BAGNO: 236.0,
    Archive.LABBE: 120.0,
    Archive.KAUDERBACH: 860.0,
    Archive.ZODIAC: 28.0,
    Archive.BORG: 180.0,
    Archive.COPIALE: 247.0,
    Archive.COSIMO: 574.0,
}
_SEG_268: dict[Archive, float] = {
    Archive.CEVA: 400.0,
    Archive.NUNZIO: 1027.0,
    Archive.FARNESE: 173.0,
    Archive.ACCIAIUOLI: 290.0,
    Archive.BAGNO: 116.0,
    Archive.LABBE: 55.0,
    Archive.KAUDERBACH: 330.0,
}
_NUNZIO_SEG_268: dict[Cut, float] = {
    Cut.UNIG: 924.0,
    Cut.W2: 1140.0,
    Cut.PAIRS: 1017.0,
    Cut.W2_SMALL: 1194.0,
}
_PLAIN_268: dict[Archive, float] = {
    Archive.CEVA: 158.0,
    Archive.NUNZIO: 143.0,
    Archive.FARNESE: 87.0,
    Archive.ACCIAIUOLI: 114.0,
    Archive.BAGNO: 67.0,
    Archive.LABBE: 40.0,
    Archive.KAUDERBACH: 105.0,
    Archive.ZODIAC: 28.0,
    Archive.BORG: 130.0,
    Archive.COPIALE: 220.0,
}
# Measured or stated fit seconds at 476 units.
_JOINT_476: dict[Archive, float] = {
    Archive.NUNZIO: 5794.0,
    Archive.LABBE: 219.0,
    Archive.KAUDERBACH: 1592.0,
    Archive.ZODIAC: 107.0,
}
_NUNZIO_SEG_FACTOR = 2018.0 / 1140.0
_PLAIN_476: dict[Archive, float] = {Archive.LABBE: 63.0, Archive.KAUDERBACH: 165.0}
# Joint EM at kp=1, where every inventory gives the same units. Plain EM has no measured
# time there. It takes the same value, which is an upper estimate: one E-step per update
# instead of two.
_KP1: dict[Archive, float] = {Archive.ZODIAC: 39.0, Archive.BORG: 180.0}
_JOINT_FACTOR = 1.95  # Part 3 Nunzio: 5,794 s at 476 units over 2,974 s at 268.
_SEG_FACTOR = 1.76
_PLAIN_FACTOR = 1.55
_ABLATION_FACTOR: dict[Ablation, float] = {
    Ablation.FULL: 1.0,
    Ablation.NO_CONSISTENCY: 0.6,
    Ablation.NO_LENGTH_PENALTY: 1.0,
    Ablation.NO_NULLS: 0.97,
    Ablation.NO_WORD_BREAKS: 1.0,
    # The mean of the nine measured fits without word breaks, which rarely use a null.
    Ablation.NO_NULLS_OR_WORD_BREAKS: 0.78,
}
# A small cut of Ceva has short segments, so a solver reads more of them (measured).
_CEVA_SMALL_FACTOR: dict[Solver, float] = {Solver.SEG: 1.3, Solver.PLAIN: 1.12, Solver.CT2: 2.07}
_LM2_FACTOR = 0.6
_PROBE_S = 90.0
_TRUE_KEY_S = 60.0
_CTTS_S = 300.0
_CT2_S: dict[Archive, float] = {
    Archive.CEVA: 1800.0,
    Archive.NUNZIO: 1982.0,
    Archive.FARNESE: 900.0,
    Archive.ACCIAIUOLI: 992.0,
    Archive.BAGNO: 695.0,
    Archive.LABBE: 250.0,
    Archive.KAUDERBACH: 950.0,
    Archive.ZODIAC: 150.0,
    Archive.BORG: 2632.0,
    Archive.COPIALE: 4254.0,
    Archive.COSIMO: 1000.0,
}
_DECODE_BAGNO_S = 300.0
_WARMUP_S = 20.0


def rate_per_s(resource: Resource) -> float:
    """Return the USD price of one second of a Modal function, from component prices.

    The cores, memory and GPU come from the function table of the Modal app.

    Example:
        >>> round(rate_per_s(Resource.EM_STD), 8), round(rate_per_s(Resource.CTTS), 8)
        (0.00127148, 6.128e-05)
    """
    shape = FUNCTIONS[resource]
    gpu = H100_PER_S if shape.gpu is not None else 0.0
    return gpu + shape.cores * CPU_CORE_PER_S + shape.memory_gib * MEMORY_GIB_PER_S


def _small_factor(solver: Solver, archive: Archive, cut: Cut) -> float:
    if archive == Archive.CEVA and cut in SMALL_CUT.values():
        return _CEVA_SMALL_FACTOR.get(solver, 1.0)
    return 1.0


def _joint_full_s(archive: Archive, inventory: Inventory) -> float:
    if inventory != INVENTORY_B:
        return _JOINT_268[archive]
    if archive in _JOINT_476:
        return _JOINT_476[archive]
    factor = _SEG_FACTOR if archive in SEGMENTED else _JOINT_FACTOR
    return _JOINT_268[archive] * factor


def _seg_s(archive: Archive, cut: Cut, inventory: Inventory) -> float:
    big = inventory == INVENTORY_B
    if archive == Archive.NUNZIO and cut in _NUNZIO_SEG_268:
        return _NUNZIO_SEG_268[cut] * (_NUNZIO_SEG_FACTOR if big else 1.0)
    return _SEG_268[archive] * (_SEG_FACTOR if big else 1.0)


def _plain_s(job: EmJob) -> float:
    if job.kp == 1:
        return _KP1[job.archive]
    if job.inventory != INVENTORY_B:
        return _PLAIN_268[job.archive]
    return _PLAIN_476.get(job.archive, _PLAIN_268[job.archive] * _PLAIN_FACTOR)


def _joint_s(job: EmJob) -> float:
    if job.block == Block.PROBE:
        return _PROBE_S
    if job.block == Block.TRUEKEY:
        return _TRUE_KEY_S
    if job.kp == 1:
        return _KP1[job.archive]
    scale = _ABLATION_FACTOR[job.ablation] * (1.0 + job.noise_pct / 100.0)
    scale *= _LM2_FACTOR if job.lm_order == 2 else 1.0
    return _joint_full_s(job.archive, job.inventory) * scale


def em_fit_s(job: EmJob) -> float:
    """Return the expected fit seconds of an EM job.

    Example:
        >>> from benchmarks.paper_suite.matrix import em_job
        >>> round(em_fit_s(em_job(Block.MAIN, Archive.BAGNO, Solver.JOINT, Cut.HIDDEN)), 2)
        460.2
    """
    small = _small_factor(job.solver, job.archive, job.cut)
    match job.solver:
        case Solver.JOINT:
            return _joint_s(job)
        case Solver.SEG:
            return _seg_s(job.archive, job.cut, job.inventory) * small
        case Solver.PLAIN:
            return _plain_s(job) * small
        case Solver.CTTS | Solver.CT2:
            raise ValueError(f"{job.solver} is not an EM solver")


def em_resource(fit_s: float) -> Resource:
    """Return the EM function whose timeout fits the estimate.

    Example:
        >>> em_resource(2400.0), em_resource(2401.0)
        (<Resource.EM_STD: 'em_std'>, <Resource.EM_LONG: 'em_long'>)
    """
    return Resource.EM_LONG if fit_s > _LONG_EM_S else Resource.EM_STD


def sa_run_s(solver: Solver, archive: Archive, cut: Cut) -> float:
    """Return the expected run seconds of a baseline job.

    Example:
        >>> sa_run_s(Solver.CTTS, Archive.CEVA, Cut.W2_SMALL)
        300.0
        >>> sa_run_s(Solver.CT2, Archive.COPIALE, Cut.GIVEN)
        4254.0
    """
    match solver:
        case Solver.CTTS:
            return _CTTS_S
        case Solver.CT2:
            return _CT2_S[archive] * _small_factor(solver, archive, cut)
        case Solver.JOINT | Solver.SEG | Solver.PLAIN:
            raise ValueError(f"{solver} is not a baseline solver")


def sa_resource(solver: Solver, run_s: float) -> Resource:
    """Return the CPU function for a baseline job.

    Example:
        >>> sa_resource(Solver.CT2, 4254.0)
        <Resource.CT2_LONG: 'ct2_long'>
    """
    if solver == Solver.CTTS:
        return Resource.CTTS
    return Resource.CT2_LONG if run_s > _LONG_CT2_S else Resource.CT2_STD


def decode_run_s(archive: Archive) -> float:
    """Return the expected seconds of a 100-start CPU decode (scaled from Bagno).

    Example:
        >>> decode_run_s(Archive.BAGNO)
        300.0
    """
    return _DECODE_BAGNO_S * FIT_GLYPHS[archive] / FIT_GLYPHS[Archive.BAGNO]


def warmup_run_s() -> float:
    """Return the billed seconds budgeted for one warm-up call."""
    return _WARMUP_S


def job_seconds(job: Job) -> float:
    """Return the expected run seconds of any job.

    Example:
        >>> from benchmarks.paper_suite.matrix import warmup_job
        >>> job_seconds(warmup_job(Resource.CTTS))
        20.0
    """
    match job:
        case EmJob():
            return job.est_fit_s
        case SaJob() | DecodeJob() | WarmupJob():
            return job.est_run_s


def billed_s(run_s: float) -> float:
    """Return the billed seconds of a call: 1% overhead plus 12 s of start-up.

    Example:
        >>> billed_s(500.0)
        517.0
    """
    return _BILLED_SCALE * run_s + _BILLED_OVERHEAD_S


def job_usd(job: Job) -> float:
    """Return the expected USD of one job."""
    return billed_s(job_seconds(job)) * rate_per_s(job.resource)


def job_p90_usd(job: Job) -> float:
    """Return the P90 USD of one job (GPU x 1.265, CPU x 1.15)."""
    factor = GPU_P90_FACTOR if is_gpu(job.resource) else CPU_P90_FACTOR
    return job_usd(job) * factor


def pooled_eta_s(
    jobs: Iterable[Job], seconds: Callable[[Job], float], *, gpu_cap: int, cpu_cap: int
) -> float:
    """Return the wall-time ETA: the stages run in turn, and each stage pools its calls.

    One stage lasts the longest of four bounds: the GPU billed seconds over ``gpu_cap``,
    the longest GPU call, the CPU billed seconds over ``cpu_cap`` and the longest CPU call.

    Example:
        >>> gpu = (Resource.EM_STD, Resource.EM_LONG)
        >>> jobs = [WarmupJob(f"w{i}", gpu[i % 2], 100.0, 1) for i in range(4)]
        >>> jobs.append(DecodeJob("d", "w0", Archive.BAGNO, Resource.DECODE, 100.0, 2))
        >>> pooled_eta_s(jobs, job_seconds, gpu_cap=2, cpu_cap=40)
        339.0
    """
    stages: dict[int, tuple[list[float], list[float]]] = {}
    for job in jobs:
        lanes = stages.setdefault(job.stage, ([], []))
        lanes[0 if is_gpu(job.resource) else 1].append(billed_s(seconds(job)))
    return sum(
        max(
            sum(gpu) / max(1, gpu_cap),
            max(gpu, default=0.0),
            sum(cpu) / max(1, cpu_cap),
            max(cpu, default=0.0),
        )
        for gpu, cpu in stages.values()
    )


@frozen
class PlanCost:
    """Totals of one plan."""

    gpu_jobs: int
    cpu_jobs: int
    gpu_billed_s: float
    cpu_billed_s: float
    expected_usd: float
    p90_usd: float
    by_block: tuple[tuple[str, int, int, float], ...]
    eta_s: float


def _block_key(job: Job) -> str:
    match job:
        case EmJob() | SaJob():
            return job.block.value
        case DecodeJob():
            return Block.DECODE.value
        case WarmupJob():
            return Block.WARMUP.value


def plan_cost(plan: Plan) -> PlanCost:
    """Sum jobs, billed seconds, USD and a wall-time ETA over a plan."""
    gpu = [job for job in plan.jobs if is_gpu(job.resource)]
    cpu = [job for job in plan.jobs if not is_gpu(job.resource)]
    blocks: dict[str, list[float]] = {}
    for job in plan.jobs:
        row = blocks.setdefault(_block_key(job), [0.0, 0.0, 0.0])
        row[0 if is_gpu(job.resource) else 1] += 1
        row[2] += job_usd(job)
    gpu_s = sum(billed_s(job_seconds(job)) for job in gpu)
    cpu_s = sum(billed_s(job_seconds(job)) for job in cpu)
    eta = pooled_eta_s(plan.jobs, job_seconds, gpu_cap=plan.gpu_cap, cpu_cap=plan.cpu_cap)
    return PlanCost(
        gpu_jobs=len(gpu),
        cpu_jobs=len(cpu),
        gpu_billed_s=gpu_s,
        cpu_billed_s=cpu_s,
        expected_usd=sum(job_usd(job) for job in plan.jobs),
        p90_usd=sum(job_p90_usd(job) for job in plan.jobs),
        by_block=tuple((name, int(r[0]), int(r[1]), r[2]) for name, r in blocks.items()),
        eta_s=eta,
    )
