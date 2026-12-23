"""One EM job: the cohort fit of one arm, start selection and the frozen-key decode.

File map:

- Requests: ``em_payload`` (reads the run folder) and ``EmRequest.from_payload``.
- Starts: ``StartRecord`` (the JSON form of one start), ``select_best_start`` and
  ``effort_starts`` (the search-effort subsets).
- ``EmResult`` and ``run_em``: fit, selection, decode of the selected start, the optional
  per-start export, and the true-key mode.

The selected start is the eligible start with the highest training bound ``L(d)`` (the
objective when the consistency penalty is off). Validation text only scores starts.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Literal

import torch
from attrs import frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.text import Lines, Works
from benchmarks.paper_suite.solvers.em_arms import (
    ArmSwitches,
    arm_switches,
    cohort_config,
    initial_params,
)
from benchmarks.paper_suite.solvers.em_problem import (
    EmProblem,
    build_problem,
    decode_params,
    decoded_json,
)
from benchmarks.paper_suite.solvers.true_key import (
    FixedBound,
    FixedParams,
    fixed_params_bytes,
    load_fixed_params,
    profile_fixed_params,
)
from benchmarks.paper_suite.spec import Ablation, ArrivalMode, Inventory, Solver
from cipher_methods.fast_gpu.engine import Device
from cipher_methods.fast_gpu.hills import (
    ELIGIBLE_START_STATUSES,
    profiled_training_lower_bound,
    train_start_rank_key,
)
from cipher_methods.fast_gpu.optimizer import StartStatus, StartSummary
from cipher_methods.fast_gpu.wall2_cohort import Wall2CohortResult, analyze_wall2_hills
from cipher_methods.fast_gpu.wall2_model import Wall2Params

__all__ = [
    "SEARCH_EFFORT_BLOCKS",
    "EmRequest",
    "EmResult",
    "StartRecord",
    "effort_starts",
    "em_payload",
    "run_em",
    "select_best_start",
]

type Log = Callable[[str], None]

SEARCH_EFFORT_BLOCKS: Mapping[int, tuple[int, ...]] = {
    4: (0,),
    16: (0, 8, 16, 24),
    32: (0, 3, 7, 10, 14, 17, 21, 24),
}
_LOG_INTERVAL = 25
_MIB = 1024.0 * 1024.0


# === Requests ===


def em_payload(run_dir: Path, record: Mapping[str, object]) -> dict[str, object]:
    """Return the self-contained worker payload of one EM request record.

    The payload holds the echoed config, the cut ciphertext, the reference works and,
    for a true-key job, the bytes of its fixed-parameter file.
    """
    inputs = store.as_record(record.get("inputs"))
    payload: dict[str, object] = {
        "job_id": store.text_field(record, "job_id"),
        "config": store.as_record(record.get("config")),
        "cipher": store.read_json(run_dir / store.text_field(inputs, "cipher")),
        "corpus": store.read_json(run_dir / store.text_field(inputs, "corpus")),
        "fixed_params": b"",
    }
    if "true_key" in inputs:
        payload["fixed_params"] = (run_dir / store.text_field(inputs, "true_key")).read_bytes()
    return payload


def _inventory(config: Mapping[str, object]) -> Inventory:
    values = store.as_list(config.get("inventory"))
    ints = [v for v in values if isinstance(v, int) and not isinstance(v, bool)]
    if len(values) != 3 or len(ints) != 3:
        raise ValueError("inventory must hold three integers")
    return Inventory(ints[0], ints[1], ints[2])


@frozen
class EmRequest:
    """Typed inputs of one EM job. ``config`` is echoed unchanged in the result."""

    job_id: str
    config: Mapping[str, object]
    solver: Solver
    ablation: Ablation
    fixed: bool
    kp: int
    lm_order: int
    starts: int
    updates: int
    seed: int
    wave_size: int
    inventory: Inventory
    arrival_mode: ArrivalMode
    export_starts: bool
    true_key: bool
    works: Works
    fit: Lines
    val: Lines
    eval: Lines
    fixed_params: bytes = b""

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> EmRequest:
        """Validate a worker payload built by ``em_payload``."""
        config = store.as_record(payload.get("config"))
        cipher = store.as_record(payload.get("cipher"))
        raw = payload.get("fixed_params", b"")
        if not isinstance(raw, bytes):
            raise ValueError("fixed_params must be bytes")
        request = cls(
            job_id=store.text_field(payload, "job_id"),
            config=config,
            solver=Solver(store.text_field(config, "solver")),
            ablation=Ablation(store.text_field(config, "ablation")),
            fixed=store.bool_field(cipher, "fixed"),
            kp=store.int_field(config, "kp"),
            lm_order=store.int_field(config, "lm_order"),
            starts=store.int_field(config, "starts"),
            updates=store.int_field(config, "updates"),
            seed=store.int_field(config, "seed"),
            wave_size=store.int_field(config, "wave_size"),
            inventory=_inventory(config),
            arrival_mode=ArrivalMode(store.text_field(config, "arrival_mode")),
            export_starts=store.bool_field(config, "export_starts"),
            true_key=store.bool_field(config, "true_key"),
            works=store.works_field(store.as_record(payload.get("corpus")), "works"),
            fit=store.lines_field(cipher, "fit"),
            val=store.lines_field(cipher, "val"),
            eval=store.lines_field(cipher, "eval"),
            fixed_params=raw,
        )
        if request.true_key != bool(raw):
            raise ValueError(f"{request.job_id}: fixed parameters belong to true-key jobs only")
        return request

    @property
    def arm(self) -> ArmSwitches:
        """The switches of this job's arm."""
        return arm_switches(self.solver, self.fixed, self.ablation)


# === Starts ===


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def _optional(record: Mapping[str, object], key: str) -> float | None:
    value = record.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"field {key!r} is not a number")
    return float(value)


def _number(record: Mapping[str, object], key: str) -> float:
    value = _optional(record, key)
    return math.nan if value is None else value


def _status(text: str) -> StartStatus:
    match text:
        case "running" | "stationary" | "capped" | "uncertified" | "support_lost":
            return text
        case "numerical_failure":
            return text
        case _:
            raise ValueError(f"unknown start status {text!r}")


@frozen
class StartRecord:
    """One start: the library summary, ``L(d)``, the validation score and the channels.

    JSON stores a non-finite number as ``null``; reading gives NaN for a required number.
    Selection uses finite objectives only, so the JSON round trip keeps the selection.
    """

    summary: StartSummary
    lower_bound: float | None
    val_bpg: float | None
    p_mark: float
    rho_null_mid: float
    rho_null_space: float
    rho_escape: float

    @property
    def eligible(self) -> bool:
        """Whether the start can be selected."""
        s = self.summary
        return s.status in ELIGIBLE_START_STATUSES and math.isfinite(s.objective)

    def to_json(self) -> dict[str, object]:
        """Return the JSON record (finite numbers or ``null``)."""
        s = self.summary
        return {
            "index": s.index,
            "status": s.status,
            "updates": s.updates,
            "stable_updates": s.stable_updates,
            "objective": _finite(s.objective),
            "lam": _finite(s.lam),
            "pieces": _finite(s.pieces),
            "kkt_gap": _finite(s.kkt_gap),
            "dual_gap": _finite(s.dual_gap),
            "held_residual": _finite(s.held_residual),
            "map_residual": _finite(s.map_residual),
            "objective_change": _finite(s.objective_change),
            "zero_face_escapes": s.zero_face_escapes,
            "null_fraction": _finite(s.null_fraction),
            "dual_gap_sum": _finite(s.dual_gap_sum),
            "lower_bound": self.lower_bound,
            "val_bpg": self.val_bpg,
            "p_mark": self.p_mark,
            "rho_null_mid": self.rho_null_mid,
            "rho_null_space": self.rho_null_space,
            "rho_escape": self.rho_escape,
        }

    @classmethod
    def from_json(cls, record: Mapping[str, object]) -> StartRecord:
        """Read a record written by ``to_json``."""
        summary = StartSummary(
            index=store.int_field(record, "index"),
            status=_status(store.text_field(record, "status")),
            updates=store.int_field(record, "updates"),
            stable_updates=store.int_field(record, "stable_updates"),
            objective=_number(record, "objective"),
            lam=_number(record, "lam"),
            pieces=_number(record, "pieces"),
            kkt_gap=_number(record, "kkt_gap"),
            dual_gap=_number(record, "dual_gap"),
            held_residual=_number(record, "held_residual"),
            map_residual=_number(record, "map_residual"),
            objective_change=_optional(record, "objective_change"),
            zero_face_escapes=store.int_field(record, "zero_face_escapes"),
            null_fraction=_number(record, "null_fraction"),
            dual_gap_sum=_optional(record, "dual_gap_sum"),
        )
        return cls(
            summary=summary,
            lower_bound=_optional(record, "lower_bound"),
            val_bpg=_optional(record, "val_bpg"),
            p_mark=_number(record, "p_mark"),
            rho_null_mid=_number(record, "rho_null_mid"),
            rho_null_space=_number(record, "rho_null_space"),
            rho_escape=_number(record, "rho_escape"),
        )


def select_best_start(
    summaries: Sequence[StartSummary],
    glyphs: int,
    *,
    among: Iterable[int] | None = None,
    use_lower_bound: bool,
) -> int | None:
    """Return the selected start among the eligible starts, or ``None``.

    This is the library's rule: the highest ``L(d)`` (the objective without the
    consistency penalty), then stationary before capped, then the lower index.

    Example:
        >>> def start(i, status, objective, gap):
        ...     args = (0.0, 9.0, 0.0, gap, 0.0, 0.0, None, 0, 0.0, gap)
        ...     return StartSummary(i, status, 5, 0, objective, *args)
        >>> a, b = start(0, "capped", -10.0, 0.0), start(1, "stationary", -9.0, 0.1)
        >>> select_best_start([a, b], 20, use_lower_bound=True)
        0
        >>> select_best_start([a, b], 20, use_lower_bound=False)
        1
        >>> select_best_start([a, b], 20, among=[1], use_lower_bound=True)
        1
    """
    allowed = None if among is None else frozenset(among)
    eligible = [
        s
        for s in summaries
        if s.status in ELIGIBLE_START_STATUSES
        and math.isfinite(s.objective)
        and (allowed is None or s.index in allowed)
    ]
    if not eligible:
        return None
    best = min(
        eligible,
        key=lambda s: train_start_rank_key(s, glyphs=glyphs, use_lower_bound=use_lower_bound),
    )
    return best.index


def effort_starts(r: int, total: int = 100) -> tuple[int, ...]:
    """Return the starts of the search-effort subset ``R = r``.

    ``R=1`` is start 0. ``R=4``, ``R=16`` and ``R=32`` take blocks of four starts (block
    ``b`` holds starts ``4b`` to ``4b+3``). ``R=total`` is every start.

    Example:
        >>> effort_starts(1), effort_starts(4), effort_starts(16)[4:8], len(effort_starts(32))
        ((0,), (0, 1, 2, 3), (32, 33, 34, 35), 32)
    """
    if r == 1:
        return (0,)
    if r == total:
        return tuple(range(total))
    blocks = SEARCH_EFFORT_BLOCKS.get(r)
    if blocks is None or 4 * max(blocks) + 4 > total:
        raise ValueError(f"no search-effort subset R={r} for {total} starts")
    return tuple(4 * b + i for b in blocks for i in range(4))


def _records(cohort: Wall2CohortResult) -> tuple[StartRecord, ...]:
    glyphs = cohort.analysis.train_glyphs
    val = cohort.val_bpg_scores
    return tuple(
        StartRecord(
            summary=s,
            lower_bound=_finite(profiled_training_lower_bound(s, glyphs)),
            val_bpg=None if val is None else _finite(val[s.index]),
            p_mark=p.p_mark,
            rho_null_mid=p.rho_null_mid,
            rho_null_space=p.rho_null_space,
            rho_escape=p.rho_escape,
        )
        for s, p in zip(cohort.analysis.summaries, cohort.all_params, strict=True)
    )


def _checked_best(
    job_id: str, records: Sequence[StartRecord], best: int | None, glyphs: int, use_lb: bool
) -> int:
    if best is None:
        raise ArithmeticError(f"{job_id}: no eligible start")
    restored = [StartRecord.from_json(r.to_json()).summary for r in records]
    if select_best_start(restored, glyphs, use_lower_bound=use_lb) != best:
        raise ArithmeticError(f"{job_id}: the JSON start records select another start")
    return best


# === Results ===


@frozen
class EmResult:
    """Everything one EM job returns. ``to_json`` gives the output record."""

    request: EmRequest
    started_at: float
    finished_at: float
    fit_seconds: float
    device: str
    peak_allocated_mib: float
    peak_reserved_mib: float
    arrival_mode_used: str
    effective_wave_size: int
    num_units: int
    num_codes: int
    train_glyphs: int
    use_lower_bound: bool
    selected_start: int | None
    training_order_resolved: bool
    starts: tuple[StartRecord, ...]
    decoded: Mapping[str, object]
    rescued_starts: int = 0
    true_key: FixedBound | None = None

    @property
    def mode(self) -> Literal["fit", "true_key"]:
        """``true_key`` when the job bounds fixed parameters."""
        return "fit" if self.true_key is None else "true_key"

    def to_json(self) -> dict[str, object]:
        """Return the output record."""
        out: dict[str, object] = {
            "job_id": self.request.job_id,
            "status": "complete",
            "worker_revision": store.WORKER_REVISION,
            "config": dict(self.request.config),
            "mode": self.mode,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "fit_seconds": round(self.fit_seconds, 3),
            "total_seconds": round(self.finished_at - self.started_at, 3),
            "device": self.device,
            "peak_allocated_mib": self.peak_allocated_mib,
            "peak_reserved_mib": self.peak_reserved_mib,
            "arrival_mode_used": self.arrival_mode_used,
            "effective_wave_size": self.effective_wave_size,
            "num_units": self.num_units,
            "num_codes": self.num_codes,
            "train_glyphs": self.train_glyphs,
            "use_lower_bound": self.use_lower_bound,
            "selected_start": self.selected_start,
            "training_order_resolved": self.training_order_resolved,
            "eligible_count": sum(s.eligible for s in self.starts),
            "rescued_starts": self.rescued_starts,
            "starts": [s.to_json() for s in self.starts],
            **self.decoded,
        }
        if self.true_key is not None:
            bound = self.true_key
            out["true_key"] = {
                "lower_bound": _finite(bound.lower_bound),
                "objective": _finite(bound.objective),
                "dual_gap_sum": _finite(bound.dual_gap_sum),
                "sweeps": bound.sweeps,
                "converged": bound.converged,
            }
        return out


# === Fitting ===


def _observer(job_id: str, log: Log | None, t0: float) -> Callable[[str, int], None] | None:
    if log is None:
        return None

    def observe(event: str, index: int) -> None:
        if event == "setup" or (event == "update" and (index == 1 or index % _LOG_INTERVAL == 0)):
            log(f"[em:{job_id}] {event}={index} elapsed={time.perf_counter() - t0:.1f}s")

    return observe


def _fit(
    request: EmRequest, problem: EmProblem, device: Device, log: Log | None
) -> Wall2CohortResult:
    arm = request.arm
    cfg = cohort_config(
        arm,
        starts=request.starts,
        updates=request.updates,
        seed=request.seed,
        wave_size=request.wave_size,
        arrival_mode=request.arrival_mode,
        logspace_rescue="refuse" if device == "cuda" else "logspace",
        observer=_observer(request.job_id, log, time.perf_counter()),
    )
    initial = initial_params(
        arm, problem.op, problem.alphabet.codes, seed=request.seed, starts=request.starts
    )
    val = problem.alphabet.prepare(request.val, reserved=request.fixed) if request.val else None
    return analyze_wall2_hills(
        problem.op,
        problem.lattice.runs,
        problem.lattice.occurrences,
        problem.lattice.ids,
        problem.alphabet.codes,
        request.fit,
        cfg,
        val_runs=None if val is None else val.runs,
        val_occurrences=0 if val is None else val.occurrences,
        val_passages=None if val is None else request.val,
        escape_model=problem.alphabet.escape,
        device=device,
        init_params_override=initial,
        reserved_oov_prob=arm.smoothing,
        val_smoothing=arm.smoothing,
    )


def _write_volume_file(path: Path, data: bytes) -> None:
    # Volume files become durable at ``volume.commit()``; the rename keeps readers safe.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _export(
    folder: Path,
    problem: EmProblem,
    records: Sequence[StartRecord],
    params: Sequence[Wall2Params],
    manifest: Mapping[str, object],
) -> None:
    codes, units = problem.alphabet.codes, problem.op.units
    for record, point in zip(records, params, strict=True):
        data = fixed_params_bytes(FixedParams(point, codes, units))
        _write_volume_file(folder / f"start_{record.summary.index:03d}.npz", data)
    text = json.dumps(manifest, sort_keys=True, allow_nan=False)
    _write_volume_file(folder / "starts.json", text.encode("utf-8"))


def _device_name(device: Device) -> str:
    if device == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name()
    return "cpu"


def _peaks(device: Device) -> tuple[float, float]:
    if device != "cuda" or not torch.cuda.is_available():
        return 0.0, 0.0
    allocated = round(torch.cuda.max_memory_allocated() / _MIB, 2)
    return allocated, round(torch.cuda.max_memory_reserved() / _MIB, 2)


def _true_key_result(
    request: EmRequest, problem: EmProblem, device: Device, started: float
) -> EmResult:
    fixed = load_fixed_params(request.fixed_params)
    if fixed.codes != problem.alphabet.codes or fixed.units != problem.op.units:
        raise ValueError(f"{request.job_id}: the fixed parameters use other codes or units")
    cfg = cohort_config(
        request.arm,
        starts=1,
        updates=request.updates,
        seed=request.seed,
        wave_size=1,
        arrival_mode=request.arrival_mode,
        logspace_rescue="refuse" if device == "cuda" else "logspace",
    )
    t0 = time.perf_counter()
    bound = profile_fixed_params(problem, fixed.params, cfg, device)
    fit_s = time.perf_counter() - t0
    allocated, reserved = _peaks(device)
    return EmResult(
        request=request,
        started_at=started,
        finished_at=time.time(),
        fit_seconds=fit_s,
        device=_device_name(device),
        peak_allocated_mib=allocated,
        peak_reserved_mib=reserved,
        arrival_mode_used=str(request.arrival_mode),
        effective_wave_size=1,
        num_units=problem.op.num_units,
        num_codes=len(problem.alphabet.codes),
        train_glyphs=bound.glyphs,
        use_lower_bound=request.arm.regularization == "pr1",
        selected_start=None,
        training_order_resolved=True,
        starts=(),
        decoded=decoded_json(problem, decode_params(problem, fixed.params)),
        true_key=bound,
    )


def run_em(
    request: EmRequest,
    *,
    device: Device = "cuda",
    export_dir: Path | None = None,
    log: Log | None = None,
) -> EmResult:
    """Fit one EM job, select its start and decode it; or bound fixed parameters.

    Args:
        request: The job inputs.
        device: ``"cuda"`` in the GPU containers, ``"cpu"`` for local checks.
        export_dir: Folder for per-start parameters (the mounted Volume); required when
            the job exports its starts.
        log: Optional progress printer.
    Returns:
        The result; ``to_json`` gives the output record.
    Raises:
        ArithmeticError: No eligible start, or the JSON records select another start.
    """
    if request.export_starts and export_dir is None:
        raise ValueError(f"{request.job_id} exports its starts but has no export folder")
    started = time.time()
    if device == "cuda":
        torch.set_num_threads(1)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    arm = request.arm
    problem = build_problem(
        request.fit,
        request.eval,
        request.works,
        fixed=request.fixed,
        kp=request.kp,
        lm_order=request.lm_order,
        inventory=request.inventory,
        arm=arm,
    )
    if request.true_key:
        return _true_key_result(request, problem, device, started)
    t0 = time.perf_counter()
    cohort = _fit(request, problem, device, log)
    if device == "cuda":
        torch.cuda.synchronize()
    fit_s = time.perf_counter() - t0
    analysis = cohort.analysis
    use_lb = arm.regularization == "pr1"
    records = _records(cohort)
    best = _checked_best(
        request.job_id, records, analysis.best_start, analysis.train_glyphs, use_lb
    )
    if export_dir is not None and request.export_starts:
        manifest = {
            "job_id": request.job_id,
            "train_glyphs": analysis.train_glyphs,
            "use_lower_bound": use_lb,
            "selected_start": best,
            "starts": [r.to_json() for r in records],
        }
        _export(export_dir / request.job_id, problem, records, cohort.all_params, manifest)
    decoded = decoded_json(problem, decode_params(problem, cohort.all_params[best]))
    allocated, reserved = _peaks(device)
    return EmResult(
        request=request,
        started_at=started,
        finished_at=time.time(),
        fit_seconds=fit_s,
        device=_device_name(device),
        peak_allocated_mib=allocated,
        peak_reserved_mib=reserved,
        arrival_mode_used=cohort.arrival_mode_used,
        effective_wave_size=analysis.effective_wave_size,
        num_units=problem.op.num_units,
        num_codes=len(problem.alphabet.codes),
        train_glyphs=analysis.train_glyphs,
        use_lower_bound=use_lb,
        selected_start=best,
        training_order_resolved=analysis.training_order_resolved,
        starts=records,
        decoded=decoded,
        rescued_starts=len(cohort.rescued_starts_ever),
    )
