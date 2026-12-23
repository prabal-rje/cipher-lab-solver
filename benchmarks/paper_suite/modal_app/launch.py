"""Dispatch the planned jobs of one run folder, inside the budget.

File map:

- Exit codes, poll results and the effects: ``Backend``, ``Clock`` and ``Workers``.
- ``Run`` and ``load_run``: the jobs of the chosen stages, their requests and the
  resume scan (a valid output is skipped; an invalid one moves to ``outputs/stale/``).
- Budget rules: ``launch_problem``, ``admits``, ``should_abort`` and ``preempt_suspect``.
- ``dispatch``: every 2 s, poll each call, apply the hard abort, then fill free slots.
- ``dry_run_lines`` and ``status_lines``: reports that make no Modal call.

The budget has three layers:

1. Launch: refuse when ledger spend plus the P90 of the jobs to run exceeds the cap.
2. Admission: spawn a job only when ledger spend, the P90 of the running calls and the
   P90 of the job fit under the cap. A running call counts at least its accrued price.
3. Hard abort: when ledger spend plus the accrued price of the running calls reaches
   97% of the cap, cancel every call and stop dispatch.

Scheduling: stage order, then the longest estimate first, with at most ``gpu_cap`` GPU
calls and ``cpu_cap`` CPU calls at once. A decode job waits for its source job, and
a job waits for the warm-up of its function when the run has one. An infrastructure
failure gets one more attempt; a solver error, a timeout or an invalid output gets none.
"""

from __future__ import annotations

import fnmatch
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Final, Literal, Protocol

from attrs import frozen

from benchmarks.paper_suite import cost, store
from benchmarks.paper_suite.modal_app import billing
from benchmarks.paper_suite.modal_app.billing import Flight, Ledger
from benchmarks.paper_suite.spec import (
    DecodeJob,
    EmJob,
    Job,
    Plan,
    Resource,
    SaJob,
    WarmupJob,
    is_gpu,
)

__all__ = [
    "ABORT_FRACTION",
    "EXIT_ABORT",
    "EXIT_BUDGET",
    "EXIT_FAILED",
    "POLL_S",
    "Backend",
    "Clock",
    "Failed",
    "Finished",
    "Outcome",
    "Poll",
    "Run",
    "Running",
    "Scan",
    "SystemClock",
    "Workers",
    "admits",
    "dispatch",
    "dry_run_lines",
    "launch_problem",
    "load_run",
    "preempt_suspect",
    "settle_open_calls",
    "should_abort",
    "status_lines",
]

EXIT_FAILED: Final = 2
EXIT_ABORT: Final = 3
EXIT_BUDGET: Final = 4
POLL_S: Final = 2.0
ABORT_FRACTION: Final = 0.97
_PREEMPT_FACTOR: Final = 1.5
_PREEMPT_SLACK_S: Final = 120.0
_MESSAGE_CHARS: Final = 4000

type FailureKind = Literal["solver", "timeout", "infrastructure"]


# === Poll results and effects ===


@frozen
class Running:
    """The call has no result yet."""


@frozen
class Finished:
    """The call returned; ``text`` is the JSON text of its result."""

    text: str


@frozen
class Failed:
    """The call failed. Only an ``infrastructure`` failure gets another attempt."""

    kind: FailureKind
    message: str


type Poll = Running | Finished | Failed


class Backend(Protocol):
    """Spawns, polls and cancels calls of the six Modal functions."""

    def spawn(self, resource: Resource, payload: Mapping[str, object]) -> str:
        """Start one call and return its call ID."""
        ...

    def poll(self, call_id: str) -> Poll:
        """Return the state of a call without waiting."""
        ...

    def cancel(self, call_id: str) -> None:
        """Cancel a call and stop its container."""
        ...


class Clock(Protocol):
    """Wall time in seconds and a sleep."""

    def now(self) -> float:
        """Return the current time."""
        ...

    def sleep(self, seconds: float) -> None:
        """Wait."""
        ...


class Workers(Protocol):
    """Payloads of request records and output records of worker results."""

    def payload(self, record: Mapping[str, object]) -> dict[str, object]:
        """Return the worker payload of a request record."""
        ...

    def output(self, record: Mapping[str, object], text: str) -> dict[str, object]:
        """Return the output record of a worker result; ``ValueError`` when malformed."""
        ...


@frozen
class SystemClock:
    """The real clock."""

    def now(self) -> float:
        """Return ``time.time()``."""
        return time.time()

    def sleep(self, seconds: float) -> None:
        """Call ``time.sleep``."""
        time.sleep(seconds)


# === The run ===


@frozen
class Run:
    """The jobs of one launch, their requests, their prices and the limits."""

    run_dir: Path
    todo: tuple[Job, ...]
    done: frozenset[str]
    records: Mapping[str, Mapping[str, object]]
    resources: Mapping[str, Resource]
    warmups: Mapping[Resource, str]
    seconds: Mapping[str, float]
    p90: Mapping[str, float]
    max_usd: float
    gpu_cap: int
    cpu_cap: int
    max_attempts: int


@frozen
class Scan:
    """What the resume scan found: invalid outputs, missing requests, forced jobs."""

    invalid: tuple[tuple[str, str], ...]
    missing: tuple[str, ...]
    forced: tuple[str, ...]


def _family(job: Job) -> str:
    match job:
        case EmJob():
            parts: tuple[object, ...] = (
                job.block,
                job.archive,
                job.solver,
                job.cut,
                job.ablation,
                job.kp,
                job.lm_order,
                job.corpus,
                job.noise_pct,
                job.starts,
                job.updates,
                job.inventory.label(),
                job.arrival_mode,
                job.shuffle,
            )
        case SaJob():
            parts = (job.block, job.archive, job.solver, job.cut, job.ngram_order, job.noise_pct)
        case DecodeJob():
            parts = ("decode", job.archive)
        case WarmupJob():
            parts = ("warmup", job.resource)
    return "|".join(str(part) for part in parts)


def _reported_s(job: Job, output: Mapping[str, object]) -> float | None:
    value = output.get("fit_seconds" if isinstance(job, EmJob) else "total_seconds")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _requests(
    run_dir: Path, jobs: Iterable[Job]
) -> tuple[dict[str, Mapping[str, object]], tuple[str, ...]]:
    records: dict[str, Mapping[str, object]] = {}
    missing: list[str] = []
    for job in jobs:
        path = store.request_path(run_dir, job.job_id)
        if path.exists():
            records[job.job_id] = store.as_record(store.read_json(path))
        else:
            missing.append(job.job_id)
    return records, tuple(missing)


def _output_check(
    path: Path, job_id: str, record: Mapping[str, object]
) -> tuple[str | None, Mapping[str, object]]:
    try:
        output = store.read_json(path)
    except ValueError as error:
        return f"unreadable output: {error}", {}
    config = store.as_record(record.get("config"))
    problem = store.output_problem(output, job_id=job_id, config=config)
    return problem, store.as_record(output) if problem is None else {}


def _scan_outputs(
    run_dir: Path,
    jobs: Iterable[Job],
    records: Mapping[str, Mapping[str, object]],
    *,
    move: bool,
) -> tuple[frozenset[str], tuple[tuple[str, str], ...], dict[str, float]]:
    done: set[str] = set()
    invalid: list[tuple[str, str]] = []
    observed: dict[str, float] = {}
    for job in jobs:
        path = store.output_path(run_dir, job.job_id)
        if job.job_id not in records or not path.exists():
            continue
        problem, output = _output_check(path, job.job_id, records[job.job_id])
        if problem is not None:
            invalid.append((job.job_id, problem))
            if move:
                store.move_to_stale(run_dir, path)
            continue
        done.add(job.job_id)
        seconds = _reported_s(job, output)
        if seconds is not None:
            family = _family(job)
            observed[family] = max(seconds, observed.get(family, 0.0))
    return frozenset(done), tuple(invalid), observed


def load_run(
    run_dir: Path,
    plan: Plan,
    *,
    stage: int,
    force: str | None = None,
    max_attempts: int = 2,
    execute: bool = False,
) -> tuple[Run, Scan]:
    """Select the jobs up to ``stage``, read their requests and scan their outputs.

    Only ``execute`` moves files: forced and invalid outputs go to ``outputs/stale/``.
    Without it, forced jobs count as not done and nothing moves. A job without a
    request is not done; ``Scan.missing`` lists it, and the launcher refuses to spawn
    while the list is not empty. Run seconds prefer the longest observed time of a
    completed job of the same cell (for example the same cell at another seed).
    """
    selected = tuple(job for job in plan.jobs if job.stage <= stage)
    forced = tuple(
        job.job_id
        for job in selected
        if force is not None and fnmatch.fnmatchcase(job.job_id, force)
    )
    if execute:
        store.stale_matching(run_dir, forced)
    records, missing = _requests(run_dir, selected)
    scanned = [job for job in selected if job.job_id not in forced]
    done, invalid, observed = _scan_outputs(run_dir, scanned, records, move=execute)
    seconds = {job.job_id: observed.get(_family(job), cost.job_seconds(job)) for job in selected}
    todo = sorted(
        (job for job in selected if job.job_id not in done),
        key=lambda job: (job.stage, -seconds[job.job_id], job.job_id),
    )
    run = Run(
        run_dir=run_dir,
        todo=tuple(todo),
        done=done,
        records=records,
        resources={job.job_id: job.resource for job in selected},
        warmups={job.resource: job.job_id for job in selected if isinstance(job, WarmupJob)},
        seconds=seconds,
        p90={job.job_id: billing.p90_usd(job, seconds[job.job_id]) for job in selected},
        max_usd=plan.max_usd,
        gpu_cap=plan.gpu_cap,
        cpu_cap=plan.cpu_cap,
        max_attempts=max_attempts,
    )
    return run, Scan(invalid, missing, forced)


# === Budget rules ===


def launch_problem(run: Run, spent: float) -> str | None:
    """Return why the launch check refuses the run, or ``None`` when it passes.

    The check refuses when ledger spend plus the P90 of the jobs to run exceeds the cap.
    """
    p90 = sum(run.p90[job.job_id] for job in run.todo)
    if spent + p90 <= run.max_usd:
        return None
    return (
        f"ledger spend {spent:.2f} plus P90 {p90:.2f} of {len(run.todo)} jobs "
        f"exceeds --max-usd {run.max_usd:.2f}"
    )


def admits(spent: float, running_p90: float, job_p90: float, max_usd: float) -> bool:
    """Return whether a job may start under the cap.

    Example:
        >>> admits(10.0, 3.0, 2.0, 15.0), admits(10.0, 3.0, 2.01, 15.0)
        (True, False)
    """
    return spent + running_p90 + job_p90 <= max_usd


def should_abort(accrued: float, max_usd: float) -> bool:
    """Return whether accrued spend has reached 97% of the cap.

    Example:
        >>> should_abort(14.54, 15.0), should_abort(14.55, 15.0)
        (False, True)
    """
    return accrued >= ABORT_FRACTION * max_usd - 1e-9


def preempt_suspect(elapsed_s: float, reported_s: float) -> bool:
    """Return whether a call took so long that Modal probably restarted it.

    Example:
        >>> preempt_suspect(869.0, 500.0), preempt_suspect(871.0, 500.0)
        (False, True)
    """
    return elapsed_s > _PREEMPT_FACTOR * reported_s + _PREEMPT_SLACK_S


def settle_open_calls(ledger: Ledger, now: float) -> float:
    """Price every spawned call that the ledger never closed, and record the prices.

    Such calls come from a launcher that died. Each gets ``billing.settle_usd``: up to the
    recorded app stop, else up to its function timeout. Returns the settled USD.
    """
    events = ledger.events()
    total = 0.0
    for spawn in billing.open_spawns(events):
        usd = round(billing.settle_usd(spawn, events, now), 6)
        ledger.append(
            {
                "event": "settle",
                "at": now,
                "job_id": spawn.get("job_id"),
                "call_id": spawn.get("call_id"),
                "resource": spawn.get("resource"),
                "usd": usd,
            }
        )
        total += usd
    return total


# === Dispatch ===


@frozen
class Outcome:
    """What one ``dispatch`` did."""

    code: int
    spawned: int
    completed: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]
    spent_usd: float
    suspects: tuple[str, ...]


class _Loop:
    """Working state of one ``dispatch`` call; only the loop changes it."""

    def __init__(
        self,
        run: Run,
        effects: tuple[Backend, Workers, Clock, Ledger],
        log: Callable[[str], None] | None,
    ) -> None:
        self.run = run
        self.backend, self.workers, self.clock, self.ledger = effects
        self.log = log
        self.jobs = {job.job_id: job for job in run.todo}
        self.order = {job.job_id: index for index, job in enumerate(run.todo)}
        self.pending: list[Job] = list(run.todo)
        self.flights: dict[str, Flight] = {}
        self.attempts: dict[str, int] = {}
        self.done: set[str] = set(run.done)
        self.completed: list[str] = []
        self.failed: dict[str, str] = {}
        self.suspects: list[str] = []
        self.spent = billing.spent_usd(self.ledger.events())
        self.spawned = 0

    def _say(self, message: str) -> None:
        if self.log is not None:
            self.log(message)

    def step(self) -> int | None:
        for call_id in list(self.flights):
            self._collect(call_id)
        now = self.clock.now()
        if should_abort(self._accrued(now), self.run.max_usd):
            self._abort(now)
            return EXIT_ABORT
        self._drop_blocked()
        for job in list(self.pending):
            if self._ready(job) and self._slot_free(job) and self._admitted(job):
                self._spawn(job)
        return None if self.flights else self._final_code()

    def _accrued(self, now: float) -> float:
        return self.spent + sum(billing.accrued_usd(f, now) for f in self.flights.values())

    def _collect(self, call_id: str) -> None:
        poll = self.backend.poll(call_id)
        if isinstance(poll, Running):
            return
        flight = self.flights.pop(call_id)
        now = self.clock.now()
        match poll:
            case Finished(text=text):
                self._finish(flight, text, now)
            case Failed(kind=kind, message=message):
                self._close(flight, now, kind, message, None)

    def _finish(self, flight: Flight, text: str, now: float) -> None:
        record = self.run.records[flight.job_id]
        try:
            output = self.workers.output(record, text)
        except ValueError as error:
            self._close(flight, now, "invalid", str(error), None)
            return
        config = store.as_record(record.get("config"))
        problem = store.output_problem(output, job_id=flight.job_id, config=config)
        if problem is not None:
            self._close(flight, now, "invalid", problem, None)
            return
        path = store.output_path(self.run.run_dir, flight.job_id)
        store.write_json(path, output, indent=None)
        self._close(flight, now, "complete", "", _reported_s(self.jobs[flight.job_id], output))

    def _close(
        self, flight: Flight, now: float, outcome: str, message: str, reported: float | None
    ) -> None:
        elapsed = now - flight.spawned_at
        usd = round(billing.call_usd(flight.resource, elapsed), 6)
        suspect = reported is not None and preempt_suspect(elapsed, reported)
        self.ledger.append(
            {
                "event": "result",
                "at": now,
                "job_id": flight.job_id,
                "attempt": flight.attempt,
                "call_id": flight.call_id,
                "resource": str(flight.resource),
                "outcome": outcome,
                "elapsed_s": round(elapsed, 3),
                "reported_s": reported,
                "usd": usd,
                "preempt_suspect": suspect,
                "message": message[-_MESSAGE_CHARS:],
            }
        )
        self.spent += usd
        if suspect:
            self.suspects.append(flight.job_id)
        first = message.splitlines()[0] if message else ""
        self._say(
            f"{outcome} {flight.job_id} after {elapsed:.0f} s, {usd:.4f} USD "
            f"(spent {self.spent:.2f}) {first}".rstrip()
        )
        self._settle_job(flight, outcome, first)

    def _settle_job(self, flight: Flight, outcome: str, reason: str) -> None:
        job_id = flight.job_id
        if outcome == "complete":
            self.done.add(job_id)
            self.completed.append(job_id)
        elif outcome == "infrastructure" and flight.attempt < self.run.max_attempts:
            self.pending.append(self.jobs[job_id])
            self.pending.sort(key=lambda job: self.order[job.job_id])
        else:
            self.failed[job_id] = f"{outcome}: {reason}"

    def _dependencies(self, job: Job) -> tuple[str, ...]:
        source = (job.source_job_id,) if isinstance(job, DecodeJob) else ()
        warmup = self.run.warmups.get(job.resource)
        return source + ((warmup,) if warmup is not None and warmup != job.job_id else ())

    def _drop_blocked(self) -> None:
        live = {job.job_id for job in self.pending} | {f.job_id for f in self.flights.values()}
        for job in list(self.pending):
            dead = [d for d in self._dependencies(job) if d not in self.done and d not in live]
            if dead:
                self.pending.remove(job)
                self.failed[job.job_id] = f"blocked: {dead[0]} has no valid output"

    def _ready(self, job: Job) -> bool:
        return all(dep in self.done for dep in self._dependencies(job))

    def _slot_free(self, job: Job) -> bool:
        gpu = is_gpu(job.resource)
        busy = sum(1 for flight in self.flights.values() if is_gpu(flight.resource) == gpu)
        return busy < (self.run.gpu_cap if gpu else self.run.cpu_cap)

    def _admitted(self, job: Job) -> bool:
        now = self.clock.now()
        running = sum(
            max(flight.p90_usd, billing.accrued_usd(flight, now))
            for flight in self.flights.values()
        )
        return admits(self.spent, running, self.run.p90[job.job_id], self.run.max_usd)

    def _spawn(self, job: Job) -> None:
        try:
            payload = self.workers.payload(self.run.records[job.job_id])
        except (OSError, ValueError) as error:
            self.pending.remove(job)
            self.failed[job.job_id] = f"payload: {error}"
            return
        attempt = self.attempts.get(job.job_id, 0) + 1
        spawned_at = self.clock.now()
        call_id = self.backend.spawn(job.resource, payload)
        p90 = self.run.p90[job.job_id]
        self.flights[call_id] = Flight(job.job_id, attempt, call_id, job.resource, spawned_at, p90)
        self.attempts[job.job_id] = attempt
        self.pending.remove(job)
        self.spawned += 1
        self._say(f"spawn {job.job_id} on {job.resource} (attempt {attempt})")
        self.ledger.append(
            {
                "event": "spawn",
                "at": spawned_at,
                "job_id": job.job_id,
                "attempt": attempt,
                "call_id": call_id,
                "resource": str(job.resource),
                "p90_usd": round(p90, 6),
            }
        )

    def _abort(self, now: float) -> None:
        accrued = self._accrued(now)
        self.ledger.append(
            {
                "event": "abort",
                "at": now,
                "accrued_usd": round(accrued, 6),
                "max_usd": self.run.max_usd,
            }
        )
        self._say(f"hard abort: accrued {accrued:.2f} USD reached 97% of {self.run.max_usd:.2f}")
        self.cancel_all()
        for job in self.pending:
            self.failed[job.job_id] = "not dispatched: hard abort"
        self.pending.clear()

    def cancel_all(self) -> None:
        for call_id, flight in list(self.flights.items()):
            self.backend.cancel(call_id)
            now = self.clock.now()
            elapsed = now - flight.spawned_at
            usd = round(billing.call_usd(flight.resource, elapsed), 6)
            self.ledger.append(
                {
                    "event": "cancel",
                    "at": now,
                    "job_id": flight.job_id,
                    "attempt": flight.attempt,
                    "call_id": call_id,
                    "resource": str(flight.resource),
                    "elapsed_s": round(elapsed, 3),
                    "usd": usd,
                }
            )
            self.spent += usd
            self.failed[flight.job_id] = "cancelled"
            del self.flights[call_id]
            self._say(f"cancelled {flight.job_id} after {elapsed:.0f} s, {usd:.4f} USD")

    def _final_code(self) -> int:
        for job in self.pending:
            self.failed[job.job_id] = "not admitted: the cap leaves no room for its P90"
        stuck = bool(self.pending)
        self.pending.clear()
        if stuck:
            return EXIT_BUDGET
        return EXIT_FAILED if self.failed else 0

    def outcome(self, code: int) -> Outcome:
        return Outcome(
            code=code,
            spawned=self.spawned,
            completed=tuple(self.completed),
            failed=tuple(sorted(self.failed.items())),
            spent_usd=self.spent,
            suspects=tuple(self.suspects),
        )


def dispatch(
    run: Run,
    backend: Backend,
    workers: Workers,
    clock: Clock,
    ledger: Ledger,
    *,
    log: Callable[[str], None] | None = None,
) -> Outcome:
    """Run every job of ``run`` to completion, failure or the hard abort.

    Every ``POLL_S`` seconds the loop polls each call, writes each valid output
    atomically with one ledger line, applies the hard abort and fills free slots. When
    the loop stops for any reason, including an exception, it cancels the calls that
    are still running.

    Returns:
        The outcome. Its code is 0 when every job completed, ``EXIT_FAILED`` after a
        failure, ``EXIT_ABORT`` after the hard abort and ``EXIT_BUDGET`` when the cap
        left jobs undispatched.
    """
    loop = _Loop(run, (backend, workers, clock, ledger), log)
    try:
        code = loop.step()
        while code is None:
            clock.sleep(POLL_S)
            code = loop.step()
    finally:
        loop.cancel_all()
    return loop.outcome(code)


# === Reports ===


def _eta_s(run: Run, jobs: Iterable[Job]) -> float:
    return cost.pooled_eta_s(
        jobs, lambda job: run.seconds[job.job_id], gpu_cap=run.gpu_cap, cpu_cap=run.cpu_cap
    )


def _function_row(run: Run, resource: Resource, jobs: list[Job]) -> str:
    seconds = sum(cost.billed_s(run.seconds[job.job_id]) for job in jobs)
    p50 = sum(billing.p50_usd(job, run.seconds[job.job_id]) for job in jobs)
    p90 = sum(run.p90[job.job_id] for job in jobs)
    row = f"{resource:<10}{len(jobs):>6}{seconds / 3600:>9.2f}{p50:>10.2f}{p90:>10.2f}"
    return f"{row}{_eta_s(run, jobs) / 3600:>8.2f}"


def dry_run_lines(run: Run, scan: Scan, spent: float) -> tuple[str, ...]:
    """Return the dry-run report: per function jobs, hours, P50 USD, P90 USD and ETA.

    A function row gives the ETA of that function alone. The total ETA pools all calls:
    the GPU functions share ``gpu_cap`` containers, the CPU functions share ``cpu_cap``,
    and the stages run in turn.
    """
    lines = [f"{'function':<10}{'jobs':>6}{'hours':>9}{'P50 USD':>10}{'P90 USD':>10}{'ETA h':>8}"]
    for resource in Resource:
        jobs = [job for job in run.todo if job.resource == resource]
        if jobs:
            lines.append(_function_row(run, resource, jobs))
    eta = _eta_s(run, run.todo)
    p50 = sum(billing.p50_usd(job, run.seconds[job.job_id]) for job in run.todo)
    p90 = sum(run.p90[job.job_id] for job in run.todo)
    lines += [
        f"{'total':<10}{len(run.todo):>6}{'':>9}{p50:>10.2f}{p90:>10.2f}{eta / 3600:>8.2f}",
        f"done {len(run.done)}; to run {len(run.todo)}; forced {len(scan.forced)}; "
        f"invalid outputs {len(scan.invalid)}; missing requests {len(scan.missing)}",
        f"ledger spend {spent:.2f}; spend plus P90 {spent + p90:.2f}; cap {run.max_usd:.2f}",
        launch_problem(run, spent) or "launch check passes",
    ]
    return tuple(lines)


def status_lines(run: Run, scan: Scan, events: tuple[dict[str, object], ...]) -> tuple[str, ...]:
    """Return the status report of a run folder from its outputs and its ledger."""
    lines = [f"{'function':<10}{'done':>6}{'to run':>8}"]
    for resource in Resource:
        done = sum(1 for job_id in run.done if run.resources[job_id] == resource)
        todo = sum(1 for job in run.todo if job.resource == resource)
        if done or todo:
            lines.append(f"{resource:<10}{done:>6}{todo:>8}")
    results = [e for e in events if e.get("event") == "result"]
    failures = sum(1 for e in results if e.get("outcome") != "complete")
    suspects = sum(1 for e in results if e.get("preempt_suspect") is True)
    lines += [
        f"invalid outputs {len(scan.invalid)}; missing requests {len(scan.missing)}",
        f"ledger spend {billing.spent_usd(events):.2f}; open calls "
        f"{len(billing.open_spawns(events))}; failed calls {failures}; "
        f"preemption suspects {suspects}",
    ]
    return tuple(lines)
