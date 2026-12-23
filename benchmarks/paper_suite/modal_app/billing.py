"""Prices, the spend ledger and the check against Modal's billing report.

File map:

- Prices: ``p50_usd`` and ``p90_usd`` of a planned job, ``call_usd`` of a finished
  call and ``accrued_usd`` of a running call.
- ``Ledger``: one JSON line per event in ``ledger.jsonl``; ``spent_usd``,
  ``open_spawns`` and ``settle_usd`` read the events.
- Billing report: ``billing_report_command``, ``billed_usd`` and ``billing_check``.

The ledger prices a call as the launcher sees it: from spawn until the launcher sees
the result, plus the idle scale-down window. That span holds the cold start, which
Modal bills, and some queue and polling time, which it does not bill. So the ledger
is an upper bound of the bill. ``modal billing report`` gives the bill itself.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Final

from attrs import frozen

from benchmarks.paper_suite import cost, store
from benchmarks.paper_suite.modal_app.functions import FUNCTIONS, SCALEDOWN_S
from benchmarks.paper_suite.spec import Job, Resource, is_gpu

__all__ = [
    "BILLING_TOLERANCE",
    "LEDGER_NAME",
    "BillingCheck",
    "Flight",
    "Ledger",
    "accrued_usd",
    "billed_usd",
    "billing_check",
    "billing_report_command",
    "call_usd",
    "open_spawns",
    "p50_usd",
    "p90_usd",
    "projected_spent_usd",
    "settle_usd",
    "spent_usd",
]

LEDGER_NAME: Final = "ledger.jsonl"
BILLING_TOLERANCE: Final = 0.10
_CLOSING: Final = frozenset({"result", "cancel", "settle"})


def p50_usd(job: Job, seconds: float | None = None) -> float:
    """Return the expected USD of a job from its run seconds (the time table by default).

    Example:
        >>> from benchmarks.paper_suite.matrix import warmup_job
        >>> round(p50_usd(warmup_job(Resource.EM_STD)), 6)
        0.040942
    """
    run_s = cost.job_seconds(job) if seconds is None else seconds
    return cost.billed_s(run_s) * cost.rate_per_s(job.resource)


def p90_usd(job: Job, seconds: float | None = None) -> float:
    """Return the P90 USD of a job: P50 times 1.265 on an H100, 1.15 on CPU.

    Example:
        >>> from benchmarks.paper_suite.matrix import warmup_job
        >>> job = warmup_job(Resource.EM_STD)
        >>> round(p90_usd(job) / p50_usd(job), 3)
        1.265
    """
    factor = cost.GPU_P90_FACTOR if is_gpu(job.resource) else cost.CPU_P90_FACTOR
    return p50_usd(job, seconds) * factor


def call_usd(resource: Resource, elapsed_s: float) -> float:
    """Return the ledger price of a call that ran ``elapsed_s`` from spawn to result.

    Example:
        >>> round(call_usd(Resource.CTTS, 295.0), 6)
        0.018384
    """
    return cost.rate_per_s(resource) * (max(0.0, elapsed_s) + SCALEDOWN_S)


@frozen
class Flight:
    """One spawned call that has no result yet."""

    job_id: str
    attempt: int
    call_id: str
    resource: Resource
    spawned_at: float
    p90_usd: float


def accrued_usd(flight: Flight, now: float) -> float:
    """Return the ledger price of a running call if it stopped at ``now``."""
    return call_usd(flight.resource, now - flight.spawned_at)


@frozen
class Ledger:
    """Append-only event log of one run folder (``ledger.jsonl``).

    Each event is one JSON object on one line, written with ``flush`` and ``fsync``.
    Events with a ``usd`` field (``result``, ``cancel``, ``settle``) are spend.
    """

    path: Path

    @classmethod
    def of(cls, run_dir: Path) -> Ledger:
        """Return the ledger of a run folder."""
        return cls(run_dir / LEDGER_NAME)

    def append(self, event: Mapping[str, object]) -> None:
        """Append one event and make it durable."""
        line = json.dumps(dict(event), sort_keys=True, allow_nan=False) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def events(self) -> tuple[dict[str, object], ...]:
        """Return every event in order. A malformed line raises ``ValueError``."""
        if not self.path.exists():
            return ()
        text = self.path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            raise ValueError(f"{self.path} ends inside an event; inspect it before a run")
        events: list[dict[str, object]] = []
        for number, line in enumerate(text.splitlines(), start=1):
            try:
                events.append(store.as_record(json.loads(line)))
            except ValueError as error:
                raise ValueError(f"{self.path} line {number}: {error}") from error
        return tuple(events)


def spent_usd(events: Iterable[Mapping[str, object]]) -> float:
    """Return the spend of all closed calls (results, cancels and settled calls).

    Example:
        >>> spent_usd([{"event": "spawn"}, {"event": "result", "usd": 0.5},
        ...            {"event": "cancel", "usd": 0.25}])
        0.75
    """
    return sum(store.float_field(e, "usd") for e in events if e.get("event") in _CLOSING)


def open_spawns(events: Sequence[Mapping[str, object]]) -> tuple[Mapping[str, object], ...]:
    """Return the spawn events whose call has no result, cancel or settle event.

    After a crash these calls ran unseen until Modal stopped the app.

    Example:
        >>> events = [{"event": "spawn", "call_id": "a"}, {"event": "spawn", "call_id": "b"},
        ...           {"event": "result", "call_id": "a", "usd": 0.1}]
        >>> [e["call_id"] for e in open_spawns(events)]
        ['b']
    """
    closed = {e.get("call_id") for e in events if e.get("event") in _CLOSING}
    return tuple(e for e in events if e.get("event") == "spawn" and e["call_id"] not in closed)


def settle_usd(
    spawn: Mapping[str, object], events: Sequence[Mapping[str, object]], now: float
) -> float:
    """Return the price of an unseen call: until the next ``stop`` event, else its timeout.

    Without a recorded stop, the call may have run until its function timeout.

    Example:
        >>> spawn = {"event": "spawn", "call_id": "a", "resource": "ctts", "at": 100.0}
        >>> round(settle_usd(spawn, [spawn, {"event": "stop", "at": 395.0}], 9e9), 6)
        0.018384
    """
    started = store.float_field(spawn, "at")
    resource = Resource(store.text_field(spawn, "resource"))
    shape = FUNCTIONS[resource]
    stops = [
        store.float_field(e, "at")
        for e in events
        if e.get("event") == "stop" and store.float_field(e, "at") >= started
    ]
    latest = started + shape.timeout_s + shape.startup_s
    return call_usd(resource, min([now, latest, *stops]) - started)


def projected_spent_usd(events: Sequence[Mapping[str, object]], now: float) -> float:
    """Return ledger spend plus the settle price of every open call (no event is written).

    Example:
        >>> spawn = {"event": "spawn", "call_id": "a", "resource": "ctts", "at": 100.0}
        >>> done = {"event": "result", "call_id": "b", "usd": 1.0}
        >>> round(projected_spent_usd([done, spawn, {"event": "stop", "at": 395.0}], 9e9), 6)
        1.018384
    """
    return spent_usd(events) + sum(settle_usd(e, events, now) for e in open_spawns(events))


# === Billing report ===


def billing_report_command(start: date, end: date) -> tuple[str, ...]:
    """Return the ``modal billing report`` command for whole days ``[start, end)``.

    Example:
        >>> billing_report_command(date(2026, 12, 20), date(2026, 12, 22))[2:5]
        ('modal', 'billing', 'report')
    """
    return (
        sys.executable,
        "-m",
        "modal",
        "billing",
        "report",
        "--start",
        start.isoformat(),
        "--end",
        end.isoformat(),
        "-r",
        "h",
        "--show-resources",
        "--json",
    )


def billed_usd(rows: Sequence[Mapping[str, object]], app_ids: frozenset[str]) -> float:
    """Return the billed USD of the given apps from ``modal billing report --json`` rows.

    Example:
        >>> rows = [{"object_id": "ap-1", "resource": "CPU", "cost": "0.50"},
        ...         {"object_id": "ap-1", "resource": "H100", "cost": "2.25"},
        ...         {"object_id": "ap-2", "resource": "CPU", "cost": "9"}]
        >>> billed_usd(rows, frozenset({"ap-1"}))
        2.75
    """
    return sum(
        float(store.text_field(row, "cost")) for row in rows if row.get("object_id") in app_ids
    )


@frozen
class BillingCheck:
    """Ledger spend against the bill. ``flagged`` marks a difference above 10% of the bill."""

    ledger_usd: float
    billed_usd: float
    flagged: bool


def billing_check(ledger: float, billed: float) -> BillingCheck:
    """Compare the ledger with the bill.

    Example:
        >>> billing_check(10.4, 10.0).flagged, billing_check(11.5, 10.0).flagged
        (False, True)
    """
    flagged = abs(ledger - billed) > BILLING_TOLERANCE * billed
    return BillingCheck(ledger, billed, flagged)
