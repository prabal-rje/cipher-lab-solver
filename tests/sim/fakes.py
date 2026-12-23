"""A fake clock, fake workers and a fake Modal backend that bills containers like Modal.

The fake backend keeps containers per function. A spawn takes a container that went
idle at most ``SCALEDOWN_S`` ago (a warm start); otherwise it starts a new container
and bills its cold start. A container runs one call at a time and then idles for the
scale-down window. A timeout or an infrastructure failure stops the container at once,
and so does a cancel. A preempted call stops its container and starts again, cold, on
a new one. The bill is the life of every container times the rate of its function.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final, Literal

from attrs import define, frozen

from benchmarks.paper_suite import cost, store
from benchmarks.paper_suite.modal_app.functions import FUNCTIONS, SCALEDOWN_S
from benchmarks.paper_suite.modal_app.launch import Failed, Finished, Poll, Running
from benchmarks.paper_suite.spec import Plan, Resource

__all__ = [
    "Behavior",
    "FakeClock",
    "FakeModal",
    "FakeWorkers",
    "at_estimate",
    "write_requests",
]

type Ending = Literal["complete", "solver", "timeout", "infrastructure"]
_FACTORS: Final = (0.8, 0.9, 1.0, 1.1, 1.2)


class FakeClock:
    """Wall time that moves only when the launcher sleeps."""

    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


@frozen
class Behavior:
    """One call: execution seconds, cold-start seconds, its end and an optional preemption.

    ``preempt_s`` stops the first container after that much execution; the call then
    starts again on a new container and runs ``run_s`` in full.
    """

    run_s: float
    boot_s: float = 15.0
    ending: Ending = "complete"
    preempt_s: float | None = None


@define
class _Container:
    resource: Resource
    started_at: float
    free_at: float
    stopped_at: float | None = None

    def last(self) -> float:
        return self.stopped_at if self.stopped_at is not None else self.free_at + SCALEDOWN_S

    def idle_at(self, now: float) -> bool:
        return self.stopped_at is None and self.free_at <= now <= self.free_at + SCALEDOWN_S


@define
class _Call:
    job_id: str
    config: object
    boxes: tuple[_Container, ...]
    start: float
    end: float
    ending: Ending

    def output(self) -> dict[str, object]:
        seconds = self.end - self.start
        return {
            "job_id": self.job_id,
            "status": "complete",
            "worker_revision": store.WORKER_REVISION,
            "config": self.config,
            "started_at": self.start,
            "finished_at": self.end,
            "fit_seconds": seconds,
            "total_seconds": seconds,
        }


class FakeModal:
    """``launch.Backend`` with simulated containers, calls and a bill."""

    def __init__(self, clock: FakeClock, behavior: Callable[[str, int], Behavior]) -> None:
        self.clock = clock
        self.behavior = behavior
        self.containers: list[_Container] = []
        self.calls: dict[str, _Call] = {}
        self.spawns: list[tuple[float, str]] = []
        self.cancelled: list[str] = []

    def _cold(self, resource: Resource, at: float, boot_s: float) -> _Container:
        box = _Container(resource, started_at=at, free_at=at + boot_s)
        self.containers.append(box)
        return box

    def _container(self, resource: Resource, now: float, boot_s: float) -> _Container:
        for box in self.containers:
            if box.resource == resource and box.idle_at(now):
                box.free_at = now
                return box
        return self._cold(resource, now, boot_s)

    def spawn(self, resource: Resource, payload: Mapping[str, object]) -> str:
        now = self.clock.now()
        job_id = str(payload["job_id"])
        attempt = 1 + sum(1 for _, spawned in self.spawns if spawned == job_id)
        behavior = self.behavior(job_id, attempt)
        boxes = [self._container(resource, now, behavior.boot_s)]
        if behavior.preempt_s is not None:
            first = boxes[0]
            first.stopped_at = first.free_at = first.free_at + behavior.preempt_s
            boxes.append(self._cold(resource, first.stopped_at, behavior.boot_s))
        box = boxes[-1]
        limit = FUNCTIONS[resource].timeout_s
        ending: Ending = "timeout" if behavior.run_s > limit else behavior.ending
        start = box.free_at
        box.free_at = start + min(behavior.run_s, limit)
        if ending in ("timeout", "infrastructure"):
            box.stopped_at = box.free_at
        call_id = f"fc-{len(self.spawns):05d}"
        config = payload["config"]
        self.calls[call_id] = _Call(job_id, config, tuple(boxes), start, box.free_at, ending)
        self.spawns.append((now, job_id))
        return call_id

    def poll(self, call_id: str) -> Poll:
        call = self.calls[call_id]
        if self.clock.now() < call.end:
            return Running()
        match call.ending:
            case "complete":
                return Finished(json.dumps(call.output(), allow_nan=False))
            case "solver" | "timeout" | "infrastructure" as kind:
                return Failed(kind, f"simulated {kind} failure")

    def cancel(self, call_id: str) -> None:
        now = self.clock.now()
        call = self.calls[call_id]
        self.cancelled.append(call.job_id)
        if now >= call.end:
            return
        call.end = now
        for box in call.boxes:
            box.stopped_at = box.free_at = max(box.started_at, min(now, box.last()))

    def bill(self) -> float:
        """Return the USD of every container's life; every call must have ended."""
        if any(call.end > self.clock.now() for call in self.calls.values()):
            raise AssertionError("a call is still running")
        return sum(
            (box.last() - box.started_at) * cost.rate_per_s(box.resource) for box in self.containers
        )


class FakeWorkers:
    """Payloads carry the job ID and the config; outputs are the parsed JSON."""

    def payload(self, record: Mapping[str, object]) -> dict[str, object]:
        return {"job_id": record["job_id"], "config": record["config"]}

    def output(self, record: Mapping[str, object], text: str) -> dict[str, object]:
        return store.as_record(json.loads(text))


def write_requests(run_dir: Path, plan: Plan) -> None:
    """Write a minimal request record for every job of the plan."""
    for job in plan.jobs:
        config = {"job_id": job.job_id, "resource": str(job.resource)}
        record = {"job_id": job.job_id, "config": config}
        store.write_json(store.request_path(run_dir, job.job_id), record)


def at_estimate(plan: Plan, *, boot_s: float = 15.0) -> Callable[[str, int], Behavior]:
    """Run job ``i`` of the plan for its estimate times 0.8, 0.9, 1.0, 1.1 or 1.2 (``i`` mod 5)."""
    seconds = {
        job.job_id: cost.job_seconds(job) * _FACTORS[index % len(_FACTORS)]
        for index, job in enumerate(plan.jobs)
    }
    return lambda job_id, _attempt: Behavior(seconds[job_id], boot_s)
