"""Poll results of Modal SDK errors, and the function limits of every planned job."""

from __future__ import annotations

from collections.abc import Callable

import modal.exception
import pytest

from benchmarks.paper_suite import cost
from benchmarks.paper_suite.matrix import build_plan
from benchmarks.paper_suite.modal_app.backend import classify
from benchmarks.paper_suite.modal_app.functions import FUNCTIONS
from benchmarks.paper_suite.modal_app.launch import Failed, Finished, Poll, Running
from benchmarks.paper_suite.spec import INVENTORY_A, INVENTORY_B, Inventory, Mode, Resource, is_gpu


def _raises(error: Exception) -> Callable[[], str]:
    def get() -> str:
        raise error

    return get


def _kind(poll: Poll) -> str:
    match poll:
        case Running():
            return "running"
        case Failed(kind=kind):
            return kind
        case Finished():
            return "finished"


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (TimeoutError(), "running"),
        (modal.exception.ConnectionError("reset"), "running"),
        (modal.exception.FunctionTimeoutError("limit"), "timeout"),
        (modal.exception.FunctionCallError("ValueError('x')", "Traceback"), "solver"),
        (modal.exception.InternalFailure("lost"), "infrastructure"),
        (modal.exception.RemoteError("lost"), "infrastructure"),
        (modal.exception.OutputExpiredError("gone"), "infrastructure"),
    ],
)
def test_classify_maps_sdk_errors(error: Exception, kind: str) -> None:
    assert _kind(classify(_raises(error))) == kind


def test_classify_keeps_results_and_remote_tracebacks() -> None:
    assert classify(lambda: '{"a": 1}') == Finished('{"a": 1}')
    error = modal.exception.FunctionCallError("ValueError('x')", "Traceback: line 3")
    assert classify(_raises(error)) == Failed("solver", "ValueError('x')\nTraceback: line 3")
    with pytest.raises(modal.exception.ExecutionError):
        classify(_raises(modal.exception.ExecutionError("bad request")))


@pytest.mark.parametrize(
    ("mode", "inventory"),
    [
        (Mode.SMOKE, INVENTORY_B),
        (Mode.FULL_B2W, INVENTORY_B),
        (Mode.FULL_B2, INVENTORY_B),
        (Mode.FULL_A2W, INVENTORY_A),
    ],
)
def test_every_planned_job_fits_its_function(mode: Mode, inventory: Inventory) -> None:
    for resource in Resource:
        assert is_gpu(resource) == (FUNCTIONS[resource].gpu == "H100!")
    plan = build_plan(mode, inventory, max_usd=1e6, cosimo_controls=True)
    for job in plan.jobs:
        factor = cost.GPU_P90_FACTOR if is_gpu(job.resource) else cost.CPU_P90_FACTOR
        p90_s = cost.billed_s(cost.job_seconds(job)) * factor
        assert p90_s < FUNCTIONS[job.resource].timeout_s, job.job_id
