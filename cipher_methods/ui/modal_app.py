"""Deploy a user-owned GPU solver with a CORS-enabled Modal Web Function.

File map:
- Images and GPU task: select the accelerator and mount the public solver source.
- Job capabilities: scope polling and cancellation to this app's own jobs.
- HTTPS gateway: authorize, validate, and dispatch HTTP requests.
- Local connector: use an ephemeral GPU-only app with the local process's credentials.
"""

from __future__ import annotations

import asyncio
import hmac
import os
import re
import signal
from collections.abc import Callable
from contextlib import suppress
from secrets import token_hex
from time import monotonic, time
from types import FrameType
from typing import TYPE_CHECKING

from .protocol import (
    JOB_TIMEOUT,
    MAX_BODY,
    Progress,
    RequestError,
    Snapshot,
    SolveRequest,
    is_object,
    load_json,
    parse_request,
    pending,
    run_solver,
    solve_body,
)

if TYPE_CHECKING:
    from .modal_types import FunctionCall, JSONResponse, Request, modal  # pyright: ignore[reportMissingModuleSource]
else:
    import modal
    import modal.exception
    from fastapi import Request
    from fastapi.responses import JSONResponse


# === Images and GPU task ===

_GPU = os.environ.get("CIPHER_LAB_GPU", "L4")
# Current Modal clients refuse the default builder version of older accounts.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
_SIGNING_ENV = "CIPHER_LAB_JOB_SIGNING_KEY"
_BEARER_ENV = "CIPHER_LAB_ENDPOINT_TOKEN"
_CAPABILITY = re.compile(
    r"(fc-[A-Za-z0-9_-]{10,128})\.(\d{1,12})\.(\d{1,4})\.(\d{1,5})\.([0-9a-f]{64})"
)
_base = modal.Image.debian_slim(python_version="3.12").pip_install(
    "attrs==26.1.0", "fastapi>=0.115,<1"
)
_gpu_image = (
    _base.apt_install("g++")
    .pip_install("numpy==2.5.1", "torch==2.14.1")
    .add_local_python_source(
        "cipher_methods", ignore=~modal.FilePatternMatcher("**/*.py", "**/*.cu")
    )
)
_gateway_image = _base.add_local_python_source(
    "cipher_methods", ignore=~modal.FilePatternMatcher("**/*.py")
)
app = modal.App("cipher-lab")
_updates = modal.Queue.from_name("cipher-lab-progress", create_if_missing=True)


def _publish(call_id: str, progress: Progress) -> None:
    # Send a full alignment only when a batch finishes. Step ticks stay small.
    if progress["activeStep"] is not None:
        progress = {**progress, "reading": None, "diagnostics": None, "trace": []}
    with suppress(Exception):
        _updates.put(progress, block=False, partition=call_id, partition_ttl=90)


def _latest(call_id: str) -> Progress | None:
    # A delayed or unavailable progress channel must never discard a GPU result.
    with suppress(Exception):
        updates = _updates.get_many(64, block=False, partition=call_id)
        if updates:
            return next((p for p in reversed(updates) if p["reading"] is not None), updates[-1])
    return None


def _forget(call_id: str) -> None:
    with suppress(Exception):
        _updates.clear(partition=call_id)


def _solve_gpu(payload: dict[str, object]) -> Progress:
    call_id = modal.current_function_call_id()

    def report(value: Progress) -> None:
        if call_id is not None:
            _publish(call_id, value)

    return run_solver(parse_request(payload), "cuda", report=report)


_gpu = app.function(image=_gpu_image, gpu=_GPU, timeout=JOB_TIMEOUT)(_solve_gpu)


# === Job capabilities ===


def _signature(value: str) -> str:
    return hmac.digest(os.environ[_SIGNING_ENV].encode(), value.encode(), "sha256").hex()


def _seal(call_id: str, restarts: int, steps: int) -> str:
    claims = f"{call_id}.{int(time())}.{restarts}.{steps}"
    return f"{claims}.{_signature(claims)}"


def _unseal(value: object) -> tuple[str, Progress]:
    match = _CAPABILITY.fullmatch(value) if isinstance(value, str) else None
    if not match:
        raise RequestError("Job not found or expired.", 404)
    call_id, started, restarts, steps, signature = match.groups()
    claims = f"{call_id}.{started}.{restarts}.{steps}"
    elapsed = time() - int(started)
    current = 0 <= elapsed <= JOB_TIMEOUT + 900
    if not current or not hmac.compare_digest(_signature(claims), signature):
        raise RequestError("Job not found or expired.", 404)
    return call_id, pending(int(restarts), int(steps), elapsed * 1_000, "cuda")


# === HTTPS gateway ===


def _gateway_secrets() -> list[object]:
    secrets = [modal.Secret.from_dict({_SIGNING_ENV: token_hex(32)})]
    name = os.environ.get("CIPHER_LAB_ENDPOINT_SECRET")
    if name:
        secrets.append(modal.Secret.from_name(name, required_keys=[_BEARER_ENV]))
    return secrets


def _authorize(request: Request) -> None:
    expected = os.environ.get(_BEARER_ENV)
    if expected:
        received = request.headers.get("authorization", "")
        if not hmac.compare_digest(f"Bearer {expected}".encode(), received.encode()):
            raise RequestError("A valid bearer token is required.", 401)


async def _body(request: Request) -> dict[str, object]:
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "application/json":
        raise RequestError("Use application/json for requests.", 415)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > MAX_BODY:
            raise RequestError("The request exceeds the byte limit.", 413)
        data.extend(chunk)
    raw = load_json(bytes(data))
    if not is_object(raw):
        raise RequestError("The request must be a JSON object.")
    return raw


def _start(body: dict[str, object]) -> Snapshot:
    request = parse_request(body)
    call = _gpu.spawn(solve_body(request))
    settings = request.settings
    return {
        "status": "queued",
        "progress": pending(settings.restarts, settings.steps, device="cuda"),
        "jobId": _seal(call.object_id, settings.restarts, settings.steps),
    }


def _poll(job_id: object, *, cancel: bool) -> Snapshot:
    call_id, progress = _unseal(job_id)
    call = modal.FunctionCall.from_id(call_id)
    if cancel:
        call.cancel(terminate_containers=True)
        _forget(call_id)
        return {"status": "cancelled", "progress": progress}
    try:
        result = call.get(timeout=0)
    except (modal.exception.FunctionTimeoutError, modal.exception.OutputExpiredError):
        _forget(call_id)
        return {
            "status": "error",
            "progress": progress,
            "error": "The GPU job timed out or expired.",
        }
    except (TimeoutError, modal.exception.TimeoutError):
        return {"status": "running", "progress": _latest(call_id) or progress}
    except Exception:
        _forget(call_id)
        return {"status": "error", "progress": progress, "error": "The GPU job did not finish."}
    _forget(call_id)
    return {"status": "done", "progress": result}


def _dispatch(body: dict[str, object]) -> tuple[int, Snapshot]:
    action = body.pop("action", "start")
    match action:
        case "start":
            return 202, _start(body)
        case "poll" | "cancel" if body.keys() == {"jobId"}:
            return 200, _poll(body["jobId"], cancel=action == "cancel")
        case _:
            raise RequestError("Use start, poll or cancel with the appropriate JSON fields.")


@app.function(image=_gateway_image, timeout=60, secrets=_gateway_secrets())
@modal.fastapi_endpoint(method="POST", label="cipher-lab")
async def endpoint(request: Request) -> JSONResponse:
    """Start, poll or cancel a job on the operator's Modal GPU.

    Args:
        request: The authenticated HTTPS request from the workspace.

    Examples:
        >>> app is not None
        True
    """
    try:
        _authorize(request)
        status, payload = await asyncio.to_thread(_dispatch, await _body(request))
        return JSONResponse(payload, status_code=status)
    except RequestError as exc:
        return JSONResponse({"error": str(exc)}, status_code=exc.status)
    except Exception:
        return JSONResponse(
            {"error": "The GPU endpoint could not process this job."},
            status_code=502,
        )


# === Local connector ===


def _interrupt(_: int, __: FrameType | None) -> None:
    raise KeyboardInterrupt


def _await_result(
    call: FunctionCall[Progress], report: Callable[[Progress], None] | None
) -> Progress:
    deadline = monotonic() + JOB_TIMEOUT
    while monotonic() < deadline:
        try:
            return call.get(timeout=0.6)
        except (modal.exception.FunctionTimeoutError, modal.exception.OutputExpiredError):
            raise
        except (TimeoutError, modal.exception.TimeoutError):
            if report and (progress := _latest(call.object_id)) is not None:
                report(progress)
    raise TimeoutError("The GPU job timed out.")


def solve_via_modal(
    request: SolveRequest, *, report: Callable[[Progress], None] | None = None
) -> Progress:
    """Run a GPU job using the current isolated process's Modal credentials.

    Args:
        request: Validated solve inputs with account credentials kept in the environment.
        report: Forward live GPU checkpoints to the local worker.

    Examples:
        >>> callable(solve_via_modal)
        True
    """
    previous = signal.signal(signal.SIGTERM, _interrupt)
    try:
        ephemeral = modal.App("cipher-lab-local")
        gpu = ephemeral.function(image=_gpu_image, gpu=_GPU, timeout=JOB_TIMEOUT)(_solve_gpu)
        with ephemeral.run():
            call = gpu.spawn(solve_body(request))
            try:
                return _await_result(call, report)
            except (KeyboardInterrupt, TimeoutError, modal.exception.TimeoutError):
                with suppress(Exception):
                    call.cancel(terminate_containers=True)
                raise
            finally:
                _forget(call.object_id)
    finally:
        signal.signal(signal.SIGTERM, previous)
