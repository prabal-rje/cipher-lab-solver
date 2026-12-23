"""The Modal app: six functions, their images and the start Volume.

``em_std`` and ``em_long`` fit EM jobs on an H100, ``decode`` decodes exported starts on
CPU, and ``ctts``, ``ct2_std`` and ``ct2_long`` run the baselines. Each function takes
one payload dict and returns the JSON text of its result. All six use ``retries=0`` and
``allow_pickle=False`` (arguments and results travel as CBOR, and a remote exception
comes back as text). ``block_network`` stays off because Modal uploads large return
payloads to its own blob storage over HTTPS from inside the worker container. EM jobs
write their per-start parameters to the Volume and commit it; a decode job reloads the
Volume first.

A warm-up payload (kind ``warmup``) checks the container instead: PyTorch, CUDA and
the C++ compiler in the solver image, a write, commit, reload and read of the Volume
where it is mounted, and the solver program of a baseline image.

The baseline containers import this module, so its top level imports the standard
library, the SDK and standard-library suite modules only. Each body imports its worker.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import time
from collections.abc import Mapping
from pathlib import Path

import modal

from benchmarks.paper_suite.modal_app.functions import (
    APP_NAME,
    FUNCTIONS,
    SCALEDOWN_S,
    VOLUME_NAME,
    VOLUME_PATH,
)
from benchmarks.paper_suite.modal_app.images import baseline_image, solver_image
from benchmarks.paper_suite.store import WORKER_REVISION

__all__ = ["app", "ct2_long", "ct2_std", "ctts", "decode", "em_long", "em_std", "functions"]

app = modal.App(APP_NAME)
starts = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
_IMAGES = {"solver": solver_image(), "ctts": baseline_image("ctts"), "ct2": baseline_image("ct2")}
_PROGRAMS = {"ctts": "ctts-solve", "ct2": "ct2-hsa"}


def _function(name: str):
    shape = FUNCTIONS[name]
    memory = shape.memory_gib * 1024
    return app.function(
        image=_IMAGES[shape.image],
        gpu=shape.gpu,
        cpu=(float(shape.cores), float(shape.cores)),
        memory=(memory, memory),
        timeout=shape.timeout_s,
        startup_timeout=shape.startup_s,
        scaledown_window=SCALEDOWN_S,
        max_containers=shape.max_containers,
        retries=0,
        include_source=False,
        allow_pickle=False,
        volumes={VOLUME_PATH: starts} if shape.volume else {},
        name=name,
    )


def _json(record: Mapping[str, object]) -> str:
    return json.dumps(record, sort_keys=True, allow_nan=False)


def _program(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"{name} is not on PATH")
    return path


def _solver_checks(gpu: bool) -> dict[str, object]:
    import torch

    found: dict[str, object] = {"torch": torch.__version__, "compiler": _program("c++")}
    if gpu:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in the solver image")
        found["gpu"] = torch.cuda.get_device_name()
    return found


def _volume_round_trip(job_id: str) -> str:
    marker = Path(VOLUME_PATH) / ".warmup" / f"{job_id}.txt"
    marker.parent.mkdir(parents=True, exist_ok=True)
    token = f"{job_id} {time.time()}"
    marker.write_text(token, encoding="utf-8")
    starts.commit()
    starts.reload()
    if marker.read_text(encoding="utf-8") != token:
        raise RuntimeError("the Volume did not return the warm-up marker")
    return "write, commit, reload and read passed"


def _warmup(payload: Mapping[str, object], image: str, *, gpu: bool, volume: bool) -> str:
    started = time.time()
    job_id = str(payload["job_id"])
    checks: dict[str, object] = {"python": platform.python_version(), "cpus": os.cpu_count()}
    if image == "solver":
        checks |= _solver_checks(gpu)
    else:
        checks["program"] = _program(_PROGRAMS[image])
    if volume:
        checks["volume"] = _volume_round_trip(job_id)
    finished = time.time()
    return _json(
        {
            "job_id": job_id,
            "status": "complete",
            "worker_revision": WORKER_REVISION,
            "config": payload["config"],
            "started_at": started,
            "finished_at": finished,
            "total_seconds": round(finished - started, 3),
            "checks": checks,
        }
    )


def _em(name: str, payload: dict[str, object]) -> str:
    if payload.get("kind") == "warmup":
        return _warmup(payload, "solver", gpu=True, volume=True)
    from benchmarks.paper_suite.solvers.em_worker import EmRequest, run_em

    request = EmRequest.from_payload(payload)
    result = run_em(request, device="cuda", export_dir=Path(VOLUME_PATH), log=print)
    if request.export_starts:
        starts.commit()
    print(f"[{name}] {request.job_id} fit {result.fit_seconds:.1f}s", flush=True)
    return _json(result.to_json())


def _baseline(solver: str, payload: dict[str, object]) -> str:
    if payload.get("kind") == "warmup":
        return _warmup(payload, solver, gpu=False, volume=False)
    from benchmarks.paper_suite.solvers.sa_worker import run_sa

    if payload.get("solver") != solver:
        raise ValueError(f"the {solver} function got a {payload.get('solver')!r} job")
    return _json(run_sa(payload))


@_function("em_std")
def em_std(payload: dict[str, object]) -> str:
    """Fit one EM job with an estimate up to 2,400 s on an H100."""
    return _em("em_std", payload)


@_function("em_long")
def em_long(payload: dict[str, object]) -> str:
    """Fit one EM job with an estimate above 2,400 s on an H100."""
    return _em("em_long", payload)


@_function("ctts")
def ctts(payload: dict[str, object]) -> str:
    """Run one CTTS job."""
    return _baseline("ctts", payload)


@_function("ct2_std")
def ct2_std(payload: dict[str, object]) -> str:
    """Run one CrypTool 2 job."""
    return _baseline("ct2", payload)


@_function("ct2_long")
def ct2_long(payload: dict[str, object]) -> str:
    """Run one CrypTool 2 job with an estimate above 3,600 s."""
    return _baseline("ct2", payload)


@_function("decode")
def decode(payload: dict[str, object]) -> str:
    """Decode every exported start of one EM job on CPU."""
    if payload.get("kind") == "warmup":
        return _warmup(payload, "solver", gpu=False, volume=True)
    import torch

    from benchmarks.paper_suite.solvers.decode_worker import DecodeRequest, run_decode

    torch.set_num_threads(FUNCTIONS["decode"].cores)
    starts.reload()
    request = DecodeRequest.from_payload(payload)
    return _json(run_decode(request, Path(VOLUME_PATH)).to_json())


functions: Mapping[str, modal.Function[[dict[str, object]], str, str]] = {
    "em_std": em_std,
    "em_long": em_long,
    "ctts": ctts,
    "ct2_std": ct2_std,
    "ct2_long": ct2_long,
    "decode": decode,
}
