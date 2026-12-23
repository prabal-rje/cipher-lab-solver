"""Inputs of the differential tests.

- A 1,500-glyph synthetic slice, prepared by the real code.
- The archival sources, where this machine has them: ``CIPHERLAB_DATA``,
  ``CIPHERLAB_CYPHERSOLVER`` and ``CIPHERLAB_SAVED``, or the links ``.local/data``,
  ``.local/cyphersolver`` and ``.local/saved`` in the repository. The transcription
  repository is ``CIPHERLAB_TRANSCRIPTIONS`` or a folder near the data root.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from attrs import evolve, frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.paths import DataRoots, resolve_roots
from benchmarks.paper_suite.data.synthetic import synthetic_cipher, synthetic_works
from benchmarks.paper_suite.matrix import em_job
from benchmarks.paper_suite.prepare import fitting_request
from benchmarks.paper_suite.solvers.em_worker import EmRequest, EmResult, em_payload
from benchmarks.paper_suite.spec import Archive, Block, Cut, EmJob, Solver

__all__ = [
    "SEED",
    "STARTS",
    "UPDATES",
    "Run",
    "archival_roots",
    "archival_source",
    "as_output",
    "parity_job",
    "prepared",
    "write_request",
]

STARTS, UPDATES, SEED = 8, 30, 1601
_ROOT = Path(__file__).resolve().parents[2]


def archival_source(variable: str, link: str) -> Path:
    """Return a source folder from its variable or its link; skip the test without it."""
    path = Path(os.environ[variable]) if os.environ.get(variable) else _ROOT / ".local" / link
    if not path.exists():
        pytest.skip(f"no archival source: set {variable}")
    return path


def archival_roots() -> DataRoots:
    """Return the data roots of the real ciphers; skip the test without them."""
    data = archival_source("CIPHERLAB_DATA", "data").resolve()
    repo = archival_source("CIPHERLAB_CYPHERSOLVER", "cyphersolver")
    roots = resolve_roots(data, cyphersolver=repo)
    if roots.transcriptions is None:
        pytest.skip("no archival source: set CIPHERLAB_TRANSCRIPTIONS")
    return roots


@frozen
class Run:
    """One CPU fit with its run folder."""

    run_dir: Path
    request: EmRequest
    result: EmResult


def parity_job(
    solver: Solver, cut: Cut, *, block: Block = Block.PARITY, export: bool = False
) -> EmJob:
    """Return a Bagno-shaped job with 8 starts and 30 updates."""
    job = em_job(block, Archive.BAGNO, solver, cut, seed=SEED, starts=STARTS, updates=UPDATES)
    return evolve(job, export_starts=export)


def write_request(run_dir: Path, job: EmJob) -> dict[str, object]:
    """Write the inputs and the request file of a job on the synthetic slice."""
    text = synthetic_cipher(Archive.BAGNO, glyphs=1500)
    record = fitting_request(job, text, synthetic_works(), run_dir)
    store.write_json(store.request_path(run_dir, job.job_id), record)
    return record


def prepared(run_dir: Path, job: EmJob) -> EmRequest:
    """Prepare a job and read it back the way the worker does."""
    return EmRequest.from_payload(em_payload(run_dir, write_request(run_dir, job)))


def as_output(record: dict[str, object]) -> dict[str, object]:
    """Return an output record after a JSON round trip (as the launcher stores it)."""
    return store.as_record(json.loads(json.dumps(record, allow_nan=False)))
