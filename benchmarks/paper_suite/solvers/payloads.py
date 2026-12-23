"""Worker payloads of request records, and output records of worker results.

The launcher sends ``worker_payload`` to a Modal function and turns the JSON text that
the function returns into the output record with ``output_record``. EM, decode and
warm-up workers return their output record; a baseline worker returns the solver
output, which ``sa_output`` reads with the cut text of the run folder.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from attrs import frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.solvers.decode_worker import decode_payload
from benchmarks.paper_suite.solvers.em_worker import em_payload
from benchmarks.paper_suite.solvers.sa_requests import sa_output, sa_payload

__all__ = ["RunFolderWorkers", "output_record", "worker_payload"]


def worker_payload(run_dir: Path, record: Mapping[str, object]) -> dict[str, object]:
    """Return the self-contained payload of one request record, tagged with its kind.

    Example:
        >>> record = {"job_id": "warmup.ctts", "kind": "warmup",
        ...           "config": {"job_id": "warmup.ctts", "resource": "ctts"}, "inputs": {}}
        >>> sorted(worker_payload(Path("run"), record))
        ['config', 'job_id', 'kind']
    """
    kind = store.text_field(record, "kind")
    match kind:
        case "em":
            payload = em_payload(run_dir, record)
        case "decode":
            payload = decode_payload(run_dir, record)
        case "sa":
            payload = sa_payload(run_dir, record)
        case "warmup":
            payload = {
                "job_id": store.text_field(record, "job_id"),
                "config": store.as_record(record.get("config")),
            }
        case _:
            raise ValueError(f"unknown request kind {kind!r}")
    return {**payload, "kind": kind}


def _reject_constant(name: str) -> object:
    raise ValueError(f"worker result holds {name}")


def output_record(run_dir: Path, record: Mapping[str, object], text: str) -> dict[str, object]:
    """Return the output record of a worker result (``ValueError`` when it is malformed)."""
    result = store.as_record(json.loads(text, parse_constant=_reject_constant))
    if store.text_field(record, "kind") == "sa":
        return sa_output(run_dir, record, result)
    return result


@frozen
class RunFolderWorkers:
    """The payload and output adapters of one run folder (the launcher's ``Workers``)."""

    run_dir: Path

    def payload(self, record: Mapping[str, object]) -> dict[str, object]:
        """Return the worker payload of a request record."""
        return worker_payload(self.run_dir, record)

    def output(self, record: Mapping[str, object], text: str) -> dict[str, object]:
        """Return the output record of a worker result."""
        return output_record(self.run_dir, record, text)
