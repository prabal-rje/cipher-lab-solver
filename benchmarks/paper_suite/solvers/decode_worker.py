"""CPU decode of every exported start of one EM job.

The EM job writes ``start_NNN.npz`` and ``starts.json`` for each start to the Volume.
This worker rebuilds the same problem from the source job's payload and decodes each
eligible start with ``decode_params``, the call the EM job used for its selected start.
So the decode of the selected start must equal the EM job's own decode exactly;
``selected_decode_problem`` checks this.

File map:

- ``decode_payload`` and ``DecodeRequest``: the request with its source EM payload.
- ``DecodeResult`` and ``run_decode``: per-start ``L(d)``, status, key and glyph spans.
- ``selected_decode_problem``: the in-job versus CPU check of the selected start.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path

from attrs import frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.solvers.em_problem import (
    EmProblem,
    build_problem,
    decode_params,
    decoded_json,
)
from benchmarks.paper_suite.solvers.em_worker import EmRequest, StartRecord, em_payload
from benchmarks.paper_suite.solvers.true_key import load_fixed_params

__all__ = [
    "DECODED_FIELDS",
    "DecodeRequest",
    "DecodeResult",
    "decode_payload",
    "run_decode",
    "selected_decode_problem",
]

DECODED_FIELDS = (
    "frozen_key",
    "train_code_counts",
    "train_spans",
    "eval_spans",
    "eval_viterbi_spans",
)


def decode_payload(run_dir: Path, record: Mapping[str, object]) -> dict[str, object]:
    """Return the worker payload of one decode request record.

    The payload carries the full payload of the source EM job, so the decode rebuilds
    exactly the same problem.
    """
    config = store.as_record(record.get("config"))
    source_id = store.text_field(config, "source_job_id")
    source = store.as_record(store.read_json(store.request_path(run_dir, source_id)))
    return {
        "job_id": store.text_field(record, "job_id"),
        "config": config,
        "source": em_payload(run_dir, source),
    }


@frozen
class DecodeRequest:
    """One decode job: its echoed config and the source EM request."""

    job_id: str
    config: Mapping[str, object]
    source: EmRequest

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> DecodeRequest:
        """Validate a payload built by ``decode_payload``."""
        config = store.as_record(payload.get("config"))
        source = EmRequest.from_payload(store.as_record(payload.get("source")))
        if store.text_field(config, "source_job_id") != source.job_id:
            raise ValueError("the decode config names another source job")
        if not source.export_starts:
            raise ValueError(f"{source.job_id} does not export its starts")
        return cls(store.text_field(payload, "job_id"), config, source)


@frozen
class DecodeResult:
    """Per-start decodes of one exported EM job."""

    request: DecodeRequest
    started_at: float
    finished_at: float
    selected_start: int
    train_glyphs: int
    use_lower_bound: bool
    starts: tuple[Mapping[str, object], ...]

    def to_json(self) -> dict[str, object]:
        """Return the output record."""
        return {
            "job_id": self.request.job_id,
            "status": "complete",
            "worker_revision": store.WORKER_REVISION,
            "config": dict(self.request.config),
            "source_job_id": self.request.source.job_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "total_seconds": round(self.finished_at - self.started_at, 3),
            "selected_start": self.selected_start,
            "train_glyphs": self.train_glyphs,
            "use_lower_bound": self.use_lower_bound,
            "starts": [dict(row) for row in self.starts],
        }


def _decode_start(problem: EmProblem, folder: Path, record: StartRecord) -> dict[str, object]:
    index = record.summary.index
    row: dict[str, object] = {
        "index": index,
        "status": record.summary.status,
        "lower_bound": record.lower_bound,
        "decoded": record.eligible,
    }
    if not record.eligible:
        return row
    fixed = load_fixed_params((folder / f"start_{index:03d}.npz").read_bytes())
    if fixed.codes != problem.alphabet.codes or fixed.units != problem.op.units:
        raise ValueError(f"start {index} was exported for other codes or units")
    return {**row, **decoded_json(problem, decode_params(problem, fixed.params))}


def run_decode(request: DecodeRequest, export_dir: Path) -> DecodeResult:
    """Decode every eligible exported start of the source job.

    Args:
        request: The decode job.
        export_dir: The folder that holds ``<source job id>/starts.json`` (the Volume).
    Returns:
        One row per start: index, status, ``L(d)`` and, for eligible starts, the key and
        the glyph spans of the fitting and evaluation text.
    """
    started = time.time()
    source = request.source
    folder = export_dir / source.job_id
    manifest = store.as_record(store.read_json(folder / "starts.json"))
    if store.text_field(manifest, "job_id") != source.job_id:
        raise ValueError(f"{folder} holds the starts of another job")
    records = tuple(
        StartRecord.from_json(store.as_record(item))
        for item in store.as_list(manifest.get("starts"))
    )
    problem = build_problem(
        source.fit,
        source.eval,
        source.works,
        fixed=source.fixed,
        kp=source.kp,
        lm_order=source.lm_order,
        inventory=source.inventory,
        arm=source.arm,
    )
    rows = tuple(_decode_start(problem, folder, record) for record in records)
    return DecodeResult(
        request=request,
        started_at=started,
        finished_at=time.time(),
        selected_start=store.int_field(manifest, "selected_start"),
        train_glyphs=store.int_field(manifest, "train_glyphs"),
        use_lower_bound=store.bool_field(manifest, "use_lower_bound"),
        starts=rows,
    )


def selected_decode_problem(
    em_output: Mapping[str, object], decode_output: Mapping[str, object]
) -> str | None:
    """Return why the CPU decode of the selected start differs from the EM job's decode.

    Example:
        >>> em = {"selected_start": 0, "frozen_key": {}, "train_code_counts": {},
        ...       "train_spans": [], "eval_spans": []}
        >>> dec = {"selected_start": 0, "starts": [{"index": 0, **em}]}
        >>> selected_decode_problem(em, dec) is None
        True
    """
    selected = em_output.get("selected_start")
    if decode_output.get("selected_start") != selected:
        return "the decode names another selected start"
    rows = [
        store.as_record(row)
        for row in store.as_list(decode_output.get("starts"))
        if store.as_record(row).get("index") == selected
    ]
    if len(rows) != 1:
        return "the decode has no row for the selected start"
    differing = [name for name in DECODED_FIELDS if rows[0].get(name) != em_output.get(name)]
    return f"fields differ: {', '.join(differing)}" if differing else None
