"""Run the jobs of one run folder on this machine's CPU, with no Modal call and no spend.

``run --backend local --execute`` uses this module. It runs the EM, decode and baseline
jobs one at a time: stage order, and each decode after its source job. It checks and
writes each output as the Modal launcher does, and it writes no ledger line. Warm-up
jobs check Modal containers, so the local run skips them. A baseline job needs its
solver program (``ctts-solve`` or ``ct2-hsa``) on ``PATH``. A solver exception stops the
run at once; the outputs that are already written stay valid for a resume.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from benchmarks.paper_suite import store
from benchmarks.paper_suite.modal_app.launch import EXIT_FAILED, Outcome, Run
from benchmarks.paper_suite.solvers.decode_worker import DecodeRequest, run_decode
from benchmarks.paper_suite.solvers.em_worker import EmRequest, Log, run_em
from benchmarks.paper_suite.solvers.payloads import RunFolderWorkers
from benchmarks.paper_suite.solvers.sa_worker import run_sa
from benchmarks.paper_suite.spec import DecodeJob, Job, WarmupJob

__all__ = ["LOCAL_STARTS", "local_jobs", "run_local"]

LOCAL_STARTS = "starts"


def local_jobs(run: Run) -> tuple[Job, ...]:
    """Return the jobs that a local run takes, in run order (no warm-ups)."""
    jobs = [job for job in run.todo if not isinstance(job, WarmupJob)]
    return tuple(sorted(jobs, key=lambda job: (job.stage, isinstance(job, DecodeJob))))


def _result_text(payload: Mapping[str, object], starts: Path, log: Log | None) -> str:
    kind = store.text_field(payload, "kind")
    match kind:
        case "em":
            request = EmRequest.from_payload(payload)
            result = run_em(request, device="cpu", export_dir=starts, log=log).to_json()
        case "decode":
            result = run_decode(DecodeRequest.from_payload(payload), starts).to_json()
        case "sa":
            result = run_sa(payload)
        case _:
            raise ValueError(f"the local backend cannot run {kind!r} jobs")
    return json.dumps(result, sort_keys=True, allow_nan=False)


def run_local(run: Run, *, log: Log = print, solver_log: Log | None = None) -> Outcome:
    """Run every job of ``run`` except the warm-ups on CPU; write each valid output.

    Returns:
        The outcome, with ``spent_usd`` 0. Its code is 0 when every job completed and
        ``EXIT_FAILED`` when an output was invalid or a decode lost its source job.
    """
    workers = RunFolderWorkers(run.run_dir)
    starts = run.run_dir / LOCAL_STARTS
    done = set(run.done)
    completed: list[str] = []
    failed: dict[str, str] = {}
    for job in local_jobs(run):
        if isinstance(job, DecodeJob) and job.source_job_id not in done:
            failed[job.job_id] = f"blocked: {job.source_job_id} has no valid output"
            continue
        record = run.records[job.job_id]
        log(f"run {job.job_id} on the local CPU")
        output = workers.output(record, _result_text(workers.payload(record), starts, solver_log))
        config = store.as_record(record.get("config"))
        problem = store.output_problem(output, job_id=job.job_id, config=config)
        if problem is not None:
            failed[job.job_id] = f"invalid: {problem}"
            continue
        store.write_json(store.output_path(run.run_dir, job.job_id), output, indent=None)
        done.add(job.job_id)
        completed.append(job.job_id)
    spawned = len(completed) + sum(1 for r in failed.values() if r.startswith("invalid"))
    code = EXIT_FAILED if failed else 0
    return Outcome(code, spawned, tuple(completed), tuple(sorted(failed.items())), 0.0, ())
