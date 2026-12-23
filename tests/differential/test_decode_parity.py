"""The CPU decode of exported starts equals the in-job decode of the selected start."""

from __future__ import annotations

from benchmarks.paper_suite import store
from benchmarks.paper_suite.matrix import decode_job
from benchmarks.paper_suite.prepare import decode_request
from benchmarks.paper_suite.solvers.decode_worker import (
    DecodeRequest,
    decode_payload,
    run_decode,
    selected_decode_problem,
)
from benchmarks.paper_suite.spec import Cut, Solver
from tests.differential.parity_inputs import STARTS, Run, as_output, parity_job


def test_cpu_decode_equals_the_in_job_decode(joint_run: Run) -> None:
    job = decode_job(parity_job(Solver.JOINT, Cut.HIDDEN, export=True))
    payload = decode_payload(joint_run.run_dir, decode_request(job))
    result = run_decode(DecodeRequest.from_payload(payload), joint_run.run_dir / "starts")
    em_out = as_output(joint_run.result.to_json())
    dec_out = as_output(result.to_json())
    assert selected_decode_problem(em_out, dec_out) is None
    rows = [store.as_record(row) for row in store.as_list(dec_out["starts"])]
    assert [row["index"] for row in rows] == list(range(STARTS))
    assert sum(row["decoded"] is True for row in rows) == em_out["eligible_count"]
    assert [row["lower_bound"] for row in rows] == [
        store.as_record(s)["lower_bound"] for s in store.as_list(em_out["starts"])
    ]
