"""One shared Joint EM fit with exported starts (the slowest step of these tests)."""

from __future__ import annotations

import pytest

from benchmarks.paper_suite.solvers.em_worker import run_em
from benchmarks.paper_suite.spec import Cut, Solver
from tests.differential.parity_inputs import Run, parity_job, prepared


@pytest.fixture(scope="session")
def joint_run(tmp_path_factory: pytest.TempPathFactory) -> Run:
    run_dir = tmp_path_factory.mktemp("joint")
    request = prepared(run_dir, parity_job(Solver.JOINT, Cut.HIDDEN, export=True))
    return Run(run_dir, request, run_em(request, device="cpu", export_dir=run_dir / "starts"))
