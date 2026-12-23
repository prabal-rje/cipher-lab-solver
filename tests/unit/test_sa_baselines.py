"""Baseline jobs end to end with a fake solver program in place of CTTS and CrypTool 2."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.paper_suite import cli, store
from benchmarks.paper_suite.data.cuts import token_types
from benchmarks.paper_suite.data.synthetic import synthetic_cipher, synthetic_works
from benchmarks.paper_suite.matrix import sa_job
from benchmarks.paper_suite.modal_app import launch
from benchmarks.paper_suite.prepare import fitting_request
from benchmarks.paper_suite.solvers.sa_requests import sa_output, sa_payload
from benchmarks.paper_suite.solvers.sa_worker import run_sa
from benchmarks.paper_suite.spec import Archive, Block, Cut, SaJob, Solver

ROOT = Path(__file__).resolve().parents[2]

# Reads the first token ID as a null and the last one as "?" (no letter); the rest as "e".
_FAKE = """
import json, os, sys
args = sys.argv[1:]
if "build-ngrams" in args:
    sys.exit(0)
ids = sorted(set(open(args[args.index("--cipher") + 1]).read().split()))
mapping = {token: "e" for token in ids}
mapping[ids[0]], mapping[ids[-1]] = "#", "?"
score = os.environ.get("FAKE_SA_SCORE", "-5.0")
text = '{"best_score": %s, "best_cost": %s, "elapsed_seconds": 1.5, "mapping": %s}'
with open(args[args.index("--out-json") + 1], "w") as out:
    out.write(text % (score, score, json.dumps(mapping)))
"""


@pytest.fixture
def fake_solvers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "bin"
    folder.mkdir()
    for name in ("ctts-solve", "ct2-hsa"):
        program = folder / name
        program.write_text(f"#!{sys.executable}\n{_FAKE}", encoding="utf-8")
        program.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))


def _round_trip(record: dict[str, object]) -> object:
    return json.loads(json.dumps(record, allow_nan=False))


def _request(run_dir: Path, solver: Solver) -> dict[str, object]:
    job = sa_job(Block.MAIN, Archive.BAGNO, solver, Cut.PAIRS, 5)
    text = synthetic_cipher(Archive.BAGNO, glyphs=600)
    return fitting_request(job, text, synthetic_works(words=400), run_dir)


@pytest.mark.usefixtures("fake_solvers")
@pytest.mark.parametrize("solver", [Solver.CTTS, Solver.CT2])
def test_baseline_job_reads_both_texts_with_the_solver_key(tmp_path: Path, solver: Solver) -> None:
    record = _request(tmp_path, solver)
    payload = sa_payload(tmp_path, record)
    ids = str(payload["cipher_text"]).split()
    cipher = store.as_record(
        store.read_json(tmp_path / store.text_field(store.as_record(record["inputs"]), "cipher"))
    )
    fit = store.lines_field(cipher, "fit")
    assert all(re.fullmatch(r"T\d{4}", i) for i in ids) and len(set(ids)) == token_types(fit)

    result = store.as_record(_round_trip(run_sa(payload)))
    out = store.as_record(_round_trip(sa_output(tmp_path, record, result)))
    config = store.as_record(record["config"])
    assert store.output_problem(out, job_id=str(record["job_id"]), config=config) is None
    passages = store.as_list(out["train_spans"])
    rows = [store.as_list(row) for passage in passages for row in store.as_list(passage)]
    roles = {str(row[2]): str(row[4]) for row in rows}
    types = sorted(roles)
    assert (roles[types[0]], roles[types[-1]], set(roles.values())) == (
        "null",
        "unread",
        {"null", "unread", "letter"},
    )
    assert sorted(store.as_record(out["frozen_key"])) == types[:-1]


@pytest.mark.usefixtures("fake_solvers")
def test_an_unscored_solver_output_fails_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_SA_SCORE", "null")
    payload = sa_payload(tmp_path, _request(tmp_path, Solver.CTTS))
    with pytest.raises(RuntimeError, match="best_score is not a finite score"):
        run_sa(payload)


_CLI = (
    "import json, sys\n"
    "from benchmarks.paper_suite import cli\n"
    "code = cli.main(sys.argv[1:])\n"
    "loaded = sorted(name for name in sys.modules if name.split('.')[0] == 'modal')\n"
    "print(json.dumps({'code': code, 'modal': loaded}))\n"
)


@pytest.mark.usefixtures("fake_solvers")
def test_local_backend_runs_the_jobs_without_modal_or_spend(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    plan = ["plan", "--mode", "part", "--inventory", "150-150-150", "--max-usd", "1"]
    only = ["--archives", "bagno", "--solvers", "ct2", "--seeds", "1601"]
    assert cli.main([*plan, *only, "--run-dir", str(run_dir)]) == 0
    jobs = cli.load_plan(run_dir).jobs
    assert len(jobs) == 15  # five cuts at three LM orders
    text, works = synthetic_cipher(Archive.BAGNO, glyphs=600), synthetic_works(words=400)
    for job in jobs:
        assert isinstance(job, SaJob)
        record = fitting_request(job, text, works, run_dir)
        store.write_json(store.request_path(run_dir, job.job_id), record)
    argv = ["run", "--run-dir", str(run_dir), "--backend", "local", "--execute"]
    done = subprocess.run(
        [sys.executable, "-c", _CLI, *argv], cwd=ROOT, capture_output=True, text=True, check=True
    )
    assert json.loads(done.stdout.splitlines()[-1]) == {"code": 0, "modal": []}
    run, _ = launch.load_run(run_dir, cli.load_plan(run_dir), stage=1)
    assert (len(run.done), run.todo) == (len(jobs), ())
    assert not (run_dir / "ledger.jsonl").exists()
