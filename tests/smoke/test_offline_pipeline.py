"""Offline smoke run: plan, prepare, local CPU run, grade and build, on synthetic data.

The run reads no archival file and opens no socket. A synthetic cipher stands in for
Bagno and its own key is the gold. Fake ``ctts-solve`` and ``ct2-hsa`` programs stand
in for the two baselines. The EM jobs keep the plan's settings except a short search
(4 starts, 12 updates). The run also holds the ``tooldata`` jobs, which have their own table.
Every consistency check must pass within 60 s.
"""

from __future__ import annotations

import os
import socket
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

from benchmarks.paper_suite import cli, store
from benchmarks.paper_suite.data.archives import CipherText
from benchmarks.paper_suite.data.synthetic import synthetic_cipher, synthetic_key, synthetic_works
from benchmarks.paper_suite.prepare import decode_request, fitting_request, table_request
from benchmarks.paper_suite.spec import Archive, Block, DecodeJob, EmJob, SaJob, Solver
from replication.build_paper_artifacts import build, read_graded
from replication.diagnostics import tool_data_table
from replication.grade import grade_run, write_grades
from replication.grading.gold import (
    ArchiveContract,
    GoldArchive,
    GoldElement,
    GoldRun,
    load_contract,
)
from replication.grading.rows import Graded
from replication.grading.sources import normalize
from replication.stats import archive_stats
from replication.tables import plain, table_rows

_PLAN = ["plan", "--mode", "part", "--inventory", "150-150-150", "--max-usd", "100"]
_ONLY = ["--archives", "bagno", "--blocks", "main,tooldata", "--seeds", "1601"]
_SOLVERS = ["--solvers", "joint,seg,plain,ctts,ct2"]
_SHORT = {"starts": 4, "updates": 12, "wave_size": 4}

# Reads the first token ID as a null and the last one as "?" (no letter); the rest as "e".
_FAKE = """
import json, sys
args = sys.argv[1:]
if "build-ngrams" in args:
    sys.exit(0)
ids = sorted(set(open(args[args.index("--cipher") + 1]).read().split()))
mapping = {token: "e" for token in ids}
mapping[ids[0]], mapping[ids[-1]] = "#", "?"
text = '{"best_score": -5.0, "best_cost": -5.0, "elapsed_seconds": 1.5, "mapping": %s}'
with open(args[args.index("--out-json") + 1], "w") as out:
    out.write(text % json.dumps(mapping))
"""


def _no_socket(*args: object, **kwargs: object) -> socket.socket:
    raise OSError("the offline smoke run opened a socket")


@pytest.fixture
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "bin"
    folder.mkdir()
    for name in ("ctts-solve", "ct2-hsa"):
        program = folder / name
        program.write_text(f"#!{sys.executable}\n{_FAKE}", encoding="utf-8")
        program.chmod(0o755)
    monkeypatch.setenv("PATH", os.pathsep.join([str(folder), os.environ.get("PATH", "")]))
    monkeypatch.setenv("CIPHERLAB_DATA", str(tmp_path / "no-archival-data"))
    monkeypatch.setattr(socket, "socket", _no_socket)


def _prepare(run_dir: Path, text: CipherText) -> None:
    works = synthetic_works()
    table = run_dir / "it-gram-nocs.gz"
    table.write_bytes(b"a table that the fake solver ignores")
    for job in cli.load_plan(run_dir).jobs:
        match job:
            case EmJob():
                record = fitting_request(job, text, works, run_dir)
                record["config"] = {**store.as_record(record["config"]), **_SHORT}
            case SaJob(block=Block.TOOLDATA, solver=Solver.CT2):
                record = table_request(job, text, table, run_dir)
            case SaJob():
                record = fitting_request(job, text, works, run_dir)
            case DecodeJob():
                record = decode_request(job)
            case _:
                continue
        store.write_json(store.request_path(run_dir, job.job_id), record)


def _gold(text: CipherText) -> tuple[GoldArchive, ArchiveContract]:
    key = {code: normalize(letter, "it") for code, letter in synthetic_key().items()}
    runs: list[GoldRun] = []
    for passage in text.fit:
        codes = [passage[i : i + 2] for i in range(0, len(passage), 2)]
        elements = tuple(
            GoldElement(2 * i, 2 * i + 2, code, key[code], "letter") for i, code in enumerate(codes)
        )
        runs.append(GoldRun(passage, elements, "".join(key[code] for code in codes)))
    weights = Counter(element.code for run in runs for element in run.elements)
    readings = {code: (letter,) for code, letter in key.items()}
    gold = GoldArchive(Archive.BAGNO, "fit", "it", readings, dict(weights), tuple(runs), {})
    index = load_contract()[Archive.BAGNO].index
    glyphs = sum(len(passage) for passage in text.fit)
    return gold, ArchiveContract(Archive.BAGNO, index, "fit", "it", len(key), glyphs)


@pytest.mark.usefixtures("offline")
def test_offline_pipeline_passes_every_consistency_check(tmp_path: Path) -> None:
    began = time.monotonic()
    run_dir = tmp_path / "run"
    assert cli.main([*_PLAN, *_ONLY, *_SOLVERS, "--run-dir", str(run_dir)]) == 0
    text = synthetic_cipher(Archive.BAGNO, glyphs=1200)
    _prepare(run_dir, text)
    local = ["run", "--run-dir", str(run_dir), "--backend", "local", "--execute"]
    assert cli.main([*local, "--stage", "1"]) == cli.main([*local, "--stage", "2"]) == 0

    gold, terms = _gold(text)
    grades = grade_run(run_dir, {Archive.BAGNO: Graded(gold, text, terms.index)})
    assert grades.status["missing"] == []
    own = [row for row in grades.rows if row["block"] == "tooldata"]
    assert len(own) == 30 and all(isinstance(row["char_accuracy"], float) for row in own)
    found = grades.one_letter["bagno"]
    assert set(found) == {"unig", "w2", "pairs", "unig_small", "w2_small"}
    assert found["pairs"] == 100.0  # every code has two glyphs and reads as one letter
    write_grades(run_dir, grades)
    contract = {**load_contract(), Archive.BAGNO: terms}
    stats = {Archive.BAGNO: archive_stats(gold)}
    checks = build(read_graded(run_dir), run_dir / "paper", stats, contract)

    assert [(c.name, c.detail) for c in checks if not c.passed] == []
    assert store.as_record(store.read_json(run_dir / "paper" / "checks.json"))["passed"] is True
    assert tool_data_table.main(["--run-dir", str(run_dir), "--main-dir", str(run_dir)]) == 0
    table = (run_dir / "paper" / "table-own-data.tex").read_text(encoding="utf-8")
    _, ct2, own_ct2, _, ctts, own_ctts, _ = dict(table_rows(table))["\\cipher{Bagno}"]
    # The fake tools give the same key with both kinds of language data.
    assert plain(own_ct2)[0] == plain(ct2)[0] and plain(own_ctts)[0] == plain(ctts)[0]
    assert time.monotonic() - began < 60
