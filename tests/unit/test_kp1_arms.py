"""Joint EM and Plain EM on single letters (``kp=1``): the units, a tiny fit and the grades.

A synthetic text stands in for Zodiac-408. It has given codes and no held-out part.
"""

from __future__ import annotations

import statistics
from collections import Counter
from pathlib import Path

import pytest
from attrs import evolve

from benchmarks.paper_suite import cli, store
from benchmarks.paper_suite.data.archives import CipherText
from benchmarks.paper_suite.data.synthetic import synthetic_cipher, synthetic_key, synthetic_works
from benchmarks.paper_suite.matrix import em_job
from benchmarks.paper_suite.prepare import fitting_request
from benchmarks.paper_suite.solvers.em_problem import build_problem, key_json, span_rows
from benchmarks.paper_suite.solvers.em_worker import EmRequest, em_payload, run_em
from benchmarks.paper_suite.solvers.lattice import visible
from benchmarks.paper_suite.spec import Archive, Block, Cut, EmJob, Solver
from replication.build_paper_artifacts import build, read_graded
from replication.grade import grade_run, write_grades
from replication.grading.gold import (
    ArchiveContract,
    GoldArchive,
    GoldElement,
    GoldRun,
    load_contract,
)
from replication.grading.rows import Graded, span_lists
from replication.grading.sources import normalize
from replication.stats import archive_stats


def _zodiac() -> CipherText:
    return evolve(synthetic_cipher(Archive.ZODIAC, glyphs=408), heldout=())


def _request(solver: Solver, run_dir: Path) -> EmRequest:
    job = em_job(Block.KP1, Archive.ZODIAC, solver, Cut.GIVEN, kp=1)
    record = fitting_request(job, _zodiac(), synthetic_works(), run_dir)
    short = {"starts": 1, "updates": 2, "wave_size": 1}
    record["config"] = {**store.as_record(record["config"]), **short}
    return EmRequest.from_payload(em_payload(run_dir, record))


def _units(request: EmRequest) -> tuple[str, ...]:
    problem = build_problem(
        request.fit,
        request.eval,
        request.works,
        fixed=request.fixed,
        kp=request.kp,
        lm_order=request.lm_order,
        inventory=request.inventory,
        arm=request.arm,
    )
    return problem.op.units


def test_both_arms_read_the_same_single_letters(tmp_path: Path) -> None:
    joint, plain = (_units(_request(solver, tmp_path)) for solver in (Solver.JOINT, Solver.PLAIN))
    letters = sorted({letter for work in synthetic_works() for word in work for letter in word})
    assert plain == (*letters, "_")  # "_" is the space of the language model
    assert joint == (*plain, "")  # only Joint EM has the null


def test_a_tiny_plain_fit_gives_a_valid_output_with_every_extra_switched_off(
    tmp_path: Path,
) -> None:
    request = _request(Solver.PLAIN, tmp_path)
    path = store.output_path(tmp_path, request.job_id)
    store.write_json(path, run_em(request, device="cpu").to_json())
    output = store.as_record(store.read_json(path))
    assert store.output_problem(output, job_id=request.job_id, config=request.config) is None
    (start,) = map(store.as_record, store.as_list(output["starts"]))
    # The consistency penalty (it carries the length penalty), word breaks, nulls and the escape.
    extras = ("dual_gap_sum", "p_mark", "rho_null_mid", "rho_null_space", "rho_escape")
    assert {name: start[name] for name in extras} == dict.fromkeys(extras, 0.0)
    decoded = [
        [(len(text or ""), role) for _, _, _, text, role in line]
        for line in span_lists(output["train_spans"])
    ]
    assert decoded == [[(1, "letter")] * len(line.split()) for line in request.fit]


def _gold(text: CipherText) -> GoldArchive:
    key = {code: normalize(letter, "en") for code, letter in synthetic_key().items()}
    runs: list[GoldRun] = []
    for line in text.fit:
        codes = line.split()
        elements = (GoldElement(i, i + 1, c, key[c], "letter") for i, c in enumerate(codes))
        runs.append(GoldRun(line, tuple(elements), "".join(key[c] for c in codes)))
    weights = Counter(element.code for run in runs for element in run.elements)
    readings = {code: (letter,) for code, letter in key.items()}
    return GoldArchive(Archive.ZODIAC, "fit", "en", readings, weights, tuple(runs), {})


def _write_job(run_dir: Path, job: EmJob, text: CipherText, wrong: frozenset[str]) -> None:
    """Write a request and an output with the gold key, except that ``wrong`` codes read "z"."""
    record = fitting_request(job, text, synthetic_works(), run_dir)
    key = {
        code: visible.Reading("z" if code in wrong else letter, "letter")
        for code, letter in synthetic_key().items()
    }
    paths = tuple(visible.fixed(line.split(), key) for line in text.fit)
    output = {
        "job_id": job.job_id,
        "status": "complete",
        "worker_revision": store.WORKER_REVISION,
        "config": record["config"],
        "frozen_key": key_json(tuple(key.items())),
        "train_spans": span_rows(text.fit, paths, fixed=True),
    }
    store.write_json(store.request_path(run_dir, job.job_id), record)
    store.write_json(store.output_path(run_dir, job.job_id), output)


def test_a_kp1_run_folder_gives_exact_grades_and_one_macro_per_arm(tmp_path: Path) -> None:
    args = ["plan", "--mode", "part", "--blocks", "kp1", "--archives", "zodiac"]
    args += ["--inventory", "150-150-150", "--max-usd", "5", "--run-dir", str(tmp_path)]
    assert cli.main(args) == 0
    text = _zodiac()
    gold = _gold(text)
    total = sum(gold.weights.values())
    frequent = [code for code, _ in Counter(gold.weights).most_common()]
    jobs = [job for job in cli.load_plan(tmp_path).jobs if isinstance(job, EmJob)]
    accuracy: dict[str, float] = {}
    for count, job in enumerate(jobs):  # Job ``count`` reads the ``count`` top codes wrong.
        wrong = frozenset(frequent[:count])
        _write_job(tmp_path, job, text, wrong)
        accuracy[job.job_id] = 100 * (1 - sum(gold.weights[code] for code in wrong) / total)

    terms = ArchiveContract(Archive.ZODIAC, 7, "fit", "en", len(gold.key), total)
    grades = grade_run(tmp_path, {Archive.ZODIAC: Graded(gold, text, terms.index)})
    assert grades.status == {"planned": 6, "complete": 6, "missing": []}
    assert {row["job_id"]: row["char_accuracy"] for row in grades.rows} == pytest.approx(accuracy)

    write_grades(tmp_path, grades)
    contract = {**load_contract(), Archive.ZODIAC: terms}
    stats = {Archive.ZODIAC: archive_stats(gold)}
    checks = build(read_graded(tmp_path), tmp_path / "paper", stats, contract, latex=False)
    assert [check for check in checks if not check.passed] == []
    macros = (tmp_path / "paper" / "facts.tex").read_text("utf-8")
    for name, solver in (("KpOneZodiac", Solver.JOINT), ("KpOneZodiacPlain", Solver.PLAIN)):
        median = statistics.median(accuracy[job.job_id] for job in jobs if job.solver == solver)
        assert f"\\newcommand{{\\{name}}}{{{median:.1f}}}" in macros
