"""The EM worker equals the reference workers on a 1,500-glyph slice on CPU.

Same selected start, same frozen key and code counts, the same decoded text, and the
selected start's ``L(d)`` within 1e-9 relative.
"""

from __future__ import annotations

import math
from pathlib import Path

from benchmarks.paper_suite import store
from benchmarks.paper_suite.solvers.em_worker import EmResult, run_em
from benchmarks.paper_suite.spec import Cut, Solver
from tests.differential.parity_inputs import (
    SEED,
    STARTS,
    UPDATES,
    Run,
    as_output,
    parity_job,
    prepared,
)
from tests.differential.reference_workers import Reference, run_edge, run_plain


def _rendered(spans: object) -> tuple[str, ...]:
    passages: list[str] = []
    for passage in store.as_list(spans):
        parts: list[str] = []
        for row in store.as_list(passage):
            text, role = store.as_list(row)[3:]
            if role == "letter" and isinstance(text, str):
                parts.append(text)
            elif role in ("skip", "unread", "failure"):
                parts.append("�")
        passages.append("".join(parts))
    return tuple(passages)


def _assert_parity(result: EmResult, ref: Reference, *, eval_text: bool) -> None:
    out = as_output(result.to_json())
    best = result.selected_start
    assert best is not None and best == ref.selected_start
    assert out["frozen_key"] == ref.frozen_key
    assert out["train_code_counts"] == ref.train_code_counts
    assert (result.num_units, result.num_codes) == (ref.num_units, ref.num_codes)
    mine = result.starts[best].lower_bound
    theirs = ref.best_objective if ref.best_lower_bound is None else ref.best_lower_bound
    assert mine is not None and math.isclose(mine, theirs, rel_tol=1e-9, abs_tol=0.0)
    assert _rendered(out["train_spans"]) == ref.train_pred_passages
    if eval_text:
        assert _rendered(out["eval_spans"]) == ref.eval_pred_passages
        assert _rendered(out["eval_viterbi_spans"]) == ref.eval_viterbi_passages


def test_joint_em_matches_the_edge_worker(joint_run: Run) -> None:
    req = joint_run.request
    ref = run_edge(
        fixed=False,
        train_passages=req.fit,
        val_passages=req.val,
        eval_passages=req.eval,
        works=req.works,
        starts=STARTS,
        updates=UPDATES,
        seed=SEED,
    )
    _assert_parity(joint_run.result, ref, eval_text=True)


def test_segment_before_joint_em_matches_the_edge_worker(tmp_path: Path) -> None:
    req = prepared(tmp_path, parity_job(Solver.SEG, Cut.PAIRS))
    ref = run_edge(
        fixed=True,
        train_passages=req.fit,
        val_passages=req.val,
        eval_passages=req.eval,
        works=req.works,
        starts=STARTS,
        updates=UPDATES,
        seed=SEED,
    )
    _assert_parity(run_em(req, device="cpu"), ref, eval_text=True)


def test_plain_em_matches_the_french_worker(tmp_path: Path) -> None:
    req = prepared(tmp_path, parity_job(Solver.PLAIN, Cut.PAIRS))
    ref = run_plain(
        train_passages=req.fit, works=req.works, starts=STARTS, updates=UPDATES, seed=SEED
    )
    _assert_parity(run_em(req, device="cpu"), ref, eval_text=False)
