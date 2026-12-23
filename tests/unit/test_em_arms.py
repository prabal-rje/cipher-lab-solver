"""EM arm switches: each Figure 4 row changes Joint EM in its declared fields only."""

from __future__ import annotations

import json
from pathlib import Path

import attrs
import pytest

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.synthetic import synthetic_cipher, synthetic_works
from benchmarks.paper_suite.matrix import build_plan, em_job
from benchmarks.paper_suite.prepare import fitting_request
from benchmarks.paper_suite.solvers.em_arms import (
    FIXED_JOINT,
    JOINT,
    PLAIN,
    ArmSwitches,
    arm_switches,
    cohort_config,
)
from benchmarks.paper_suite.solvers.em_worker import EmRequest, em_payload, run_em
from benchmarks.paper_suite.spec import (
    INVENTORY_B,
    Ablation,
    Archive,
    ArrivalMode,
    Block,
    Cut,
    EmJob,
    Mode,
    Solver,
)
from replication.grading.rows import span_lists

_ARM_FIELDS: dict[Ablation, frozenset[str]] = {
    Ablation.FULL: frozenset(),
    Ablation.NO_CONSISTENCY: frozenset({"regularization", "pr1_inner_steps"}),
    Ablation.NO_LENGTH_PENALTY: frozenset({"mdl_length_scale"}),
    Ablation.NO_NULLS: frozenset({"allow_nulls"}),
    Ablation.NO_WORD_BREAKS: frozenset({"boundary_marks", "p_marks"}),
    Ablation.NO_NULLS_OR_WORD_BREAKS: frozenset({"allow_nulls", "boundary_marks", "p_marks"}),
}
_MODEL_FIELDS = (
    "solver",
    "cut",
    "ablation",
    "kp",
    "lm_order",
    "corpus",
    "noise_pct",
    "starts",
    "updates",
    "inventory",
    "arrival_mode",
    "shuffle",
)


def _changed(a: ArmSwitches, b: ArmSwitches) -> frozenset[str]:
    left, right = attrs.asdict(a), attrs.asdict(b)
    return frozenset(name for name in left if left[name] != right[name])


@pytest.mark.parametrize("ablation", list(Ablation))
def test_ablation_changes_only_its_switches(ablation: Ablation) -> None:
    assert _changed(arm_switches(Solver.JOINT, False, ablation), JOINT) == _ARM_FIELDS[ablation]


def test_each_figure4_row_changes_one_model_field() -> None:
    jobs = [job for job in build_plan(Mode.FULL_B2W, INVENTORY_B, max_usd=1e9).jobs]
    em = [job for job in jobs if isinstance(job, EmJob)]
    main = {
        (j.archive, j.seed): j for j in em if j.block == Block.MAIN and j.solver == Solver.JOINT
    }
    rows = [job for job in em if job.block == Block.ABL]
    assert len(rows) == 90
    for row in rows:
        base = main[row.archive, row.seed]
        changed = {name for name in _MODEL_FIELDS if getattr(row, name) != getattr(base, name)}
        assert len(changed) == 1, (row.job_id, changed)


def test_without_nulls_and_word_breaks_every_element_reads_as_letters(tmp_path: Path) -> None:
    text = synthetic_cipher(Archive.BAGNO, glyphs=600)
    ablation = Ablation.NO_NULLS_OR_WORD_BREAKS
    job = em_job(Block.ABL, Archive.BAGNO, Solver.JOINT, Cut.HIDDEN, ablation=ablation)
    record = fitting_request(job, text, synthetic_works(), tmp_path)
    record["config"] = {**store.as_record(record["config"]), "starts": 2, "updates": 3}
    output = run_em(EmRequest.from_payload(em_payload(tmp_path, record)), device="cpu").to_json()
    starts = [store.as_record(start) for start in store.as_list(output["starts"])]
    rates = ("p_mark", "rho_null_mid", "rho_null_space")
    assert [[start[name] for name in rates] for start in starts] == [[0.0, 0.0, 0.0]] * 2
    spans = json.loads(json.dumps(output["train_spans"]))
    read = [(text, role) for line in span_lists(spans) for _, _, _, text, role in line]
    assert "letter" in {role for _, role in read}
    assert {role for _, role in read}.isdisjoint({"null", "break"})
    assert all(text for text, role in read if role == "letter")


def test_fixed_cut_arms() -> None:
    assert arm_switches(Solver.SEG, True, Ablation.FULL) == FIXED_JOINT
    assert arm_switches(Solver.JOINT, True, Ablation.FULL) == FIXED_JOINT
    fixed_fields = {
        "mdl_length_scale",
        "escape_mode",
        "rho_escape",
        "smoothing",
        "stratified_starts",
    }
    assert _changed(FIXED_JOINT, JOINT) == fixed_fields
    assert (FIXED_JOINT.escape_mode, FIXED_JOINT.mdl_length_scale, FIXED_JOINT.smoothing) == (
        "off",
        0.0,
        1e-6,
    )
    assert not FIXED_JOINT.stratified_starts
    assert (PLAIN.regularization, PLAIN.allow_nulls, PLAIN.p_marks) == ("none", False, (0.0,))
    with pytest.raises(ValueError, match="fixed cut"):
        arm_switches(Solver.SEG, False, Ablation.FULL)
    with pytest.raises(ValueError, match="fixed cut"):
        arm_switches(Solver.PLAIN, True, Ablation.NO_NULLS)


def test_cohort_config_carries_every_switch() -> None:
    cfg = cohort_config(
        FIXED_JOINT, starts=8, updates=30, seed=1601, wave_size=8, arrival_mode=ArrivalMode.SAVED
    )
    assert (cfg.escape_mode, cfg.mdl_length_scale, cfg.arrival_mode) == ("off", 0.0, "saved")
    assert (cfg.fixed_sweeps, cfg.price_constructed_only, cfg.pr1_inner_steps) == (True, True, 1)
    assert cfg.logspace_rescue == "logspace"
    refuse = cohort_config(
        JOINT,
        starts=4,
        updates=5,
        seed=1601,
        wave_size=4,
        arrival_mode=ArrivalMode.AUTO,
        logspace_rescue="refuse",
    )
    assert refuse.logspace_rescue == "refuse"
