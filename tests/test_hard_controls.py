"""Property-based and behavior tests for hard Group A controls and upgraded SA baselines.

Covers:
- Prefix-free decimal codebook invariants (Kraft sum, width counts, exact mean 4.000).
- Nested null monotonicity across 0% / 15% / 30% / 45%.
- Directional accuracy metrics and RFC-8259 JSON serialization.
- Lampeter 6 (Kc=8, Kp=4) and Lampeter 7 (Kc=8, Kp=8) live construction, menu admission,
  asymmetric 1->8 / 8->1 / 8->8 placement, nested prefix slicing, and known-key 100% check.
- Multi-run CTTS native-score selection, blind-MDL CTTS cap behavior, Borg CT2 monoalphabetic
  preset, unknown-arm ValueError guard, Modal bundle round-trip, and v2 backward compatibility.

File map:
- Property tests: codebook, nested nulls, directional metrics.
- Live control & dispatch tests: Lampeter 6/7, bundle packing, SA cap/multi-run, plan invariants.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.paper.cli import build_parser
from benchmarks.paper.controls import ControlDataset, WorkRecord
from benchmarks.paper.data_paths import resolve_lampeter_dir
from benchmarks.paper.export import (
    _md_and_tex_e1,  # pyright: ignore[reportPrivateUsage]
    _md_and_tex_e2,  # pyright: ignore[reportPrivateUsage]
)
from benchmarks.paper.export_specs import (
    build_fig_e1a_ladder_series,
    build_table_d2,
    build_table_e1,
    build_table_e2_archival,
)
from benchmarks.paper.external_solvers.sa_worker import run_sa_request
from benchmarks.paper.hard_controls import (
    NULL_WIDTH_COUNTS,
    READING_WIDTH_COUNTS,
    _build_dev_policy_streams,  # pyright: ignore[reportPrivateUsage]
    _extract_disjoint_target_windows,  # pyright: ignore[reportPrivateUsage]
    build_lampeter6_control,
    build_lampeter7_control,
    build_prefix_free_decimal_codebook,
    compute_directional_metrics,
    directional_to_json,
    is_prefix_free,
    kraft_sum,
    render_nested_null_stream,
)
from benchmarks.paper.job_dispatch import (
    _JOINT_CONTROL_ARMS,  # pyright: ignore[reportPrivateUsage]
    _SEGMENTED_CONTROL_ARMS,  # pyright: ignore[reportPrivateUsage]
    DatasetStore,
    job_bundle_key_and_payload,
    pack_resolved_job_bundle,
    run_resolved_em_job,
    run_single_job,
)
from benchmarks.paper.job_payloads import (
    is_obj_dict,
    job_identity,
    saved_job_mismatches,
    saved_job_missing_metrics,
)
from benchmarks.paper.metrics import OccurrenceSpan
from benchmarks.paper.paper_plan import (
    SelectionCriteria,
    build_lampeter6_refcap_jobs,
    build_paper_plan,
    estimate_plan,
    is_cpu_only_em_job,
    select_jobs,
)
from benchmarks.paper.reproduce import build_repro_plan
from benchmarks.paper.sa_baselines import prepare_sa_job
from benchmarks.paper.suite import Ct2Settings, CttsSettings, ReproPlan, RunJobSpec

# === Property tests ===


@given(seed=st.integers(min_value=1, max_value=10_000))
@settings(max_examples=20, deadline=None)
def test_prefix_free_codebook_properties(seed: int) -> None:
    """Every seeded codebook is strictly prefix-free with exact mean width 4.000 in both pools."""
    pf = build_prefix_free_decimal_codebook(np.random.default_rng(seed))
    reading = pf.all_reading_codes
    all_codes = (*reading, *pf.null_codes)
    assert len(reading) == sum(READING_WIDTH_COUNTS) == 98
    assert len(pf.null_codes) == sum(NULL_WIDTH_COUNTS) == 24
    assert len(set(all_codes)) == 122
    assert is_prefix_free(all_codes)
    assert sum(len(c) for c in reading) / float(len(reading)) == pytest.approx(4.0)
    assert sum(len(c) for c in pf.null_codes) / float(len(pf.null_codes)) == pytest.approx(4.0)
    assert pf.kraft == pytest.approx(kraft_sum([2, 28, 26, 24, 16, 12, 8, 6]), abs=1e-9)
    for w, expected_n in enumerate(READING_WIDTH_COUNTS, start=1):
        assert len(pf.reading_by_width[w]) == expected_n


@given(seed=st.integers(min_value=1, max_value=5_000))
@settings(max_examples=20, deadline=None)
def test_nested_null_stream_monotonicity(seed: int) -> None:
    """Nested 15% / 30% / 45% streams share identical non-null events and nested null subsets."""
    pf = build_prefix_free_decimal_codebook(np.random.default_rng(seed))
    codebook = {"a": pf.all_reading_codes[:4], "b": pf.all_reading_codes[4:8]}
    events = tuple("ab"[i % 2] for i in range(40))
    runs: dict[int, tuple[str, tuple[OccurrenceSpan, ...]]] = {}
    for pct in (0, 15, 30, 45):
        runs[pct] = render_nested_null_stream(
            events,
            codebook,
            pf.null_codes,
            null_rate=pct / 100.0,
            hom_rng=np.random.default_rng(seed + 10),
            null_rng=np.random.default_rng(seed + 20),
        )
    nonnull_0 = [(s.code, s.reading) for s in runs[0][1] if not s.is_null]
    null_counts: list[int] = []
    for pct in (0, 15, 30, 45):
        ct, spans = runs[pct]
        assert ct == "".join(s.code for s in spans)
        assert [(s.code, s.reading) for s in spans if not s.is_null] == nonnull_0
        null_counts.append(sum(1 for s in spans if s.is_null))
    assert null_counts[0] == 0
    assert null_counts[0] < null_counts[1] < null_counts[2] < null_counts[3]


@given(
    hit_81=st.booleans(),
    hit_18=st.booleans(),
    hit_88=st.booleans(),
)
def test_directional_metrics_and_json_roundtrip(
    hit_81: bool, hit_18: bool, hit_88: bool
) -> None:
    """Directional metrics report exact 8->1, 1->8, 8->8 ratios and serialize cleanly to JSON."""
    gold = (
        OccurrenceSpan(0, 0, 8, "12345678", "e"),
        OccurrenceSpan(0, 8, 9, "9", "occasion"),
        OccurrenceSpan(0, 9, 17, "87654321", "interest"),
        OccurrenceSpan(0, 17, 19, "00", ""),
    )
    preds = (
        OccurrenceSpan(0, 0, 8, "12345678", "e" if hit_81 else "t"),
        OccurrenceSpan(0, 8, 9, "9", "occasion" if hit_18 else "x"),
        OccurrenceSpan(0, 9, 17, "87654321", "interest" if hit_88 else "y"),
        OccurrenceSpan(0, 17, 19, "00", ""),
    )
    dm = compute_directional_metrics(preds, gold)
    assert dm.dir_8_to_1 == (1.0 if hit_81 else 0.0)
    assert dm.dir_1_to_8 == (1.0 if hit_18 else 0.0)
    assert dm.dir_8_to_8 == (1.0 if hit_88 else 0.0)
    blob = directional_to_json(dm)
    text = json.dumps(blob, sort_keys=True, allow_nan=False)
    loaded = json.loads(text)
    assert set(loaded["by_code_width"].keys()) == {"1", "8"}
    assert set(loaded["by_plain_width"].keys()) == {"1", "8"}


# === Plan, worker, and dispatch behavior tests ===


def test_ctts_multi_run_selects_highest_native_score() -> None:
    """Multi-run CTTS executes ``runs`` times, selects highest ``best_score``, sums elapsed."""
    seq: list[dict[str, object]] = [
        {"best_score": -120.5, "mapping": {"T0000": "A"}, "elapsed_seconds": 1.1},
        {"best_score": -95.2, "mapping": {"T0000": "E"}, "elapsed_seconds": 1.2},
        {"best_score": -110.0, "mapping": {"T0000": "T"}, "elapsed_seconds": 1.0},
    ]
    it = iter(seq)

    def _fake_checked(cmd: tuple[str, ...]) -> None:
        out_idx = cmd.index("--out-json") + 1
        Path(cmd[out_idx]).write_text(json.dumps(next(it)), encoding="utf-8")

    with patch(
        "benchmarks.paper.external_solvers.sa_worker._run_checked", side_effect=_fake_checked
    ):
        env = run_sa_request(
            {
                "run_id": "test_ctts_3x",
                "solver": "ctts",
                "cipher_text": "T0000",
                "corpus_text": "the quick brown fox",
                "runs": 3,
            }
        )
    raw = env["raw_output"]
    assert isinstance(raw, dict)
    assert raw["best_score"] == -95.2
    assert raw["mapping"] == {"T0000": "E"}
    assert raw["multi_run_count"] == 3
    assert raw["multi_run_selected"] == 1
    assert raw["multi_run_scores"] == [-120.5, -95.2, -110.0]
    assert raw["elapsed_seconds"] == pytest.approx(3.3)
    assert raw["selected_run_elapsed_seconds"] == pytest.approx(1.2)


def test_unknown_control_arm_raises_value_error() -> None:
    """Unregistered control arms fail fast instead of silently dispatching Joint EM."""
    plan = build_paper_plan("verify")
    store = DatasetStore(plan)
    bad = RunJobSpec(
        run_id="bad_arm_test",
        section="sec5_grade_a",
        regime="lampeter_a1",
        arm="sp_unigram_typo",
        key_seed=101,
        search_seed=11,
        boundaries="hidden",
        null_rate=0.0,
        starts=1,
        max_code_length=4,
        max_unit_length=1,
    )
    lamp_dir = resolve_lampeter_dir()
    if not lamp_dir.is_dir():
        pytest.skip("Local Lampeter directory absent")
    with pytest.raises(ValueError, match="Unsupported control arm"):
        run_single_job(bad, plan, store, "cpu")


def test_plan_hard_controls_borg_fix_archival_kp1_and_e3_pairing() -> None:
    """Verify exact consensus plan job counts, Borg CT2 fix, archival K_p=1, and CTTS 3x300s."""
    plan = build_paper_plan("paper")
    hc = select_jobs(plan, SelectionCriteria(groups=("hard-controls",)))
    hc_gpu = [j for j in hc if j.solver == "joint-em" and not is_cpu_only_em_job(j)]
    assert len(hc_gpu) == 56

    kp1 = select_jobs(plan, SelectionCriteria(groups=("archival-kp1",)))
    assert len(kp1) == 3
    assert {j.regime for j in kp1} == {"sforza_r5488", "sforza_r5579", "bazin"}
    assert all(j.max_unit_length == 1 and j.arm == "grade_b_kp1" for j in kp1)

    borg_ct2 = next(j for j in plan.jobs if j.run_id == "p_histb_borg_ct2")
    assert isinstance(borg_ct2.sa, Ct2Settings)
    assert borg_ct2.sa.key_dist == "uniform"
    assert borg_ct2.sa.homophonicity == 1
    assert borg_ct2.sa.use_nulls is False

    l3b_ctts = next(j for j in plan.jobs if j.run_id == "p_grid_a3_ctts_k101")
    assert isinstance(l3b_ctts.sa, CttsSettings)
    assert (l3b_ctts.sa.seconds, l3b_ctts.sa.runs, l3b_ctts.sa.budget) == (300, 3, "3x5x")

    cttscap_jobs = [j for j in plan.jobs if j.arm == "ct2_cttscap_nulls_on"]
    assert {j.regime for j in cttscap_jobs} == {"ceva", "nunzio_1736", "pallotto_1628"}
    assert all(j.segmenter_policy == "ctts_cap" for j in cttscap_jobs)

    refcap = build_lampeter6_refcap_jobs("paper")
    assert len(refcap) == 3
    assert all(j.reference_word_cap == 18_720 and j.arm == "known_boundaries" for j in refcap)


def test_live_lampeter6_lampeter7_and_bundle_roundtrip() -> None:
    """Verify Lampeter 6/7 invariants, prefix slicing, MDL CTTS cap, and Modal bundle round-trip."""
    if not resolve_lampeter_dir().is_dir():
        pytest.skip("Local Lampeter directory absent")

    l6 = build_lampeter6_control(key_seed=101, null_rate=0.15)
    assert l6.max_code_length == 8 and l6.max_unit_length == 4
    assert l6.realized_stats["planted_code_types"] == 122
    assert l6.realized_stats["prefix_free"] == 1

    l7_101 = build_lampeter7_control(key_seed=101, null_rate=0.45)
    l7_102 = build_lampeter7_control(key_seed=102, null_rate=0.45)
    l7_425 = build_lampeter7_control(key_seed=101, null_rate=0.45, train_nonnull_events=425)
    assert l7_425.val_passages == l7_101.val_passages
    assert l7_425.test_passages == l7_101.test_passages
    assert l7_101.train_passages[0].startswith(l7_425.train_passages[0])
    assert sum(1 for sp in l7_425.train_gold if not sp.is_null) == 425

    for ds in (l7_101, l7_102):
        dm = compute_directional_metrics(ds.test_gold, ds.test_gold)
        assert dm.dir_8_to_1_total > 0 and dm.dir_1_to_8_total > 0 and dm.dir_8_to_8_total > 0

    # Verify odd vs even key swaps short/long width assignment on occasion vs interest.
    occ_101 = len(next(iter(l7_101.true_code_weights["occasion"])))
    occ_102 = len(next(iter(l7_102.true_code_weights["occasion"])))
    assert {occ_101, occ_102} == {1, 8}

    # Verify Modal bundle packing + remote execution round-trips dev pool and prefix slicing.
    vplan = build_paper_plan("verify")
    store = DatasetStore(vplan)
    for rid in ("p_hc_l7_dev_n15_known_key_k400", "p_hc_l7_n45_e425_known_key_k101"):
        job = next(j for j in vplan.jobs if j.run_id == rid)
        blob = pack_resolved_job_bundle(vplan, job, store)
        payload = run_resolved_em_job(blob, device="cpu")
        assert payload["exact_all"] == pytest.approx(1.0)
        assert payload["exact_nonnull"] == pytest.approx(1.0)

    # Verify MDL SA preparation on Lampeter 6 fits within English CTTS capacity (no cap refit).
    l6_ctts = next(j for j in vplan.jobs if j.run_id == "p_hc_l6_ctts_k101")
    prep = prepare_sa_job(l6_ctts, vplan, store)
    assert prep.ctts_capped_refit is False
    assert prep.ctts_capacity is not None and len(prep.token_to_id) <= prep.ctts_capacity


def test_saved_paper_results_v2_backward_compatibility() -> None:
    """All saved locked-v1 non-unigram jobs in the baseline pool pass strict resume checks."""
    jobs_dir = Path(__file__).resolve().parents[1] / "paper-results-v2" / "jobs"
    if not jobs_dir.is_dir():
        pytest.skip("Requires full run records with resume metadata")
    plan = build_paper_plan("paper")
    by_rid = {j.run_id: j for j in plan.jobs}
    checked = 0
    for jpath in sorted(jobs_dir.glob("*.json")):
        job = by_rid.get(jpath.stem)
        if job is None:
            continue
        assert saved_job_mismatches(jpath, plan, job) == [], jpath.name
        raw = json.loads(jpath.read_text(encoding="utf-8"))
        assert saved_job_missing_metrics(raw, job) == [], jpath.name
        checked += 1
    assert checked >= 50


def test_b1_lampeter7_five_settings_distinct_in_both_packing_orders() -> None:
    """B1: all five key-101 Lampeter 7 settings produce distinct bundles in any packing order."""
    if not resolve_lampeter_dir().is_dir():
        pytest.skip("Local Lampeter directory absent")
    plan = build_paper_plan("paper")
    l7 = [
        j
        for j in plan.jobs
        if j.regime == "lampeter7" and j.arm == "joint_em" and j.key_seed == 101
    ]
    assert len(l7) == 5
    for seq in (l7, list(reversed(l7))):
        store = DatasetStore(plan)
        keys_seen: set[str] = set()
        cts_seen: set[str] = set()
        for job in seq:
            ckey, payload = job_bundle_key_and_payload(job, store)
            keys_seen.add(ckey)
            ctrls = payload["controls"]
            assert is_obj_dict(ctrls)
            ds = next(iter(ctrls.values()))
            assert isinstance(ds, ControlDataset)
            cts_seen.add(ds.train_passages[0])
        assert len(keys_seen) == 5 and len(cts_seen) == 5


def test_b2_b3_b4_disjoint_windows_dev_streams_and_refcap_invariance() -> None:
    """B2/B3/B4: disjoint L7 windows, disjoint dev slices, and byte-identical L6 refcap cipher."""
    w = WorkRecord(
        "w0",
        "a0",
        "t",
        ("a", "b", "which", "their", "c", "d", "e", "f", "g", "their", "h", "i"),
    )
    by_t = _extract_disjoint_target_windows([w], ("which", "their"), 1)
    assert by_t["which"] == [("a", "b", "which", "their", "c", "d")]
    assert by_t["their"] == [("e", "f", "g", "their", "h", "i")]

    if not resolve_lampeter_dir().is_dir():
        pytest.skip("Local Lampeter directory absent")
    d100 = build_lampeter6_control(key_seed=101, reference_word_cap=100_000)
    d18 = build_lampeter6_control(key_seed=101, reference_word_cap=18_720)
    assert d100.train_passages == d18.train_passages
    assert d100.val_passages == d18.val_passages
    assert d100.test_passages == d18.test_passages
    assert d100.train_gold == d18.train_gold
    assert d100.true_code_weights == d18.true_code_weights
    assert len(d100.reference_words) == 100_000 and len(d18.reference_words) == 18_720

    streams = _build_dev_policy_streams()
    ranges = [
        (
            int(ds.realized_stats["dev_word_slice_start"]),
            int(ds.realized_stats["dev_word_slice_end"]),
        )
        for _, ds, _ in streams
    ]
    assert len(ranges) == 4
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            assert ranges[i][1] <= ranges[j][0] or ranges[j][1] <= ranges[i][0]


def test_b5_b6_strict_resume_optional_defaults_and_legacy_arms(tmp_path: Path) -> None:
    """B5/B6: strict resume rejects mismatched optional defaults and incomplete hard controls."""
    plan = build_paper_plan("paper")
    full_job = next(j for j in plan.jobs if j.run_id == "p_hc_l7_n45_em_k101")
    tampered = {**job_identity(plan, full_job), "train_nonnull_events": 425, "use_dev_pool": True}
    jpath = tmp_path / f"{full_job.run_id}.json"
    jpath.write_text(json.dumps(tampered), encoding="utf-8")
    mism = saved_job_mismatches(jpath, plan, full_job)
    assert any("train_nonnull_events" in m for m in mism)
    assert any("use_dev_pool" in m for m in mism)

    ctts_job = next(j for j in plan.jobs if j.run_id == "p_hc_l7_n15_ctts_k101")
    sparse = {**job_identity(plan, ctts_job), "wall_seconds": 10.0, "exact_all": 0.5}
    miss = saved_job_missing_metrics(sparse, ctts_job)
    for req in ("exact_nonnull", "null_recall", "boundary_f1", "directional", "sa_meta"):
        assert req in miss

    valid_arms = _SEGMENTED_CONTROL_ARMS | _JOINT_CONTROL_ARMS | {"known_key", "known_boundaries"}
    for prof in ("smoke", "mini", "candidate-c"):
        leg = build_repro_plan(prof)
        for j in leg.jobs:
            if j.section not in ("sec5_historical", "sec6_2_diag", "sec6_3_boundary") and (
                j.regime not in ("ceva", "ceva_francia346")
            ):
                assert j.arm in valid_arms, (prof, j.arm)


def test_b7_b8_b10_b11_exporters_estimation_ctts_resumability_and_cli(tmp_path: Path) -> None:
    """B7/B8/B10/B11/N1: E1/E2/A2/FE1a exports, realistic wall time, CTTS subrun cache, CLI."""
    plan = build_paper_plan("paper", include_optional=("lampeter6-refcap",))
    ref_sel = select_jobs(plan, SelectionCriteria(groups=("lampeter6-refcap",)))
    assert len(ref_sel) == 3

    ns = build_parser().parse_args(
        ["plan", "--groups", "lampeter6-refcap", "--include-optional", "lampeter6-refcap"]
    )
    assert ns.group == ["lampeter6-refcap"]

    pilot = select_jobs(
        build_paper_plan("paper"),
        SelectionCriteria(groups=("hard-controls",), keys=frozenset({400}), solvers=("joint-em",)),
    )
    est_p = estimate_plan(pilot, backend="modal-h100", max_workers=9)
    assert est_p.est_wall_seconds >= 700.0
    local_ctts = select_jobs(
        build_paper_plan("paper"),
        SelectionCriteria(groups=("germanc",), solvers=("ctts",)),
    )[:4]
    est_l = estimate_plan(local_ctts, backend="local-cpu", max_workers=9)
    assert est_l.est_wall_seconds >= 3600.0

    # B8: FigE1 ladder excludes true-cut/known_key (exact 20 entries); A2 includes Group A.
    p_base = build_paper_plan("paper")
    synth = [
        {
            **job_identity(p_base, j),
            "section": j.section,
            "exact_all": 0.8,
            "exact_nonnull": 0.85,
            "occurrence_counts": {"null_precision": 0.75, "null_recall": 0.8},
            "key_type_orth": 0.4,
            "key_shared_tok_orth": 0.5,
            "secondary_key_grades": {
                "legacy_34": {"type_accuracy_orth": 0.44, "shared_weighted_accuracy_orth": 0.46}
            },
            "wall_seconds": 1.0,
        }
        for j in p_base.jobs
    ]
    ladder = build_fig_e1a_ladder_series(synth)
    assert len(ladder) == 20
    a2 = build_table_d2(synth)
    assert any(r["cipher"] == "lampeter6" for r in a2)
    assert len([r for r in a2 if r["cipher"] == "lampeter7"]) == 3
    e1_rows = build_table_e1(synth)
    e1_md, _ = _md_and_tex_e1(e1_rows)
    assert any("L6 (true)" in ln for ln in e1_md) and any("L7 (30%)" in ln for ln in e1_md)
    assert any(
        is_obj_dict(np_s := r.get("null_precision")) and np_s.get("mean") == pytest.approx(0.75)
        for r in e1_rows
    )
    e2_arch = build_table_e2_archival(synth)
    e2_md, _ = _md_and_tex_e2(e2_arch, [])
    assert any("CTTS-Capped" in ln for ln in e2_md)
    assert any("Legacy-34" in ln for ln in e2_md)
    assert any("Shared Tok (%)" in ln for ln in e2_md)

    # B11: CTTS rejects all-null best_score and reuses cached valid subruns on retry.
    bad_req: dict[str, object] = {
        "run_id": "t_ctts_null",
        "solver": "ctts",
        "cipher_text": "T0000 T0001",
        "corpus_text": "the and",
        "lang": "en",
        "runs": 2,
    }

    def _null_score(cmd: tuple[str, ...]) -> object:
        Path(cmd[cmd.index("--out-json") + 1]).write_text(
            json.dumps({"best_score": None, "mapping": {"T0000": "E"}}), encoding="utf-8"
        )
        return None

    with (
        patch("benchmarks.paper.external_solvers.sa_worker._run_checked", side_effect=_null_score),
        pytest.raises(RuntimeError, match="invalid/unscored"),
    ):
        run_sa_request(bad_req)

    cache_dir = tmp_path / "ctts_cache"
    calls = {"n": 0}

    def _partial_then_ok(cmd: tuple[str, ...]) -> object:
        calls["n"] += 1
        out_p = Path(cmd[cmd.index("--out-json") + 1])
        if calls["n"] == 2:
            raise RuntimeError("transient interruption on run 1")
        sc = -50.0 if calls["n"] == 1 else -40.0
        out_p.write_text(
            json.dumps({"best_score": sc, "elapsed_seconds": 1.0, "mapping": {"T0000": "E"}}),
            encoding="utf-8",
        )
        return None

    res_req = {**bad_req, "run_id": "t_ctts_resume", "subrun_cache_dir": str(cache_dir)}
    with patch(
        "benchmarks.paper.external_solvers.sa_worker._run_checked", side_effect=_partial_then_ok
    ):
        with pytest.raises(RuntimeError, match="transient interruption"):
            run_sa_request(res_req)
        res = run_sa_request(res_req)
    assert calls["n"] == 3  # run 0 reused from cache on second attempt; only run 1 executed!
    raw_o = res["raw_output"]
    assert isinstance(raw_o, dict) and raw_o["best_score"] == -40.0


def test_round2_audit_regressions(tmp_path: Path) -> None:
    """Round 2 audit: exact hex null keys, oracle directional, zero-null CTTS, strict triples."""
    from benchmarks.paper.export import load_saved_job_records
    from benchmarks.paper.job_dispatch import _control_cache_key  # pyright: ignore[reportPrivateUsage]

    # B1: close non-integer null rates produce distinct cache keys.
    k_a = _control_cache_key("lampeter7", 101, 0.150212445888)
    k_b = _control_cache_key("lampeter7", 101, 0.150212447888)
    assert k_a != k_b

    # B5: zero-predicted-null CTTS (predicted_null_share=0.0, null_precision=None) passes.
    plan = build_paper_plan("paper")
    ctts_l7 = next(j for j in plan.jobs if j.run_id == "p_hc_l7_n15_ctts_k101")
    good_ctts: dict[str, object] = {
        **job_identity(plan, ctts_l7),
        "wall_seconds": 900.0,
        "exact_all": 0.4,
        "exact_nonnull": 0.45,
        "null_precision": None,
        "null_recall": 0.0,
        "occurrence_counts": {"predicted_null_share": 0.0},
        "boundary_f1": 0.82,
        "directional": {
            "dir_8_to_1": 0.1, "dir_8_to_1_total": 5,
            "dir_1_to_8": 0.2, "dir_1_to_8_total": 5,
            "dir_8_to_8": 0.3, "dir_8_to_8_total": 5,
        },
        "ceiling_structural": 0.8,
        "ceiling_realized": 0.8,
        "ceiling_nonnull_realized": 0.85,
        "sa_meta": {
            "multi_run_count": 3,
            "multi_run_selected": 1,
            "multi_run_scores": [-3.0, -1.0, -2.0],
        },
    }
    assert saved_job_missing_metrics(good_ctts, ctts_l7) == []
    # B11: wrong selected index (not attaining max score) or null entry fails strict validation.
    bad_sel = {**good_ctts, "sa_meta": {
        "multi_run_count": 3, "multi_run_selected": 0, "multi_run_scores": [-3.0, -1.0, -2.0]
    }}
    assert "sa_meta.multi_run_scores" in saved_job_missing_metrics(bad_sel, ctts_l7)

    # B11: partial invalid triple [1, null, 2] retains valid subruns in cache and raises.
    cdir = tmp_path / "partial_cache"
    seq_out = [
        {"best_score": 1.0, "elapsed_seconds": 1.0, "mapping": {"T0000": "E"}},
        {"best_score": None, "elapsed_seconds": 1.0, "mapping": {"T0000": "E"}},
        {"best_score": 2.0, "elapsed_seconds": 1.0, "mapping": {"T0000": "T"}},
    ]
    idx_box = {"i": 0}

    def _emit_seq(cmd: tuple[str, ...]) -> object:
        out_p = Path(cmd[cmd.index("--out-json") + 1])
        out_p.write_text(json.dumps(seq_out[idx_box["i"]]), encoding="utf-8")
        idx_box["i"] += 1
        return None

    req: dict[str, object] = {
        "run_id": "t_partial",
        "solver": "ctts",
        "cipher_text": "T0000",
        "corpus_text": "the",
        "lang": "en",
        "runs": 3,
        "subrun_cache_dir": str(cdir),
    }
    with (
        patch("benchmarks.paper.external_solvers.sa_worker._run_checked", side_effect=_emit_seq),
        pytest.raises(RuntimeError, match="invalid/unscored"),
    ):
        run_sa_request(req)
    assert (cdir / "run_0.json").is_file() and (cdir / "run_2.json").is_file()
    assert not (cdir / "run_1.json").is_file()

    # B10: oracle-only local plan reports positive CPU and wall time with $0 Modal USD.
    oracles = [j for j in plan.jobs if is_cpu_only_em_job(j)][:3]
    est_o = estimate_plan(oracles, backend="local-cpu", max_workers=4)
    assert est_o.est_cpu_seconds > 0.0 and est_o.est_wall_seconds > 0.0 and est_o.est_usd == 0.0

    # B8: load_saved_job_records overlays updated plan display tags and Biglia has A2.
    biglia = next(j for j in plan.jobs if j.run_id == "p_neg_biglia")
    assert "A2" in biglia.tables
    a1_job = next(j for j in plan.jobs if j.run_id == "p_grid_a1_em_k101")
    jdir = tmp_path / "jobs"
    jdir.mkdir()
    (jdir / f"{a1_job.run_id}.json").write_text(
        json.dumps({**job_identity(plan, a1_job), "tables": ["T2_A", "E1"]}), encoding="utf-8"
    )
    loaded = load_saved_job_records(tmp_path, plan=plan)
    tbls = loaded[0].get("tables") if loaded else None
    assert len(loaded) == 1 and isinstance(tbls, list) and "A2" in tbls
    ren_ns = build_parser().parse_args(
        ["render", "--profile", "paper", "--groups", "germanc", "--require-complete"]
    )
    assert ren_ns.group == ["germanc"] and ren_ns.require_complete is True


def test_round3_audit_regressions(tmp_path: Path) -> None:
    """Round 3 audit: B1 exact hex, B5 strict null_precision, B8/B15/B16 render, B11 token check."""
    from attrs import evolve as dc_replace

    from benchmarks.paper.export import export_paper_artifacts
    from benchmarks.paper.export_specs import find_ceiling_violations
    from benchmarks.paper.job_dispatch import _control_cache_key  # pyright: ignore[reportPrivateUsage]

    # B1: near-integer null rates (0.2 vs 0.2+ulp) never collide in expanded cache keys.
    assert _control_cache_key("lampeter6", 101, 0.2) != _control_cache_key(
        "lampeter6", 101, 0.20000000000000004
    )

    # B5 & B16: reject non-null corrupt null_precision, count/share mismatch, and missing/violated
    # non-null ceilings.
    plan = build_paper_plan("paper", include_optional=("lampeter6-refcap",))
    ctts_l7 = next(j for j in plan.jobs if j.run_id == "p_hc_l7_n15_ctts_k101")
    base_ctts: dict[str, object] = {
        **job_identity(plan, ctts_l7),
        "wall_seconds": 900.0,
        "exact_all": 0.4,
        "exact_nonnull": 0.45,
        "null_precision": None,
        "null_recall": 0.0,
        "occurrence_counts": {"predicted_nulls": 0, "predicted_null_share": 0.0},
        "boundary_f1": 0.82,
        "directional": {
            "dir_8_to_1": 0.1, "dir_8_to_1_total": 5,
            "dir_1_to_8": 0.2, "dir_1_to_8_total": 5,
            "dir_8_to_8": 0.3, "dir_8_to_8_total": 5,
        },
        "ceiling_structural": 0.8,
        "ceiling_realized": 0.8,
        "ceiling_nonnull_realized": 0.85,
        "sa_meta": {
            "multi_run_count": 3,
            "multi_run_selected": 1,
            "multi_run_scores": [-3.0, -1.0, -2.0],
        },
    }
    assert saved_job_missing_metrics(base_ctts, ctts_l7) == []
    assert "null_precision" in saved_job_missing_metrics(
        {**base_ctts, "null_precision": "corrupt"}, ctts_l7
    )
    assert "null_precision" in saved_job_missing_metrics(
        {**base_ctts, "occurrence_counts": {"predicted_nulls": 0, "predicted_null_share": 0.1}},
        ctts_l7,
    )
    no_nn_ceil = {k: v for k, v in base_ctts.items() if k != "ceiling_nonnull_realized"}
    assert "ceiling_nonnull_realized" in saved_job_missing_metrics(no_nn_ceil, ctts_l7)
    assert find_ceiling_violations([no_nn_ceil])
    assert find_ceiling_violations([{**base_ctts, "exact_nonnull": 1.0}])

    # B11: CTTS mapping containing only an absent opaque token ID is rejected on fresh & cache.
    bad_tok_req: dict[str, object] = {
        "run_id": "t_absent_tok",
        "solver": "ctts",
        "cipher_text": "T0000 T0001",
        "corpus_text": "the and",
        "lang": "en",
        "runs": 1,
        "subrun_cache_dir": str(tmp_path / "absent_cache"),
    }

    def _emit_absent(cmd: tuple[str, ...]) -> object:
        Path(cmd[cmd.index("--out-json") + 1]).write_text(
            json.dumps({"best_score": -10.0, "elapsed_seconds": 1.0, "mapping": {"T9999": "E"}}),
            encoding="utf-8",
        )
        return None

    with (
        patch("benchmarks.paper.external_solvers.sa_worker._run_checked", side_effect=_emit_absent),
        pytest.raises(RuntimeError, match="invalid/unscored"),
    ):
        run_sa_request(bad_tok_req)
    assert not (tmp_path / "absent_cache" / "run_0.json").is_file()

    # B8 & B15: combined render (require_complete=False) rejects tampered saved records and
    # renders optional L6_ref18720 rows in E1 Markdown/LaTeX when present.
    a1 = next(j for j in plan.jobs if j.run_id == "p_grid_a1_em_k101")
    tamper_dir = tmp_path / "tamper"
    (tamper_dir / "jobs").mkdir(parents=True)
    (tamper_dir / "jobs" / f"{a1.run_id}.json").write_text(
        json.dumps(
            {**job_identity(plan, a1), "max_updates": 1, "wall_seconds": 1.0, "exact_occ": 0.9}
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Incompatible saved job"):
        export_paper_artifacts(tamper_dir, plan=plan, require_complete=False)

    ref_jobs = [j for j in plan.jobs if j.group == "lampeter6-refcap"]
    ref_dir = tmp_path / "refcap"
    (ref_dir / "jobs").mkdir(parents=True)
    for rj in ref_jobs:
        (ref_dir / "jobs" / f"{rj.run_id}.json").write_text(
            json.dumps({
                **job_identity(plan, rj),
                "wall_seconds": 10.0,
                "exact_all": 0.81,
                "exact_nonnull": 0.89,
                "null_precision": 0.77,
                "null_recall": 0.72,
                "directional": {
                    "dir_8_to_1": 0.8, "dir_8_to_1_total": 5,
                    "dir_1_to_8": None, "dir_1_to_8_total": 0,
                    "dir_8_to_8": None, "dir_8_to_8_total": 0,
                },
            }),
            encoding="utf-8",
        )
    exp = export_paper_artifacts(
        ref_dir, plan=dc_replace(plan, jobs=tuple(ref_jobs)), require_complete=True
    )
    assert "L6 (18.7k ref, true)" in exp.summary_md.read_text(encoding="utf-8")
    assert "L6 (18.7k ref, true)" in exp.latex_files["E1"].read_text(encoding="utf-8")

    # B5 live oracle directional check + B7 Acciaiuoli clerk & L7 true-cut exact_all.
    if resolve_lampeter_dir().is_dir():
        vplan = build_paper_plan("verify")
        kk_job = next(j for j in vplan.jobs if j.run_id == "p_hc_l7_n15_known_key_k101")
        blob = pack_resolved_job_bundle(vplan, kk_job, DatasetStore(vplan))
        payload = run_resolved_em_job(blob, device="cpu")
        assert saved_job_missing_metrics(payload, kk_job) == []
        dm = payload.get("directional")
        assert is_obj_dict(dm) and dm.get("dir_8_to_1") == pytest.approx(1.0)


def test_round4_b5_b8_b16_single_parse_group_and_ceilings(tmp_path: Path) -> None:
    """Round 4 audit: B5 zero-null precision, B8 single-parse + group, B16 ceilings everywhere."""
    from attrs import evolve as dc_replace

    from benchmarks.paper.cli import _collect_status_counts  # pyright: ignore[reportPrivateUsage]
    from benchmarks.paper.export import export_paper_artifacts
    from benchmarks.paper.job_payloads import verify_saved_job_matches

    plan = build_paper_plan("paper")
    # B5: zero predicted nulls must reject finite 1.0 and count/share disagreement.
    ctts_l7 = next(j for j in plan.jobs if j.run_id == "p_hc_l7_n15_ctts_k101")
    zero_ok: dict[str, object] = {
        **job_identity(plan, ctts_l7),
        "wall_seconds": 900.0,
        "exact_all": 0.4,
        "exact_nonnull": 0.45,
        "null_precision": None,
        "null_recall": 0.0,
        "occurrence_counts": {"predicted_nulls": 0, "predicted_null_share": 0.0},
        "boundary_f1": 0.82,
        "directional": {
            "dir_8_to_1": 0.1, "dir_8_to_1_total": 5,
            "dir_1_to_8": 0.2, "dir_1_to_8_total": 5,
            "dir_8_to_8": 0.3, "dir_8_to_8_total": 5,
        },
        "ceiling_structural": 0.8,
        "ceiling_realized": 0.8,
        "ceiling_nonnull_realized": 0.85,
        "sa_meta": {
            "multi_run_count": 3,
            "multi_run_selected": 1,
            "multi_run_scores": [-3.0, -1.0, -2.0],
        },
    }
    assert saved_job_missing_metrics(zero_ok, ctts_l7) == []
    assert "null_precision" in saved_job_missing_metrics(
        {**zero_ok, "null_precision": 1.0}, ctts_l7
    )
    assert "null_precision" in saved_job_missing_metrics(
        {
            **zero_ok,
            "null_precision": 1.0,
            "occurrence_counts": {"predicted_nulls": 0, "predicted_null_share": 0.3},
        },
        ctts_l7,
    )
    assert "null_precision" in saved_job_missing_metrics(
        {**zero_ok, "occurrence_counts": {"predicted_nulls": 5, "predicted_null_share": 0.05}},
        ctts_l7,
    )

    # B16: null-bearing L3/L5 CT2 require exact_nonnull; status/resume/render share ceiling checks.
    ct2_l3 = next(j for j in plan.jobs if j.run_id == "p_grid_a2_ct2_nulls_k101")
    l3_rec = {
        **job_identity(plan, ct2_l3),
        "wall_seconds": 10.0,
        "exact_all": 0.8,
        "ceiling_realized": 1.0,
        "ceiling_nonnull_realized": 1.0,
    }
    assert "exact_nonnull" in saved_job_missing_metrics(l3_rec, ct2_l3)

    ceil_dir = tmp_path / "ceil_chk"
    (ceil_dir / "jobs").mkdir(parents=True)
    bad_ceil = {**zero_ok, "exact_nonnull": 0.99}
    bad_path = ceil_dir / "jobs" / f"{ctts_l7.run_id}.json"
    bad_path.write_text(json.dumps(bad_ceil), encoding="utf-8")
    sub = dc_replace(plan, jobs=(ctts_l7,))
    stats, _ = _collect_status_counts(sub, ceil_dir)
    assert stats["hard-controls"]["incompatible"] == 1
    with pytest.raises(ValueError, match="ceiling violation"):
        verify_saved_job_matches(bad_path, sub, ctts_l7)
    with pytest.raises(RuntimeError, match="ceiling violation"):
        export_paper_artifacts(ceil_dir, plan=sub, require_complete=True)

    # B8: stale group rejected + single-parse eliminates TOCTOU between load and validate.
    a1 = next(j for j in plan.jobs if j.run_id == "p_grid_a1_em_k101")
    b8_dir = tmp_path / "b8_chk"
    (b8_dir / "jobs").mkdir(parents=True)
    a1_path = b8_dir / "jobs" / f"{a1.run_id}.json"
    a1_good = {**job_identity(plan, a1), "wall_seconds": 10.0, "exact_occ": 0.9859}
    a1_bad = {**a1_good, "group": "stale-group"}
    a1_path.write_text(json.dumps(a1_bad), encoding="utf-8")
    sub_a1 = dc_replace(plan, jobs=(a1,))
    with pytest.raises(RuntimeError, match="group"):
        export_paper_artifacts(b8_dir, plan=sub_a1, require_complete=False)

    # Single-parse check: even if file changes after first read, render rejects first-read payload.
    reads = {"n": 0}
    orig_read_text = Path.read_text

    def _swap_after_first(
        self: Path, encoding: str | None = None, errors: str | None = None
    ) -> str:
        if self == a1_path:
            reads["n"] += 1
            if reads["n"] == 1:
                return json.dumps({**a1_good, "max_updates": 1, "exact_occ": 0.1234})
        return orig_read_text(self, encoding=encoding, errors=errors)

    with (
        patch.object(Path, "read_text", _swap_after_first),
        pytest.raises(RuntimeError, match="max_updates"),
    ):
        export_paper_artifacts(b8_dir, plan=sub_a1, require_complete=False)
    assert reads["n"] == 1


def _mk_pilot_rec(
    plan: ReproPlan, j: RunJobSpec, sec: float, *, with_gpu: bool = True
) -> dict[str, object]:
    rec: dict[str, object] = {
        **job_identity(plan, j),
        "wall_seconds": sec,
        "exact_all": 0.80,
        "exact_nonnull": 0.88,
        "null_precision": 0.75,
        "null_recall": 0.70,
        "boundary_f1": 0.91,
        "directional": {
            "dir_8_to_1": 0.8, "dir_8_to_1_total": 5,
            "dir_1_to_8": 0.7, "dir_1_to_8_total": 5,
            "dir_8_to_8": 0.6, "dir_8_to_8_total": 5,
        },
    }
    if with_gpu:
        rec["worker_wall_seconds"] = sec
        rec["peak_cuda_memory_mb"] = 4200.0
        rec["peak_cuda_reserved_mb"] = 5100.0
    return rec


def _write_pilot_kk(
    plan: ReproPlan, kk_pilots: list[RunJobSpec], d: Path, *, score: float = 1.0
) -> None:
    for kj in kk_pilots:
        (d / "jobs" / f"{kj.run_id}.json").write_text(
            json.dumps(
                {
                    **job_identity(plan, kj),
                    "wall_seconds": 1.0,
                    "exact_all": score,
                    "exact_nonnull": score,
                    "null_precision": 1.0,
                    "null_recall": 1.0,
                    "boundary_f1": 1.0,
                    "directional": {
                        "dir_8_to_1": 1.0, "dir_8_to_1_total": 5,
                        "dir_1_to_8": 1.0, "dir_1_to_8_total": 5,
                        "dir_8_to_8": 1.0, "dir_8_to_8_total": 5,
                    },
                }
            ),
            encoding="utf-8",
        )


def test_round4_b9_check_pilot_receipts_and_budget_stop(tmp_path: Path) -> None:
    """Round 4/5 audit: B5 ratio, B9 H100 statistics, 100% known-key, wave cap, retry accounting."""
    from benchmarks.paper.cli import evaluate_tranche2_pilot, main

    plan = build_paper_plan("paper")
    hc400 = [j for j in plan.jobs if j.group == "hard-controls" and j.key_seed == 400]
    pilots = [j for j in hc400 if j.solver == "joint-em" and not is_cpu_only_em_job(j)]
    kk_pilots = [j for j in hc400 if is_cpu_only_em_job(j)]
    evals = [
        j
        for j in plan.jobs
        if j.group == "hard-controls"
        and j.key_seed != 400
        and j.solver == "joint-em"
        and not is_cpu_only_em_job(j)
    ]
    assert len(pilots) == 2 and len(kk_pilots) == 2 and len(evals) == 54

    # B5 positive count vs share ratio contradiction against predicted_total.
    ctts_l7 = next(j for j in plan.jobs if j.run_id == "p_hc_l7_n15_ctts_k101")
    bad_ratio: dict[str, object] = {
        **job_identity(plan, ctts_l7),
        "wall_seconds": 900.0,
        "exact_all": 0.4,
        "exact_nonnull": 0.45,
        "null_precision": 0.5,
        "null_recall": 0.5,
        "occurrence_counts": {
            "predicted_total": 573,
            "predicted_nulls": 172,
            "predicted_null_share": 86 / 573,
        },
        "boundary_f1": 0.82,
        "directional": {
            "dir_8_to_1": 0.1, "dir_8_to_1_total": 5,
            "dir_1_to_8": 0.2, "dir_1_to_8_total": 5,
            "dir_8_to_8": 0.3, "dir_8_to_8_total": 5,
        },
        "ceiling_structural": 0.8,
        "ceiling_realized": 0.8,
        "ceiling_nonnull_realized": 0.85,
        "sa_meta": {
            "multi_run_count": 3,
            "multi_run_selected": 1,
            "multi_run_scores": [-3.0, -1.0, -2.0],
        },
    }
    assert "null_precision" in saved_job_missing_metrics(bad_ratio, ctts_l7)

    # Reject missing H100 statistics (wall_seconds only) and failed known-key (score=0.0).
    for tag, with_gpu, kk_score in (("nogpu", False, 1.0), ("badkk", True, 0.0)):
        d = tmp_path / tag
        (d / "jobs").mkdir(parents=True)
        _write_pilot_kk(plan, kk_pilots, d, score=kk_score)
        for pj in pilots:
            (d / "jobs" / f"{pj.run_id}.json").write_text(
                json.dumps(_mk_pilot_rec(plan, pj, 180.0, with_gpu=with_gpu)), encoding="utf-8"
            )
        assert main(["check-pilot", "--out-dir", str(d), "--pre-pilot-usd", "0"]) == 1

    # Wave simulation stops on two 550s pilots (cannot complete all 54 fits under $35 cap).
    w550 = tmp_path / "w550"
    (w550 / "jobs").mkdir(parents=True)
    _write_pilot_kk(plan, kk_pilots, w550, score=1.0)
    for pj in pilots:
        (w550 / "jobs" / f"{pj.run_id}.json").write_text(
            json.dumps(_mk_pilot_rec(plan, pj, 550.0)), encoding="utf-8"
        )
    r550 = evaluate_tranche2_pilot(w550, pre_pilot_usd=0.0, allowance_usd=35.0, max_workers=9)
    assert not r550.within_allowance and r550.completed_in_sim < 54

    # Retry with 53/54 evals already done and $25 booked approves remaining 1 fit cleanly.
    for ej in evals[:-1]:
        (w550 / "jobs" / f"{ej.run_id}.json").write_text(
            json.dumps(_mk_pilot_rec(plan, ej, 200.0)), encoding="utf-8"
        )
    (w550 / "modal_last_report.json").write_text(
        json.dumps({"estimated_usd": 25.0}), encoding="utf-8"
    )
    retry_r = evaluate_tranche2_pilot(w550, pre_pilot_usd=0.0, allowance_usd=35.0, max_workers=9)
    assert retry_r.pending_eval_jobs == 1 and retry_r.within_allowance

    # Fast pilots (120s / 180s) pass with exact 1.5x timeout = 357s.
    ok_dir = tmp_path / "pilot_ok"
    (ok_dir / "jobs").mkdir(parents=True)
    _write_pilot_kk(plan, kk_pilots, ok_dir, score=1.0)
    (ok_dir / "jobs" / f"{pilots[0].run_id}.json").write_text(
        json.dumps(_mk_pilot_rec(plan, pilots[0], 120.0)), encoding="utf-8"
    )
    (ok_dir / "jobs" / f"{pilots[1].run_id}.json").write_text(
        json.dumps(_mk_pilot_rec(plan, pilots[1], 180.0)), encoding="utf-8"
    )
    ok_res = evaluate_tranche2_pilot(ok_dir, pre_pilot_usd=0.0, allowance_usd=35.0)
    assert ok_res.within_allowance and ok_res.eval_timeout_seconds == 357
    assert (
        main(
            [
                "check-pilot",
                "--out-dir",
                str(ok_dir),
                "--pre-pilot-usd",
                "0",
                "--print-timeout-only",
            ]
        )
        == 0
    )
