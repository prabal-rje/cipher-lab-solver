"""Property and behavior tests for the modular paper replication harness.

Covers event-level noise corruption, exact representability ceilings (Joint EM, CT2, CTTS,
Grade-B single-letter), extra corpus loaders (strided Leipzig Modern English, Goertz R4350,
shared-denominator witness DP), 13-group planning/filtering/overrides, external SA request
prep and shared grading, shuffle best/median gaps, Sforza pooling, and CLI/export contracts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from attrs import evolve as replace
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.paper.ceilings import (
    _max_weight_general,  # pyright: ignore[reportPrivateUsage]
    aligned_spans_from_offsets,
    compute_em_ceiling,
    compute_grade_b_single_letter_ceiling,
    compute_sa_ceiling,
    ct2_realized_capacities,
    ctts_letter_capacities,
    max_weight_capacity_assignment,
    surviving_original_spans,
)
from benchmarks.paper.cli import main as cli_main
from benchmarks.paper.controls import ControlDataset, SplitManifest
from benchmarks.paper.export import export_paper_artifacts
from benchmarks.paper.export_specs import aggregate_shuffle_target, build_paper_numbers
from benchmarks.paper.external_solvers.sa_worker import (
    build_ct2_worker_commands,
    build_ctts_worker_command,
)
from benchmarks.paper.extra_inputs import (
    compute_shared_witness_weights,
    load_english_modern_100k,
    load_goertz_r4350,
    parse_hidden_witness_counts,
)
from benchmarks.paper.historical import HistoricalDataset
from benchmarks.paper.job_dispatch import DatasetStore, job_bundle_key_and_payload
from benchmarks.paper.job_payloads import is_obj_dict, is_obj_list, saved_job_mismatches
from benchmarks.paper.metrics import OccurrenceSpan
from benchmarks.paper.noise import corrupt_control, grade_noisy_solution
from benchmarks.paper.paper_plan import (
    ALL_GROUPS,
    SelectionCriteria,
    apply_overrides,
    build_paper_plan,
    estimate_plan,
    parse_int_ranges,
    parse_noise_rates,
    resolve_figure_alias,
    resolve_table_alias,
    select_jobs,
)
from benchmarks.paper.replicate_modal import H100_USD_PER_SEC, _fit_wave_budget  # pyright: ignore[reportPrivateUsage]
from benchmarks.paper.sa_baselines import (
    SaJobPreparation,
    grade_sa_result,
    prepare_sa_job,
    translate_sa_mapping,
)
from benchmarks.paper.suite import Ct2Settings, CttsSettings, RunJobSpec

# === Synthetic fixture builders ===


def _synthetic_control(
    *, boundaries: str = "codes", null_rate: float = 0.0, n_events: int = 30
) -> ControlDataset:
    alphabet = "etainoshrd"
    codes = [f"c{i:02d}" for i in range(len(alphabet))]
    null_code = "z99"
    tr_spans: list[OccurrenceSpan] = []
    pos = 0
    for i in range(n_events):
        is_null = null_rate > 0.0 and (i % 5 == 4)
        code = null_code if is_null else codes[i % len(codes)]
        reading = "" if is_null else alphabet[i % len(alphabet)]
        tr_spans.append(OccurrenceSpan(0, pos, pos + len(code), code, reading))
        pos += len(code)
    bmode = "codes" if boundaries == "codes" else "hidden"
    joiner = " " if bmode == "codes" else ""
    text = joiner.join(s.code for s in tr_spans)
    raw_len = sum(len(s.code) for s in tr_spans)
    weights: dict[str, dict[str, float]] = {
        ch: {codes[idx]: 1.0} for idx, ch in enumerate(alphabet)
    }
    if null_rate > 0.0:
        weights[""] = {null_code: 1.0}
    return ControlDataset(
        name="synthetic_ctrl",
        language="en",
        boundaries=bmode,
        max_code_length=3,
        max_unit_length=1,
        reference_words=tuple(["the", "and", "eta", "in", "os", "hrd"] * 20),
        train_passages=(text,),
        val_passages=(text,),
        test_passages=(text,),
        train_gold=tuple(tr_spans),
        val_gold=tuple(tr_spans),
        test_gold=tuple(tr_spans),
        train_doc_lengths={0: raw_len},
        val_doc_lengths={0: raw_len},
        test_doc_lengths={0: raw_len},
        true_null_rate=null_rate,
        true_code_weights=weights,
        split_manifest=SplitManifest((), (), (), (), ()),
        realized_stats={"train_true_mean_length": 3.0},
    )


# === Noise corruption property and behavior tests ===


@settings(max_examples=25, deadline=None)
@given(
    r1=st.integers(min_value=0, max_value=25),
    delta=st.integers(min_value=0, max_value=25),
    seed=st.integers(min_value=0, max_value=500),
)
def test_noise_balanced_and_nested_property(r1: int, delta: int, seed: int) -> None:
    """Higher noise rates strictly nest lower-rate anchors and balance sub/del/ins within 1."""
    ds = _synthetic_control(boundaries="codes", null_rate=0.2, n_events=30)
    r2 = r1 + delta
    b1 = corrupt_control(ds, noise_rate_pct=r1, noise_seed=seed)
    b2 = corrupt_control(ds, noise_rate_pct=r2, noise_seed=seed)

    assert b1.test_original_total == len(ds.test_gold)
    assert b2.test_original_total == len(ds.test_gold)

    # Nesting: every deleted original index at r1 remains absent at r2.
    surv1 = {m.original_index for m in b1.test_meta if m.original_index is not None}
    surv2 = {m.original_index for m in b2.test_meta if m.original_index is not None}
    assert surv2.issubset(surv1)

    # Balanced sub/del/ins counts (within 1 of each other).
    n_sub = sum(1 for m in b2.test_meta if m.slip_kind == "substitute")
    n_ins = sum(1 for m in b2.test_meta if m.slip_kind == "insert")
    n_del = len(ds.test_gold) - len(surv2)
    assert max(n_sub, n_ins, n_del) - min(n_sub, n_ins, n_del) <= 1


def test_noise_zero_is_identity_and_oracle_scores_intact_100pct() -> None:
    """At 0% noise, stream is unchanged; at >0%, oracle key scores 100% on intact events."""
    ds = _synthetic_control(boundaries="hidden", null_rate=0.2, n_events=30)
    b0 = corrupt_control(ds, noise_rate_pct=0, noise_seed=17)
    assert b0.noisy.test_passages == ds.test_passages
    assert b0.noisy.test_gold == ds.test_gold

    b30 = corrupt_control(ds, noise_rate_pct=30, noise_seed=17)
    clean_map = {sp.code: sp.reading for sp in ds.test_gold}
    oracle_preds = [
        OccurrenceSpan(sp.document, sp.start, sp.end, sp.code, clean_map[sp.code])
        for sp in b30.noisy.test_gold
    ]
    report = grade_noisy_solution(
        b30,
        oracle_preds,
        frozen_train_map=clean_map,
        boundary_applicable=True,
    )
    assert report.occurrence.exact_intact_accuracy == pytest.approx(1.0)
    assert report.occurrence.exact_original_accuracy < 1.0
    assert report.boundary.f1 == pytest.approx(1.0)


# === Exact representability ceiling property and unit tests ===


@settings(max_examples=25, deadline=None)
@given(
    counts=st.lists(st.integers(min_value=1, max_value=20), min_size=1, max_size=12),
    cap_e=st.integers(min_value=0, max_value=6),
    cap_t=st.integers(min_value=0, max_value=6),
)
def test_greedy_matches_min_cost_flow_on_monosemous(
    counts: list[int], cap_e: int, cap_t: int
) -> None:
    """Greedy monosemous solver agrees exactly with general SPFA min-cost max-flow."""
    weights: dict[str, dict[str, int]] = {}
    for idx, w in enumerate(counts):
        letter = "e" if idx % 2 == 0 else "t"
        weights[f"c{idx}"] = {letter: w}
    caps = {"e": cap_e, "t": cap_t}
    assert max_weight_capacity_assignment(weights, caps) == _max_weight_general(weights, caps)


def test_ctts_capacities_and_ceilings() -> None:
    """CTTS profile 7 has 130 slots, profile 4 has 73 slots, vowels ranked first."""
    ref = ["abcdefghijklmnopqrstuvwxyz", "eeeeeeeeee", "tttttttt", "zzzzz"]
    caps7 = ctts_letter_capacities(ref, max_homophones=7)
    caps4 = ctts_letter_capacities(ref, max_homophones=4)
    assert sum(caps7.values()) == 130
    assert sum(caps4.values()) == 73
    for v in "aeiouv":
        assert caps7[v] >= 6

    # CT2 realized capacities
    ct2_caps = ct2_realized_capacities("EEEAT##", use_nulls=True)
    assert ct2_caps == {"e": 3, "a": 1, "t": 1, "": 2}

    # EM and SA ceilings with aligned spans and surviving originals
    spans = [
        OccurrenceSpan(0, 0, 2, "ab", "e"),
        OccurrenceSpan(0, 2, 4, "cd", "th"),
        OccurrenceSpan(0, 4, 6, "zz", ""),
    ]
    em_c = compute_em_ceiling(
        spans,
        admitted_codes=["ab", "cd", "zz"],
        admitted_units=["e", "th", ""],
        allow_nulls=True,
        aligned_spans=aligned_spans_from_offsets([[(0, 2), (2, 4)]]),
    )
    assert em_c.structural_ceiling == pytest.approx(2.0 / 3.0)
    assert em_c.realized_ceiling == pytest.approx(2.0 / 3.0)
    assert em_c.aligned_span_share == pytest.approx(2.0 / 3.0)

    sa_c = compute_sa_ceiling(
        spans,
        alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        train_vocab=["ab", "cd", "zz"],
        allow_nulls=False,
        structural_caps=caps7,
    )
    assert sa_c.realized_ceiling == pytest.approx(1.0 / 3.0)
    assert compute_grade_b_single_letter_ceiling(
        {"1": "a", "2": "che", "3": ""}, {"1": 6, "2": 2, "3": 2}, allow_nulls=True
    ) == pytest.approx(0.8)


# === Extra input loaders and shared witness weights ===


def test_strided_modern_english_avoids_alphabetical_bias(tmp_path: Path) -> None:
    """Striding across alphabetically sorted sentences yields balanced A-Z words."""
    lines: list[str] = []
    letters = "abcdefghijklmnopqrstuvwxyz"
    for idx in range(2600):
        ch = letters[idx // 100]
        lines.append(f"{idx + 1}\t{ch}word {ch}other test")
    src = tmp_path / "eng_wikipedia_2016_1M-sentences.txt"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    words = load_english_modern_100k(path=src, max_words=150, stride=50)
    assert len(words) == 150
    initials = {w[0] for w in words}
    assert len(initials) >= 15


def test_goertz_loader_synthetic_and_shared_witness_dp(tmp_path: Path) -> None:
    """Goertz parser keeps ASCII digit runs only; shared witness DP is deterministic."""
    sample = tmp_path / "R4350.txt"
    sample.write_text(
        "# header\n12 34 56 A 78 90\n[cleartext] hello\n12 34 ? 56 78\n90 12\n",
        encoding="utf-8",
    )
    ds = load_goertz_r4350(path=sample)
    assert ds.boundaries == "codes"
    assert ds.realized_stats["total_tokens"] == 11
    assert ds.realized_stats["distinct_signs"] == 5

    # Hidden witness-only DP count check + leftmost-match tie rule
    counts = parse_hidden_witness_counts(["123412"], ["12", "34", "1"])
    assert counts == {"12": 2, "34": 1}
    assert parse_hidden_witness_counts(["abc"], ["ab", "bc"]) == {"ab": 1}

    hist = HistoricalDataset(
        name="demo",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=2,
        max_unit_length=2,
        train_passages=("123412",),
        val_passages=("12",),
        eval_passages=("12",),
        symbol_table={"1": "1", "2": "2", "3": "3", "4": "4"},
        witness_key={"12": "a", "34": "che", "1": "b"},
        witness_plain_text=None,
        source_paths=(),
        realized_stats={},
    )
    assert compute_shared_witness_weights(hist) == {"12": 2, "34": 1, "1": 0}


def test_goertz_live_corpus_exact_counts() -> None:
    """If local Goertz R4350 is mounted, verify exact 809 tokens / 175 types (N/V = 4.623)."""
    from benchmarks.paper.data_paths import resolve_goertz_r4350_file

    live = resolve_goertz_r4350_file()
    if not live.is_file():
        pytest.skip("Local Goertz R4350 file not present")
    ds = load_goertz_r4350(path=live)
    assert ds.realized_stats["total_tokens"] == 809
    assert ds.realized_stats["distinct_signs"] == 175
    assert ds.realized_stats["tokens_per_type"] == pytest.approx(4.623, abs=0.002)


# === 13-group plan, selectors, overrides, and cost estimation ===


def test_plan_groups_aliases_selectors_and_overrides() -> None:
    """Both paper and verify plans cover all 13 groups with unique run_ids and clean selectors."""
    for prof in ("verify", "paper"):
        plan = build_paper_plan(prof)
        assert {j.group for j in plan.jobs} == set(ALL_GROUPS)
        assert len({j.run_id for j in plan.jobs}) == len(plan.jobs)

    assert resolve_table_alias("grade-a") == "T2_A"
    assert resolve_table_alias("sa-sensitivity") == "E3"
    assert resolve_table_alias("table-e3") == "E3"
    assert resolve_table_alias("table-e1") == "E1"
    assert resolve_table_alias("controlled-ablation") == "E1"
    assert resolve_figure_alias("noise-robustness") == "FigE1"
    assert resolve_figure_alias("figure-e1") == "FigE1"
    assert resolve_figure_alias("shuffle-null") == "FigE2"
    assert resolve_figure_alias("figure-e2") == "FigE2"
    assert sorted(parse_int_ranges(["101..103", "201"])) == [101, 102, 103, 201]
    assert sorted(parse_noise_rates(["0.15", "0..10/5"])) == [0, 5, 10, 15]

    vplan = build_paper_plan("verify")
    sel = select_jobs(
        vplan,
        SelectionCriteria(
            groups=("noise",),
            ciphers=("A1",),
            solvers=("ct2",),
            noise_rates=frozenset({15}),
        ),
    )
    assert len(sel) == 1 and sel[0].run_id == "p_noise_a1_ct2_n15_k101"

    shuf_sel = select_jobs(
        vplan, SelectionCriteria(groups=("historical-c",), ciphers=("cosimo*",))
    )
    ov = apply_overrides(shuf_sel, starts=32, max_updates=40, shuffles=1)
    assert len(ov) == 2  # intact + replicate 0 only
    assert all(j.starts == 32 and j.max_updates == 40 for j in ov)

    with pytest.raises(ValueError, match="Unknown group"):
        select_jobs(vplan, SelectionCriteria(groups=("not-a-group",)))
    with pytest.raises(ValueError, match="Unknown table"):
        resolve_table_alias("T99")

    est = estimate_plan(vplan.jobs, backend="modal", max_workers=4)
    assert est.total_jobs == len(vplan.jobs)
    assert 0.0 < est.est_usd < 3.0


# === SA worker commands, opaque IDs, capacity guard, and shared grading ===


def test_sa_worker_commands_and_shared_grading() -> None:
    """SA commands carry --null-max/--key-dist/--out-json; grading obeys ceiling invariant."""
    b_cmd, s_cmd = build_ct2_worker_commands(
        {
            "lang": "de",
            "ngram_order": 5,
            "steps": 5000,
            "restarts": 4,
            "use_nulls": True,
            "null_max": 26,
            "key_dist": "uniform",
            "homophonicity": 2,
        },
        cipher_path=Path("/tmp/c.txt"),
        corpus_path=Path("/tmp/r.txt"),
        stats_dir=Path("/tmp/st"),
        out_json=Path("/tmp/o.json"),
    )
    assert "--null-max" in s_cmd and "26" in s_cmd and "--use-nulls" in s_cmd
    assert b_cmd[:2] == ("ct2-hsa", "build-ngrams")

    ctts_cmd = build_ctts_worker_command(
        {"ngram_order": 5, "max_homophones": 7, "seconds": 10},
        cipher_path=Path("/tmp/c.txt"),
        corpus_path=Path("/tmp/r.txt"),
        out_key=Path("/tmp/k.txt"),
        out_json=Path("/tmp/o.json"),
    )
    assert "--out-json" in ctts_cmd

    assert translate_sa_mapping(
        {"mapping": {"T0000": "E", "T0001": "#", "T0002": "?"}},
        {"T0000": "a|b", "T0001": "c#d", "T0002": "e-f"},
    ) == {"a|b": "e", "c#d": "", "e-f": "?"}

    # Grade synthetic CT2 output through grade_sa_result
    ds = _synthetic_control(boundaries="codes", null_rate=0.2, n_events=30)
    plan = build_paper_plan("verify")
    job = RunJobSpec(
        run_id="test_ct2_synth",
        section="sec5_grade_a",
        regime="lampeter_a2",
        arm="ct2_nulls_on",
        key_seed=101,
        search_seed=11,
        boundaries="codes",
        null_rate=0.2,
        starts=1,
        max_code_length=3,
        max_unit_length=1,
        group="lampeter-grid",
        cell="A2",
        tables=("T1",),
        solver="ct2",
        sa=Ct2Settings(steps=100, restarts=1, use_nulls=True, null_max=2),
        single_letter=True,
    )
    uniq = sorted({sp.code for sp in ds.train_gold})
    tok_to_id = {c: f"T{i:04d}" for i, c in enumerate(uniq)}
    id_to_tok = {v: k for k, v in tok_to_id.items()}
    gold_map = {sp.code: sp.reading for sp in ds.train_gold}
    raw_map = {
        oid: ("#" if gold_map[tok] == "" else gold_map[tok].upper())
        for oid, tok in id_to_tok.items()
    }
    key_str = "".join(raw_map[f"T{i:04d}"] for i in range(len(uniq)))
    prep = SaJobPreparation(
        job=job,
        request={},
        token_to_id=tok_to_id,
        id_to_token=id_to_tok,
        reference_words=ds.reference_words,
        effective_boundaries="codes",
        train_passages_used=ds.train_passages,
        val_passages_used=ds.val_passages,
        eval_passages_used=ds.test_passages,
        test_token_offsets=None,
        segmenter_vocab_size=None,
        segmenter_max_width=None,
        control_ds=ds,
    )
    payload = grade_sa_result(
        prep,
        {"mapping": raw_map, "key_string": key_str, "elapsed_seconds": 1.2},
        plan,
    )
    assert payload["exact_all"] == pytest.approx(1.0)
    assert payload["exact_nonnull"] == pytest.approx(1.0)
    assert payload["ceiling_realized"] == pytest.approx(1.0)

    # Verify CTTS capacity guard rejects oversized vocabularies before dispatch
    big_toks = " ".join(f"X{i:03d}" for i in range(80))
    big_ds = replace(
        ds,
        train_passages=(big_toks,),
        val_passages=(big_toks,),
        test_passages=(big_toks,),
    )
    big_job = replace(
        job,
        run_id="test_ctts_overcap",
        solver="ctts",
        sa=CttsSettings(max_homophones=4, seconds=2),
    )
    store = DatasetStore(
        plan,
        preloaded={
            "controls": {
                f"lampeter_a2:k101:n{0.2.hex()}:sl1:bcodes:tc0:evplan:rc0": big_ds,
            }
        },
    )
    with pytest.raises(ValueError, match="assignable slots"):
        prepare_sa_job(big_job, plan, store)

    # Empty SA mapping or missing CT2 key_string must fail loudly instead of logging 0%
    with pytest.raises(RuntimeError, match="no usable key"):
        grade_sa_result(prep, {"mapping": {}, "key_string": ""}, plan)
    with pytest.raises(RuntimeError, match="missing a nonempty winning key_string"):
        grade_sa_result(prep, {"mapping": raw_map, "key_string": ""}, plan)


# === Shuffle aggregation, Sforza pooling, exporter, and CLI checks ===


def test_shuffle_gaps_sforza_pooling_export_and_cli(tmp_path: Path) -> None:
    """Best-shuffle <= median-shuffle gap, pooled Sforza CER, strict JSON, and CLI routing."""
    intact = {
        "run_id": "p_histc_cosimo_1538_intact",
        "cell": "cosimo_1538",
        "boundaries": "hidden",
        "val_scorable": True,
        "val_bits_per_position": -1.2,
        "cons_nonempty": 14,
    }
    reps = [
        {
            "run_id": "p_histc_cosimo_1538_shuf_00",
            "cell": "cosimo_1538",
            "replicate": 0,
            "val_scorable": True,
            "val_bits_per_position": -1.5,
            "cons_nonempty": 0,
        },
        {
            "run_id": "p_histc_cosimo_1538_shuf_01",
            "cell": "cosimo_1538",
            "replicate": 1,
            "val_scorable": False,
            "val_bits_per_position": None,
            "cons_nonempty": 0,
        },
    ]
    sh_row = aggregate_shuffle_target("cosimo_1538", intact, reps)
    assert sh_row["gap_over_best_bpg"] == pytest.approx(0.3)
    assert sh_row["gap_over_median_bpg"] == pytest.approx(0.3)
    # 1 unscorable replicate counted conservatively as >= real: (1 + 1) / (1 + 2) = 2/3
    assert sh_row["monte_carlo_p"] == pytest.approx(2.0 / 3.0, abs=1e-4)

    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    sample_records = [
        intact,
        *reps,
        {
            "run_id": "p_histb_sforza_r5488_em",
            "group": "historical-b",
            "regime": "sforza_r5488",
            "solver": "joint-em",
            "arm": "grade_b",
            "tables": ["T2_B"],
            "boundaries": "codes",
            "effective_max_unit_length": 4,
            "witness_cer_orth": 0.10,
            "witness_cer_orth_edit_errors": 10,
            "witness_cer_gold_chars": 100,
        },
        {
            "run_id": "p_histb_sforza_r5579_em",
            "group": "historical-b",
            "regime": "sforza_r5579",
            "solver": "joint-em",
            "arm": "grade_b",
            "tables": ["T2_B"],
            "boundaries": "codes",
            "effective_max_unit_length": 4,
            "witness_cer_orth": 0.30,
            "witness_cer_orth_edit_errors": 90,
            "witness_cer_gold_chars": 300,
        },
        {
            "run_id": "p_neg_biglia",
            "group": "negative-controls",
            "regime": "biglia",
            "cell": "biglia",
            "arm": "neg_polyphony",
            "tables": ["E2"],
            "boundaries": "hidden",
            "lm_order": 6,
            "key_type_orth": None,
            "cons_nonempty": 0,
            "val_bits_per_position": -2.1,
            "learned_null_frac": 0.0,
        },
    ]
    for rec in sample_records:
        (jobs_dir / f"{rec['run_id']}.json").write_text(json.dumps(rec), encoding="utf-8")

    nums = build_paper_numbers(sample_records)
    tabs = nums["tables"]
    assert is_obj_dict(tabs)
    t2_rows = tabs["T2_B"]
    assert is_obj_list(t2_rows)
    assert not any(
        is_obj_dict(r)
        and r.get("cipher") in ("sforza_r5488", "sforza_r5579", "sforza_1470s_pooled", "bazin")
        for r in t2_rows
    )
    e2_obj = tabs["E2"]
    assert is_obj_dict(e2_obj)
    given_rows = e2_obj["given_boundary_archival"]
    assert is_obj_list(given_rows)
    pooled = [r for r in given_rows if is_obj_dict(r) and r.get("cipher") == "sforza_1470s_pooled"]
    assert len(pooled) == 1
    assert pooled[0]["witness_cer_orth"] == pytest.approx(100.0 / 400.0)

    exp = export_paper_artifacts(tmp_path)
    assert exp.numbers_json.is_file()
    assert "n/a" in exp.summary_md.read_text(encoding="utf-8")
    assert len(exp.ceiling_violations) == 0

    # CLI smoke: list, plan, dry-run, and backend routing rejection
    assert cli_main(["list", "--profile", "verify"]) == 0
    assert cli_main(["plan", "--profile", "verify", "--group", "classic-kp"]) == 0
    assert (
        cli_main(
            [
                "run",
                "--profile",
                "verify",
                "--group",
                "classic-kp",
                "--backend",
                "modal-h100",
                "--dry-run",
                "--out-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    with pytest.raises(ValueError, match="only runs Joint-EM"):
        cli_main(
            [
                "run",
                "--profile",
                "verify",
                "--group",
                "germanc",
                "--solver",
                "ct2",
                "--backend",
                "modal-h100",
                "--dry-run",
                "--out-dir",
                str(tmp_path),
            ]
        )
    # Check surviving_original_spans directly
    assert len(surviving_original_spans([], None)) == 0


def test_review_regression_guards(tmp_path: Path) -> None:
    """Regression tests for budget capping, strict mismatch checks, T1 scoping, and bundles."""
    # 1. Hard budget wave fitting refuses tiny or non-finite budgets
    assert _fit_wave_budget(
        4, max_workers=4, job_timeout=3600, min_job_seconds=20,
        rate_per_sec=H100_USD_PER_SEC, remaining_usd=0.01,
    ) == (0, 0)
    assert _fit_wave_budget(
        4, max_workers=4, job_timeout=3600, min_job_seconds=20,
        rate_per_sec=H100_USD_PER_SEC, remaining_usd=float("nan"),
    ) == (0, 0)
    wn, wto = _fit_wave_budget(
        4, max_workers=4, job_timeout=3600, min_job_seconds=20,
        rate_per_sec=H100_USD_PER_SEC, remaining_usd=0.20,
    )
    assert wn >= 1 and wn * wto * H100_USD_PER_SEC <= 0.20 + 1e-9

    # 2. saved_job_mismatches rejects empty JSON and regularization drift
    plan = build_paper_plan("verify")
    job = plan.jobs[0]
    empty_p = tmp_path / "empty.json"
    empty_p.write_text("{}", encoding="utf-8")
    assert len(saved_job_mismatches(empty_p, plan, job)) > 0

    # 3. apply_overrides rejects --shuffles exceeding planned replicates
    shuf_jobs = select_jobs(plan, SelectionCriteria(groups=("historical-c",)))
    with pytest.raises(ValueError, match="exceeds planned replicates"):
        apply_overrides(shuf_jobs, shuffles=5)

    # 4. Table 1 excludes modular jobs not tagged T1 (e.g., E6-only or scatter)
    nums = build_paper_numbers(
        [
            {
                "run_id": "p_fig5a_scatter_b4_order6_k101",
                "section": "sec5_grade_a",
                "group": "search-diagnostic",
                "cell": "B4",
                "solver": "joint-em",
                "arm": "scatter_order6",
                "tables": [],
                "figures": ["Fig5a"],
                "exact_occ": 0.9,
            }
        ]
    )
    tabs = nums["tables"]
    assert is_obj_dict(tabs)
    t2_a = tabs["T2_A"]
    assert is_obj_list(t2_a) and len(t2_a) == 0

    # 5. Legacy control bundle key hits DatasetStore cache cleanly
    ds = _synthetic_control(boundaries="codes", n_events=10)
    leg_job = RunJobSpec(
        run_id="leg_germanc",
        section="sec5_grade_a",
        regime="germanc_homophonic",
        arm="joint_em",
        key_seed=201,
        search_seed=11,
        boundaries="codes",
        null_rate=0.0,
        starts=4,
    )
    store = DatasetStore(plan, preloaded={"controls": {"germanc_homophonic:k201": ds}})
    assert store.control_for_job(leg_job) is ds
    _, b_payload = job_bundle_key_and_payload(leg_job, store)
    ctrls = b_payload["controls"]
    assert is_obj_dict(ctrls) and "germanc_homophonic:k201" in ctrls


def test_modal_single_worker_pool_and_max_workers_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Modal dispatch hydrates with_options ONCE across multiple waves and caps workers at 9."""
    import benchmarks.paper.replicate_modal as rmod

    calls: list[dict[str, object]] = []

    class _FakeCall:
        def __init__(self, payload: dict[str, object]) -> None:
            self._payload = payload

        def get(self, timeout: float | None = None, *, index: int = 0) -> dict[str, object]:
            _ = (timeout, index)
            return self._payload

        def cancel(self, terminate_containers: bool = False) -> None:
            _ = terminate_containers

    class _FakeWorker:
        def with_options(self, **kwargs: object) -> _FakeWorker:
            calls.append(dict(kwargs))
            return self

        def spawn(self, *row: object) -> _FakeCall:
            if len(row) == 2:
                rid = str(row[0])
                return _FakeCall(
                    {
                        "run_id": rid,
                        "payload": {"run_id": rid},
                        "worker_wall_seconds": 1.0,
                        "estimated_usd": 0.001,
                    }
                )
            req = row[0]
            assert is_obj_dict(req)
            rid = str(req["run_id"])
            return _FakeCall(
                {
                    "run_id": rid,
                    "raw_output": {"mapping": {}},
                    "worker_wall_seconds": 1.0,
                    "estimated_usd": 0.001,
                }
            )

    fake = _FakeWorker()
    monkeypatch.setattr(rmod, "run_em_job", fake)
    ledger: list[dict[str, object]] = []
    # 5 EM items with max_workers=2 forces 3 waves; with budget headroom, with_options runs ONCE.
    em_items = [(f"em_{i}", b"x") for i in range(5)]
    _, _, done_em, stopped = rmod._dispatch_em_waves(  # pyright: ignore[reportPrivateUsage]
        em_items,
        jobs_dir=tmp_path / "jobs",
        max_workers=2,
        job_timeout=600,
        max_usd=10.0,
        cum_usd=0.0,
        ledger_entries=ledger,
    )
    assert done_em == 5 and not stopped
    assert len(calls) == 1
    assert calls[0]["max_containers"] == 2
    assert calls[0]["timeout"] == 600
    assert calls[0]["scaledown_window"] == 5
    assert calls[0]["retries"] == 0

    # Under a tight budget cap ($1.50, timeout=180s), wave_n shrinks FIRST on ONE warm pool
    # without calling with_options again until even 1 job at current_timeout exceeds budget.
    calls.clear()
    _, _, done_warm, stopped_warm = rmod._dispatch_em_waves(  # pyright: ignore[reportPrivateUsage]
        em_items,
        jobs_dir=tmp_path / "jobs",
        max_workers=4,
        job_timeout=180,
        max_usd=1.50,
        cum_usd=0.0,
        ledger_entries=ledger,
    )
    assert done_warm == 5 and not stopped_warm
    assert len(calls) == 1
    assert calls[0]["timeout"] == 180

    # Only when remaining USD falls below 1 job at current_timeout does the pool rebind to 1 worker.
    calls.clear()
    _, _, done_tight, stopped_tight = rmod._dispatch_em_waves(  # pyright: ignore[reportPrivateUsage]
        em_items,
        jobs_dir=tmp_path / "jobs",
        max_workers=2,
        job_timeout=600,
        max_usd=0.853,
        cum_usd=0.0,
        ledger_entries=ledger,
    )
    assert done_tight == 5 and not stopped_tight
    assert len(calls) >= 2
    assert calls[0]["max_containers"] == 1
    assert int(str(calls[-1]["timeout"])) < int(str(calls[0]["timeout"]))

    calls.clear()
    # 10 SA items with max_workers=1 (wave cap = 4) forces 3 waves; with headroom, ONE with_options.
    sa_items: list[dict[str, object]] = [{"run_id": f"sa_{i}"} for i in range(10)]
    _, _, done_sa, stopped_sa = rmod._dispatch_sa_waves(  # pyright: ignore[reportPrivateUsage]
        sa_items,
        solver_tag="ct2",
        worker_fn=fake,  # type: ignore[arg-type]
        sa_raw_dir=tmp_path / "sa_raw",
        batch_id="batch1",
        max_workers=1,
        job_timeout=600,
        max_usd=10.0,
        cum_usd=0.0,
        ledger_entries=ledger,
    )
    assert done_sa == 10 and not stopped_sa
    assert len(calls) == 1
    assert calls[0]["max_containers"] == 1
    assert calls[0]["timeout"] == 600
    assert calls[0]["scaledown_window"] == 5

    # CLI enforces 1 <= max_workers <= 9
    with pytest.raises(ValueError, match=r"1\.\.9"):
        cli_main(
            [
                "run",
                "--profile",
                "verify",
                "--group",
                "classic-kp",
                "--backend",
                "modal-h100",
                "--max-workers",
                "10",
                "--max-usd",
                "1.0",
                "--out-dir",
                str(tmp_path),
            ]
        )


def test_mdl_default_across_paper_and_verify_plans(tmp_path: Path) -> None:
    """Every headline job in paper/verify uses mean_length_policy='mdl'; cache rejects mixing."""
    from benchmarks.paper.job_payloads import (
        cipher_cfg_for_job,
        job_identity,
        mean_length_for_job,
        mean_length_policy_for_job,
        mean_length_source,
        saved_job_mismatches,
    )

    ds = _synthetic_control()
    fixed_arms_allowed = {
        "pr1_off",
        "eff_fixed_oracle_L",
    }
    for prof in ("paper", "verify"):
        plan = build_paper_plan(prof)
        em_jobs = [j for j in plan.jobs if j.solver == "joint-em"]
        assert em_jobs
        for job in em_jobs:
            pol = mean_length_policy_for_job(job)
            ml = mean_length_for_job(job, ds)
            cfg = cipher_cfg_for_job(job, plan, "cpu", mean_length=ml)
            assert cfg.mean_length_policy == pol
            ident = job_identity(plan, job)
            assert ident["mean_length_policy"] == pol
            if pol == "fixed":
                assert job.arm in fixed_arms_allowed, f"Unexpected fixed policy on {job.run_id}"
                if job.regularization == "none":
                    assert job.constrain_mean_length is False
            else:
                assert pol == "mdl"
                assert ml is None and cfg.mean_length is None
                if job.boundaries == "hidden":
                    expected_src = "known_key_oracle" if job.arm == "known_key" else "mdl"
                    assert mean_length_source(job, None, "hidden") == expected_src
        # Fig 5a scatter jobs must use MDL (never fixed oracle).
        for order in (6, 2):
            rid = f"p_fig5a_scatter_b4_order{order}_k101"
            sc_job = next(j for j in plan.jobs if j.run_id == rid)
            assert sc_job.mean_length_mode == "auto"
            assert mean_length_policy_for_job(sc_job) == "mdl"

    # Saved job identity rejects mixing 'fixed' JSON with an 'mdl' plan job.
    vplan = build_paper_plan("verify")
    b4_job = next(j for j in vplan.jobs if j.run_id == "p_grid_b4_em_k101")
    jpath = tmp_path / "p_grid_b4_em_k101.json"
    stale_ident = {**job_identity(vplan, b4_job), "mean_length_policy": "fixed"}
    jpath.write_text(json.dumps(stale_ident), encoding="utf-8")
    mismatches = saved_job_mismatches(jpath, vplan, b4_job)
    assert any("mean_length_policy" in m for m in mismatches)


def test_mdl_segment_then_solve_and_fig5a_diagnostic_objective_parity() -> None:
    """MDL works on hidden EM, pre-segmented codes baselines, known-key diag, and Fig 5a."""
    from benchmarks.paper.baselines import (
        evaluate_cohort_starts,
        run_joint_solver,
        run_known_key_em_diagnostic,
        run_segment_then_solve,
        train_unigram_segmenter,
    )
    from cipher_methods.fast_gpu.sdk import CipherConfig

    ref = ("ab ba ab ab ba ab ba ab ab ba " * 8).split()
    tr_seq = [
        ("1", "a"),
        ("2", "b"),
        ("zz", ""),
        ("01", "a"),
        ("02", "b"),
        ("1", "a"),
        ("2", "b"),
        ("01", "a"),
        ("zz", ""),
        ("02", "b"),
        ("1", "a"),
        ("2", "b"),
    ]
    va_seq = [("1", "a"), ("zz", ""), ("02", "b"), ("01", "a"), ("2", "b")]
    te_seq = [("01", "a"), ("zz", ""), ("02", "b"), ("1", "a"), ("2", "b")]

    def _pack(seq: list[tuple[str, str]]) -> tuple[str, tuple[OccurrenceSpan, ...]]:
        pos = 0
        spans: list[OccurrenceSpan] = []
        for code, unit in seq:
            spans.append(OccurrenceSpan(0, pos, pos + len(code), code, unit))
            pos += len(code)
        return "".join(c for c, _ in seq), tuple(spans)

    tr_ct, tr_gold = _pack(tr_seq)
    va_ct, va_gold = _pack(va_seq)
    te_ct, te_gold = _pack(te_seq)
    ds = ControlDataset(
        name="tiny_mdl_parity",
        language="toy",
        boundaries="hidden",
        max_code_length=2,
        max_unit_length=1,
        reference_words=tuple(ref),
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(te_ct)},
        true_null_rate=2.0 / 12.0,
        true_code_weights={
            "a": {"1": 0.5, "01": 0.5},
            "b": {"2": 0.5, "02": 0.5},
            "": {"zz": 1.0},
        },
        split_manifest=SplitManifest(("ref",), (), ("tr",), ("va",), ("te",)),
        realized_stats={"train_true_mean_length": len(tr_ct) / float(len(tr_gold))},
    )
    cfg = CipherConfig(
        max_code_length=2,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=3,
        lm_max_states=64,
        starts=3,
        max_updates=60,
        mode="exact",
        regularization="pr1",
        mean_length_policy="mdl",
        mean_length=None,
        allow_nulls=True,
        device="cpu",
        seed=5,
    )
    joint = run_joint_solver(ds, cfg, arm_name="joint_em")
    assert joint.solution is not None and joint.effective_config is not None
    sol = joint.solution
    assert sol.mean_length_policy == "mdl"
    assert sol.constrain_mean_length is False
    assert all(s.lam == 0.0 for s in sol.summaries)

    # Pre-segmented Segment-then-EM accepts mean_length_policy='mdl' cleanly on codes cuts.
    seg = train_unigram_segmenter(ds.train_passages, vocab_size=12, max_width=2)
    seg_res = run_segment_then_solve(ds, seg, cfg, arm_name="seg_unigram")
    assert seg_res.solution is not None
    assert seg_res.solution.mean_length_policy == "mdl"
    assert seg_res.mean_length == pytest.approx(1.0)

    # Known-key EM diagnostic and Fig 5a scatter profile the exact same MDL objective.
    diag = run_known_key_em_diagnostic(
        ds,
        joint.effective_config,
        codes=sol.codes,
        mean_length=joint.mean_length,
        expected_units=sol.units,
    )
    assert diag.gold_before.feasible is True
    assert diag.gold_before.profile_status == "converged"
    assert diag.gold_before.profiled_train_objective is not None

    sc = evaluate_cohort_starts(
        ds,
        joint.effective_config,
        sol,
        mean_length=joint.mean_length,
        max_starts=3,
    )
    assert sc.gold_before.profile_status == "converged"
    assert sc.gold_before.profiled_train_objective == pytest.approx(
        diag.gold_before.profiled_train_objective, abs=1e-4
    )
    for pt, summ in zip(sc.points, sol.summaries, strict=True):
        assert pt.profile_status == "converged"
        assert pt.x_bits_per_glyph is not None
        if summ.status == "stationary" and pt.profiled_train_objective is not None:
            assert pt.profiled_train_objective == pytest.approx(summ.objective, abs=1e-3)


def _fake_solution_with_summaries(
    summaries: tuple[object, ...],
    val_scores: tuple[float, ...],
    *,
    best_start: int = 0,
    mean_length_policy: str = "mdl",
) -> object:
    import torch

    from cipher_methods.fast_gpu.optimizer import StartSummary
    from cipher_methods.fast_gpu.sdk import CipherSolution

    typed_summs = tuple(s for s in summaries if isinstance(s, StartSummary))
    n = len(typed_summs)
    th = torch.full((n, 2, 2), 0.5, dtype=torch.float64)
    return CipherSolution(
        decoded_text="ab",
        decoded_runs=("ab",),
        paths=((("1", "a"),),),
        best_start=best_start,
        val_score=val_scores[best_start],
        train_objective=typed_summs[best_start].objective,
        hills=(),
        summaries=typed_summs,
        theta=th[best_start],
        all_theta=th,
        codes=("1", "2"),
        units=("a", "b"),
        device="cpu",
        mean_length=1.5,
        wall_seconds=0.1,
        warnings=(),
        val_paths=((("1", "a"),),),
        homophonic_warmstart_used=False,
        val_scores=val_scores,
        val_scorable=True,
        val_reused_train=False,
        constrain_mean_length=False,
        null_fraction=0.0,
        fit_wall_seconds=0.1,
        train_paths=((("1", "a"),),),
        val_oov_tokens=0,
        eval_oov_tokens=0,
        val_oov_types=0,
        eval_oov_types=0,
        selection_informative=True,
        max_code_length=2,
        max_unit_length=1,
        mean_length_policy="mdl" if mean_length_policy == "mdl" else "fixed",
    )


def test_mdl_stratified_replay_spans_full_slope_grid() -> None:
    """Active MDL sub-budget replay spans [-0.5, 4.5] evenly; non-MDL preserves i.i.d."""
    from benchmarks.paper.job_payloads import prefix_and_replay_summary
    from benchmarks.paper.replay import (
        StartRecord,
        build_stratified_replay_curve,
        stratified_start_indices,
    )
    from cipher_methods.fast_gpu.optimizer import StartSummary
    from cipher_methods.fast_gpu.sdk import CipherSolution

    r_total = 1_000
    idxs = stratified_start_indices(r_total, 100)
    assert len(idxs) == 100 and len(set(idxs)) == 100
    assert idxs[0] == 0 and idxs[-1] == r_total - 1
    gammas = [-0.5 + 5.0 * i / float(r_total - 1) for i in idxs]
    assert gammas[0] == pytest.approx(-0.5)
    assert gammas[-1] == pytest.approx(4.5)
    assert sum(gammas) / len(gammas) == pytest.approx(2.0, abs=0.02)
    step_gaps = [gammas[i + 1] - gammas[i] for i in range(len(gammas) - 1)]
    assert max(step_gaps) <= 0.06 and min(step_gaps) >= 0.04

    summs = tuple(
        StartSummary(
            index=i,
            status="stationary",
            updates=10,
            stable_updates=3,
            objective=-100.0 + 0.01 * i,
            lam=0.0,
            pieces=10.0,
            kkt_gap=1e-7,
            dual_gap=1e-7,
            held_residual=0.0,
            map_residual=1e-7,
            objective_change=1e-8,
            zero_face_escapes=0,
        )
        for i in range(r_total)
    )
    vscores = tuple(-50.0 + 0.01 * i for i in range(r_total))
    sol_obj = _fake_solution_with_summaries(summs, vscores, best_start=r_total - 1)
    assert isinstance(sol_obj, CipherSolution)

    graded_mdl: list[int] = []

    def _grade_mdl(idx: int) -> dict[str, float | None]:
        graded_mdl.append(idx)
        return {"primary": float(idx) / float(r_total - 1)}

    pr_mdl = prefix_and_replay_summary(
        sol_obj,
        100,
        grade_start=_grade_mdl,
        grade_all_for_replay=True,
        mdl_active=True,
    )
    assert pr_mdl is not None
    assert pr_mdl["replay_sampling_mode"] == "mdl_stratified_slope_grid"
    assert pr_mdl["replay_pool_size"] == 100
    pool_idx = pr_mdl["replay_pool_indices"]
    assert is_obj_list(pool_idx) and pool_idx == list(idxs)
    assert min(graded_mdl) == 0 and max(graded_mdl) == r_total - 1

    # Non-MDL preserves i.i.d. hypergeometric replay over first 100 starts.
    pr_iid = prefix_and_replay_summary(
        sol_obj,
        100,
        grade_start=lambda idx: {"primary": float(idx) / float(r_total)},
        grade_all_for_replay=True,
        mdl_active=False,
    )
    assert pr_iid is not None
    assert pr_iid["replay_sampling_mode"] == "iid_hypergeometric"
    assert pr_iid["replay_pool_indices"] == list(range(100))

    # Stratified curve probability conservation across mixed eligible/failed starts.
    recs = [
        StartRecord(
            i,
            "numerical_failure" if i % 4 == 3 else "stationary",
            -float(i),
            -float(i),
            1.0 if i == 0 else 0.2,
        )
        for i in range(12)
    ]
    curve = build_stratified_replay_curve(recs, selector="validation", budgets=(1, 3, 6, 12))
    assert len(curve.points) == 4
    assert curve.points[-1].expected_metric_given_valid == pytest.approx(1.0)
    assert curve.points[-1].all_failed_prob == pytest.approx(0.0)


def test_numerical_failure_status_counted_and_excluded() -> None:
    """Optimizer 'numerical_failure' status is counted and excluded from grading/replay/scatter."""
    import torch

    from benchmarks.paper.baselines import evaluate_cohort_starts
    from benchmarks.paper.job_payloads import (
        convergence_summary,
        prefix_and_replay_summary,
    )
    from cipher_methods.fast_gpu.optimizer import StartSummary
    from cipher_methods.fast_gpu.sdk import CipherConfig, CipherSolution

    summs = (
        StartSummary(0, "stationary", 10, 3, -20.0, 0.0, 5.0, 1e-7, 1e-7, 0.0, 1e-7, 1e-8, 0),
        StartSummary(1, "numerical_failure", 2, 0, 999.0, 0.0, 5.0, 1.0, 1.0, 0.0, 1.0, None, 0),
        StartSummary(2, "support_lost", 1, 0, -999.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, None, 0),
        StartSummary(3, "capped", 10, 0, -25.0, 0.0, 5.0, 1e-3, 1e-3, 0.0, 1e-3, 1e-4, 0),
    )
    sol_obj = _fake_solution_with_summaries(summs, (-5.0, 999.0, -999.0, -6.0), best_start=0)
    assert isinstance(sol_obj, CipherSolution)

    conv = convergence_summary(sol_obj)
    assert conv is not None
    assert conv["numerical_failure_starts"] == 1
    assert conv["support_lost_starts"] == 1
    assert conv["other_failed_starts"] == 0
    assert conv["valid_starts"] == 2

    graded_seen: list[int] = []
    pr = prefix_and_replay_summary(
        sol_obj,
        4,
        grade_start=lambda idx: (graded_seen.append(idx) or {"primary": 0.8 if idx == 0 else 0.1}),
        grade_all_for_replay=True,
        mdl_active=False,
    )
    assert pr is not None
    assert 1 not in graded_seen and 2 not in graded_seen
    assert pr["prefix_best_start"] == 0

    # Scatter profiling also excludes numerical_failure cleanly.
    from benchmarks.paper.baselines import (
        _build_reference_lm,  # pyright: ignore[reportPrivateUsage]
    )

    ds = _synthetic_control()
    cfg = CipherConfig(
        max_code_length=ds.max_code_length,
        max_unit_length=ds.max_unit_length,
        plain_units_per_length=0,
        boundaries="codes",
        lm_order=2,
        lm_max_states=32,
        allow_nulls=False,
        device="cpu",
    )
    lm_sc = _build_reference_lm(ds, cfg)
    codes = tuple(sorted({tok for p in ds.train_passages for tok in p.split()}))
    units = tuple(lm_sc.units)
    th = torch.full((4, len(codes), len(units)), 1.0 / len(codes), dtype=torch.float64)
    sol_sc = replace(sol_obj, codes=codes, units=units, theta=th[0], all_theta=th)
    sc = evaluate_cohort_starts(ds, cfg, sol_sc, mean_length=1.0, max_starts=4)
    assert sc.points[1].status == "numerical_failure"
    assert sc.points[1].profile_status == "failed"
    assert sc.points[1].x_bits_per_glyph is None


def test_unconstrained_diagnostic_profile_ignores_stale_init_lam() -> None:
    """Scalar and batched unconstrained diagnostic profiles ignore nonzero init_lam."""
    import numpy as np
    import torch

    from benchmarks.paper.baselines import (
        _build_reference_lm,  # pyright: ignore[reportPrivateUsage]
        _profiled_fixed_key_batch,  # pyright: ignore[reportPrivateUsage]
        _profiled_fixed_key_objective,  # pyright: ignore[reportPrivateUsage]
    )
    from cipher_methods.fast_gpu.sdk import CipherConfig

    ref = ("ab ba ab ba ab ba ab ba " * 6).split()
    ct = "12012012"
    spans = (
        OccurrenceSpan(0, 0, 1, "1", "a"),
        OccurrenceSpan(0, 1, 2, "2", "b"),
        OccurrenceSpan(0, 2, 4, "01", "a"),
        OccurrenceSpan(0, 4, 5, "2", "b"),
        OccurrenceSpan(0, 5, 7, "01", "a"),
        OccurrenceSpan(0, 7, 8, "2", "b"),
    )
    ds = ControlDataset(
        name="tiny_lam_leak",
        language="toy",
        boundaries="hidden",
        max_code_length=2,
        max_unit_length=1,
        reference_words=tuple(ref),
        train_passages=(ct,),
        val_passages=(ct,),
        test_passages=(ct,),
        train_gold=spans,
        val_gold=spans,
        test_gold=spans,
        train_doc_lengths={0: len(ct)},
        val_doc_lengths={0: len(ct)},
        test_doc_lengths={0: len(ct)},
        true_null_rate=0.0,
        true_code_weights={"a": {"1": 0.5, "01": 0.5}, "b": {"2": 1.0}},
        split_manifest=SplitManifest(("ref",), (), ("tr",), ("va",), ("te",)),
        realized_stats={"train_true_mean_length": len(ct) / float(len(spans))},
    )
    cfg = CipherConfig(
        max_code_length=2,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=2,
        lm_max_states=32,
        regularization="pr1",
        mean_length_policy="mdl",
        allow_nulls=False,
        device="cpu",
    )
    lm = _build_reference_lm(ds, cfg)
    cids = {"0": 0, "1": 1, "2": 2, "01": 3}
    th = np.full((len(cids), len(lm.units)), 1.0 / len(cids), dtype=np.float64)

    p0 = _profiled_fixed_key_objective(
        lm, ds, cids, th, 0.0, 1.5, cfg, init_lam=torch.tensor([0.0], dtype=torch.float64)
    )
    p25 = _profiled_fixed_key_objective(
        lm, ds, cids, th, 0.0, 1.5, cfg, init_lam=torch.tensor([2.5], dtype=torch.float64)
    )
    assert p0.status == "converged" and p25.status == "converged"
    assert p0.objective == pytest.approx(p25.objective, abs=1e-12)
    assert p0.pieces == pytest.approx(p25.pieces, abs=1e-12)

    b0 = _profiled_fixed_key_batch(lm, ds, cids, [th], [0.0], 1.5, cfg, init_lams=[0.0])[0]
    b25 = _profiled_fixed_key_batch(lm, ds, cids, [th], [0.0], 1.5, cfg, init_lams=[2.5])[0]
    assert b0.status == "converged" and b25.status == "converged"
    assert b0.objective == pytest.approx(b25.objective, abs=1e-12)
    assert b0.objective == pytest.approx(p0.objective, abs=1e-12)


def test_diag_mdl_setup_matches_sdk_on_fixed_count_words_and_none_cap() -> None:
    """_diag_mdl_setup matches sdk.py on 1-pos hidden, variable words, and max_updates=None."""
    import torch

    from benchmarks.paper.baselines import (
        _diag_mdl_setup,  # pyright: ignore[reportPrivateUsage]
        lattice_has_variable_counts,
    )
    from cipher_methods.fast_gpu.sdk import CipherConfig, build_runs, solve_cipher

    ref = ("ab ba ab ba " * 8).split()
    one_span = (OccurrenceSpan(0, 0, 1, "x", "a"),)
    ds_one = ControlDataset(
        name="one_pos_hidden",
        language="toy",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=1,
        reference_words=tuple(ref),
        train_passages=("x",),
        val_passages=("x",),
        test_passages=("x",),
        train_gold=one_span,
        val_gold=one_span,
        test_gold=one_span,
        train_doc_lengths={0: 1},
        val_doc_lengths={0: 1},
        test_doc_lengths={0: 1},
        true_null_rate=0.0,
        true_code_weights={"a": {"x": 1.0}},
        split_manifest=SplitManifest(("ref",), (), ("tr",), ("va",), ("te",)),
        realized_stats={"train_true_mean_length": 1.0},
    )
    cfg_mdl = CipherConfig(
        max_code_length=4,
        max_unit_length=1,
        plain_units_per_length=0,
        boundaries="hidden",
        lm_order=2,
        lm_max_states=32,
        starts=2,
        max_updates=4,
        regularization="pr1",
        mean_length_policy="mdl",
        allow_nulls=False,
        device="cpu",
    )
    sol_one = solve_cipher("x", ref, val_ciphertext="x", config=cfg_mdl)
    cids = {c: i for i, c in enumerate(sol_one.codes)}
    tr_runs = build_runs(["x"], cids, max_code_length=4, boundaries="hidden")
    eff_c, cs, used_mdl, eff_upd = _diag_mdl_setup(
        tr_runs, ds_one, cids, len(sol_one.units), cfg_mdl, torch.device("cpu")
    )
    assert sol_one.constrain_mean_length is False
    assert eff_c is False and cs is None and used_mdl is False and eff_upd == 4
    assert not lattice_has_variable_counts(
        ["x"], sol_one.codes, max_code_length=4, boundaries="hidden"
    )

    # Variable-count hidden with max_updates=None gets SDK's 200-update MDL default cap.
    ds_var = replace(ds_one, train_passages=("xy",), train_doc_lengths={0: 2})
    cids_var = {"x": 0, "y": 1, "xy": 2}
    runs_var = build_runs(["xy"], cids_var, max_code_length=4, boundaries="hidden")
    cfg_none = replace(cfg_mdl, max_updates=None)
    eff_c2, cs2, used_mdl2, eff_upd2 = _diag_mdl_setup(
        runs_var, ds_var, cids_var, 2, cfg_none, torch.device("cpu")
    )
    assert eff_c2 is False and cs2 is not None and used_mdl2 is True and eff_upd2 == 200

    # Fixed-policy 'words' with variable counts retains constrain_mean_length=True.
    ds_words = replace(ds_var, boundaries="words", train_passages=("xy xy",))
    runs_w = build_runs(["xy xy"], cids_var, max_code_length=4, boundaries="words")
    cfg_w = replace(
        cfg_mdl, boundaries="words", mean_length_policy="fixed", constrain_mean_length=True
    )
    eff_cw, csw, used_w, _ = _diag_mdl_setup(
        runs_w, ds_words, cids_var, 2, cfg_w, torch.device("cpu")
    )
    assert eff_cw is True and csw is None and used_w is False


def test_saved_metadata_fig5a_precision_and_config_hygiene(tmp_path: Path) -> None:
    """Verify length metadata, Fig 5a, fit status and zero-face escape."""
    import inspect
    import math

    from benchmarks.paper.baselines import run_known_key_em_diagnostic
    from benchmarks.paper.export_specs import build_fig5a_series
    from benchmarks.paper.job_payloads import (
        diag_payload,
        job_identity,
        mean_length_source,
        saved_job_mismatches,
    )
    from cipher_methods.fast_gpu.sdk import CipherConfig

    # 1. CipherConfig keeps 0.5.0 positional fields first (mean_length_policy follows them).
    params = list(inspect.signature(CipherConfig).parameters.keys())
    assert params.index("mean_length_policy") == params.index("plain_units_by_length") + 1
    assert CipherConfig().mean_length_policy == "fixed"
    cfg_src = inspect.getsource(CipherConfig)
    assert cfg_src.count("mean_length_policy: MeanLengthPolicy =") == 1

    # 2. zero_face_escape is enforced in job_identity and saved_job_mismatches.
    plan = build_paper_plan("verify")
    b4 = next(j for j in plan.jobs if j.run_id == "p_grid_b4_em_k101")
    ident = job_identity(plan, b4)
    assert ident["zero_face_escape"] is True
    jp = tmp_path / "b4_sq.json"
    jp.write_text(json.dumps({**ident, "zero_face_escape": False}), encoding="utf-8")
    assert any("zero_face_escape" in m for m in saved_job_mismatches(jp, plan, b4))

    # 3. mean_length_source distinguishes known_key_oracle, fixed_count_fallback, and mdl.
    kk = replace(b4, arm="known_key")
    assert mean_length_source(kk, None, "hidden") == "known_key_oracle"
    assert mean_length_source(b4, None, "hidden", mdl_active=False) == "fixed_count_fallback"
    assert mean_length_source(b4, None, "hidden", mdl_active=True) == "mdl"

    # 4. Fig 5a seeded diag computes centered delta_bits_per_glyph before rounding & keeps status.
    ref = ("ab ba ab ab ba ab ba ab ab ba " * 8).split()
    ct = "12zz01021201zz0212"
    spans = (
        OccurrenceSpan(0, 0, 1, "1", "a"),
        OccurrenceSpan(0, 1, 2, "2", "b"),
        OccurrenceSpan(0, 2, 4, "zz", ""),
        OccurrenceSpan(0, 4, 6, "01", "a"),
        OccurrenceSpan(0, 6, 8, "02", "b"),
        OccurrenceSpan(0, 8, 9, "1", "a"),
        OccurrenceSpan(0, 9, 10, "2", "b"),
        OccurrenceSpan(0, 10, 12, "01", "a"),
        OccurrenceSpan(0, 12, 14, "zz", ""),
        OccurrenceSpan(0, 14, 16, "02", "b"),
        OccurrenceSpan(0, 16, 17, "1", "a"),
        OccurrenceSpan(0, 17, 18, "2", "b"),
    )
    ds = ControlDataset(
        name="tiny_fig5a_diag",
        language="toy",
        boundaries="hidden",
        max_code_length=2,
        max_unit_length=1,
        reference_words=tuple(ref),
        train_passages=(ct,),
        val_passages=(ct,),
        test_passages=(ct,),
        train_gold=spans,
        val_gold=spans,
        test_gold=spans,
        train_doc_lengths={0: len(ct)},
        val_doc_lengths={0: len(ct)},
        test_doc_lengths={0: len(ct)},
        true_null_rate=2.0 / 12.0,
        true_code_weights={"a": {"1": 0.5, "01": 0.5}, "b": {"2": 0.5, "02": 0.5}, "": {"zz": 1.0}},
        split_manifest=SplitManifest(("ref",), (), ("tr",), ("va",), ("te",)),
        realized_stats={"train_true_mean_length": len(ct) / float(len(spans))},
    )
    cfg = CipherConfig(
        max_code_length=2,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=3,
        lm_max_states=64,
        max_updates=12,
        regularization="pr1",
        mean_length_policy="mdl",
        allow_nulls=True,
        device="cpu",
        seed=5,
    )
    codes = sorted({ct[i : i + w] for w in (1, 2) for i in range(len(ct) - w + 1)})
    diag = run_known_key_em_diagnostic(ds, cfg, codes=codes, mean_length=1.5)
    djob = next(j for j in plan.jobs if j.run_id == "p_diag_b4_order6_auto_k101")
    pay = diag_payload(djob, diag, 0.5, plan)
    assert pay["mdl_active"] is True
    assert pay["mean_length_source"] == "mdl"
    assert pay["effective_constrain_mean_length"] is False
    assert pay["realized_mean_length"] == pytest.approx(
        round(diag.gold_after.realized_mean_length or 0.0, 4)
    )
    pts = pay["points"]
    assert is_obj_list(pts) and len(pts) == 4
    gold_full = diag.gold_before.profiled_train_objective
    assert gold_full is not None
    denom = float(len(ct)) * math.log(2.0)
    for row, pt_obj in zip(
        pts,
        (diag.gold_before, diag.gold_after, diag.perturbed_before, diag.perturbed_after),
        strict=True,
    ):
        assert is_obj_dict(row)
        assert row["fit_status"] == pt_obj.status
        assert row["profile_status"] == pt_obj.profile_status
        assert row["realized_mean_length"] is not None
        if pt_obj.profiled_train_objective is not None:
            expected_x = round((pt_obj.profiled_train_objective - gold_full) / denom, 5)
            assert row["delta_bits_per_glyph"] == pytest.approx(expected_x)
            assert row["x_bits_per_glyph"] == pytest.approx(expected_x)

    fig_rows = build_fig5a_series([pay])
    assert len(fig_rows) == 4
    allowed_st = ("initial", "stationary", "capped", "uncertified")
    assert all(r["fit_status"] in allowed_st for r in fig_rows)
    assert fig_rows[0]["delta_bits_per_glyph"] == pytest.approx(0.0)


def _tiny_hidden_mdl_control() -> ControlDataset:
    ref = ("ab ba ab ab ba ab ba ab ab ba " * 8).split()
    tr_seq = [
        ("1", "a"),
        ("2", "b"),
        ("zz", ""),
        ("01", "a"),
        ("02", "b"),
        ("1", "a"),
        ("2", "b"),
        ("01", "a"),
        ("zz", ""),
        ("02", "b"),
        ("1", "a"),
        ("2", "b"),
    ]
    va_seq = [("1", "a"), ("zz", ""), ("02", "b"), ("01", "a"), ("2", "b")]

    def _pack(seq: list[tuple[str, str]]) -> tuple[str, tuple[OccurrenceSpan, ...]]:
        pos = 0
        spans: list[OccurrenceSpan] = []
        for code, unit in seq:
            spans.append(OccurrenceSpan(0, pos, pos + len(code), code, unit))
            pos += len(code)
        return "".join(c for c, _ in seq), tuple(spans)

    tr_ct, tr_gold = _pack(tr_seq)
    va_ct, va_gold = _pack(va_seq)
    return ControlDataset(
        name="tiny_hidden_ablation_ctrl",
        language="toy",
        boundaries="hidden",
        max_code_length=2,
        max_unit_length=1,
        reference_words=tuple(ref),
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(va_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=va_gold,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(va_ct)},
        true_null_rate=2.0 / 12.0,
        true_code_weights={"a": {"1": 0.5, "01": 0.5}, "b": {"2": 0.5, "02": 0.5}, "": {"zz": 1.0}},
        split_manifest=SplitManifest(("ref",), (), ("tr",), ("va",), ("te",)),
        realized_stats={"train_true_mean_length": len(tr_ct) / float(len(tr_gold))},
    )


def test_t1_t2_t3_t4_ablation_toggles_and_statistics(tmp_path: Path) -> None:
    """Verify T1 start_kind, T2 mdl_length_scale, T3 zero_face_escape, T4 multi-wave statistics."""
    import math

    import torch

    from benchmarks.paper.baselines import run_joint_solver
    from benchmarks.paper.job_payloads import (
        baseline_payload,
        cipher_cfg_for_job,
        convergence_summary,
        job_identity,
        saved_job_mismatches,
    )
    from cipher_methods.fast_gpu.hills import build_mdl_code_sigma
    from cipher_methods.fast_gpu.sdk import CipherConfig, solve_cipher

    ds = _tiny_hidden_mdl_control()
    plan = build_paper_plan("verify")
    base_cfg = CipherConfig(
        max_code_length=2,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=3,
        lm_max_states=64,
        starts=4,
        wave_size=2,
        max_updates=12,
        mode="exact",
        regularization="pr1",
        mean_length_policy="mdl",
        allow_nulls=True,
        device="cpu",
        seed=7,
    )

    # T1: explicit dirichlet overrides MDL default; replay switches to iid_hypergeometric.
    res_flat = run_joint_solver(ds, replace(base_cfg, start_kind="dirichlet"), arm_name="flat_dir")
    assert res_flat.solution is not None
    assert res_flat.solution.start_kind_used == "dirichlet"
    assert res_flat.mdl_active is True
    flat_job = next(j for j in plan.jobs if j.run_id == "p_abl_b4_flat_dir_k101")
    pay_flat = baseline_payload(flat_job, res_flat, plan, dataset=ds)
    assert pay_flat["start_kind_used"] == "dirichlet"
    pr_flat = pay_flat["prefix_replay"]
    assert is_obj_dict(pr_flat) and pr_flat["replay_sampling_mode"] == "iid_hypergeometric"

    # T1: width_stratified works cleanly on regularization="none" (pr1_off) & fixed policy.
    res_nopr1 = run_joint_solver(
        ds,
        replace(
            base_cfg,
            regularization="none",
            mean_length_policy="fixed",
            constrain_mean_length=False,
            start_kind="width_stratified",
        ),
        arm_name="pr1_off",
    )
    assert res_nopr1.solution is not None
    assert res_nopr1.solution.start_kind_used == "width_stratified"
    assert res_nopr1.solution.e_steps > 0
    nopr1_job = next(j for j in plan.jobs if j.run_id == "p_abl_b4_pr1_off_k101")
    pay_nopr1 = baseline_payload(nopr1_job, res_nopr1, plan, dataset=ds)
    pr_nopr1 = pay_nopr1["prefix_replay"]
    assert is_obj_dict(pr_nopr1) and pr_nopr1["replay_sampling_mode"] == "mdl_stratified_slope_grid"

    # T2: mdl_length_scale=0.0 gives width-blind uniform ln|U| on active MDL (lam=0).
    res_scalar = run_joint_solver(
        ds,
        replace(base_cfg, mdl_length_scale=0.0, start_kind="width_stratified"),
        arm_name="scalar_pr1_stratified",
    )
    assert res_scalar.solution is not None
    assert res_scalar.mdl_active is True
    assert all(s.lam == 0.0 for s in res_scalar.solution.summaries)
    sig0 = build_mdl_code_sigma(
        res_scalar.solution.codes, list(ds.train_passages), len(res_scalar.solution.units),
        variant="width_entropy", length_scale=0.0,
    )
    sig1 = build_mdl_code_sigma(
        res_scalar.solution.codes, list(ds.train_passages), len(res_scalar.solution.units),
        variant="width_entropy", length_scale=1.0,
    )
    assert torch.allclose(sig0, torch.full_like(sig0, math.log(len(res_scalar.solution.units))))
    assert bool((sig1 > sig0).any().item())

    # T3 + T4: zero_face_escape=False flows through job -> config; multi-wave statistics persists.
    no_esc_job = next(j for j in plan.jobs if j.run_id == "p_abl_b4_eff_no_escape_k101")
    no_esc_cfg = cipher_cfg_for_job(no_esc_job, plan, "cpu")
    assert no_esc_cfg.zero_face_escape is False
    res_fixed = run_joint_solver(
        ds,
        replace(
            base_cfg,
            mean_length_policy="fixed",
            mean_length=1.5,
            start_kind="width_stratified",
            zero_face_escape=False,
        ),
        arm_name="eff_fixed_oracle_L",
    )
    assert res_fixed.solution is not None
    sol_f = res_fixed.solution
    assert sol_f.start_kind_used == "width_stratified"
    assert sol_f.e_steps > 0 and sol_f.scalar_probes > 0
    assert all(s.zero_face_escapes == 0 for s in sol_f.summaries)
    conv = convergence_summary(sol_f)
    assert conv is not None
    assert conv["e_steps"] == sol_f.e_steps
    assert conv["scalar_probes"] == sol_f.scalar_probes
    assert conv["total_forward_passes"] == sol_f.e_steps + sol_f.scalar_probes
    assert conv["total_updates"] == sum(s.updates for s in sol_f.summaries)
    assert conv["median_updates"] is not None and conv["mean_updates"] is not None
    assert conv["total_zero_face_escapes"] == 0

    # Validation rejects negative mdl_length_scale and pr1_inner_steps < 1.
    with pytest.raises(ValueError, match="mdl_length_scale"):
        solve_cipher(
            ds.train_passages, ds.reference_words, config=replace(base_cfg, mdl_length_scale=-0.1)
        )
    with pytest.raises(ValueError, match="pr1_inner_steps"):
        solve_cipher(
            ds.train_passages, ds.reference_words, config=replace(base_cfg, pr1_inner_steps=0)
        )

    # Strict job identity rejects stale start_kind, mdl_length_scale, escape, pr1_inner_steps.
    full_job = next(j for j in plan.jobs if j.run_id == "p_grid_b4_em_k101")
    ident = job_identity(plan, full_job)
    for field, stale_val in (
        ("start_kind", "dirichlet"),
        ("mdl_length_scale", 0.0),
        ("zero_face_escape", False),
        ("pr1_inner_steps", 5),
    ):
        jp = tmp_path / f"stale_{field}.json"
        jp.write_text(json.dumps({**ident, field: stale_val}), encoding="utf-8")
        assert any(field in m for m in saved_job_mismatches(jp, plan, full_job))


def test_t5_pr1_inner_steps_parity_and_dual_tightening() -> None:
    """pr1_inner_steps=1 matches default; pr1_inner_steps=5 adds E-steps and tightens dual gap."""
    import torch

    from cipher_methods.fast_gpu.engine import e_step, pr1_step, prepare_ngram
    from cipher_methods.fast_gpu.hills import (
        build_mdl_code_sigma,
        generate_width_stratified_starts,
    )
    from cipher_methods.fast_gpu.ngram import build_ngram_lm
    from cipher_methods.fast_gpu.optimizer import FastFitConfig, fit_cohort
    from cipher_methods.fast_gpu.sdk import build_runs

    ds = _tiny_hidden_mdl_control()
    tr = ds.train_passages[0]
    codes = tuple(sorted({tr[i : i + w] for w in (1, 2) for i in range(len(tr) - w + 1)}))
    code_ids = {c: i for i, c in enumerate(codes)}
    units = ("a", "b")
    seqs = [tuple(ch for ch in w if ch in units) for w in ds.reference_words]
    lm = build_ngram_lm([s for s in seqs if s], units, order=3, max_states=64, null_prior=0.05)
    runs = build_runs(ds.train_passages, code_ids, max_code_length=2, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    starts = generate_width_stratified_starts([len(c) for c in codes], len(lm.units), 3, seed=5)
    code_sigma = build_mdl_code_sigma(
        codes, ds.train_passages, len(lm.units), variant="width_entropy"
    )

    cfg_def = FastFitConfig(
        mean_length=1.5,
        max_updates=4,
        mode="exact",
        regularization="pr1",

        zero_face_escape=False,
        constrain_mean_length=False,
        seed=5,
    )
    cfg_1 = replace(cfg_def, pr1_inner_steps=1)
    cfg_5 = replace(cfg_def, pr1_inner_steps=5)
    res_def = fit_cohort(prep, starts.clone(), cfg_def, code_sigma=code_sigma)
    res_1 = fit_cohort(prep, starts.clone(), cfg_1, code_sigma=code_sigma)
    res_5 = fit_cohort(prep, starts.clone(), cfg_5, code_sigma=code_sigma)

    # Default and explicit pr1_inner_steps=1 are strictly bit-identical.
    assert torch.equal(res_def.theta, res_1.theta)
    assert res_def.tilt is not None and res_1.tilt is not None
    assert torch.equal(res_def.tilt, res_1.tilt)
    assert torch.equal(res_def.lam, res_1.lam)
    assert res_def.e_steps == res_1.e_steps
    assert res_def.scalar_probes == res_1.scalar_probes
    assert res_def.summaries == res_1.summaries

    # pr1_inner_steps=5 runs extra inner E-steps and achieves a strictly tighter PR1 dual gap.
    assert res_5.e_steps > res_1.e_steps
    assert res_5.tilt is not None
    ev1 = e_step(prep, res_1.theta, res_1.lam, tilt=res_1.tilt, want_post=True)
    ev5 = e_step(prep, res_5.theta, res_5.lam, tilt=res_5.tilt, want_post=True)
    assert ev1.posterior is not None and ev5.posterior is not None
    gap1 = pr1_step(prep, res_1.tilt, ev1.posterior, code_sigma=code_sigma).dual_gap_sum
    gap5 = pr1_step(prep, res_5.tilt, ev5.posterior, code_sigma=code_sigma).dual_gap_sum
    assert gap1 is not None and gap5 is not None
    assert float(gap5.mean().item()) < float(gap1.mean().item())

    with pytest.raises(ValueError, match="pr1_inner_steps"):
        fit_cohort(prep, starts.clone(), replace(cfg_def, pr1_inner_steps=0))


def test_audit_fixes_join_keys_strongest_jumble_fig4_ref_and_appc_eff(tmp_path: Path) -> None:
    """Verify Tier A/B plan, GerManC/Ceva join keys, strongest-jumble alignment, Fig4, and AppC."""
    from benchmarks.paper.export_specs import (
        build_budget_sensitivity_table,
        build_efficiency_table_series,
        build_fig4_series,
        build_paper_numbers,
    )
    from benchmarks.paper.paper_plan import is_cpu_only_em_job

    # 1. Tier A/B plan: 250 headline starts, 500-update cap, 19 shuffles, reused B4 AppC_Eff,
    #    CPU-only known_key, trimmed noise rates (15, 30, 50), and 4 1,000-start sensitivity runs.
    plan = build_paper_plan("paper")
    abl_jobs = select_jobs(plan, SelectionCriteria(groups=("ablation",)))
    diag_jobs = select_jobs(plan, SelectionCriteria(groups=("search-diagnostic",)))
    sens_jobs = select_jobs(plan, SelectionCriteria(groups=("budget-sensitivity",)))
    assert len(abl_jobs) == 50
    assert len(diag_jobs) == 14
    assert len(sens_jobs) == 4
    assert all(
        j.starts == 1000
        and j.max_updates == 1000
        and j.tables == ("E4_Sens",)
        and j.figures == ()
        for j in sens_jobs
    )
    assert all(not j.run_id.startswith("p_noise_b3_") for j in plan.jobs)
    assert all(
        j.arm not in ("eff_full", "seg_bpe", "sp_unigram_std", "sp_bpe_std") for j in plan.jobs
    )
    kk_jobs = [j for j in plan.jobs if j.arm == "known_key"]
    assert len(kk_jobs) == 26
    assert sum(1 for j in kk_jobs if j.group == "lampeter-baselines") == 12
    assert all(is_cpu_only_em_job(j) and j.starts == 1 and j.max_updates == 0 for j in kk_jobs)
    assert estimate_plan(kk_jobs, backend="modal-h100").est_usd == 0.0

    g122_abl = [j for j in abl_jobs if j.run_id.startswith("sec61_germanc_")]
    assert len(g122_abl) == 6
    for j in g122_abl:
        assert j.regime == "germanc_122" and j.cell == "G122" and j.total_codes == 122
        assert j.starts == 250 and j.max_updates == 500
    g122_t1 = [j for j in plan.jobs if j.run_id.startswith("p_germanc_g122_em_k")]
    assert len(g122_t1) == 3
    assert all("Fig4" in j.figures and j.grade_replay_starts for j in g122_t1)
    assert all(j.cell == g122_t1[0].cell for j in g122_abl)

    ceva_abl = [j for j in abl_jobs if j.run_id.startswith("sec61_ceva_")]
    assert len(ceva_abl) == 5
    for j in ceva_abl:
        assert j.starts == 250 and j.max_updates == 500
        assert (j.regime, j.cell, j.reference_tag, j.max_code_length, j.max_unit_length) == (
            "ceva",
            "ceva",
            "italian_tuscan_100k",
            4,
            4,
        )

    b4_abl = [j for j in abl_jobs if j.regime == "lampeter_null15"]
    assert all(j.cell == "B4" for j in b4_abl)
    assert all(
        j.start_kind == "width_stratified"
        for j in abl_jobs
        if j.arm == "pr1_off" and j.boundaries == "hidden"
    )
    assert all(
        j.mdl_length_scale == 0.0 and j.start_kind == "width_stratified"
        for j in abl_jobs
        if j.arm == "scalar_pr1_stratified"
    )
    assert all(
        j.mdl_length_scale == 1.0 and j.start_kind == "dirichlet"
        for j in abl_jobs
        if j.arm == "mdl_flat_dirichlet"
    )
    dropped_arms = {
        "length_off",
        "fixed_null_005",
        "oracle_mean_length",
        "scale_08_L",
        "scale_12_L",
        "segment_then_solve",
        "known_key_em_order6_oracle",
        "known_key_em_order2_oracle",
        "known_key_em_pr1_off_auto",
        "known_key_em_length_off_auto",
    }
    assert all(j.arm not in dropped_arms for j in plan.jobs)
    assert resolve_table_alias("appc-eff") == "E4_Eff"
    assert resolve_table_alias("table-e4") == "E4_Eff"
    assert resolve_table_alias("appc-sens") == "E4_Sens"
    eff_jobs = select_jobs(plan, SelectionCriteria(tables=("E4_Eff",)))
    assert len(eff_jobs) == 12
    assert {j.arm for j in eff_jobs} == {
        "joint_em",
        "eff_no_escape",
        "eff_pr1_inner5",
        "eff_fixed_oracle_L",
    }
    assert all(j.starts == 250 and j.wave_size == 250 and j.max_updates == 500 for j in eff_jobs)
    # Diagnostic sweeps retain 1,000-update cap.
    assert all(j.max_updates == 1000 for j in diag_jobs)
    op_jobs = select_jobs(plan, SelectionCriteria(groups=("operating-limit",)))
    assert all(j.max_updates == 1000 for j in op_jobs)

    # 2. Strongest-jumble replicate alignment (modular + legacy paths).
    intact = {
        "run_id": "p_histc_demo_intact",
        "boundaries": "codes",
        "val_scorable": True,
        "val_bits_per_position": -1.5,
        "cons_nonempty": 12,
    }
    reps = [
        {"replicate": 0, "val_scorable": True, "val_bits_per_position": -2.4, "cons_nonempty": 7},
        {"replicate": 1, "val_scorable": True, "val_bits_per_position": -1.7, "cons_nonempty": 0},
        {"replicate": 2, "val_scorable": False, "val_bits_per_position": None, "cons_nonempty": 9},
    ]
    sh_row = aggregate_shuffle_target("demo", intact, reps)
    assert sh_row["strongest_jumble_id"] == 1
    assert sh_row["max_shuffle_bpp"] == pytest.approx(-1.7)
    assert sh_row["strongest_jumble_cons_nonempty"] == 0
    assert sh_row["max_shuffle_nonempty_pins"] == 0
    assert sh_row["max_over_all_shuffles_nonempty_pins"] == 9
    assert sh_row["unscorable_jumbles"] == 1

    legacy_intact = {
        **intact,
        "shuffle_control": {
            "real_bits_per_position": -1.5,
            "max_shuffle_bits_per_position": -1.7,
            "median_shuffle_bits_per_position": -2.05,
            "gap_over_best_bits_per_position": 0.2,
            "gap_over_median_bits_per_position": 0.55,
            "monte_carlo_p": 0.25,
            "num_shuffles": 3,
            "finite_shuffle_count": 2,
            "max_shuffle_nonempty_consensus": 9,
            "replicates": [
                {
                    "replicate": 0,
                    "val_scorable": True,
                    "bits_per_position": -2.4,
                    "nonempty_consensus_count": 7,
                },
                {
                    "replicate": 1,
                    "val_scorable": True,
                    "bits_per_position": -1.7,
                    "nonempty_consensus_count": 0,
                },
                {
                    "replicate": 2,
                    "val_scorable": False,
                    "bits_per_position": None,
                    "nonempty_consensus_count": 9,
                },
            ],
        },
    }
    leg_row = aggregate_shuffle_target("demo_legacy", legacy_intact, [])
    assert leg_row["strongest_jumble_id"] == 1
    assert leg_row["strongest_jumble_cons_nonempty"] == 0
    assert leg_row["max_shuffle_nonempty_pins"] == 0
    assert leg_row["unscorable_jumbles"] == 1

    # 3. Fig 4 joins matched-start references only (1,000-start arms join 1,000-start refs,
    #    and a 100-start arm with no 100-start ref must NEVER join a 1,000-start reference).
    fig4_records: list[dict[str, object]] = [
        {
            "run_id": "p_grid_b4_em_k101",
            "group": "lampeter-grid",
            "cell": "B4",
            "arm": "joint_em",
            "key_seed": 101,
            "starts": 1000,
            "figures": ["Fig4"],
            "exact_occ": 0.95,
        },
        {
            "run_id": "sec61_eff_lamp15_full_k101",
            "group": "ablation",
            "cell": "B4",
            "arm": "eff_full",
            "key_seed": 101,
            "starts": 100,
            "tables": ["AppC_Eff"],
            "figures": [],
            "exact_occ": 0.90,
            "wall_seconds": 12.0,
            "fit_wall_seconds": 10.0,
            "e_steps": 1200,
            "scalar_probes": 200,
            "total_forward_passes": 1400,
            "convergence": {
                "total_starts": 100,
                "stationary_starts": 90,
                "capped_starts": 10,
                "median_updates": 42.0,
                "total_zero_face_escapes": 25,
                "mean_zero_face_escapes": 0.25,
            },
        },
        {
            "run_id": "sec61_lamp15_order2_k101",
            "group": "ablation",
            "cell": "B4",
            "arm": "order2",
            "key_seed": 101,
            "starts": 1000,
            "figures": ["Fig4"],
            "exact_occ": 0.70,
        },
        {
            "run_id": "p_germanc_g122_em_k201",
            "group": "germanc",
            "cell": "G122",
            "arm": "joint_em",
            "key_seed": 201,
            "starts": 1000,
            "figures": ["Fig4"],
            "exact_occ": 0.99,
        },
        {
            "run_id": "sec61_germanc_order2_k201",
            "group": "ablation",
            "cell": "G122",
            "arm": "order2",
            "key_seed": 201,
            "starts": 100,
            "figures": ["Fig4"],
            "exact_occ": 0.60,
        },
        {
            "run_id": "sec61_eff_lamp15_no_escape_k101",
            "group": "ablation",
            "cell": "B4",
            "arm": "eff_no_escape",
            "key_seed": 101,
            "starts": 100,
            "tables": ["AppC_Eff"],
            "figures": [],
            "exact_occ": 0.88,
            "wall_seconds": 30.0,
            "fit_wall_seconds": 28.0,
            "e_steps": 3600,
            "scalar_probes": 0,
            "total_forward_passes": 3600,
            "convergence": {
                "total_starts": 100,
                "stationary_starts": 70,
                "capped_starts": 30,
                "median_updates": 120.0,
                "total_zero_face_escapes": 40,
                "mean_zero_face_escapes": 0.4,
            },
        },
    ]
    fig4_out = build_fig4_series(fig4_records)
    by_rid = {str(row["run_id"]): row for row in fig4_out}
    assert "sec61_eff_lamp15_full_k101" not in by_rid
    assert "sec61_eff_lamp15_no_escape_k101" not in by_rid
    b4_ref = by_rid["p_grid_b4_em_k101"]
    assert b4_ref["role"] == "ablation_reference"
    assert b4_ref["delta_vs_ref"] == pytest.approx(0.0)
    b4_ord2 = by_rid["sec61_lamp15_order2_k101"]
    assert b4_ord2["role"] == "ablation_arm"
    assert b4_ord2["reference_run_id"] == "p_grid_b4_em_k101"
    assert b4_ord2["reference_starts"] == 1000
    assert b4_ord2["reference_primary"] == pytest.approx(0.95)
    assert b4_ord2["delta_vs_ref"] == pytest.approx(-0.25)
    # G122 order2 at 100 starts has no 100-start ref and must NOT join the 1,000-start ref.
    g122_ord2 = by_rid["sec61_germanc_order2_k201"]
    assert g122_ord2["reference_run_id"] is None
    assert g122_ord2["reference_starts"] is None
    assert g122_ord2["delta_vs_ref"] is None

    # 4. Appendix C efficiency table builder (reused joint_em->eff_full) + AppC_Sens isolation.
    eff_rows = build_efficiency_table_series(fig4_records)
    assert [r["arm"] for r in eff_rows] == ["eff_full", "eff_no_escape"]
    full_eff = eff_rows[0]
    assert is_obj_dict(full_eff["total_forward_passes"])
    assert full_eff["total_forward_passes"]["mean"] == pytest.approx(1400.0)
    assert is_obj_dict(full_eff["pct_stationary"])
    assert full_eff["pct_stationary"]["mean"] == pytest.approx(90.0)

    sens_rec: dict[str, object] = {
        "run_id": "p_sens_b4_k101_1k",
        "group": "budget-sensitivity",
        "cell": "B4",
        "arm": "sensitivity_1k",
        "key_seed": 101,
        "starts": 1000,
        "max_updates": 1000,
        "tables": ["E4_Sens"],
        "figures": [],
        "exact_occ": 0.96,
        "fit_wall_seconds": 100.0,
        "prefix_replay": {
            "prefix_val_curve": [
                {"budget_k": 250, "primary_score": 0.945},
                {"budget_k": 1000, "primary_score": 0.96},
            ]
        },
    }
    reused_b4 = {
        **fig4_records[0],
        "tables": ["T2_A", "E1", "E4_Eff"],
        "fit_wall_seconds": 11.0,
        "e_steps": 1200,
        "scalar_probes": 200,
        "total_forward_passes": 1400,
    }
    reused_eff = build_efficiency_table_series([reused_b4, fig4_records[-1]])
    assert [r["arm"] for r in reused_eff] == ["eff_full", "eff_no_escape"]
    sens_rows = build_budget_sensitivity_table([*fig4_records, sens_rec])
    assert len(sens_rows) == 1 and sens_rows[0]["run_id"] == "p_sens_b4_k101_1k"
    assert sens_rows[0]["subset_250_at_1k_metric"] == pytest.approx(0.945)
    assert sens_rows[0]["canonical_primary_metric"] == pytest.approx(0.95)
    nums = build_paper_numbers([*fig4_records, sens_rec])
    assert is_obj_dict(nums["tables"]) and len(nums["tables"]["T2_A"]) == 0  # type: ignore[arg-type]

    jdir = tmp_path / "jobs"
    jdir.mkdir()
    for rec in (*fig4_records, sens_rec):
        (jdir / f"{rec['run_id']}.json").write_text(json.dumps(rec), encoding="utf-8")
    exp = export_paper_artifacts(tmp_path)
    assert "E4_Eff" in exp.latex_files and exp.latex_files["E4_Eff"].is_file()
    assert "E4_Sens" in exp.latex_files and exp.latex_files["E4_Sens"].is_file()
    assert "eff\\_full" in exp.latex_files["E4_Eff"].read_text(encoding="utf-8")
    assert "eff_full" in exp.summary_md.read_text(encoding="utf-8")
    assert "p_sens_b4_k101_1k" in exp.summary_md.read_text(encoding="utf-8")


def test_consensus_contract_guards_strict_render_escaping_and_api(tmp_path: Path) -> None:
    """Offline U12 contract checks: strict planned IDs, TeX %, SA pairing, verify & API."""
    from attrs import evolve as dc_replace

    from benchmarks.paper.export_specs import build_fig4_series, build_table_e6
    from benchmarks.paper.historical import HistoricalDataset
    from benchmarks.paper.job_dispatch import strip_local_paths_from_payload
    from benchmarks.paper.job_payloads import job_identity
    from cipher_methods.fast_gpu import CipherConfig

    # 1. CipherConfig API hygiene: dead statistics fields removed; policy at end after 0.5.0 fields.
    cfg_fields = tuple(CipherConfig.__annotations__)
    assert "e_steps" not in cfg_fields
    assert "scalar_probes" not in cfg_fields
    assert "start_kind_used" not in cfg_fields
    assert cfg_fields.index("mean_length_policy") > cfg_fields.index("plain_units_by_length")
    assert CipherConfig().mean_length_policy == "fixed"

    # 2. Verify ablations match headline_starts (16) and overrides keep oracles & seeded diags.
    vplan = build_paper_plan("verify")
    v_abl = select_jobs(vplan, SelectionCriteria(groups=("ablation",)))
    assert all(j.starts == 16 for j in v_abl)
    kk_sel = select_jobs(vplan, SelectionCriteria(arms=("known_key",)))
    kk_ov = apply_overrides(kk_sel, starts=32, max_updates=99)
    assert all(j.starts == 1 and j.max_updates == 0 for j in kk_ov)
    seeded_sel = [
        j for j in vplan.jobs if j.section == "sec6_2_diag" and j.arm.startswith("known_key_em_")
    ]
    seeded_ov = apply_overrides(seeded_sel, starts=32, max_updates=99)
    assert all(j.starts == 2 and j.max_updates == 99 for j in seeded_ov)

    # 3. Strict planned-ID rendering ignores stray duplicate shuffle JSON and escapes % in TeX.
    cosimo_jobs = tuple(
        select_jobs(vplan, SelectionCriteria(groups=("historical-c",), ciphers=("cosimo*",)))
    )
    noise_job = select_jobs(
        vplan,
        SelectionCriteria(groups=("noise",), ciphers=("A1",), solvers=("joint-em",)),
    )[0]
    sub_plan = dc_replace(vplan, jobs=(*cosimo_jobs, noise_job))
    jdir = tmp_path / "jobs"
    jdir.mkdir()
    for j in sub_plan.jobs:
        rec: dict[str, object] = {
            **job_identity(sub_plan, j),
            "section": j.section,
            "wall_seconds": 1.2,
            "val_scorable": j.replicate != 1,
            "val_bits_per_position": -1.2 if j.replicate is None else -2.0,
            "cons_nonempty": 10 if j.replicate is None else 0,
            "exact_all": 0.88 if j.noise_rate_pct == 15 else None,
        }
        (jdir / f"{j.run_id}.json").write_text(json.dumps(rec), encoding="utf-8")
    # Drop a stray duplicate shuffle file that must NOT change the permutation denominator.
    stray = {
        **job_identity(sub_plan, cosimo_jobs[1]),
        "run_id": "stray_dup_shuf",
        "val_scorable": True,
        "val_bits_per_position": -2.5,
        "cons_nonempty": 0,
    }
    (jdir / "stray_dup_shuf.json").write_text(json.dumps(stray), encoding="utf-8")
    exp = export_paper_artifacts(tmp_path, plan=sub_plan, require_complete=True)
    assert exp.job_count == len(sub_plan.jobs)
    nums: dict[str, object] = json.loads(exp.numbers_json.read_text(encoding="utf-8"))
    tabs = nums["tables"]
    assert is_obj_dict(tabs)
    t3_rows = tabs["T3"]
    assert is_obj_list(t3_rows) and len(t3_rows) == 1
    row0 = t3_rows[0]
    assert is_obj_dict(row0)
    # 2 planned shuffles (1 scorable worse, 1 unscorable counted conservatively): p = (1+1)/(1+2).
    assert row0["num_shuffles"] == 2
    assert row0["unscorable_jumbles"] == 1
    assert row0["monte_carlo_p"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    # LaTeX Grade A file must escape % cleanly (no raw "15%").
    t2a_tex = exp.latex_files["T2_A"].read_text(encoding="utf-8")
    assert "15\\%" in t2a_tex and " 15% " not in t2a_tex
    # Long-form Figure E2 replicates CSV written.
    assert exp.figure_files["FigE2_replicates.csv"].is_file()
    assert "cosimo_1538" in exp.figure_files["FigE2_replicates.csv"].read_text(encoding="utf-8")

    # 4. Table E3 pairs 1x/5x by saved sa_settings and uses 1-CER for Zodiac.
    e3_rows = build_table_e6(
        [
            {
                "run_id": "a1_1x",
                "cell": "A1",
                "solver": "ct2",
                "arm": "ct2_nulls_off",
                "tables": ["E3"],
                "reference": "lampeter_100k",
                "sa_settings": {"budget": "1x", "key_dist": "uniform", "use_nulls": False},
                "exact_all": 0.95,
            },
            {
                "run_id": "a1_5x",
                "cell": "A1",
                "solver": "ct2",
                "arm": "ct2_uniform_5x",
                "tables": ["E3"],
                "reference": "lampeter_100k",
                "sa_settings": {"budget": "5x", "key_dist": "uniform", "use_nulls": False},
                "exact_all": 0.96,
            },
            {
                "run_id": "z408_1x",
                "cell": "zodiac_408",
                "solver": "ct2",
                "arm": "ct2_nulls_off",
                "tables": ["E3"],
                "reference": "english_modern_100k",
                "sa_settings": {"budget": "1x", "key_dist": "language", "use_nulls": False},
                "witness_cer_orth": 0.02,
            },
        ]
    )
    a1_settings = {r["setting"] for r in e3_rows if r["cell"] == "A1"}
    assert a1_settings == {"uniform:nulls_off"}
    z_row = next(r for r in e3_rows if r["cell"] == "zodiac_408")
    assert z_row["metric_kind"] == "char_acc_orth"
    assert is_obj_dict(z_row["primary_accuracy"])
    assert z_row["primary_accuracy"]["mean"] == pytest.approx(0.98)

    # 5. Figure 4 exports best_train_graded cleanly.
    f4 = build_fig4_series(
        [
            {
                "run_id": "p_grid_b4_em_k101",
                "cell": "B4",
                "arm": "joint_em",
                "key_seed": 101,
                "starts": 16,
                "figures": ["Fig4"],
                "exact_occ": 0.90,
                "prefix_replay": {"best_train_graded": {"exact_occ": 0.85}},
            }
        ]
    )
    assert f4[0]["best_train_primary"] == pytest.approx(0.85)

    # 6. Cloud payload strips absolute local source_paths.
    fake_hist = HistoricalDataset(
        name="demo",
        grade="B",
        language="Italian",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        train_passages=("1 2",),
        val_passages=("1 2",),
        eval_passages=("1 2",),
        symbol_table={},
        witness_key={},
        witness_plain_text=None,
        source_paths=("/example/source/path.txt",),
        realized_stats={},
    )
    cleaned = strip_local_paths_from_payload({"historical": {"demo": fake_hist}})
    hmap = cleaned["historical"]
    assert is_obj_dict(hmap)
    ch = hmap["demo"]
    assert isinstance(ch, HistoricalDataset) and ch.source_paths == ()

    # 7. CLI --help works cleanly across every subcommand (no unescaped % crash).
    from benchmarks.paper.cli import build_parser
    from benchmarks.paper.export import _tex_escape  # pyright: ignore[reportPrivateUsage]
    from benchmarks.paper.export_specs import (
        build_budget_sensitivity_table,
        build_table_e1,
    )

    parser = build_parser()
    assert "replication" in parser.format_help().lower()
    for cmd in ("list", "plan", "estimate", "run", "status", "render", "check-inputs"):
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([cmd, "--help"])
        assert exc_info.value.code == 0

    # 8. Single-pass TeX escaping never double-escapes backslashes, and E1 excludes Zodiac SA.
    assert _tex_escape("\\a_15%") == "\\textbackslash{}a\\_15\\%"
    e1_filtered = build_table_e1(
        [
            {
                "run_id": "p_sa_zodiac_ct2_mod5x",
                "group": "sa-sensitivity",
                "regime": "zodiac_408",
                "tables": ["E3"],
                "exact_all": 0.98,
            }
        ]
    )
    assert e1_filtered == []

    # 9. Strict --require-complete rejects identity-only empty JSONs & bad operating-limit meta.
    empty_dir = tmp_path / "empty_metrics"
    (empty_dir / "jobs").mkdir(parents=True)
    op_job = select_jobs(vplan, SelectionCriteria(groups=("operating-limit",)))[0]
    (empty_dir / "jobs" / f"{op_job.run_id}.json").write_text(
        json.dumps({**job_identity(vplan, op_job), "target_nv": 999.0, "pair_id": "wrong"}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="target_nv"):
        export_paper_artifacts(
            empty_dir, plan=dc_replace(vplan, jobs=(op_job,)), require_complete=True
        )
    (empty_dir / "jobs" / f"{noise_job.run_id}.json").write_text(
        json.dumps(job_identity(vplan, noise_job)), encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="missing metric"):
        export_paper_artifacts(
            empty_dir, plan=dc_replace(vplan, jobs=(noise_job,)), require_complete=True
        )

    # 10. Cosimo budget-sensitivity exports subset val_bits_per_position + subset cons_nonempty.
    cos_sens = build_budget_sensitivity_table(
        [
            {
                "run_id": "p_sens_cosimo_1k",
                "group": "budget-sensitivity",
                "cell": "cosimo_1538",
                "tables": ["E4_Sens"],
                "starts": 1000,
                "max_updates": 1000,
                "val_bits_per_position": -1.15,
                "cons_nonempty": 34,
                "prefix_replay": {
                    "prefix_val_curve": [
                        {"budget_k": 250, "val_bits_per_position": -1.18, "cons_nonempty": 31},
                        {"budget_k": 1000, "val_bits_per_position": -1.15, "cons_nonempty": 34},
                    ]
                },
            }
        ]
    )
    assert cos_sens[0]["subset_250_at_1k_metric"] == pytest.approx(-1.18)
    assert cos_sens[0]["subset_250_at_1k_cons_nonempty"] == 31
    assert exp.figure_files["TableE4_runs.csv"].is_file()


class _StaticModalCall:
    def __init__(self, outcome: dict[str, object] | BaseException) -> None:
        self._outcome = outcome
        self.cancelled_terminate: list[bool] = []

    def get(self, timeout: float | None = None, *, index: int = 0) -> dict[str, object]:
        _ = (timeout, index)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return self._outcome

    def cancel(self, terminate_containers: bool = False) -> None:
        self.cancelled_terminate.append(terminate_containers)


class _FailingModalEmWorker:
    """Fake Modal EM worker that fails on the 2nd item with a simulated timeout."""

    def __init__(self, rate: float) -> None:
        self._rate = rate

    def with_options(self, **kwargs: object) -> _FailingModalEmWorker:
        _ = kwargs
        return self

    def spawn(self, rid: str, _blob: bytes) -> _StaticModalCall:
        if rid == "job_boom":
            return _StaticModalCall(TimeoutError("simulated H100 timeout"))
        return _StaticModalCall(
            {
                "run_id": rid,
                "payload": {"run_id": rid},
                "worker_wall_seconds": 100.0,
                "estimated_usd": 100.0 * self._rate,
            }
        )


class _NoopModalSaWorker:
    def with_options(self, **kwargs: object) -> _NoopModalSaWorker:
        _ = kwargs
        return self

    def spawn(self, req: dict[str, object]) -> _StaticModalCall:
        return _StaticModalCall({"run_id": str(req.get("run_id", "")), "worker_wall_seconds": 0.0})


def test_round4_modal_ledger_and_timeouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Modal billing rate, CLI timeout guards, failure charging, and prior-spend safety."""
    import benchmarks.paper.replicate_modal as rmod

    assert abs(rmod.H100_USD_PER_SEC - 0.00128) < 1e-12
    for bad_args in (
        ["--em-timeout", "29", "--max-usd", "1.0"],
        ["--sa-timeout", "29", "--max-usd", "1.0"],
        ["--max-usd", "nan"],
    ):
        with pytest.raises(ValueError):
            cli_main(
                [
                    "run",
                    "--profile",
                    "verify",
                    "--group",
                    "classic-kp",
                    "--backend",
                    "modal-h100",
                    *bad_args,
                    "--out-dir",
                    str(tmp_path / "to_chk"),
                ]
            )

    monkeypatch.setattr(rmod, "run_em_job", _FailingModalEmWorker(rmod.H100_USD_PER_SEC))
    monkeypatch.setattr(rmod, "run_ct2_job", _NoopModalSaWorker())
    monkeypatch.setattr(rmod, "run_ctts_job", _NoopModalSaWorker())
    modal_dir = tmp_path / "modal_fail"
    rep_path = modal_dir / "modal_last_report.json"
    st = rmod._run_modal_batch(  # pyright: ignore[reportPrivateUsage]
        out_dir=modal_dir,
        report_path=rep_path,
        batch_id="b1",
        max_workers=2,
        max_usd=10.0,
        em_timeout=180,
        sa_timeout=120,
        em_items=[("job_ok", b"a"), ("job_boom", b"b")],
        ct2_items=[],
        ctts_items=[],
    )
    assert st.done_em == 1 and len(st.failed_jobs) == 1
    assert rep_path.is_file()
    rep_data: dict[str, object] = json.loads(rep_path.read_text(encoding="utf-8"))
    min_expected_usd = (100.0 + 185.0) * rmod.H100_USD_PER_SEC
    est_usd = rep_data["estimated_usd"]
    assert isinstance(est_usd, (int, float)) and float(est_usd) >= min_expected_usd - 1e-4
    loaded_prior = rmod._load_prior_spend_usd(rep_path)  # pyright: ignore[reportPrivateUsage]
    assert loaded_prior == pytest.approx(float(est_usd), abs=1e-6)
    bad_rep = tmp_path / "bad_report.json"
    bad_rep.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(RuntimeError, match="refusing to reset"):
        rmod._load_prior_spend_usd(bad_rep)  # pyright: ignore[reportPrivateUsage]
    contra_rep = tmp_path / "contra_report.json"
    contra_rep.write_text(
        json.dumps(
            {"estimated_usd": 0.0, "prior_estimated_usd": 0.0, "unresolved_reserved_usd": 0.47}
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Contradictory"):
        rmod._load_prior_spend_usd(contra_rep)  # pyright: ignore[reportPrivateUsage]
    # Tight admission ($1.40 spent of $1.50 cap): never dispatches over cap after teardown.
    seq_times = iter([25.0, 42.0])

    class _TwoStepWorker:
        def with_options(self, **kwargs: object) -> _TwoStepWorker:
            _ = kwargs
            return self

        def spawn(self, rid: str, _blob: bytes) -> _StaticModalCall:
            dt = next(seq_times)
            return _StaticModalCall(
                {
                    "run_id": rid,
                    "payload": {"run_id": rid},
                    "worker_wall_seconds": dt,
                    "estimated_usd": dt * rmod.H100_USD_PER_SEC,
                }
            )

    monkeypatch.setattr(rmod, "run_em_job", _TwoStepWorker())
    tight_dir = tmp_path / "tight_cap"
    tight_rep = tight_dir / "modal_last_report.json"
    tight_dir.mkdir(parents=True)
    tight_rep.write_text(
        json.dumps(
            {"estimated_usd": 1.40, "prior_estimated_usd": 1.40, "unresolved_reserved_usd": 0.0}
        ),
        encoding="utf-8",
    )
    st_t = rmod._run_modal_batch(  # pyright: ignore[reportPrivateUsage]
        out_dir=tight_dir,
        report_path=tight_rep,
        batch_id="b_tight",
        max_workers=1,
        max_usd=1.50,
        em_timeout=180,
        sa_timeout=120,
        em_items=[("j1", b"a"), ("j2", b"b")],
        ct2_items=[],
        ctts_items=[],
    )
    assert st_t.prior_usd + st_t.settled_usd <= 1.50 + 1e-4
    # Contradictory invocation_estimated_usd raises; tracker never double-charges 5s idle+teardown.
    contra_inv = tmp_path / "contra_inv.json"
    contra_inv.write_text(
        json.dumps(
            {
                "estimated_usd": 0.31,
                "prior_estimated_usd": 0.20,
                "invocation_estimated_usd": 0.30,
                "unresolved_reserved_usd": 0.10,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Contradictory"):
        rmod._load_prior_spend_usd(contra_inv)  # pyright: ignore[reportPrivateUsage]
    tr = rmod._WavePoolTracker(rmod.H100_USD_PER_SEC)  # pyright: ignore[reportPrivateUsage]
    tr.prev_wave_end = 100.0
    tr.prev_active = 1
    idle_s, _ = tr.charge_pre_wave(105.0, rebind=False)
    td_s, _ = tr.charge_teardown()
    assert idle_s + td_s == pytest.approx(5.0)
    # Mixed 1-worker wave (3 ok + 1 timeout) never adds a second scaledown charge,
    # and a failed wave that spent extra wall time above fail_charged_s bills the delta.
    tr.charge_wave_overhead(
        wave_wall_s=300.0, sum_ok_s=180.0, ok_count=3, fail_count=1, active_c=1, max_cap_s=480.0
    )
    assert tr.charge_teardown()[0] == pytest.approx(0.0)
    extra_s, extra_usd = tr.charge_wave_overhead(
        wave_wall_s=160.0,
        sum_ok_s=0.0,
        ok_count=0,
        fail_count=1,
        active_c=1,
        max_cap_s=60.0,
        fail_charged_s=125.0,
    )
    assert extra_s == pytest.approx(35.0)
    assert extra_usd == pytest.approx(35.0 * rmod.H100_USD_PER_SEC)
    # Short starmap stream charges undelivered item as failed (including startup+scaledown reserve).
    short_ledger: list[dict[str, object]] = []
    short_failed: list[dict[str, object]] = []
    _, w_s, _, _, ok_n, fail_n = rmod._stream_em_wave(  # pyright: ignore[reportPrivateUsage]
        [("em_a", b"a"), ("em_b", b"b")],
        [{"run_id": "em_a", "payload": {"run_id": "em_a"}, "worker_wall_seconds": 10.0}],
        jobs_dir=tmp_path / "short_jobs",
        current_timeout=60,
        total_items=2,
        done_cnt=0,
        max_usd=10.0,
        cum_usd=0.0,
        gpu_s_base=0.0,
        ledger_entries=short_ledger,
        failed_entries=short_failed,
        persist_cb=None,
    )
    assert ok_n == 1 and fail_n == 1 and len(short_failed) == 1
    assert w_s == pytest.approx(135.0)


def test_round4_strict_completion_validation(tmp_path: Path) -> None:
    """Verify strict validation on Zodiac SA, Cosimo sensitivity, failed shuffles, and resume."""
    from benchmarks.paper.job_dispatch import (
        _failed_shuffle_payload,  # pyright: ignore[reportPrivateUsage]
    )
    from benchmarks.paper.job_payloads import (
        job_identity,
        saved_job_missing_metrics,
        verify_saved_job_matches,
    )

    pplan = build_paper_plan("paper")
    z_jobs = [j for j in pplan.jobs if j.group == "sa-sensitivity" and j.regime == "zodiac_408"]
    assert len(z_jobs) == 5
    for zj in z_jobs:
        valid_z = {
            **job_identity(pplan, zj),
            "wall_seconds": 6.0,
            "witness_cer": 0.0196,
            "witness_cer_edit_errors": 8,
            "witness_cer_orth": 0.0196,
            "witness_cer_orth_edit_errors": 8,
            "witness_cer_gold_chars": 408,
            "ceiling_single_letter": 1.0,
        }
        assert saved_job_missing_metrics(valid_z, zj) == []
    cos_sens_job = next(j for j in pplan.jobs if j.run_id == "p_sens_cosimo_1k")
    valid_cos = {
        **job_identity(pplan, cos_sens_job),
        "wall_seconds": 120.0,
        "val_scorable": True,
        "val_bits_per_position": -1.15,
        "cons_nonempty": 34,
        "prefix_replay": {
            "prefix_train_curve": [
                {"budget_k": 250, "val_bits_per_position": -1.18, "cons_nonempty": 31}
            ]
        },
    }
    assert saved_job_missing_metrics(valid_cos, cos_sens_job) == []
    assert saved_job_missing_metrics({**valid_cos, "prefix_replay": {}}, cos_sens_job) != []
    # Reject float budget_k=250.0 and bool cons_nonempty=True on Cosimo sensitivity.
    bad_float_k = {
        **valid_cos,
        "prefix_replay": {
            "prefix_train_curve": [
                {"budget_k": 250.0, "val_bits_per_position": -1.18, "cons_nonempty": 31}
            ]
        },
    }
    assert saved_job_missing_metrics(bad_float_k, cos_sens_job) != []
    bad_bool_cons = {
        **valid_cos,
        "prefix_replay": {
            "prefix_train_curve": [
                {"budget_k": 250, "val_bits_per_position": -1.18, "cons_nonempty": True}
            ]
        },
    }
    assert saved_job_missing_metrics(bad_bool_cons, cos_sens_job) != []
    assert "witness_cer_orth" in saved_job_missing_metrics(
        {**job_identity(pplan, z_jobs[0]), "wall_seconds": 6.0, "witness_cer": 0.02}, z_jobs[0]
    )
    sc_job = next(j for j in pplan.jobs if j.scatter_starts > 0)
    sc_base = {**job_identity(pplan, sc_job), "wall_seconds": 5.0, "exact_occ": 0.85}
    assert "scatter" in saved_job_missing_metrics(sc_base, sc_job)
    assert "scatter.points" in saved_job_missing_metrics(
        {**sc_base, "scatter": {"starts": [{"start_index": 0}]}}, sc_job
    )
    valid_sc = {
        **sc_base,
        "scatter": {"points": [{"start_index": i} for i in range(sc_job.scatter_starts)]},
    }
    assert saved_job_missing_metrics(valid_sc, sc_job) == []
    from benchmarks.paper.export_specs import _exact_val  # pyright: ignore[reportPrivateUsage]

    assert _exact_val({"exact_all": "bad", "exact_occ": 0.77}) == pytest.approx(0.77)
    shuf_job = next(j for j in pplan.jobs if j.replicate == 0)
    failed_shuf = _failed_shuffle_payload(
        shuf_job, pplan, effective_boundaries="hidden", error="all starts failed", wall_seconds=1.5
    )
    assert saved_job_missing_metrics(failed_shuf, shuf_job) == []
    bad_shuf = {
        **job_identity(pplan, shuf_job),
        "wall_seconds": 1.0,
        "val_scorable": True,
        "val_bits_per_position": None,
        "cons_nonempty": 0,
    }
    assert "val_bits_per_position" in saved_job_missing_metrics(bad_shuf, shuf_job)
    diag_job = next(j for j in pplan.jobs if j.section == "sec6_2_diag")
    assert "points" in saved_job_missing_metrics(
        {**job_identity(pplan, diag_job), "wall_seconds": 1.0, "points": [None]}, diag_job
    )
    op_shuf = next(j for j in pplan.jobs if j.group == "operating-limit" and j.arm == "shuf")
    op_bad_path = tmp_path / f"{op_shuf.run_id}.json"
    op_bad_path.write_text(
        json.dumps(
            {
                **job_identity(pplan, op_shuf),
                "wall_seconds": 1.0,
                "exact_occ": 0.03,
                "homophony": 2,
                "target_nv": 3.0,
                "pair_id": f"{op_shuf.boundaries}_h2_nv3_k{op_shuf.key_seed}",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="shuffled"):
        verify_saved_job_matches(op_bad_path, pplan, op_shuf)


def test_round4_subset_voting_and_appendix_exporters() -> None:
    """Verify strict subset consensus voting and exact PDF parity for Tables E1-E4."""
    from benchmarks.paper.export import (
        _md_and_tex_appc_sens,  # pyright: ignore[reportPrivateUsage]
        _md_and_tex_e1,  # pyright: ignore[reportPrivateUsage]
        _md_and_tex_e6,  # pyright: ignore[reportPrivateUsage]
    )
    from benchmarks.paper.export_specs import (
        build_table_e1,
        build_table_e2,
        build_table_e2_archival,
        build_table_e6,
    )
    from benchmarks.paper.job_payloads import (
        _subset_consensus_nonempty,  # pyright: ignore[reportPrivateUsage]
        job_identity,
    )
    from cipher_methods.fast_gpu import CipherConfig, solve_cipher

    # 1. Subset consensus strictly slices summaries/theta/train_paths: singleton -> 0.
    ref_txt = "ab ba ab ab ba ab ba ab ab ba ab ba ab ab ba ab " * 6
    sol = solve_cipher(
        "xyyxxyxyyxxyxyyxxyxyxyyxxyxyyxxy",
        ref_txt,
        config=CipherConfig(
            max_code_length=1,
            max_unit_length=1,
            starts=6,
            max_updates=20,
            mode="exact",
            regularization="none",
            device="cpu",
            seed=7,
        ),
    )
    for idx in range(len(sol.summaries)):
        assert _subset_consensus_nonempty(sol, [idx], winner_index=idx) == 0
    other = [i for i in range(len(sol.summaries)) if i != sol.best_start]
    assert (
        _subset_consensus_nonempty(
            sol, other, winner_index=other[0], decode_train_start=lambda _idx: ()
        )
        == 0
    )

    # 2. Canonical plan tags produce exact manuscript counts for E1, E2 (8 + 5), E3 (12), E4.
    pplan = build_paper_plan("paper")
    # Table E3 selection has ZERO joint-em jobs so REPRODUCE Step 2 succeeds on modal-cpu.
    e3_sel = select_jobs(pplan, SelectionCriteria(tables=("E3",)))
    assert len(e3_sel) == 90 and all(j.solver in ("ct2", "ctts") for j in e3_sel)
    assert (
        cli_main(
            ["estimate", "--profile", "paper", "--table", "table-e3", "--backend", "modal-cpu"]
        )
        == 0
    )
    def _synth_exact(j: RunJobSpec) -> float | None:
        if j.cell == "B4" and j.arm == "known_boundaries":
            return 0.92
        if j.cell == "B4" and j.arm == "joint_em":
            return 0.85
        return 0.90 if j.section == "sec5_grade_a" else None

    synth_records: list[dict[str, object]] = [
        {
            **job_identity(pplan, j),
            "section": j.section,
            "reference": j.reference_tag or "lampeter_100k",
            "reference_word_cap": j.reference_word_cap,
            "wall_seconds": 5.0,
            "exact_all": _synth_exact(j),
            "exact_occ": _synth_exact(j),
            "exact_nonnull": 0.92 if j.section == "sec5_grade_a" else None,
            "boundary_precision": 0.95,
            "boundary_recall": 0.94,
            "key_tok_acc": 0.89,
            "cer": 0.10,
            "cons_nonempty_prec": 0.98,
            "ceiling_realized": 1.0 if j.section == "sec5_grade_a" else None,
            "ceiling_nonnull_realized": 1.0 if j.section == "sec5_grade_a" else None,
            "ceiling_single_letter": 1.0 if j.section == "sec5_historical" else None,
            "key_type_orth": 0.85,
            "witness_cer": 0.02,
            "witness_cer_orth": 0.02,
            "witness_cer_edit_errors": 2,
            "witness_cer_orth_edit_errors": 2,
            "witness_cer_gold_chars": 100 if j.regime == "sforza_r5488" else 300,
            "learned_null_frac": 0.10 if j.regime == "sforza_r5488" else 0.50,
            "e_steps": 12,
            "scalar_probes": 3,
            "total_forward_passes": 15,
            "val_scorable": True,
            "val_bits_per_position": -1.2,
            "cons_nonempty": 20,
        }
        for j in pplan.jobs
    ]
    e1_md, e1_tex = _md_and_tex_e1(build_table_e1(synth_records))
    e1_data = [
        ln
        for ln in e1_md
        if ln.startswith("| ")
        and not ln.startswith("| Case ")
        and not ln.startswith("| Control ")
        and not ln.startswith("| ---")
    ]
    assert len(e1_data) == 58
    assert any("L6 (true)" in ln for ln in e1_data)
    assert any("L7 (30%)" in ln for ln in e1_data)
    assert any("Lampeter 7 (15% nulls)" in ln for ln in e1_data)
    assert "Weighted key accuracy" in e1_tex and "Boundary precision / recall" in e1_tex
    assert "Consensus precision" in e1_tex
    l5_gb_md = next(
        ln for ln in e1_data if "Lampeter 5" in ln and "True-boundary fit" in ln
    )
    assert "92.0" in l5_gb_md and "85.0" not in l5_gb_md
    l5_gb_tex = next(
        ln for ln in e1_tex.splitlines() if "Lampeter 5" in ln and "True-boundary fit" in ln
    )
    assert "92.0" in l5_gb_tex and "85.0" not in l5_gb_tex
    from benchmarks.paper.export_specs import build_table_t2

    t2_synth = build_table_t2(synth_records)
    t2_ciphers = {str(r["cipher"]) for r in t2_synth}
    assert t2_ciphers == {
        "morosini",
        "ceva",
        "francia32",
        "pallotto_1628",
        "nunzio_1736",
        "acciaiuoli_1757",
        "zodiac_408",
        "copiale",
        "borg",
    }
    e2_arch = build_table_e2_archival(synth_records)
    gb_p1 = e2_arch["grade_b_secondary"]
    assert is_obj_list(gb_p1) and len(gb_p1) == 11
    given_p1b = e2_arch["given_boundary_archival"]
    assert is_obj_list(given_p1b)
    given_pairs = {(str(r["cipher"]), str(r["solver"])) for r in given_p1b if is_obj_dict(r)}
    assert given_pairs == {
        ("sforza_1470s_pooled", "joint-em"),
        ("sforza_1470s_pooled", "ct2"),
        ("sforza_1470s_pooled", "ctts"),
        ("bazin", "joint-em"),
        ("bazin", "ct2"),
        ("bazin", "ctts"),
    }
    sf_row = next(r for r in gb_p1 if is_obj_dict(r) and r.get("cipher") == "sforza_1470s_pooled")
    assert is_obj_dict(sf_row) and sf_row["learned_null_frac"] == pytest.approx(0.40)
    p4_rows = build_table_e2(synth_records)
    assert [r["cell"] for r in p4_rows] == [
        "ceva",
        "ceva_venetian",
        "ceva_1k_6g",
        "ceva_1k_2g",
        "biglia",
    ]
    assert {r["cell"]: r["reference_word_cap"] for r in p4_rows}["ceva_1k_6g"] == 1000
    from benchmarks.paper.export_specs import build_efficiency_convergence_runs

    eff_runs = build_efficiency_convergence_runs(synth_records)
    assert len(eff_runs) == 12 and all(r["total_forward_passes"] == 15 for r in eff_runs)
    e3_md, e3_tex = _md_and_tex_e6(build_table_e6(synth_records))
    e3_data_rows = [
        ln
        for ln in e3_md
        if ln.startswith("| ") and not ln.startswith("| Cell ") and not ln.startswith("| ---")
    ]
    assert len(e3_data_rows) == 12
    z_md_rows = [ln for ln in e3_data_rows if "zodiac_408" in ln]
    assert len(z_md_rows) == 4 and all("| 100.0 |" in ln and "98.0 (5.0)" in ln for ln in z_md_rows)
    z_tex_lines = "\n".join(ln for ln in e3_tex.splitlines() if "zodiac" in ln)
    assert "100.0" in z_tex_lines and "98.0 (5.0)" in z_tex_lines
    e4_md, _ = _md_and_tex_appc_sens(
        [
            {
                "run_id": "p_sens_cosimo_1k",
                "cell": "cosimo_1538",
                "metric_kind": "val_bits_per_position",
                "starts": 1000,
                "max_updates": 1000,
                "canonical_primary_metric": -1.20,
                "subset_250_at_1k_metric": -1.18,
                "full_primary_metric": -1.15,
                "canonical_cons_nonempty": 30,
                "subset_250_at_1k_cons_nonempty": 31,
                "cons_nonempty": 34,
                "fit_wall_seconds": 120.0,
                "pct_stationary": 95.0,
                "pct_flat_at_cap": 5.0,
            }
        ]
    )
    assert "-1.1800 (31)" in "\n".join(e4_md) and "Sub Agreed" not in "\n".join(e4_md)


def test_modal_wave_streams_exhaust_result_generators(tmp_path: Path) -> None:
    """EM and SA wave streamers must drain starmap generators cleanly to StopIteration."""
    from collections.abc import Iterator

    from benchmarks.paper.replicate_modal import (
        _stream_em_wave,  # pyright: ignore[reportPrivateUsage]
        _stream_sa_wave,  # pyright: ignore[reportPrivateUsage]
    )

    em_exhausted = False

    def _em_gen() -> Iterator[dict[str, object]]:
        nonlocal em_exhausted
        yield {"run_id": "em_1", "payload": {"ok": True}, "worker_wall_seconds": 1.2}
        em_exhausted = True

    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir()
    _stream_em_wave(
        [("em_1", b"")],
        _em_gen(),
        jobs_dir=jobs_dir,
        current_timeout=60,
        total_items=1,
        done_cnt=0,
        max_usd=5.0,
        cum_usd=0.0,
        gpu_s_base=0.0,
        ledger_entries=[],
        failed_entries=[],
        persist_cb=None,
    )
    assert em_exhausted and (jobs_dir / "em_1.json").is_file()

    sa_exhausted = False

    def _sa_gen() -> Iterator[dict[str, object]]:
        nonlocal sa_exhausted
        yield {"run_id": "sa_1", "mapping": {"T0": "E"}, "worker_wall_seconds": 0.8}
        sa_exhausted = True

    sa_dir = tmp_path / "sa_raw"
    sa_dir.mkdir()
    _stream_sa_wave(
        [{"run_id": "sa_1"}],
        _sa_gen(),
        solver_tag="ct2",
        sa_raw_dir=sa_dir,
        batch_id="b1",
        current_timeout=60,
        total_items=1,
        done_cnt=0,
        max_usd=5.0,
        cum_usd=0.0,
        cpu_s_base=0.0,
        ledger_entries=[],
        failed_entries=[],
        persist_cb=None,
    )
    assert sa_exhausted and (sa_dir / "sa_1.json").is_file()


def test_train_only_passage_chunking_keeps_val_and_test_intact() -> None:
    """Training passages chunk cleanly at passage_chunk_len while val and test stay intact."""
    from benchmarks.paper.baselines import (
        _chunk_train_passages,  # pyright: ignore[reportPrivateUsage]
        run_joint_solver,
    )
    from cipher_methods.fast_gpu import CipherConfig

    hid = _chunk_train_passages(["a" * 50], "hidden", 20)
    assert hid == ("a" * 20, "a" * 20, "a" * 10)
    cod = _chunk_train_passages([" ".join(f"t{i}" for i in range(45))], "codes", 20)
    assert [len(c.split()) for c in cod] == [20, 20, 5]

    ds = _synthetic_control(boundaries="hidden", null_rate=0.0, n_events=30)
    # Raw length is 90 glyphs; chunking train at 30 yields 3 train chunks and 1 intact test passage.
    res = run_joint_solver(
        ds,
        CipherConfig(
            starts=2,
            max_updates=6,
            mode="exact",
            regularization="none",
            device="cpu",
            seed=5,
            passage_chunk_len=30,
        ),
    )
    assert len(res.train_passages_used) == 3
    assert sum(len(p) for p in res.train_passages_used) == len(ds.train_passages[0])
    assert res.solution is not None and len(res.solution.paths) == 1
    assert res.test_passages_used == ds.test_passages


def test_known_key_diag_keeps_intact_passages_under_small_chunk_len() -> None:
    """Section 6.2 known-key diagnostics never chop across planted multi-glyph codes."""
    from benchmarks.paper.baselines import run_joint_solver, run_known_key_em_diagnostic
    from cipher_methods.fast_gpu import CipherConfig

    ds = _synthetic_control(boundaries="hidden", null_rate=0.0, n_events=30)
    # 17 is not a multiple of the planted 3-glyph code width; chopping would sever a code.
    cfg = CipherConfig(
        starts=2,
        max_updates=6,
        mode="exact",
        regularization="pr1",
        mean_length_policy="mdl",
        device="cpu",
        seed=5,
        passage_chunk_len=17,
    )
    ref = run_joint_solver(ds, cfg)
    assert ref.solution is not None
    diag = run_known_key_em_diagnostic(
        ds,
        cfg,
        codes=ref.solution.codes,
        mean_length=ref.mean_length,
        expected_units=ref.solution.units,
    )
    assert diag.gold_before.feasible and diag.gold_before.profile_status == "converged"
    assert diag.gold_after.feasible and diag.gold_after.profile_status == "converged"
    assert diag.perturbed_before.feasible and diag.perturbed_after.feasible


def test_versioned_em_identity_rejects_legacy_and_keeps_sa_valid(tmp_path: Path) -> None:
    """saved_job_mismatches rejects pre-v1 EM JSONs while leaving SA JSONs valid."""
    from benchmarks.paper.job_payloads import job_identity, saved_job_mismatches
    from benchmarks.paper.paper_plan import build_paper_plan

    plan = build_paper_plan("paper")
    em_job = next(j for j in plan.jobs if j.solver == "joint-em" and j.max_unit_length > 1)
    sa_job = next(j for j in plan.jobs if j.solver == "ct2")

    em_id = job_identity(plan, em_job)
    assert em_id["selection_rule"] == "profiled_train_objective_v1"
    assert em_id["consensus_rule"] == "top10_train_viterbi_v1"
    assert em_id["lm_mixture_mode"] == "balanced_3to1_v1"

    legacy_em = {
        k: v
        for k, v in em_id.items()
        if k not in ("selection_rule", "consensus_rule", "lm_mixture_mode")
    }
    em_path = tmp_path / f"{em_job.run_id}.json"
    em_path.write_text(json.dumps(legacy_em), encoding="utf-8")
    mism = saved_job_mismatches(em_path, plan, em_job)
    assert any("selection_rule" in m for m in mism)
    assert any("consensus_rule" in m for m in mism)
    assert any("lm_mixture_mode" in m for m in mism)

    sa_id = job_identity(plan, sa_job)
    assert "selection_rule" not in sa_id
    sa_path = tmp_path / f"{sa_job.run_id}.json"
    sa_path.write_text(json.dumps(sa_id), encoding="utf-8")
    assert saved_job_mismatches(sa_path, plan, sa_job) == []
