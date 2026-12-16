"""Comprehensive regression, property, blindness, and export tests for Group B archival refactor.

Covers the complete verification matrix:
- Diplomatic DECODE lexer & position reconciliation (synthetic edge cases + Hypothesis + R215).
- Real local DECODE archives (Pallotto 1628, Nunzio 1736, Acciaiuoli 1758-60, Morosini Meister 40).
- Leaf-grouped held-out CER grading, witness blindness invariance, and Morosini dual-cohort grading.
- Tokenizer round-trip, CTTS capacity checks, and cross-passage 5-gram counting.
- Normalized Grade-B ceilings, ceiling violation checks, and strict T2/E2 roster placement.
- End-to-end synthetic 1/2/3-digit and 1/2/4-digit CPU smoke runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from attrs import evolve as replace
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.paper.baselines import segment_passages, train_sentencepiece_segmenter
from benchmarks.paper.ceilings import (
    compute_grade_b_single_letter_ceiling,
    ctts_letter_capacities,
)
from benchmarks.paper.data_paths import (
    check_local_inputs,
    missing_inputs_for_job,
    required_input_keys_for_job,
)
from benchmarks.paper.decode_groupb import (
    load_acciaiuoli_1757,
    load_nunzio_1736,
    load_pallotto_1628,
    parse_decode_diplomatic_text,
    parse_lasry_decode_key,
    parse_morosini_meister40_key,
    parse_pallotto_merged_key,
    read_decode_text,
)
from benchmarks.paper.export import (
    _e2_panel1_and_2,  # pyright: ignore[reportPrivateUsage]
    _md_and_tex_t2,  # pyright: ignore[reportPrivateUsage]
)
from benchmarks.paper.export_specs import (
    _sa_ceiling_val,  # pyright: ignore[reportPrivateUsage]
    build_table_d2,
    build_table_e2_archival,
    build_table_t2,
    find_ceiling_violations,
)
from benchmarks.paper.extra_inputs import compute_shared_witness_weights
from benchmarks.paper.historical import (
    HistoricalDataset,
    grade_historical_paths,
    load_morosini_r31,
    run_historical_benchmark,
)
from benchmarks.paper.job_payloads import (
    is_obj_dict,
    is_obj_list,
    job_identity,
    saved_job_mismatches,
    saved_job_missing_metrics,
)
from benchmarks.paper.paper_plan import DATASET_REVISIONS, build_paper_plan
from benchmarks.paper.replicate_modal import (
    H100_USD_PER_SEC,
    _WavePoolTracker,  # pyright: ignore[reportPrivateUsage]
)
from benchmarks.paper.sa_baselines import count_cross_passage_ngrams
from cipher_methods.fast_gpu.sdk import CipherConfig


def test_diplomatic_parser_edge_cases_and_guards() -> None:
    """Verify multiline tags, catchwords, doubts, lacunae, alternatives, and fail-closed guards."""
    raw = (
        "\ufeff#CATALOG NAME: Test 1628\r\n"
        "<CLEARTEXT IT 14 Maggio 1628\r"
        "line two with 9 8 7 digits>\n"
        "<CATCHWORD 3 4>\n"
        "0 2  5? ? 9/0? 3_6_2_ = 7\n"
        "8\n"
        "< 1 2 7 ? 1 7 5 8 >\n"
    )
    res_break = parse_decode_diplomatic_text(
        raw, record_id="RTEST", break_on_newline=True, alternative_policy="break"
    )
    assert res_break.passages == ("025", "3627", "8")
    assert res_break.retained_digits == 8
    assert res_break.clean_digits == 4
    assert res_break.doubtful_digits == 1
    assert res_break.marked_digits == 3
    assert res_break.unknown_breaks == 1
    assert res_break.masked_alternatives == 1
    assert res_break.ignored_punctuation == 1
    assert res_break.double_space_gaps == 1
    assert res_break.excluded_cleartext_tags == 1
    assert res_break.excluded_catchword_tags == 1
    assert res_break.excluded_angle_notes == 1
    assert res_break.excluded_tag_digits == 18

    # Alternative policy "first" keeps only the first digit, never both digits ("90").
    res_first = parse_decode_diplomatic_text(
        "1 9/0? 2\n", record_id="RALT", alternative_policy="first"
    )
    assert res_first.passages == ("192",)
    assert res_first.retained_digits == 3 and res_first.doubtful_digits == 1

    # Reject HTML/login pages, unrecognized angle tags, unclosed tags, and unknown tokens.
    with pytest.raises(ValueError, match="HTML/login"):
        parse_decode_diplomatic_text(
            "<!DOCTYPE html><html><body>Login</body></html>", record_id="X"
        )
    with pytest.raises(ValueError, match="Unrecognized angle tag"):
        parse_decode_diplomatic_text("<BOGUS 1 2>\n1 2\n", record_id="X")
    with pytest.raises(ValueError, match="Unclosed angle tag"):
        parse_decode_diplomatic_text("<CLEARTEXT IT open\n", record_id="X")
    with pytest.raises(ValueError, match="Unrecognized diplomatic token"):
        parse_decode_diplomatic_text("1 2 FOOBAR 3\n", record_id="X")

    # Explicit opt-in handles R182-style unclosed final cleartext tag.
    res_eof = parse_decode_diplomatic_text(
        "1 2 3\n<CLEARTEXT IT tail 1736",
        record_id="R182",
        allow_unclosed_eof_cleartext=True,
    )
    assert res_eof.passages == ("123",) and res_eof.unclosed_cleartext_tags == 1


@given(
    rows=st.lists(
        st.lists(
            st.sampled_from(["0", "1", "2", "3?", "4_", "5?__", "?", "7/8?"]),
            min_size=1,
            max_size=12,
        ),
        min_size=1,
        max_size=8,
    )
)
@settings(max_examples=40, deadline=None)
def test_diplomatic_parser_reconciliation_property(rows: list[list[str]]) -> None:
    """Every emitted glyph is a bare ASCII digit and position counts reconcile identically."""
    text = "\n".join(" ".join(r) for r in rows) + "\n"
    res = parse_decode_diplomatic_text(text, record_id="PROP", alternative_policy="break")
    assert sum(len(p) for p in res.passages) == res.retained_digits
    assert all(p and p.isdigit() for p in res.passages)
    exp_unknowns = sum(tok == "?" for r in rows for tok in r)
    exp_alts = sum("/" in tok for r in rows for tok in r)
    exp_digits = sum(tok != "?" and "/" not in tok for r in rows for tok in r)
    assert res.unknown_breaks == exp_unknowns
    assert res.masked_alternatives == exp_alts
    assert res.retained_digits == exp_digits


def test_key_parsers_exclude_punctuation_and_normalize_uv(tmp_path: Path) -> None:
    """Lasry key parser drops punctuation rows instead of turning them into gold nulls."""
    lasry_p = tmp_path / "lasry.txt"
    lasry_p.write_text(
        "#KEY: reconstructed\n"
        "7 - <NULL>\n"
        "25 - ;\n"
        "05|20 - a\n"
        "09|35 - u|v\n"
        "36 - chi\n",
        encoding="utf-8",
    )
    key, stats = parse_lasry_decode_key(lasry_p)
    assert key == {"7": "", "05": "a", "20": "a", "09": "u", "35": "u", "36": "chi"}
    assert "25" not in key and stats["excluded_punctuation_entries"] == 1

    pal_p = tmp_path / "pallotto.txt"
    pal_p.write_text(
        "#Merged key\n1 null\n8 null\n04 u/v\n766 perché\n999 V.S. Illma (Full Title)\n",
        encoding="utf-8",
    )
    pkey, pstats = parse_pallotto_merged_key(pal_p)
    assert pkey == {"1": "", "8": "", "04": "u", "766": "perche", "999": "vsillma"}
    assert pstats["witness_null_entries"] == 2


def test_real_decode_groupb_archives_and_r215_fixture() -> None:
    """Real local Pallotto, Nunzio, Acciaiuoli, and Morosini Meister-40 archives reconcile."""
    by_key = {s.key: s for s in check_local_inputs()}
    needed = ("pallotto_1628", "nunzio_1736", "acciaiuoli_1757", "morosini_meister40", "branicki")
    if not all(by_key[k].ready for k in needed):
        pytest.skip("Local DECODE Group B archives not present")

    # Exact R215 reconciliation fixture.
    r215 = by_key["pallotto_1628"].resolved_path / "docs" / "DOC_R215_D1504_1504.txt"
    r215_raw = r215.read_text(encoding="utf-8", errors="replace")
    p_line = parse_decode_diplomatic_text(r215_raw, record_id="R215", break_on_double_space=False)
    p_dbl = parse_decode_diplomatic_text(r215_raw, record_id="R215", break_on_double_space=True)
    assert (p_line.cipher_rows, p_line.retained_digits, p_line.doubtful_digits) == (113, 6905, 51)
    assert (p_line.unknown_breaks, p_line.double_space_gaps, len(p_line.passages)) == (11, 98, 121)
    assert (len(p_dbl.passages), p_dbl.retained_digits) == (219, 6905)

    pal = load_pallotto_1628()
    assert len(pal.witness_key) == 124
    assert pal.witness_key["1"] == "" and pal.witness_key["8"] == ""
    assert int(pal.realized_stats["clean_digits"]) == 62079
    assert not any("R219" in p or "R229" in p or "R230" in p for p in pal.source_paths)

    nun = load_nunzio_1736()
    assert len(nun.witness_key) == 60
    assert nun.witness_key["7"] == "" and "25" not in nun.witness_key
    assert int(nun.realized_stats["retained_digits"]) == 17883

    acc = load_acciaiuoli_1757()
    assert len(acc.witness_key) == 65 and acc.witness_key["6"] == ""
    # Exact continuous-folio passage checks on real DECODE records.
    assert acc.witness_plain_passages is not None and len(acc.witness_plain_passages) == 3
    assert len(acc.eval_passages) == 3
    assert "2538" in acc.eval_passages[2]
    assert tuple(len(p) for p in acc.witness_plain_passages) == (108, 342, 462)
    assert acc.witness_plain_passage_groups == ((0,), (1,), (2,))

    mor = load_morosini_r31(require_meister40=True)
    assert len(mor.witness_key) == 178
    assert mor.witness_key["8"] == "" and mor.witness_key["89"] == ""
    assert "42" not in mor.witness_key and "49" not in mor.witness_key
    assert "legacy_34" in mor.secondary_witness_keys
    assert len(mor.secondary_witness_keys["legacy_34"]) == 34
    leg_w = compute_shared_witness_weights(
        replace(mor, witness_key=mor.secondary_witness_keys["legacy_34"])
    )
    assert sum(leg_w.values()) == 3774


def test_leaf_grouped_cer_no_cross_leaf_edits_and_blindness_invariance() -> None:
    """Leaf-grouped CER concatenates strictly within leaves and witness changes never alter fits."""
    ds = HistoricalDataset(
        name="synth_124",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=("102030710209999", "203010720309999", "10302071030"),
        val_passages=("1020309999",),
        eval_passages=("10", "20", "30", "10"),
        symbol_table={str(d): str(d) for d in range(10)},
        witness_key={"10": "a", "20": "e", "30": "ch", "7": "", "9999": "imperatore"},
        witness_plain_text=None,
        witness_plain_passages=("ae", "cha"),
        witness_plain_passage_groups=((0, 1), (2, 3)),
        source_paths=(),
        realized_stats={},
        secondary_witness_keys={"sub_2": {"10": "a", "7": ""}},
    )
    # Leaf 1 pred ("ae") vs gold ("ae") = 0 edits; Leaf 2 pred ("ch"+"a") vs gold ("cha") = 0 edits.
    pg_ok = grade_historical_paths(
        ds,
        [[("10", "a"), ("20", "e"), ("7", ""), ("30", "ch")]],
        [[("10", "a")], [("20", "e")], [("30", "ch")], [("10", "a")]],
    )
    assert pg_ok.witness_cer_orth == 0.0 and pg_ok.witness_cer_gold_chars == 5
    assert len(pg_ok.witness_cer_leaf_details) == 2
    assert pg_ok.witness_cer_leaf_details[0].gold_chars == 2
    assert pg_ok.witness_cer_leaf_details[1].pred_text == "cha"
    assert pg_ok.key_grade is not None
    assert pg_ok.key_grade.matched_types_orth == 4 and pg_ok.key_grade.gradable_types == 5
    assert pg_ok.key_grade.matched_null_types == 1 and pg_ok.key_grade.witness_null_types == 1
    assert "sub_2" in pg_ok.secondary_key_grades
    assert pg_ok.secondary_key_grades["sub_2"].matched_types_orth == 2

    # Swapping characters across leaves must incur edits (2 per leaf = 4 edits, not 2!).
    pg_cross = grade_historical_paths(
        ds,
        [[("10", "a")]],
        [[("30", "ch")], [("10", "a")], [("10", "a")], [("20", "e")]],
    )
    assert pg_cross.witness_cer_orth_edit_errors is not None
    assert pg_cross.witness_cer_orth_edit_errors >= 4

    # Witness blindness invariance: stripping all witnesses produces identical solution & map.
    ref_words = ("a", "e", "ch", "ae", "cha", "ache", "che", "ea") * 40
    cfg = CipherConfig(
        device="cpu",
        lm_order=2,
        starts=2,
        max_updates=4,
        seed=7,
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
    )
    ds_blind = replace(
        ds,
        witness_key={},
        witness_plain_passages=None,
        witness_plain_passage_groups=None,
        secondary_witness_keys={},
    )
    res_with = run_historical_benchmark(ds, ref_words, cfg)
    res_without = run_historical_benchmark(ds_blind, ref_words, cfg)
    assert res_with.solution is not None and res_without.solution is not None
    assert res_with.solution.best_start == res_without.solution.best_start
    assert res_with.solution.paths == res_without.solution.paths
    assert dict(res_with.frozen_train_map) == dict(res_without.frozen_train_map)


def test_tokenizer_coverage_ceilings_fail_closed_and_export_invariants() -> None:
    """Verify SentencePiece coverage, normalized ceilings, ceiling violations, and T2/E2 rules."""
    # Unigram segmentation round-trips byte-for-byte including unseen digits and 1-digit nulls.
    train_p = ("01234567890123456789" * 5, "01230123456745678989" * 4)
    seg = train_sentencepiece_segmenter(train_p, model_type="unigram", vocab_size=96, max_width=4)
    spaced, offs = segment_passages(("012345", "9", "0123x9"), seg)
    for raw, sp_str, doc_offs in zip(("012345", "9", "0123x9"), spaced, offs, strict=True):
        toks = sp_str.split()
        assert "".join(toks) == raw
        assert all(1 <= len(t) <= 4 for t in toks)
        assert [raw[lo:hi] for lo, hi in doc_offs] == toks

    # Cross-passage 5-gram exact formula.
    assert count_cross_passage_ngrams(["a b c", "d e f"], order=5) == 2
    assert count_cross_passage_ngrams(["a b c d e", "f g h i j"], order=5) == 4
    assert sum(ctts_letter_capacities(["abcde"] * 10, max_homophones=7).values()) <= 130

    # Normalized Grade-B ceiling handles accented single letters and u/v folding identically.
    c1 = compute_grade_b_single_letter_ceiling(
        {"1": "è", "2": "che", "3": ""}, {"1": 5, "2": 3, "3": 2}, allow_nulls=False
    )
    c1n = compute_grade_b_single_letter_ceiling(
        {"1": "è", "2": "che", "3": ""}, {"1": 5, "2": 3, "3": 2}, allow_nulls=True
    )
    assert c1 == pytest.approx(0.5) and c1n == pytest.approx(0.7)

    # _sa_ceiling_val chooses C_1 for CTTS/null-off CT2 and C_{1+eps} only for null-on CT2.
    rec_ctts = {
        "run_id": "bad_ctts",
        "solver": "ctts",
        "arm": "ctts_p7",
        "ceiling_single_letter": 0.50,
        "ceiling_single_letter_with_nulls": 0.70,
        "key_shared_tok_orth": 0.60,
    }
    rec_ct2_on = {
        "run_id": "ok_ct2_on",
        "solver": "ct2",
        "arm": "ct2_nulls_on",
        "sa_settings": {"use_nulls": True},
        "ceiling_single_letter": 0.50,
        "ceiling_single_letter_with_nulls": 0.70,
        "key_shared_tok_orth": 0.60,
    }
    assert _sa_ceiling_val(rec_ctts) == pytest.approx(0.50)
    assert _sa_ceiling_val(rec_ct2_on) == pytest.approx(0.70)
    viols = find_ceiling_violations([rec_ctts, rec_ct2_on])
    assert len(viols) == 1 and "bad_ctts" in viols[0]

    # Fail-closed input readiness on unregistered regimes and missing status keys.
    with pytest.raises(ValueError, match="Unregistered historical benchmark regime"):
        required_input_keys_for_job("sec5_historical", "unknown_cipher_xyz", "italian_tuscan_100k")
    miss = missing_inputs_for_job("sec5_historical", "pallotto_1628", "italian_tuscan_100k", {})
    assert {m.key for m in miss} == {"pallotto_1628", "italian_tuscan"}

    # Export fixes: T2 excludes stale Sforza/Bazin, T2 TeX has Arm, E2 keeps 0.0 ceiling.
    records = [
        {
            "run_id": "p_histb_pallotto_1628_em",
            "group": "historical-b",
            "regime": "pallotto_1628",
            "solver": "joint-em",
            "arm": "grade_b",
            "tables": ["T2_B", "E2"],
            "effective_max_unit_length": 4,
            "witness_null_types": 2,
            "matched_null_types": 2,
            "false_positive_null_types": 0,
            "ceiling_single_letter_with_nulls": 0.0,
            "ceiling_single_letter": 0.5,
        },
        {
            "run_id": "p_histb_bazin_ctts",
            "group": "historical-b",
            "regime": "bazin",
            "solver": "ctts",
            "arm": "ctts_p7",
            "tables": ["T2_B", "E2"],
            "key_type_orth": 0.955,
        },
    ]
    t2 = build_table_t2(records)
    assert [r["cipher"] for r in t2] == ["pallotto_1628"]
    _, t2_tex = _md_and_tex_t2(t2)
    assert "grade\\_b" in t2_tex
    e2 = build_table_e2_archival(records)
    gb_raw = e2["grade_b_secondary"]
    nr_raw = e2["null_recovery"]
    assert is_obj_list(gb_raw) and is_obj_list(nr_raw)
    gb_list = [r for r in gb_raw if is_obj_dict(r)]
    nr_list = [r for r in nr_raw if is_obj_dict(r)]
    md1, _, md2, _ = _e2_panel1_and_2(gb_list, nr_list)
    assert any("0.0" in ln for ln in md1)
    assert any("pallotto_1628" in ln for ln in md2)


@given(
    lens=st.lists(st.integers(min_value=1, max_value=12), min_size=1, max_size=8),
)
@settings(max_examples=30, deadline=None)
def test_cross_passage_5grams_property(lens: list[int]) -> None:
    """Cross-passage 5-grams equals max(0, N-4) - sum(max(0, n_i-4))."""
    passages = [" ".join(f"T{i}" for i in range(n)) for n in lens]
    expected = max(0, sum(lens) - 4) - sum(max(0, n - 4) for n in lens)
    assert count_cross_passage_ngrams(passages, order=5) == expected


def test_round2_consensus_regressions(tmp_path: Path) -> None:
    """Regression suite locking every Round 2 finding (#1-#11)."""
    # #1: dataset_revision rejects stale Morosini JSONs; missing Meister key raises FileNotFound.
    pplan = build_paper_plan("paper")
    mor_job = next(j for j in pplan.jobs if j.run_id == "p_histb_morosini_em")
    stale_mor = tmp_path / "p_histb_morosini_em.json"
    ident = job_identity(pplan, mor_job)
    assert ident["dataset_revision"] == DATASET_REVISIONS["morosini"]
    stale_no_rev = {k: v for k, v in ident.items() if k != "dataset_revision"}
    stale_mor.write_text(json.dumps(stale_no_rev), encoding="utf-8")
    assert any("dataset_revision" in m for m in saved_job_mismatches(stale_mor, pplan, mor_job))
    assert "secondary_key_grades.legacy_34" in saved_job_missing_metrics(
        {**ident, "wall_seconds": 10.0, "key_type_orth": 0.5}, mor_job
    )
    # Portable missing-Meister check (provides its own temp R31 so it works on any checkout).
    tmp_bran = tmp_path / "branicki"
    r31_p = tmp_bran / "morosini-1587" / "transcription" / "R31_digits.txt"
    r31_p.parent.mkdir(parents=True)
    r31_p.write_text("01 02 03\n04 05 06\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Meister"):
        load_morosini_r31(branicki_dir=tmp_bran, meister40_path=tmp_path / "missing_meister.py")

    # #2 & #10: break_on_newline=False breaks across cleartext tags, overlapping double spaces,
    # and strict tag prefix check (<NOTEBOOK 22> rejected).
    cont = parse_decode_diplomatic_text(
        "1\n<CLEARTEXT IT prose>\n2\n9  1  7\n",
        record_id="RCONT",
        break_on_newline=False,
    )
    assert cont.passages == ("1", "2917")
    assert cont.double_space_gaps == 2
    with pytest.raises(ValueError, match="Unrecognized angle tag"):
        parse_decode_diplomatic_text("<NOTEBOOK 22>\n1 2\n", record_id="RNOTE")

    # #3: opaque 4-digit nomenclators & punctuation do not pollute Nunzio/Acciaiuoli weights.
    nun_ds = HistoricalDataset(
        name="nun_opaque",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=("176525",),
        val_passages=("05",),
        eval_passages=("05",),
        symbol_table={str(d): str(d) for d in range(10)},
        witness_key={"7": "", "65": "e", "05": "a"},
        witness_plain_text=None,
        source_paths=(),
        realized_stats={},
        witness_opaque_code_prefixes=(("1", 4),),
        witness_opaque_codes=frozenset({"25"}),
    )
    assert compute_shared_witness_weights(nun_ds) == {"7": 0, "65": 0, "05": 0}
    acc_ds = HistoricalDataset(
        name="acc_opaque",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=("2759",),
        val_passages=("75",),
        eval_passages=("75",),
        symbol_table={str(d): str(d) for d in range(10)},
        witness_key={"6": "", "75": "e"},
        witness_plain_text=None,
        source_paths=(),
        realized_stats={},
        witness_opaque_code_prefixes=(("2", 4),),
        witness_opaque_forbidden_inner="6",
    )
    assert compute_shared_witness_weights(acc_ds) == {"6": 0, "75": 0}

    # #4: strict cp1252 decode succeeds without U+FFFD replacement characters.
    cp_file = tmp_path / "cp1252.txt"
    cp_file.write_bytes(b"#HEADER\n<CLEARTEXT IT l\x92uomo>\n1 2\n")
    decoded_cp = read_decode_text(cp_file)
    assert "\ufffd" not in decoded_cp and "\u2019" in decoded_cp

    # #5: conflicting Lasry rows & non-string Meister AST values fail loudly.
    bad_lasry = tmp_path / "conflict.txt"
    bad_lasry.write_text("05 - a\n05 - b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        parse_lasry_decode_key(bad_lasry)
    bad_m40 = tmp_path / "bad_m40.py"
    bad_m40.write_text('LET = {"01": 123}\nALT = {}\nNOM = {}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-string"):
        parse_morosini_meister40_key(bad_m40)

    # #6: missing Sforza edit counts fail metrics; duplicate pool fails; missing SA ceiling fails.
    sf_job = next(j for j in pplan.jobs if j.run_id == "p_histb_sforza_r5488_ct2")
    assert "witness_cer_orth_edit_errors" in saved_job_missing_metrics(
        {**job_identity(pplan, sf_job), "wall_seconds": 5.0, "witness_cer_orth": 0.12}, sf_job
    )
    ceva_ct2 = next(j for j in pplan.jobs if j.run_id == "p_histb_ceva_ct2")
    assert "ceiling_single_letter" in saved_job_missing_metrics(
        {**job_identity(pplan, ceva_ct2), "wall_seconds": 5.0, "key_type_orth": 0.1}, ceva_ct2
    )
    assert find_ceiling_violations(
        [{"run_id": "no_ceil_sa", "solver": "ctts", "key_shared_tok_orth": 0.99}]
    )
    dup_sforza = [
        {
            "profile": "paper",
            "regime": "sforza_r5488",
            "solver": "ct2",
            "arm": "ct2_nulls_on",
            "witness_cer_orth_edit_errors": 10,
            "witness_cer_gold_chars": 100,
        },
        {
            "profile": "paper",
            "regime": "sforza_r5488",
            "solver": "ct2",
            "arm": "ct2_nulls_on",
            "witness_cer_orth_edit_errors": 20,
            "witness_cer_gold_chars": 100,
        },
    ]
    with pytest.raises(ValueError, match="Duplicate sforza_r5488"):
        build_table_e2_archival(dup_sforza)

    # #7: startup overhead is never clipped to execution headroom.
    tr = _WavePoolTracker(H100_USD_PER_SEC)
    ov_s, _ = tr.charge_wave_overhead(
        wave_wall_s=1530.0, sum_ok_s=1495.0, ok_count=1, fail_count=0, active_c=1, max_cap_s=1500.0
    )
    assert ov_s == pytest.approx(35.0)

    # #9: positive T2 roster, applicable ceiling display, E2 Panel 2 Arm in TeX, A2 deduplication.
    assert build_table_t2([{"run_id": "x", "regime": "invented_cipher", "tables": ["T2_B"]}]) == []
    ceva_row = {
        "cipher": "ceva",
        "solver": "ct2",
        "arm": "ct2_nulls_on",
        "sa_settings": {"use_nulls": True},
        "ceiling_single_letter": 0.6849,
        "ceiling_single_letter_with_nulls": 0.8266,
    }
    t2_md, _ = _md_and_tex_t2([ceva_row])
    assert any("| 82.7 | 68.5 / 82.7 |" in ln for ln in t2_md)
    _, _, _, e2_tex2 = _e2_panel1_and_2(
        [],
        [
            {
                "cipher": "ceva",
                "solver": "joint-em",
                "arm": "sp_unigram_w4",
                "witness_null_types": 10,
                "matched_null_types": 2,
                "false_positive_null_types": 1,
            }
        ],
    )
    assert "sp\\_unigram\\_w4" in e2_tex2[0]
    a2 = build_table_d2(
        [
            {"run_id": "p_histb_borg_em", "group": "historical-b", "regime": "borg",
             "arm": "grade_b", "tables": ["A2"]},
            {"run_id": "p_kp4_borg_em", "group": "classic-kp", "regime": "borg",
             "arm": "kp4_general", "tables": ["A2"]},
        ]
    )
    assert len(a2) == 1 and a2[0]["run_id"] == "p_histb_borg_em"

    # #11: historical preflight checks historical regimes before prefix routing & rejects bad ref.
    with pytest.raises(ValueError, match="Unregistered historical benchmark regime"):
        required_input_keys_for_job("sec5_historical", "lampeter_typo", "italian_tuscan_100k")
    with pytest.raises(ValueError, match="Unregistered reference tag"):
        required_input_keys_for_job("sec5_historical", "pallotto_1628", "bad_ref")
    with pytest.raises(ValueError, match="Unregistered reference tag"):
        required_input_keys_for_job("sec5_grade_a", "lampeter_null0", "bad_ref")
    assert "italian_tuscan" in required_input_keys_for_job("sec5_historical", "pallotto_1628", "")


def test_round3_consensus_regressions(tmp_path: Path) -> None:
    """Regression suite locking every Round 3 finding (#1-#8)."""
    from benchmarks.paper.export_specs import applicable_historical_ceiling
    from benchmarks.paper.replicate_modal import _fit_wave_budget  # pyright: ignore[reportPrivateUsage]

    # #1: startup reserve before dispatch + failed-wave startup overhead settlement.
    assert _fit_wave_budget(
        1, max_workers=1, job_timeout=600, min_job_seconds=20,
        rate_per_sec=H100_USD_PER_SEC, remaining_usd=0.78,
    ) == (1, 544)
    tr = _WavePoolTracker(H100_USD_PER_SEC)
    ov_fail, _ = tr.charge_wave_overhead(
        wave_wall_s=1020.0,
        sum_ok_s=0.0,
        ok_count=0,
        fail_count=1,
        active_c=1,
        max_cap_s=600.0,
        fail_charged_s=605.0,
    )
    assert ov_fail == pytest.approx(415.0)

    # #4: cross-category punctuation/letter conflict and duplicate Meister LET conflict raise.
    conflict_punct = tmp_path / "punct_conflict.txt"
    conflict_punct.write_text("25 - ;\n25 - a\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        parse_lasry_decode_key(conflict_punct)
    dup_m40 = tmp_path / "dup_m40.py"
    dup_m40.write_text('LET = {"a": "01", "b": "01"}\nALT = {}\nNOM = {}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting"):
        parse_morosini_meister40_key(dup_m40)

    # #5: contradictory CER ratio, incomplete Acciaiuoli leaves, missing shared metric, and
    # partial Morosini secondary cohort all fail saved_job_missing_metrics.
    pplan = build_paper_plan("paper")
    sf_job = next(j for j in pplan.jobs if j.run_id == "p_histb_sforza_r5488_ct2")
    assert "witness_cer_orth_ratio" in saved_job_missing_metrics(
        {
            **job_identity(pplan, sf_job),
            "wall_seconds": 5.0,
            "witness_cer_orth": 0.1169,
            "witness_cer_orth_edit_errors": 100,
            "witness_cer_gold_chars": 1300,
        },
        sf_job,
    )
    acc_job = next(j for j in pplan.jobs if j.run_id == "p_histb_acciaiuoli_1757_ctts")
    miss_acc = saved_job_missing_metrics(
        {
            **job_identity(pplan, acc_job),
            "wall_seconds": 60.0,
            "key_type_orth": 0.05,
            "key_tok_orth": 0.1,
            "key_shared_tok_orth": None,
            "ceiling_single_letter": 0.64,
            "witness_cer_orth": 0.5,
            "witness_cer_orth_edit_errors": 1,
            "witness_cer_gold_chars": 2,
            "witness_cer_leaf_details": [{"leaf_index": 0, "gold_chars": 2, "edit_errors_orth": 1}],
        },
        acc_job,
    )
    assert "key_shared_tok_orth" in miss_acc and "witness_cer_leaf_details" in miss_acc
    mor_job = next(j for j in pplan.jobs if j.run_id == "p_histb_morosini_em")
    assert "secondary_key_grades.legacy_34" in saved_job_missing_metrics(
        {
            **job_identity(pplan, mor_job),
            "wall_seconds": 10.0,
            "key_type_orth": 0.5,
            "key_tok_orth": 0.5,
            "key_shared_tok_orth": 0.5,
            "secondary_key_grades": {"legacy_34": {"type_accuracy_orth": 0.5}},
        },
        mor_job,
    )

    # #6: multi-letter EM applicable ceiling is None; T2 TeX includes Shared Tok & 1-Let Ceil;
    # Sforza does not pool EM runs with different starts/max_updates.
    assert applicable_historical_ceiling(
        {"solver": "joint-em", "effective_kp": 4, "ceiling_single_letter_with_nulls": 0.79}
    ) is None
    _, t2_tex = _md_and_tex_t2(
        [
            {
                "cipher": "pallotto_1628",
                "solver": "joint-em",
                "arm": "grade_b",
                "effective_kp": 4,
                "key_type_orth": 0.8,
                "key_shared_tok_orth": 0.8333,
                "ceiling_single_letter": 0.494,
                "ceiling_single_letter_with_nulls": 0.7892,
            }
        ]
    )
    assert "Shared Tok" in t2_tex and "83.3" in t2_tex
    mixed_em = [
        {
            "profile": "paper", "regime": "sforza_r5488", "solver": "joint-em",
            "arm": "grade_b", "starts": 1, "max_updates": 500,
            "witness_cer_orth_edit_errors": 10, "witness_cer_gold_chars": 100,
        },
        {
            "profile": "paper", "regime": "sforza_r5579", "solver": "joint-em",
            "arm": "grade_b", "starts": 250, "max_updates": 500,
            "witness_cer_orth_edit_errors": 20, "witness_cer_gold_chars": 100,
        },
    ]
    e2_mixed = build_table_e2_archival(mixed_em)
    given_m = e2_mixed["given_boundary_archival"]
    assert is_obj_list(given_m) and len(given_m) == 0

    # #7: adjacent tags keep prior digit joined across newline; <CLEARTEXTUAL rejected on R182.
    adj = parse_decode_diplomatic_text(
        "9\n1<NOTE a><NOTE b>2\n3\n", record_id="RADJ", break_on_newline=False
    )
    assert adj.passages == ("91", "23")
    with pytest.raises(ValueError, match="Unclosed angle tag"):
        parse_decode_diplomatic_text(
            "1 2\n<CLEARTEXTUAL typo", record_id="R182", allow_unclosed_eof_cleartext=True
        )

    # #6 (A2 fallback): existing saved rows without dataset_stats recover exact train/val counts.
    a2_fb = build_table_d2(
        [
            {
                "run_id": "p_classic_zodiac_408_em",
                "regime": "zodiac_408",
                "boundaries": "codes",
                "tables": ["A2"],
                "train_viterbi_code_width_hist": {"3": 340},
                "val_scored_positions": 68,
            },
            {
                "run_id": "p_histb_ceva_em",
                "regime": "ceva",
                "boundaries": "hidden",
                "tables": ["A2"],
                "train_viterbi_code_width_hist": {"1": 1048, "2": 6694, "3": 571, "4": 683},
                "val_scored_positions": 3418,
            },
        ]
    )
    by_c = {row["cipher"]: row for row in a2_fb}
    assert by_c["zodiac_408"]["train_glyphs"] == 340 and by_c["zodiac_408"]["val_glyphs"] == 68
    assert by_c["ceva"]["train_glyphs"] == 18881 and by_c["ceva"]["val_glyphs"] == 3418


def test_round4_consensus_regressions(tmp_path: Path) -> None:
    """Regression suite locking every Round 4 finding."""
    from time import perf_counter

    from benchmarks.paper.decode_groupb import (
        _verify_filed_weight_fp,  # pyright: ignore[reportPrivateUsage]
    )
    from benchmarks.paper.job_dispatch import DatasetStore, job_bundle_key_and_payload
    from benchmarks.paper.replicate_modal import (
        _WAVE_OVERHEAD_S,  # pyright: ignore[reportPrivateUsage]
        _iter_spawn_wave,  # pyright: ignore[reportPrivateUsage]
        _stream_em_wave,  # pyright: ignore[reportPrivateUsage]
        _WaveReconcileState,  # pyright: ignore[reportPrivateUsage]
    )

    # Blocker #1 + Round 5 #3: timeout or transport error cancels container; failed cancel flags
    # unreconciled state so further dispatch halts.
    class _TimeoutCall:
        def __init__(self, exc: Exception, *, fail_cancel: bool = False) -> None:
            self._exc = exc
            self._fail_cancel = fail_cancel
            self.cancelled: list[bool] = []

        def get(self, timeout: float | None = None, *, index: int = 0) -> dict[str, object]:
            _ = (timeout, index)
            raise self._exc

        def cancel(self, terminate_containers: bool = False) -> None:
            self.cancelled.append(terminate_containers)
            if self._fail_cancel:
                raise ConnectionError("cancel not acknowledged")

    tc = _TimeoutCall(TimeoutError("deadline exceeded"))
    out = list(_iter_spawn_wave([tc], deadline=perf_counter() + 150.0))
    assert len(out) == 1 and isinstance(out[0], TimeoutError)
    assert tc.cancelled == [True]

    tr_call = _TimeoutCall(ConnectionError("poll dropped"), fail_cancel=True)
    rec_state = _WaveReconcileState()
    out_tr = list(_iter_spawn_wave([tr_call], deadline=perf_counter() + 150.0, reconcile=rec_state))
    assert len(out_tr) == 1 and isinstance(out_tr[0], ConnectionError)
    assert tr_call.cancelled == [True] and rec_state.unreconciled is True

    # Blocker #2 + Round 5 #4: interrupted stream keeps full wave reservation as a floor.
    snapshots: list[tuple[float, float]] = []

    def _rec_persist(cum: float, unres: float, _s: float, _n: int) -> None:
        snapshots.append((cum, unres))

    def _interrupted_stream() -> object:
        yield {"run_id": "em_0", "payload": {"run_id": "em_0"}, "worker_wall_seconds": 20.0}
        raise RuntimeError("stream interrupted before settlement")

    with pytest.raises(RuntimeError, match="interrupted"):
        _stream_em_wave(
            [("em_0", b"x")],
            _interrupted_stream(),  # type: ignore[arg-type]
            jobs_dir=tmp_path / "int_jobs",
            current_timeout=90,
            total_items=1,
            done_cnt=0,
            max_usd=1.0,
            cum_usd=0.0,
            gpu_s_base=0.0,
            ledger_entries=[],
            failed_entries=[],
            persist_cb=_rec_persist,
        )
    last_cum, last_unres = snapshots[-1]
    assert last_cum == pytest.approx(20.0 * H100_USD_PER_SEC)
    assert last_cum + last_unres == pytest.approx(float(90 + _WAVE_OVERHEAD_S) * H100_USD_PER_SEC)

    # Result #1: tampered filed shared-weight vector raises ValueError.
    with pytest.raises(ValueError, match="filed shared-weight vector mismatch"):
        _verify_filed_weight_fp({"01": 10}, (11, "0000000000000000"), "Nunzio", tmp_path / "f.txt")

    # Result #2 + Round 5: 4-decimal CER precision (0.7342 vs 0.7346) and err_orth <= err_raw.
    pplan = build_paper_plan("paper")
    acc_job = next(j for j in pplan.jobs if j.run_id == "p_histb_acciaiuoli_1757_ctts")
    base_acc = {
        **job_identity(pplan, acc_job),
        "wall_seconds": 60.0,
        "key_type_orth": 0.03,
        "key_tok_orth": 0.05,
        "key_shared_tok_orth": 0.06,
        "ceiling_single_letter": 0.6426,
        "witness_cer": 0.7346,
        "witness_cer_edit_errors": 670,
        "witness_cer_orth": 0.7336,
        "witness_cer_orth_edit_errors": 669,
        "witness_cer_gold_chars": 912,
        "witness_cer_leaf_details": [
            {"leaf_index": 0, "gold_chars": 108, "edit_errors": 80, "edit_errors_orth": 80},
            {"leaf_index": 1, "gold_chars": 342, "edit_errors": 250, "edit_errors_orth": 250},
            {"leaf_index": 2, "gold_chars": 462, "edit_errors": 340, "edit_errors_orth": 339},
        ],
        "sa_meta": {
            "multi_run_count": 3,
            "multi_run_selected": 0,
            "multi_run_scores": [12.3, 11.8, 12.1],
        },
    }
    assert saved_job_missing_metrics(base_acc, acc_job) == []
    assert "witness_cer_ratio" in saved_job_missing_metrics(
        {**base_acc, "witness_cer": 0.7342}, acc_job
    )
    assert "witness_cer_orth_exceeds_raw" in saved_job_missing_metrics(
        {
            **base_acc,
            "witness_cer": 0.0,
            "witness_cer_edit_errors": 0,
            "witness_cer_leaf_details": [
                {"leaf_index": 0, "gold_chars": 108, "edit_errors": 0, "edit_errors_orth": 80},
                {"leaf_index": 1, "gold_chars": 342, "edit_errors": 0, "edit_errors_orth": 250},
                {"leaf_index": 2, "gold_chars": 462, "edit_errors": 0, "edit_errors_orth": 339},
            ],
        },
        acc_job,
    )

    # Result #3: duplicate AST dict literal key in Meister NOM raises ValueError.
    dup_nom = tmp_path / "dup_nom.py"
    dup_nom.write_text(
        'LET = {"a": "01"}\nALT = {}\nNOM = {"111": "re", "111": "papa"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate key '111'"):
        parse_morosini_meister40_key(dup_nom)

    # Result #4: empty reference_tag on sec5_historical packs italian_tuscan_100k cleanly.
    from attrs import evolve as dc_replace

    ceva_job = next(j for j in pplan.jobs if j.run_id == "p_histb_ceva_em")
    blank_ref_job = dc_replace(ceva_job, reference_tag="")
    store = DatasetStore(pplan)
    from unittest.mock import patch

    with (
        patch.object(store, "historical", return_value=object()),
        patch.object(store, "reference", return_value=("la", "corte")),
    ):
        bkey, bpay = job_bundle_key_and_payload(blank_ref_job, store)
    assert bkey == "hist:ceva:italian_tuscan_100k"
    assert is_obj_dict(bpay["refs"]) and "italian_tuscan_100k" in bpay["refs"]
