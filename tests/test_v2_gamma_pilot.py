"""Unit, property, oracle-differential, and P0 regression tests for v2 Gamma pilot."""

from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.paper import data_paths
from benchmarks.paper._v2_gamma_records import (
    GAMMA_PILOT_HARD_CAP_USD,
    GAMMA_PILOT_PACK_SCHEMA,
    GAMMA_PILOT_SPECS,
    GAMMA_PILOT_VAL_SMOOTHING,
    compute_gamma_pilot_reservation_usd,
)
from benchmarks.paper._v2_gamma_verify import (
    verify_gamma_pilot_pack_manifest,
    verify_gamma_pilot_receipt_dict,
)
from benchmarks.paper._v2_provenance import verify_pack_manifest_and_bytes
from benchmarks.paper.historical import (
    HistoricalDataset,
    NullGroupSpec,
    grade_historical_paths,
)
from benchmarks.paper.metrics import (
    OccurrenceSpan,
    grade_solution_paths,
    spans_from_paths,
)
from benchmarks.paper.v2_gamma_pilot import (
    _direct_null_group_breakdown,  # pyright: ignore[reportPrivateUsage]
    _estimate_full_gamma_from_pilot,  # pyright: ignore[reportPrivateUsage]
    _verify_segmented_offsets,  # pyright: ignore[reportPrivateUsage]
    _verify_split_coverage,  # pyright: ignore[reportPrivateUsage]
    evaluate_gamma_pilot_criteria,
)
from benchmarks.paper.v2_modal import (
    _reserve_exact_single_attempt_budget,  # pyright: ignore[reportPrivateUsage]
)
from cipher_methods.fast_gpu._wall2_tc import build_wall2_compact_operator
from cipher_methods.fast_gpu.char_trie import (
    build_atomic_escape_model,
    build_char_trie_lm,
    compile_reading_operator,
)
from cipher_methods.fast_gpu.optimizer import StartSummary
from cipher_methods.fast_gpu.sdk import (
    RESERVED_OOV_PROB,
    CipherConfig,
    _build_spaced_wall2_runs,  # pyright: ignore[reportPrivateUsage]
    _decode_wall2_passages,  # pyright: ignore[reportPrivateUsage]
    _decode_wall2_passages_with_stats,  # pyright: ignore[reportPrivateUsage]
    decode_solution_start,
    shuffle_ciphertext,
    solve_cipher,
)
from cipher_methods.fast_gpu.wall2_cohort import (
    Wall2CohortConfig,
    _score_val_starts,  # pyright: ignore[reportPrivateUsage]
)
from cipher_methods.fast_gpu.wall2_model import (
    Wall2Params,
    augment_wall2_params_reserved_oov,
    wall2_bruteforce_oracle,
    wall2_e_step,
)


@given(
    eta=st.floats(min_value=1e-9, max_value=0.25, allow_nan=False, allow_infinity=False),
    smoothing=st.floats(min_value=0.0, max_value=0.25, allow_nan=False, allow_infinity=False),
    n_codes=st.integers(min_value=1, max_value=6),
    n_units=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
@settings(max_examples=40, deadline=None)
def test_augment_wall2_params_preserves_simplex_invariants(
    eta: float, smoothing: float, n_codes: int, n_units: int, seed: int
) -> None:
    """Every column of augmented theta sums to 1.0 and OOV row equals eta."""
    rng = np.random.default_rng(seed)
    th = rng.dirichlet(np.ones(n_codes), size=n_units).T
    p = Wall2Params(theta=th, unit_weights=np.ones(n_units, dtype=np.float64))
    aug = augment_wall2_params_reserved_oov(p, eta=eta, smoothing=smoothing)
    assert aug.theta.shape == (n_codes + 1, n_units)
    assert np.allclose(aug.theta.sum(axis=0), 1.0, atol=1e-13)
    assert np.allclose(aug.theta[-1], eta, atol=1e-15)
    assert bool(np.all(aug.theta >= 0.0))


def test_masked_smoothing_preserves_column_norm_and_forbidden_entries() -> None:
    """Pinned smoothing normalizes every column to 1.0 while keeping forbidden entries at 0.0."""
    pin_mask = np.array(
        [[True, False, True], [False, True, True], [True, True, False]], dtype=np.bool_
    )
    th = np.array([[0.7, 0.0, 0.4], [0.0, 0.6, 0.6], [0.3, 0.4, 0.0]], dtype=np.float64)
    p = Wall2Params(theta=th, unit_weights=np.ones(3, dtype=np.float64))
    aug = augment_wall2_params_reserved_oov(
        p, eta=RESERVED_OOV_PROB, smoothing=GAMMA_PILOT_VAL_SMOOTHING, pin_mask=pin_mask
    )
    assert np.allclose(aug.theta.sum(axis=0), 1.0, atol=1e-13)
    assert np.all(aug.theta[:3][~pin_mask] == 0.0)
    assert np.all(aug.theta[:3][pin_mask] > 0.0)
    assert np.allclose(aug.theta[3], RESERVED_OOV_PROB, atol=1e-15)


def test_adjacent_mark_only_known_codes_and_oov_complete_with_smoothing() -> None:
    """Adjacent mark-only codes ('x c c x' and 'x c c z x') decode completely under eps=1e-6."""
    words = ["ab", "ba", "aba", "bab"] * 12
    lm = build_char_trie_lm(words, order=3, max_contexts=16, boundary_marks="optional")
    op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
    esc = build_atomic_escape_model(["x c x"])
    code_ids = {"x": 0, "c": 1}
    codes = ("x", "c")
    # Code 'c' (id=1) emits ONLY from explicit space unit '_' (index op.space_unit).
    th = np.zeros((2, op.num_units), dtype=np.float64)
    th[0, :] = 1.0
    th[0, op.space_unit] = 0.0
    th[1, op.space_unit] = 1.0
    params = Wall2Params(
        theta=th,
        unit_weights=np.ones(op.num_lexical_units, dtype=np.float64),
        p_mark=0.5,
        rho_null_mid=0.05,
        rho_null_space=0.05,
        rho_escape=0.0,
    )
    aug = augment_wall2_params_reserved_oov(
        params, eta=RESERVED_OOV_PROB, smoothing=GAMMA_PILOT_VAL_SMOOTHING
    )

    # 1) Seen-only adjacent mark-only passage triggers explicit seen fallback & decodes 4/4.
    runs_cc, occ_cc, _ = _build_spaced_wall2_runs(["x c c x"], code_ids, esc, unknown_code_id=2)
    ev_cc = wall2_e_step(op, runs_cc, occ_cc, aug, escape_mode="off")
    orc_cc = wall2_bruteforce_oracle(op, runs_cc[0], occ_cc, aug, escape_mode="off")
    assert math.isfinite(float(ev_cc.log_z[0]))
    assert abs(float(ev_cc.log_z[0]) - orc_cc.log_z) < 1e-11
    paths_cc, fb_cc = _decode_wall2_passages_with_stats(
        op,
        ["x c c x"],
        code_ids,
        codes,
        params,
        esc,
        max_code_length=1,
        boundaries="codes",
        escape_mode="off",
        reserved_oov_prob=RESERVED_OOV_PROB,
        val_smoothing=GAMMA_PILOT_VAL_SMOOTHING,
    )
    assert fb_cc == 1 and len(paths_cc[0]) == 4
    assert [t for t, _ in paths_cc[0]] == ["x", "c", "c", "x"]

    # 2) Adjacent mark-only codes + OOV ('x c c z x') decodes 5/5 with '?' strictly at OOV pos 3.
    runs_ccz, occ_ccz, _ = _build_spaced_wall2_runs(["x c c z x"], code_ids, esc, unknown_code_id=2)
    ev_ccz = wall2_e_step(op, runs_ccz, occ_ccz, aug, escape_mode="off")
    orc_ccz = wall2_bruteforce_oracle(op, runs_ccz[0], occ_ccz, aug, escape_mode="off")
    assert math.isfinite(float(ev_ccz.log_z[0]))
    assert abs(float(ev_ccz.log_z[0]) - orc_ccz.log_z) < 1e-11
    paths_ccz, fb_ccz = _decode_wall2_passages_with_stats(
        op,
        ["x c c z x"],
        code_ids,
        codes,
        params,
        esc,
        max_code_length=1,
        boundaries="codes",
        escape_mode="off",
        reserved_oov_prob=RESERVED_OOV_PROB,
        val_smoothing=GAMMA_PILOT_VAL_SMOOTHING,
    )
    assert fb_ccz == 0 and len(paths_ccz[0]) == 5
    assert [t for t, _ in paths_ccz[0]] == ["x", "c", "c", "z", "x"]
    assert paths_ccz[0][3] == ("z", "?")
    assert all(r != "?" for idx, (_, r) in enumerate(paths_ccz[0]) if idx != 3)


def test_seen_only_seven_token_fp64_tie_preserves_exact_ordinary_viterbi() -> None:
    """seed-2 & seed-3 counterexamples reproduce original Viterbi bit-for-bit."""
    words = ["aba", "bab", "ab", "ba"] * 12
    lm = build_char_trie_lm(words, order=3, max_contexts=16, boundary_marks="optional")
    op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
    esc = build_atomic_escape_model(["x y x y"])
    code_ids = {"x": 0, "y": 1}
    codes = ("x", "y")
    passage = "x y x y x y x"
    for seed in (2, 3, 7):
        rng = np.random.default_rng(seed)
        th = rng.dirichlet(np.ones(2), size=op.num_units).T
        params = Wall2Params(
            theta=th,
            unit_weights=np.ones(op.num_lexical_units, dtype=np.float64),
            p_mark=0.2,
            rho_null_mid=0.05,
            rho_null_space=0.07,
            rho_escape=0.0,
        )
        orig = _decode_wall2_passages(
            op, [passage], code_ids, codes, params, esc,
            max_code_length=1, boundaries="codes", escape_mode="off",
            reserved_oov_prob=0.0, val_smoothing=0.0,
        )
        res, fb = _decode_wall2_passages_with_stats(
            op, [passage], code_ids, codes, params, esc,
            max_code_length=1, boundaries="codes", escape_mode="off",
            reserved_oov_prob=RESERVED_OOV_PROB, val_smoothing=GAMMA_PILOT_VAL_SMOOTHING,
        )
        assert fb == 0 and res == orig


def test_batched_mixed_oov_val_scorer_matches_bruteforce_oracle_and_400_tok() -> None:
    """Batched _score_val_starts agrees with brute-force oracle and 400-tok + 2 OOV decodes 400."""
    words = ["aba", "bab", "ab", "ba"] * 12
    lm = build_char_trie_lm(words, order=3, max_contexts=16, boundary_marks="optional")
    op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
    esc = build_atomic_escape_model(["x y x y"])
    code_ids = {"x": 0, "y": 1}
    codes = ("x", "y")
    rng = np.random.default_rng(7)
    th = rng.dirichlet(np.ones(2), size=op.num_units).T
    params = Wall2Params(
        theta=th,
        unit_weights=np.ones(op.num_lexical_units, dtype=np.float64),
        p_mark=0.2,
        rho_null_mid=0.05,
        rho_null_space=0.07,
        rho_escape=0.0,
    )
    val_p = ["x z1 y z2 x"]
    val_runs, val_occ, _ = _build_spaced_wall2_runs(val_p, code_ids, esc, unknown_code_id=2)
    cop = build_wall2_compact_operator(op, device=torch.device("cpu"))
    cfg = Wall2CohortConfig(starts=1, max_updates=1, escape_mode="off")
    dummy_sum = StartSummary(
        index=0,
        status="capped",
        updates=1,
        stable_updates=0,
        objective=-1.0,
        lam=0.0,
        kkt_gap=0.0,
        dual_gap=0.0,
        held_residual=0.0,
        map_residual=0.0,
        objective_change=0.0,
        pieces=1.0,
        zero_face_escapes=0,
        null_fraction=0.0,
    )
    lz_t, _, floor_bpg = _score_val_starts(
        cop,
        val_runs,
        val_occ,
        val_p,
        esc,
        [params],
        [dummy_sum],
        cfg,
        1,
        reserved_oov_prob=RESERVED_OOV_PROB,
        val_smoothing=GAMMA_PILOT_VAL_SMOOTHING,
    )
    aug = augment_wall2_params_reserved_oov(
        params, eta=RESERVED_OOV_PROB, smoothing=GAMMA_PILOT_VAL_SMOOTHING
    )
    orc = wall2_bruteforce_oracle(op, val_runs[0], val_occ, aug, escape_mode="off")
    assert floor_bpg is None
    assert abs(lz_t[0] - orc.log_z) < 1e-11

    # 400-token + 2 unseen passage decodes all 400 tokens cleanly.
    toks_400 = ["x" if i % 2 == 0 else "y" for i in range(400)]
    toks_400[73] = "u_oov_1"
    toks_400[311] = "u_oov_2"
    dec_400 = _decode_wall2_passages(
        op,
        [" ".join(toks_400)],
        code_ids,
        codes,
        params,
        esc,
        max_code_length=1,
        boundaries="codes",
        escape_mode="off",
        reserved_oov_prob=RESERVED_OOV_PROB,
        val_smoothing=GAMMA_PILOT_VAL_SMOOTHING,
    )
    assert len(dec_400[0]) == 400 and [t for t, _ in dec_400[0]] == toks_400
    assert dec_400[0][73] == ("u_oov_1", "?") and dec_400[0][311] == ("u_oov_2", "?")


def test_solve_cipher_char_trie_reserved_oov_end_to_end_and_grading() -> None:
    """End-to-end char-trie solve handles mixed/all OOV, jumbles, replay, and grading."""
    ref = "ab ba ab ab ba ab ba ab ab ba " * 14
    train = "c01 c02 c01 c02 c01 c02 c01 c02 c01 c02 c01 c02"
    cfg = CipherConfig(
        max_code_length=3,
        max_unit_length=1,
        boundaries="codes",
        lm_order=3,
        starts=4,
        max_updates=12,
        mode="exact",
        regularization="pr1",
        constrain_mean_length=False,
        mean_length_policy="mdl",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
        allow_nulls=True,
        val_smoothing=GAMMA_PILOT_VAL_SMOOTHING,
        device="cpu",
        wave_size=2,
        seed=5,
        lm_topology="char_trie",
        char_contexts=16,
        boundary_marks="optional",
        escape_mode="off",
        code_oov_policy="reserved",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol_mix = solve_cipher(
            train, ref, val_ciphertext="c01 c02 z99 c02 c01",
            eval_ciphertext="c01 z99 z88 c02", config=cfg, decode_train=True,
        )
        sol_all = solve_cipher(train, ref, val_ciphertext="z99 z88 z77", config=cfg)

    assert sol_mix.codes == ("c01", "c02")
    assert sol_mix.val_scorable is True and math.isfinite(sol_mix.val_score)
    assert sol_mix.val_oov_tokens == 1 and sol_mix.eval_oov_tokens == 2
    assert [r for _, r in sol_mix.paths[0]][1:3] == ["?", "?"]
    dec_best = decode_solution_start(sol_mix, sol_mix.best_start, ["c01 z99 z88 c02"], ref, cfg)
    assert dec_best == sol_mix.paths
    jumbled = shuffle_ciphertext(["c01 z99 z88 c02"], boundaries="codes", seed=19)
    dec_shuf = decode_solution_start(sol_mix, sol_mix.best_start, jumbled, ref, cfg)
    assert [r == "?" for _, r in dec_shuf[0]] == [t not in sol_mix.codes for t, _ in dec_shuf[0]]

    # All-OOV validation gives exact constant 3 * ln(eta) and val_scorable=False.
    assert sol_all.val_scorable is False and sol_all.val_scores is not None
    expected_all = 3.0 * math.log(RESERVED_OOV_PROB)
    assert all(abs(sc - expected_all) < 1e-11 for sc in sol_all.val_scores)

    pred_spans = spans_from_paths(sol_mix.paths, boundaries="codes")
    gold_spans = (
        OccurrenceSpan(0, 0, 3, "c01", "a"),
        OccurrenceSpan(0, 3, 6, "z99", "b"),
        OccurrenceSpan(0, 6, 9, "z88", ""),
        OccurrenceSpan(0, 9, 12, "c02", "a"),
    )
    g_ctrl = grade_solution_paths(
        gold_spans, pred_spans, doc_lengths={0: 12},
        frozen_train_map={"c01": "a", "c02": "b"}, boundary_applicable=False,
    )
    assert g_ctrl.cer.unread_predictions == 2 and g_ctrl.occurrence.matched <= 2


def test_corrupt_per_passage_coverage_and_offsets_fail_strictly() -> None:
    """Malformed per-passage lengths (1 & 3 vs 2 & 2) and shifted offsets must fail."""
    assert not _verify_split_coverage(
        ["a b", "c d"], [[("a", "e")], [("b", "e"), ("c", "e"), ("d", "e")]],
        "codes", ("a", "b", "c", "d"), require_oov_placeholder=True,
    )
    assert not _verify_split_coverage(
        ["a z"], [[("a", "e"), ("z", "e")]], "codes", ("a",), require_oov_placeholder=True
    )
    assert _verify_split_coverage(
        ["a z"], [[("a", "e"), ("z", "?")]], "codes", ("a",), require_oov_placeholder=True
    )
    assert _verify_segmented_offsets(["abcd"], [[("ab", "e"), ("cd", "a")]], [[(0, 2), (2, 4)]])
    assert not _verify_segmented_offsets(["abcd"], [[("ab", "e"), ("cd", "a")]], [[(0, 2), (1, 4)]])
    assert not _verify_segmented_offsets(["abcd"], [[("ax", "e"), ("cd", "a")]], [[(0, 2), (2, 4)]])


def test_copiale_divider_only_prediction_fails_direct_roman_null_bar() -> None:
    """Predicting only ('longs', '_') counts 1 merged null but 0 direct Roman-letter nulls."""
    ds = HistoricalDataset(
        name="copiale_toy",
        grade="B",
        language="de",
        boundaries="codes",
        max_code_length=5,
        max_unit_length=1,
        train_passages=("a longs",),
        val_passages=("a longs",),
        eval_passages=("a longs",),
        symbol_table={"a": "a", "longs": "longs"},
        witness_key={"a": "", "longs": ""},
        witness_plain_text="",
        null_groups=(
            NullGroupSpec(group="roman_letter_nulls", codes=("a",)),
            NullGroupSpec(group="calligraphic_space_nulls", codes=("longs",)),
        ),
        source_paths=(),
        realized_stats={},
    )
    merged_p = [[("a", "e"), ("longs", "")]]
    raw_p = [[("a", "e"), ("longs", "_")]]
    merged_g = grade_historical_paths(ds, merged_p, merged_p)
    raw_g = grade_historical_paths(ds, raw_p, raw_p)
    assert merged_g.key_grade is not None and merged_g.key_grade.matched_null_types == 1
    assert raw_g.key_grade is not None and raw_g.key_grade.matched_null_types == 0
    bd = _direct_null_group_breakdown(ds, raw_g.frozen_train_map)
    assert bd["key_direct_roman_null_matched"] == 0
    assert bd["key_explicit_space_mark_matched"] == 1


@pytest.mark.skipif(
    not data_paths.resolve_lampeter_dir().is_dir(), reason="Requires Lampeter"
)
def test_cli_pack_fresh_interpreter_deserialization_and_shared_manifest_verifier(
    tmp_path: Path,
) -> None:
    """CLI pack uses canonical records and passes shared verify_pack_manifest_and_bytes."""
    pack_p = tmp_path / "pilot_pack.pkl"
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.paper.v2_gamma_pilot", "pack", "--out", str(pack_p)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    man = verify_pack_manifest_and_bytes(
        pack_p, expected_schema=GAMMA_PILOT_PACK_SCHEMA, require_clean_git=False
    )
    raw_items: list[tuple[str, bytes]] = pickle.loads(pack_p.read_bytes())
    verified_meta = verify_gamma_pilot_pack_manifest(
        man, raw_items, require_production_schedule=True
    )
    assert len(verified_meta) == 16

    # Deserialize inside a brand-new fresh Python interpreter (NOT __main__ v2_gamma_pilot).
    check_code = (
        "import gzip, pickle, sys; "
        "items = pickle.loads(open(sys.argv[1], 'rb').read()); "
        "obj = pickle.loads(gzip.decompress(items[0][1])); "
        "mod = type(obj).__module__; "
        "assert mod == 'benchmarks.paper._v2_gamma_records', mod; "
        "print(obj.spec.job_id, len(items))"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", check_code, str(pack_p)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc2.stdout.strip() == "g_a_l1_k101 16"


def test_fabricated_incomplete_receipts_and_missing_ledger_never_pass_go(tmp_path: Path) -> None:
    """Missing comparator, ledger, worker timings, or scientific grades cannot yield overall_go."""
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True)
    for sp in GAMMA_PILOT_SPECS:
        (jobs_dir / f"{sp.job_id}.json").write_text(
            json.dumps({"job_id": sp.job_id, "eval_complete_coverage": True, "val_scorable": True}),
            encoding="utf-8",
        )
    rep = evaluate_gamma_pilot_criteria(tmp_path, v1_jobs_dir=None)
    assert rep["overall_go"] is False
    assert rep["ledger_ok"] is False
    tv = rep["technical_validity"]
    sv = rep["scientific_viability"]
    ev = rep["economic_viability"]
    assert isinstance(tv, dict) and tv["passed"] is False
    assert isinstance(sv, dict) and sv["passed"] is False
    assert isinstance(ev, dict) and ev["passed"] is False
    # Verify class-by-class economic model responds to slow archival jobs (unlike 4-job proxy).
    fast_recs: dict[str, dict[str, object]] = {
        sp.job_id: {"worker_wall_seconds": 1.0} for sp in GAMMA_PILOT_SPECS
    }
    slow_recs: dict[str, dict[str, object]] = {
        sp.job_id: {"worker_wall_seconds": 1.0 if i < 4 else float(sp.timeout_s)}
        for i, sp in enumerate(GAMMA_PILOT_SPECS)
    }
    e_fast = _estimate_full_gamma_from_pilot(fast_recs, 2.0)
    e_slow = _estimate_full_gamma_from_pilot(slow_recs, 11.5)
    assert float(str(e_slow["projected_strengthened_182_total_usd"])) > float(
        str(e_fast["projected_strengthened_182_total_usd"])
    ) + 25.0
    # Unresolved reservation must force economic_viability.passed=False even with fast timings.
    for sp in GAMMA_PILOT_SPECS:
        (jobs_dir / f"{sp.job_id}.json").write_text(
            json.dumps({"job_id": sp.job_id, "worker_wall_seconds": 1.0}), encoding="utf-8"
        )
    (tmp_path / "spend_ledger.json").write_text(
        json.dumps(
            {
                "actual_usd": 2.0,
                "unresolved_reserved_usd": 0.5,
                "runs": [{"job_label": sp.job_id, "succeeded": True} for sp in GAMMA_PILOT_SPECS],
            }
        ),
        encoding="utf-8",
    )
    rep_unres = evaluate_gamma_pilot_criteria(tmp_path, v1_jobs_dir=None)
    ev_unres = rep_unres["economic_viability"]
    assert isinstance(ev_unres, dict) and ev_unres["passed"] is False
    assert rep_unres["overall_go"] is False


def test_exact_timeout_budget_guard_refuses_shortening_retries_and_bad_receipts(
    tmp_path: Path,
) -> None:
    """Budget guard never shortens timeouts, forbids retries, and rejects bad receipts."""
    ledger_p = tmp_path / "spend_ledger.json"
    ledger_p.write_text(
        json.dumps({"actual_usd": 11.0, "unresolved_reserved_usd": 0.0, "runs": []}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Exact-timeout budget refusal"):
        _reserve_exact_single_attempt_budget(
            tmp_path, hard_cap_usd=GAMMA_PILOT_HARD_CAP_USD, job_label="g_b_copiale", timeout_s=1500
        )
    # Unauthorized retry refusal.
    ledger_p.write_text(
        json.dumps(
            {
                "actual_usd": 1.0,
                "unresolved_reserved_usd": 0.0,
                "runs": [{"job_label": "g_a_l1_k101", "succeeded": False}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="unauthorized retry"):
        _reserve_exact_single_attempt_budget(
            tmp_path, hard_cap_usd=GAMMA_PILOT_HARD_CAP_USD, job_label="g_a_l1_k101", timeout_s=400
        )
    # Invalid receipt rejected immediately.
    bad_errs = verify_gamma_pilot_receipt_dict(
        {"job_id": "wrong_id", "starts": 2, "max_updates": 4, "eval_complete_coverage": False},
        job_id="g_a_l1_k101",
        expected_device="cuda",
        require_production_schedule=True,
    )
    assert len(bad_errs) >= 4
    assert abs(compute_gamma_pilot_reservation_usd() - 11.9552) < 1e-6
