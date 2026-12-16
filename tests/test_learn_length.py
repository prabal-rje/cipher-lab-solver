"""Unit and property-based tests for per-code PR1 budgets, per-lane target_pieces, and init.

File map:
- Weighted PR1 kernel parity: Hypothesis property tests against pure-PyTorch oracle.
- Per-lane target_pieces parity: exact match against separate scalar fits (exact & passages).
- Width-stratified starts & MDL budgets: simplex, determinism, and monotonicity invariants.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from cipher_methods.fast_gpu.engine import RunData, pr1_step, prepare_ngram
from cipher_methods.fast_gpu.hills import (
    analyze_hills,
    build_mdl_code_sigma,
    generate_starts,
    generate_width_stratified_starts,
)
from cipher_methods.fast_gpu.ngram import NgramLM, build_ngram_lm
from cipher_methods.fast_gpu.optimizer import (
    FastFitConfig,
    fit_cohort,
    solve_lambda_batch,
)
from cipher_methods.fast_gpu.reference import project_tilt_weighted_reference
from cipher_methods.fast_gpu.sdk import build_runs


def _tiny_unspaced_problem() -> tuple[NgramLM, list[RunData], tuple[str, ...]]:
    seqs = [("a", "b", "a", "c", "a", "b")] * 6 + [("b", "c", "a", "b", "c")] * 4
    lm = build_ngram_lm(seqs, ["a", "b", "c"], order=3, max_states=64, null_prior=0.1)
    passages = ["xyzyxyxy", "yzyxxyzy"]
    codes_set = {
        p[i : i + w] for p in passages for w in range(1, 4) for i in range(len(p) - w + 1)
    }
    codes = tuple(sorted(codes_set, key=lambda s: (len(s), s)))
    code_ids = {c: i for i, c in enumerate(codes)}
    runs = build_runs(passages, code_ids, max_code_length=3, boundaries="hidden")
    return lm, runs, codes


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    scale=st.floats(min_value=0.0, max_value=3.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=12, deadline=None)
def test_weighted_pr1_matches_reference_oracle(seed: int, scale: float) -> None:
    """Fused C++17 fast_pr1_project with per-code code_sigma matches pure-PyTorch oracle."""
    lm, runs, codes = _tiny_unspaced_problem()
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    rng = np.random.default_rng(seed)
    tilt = torch.tensor(
        rng.uniform(0.0, 2.0, size=(2, prep.occurrences, prep.units)), dtype=torch.float64
    )
    post = torch.tensor(
        rng.uniform(0.0, 1.0, size=(2, prep.occurrences, prep.units)), dtype=torch.float64
    )
    post[:, ::5, :] = 0.0
    code_sigma = build_mdl_code_sigma(
        codes, ["xyzyxyxy", "yzyxxyzy"], prep.units, length_scale=scale
    )
    if seed % 3 == 0:
        code_sigma[0] = 0.0

    got = pr1_step(prep, tilt, post, code_sigma=code_sigma)
    raw_codes = np.full(prep.occurrences, -1, dtype=np.int64)
    offsets = prep.arrays.code_offsets.numpy()
    occs = prep.arrays.code_occurrences.numpy()
    for cid in range(prep.codes):
        for pos in range(int(offsets[cid]), int(offsets[cid + 1])):
            raw_codes[int(occs[pos])] = cid
    ref_next, ref_gap, ref_sum = project_tilt_weighted_reference(raw_codes, tilt, post, code_sigma)
    torch.testing.assert_close(got.next_tilt, ref_next, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(got.dual_gap, ref_gap / float(prep.glyphs), rtol=1e-13, atol=1e-13)
    assert got.dual_gap_sum is not None
    torch.testing.assert_close(
        got.dual_gap_sum, ref_sum / float(prep.glyphs), rtol=1e-13, atol=1e-13
    )


def test_per_lane_target_pieces_matches_separate_scalar_fits() -> None:
    """Vector mean_lengths in fit_cohort & analyze_hills match independent scalar fits exactly."""
    lm, runs, codes = _tiny_unspaced_problem()
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    starts = generate_starts(len(codes), prep.units, 3, seed=42, kind="dirichlet")
    per_lane_l = torch.tensor([1.25, 1.80, 2.35], dtype=torch.float64)

    # 1. solve_lambda_batch vector vs scalar
    target_vec = float(prep.glyphs) / per_lane_l
    sol_vec = solve_lambda_batch(prep, starts, torch.zeros(3, dtype=torch.float64), target_vec)
    for b in range(3):
        sol_one = solve_lambda_batch(
            prep,
            starts[b : b + 1],
            torch.zeros(1, dtype=torch.float64),
            float(target_vec[b].item()),
        )
        torch.testing.assert_close(sol_vec.lam[b : b + 1], sol_one.lam, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(
            sol_vec.pieces[b : b + 1], sol_one.pieces, rtol=1e-12, atol=1e-12
        )

    # 2. fit_cohort vector vs scalar (exact mode with PR1 + learned nulls)
    cfg = FastFitConfig(
        mean_length=1.5,
        max_updates=18,
        mode="exact",
        regularization="pr1",
        zero_face_escape=True,
        learn_null_fraction=True,
        seed=11,
    )
    res_vec = fit_cohort(prep, starts, cfg, mean_lengths=per_lane_l)
    for b in range(3):
        cfg_b = FastFitConfig(
            mean_length=float(per_lane_l[b].item()),
            max_updates=18,
            mode="exact",
            regularization="pr1",
            zero_face_escape=True,
            learn_null_fraction=True,
            seed=11,
        )
        res_one = fit_cohort(prep, starts[b : b + 1], cfg_b)
        torch.testing.assert_close(res_vec.theta[b], res_one.theta[0], rtol=1e-11, atol=1e-11)
        assert abs(res_vec.summaries[b].objective - res_one.summaries[0].objective) < 1e-10
        assert abs(res_vec.summaries[b].pieces - res_one.summaries[0].pieces) < 1e-8

    # 3. analyze_hills wave slicing with wave_size=2 (splits 3 starts into 2 + 1)
    hills = analyze_hills(
        lm,
        runs,
        len(codes),
        starts,
        cfg,
        device="cpu",
        wave_size=2,
        mean_lengths=per_lane_l,
    )
    torch.testing.assert_close(hills.theta, res_vec.theta, rtol=1e-11, atol=1e-11)


def test_per_lane_target_pieces_in_passages_mode() -> None:
    """Vector mean_lengths work cleanly in mode='passages' SVRG + exact Stage 2."""
    lm, runs, codes = _tiny_unspaced_problem()
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    starts = generate_starts(len(codes), prep.units, 2, seed=9, kind="dirichlet")
    per_lane_l = torch.tensor([1.3, 2.2], dtype=torch.float64)
    cfg = FastFitConfig(
        mean_length=1.5,
        max_updates=12,
        stage1_updates=6,
        passages_per_batch=1,
        anchor_interval=3,
        mode="passages",
        regularization="pr1",
        seed=5,
    )
    res = fit_cohort(prep, starts, cfg, mean_lengths=per_lane_l)
    for b in range(2):
        expected_pcs = float(prep.glyphs) / float(per_lane_l[b].item())
        assert abs(res.summaries[b].pieces - expected_pcs) < 1e-6


@given(
    seed=st.integers(min_value=0, max_value=10_000),
    count=st.integers(min_value=2, max_value=12),
    units=st.integers(min_value=2, max_value=8),
)
@settings(max_examples=15, deadline=None)
def test_width_stratified_starts_simplex_and_monotone_width_prior(
    seed: int, count: int, units: int
) -> None:
    """Width-stratified starts are valid simplex columns and monotonically shift width-1 mass."""
    lengths = [1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3]
    th = generate_width_stratified_starts(
        lengths, units, count, seed=seed, gamma_range=(-0.5, 4.5)
    )
    assert th.shape == (count, len(lengths), units)
    assert bool(torch.isfinite(th).all().item())
    assert bool((th >= 0.0).all().item())
    col_sums = th.sum(dim=1)
    torch.testing.assert_close(col_sums, torch.ones_like(col_sums), rtol=1e-12, atol=1e-12)
    # Start 0 has gamma=-0.5 (favors long codes); start -1 has gamma=4.5 (favors width-1).
    w1_mass = th[:, :3, :].sum(dim=1).mean(dim=1)
    assert float(w1_mass[-1].item()) > float(w1_mass[0].item())
    # Deterministic replay.
    th2 = generate_width_stratified_starts(
        lengths, units, count, seed=seed, gamma_range=(-0.5, 4.5)
    )
    torch.testing.assert_close(th, th2, rtol=0.0, atol=0.0)


def test_build_mdl_code_sigma_variants_and_validation() -> None:
    """MDL code_sigma computes exact width_entropy and self_info budgets and rejects bad args."""
    codes = ("a", "b", "aa", "ab", "bbb")
    passages = ("aaab",)
    sig_w = build_mdl_code_sigma(codes, passages, 5, variant="width_entropy")
    h1 = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    expected_w = [math.log(5.0) + len(c) * h1 for c in codes]
    torch.testing.assert_close(
        sig_w, torch.tensor(expected_w, dtype=torch.float64), rtol=1e-12, atol=1e-12
    )
    sig_s = build_mdl_code_sigma(codes, passages, 5, variant="self_info")
    # Rare glyph 'b' has higher self-information than frequent glyph 'a'.
    assert float(sig_s[1].item()) > float(sig_s[0].item())
    assert float(sig_s[4].item()) > float(sig_s[2].item())
    sig_ex = build_mdl_code_sigma(codes, passages, 5, variant="excess_width_entropy")
    expected_ex = [math.log(5.0) + max(0, len(c) - 1) * h1 for c in codes]
    torch.testing.assert_close(
        sig_ex, torch.tensor(expected_ex, dtype=torch.float64), rtol=1e-12, atol=1e-12
    )
    with pytest.raises(ValueError, match="length_scale"):
        build_mdl_code_sigma(codes, passages, 5, length_scale=-0.1)


def test_fit_cohort_snapshot_matches_separate_runs_bit_for_bit() -> None:
    """snapshot_updates=10 inside a 20-update run matches independent 10- and 20-update runs."""
    lm, runs, codes = _tiny_unspaced_problem()
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    starts = generate_width_stratified_starts([len(c) for c in codes], prep.units, 3, seed=19)
    sig = build_mdl_code_sigma(codes, ["xyzyxyxy", "yzyxxyzy"], prep.units)
    cfg10 = FastFitConfig(
        mean_length=1.0,
        max_updates=10,
        mode="exact",
        regularization="pr1",
        constrain_mean_length=False,
        learn_null_fraction=True,
        seed=19,
    )
    cfg20 = FastFitConfig(
        mean_length=1.0,
        max_updates=20,
        mode="exact",
        regularization="pr1",
        constrain_mean_length=False,
        learn_null_fraction=True,
        seed=19,
    )
    ref10 = fit_cohort(prep, starts, cfg10, code_sigma=sig)
    ref20 = fit_cohort(prep, starts, cfg20, code_sigma=sig)
    both = fit_cohort(prep, starts, cfg20, code_sigma=sig, snapshot_updates=10)
    assert both.snapshot is not None
    torch.testing.assert_close(both.snapshot.theta, ref10.theta, rtol=0.0, atol=0.0)
    torch.testing.assert_close(both.theta, ref20.theta, rtol=0.0, atol=0.0)
    assert [s.objective for s in both.snapshot.summaries] == [s.objective for s in ref10.summaries]
    assert [s.objective for s in both.summaries] == [s.objective for s in ref20.summaries]


def test_mdl_pr1_excess_polish_and_min_polled_guard() -> None:
    """Excess-width MDL, warm fixed-L polish, and min_polled>=4 guard work cleanly."""
    from cipher_methods.fast_gpu.length_policy import solve_with_length_policy
    from cipher_methods.fast_gpu.sdk import CipherConfig, consensus_code_pins

    ref = "ab ba ab ca cb ac ba ab ca bc ab ba ca ab bc ac " * 12
    train_ct = "xyzzxyxyzzxyxyzzxyxyzzxyxyzzxyxyzzxyxyzzxyxyzzxy"
    val_ct = "xyzzxyxyzzxy"
    cfg = CipherConfig(
        max_code_length=3,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=3,
        lm_max_states=64,
        starts=4,
        max_updates=10,
        device="cpu",
        seed=7,
        allow_nulls=True,
    )
    for pol in ("mdl_pr1_excess", "mdl_pr1_polish"):
        res = solve_with_length_policy(train_ct, ref, pol, val_ciphertext=val_ct, config=cfg)
        assert res.solution.val_scorable
        assert res.solution.constrain_mean_length == (pol == "mdl_pr1_polish")
    # min_polled exceeding number of starts returns empty dict; < 2 raises ValueError.
    sol = solve_with_length_policy(
        train_ct, ref, "mdl_pr1_excess", val_ciphertext=val_ct, config=cfg
    ).solution
    assert consensus_code_pins(sol, top_k=4, min_polled=5, min_count=1) == {}
    with pytest.raises(ValueError, match="min_polled"):
        consensus_code_pins(sol, min_polled=1)


def test_codebook_spelling_cost_matches_explicit_group_max() -> None:
    """Vectorized scatter_reduce codebook_spelling_cost matches brute-force CSR group max."""
    from cipher_methods.fast_gpu.length_policy import codebook_spelling_cost

    lm, runs, codes = _tiny_unspaced_problem()
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    rng = np.random.default_rng(77)
    post = torch.tensor(
        rng.uniform(0.0, 1.0, size=(3, prep.occurrences, prep.units)), dtype=torch.float64
    )
    post[:, ::4, :] = 0.0
    lens = [len(c) for c in codes]
    got = codebook_spelling_cost(prep, post, lens, per_glyph_nats=1.7)
    offs = prep.arrays.code_offsets.numpy()
    occs = prep.arrays.code_occurrences.numpy()
    expected = torch.zeros(3, dtype=torch.float64)
    for b in range(3):
        total = 0.0
        for cid, w in enumerate(lens):
            beg, end = int(offs[cid]), int(offs[cid + 1])
            if beg == end:
                continue
            members = occs[beg:end]
            for u in range(prep.units):
                total += float(w) * float(post[b, members, u].max().item())
        expected[b] = 1.7 * total
    torch.testing.assert_close(got, expected, rtol=1e-13, atol=1e-13)


def test_length_policies_smoke_and_zero_outer_val_leakage() -> None:
    """All 4 learnable-L policies run cleanly and training-only pilots ignore val_ciphertext."""
    from cipher_methods.fast_gpu.length_policy import (
        LengthPolicyName,
        solve_with_length_policy,
    )
    from cipher_methods.fast_gpu.sdk import CipherConfig

    ref = "ab ba ab ca cb ac ba ab ca bc ab ba ca ab bc ac " * 12
    train_ct = "xyzzxyxyzzxyxyzzxyxyzzxyxyzzxyxyzzxyxyzzxyxyzzxy"
    val_a = "xyzzxyxyzzxy"
    val_b = "zzzzzzxxxxxx"
    cfg = CipherConfig(
        max_code_length=3,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=3,
        lm_max_states=64,
        starts=4,
        max_updates=12,
        device="cpu",
        seed=5,
        allow_nulls=True,
    )
    policies: tuple[LengthPolicyName, ...] = (
        "mdl_pr1",
        "explore_commit_psi_h1",
        "adaptive_predictive",
        "static_stratified_r",
    )
    for pol in policies:
        res = solve_with_length_policy(
            train_ct, ref, pol, val_ciphertext=val_a, config=cfg
        )
        assert res.solution.val_scorable
        assert (
            res.trace.feasible_lo - 1e-6
            <= res.trace.selected_mean_length
            <= res.trace.feasible_hi + 1e-6
        )
        assert set(res.val_scores_by_floor) == {
            "flat_0",
            "flat_1e-6",
            "flat_1e-4",
            "flat_1e-3",
            "wfloor_1e-3",
            "wfloor_1e-4",
        }
    # Strict zero-leakage check: changing val_ciphertext must NOT alter selected L_hat for
    # training-only explore_commit_psi_h1 or adaptive_predictive!
    for train_only_pol in ("explore_commit_psi_h1", "adaptive_predictive"):
        r1 = solve_with_length_policy(
            train_ct, ref, train_only_pol, val_ciphertext=val_a, config=cfg
        )
        r2 = solve_with_length_policy(
            train_ct, ref, train_only_pol, val_ciphertext=val_b, config=cfg
        )
        assert r1.trace.selected_mean_length == r2.trace.selected_mean_length
        assert r1.trace.pilot_candidates == r2.trace.pilot_candidates


def test_sdk_mean_length_policy_mdl_validation_and_shuffle_controls() -> None:
    """CipherConfig(mean_length_policy='mdl') validates options, solves, and runs shuffles."""
    from cipher_methods.fast_gpu import (
        CipherConfig,
        run_shuffle_controls,
        solve_cipher,
    )

    ref = "ab ba ab ca cb ac ba ab ca bc ab ba ca ab bc ac " * 12
    train_ct = "xyzzxyxyzzxyxyzzxyxyzzxyxyzzxyxyzzxyxyzzxyxyzzxy"
    val_ct = "xyzzxyxyzzxy"

    # Reject invalid combinations loudly at config validation.
    with pytest.raises(ValueError, match="explicit mean_length"):
        solve_cipher(
            train_ct,
            ref,
            val_ciphertext=val_ct,
            config=CipherConfig(
                max_code_length=3,
                max_unit_length=1,
                mean_length=2.0,
                mean_length_policy="mdl",
                device="cpu",
            ),
        )
    with pytest.raises(ValueError, match="regularization='pr1'"):
        solve_cipher(
            train_ct,
            ref,
            val_ciphertext=val_ct,
            config=CipherConfig(
                max_code_length=3,
                max_unit_length=1,
                regularization="none",
                mean_length_policy="mdl",
                device="cpu",
            ),
        )

    # Valid MDL run through solve_cipher + matched run_shuffle_controls.
    cfg = CipherConfig(
        max_code_length=3,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=3,
        lm_max_states=64,
        starts=4,
        max_updates=12,
        mean_length_policy="mdl",
        device="cpu",
        seed=11,
        allow_nulls=True,
    )
    sol = solve_cipher(train_ct, ref, val_ciphertext=val_ct, config=cfg)
    assert sol.mean_length_policy == "mdl"
    assert sol.constrain_mean_length is False
    assert sol.val_scorable and 1.0 <= sol.mean_length <= 3.0
    rep = run_shuffle_controls(
        train_ct, ref, real_solution=sol, num_shuffles=1, val_ciphertext=val_ct, config=cfg
    )
    assert rep.finite_shuffle_count == 1
    assert rep.gap_bits_per_glyph is not None

    # Public MDL + passages smoke with more passages than passages_per_batch.
    pass_train = ["xyzzxyxyzzxy"] * 12
    sol_p = solve_cipher(
        pass_train,
        ref,
        val_ciphertext=val_ct,
        config=CipherConfig(
            max_code_length=3,
            max_unit_length=1,
            plain_units_per_length=0,
            lm_order=3,
            lm_max_states=64,
            starts=4,
            max_updates=16,
            mode="passages",
            mean_length_policy="mdl",
            device="cpu",
            seed=11,
            allow_nulls=True,
        ),
    )
    assert sol_p.mean_length_policy == "mdl"
    assert sol_p.constrain_mean_length is False
    assert sol_p.val_scorable and all(s.lam == 0.0 for s in sol_p.summaries)
    assert all(s.status in ("stationary", "capped") for s in sol_p.summaries)


def test_zero_face_false_revival_blocked_fixed_l_and_mdl() -> None:
    """Zero-face Danskin derivative and profiled acceptance block false revivals."""
    seqs = [("a",)] * 3 + [("b",)] * 4
    lm = build_ngram_lm(seqs, ["a", "b"], order=1, max_states=16, discount=1e-12)
    runs = build_runs(["x", "y"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 2, device="cpu")
    theta0 = torch.zeros((1, 2, 2), dtype=torch.float64)
    theta0[0, 1, 0] = 1.0
    theta0[0, 0, 1] = 1.0
    pin_mask = torch.ones((2, 2), dtype=torch.bool)
    pin_mask[1, 1] = False

    out_fixed = fit_cohort(
        prep,
        theta0,
        FastFitConfig(
            mean_length=1.0,
            regularization="pr1",
            max_updates=35,
            constrain_mean_length=True,
        ),
        pin_mask=pin_mask,
    )
    assert out_fixed.summaries[0].status == "stationary"
    assert float(out_fixed.theta[0, 0, 0].item()) == 0.0
    assert out_fixed.summaries[0].zero_face_escapes == 0

    out_mdl = fit_cohort(
        prep,
        theta0,
        FastFitConfig(
            mean_length=1.0,
            regularization="pr1",
            max_updates=35,
            constrain_mean_length=False,
        ),
        pin_mask=pin_mask,
        code_sigma=torch.full((2,), math.log(4.0), dtype=torch.float64),
    )
    assert out_mdl.summaries[0].status == "stationary"
    assert float(out_mdl.theta[0, 0, 0].item()) == 0.0
    assert out_mdl.summaries[0].zero_face_escapes == 0


def test_positive_posterior_pr1_oscillation_converges() -> None:
    """Convex dual descent breaks positive-posterior PR1 2-cycles on alternating bigrams."""
    seqs = [("a", "b")] * 50 + [("b", "a")] * 50
    lm = build_ngram_lm(seqs, ["a", "b"], order=2, max_states=16, discount=1e-6)
    runs = build_runs(["xxxx"], {"x": 0}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 1, device="cpu")
    out = fit_cohort(
        prep,
        torch.ones((1, 1, 2), dtype=torch.float64),
        FastFitConfig(
            mean_length=1.0,
            regularization="pr1",
            max_updates=200,
            constrain_mean_length=False,
        ),
        code_sigma=torch.full((1,), math.log(2.0), dtype=torch.float64),
    )
    s = out.summaries[0]
    assert s.status == "stationary"
    assert s.dual_gap <= 1e-6 and s.kkt_gap <= 1e-6


def test_null_zero_face_and_genuine_improving_revival() -> None:
    """Null zero-face certifies cleanly at rho=0, while genuine improving revivals succeed."""
    lm_n = build_ngram_lm(
        [("a",)] * 10, ["a"], order=1, max_states=16, discount=1e-12, null_prior=0.05
    )
    prep_n = prepare_ngram(
        lm_n, build_runs(["x"], {"x": 0}, max_code_length=1, boundaries="hidden"), 1, device="cpu"
    )
    out_n = fit_cohort(
        prep_n,
        torch.ones((1, 1, 2), dtype=torch.float64),
        FastFitConfig(
            mean_length=1.0,
            regularization="pr1",
            max_updates=50,
            constrain_mean_length=False,
            learn_null_fraction=True,
            max_null_fraction=0.45,
        ),
        null_prob_init=torch.tensor([0.0], dtype=torch.float64),
        code_sigma=torch.full((1,), math.log(2.0), dtype=torch.float64),
    )
    assert out_n.summaries[0].status == "stationary"
    assert out_n.summaries[0].null_fraction == 0.0
    assert out_n.summaries[0].kkt_gap <= 1e-6

    lm_r = build_ngram_lm(
        [("a",)] * 9 + [("b",)] * 1, ["a", "b"], order=1, max_states=16, discount=1e-12
    )
    prep_r = prepare_ngram(
        lm_r,
        build_runs(["x"] * 10 + ["y"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden"),
        2,
        device="cpu",
    )
    th_r = torch.zeros((1, 2, 2), dtype=torch.float64)
    th_r[0, 1, 0] = 1.0
    th_r[0, 0, 1] = 1.0
    out_r = fit_cohort(
        prep_r,
        th_r,
        FastFitConfig(
            mean_length=1.0,
            regularization="pr1",
            max_updates=100,
            constrain_mean_length=False,
        ),
        code_sigma=torch.full((2,), math.log(2.0), dtype=torch.float64),
    )
    assert out_r.summaries[0].status == "stationary"
    assert out_r.summaries[0].zero_face_escapes >= 1
    assert float(out_r.theta[0, 0, 0].item()) > 0.8


def test_svrg_sparse_anchor_cache_and_independent_ps_unbiasedness() -> None:
    """Sparse anchor counts match direct E-step, and independent (P, S) SVRG is unbiased."""
    import itertools

    from cipher_methods.fast_gpu.engine import e_step
    from cipher_methods.fast_gpu.optimizer import (
        _aggregate_run_code_counts,  # pyright: ignore[reportPrivateUsage]
        _batch_occ_indices,  # pyright: ignore[reportPrivateUsage]
        _compute_pr1_logits,  # pyright: ignore[reportPrivateUsage]
        _gather_anchor_batch_counts,  # pyright: ignore[reportPrivateUsage]
        _svrg_raw_counts,  # pyright: ignore[reportPrivateUsage]
    )

    seqs = [("a", "b", "c", "a")] * 8 + [("b", "a", "c")] * 5
    lm = build_ngram_lm(seqs, ["a", "b", "c"], order=3, max_states=64, null_prior=0.1)
    passages = ["xyzzxy", "yzx", "xxyzzx", "zxyy"]
    code_set = {p[i : i + w] for p in passages for w in (1, 2) for i in range(len(p) - w + 1)}
    codes = tuple(sorted(code_set))
    code_ids = {c: i for i, c in enumerate(codes)}
    runs = build_runs(passages, code_ids, max_code_length=2, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    code_sigma = build_mdl_code_sigma(codes, passages, prep.units)

    gen = torch.Generator().manual_seed(7)
    th_anc = torch.rand((2, prep.codes, prep.units), dtype=torch.float64, generator=gen) + 0.1
    th_anc /= th_anc.sum(dim=1, keepdim=True)
    th_cur = torch.rand((2, prep.codes, prep.units), dtype=torch.float64, generator=gen) + 0.1
    th_cur /= th_cur.sum(dim=1, keepdim=True)
    np_anc = torch.tensor([0.08, 0.15], dtype=torch.float64)
    np_cur = torch.tensor([0.12, 0.05], dtype=torch.float64)
    tilt_anc = (
        torch.rand((2, prep.occurrences, prep.units), dtype=torch.float64, generator=gen) * 0.5
    )
    lam_anc = torch.zeros(2, dtype=torch.float64)

    ev_anc = e_step(prep, th_anc, lam_anc, tilt=tilt_anc, want_post=True, null_prob=np_anc)
    assert ev_anc.posterior is not None
    rc_cache = _aggregate_run_code_counts(prep, ev_anc.posterior)
    h_cache_0 = _compute_pr1_logits(ev_anc.posterior, tilt_anc)

    idx_all = torch.arange(2, dtype=torch.int64)
    subsets = list(itertools.combinations(range(len(passages)), 2))
    for s_tup in subsets:
        s_t = torch.tensor(s_tup, dtype=torch.int64)
        c_cached = _gather_anchor_batch_counts(prep, rc_cache, idx_all, s_tup, full=True)
        ev_dir = e_step(prep, th_anc, lam_anc, tilt=tilt_anc, run_ids=s_t, null_prob=np_anc)
        assert float((c_cached - ev_dir.counts).abs().max().item()) < 1e-13

    for p_tup in subsets:
        p_t = torch.tensor(p_tup, dtype=torch.int64)
        ev_p = e_step(
            prep, th_cur, lam_anc, tilt=tilt_anc, run_ids=p_t, want_post=True, null_prob=np_cur
        )
        assert ev_p.posterior is not None
        occ_p = _batch_occ_indices(prep, p_tup)
        h_work = h_cache_0.clone()
        h_work[:, occ_p, :] = _compute_pr1_logits(
            ev_p.posterior.index_select(1, occ_p), tilt_anc.index_select(1, occ_p)
        )
        pr_p = pr1_step(prep, tilt_anc, h_work, code_sigma=code_sigma, precomputed_logits=True)
        d_plus = pr_p.next_tilt
        c_true = e_step(prep, th_cur, lam_anc, tilt=d_plus, null_prob=np_cur).counts
        acc = torch.zeros_like(c_true)
        for s_tup in subsets:
            s_t = torch.tensor(s_tup, dtype=torch.int64)
            ev_cs = e_step(prep, th_cur, lam_anc, tilt=d_plus, run_ids=s_t, null_prob=np_cur)
            c_anc_s = _gather_anchor_batch_counts(prep, rc_cache, idx_all, s_tup, full=True)
            acc += _svrg_raw_counts(ev_anc.counts, ev_cs.counts, c_anc_s, len(passages), 2)
        assert float((acc / len(subsets) - c_true).abs().max().item()) < 1e-12


def test_stage1_anchor_pr1_support_floor_and_sibling_rollback() -> None:
    """Stage 1 runs PR1 on every anchor, preserves rare-code support, and isolates failures."""
    lm_xx = build_ngram_lm([("a", "a")] * 10, ["a"], order=2, max_states=16)
    runs_xx = build_runs(["xx", "x"], {"x": 0, "xx": 1}, max_code_length=2, boundaries="hidden")
    prep_xx = prepare_ngram(lm_xx, runs_xx, 2, device="cpu")
    th_xx = torch.tensor([[[0.5], [0.5]], [[0.0], [0.0]]], dtype=torch.float64)
    for interval in (4, 8):
        res = fit_cohort(
            prep_xx,
            th_xx,
            FastFitConfig(
                mean_length=1.2,
                max_updates=20,
                mode="passages",
                stage1_updates=12,
                passages_per_batch=1,
                anchor_interval=interval,
                constrain_mean_length=False,
                seed=3,
            ),
            code_sigma=torch.tensor([math.log(2.0), math.log(4.0)], dtype=torch.float64),
        )
        assert res.summaries[0].status in ("stationary", "capped")
        assert res.summaries[1].status == "support_lost"
        assert res.tilt is not None and float(res.tilt[0].abs().max().item()) > 0.0

    # Exercise Stage-2 handoff rollback via _run_stage2 directly when Stage 1 produces zero support.
    from cipher_methods.fast_gpu.optimizer import (
        WorkerScratch,
        _init_state,  # pyright: ignore[reportPrivateUsage]
        _refresh_stage1_anchor,  # pyright: ignore[reportPrivateUsage]
        _run_stage2,  # pyright: ignore[reportPrivateUsage]
    )

    cfg_rb = FastFitConfig(
        mean_length=1.2,
        max_updates=12,
        mode="passages",
        stage1_updates=6,
        passages_per_batch=1,
        anchor_interval=4,
        constrain_mean_length=False,
    )
    th_two = torch.tensor([[[0.5], [0.5]], [[0.4], [0.6]]], dtype=torch.float64)
    st = _init_state(
        prep_xx,
        th_two,
        cfg_rb,
        None,
        None,
        code_sigma=torch.tensor([math.log(2.0), math.log(4.0)], dtype=torch.float64),
    )
    st.updates = [2, 2]
    anc = _refresh_stage1_anchor(
        prep_xx, st, torch.tensor([0, 1], dtype=torch.int64), 2.0, cfg_rb, None, WorkerScratch()
    )
    # Corrupt lane 1 after anchor (simulating stochastic support loss discovered at Stage-2 handoff)
    st.theta[1, 0, 0] = 0.0
    st.theta[1, 1, 0] = 1.0
    st.updates = [6, 6]
    _run_stage2(prep_xx, st, 2.0, cfg_rb, 6, WorkerScratch(), stage1_anchor=anc)
    assert st.exact_rollbacks == 1
    assert st.discarded_updates == 4
    assert st.status[0] in ("running", "stationary")
    assert st.status[1] in ("running", "stationary")
    assert cfg_rb.max_updates is not None
    assert st.updates[1] <= cfg_rb.max_updates


def test_analytical_zero_face_gradient_matches_refreshed_estep() -> None:
    """Analytical zero-face gradient refresh matches an explicit refreshed E-step to < 1e-12."""
    from cipher_methods.fast_gpu.engine import e_step
    from cipher_methods.fast_gpu.optimizer import (
        _apply_zero_face_gradient,  # pyright: ignore[reportPrivateUsage]
        _refresh_zero_face_tilts,  # pyright: ignore[reportPrivateUsage]
    )

    seqs = [("a", "b")] * 10 + [("b", "a")] * 8
    lm = build_ngram_lm(seqs, ["a", "b"], order=2, max_states=32, null_prior=0.05)
    runs = build_runs(
        ["xyxy", "yxy", "xy"],
        {"x": 0, "y": 1},
        max_code_length=1,
        boundaries="hidden",
    )
    prep = prepare_ngram(lm, runs, 2, device="cpu")
    code_sigma = torch.tensor([math.log(3.0), math.log(4.0)], dtype=torch.float64)
    # Lane 0 has a zero theta entry + positive null_prob; lane 1 has zero null_prob + zero theta.
    theta = torch.tensor(
        [
            [[0.0, 0.7, 0.4], [1.0, 0.3, 0.6]],
            [[0.6, 0.0, 0.5], [0.4, 1.0, 0.5]],
        ],
        dtype=torch.float64,
    )
    null_prob = torch.tensor([0.12, 0.0], dtype=torch.float64)
    lam = torch.zeros(2, dtype=torch.float64)
    tilt0 = torch.full((2, prep.occurrences, prep.units), 0.2, dtype=torch.float64)
    ev0 = e_step(
        prep,
        theta,
        lam,
        tilt=tilt0,
        want_grad=True,
        want_post=True,
        zero_face_slots=True,
        null_prob=null_prob,
    )
    assert ev0.posterior is not None
    tilt_ref, _, changed = _refresh_zero_face_tilts(
        prep, theta, null_prob, tilt0, ev0.posterior, code_sigma
    )
    assert changed
    ev_fast = _apply_zero_face_gradient(prep, ev0, theta, null_prob, tilt_ref)
    ev_ref = e_step(
        prep,
        theta,
        lam,
        tilt=tilt_ref,
        want_grad=True,
        want_post=True,
        zero_face_slots=True,
        null_prob=null_prob,
    )
    assert ev_fast.gradient is not None and ev_ref.gradient is not None
    assert ev_fast.null_gradient is not None and ev_ref.null_gradient is not None
    grad_err = float((ev_fast.gradient - ev_ref.gradient).abs().max().item())
    null_err = float(
        (ev_fast.null_gradient.sum(dim=0) - ev_ref.null_gradient.sum(dim=0)).abs().max().item()
    )
    assert grad_err < 1e-12
    assert null_err < 1e-12
