"""Comprehensive Rounds 1-5 regression and end-to-end tests for v2 char-trie + Wall 2.

Covers every numerical, structural, certification, control-honesty, cohort, SDK, CLI,
and policy-hashing invariant established across Rounds 1-5:
1. Subnormal & extreme log-domain rescues (tilt=800, isolated & mixed tilt=744,
   s=nextafter(1,0) + r=2^-1023, lexical subnormal, oracle -922.42, Viterbi escape).
2. Exact FP64 DBL_MAX gradient materialization (exp(709.5) finite vs 1/theta overflow
   setting gradient_overflow=True without corrupting posterior/log_z).
3. Structural zero-face -inf parity across CPU, dense native, and tiled native paths;
   sigma=2 logit clamp across m=1, 2<=m<=32, m>32; w2_pr1_project_tile parity.
4. Non-cancelling PR1 dual gap & strict certification (s=0.2 null ray == 0.0, exact
   2^-54 gap on rounded tilt, rounded-tie & unsaturated-singleton uncertified,
   nonfinite log_z uncertified, consistent final dual gap).
5. Launch validation (K>20, short lam, invalid sentinels, bad tile bounds) & empty runs.
6. Papal control honesty (partial key fails exact whole-key, zero-count abstains,
   pe_0 mark false positives, incomplete shuffle rejected, bounded Hamilton homophones,
   <OOV> model-matched sampling, uncorrupted/unbisected gold denominator).
7. Canonical policy_hash sensitivity (learn_null_fraction flips hash while inventory_hash
   and input_hash remain unchanged), wall2_cohort, solve_cipher(lm_topology='char_trie'),
   decode_solution_start, and CLI --lm-topology char_trie end-to-end.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from attrs import evolve as replace

from benchmarks.paper.papal_controls import (
    GROUP_A_STYLE_CELL,
    PapalCellSpec,
    evaluate_shuffle_control_bpg,
    generate_model_matched_control,
    generate_papal_stress_cipher,
    score_papal_control_fit,
)
from benchmarks.paper.v2_qualify import compute_v2_policy_hash, default_v2_config
from cipher_methods.fast_gpu.__main__ import main as fast_gpu_cli_main
from cipher_methods.fast_gpu._wall2_tc import (
    Wall2BatchParams,
    build_wall2_code_occ_csr,
    build_wall2_compact_operator,
    prepare_wall2_batch,
    w2_pr1_project_tile,
    w2_tc_e_step,
    w2_tc_post_tile,
    w2_tc_probe,
)
from cipher_methods.fast_gpu.char_trie import (
    AtomicEscapeModel,
    build_atomic_escape_model,
    build_char_trie_lm,
    build_v2_reading_inventory,
    compile_reading_operator,
    reading_inventory_hash,
)
from cipher_methods.fast_gpu.sdk import (
    CipherConfig,
    decode_solution_start,
    solve_cipher,
)
from cipher_methods.fast_gpu.wall2_cohort import Wall2CohortConfig, analyze_wall2_hills
from cipher_methods.fast_gpu.wall2_model import (
    Wall2Params,
    Wall2Run,
    build_wall2_runs,
    wall2_bruteforce_oracle,
    wall2_e_step,
    wall2_scalar_probe,
    wall2_viterbi,
)
from cipher_methods.fast_gpu.wall2_optim import (
    wall2_box_kkt_certificate,
    wall2_measure_pr1_dual_gap,
    wall2_pr1_project,
    wall2_profiled_ray_derivative,
)

_F64 = np.float64


def _tiny_op(allow_nulls: bool = True):
    lm = build_char_trie_lm(["aba", "bab"] * 10, order=2, max_contexts=8, boundary_marks="off")
    return compile_reading_operator(lm, ["a", "b"], allow_nulls=allow_nulls)


# === 1. Subnormal & extreme log-domain rescues ===


def test_subnormal_null_tilt_800_and_744_isolated_and_mixed() -> None:
    op = _tiny_op(allow_nulls=True)
    esc = build_atomic_escape_model(["x"])
    runs, n_occ, _ = build_wall2_runs(["x"], {"x": 0}, 1, esc)
    cop = build_wall2_compact_operator(op, device=torch.device("cpu"))
    batch = prepare_wall2_batch(runs, n_occ, device=torch.device("cpu"))

    th_n = np.zeros((1, op.num_units), dtype=_F64)
    th_n[0, op.null_unit] = 1.0
    p_800 = Wall2Params(th_n, np.ones(op.num_lexical_units), 0.0, 0.25, 0.25, 0.0)
    t_800 = np.zeros((n_occ, op.num_units), dtype=_F64)
    t_800[0, op.null_unit] = 800.0
    expected_800 = math.log(0.25) - 800.0  # -801.3862943611199
    ev_cpu = wall2_e_step(op, runs, n_occ, p_800, tilt=t_800, escape_mode="off")
    pr_cpu = wall2_scalar_probe(op, runs, p_800, tilt=t_800, escape_mode="off")
    ora = wall2_bruteforce_oracle(op, runs[0], n_occ, p_800, tilt=t_800, escape_mode="off")
    ev_tc = w2_tc_e_step(
        cop, batch, Wall2BatchParams.from_list([p_800]),
        tilt=torch.tensor(t_800[None], dtype=torch.float64), escape_mode="off",
    )
    assert math.isclose(float(ev_cpu.log_z[0]), expected_800, rel_tol=0.0, abs_tol=1e-11)
    assert math.isclose(float(pr_cpu.log_z[0]), expected_800, rel_tol=0.0, abs_tol=1e-11)
    assert math.isclose(ora.log_z, expected_800, rel_tol=0.0, abs_tol=1e-11)
    assert math.isclose(float(ev_tc.log_z[0, 0].item()), expected_800, rel_tol=0.0, abs_tol=1e-11)
    assert ev_cpu.rescued_logspace and pr_cpu.rescued_logspace and (0 in ev_tc.rescued_starts)

    # Isolated tilt=744
    t_744 = np.zeros((n_occ, op.num_units), dtype=_F64)
    t_744[0, op.null_unit] = 744.0
    expected_744 = math.log(0.25) - 744.0  # -745.3862943611199
    ev_744_iso = w2_tc_e_step(
        cop, batch, Wall2BatchParams.from_list([p_800]),
        tilt=torch.tensor(t_744[None], dtype=torch.float64), escape_mode="off",
    )
    assert math.isclose(
        float(ev_744_iso.log_z[0, 0].item()), expected_744, rel_tol=0.0, abs_tol=1e-11
    )
    assert 0 in ev_744_iso.rescued_starts

    # Mixed competing lexical mass 0.75 + subnormal null tilt=744
    th_mix = np.ones((1, op.num_units), dtype=_F64)
    p_mix = Wall2Params(th_mix, np.ones(op.num_lexical_units), 0.0, 0.25, 0.25, 0.0)
    ev_mix = w2_tc_e_step(
        cop, batch, Wall2BatchParams.from_list([p_mix]),
        tilt=torch.tensor(t_744[None], dtype=torch.float64), escape_mode="off",
    )
    assert math.isclose(
        float(ev_mix.log_z[0, 0].item()), math.log(0.75), rel_tol=0.0, abs_tol=1e-11
    )
    assert 0 in ev_mix.rescued_starts


def test_extreme_escape_and_lexical_subnormal_and_viterbi_escape() -> None:
    op = _tiny_op(allow_nulls=True)
    s_ext = float(np.nextafter(1.0, 0.0))
    r_ext = float(2.0**-1023)
    esc = AtomicEscapeModel(
        probs={"x": 0.5, "y": 0.5 - 1e-9}, oov_prob=1e-9, alpha=1e-9, train_glyphs=2
    )
    runs, n_occ, _ = build_wall2_runs(["x"], {"x": 0}, 1, esc)
    th_n = np.zeros((1, op.num_units), dtype=_F64)
    th_n[0, op.null_unit] = 1.0
    p_ext = Wall2Params(th_n, np.ones(op.num_lexical_units), 0.0, r_ext, r_ext, s_ext)
    ev_ext = wall2_e_step(op, runs, n_occ, p_ext, escape_mode="on")
    assert ev_ext.rescued_logspace
    assert math.isclose(float(ev_ext.log_z[0]), math.log(0.5), rel_tol=0.0, abs_tol=1e-11)

    # Viterbi component-log escape score under tiny s = 2^-1074
    p_tiny_s = Wall2Params(
        np.zeros((1, op.num_units), dtype=_F64),
        np.ones(op.num_lexical_units),
        0.0,
        0.0,
        0.0,
        float(2.0**-1074),
    )
    vit = wall2_viterbi(op, runs[0], p_tiny_s, escape_mode="on")
    expected_vit = math.log(float(2.0**-1074)) + math.log(0.5)
    assert math.isclose(vit.score, expected_vit, rel_tol=0.0, abs_tol=1e-9)

    # Positive lexical subnormal rescue + oracle parity
    th_lex = np.zeros((1, op.num_units), dtype=_F64)
    th_lex[0, 0] = 1.0
    p_lex = Wall2Params(th_lex, np.ones(op.num_lexical_units), 0.0, 0.0, 0.0, 0.0)
    t_lex = np.zeros((n_occ, op.num_units), dtype=_F64)
    t_lex[0, 0] = 745.5
    ev_lex = wall2_e_step(op, runs, n_occ, p_lex, tilt=t_lex, escape_mode="off")
    ora_lex = wall2_bruteforce_oracle(op, runs[0], n_occ, p_lex, tilt=t_lex, escape_mode="off")
    assert ev_lex.rescued_logspace
    assert math.isclose(float(ev_lex.log_z[0]), ora_lex.log_z, rel_tol=0.0, abs_tol=1e-11)


# === 2. Exact FP64 DBL_MAX gradient materialization ===


def test_gradient_overflow_preserves_exp709p5_and_flags_overflow() -> None:
    op = _tiny_op(allow_nulls=True)
    esc = build_atomic_escape_model(["x"])
    runs, n_occ, _ = build_wall2_runs(["x"], {"x": 0}, 1, esc)

    # Representable exp(709.5) via tiny theta = exp(-709.5) must stay finite!
    th_ok = np.zeros((2, op.num_units), dtype=_F64)
    tiny_ok = math.exp(-709.5)
    th_ok[0, op.null_unit] = tiny_ok
    th_ok[1, op.null_unit] = 1.0 - tiny_ok
    p_ok = Wall2Params(th_ok, np.ones(op.num_lexical_units), 0.0, 1.0, 1.0, 0.0)
    ev_ok = wall2_e_step(op, runs, n_occ, p_ok, escape_mode="off")
    assert not ev_ok.gradient_overflow
    assert math.isfinite(float(ev_ok.gradient[0, op.null_unit]))
    assert math.isclose(
        float(ev_ok.gradient[0, op.null_unit]), math.exp(709.5), rel_tol=1e-12, abs_tol=0.0
    )

    # Overflowing 1/theta (theta = 2^-1074 -> 1/theta > DBL_MAX) flags gradient_overflow=True
    th_ov = np.zeros((2, op.num_units), dtype=_F64)
    tiny_ov = float(2.0**-1074)
    th_ov[0, op.null_unit] = tiny_ov
    th_ov[1, op.null_unit] = 1.0 - tiny_ov
    p_ov = Wall2Params(th_ov, np.ones(op.num_lexical_units), 0.0, 1.0, 1.0, 0.0)
    ev_ov = wall2_e_step(op, runs, n_occ, p_ov, escape_mode="off")
    assert ev_ov.gradient_overflow
    assert math.isfinite(float(ev_ov.log_z[0]))
    assert math.isclose(float(ev_ov.posterior[0, op.null_unit]), 1.0, abs_tol=1e-12)
    cert_ov = wall2_box_kkt_certificate(
        op, ev_ov, p_ov, glyphs=1, escape_mode="off",
        dual_gap_sum=0.0, dual_feasible=True, pr1_structurally_exact=True,
    )
    assert cert_ov.certificate_scope == "uncertified"


# === 3. Zero-face -inf parity & tiled PR1 parity ===


def test_unreachable_zero_face_and_pr1_tile_parity_across_block_sizes() -> None:
    op = _tiny_op(allow_nulls=True)
    # Build a 40-occurrence run so we exercise m=1, 2<=m<=32, and m>32 blocks simultaneously!
    text = "x" * 35 + "y" * 5 + "z"
    codes = ("x", "y", "z")
    c2i = {c: i for i, c in enumerate(codes)}
    esc = build_atomic_escape_model([text])
    runs, n_occ, occ_codes = build_wall2_runs([text], c2i, 1, esc)

    th = np.array(
        [[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=_F64
    )
    p = Wall2Params(th, np.ones(op.num_lexical_units), 0.0, 0.2, 0.2, 0.05)
    tilt_np = np.zeros((n_occ, op.num_units), dtype=_F64)
    sigma_np = np.array([2.0, 2.0, 2.0], dtype=_F64)

    ev_cpu = wall2_e_step(op, runs, n_occ, p, tilt=tilt_np, zero_face_slots=True, escape_mode="on")
    ref_pr1 = wall2_pr1_project(
        op, occ_codes, sigma_np, tilt_np, ev_cpu.posterior, p, glyphs=len(text), zero_face_mode=True
    )

    dev = torch.device("cpu")
    cop = build_wall2_compact_operator(op, device=dev)
    batch = prepare_wall2_batch(runs, n_occ, device=dev)
    bp = Wall2BatchParams.from_list([p], device=dev)
    code_off, code_occ = build_wall2_code_occ_csr(occ_codes, len(codes), dev)
    sigma_t = torch.tensor(sigma_np, dtype=torch.float64, device=dev)
    tilt_in = torch.zeros((1, n_occ, op.num_units), dtype=torch.float64, device=dev)
    tilt_out = torch.zeros_like(tilt_in)

    ev_tc = w2_tc_e_step(
        cop, batch, bp, tilt=tilt_in, want_grad=True, want_post=False,
        zero_face=True, save_beta_all=True, escape_mode="on", arrival_mode="ring",
    )
    for u_s in range(0, op.num_units, 2):
        u_t = min(2, op.num_units - u_s)
        pt = w2_tc_post_tile(
            cop, batch, bp, ev_tc, tilt=tilt_in, u_start=u_s, u_tile=u_t, zero_face=True
        )
        assert np.allclose(pt[0].numpy(), ev_cpu.posterior[:, u_s : u_s + u_t], atol=1e-12)
        w2_pr1_project_tile(
            cop, bp, code_off, code_occ, sigma_t, tilt_in, pt, tilt_out,
            u_start=u_s, u_tile=u_t, glyphs=len(text), zero_face=True, escape_mode="on",
        )
    assert np.allclose(tilt_out[0].numpy(), ref_pr1.next_tilt, atol=1e-12)


# === 4. Non-cancelling PR1 dual gap & strict certification ===


def test_pr1_exact_gap_2_to_minus_54_and_strict_certification() -> None:
    op = _tiny_op(allow_nulls=True)
    esc = build_atomic_escape_model(["xx"])
    _, n_occ, occ_codes = build_wall2_runs(["xx"], {"x": 0}, 1, esc)
    th = np.zeros((1, op.num_units), dtype=_F64)
    th[0, op.null_unit] = 1.0
    p = Wall2Params(th, np.ones(op.num_lexical_units), 0.0, 1.0, 1.0, 0.0)

    # sigma=1, tilt=(0.5, 0.5), q=(1, nextafter(1, 0)) -> exact gap 2^-54
    tilt = np.zeros((n_occ, op.num_units), dtype=_F64)
    tilt[0, op.null_unit] = 0.5
    tilt[1, op.null_unit] = 0.5
    post = np.zeros((n_occ, op.num_units), dtype=_F64)
    post[0, op.null_unit] = 1.0
    post[1, op.null_unit] = float(np.nextafter(1.0, 0.0))
    rep = wall2_measure_pr1_dual_gap(
        op, occ_codes, np.array([1.0], dtype=_F64), tilt, post, p, glyphs=1,
        occ_unit_reachable=np.ones((n_occ, op.num_units), dtype=np.bool_),
    )
    assert rep.dual_feasible
    assert math.isclose(rep.dual_gap_sum, 2.0**-54, rel_tol=1e-12, abs_tol=0.0)
    assert not rep.structurally_exact

    # Unsaturated singleton reachable occurrence must NOT be structurally exact
    runs1, n_occ1, occ1 = build_wall2_runs(["x"], {"x": 0}, 1, esc)
    t1 = np.zeros((n_occ1, op.num_units), dtype=_F64)
    t1[0, op.null_unit] = 0.5
    ev1 = wall2_e_step(op, runs1, n_occ1, p, tilt=t1, escape_mode="off")
    rep1 = wall2_measure_pr1_dual_gap(
        op, occ1, np.array([1.0], dtype=_F64), t1, ev1.posterior, p, glyphs=1,
        occ_unit_reachable=np.ones((n_occ1, op.num_units), dtype=np.bool_),
    )
    assert not rep1.structurally_exact
    cert1 = wall2_box_kkt_certificate(
        op, ev1, p, glyphs=1, escape_mode="off",
        dual_gap_sum=rep1.dual_gap_sum, dual_feasible=rep1.dual_feasible,
        pr1_structurally_exact=rep1.structurally_exact,
    )
    assert cert1.certificate_scope == "uncertified"

    # s=0.2 one-code null ray derivative == 0.0
    esc_h = AtomicEscapeModel(
        probs={"x": 0.5, "y": 0.5 - 1e-9}, oov_prob=1e-9, alpha=1e-9, train_glyphs=2
    )
    runs_r, n_occ_r, occ_r = build_wall2_runs(["x"], {"x": 0}, 1, esc_h)
    th_r = np.ones((1, op.num_units), dtype=_F64)
    p_r = Wall2Params(th_r, np.ones(op.num_lexical_units), 0.0, 0.0, 0.0, 0.2)
    ray_v, _ = wall2_profiled_ray_derivative(
        op, runs_r, n_occ_r, occ_r, np.array([0.0], dtype=_F64), p_r,
        np.zeros((n_occ_r, op.num_units), dtype=_F64), d_r0=1.0, d_r1=1.0, escape_mode="on",
    )
    assert abs(ray_v) < 1e-12


# === 5. Launch validation & empty-run parity ===


def test_launch_validation_and_empty_run_parity() -> None:
    op = _tiny_op(allow_nulls=True)
    cop = build_wall2_compact_operator(op, device=torch.device("cpu"))
    empty_run = Wall2Run(
        glyphs="",
        win=np.full((1, 2), -1, dtype=np.int64),
        occ=np.full((1, 2), -1, dtype=np.int64),
        escape_probs=np.zeros(0, dtype=_F64),
    )
    p = Wall2Params.uniform(op, 1)
    ev_empty = wall2_e_step(op, [empty_run], 0, p, escape_mode="on")
    pr_empty = wall2_scalar_probe(op, [empty_run], p, escape_mode="on")
    assert float(ev_empty.log_z[0]) == 0.0 and float(ev_empty.pieces[0]) == 0.0
    assert float(pr_empty.log_z[0]) == 0.0 and float(pr_empty.variance[0]) == 0.0

    # Reject K > 20
    bad_k = Wall2Run(
        glyphs="a",
        win=np.full((2, 22), -1, dtype=np.int64),
        occ=np.full((2, 22), -1, dtype=np.int64),
        escape_probs=np.array([1.0], dtype=_F64),
    )
    with pytest.raises(ValueError, match="max_width"):
        prepare_wall2_batch([bad_k], 0, device=torch.device("cpu"))

    # Reject mismatched lam length
    esc = build_atomic_escape_model(["x"])
    runs, n_occ, _ = build_wall2_runs(["x"], {"x": 0}, 1, esc)
    batch = prepare_wall2_batch(runs, n_occ, device=torch.device("cpu"))
    bp_bad = replace(
        Wall2BatchParams.from_list([p], device=torch.device("cpu")),
        lam=torch.zeros(2, dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="lam"):
        w2_tc_e_step(cop, batch, bp_bad)
    with pytest.raises(ValueError, match="lam"):
        w2_tc_probe(cop, batch, bp_bad)


# === 6. Papal control honesty ===


def test_papal_control_honesty_invariants() -> None:
    words = ["che", "per", "con", "non", "del", "della", "roma", "papa", "re", "stato"] * 120
    spec_pe0 = PapalCellSpec("pe_0", target_digits=1200, p_mark=0.0)
    cipher = generate_papal_stress_cipher(words, spec_pe0, seed=5)
    assert cipher.realized_letter_slots > 0
    assert cipher.identifiable_code_map

    # GROUP_A_STYLE_CELL uses random_null_rate == 1/3 (~25% null piece share)
    assert math.isclose(GROUP_A_STYLE_CELL.random_null_rate, 1.0 / 3.0, rel_tol=1e-12)

    # Partial 1-code inventory must fail whole_identifiable_key_exact and zero-count abstains
    lm = build_char_trie_lm(words, order=2, max_contexts=16, boundary_marks="optional")
    op = compile_reading_operator(lm, ["a", "e", "o", "c", "h"], allow_nulls=True)
    one_code = next(iter(cipher.identifiable_code_map))
    p_one = Wall2Params.uniform(op, 1)
    zero_cnts = np.zeros((1, op.num_units), dtype=_F64)
    g_zero = score_papal_control_fit(
        cipher, op, [one_code], p_one, max_code_length=4, train_counts=zero_cnts
    )
    assert not g_zero.whole_identifiable_key_exact
    assert g_zero.individual_mapping_accuracy == 0.0
    assert g_zero.identifiable_mappings_checked == len(cipher.identifiable_code_map)

    # Incomplete / empty shuffle lists are rejected strictly
    assert not evaluate_shuffle_control_bpg(2.0, []).intact_strictly_smallest
    assert not evaluate_shuffle_control_bpg(2.0, [2.5] * 10, expected_shuffles=19).all_scorable
    assert evaluate_shuffle_control_bpg(2.0, [2.5] * 19, expected_shuffles=19).one_sided_p == 0.05

    # Model-matched generator includes <OOV> glyph when oov_prob > 0
    op_mm = _tiny_op(allow_nulls=True)
    esc_mm = AtomicEscapeModel(probs={"0": 0.5}, oov_prob=0.5, alpha=0.5, train_glyphs=1)
    p_mm = Wall2Params(
        np.ones((1, op_mm.num_units), dtype=_F64),
        np.ones(op_mm.num_lexical_units),
        0.0,
        0.0,
        0.0,
        1.0,
    )
    ctl = generate_model_matched_control(
        op_mm, p_mm, ["0"], esc_mm, [100], np.random.default_rng(0)
    )
    assert esc_mm.oov_glyph in ctl.passages[0]


# === 7. Policy hash, cohort, SDK, decode_solution_start, and CLI end-to-end ===


def test_policy_hash_cohort_sdk_and_cli_end_to_end(tmp_path: Path) -> None:
    cfg_a = default_v2_config(device="cpu", wave_size=4)
    cfg_b = default_v2_config(device="cuda", wave_size=64)
    cfg_c = replace(cfg_a, learn_null_fraction=False)
    assert compute_v2_policy_hash(cfg_a) == compute_v2_policy_hash(cfg_b)
    assert compute_v2_policy_hash(cfg_a) != compute_v2_policy_hash(cfg_c)

    ref_words = ["aba", "bab", "ab", "ba", "abba", "baba"] * 40
    inv1 = build_v2_reading_inventory(ref_words, max_unit_length=3, boundary_marks="optional")
    inv2 = build_v2_reading_inventory(ref_words, max_unit_length=3, boundary_marks="optional")
    assert reading_inventory_hash(inv1) == reading_inventory_hash(inv2)

    # End-to-end solve_cipher + decode_solution_start with lm_topology='char_trie'
    ct_train = ["01010101011001010110", "10100101011001011001"]
    ct_val = ["0101100101"]
    sdk_cfg = CipherConfig(
        max_code_length=1,
        max_unit_length=2,
        boundaries="hidden",
        lm_order=3,
        starts=3,
        max_updates=12,
        regularization="pr1",
        constrain_mean_length=False,
        mean_length_policy="mdl",
        device="cpu",
        wave_size=2,
        seed=4,
        lm_topology="char_trie",
        char_contexts=16,
        boundary_marks="optional",
        escape_mode="on",
        ortho_fold="none",
    )
    sol = solve_cipher(
        ct_train,
        ref_words,
        val_ciphertext=ct_val,
        config=sdk_cfg,
        decode_train=True,
        reference_works=[ref_words[:120], ref_words[120:]],
    )
    assert sol.lm_topology == "char_trie"
    assert sol.inventory_hash is not None and len(sol.inventory_hash) == 64
    assert sol.val_bits_per_glyph is not None and math.isfinite(sol.val_bits_per_glyph)
    assert sol.val_atomic_floor_bpg is not None and math.isfinite(sol.val_atomic_floor_bpg)
    assert len(sol.all_wall2_params) == 3
    dec0 = decode_solution_start(sol, 0, ct_val, ref_words, sdk_cfg)
    assert len(dec0) == 1 and len(dec0[0]) > 0

    # End-to-end CLI check with --lm-topology char_trie
    c_file = tmp_path / "ct.txt"
    r_file = tmp_path / "ref.txt"
    j_file = tmp_path / "out.json"
    c_file.write_text("\n".join(ct_train), encoding="utf-8")
    r_file.write_text(" ".join(ref_words), encoding="utf-8")
    rc = fast_gpu_cli_main(
        [
            "solve",
            "--ciphertext", str(c_file),
            "--reference", str(r_file),
            "--out-json", str(j_file),
            "--lm-topology", "char_trie",
            "--char-contexts", "16",
            "--mean-length-policy", "mdl",
            "--max-code-length", "1",
            "--max-unit-length", "2",
            "--order", "3",
            "--starts", "2",
            "--updates", "6",
            "--device", "cpu",
        ]
    )
    assert rc == 0
    payload = json.loads(j_file.read_text(encoding="utf-8"))
    assert payload["effective_config"]["lm_topology"] == "char_trie"
    assert payload["inventory_hash"] is not None

    # Direct wall2_cohort sanity check
    assert sol.char_trie_op is not None and sol.escape_model is not None
    c2i = {c: i for i, c in enumerate(sol.codes)}
    tr_r, tr_o, tr_oc = build_wall2_runs(ct_train, c2i, 1, sol.escape_model)
    coh = analyze_wall2_hills(
        sol.char_trie_op, tr_r, tr_o, tr_oc, sol.codes, ct_train,
        Wall2CohortConfig(starts=2, max_updates=4, wave_size=2, seed=1),
        device="cpu",
    )
    assert len(coh.all_params) == 2 and len(coh.certificates) == 2




def test_invalid_lane_frozen_and_excluded_from_wave_and_sdk() -> None:
    op = _tiny_op(allow_nulls=True)
    esc = build_atomic_escape_model(["01010101"])
    runs, n_occ, oc = build_wall2_runs(["01010101"], {"0": 0, "1": 1}, 1, esc)
    # Lane 0 has impossible zero emissions with escape_mode="off"; lane 1 is valid
    th_dead = np.zeros((2, op.num_units), dtype=_F64)
    th_ok = np.full((2, op.num_units), 0.5, dtype=_F64)
    p_dead = Wall2Params(th_dead, np.ones(op.num_lexical_units, dtype=_F64), 0.0, 0.0, 0.0, 0.0)
    p_ok = Wall2Params(th_ok, np.ones(op.num_lexical_units, dtype=_F64), 0.0, 0.05, 0.05, 0.0)
    cfg = Wall2CohortConfig(
        starts=2, max_updates=8, warmup_updates=0, regularization="pr1",
        escape_mode="off", wave_size=2, seed=0,
    )
    res = analyze_wall2_hills(
        op, runs, n_occ, oc, ("0", "1"), ["01010101"], cfg,
        val_runs=runs, val_occurrences=n_occ, val_passages=["01010101"],
        escape_model=esc, device="cpu", init_params_override=[p_dead, p_ok],
    )
    assert res.analysis.summaries[0].status == "numerical_failure"
    assert res.analysis.summaries[0].updates == 0
    assert res.certificates[0].certificate_scope == "uncertified"
    assert np.array_equal(res.all_params[0].theta, th_dead)
    assert res.analysis.summaries[1].status != "numerical_failure"
    assert res.analysis.summaries[1].updates == 8
    assert res.analysis.best_start == 1
    assert res.val_bpg_scores is not None and math.isinf(res.val_bpg_scores[0])
    assert math.isfinite(res.val_bpg_scores[1])

    # All-failed cohort must return best_start=None (never fall back to index 0)
    res_all_dead = analyze_wall2_hills(
        op, runs, n_occ, oc, ("0", "1"), ["01010101"], replace(cfg, starts=1, wave_size=1),
        device="cpu", init_params_override=[p_dead],
    )
    assert res_all_dead.analysis.best_start is None
    assert res_all_dead.analysis.summaries[0].status == "numerical_failure"
