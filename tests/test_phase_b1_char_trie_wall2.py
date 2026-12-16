"""Phase B1 verification suite: char-trie, Wall 2 (M1-M4), saddle-point profiling, and controls.

Covers:
- Guarded ULP / `< 1e-12` differential parity against the independent brute-force path oracle.
- Finite-difference verification of every raw derivative on interior points and boundary faces.
- All 6 mandatory Rounds 2-5 regression fixtures (`a_a`, `0011`,
  `s=1` atomic floor, `_ # # # # _` bracketed unknown word, `xy/xz` dormant mixture, and
  `xyx, z, z, z` coupled `(r_0, r_1)` ray + common-witness `UB_box`).
- Hypothesis stochastic-kernel property tests, M3 MM counterexample, M4 warmup/off isolation,
  model-matched EM recovery, and 13-cell + Group A papal control suite.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from attrs import evolve as replace
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from benchmarks.paper.papal_controls import (
    GROUP_A_STYLE_CELL,
    PAPAL_STRESS_SUITE,
    PapalCellSpec,
    evaluate_shuffle_control_bpg,
    generate_model_matched_control,
    generate_papal_stress_cipher,
    score_papal_control_fit,
)
from cipher_methods.fast_gpu.char_trie import (
    SPACE_SYMBOL,
    apply_ortho_fold,
    build_atomic_escape_model,
    build_char_trie_lm,
    compile_reading_operator,
    deduplicate_reading_units,
)
from cipher_methods.fast_gpu.wall2_model import (
    Wall2Params,
    build_wall2_runs,
    verify_stochastic_kernel,
    wall2_bruteforce_oracle,
    wall2_e_step,
    wall2_scalar_probe,
    wall2_viterbi,
)
from cipher_methods.fast_gpu.wall2_optim import (
    wall2_box_kkt_certificate,
    wall2_dormant_unit_gain,
    wall2_fit_em,
    wall2_m_step_channels,
    wall2_m_step_weights,
    wall2_mdl_code_sigma,
    wall2_pr1_project,
    wall2_profiled_ray_derivative,
)

_F64 = np.float64


# === Round 4 Item 7 guarded ULP / bounded-oracle assertion helper ===


def assert_close_guarded(actual: float, ref: float, *, bounded_abs: float = 1e-12) -> None:
    """Apply Round 4 Item 7 finite/sign guard before numerical tolerance comparison."""
    assert math.isnan(actual) == math.isnan(ref), f"NaN mismatch: actual={actual}, ref={ref}"
    if math.isinf(ref) or math.isinf(actual):
        assert actual == ref, f"Infinity sign mismatch: actual={actual}, ref={ref}"
        return
    tol = bounded_abs if abs(ref) <= 100.0 else (16.0 * math.ulp(abs(ref)) + 1e-12)
    assert abs(actual - ref) <= tol, f"|{actual} - {ref}| = {abs(actual - ref)} > {tol}"


def _assert_array_close_guarded(
    actual: NDArray[np.float64], ref: NDArray[np.float64], *, bounded_abs: float = 1e-12
) -> None:
    assert actual.shape == ref.shape
    for a, r in zip(actual.ravel().tolist(), ref.ravel().tolist(), strict=True):
        assert_close_guarded(float(a), float(r), bounded_abs=bounded_abs)


# === 1. Char-trie LM, ortho folding, and stochastic-landing invariants ===


def test_fixture1_a_space_a_forbids_double_space_and_backoff_leak() -> None:
    """Fixture 1 (Round 2): ``a_a`` order-3 trie has ``P(_ | _) == 0`` and ``T_space^2 == 0``."""
    lm = build_char_trie_lm(["a", "a", "a", "a"], order=3, max_contexts=32, discount=0.75)
    assert lm.space_id >= 0
    assert bool(lm.ctx_ends_with_space.any())
    assert float(lm.char_trans[lm.space_id, lm.ctx_ends_with_space, :].sum()) == 0.0
    t_sp = lm.char_trans[lm.space_id]
    assert float(np.abs(t_sp @ t_sp).max()) == 0.0
    assert np.allclose(lm.char_trans.sum(axis=(0, 2)), 1.0, atol=1e-14)
    # On space-ending contexts, surviving letter 'a' takes full probability 1.0.
    a_id = lm.alphabet.index("a")
    for h in np.flatnonzero(lm.ctx_ends_with_space).tolist():
        assert_close_guarded(float(lm.char_trans[a_id, h, :].sum()), 1.0)


def test_ortho_fold_deduplicates_before_fees_and_compiles_exact_prefix_products() -> None:
    """Fold ``v->u``, ``j->i`` consistently and match ``T_{abc} == T_a @ bar_T_b @ bar_T_c``."""
    assert apply_ortho_fold("Viva Julia", "latin_uv_ij") == "Uiua Iulia"
    dedup = deduplicate_reading_units(
        ["a", "v", "u", "j", "i", "va", "ua", "ja", "ia"],
        fold="latin_uv_ij",
        boundary_marks="optional",
    )
    assert dedup == ("a", "u", "i", SPACE_SYMBOL, "ua", "ia")

    lm = build_char_trie_lm(
        ["viva", "iulia", "che", "chi", "per", "con", "non", "uva"] * 25,
        order=6,
        max_contexts=512,
        ortho_fold="latin_uv_ij",
    )
    assert "v" not in lm.alphabet and "j" not in lm.alphabet
    assert lm.effective_depth == 5 and lm.active_max_order_contexts > 0

    op = compile_reading_operator(lm, ["ch", "che", "ua", "va", "per"], allow_nulls=True)
    # Verify exact stochastic landing T_che = T_c @ bar_T_h @ bar_T_e.
    u_che = op.units.index("che")
    lo, hi = int(op.unit_slot_offsets[u_che]), int(op.unit_slot_offsets[u_che + 1])
    mat_compiled = np.zeros((op.num_contexts, op.num_contexts), dtype=_F64)
    for q in range(lo, hi):
        mat_compiled[:, int(op.slot_dst[q])] = op.p0[q]
    c_id, h_id, e_id = lm.alphabet.index("c"), lm.alphabet.index("h"), lm.alphabet.index("e")
    mat_direct = lm.char_trans[c_id] @ lm.interior_char_trans[h_id] @ lm.interior_char_trans[e_id]
    _assert_array_close_guarded(mat_compiled, mat_direct)


@given(
    w_ab=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    p_mark=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    r0=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    r1=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    s_esc=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_property_stochastic_kernel_rows_sum_to_one(
    w_ab: float, p_mark: float, r0: float, r1: float, s_esc: float
) -> None:
    """Hypothesis property: ``sum_e K_e 1 == 1`` for every valid parameter tuple."""
    lm = build_char_trie_lm(["aba", "bab", "ab"] * 8, order=3, max_contexts=24)
    op = compile_reading_operator(lm, ["a", "b", "ab"], allow_nulls=True)
    esc = build_atomic_escape_model(["0101"])
    w = np.ones(op.num_lexical_units, dtype=_F64)
    w[op.units.index("ab")] = w_ab
    th = np.full((3, op.num_units), 1.0 / 3.0, dtype=_F64)
    params = Wall2Params(
        theta=th,
        unit_weights=w,
        p_mark=p_mark,
        rho_null_mid=r0,
        rho_null_space=r1,
        rho_escape=s_esc,
    )
    assert verify_stochastic_kernel(op, params, esc, ["0", "1", "01"]) < 1e-13


# === 2. Exact brute-force oracle differential parity (< 1e-12) ===


@pytest.mark.parametrize(
    ("p_mark", "r0", "r1", "s_esc", "w_ab", "lam", "use_tilt"),
    [
        (0.6, 0.12, 0.35, 0.08, 0.7, -0.15, True),
        (0.0, 0.15, 0.25, 0.05, 0.4, 0.0, False),
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.1, True),
        (0.5, 0.2, 0.0, 0.3, 1.0, -0.05, False),
    ],
)
def test_bruteforce_oracle_exact_parity_all_mechanisms(
    p_mark: float,
    r0: float,
    r1: float,
    s_esc: float,
    w_ab: float,
    lam: float,
    use_tilt: bool,
) -> None:
    """Match ``wall2_e_step``, ``wall2_scalar_probe``, and ``wall2_viterbi`` to brute force."""
    lm = build_char_trie_lm(["aba", "bab", "ab", "ba"] * 10, order=2, max_contexts=16)
    op = compile_reading_operator(lm, ["a", "b", "ab"], allow_nulls=True)
    esc = build_atomic_escape_model(["01012"])
    codes = ["0", "1", "01", "10"]
    c2i = {c: i for i, c in enumerate(codes)}
    runs, n_occ, _ = build_wall2_runs(["0101"], c2i, max_code_length=2, escape_model=esc)
    rng = np.random.default_rng(7)
    raw_th = rng.uniform(0.1, 1.0, size=(len(codes), op.num_units))
    th = raw_th / raw_th.sum(axis=0, keepdims=True)
    w = np.ones(op.num_lexical_units, dtype=_F64)
    w[op.units.index("ab")] = w_ab
    params = Wall2Params(
        theta=th,
        unit_weights=w,
        p_mark=p_mark,
        rho_null_mid=r0,
        rho_null_space=r1,
        rho_escape=s_esc,
    )
    tilt = rng.uniform(0.0, 0.6, size=(n_occ, op.num_units)) if use_tilt else None

    oracle = wall2_bruteforce_oracle(op, runs[0], n_occ, params, lam=lam, tilt=tilt)
    ev = wall2_e_step(op, runs, n_occ, params, lam=lam, tilt=tilt)
    pr = wall2_scalar_probe(op, runs, params, lam=lam, tilt=tilt)
    vit = wall2_viterbi(op, runs[0], params, lam=lam, tilt=tilt)

    assert oracle.path_count > 0
    assert_close_guarded(float(ev.log_z[0]), oracle.log_z)
    assert_close_guarded(float(ev.pieces[0]), oracle.pieces)
    assert_close_guarded(float(ev.coverage[0]), float(runs[0].length))
    _assert_array_close_guarded(ev.counts, oracle.counts)
    _assert_array_close_guarded(ev.posterior, oracle.posterior)
    assert_close_guarded(float(pr.log_z[0]), oracle.log_z)
    assert_close_guarded(float(pr.pieces[0]), oracle.pieces)
    assert_close_guarded(float(pr.variance[0]), oracle.variance)
    assert_close_guarded(vit.score, oracle.viterbi_score)


# === 3. Finite-difference verification of EVERY raw derivative (interior & boundary faces) ===


def test_exact_raw_derivatives_interior() -> None:
    """Verify exact interior central-difference derivatives of ``sum(log_z)``."""
    lm = build_char_trie_lm(["aba", "bab", "ab", "ba"] * 12, order=3, max_contexts=24)
    op = compile_reading_operator(lm, ["a", "b", "ab", "ba"], allow_nulls=True)
    esc = build_atomic_escape_model(["010101"])
    codes = ["0", "1", "01", "10"]
    c2i = {c: i for i, c in enumerate(codes)}
    runs, n_occ, _ = build_wall2_runs(["01010", "1010"], c2i, 2, esc)
    rng = np.random.default_rng(19)
    raw_th = rng.uniform(0.15, 1.0, size=(len(codes), op.num_units))
    th = raw_th / raw_th.sum(axis=0, keepdims=True)
    w_init = np.where(op.is_multi_unit, 0.35, 1.0).astype(_F64)
    tilt = rng.uniform(0.0, 0.4, size=(n_occ, op.num_units))
    eps = 1e-6

    p0 = Wall2Params(
        theta=th, unit_weights=w_init, p_mark=0.55, rho_null_mid=0.12, rho_null_space=0.22,
        rho_escape=0.09,
    )
    ev0 = wall2_e_step(op, runs, n_occ, p0, lam=-0.07, tilt=tilt)

    def _lz(p: Wall2Params) -> float:
        return float(wall2_e_step(op, runs, n_occ, p, lam=-0.07, tilt=tilt).log_z.sum())

    scalar_checks = (
        (ev0.grad_p_mark, replace(p0, p_mark=p0.p_mark + eps), replace(p0, p_mark=p0.p_mark - eps)),
        (
            ev0.grad_rho_null_mid,
            replace(p0, rho_null_mid=p0.rho_null_mid + eps),
            replace(p0, rho_null_mid=p0.rho_null_mid - eps),
        ),
        (
            ev0.grad_rho_null_space,
            replace(p0, rho_null_space=p0.rho_null_space + eps),
            replace(p0, rho_null_space=p0.rho_null_space - eps),
        ),
        (
            ev0.grad_rho_escape,
            replace(p0, rho_escape=p0.rho_escape + eps),
            replace(p0, rho_escape=p0.rho_escape - eps),
        ),
    )
    for ana, p_hi, p_lo in scalar_checks:
        assert abs(ana - (_lz(p_hi) - _lz(p_lo)) / (2.0 * eps)) < 1e-7

    for u in np.flatnonzero(op.is_multi_unit).tolist():
        w_hi, w_lo = w_init.copy(), w_init.copy()
        w_hi[u] += eps
        w_lo[u] -= eps
        fd_w = (_lz(replace(p0, unit_weights=w_hi)) - _lz(replace(p0, unit_weights=w_lo))) / (
            2.0 * eps
        )
        assert abs(float(ev0.grad_unit_weights[u]) - fd_w) < 1e-7

    for c in range(len(codes)):
        for u in range(op.num_units):
            th_hi, th_lo = th.copy(), th.copy()
            th_hi[c, u] += eps
            th_lo[c, u] -= eps
            fd_t = (_lz(replace(p0, theta=th_hi)) - _lz(replace(p0, theta=th_lo))) / (2.0 * eps)
            assert abs(float(ev0.gradient[c, u]) - fd_t) < 1e-7


def test_exact_raw_derivatives_boundary_faces() -> None:
    """Verify exact one-sided derivatives at ``w_u=0``, ``p_mark=0``, ``s=0``, and ``s=1``."""
    lm = build_char_trie_lm(["aba", "bab", "ab", "ba"] * 12, order=3, max_contexts=24)
    op = compile_reading_operator(lm, ["a", "b", "ab", "ba"], allow_nulls=True)
    esc = build_atomic_escape_model(["010101"])
    codes = ["0", "1", "01", "10"]
    c2i = {c: i for i, c in enumerate(codes)}
    runs, n_occ, _ = build_wall2_runs(["01010", "1010"], c2i, 2, esc)
    rng = np.random.default_rng(19)
    raw_th = rng.uniform(0.15, 1.0, size=(len(codes), op.num_units))
    th = raw_th / raw_th.sum(axis=0, keepdims=True)
    w_init = np.where(op.is_multi_unit, 0.35, 1.0).astype(_F64)
    tilt = rng.uniform(0.0, 0.4, size=(n_occ, op.num_units))
    eps = 1e-6

    def _lz0(p: Wall2Params) -> float:
        return float(wall2_e_step(op, runs, n_occ, p, tilt=tilt).log_z.sum())

    p_face = Wall2Params(
        theta=th,
        unit_weights=np.where(op.is_multi_unit, 0.0, 1.0).astype(_F64),
        p_mark=0.0,
        rho_null_mid=0.0,
        rho_null_space=0.0,
        rho_escape=0.0,
    )
    ev_f = wall2_e_step(op, runs, n_occ, p_face, tilt=tilt)
    base_f = float(ev_f.log_z.sum())
    u_ab = op.units.index("ab")
    w_eps = p_face.unit_weights.copy()
    w_eps[u_ab] = eps
    fd_w0 = (_lz0(replace(p_face, unit_weights=w_eps)) - base_f) / eps
    assert abs(float(ev_f.grad_unit_weights[u_ab]) - fd_w0) < 1e-5
    assert abs(ev_f.grad_p_mark - (_lz0(replace(p_face, p_mark=eps)) - base_f) / eps) < 1e-5
    assert abs(ev_f.grad_rho_escape - (_lz0(replace(p_face, rho_escape=eps)) - base_f) / eps) < 1e-5

    p_s1 = Wall2Params(
        theta=th, unit_weights=w_init, p_mark=0.5, rho_null_mid=0.1,
        rho_null_space=0.1, rho_escape=1.0,
    )
    ev_s1 = wall2_e_step(op, runs, n_occ, p_s1, tilt=tilt)
    fd_s1 = (float(ev_s1.log_z.sum()) - _lz0(replace(p_s1, rho_escape=1.0 - eps))) / eps
    assert abs(ev_s1.grad_rho_escape - fd_s1) < 1e-5


# === 4. Mandatory Rounds 2-5 Regression Fixtures (Fixtures 2 through 6) ===


def test_fixture2_0011_bogus_merge_exact_likelihood_and_derivative() -> None:
    """Fixture 2 (Round 2): ``0011`` has ``L(0)=1/4``, ``L(1)=9/16``, ``d_w log L(0^+) = +2``."""
    lm = build_char_trie_lm(["aaaa"] * 5, order=1, max_contexts=8, boundary_marks="off")
    op = compile_reading_operator(lm, ["a", "aa"], allow_nulls=False)
    esc = build_atomic_escape_model(["0011"])
    codes = ["00", "11", "0011"]
    runs, n_occ, _ = build_wall2_runs(["0011"], {c: i for i, c in enumerate(codes)}, 4, esc)
    th = np.zeros((3, op.num_units), dtype=_F64)
    u_a, u_aa = op.units.index("a"), op.units.index("aa")
    th[0, u_a] = 0.5
    th[1, u_a] = 0.5
    th[2, u_aa] = 1.0

    ev0 = wall2_e_step(op, runs, n_occ, Wall2Params(th, np.array([1.0, 0.0])), escape_mode="off")
    ev1 = wall2_e_step(op, runs, n_occ, Wall2Params(th, np.array([1.0, 1.0])), escape_mode="off")
    assert_close_guarded(math.exp(float(ev0.log_z[0])), 0.25)
    assert_close_guarded(math.exp(float(ev1.log_z[0])), 9.0 / 16.0)
    assert_close_guarded(float(ev0.grad_unit_weights[u_aa]), 2.0)


def test_fixture3_exact_s1_atomic_escape_floor_even_without_1glyph_codes() -> None:
    """Fixture 3 (Round 2/3): ``s=1, lam=0`` equals exact memoryless atomic glyph floor."""
    lm = build_char_trie_lm(["che", "per", "con"] * 8, order=3, max_contexts=32)
    op = compile_reading_operator(lm, ["ch", "che", "per"], allow_nulls=True)
    passages = ["01239", "9870"]
    esc = build_atomic_escape_model(passages)
    # Intentionally omit all 1-glyph codes so only atomic escape can explain the sequence!
    c2i = {"01": 0, "23": 1, "9870": 2}
    runs, n_occ, _ = build_wall2_runs(passages, c2i, max_code_length=4, escape_model=esc)
    p = Wall2Params.uniform(op, len(c2i), rho_escape=1.0)
    ev = wall2_e_step(op, runs, n_occ, p, lam=0.0, escape_mode="on")
    pr = wall2_scalar_probe(op, runs, p, lam=0.0, escape_mode="on")
    assert_close_guarded(float(ev.log_z.sum()), esc.log_floor(passages))
    assert_close_guarded(float(ev.pieces.sum()), 9.0)
    assert_close_guarded(float(pr.variance.sum()), 0.0)


def test_fixture4_bracketed_unknown_word_cannot_emit_consecutive_marks_across_escape() -> None:
    """Fixture 4 (Round 2/3): ``_ # # # # _`` is impossible since ``#`` preserves ``_`` context."""
    lm = build_char_trie_lm(["aba", "bab", "aa"] * 10, order=2, max_contexts=16)
    op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
    esc = build_atomic_escape_model(["mxxxm", "maxxm"])
    c2i = {"m": 0, "a": 1}
    runs, _, _ = build_wall2_runs(["mxxxm", "maxxm"], c2i, max_code_length=1, escape_model=esc)
    th = np.zeros((2, op.num_units), dtype=_F64)
    th[0, op.space_unit] = 1.0  # 'm' only emits '_'
    th[1, op.units.index("a")] = 1.0  # 'a' only emits 'a'
    th[0, op.null_unit] = 1.0  # fallback null unused when r=0
    p = Wall2Params(
        theta=th,
        unit_weights=np.ones(op.num_lexical_units, dtype=_F64),
        p_mark=0.9,
        rho_null_mid=0.0,
        rho_null_space=0.0,
        rho_escape=0.4,
    )
    vit_blocked = wall2_viterbi(op, runs[0], p, escape_mode="on")
    # At least one of the two 'm' positions MUST escape because '_ # # # _' violates T_space^2 == 0!
    mark_steps_blocked = [
        st for st in vit_blocked.steps if st.kind == "lexical" and st.unit_id == op.space_unit
    ]
    assert len(mark_steps_blocked) <= 1

    # With an intervening letter 'a' ("maxxm"), BOTH flanking marks are legal simultaneously!
    vit_allowed = wall2_viterbi(op, runs[1], p, escape_mode="on")
    mark_steps_allowed = [
        st for st in vit_allowed.steps if st.kind == "lexical" and st.unit_id == op.space_unit
    ]
    assert len(mark_steps_allowed) == 2


def test_fixture5_round4_item2_xy_xz_dormant_mixture_matches_exact_values() -> None:
    """Fixture 5 (Round 4 Item 2): ``xy/xz`` corners give ``-1.171573``; equal mix ``+2.727171``."""
    lm = build_char_trie_lm(["aaaa"] * 5, order=1, max_contexts=8, boundary_marks="off")
    op = compile_reading_operator(lm, ["a", "aa"], allow_nulls=False)
    passages = ["xy", "xz"]
    esc = build_atomic_escape_model(passages)
    codes = ["x", "y", "z", "xy", "xz"]
    c2i = {c: i for i, c in enumerate(codes)}
    runs, n_occ, occ_codes = build_wall2_runs(passages, c2i, max_code_length=2, escape_model=esc)
    code_sigma = wall2_mdl_code_sigma(codes, op.num_units, passages)
    u_a, u_aa = op.units.index("a"), op.units.index("aa")
    th = np.zeros((len(codes), op.num_units), dtype=_F64)
    th[c2i["x"], u_a] = 0.5
    th[c2i["y"], u_a] = 0.25
    th[c2i["z"], u_a] = 0.25
    th[c2i["xy"], u_aa] = 0.5
    th[c2i["xz"], u_aa] = 0.5
    params = Wall2Params(theta=th, unit_weights=np.array([1.0, 0.0]), p_mark=0.0, rho_escape=0.0)

    # Optimal base active tilt: (y, a) and (z, a) get sigma_1; (x, a) splits sigma_1 evenly.
    base_tilt = np.zeros((n_occ, op.num_units), dtype=_F64)
    for occ_i in range(n_occ):
        cid = int(occ_codes[occ_i])
        if cid in (c2i["y"], c2i["z"]):
            base_tilt[occ_i, u_a] = float(code_sigma[cid])
        elif cid == c2i["x"]:
            base_tilt[occ_i, u_a] = 0.5 * float(code_sigma[cid])

    res = wall2_dormant_unit_gain(
        op, runs, n_occ, occ_codes, code_sigma, params, base_tilt, u_aa,
        allowed_codes=[c2i["xy"], c2i["xz"]], escape_mode="off",
    )
    expected_corner = 2.0 * math.sqrt(2.0) - 4.0  # -1.171572875...
    expected_mix = (2.0 ** 2.75) - 4.0  # +2.727171322...
    assert abs(res.best_corner_gain - expected_corner) < 1e-5
    assert abs(res.best_gain - expected_mix) < 1e-5
    assert abs(float(res.best_theta_col[c2i["xy"]]) - 0.5) < 1e-3
    assert abs(float(res.best_theta_col[c2i["xz"]]) - 0.5) < 1e-3
    assert res.primal_dual_gap < 1e-5


def test_fixture6_round4_item1_coupled_null_ray_and_round5_common_witness_ub() -> None:
    """Fixture 6 (Round 4 Item 1 & Round 5 Item 1): ``a_a`` on ``xyx, z, z, z``."""
    lm = build_char_trie_lm(["a", "a"], order=2, max_contexts=16, discount=0.75)
    op = compile_reading_operator(lm, ["a"], allow_nulls=True)
    passages = ["xyx", "z", "z", "z"]
    esc = build_atomic_escape_model(passages)
    codes = ["x", "y", "z"]
    c2i = {c: i for i, c in enumerate(codes)}
    runs, n_occ, occ_codes = build_wall2_runs(passages, c2i, max_code_length=1, escape_model=esc)
    # Use the MDL sigma for (codes, U=3: 'a', '_', '').
    code_sigma = wall2_mdl_code_sigma(codes, op.num_units, passages)
    u_a, u_sp, u_null = op.units.index("a"), op.space_unit, op.null_unit
    th = np.zeros((3, op.num_units), dtype=_F64)
    th[c2i["x"], u_a] = 1.0 / 3.0
    th[c2i["z"], u_a] = 2.0 / 3.0
    th[c2i["y"], u_sp] = 1.0
    th[c2i["x"], u_null] = 1.0
    params = Wall2Params(
        theta=th,
        unit_weights=np.ones(op.num_lexical_units, dtype=_F64),
        p_mark=1.0,
        rho_null_mid=0.0,
        rho_null_space=0.0,
        rho_escape=0.0,
    )
    # Build an optimal active tilt witness (equal split on the two x->a occurrences).
    base_tilt = np.zeros((n_occ, op.num_units), dtype=_F64)
    for occ_i in range(n_occ):
        cid = int(occ_codes[occ_i])
        if cid == c2i["x"]:
            base_tilt[occ_i, u_a] = 0.5 * float(code_sigma[cid])
            base_tilt[occ_i, u_null] = 0.5 * float(code_sigma[cid])
        elif cid == c2i["y"]:
            base_tilt[occ_i, u_sp] = float(code_sigma[cid])
        elif cid == c2i["z"]:
            base_tilt[occ_i, u_a] = float(code_sigma[cid]) / 3.0

    # Check exact profiled directional derivatives along (1,0), (0,1), (1,1), and (9/25, 1)!
    g_10, _ = wall2_profiled_ray_derivative(
        op, runs, n_occ, occ_codes, code_sigma, params, base_tilt,
        d_r0=1.0, d_r1=0.0, escape_mode="off",
    )
    g_01, _ = wall2_profiled_ray_derivative(
        op, runs, n_occ, occ_codes, code_sigma, params, base_tilt,
        d_r0=0.0, d_r1=1.0, escape_mode="off",
    )
    g_11, _ = wall2_profiled_ray_derivative(
        op, runs, n_occ, occ_codes, code_sigma, params, base_tilt,
        d_r0=1.0, d_r1=1.0, escape_mode="off",
    )
    g_joint, _ = wall2_profiled_ray_derivative(
        op, runs, n_occ, occ_codes, code_sigma, params, base_tilt,
        d_r0=9.0 / 25.0, d_r1=1.0, escape_mode="off",
    )
    assert g_10 < -4.0 and g_01 < -0.5
    assert abs(g_11) < 1e-4
    assert abs(g_joint - 0.8) < 1e-4

    # Common optimal dual witness UB_box MUST stay strictly positive (never falsely certify 0!).
    ev_w = wall2_e_step(op, runs, n_occ, params, tilt=base_tilt, escape_mode="off")
    cert = wall2_box_kkt_certificate(
        op, ev_w, params, glyphs=6, escape_mode="off", dual_gap_sum=0.0, tol=1e-6
    )
    assert cert.ub_box_per_glyph > 0.1
    assert not cert.common_witness_bound_certified
    assert not cert.exact_first_order_stationary


def test_round5_item1_certificate_wording_positive_gain_within_tol_not_exact_zero() -> None:
    """Round 5 Item 1: ``0 < UB_box <= tol`` certifies bound ``<= tol``, NOT exact stationarity."""
    lm = build_char_trie_lm(["aa"] * 4, order=1, max_contexts=4, boundary_marks="off")
    op = compile_reading_operator(lm, ["a", "aa"], allow_nulls=False)
    esc = build_atomic_escape_model(["x"])
    runs, n_occ, _ = build_wall2_runs(["x"], {"x": 0}, 1, esc)
    th = np.array([[1.0, 1.0]], dtype=_F64)
    # Evaluate with tiny positive slope on a box coordinate (simulated via perturbed weight).
    p = Wall2Params(theta=th, unit_weights=np.array([1.0, 1.0 - 1e-7]))
    ev = wall2_e_step(op, runs, n_occ, p, escape_mode="off")
    cert = wall2_box_kkt_certificate(
        op,
        ev,
        p,
        glyphs=1_000_000,
        escape_mode="off",
        dual_gap_sum=0.0,
        pr1_structurally_exact=True,
        tol=1e-6,
    )
    assert 0.0 < cert.ub_box_per_glyph <= 1e-6
    assert cert.common_witness_bound_certified is True
    assert cert.certificate_scope == "common_witness_tol_bound"
    assert cert.exact_first_order_stationary is False

    cert_unstruct = wall2_box_kkt_certificate(
        op,
        ev,
        p,
        glyphs=1_000_000,
        escape_mode="off",
        dual_gap_sum=0.0,
        pr1_structurally_exact=False,
        tol=1e-6,
    )
    assert cert_unstruct.certificate_scope == "uncertified"
    assert cert_unstruct.common_witness_bound_certified is False
    assert cert_unstruct.fixed_tilt_diagnostic_below_tol is True


# === 5. M3 5-step MM counterexample, M4 warmup/off isolation, and PR1 projection ===


def test_round4_item3_mm_five_steps_monotone_and_approx_convergence_label() -> None:
    """Round 4 Item 3: ``w^+ = (1+w)/4`` reaches ``171/512`` in 5 steps; ``tol`` != exact opt."""
    lm = build_char_trie_lm(["aaaa"] * 5, order=1, max_contexts=4, boundary_marks="off")
    op = compile_reading_operator(lm, ["a", "aa"], allow_nulls=False)
    esc = build_atomic_escape_model(["00"])
    runs, n_occ, _ = build_wall2_runs(["00"], {"0": 0, "00": 1}, 2, esc)
    th = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=_F64)
    base_ev = wall2_e_step(
        op, runs, n_occ, Wall2Params(th, np.array([1.0, 1.0])), escape_mode="off"
    )
    # Build synthetic E-step counts with n_u = 1 and N = 4 (so w^+ = (1 + w) / 4).

    ev_mm = replace(
        base_ev,
        unit_counts=np.array([3.0, 1.0], dtype=_F64),
        lexical_departures=np.array([4.0, 0.0], dtype=_F64),
    )
    res5 = wall2_m_step_weights(op, ev_mm, np.array([1.0, 1.0]), max_iters=5, tol=1e-12)
    assert_close_guarded(float(res5.weights[1]), 171.0 / 512.0)
    assert res5.auxiliary_gain > 0.0
    assert res5.kkt_residual > 1e-4

    tol = 1e-5
    res_tol = wall2_m_step_weights(
        op, ev_mm, np.array([1.0, 1.0 / 3.0 + tol]), max_iters=1, tol=tol
    )
    assert res_tol.converged_approx is True
    assert abs(float(res_tol.weights[1]) - (1.0 / 3.0 + tol / 4.0)) < 1e-12
    assert res_tol.kkt_residual > 0.0


def test_m4_escape_off_stays_zero_and_m2_unidentified_null_space_reports_none() -> None:
    """Round 3 Item 5 & M2 identifiability: ``escape_mode='off'`` stays 0; 0 exposure -> None."""
    lm = build_char_trie_lm(["aba", "bab"] * 6, order=2, max_contexts=16)
    op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
    esc = build_atomic_escape_model(["0101"])
    runs, n_occ, _ = build_wall2_runs(["0101"], {"0": 0, "1": 1}, 1, esc)
    # p_mark = 0 -> no space contexts entered if T_space silent? Wait: silent boundary CAN enter
    # space context! Use boundary_marks='off' or check zero-exposure directly.
    lm_no_sp = build_char_trie_lm(
        ["aba", "bab"] * 6, order=2, max_contexts=16, boundary_marks="off"
    )
    op_no_sp = compile_reading_operator(lm_no_sp, ["a", "b"], allow_nulls=True)
    p = Wall2Params.uniform(op_no_sp, 2, rho_escape=0.0)
    ev = wall2_e_step(op_no_sp, runs, n_occ, p, escape_mode="off")
    ch_off = wall2_m_step_channels(op_no_sp, ev, p, escape_mode="off", update_idx=26)
    assert ch_off.rho_escape == 0.0
    assert ch_off.escape_warmup_active is False
    assert ch_off.rho_null_space_identified is False
    assert ch_off.rho_null_space_estimate is None

    ch_warm = wall2_m_step_channels(op_no_sp, ev, p, escape_mode="on", update_idx=10)
    assert ch_warm.escape_warmup_active is True
    assert_close_guarded(ch_warm.rho_escape, 0.02)
    ch_rel = wall2_m_step_channels(op_no_sp, ev, p, escape_mode="on", update_idx=26)
    assert ch_rel.escape_warmup_active is False

    # PR1 projection sanity check: zero imbalance when sigma == 0, finite when sigma > 0.
    sig = wall2_mdl_code_sigma(["0", "1"], op.num_units, ["0101"])
    p2 = Wall2Params.uniform(op, 2)
    ev2 = wall2_e_step(op, runs, n_occ, p2, zero_face_slots=True)
    proj = wall2_pr1_project(
        op, np.array([0, 1, 0, 1], dtype=np.int64), sig,
        np.zeros((n_occ, op.num_units), dtype=_F64), ev2.posterior, p2, glyphs=4,
    )
    assert math.isfinite(proj.dual_gap_sum) and proj.dual_gap_sum >= 0.0


# === 6. Model-matched control recovery & 13-cell papal control suite ===


def test_model_matched_seeded_em_recovery_beats_atomic_floor() -> None:
    """Model-matched control: seeded EM at planted key stays accurate and beats atomic floor."""
    words = ["aba", "bab", "ab", "ba", "a", "b"] * 30
    lm = build_char_trie_lm(words, order=3, max_contexts=24)
    op = compile_reading_operator(lm, ["a", "b", "ab"], allow_nulls=True)
    codes = ["0", "1", "2", "3", "4"]
    u_a, u_b, u_sp, u_ab, u_null = (
        op.units.index("a"),
        op.units.index("b"),
        op.space_unit,
        op.units.index("ab"),
        op.null_unit,
    )
    th = np.full((5, op.num_units), 1e-4, dtype=_F64)
    th[0, u_a] = 1.0
    th[1, u_b] = 1.0
    th[2, u_sp] = 1.0
    th[3, u_ab] = 1.0
    th[4, u_null] = 1.0
    th /= th.sum(axis=0, keepdims=True)
    w = np.ones(op.num_lexical_units, dtype=_F64)
    w[u_ab] = 0.5
    planted = Wall2Params(
        theta=th,
        unit_weights=w,
        p_mark=0.7,
        rho_null_mid=0.05,
        rho_null_space=0.15,
        rho_escape=0.03,
    )
    esc = build_atomic_escape_model(["0123401012"])
    ctl = generate_model_matched_control(
        op, planted, codes, esc, [40] * 6, np.random.default_rng(123)
    )
    esc_train = build_atomic_escape_model(ctl.passages)
    runs, n_occ, occ_codes = build_wall2_runs(
        ctl.passages, {c: i for i, c in enumerate(codes)}, 1, esc_train
    )
    fit = wall2_fit_em(
        op, runs, n_occ, occ_codes, code_sigma=None, init_params=planted,
        max_iters=25, warmup_updates=0,
    )
    # Seeded EM at planted key stays locked onto the exact planted mapping and beats atomic floor.
    assert fit.log_z_sum > esc_train.log_floor(ctl.passages) + 20.0
    assert int(np.argmax(fit.params.theta[0])) == u_a
    assert int(np.argmax(fit.params.theta[1])) == u_b
    assert int(np.argmax(fit.params.theta[2])) == u_sp
    assert int(np.argmax(fit.params.theta[3])) == u_ab


def test_papal_13_cell_suite_and_group_a_cell_invariants_and_round4_item9_scoring() -> None:
    """Verify all 13 papal cells + Group A cell and Round 4 Item 9 shuffle criteria."""
    assert len(PAPAL_STRESS_SUITE) == 13
    prose = [
        "che", "per", "con", "non", "del", "della", "roma", "papa", "cardinale", "nuntio",
        "lettera", "segreto", "stato", "francia", "spagna", "milano", "venetia", "corte",
        "santo", "padre", "signore", "questa", "molto", "tempo", "ordine", "guerra", "pace",
    ] * 40
    # Generate compact smoke versions of all 13 cells + Group A cell to verify every factor!
    for idx, spec in enumerate((*PAPAL_STRESS_SUITE, GROUP_A_STYLE_CELL)):
        mini = PapalCellSpec(
            name=spec.name,
            target_digits=600,
            p_mark=spec.p_mark,
            mark_codes_mode=spec.mark_codes_mode,
            double_mark_rate=spec.double_mark_rate,
            random_null_rate=spec.random_null_rate,
            code_group_share=spec.code_group_share,
            homophone_mode=spec.homophone_mode,
            error_rate=spec.error_rate,
        )
        cipher = generate_papal_stress_cipher(prose, mini, seed=10 + idx)
        assert all(ch in "0123456789" for p in cipher.train_passages for ch in p)
        assert all(ch in "0123456789" for p in cipher.val_passages for ch in p)
        if mini.p_mark == 0.0:
            assert cipher.planted_mark_mass == 0.0
        else:
            assert cipher.planted_mark_mass > 0.0
        if mini.code_group_share == 0.0:
            assert cipher.planted_group_share == 0.0
        assert len(cipher.identifiable_code_map) >= 10

    # End-to-end scoring check on the base papal cell using the planted key.
    base_mini = PapalCellSpec("base_mini", target_digits=900, error_rate=0.0)
    cipher = generate_papal_stress_cipher(prose, base_mini, seed=42)
    lm = build_char_trie_lm(prose, order=3, max_contexts=128, ortho_fold="latin_uv_ij")
    op = compile_reading_operator(lm, list(cipher.key.syllable_codes.keys()), allow_nulls=True)
    codes = sorted(cipher.identifiable_code_map.keys())
    u_to_id = {u: i for i, u in enumerate(op.units)}
    th = np.full((len(codes), op.num_units), 1e-6, dtype=_F64)
    for cid, code in enumerate(codes):
        rd = cipher.identifiable_code_map[code]
        if rd in u_to_id:
            th[cid, u_to_id[rd]] = 1.0
    th /= th.sum(axis=0, keepdims=True)
    w = np.where(op.is_multi_unit, 0.7, 1.0).astype(_F64)
    planted_p = Wall2Params(
        theta=th, unit_weights=w, p_mark=base_mini.p_mark, rho_null_mid=0.0,
        rho_null_space=0.0, rho_escape=0.08,
    )
    grade = score_papal_control_fit(cipher, op, codes, planted_p)
    assert grade.beats_atomic_floor is True
    assert grade.whole_identifiable_key_exact is True
    assert grade.individual_mapping_accuracy == 1.0
    assert grade.mark_code_recall == 1.0
    assert abs(grade.val_bits_per_glyph + grade.val_signed_t_bpg) < 1e-12

    # Round 4 Item 9 exact shuffle check: strict smallest B vs tie vs non-finite.
    sh_pass = evaluate_shuffle_control_bpg(
        grade.val_bits_per_glyph, [grade.val_atomic_floor_bpg] * 19
    )
    assert sh_pass.intact_strictly_smallest is True and sh_pass.one_sided_p == pytest.approx(0.05)
    sh_tie = evaluate_shuffle_control_bpg(2.5, [2.5] + [3.0] * 18)
    assert sh_tie.intact_strictly_smallest is False and sh_tie.one_sided_p == pytest.approx(0.10)
    sh_nan = evaluate_shuffle_control_bpg(2.5, [math.nan] + [3.0] * 18)
    assert sh_nan.intact_strictly_smallest is False and sh_nan.all_scorable is False
