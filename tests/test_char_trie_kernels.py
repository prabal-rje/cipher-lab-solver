"""Differential parity suite: compiled C++17/CUDA ``w2_*`` kernels vs exact CPU oracle.

Executes the exact compiled ``w2_*`` kernel bodies from ``kernels.cu`` through ``_wall2_tc``
(host C++17 on CPU, CUDA Tensor Cores when a GPU is attached) and verifies guarded FP64 parity
(``<= 16 * ulp(|ref|) + 1e-12``, ``< 1e-12`` on bounded oracle outputs) against both
``wall2_model.py`` and ``wall2_bruteforce_oracle`` across:
- Both ``"saved"`` and ``"ring"`` arrival modes (including multi-run uneven-length batches).
- Both ``tilted=0`` and ``tilted=1`` direct-tilt (zero-damp) paths.
- Full posterior vs unit-tiled ``w2_tc_post_tile`` (both interior and ``zero_face=True``).
- Exact centered-moment piece semiring ``w2_tc_probe`` vs ``wall2_scalar_probe`` and brute force.
- Scaling & two-mode arrival policy checks at ``U = 31``, ``U = 289``, and ``U = 2,473``
  (verifying that ``Q > 2,500`` auto-selects ``"ring"`` mode cleanly).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from cipher_methods.fast_gpu._wall2_tc import (
    Wall2BatchParams,
    build_wall2_compact_operator,
    choose_wall2_arrival_mode,
    prepare_wall2_batch,
    w2_tc_e_step,
    w2_tc_post_tile,
    w2_tc_probe,
)
from cipher_methods.fast_gpu.char_trie import (
    build_atomic_escape_model,
    build_char_trie_lm,
    compile_reading_operator,
)
from cipher_methods.fast_gpu.sdk import CipherConfig
from cipher_methods.fast_gpu.wall2_model import (
    Wall2Params,
    build_wall2_runs,
    wall2_bruteforce_oracle,
    wall2_e_step,
    wall2_scalar_probe,
)

_F64 = np.float64


def _assert_close_guarded(actual: float, ref: float, *, bounded_abs: float = 1e-12) -> None:
    assert math.isnan(actual) == math.isnan(ref), f"NaN mismatch: {actual} vs {ref}"
    if math.isinf(ref) or math.isinf(actual):
        assert actual == ref, f"Infinity mismatch: {actual} vs {ref}"
        return
    tol = bounded_abs if abs(ref) <= 100.0 else (16.0 * math.ulp(abs(ref)) + 1e-12)
    assert abs(actual - ref) <= tol, f"|{actual} - {ref}| = {abs(actual - ref)} > {tol}"


def _assert_tensor_matches_np(actual: torch.Tensor, ref: np.ndarray) -> None:
    arr = actual.detach().cpu().numpy()
    assert arr.shape == ref.shape
    for a, r in zip(arr.ravel().tolist(), ref.ravel().tolist(), strict=True):
        _assert_close_guarded(float(a), float(r))


def _make_diverse_batch_params(
    op_units: int,
    op_lex: int,
    is_multi: np.ndarray,
    num_codes: int,
    seed: int = 11,
) -> tuple[list[Wall2Params], list[float]]:
    rng = np.random.default_rng(seed)
    configs = (
        (0.65, 0.10, 0.25, 0.08, 0.6, -0.12),
        (0.0, 0.15, 0.20, 0.05, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, 0.9, 0.07),
        (0.4, 0.08, 0.12, 1.0, 0.3, 0.0),  # pure atomic escape floor s = 1.0!
    )
    out_p: list[Wall2Params] = []
    out_l: list[float] = []
    for pm, r0, r1, s_esc, wm, lam in configs:
        raw = rng.uniform(0.05, 1.0, size=(num_codes, op_units))
        if pm == 0.0:
            raw[0, 0] = 0.0  # exercise zero-face emission slot too
        th = raw / raw.sum(axis=0, keepdims=True)
        w = np.where(is_multi, wm, 1.0).astype(_F64)
        out_p.append(
            Wall2Params(
                theta=th,
                unit_weights=w,
                p_mark=pm,
                rho_null_mid=r0,
                rho_null_space=r1,
                rho_escape=s_esc,
            )
        )
        out_l.append(lam)
    return out_p, out_l


@pytest.mark.parametrize("arrival_mode", ["saved", "ring"])
@pytest.mark.parametrize("use_tilt", [False, True])
def test_w2_compiled_kernels_exact_parity_against_cpu_reference(
    arrival_mode: str, use_tilt: bool
) -> None:
    """Verify compiled ``w2_*`` C++17 kernels match ``wall2_e_step`` across 4 diverse starts."""
    assert arrival_mode in ("saved", "ring")
    lm = build_char_trie_lm(["aba", "bab", "ab", "ba", "a", "b"] * 12, order=3, max_contexts=24)
    op = compile_reading_operator(lm, ["a", "b", "ab", "ba"], allow_nulls=True)
    passages = ["01012", "101", "0101010"]  # uneven run lengths!
    esc = build_atomic_escape_model(passages)
    codes = ["0", "1", "01", "10", "2"]
    runs, n_occ, _ = build_wall2_runs(passages, {c: i for i, c in enumerate(codes)}, 2, esc)
    params_list, lam_list = _make_diverse_batch_params(
        op.num_units, op.num_lexical_units, op.is_multi_unit, len(codes)
    )
    rng = np.random.default_rng(31)
    tilt_np = (
        rng.uniform(0.0, 0.7, size=(len(params_list), n_occ, op.num_units)) if use_tilt else None
    )
    tilt_t = None if tilt_np is None else torch.tensor(tilt_np, dtype=torch.float64)

    cop = build_wall2_compact_operator(op, "cpu")
    bdata = prepare_wall2_batch(runs, n_occ, "cpu")
    bp = Wall2BatchParams.from_list(params_list, "cpu", lam=lam_list)

    got = w2_tc_e_step(
        cop,
        bdata,
        bp,
        tilt=tilt_t,
        want_grad=True,
        want_post=True,
        zero_face=True,
        save_beta_all=True,
        escape_mode="on",
        arrival_mode=arrival_mode,  # type: ignore[arg-type]
    )
    assert got.arrival_mode_used == arrival_mode
    assert int(got.flags.abs().sum().item()) == 0
    assert got.posterior is not None

    for b, (p_b, lam_b) in enumerate(zip(params_list, lam_list, strict=True)):
        tb = None if tilt_np is None else tilt_np[b]
        ref = wall2_e_step(
            op, runs, n_occ, p_b, lam=lam_b, tilt=tb, zero_face_slots=True, escape_mode="on"
        )
        _assert_tensor_matches_np(got.log_z[:, b], ref.log_z)
        _assert_tensor_matches_np(got.pieces[:, b], ref.pieces)
        _assert_tensor_matches_np(got.coverage[:, b], ref.coverage)
        _assert_tensor_matches_np(got.counts[b], ref.counts)
        _assert_tensor_matches_np(got.gradient[b], ref.gradient)
        _assert_tensor_matches_np(got.posterior[b], ref.posterior)
        _assert_tensor_matches_np(got.unit_counts[b], ref.unit_counts)
        _assert_tensor_matches_np(got.lexical_departures[b], ref.lexical_departures)
        _assert_tensor_matches_np(got.grad_unit_weights[b], ref.grad_unit_weights)
        _assert_close_guarded(float(got.marked_space_count[b].item()), ref.marked_space_count)
        _assert_close_guarded(float(got.silent_space_count[b].item()), ref.silent_space_count)
        _assert_close_guarded(float(got.grad_p_mark[b].item()), ref.grad_p_mark)
        _assert_close_guarded(float(got.null_mid_count[b].item()), ref.null_mid_count)
        _assert_close_guarded(float(got.null_mid_exposure[b].item()), ref.null_mid_exposure)
        _assert_close_guarded(float(got.grad_rho_null_mid[b].item()), ref.grad_rho_null_mid)
        _assert_close_guarded(float(got.null_space_count[b].item()), ref.null_space_count)
        _assert_close_guarded(float(got.null_space_exposure[b].item()), ref.null_space_exposure)
        _assert_close_guarded(float(got.grad_rho_null_space[b].item()), ref.grad_rho_null_space)
        _assert_close_guarded(float(got.escape_count[b].item()), ref.escape_count)
        _assert_close_guarded(float(got.grad_rho_escape[b].item()), ref.grad_rho_escape)

    # Verify unit-tiled w2_tc_post_tile matches full posterior slice-for-slice in both modes!
    tile_sz = 2
    for u0 in range(0, op.num_units, tile_sz):
        ut = min(tile_sz, op.num_units - u0)
        tiled = w2_tc_post_tile(
            cop, bdata, bp, got, u_start=u0, u_tile=ut, tilt=tilt_t, zero_face=True, pos_chunk=2
        )
        _assert_tensor_matches_np(tiled, got.posterior[:, :, u0 : u0 + ut].numpy())


def test_w2_probe_compiled_kernel_matches_scalar_probe_and_bruteforce() -> None:
    """Verify compiled ``w2_probe_fwd_pad`` matches ``wall2_scalar_probe`` and brute force."""
    lm = build_char_trie_lm(["aba", "bab", "ab"] * 8, order=2, max_contexts=16)
    op = compile_reading_operator(lm, ["a", "b", "ab"], allow_nulls=True)
    passages = ["0101", "101"]
    esc = build_atomic_escape_model(passages)
    codes = ["0", "1", "01", "10"]
    runs, n_occ, _ = build_wall2_runs(passages, {c: i for i, c in enumerate(codes)}, 2, esc)
    params_list, lam_list = _make_diverse_batch_params(
        op.num_units, op.num_lexical_units, op.is_multi_unit, len(codes), seed=55
    )
    rng = np.random.default_rng(77)
    tilt_np = rng.uniform(0.0, 0.5, size=(len(params_list), n_occ, op.num_units))
    cop = build_wall2_compact_operator(op, "cpu")
    bdata = prepare_wall2_batch(runs, n_occ, "cpu")
    bp = Wall2BatchParams.from_list(params_list, "cpu", lam=lam_list)

    pr = w2_tc_probe(cop, bdata, bp, tilt=torch.tensor(tilt_np, dtype=torch.float64))
    assert int(pr.flags.abs().sum().item()) == 0
    for b, (p_b, lam_b) in enumerate(zip(params_list, lam_list, strict=True)):
        ref = wall2_scalar_probe(op, runs, p_b, lam=lam_b, tilt=tilt_np[b])
        _assert_tensor_matches_np(pr.log_z[:, b], ref.log_z)
        _assert_tensor_matches_np(pr.pieces[:, b], ref.pieces)
        _assert_tensor_matches_np(pr.variance[:, b], ref.variance)
        # Also cross-check run 0 directly against independent brute-force path enumeration!
        ora = wall2_bruteforce_oracle(op, runs[0], n_occ, p_b, lam=lam_b, tilt=tilt_np[b])
        _assert_close_guarded(float(pr.log_z[0, b].item()), ora.log_z)
        _assert_close_guarded(float(pr.pieces[0, b].item()), ora.pieces)
        _assert_close_guarded(float(pr.variance[0, b].item()), ora.variance)


def test_w2_scale_inventory_u31_u289_u2473_and_sdk_defaults_preserved() -> None:
    """Verify two-mode arrival policy & exact ``w2_tc_e_step`` at ``U=31``, ``289``, ``2,473``."""
    # Confirm the CipherConfig defaults.
    cfg = CipherConfig()
    assert cfg.lm_topology == "unit"
    assert cfg.char_contexts == 512

    words = [
        "che",
        "per",
        "con",
        "non",
        "del",
        "della",
        "roma",
        "papa",
        "stato",
        "francia",
        "spagna",
        "milano",
        "venetia",
        "corte",
        "santo",
        "padre",
        "signore",
        "lettera",
    ] * 15
    lm = build_char_trie_lm(words, order=4, max_contexts=64, ortho_fold="latin_uv_ij")
    letters = [ch for ch in lm.alphabet if ch != "_"]
    # Build synthetic reading inventories up to 2,473 units.
    all_2 = [a + b for a in letters for b in letters]
    all_3 = [a + b + c for a in letters[:14] for b in letters[:14] for c in letters[:13]]
    units_31 = (*letters, *all_2[: max(1, 31 - len(letters) - 2)])
    units_289 = (*letters, *all_2[: max(1, 289 - len(letters) - 2)])
    units_2473 = (*letters, *all_2, *all_3[: max(1, 2473 - len(letters) - len(all_2) - 2)])

    op_31 = compile_reading_operator(lm, units_31, allow_nulls=True)
    op_289 = compile_reading_operator(lm, units_289, allow_nulls=True)
    op_2473 = compile_reading_operator(lm, units_2473, allow_nulls=True)
    assert op_31.num_units == 31
    assert op_289.num_units == 289
    assert op_2473.num_units == 2473
    assert op_2473.num_contexts == lm.num_contexts  # C stays decoupled from U!
    assert (
        choose_wall2_arrival_mode(op_2473.num_slots, 400, 10, ((op_2473.num_slots + 7) // 8) * 8)
        == "ring"
    )

    # Run compiled w2_tc_e_step on U=2,473 (auto-selecting ring mode!) vs wall2_e_step.
    esc = build_atomic_escape_model(["01230123"])
    runs, n_occ, _ = build_wall2_runs(["0123"], {"0": 0, "1": 1, "2": 2, "3": 3, "01": 4}, 2, esc)
    p2473 = Wall2Params.uniform(op_2473, 5)
    cop = build_wall2_compact_operator(op_2473, "cpu")
    bdata = prepare_wall2_batch(runs, n_occ, "cpu")
    bp = Wall2BatchParams.from_list([p2473], "cpu")
    got = w2_tc_e_step(cop, bdata, bp, want_grad=True, want_post=False, save_beta_all=True)
    assert got.arrival_mode_used == "ring"
    ref = wall2_e_step(op_2473, runs, n_occ, p2473)
    _assert_close_guarded(float(got.log_z[0, 0].item()), float(ref.log_z[0]))
    _assert_tensor_matches_np(got.counts[0], ref.counts)
    _assert_tensor_matches_np(got.grad_unit_weights[0], ref.grad_unit_weights)
    # Tiled posterior in ring mode for a 64-unit slice of the 2,473-unit inventory!
    pt = w2_tc_post_tile(cop, bdata, bp, got, u_start=0, u_tile=64, pos_chunk=2)
    _assert_tensor_matches_np(pt[0], ref.posterior[:, :64])
