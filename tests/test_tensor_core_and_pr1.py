"""Check the tensor-core kernels, tiled PR1, host streaming and the ranking of starts.

File map:
- Guarded scale-aware FP64 parity assertion (finite/None/sign checks before ULP tolerance).
- Host C++17 emulation parity for ``tc_fwd_pad``, ``tc_bwd_pad``, and ``tc_post_tile``.
- Tiled PR1 vs dense PR1 parity (unit tiles + full ``fit_cohort`` end-to-end).
- Hypothesis lossless ``TiltStore`` round-trip, ``HostKeyBuffer`` memmap, ``SavedTiltArchive``.
- Exact ``dual_gap_sum: float | None``, interval-separation ranking, active-subset admission,
  and logical-wave synchronized PR1 profiling rollback.
"""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest
import torch
from attrs import evolve as replace
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor

from cipher_methods.fast_gpu import engine as engine_mod
from cipher_methods.fast_gpu import optimizer as opt_mod
from cipher_methods.fast_gpu._native import NativeArg, launch
from cipher_methods.fast_gpu._tensor_core import (
    CompactTransition,
    TensorCoreScratch,
    _get_chunks,  # pyright: ignore[reportPrivateUsage]
    build_compact_transition,
    tc_chunk_metrics,
    tc_fill_post_tile,
    tc_worst_case_chunk_metrics,
)
from cipher_methods.fast_gpu.engine import (
    FastPrepared,
    FitNumericalError,
    NoExplanation,
    e_step,
    e_step_pr1_tiled,
    pr1_step,
    prepare_ngram,
)
from cipher_methods.fast_gpu.hills import (
    _admit_wave_for_budget,  # pyright: ignore[reportPrivateUsage]
    _overlapping_profile_candidates,  # pyright: ignore[reportPrivateUsage]
    _profile_batch_pr1,  # pyright: ignore[reportPrivateUsage]
    _training_order_is_resolved,  # pyright: ignore[reportPrivateUsage]
    analyze_hills,
    build_mdl_code_sigma,
    generate_starts,
    generate_width_stratified_starts,
    profiled_training_lower_bound,
)
from cipher_methods.fast_gpu.ngram import build_ngram_lm
from cipher_methods.fast_gpu.optimizer import FastFitConfig, StartSummary, fit_cohort
from cipher_methods.fast_gpu.sdk import build_runs
from cipher_methods.fast_gpu.tilt_store import (
    HostKeyBuffer,
    SavedTiltArchive,
    TiltStore,
)

_F64 = torch.float64
_I32 = torch.int32


# === Guarded scale-aware FP64 parity helper ===


def assert_fp64_close_guarded(actual: Tensor, ref: Tensor) -> None:
    """Apply explicit finite/inf/sign checks before ``|actual - ref| <= 16*ulp(|ref|) + 1e-12``."""
    assert actual.shape == ref.shape
    a_np = actual.detach().cpu().numpy()
    r_np = ref.detach().cpu().numpy()
    assert not bool(np.isnan(a_np).any())
    assert not bool(np.isnan(r_np).any())
    assert np.array_equal(np.isposinf(a_np), np.isposinf(r_np))
    assert np.array_equal(np.isneginf(a_np), np.isneginf(r_np))
    fin = np.isfinite(r_np)
    assert np.array_equal(np.isfinite(a_np), fin)
    if not bool(fin.any()):
        return
    a_f = a_np[fin]
    r_f = r_np[fin]
    tol = 16.0 * np.spacing(np.abs(r_f)) + 1e-12
    diff = np.abs(a_f - r_f)
    assert bool(np.all(diff <= tol)), f"max diff {float(diff.max())} > max tol {float(tol.max())}"


# === Host C++17 emulation for compact TC kernels ===


def _run_tc_estep_host(
    prep: FastPrepared,
    compact: CompactTransition,
    theta: Tensor,
    lam: Tensor,
    tilt_or_damp: Tensor,
    *,
    tilt_mode: int,
    null_prob: Tensor,
    want_grad: bool,
    want_post: bool,
    zero_face: bool,
    save_beta_all: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, TensorCoreScratch]:
    """Execute the exact C++17 ``tc_*`` kernels on CPU via host emulation + ``torch.matmul``."""
    batch = theta.shape[0]
    dev = prep.device
    scratch = TensorCoreScratch()
    chunks = _get_chunks(
        scratch, prep.arrays.all_run_ids_host, prep.lengths, prep.arrays.offsets_host, batch, dev
    )
    assert len(chunks) == 1
    ch = chunks[0]
    n_runs = len(ch.orig_sel_pos)
    stride_pos = n_runs * batch
    rows = ch.max_len + 1
    ring_w = prep.max_count + 1
    b_slots = rows if save_beta_all else ring_w
    scratch.ensure_fwd(rows * stride_pos, compact.real_pad, compact.ctx_pad, dev)
    scratch.ensure_bwd(stride_pos, b_slots, compact.real_pad, compact.ctx_pad, dev)
    assert scratch.flat_a_real is not None and scratch.flat_merged is not None
    assert scratch.flat_sig is not None and scratch.flat_sig_lo is not None
    assert scratch.flat_live is not None and scratch.flat_beta_ring is not None
    assert scratch.flat_tau_ring is not None and scratch.flat_tau_lo is not None
    assert scratch.flat_bs_live is not None and scratch.b_real is not None
    assert scratch.b_null is not None and scratch.ref_hi is not None and scratch.ref_lo is not None
    assert scratch.lz_hi is not None and scratch.lz_lo is not None
    assert scratch.pieces_acc is not None and scratch.cov_acc is not None
    assert scratch.gn_acc is not None and scratch.rp_acc is not None
    assert scratch.ng_out is not None and scratch.flags_buf is not None

    a_all = scratch.flat_a_real[: rows * stride_pos * compact.real_pad].view(
        rows, stride_pos, compact.real_pad
    )
    m_all = scratch.flat_merged[: rows * stride_pos * compact.ctx_pad].view(
        rows, stride_pos, compact.ctx_pad
    )
    s_all = scratch.flat_sig[: rows * stride_pos].view(rows, stride_pos)
    sl_all = scratch.flat_sig_lo[: rows * stride_pos].view(rows, stride_pos)
    lv_all = scratch.flat_live[: rows * stride_pos].view(rows, stride_pos)
    b_ring = scratch.flat_beta_ring[: b_slots * stride_pos * compact.ctx_pad].view(
        b_slots, stride_pos, compact.ctx_pad
    )
    t_ring = scratch.flat_tau_ring[: b_slots * stride_pos].view(b_slots, stride_pos)
    tl_ring = scratch.flat_tau_lo[: b_slots * stride_pos].view(b_slots, stride_pos)
    bl_ring = scratch.flat_bs_live[: b_slots * stride_pos].view(b_slots, stride_pos)
    s_all[0].zero_()
    sl_all[0].zero_()
    lv_all[0].fill_(1)
    m_all[0].zero_()
    m_all[0, :, 0] = 1.0
    a_all[0].copy_(compact.init_a_real.unsqueeze(0).expand(stride_pos, compact.real_pad))
    t_ring.fill_(float("-inf"))
    tl_ring.zero_()
    bl_ring.zero_()
    scratch.pieces_acc[:stride_pos].zero_()
    scratch.cov_acc[:stride_pos].zero_()
    scratch.gn_acc[:stride_pos].zero_()
    scratch.rp_acc[:stride_pos].zero_()
    scratch.ng_out[:stride_pos].zero_()
    scratch.flags_buf[:stride_pos].zero_()

    counts = torch.zeros((batch, prep.codes, prep.units), dtype=_F64, device=dev)
    gradient = torch.zeros_like(counts) if want_grad else torch.empty(1, dtype=_F64, device=dev)
    posterior = (
        torch.zeros((batch, prep.occurrences, prep.units), dtype=_F64, device=dev)
        if want_post
        else torch.empty(1, dtype=_F64, device=dev)
    )
    smem_tc = 180 * 8
    assert smem_tc < 16 * 1024

    for p in range(1, ch.max_len + 1):
        n_act = int(ch.n_act_by_p[p])
        fwd_args: dict[str, NativeArg] = {
            "N_act": n_act,
            "p": p,
            "B": batch,
            "U": prep.units,
            "R": compact.real_count,
            "R_pad": compact.real_pad,
            "N_pad": compact.ctx_pad,
            "S": prep.codes,
            "O": prep.occurrences,
            "K": prep.max_count,
            "tilted": tilt_mode,
            "null_unit": compact.null_unit,
            "base_null_prob": compact.base_null_prob,
            "ring_w": ring_w,
            "save_all": 1,
            "stride_pos": stride_pos,
            "run_offsets": ch.run_offsets_dev,
            "windows": prep.arrays.windows,
            "occurrence": prep.arrays.occurrence,
            "real_unit": compact.real_unit,
            "theta": theta,
            "damp_in": tilt_or_damp,
            "lam_arr": lam,
            "null_prob_arr": null_prob,
            "a_real_buf": a_all,
            "merged_buf": m_all,
            "sig_buf": s_all,
            "sig_lo_buf": sl_all,
            "live_buf": lv_all,
            "flags_out": scratch.flags_buf,
        }
        launch(dev, "tc_fwd_pad", n_act, 128, smem_tc, fwd_args)
        n_tr = int(ch.n_trans_by_p[p])
        if n_tr > 0:
            a_all[p, :n_tr] = m_all[p, :n_tr] @ compact.t_mat_t

    lz_hi = scratch.lz_hi
    lz_lo = scratch.lz_lo
    flags_buf = scratch.flags_buf

    def _init_end(ep: int) -> None:
        eb, ee = int(ch.end_offsets[ep]), int(ch.end_offsets[ep + 1])
        if ee <= eb:
            return
        init_args: dict[str, NativeArg] = {
            "n_end": ee - eb,
            "eb": eb,
            "end_p": ep,
            "B": batch,
            "N_ctx": compact.real_count + 1,
            "N_pad": compact.ctx_pad,
            "ring_w": ring_w,
            "save_beta_all": int(save_beta_all),
            "stride_pos": stride_pos,
            "end_locs": ch.end_locs_dev,
            "sig_all": s_all,
            "sig_lo_all": sl_all,
            "live_all": lv_all,
            "log_z_hi_arr": lz_hi,
            "log_z_lo_arr": lz_lo,
            "beta_ring": b_ring,
            "tau_ring": t_ring,
            "tau_lo_ring": tl_ring,
            "bs_live_ring": bl_ring,
            "flags_out": flags_buf,
        }
        launch(dev, "tc_init_end_pad", (ee - eb) * batch, 128, 0, init_args)

    _init_end(ch.max_len)
    for p in range(ch.max_len - 1, -1, -1):
        n_act = int(ch.n_trans_by_p[p])
        if n_act > 0:
            bwd_args: dict[str, NativeArg] = {
                "N_act": n_act,
                "p": p,
                "B": batch,
                "U": prep.units,
                "R": compact.real_count,
                "R_pad": compact.real_pad,
                "N_pad": compact.ctx_pad,
                "S": prep.codes,
                "O": prep.occurrences,
                "K": prep.max_count,
                "tilted": tilt_mode,
                "want_grad": int(want_grad),
                "want_post": int(want_post),
                "zero_face": int(zero_face),
                "null_unit": compact.null_unit,
                "base_null_prob": compact.base_null_prob,
                "ring_w": ring_w,
                "save_beta_all": int(save_beta_all),
                "stride_pos": stride_pos,
                "single_run_k1": 0,
                "run_offsets": ch.run_offsets_dev,
                "run_lengths": ch.run_lengths_dev,
                "windows": prep.arrays.windows,
                "occurrence": prep.arrays.occurrence,
                "real_unit": compact.real_unit,
                "unit_real_offsets": compact.unit_real_offsets,
                "unit_real_states": compact.unit_real_states,
                "theta": theta,
                "damp_in": tilt_or_damp,
                "lam_arr": lam,
                "null_prob_arr": null_prob,
                "a_real_all": a_all,
                "merged_all": m_all,
                "sig_all": s_all,
                "sig_lo_all": sl_all,
                "live_all": lv_all,
                "log_z_hi_arr": scratch.lz_hi,
                "log_z_lo_arr": scratch.lz_lo,
                "beta_ring": b_ring,
                "tau_ring": t_ring,
                "tau_lo_ring": tl_ring,
                "bs_live_ring": bl_ring,
                "b_real_out": scratch.b_real,
                "b_null_out": scratch.b_null,
                "ref_b_hi_out": scratch.ref_hi,
                "ref_b_lo_out": scratch.ref_lo,
                "counts": counts,
                "gradient": gradient,
                "posterior": posterior,
                "pieces_acc": scratch.pieces_acc,
                "cov_acc": scratch.cov_acc,
                "g_null_acc": scratch.gn_acc,
                "real_pieces_acc": scratch.rp_acc,
                "flags_out": scratch.flags_buf,
            }
            launch(dev, "tc_bwd_pad", n_act, 128, smem_tc, bwd_args)
            if compact.null_unit >= 0:
                scratch.b_null[:n_act] = (
                    scratch.b_null[:n_act] + scratch.b_real[:n_act] @ compact.t_mat
                )
            else:
                scratch.b_null[:n_act] = scratch.b_real[:n_act] @ compact.t_mat
            norm_args: dict[str, NativeArg] = {
                "N_act": n_act,
                "p": p,
                "B": batch,
                "R": compact.real_count,
                "N_pad": compact.ctx_pad,
                "ring_w": ring_w,
                "save_beta_all": int(save_beta_all),
                "stride_pos": stride_pos,
                "lam_arr": lam,
                "beta_unnorm": scratch.b_null,
                "ref_b_hi_arr": scratch.ref_hi,
                "ref_b_lo_arr": scratch.ref_lo,
                "beta_ring": b_ring,
                "tau_ring": t_ring,
                "tau_lo_ring": tl_ring,
                "bs_live_ring": bl_ring,
                "flags_out": scratch.flags_buf,
            }
            launch(dev, "tc_norm_pad", n_act, 128, 80 * 8, norm_args)
        _init_end(p)

    chk_args: dict[str, NativeArg] = {
        "stride_pos": stride_pos,
        "B": batch,
        "N_pad": compact.ctx_pad,
        "null_unit": compact.null_unit,
        "run_lengths": ch.run_lengths_dev,
        "null_prob_arr": null_prob,
        "log_z_hi_arr": scratch.lz_hi,
        "log_z_lo_arr": scratch.lz_lo,
        "beta_ring": b_ring,
        "tau_ring": t_ring,
        "tau_lo_ring": tl_ring,
        "bs_live_ring": bl_ring,
        "pieces_acc": scratch.pieces_acc,
        "cov_acc": scratch.cov_acc,
        "g_null_acc": scratch.gn_acc,
        "real_pieces_acc": scratch.rp_acc,
        "null_grad_out": scratch.ng_out,
        "flags_out": scratch.flags_buf,
    }
    launch(dev, "tc_check_finish", stride_pos, 128, 0, chk_args, elementwise=True)

    log_z = torch.empty((n_runs, batch), dtype=_F64, device=dev)
    pieces = torch.empty((n_runs, batch), dtype=_F64, device=dev)
    null_grad = torch.empty((n_runs, batch), dtype=_F64, device=dev)
    flags = torch.empty((n_runs, batch), dtype=_I32, device=dev)
    log_z[ch.orig_sel_dev] = scratch.lz_hi[:stride_pos].view(n_runs, batch)
    pieces[ch.orig_sel_dev] = scratch.pieces_acc[:stride_pos].view(n_runs, batch)
    null_grad[ch.orig_sel_dev] = scratch.ng_out[:stride_pos].view(n_runs, batch)
    flags[ch.orig_sel_dev] = scratch.flags_buf[:stride_pos].view(n_runs, batch)
    return log_z, counts, gradient, posterior, pieces, null_grad, flags, scratch


def test_tc_host_emulation_parity_direct_tilt_and_post_tile() -> None:
    """Fixed-1.4KiB-SMEM tc_fwd_pad/tc_bwd_pad/tc_post_tile match fast_ngram_e_step to <1e-12."""
    lm = build_ngram_lm(
        [("a", "b", "c", "a", "b"), ("c", "b", "a", "c")] * 12,
        ["a", "b", "c"],
        order=3,
        null_prior=0.12,
    )
    vocab = {"0": 0, "1": 1, "2": 2, "01": 3, "12": 4, "20": 5, "012": 6}
    runs = build_runs(["0120120", "1201"], vocab, max_code_length=3, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(vocab), device="cpu")
    compact = build_compact_transition(lm, torch.device("cpu"), allow_cpu=True)
    assert compact is not None

    rng = np.random.default_rng(19)
    th_np = rng.gamma(1.0, 1.0, size=(2, prep.codes, prep.units))
    th_np[1, 0, 0] = 0.0
    th_np[1, 3, 2] = 0.0
    th_np /= th_np.sum(axis=1, keepdims=True)
    theta = torch.tensor(th_np, dtype=_F64)
    lam = torch.tensor([0.15, -0.25], dtype=_F64)
    null_prob = torch.tensor([0.12, 0.0], dtype=_F64)
    tilt = torch.tensor(rng.uniform(0.0, 6.0, size=(2, prep.occurrences, prep.units)), dtype=_F64)
    tilt[0, 0, 0] = 80.0

    ref = e_step(
        prep,
        theta,
        lam,
        tilt=tilt,
        want_grad=True,
        want_post=True,
        zero_face_slots=True,
        null_prob=null_prob,
    )
    ref_damp = e_step(
        prep,
        theta,
        lam,
        damp=torch.exp(-tilt),
        want_grad=True,
        want_post=True,
        zero_face_slots=True,
        null_prob=null_prob,
    )
    assert ref.gradient is not None and ref.posterior is not None and ref.null_gradient is not None
    assert ref_damp.gradient is not None and ref_damp.posterior is not None
    assert_fp64_close_guarded(ref.log_z, ref_damp.log_z)
    assert_fp64_close_guarded(ref.counts, ref_damp.counts)
    assert_fp64_close_guarded(ref.gradient, ref_damp.gradient)
    assert_fp64_close_guarded(ref.posterior, ref_damp.posterior)

    # Full dense TC pass with direct tilt_mode=1.
    lz_tc, cnt_tc, grd_tc, pst_tc, pc_tc, ng_tc, fl_tc, _ = _run_tc_estep_host(
        prep,
        compact,
        theta,
        lam,
        tilt,
        tilt_mode=1,
        null_prob=null_prob,
        want_grad=True,
        want_post=True,
        zero_face=True,
        save_beta_all=False,
    )
    assert int(fl_tc.abs().sum().item()) == 0
    assert_fp64_close_guarded(lz_tc, ref.log_z)
    assert_fp64_close_guarded(cnt_tc, ref.counts)
    assert_fp64_close_guarded(grd_tc, ref.gradient)
    assert_fp64_close_guarded(pst_tc, ref.posterior)
    assert_fp64_close_guarded(pc_tc, ref.pieces)
    assert_fp64_close_guarded(ng_tc, ref.null_gradient)

    # Saved-beta TC pass + tc_post_tile sweep with J=2 (includes null_unit tile!).
    lz_s, cnt_s, grd_s, _, _, _, fl_s, scratch = _run_tc_estep_host(
        prep,
        compact,
        theta,
        lam,
        tilt,
        tilt_mode=1,
        null_prob=null_prob,
        want_grad=True,
        want_post=False,
        zero_face=False,
        save_beta_all=True,
    )
    assert int(fl_s.abs().sum().item()) == 0
    assert_fp64_close_guarded(lz_s, ref.log_z)
    assert_fp64_close_guarded(cnt_s, ref.counts)
    assert_fp64_close_guarded(grd_s, ref.gradient)
    stitched = torch.zeros_like(ref.posterior)
    for u0 in range(0, prep.units, 2):
        u_len = min(2, prep.units - u0)
        tile = torch.zeros((2, prep.occurrences, u_len), dtype=_F64)
        tc_fill_post_tile(
            device=torch.device("cpu"),
            compact=compact,
            scratch=scratch,
            windows=prep.arrays.windows,
            occurrence=prep.arrays.occurrence,
            units=prep.units,
            codes=prep.codes,
            occurrences=prep.occurrences,
            max_count=prep.max_count,
            batch=2,
            u_start=u0,
            u_tile=u_len,
            tilted=1,
            zero_face=True,
            th=theta,
            damp_t=tilt,
            lam_t=lam,
            null_prob_t=null_prob,
            post_tile=tile,
            flags_out=fl_s,
        )
        assert int(fl_s.abs().sum().item()) == 0
        stitched[:, :, u0 : u0 + u_len] = tile
    assert_fp64_close_guarded(stitched, ref.posterior)


# === Tiled PR1 vs dense PR1 parity ===


def test_tiled_pr1_matches_dense_across_tile_sizes_and_fit_cohort() -> None:
    """Unit-tiled PR1 matches dense PR1 on single steps and full multi-start fit_cohort."""
    lm = build_ngram_lm([("a", "b", "c", "a")] * 10, ["a", "b", "c"], order=2, null_prior=0.1)
    vocab = {"x": 0, "y": 1, "z": 2, "xy": 3}
    runs = build_runs(["xyzxyz", "xyxy"], vocab, max_code_length=2, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(vocab), device="cpu")
    starts = generate_starts(len(vocab), prep.units, 3, seed=42)
    starts[1, 0, 0] = 0.0
    starts[1] /= starts[1].sum(dim=0, keepdim=True)
    tilt = torch.linspace(0.0, 3.0, 3 * prep.occurrences * prep.units, dtype=_F64).view(
        3, prep.occurrences, prep.units
    )
    np_init = torch.tensor([0.1, 0.0, 0.15], dtype=_F64)

    ev_d = e_step(
        prep,
        starts,
        0.0,
        tilt=tilt,
        want_grad=True,
        want_post=True,
        zero_face_slots=True,
        null_prob=np_init,
    )
    assert ev_d.posterior is not None and ev_d.gradient is not None
    pr_d = pr1_step(prep, tilt, ev_d.posterior, theta=starts, null_prob=np_init)
    assert pr_d.dual_gap_sum is not None

    for tile_u in (1, 2, 3, prep.units):
        ev_t, pr_t = e_step_pr1_tiled(
            prep,
            starts,
            0.0,
            tilt,
            tile_units=tile_u,
            want_grad=True,
            zero_face_slots=True,
            null_prob=np_init,
        )
        assert ev_t.posterior is None and ev_t.gradient is not None
        assert pr_t.dual_gap_sum is not None
        assert_fp64_close_guarded(ev_t.log_z, ev_d.log_z)
        assert_fp64_close_guarded(ev_t.counts, ev_d.counts)
        assert_fp64_close_guarded(ev_t.gradient, ev_d.gradient)
        assert_fp64_close_guarded(pr_t.next_tilt, pr_d.next_tilt)
        assert_fp64_close_guarded(pr_t.dual_gap, pr_d.dual_gap)
        assert_fp64_close_guarded(pr_t.dual_gap_sum, pr_d.dual_gap_sum)

    cfg = FastFitConfig(
        regularization="pr1",
        constrain_mean_length=False,
        max_updates=10,
        tolerance=1e-6,
        zero_face_escape=True,
    )
    res_dense = fit_cohort(prep, starts.clone(), cfg, null_prob_init=np_init.clone())
    with (
        patch.object(opt_mod, "should_tile_pr1", return_value=True),
        patch.object(opt_mod, "choose_pr1_tile_units", return_value=2),
    ):
        res_tiled = fit_cohort(prep, starts.clone(), cfg, null_prob_init=np_init.clone())
    assert_fp64_close_guarded(res_tiled.theta, res_dense.theta)
    assert res_tiled.tilt is not None and res_dense.tilt is not None
    assert_fp64_close_guarded(res_tiled.tilt, res_dense.tilt)
    for st_t, st_d in zip(res_tiled.summaries, res_dense.summaries, strict=True):
        assert st_t.status == st_d.status
        assert st_t.dual_gap_sum is not None and st_d.dual_gap_sum is not None
        assert_fp64_close_guarded(
            torch.tensor([st_t.objective, st_t.dual_gap, st_t.dual_gap_sum, st_t.kkt_gap]),
            torch.tensor([st_d.objective, st_d.dual_gap, st_d.dual_gap_sum, st_d.kkt_gap]),
        )


# === Hypothesis lossless TiltStore & host memmap streaming ===


@settings(max_examples=40, deadline=None)
@given(
    b=st.integers(1, 3),
    o=st.integers(1, 8),
    u=st.integers(1, 6),
    density=st.sampled_from([0.0, 0.05, 0.2, 0.6]),
    seed=st.integers(0, 10_000),
)
def test_tilt_store_lossless_roundtrip_and_slicing(
    b: int, o: int, u: int, density: float, seed: int
) -> None:
    """TiltStore preserves every IEEE-754 float64 entry bit-for-bit across zero/packed/dense."""
    rng = np.random.default_rng(seed)
    mask = rng.random((b, o, u)) < density
    vals = np.where(mask, rng.uniform(1e-12, 1e3, size=(b, o, u)), 0.0)
    tensor = torch.tensor(vals, dtype=_F64)
    store = TiltStore.from_dense(tensor)
    if density == 0.0:
        assert store.kind == "zero" and store.nbytes() == 0
    assert torch.equal(store.to_dense(), tensor)
    for u0 in range(0, u, 2):
        u_len = min(2, u - u0)
        assert torch.equal(store.slice_units(u0, u_len), tensor[:, :, u0 : u0 + u_len])


def test_host_key_buffer_memmap_and_saved_tilt_archive_spill() -> None:
    """HostKeyBuffer unlinked memmap stays live for returned tensors; SavedTiltArchive spills."""
    buf = HostKeyBuffer(4, 3, 2, memmap_trigger_bytes=1)
    assert buf.is_memmap
    w0 = torch.arange(12, dtype=_F64).view(2, 3, 2)
    w1 = torch.arange(12, 24, dtype=_F64).view(2, 3, 2)
    buf.write_slice(0, w0)
    buf.write_slice(2, w1)
    view = buf.as_tensor()
    assert torch.equal(buf.read_indices([3, 1]), torch.stack([w1[1], w0[1]], dim=0))
    buf.close()
    assert torch.equal(view[:2], w0)
    assert torch.equal(view[2:], w1)

    arch = SavedTiltArchive(max_host_bytes=64)
    t_sparse = torch.zeros((10, 10), dtype=_F64)
    t_sparse[2, 3] = 7.5
    t_dense = torch.arange(100, dtype=_F64).view(10, 10) + 1.0
    arch.put(0, t_sparse)
    arch.put(1, t_dense)
    assert arch.spilled_count == 1
    assert torch.equal(arch.get(0, (10, 10)), t_sparse)
    assert torch.equal(arch.get(1, (10, 10)), t_dense)
    assert torch.equal(arch.get(99, (10, 10)), torch.zeros((10, 10), dtype=_F64))
    arch.close()
    assert arch.spilled_count == 0 and arch.host_bytes == 0


# === Exact dual_gap_sum availability & interval-separation ranking ===


def _make_summary(
    index: int, objective: float, dual_gap_sum: float | None, *, status: str = "capped"
) -> StartSummary:
    assert status in ("stationary", "capped", "uncertified")
    return StartSummary(
        index=index,
        status=status,
        updates=10,
        stable_updates=0,
        objective=objective,
        lam=0.0,
        pieces=10.0,
        kkt_gap=0.0,
        dual_gap=0.0 if dual_gap_sum is None else dual_gap_sum,
        held_residual=0.0,
        map_residual=0.0,
        objective_change=0.0,
        zero_face_escapes=0,
        null_fraction=0.0,
        dual_gap_sum=dual_gap_sum,
    )


def test_dual_gap_sum_none_and_exact_interval_separation() -> None:
    """Missing dual_gap_sum yields LB=None; overlapping <1e-6 intervals stay unresolved."""
    assert profiled_training_lower_bound(_make_summary(0, -10.0, None), 100) is None
    assert profiled_training_lower_bound(_make_summary(0, -10.0, math.inf), 100) is None
    assert profiled_training_lower_bound(_make_summary(0, math.nan, 0.0), 100) is None
    lb_ok = profiled_training_lower_bound(_make_summary(0, -10.0, 0.05), 20)
    assert lb_ok is not None and lb_ok == pytest.approx(-11.0, abs=1e-12)

    # Counterexample: two overlapping 5e-7 intervals (< _PROFILE_TOL).
    s0 = _make_summary(0, -100.0, 5e-7)
    s1 = _make_summary(1, -100.0 - 1e-7, 5e-7)
    cands, _ = _overlapping_profile_candidates((s0, s1), glyphs=1)
    assert cands == []
    assert _training_order_is_resolved((s0, s1), glyphs=1) is False

    # Missing dual_gap_sum also prevents certifying order.
    s_missing = _make_summary(0, -50.0, None)
    s_other = _make_summary(1, -100.0, 0.0)
    assert _training_order_is_resolved((s_missing, s_other), glyphs=10) is False

    # Strict interval separation resolves cleanly.
    s_win = _make_summary(0, -50.0, 0.1)  # lb = -51.0
    s_lose = _make_summary(1, -52.0, 0.1)  # ub = -52.0 < -51.0
    assert _training_order_is_resolved((s_win, s_lose), glyphs=10) is True


# === Active-subset worst-case admission & infeasibility ===


def test_active_subset_worst_case_chunk_rows_and_infeasible_memory_error() -> None:
    """Admission catches active-subset chunk growth (880k -> 1.6M) and raises on infeasible B=1."""
    rows_11, _, _ = tc_chunk_metrics((79_999, 79_999), 11)
    rows_10, _, _ = tc_chunk_metrics((79_999, 79_999), 10)
    worst_11, _ = tc_worst_case_chunk_metrics((79_999, 79_999), 11)
    assert rows_11 == 880_000 and rows_10 == 1_600_000 and worst_11 == 1_600_000

    lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
    runs = build_runs(["xyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    base = prepare_ngram(lm, runs, 2, device="cpu")
    z = torch.zeros(1, dtype=_F64)
    compact_512 = CompactTransition(
        real_count=512,
        real_pad=512,
        ctx_pad=520,
        null_unit=-1,
        base_null_prob=0.0,
        t_mat=z,
        t_mat_t=z,
        real_unit=torch.zeros(1, dtype=_I32),
        unit_real_offsets=torch.zeros(2, dtype=_I32),
        unit_real_states=torch.zeros(1, dtype=_I32),
        init_a_real=z,
    )
    units_2473 = replace(
        base,
        codes=12000,
        units=2473,
        occurrences=164000,
        lengths=(40000,),
        max_count=4,
        ngram=replace(base.ngram, compact=compact_512),
    )
    with pytest.raises(MemoryError, match="Single lane requires"):
        _admit_wave_for_budget(
            units_2473,
            10,
            free_bytes=1 * 1024**3,
            regularization="pr1",
            mode="exact",
        )
    w_p, pk_p = _admit_wave_for_budget(
        units_2473,
        64,
        free_bytes=int(78.5 * 1024**3),
        regularization="pr1",
        mode="exact",
    )
    assert w_p >= 1 and pk_p <= 54 * 1024**3


# === Logical-wave synchronized profiling & atomic rollback ===


def test_profile_batch_pr1_sync_microbatch_and_atomic_rollback() -> None:
    """Microbatch profiling matches full wave bit-for-bit and rolls back partial failures."""
    lm = build_ngram_lm([("a", "b")] * 8, ["a", "b"], order=2)
    runs = build_runs(["xyxyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 2, device="cpu")
    starts = generate_starts(2, 2, 4, seed=7)
    lam = torch.zeros(4, dtype=_F64)
    tilt = torch.zeros((4, prep.occurrences, 2), dtype=_F64)

    h_full, gmax_full, gsum_full = _profile_batch_pr1(
        prep, starts, None, lam, tilt, None, None, max_iters=8, microbatch_size=4
    )
    h_mb, gmax_mb, gsum_mb = _profile_batch_pr1(
        prep, starts, None, lam, tilt, None, None, max_iters=8, microbatch_size=1
    )
    assert gsum_full is not None and gsum_mb is not None
    assert_fp64_close_guarded(h_mb, h_full)
    assert_fp64_close_guarded(gmax_mb, gmax_full)
    assert_fp64_close_guarded(gsum_mb, gsum_full)

    # Fail on microbatch 2 of iteration 2 -> every lane must retain iteration 1's exact outputs.
    h_one, gmax_one, gsum_one = _profile_batch_pr1(
        prep, starts, None, lam, tilt, None, None, max_iters=1, microbatch_size=2
    )
    assert gsum_one is not None
    calls = 0
    real_e_step = engine_mod.e_step

    def _fail_second_iter_second_mb(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 4:
            raise FitNumericalError("Injected microbatch failure on iter 2")
        return real_e_step(*args, **kwargs)  # type: ignore[arg-type]

    with patch("cipher_methods.fast_gpu.hills.e_step", side_effect=_fail_second_iter_second_mb):
        h_rb, gmax_rb, gsum_rb = _profile_batch_pr1(
            prep, starts, None, lam, tilt, None, None, max_iters=4, microbatch_size=2
        )
    assert gsum_rb is not None
    assert_fp64_close_guarded(h_rb, h_one)
    assert_fp64_close_guarded(gmax_rb, gmax_one)
    assert_fp64_close_guarded(gsum_rb, gsum_one)

    # Also verify analyze_hills uses HostKeyBuffer + SavedTiltArchive end-to-end cleanly.
    cfg = FastFitConfig(regularization="pr1", constrain_mean_length=False, max_updates=6)
    ha = analyze_hills(lm, runs, 2, starts, cfg, device="cpu", wave_size=2)
    assert ha.total_starts == 4 and ha.theta.shape == (4, 2, 2)
    assert all(s.dual_gap_sum is not None for s in ha.summaries)
    assert not isinstance(NoExplanation(), FitNumericalError)


def test_inner_pr1_steps_default_to_one_and_more_steps_tighten_the_dual_gap() -> None:
    passages = ("12zz01021201zz0212",)
    text = passages[0]
    codes = tuple(sorted({text[i : i + w] for w in (1, 2) for i in range(len(text) - w + 1)}))
    words = [tuple(word) for word in ("ab ba ab ab ba ab ba ab ab ba " * 8).split()]
    lm = build_ngram_lm(words, ("a", "b"), order=3, max_states=64, null_prior=0.05)
    ids = {code: i for i, code in enumerate(codes)}
    runs = build_runs(passages, ids, max_code_length=2, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    starts = generate_width_stratified_starts([len(c) for c in codes], len(lm.units), 3, seed=5)
    sigma = build_mdl_code_sigma(codes, passages, len(lm.units), variant="width_entropy")
    cfg = FastFitConfig(
        mean_length=1.5,
        max_updates=4,
        mode="exact",
        regularization="pr1",
        zero_face_escape=False,
        constrain_mean_length=False,
        seed=5,
    )
    default, one, five = (
        fit_cohort(prep, starts.clone(), c, code_sigma=sigma)
        for c in (cfg, replace(cfg, pr1_inner_steps=1), replace(cfg, pr1_inner_steps=5))
    )
    assert default.tilt is not None and one.tilt is not None and five.tilt is not None
    assert torch.equal(default.theta, one.theta) and torch.equal(default.tilt, one.tilt)
    assert default.e_steps == one.e_steps < five.e_steps

    gaps: list[float] = []
    for fit in (one, five):
        ev = e_step(prep, fit.theta, fit.lam, tilt=fit.tilt, want_post=True)
        assert fit.tilt is not None and ev.posterior is not None
        gap = pr1_step(prep, fit.tilt, ev.posterior, code_sigma=sigma).dual_gap_sum
        assert gap is not None
        gaps.append(float(gap.mean().item()))
    assert gaps[1] < gaps[0]

    with pytest.raises(ValueError, match="pr1_inner_steps"):
        fit_cohort(prep, starts.clone(), replace(cfg, pr1_inner_steps=0))
