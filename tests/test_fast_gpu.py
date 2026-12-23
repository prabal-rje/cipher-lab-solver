"""Property, parity, optimization, recovery and hill tests for ``cipher_methods.fast_gpu``."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")
from torch import Tensor  # noqa: E402

from cipher_methods.fast_gpu import _native as fast_native  # noqa: E402
from cipher_methods.fast_gpu._native import launch  # noqa: E402
from cipher_methods.fast_gpu.engine import (  # noqa: E402
    RunData,
    _csr_i64,  # pyright: ignore[reportPrivateUsage]
    e_step,
    kkt_gap,
    log_partition,
    prepare_ngram,
    scalar_probe,
)
from cipher_methods.fast_gpu.hills import (  # noqa: E402
    analyze_hills,
    generate_starts,
)
from cipher_methods.fast_gpu.ngram import NgramLM, build_ngram_lm  # noqa: E402
from cipher_methods.fast_gpu.optimizer import (  # noqa: E402
    FastFitConfig,
    chunk_texts,
    fit_cohort,
    load_checkpoint,
    save_checkpoint,
    solve_lambda_batch,
)
from cipher_methods.fast_gpu.reference import (  # noqa: E402
    bruteforce_ngram_exact,
    independent_backoff_matrix,
    occurrence_groups,
    project_tilt_reference,
    qualify_ngram,
)
from cipher_methods.fast_gpu.sdk import build_runs  # noqa: E402


def _toy_ngram_problem(
    *,
    width: int,
    units: int,
    order: int,
    runs: int,
    length: int,
    seed: int,
    null_prior: float = 0.0,
) -> tuple[NgramLM, list[RunData], int, Tensor, Tensor, Tensor]:
    rng = np.random.default_rng(seed)
    unit_names = [chr(ord("a") + i) for i in range(units)]
    seqs: list[tuple[str, ...]] = [(u,) for u in unit_names]
    for _ in range(max(6, units * 4)):
        wlen = int(rng.integers(2, max(3, order + 2)))
        seqs.append(tuple(unit_names[int(rng.integers(0, units))] for _ in range(wlen)))
    lm = build_ngram_lm(seqs, unit_names, order=order, max_states=64, null_prior=null_prior)
    alphabet = ("x", "y", "z")
    texts = [
        "".join(alphabet[int(rng.integers(0, len(alphabet)))] for _ in range(length))
        for _ in range(runs)
    ]
    codes = sorted(
        {
            text[i : i + w]
            for text in texts
            for w in range(1, min(width, len(text)) + 1)
            for i in range(len(text) - w + 1)
        }
        | {"unused_code"}
    )
    data = build_runs(
        texts, {c: i for i, c in enumerate(codes)}, max_code_length=width, boundaries="hidden"
    )
    occ = sum(int(np.count_nonzero(r.win >= 0)) for r in data)
    batch = 2
    theta = generate_starts(
        len(codes), lm.num_units, batch, seed=seed + 17, kind="dirichlet", spread=1.5
    )
    tilt = torch.tensor(rng.uniform(0.0, 1.2, (batch, occ, lm.num_units)), dtype=torch.float64)
    lam = torch.tensor(rng.uniform(-0.8, 0.8, (batch,)), dtype=torch.float64)
    return lm, data, len(codes), theta, tilt, lam


@settings(max_examples=12, deadline=None)
@given(
    width=st.integers(1, 4),
    units=st.integers(1, 3),
    order=st.integers(2, 4),
    length=st.integers(3, 5),
    null_prior=st.sampled_from((0.0, 0.1)),
    seed=st.integers(1, 10_000),
)
def test_exact_fp64_parity_property(
    width: int, units: int, order: int, length: int, null_prior: float, seed: int
) -> None:
    """N-gram E-step and scalar_probe match independent brute-force enumeration to <1e-11."""
    lm, data, codes, theta, tilt, lam = _toy_ngram_problem(
        width=width,
        units=units,
        order=order,
        runs=1,
        length=length,
        seed=seed,
        null_prior=null_prior,
    )
    if theta.shape[1] > 2:
        theta = theta.clone()
        theta[1, 0, 0] = 0.0
        theta[1, :, 0] /= theta[1, :, 0].sum()
    prep = prepare_ngram(lm, data, codes, device="cpu")
    p_null = torch.tensor([0.0, 0.2], dtype=torch.float64) if null_prior > 0.0 else None
    ev = e_step(prep, theta, lam, tilt=tilt, want_grad=True, want_post=True, null_prob=p_null)
    sp = scalar_probe(prep, theta, lam, tilt=tilt, null_prob=p_null)
    assert ev.gradient is not None and ev.posterior is not None
    for b in range(2):
        pb = None if p_null is None else float(p_null[b].item())
        bf = bruteforce_ngram_exact(
            length,
            lm,
            prep,
            theta[b].numpy(),
            np.exp(-tilt[b].numpy()),
            float(lam[b].item()),
            null_prob=pb,
        )
        assert abs(float(ev.log_z[0, b].item()) - bf.log_z) < 1e-11
        assert abs(float(sp.log_z[0, b].item()) - bf.log_z) < 1e-11
        assert abs(float(ev.pieces[0, b].item()) - bf.pieces) < 1e-11
        assert abs(float(sp.pieces[0, b].item()) - bf.pieces) < 1e-11
        assert abs(float(sp.variance[0, b].item()) - bf.variance) < 1e-11
        np.testing.assert_allclose(ev.counts[b].numpy(), bf.counts, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(ev.posterior[b].numpy(), bf.posterior, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(ev.gradient[b].numpy(), bf.gradient, rtol=1e-11, atol=1e-11)


@settings(max_examples=8, deadline=None)
@given(
    width=st.integers(2, 6),
    order=st.integers(2, 5),
    seed=st.integers(1, 10_000),
)
def test_scalar_probe_variance_matches_finite_difference(width: int, order: int, seed: int) -> None:
    """Exact second-moment semiring variance matches dE[pieces]/dlam on n-gram models."""
    lm, data, codes, theta, tilt, lam = _toy_ngram_problem(
        width=width, units=3, order=order, runs=2, length=10, seed=seed
    )
    prep = prepare_ngram(lm, data, codes, device="cpu")
    sp = scalar_probe(prep, theta, lam, tilt=tilt)
    es = e_step(prep, theta, lam, tilt=tilt)
    torch.testing.assert_close(sp.log_z, es.log_z, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sp.pieces, es.pieces, rtol=1e-12, atol=1e-12)
    eps = 1e-6
    sp_p = scalar_probe(prep, theta, lam + eps, tilt=tilt)
    sp_m = scalar_probe(prep, theta, lam - eps, tilt=tilt)
    fd_var = (sp_p.pieces - sp_m.pieces) / (2.0 * eps)
    torch.testing.assert_close(sp.variance, fd_var, rtol=1e-6, atol=1e-7)


def test_pr1_all_three_branches_and_sigma_zero() -> None:
    """PR1 fused kernel matches reference oracle across m=1, 2<=m<=64, m=250 & sigma=0."""
    rng = np.random.default_rng(2026)
    codes = np.concatenate(
        [
            np.zeros(250, dtype=np.int64),
            np.ones(1, dtype=np.int64),
            np.full(19, 2, dtype=np.int64),
            np.full(64, 3, dtype=np.int64),
        ]
    )
    occ = len(codes)
    groups = occurrence_groups(codes, torch.device("cpu"))
    post = torch.tensor(rng.uniform(0.0, 1.0, (2, occ, 4)), dtype=torch.float64)
    post[:, :30, 0] = 0.0
    post[:, 30:55, 1] = 0.42
    post[:, :, 2] = 0.0
    tilt = torch.tensor(rng.uniform(0.0, 2.0, (2, occ, 4)), dtype=torch.float64)
    code_off, code_occs = _csr_i64(codes, 5, torch.device("cpu"))

    empty_cs = torch.empty(1, dtype=torch.float64)
    for sigma in (0.0, 1.3862943611198906, 5.0):
        ref_next, ref_gap, ref_gap_sum = project_tilt_reference(groups, tilt, post, sigma)
        out_t = torch.empty_like(tilt)
        imb = torch.empty((2, 5 * 4), dtype=torch.float64)
        launch(
            torch.device("cpu"),
            "fast_pr1_project",
            2 * 5 * 4,
            256,
            0,
            {
                "total_items": 2 * 5 * 4,
                "B": 2,
                "S": 5,
                "U": 4,
                "O": occ,
                "sigma": sigma,
                "use_code_sigma": 0,
                "code_sigma": empty_cs,
                "pr1_mode": 0,
                "null_unit": -1,
                "theta": empty_cs,
                "null_prob_arr": empty_cs,
                "code_offsets": code_off,
                "code_occurrences": code_occs,
                "tilt_in": tilt,
                "posterior": post,
                "tilt_out": out_t,
                "code_imbalance": imb,
            },
            elementwise=True,
        )
        fast_gap = imb.amax(dim=1).clamp_min(0.0)
        fast_gap_sum = imb.clamp_min(0.0).sum(dim=1)
        torch.testing.assert_close(out_t, ref_next, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(fast_gap, ref_gap, rtol=1e-13, atol=1e-13)
        torch.testing.assert_close(fast_gap_sum, ref_gap_sum, rtol=1e-13, atol=1e-13)


def test_underflow_rescue_and_global_scratch_fallback() -> None:
    """Power-of-2 underflow rescue (1e-260) and use_smem=0 fallback remain exact."""
    lm, data, codes, theta, tilt, lam = _toy_ngram_problem(
        width=6, units=3, order=4, runs=2, length=12, seed=99
    )
    prep = prepare_ngram(lm, data, codes, device="cpu")
    base = e_step(prep, theta, lam, tilt=tilt)
    base_sp = scalar_probe(prep, theta, lam, tilt=tilt)

    scale = 1e-260
    lam_shift = lam - math.log(scale)
    rescued = e_step(prep, theta * scale, lam_shift, tilt=tilt)
    rescued_sp = scalar_probe(prep, theta * scale, lam_shift, tilt=tilt)
    torch.testing.assert_close(rescued.log_z, base.log_z, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rescued.counts, base.counts, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(rescued_sp.variance, base_sp.variance, rtol=1e-11, atol=1e-11)

    with patch("cipher_methods.fast_gpu.engine.max_shared_memory_bytes", return_value=0):
        fallback = e_step(prep, theta, lam, tilt=tilt)
        fallback_sp = scalar_probe(prep, theta, lam, tilt=tilt)
    torch.testing.assert_close(fallback.log_z, base.log_z, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(fallback.counts, base.counts, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(fallback_sp.variance, base_sp.variance, rtol=1e-13, atol=1e-13)


def test_newton_lambda_converges_fast() -> None:
    """Quadratic Newton reaches 1e-9 relative piece tolerance in <=8 scalar probes."""
    lm, data, codes, theta, tilt, _ = _toy_ngram_problem(
        width=6, units=3, order=4, runs=2, length=12, seed=77
    )
    prep = prepare_ngram(lm, data, codes, device="cpu")
    target = prep.glyphs / 2.2
    sol = solve_lambda_batch(
        prep,
        theta,
        torch.zeros(theta.shape[0], dtype=torch.float64),
        target,
        tilt=tilt,
        root_tolerance=1e-9,
    )
    assert sol.probes <= 8
    torch.testing.assert_close(
        sol.pieces, torch.full_like(sol.pieces, target), rtol=1e-8, atol=1e-8
    )


def test_zero_face_escape_reaches_stationarity() -> None:
    """Frank-Wolfe revival escapes a zero-emission trap where pure EM stays stuck forever."""
    lm = build_ngram_lm([("a", "a", "a")] * 10 + [("b",)], ["a", "b"], order=2)
    data = build_runs(["xxxx"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, data, 2, device="cpu")
    # Unit 'a' has zero prob on observed code 'x', while 'b' has 1.0 on 'x'.
    # Pure EM stays trapped emitting low-LM unit 'b' with huge positive gradient on (a, 'x').
    th_trap = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    ev0 = e_step(prep, th_trap, 0.0)
    assert ev0.gradient is not None
    assert kkt_gap(th_trap, ev0.gradient, prep.glyphs).item() > 1.0

    cfg_stuck = FastFitConfig(
        mean_length=1.0,
        max_updates=20,
        regularization="none",
        zero_face_escape=False,
    )
    res_stuck = fit_cohort(prep, th_trap, cfg_stuck)
    assert res_stuck.theta[0, 0, 0].item() == 0.0
    assert res_stuck.summaries[0].kkt_gap > 1.0

    cfg_free = FastFitConfig(
        mean_length=1.0,
        max_updates=40,
        regularization="none",
        zero_face_escape=True,
    )
    res_free = fit_cohort(prep, th_trap, cfg_free)
    assert res_free.summaries[0].zero_face_escapes >= 1
    assert res_free.summaries[0].kkt_gap <= 1e-6
    assert res_free.summaries[0].objective > res_stuck.summaries[0].objective + 1.0


def test_width8_planted_cipher_recovery_exact_passages_and_hills(tmp_path: Path) -> None:
    """Blind recovery on an unspaced variable-width (up to 8) planted cipher + hill clustering."""
    units = ["a", "b", "c", "d"]
    words: list[tuple[str, ...]] = [
        ("a", "b", "c"),
        ("c", "d", "a"),
        ("b", "d", "a", "c"),
        ("a", "c", "b"),
        ("d", "b", "a"),
    ] * 8
    lm = build_ngram_lm(words, units, order=4, max_states=128)
    # Planted variable-width (widths 1..8) unspaced homophonic codebook
    true_map = {
        "a": ("p", "pq"),
        "b": ("rs", "rst"),
        "c": ("uvwxy",),
        "d": ("zabcdefg",),  # exact width 8!
    }
    rng = np.random.default_rng(314)
    texts: list[str] = []
    for _ in range(4):
        seq: list[str] = []
        for _ in range(10):
            w = words[int(rng.integers(0, len(words)))]
            for u in w:
                opts = true_map[u]
                seq.append(opts[int(rng.integers(0, len(opts)))])
        texts.append("".join(seq))

    code_set = sorted(
        {text[i : i + w] for text in texts for w in range(1, 9) for i in range(len(text) - w + 1)}
    )
    code_id = {c: i for i, c in enumerate(code_set)}
    runs = build_runs(texts, code_id, max_code_length=8, boundaries="hidden")
    train_runs, val_runs = runs[:-1], runs[-1:]
    prep = prepare_ngram(lm, train_runs, len(code_set), device="cpu")
    # Compute exact planted mean length from the training passages only
    total_pieces_exact = 0
    for text in texts[:-1]:
        pos = 0
        all_codes = sorted((c for opts in true_map.values() for c in opts), key=len, reverse=True)
        while pos < len(text):
            matched = next(c for c in all_codes if text.startswith(c, pos))
            pos += len(matched)
            total_pieces_exact += 1
    mean_len = prep.glyphs / float(total_pieces_exact)

    starts = generate_starts(len(code_set), len(units), 4, seed=21, kind="dirichlet", spread=1.0)
    ckpt = tmp_path / "cohort.pt"
    cfg_exact = FastFitConfig(
        mean_length=mean_len,
        max_updates=24,
        mode="exact",
        regularization="pr1",
        checkpoint_path=ckpt,
        checkpoint_every=12,
    )
    analysis = analyze_hills(
        lm, train_runs, len(code_set), starts, cfg_exact, device="cpu", val_runs=val_runs
    )
    assert ckpt.is_file()
    th_ck, tilt_ck, lam_ck, upd_ck = load_checkpoint(ckpt, torch.device("cpu"))
    assert th_ck.shape == starts.shape and tilt_ck is not None
    assert lam_ck.shape == (4,) and upd_ck > 0
    assert analysis.total_starts == 4
    assert analysis.failed_starts == 0
    assert len(analysis.hills) >= 1
    assert analysis.best_start is not None
    # Verify checkpoint round-trip saves and reloads bit-identically
    ckpt2 = tmp_path / "rt.pt"
    save_checkpoint(ckpt2, th_ck, tilt_ck, lam_ck, upd_ck)
    th_ck2, tilt_ck2, lam_ck2, upd_ck2 = load_checkpoint(ckpt2, torch.device("cpu"))
    assert torch.equal(th_ck, th_ck2)
    assert tilt_ck2 is not None and torch.equal(tilt_ck, tilt_ck2)
    assert torch.equal(lam_ck, lam_ck2)
    assert upd_ck == upd_ck2

    # Also test passages SVRG mode and chunk_texts helper
    cfg_pass = FastFitConfig(
        mean_length=mean_len,
        max_updates=10,
        stage1_updates=6,
        mode="passages",
        passages_per_batch=2,
        anchor_interval=3,
    )
    res_pass = fit_cohort(prep, starts[:2], cfg_pass)
    assert all(s.status in ("stationary", "capped") for s in res_pass.summaries)
    chunks = chunk_texts(texts, 30, 30)
    assert len(chunks) > len(texts)


def test_smoothed_validation() -> None:
    """Smoothed validation scores sharp zero-entry keys finitely."""
    from cipher_methods.fast_gpu.hills import score_validation

    lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
    val = build_runs(["xyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    # Sharp key puts exact 0.0 on code 'y' for both units -> unsmoothed is -inf, smoothed is finite.
    sharp = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]], dtype=torch.float64)
    unsmoothed = score_validation(lm, val, 2, sharp, smoothing=0.0)
    smoothed = score_validation(lm, val, 2, sharp, smoothing=1e-3)
    assert not torch.isfinite(unsmoothed).all()
    assert torch.isfinite(smoothed).all()


def _occ_lookup(
    win0: np.ndarray, occ0: np.ndarray, length: int
) -> dict[tuple[int, int], tuple[int, int]]:
    max_w = int(occ0.shape[1]) - 1
    return {
        (p - w, p): (int(win0[p, w]), int(occ0[p, w]))
        for p in range(1, length + 1)
        for w in range(1, max_w + 1)
        if occ0[p, w] >= 0
    }


def _independent_backoff_matrix(lm: object) -> np.ndarray:
    """Independent recursive backoff transition oracle (bypassing production helper)."""
    from cipher_methods.fast_gpu.ngram import NgramLM

    assert isinstance(lm, NgramLM)
    m = lm.num_states
    cache: dict[int, np.ndarray] = {}

    def _row(state: int) -> np.ndarray:
        if state in cache:
            return cache[state]
        vec = np.zeros(m, dtype=np.float64)
        for e in range(int(lm.out_edge_offsets[state]), int(lm.out_edge_offsets[state + 1])):
            vec[int(lm.out_dst[e])] += float(lm.out_prob[e])
        bp = int(lm.bo_parent[state])
        if bp >= 0 and float(lm.bo_weight[state]) > 0.0:
            vec += float(lm.bo_weight[state]) * _row(bp)
        cache[state] = vec
        return vec

    return np.vstack([_row(c) for c in range(m)])


def _bruteforce_ngram(
    text: str,
    lm: object,
    prep: object,
    th0: np.ndarray,
    damp0: np.ndarray,
    lam0: float,
) -> tuple[float, float, np.ndarray]:
    from cipher_methods.fast_gpu.engine import FastPrepared
    from cipher_methods.fast_gpu.ngram import NgramLM

    assert isinstance(lm, NgramLM) and isinstance(prep, FastPrepared)
    trans = _independent_backoff_matrix(lm)
    occ_map = _occ_lookup(prep.arrays.windows.numpy(), prep.arrays.occurrence.numpy(), len(text))
    z_exact, pcs_exact, cnt_exact = 0.0, 0.0, np.zeros_like(th0)
    exp_lam = float(np.exp(lam0))
    edges_from = [np.flatnonzero(trans[s] > 0.0).tolist() for s in range(lm.num_states)]

    def _dfs(pos: int, state: int, weight: float, n_pcs: int, used: list[tuple[int, int]]) -> None:
        nonlocal z_exact, pcs_exact
        if pos == len(text):
            z_exact += weight
            pcs_exact += n_pcs * weight
            for s_i, u_i in used:
                cnt_exact[s_i, u_i] += weight
            return
        for w in range(1, min(3, len(text) - pos) + 1):
            pair = occ_map.get((pos, pos + w))
            if pair is None:
                continue
            s_i, o_i = pair
            for dst in edges_from[state]:
                u_i = int(lm.state_last_unit[dst])
                em = float(th0[s_i, u_i]) * float(damp0[o_i, u_i]) * exp_lam
                if em > 0.0:
                    w_next = weight * float(trans[state, dst]) * em
                    _dfs(pos + w, dst, w_next, n_pcs + 1, [*used, (s_i, u_i)])

    _dfs(0, 0, 1.0, 0, [])
    return float(np.log(z_exact)), pcs_exact / z_exact, cnt_exact / z_exact


def test_ngram6_exact_bruteforce_and_fd_parity() -> None:
    """Verify exact FP64 parity of fast_ngram_e_step/probe at true order=6 vs independent oracle."""
    from cipher_methods.fast_gpu.engine import prepare_ngram
    from cipher_methods.fast_gpu.ngram import build_ngram_lm

    units = ["a", "b", "c"]
    seqs = [("a", "b", "c", "a", "b", "a", "c")] * 6 + [("b", "c", "a", "a", "b", "c")] * 4
    lm = build_ngram_lm(seqs, units, order=6, max_states=128, continuous=True)
    assert lm.max_depth == 5, f"Expected true order-6 context depth 5, got {lm.max_depth}"
    for c in range(lm.num_states):
        edge_sum = float(lm.out_prob[lm.out_edge_offsets[c] : lm.out_edge_offsets[c + 1]].sum())
        assert abs(edge_sum + float(lm.bo_weight[c]) - 1.0) < 1e-14

    text = "xyzyx"
    codes = sorted({text[i : i + w] for w in range(1, 4) for i in range(len(text) - w + 1)})
    runs = build_runs(
        [text], {c: i for i, c in enumerate(codes)}, max_code_length=3, boundaries="hidden"
    )
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    th = generate_starts(len(codes), len(units), 2, seed=17, kind="dirichlet", spread=1.0)
    tilt = torch.linspace(0.0, 0.3, steps=2 * prep.occurrences * len(units), dtype=torch.float64)
    tilt = tilt.reshape(2, prep.occurrences, len(units))
    lam = torch.tensor([-0.3, 0.4], dtype=torch.float64)

    ev = e_step(prep, th, lam, tilt=tilt, want_grad=True, want_post=True)
    sp = scalar_probe(prep, th, lam, tilt=tilt)
    assert ev.gradient is not None and ev.posterior is not None
    torch.testing.assert_close(ev.log_z, sp.log_z, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ev.pieces, sp.pieces, rtol=1e-12, atol=1e-12)

    bf_lz, bf_pcs, bf_cnt = _bruteforce_ngram(
        text, lm, prep, th[0].numpy(), np.exp(-tilt[0].numpy()), float(lam[0].item())
    )
    assert abs(float(ev.log_z[0, 0].item()) - bf_lz) < 1e-12
    assert abs(float(ev.pieces[0, 0].item()) - bf_pcs) < 1e-12
    np.testing.assert_allclose(ev.counts[0].numpy(), bf_cnt, rtol=1e-11, atol=1e-11)

    eps = 1e-7
    sp_p = scalar_probe(prep, th, lam + eps, tilt=tilt)
    sp_m = scalar_probe(prep, th, lam - eps, tilt=tilt)
    fd_var = (sp_p.pieces - sp_m.pieces) / (2.0 * eps)
    torch.testing.assert_close(sp.variance, fd_var, rtol=1e-6, atol=1e-6)
    th_p, th_m = th.clone(), th.clone()
    th_p[0, 0, 1] += eps
    th_m[0, 0, 1] -= eps
    fd_grad = (
        scalar_probe(prep, th_p, lam, tilt=tilt).log_z[0, 0]
        - scalar_probe(prep, th_m, lam, tilt=tilt).log_z[0, 0]
    ) / (2.0 * eps)
    assert abs(float(ev.gradient[0, 0, 1].item()) - float(fd_grad.item())) < 1e-6


def test_sdk_width20_both_sides_error_above_20_and_warnings() -> None:
    """Smoke test: SDK supports widths up to 20 on both sides, rejects >20, and emits warnings."""
    import random
    import warnings

    from cipher_methods.fast_gpu import MAX_WIDTH, CipherConfig, solve_cipher
    from cipher_methods.fast_gpu.ngram import validate_width

    assert MAX_WIDTH == 20
    with pytest.raises(ValueError, match="1 through 20"):
        validate_width(21, "max_code_length")
    with pytest.raises(ValueError, match="1 through 20"):
        solve_cipher("ab", "a b", config=CipherConfig(max_code_length=21, device="cpu"))
    with pytest.raises(ValueError, match="1 through 20"):
        solve_cipher("ab", "a b", config=CipherConfig(max_unit_length=21, device="cpu"))

    # Disjoint synthetic Markov draws for reference, train, validation, and evaluation at width 20
    # (w20_b never follows w20_b, making the two 20-letter units identifiable from disjoint draws)
    w20_a = "abcdefghijabcdefghij"
    w20_b = "klmnopqrstklmnopqrst"
    code_a = "01234567890123456789"
    code_b = "qwertyuiopasdfghjklz"
    cmap = {w20_a: code_a, w20_b: code_b}

    def _draw_markov(seed: int, n: int) -> list[str]:
        gen = random.Random(seed)
        seq_out = [w20_a]
        for _ in range(n - 1):
            if seq_out[-1] == w20_b:
                seq_out.append(w20_a)
            else:
                seq_out.append(w20_b if gen.random() < 0.45 else w20_a)
        return seq_out

    ref_seq = _draw_markov(101, 200)
    train_seq = _draw_markov(202, 50)
    val_seq = _draw_markov(303, 14)
    eval_seq = _draw_markov(404, 8)
    ref = " ".join(ref_seq)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol_spaced = solve_cipher(
            " ".join(cmap[w] for w in train_seq),
            ref,
            val_ciphertext=" ".join(cmap[w] for w in val_seq),
            eval_ciphertext=" ".join(cmap[w] for w in eval_seq),
            config=CipherConfig(
                max_code_length=20,
                max_unit_length=20,
                boundaries="codes",
                plain_units_per_length=2,
                starts=8,
                max_updates=24,
                mode="exact",
                regularization="pr1",
                device="cpu",
                seed=7,
            ),
        )
    assert any("20" in str(w.message) for w in caught)
    assert sol_spaced.decoded_text == "".join(eval_seq)

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        sol_unspaced = solve_cipher(
            "".join(cmap[w] for w in train_seq),
            ref,
            val_ciphertext="".join(cmap[w] for w in val_seq),
            eval_ciphertext="".join(cmap[w] for w in eval_seq[:4]),
            config=CipherConfig(
                max_code_length=20,
                max_unit_length=20,
                boundaries="hidden",
                mean_length=20.0,
                plain_units_per_length=2,
                starts=6,
                max_updates=24,
                mode="exact",
                regularization="none",
                device="cpu",
                seed=11,
            ),
        )
    assert len(sol_unspaced.decoded_text) > 0
    assert sum(len(code) for code, _ in sol_unspaced.paths[0]) == 80


def test_ngram_fixes_high_mean_8to8_control_blind_reads() -> None:
    """Order-4 absolute-discounting LM solves the 8g<->8c unspaced control blind."""
    import random
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher

    codebook = {
        "a": ("pxrqtvz", "pxrqtvzm"),
        "b": ("gkdfysj", "gkdfysjn"),
        "c": ("whbceil", "whbceilu"),
    }
    readings = {"a": "alphabet", "b": "mare", "c": "s"}

    def _words(seed: int, length: int) -> list[str]:
        src = random.Random(seed)
        motifs = ("aaaba", "abac", "baa")
        out: list[str] = []
        tot = 0
        while tot < length:
            w = src.choices(motifs, weights=(5, 3, 2))[0]
            out.append(w[: length - tot])
            tot += len(w)
        return out

    hom = random.Random(24901)
    chunks: list[str] = []
    spans: list[tuple[int, int, str]] = []
    off = 0
    for ch in "".join(_words(559, 600)):
        c = hom.choice(codebook[ch])
        chunks.append(c)
        spans.append((off, off + len(c), readings[ch]))
        off += len(c)
    stream = "".join(chunks)
    train_cut = 3000
    val_cut = 3800
    test_spans = [(s - val_cut, e - val_cut, r) for s, e, r in spans if s >= val_cut and e <= off]
    ref_words = [readings[ch] for ch in "".join(_words(731, 4000))]

    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        sol = solve_cipher(
            stream[:train_cut],
            ref_words,
            val_ciphertext=stream[train_cut:val_cut],
            eval_ciphertext=stream[val_cut:off],
            config=CipherConfig(
                max_code_length=8,
                max_unit_length=8,
                boundaries="hidden",
                lm_order=4,
                lm_max_states=128,
                plain_units_per_length=2,
                mean_length=7.5,
                starts=8,
                max_updates=64,
                mode="exact",
                regularization="pr1",
                device="cpu",
                seed=5,
                passage_chunk_len=600,
            ),
        )
    # Grade exact reading + exact boundaries on the held-out stream!
    pos = 0
    pred_spans: set[tuple[int, int, str]] = set()
    for run_path in sol.paths:
        for code, reading in run_path:
            pred_spans.add((pos, pos + len(code), reading))
            pos += len(code)
    exact = sum((s, e, r) in pred_spans for s, e, r in test_spans)
    acc = exact / max(1, len(test_spans))
    assert acc >= 0.95, f"Got {exact}/{len(test_spans)} ({acc:.1%}) exact 8-to-8 recovery"


def test_sdk_word_bounded_continuous_lm_forbids_cross_space_codes() -> None:
    """boundaries='words' keeps Order-N LM continuous across spaces without crossing word breaks."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher
    from cipher_methods.fast_gpu.sdk import build_runs

    cid = {"a": 0, "b": 1, "ab": 2, "ba": 3}
    runs = build_runs(["ab ba"], cid, max_code_length=2, boundaries="words")
    # Position 3 ('b' at start of 2nd word) cannot form width-2 code 'bb' or cross space from pos 2.
    assert runs[0].win[3, 2] == -1
    assert runs[0].win[2, 2] >= 0 and runs[0].win[4, 2] >= 0

    ref = " ".join(["ab", "ba", "ab", "ab", "ba"] * 20)
    # Planted cipher words of 2 codes each: 'a' -> 'pq', 'b' -> 'rs'
    word_cipher = " ".join(["pqrs", "rspq", "pqrs", "pqrs", "rspq"] * 12)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        sol = solve_cipher(
            word_cipher,
            ref,
            eval_ciphertext="pqrs rspq pqrs",
            config=CipherConfig(
                max_code_length=2,
                max_unit_length=1,
                plain_units_per_length=0,
                boundaries="words",
                lm_order=4,
                mean_length=2.0,
                starts=6,
                max_updates=32,
                mode="exact",
                regularization="none",
                device="cpu",
                seed=7,
            ),
        )
    assert sol.decoded_text == "abbaab"


def test_homophonic_warmstart_cracks_multitable_cipher() -> None:
    """Sparse-EM + joint-ICM warm-start solves a 3-table homophonic cipher with disjoint ref."""
    import random

    from cipher_methods.fast_gpu.homophonic import (
        build_dense_trigram_logp,
        build_homophonic_warmstart,
        segment_spaced_sparse_em,
        solve_homophonic_icm,
    )

    rng_ref = random.Random(17)
    rng_ct = random.Random(31)
    # 12-letter asymmetric corpus encrypted with 3 homophones per letter (36 distinct codes)
    vocab_words = [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "kalem",
        "helma",
        "melka",
        "taled",
        "galed",
        "balet",
        "dalk",
        "kemal",
        "hagle",
        "falek",
        "famed",
        "blamed",
        "table",
        "kable",
        "gamel",
        "dame",
        "lame",
        "fame",
        "tame",
        "kale",
    ]
    ref_pt = list("".join(rng_ref.choice(vocab_words) for _ in range(1600)))
    seq_pt = list("".join(rng_ct.choice(vocab_words) for _ in range(1200)))
    units = sorted(set(ref_pt) | set(seq_pt))
    hom = {u: (f"p{i}x", f"q{i}z", f"r{i}v") for i, u in enumerate(units)}
    stream = [rng_ct.choice(hom[ch]) for ch in seq_pt]

    lp3 = build_dense_trigram_logp([tuple(ref_pt)], units)
    cmap, _ = solve_homophonic_icm(stream, lp3, restarts=10, seed=0)
    decoded = "".join(units[cmap[tok]] for tok in stream)
    truth = "".join(seq_pt)
    acc = sum(a == b for a, b in zip(decoded, truth, strict=True)) / len(truth)
    assert acc >= 0.90, f"Expected >=90% 3-table homophonic recovery, got {acc:.1%}"

    # Verify spaced sparse-EM factorization splits compound prefix+suffix words & warmstart runs
    suf = {u: (f"s{i}y", f"t{i}w", f"u{i}n") for i, u in enumerate(units)}
    spaced = [
        rng_ct.choice(hom[seq_pt[k]]) + rng_ct.choice(suf[seq_pt[k + 1]])
        for k in range(0, min(len(seq_pt) - 1, 4800), 2)
    ]
    segs = segment_spaced_sparse_em(spaced, max_code_length=8, sparsity_gamma=1.0, iters=25)
    assert sum(len(s) == 2 for s in segs) >= int(0.60 * len(segs))
    codes = sorted({ch for w in spaced for ch in w} | {t[2:] for s in segs for t in s})
    warm = build_homophonic_warmstart(
        [" ".join(spaced)],
        codes,
        units,
        [tuple(ref_pt)],
        boundaries="words",
        max_code_length=8,
        restarts=2,
        seed=0,
    )
    assert warm.shape == (len(codes), len(units))
    assert torch.allclose(warm.sum(dim=0), torch.ones(len(units), dtype=torch.float64), atol=1e-12)


def test_sdk_allow_nulls_stochastic_and_recovers_null_cipher() -> None:
    """allow_nulls=True builds an exact stochastic shadow-null LM and identifies null signs."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher
    from cipher_methods.fast_gpu.ngram import build_ngram_lm

    lm = build_ngram_lm(
        [("a", "b", "a", "c", "a", "b")] * 10,
        ["a", "b", "c"],
        order=3,
        max_states=64,
        null_prior=0.1,
    )
    assert lm.units == ("a", "b", "c", "")
    # Verify exact row-stochasticity and strict context preservation for every real arrival state
    trans = _independent_backoff_matrix(lm)
    assert np.allclose(trans.sum(axis=1), 1.0, atol=1e-13)
    null_uid = lm.num_units - 1
    null_states = np.where(lm.state_last_unit == null_uid)[0]
    real_arrivals = [c for c in range(1, lm.num_states) if 0 <= lm.state_last_unit[c] < null_uid]
    for r in real_arrivals:
        nz = trans[r, null_states][trans[r, null_states] > 1e-15]
        assert len(nz) == 1 and abs(float(nz[0]) - 0.1) < 1e-13

    with pytest.raises(ValueError, match="null_prior"):
        build_ngram_lm([("a", "b")], ["a", "b"], null_prior=0.6)

    ref = ("the cat sat on the mat and the bat met the cat on the mat " * 25).split()
    plain = "thecatsatonthematandthebatmetthecatonthemat" * 4
    enc = {ch: chr(ord("A") + i) for i, ch in enumerate(sorted(set(plain)))}
    rng = np.random.default_rng(7)
    ct = "".join(enc[ch] + ("9" if rng.random() < 0.15 else "") for ch in plain)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_cipher(
            ct[:160],
            ref,
            val_ciphertext=ct[160:],
            config=CipherConfig(
                max_code_length=1,
                max_unit_length=1,
                boundaries="hidden",
                lm_order=3,
                lm_max_states=128,
                starts=16,
                max_updates=100,
                mode="exact",
                regularization="pr1",
                device="cpu",
                seed=7,
                allow_nulls=True,
                null_prior=0.12,
            ),
        )
    null_col = sol.theta[:, sol.units.index("")].numpy()
    assert sol.codes[int(np.argmax(null_col))] == "9"
    assert float(null_col.max()) >= 0.90
    truth = "".join(k for ch in ct[160:] if ch != "9" for k, v in enc.items() if v == ch)
    acc = sum(a == b for a, b in zip(sol.decoded_text, truth, strict=True)) / len(truth)
    assert acc >= 0.90, f"Expected >=90% blind recovery with nulls, got {acc:.1%}"


def test_sdk_chunks_long_word_bounded_and_code_spaced_passages() -> None:
    """Long word-bounded or code-spaced strings auto-chunk cleanly to passage_chunk_len."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher

    ref = " ".join(["ab", "ba", "ab", "ab", "ba"] * 12)
    long_spaced = " ".join(["pqrs", "rspq"] * 40)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_cipher(
            long_spaced,
            ref,
            config=CipherConfig(
                max_code_length=2,
                max_unit_length=1,
                plain_units_per_length=0,
                boundaries="words",
                lm_order=3,
                mean_length=2.0,
                starts=2,
                max_updates=8,
                mode="exact",
                regularization="none",
                device="cpu",
                seed=3,
                passage_chunk_len=40,
            ),
        )
    assert len(sol.decoded_runs) >= 1 and len(sol.decoded_text) > 0


def test_sdk_pinned_codes_exact_masking_homophones_and_nulls() -> None:
    """pinned_codes enforces exact zero-masking while preserving homophones and null pins."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher

    ref = ("the cat sat on the mat and the bat met the cat on the mat " * 25).split()
    plain = "thecatsatonthematandthebatmetthecatonthemat" * 3
    enc = {ch: str(10 + i * 5) for i, ch in enumerate(sorted(set(plain)))}
    # Alternate clear-text '@t' and cipher '10' for 't' (homophones!) plus null '999'
    toks: list[str] = []
    for k, ch in enumerate(plain):
        toks.append(f"@{ch}" if ch == "t" and k % 2 == 0 else enc[ch])
        if k % 7 == 0:
            toks.append("999")
    ct = " ".join(toks)
    pins = {"@t": "t", "999": "", enc["h"]: "h"}

    with pytest.raises(ValueError, match="allow_nulls"):
        solve_cipher(
            ct,
            ref,
            config=CipherConfig(
                max_code_length=4,
                max_unit_length=1,
                boundaries="codes",
                allow_nulls=False,
                device="cpu",
            ),
            pinned_codes=pins,
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_cipher(
            ct,
            ref,
            eval_ciphertext=ct,
            config=CipherConfig(
                max_code_length=4,
                max_unit_length=1,
                plain_units_per_length=0,
                boundaries="codes",
                lm_order=3,
                lm_max_states=128,
                starts=8,
                max_updates=60,
                mode="exact",
                regularization="pr1",
                device="cpu",
                seed=3,
                allow_nulls=True,
                null_prior=0.12,
            ),
            pinned_codes=pins,
        )
    # Exact zero-masking on every pinned code across all fitted starts
    for code, unit in pins.items():
        cid = sol.codes.index(code)
        uid = sol.units.index(unit)
        other = [j for j in range(len(sol.units)) if j != uid]
        assert float(sol.all_theta[:, cid, other].abs().max().item()) == 0.0
    # Homophone preservation: both '@t' and cipher code for 't' remain active on column 't'
    t_uid = sol.units.index("t")
    assert float(sol.theta[sol.codes.index("@t"), t_uid].item()) > 0.1
    assert float(sol.theta[sol.codes.index(enc["t"]), t_uid].item()) > 0.1
    # Every pinned token in Viterbi output decodes to its exact pinned reading
    for path in sol.paths:
        for code, reading in path:
            if code in pins:
                assert reading == pins[code]
    acc = sum(a == b for a, b in zip(sol.decoded_text, plain, strict=True)) / len(plain)
    assert acc >= 0.90, f"Expected >=90% semi-supervised recovery, got {acc:.1%}"


def test_sdk_decoded_code_map_and_consensus_pins() -> None:
    """decoded_code_map avoids rare-unit argmax bias; consensus_code_pins finds firm codes."""
    import warnings

    from cipher_methods.fast_gpu import (
        CipherConfig,
        consensus_code_pins,
        decoded_code_map,
        solve_cipher,
    )

    ref = ("the cat sat on the mat and the bat met the cat on the mat " * 25).split()
    plain = "thecatsatonthematandthebatmetthecatonthemat" * 4
    enc = {ch: str(10 + i * 5) for i, ch in enumerate(sorted(set(plain)))}
    ct = " ".join(enc[ch] for ch in plain)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_cipher(
            ct,
            ref,
            eval_ciphertext=ct,
            config=CipherConfig(
                max_code_length=4,
                max_unit_length=1,
                plain_units_per_length=0,
                boundaries="codes",
                lm_order=3,
                lm_max_states=128,
                starts=20,
                max_updates=60,
                mode="exact",
                regularization="pr1",
                device="cpu",
                seed=5,
            ),
        )
    dmap = decoded_code_map(sol)
    assert set(dmap) == set(enc.values())
    assert sum(cnt for _, cnt, _ in dmap.values()) == len(plain)
    assert all(0.0 < purity <= 1.0 for _, _, purity in dmap.values())

    pins = consensus_code_pins(sol, top_k=6, min_agree=0.80, min_posterior=0.45, min_count=3)
    assert isinstance(pins, dict) and len(pins) >= 4
    inv = {v: k for k, v in enc.items()}
    pin_acc = sum(inv.get(code) == unit for code, unit in pins.items()) / len(pins)
    assert pin_acc >= 0.85, f"Expected >=85% precision on consensus pins, got {pin_acc:.1%}"

    # Verify shuffled IID ciphertext emits zero/near-zero false consensus pins
    rng = np.random.default_rng(19)
    shuf_toks = list(ct.split())
    rng.shuffle(shuf_toks)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shuf_sol = solve_cipher(
            " ".join(shuf_toks),
            ref,
            config=CipherConfig(
                max_code_length=4,
                max_unit_length=1,
                plain_units_per_length=0,
                boundaries="codes",
                lm_order=3,
                lm_max_states=128,
                starts=8,
                max_updates=40,
                mode="exact",
                regularization="pr1",
                device="cpu",
                seed=5,
            ),
        )
    shuf_pins = consensus_code_pins(
        shuf_sol, top_k=6, min_agree=0.80, min_posterior=0.45, min_count=3
    )
    assert len(shuf_pins) < len(pins)

    with pytest.raises(ValueError, match="top_k"):
        consensus_code_pins(sol, top_k=1)


def test_ngram_widths_16_and_20_exact_parity() -> None:
    """N-gram e_step and scalar_probe agree cleanly at widths 16 and 20."""
    lm = build_ngram_lm([("a", "b", "a")] * 4 + [("b", "a", "b")] * 4, ["a", "b"], order=3)
    text = "x" * 20
    for width in (16, 20):
        codes = {text[:w]: w - 1 for w in range(1, width + 1)}
        runs = build_runs([text], codes, max_code_length=width)
        prep = prepare_ngram(lm, runs, width, device="cpu")
        th = torch.full((1, width, 2), 1.0 / float(width), dtype=torch.float64)
        ev = e_step(prep, th, 0.0)
        probe = scalar_probe(prep, th, 0.0)
        torch.testing.assert_close(ev.log_z, probe.log_z, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(ev.pieces, probe.pieces, rtol=1e-12, atol=1e-12)
        assert abs(float(ev.coverage.item()) - 20.0) < 1e-11


def test_ngram_extreme_logz_and_viterbi_exact_zero_support() -> None:
    """N-gram kernels preserve valid -530 nat paths without false NoExplanation; zeros map -inf."""
    from cipher_methods.fast_gpu.engine import prepare_ngram
    from cipher_methods.fast_gpu.ngram import build_ngram_lm, viterbi_decode_ngram

    lm = build_ngram_lm([("a", "a", "a")] * 5, ["a"], order=2)
    runs = build_runs(
        ["xyz"],
        {"x": 0, "y": 1, "z": 2, "xy": 3, "yz": 4},
        max_code_length=2,
        boundaries="hidden",
    )
    prep = prepare_ngram(lm, runs, 5, device="cpu")
    th = torch.tensor([[[1e-230], [0.0], [1.0], [0.0], [1.0]]], dtype=torch.float64)
    ev = e_step(prep, th, 0.0)
    pr = scalar_probe(prep, th, 0.0)
    expected = math.log(1e-230)
    assert abs(float(ev.log_z.item()) - expected) < 1e-10
    assert abs(float(pr.log_z.item()) - expected) < 1e-10

    sc, _ = viterbi_decode_ngram(
        lm, ["x"], {"x": 0}, np.array([[0.0]], dtype=np.float64), max_code_length=1, smoothing=0.0
    )
    assert sc == -math.inf


def test_icm_monotonic_on_adjacent_repeats_and_sparse_em_width_cap() -> None:
    """ICM never lowers true joint log-likelihood on repeated adjacent codes; sparse_em caps K."""
    from cipher_methods.fast_gpu.homophonic import (
        segment_spaced_sparse_em,
        solve_homophonic_icm,
    )

    lp = np.full((3, 3, 3), -10.0, dtype=np.float64)
    lp[0, 0, 0] = -0.1
    lp[2, 2, 2] = -20.0
    cmap, score = solve_homophonic_icm(["x"] * 6, lp, restarts=3, seed=3)
    assert cmap["x"] == 0 and score > -1.0

    segs = segment_spaced_sparse_em(["abcde", "ab", "cd"], max_code_length=2, iters=5)
    assert all(len(tok[2:]) <= 2 for seg in segs for tok in seg)


def test_val_vocab_isolation_and_consensus_eval_invariance() -> None:
    """Validation never alters training vocab; consensus pins ignore eval_ciphertext."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, consensus_code_pins, solve_cipher

    ref = "ab ba ab ab ba ab ba ab ab ba " * 8
    cfg = CipherConfig(
        max_code_length=1,
        max_unit_length=1,
        boundaries="codes",
        starts=4,
        max_updates=20,
        mode="exact",
        regularization="none",
        device="cpu",
        seed=3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s1 = solve_cipher(
            "x y x y x y x y",
            ref,
            val_ciphertext="x y x y",
            eval_ciphertext="x x x x x",
            config=cfg,
        )
        s2 = solve_cipher(
            "x y x y x y x y",
            ref,
            val_ciphertext="x z x z",
            eval_ciphertext="y y y y y",
            config=cfg,
        )
        s3 = solve_cipher(
            "x y x y x y x y",
            ref,
            val_ciphertext="x y x y",
            eval_ciphertext="y y y y y",
            config=cfg,
        )
        s_one = solve_cipher(
            "x",
            "a b",
            config=CipherConfig(
                max_code_length=1,
                max_unit_length=1,
                starts=1,
                max_updates=5,
                mode="exact",
                regularization="none",
                device="cpu",
                seed=0,
            ),
        )
    assert s1.codes == ("x", "y") and s2.codes == ("x", "y")
    assert consensus_code_pins(s1, top_k=4, min_count=1) == consensus_code_pins(
        s3, top_k=4, min_count=1
    )
    assert len(s_one.decoded_text) == 1


def test_native_boundary_validation_and_cluster_consistency() -> None:
    """Native boundaries reject wrong dtype/bounds; cluster_hills matches representative score."""
    from cipher_methods.fast_gpu.engine import WorkerScratch, pr1_step
    from cipher_methods.fast_gpu.hills import cluster_hills
    from cipher_methods.fast_gpu.optimizer import StartSummary

    lm1 = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
    prep = prepare_ngram(
        lm1,
        build_runs(["xx"], {"x": 0}, max_code_length=1, boundaries="hidden"),
        1,
        device="cpu",
    )
    with pytest.raises(ValueError, match="float64"):
        pr1_step(
            prep,
            torch.zeros((1, prep.occurrences, 1), dtype=torch.float32),
            torch.zeros((1, prep.occurrences, 1), dtype=torch.float64),
        )
    with pytest.raises(ValueError, match="run_ids"):
        e_step(prep, torch.ones((1, 1, 1), dtype=torch.float64), run_ids=torch.tensor([5]))
    scratch = WorkerScratch()
    _ = e_step(prep, torch.ones((1, 1, 1), dtype=torch.float64), scratch=scratch)
    lm2 = build_ngram_lm([("a", "b")] * 4, ["a", "b"], order=2)
    prep2 = prepare_ngram(
        lm2,
        build_runs(["xyx"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden"),
        2,
        device="cpu",
    )
    ev2 = e_step(prep2, torch.full((1, 2, 2), 0.5, dtype=torch.float64), scratch=scratch)
    assert math.isfinite(float(ev2.log_z.item()))

    th = torch.tensor([[[0.9, 0.1], [0.1, 0.9]], [[0.9, 0.1], [0.1, 0.9]]], dtype=torch.float64)
    s0 = StartSummary(0, "stationary", 5, 3, -10.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    s1 = StartSummary(1, "capped", 5, 0, -10.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    hills, _ = cluster_hills(th, (s0, s1), 10, val_scores=(-20.0, -2.0))
    assert (
        hills[0].best_val_score == -2.0
        and hills[0].representative_start == 0
        and hills[0].rep_val_score == -20.0
    )


def test_batteries_included_defaults_and_null_heavy_recovery() -> None:
    """CipherConfig enables nulls, PR1, zero-face escape, length constraint, and KKT."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher

    cfg = CipherConfig()
    assert cfg.max_code_length == 8 and cfg.max_unit_length == 8
    assert cfg.lm_order == 6 and cfg.mode == "exact"
    assert cfg.starts == 100 and cfg.max_updates is None
    assert cfg.regularization == "pr1"
    assert cfg.zero_face_escape is True
    assert cfg.constrain_mean_length is True and cfg.tolerance == 1e-6
    assert cfg.allow_nulls is True and cfg.null_prior == 0.05

    from cipher_methods.fast_gpu.optimizer import FastFitConfig

    assert FastFitConfig().max_updates is None

    ref = ("the cat sat on the mat and the bat met the cat on the mat " * 25).split()
    plain = "thecatsatonthematandthebatmetthecatonthemat" * 4
    enc = {ch: chr(ord("A") + i) for i, ch in enumerate(sorted(set(plain)))}
    rng = np.random.default_rng(11)
    ct = "".join(enc[ch] + ("9" if rng.random() < 0.25 else "") for ch in plain)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_cipher(
            ct[:160],
            ref,
            val_ciphertext=ct[160:],
            config=CipherConfig(
                max_code_length=1,
                max_unit_length=1,
                plain_units_per_length=0,
                lm_order=3,
                lm_max_states=256,
                starts=16,
                max_updates=100,
                device="cpu",
                seed=7,
            ),
        )
    assert "" in sol.units
    null_col = sol.theta[:, sol.units.index("")].numpy()
    assert sol.codes[int(np.argmax(null_col))] == "9"
    assert float(null_col.max()) >= 0.85
    truth = "".join(k for ch in ct[160:] if ch != "9" for k, v in enc.items() if v == ch)
    m = min(len(sol.decoded_text), len(truth))
    acc = sum(a == b for a, b in zip(sol.decoded_text[:m], truth[:m], strict=True)) / max(
        len(sol.decoded_text), len(truth)
    )
    assert acc >= 0.90, f"Default batteries-included solver missed null-heavy cipher: {acc:.1%}"


def test_uncapped_max_updates_runs_until_kkt_stationarity() -> None:
    """max_updates=None runs starts until five-check KKT stationarity without capping."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher

    ref = ("aba aba aba aab aab ab bb aba ab ab ab " * 6).split()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_cipher(
            "010 01 001 010 01 001",
            ref,
            config=CipherConfig(
                boundaries="words",
                max_code_length=1,
                max_unit_length=1,
                plain_units_per_length=0,
                lm_order=3,
                lm_max_states=64,
                allow_nulls=False,
                starts=4,
                max_updates=None,
                device="cpu",
                seed=3,
            ),
        )
    assert all(s.status == "stationary" for s in sol.summaries)
    best = sol.summaries[sol.best_start]
    assert best.kkt_gap <= 1e-6 and best.dual_gap <= 1e-6 and best.map_residual <= 1e-6


def test_unscorable_val_empty_consensus_and_per_start_ranking() -> None:
    """Unscorable validation sets val_scorable=False while training consensus stays active."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, consensus_code_pins, solve_cipher

    ref = "ab ba ab ab ba ab ba ab ab ba " * 8
    cfg = CipherConfig(
        max_code_length=1,
        max_unit_length=1,
        boundaries="codes",
        allow_nulls=False,
        starts=4,
        max_updates=20,
        mode="exact",
        regularization="none",
        device="cpu",
        seed=3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_cipher("x y x y x y x y", ref, val_ciphertext="x x x x z", config=cfg)
    assert sol.val_scorable is False
    assert sol.val_score == -math.inf
    assert consensus_code_pins(sol, top_k=4, min_count=1) == {"x": "a", "y": "b"}


def test_feasible_mean_clamping_and_unconstrained_length_ablation() -> None:
    """Singleton lattice clamps mean_length cleanly; constrain_mean_length=False sets lam=0."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_cipher(
            "abcdef",
            "ab ba cd dc ef fe " * 10,
            val_ciphertext="abcdef",
            config=CipherConfig(
                max_code_length=8,
                max_unit_length=1,
                plain_units_per_length=0,
                starts=2,
                max_updates=20,
                device="cpu",
                seed=1,
            ),
        )
    assert sol.mean_length == 1.0
    assert sol.constrain_mean_length is False
    assert sol.summaries[sol.best_start].lam == 0.0
    assert sol.summaries[sol.best_start].held_residual == 0.0

    with pytest.raises(ValueError, match="infeasible"):
        solve_cipher(
            "abcdef",
            "ab ba cd dc ef fe " * 10,
            val_ciphertext="abcdef",
            config=CipherConfig(
                max_code_length=8,
                max_unit_length=1,
                mean_length=3.5,
                starts=2,
                max_updates=5,
                device="cpu",
            ),
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        uncon = solve_cipher(
            "abababababab",
            "xy yx xy yx " * 15,
            val_ciphertext="ababab",
            config=CipherConfig(
                max_code_length=2,
                max_unit_length=1,
                plain_units_per_length=0,
                constrain_mean_length=False,
                allow_nulls=False,
                starts=2,
                max_updates=30,
                device="cpu",
                seed=2,
            ),
        )
    assert uncon.constrain_mean_length is False
    assert all(s.lam == 0.0 and s.held_residual == 0.0 for s in uncon.summaries)


def test_shuffle_controls_and_cli_solve_full_output(tmp_path: Path) -> None:
    """Equal-budget shuffle controls preserve boundaries; cipher-lab solve writes full reading."""
    import json
    import warnings

    from cipher_methods.cli import main as cli_main
    from cipher_methods.fast_gpu import (
        CipherConfig,
        run_shuffle_controls,
        shuffle_ciphertext,
        solve_cipher,
    )

    shuf_w = shuffle_ciphertext(["abcd ef"], "words", seed=5)
    assert [len(w) for w in shuf_w[0].split()] == [4, 2]
    assert sorted(shuf_w[0].split()[0]) == ["a", "b", "c", "d"]
    shuf_c = shuffle_ciphertext(["10 20 30 40"], "codes", seed=5)
    assert sorted(shuf_c[0].split()) == ["10", "20", "30", "40"]

    ref = "ab ba ab ab ba ab ba ab ab ba " * 12
    ct = "x y y x x y x y y x x y y x x y"
    cfg = CipherConfig(
        max_code_length=1,
        max_unit_length=1,
        plain_units_per_length=0,
        boundaries="codes",
        lm_order=3,
        lm_max_states=64,
        starts=3,
        max_updates=25,
        device="cpu",
        seed=2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        real = solve_cipher(ct, ref, config=cfg)
        rep = run_shuffle_controls(ct, ref, real_solution=real, num_shuffles=2, config=cfg)
    assert len(rep.runs) == 2 and rep.real_val_scorable is True

    c_file = tmp_path / "cipher.txt"
    r_file = tmp_path / "ref.txt"
    out_txt = tmp_path / "decoded.txt"
    out_json = tmp_path / "report.json"
    c_file.write_text(ct, encoding="utf-8")
    r_file.write_text(ref, encoding="utf-8")
    rc = cli_main(
        [
            "solve",
            "--ciphertext",
            str(c_file),
            "--reference",
            str(r_file),
            "--boundaries",
            "codes",
            "--max-code-length",
            "1",
            "--max-unit-length",
            "1",
            "--plain-units-per-length",
            "0",
            "--order",
            "3",
            "--max-states",
            "64",
            "--starts",
            "3",
            "--updates",
            "25",
            "--device",
            "cpu",
            "--out",
            str(out_txt),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["effective_config"]["allow_nulls"] is True
    assert report["effective_config"]["learn_null_fraction"] is True
    assert report["effective_config"]["max_null_fraction"] == 0.5
    assert "null_fraction" in report
    assert "null_fraction" in report["best_start_diagnostics"]
    assert report["effective_config"]["regularization"] == "pr1"
    assert report["effective_config"]["zero_face_escape"] is True
    assert report["start_counts"]["total"] == 3
    assert "kkt_gap" in report["best_start_diagnostics"]
    # Without --evaluate, --out must decode ALL 16 tokens (not only the held-out 15% slice)
    assert sum(len(path) for path in report["spans"]) == 16
    assert len(out_txt.read_text(encoding="utf-8").strip()) >= 12


@settings(max_examples=8, deadline=None)
@given(
    p0=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    p1=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    seed=st.integers(1, 10_000),
)
def test_ngram_per_start_null_prob_bruteforce_and_grad_property(
    p0: float, p1: float, seed: int
) -> None:
    """Factorized per-start null_prob matches brute-force path sums and FD gradient in [0, 0.5]."""
    from cipher_methods.fast_gpu.engine import prepare_ngram
    from cipher_methods.fast_gpu.ngram import build_ngram_lm, viterbi_decode_ngram

    seqs = [("a", "b", "c", "a", "b", "a")] * 5 + [("b", "c", "a", "b")] * 4
    lm = build_ngram_lm(seqs, ["a", "b", "c"], order=4, max_states=128, null_prior=0.2)
    text = "xyzy"
    codes = sorted({text[i : i + w] for w in range(1, 3) for i in range(len(text) - w + 1)})
    cid = {c: i for i, c in enumerate(codes)}
    runs = build_runs([text], cid, max_code_length=2, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    th = generate_starts(len(codes), lm.num_units, 2, seed=seed, kind="dirichlet", spread=1.2)
    rng = np.random.default_rng(seed + 31)
    tilt = torch.tensor(
        rng.uniform(0.0, 0.4, (2, prep.occurrences, lm.num_units)), dtype=torch.float64
    )
    lam = torch.tensor(rng.uniform(-0.3, 0.3, (2,)), dtype=torch.float64)
    p_vec = torch.tensor([p0, p1], dtype=torch.float64)

    ev = e_step(prep, th, lam, tilt=tilt, want_grad=True, want_post=True, null_prob=p_vec)
    sp = scalar_probe(prep, th, lam, tilt=tilt, null_prob=p_vec)
    assert ev.gradient is not None and ev.null_gradient is not None
    torch.testing.assert_close(ev.log_z, sp.log_z, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ev.pieces, sp.pieces, rtol=1e-12, atol=1e-12)

    # Brute-force path sum parity against exact re-built automaton at p_b (or p=0 real-only)
    for bi, pb in enumerate((p0, p1)):
        if pb > 0.0:
            lm_b = build_ngram_lm(seqs, ["a", "b", "c"], order=4, max_states=128, null_prior=pb)
            bf_lz, bf_pcs, bf_cnt = _bruteforce_ngram(
                text, lm_b, prep, th[bi].numpy(), np.exp(-tilt[bi].numpy()), float(lam[bi].item())
            )
        else:
            lm_b = build_ngram_lm(seqs, ["a", "b", "c"], order=4, max_states=128, null_prior=0.0)
            bf_lz, bf_pcs, bf_cnt_real = _bruteforce_ngram(
                text,
                lm_b,
                prep,
                th[bi, :, :-1].numpy(),
                np.exp(-tilt[bi, :, :-1].numpy()),
                float(lam[bi].item()),
            )
            bf_cnt = np.concatenate([bf_cnt_real, np.zeros((len(codes), 1))], axis=1)
        assert abs(float(ev.log_z[0, bi].item()) - bf_lz) < 1e-12
        assert abs(float(ev.pieces[0, bi].item()) - bf_pcs) < 1e-12
        np.testing.assert_allclose(ev.counts[bi].numpy(), bf_cnt, rtol=1e-11, atol=1e-11)

        # Finite-difference check on d log Z / d p_b (forward diff at p==0, central diff otherwise)
        eps = 1e-7
        lo_p = max(0.0, pb - eps)
        hi_p = min(0.999999, pb + eps)
        sp_hi = scalar_probe(
            prep, th[bi : bi + 1], lam[bi : bi + 1], tilt=tilt[bi : bi + 1], null_prob=hi_p
        )
        sp_lo = scalar_probe(
            prep, th[bi : bi + 1], lam[bi : bi + 1], tilt=tilt[bi : bi + 1], null_prob=lo_p
        )
        fd_dp = float((sp_hi.log_z - sp_lo.log_z).item()) / (hi_p - lo_p)
        assert abs(float(ev.null_gradient[0, bi].item()) - fd_dp) < 1e-5

    # Viterbi decode parity with explicit null_prob vs directly built automaton
    p_v = p0 if p0 > 0.0 else 0.0
    sc_rw, p_rw = viterbi_decode_ngram(
        lm, [text], cid, th[0].numpy(), max_code_length=2, smoothing=0.0, null_prob=p_v
    )
    if p_v > 0.0:
        lm_v = build_ngram_lm(seqs, ["a", "b", "c"], order=4, max_states=128, null_prior=p_v)
        sc_dir, p_dir = viterbi_decode_ngram(
            lm_v, [text], cid, th[0].numpy(), max_code_length=2, smoothing=0.0
        )
    else:
        lm_v = build_ngram_lm(seqs, ["a", "b", "c"], order=4, max_states=128, null_prior=0.0)
        sc_dir, p_dir = viterbi_decode_ngram(
            lm_v, [text], cid, th[0, :, :-1].numpy(), max_code_length=2, smoothing=0.0
        )
    assert abs(sc_rw - sc_dir) < 1e-12
    assert p_rw == p_dir


@settings(max_examples=20, deadline=None)
@given(
    p=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    g=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    max_null=st.floats(min_value=0.05, max_value=0.5, allow_nan=False, allow_infinity=False),
    glyphs=st.integers(1, 500),
)
def test_null_kkt_gap_box_optimality_property(
    p: float, g: float, max_null: float, glyphs: int
) -> None:
    """Box KKT gap is nonnegative and vanishes iff first-order optimality holds on [0, max_null]."""
    from cipher_methods.fast_gpu.engine import null_kkt_gap

    p_clamped = min(p, max_null)
    gap = float(
        null_kkt_gap(
            torch.tensor([p_clamped], dtype=torch.float64),
            torch.tensor([g], dtype=torch.float64),
            glyphs,
            max_null,
        ).item()
    )
    assert gap >= 0.0
    if (p_clamped == 0.0 and g <= 0.0) or (p_clamped == max_null and g >= 0.0):
        assert gap == 0.0
    elif g > 0.0:
        assert abs(gap - g * (max_null - p_clamped) / float(glyphs)) < 1e-12
    else:
        assert abs(gap - (-g * p_clamped) / float(glyphs)) < 1e-12


def test_null_prob_zero_face_escape_revives_trapped_null_start() -> None:
    """Frank-Wolfe zero-face escape revives a start trapped at null_prob=0.0 on a decoy cipher."""
    from cipher_methods.fast_gpu.engine import prepare_ngram
    from cipher_methods.fast_gpu.ngram import build_ngram_lm

    alpha = list("abcdefgh")
    seqs = [tuple(alpha * 4)] * 16
    lm = build_ngram_lm(seqs, alpha, order=3, max_states=128, null_prior=0.1)
    # 9 decoy 'z' tokens per 25-glyph block (exact 36% decoy fraction)
    ct = "azbczdzefgzhzazbczzdefgzh" * 3
    codes = [*alpha, "z"]
    runs = build_runs(
        [ct], {c: i for i, c in enumerate(codes)}, max_code_length=1, boundaries="hidden"
    )
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    # Clean real support plus decoy column, trapped at exact null_prob=0.0
    th = torch.zeros((1, len(codes), len(codes)), dtype=torch.float64)
    for i in range(len(alpha)):
        th[0, i, i] = 0.9
        th[0, len(alpha), i] = 0.1
    th[0, len(alpha), len(alpha)] = 1.0
    p_zero = torch.tensor([0.0], dtype=torch.float64)

    res_stuck = fit_cohort(
        prep,
        th,
        FastFitConfig(
            mean_length=1.0,
            constrain_mean_length=False,
            max_updates=30,
            regularization="none",
            zero_face_escape=False,
            learn_null_fraction=True,
            max_null_fraction=0.5,
        ),
        null_prob_init=p_zero,
    )
    assert res_stuck.summaries[0].status == "capped"
    assert res_stuck.summaries[0].null_fraction == 0.0
    assert res_stuck.summaries[0].kkt_gap > 1.0

    res_free = fit_cohort(
        prep,
        th,
        FastFitConfig(
            mean_length=1.0,
            constrain_mean_length=False,
            max_updates=None,
            regularization="none",
            zero_face_escape=True,
            learn_null_fraction=True,
            max_null_fraction=0.5,
        ),
        null_prob_init=p_zero,
    )
    assert res_free.summaries[0].zero_face_escapes >= 1
    assert res_free.summaries[0].status == "stationary"
    assert res_free.summaries[0].kkt_gap <= 1e-6
    assert abs(res_free.summaries[0].null_fraction - 0.36) < 0.02
    assert res_free.summaries[0].objective > res_stuck.summaries[0].objective + 100.0


def _make_null_control(
    plain: str, null_rate: float, n_decoys: int, seed: int
) -> tuple[str, list[str]]:
    rng = np.random.default_rng(seed)
    letters = sorted(set(plain))
    enc = {ch: chr(ord("A") + i) for i, ch in enumerate(letters)}
    decoys = tuple(str(i) for i in range(n_decoys))
    ct_chars: list[str] = []
    truth: list[str] = []
    for ch in plain:
        if null_rate > 0.0:
            while rng.random() < null_rate:
                ct_chars.append(str(rng.choice(decoys)))
                truth.append("")
        ct_chars.append(enc[ch])
        truth.append(ch)
    return "".join(ct_chars), truth


def _grade_null_solution(sol: object, val_truth: list[str]) -> tuple[float, float | None]:
    from cipher_methods.fast_gpu import CipherSolution

    assert isinstance(sol, CipherSolution)
    pred = [reading for path in sol.paths for _, reading in path]
    assert len(pred) == len(val_truth)
    real_idx = [i for i, t in enumerate(val_truth) if t != ""]
    real_acc = sum(pred[i] == val_truth[i] for i in real_idx) / max(1, len(real_idx))
    decoy_idx = [i for i, t in enumerate(val_truth) if t == ""]
    decoy_rec = sum(pred[i] == "" for i in decoy_idx) / len(decoy_idx) if decoy_idx else None
    return real_acc, decoy_rec


def test_learned_null_fraction_controls_zero_mid_heavy_and_ceiling() -> None:
    """Learned null fraction avoids 0% collapse, tracks 25%/48% decoys, and caps cleanly at 50%."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher

    assert CipherConfig().learn_null_fraction is True
    assert CipherConfig().max_null_fraction == 0.5
    with pytest.raises(ValueError, match="max_null_fraction"):
        solve_cipher("ab", "a b", config=CipherConfig(max_null_fraction=0.6, device="cpu"))
    with pytest.raises(ValueError, match="max_null_fraction"):
        solve_cipher(
            "ab", "a b", config=CipherConfig(null_prior=0.3, max_null_fraction=0.2, device="cpu")
        )

    ref = ("the cat sat on the mat and the bat met the cat on the mat " * 30).split()
    plain = "thecatsatonthematandthebatmetthecatonthemat" * 5

    def _cfg(*, learn: bool, starts: int = 12, max_updates: int | None = 80) -> CipherConfig:
        return CipherConfig(
            max_code_length=1,
            max_unit_length=1,
            plain_units_per_length=0,
            boundaries="hidden",
            lm_order=3,
            lm_max_states=128,
            starts=starts,
            max_updates=max_updates,
            mode="exact",
            regularization="pr1",
            device="cpu",
            seed=7,
            allow_nulls=True,
            null_prior=0.05,
            learn_null_fraction=learn,
            max_null_fraction=0.5,
        )

    # 1) 0% null clean control: must NOT collapse toward 50%!
    ct0, tr0 = _make_null_control(plain, 0.0, 0, seed=101)
    cut0 = int(len(ct0) * 0.8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol0 = solve_cipher(ct0[:cut0], ref, val_ciphertext=ct0[cut0:], config=_cfg(learn=True))
    acc0, _ = _grade_null_solution(sol0, tr0[cut0:])
    assert sol0.null_fraction < 0.05, f"0%-null collapsed to {sol0.null_fraction:.3f}"
    assert acc0 >= 0.90, f"0%-null plaintext accuracy dropped to {acc0:.1%}"

    # 2) 48% heavy-decoy control (3 distinct decoy symbols): learned >> fixed 0.05!
    ct48, tr48 = _make_null_control(plain, 0.48, 3, seed=148)
    cut48 = int(len(ct48) * 0.8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol48_learn = solve_cipher(
            ct48[:cut48], ref, val_ciphertext=ct48[cut48:], config=_cfg(learn=True)
        )
        sol48_fix = solve_cipher(
            ct48[:cut48], ref, val_ciphertext=ct48[cut48:], config=_cfg(learn=False)
        )
    acc48_l, rec48_l = _grade_null_solution(sol48_learn, tr48[cut48:])
    _, rec48_f = _grade_null_solution(sol48_fix, tr48[cut48:])
    assert rec48_l is not None and rec48_f is not None
    assert 0.38 <= sol48_learn.null_fraction <= 0.50
    assert sol48_fix.null_fraction == 0.05
    assert acc48_l >= 0.90 and rec48_l >= 0.95
    assert rec48_l > rec48_f + 0.05
    assert sol48_learn.val_score > sol48_fix.val_score + 10.0

    # 3) >50% (60%) null stress test: saturates cleanly at ceiling 0.5 with zero NaNs and clean KKT!
    ct60, tr60 = _make_null_control(plain, 0.60, 2, seed=160)
    cut60 = int(len(ct60) * 0.8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol60 = solve_cipher(
            ct60[:cut60],
            ref,
            val_ciphertext=ct60[cut60:],
            config=_cfg(learn=True, starts=8, max_updates=120),
        )
        ct60_s, _ = _make_null_control(
            "thecatsatonthematandthebatmetthecatonthemat" * 3, 0.60, 2, seed=160
        )
        cut60_s = int(len(ct60_s) * 0.8)
        sol60_kkt = solve_cipher(
            ct60_s[:cut60_s],
            ref,
            val_ciphertext=ct60_s[cut60_s:],
            config=CipherConfig(
                max_code_length=1,
                max_unit_length=1,
                plain_units_per_length=0,
                boundaries="hidden",
                lm_order=3,
                lm_max_states=64,
                starts=4,
                max_updates=None,
                mode="exact",
                regularization="none",
                device="cpu",
                seed=7,
                allow_nulls=True,
                null_prior=0.05,
                learn_null_fraction=True,
                max_null_fraction=0.5,
            ),
        )
    acc60, rec60 = _grade_null_solution(sol60, tr60[cut60:])
    assert rec60 is not None
    assert abs(sol60.null_fraction - 0.5) < 1e-6
    assert math.isfinite(sol60.train_objective) and math.isfinite(sol60.val_score)
    assert acc60 >= 0.90 and rec60 >= 0.95
    assert any(
        s.status == "stationary" and abs(s.null_fraction - 0.5) < 1e-6 for s in sol60.summaries
    )
    best_kkt = sol60_kkt.summaries[sol60_kkt.best_start]
    assert abs(sol60_kkt.null_fraction - 0.5) < 1e-6
    assert best_kkt.status == "stationary" and best_kkt.kkt_gap <= 1e-6


def test_full_wave_null_map_residual_not_aliased_and_checkpoint_saves_null(tmp_path: Path) -> None:
    """Full-wave moving-rho step measures pre-update map_residual and persists null_prob."""
    from cipher_methods.fast_gpu.engine import WorkerScratch, prepare_ngram
    from cipher_methods.fast_gpu.ngram import build_ngram_lm
    from cipher_methods.fast_gpu.optimizer import (
        _init_state,  # pyright: ignore[reportPrivateUsage]
        _record_final_diagnostics,  # pyright: ignore[reportPrivateUsage]
        _step_em,  # pyright: ignore[reportPrivateUsage]
        load_checkpoint_state,
    )

    alpha = list("abcd")
    seqs = [tuple(alpha * 3)] * 10
    lm = build_ngram_lm(seqs, alpha, order=3, max_states=64, null_prior=0.1)
    ct = "azbczdzazbczd" * 2
    codes = [*alpha, "z"]
    runs = build_runs(
        [ct], {c: i for i, c in enumerate(codes)}, max_code_length=1, boundaries="hidden"
    )
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")

    # Identical theta columns except strong decoy 'z' on null column; null_prob moves sharply.
    th = torch.zeros((1, len(codes), len(codes)), dtype=torch.float64)
    for i in range(len(alpha)):
        th[0, i, i] = 0.99
        th[0, len(alpha), i] = 0.01
    th[0, len(alpha), len(alpha)] = 1.0
    p_init = torch.tensor([0.05], dtype=torch.float64)
    cfg = FastFitConfig(
        mean_length=1.0,
        constrain_mean_length=False,
        max_updates=1,
        regularization="none",
        zero_face_escape=False,
        learn_null_fraction=True,
        max_null_fraction=0.5,
    )
    state = _init_state(prep, th, cfg, None, None, null_prob_init=p_init)
    idx = torch.tensor([0], dtype=torch.int64)
    _step_em(
        prep,
        state,
        idx,
        float(prep.glyphs),
        cfg,
        run_ids=None,
        root_tol=1e-9,
        max_newton=8,
        update_pr1=False,
        certify=True,
        check_zero_face=False,
        prev_theta=None,
        prev_null_prob=None,
        prev_obj=None,
        step=0,
        scratch=WorkerScratch(),
    )
    assert state.null_prob is not None
    p_delta = abs(float(state.null_prob[0].item()) - 0.05)
    assert p_delta > 0.05
    assert float(state.last_map[0]) >= p_delta - 1e-12

    # Uncertified vs capped status distinction on final certification failure.
    state2 = _init_state(prep, th.repeat(2, 1, 1), cfg, None, None, null_prob_init=p_init.repeat(2))
    state2.status[0] = "stationary"
    state2.status[1] = "running"
    zeros = torch.zeros(2, dtype=torch.float64)
    _record_final_diagnostics(
        state2,
        torch.tensor([0, 1], dtype=torch.int64),
        zeros,
        zeros,
        torch.tensor([1e-3, 1e-3], dtype=torch.float64),
        zeros,
        zeros,
        zeros,
        1e-6,
    )
    assert state2.status == ["uncertified", "capped"]

    # Checkpoint persists and restores null_prob bit-identically.
    ckpt = tmp_path / "null_ckpt.pt"
    res = fit_cohort(
        prep,
        th,
        FastFitConfig(
            mean_length=1.0,
            constrain_mean_length=False,
            max_updates=6,
            regularization="none",
            learn_null_fraction=True,
            checkpoint_path=ckpt,
            checkpoint_every=3,
        ),
        null_prob_init=p_init,
    )
    loaded = load_checkpoint_state(ckpt, torch.device("cpu"))
    assert loaded.null_prob is not None and res.null_prob is not None
    assert torch.equal(loaded.null_prob, res.null_prob)


def test_matched_topology_zero_null_ablation_and_shuffle_median() -> None:
    """Fixed null_prior=0 keeps identical null-capable topology; even shuffle uses exact median."""
    import statistics
    import warnings

    from cipher_methods.fast_gpu import (
        CipherConfig,
        consensus_code_pins,
        run_shuffle_controls,
        solve_cipher,
    )

    ref = ("the cat sat on the mat and the bat met the cat on the mat " * 20).split()
    plain = "thecatsatonthematandthebatmetthecatonthemat" * 3
    enc = {ch: chr(ord("A") + i) for i, ch in enumerate(sorted(set(plain)))}
    ct = "".join(enc[ch] for ch in plain)
    cut = int(len(ct) * 0.75)

    cfg_learn = CipherConfig(
        max_code_length=1,
        max_unit_length=1,
        plain_units_per_length=0,
        boundaries="hidden",
        lm_order=3,
        lm_max_states=128,
        starts=4,
        max_updates=25,
        mode="exact",
        regularization="pr1",
        device="cpu",
        seed=5,
        allow_nulls=True,
        null_prior=0.05,
        learn_null_fraction=True,
    )
    cfg_zero = CipherConfig(
        max_code_length=1,
        max_unit_length=1,
        plain_units_per_length=0,
        boundaries="hidden",
        lm_order=3,
        lm_max_states=128,
        starts=4,
        max_updates=25,
        mode="exact",
        regularization="pr1",
        device="cpu",
        seed=5,
        allow_nulls=True,
        null_prior=0.0,
        learn_null_fraction=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol_learn = solve_cipher(ct[:cut], ref, val_ciphertext=ct[cut:], config=cfg_learn)
        sol_zero = solve_cipher(
            ct[:cut],
            ref,
            val_ciphertext=ct[cut:],
            eval_ciphertext=ct[cut:],
            config=cfg_zero,
            decode_train=True,
        )
        shuf = run_shuffle_controls(
            ct[:cut],
            ref,
            real_solution=sol_learn,
            num_shuffles=2,
            val_ciphertext=ct[cut:],
            config=cfg_learn,
        )

    assert sol_zero.units == sol_learn.units and "" in sol_zero.units
    assert sol_zero.null_fraction == 0.0
    assert all(r != "" for path in sol_zero.paths for _, r in path)
    assert len(sol_zero.train_paths) == 1 and len(sol_learn.train_paths) == 0
    assert sol_zero.wall_seconds >= sol_zero.fit_wall_seconds >= 0.0

    # Verify exact statistical median for even replicate count and split consensus counters.
    finite = [r.val_score for r in shuf.runs if r.val_scorable and math.isfinite(r.val_score)]
    assert len(finite) == 2 and shuf.finite_shuffle_count == 2
    assert shuf.median_shuffle_score == pytest.approx(statistics.median(finite))
    for run in shuf.runs:
        assert run.nonempty_consensus_count + run.empty_consensus_count == run.consensus_count

    # Require genuine training support in consensus_code_pins (no silent val/eval fallback).
    from attrs import evolve as replace

    no_train = replace(sol_learn, train_code_counts=(), train_unit_prior=(), train_paths=())
    assert consensus_code_pins(no_train, top_k=4, min_count=1) == {}


def test_reserved_oov_policy_exact_identities_and_mixed_oov_scoring() -> None:
    """code_oov_policy='reserved' satisfies seen-shift, all-OOV constant, and '?' traceback."""
    import warnings

    from cipher_methods.fast_gpu import (
        RESERVED_OOV_PROB,
        CipherConfig,
        consensus_code_pins,
        solve_cipher,
    )
    from cipher_methods.fast_gpu.hills import score_validation
    from cipher_methods.fast_gpu.ngram import build_ngram_lm
    from cipher_methods.fast_gpu.sdk import build_runs

    ref = "ab ba ab ab ba ab ba ab ab ba " * 12
    train = "x y x y x y x y x y x y"
    base_cfg = CipherConfig(
        max_code_length=1,
        max_unit_length=1,
        plain_units_per_length=0,
        boundaries="codes",
        lm_order=3,
        lm_max_states=64,
        allow_nulls=True,
        starts=4,
        max_updates=20,
        mode="exact",
        regularization="none",
        device="cpu",
        seed=3,
        code_oov_policy="reserved",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 1) Mixed OOV: finite validation score and '?' reading for unseen token 'z'.
        sol_mix = solve_cipher(
            train,
            ref,
            val_ciphertext="x y z y x",
            eval_ciphertext="x z z y",
            config=base_cfg,
        )
        # 2) All OOV: constant m * log(eta) across all starts -> uninformative selection & 0 pins.
        sol_all = solve_cipher(train, ref, val_ciphertext="z z z", config=base_cfg)

    assert sol_mix.val_scorable is True and sol_mix.selection_informative is True
    assert math.isfinite(sol_mix.val_score)
    assert sol_mix.val_oov_tokens == 1 and sol_mix.eval_oov_tokens == 2
    assert sol_mix.val_oov_types == 1 and sol_mix.eval_oov_types == 1
    assert [r for _, r in sol_mix.paths[0]][1:3] == ["?", "?"]

    assert sol_all.val_scorable is False and sol_all.selection_informative is True
    assert sol_all.val_oov_tokens == 3 and sol_all.val_oov_types == 1
    assert consensus_code_pins(sol_all, top_k=4, min_count=1) == consensus_code_pins(
        sol_mix, top_k=4, min_count=1
    )
    assert sol_all.val_scores is not None
    expected_all = 3.0 * math.log(RESERVED_OOV_PROB)
    for sc in sol_all.val_scores:
        assert abs(sc - expected_all) < 1e-11
    # Selection depends strictly on profiled training objective (stationarity breaks ties only).
    best_train = min(
        sol_all.summaries, key=lambda s: (-s.objective, s.status != "stationary", s.index)
    )
    assert sol_all.best_start == best_train.index

    # 3) Exact seen-sequence shift identity: log_z_reserved == log_z_legacy + m * log(1 - eta).
    lm = build_ngram_lm([("a", "b")] * 8, ["a", "b"], order=2, max_states=32, null_prior=0.05)
    val_r = build_runs(["x y x y"], {"x": 0, "y": 1}, max_code_length=1, boundaries="codes")
    th = torch.tensor([[[0.9, 0.1, 0.5], [0.1, 0.9, 0.5]]], dtype=torch.float64)
    p = torch.tensor([0.05], dtype=torch.float64)
    sc_leg = float(score_validation(lm, val_r, 2, th, smoothing=1e-3, null_prob=p)[0].item())
    sc_res = float(
        score_validation(
            lm, val_r, 2, th, smoothing=1e-3, null_prob=p, reserved_oov_prob=RESERVED_OOV_PROB
        )[0].item()
    )
    assert abs((sc_res - sc_leg) - 4.0 * math.log(1.0 - RESERVED_OOV_PROB)) < 1e-12


def test_pr1_dual_gap_sum_raw_objective_parity_and_wave_independence() -> None:
    """PR1 dual_gap_sum bounds H-F, raw H(lam, tilt) matches summary, lanes are wave-independent."""
    from cipher_methods.fast_gpu.engine import e_step, pr1_step, prepare_ngram
    from cipher_methods.fast_gpu.hills import generate_starts
    from cipher_methods.fast_gpu.ngram import build_ngram_lm
    from cipher_methods.fast_gpu.optimizer import FastFitConfig, fit_cohort
    from cipher_methods.fast_gpu.sdk import build_runs

    lm = build_ngram_lm(
        [("a", "b", "a"), ("b", "a", "b")] * 12, ["a", "b"], order=3, max_states=64, null_prior=0.05
    )
    text = "xyyxxyxyyxxyxyyxxyxy"
    cids = {"x": 0, "y": 1, "xy": 2, "yx": 3}
    runs = build_runs([text], cids, max_code_length=2, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(cids), device="cpu")
    starts_8 = generate_starts(len(cids), len(lm.units), 8, seed=17, kind="dirichlet")
    cfg = FastFitConfig(
        mean_length=1.4,
        max_updates=12,
        mode="exact",
        regularization="pr1",
        learn_null_fraction=True,
        seed=17,
    )
    res_3 = fit_cohort(prep, starts_8[:3], cfg)
    res_8 = fit_cohort(prep, starts_8, cfg)

    # Wave independence: lanes 0..2 reach identical endpoints alone vs inside an 8-lane batch.
    torch.testing.assert_close(res_3.theta, res_8.theta[:3], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(res_3.lam, res_8.lam[:3], rtol=1e-12, atol=1e-12)
    assert res_3.null_prob is not None and res_8.null_prob is not None
    torch.testing.assert_close(res_3.null_prob, res_8.null_prob[:3], rtol=1e-12, atol=1e-12)
    for i in range(3):
        assert res_3.summaries[i].objective == pytest.approx(
            res_8.summaries[i].objective, abs=1e-11
        )
        dgs_3 = res_3.summaries[i].dual_gap_sum
        assert dgs_3 is not None and dgs_3 >= res_3.summaries[i].dual_gap - 1e-15

    # Raw H(res.lam, res.tilt) parity with zero root solve + dual_gap_sum >= dual_gap.
    assert res_3.tilt is not None
    ev = e_step(
        prep,
        res_3.theta,
        res_3.lam,
        tilt=res_3.tilt,
        want_grad=False,
        want_post=True,
        null_prob=res_3.null_prob,
    )
    assert ev.posterior is not None
    pr = pr1_step(prep, res_3.tilt, ev.posterior)
    assert pr.dual_gap_sum is not None
    target_pcs = float(prep.glyphs) / cfg.mean_length
    raw_h = ev.log_z.sum(dim=0) - res_3.lam * target_pcs
    for i in range(3):
        assert float(raw_h[i].item()) == pytest.approx(res_3.summaries[i].objective, abs=1e-10)
        assert float(pr.dual_gap_sum[i].item()) >= float(pr.dual_gap[i].item()) - 1e-15
        assert float(pr.dual_gap_sum[i].item()) == pytest.approx(
            res_3.summaries[i].dual_gap_sum, abs=1e-12
        )

    # Multi-wave analyze_hills must preserve dual_gap_sum across wave offsets (regression test).
    from cipher_methods.fast_gpu.hills import analyze_hills

    ha = analyze_hills(lm, runs, len(cids), starts_8[:3], cfg, device="cpu", wave_size=2)
    for i in range(3):
        assert ha.summaries[i].index == i
        assert ha.summaries[i].dual_gap_sum == pytest.approx(
            res_3.summaries[i].dual_gap_sum, abs=1e-12
        )
        dgs_ha = ha.summaries[i].dual_gap_sum
        assert dgs_ha is not None and dgs_ha >= ha.summaries[i].dual_gap - 1e-15


def test_qualify_ngram_passes_strictly_and_validates_starts() -> None:
    """Independent reference qualification passes all FP64 checks strictly on CPU."""
    rep = qualify_ngram("cpu", starts=2)
    assert rep.passed
    assert rep.log_z_err < 1e-11
    assert rep.pieces_err < 1e-11
    assert rep.variance_err < 1e-11
    assert rep.counts_err < 1e-11
    assert rep.posterior_err < 1e-11
    assert rep.gradient_err < 1e-11
    assert rep.null_grad_fd_err < 1e-5
    assert rep.pr1_tilt_err < 1e-12
    assert rep.pr1_gap_err < 1e-12
    assert rep.pr1_gap_sum_err < 1e-12
    assert rep.kkt_err < 1e-12
    assert rep.viterbi_err < 1e-12
    assert rep.viterbi_paths_ok is True
    assert rep.cuda_host_err is None
    assert rep.cuda_wave_err is None
    assert rep.cuda_viterbi_err is None
    assert rep.cuda_viterbi_paths_ok is None
    lm_null = build_ngram_lm([("a", "b", "a")] * 4, ["a", "b"], order=2, null_prior=0.1)
    mat = independent_backoff_matrix(lm_null, null_prob=0.35)
    assert np.allclose(mat.sum(axis=1), 1.0, atol=1e-14)
    with pytest.raises(ValueError, match="positive"):
        qualify_ngram("cpu", starts=0)


_CONCURRENT_CACHE_PROG = """import sys
import time
from pathlib import Path
from cipher_methods.fast_gpu import _native
from cipher_methods.fast_gpu.reference import qualify_ngram

ready_dir, identity, installed_root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
(ready_dir / identity).touch()
deadline = time.monotonic() + 15.0
while len(tuple(ready_dir.iterdir())) < 2:
    if time.monotonic() > deadline:
        raise RuntimeError("Second worker did not start")
    time.sleep(0.01)

assert Path(_native.__file__).resolve().is_relative_to(installed_root.resolve())
rep = qualify_ngram("cpu", starts=1)
assert rep.passed, rep
print("concurrent-ro-ok")
"""


def test_read_only_package_uses_external_cache_across_processes(tmp_path: Path) -> None:
    """Two concurrent processes build and reuse the host C++17 cache outside a read-only tree."""
    src_pkg = Path(fast_native.__file__).resolve().parent.parent
    dst_pkg = tmp_path / "installed" / "cipher_methods"
    shutil.copytree(src_pkg, dst_pkg, ignore=shutil.ignore_patterns("__pycache__"))
    for path in sorted(dst_pkg.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)
    dst_pkg.chmod(0o555)
    before = tuple(sorted(str(p.relative_to(dst_pkg)) for p in dst_pkg.rglob("*")))

    ready = tmp_path / "ready"
    ready.mkdir()
    cache_home = tmp_path / "xdg-cache"
    env = {**os.environ, "PYTHONPATH": str(dst_pkg.parent), "XDG_CACHE_HOME": str(cache_home)}
    env.pop("CIPHER_BUILD_DIR", None)
    try:
        cmd1 = [sys.executable, "-B", "-c", _CONCURRENT_CACHE_PROG, str(ready), "p1", str(dst_pkg)]
        cmd2 = [sys.executable, "-B", "-c", _CONCURRENT_CACHE_PROG, str(ready), "p2", str(dst_pkg)]
        with (
            subprocess.Popen(
                cmd1,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmp_path,
                env=env,
            ) as p1,
            subprocess.Popen(
                cmd2,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmp_path,
                env=env,
            ) as p2,
        ):
            for proc in (p1, p2):
                out, err = proc.communicate(timeout=60)
                assert proc.returncode == 0, err
                assert "concurrent-ro-ok" in out
        built = tuple((cache_home / "cipher-methods" / "native").glob("fast-gpu-host-*"))
        bins = [b for b in built if b.suffix in (".dylib", ".so")]
        assert len(bins) == 1
        assert tuple(sorted(str(p.relative_to(dst_pkg)) for p in dst_pkg.rglob("*"))) == before
    finally:
        dst_pkg.chmod(0o755)
        for path in dst_pkg.rglob("*"):
            path.chmod(0o755 if path.is_dir() else 0o644)


def test_cipher_build_dir_override_honored_over_xdg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CIPHER_BUILD_DIR overrides XDG_CACHE_HOME for compiled host C++17 binaries."""
    override = tmp_path / "explicit-build-cache"
    unused_xdg = tmp_path / "unused-xdg"
    monkeypatch.setenv("CIPHER_BUILD_DIR", str(override))
    monkeypatch.setenv("XDG_CACHE_HOME", str(unused_xdg))
    fast_native._cpu_kernels.cache_clear()  # pyright: ignore[reportPrivateUsage]
    try:
        rep = qualify_ngram("cpu", starts=1)
        assert rep.passed
        bins = [p for p in override.glob("fast-gpu-host-*") if p.suffix in (".dylib", ".so")]
        assert len(bins) == 1
        assert not unused_xdg.exists()
    finally:
        fast_native._cpu_kernels.cache_clear()  # pyright: ignore[reportPrivateUsage]


def test_fit_mode_validation_and_staged_alias() -> None:
    """Default mode is exact; staged warns and matches exact; invalid modes raise ValueError."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher

    assert CipherConfig().mode == "exact"
    assert FastFitConfig().mode == "exact"

    ref = "ab ba ab ab ba ab ba ab ab ba " * 8
    ct = "xyyxxyxyyxxyxyyxxyxy"
    val = "xyyxxy"
    cfg_exact = CipherConfig(
        max_code_length=1,
        max_unit_length=1,
        starts=3,
        max_updates=12,
        mode="exact",
        regularization="pr1",
        device="cpu",
        seed=5,
    )
    cfg_staged = CipherConfig(
        max_code_length=1,
        max_unit_length=1,
        starts=3,
        max_updates=12,
        mode="staged",
        regularization="pr1",
        device="cpu",
        seed=5,
    )
    sol_exact = solve_cipher(ct, ref, val_ciphertext=val, config=cfg_exact)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol_staged = solve_cipher(ct, ref, val_ciphertext=val, config=cfg_staged)
    assert any("deprecated" in str(w.message) for w in caught)
    assert any("deprecated" in w for w in sol_staged.warnings)
    assert sol_staged.best_start == sol_exact.best_start
    assert sol_staged.decoded_text == sol_exact.decoded_text
    assert sol_staged.train_objective == pytest.approx(sol_exact.train_objective, abs=1e-12)

    bad_mode: object = "bogus"
    with pytest.raises(ValueError, match="Unsupported fit mode"):
        solve_cipher(
            ct,
            ref,
            val_ciphertext=val,
            config=CipherConfig(mode=bad_mode, device="cpu"),  # type: ignore[arg-type]
        )
    lm = build_ngram_lm([("a", "b")] * 4, ["a", "b"], order=2)
    prep = prepare_ngram(
        lm, build_runs(["xyxy"], {"x": 0, "y": 1}, max_code_length=1), 2, device="cpu"
    )
    th = torch.tensor([[[0.7, 0.3], [0.3, 0.7]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="Unsupported fit mode"):
        fit_cohort(prep, th, FastFitConfig(mode=bad_mode))  # type: ignore[arg-type]


def test_no_explanation_is_runtime_error_and_cli_exit_codes(tmp_path: Path) -> None:
    """NoExplanation inherits from RuntimeError; CLI returns exit 2 when no path exists."""
    from cipher_methods.cli import main as cli_main
    from cipher_methods.fast_gpu import NoExplanation
    from cipher_methods.fast_gpu.__main__ import main as fast_gpu_main

    assert issubclass(NoExplanation, RuntimeError)
    assert not issubclass(NoExplanation, SystemExit)

    lm = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
    runs = build_runs(["x"], {"x": 0}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 1, device="cpu")
    with pytest.raises(NoExplanation):
        e_step(prep, torch.zeros((1, 1, 1), dtype=torch.float64))

    missing = tmp_path / "does_not_exist.txt"
    assert cli_main(["solve", "--ciphertext", str(missing), "--reference", str(missing)]) == 2
    assert fast_gpu_main(["solve", "--ciphertext", str(missing), "--reference", str(missing)]) == 2
    assert cli_main(["qualify", "--device", "cpu", "--starts", "0"]) == 2
    assert fast_gpu_main(["qualify", "--device", "cpu", "--starts", "0"]) == 2


def test_qualify_rejects_nan_counts_and_empty_viterbi_paths_with_valid_json(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Qualification fails on NaN counts or empty Viterbi paths and emits strict JSON with rc=1."""
    import json

    from cipher_methods.cli import main as cli_main
    from cipher_methods.fast_gpu import reference as ref_mod

    real_e_step = ref_mod.e_step

    def _nan_e_step(*args: object, **kwargs: object) -> object:
        ev = real_e_step(*args, **kwargs)  # type: ignore[arg-type]
        ev.counts[0, 0, 0] = float("nan")
        return ev

    with patch.object(ref_mod, "e_step", side_effect=_nan_e_step):
        rep_nan = qualify_ngram("cpu", starts=1)
        assert rep_nan.passed is False
        assert math.isnan(rep_nan.counts_err)
        capsys.readouterr()
        assert cli_main(["qualify", "--device", "cpu", "--starts", "1"]) == 1
        out = json.loads(capsys.readouterr().out)
        assert out["passed"] is False and out["counts_err"] is None

    real_viterbi = ref_mod.viterbi_decode_ngram

    def _empty_paths(*args: object, **kwargs: object) -> tuple[float, list[list[tuple[str, str]]]]:
        sc, _ = real_viterbi(*args, **kwargs)  # type: ignore[arg-type]
        return sc, [[]]

    with patch.object(ref_mod, "viterbi_decode_ngram", side_effect=_empty_paths):
        rep_vit = qualify_ngram("cpu", starts=1)
        assert rep_vit.passed is False
        assert rep_vit.viterbi_paths_ok is False
        capsys.readouterr()
        assert cli_main(["qualify", "--device", "cpu", "--starts", "1"]) == 1
        out_v = json.loads(capsys.readouterr().out)
        assert out_v["passed"] is False and out_v["viterbi_paths_ok"] is False


def test_bruteforce_oracle_handles_underflow_overflow_and_zero_support() -> None:
    """Log-domain brute-force oracle matches e_step at 1e-200 and lam=900 and raises on zero."""
    from cipher_methods.fast_gpu import NoExplanation
    from cipher_methods.fast_gpu.reference import bruteforce_ngram_exact

    lm = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
    runs = build_runs(["xx"], {"x": 0}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 1, device="cpu")
    th_tiny = np.array([[1e-200]], dtype=np.float64)
    damp = np.ones((prep.occurrences, 1), dtype=np.float64)

    bf_low = bruteforce_ngram_exact(2, lm, prep, th_tiny, damp, 0.0)
    ev_low = e_step(prep, torch.tensor(th_tiny, dtype=torch.float64), 0.0)
    assert math.isfinite(bf_low.log_z) and bf_low.log_z < -900.0
    assert abs(bf_low.log_z - float(ev_low.log_z.item())) < 1e-10

    bf_hi = bruteforce_ngram_exact(2, lm, prep, th_tiny, damp, 900.0)
    ev_hi = e_step(prep, torch.tensor(th_tiny, dtype=torch.float64), 900.0)
    assert math.isfinite(bf_hi.log_z) and bf_hi.log_z > 800.0
    assert abs(bf_hi.log_z - float(ev_hi.log_z.item())) < 1e-10

    with pytest.raises(NoExplanation):
        bruteforce_ngram_exact(2, lm, prep, np.array([[0.0]], dtype=np.float64), damp, 0.0)


def test_optimizer_rejects_nan_stationarity_and_invalid_tolerance() -> None:
    """NaN PR1 dual gaps never certify stationary; non-positive/non-finite tolerances fail fast."""
    from cipher_methods.fast_gpu import CipherConfig, solve_cipher
    from cipher_methods.fast_gpu import optimizer as opt_mod

    lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
    runs = build_runs(["xyxyxyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 2, device="cpu")
    th = torch.tensor([[[0.7, 0.3], [0.3, 0.7]]], dtype=torch.float64)

    for bad_tol in (0.0, -1e-6, math.nan, math.inf):
        with pytest.raises(ValueError, match="tolerance"):
            fit_cohort(prep, th, FastFitConfig(mean_length=1.0, max_updates=4, tolerance=bad_tol))
        with pytest.raises(ValueError, match="tolerance"):
            solve_cipher(
                "xyxyxyxy",
                "ab ba ab ba",
                config=CipherConfig(max_code_length=1, max_unit_length=1, tolerance=bad_tol),
            )

    real_pr1 = opt_mod.pr1_step

    def _nan_pr1(*args: object, **kwargs: object) -> object:
        res = real_pr1(*args, **kwargs)  # type: ignore[arg-type]
        return type(res)(
            next_tilt=res.next_tilt,
            dual_gap=torch.full_like(res.dual_gap, float("nan")),
            dual_gap_sum=res.dual_gap_sum,
        )

    with patch.object(opt_mod, "pr1_step", side_effect=_nan_pr1):
        out = fit_cohort(
            prep,
            th,
            FastFitConfig(mean_length=1.0, max_updates=8, regularization="pr1", tolerance=1e-6),
        )
    assert out.summaries[0].status != "stationary"


def test_auto_mean_length_stays_feasible_and_codes_shuffle_counts_tokens() -> None:
    """Auto mean_length stays within bounds; codes shuffle counts tokens invariant to label len."""
    import warnings

    from cipher_methods.fast_gpu import (
        CipherConfig,
        count_boundary_positions,
        run_shuffle_controls,
        solve_cipher,
    )

    ref = "ab ba ab ab ba ab ba ab ab ba " * 10
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol = solve_cipher(
            "a" * 17,
            ref,
            val_ciphertext="aaaa",
            config=CipherConfig(
                max_code_length=2,
                max_unit_length=1,
                plain_units_per_length=0,
                allow_nulls=False,
                starts=2,
                max_updates=60,
                regularization="none",
                device="cpu",
                seed=1,
            ),
        )
    assert sol.mean_length <= 17.0 / 9.0 + 1e-15
    assert sol.summaries[sol.best_start].held_residual <= 1e-6

    assert count_boundary_positions(["A B A B"], "codes") == 4
    assert count_boundary_positions(["A_LONG_SIGN_NAME B A_LONG_SIGN_NAME B"], "codes") == 4
    assert count_boundary_positions(["ab cd"], "words") == 4
    assert count_boundary_positions(["abcd"], "hidden") == 4

    cfg_short = CipherConfig(
        max_code_length=16,
        max_unit_length=1,
        plain_units_per_length=0,
        boundaries="codes",
        allow_nulls=False,
        starts=2,
        max_updates=15,
        regularization="none",
        device="cpu",
        seed=2,
    )
    tr_s = "A B B A A B A B B A A B"
    va_s = "A B B A A B"
    tr_l = tr_s.replace("A", "A_LONG_SIGN_NAME")
    va_l = va_s.replace("A", "A_LONG_SIGN_NAME")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        real_s = solve_cipher(tr_s, ref, val_ciphertext=va_s, config=cfg_short)
        shuf_s = run_shuffle_controls(
            tr_s, ref, real_solution=real_s, num_shuffles=1, val_ciphertext=va_s, config=cfg_short
        )
        # Renaming sign "A" -> "A_LONG_SIGN_NAME" must leave positions & bits/position invariant.
        real_l = solve_cipher(tr_l, ref, val_ciphertext=va_l, config=cfg_short)
        shuf_l = run_shuffle_controls(
            tr_l, ref, real_solution=real_l, num_shuffles=1, val_ciphertext=va_l, config=cfg_short
        )
    assert shuf_s.val_glyphs == 6 and shuf_l.val_glyphs == 6
    assert real_s.val_score == pytest.approx(real_l.val_score, abs=1e-12)
    assert shuf_s.gap_bits_per_glyph is not None and shuf_l.gap_bits_per_glyph is not None
    assert shuf_s.gap_bits_per_glyph == pytest.approx(shuf_l.gap_bits_per_glyph, abs=1e-12)


def test_passages_mode_skips_failed_start_during_anchor_refresh() -> None:
    """One unsupported start in passages mode never poisons a healthy sibling start."""
    lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
    runs = build_runs(["xyxy", "yxyx"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 2, device="cpu")
    th = torch.tensor(
        [
            [[0.0, 0.0], [1.0, 1.0]],
            [[0.7, 0.3], [0.3, 0.7]],
        ],
        dtype=torch.float64,
    )
    res = fit_cohort(
        prep,
        th,
        FastFitConfig(
            mean_length=1.0,
            max_updates=80,
            stage1_updates=6,
            anchor_interval=2,
            passages_per_batch=1,
            mode="passages",
            regularization="none",
            tolerance=1e-6,
            seed=3,
        ),
    )
    assert res.summaries[0].status == "support_lost"
    assert res.summaries[1].status == "stationary"


def test_cuda_smem_threshold_accounts_for_static_and_nvrtc_skips_builtins(
    tmp_path: Path,
) -> None:
    """Shared-memory threshold subtracts static __shared__; NVRTC skips builtins and sees cu13."""
    from cipher_methods.fast_gpu import engine as eng_mod

    # Construct a width-8, 20-unit, 520-state model whose dynamic E-step scratch is 49,104 bytes.
    units = [chr(ord("a") + i) for i in range(20)]
    rng = np.random.default_rng(2026)
    seqs = [tuple(units[int(k)] for k in rng.integers(0, 20, size=12)) for _ in range(400)]
    lm = build_ngram_lm(seqs, units, order=4, max_states=520)
    assert lm.num_states == 520
    text = "abcdefghij"
    cids = {
        text[i : i + w]: idx
        for idx, (i, w) in enumerate((i, w) for w in range(1, 9) for i in range(len(text) - w + 1))
    }
    runs = build_runs([text], cids, max_code_length=8, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(cids), device="cpu")
    th = torch.full((1, len(cids), 20), 1.0 / float(len(cids)), dtype=torch.float64)

    captured: list[tuple[int, dict[str, object]]] = []
    real_launch = eng_mod.launch

    def _spy_launch(
        dev: object,
        name: str,
        grid: int,
        block: int,
        smem: int,
        args: dict[str, object],
        **kwargs: object,
    ) -> None:
        captured.append((smem, dict(args)))
        real_launch(dev, name, grid, block, smem, args, **kwargs)  # type: ignore[arg-type]

    with (
        patch.object(eng_mod, "max_shared_memory_bytes", return_value=49_152),
        patch.object(eng_mod, "launch", side_effect=_spy_launch),
    ):
        _ = e_step(prep, th, 0.0)
    assert len(captured) == 1
    smem_used, launch_args = captured[0]
    assert smem_used == 0 and launch_args["use_smem"] == 0

    site = tmp_path / "site-packages"
    torch_root = site / "torch"
    (torch_root / "lib").mkdir(parents=True)
    (torch_root / "lib" / "libnvrtc-builtins.so.12").write_text("", encoding="utf-8")
    (site / "nvidia" / "cuda_nvrtc" / "lib").mkdir(parents=True)
    (site / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc-builtins.so.12").write_text("", "utf-8")
    (site / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so.12").write_text("", "utf-8")
    (site / "nvidia" / "cu13" / "lib").mkdir(parents=True)
    (site / "nvidia" / "cu13" / "lib" / "libnvrtc.so.13").write_text("", "utf-8")
    cands = fast_native._nvrtc_library_candidates(  # pyright: ignore[reportPrivateUsage]
        torch_root, "libnvrtc-builtins.so.12"
    )
    assert all("builtins" not in c.lower() for c in cands)
    assert str(site / "nvidia" / "cuda_nvrtc" / "lib" / "libnvrtc.so.12") in cands
    assert str(site / "nvidia" / "cu13" / "lib" / "libnvrtc.so.13") in cands


def test_failed_start_preserves_healthy_budget_and_nan_stops_uncapped_fit() -> None:
    """Failed sibling starts never steal healthy updates; NaN certificates halt uncapped fits."""
    from cipher_methods.fast_gpu import optimizer as opt_mod

    lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
    runs = build_runs(["xyxy", "yxyx"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 2, device="cpu")
    th_pair = torch.tensor(
        [[[0.0, 0.0], [1.0, 1.0]], [[0.7, 0.3], [0.3, 0.7]]], dtype=torch.float64
    )
    th_solo = th_pair[1:2].clone()

    cfg_exact1 = FastFitConfig(
        mean_length=1.0, max_updates=1, mode="exact", regularization="none", seed=3
    )
    pair_e = fit_cohort(prep, th_pair, cfg_exact1)
    solo_e = fit_cohort(prep, th_solo, cfg_exact1)
    assert pair_e.summaries[0].status == "support_lost"
    assert pair_e.summaries[1].updates == solo_e.summaries[0].updates == 1
    torch.testing.assert_close(pair_e.theta[1], solo_e.theta[0], rtol=1e-12, atol=1e-12)

    cfg_pass4 = FastFitConfig(
        mean_length=1.0,
        max_updates=4,
        stage1_updates=2,
        anchor_interval=2,
        passages_per_batch=1,
        mode="passages",
        regularization="none",
        seed=3,
    )
    pair_p = fit_cohort(prep, th_pair, cfg_pass4)
    solo_p = fit_cohort(prep, th_solo, cfg_pass4)
    assert pair_p.summaries[0].status == "support_lost"
    assert pair_p.summaries[1].updates == solo_p.summaries[0].updates == 4
    torch.testing.assert_close(pair_p.theta[1], solo_p.theta[0], rtol=1e-12, atol=1e-12)

    real_pr1 = opt_mod.pr1_step
    calls = 0

    def _nan_pr1(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        res = real_pr1(*args, **kwargs)  # type: ignore[arg-type]
        return type(res)(
            next_tilt=res.next_tilt,
            dual_gap=torch.full_like(res.dual_gap, float("nan")),
            dual_gap_sum=res.dual_gap_sum,
        )

    with patch.object(opt_mod, "pr1_step", side_effect=_nan_pr1):
        uncapped = fit_cohort(
            prep,
            th_solo,
            FastFitConfig(mean_length=1.0, max_updates=None, regularization="pr1", tolerance=1e-6),
        )
    assert uncapped.summaries[0].status == "numerical_failure"
    assert calls <= 3


def test_near_boundary_explicit_mean_clamps_and_tiny_null_prior_stays_finite() -> None:
    """Near-boundary explicit mean_length clamps cleanly; null_prior=1e-310 avoids overflow."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher
    from cipher_methods.fast_gpu.reference import bruteforce_ngram_exact

    ref = "ab ba ab ab ba ab ba ab ab ba " * 10
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol = solve_cipher(
            "a" * 17,
            ref,
            val_ciphertext="aaaa",
            config=CipherConfig(
                max_code_length=2,
                max_unit_length=1,
                plain_units_per_length=0,
                mean_length=1.888889,
                tolerance=1e-9,
                allow_nulls=False,
                starts=1,
                max_updates=60,
                regularization="none",
                device="cpu",
                seed=1,
            ),
        )
    assert sol.mean_length == pytest.approx(17.0 / 9.0, abs=1e-15)
    assert sol.summaries[0].held_residual <= 1e-9
    assert any("Clamped near-boundary mean_length" in str(w.message) for w in caught)

    lm_tiny = build_ngram_lm([("a", "a")] * 4, ["a"], order=2, null_prior=1e-310)
    mat = independent_backoff_matrix(lm_tiny, null_prob=0.35)
    assert np.all(np.isfinite(mat)) and np.allclose(mat.sum(axis=1), 1.0, atol=1e-14)
    runs = build_runs(["xx"], {"x": 0}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm_tiny, runs, 1, device="cpu")
    th = np.array([[0.6, 0.4]], dtype=np.float64)
    th_t = torch.tensor(th, dtype=torch.float64)
    damp = np.ones((prep.occurrences, 2), dtype=np.float64)
    for target_p in (1e-310, 0.35):
        bf = bruteforce_ngram_exact(2, lm_tiny, prep, th, damp, 0.0, null_prob=target_p)
        ev = e_step(prep, th_t, 0.0, want_grad=True, want_post=True, null_prob=target_p)
        sp = scalar_probe(prep, th_t, 0.0, null_prob=target_p)
        assert math.isfinite(float(ev.log_z.item()))
        assert abs(float(ev.log_z.item()) - bf.log_z) < 1e-10
        assert abs(float(sp.log_z.item()) - bf.log_z) < 1e-10
        assert np.allclose(ev.counts[0].numpy(), bf.counts, atol=1e-10)
        assert ev.gradient is not None
        assert np.allclose(ev.gradient[0].numpy(), bf.gradient, atol=1e-9)


def test_bruteforce_large_lam_streaming_memory_and_words_qualification_sensitivity() -> None:
    """Oracle keeps lam=1e16 exact in O(1) memory; qualify catches words->hidden substitution."""
    import tracemalloc

    from cipher_methods.fast_gpu import reference as ref_mod
    from cipher_methods.fast_gpu.reference import bruteforce_ngram_exact

    lm = build_ngram_lm([("a", "b")] * 4 + [("b", "a")] * 4, ["a", "b"], order=2)
    prep1 = prepare_ngram(
        lm, build_runs(["x"], {"x": 0}, max_code_length=1, boundaries="hidden"), 1, device="cpu"
    )
    th1 = np.array([[0.5, 0.5]], dtype=np.float64)
    bf = bruteforce_ngram_exact(1, lm, prep1, th1, np.ones((1, 2)), 1e16)
    assert bf.pieces == pytest.approx(1.0, abs=1e-12)
    assert bf.variance == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(bf.counts, np.array([[0.5, 0.5]]), atol=1e-12)

    prep14 = prepare_ngram(
        lm,
        build_runs(["x" * 14], {"x": 0}, max_code_length=1, boundaries="hidden"),
        1,
        device="cpu",
    )
    tracemalloc.start()
    try:
        bf14 = bruteforce_ngram_exact(14, lm, prep14, th1, np.ones((14, 2)), 0.0)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert bf14.pieces == pytest.approx(14.0, abs=1e-11)
    assert peak < 512 * 1024

    real_vit = ref_mod.viterbi_decode_ngram

    def _words_as_hidden(
        lm_arg: object,
        runs_arg: list[str],
        *rest: object,
        **kwargs: object,
    ) -> tuple[float, list[list[tuple[str, str]]]]:
        if kwargs.get("boundaries") == "words":
            patched = dict(kwargs)
            patched["boundaries"] = "hidden"
            flat_runs = [r.replace(" ", "") for r in runs_arg]
            return real_vit(lm_arg, flat_runs, *rest, **patched)  # type: ignore[arg-type]
        return real_vit(lm_arg, runs_arg, *rest, **kwargs)  # type: ignore[arg-type]

    with patch.object(ref_mod, "viterbi_decode_ngram", side_effect=_words_as_hidden):
        rep = qualify_ngram("cpu", starts=1)
    assert rep.passed is False and rep.viterbi_paths_ok is False


def test_gradient_failure_isolation_and_diagnostic_counters() -> None:
    """Gradient overflow isolates the bad lane; NaN failure does not count uncommitted updates."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, solve_cipher
    from cipher_methods.fast_gpu import optimizer as opt_mod

    lm = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
    runs = build_runs(["xy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 2, device="cpu")
    th_pair = torch.tensor([[[1e-310], [1.0]], [[0.4], [0.6]]], dtype=torch.float64)
    th_solo = th_pair[1:2].clone()

    from cipher_methods.fast_gpu.optimizer import FitMode

    mode_cases: tuple[tuple[FitMode, int], ...] = (("exact", 1), ("passages", 4))
    for mode, cap in mode_cases:
        cfg = FastFitConfig(
            mean_length=1.0,
            max_updates=cap,
            stage1_updates=2,
            anchor_interval=2,
            passages_per_batch=1,
            mode=mode,
            regularization="none",
            seed=3,
        )
        pair = fit_cohort(prep, th_pair, cfg)
        solo = fit_cohort(prep, th_solo, cfg)
        assert pair.summaries[0].status == "numerical_failure"
        assert pair.summaries[0].updates == 0
        assert pair.summaries[1].updates == solo.summaries[0].updates == cap
        torch.testing.assert_close(pair.theta[1], solo.theta[0], rtol=1e-12, atol=1e-12)

    # NaN on first PR1 check -> updates == 0 and theta unchanged.
    real_pr1 = opt_mod.pr1_step

    def _nan_pr1(*args: object, **kwargs: object) -> object:
        res = real_pr1(*args, **kwargs)  # type: ignore[arg-type]
        return type(res)(
            next_tilt=res.next_tilt,
            dual_gap=torch.full_like(res.dual_gap, float("nan")),
            dual_gap_sum=res.dual_gap_sum,
        )

    th_before = th_solo.clone()
    with patch.object(opt_mod, "pr1_step", side_effect=_nan_pr1):
        first_fail = fit_cohort(
            prep,
            th_solo,
            FastFitConfig(mean_length=1.0, max_updates=None, regularization="pr1"),
        )
    assert first_fail.summaries[0].status == "numerical_failure"
    assert first_fail.summaries[0].updates == 0
    assert first_fail.summaries[0].stable_updates == 0
    torch.testing.assert_close(first_fail.theta, th_before)

    # NaN injected only during final certification clears stable_updates to 0.
    lm2 = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
    prep2 = prepare_ngram(
        lm2,
        build_runs(["xyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden"),
        2,
        device="cpu",
    )
    th2 = torch.tensor([[[0.7, 0.3], [0.3, 0.7]]], dtype=torch.float64)
    normal = fit_cohort(
        prep2,
        th2,
        FastFitConfig(mean_length=1.0, max_updates=None, regularization="pr1", tolerance=1e-6),
    )
    assert normal.summaries[0].status == "stationary"
    n_calls = 0

    def _final_only_nan_pr1(*args: object, **kwargs: object) -> object:
        nonlocal n_calls
        n_calls += 1
        res = real_pr1(*args, **kwargs)  # type: ignore[arg-type]
        if not kwargs.get("in_place", False) and n_calls > normal.summaries[0].updates + 1:
            return type(res)(
                next_tilt=res.next_tilt,
                dual_gap=torch.full_like(res.dual_gap, float("nan")),
                dual_gap_sum=res.dual_gap_sum,
            )
        return res

    with patch.object(opt_mod, "pr1_step", side_effect=_final_only_nan_pr1):
        fin_fail = fit_cohort(
            prep2,
            th2,
            FastFitConfig(mean_length=1.0, max_updates=None, regularization="pr1", tolerance=1e-6),
        )
    assert fin_fail.summaries[0].status == "numerical_failure"
    assert fin_fail.summaries[0].stable_updates == 0

    # Fixed-count lattice clamps 1.0000005 to 1.0 with an explicit clamp warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sol_fix = solve_cipher(
            "abcdef",
            "ab ba cd dc ef fe " * 8,
            val_ciphertext="abcdef",
            config=CipherConfig(
                max_code_length=1,
                max_unit_length=1,
                plain_units_per_length=0,
                mean_length=1.0000005,
                allow_nulls=False,
                starts=1,
                max_updates=4,
                regularization="none",
                device="cpu",
                seed=1,
            ),
        )
    assert sol_fix.mean_length == 1.0
    assert any("Clamped near-boundary mean_length" in str(w.message) for w in caught)


def test_null_rescue_separate_log_factors_and_oracle_precision_cases() -> None:
    """Kernels rescue subnormal null products; oracle preserves 5e-324 grad, 1e16 log_z, var."""
    from cipher_methods.fast_gpu.reference import bruteforce_ngram_exact

    # 1) Kernel log-space rescue when theta * s_null underflows to 0.0 in linear domain.
    lm_null = build_ngram_lm([("a", "a")] * 4, ["a"], order=2, null_prior=1e-200)
    runs_x = build_runs(["x"], {"x": 0}, max_code_length=1, boundaries="hidden")
    prep_n = prepare_ngram(lm_null, runs_x, 1, device="cpu")
    th_n = np.array([[0.0, 1e-150]], dtype=np.float64)
    damp_n = np.array([[1e-100, 1.0]], dtype=np.float64)
    tilt_n = -np.log(damp_n)
    ev_n = e_step(
        prep_n,
        torch.tensor(th_n, dtype=torch.float64),
        0.0,
        tilt=torch.tensor(tilt_n, dtype=torch.float64),
        want_grad=True,
        want_post=True,
    )
    sp_n = scalar_probe(
        prep_n,
        torch.tensor(th_n, dtype=torch.float64),
        0.0,
        tilt=torch.tensor(tilt_n, dtype=torch.float64),
    )
    bf_n = bruteforce_ngram_exact(1, lm_null, prep_n, th_n, damp_n, 0.0)
    expected_lz = math.log(1e-200) + math.log(1e-150)
    assert float(ev_n.log_z.item()) == pytest.approx(expected_lz, abs=1e-9)
    assert float(sp_n.log_z.item()) == pytest.approx(expected_lz, abs=1e-9)
    assert bf_n.log_z == pytest.approx(expected_lz, abs=1e-9)

    # 2) Subnormal emission 5e-324 keeps exact positive-emission gradient 0.25.
    lm_2080 = build_ngram_lm([("a",)] * 1 + [("b",)] * 4, ["a", "b"], order=1)
    prep_g = prepare_ngram(lm_2080, runs_x, 1, device="cpu")
    th_g = np.array([[5e-324, 1.0]], dtype=np.float64)
    bf_g = bruteforce_ngram_exact(1, lm_2080, prep_g, th_g, np.ones((1, 2)), 0.0)
    ev_g = e_step(prep_g, torch.tensor(th_g, dtype=torch.float64), 0.0, want_grad=True)
    assert ev_g.gradient is not None
    assert bf_g.gradient[0, 0] == pytest.approx(float(ev_g.gradient[0, 0, 0].item()), rel=1e-10)
    assert bf_g.gradient[0, 0] > 0.1

    # 3) lam=1e16 correctly rounded log_z (10000000000000000.0).
    lm_eq = build_ngram_lm([("a", "b")] * 4 + [("b", "a")] * 4, ["a", "b"], order=2)
    prep_eq = prepare_ngram(
        lm_eq, build_runs(["x"], {"x": 0}, max_code_length=1, boundaries="hidden"), 1, device="cpu"
    )
    bf_eq = bruteforce_ngram_exact(
        1, lm_eq, prep_eq, np.array([[0.5, 0.5]], dtype=np.float64), np.ones((1, 2)), 1e16
    )
    assert bf_eq.log_z == 1e16

    # 4) Extreme weight ratio variance on xx with lam=-50 (centered DP vs exact analytic value).
    lm_1 = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
    prep_v = prepare_ngram(
        lm_1,
        build_runs(["xx"], {"x": 0, "xx": 1}, max_code_length=2, boundaries="hidden"),
        2,
        device="cpu",
    )
    th_v = np.array([[0.25], [0.75]], dtype=np.float64)
    bf_v = bruteforce_ngram_exact(2, lm_1, prep_v, th_v, np.ones((prep_v.occurrences, 1)), -50.0)
    sp_v = scalar_probe(prep_v, torch.tensor(th_v, dtype=torch.float64), -50.0)
    ratio = (0.0625 / 0.75) * math.exp(-50.0)
    analytic_var = ratio / ((1.0 + ratio) ** 2)
    assert bf_v.variance == pytest.approx(analytic_var, rel=1e-12, abs=0.0)
    assert float(sp_v.variance.item()) == pytest.approx(analytic_var, rel=1e-12, abs=0.0)

    # 5) Oracle gradient overflow returns +inf cleanly; 4-copy 5e-324 keeps subnormal precision.
    prep_xy = prepare_ngram(
        lm_1,
        build_runs(["xy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden"),
        2,
        device="cpu",
    )
    bf_inf = bruteforce_ngram_exact(
        2, lm_1, prep_xy, np.array([[1e-310], [1.0]], dtype=np.float64), np.ones((2, 1)), 0.0
    )
    assert bf_inf.log_z == pytest.approx(math.log(1e-310), abs=1e-10)
    assert math.isinf(bf_inf.gradient[0, 0]) and bf_inf.gradient[0, 0] > 0.0
    assert bf_inf.gradient[1, 0] == pytest.approx(1.0, abs=1e-12)

    prep_4x = prepare_ngram(
        lm_2080,
        build_runs(["xxxx"], {"x": 0}, max_code_length=1, boundaries="hidden"),
        1,
        device="cpu",
    )
    damp_4x = np.array([[5e-324, 1.0]] * 4, dtype=np.float64)
    bf_sub = bruteforce_ngram_exact(
        4, lm_2080, prep_4x, np.array([[1.0, 1.0]], dtype=np.float64), damp_4x, 0.0
    )
    assert bf_sub.gradient[0, 0] == pytest.approx(5e-324, rel=1e-12, abs=0.0)


def test_exact_lane_isolation_for_tight_root_tol_and_fw_proposed_channel() -> None:
    """Reported failed_lanes isolate root_tol=1e-9 overflows and FW proposed-channel failures."""
    from cipher_methods.fast_gpu.optimizer import FitMode

    # 1) Root-tolerance mismatch case: overflow happens only at tight root_tol=1e-9.
    lm_1 = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
    prep_w2 = prepare_ngram(
        lm_1,
        build_runs(["xy"], {"x": 0, "y": 1, "xy": 2}, max_code_length=2, boundaries="hidden"),
        3,
        device="cpu",
    )
    th_rt = torch.tensor(
        [[[2.7815e-309], [1.0], [2.7815e-309]], [[0.3], [0.4], [0.3]]], dtype=torch.float64
    )
    cfg_rt = FastFitConfig(
        mean_length=2.0 / 1.5001, max_updates=1, mode="exact", regularization="none", seed=3
    )
    pair_rt = fit_cohort(prep_w2, th_rt, cfg_rt)
    solo_rt = fit_cohort(prep_w2, th_rt[1:2].clone(), cfg_rt)
    assert pair_rt.summaries[0].status == "numerical_failure"
    assert pair_rt.summaries[0].updates == 0
    assert pair_rt.summaries[1].status == solo_rt.summaries[0].status == "capped"
    assert pair_rt.summaries[1].updates == solo_rt.summaries[0].updates == 1
    torch.testing.assert_close(pair_rt.theta[1], solo_rt.theta[0], rtol=1e-12, atol=1e-12)

    # 2) FW proposed-channel failure on tilted start 0 leaves healthy start 1 unaffected.
    lm_eq = build_ngram_lm([("a",), ("b",)], ["a", "b"], order=1)
    prep_fw = prepare_ngram(
        lm_eq,
        build_runs(["xyyyy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden"),
        2,
        device="cpu",
    )
    th_fw = torch.tensor([[[0.0, 0.5], [1.0, 0.5]], [[0.4, 0.3], [0.6, 0.7]]], dtype=torch.float64)
    tilt_fw = torch.zeros((2, prep_fw.occurrences, 2), dtype=torch.float64)
    tilt_fw[0, 0, 1] = -math.log(5e-309)
    cases: tuple[tuple[FitMode, int], ...] = (("exact", 1), ("passages", 4))
    for mode, cap in cases:
        cfg_fw = FastFitConfig(
            mean_length=1.0,
            max_updates=cap,
            stage1_updates=2,
            anchor_interval=2,
            passages_per_batch=1,
            mode=mode,
            regularization="pr1",
            seed=3,
        )
        pair_fw = fit_cohort(prep_fw, th_fw, cfg_fw, tilt_init=tilt_fw.clone())
        solo_fw = fit_cohort(prep_fw, th_fw[1:2].clone(), cfg_fw, tilt_init=tilt_fw[1:2].clone())
        assert pair_fw.summaries[0].status == "numerical_failure"
        assert pair_fw.summaries[0].updates == 0
        assert pair_fw.summaries[1].updates == solo_fw.summaries[0].updates == cap
        torch.testing.assert_close(pair_fw.theta[1], solo_fw.theta[0], rtol=1e-12, atol=1e-12)


def test_long_passage_compensated_log_normalizer_conservation() -> None:
    """Compensated sig/tau keeps coverage and probe parity tight on 25k-glyph single passages."""
    lm = build_ngram_lm([("a", "b", "a", "a", "b")] * 12, ["a", "b"], order=3)
    passage = ("xyzxy" * 5000)[:25000]
    codes = ("x", "y", "z", "xy", "yz", "zx", "xyz")
    code_ids = {c: i for i, c in enumerate(codes)}
    runs = build_runs([passage], code_ids, max_code_length=3, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(codes), device="cpu")
    th = generate_starts(len(codes), len(lm.units), 1, seed=19, kind="dirichlet")
    lam = torch.tensor([2.2478335195619], dtype=torch.float64)

    sp = scalar_probe(prep, th, lam)
    ev = e_step(prep, th, lam, want_grad=True, want_post=False)
    cov_rel = abs(float(ev.coverage.item()) - float(len(passage))) / float(len(passage))
    pcs_rel = abs(float(ev.pieces.item()) - float(sp.pieces.item())) / float(sp.pieces.item())
    assert abs(float(ev.log_z.item())) > 10_000.0
    assert cov_rel < 1e-11, f"Coverage drift too high on 25k passage: {cov_rel:.3e}"
    assert pcs_rel < 1e-11, f"Probe/E-step piece drift too high on 25k passage: {pcs_rel:.3e}"
    torch.testing.assert_close(ev.log_z, sp.log_z, rtol=1e-12, atol=1e-10)


@given(
    order=st.integers(min_value=1, max_value=4),
    width=st.integers(min_value=1, max_value=3),
    use_tilt=st.booleans(),
    null_prior=st.sampled_from((0.0, 0.08)),
    seed=st.integers(min_value=0, max_value=200),
)
@settings(max_examples=20, deadline=None)
def test_log_partition_matches_scalar_probe_hypothesis(
    order: int, width: int, use_tilt: bool, null_prior: float, seed: int
) -> None:
    """Lightweight m0-only log_partition matches full (m0, m1, m2) scalar_probe to <1e-12."""
    lm, runs, code_count, th, tilt_raw, lam = _toy_ngram_problem(
        width=width, units=3, order=order, runs=2, length=7, seed=seed, null_prior=null_prior
    )
    prep = prepare_ngram(lm, runs, code_count, device="cpu")
    rng = np.random.default_rng(seed + 2)
    tilt = tilt_raw if use_tilt else None
    p_null = (
        torch.tensor(rng.uniform(0.0, 0.4, size=(th.shape[0],)), dtype=torch.float64)
        if null_prior > 0.0
        else None
    )
    sp = scalar_probe(prep, th, lam, tilt=tilt, null_prob=p_null)
    lz = log_partition(prep, th, lam, tilt=tilt, null_prob=p_null)
    torch.testing.assert_close(lz, sp.log_z, rtol=1e-12, atol=1e-12)


def test_native_viterbi_matches_bruteforce_all_boundary_modes_and_nulls() -> None:
    """Fused C++17 fast_ngram_viterbi matches exact brute-force decoding across all modes."""
    from cipher_methods.fast_gpu.ngram import BoundaryMode, viterbi_decode_ngram
    from cipher_methods.fast_gpu.reference import (
        _bruteforce_viterbi,  # pyright: ignore[reportPrivateUsage]
    )

    lm = build_ngram_lm(
        [("a", "b", "a", "c"), ("b", "c", "a", "b")] * 6,
        ["a", "b", "c"],
        order=3,
        max_states=64,
        null_prior=0.1,
    )
    codes = ("x", "y", "z", "xy", "yz")
    code_ids = {c: i for i, c in enumerate(codes)}
    rng = np.random.default_rng(17)
    th = rng.gamma(1.0, 1.0, size=(len(codes), lm.num_units))
    th /= th.sum(axis=0, keepdims=True)

    cases: tuple[tuple[BoundaryMode, list[str], int], ...] = (
        ("hidden", ["xyzxy", "yxzy", ""], 2),
        ("words", ["xy z xy", "y xzy"], 2),
        ("codes", ["x y z xy", "xy oov_tok y"], 2),
    )
    for bnd, passages, kc in cases:
        for p_null in (0.0, 0.05, 0.2):
            sc_nat, paths_nat = viterbi_decode_ngram(
                lm,
                passages,
                code_ids,
                th,
                max_code_length=kc,
                boundaries=bnd,
                smoothing=1e-4,
                unknown_log_prob=math.log(1e-5),
                null_prob=p_null,
                device="cpu",
            )
            tot_bf = 0.0
            for text, got_path in zip(passages, paths_nat, strict=True):
                if not text:
                    assert got_path == []
                    continue
                bf_sc, _, bf_path = _bruteforce_viterbi(
                    lm,
                    text,
                    code_ids,
                    th,
                    max_code_length=kc,
                    boundaries=bnd,
                    smoothing=1e-4,
                    unknown_log_prob=math.log(1e-5),
                    null_prob=p_null,
                )
                tot_bf += bf_sc
                assert tuple(got_path) == bf_path
            assert sc_nat == pytest.approx(tot_bf, rel=1e-12, abs=1e-12)


def test_pr1_cached_newton_matches_inplace_for_frequent_codes() -> None:
    """Cached tilt_out Newton path (m > 32, in_place=False) matches uncached in_place=True."""
    from cipher_methods.fast_gpu.engine import pr1_step

    lm = build_ngram_lm([("a", "b")] * 10, ["a", "b"], order=2)
    text = "xy" * 45  # m = 45 > 32 for both 'x' and 'y'
    runs = build_runs([text], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 2, device="cpu")
    rng = np.random.default_rng(42)
    tilt = torch.tensor(rng.uniform(0.0, 1.2, size=(2, prep.occurrences, 2)), dtype=torch.float64)
    post = torch.tensor(rng.uniform(0.01, 0.99, size=(2, prep.occurrences, 2)), dtype=torch.float64)
    post /= post.sum(dim=2, keepdim=True)
    code_sigma = torch.tensor([1.5, 2.75], dtype=torch.float64)

    res_cached = pr1_step(prep, tilt.clone(), post, code_sigma=code_sigma, in_place=False)
    res_inplace = pr1_step(prep, tilt.clone(), post, code_sigma=code_sigma, in_place=True)
    torch.testing.assert_close(res_cached.next_tilt, res_inplace.next_tilt, rtol=0.0, atol=0.0)
    torch.testing.assert_close(res_cached.dual_gap, res_inplace.dual_gap, rtol=0.0, atol=0.0)
    assert res_cached.dual_gap_sum is not None and res_inplace.dual_gap_sum is not None
    torch.testing.assert_close(
        res_cached.dual_gap_sum, res_inplace.dual_gap_sum, rtol=0.0, atol=0.0
    )


def test_zero_face_escape_fused_matches_sequential_bit_exact() -> None:
    """Bounded sequential FW escape matches fused FW escape bit-for-bit without expanding B."""
    from cipher_methods.fast_gpu.engine import WorkerScratch
    from cipher_methods.fast_gpu.optimizer import (
        _apply_zero_face_escape,  # pyright: ignore[reportPrivateUsage]
        _apply_zero_face_gradient,  # pyright: ignore[reportPrivateUsage]
        _refresh_zero_face_tilts,  # pyright: ignore[reportPrivateUsage]
        _run_fw_fused,  # pyright: ignore[reportPrivateUsage]
        _run_fw_sequential,  # pyright: ignore[reportPrivateUsage]
        _zero_face_targets,  # pyright: ignore[reportPrivateUsage]
    )

    lm = build_ngram_lm([("a", "a", "a")] * 10 + [("b",)], ["a", "b"], order=2)
    runs = build_runs(["xxxx"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 2, device="cpu")
    # 2 lanes both trapped on zero face so n_idx * 3 > B triggers the bounded sequential path.
    theta = torch.tensor([[[0.0, 1.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]]], dtype=torch.float64)
    lam = torch.zeros(2, dtype=torch.float64)
    for use_tilt in (False, True):
        tilt_in = torch.zeros((2, prep.occurrences, 2), dtype=torch.float64) if use_tilt else None
        ev = e_step(
            prep,
            theta,
            lam,
            tilt=tilt_in,
            want_grad=True,
            want_post=use_tilt,
            zero_face_slots=use_tilt,
        )
        if use_tilt and tilt_in is not None and ev.posterior is not None:
            tilt_in, _, changed = _refresh_zero_face_tilts(
                prep, theta, None, tilt_in, ev.posterior, None
            )
            if changed:
                ev = _apply_zero_face_gradient(prep, ev, theta, None, tilt_in)
        assert ev.gradient is not None
        obj = ev.log_z.sum(dim=0)
        argmax_g, trapped, lane_hit = _zero_face_targets(
            theta, ev.gradient, prep.glyphs, 1e-6, None, None
        )
        idx = lane_hit.nonzero(as_tuple=False).flatten()
        assert idx.numel() == 2

        out_th_f, out_lam_f, out_obj_f = theta.clone(), lam.clone(), obj.clone()
        out_tilt_f = None if tilt_in is None else tilt_in.clone()
        esc_f = torch.zeros_like(lane_hit)
        _run_fw_fused(
            prep,
            idx,
            trapped,
            argmax_g,
            None,
            float(prep.glyphs),
            tilt=tilt_in,
            run_ids=None,
            constrain_mean_length=False,
            max_null=0.5,
            code_sigma=None,
            scratch=WorkerScratch(),
            out_theta=out_th_f,
            out_p=None,
            out_lam=out_lam_f,
            out_obj=out_obj_f,
            out_tilt=out_tilt_f,
            escaped=esc_f,
        )
        if not use_tilt:
            assert bool(esc_f.all().item())

        out_th_s, out_lam_s, out_obj_s = theta.clone(), lam.clone(), obj.clone()
        out_tilt_s = None if tilt_in is None else tilt_in.clone()
        esc_s = torch.zeros_like(lane_hit)
        _run_fw_sequential(
            prep,
            idx,
            trapped,
            argmax_g,
            None,
            float(prep.glyphs),
            tilt=tilt_in,
            run_ids=None,
            constrain_mean_length=False,
            max_null=0.5,
            code_sigma=None,
            scratch=WorkerScratch(),
            out_theta=out_th_s,
            out_p=None,
            out_lam=out_lam_s,
            out_obj=out_obj_s,
            out_tilt=out_tilt_s,
            escaped=esc_s,
        )

        torch.testing.assert_close(out_th_s, out_th_f, rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_lam_s, out_lam_f, rtol=0.0, atol=0.0)
        torch.testing.assert_close(out_obj_s, out_obj_f, rtol=0.0, atol=0.0)
        if out_tilt_f is not None:
            assert out_tilt_s is not None
            torch.testing.assert_close(out_tilt_s, out_tilt_f, rtol=0.0, atol=0.0)
        assert torch.equal(esc_s, esc_f)

        # Full dispatcher chooses sequential automatically when n_idx * 3 > B and matches fused.
        d_th, _, d_lam, d_obj, d_tilt, _, d_esc, _, _ = _apply_zero_face_escape(
            prep,
            theta,
            ev.gradient,
            lam,
            obj,
            float(prep.glyphs),
            tilt=tilt_in,
            run_ids=None,
            tolerance=1e-6,
            scratch=WorkerScratch(),
            constrain_mean_length=False,
        )
        torch.testing.assert_close(d_th, out_th_f, rtol=0.0, atol=0.0)
        if out_tilt_f is not None:
            assert d_tilt is not None
            torch.testing.assert_close(d_tilt, out_tilt_f, rtol=0.0, atol=0.0)
        assert torch.equal(d_esc, esc_f)
        assert torch.equal(d_lam, out_lam_f) and torch.equal(d_obj, out_obj_f)


def test_admit_wave_for_budget_accounts_for_tc_and_pr1_peak() -> None:
    """Wave admission accounts for PR1 occurrence buffers and Tensor-Core long-run scratch."""
    from attrs import evolve as replace

    from cipher_methods.fast_gpu._tensor_core import CompactTransition
    from cipher_methods.fast_gpu.hills import (
        _admit_wave_for_budget,  # pyright: ignore[reportPrivateUsage]
    )

    lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
    runs = build_runs(["xyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
    base = prepare_ngram(lm, runs, 2, device="cpu")
    z = torch.zeros(1, dtype=torch.float64)
    compact_344 = CompactTransition(
        real_count=341,
        real_pad=344,
        ctx_pad=344,
        null_unit=-1,
        base_null_prob=0.0,
        t_mat=z,
        t_mat_t=z,
        real_unit=torch.zeros(1, dtype=torch.int32),
        unit_real_offsets=torch.zeros(2, dtype=torch.int32),
        unit_real_states=torch.zeros(1, dtype=torch.int32),
        init_a_real=z,
    )
    free_h100 = int(78.5 * (1024**3))

    # A short text (790 glyphs, 1,000 starts) fits easily in 1 wave.
    short_text = replace(
        base,
        codes=118,
        units=27,
        occurrences=790,
        lengths=(790,),
        max_count=1,
        ngram=replace(base.ngram, compact=compact_344),
    )
    w_g, _ = _admit_wave_for_budget(
        short_text, 1000, free_bytes=free_h100, regularization="pr1", mode="exact"
    )
    assert w_g == 1000

    # A single 4,992-glyph run: 250 fits in 1 wave; 1,000 splits cleanly.
    long_run = replace(
        base,
        codes=4815,
        units=36,
        occurrences=19962,
        lengths=(4992,),
        max_count=4,
        ngram=replace(base.ngram, compact=compact_344),
    )
    w_long_250, _ = _admit_wave_for_budget(
        long_run, 250, free_bytes=free_h100, regularization="pr1", mode="exact"
    )
    w_long_1k, pk_long = _admit_wave_for_budget(
        long_run, 1000, free_bytes=free_h100, regularization="pr1", mode="exact"
    )
    assert w_long_250 == 250
    assert 200 <= w_long_1k <= 550 and pk_long <= int(0.68 * free_h100)

    # Ceva-scale (O = 73,850): tiled PR1 admits safely within ceiling.
    ceva = replace(
        base,
        codes=6342,
        units=31,
        occurrences=73850,
        lengths=tuple([70] * 278 + [106]),
        max_count=4,
        ngram=replace(base.ngram, compact=compact_344),
    )
    w_ceva, pk_ceva = _admit_wave_for_budget(
        ceva, 1000, free_bytes=free_h100, regularization="pr1", mode="exact"
    )
    assert 250 <= w_ceva <= 550 and pk_ceva <= int(0.68 * free_h100)


def test_sdk_lm_preserves_single_letter_transitions_with_multi_units() -> None:
    """LM mixes character and longest-match passes without altering segment_reference."""
    from cipher_methods.fast_gpu.sdk import (
        CipherConfig,
        build_sdk_ngram_lm,
        segment_reference,
    )

    words = ["che", "chi", "anche", "perche", "chiesa"] * 20
    units = ("a", "c", "e", "h", "i", "n", "p", "r", "s", "ch", "che")
    # Public segment_reference stays strictly greedy longest-match (controls depend on this).
    assert segment_reference(["che", "chi"], units, 4) == [("che",), ("ch", "i")]

    cfg = CipherConfig(max_unit_length=4, lm_order=4, lm_max_states=256, allow_nulls=False)
    lm = build_sdk_ngram_lm(words, cfg, units=units)
    u2i = {u: i for i, u in enumerate(lm.units)}
    ctx2st = {ctx: st for st, ctx in enumerate(lm.contexts)}
    # Every state satisfies exact stochastic invariant: sum(out_prob) + bo_weight == 1.0.
    for s in range(lm.num_states):
        lo, hi = int(lm.out_edge_offsets[s]), int(lm.out_edge_offsets[s + 1])
        row_sum = float(lm.out_prob[lo:hi].sum()) + float(lm.bo_weight[s])
        assert abs(row_sum - 1.0) < 1e-12

    # Both multi-letter ("che", "ch") and underlying single-letter ("c" -> "h") survive!
    st_c = ctx2st[(u2i["c"],)]
    lo_c, hi_c = int(lm.out_edge_offsets[st_c]), int(lm.out_edge_offsets[st_c + 1])
    c_followers = {
        int(lm.state_last_unit[int(lm.out_dst[k])]): float(lm.out_prob[k])
        for k in range(lo_c, hi_c)
    }
    assert c_followers.get(u2i["h"], 0.0) > 0.5
    assert (u2i["ch"],) in ctx2st and (u2i["che"],) in ctx2st

    # Also verify exact stochastic invariant with null-capable topology enabled.
    cfg_null = CipherConfig(max_unit_length=4, lm_order=4, lm_max_states=256, allow_nulls=True)
    lm_null = build_sdk_ngram_lm(words, cfg_null, units=units)
    for s in range(lm_null.num_states):
        lo, hi = int(lm_null.out_edge_offsets[s]), int(lm_null.out_edge_offsets[s + 1])
        row_sum = float(lm_null.out_prob[lo:hi].sum()) + float(lm_null.bo_weight[s])
        assert abs(row_sum - 1.0) < 1e-12


def test_training_selection_and_consensus_invariant_to_val_ciphertext() -> None:
    """Replacing outer val_ciphertext leaves winner, hills, mean_length, and pins identical."""
    import warnings

    from cipher_methods.fast_gpu import CipherConfig, consensus_code_pins, solve_cipher

    ref = ("the cat sat on the mat and the bat met the cat on the mat " * 25).split()
    plain = "thecatsatonthematandthebatmetthecatonthemat" * 3
    enc = {ch: str(10 + i * 5) for i, ch in enumerate(sorted(set(plain)))}
    train_ct = " ".join(enc[ch] for ch in plain[:96])
    val_good = " ".join(enc[ch] for ch in plain[96:120])
    val_oov = "999 998 997 996 995"
    cfg = CipherConfig(
        max_code_length=4,
        max_unit_length=1,
        plain_units_per_length=0,
        boundaries="codes",
        lm_order=3,
        lm_max_states=128,
        starts=12,
        max_updates=40,
        mode="exact",
        regularization="pr1",
        code_oov_policy="reserved",
        device="cpu",
        seed=5,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol_a = solve_cipher(train_ct, ref, val_ciphertext=val_good, config=cfg)
        sol_b = solve_cipher(train_ct, ref, val_ciphertext=val_oov, config=cfg)

    assert sol_a.best_start == sol_b.best_start
    assert [h.representative_start for h in sol_a.hills] == [
        h.representative_start for h in sol_b.hills
    ]
    assert sol_a.mean_length == pytest.approx(sol_b.mean_length)
    assert sol_a.train_objective == pytest.approx(sol_b.train_objective)
    assert sol_a.train_code_counts == sol_b.train_code_counts
    assert sol_a.train_unit_prior == pytest.approx(sol_b.train_unit_prior)
    assert consensus_code_pins(sol_a, top_k=6, min_count=2) == consensus_code_pins(
        sol_b, top_k=6, min_count=2
    )
    assert sol_a.val_scorable is True and sol_b.val_scorable is False
    assert math.isfinite(sol_a.val_score) and sol_b.val_score == -math.inf


def test_overlapping_profile_candidates_and_lower_bound_ranking() -> None:
    """PR1 dual profiling runs only when intervals overlap #1 or top-K boundaries."""
    from cipher_methods.fast_gpu.hills import (
        _overlapping_profile_candidates,  # pyright: ignore[reportPrivateUsage]
        train_start_rank_key,
    )
    from cipher_methods.fast_gpu.optimizer import StartStatus, StartSummary

    def _s(idx: int, status: StartStatus, obj: float, gsum: float) -> StartSummary:
        return StartSummary(
            idx, status, 10, 0, obj, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, gsum
        )

    # Separated winner + N <= top_k -> zero candidates need profiling.
    sep = [_s(0, "capped", -100.0, 0.0), _s(1, "capped", -120.0, 0.05)]
    cands_sep, _ = _overlapping_profile_candidates(sep, glyphs=100, top_k=10)
    assert cands_sep == []

    # Overlapping winner band: start 0 [-115, -100] overlaps start 1 [-105, -105].
    ov = [
        _s(0, "capped", -100.0, 0.15),
        _s(1, "stationary", -105.0, 0.0),
        _s(2, "capped", -200.0, 0.1),
    ]
    cands_ov, _ = _overlapping_profile_candidates(ov, glyphs=100, top_k=10)
    assert cands_ov == [0]
    # Unresolved lower-bound fallback ranks start 1 (-105) above start 0 (-115).
    assert train_start_rank_key(ov[1], glyphs=100, use_lower_bound=True) < train_start_rank_key(
        ov[0], glyphs=100, use_lower_bound=True
    )
    # Exact tie breaks by stationarity first, then start index.
    tie_a = _s(0, "capped", -50.0, 0.0)
    tie_b = _s(1, "stationary", -50.0, 0.0)
    assert train_start_rank_key(tie_b) < train_start_rank_key(tie_a)


def test_a_longer_search_begins_with_the_starts_of_a_shorter_one() -> None:
    few = generate_starts(12, 6, 100, seed=11, kind="dirichlet")
    many = generate_starts(12, 6, 1000, seed=11, kind="dirichlet")
    assert torch.equal(few, many[:100])
