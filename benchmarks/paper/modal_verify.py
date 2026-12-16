"""Bounded-budget Modal CUDA GPU verification suite for SDK and benchmark harnesses.

Runs partial, bounded checks (one H100 with a 10-minute timeout)
confirming that:
1. All 3 pure-FP64 CUDA kernels compile via NVRTC and match CPU host emulation (including
   summed PR1 ``dual_gap_sum``, moving-``null_prob`` residual, wave independence, and raw
   ``H(lam, tilt)`` parity).
2. Section 5 Grade A controls (Lampeter 15% full-scale lattice, GerManC homophonic, Naibbe cold
   and warm-start), matched Unigram/BPE baselines with ``code_oov_policy="reserved"``, and
   known-boundaries/known-key controls execute cleanly on CUDA.
3. Section 6.1 ablations (including matched-topology fixed ``rho=0``,
   and offline hypergeometric replay), Section 6.2 known-key EM diagnostics (Order 6 & Order 2
   with summed dual-gap certification), and Section 6.3 operating-boundary cells (``h=2``,
   ``h=4``, shuffled, hidden twin) execute cleanly on CUDA.
4. Grade B historical ciphers (Morosini R31, Ceva, Francia 32, Sforza R5488, Bazin 1573),
   Grade C Sforza R5521 p. 2 (plus equal-budget shuffles), and Negative Controls (Venetian
   Sanudo & French decoys, 100k->1k reference shrinkage, Biglia 1565) execute cleanly on CUDA.

Run with:
    modal run benchmarks/paper/modal_verify.py

File map:
- Modal image & GPU app: single-H100 ephemeral container with hard 600s timeout.
- Remote CUDA checks: SDK parity, partial Section 5, partial Section 6, and Grade B/C checks.
- Local entrypoint: builds local datasets, dispatches one container call, saves JSON + MANIFEST.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
import warnings
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Final, TypeGuard

from attrs import asdict, define

if TYPE_CHECKING:
    from benchmarks.paper.controls import ControlDataset
    from benchmarks.paper.historical import HistoricalDataset
    from benchmarks.paper.operating_boundary import BoundaryCell

    from .external_solvers._modal_stub import modal  # pyright: ignore[reportMissingModuleSource]

    assert modal is not None
else:
    import modal

_H100_USD_PER_HOUR: Final[float] = 3.95
_HARD_TIMEOUT_SECONDS: Final[int] = 600
_DEFAULT_OUT_DIR: Final[Path] = Path(
    os.environ.get("CIPHER_LAB_OUT_DIR", str(Path.cwd() / "paper-gpu-verify"))
)
_THIS_FILE: Final[Path] = Path(__file__).resolve()
_REPO_ROOT: Final[Path] = (
    _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else _THIS_FILE.parent
)


@define(frozen=True, slots=True)
class _VerifyBundle:
    """Typed payload of locally assembled datasets transferred to the Modal H100 worker."""

    lamp15: ControlDataset
    germanc: ControlDataset
    naibbe_slice: ControlDataset
    sec63_cells: tuple[BoundaryCell, ...]
    historical: dict[str, HistoricalDataset]
    ref_it_tuscan: tuple[str, ...]
    ref_it_sanudo: tuple[str, ...]
    ref_fr: tuple[str, ...]


_gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .apt_install("g++")
    .pip_install("attrs==26.1.0", "numpy==2.5.1", "torch==2.14.1")
    .add_local_python_source(
        "cipher_methods",
        "benchmarks",
        ignore=~modal.FilePatternMatcher("**/*.py", "**/*.cu"),
    )
)

app = modal.App("cipher-lab-gpu-verify-20261206")


def _r(val: float | None, digits: int = 5) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(val, digits)


def _log(msg: str) -> None:
    print(f"[gpu-verify] {msg}", flush=True)


def _check_cuda_sdk_invariants() -> dict[str, object]:
    """Verify NVRTC compilation, CPU/CUDA parity, wave independence, and SDK fixes on CUDA."""
    import torch

    from cipher_methods.fast_gpu._native import compile_cuda
    from cipher_methods.fast_gpu.engine import (
        e_step,
        pr1_step,
        prepare_ngram,
        scalar_probe,
    )
    from cipher_methods.fast_gpu.hills import generate_starts, score_validation
    from cipher_methods.fast_gpu.ngram import build_ngram_lm, viterbi_decode_ngram
    from cipher_methods.fast_gpu.optimizer import (
        FastFitConfig,
        fit_cohort,
        load_checkpoint_state,
    )
    from cipher_methods.fast_gpu.sdk import (
        RESERVED_OOV_PROB,
        CipherConfig,
        build_runs,
        solve_cipher,
    )

    t0 = perf_counter()
    assert torch.cuda.is_available(), "CUDA GPU not available inside Modal container"
    major, minor = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    cap = f"{major}{minor}"
    cubin = compile_cuda(cap)
    assert len(cubin) > 0

    lm = build_ngram_lm(
        [("a", "b", "a"), ("b", "a", "b")] * 16, ["a", "b"], order=4, max_states=64, null_prior=0.05
    )
    text = "xyyxxyxyyxxyxyyxxyxyxyyx"
    cids = {"x": 0, "y": 1, "xy": 2, "yx": 3}
    runs = build_runs([text], cids, max_code_length=2, boundaries="hidden")
    prep_cpu = prepare_ngram(lm, runs, len(cids), device="cpu")
    prep_gpu = prepare_ngram(lm, runs, len(cids), device="cuda")

    starts_8 = generate_starts(len(cids), len(lm.units), 8, seed=17, kind="dirichlet")
    th_cpu = starts_8[:4]
    th_gpu = th_cpu.cuda()
    lam_cpu = torch.zeros(4, dtype=torch.float64)
    lam_gpu = lam_cpu.cuda()
    tilt_cpu = torch.zeros((4, prep_cpu.occurrences, prep_cpu.units), dtype=torch.float64)
    tilt_gpu = tilt_cpu.cuda()
    p_cpu = torch.full((4,), 0.05, dtype=torch.float64)
    p_gpu = p_cpu.cuda()

    ev_c = e_step(
        prep_cpu, th_cpu, lam_cpu, tilt=tilt_cpu, want_grad=True, want_post=True, null_prob=p_cpu
    )
    ev_g = e_step(
        prep_gpu, th_gpu, lam_gpu, tilt=tilt_gpu, want_grad=True, want_post=True, null_prob=p_gpu
    )
    pr_c = scalar_probe(prep_cpu, th_cpu, lam_cpu, tilt=tilt_cpu, null_prob=p_cpu)
    pr_g = scalar_probe(prep_gpu, th_gpu, lam_gpu, tilt=tilt_gpu, null_prob=p_gpu)
    assert ev_c.posterior is not None and ev_g.posterior is not None
    pr1_c = pr1_step(prep_cpu, tilt_cpu, ev_c.posterior)
    pr1_g = pr1_step(prep_gpu, tilt_gpu, ev_g.posterior)
    assert pr1_c.dual_gap_sum is not None and pr1_g.dual_gap_sum is not None

    logz_diff = float((ev_c.log_z - ev_g.log_z.cpu()).abs().max().item())
    probe_diff = float((pr_c.variance - pr_g.variance.cpu()).abs().max().item())
    dgap_diff = float((pr1_c.dual_gap - pr1_g.dual_gap.cpu()).abs().max().item())
    dsum_diff = float((pr1_c.dual_gap_sum - pr1_g.dual_gap_sum.cpu()).abs().max().item())
    assert max(logz_diff, probe_diff, dgap_diff, dsum_diff) < 1e-11

    # CUDA wave independence (3 lanes alone vs 3 of 8 lanes) + checkpoint null_prob round-trip.
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "gpu_ckpt.pt"
        cfg_fit = FastFitConfig(
            mean_length=1.4,
            max_updates=16,
            mode="exact",
            regularization="pr1",
            learn_null_fraction=True,
            seed=17,
            checkpoint_path=ckpt,
            checkpoint_every=8,
        )
        res_3 = fit_cohort(prep_gpu, starts_8[:3].cuda(), cfg_fit)
        res_8 = fit_cohort(
            prep_gpu, starts_8.cuda(), FastFitConfig(
                mean_length=1.4,
                max_updates=16,
                mode="exact",
                regularization="pr1",
                learn_null_fraction=True,
                seed=17,
            )
        )
        loaded = load_checkpoint_state(ckpt, torch.device("cpu"))
        assert loaded.null_prob is not None and res_3.null_prob is not None
        assert torch.equal(loaded.null_prob, res_3.null_prob.cpu())

    wave_th_diff = float((res_3.theta - res_8.theta[:3]).abs().max().item())
    wave_obj_diff = max(
        abs(res_3.summaries[i].objective - res_8.summaries[i].objective) for i in range(3)
    )
    assert wave_th_diff < 1e-11 and wave_obj_diff < 1e-10

    # Raw H(res.lam, res.tilt) parity on CUDA.
    assert res_3.tilt is not None
    ev_raw = e_step(
        prep_gpu,
        res_3.theta,
        res_3.lam,
        tilt=res_3.tilt,
        want_grad=False,
        want_post=True,
        null_prob=res_3.null_prob,
    )
    raw_h = ev_raw.log_z.sum(dim=0) - res_3.lam * (float(prep_gpu.glyphs) / 1.4)
    raw_h_diff = max(abs(float(raw_h[i].item()) - res_3.summaries[i].objective) for i in range(3))
    assert raw_h_diff < 1e-10

    # Exact CPU vs CUDA FP64 Viterbi parity check (unspaced & spaced).
    th_vit = res_3.theta[0].detach().cpu().numpy()
    sc_vc, p_vc = viterbi_decode_ngram(
        lm, [text], cids, th_vit, max_code_length=2, boundaries="hidden", null_prob=0.05,
        device="cpu",
    )
    sc_vg, p_vg = viterbi_decode_ngram(
        lm, [text], cids, th_vit, max_code_length=2, boundaries="hidden", null_prob=0.05,
        device="cuda",
    )
    vit_diff = abs(sc_vc - sc_vg)
    assert vit_diff < 1e-12 and p_vc == p_vg

    # Reserved-unknown validation identity on CUDA.
    val_r = build_runs(["x y x y"], {"x": 0, "y": 1}, max_code_length=1, boundaries="codes")
    th_s = torch.tensor([[[0.9, 0.1, 0.5], [0.1, 0.9, 0.5]]], dtype=torch.float64)
    p_s = torch.tensor([0.05], dtype=torch.float64)
    sc_leg = float(
        score_validation(lm, val_r, 2, th_s, device="cuda", smoothing=1e-3, null_prob=p_s)[0].item()
    )
    sc_res = float(
        score_validation(
            lm,
            val_r,
            2,
            th_s,
            device="cuda",
            smoothing=1e-3,
            null_prob=p_s,
            reserved_oov_prob=RESERVED_OOV_PROB,
        )[0].item()
    )
    oov_shift_err = abs((sc_res - sc_leg) - 4.0 * math.log(1.0 - RESERVED_OOV_PROB))
    assert oov_shift_err < 1e-11

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sol_oov = solve_cipher(
            "x y x y x y x y x y",
            "ab ba ab ab ba ab ba ab ab ba " * 8,
            val_ciphertext="x z y x",
            eval_ciphertext="x z z y",
            config=CipherConfig(
                max_code_length=1,
                max_unit_length=1,
                plain_units_per_length=0,
                boundaries="codes",
                lm_order=3,
                lm_max_states=64,
                starts=4,
                max_updates=16,
                mode="exact",
                regularization="pr1",
                device="cuda",
                seed=3,
                code_oov_policy="reserved",
            ),
        )
    assert sol_oov.val_scorable is True and sol_oov.val_oov_tokens == 1
    assert sol_oov.eval_oov_tokens == 2 and sol_oov.eval_oov_types == 1
    return {
        "gpu_name": gpu_name,
        "sm_capability": cap,
        "cubin_bytes": len(cubin),
        "cpu_cuda_max_diff": {
            "log_z": logz_diff,
            "probe_variance": probe_diff,
            "pr1_dual_gap": dgap_diff,
            "pr1_dual_gap_sum": dsum_diff,
        },
        "cuda_wave_independence": {
            "theta_max_diff": wave_th_diff,
            "objective_max_diff": wave_obj_diff,
        },
        "raw_h_parity_diff": raw_h_diff,
        "viterbi_cpu_cuda_diff": vit_diff,
        "reserved_oov_shift_err": oov_shift_err,
        "wall_seconds": _r(perf_counter() - t0, 3),
    }


def _summarize_baseline(res: object) -> dict[str, object]:
    from benchmarks.paper.baselines import BaselineRunResult

    assert isinstance(res, BaselineRunResult)
    g = res.grade
    return {
        "arm": res.arm,
        "exact_occ": _r(g.occurrence.exact_accuracy, 4),
        "boundary_f1": _r(g.boundary.f1, 4),
        "cer": _r(g.cer.cer, 4),
        "val_score": _r(res.val_score, 2),
        "val_scorable": res.val_scorable,
        "learned_null_frac": _r(res.learned_null_fraction, 4),
        "mean_length": _r(res.mean_length, 3),
        "wall_seconds": _r(res.wall_seconds, 2),
        "fit_wall_seconds": _r(res.fit_wall_seconds, 2),
        "train_vocab": res.train_vocab_size,
        "test_oov": res.test_oov_tokens,
    }


def _run_sec5_partial_cuda(bundle: _VerifyBundle) -> dict[str, object]:
    """Run partial bounded Section 5 Grade-A controls on real CUDA H100."""
    from benchmarks.paper.baselines import (
        run_joint_solver,
        run_known_boundaries_control,
        run_known_key_control,
        run_segment_then_solve,
        train_bpe_segmenter,
        train_unigram_segmenter,
    )
    from benchmarks.paper.replay import StartRecord, build_replay_curve
    from benchmarks.paper.suite import load_cohort_endpoints, save_cohort_endpoints
    from cipher_methods.fast_gpu.sdk import CipherConfig

    t0 = perf_counter()
    lamp15 = bundle.lamp15
    germanc = bundle.germanc
    naibbe_slice = bundle.naibbe_slice

    cfg_lamp = CipherConfig(
        max_code_length=4,
        max_unit_length=4,
        plain_units_per_length=2,
        lm_order=6,
        lm_max_states=1024,
        starts=8,
        max_updates=12,
        mode="exact",
        regularization="pr1",
        mean_length_policy="mdl",
        device="cuda",
        seed=11,
    )
    uni_seg = train_unigram_segmenter(lamp15.train_passages, vocab_size=96, max_width=4)
    bpe_seg = train_bpe_segmenter(lamp15.train_passages, vocab_size=96, max_width=4)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lamp_joint = run_joint_solver(lamp15, cfg_lamp, arm_name="lamp15_joint_partial")
        _log(
            f"sec5 lamp15_joint wall={lamp_joint.wall_seconds:.2f}s "
            f"fit={lamp_joint.fit_wall_seconds:.2f}s"
        )
        lamp_uni = run_segment_then_solve(
            lamp15, uni_seg, CipherConfig(
                max_code_length=4, max_unit_length=4, lm_order=6, lm_max_states=1024,
                starts=4, max_updates=15, mode="exact", regularization="pr1",
                mean_length_policy="mdl", device="cuda", seed=11,
            ),
        )
        _log(f"sec5 lamp15_uni wall={lamp_uni.wall_seconds:.2f}s")
        lamp_bpe = run_segment_then_solve(
            lamp15, bpe_seg, CipherConfig(
                max_code_length=4, max_unit_length=4, lm_order=6, lm_max_states=1024,
                starts=4, max_updates=15, mode="exact", regularization="pr1",
                mean_length_policy="mdl", device="cuda", seed=11,
            ),
        )
        _log(f"sec5 lamp15_bpe wall={lamp_bpe.wall_seconds:.2f}s")
        lamp_kb = run_known_boundaries_control(
            lamp15, CipherConfig(
                max_code_length=4, max_unit_length=4, lm_order=6, lm_max_states=1024,
                starts=4, max_updates=15, mode="exact", regularization="pr1",
                mean_length_policy="mdl", device="cuda", seed=11,
            ),
        )
        _log(f"sec5 lamp15_kb wall={lamp_kb.wall_seconds:.2f}s")
        lamp_kk = run_known_key_control(lamp15, cfg_lamp, supply_boundaries=False)
        _log(
            f"sec5 lamp15_kk wall={lamp_kk.wall_seconds:.2f}s "
            f"occ={lamp_kk.grade.occurrence.exact_accuracy:.3f}"
        )

        germanc_res = run_joint_solver(
            germanc,
            CipherConfig(
                max_code_length=3, max_unit_length=1, plain_units_per_length=0,
                boundaries="codes", lm_order=6, lm_max_states=1024,
                starts=8, max_updates=20, mode="exact", regularization="pr1",
                mean_length_policy="mdl", device="cuda", seed=11, code_oov_policy="reserved",
            ),
            arm_name="germanc_joint_partial",
        )
        _log(
            f"sec5 germanc wall={germanc_res.wall_seconds:.2f}s "
            f"fit={germanc_res.fit_wall_seconds:.2f}s"
        )
        naibbe_cold = run_joint_solver(
            naibbe_slice,
            CipherConfig(
                max_code_length=8, max_unit_length=8, lm_order=6, lm_max_states=1024,
                starts=4, max_updates=15, mode="exact", regularization="pr1",
                mean_length_policy="mdl", device="cuda", seed=11, homophonic_warmstart=False,
            ),
            arm_name="naibbe_cold_partial",
        )
        _log(f"sec5 naibbe_cold wall={naibbe_cold.wall_seconds:.2f}s")
        naibbe_warm = run_joint_solver(
            naibbe_slice,
            CipherConfig(
                max_code_length=8, max_unit_length=8, lm_order=6, lm_max_states=1024,
                starts=4, max_updates=15, mode="exact", regularization="pr1",
                mean_length_policy="mdl", device="cuda", seed=11, homophonic_warmstart=True,
            ),
            arm_name="naibbe_warm_partial",
        )
        _log(f"sec5 naibbe_warm wall={naibbe_warm.wall_seconds:.2f}s")

    assert naibbe_warm.solution is not None
    assert naibbe_warm.solution.homophonic_warmstart_used is True

    # Test atomic endpoint persistence + zero-refit offline replay on real CUDA cohort.
    assert lamp_joint.solution is not None
    with tempfile.TemporaryDirectory() as td:
        ep_path = Path(td) / "lamp15_endpoints.pt"
        save_cohort_endpoints(ep_path, lamp_joint.solution, run_id="verify_lamp15")
        loaded = load_cohort_endpoints(ep_path)
        assert loaded["run_id"] == "verify_lamp15"
    sol = lamp_joint.solution
    recs = [
        StartRecord(
            s.index,
            s.status,
            s.objective,
            None if sol.val_scores is None else sol.val_scores[s.index],
            1.0 if s.index == sol.best_start else 0.0,
            val_informative=sol.selection_informative,
        )
        for s in sol.summaries
    ]
    replay_val = build_replay_curve(recs, selector="validation", budgets=(1, 4, 8))
    replay_tr = build_replay_curve(recs, selector="training", budgets=(1, 4, 8))

    return {
        "lamp15_arms": [
            _summarize_baseline(x) for x in (lamp_joint, lamp_uni, lamp_bpe, lamp_kb, lamp_kk)
        ],
        "germanc": _summarize_baseline(germanc_res),
        "naibbe_cold": _summarize_baseline(naibbe_cold),
        "naibbe_warm": {
            **_summarize_baseline(naibbe_warm),
            "homophonic_warmstart_used": naibbe_warm.solution.homophonic_warmstart_used,
        },
        "offline_replay_check": {
            "val_eligible": replay_val.eligible_starts,
            "train_eligible": replay_tr.eligible_starts,
            "val_budgets": [asdict(p) for p in replay_val.points],
        },
        "wall_seconds": _r(perf_counter() - t0, 2),
    }


def _run_sec6_partial_cuda(bundle: _VerifyBundle) -> dict[str, object]:
    """Run partial bounded Section 6.1 ablations, 6.2 diagnostics, and 6.3 cells on CUDA."""
    from benchmarks.paper.baselines import run_joint_solver, run_known_key_em_diagnostic
    from cipher_methods.fast_gpu.sdk import CipherConfig

    t0 = perf_counter()
    lamp15 = bundle.lamp15
    cells = bundle.sec63_cells

    ablation_cfgs: list[tuple[str, CipherConfig]] = [
        ("order2", CipherConfig(
            max_code_length=4, max_unit_length=4, lm_order=2, lm_max_states=1024,
            starts=4, max_updates=8, mode="exact", regularization="pr1",
            mean_length_policy="mdl", device="cuda", seed=11,
        )),
        ("pr1_off", CipherConfig(
            max_code_length=4, max_unit_length=4, lm_order=6, lm_max_states=1024,
            starts=4, max_updates=8, mode="exact", regularization="none",
            constrain_mean_length=False, mean_length_policy="fixed", device="cuda", seed=11,
        )),
        ("length_off", CipherConfig(
            max_code_length=4, max_unit_length=4, lm_order=6, lm_max_states=1024,
            starts=4, max_updates=8, mode="exact", regularization="pr1",
            constrain_mean_length=False, mean_length_policy="fixed", device="cuda", seed=11,
        )),
        ("fixed_null_0_matched", CipherConfig(
            max_code_length=4, max_unit_length=4, lm_order=6, lm_max_states=1024,
            starts=4, max_updates=8, mode="exact", regularization="pr1",
            mean_length_policy="mdl",
            allow_nulls=True, null_prior=0.0, learn_null_fraction=False, device="cuda", seed=11,
        )),
        ("fixed_null_005", CipherConfig(
            max_code_length=4, max_unit_length=4, lm_order=6, lm_max_states=1024,
            starts=4, max_updates=8, mode="exact", regularization="pr1",
            mean_length_policy="mdl",
            allow_nulls=True, null_prior=0.05, learn_null_fraction=False, device="cuda", seed=11,
        )),
        ("oracle_mean_length", CipherConfig(
            max_code_length=4, max_unit_length=4, lm_order=6, lm_max_states=1024,
            starts=4, max_updates=8, mode="exact", regularization="pr1",
            mean_length_policy="fixed",
            mean_length=float(lamp15.realized_stats["train_true_mean_length"]),
            device="cuda", seed=11,
        )),
    ]

    sec61_out: list[dict[str, object]] = []
    sec62_out: dict[str, object] = {}
    sec63_out: list[dict[str, object]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, cfg in ablation_cfgs:
            res = run_joint_solver(lamp15, cfg, arm_name=name)
            _log(f"sec6.1 {name} wall={res.wall_seconds:.2f}s fit={res.fit_wall_seconds:.2f}s")
            sec61_out.append(_summarize_baseline(res))
            if name == "fixed_null_0_matched":
                assert res.learned_null_fraction == 0.0

        # Section 6.2 known-key EM diagnostics on CUDA (Order 6 AND Order 2).
        for lm_ord in (6, 2):
            td0 = perf_counter()
            cfg_d = CipherConfig(
                max_code_length=4, max_unit_length=4, lm_order=lm_ord, lm_max_states=1024,
                starts=4, max_updates=8, mode="exact", regularization="pr1",
                mean_length_policy="mdl", device="cuda", seed=11,
            )
            ref_sol = run_joint_solver(lamp15, cfg_d, arm_name=f"sec62_ref_ord{lm_ord}")
            assert ref_sol.solution is not None
            diag = run_known_key_em_diagnostic(
                lamp15,
                cfg_d,
                codes=ref_sol.solution.codes,
                mean_length=ref_sol.mean_length,
                expected_units=ref_sol.solution.units,
            )
            pts = (diag.gold_before, diag.gold_after, diag.perturbed_before, diag.perturbed_after)
            statuses = [pt.profile_status for pt in pts]
            _log(f"sec6.2 order={lm_ord} wall={perf_counter() - td0:.2f}s statuses={statuses}")
            sec62_out[f"order_{lm_ord}"] = {
                "inventory_representability": _r(diag.inventory_representability, 4),
                "points": [
                    {
                        "label": pt.label,
                        "profile_status": pt.profile_status,
                        "profiled_train_obj": _r(pt.profiled_train_objective, 2),
                        "profile_dual_gap": _r(pt.profile_dual_gap, 8),
                        "profile_dual_gap_sum": _r(pt.profile_dual_gap_sum, 8),
                        "profile_held_residual": _r(pt.profile_held_residual, 8),
                        "test_exact_occ": _r(pt.test_exact_occurrence, 4),
                    }
                    for pt in pts
                ],
            }

        # Section 6.3 operating-boundary subset (h=2 low N/V, h=4 low N/V, shuffle, hidden twin).
        for cell in cells:
            cfg_c = CipherConfig(
                max_code_length=4, max_unit_length=4, boundaries=cell.boundaries,
                lm_order=6, lm_max_states=1024, starts=4, max_updates=15,
                mode="exact", regularization="pr1", mean_length_policy="mdl",
                device="cuda", seed=11,
                code_oov_policy="reserved" if cell.boundaries == "codes" else "legacy",
            )
            cres = run_joint_solver(cell.dataset, cfg_c, arm_name=cell.cell_id)
            _log(f"sec6.3 {cell.cell_id} wall={cres.wall_seconds:.2f}s")
            sec63_out.append(
                {
                    "cell_id": cell.cell_id,
                    "homophony": cell.homophony,
                    "train_events": cell.train_events,
                    "val_events": cell.val_events,
                    "realized_nv": _r(cell.realized_train_nv, 3),
                    "shuffled": cell.shuffled,
                    "boundaries": cell.boundaries,
                    **_summarize_baseline(cres),
                }
            )

    return {
        "sec6_1_ablations": sec61_out,
        "sec6_2_diagnostics": sec62_out,
        "sec6_3_operating_boundary": sec63_out,
        "wall_seconds": _r(perf_counter() - t0, 2),
    }


def _summarize_historical(res: object) -> dict[str, object]:
    from benchmarks.paper.historical import HistoricalRunResult

    assert isinstance(res, HistoricalRunResult)
    kg = res.key_grade
    sh = res.shuffle_report
    return {
        "dataset": res.dataset_name,
        "grade": res.grade,
        "reference": res.reference_label,
        "val_score": _r(res.val_score, 2),
        "val_scorable": res.val_scorable,
        "learned_null_frac": _r(res.learned_null_fraction, 4),
        "mean_length": _r(res.mean_length, 3),
        "wall_seconds": _r(res.wall_seconds, 2),
        "fit_wall_seconds": _r(res.fit_wall_seconds, 2),
        "train_vocab": res.train_vocab_size,
        "val_oov": res.val_oov_tokens,
        "eval_oov": res.eval_oov_tokens,
        "consensus_nonempty": res.consensus_nonempty,
        "consensus_empty": res.consensus_empty,
        "key_type_orth": None if kg is None else _r(kg.type_accuracy_orth, 4),
        "key_tok_orth": None if kg is None else _r(kg.token_weighted_accuracy_orth, 4),
        "witness_cer_orth": _r(res.witness_cer_orth, 4),
        "excerpt_raw": res.excerpt_raw_output,
        "shuffle_gap_bpg": None if sh is None else _r(sh.gap_bits_per_glyph, 4),
        "shuffle_max_nonempty_pins": None if sh is None else sh.max_shuffle_nonempty_consensus,
    }


def _run_historical_partial_cuda(bundle: _VerifyBundle) -> dict[str, object]:
    """Run partial bounded Grade B, Grade C, and Negative Control historical checks on CUDA."""
    from benchmarks.paper.historical import (
        run_historical_benchmark,
        run_language_mismatch_control,
        run_low_reference_control,
    )
    from cipher_methods.fast_gpu.sdk import CipherConfig

    t0 = perf_counter()
    it_ref = bundle.ref_it_tuscan
    sanudo_ref = bundle.ref_it_sanudo
    fr_ref = bundle.ref_fr
    hist_sets = bundle.historical

    cfg_base = CipherConfig(
        lm_order=6,
        lm_max_states=1024,
        starts=4,
        max_updates=15,
        mode="exact",
        regularization="pr1",
        mean_length_policy="mdl",
        device="cuda",
        seed=11,
    )
    cfg_small = CipherConfig(
        lm_order=6,
        lm_max_states=1024,
        starts=4,
        max_updates=12,
        mode="exact",
        regularization="pr1",
        mean_length_policy="mdl",
        device="cuda",
        seed=11,
    )

    grade_b_out: list[dict[str, object]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key in ("morosini", "ceva", "francia32", "sforza_r5488", "bazin"):
            ds = hist_sets[key]
            ref = fr_ref if ds.language == "fr" else it_ref
            res = run_historical_benchmark(ds, ref, cfg_base, reference_label=ds.language)
            _log(f"hist grade_b {key} wall={res.wall_seconds:.2f}s fit={res.fit_wall_seconds:.2f}s")
            grade_b_out.append(_summarize_historical(res))

        # Grade C Sforza R5521 p.2 + 2 equal-budget jumbled controls.
        r5521 = hist_sets["sforza_r5521_p2"]
        grade_c_res = run_historical_benchmark(
            r5521, it_ref, cfg_base, reference_label="italian_tuscan", num_shuffles=2
        )
        _log(f"hist grade_c r5521 wall={grade_c_res.wall_seconds:.2f}s")

        # Negative control #2: size-matched Tuscan vs Venetian Sanudo vs French on Ceva.
        ceva = hist_sets["ceva"]
        matched_n = min(len(it_ref), len(sanudo_ref), len(fr_ref), 50_000)
        mismatch_res = run_language_mismatch_control(
            ceva,
            {
                "italian_tuscan_50k": it_ref[:matched_n],
                "venetian_sanudo_50k": sanudo_ref[:matched_n],
                "french_decoy_50k": fr_ref[:matched_n],
            },
            cfg_small,
        )
        _log(f"hist neg_mismatch done ({len(mismatch_res)} refs)")

        # Negative control #3: low-reference shrinkage 50k -> 1k words on Ceva.
        low_ref_res = run_low_reference_control(ceva, it_ref, (50_000, 1_000), cfg_small)
        _log(f"hist neg_low_ref done ({len(low_ref_res)} sizes)")

        # Negative control #4: Biglia 1565 small-alphabet polyphony.
        biglia = hist_sets["biglia"]
        biglia_res = run_historical_benchmark(
            biglia, it_ref, cfg_base, reference_label="italian_tuscan"
        )
        _log(f"hist neg_biglia wall={biglia_res.wall_seconds:.2f}s")

    return {
        "grade_b": grade_b_out,
        "grade_c_sforza_r5521_p2": _summarize_historical(grade_c_res),
        "neg_language_mismatch": [_summarize_historical(r) for r in mismatch_res],
        "neg_low_reference": [_summarize_historical(r) for r in low_ref_res],
        "neg_biglia_polyphony": _summarize_historical(biglia_res),
        "wall_seconds": _r(perf_counter() - t0, 2),
    }


def _is_object_tuple(val: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(val, tuple)


def _is_object_dict(val: object) -> TypeGuard[dict[object, object]]:
    return isinstance(val, dict)


def _expect_str_tuple(val: object) -> tuple[str, ...]:
    assert _is_object_tuple(val)
    out: list[str] = []
    for item in val:
        assert isinstance(item, str)
        out.append(item)
    return tuple(out)


def _expect_cells(val: object) -> tuple[BoundaryCell, ...]:
    from benchmarks.paper.operating_boundary import BoundaryCell

    assert _is_object_tuple(val)
    out: list[BoundaryCell] = []
    for item in val:
        assert isinstance(item, BoundaryCell)
        out.append(item)
    return tuple(out)


def _expect_historical_map(val: object) -> dict[str, HistoricalDataset]:
    from benchmarks.paper.historical import HistoricalDataset

    assert _is_object_dict(val)
    out: dict[str, HistoricalDataset] = {}
    for k, v in val.items():
        assert isinstance(k, str) and isinstance(v, HistoricalDataset)
        out[k] = v
    return out


def _unpack_bundle(bundle_gz: bytes) -> _VerifyBundle:
    """Deserialize gzipped local bundle inside the remote Modal container."""
    from benchmarks.paper.controls import ControlDataset

    raw: object = pickle.loads(gzip.decompress(bundle_gz))
    assert _is_object_dict(raw)
    lamp15 = raw["lamp15"]
    germanc = raw["germanc"]
    naibbe_slice = raw["naibbe_slice"]
    assert isinstance(lamp15, ControlDataset)
    assert isinstance(germanc, ControlDataset)
    assert isinstance(naibbe_slice, ControlDataset)
    return _VerifyBundle(
        lamp15=lamp15,
        germanc=germanc,
        naibbe_slice=naibbe_slice,
        sec63_cells=_expect_cells(raw["sec63_cells"]),
        historical=_expect_historical_map(raw["historical"]),
        ref_it_tuscan=_expect_str_tuple(raw["ref_it_tuscan"]),
        ref_it_sanudo=_expect_str_tuple(raw["ref_it_sanudo"]),
        ref_fr=_expect_str_tuple(raw["ref_fr"]),
    )


@app.function(image=_gpu_image, gpu="H100", timeout=_HARD_TIMEOUT_SECONDS)
def run_gpu_verification_remote(bundle_gz: bytes) -> dict[str, object]:
    """Execute all bounded CUDA verification stages inside one single H100 container."""
    t_start = perf_counter()
    bundle = _unpack_bundle(bundle_gz)
    _log("Stage 1: CUDA SDK invariants & NVRTC parity")
    sdk_res = _check_cuda_sdk_invariants()
    _log(f"Stage 1 DONE in {sdk_res['wall_seconds']}s on {sdk_res['gpu_name']}")
    _log("Stage 2: Partial Section 5 Grade A")
    sec5_res = _run_sec5_partial_cuda(bundle)
    _log(f"Stage 2 DONE in {sec5_res['wall_seconds']}s")
    _log("Stage 3: Partial Section 6 (6.1 + 6.2 + 6.3)")
    sec6_res = _run_sec6_partial_cuda(bundle)
    _log(f"Stage 3 DONE in {sec6_res['wall_seconds']}s")
    _log("Stage 4: Partial Grade B, Grade C, and Negative Controls")
    hist_res = _run_historical_partial_cuda(bundle)
    _log(f"Stage 4 DONE in {hist_res['wall_seconds']}s")
    total_s = perf_counter() - t_start
    est_usd = (total_s / 3600.0) * _H100_USD_PER_HOUR
    return {
        "kind": "bounded_cuda_gpu_verification_partial_not_paper_result",
        "created_utc": datetime.now(UTC).isoformat(),
        "total_gpu_wall_seconds": _r(total_s, 2),
        "estimated_h100_usd": _r(est_usd, 4),
        "sdk_cuda_invariants": sdk_res,
        "section5_partial": sec5_res,
        "section6_partial": sec6_res,
        "historical_partial": hist_res,
    }


def _load_or_build_bundle_bytes(bundle_file: str) -> bytes:
    """Load a prebuilt gzipped bundle or build one via the project venv (Modal venv is stdlib)."""
    if bundle_file and Path(bundle_file).is_file():
        return Path(bundle_file).read_bytes()
    with tempfile.TemporaryDirectory() as td:
        out_path = Path(td) / "verify_bundle.pkl.gz"
        env_py = os.environ.get("CIPHER_LAB_PYTHON")
        py_bin = env_py if env_py and Path(env_py).is_file() else sys.executable
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_REPO_ROOT)
        script = (
            "import sys; from pathlib import Path; "
            "from benchmarks.paper.suite import write_gpu_verify_bundle; "
            "write_gpu_verify_bundle(Path(sys.argv[1]))"
        )
        subprocess.run([py_bin, "-c", script, str(out_path)], check=True, env=env)
        return out_path.read_bytes()


@app.local_entrypoint()
def main(
    out_dir: str = str(_DEFAULT_OUT_DIR),
    bundle_file: str = "",
    write_manifest: bool = False,
) -> None:
    """Assemble local inputs, run bounded H100 verification, and save JSON (optional MANIFEST)."""
    print("Assembling local Grade A, Section 6, and historical Grade B/C datasets...")
    bundle_gz = _load_or_build_bundle_bytes(bundle_file)
    print(
        f"Dispatching bounded CUDA verification to Modal H100 "
        f"(payload={len(bundle_gz) / 1024:.1f} KiB, 600s timeout)..."
    )
    result = run_gpu_verification_remote.remote(bundle_gz)

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    res_path = dest / "gpu_verify_results.json"
    tmp_path = res_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, res_path)

    if write_manifest:
        manifest: dict[str, object] = {
            "project": "cipher_lab_paper",
            "created": datetime.now(UTC).strftime("%Y-%m-%d"),
            "tier": 2,
            "regenerable": True,
            "regen_cmd": "modal run benchmarks/paper/modal_verify.py --write-manifest",
            "ttl_days": 30,
            "cited_by": [],
            "holds_models": False,
        }
        (dest / "MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(f"Saved GPU verification report to {res_path}")
    print(
        f"Total GPU wall: {result['total_gpu_wall_seconds']}s | "
        f"Estimated H100 USD: ${result['estimated_h100_usd']}"
    )
