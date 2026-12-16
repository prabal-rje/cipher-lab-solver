"""V2 char-trie + Wall 2 policy hashing, V1 H100 qualification, and V2 29-fit control checks.

Implements the frozen Rounds 1-5 verification protocol strictly on the v2 branch without
touching locked v1 artifacts:
- Canonical ``compute_v2_policy_hash`` over the full resolved ``CipherConfig`` (minus
  hardware knobs ``device`` and ``wave_size``) plus approved per-regime settings.
- ``run_v1_cuda_qualification``: asserts H100 CUDA, NVRTC compile, non-default stream
  cuBLAS execution, FP64 parity across saved/ring modes, tiled PR1, ALL Round 1-5
  regression fixtures, and realized C=512 order-6 throughput/VRAM benchmarks.
- ``run_v2_synthetic_qualification``: freezes and executes the 29-fit qualification
  manifest (2 tiny model-matched fits + 8 Giannone papal cells + 19 genuine shuffles)
  and evaluates the exact pre-registered PASS/FAIL criteria.

File map:
- Policy hashing & frozen v2 configs: ``V2RegimePolicy``, ``compute_v2_policy_hash``,
  ``default_v2_config``, ``default_v2_regime_policies``.
- V1 CUDA qualification & fixtures: ``run_v1_cuda_qualification``.
- V2 29-fit synthetic controls: ``V2Schedule``, ``build_v2_manifest``,
  ``run_v2_synthetic_qualification``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from time import perf_counter
from typing import Final, Literal, TypeGuard

import numpy as np
import torch
from attrs import asdict, define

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
    DEFAULT_CHAR_CONTEXTS,
    AtomicEscapeModel,
    CompiledReadingOperator,
    OrthoFoldMode,
    build_atomic_escape_model,
    build_char_trie_lm,
    build_v2_reading_inventory,
    compile_reading_operator,
    reading_inventory_hash,
)
from cipher_methods.fast_gpu.engine import Device
from cipher_methods.fast_gpu.sdk import CipherConfig, shuffle_ciphertext
from cipher_methods.fast_gpu.wall2_cohort import Wall2CohortConfig, analyze_wall2_hills
from cipher_methods.fast_gpu.wall2_model import (
    Wall2Params,
    build_wall2_runs,
    wall2_bruteforce_oracle,
    wall2_e_step,
    wall2_scalar_probe,
)
from cipher_methods.fast_gpu.wall2_optim import (
    wall2_box_kkt_certificate,
    wall2_measure_pr1_dual_gap,
    wall2_pr1_project,
    wall2_profiled_ray_derivative,
)

from .controls import ControlDataset
from .historical import HistoricalDataset
from .papal_controls import (
    GROUP_A_STYLE_CELL,
    PAPAL_STRESS_SUITE,
    PapalCellSpec,
    PapalPlantedCipher,
    evaluate_shuffle_control_bpg,
    generate_model_matched_control,
    generate_papal_stress_cipher,
    score_papal_control_fit,
)

# === Policy hashing and frozen v2 defaults ===

V2_MENU_PRESET_ID: Final[str] = "v2_menu_w2_120_w3_120_w4p_2_ww2pct"
V2_PAPAL_CELL_NAMES: Final[tuple[str, ...]] = (
    "base",
    "pe_0",
    "marks_1digit_10pairs",
    "double_marks",
    "random_nulls",
    "no_groups",
    "len_6k",
    "group_a_style",
)
V2_FLOOR_REQUIRED_CELLS: Final[frozenset[str]] = frozenset(
    ("base", "pe_0", "no_groups", "len_6k", "group_a_style")
)
V2_SHUFFLE_COUNT: Final[int] = 19
_F64 = np.float64


@define(frozen=True, slots=True)
class V2RegimePolicy:
    """Approved per-regime text preprocessing and reference selection policy."""

    regime: str
    reference_selector: str
    ortho_fold: OrthoFoldMode
    menu_preset: str = V2_MENU_PRESET_ID
    max_reference_words: int = 100_000


def default_v2_config(
    *,
    starts: int = 32,
    max_updates: int = 60,
    max_code_length: int = 4,
    max_unit_length: int = 4,
    ortho_fold: OrthoFoldMode = "latin_uv_ij",
    device: Literal["auto", "cpu", "cuda"] = "cuda",
    wave_size: int = 32,
    seed: int = 0,
) -> CipherConfig:
    """Construct the frozen v2 char-trie + Wall 2 configuration.

    Examples:
        >>> settings = default_v2_config(device="cpu")
        >>> settings.lm_topology, settings.lm_order, settings.char_contexts
        ('char_trie', 6, 512)
    """
    return CipherConfig(
        max_code_length=max_code_length,
        max_unit_length=max_unit_length,
        boundaries="hidden",
        lm_order=6,
        starts=starts,
        max_updates=max_updates,
        mode="exact",
        regularization="pr1",
        zero_face_escape=False,
        constrain_mean_length=False,
        mean_length=None,
        min_code_count=2,
        tolerance=1e-6,
        device=device,
        wave_size=wave_size,
        seed=seed,
        allow_nulls=True,
        null_prior=0.05,
        learn_null_fraction=True,
        max_null_fraction=0.5,
        mean_length_policy="mdl",
        start_kind="auto",
        mdl_length_scale=1.0,
        pr1_inner_steps=1,
        lm_topology="char_trie",
        char_contexts=DEFAULT_CHAR_CONTEXTS,
        boundary_marks="optional",
        escape_mode="on",
        ortho_fold=ortho_fold,
    )


def default_v2_regime_policies() -> tuple[V2RegimePolicy, ...]:
    """Return the frozen approved per-regime policies for Italian prose and English Lampeter.

    Examples:
        >>> default_v2_regime_policies()[0].ortho_fold
        'latin_uv_ij'
    """
    return (
        V2RegimePolicy(
            regime="italian_archival_and_papal",
            reference_selector="italian_tuscan_prose",
            ortho_fold="latin_uv_ij",
        ),
        V2RegimePolicy(
            regime="english_lampeter",
            reference_selector="english_lampeter",
            ortho_fold="none",
        ),
    )


def compute_v2_policy_hash(
    cfg: CipherConfig,
    regime_policies: Sequence[V2RegimePolicy] | None = None,
) -> str:
    """Hash the full resolved ``CipherConfig`` (minus hardware knobs) plus regime policies.

    Excludes ONLY ``device`` and ``wave_size`` so toggling any model, schedule, or null
    setting (for example ``learn_null_fraction``) strictly changes the returned SHA-256 hex.

    Examples:
        >>> from attrs import evolve as replace
        >>> c1 = default_v2_config(device="cpu", wave_size=4)
        >>> c2 = default_v2_config(device="cuda", wave_size=64)
        >>> compute_v2_policy_hash(c1) == compute_v2_policy_hash(c2)
        True
        >>> c3 = replace(c1, learn_null_fraction=False)
        >>> compute_v2_policy_hash(c1) != compute_v2_policy_hash(c3)
        True
    """
    cfg_dict = asdict(cfg)
    cfg_dict.pop("device", None)
    cfg_dict.pop("wave_size", None)
    policies = default_v2_regime_policies() if regime_policies is None else tuple(regime_policies)
    payload = {
        "schema": "cipher_lab_v2_policy_v1",
        "config": cfg_dict,
        "regimes": [asdict(p) for p in policies],
    }
    raw = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# === V1 CUDA qualification & Round 1-5 fixtures ===


def _max_ulp_tol(ref: np.ndarray) -> np.ndarray:
    return 16.0 * np.spacing(np.maximum(np.abs(ref), 1.0)) + 1e-12


def _check_allclose_ulp(name: str, got: np.ndarray, ref: np.ndarray) -> tuple[bool, float]:
    got_f = np.asarray(got, dtype=_F64)
    ref_f = np.asarray(ref, dtype=_F64)
    if got_f.shape != ref_f.shape:
        return False, math.inf
    mask_inf = np.isinf(ref_f)
    if not bool(np.array_equal(np.isinf(got_f), mask_inf)):
        return False, math.inf
    if mask_inf.any() and not bool(
        np.array_equal(np.sign(got_f[mask_inf]), np.sign(ref_f[mask_inf]))
    ):
        return False, math.inf
    fin = ~mask_inf
    if not fin.any():
        return True, 0.0
    if not bool(np.isfinite(got_f[fin]).all()):
        return False, math.inf
    diff = np.abs(got_f[fin] - ref_f[fin])
    ok = bool(np.all(diff <= _max_ulp_tol(ref_f[fin])))
    return ok, float(diff.max())


def _run_v1_parity_and_stream_checks(dev: torch.device) -> dict[str, object]:
    words = ["che", "per", "con", "non", "del", "della", "roma", "papa"] * 12
    lm = build_char_trie_lm(words, order=4, max_contexts=24, boundary_marks="optional")
    op = compile_reading_operator(lm, ["ch", "pe", "co", "no", "che", "per"], allow_nulls=True)
    passages = ["0123456789012345", "12340123987654"]
    codes = sorted(
        {c for p in passages for w in (1, 2) for i in range(len(p) - w + 1) if (c := p[i : i + w])}
    )
    c2i = {c: i for i, c in enumerate(codes)}
    esc = build_atomic_escape_model(passages)
    runs, n_occ, occ_codes = build_wall2_runs(passages, c2i, 2, esc)
    rng = np.random.default_rng(7)
    th0 = rng.dirichlet(np.ones(len(codes)), size=op.num_units).T
    th1 = rng.dirichlet(np.ones(len(codes)), size=op.num_units).T
    th1[0, :] = 0.0
    th1[:, :] /= np.maximum(th1.sum(axis=0, keepdims=True), 1e-300)
    w_init = np.where(op.is_multi_unit, 0.4, 1.0).astype(_F64)
    p0 = Wall2Params(th0, w_init, 0.45, 0.08, 0.12, 0.03)
    p1 = Wall2Params(th1, w_init, 0.25, 0.04, 0.09, 0.02)
    tilt_np = np.stack(
        [
            rng.uniform(-0.3, 0.3, size=(n_occ, op.num_units)),
            rng.uniform(-0.2, 0.2, size=(n_occ, op.num_units)),
        ]
    )
    cop = build_wall2_compact_operator(op, device=dev)
    batch = prepare_wall2_batch(runs, n_occ, device=dev)
    bp = Wall2BatchParams.from_list([p0, p1], device=dev, lam=0.05)
    tilt_t = torch.tensor(tilt_np, dtype=torch.float64, device=dev)
    code_off, code_occ = build_wall2_code_occ_csr(occ_codes, len(codes), dev)
    sigma_np = np.full(len(codes), 1.5, dtype=_F64)
    sigma_t = torch.tensor(sigma_np, dtype=torch.float64, device=dev)

    stream = torch.cuda.Stream(device=dev) if dev.type == "cuda" else None
    results: dict[str, object] = {"non_default_stream": stream is not None}
    for mode in ("saved", "ring"):
        tilt_out = torch.zeros_like(tilt_t)
        if stream is not None:
            with torch.cuda.stream(stream):
                ev_gpu = w2_tc_e_step(
                    cop, batch, bp, tilt=tilt_t, want_grad=True, want_post=False,
                    zero_face=True, save_beta_all=True, escape_mode="on", arrival_mode=mode,
                )
                post_tile = w2_tc_post_tile(
                    cop, batch, bp, ev_gpu, tilt=tilt_t, u_start=0, u_tile=5, zero_face=True
                )
                w2_pr1_project_tile(
                    cop, bp, code_off, code_occ, sigma_t, tilt_t, post_tile, tilt_out,
                    u_start=0, u_tile=5, glyphs=batch.total_glyphs,
                    zero_face=True, escape_mode="on",
                )
                pr_gpu = w2_tc_probe(cop, batch, bp, tilt=tilt_t, escape_mode="on")
            stream.synchronize()
        else:
            ev_gpu = w2_tc_e_step(
                cop, batch, bp, tilt=tilt_t, want_grad=True, want_post=False,
                zero_face=True, save_beta_all=True, escape_mode="on", arrival_mode=mode,
            )
            post_tile = w2_tc_post_tile(
                cop, batch, bp, ev_gpu, tilt=tilt_t, u_start=0, u_tile=5, zero_face=True
            )
            w2_pr1_project_tile(
                cop, bp, code_off, code_occ, sigma_t, tilt_t, post_tile, tilt_out,
                u_start=0, u_tile=5, glyphs=batch.total_glyphs,
                zero_face=True, escape_mode="on",
            )
            pr_gpu = w2_tc_probe(cop, batch, bp, tilt=tilt_t, escape_mode="on")

        ev_ref0 = wall2_e_step(op, runs, n_occ, p0, lam=0.05, tilt=tilt_np[0], zero_face_slots=True)
        ev_ref1 = wall2_e_step(op, runs, n_occ, p1, lam=0.05, tilt=tilt_np[1], zero_face_slots=True)
        pr_ref0 = wall2_scalar_probe(op, runs, p0, lam=0.05, tilt=tilt_np[0])
        ok_lz, err_lz = _check_allclose_ulp(
            f"{mode}_lz",
            ev_gpu.log_z.cpu().numpy(),
            np.stack([ev_ref0.log_z, ev_ref1.log_z], axis=1),
        )
        ok_cnt, err_cnt = _check_allclose_ulp(
            f"{mode}_cnt", ev_gpu.counts.cpu().numpy(), np.stack([ev_ref0.counts, ev_ref1.counts])
        )
        ok_pt, err_pt = _check_allclose_ulp(
            f"{mode}_post_tile",
            post_tile.cpu().numpy(),
            np.stack([ev_ref0.posterior[:, :5], ev_ref1.posterior[:, :5]]),
        )
        ref_proj0 = wall2_pr1_project(
            op, occ_codes, sigma_np, tilt_np[0], ev_ref0.posterior, p0,
            glyphs=batch.total_glyphs, zero_face_mode=True,
        ).next_tilt[:, :5]
        ok_pr1, err_pr1 = _check_allclose_ulp(
            f"{mode}_pr1", tilt_out[0, :, :5].cpu().numpy(), ref_proj0
        )
        ok_var, err_var = _check_allclose_ulp(
            f"{mode}_probe_var",
            np.array([float(pr_gpu.variance[0, 0].item())]),
            np.array([float(pr_ref0.variance[0])]),
        )
        results[f"parity_{mode}"] = {
            "passed": bool(ok_lz and ok_cnt and ok_pt and ok_pr1 and ok_var),
            "err_log_z": err_lz,
            "err_counts": err_cnt,
            "err_post_tile": err_pt,
            "err_pr1_tile": err_pr1,
            "err_probe_var": err_var,
        }
    return results


def _run_v1_round1_to_5_fixtures(dev: torch.device) -> dict[str, object]:
    lm = build_char_trie_lm(["aba", "bab"] * 10, order=2, max_contexts=8, boundary_marks="off")
    op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
    esc = build_atomic_escape_model(["x"])
    runs, n_occ, occ_codes = build_wall2_runs(["x"], {"x": 0}, 1, esc)
    cop = build_wall2_compact_operator(op, device=dev)
    batch = prepare_wall2_batch(runs, n_occ, device=dev)

    checks: dict[str, bool] = {}

    # 1. Subnormal null rescue (tilt=800 -> -801.3862943611199)
    th_n = np.zeros((1, op.num_units), dtype=_F64)
    th_n[0, op.null_unit] = 1.0
    p_800 = Wall2Params(th_n, np.ones(op.num_lexical_units), 0.0, 0.25, 0.25, 0.0)
    t_800 = np.zeros((1, n_occ, op.num_units), dtype=_F64)
    t_800[0, 0, op.null_unit] = 800.0
    ev_800 = w2_tc_e_step(
        cop, batch, Wall2BatchParams.from_list([p_800], device=dev),
        tilt=torch.tensor(t_800, dtype=torch.float64, device=dev),
        want_grad=True, escape_mode="off",
    )
    checks["tilt_800_exact"] = (
        abs(float(ev_800.log_z[0, 0].item()) - (-801.3862943611199)) < 1e-11
        and (0 in ev_800.rescued_starts)
    )

    # 2. Mixed competing mass 0.75 + subnormal null tilt=744
    th_mix = np.zeros((1, op.num_units), dtype=_F64)
    th_mix[0, 0] = 1.0
    th_mix[0, 1] = 1.0
    th_mix[0, op.null_unit] = 1.0
    p_744 = Wall2Params(th_mix, np.ones(op.num_lexical_units), 0.0, 0.25, 0.25, 0.0)
    t_744 = np.zeros((1, n_occ, op.num_units), dtype=_F64)
    t_744[0, 0, op.null_unit] = 744.0
    ev_744 = w2_tc_e_step(
        cop, batch, Wall2BatchParams.from_list([p_744], device=dev),
        tilt=torch.tensor(t_744, dtype=torch.float64, device=dev),
        want_grad=True, escape_mode="off",
    )
    checks["tilt_744_mixed_rescue"] = (
        abs(float(ev_744.log_z[0, 0].item()) - (-0.2876820724517809)) < 1e-11
        and (0 in ev_744.rescued_starts)
    )

    # 3. Extreme escape + subnormal r: s=nextafter(1,0), r=2^-1023, b(x)=0.5
    s_ext = float(np.nextafter(1.0, 0.0))
    r_ext = float(2.0**-1023)
    esc_half = AtomicEscapeModel(
        probs={"x": 0.5, "y": 0.5 - 1e-9}, oov_prob=1e-9, alpha=1e-9, train_glyphs=2
    )
    runs_h, n_occ_h, _ = build_wall2_runs(["x"], {"x": 0}, 1, esc_half)
    batch_h = prepare_wall2_batch(runs_h, n_occ_h, device=dev)
    p_ext = Wall2Params(th_n, np.ones(op.num_lexical_units), 0.0, r_ext, r_ext, s_ext)
    ev_ext = w2_tc_e_step(
        cop, batch_h, Wall2BatchParams.from_list([p_ext], device=dev),
        want_grad=True, escape_mode="on",
    )
    checks["extreme_s_r_rescue"] = (
        abs(float(ev_ext.log_z[0, 0].item()) - (-0.6931471805599454)) < 1e-11
        and (0 in ev_ext.rescued_starts)
    )

    # 4. Oracle + exact KKT & structural complementarity checks (CPU exact math)
    ora = wall2_bruteforce_oracle(op, runs[0], n_occ, p_800, tilt=t_800[0], escape_mode="off")
    checks["oracle_tilt_800"] = abs(ora.log_z - (-801.3862943611199)) < 1e-11
    th_ray = np.zeros((1, op.num_units), dtype=_F64)
    th_ray[0, 0] = 1.0
    th_ray[0, 1] = 1.0
    th_ray[0, op.null_unit] = 1.0
    p_ray = Wall2Params(th_ray, np.ones(op.num_lexical_units), 0.0, 0.0, 0.0, 0.2)
    ray_val, _ = wall2_profiled_ray_derivative(
        op,
        runs_h,
        n_occ_h,
        occ_codes,
        np.array([0.0], dtype=_F64),
        p_ray,
        np.zeros((n_occ_h, op.num_units), dtype=_F64),
        d_r0=1.0,
        d_r1=1.0,
        escape_mode="on",
    )
    checks["null_ray_exact_zero"] = abs(ray_val) < 1e-12

    # 5. Rounded tie / unsaturated singleton must NEVER certify
    p_sgl = Wall2Params(th_n, np.ones(op.num_lexical_units), 0.0, 0.5, 0.5, 0.0)
    t_sgl = np.zeros((n_occ, op.num_units), dtype=_F64)
    t_sgl[0, op.null_unit] = 0.5  # strictly < sigma=1.0!
    ev_sgl = wall2_e_step(
        op, runs, n_occ, p_sgl, tilt=t_sgl, zero_face_slots=True, escape_mode="off"
    )
    rep_sgl = wall2_measure_pr1_dual_gap(
        op,
        occ_codes,
        np.array([1.0], dtype=_F64),
        t_sgl,
        ev_sgl.posterior,
        p_sgl,
        glyphs=1,
        occ_unit_reachable=np.ones((n_occ, op.num_units), dtype=np.bool_),
    )
    cert_sgl = wall2_box_kkt_certificate(
        op, ev_sgl, p_sgl, glyphs=1, escape_mode="off",
        dual_gap_sum=rep_sgl.dual_gap_sum,
        dual_feasible=rep_sgl.dual_feasible,
        pr1_structurally_exact=rep_sgl.structurally_exact,
    )
    checks["unsaturated_singleton_uncertified"] = (
        (not rep_sgl.structurally_exact) and cert_sgl.certificate_scope == "uncertified"
    )
    return {"passed": all(checks.values()), "checks": checks}


def _time_one_v1_inventory(
    dev: torch.device,
    op_i: CompiledReadingOperator,
    batch: object,
    num_codes: int,
) -> dict[str, object]:
    from cipher_methods.fast_gpu._wall2_tc import Wall2BatchData

    assert isinstance(batch, Wall2BatchData)
    cop_i = build_wall2_compact_operator(op_i, device=dev)
    b_sz = 16
    bp_i = Wall2BatchParams.from_list(
        [Wall2Params.uniform(op_i, num_codes) for _ in range(b_sz)], device=dev
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)
    _ = w2_tc_e_step(
        cop_i, batch, bp_i, want_grad=False, save_beta_all=True, arrival_mode="auto"
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = perf_counter()
    ev_w = w2_tc_e_step(
        cop_i, batch, bp_i, want_grad=False, save_beta_all=True, arrival_mode="auto"
    )
    for _ in range(2):
        ev_w = w2_tc_e_step(
            cop_i, batch, bp_i, want_grad=False, save_beta_all=True, arrival_mode="auto"
        )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    estep_s = (perf_counter() - t0) / 3.0
    t1 = perf_counter()
    _ = w2_tc_post_tile(cop_i, batch, bp_i, ev_w, u_start=0, u_tile=min(64, op_i.num_units))
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    tile_s = perf_counter() - t1
    peak_alloc = (
        round(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else 0.0
    )
    peak_res = (
        round(torch.cuda.max_memory_reserved(dev) / (1024.0 * 1024.0), 2)
        if dev.type == "cuda"
        else 0.0
    )
    return {
        "num_units": op_i.num_units,
        "num_slots_q": op_i.num_slots,
        "batch_starts": b_sz,
        "arrival_mode_used": ev_w.arrival_mode_used,
        "warm_estep_seconds": round(estep_s, 4),
        "start_esteps_per_sec": round(float(b_sz) / max(1e-9, estep_s), 2),
        "post_tile_64_seconds": round(tile_s, 4),
        "peak_allocated_mb": peak_alloc,
        "peak_reserved_mb": peak_res,
    }


def _benchmark_v1_h100_scaling(
    dev: torch.device,
    prose_works: Sequence[Sequence[str]],
    giannone_words: Sequence[str],
) -> dict[str, object]:
    """Measure warm C=512 order-6 throughput, ring tile speed, VRAM, and 1-update papal timing."""
    all_words = [w for wk in prose_works for w in wk]
    t_build = perf_counter()
    lm = build_char_trie_lm(
        all_words,
        order=6,
        max_contexts=DEFAULT_CHAR_CONTEXTS,
        boundary_marks="optional",
        ortho_fold="latin_uv_ij",
        work_word_lists=prose_works,
    )
    inv_v2 = build_v2_reading_inventory(
        all_words, max_unit_length=4, ortho_fold="latin_uv_ij", boundary_marks="optional"
    )
    inv_small = build_v2_reading_inventory(
        all_words,
        max_unit_length=4,
        ortho_fold="latin_uv_ij",
        boundary_marks="optional",
        plain_units_per_length=2,
    )
    inv_large = build_v2_reading_inventory(
        all_words,
        max_unit_length=4,
        ortho_fold="latin_uv_ij",
        boundary_marks="optional",
        top_width2=400,
        top_width3=2000,
        top_width4_plus=50,
    )
    papal = generate_papal_stress_cipher(giannone_words, PAPAL_STRESS_SUITE[0], seed=101)
    codes = _collect_unspaced_codes(papal.train_passages, max_code_len=4, min_count=2)
    c2i = {c: i for i, c in enumerate(codes)}
    esc = build_atomic_escape_model(papal.train_passages)
    runs, n_occ, occ_codes = build_wall2_runs(papal.train_passages, c2i, 4, esc)
    cpu_build_s = perf_counter() - t_build

    scaling: dict[str, object] = {
        "cpu_operator_build_seconds": round(cpu_build_s, 3),
        "contexts": lm.num_contexts,
        "papal_train_glyphs": sum(r.length for r in runs),
        "papal_codes": len(codes),
        "papal_occurrences": n_occ,
        "v2_inventory_size": len(inv_v2) + 1,
        "v2_inventory_hash": reading_inventory_hash((*inv_v2, "")),
    }
    print(
        f"[V1] cpu build {cpu_build_s:.1f}s S={len(codes)} O={n_occ} R={len(runs)}",
        flush=True,
    )
    batch = prepare_wall2_batch(runs, n_occ, device=dev)
    invs = (("u_small", inv_small), ("u_v2_frozen", inv_v2), ("u_large_stress", inv_large))
    op_v2: CompiledReadingOperator | None = None
    for tag, inv in invs:
        op_i = compile_reading_operator(lm, inv, allow_nulls=True)
        if tag == "u_v2_frozen":
            op_v2 = op_i
        scaling[tag] = _time_one_v1_inventory(dev, op_i, batch, len(codes))
        print(f"[V1] bench {tag}: {scaling[tag]}", flush=True)
    assert op_v2 is not None
    t_coh = perf_counter()
    coh = analyze_wall2_hills(
        op_v2,
        runs,
        n_occ,
        occ_codes,
        codes,
        papal.train_passages,
        Wall2CohortConfig(starts=16, max_updates=1, wave_size=16, seed=0),
        device="cuda" if dev.type == "cuda" else "cpu",
    )
    coh_s = perf_counter() - t_coh
    print(
        f"[V1] papal 1-upd 16-starts: {coh_s:.2f}s rescued={len(coh.rescued_starts_ever)}",
        flush=True,
    )
    scaling["papal_24k_1update_16starts_seconds"] = round(coh_s, 3)
    scaling["papal_24k_1update_arrival_mode"] = coh.arrival_mode_used
    scaling["papal_24k_1update_peak_mb"] = round(coh.analysis.peak_gpu_bytes / (1024.0 * 1024.0), 2)
    return scaling


def _is_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def run_v1_cuda_qualification(
    prose_works: Sequence[Sequence[str]],
    giannone_words: Sequence[str],
    *,
    policy_hash: str,
    device: Device = "cuda",
) -> dict[str, object]:
    """Execute complete V1 CUDA qualification, fixture verification, and H100 profiling."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("V1 CUDA qualification requires an active CUDA GPU")
    dev = (
        torch.device(f"cuda:{torch.cuda.current_device()}")
        if device == "cuda"
        else torch.device(device)
    )
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    t0 = perf_counter()
    print(f"[V1] start on {gpu_name}", flush=True)
    parity = _run_v1_parity_and_stream_checks(dev)
    print(f"[V1] parity done in {perf_counter() - t0:.1f}s", flush=True)
    fixtures = _run_v1_round1_to_5_fixtures(dev)
    print(f"[V1] fixtures done in {perf_counter() - t0:.1f}s", flush=True)
    scaling = _benchmark_v1_h100_scaling(dev, prose_works, giannone_words)
    print(f"[V1] scaling done in {perf_counter() - t0:.1f}s", flush=True)
    p_saved = parity["parity_saved"]
    p_ring = parity["parity_ring"]
    assert _is_obj_dict(p_saved) and _is_obj_dict(p_ring)
    saved_ok = bool(p_saved["passed"])
    ring_ok = bool(p_ring["passed"])
    passed = bool(
        saved_ok
        and ring_ok
        and bool(fixtures["passed"])
        and (dev.type != "cuda" or bool(parity["non_default_stream"]))
    )
    return {
        "stage": "V1_CUDA_QUALIFICATION",
        "passed": passed,
        "policy_hash": policy_hash,
        "device": device,
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "cuda_version": None if torch.version.cuda is None else str(torch.version.cuda),
        "wall_seconds": round(perf_counter() - t0, 3),
        "parity": parity,
        "fixtures": fixtures,
        "scaling": scaling,
    }


# === V2 29-fit synthetic control qualification ===


@define(frozen=True, slots=True)
class V2Schedule:
    """Frozen V2 29-fit qualification schedule (calibrated from V1 before running V2)."""

    tiny_starts: int = 8
    tiny_updates: int = 40
    papal_starts: int = 8
    papal_updates: int = 35
    shuffle_starts: int = 8
    shuffle_updates: int = 35
    seed: int = 101
    wave_size: int = 16


@define(frozen=True, slots=True)
class V1ModalPayload:
    """Typed gzip-pickled payload sent to Modal for V1 CUDA qualification."""

    prose_works: tuple[tuple[str, ...], ...]
    giannone_words: tuple[str, ...]
    policy_hash: str


@define(frozen=True, slots=True)
class V2ModalPayload:
    """Typed gzip-pickled payload sent to Modal for V2 29-fit qualification."""

    prose_works: tuple[tuple[str, ...], ...]
    giannone_words: tuple[str, ...]
    policy_hash: str
    prose_input_hash: str
    giannone_hash: str
    schedule: V2Schedule


type GroupAKind = Literal["lampeter5_n15", "lampeter6_n15", "lampeter7_n15", "lampeter7_n45"]
type GroupBKind = Literal[
    "ceva", "nunzio_1736", "acciaiuoli_1757", "morosini", "francia32", "pallotto_1628"
]


@define(frozen=True, slots=True)
class V2GroupAJob:
    """Self-contained gzip-packable selective Group A job (defined outside ``__main__``)."""

    job_id: str
    kind: GroupAKind
    key_seed: int
    v1_job_file: str
    dataset: ControlDataset
    config: CipherConfig
    policy_hash: str


@define(frozen=True, slots=True)
class V2GroupBJob:
    """Self-contained gzip-packable selective Group B archival job (outside ``__main__``)."""

    job_id: str
    kind: GroupBKind
    v1_job_file: str
    dataset: HistoricalDataset
    reference_words: tuple[str, ...]
    reference_works: tuple[tuple[str, ...], ...]
    prose_input_hash: str
    shared_code_weights: dict[str, int]
    secondary_shared_weights: dict[str, dict[str, int]]
    config: CipherConfig
    policy_hash: str


def _collect_unspaced_codes(
    passages: Sequence[str], max_code_len: int, min_count: int
) -> tuple[str, ...]:
    counts: dict[str, int] = {}
    singles: set[str] = set()
    for p in passages:
        for i, ch in enumerate(p):
            singles.add(ch)
            for w in range(2, min(max_code_len, len(p) - i) + 1):
                sub = p[i : i + w]
                counts[sub] = counts.get(sub, 0) + 1
    kept = singles | {s for s, c in counts.items() if c >= min_count}
    return tuple(sorted(kept, key=lambda s: (len(s), s)))


def _run_tiny_model_matched_pair(
    schedule: V2Schedule,
    device: Device,
) -> dict[str, object]:
    """Run the 2 tiny model-matched held-out fits (planted-start + cold-start)."""
    words = ["aba", "bab", "ab", "ba", "a", "b", "baa", "aab"] * 80
    lm = build_char_trie_lm(words, order=3, max_contexts=16, boundary_marks="optional")
    op = compile_reading_operator(lm, ["a", "b", "ab"], allow_nulls=True)
    # 5 deterministic codes covering a, b, _, ab, null (1-to-1 identifiable + clean escape)
    codes = ("0", "1", "2", "3", "4")
    c2i = {c: i for i, c in enumerate(codes)}
    u_id = {u: i for i, u in enumerate(op.units)}
    th_true = np.zeros((len(codes), op.num_units), dtype=_F64)
    th_true[0, u_id["a"]] = 1.0
    th_true[1, u_id["b"]] = 1.0
    th_true[2, u_id["_"]] = 1.0
    th_true[3, u_id["ab"]] = 1.0
    th_true[4, op.null_unit] = 1.0
    w_true = np.where(op.is_multi_unit, 0.35, 1.0).astype(_F64)
    true_p = Wall2Params(
        theta=th_true,
        unit_weights=w_true,
        p_mark=0.60,
        rho_null_mid=0.05,
        rho_null_space=0.10,
        rho_escape=0.08,
    )
    esc_gen = AtomicEscapeModel(
        probs={c: 0.199 for c in codes}, oov_prob=0.005, alpha=1e-6, train_glyphs=1000
    )
    rng = np.random.default_rng(schedule.seed + 77)
    tr_ctl = generate_model_matched_control(op, true_p, codes, esc_gen, [400, 400, 400, 400], rng)
    va_ctl = generate_model_matched_control(op, true_p, codes, esc_gen, [400], rng)
    esc = build_atomic_escape_model(tr_ctl.passages)
    tr_runs, tr_occ, tr_oc = build_wall2_runs(tr_ctl.passages, c2i, 1, esc)
    va_runs, va_occ, _ = build_wall2_runs(va_ctl.passages, c2i, 1, esc)

    out: dict[str, object] = {}
    all_ok = True
    for kind in ("planted_start", "cold_start"):
        init_ovr: list[Wall2Params] | None = None
        if kind == "planted_start":
            # Mildly smoothed planted start so all entries start strictly interior
            th_s = 0.90 * th_true + 0.10 / float(len(codes))
            th_s /= th_s.sum(axis=0, keepdims=True)
            init_ovr = [Wall2Params(th_s, w_true.copy(), 0.50, 0.05, 0.05, 0.02)]
        cfg_c = Wall2CohortConfig(
            starts=1 if kind == "planted_start" else schedule.tiny_starts,
            max_updates=max(30, schedule.tiny_updates),
            regularization="none",
            escape_mode="on",
            wave_size=schedule.wave_size,
            seed=schedule.seed + (0 if kind == "planted_start" else 17),
        )
        res = analyze_wall2_hills(
            op, tr_runs, tr_occ, tr_oc, codes, tr_ctl.passages, cfg_c,
            val_runs=va_runs, val_occurrences=va_occ, val_passages=va_ctl.passages,
            escape_model=esc, device=device, init_params_override=init_ovr,
        )
        best_i = res.analysis.best_start
        if best_i is None:
            all_ok = False
            out[kind] = {
                "passed": False,
                "error": "all_starts_failed",
                "val_bpg": None,
                "val_floor_bpg": None,
                "wall_seconds": round(res.analysis.wall_seconds, 3),
            }
            continue
        bp = res.all_params[best_i]
        cnts = res.all_train_counts[best_i].numpy()
        matched = sum(
            1
            for cid, expected in enumerate(("a", "b", "_", "ab", ""))
            if float(cnts[cid].sum()) > 0.0 and op.units[int(np.argmax(cnts[cid]))] == expected
        )
        rec = float(matched) / 5.0
        bpg = math.inf if res.val_bpg_scores is None else float(res.val_bpg_scores[best_i])
        flr = math.inf if res.val_atomic_floor_bpg is None else float(res.val_atomic_floor_bpg)
        p_err = abs(float(bp.p_mark) - 0.60)
        s_err = abs(float(bp.rho_escape) - 0.08)
        ok = (
            math.isfinite(bpg)
            and math.isfinite(flr)
            and bpg < flr
            and rec == 1.0
            and p_err <= 0.15
            and s_err <= 0.15
        )
        all_ok = all_ok and ok
        out[kind] = {
            "passed": ok,
            "val_bpg": round(bpg, 5) if math.isfinite(bpg) else None,
            "val_floor_bpg": round(flr, 5) if math.isfinite(flr) else None,
            "code_recovery": rec,
            "fitted_p_mark": round(float(bp.p_mark), 4),
            "true_p_mark": 0.60,
            "p_mark_abs_err": round(p_err, 4),
            "fitted_rho_escape": round(float(bp.rho_escape), 4),
            "true_rho_escape": 0.08,
            "rho_escape_abs_err": round(s_err, 4),
            "wall_seconds": round(res.analysis.wall_seconds, 3),
        }
    out["passed"] = all_ok
    return out


def _fit_one_papal_cipher(
    op: CompiledReadingOperator,
    cipher: PapalPlantedCipher,
    *,
    starts: int,
    updates: int,
    wave_size: int,
    seed: int,
    device: Device,
) -> dict[str, object]:
    codes = _collect_unspaced_codes(cipher.train_passages, max_code_len=4, min_count=2)
    c2i = {c: i for i, c in enumerate(codes)}
    esc = build_atomic_escape_model(cipher.train_passages)
    tr_runs, tr_occ, tr_oc = build_wall2_runs(cipher.train_passages, c2i, 4, esc)
    va_runs, va_occ, _ = build_wall2_runs(cipher.val_passages, c2i, 4, esc)
    cfg = Wall2CohortConfig(
        starts=starts,
        max_updates=max(30, updates),
        regularization="pr1",
        escape_mode="on",
        wave_size=wave_size,
        seed=seed,
    )
    res = analyze_wall2_hills(
        op, tr_runs, tr_occ, tr_oc, codes, cipher.train_passages, cfg,
        val_runs=va_runs, val_occurrences=va_occ, val_passages=cipher.val_passages,
        escape_model=esc, device=device,
    )
    best_i = res.analysis.best_start
    if best_i is None:
        return {
            "cell": cipher.spec.name,
            "error": "all_starts_failed",
            "val_bpg": None,
            "val_floor_bpg": None,
            "beats_atomic_floor": False,
            "mark_false_positives": None,
            "best_start_status": "numerical_failure",
            "wall_seconds": round(res.analysis.wall_seconds, 3),
        }
    best_p = res.all_params[best_i]
    train_cnts = res.all_train_counts[best_i].numpy()
    dev_t = (
        torch.device(f"cuda:{torch.cuda.current_device()}")
        if device == "cuda"
        else torch.device(device)
    )
    cop_v = build_wall2_compact_operator(op, device=dev_t)
    va_batch = prepare_wall2_batch(va_runs, va_occ, device=dev_t)
    ev_val = w2_tc_e_step(
        cop_v, va_batch, Wall2BatchParams.from_list([best_p], device=dev_t, lam=0.0),
        tilt=None, want_grad=False, want_post=False, zero_face=False, save_beta_all=False,
        escape_mode="on",
    )
    val_summary = (
        float(ev_val.log_z.sum().item()),
        ev_val.counts[0].detach().cpu().numpy(),
        float(ev_val.pieces.sum().item()),
    )
    grade = score_papal_control_fit(
        cipher, op, codes, best_p, escape_model=esc, escape_mode="on",
        max_code_length=4, train_counts=train_cnts, val_summary=val_summary,
    )
    bpg_val = (
        round(grade.val_bits_per_glyph, 5) if math.isfinite(grade.val_bits_per_glyph) else None
    )
    return {
        "cell": cipher.spec.name,
        "val_bpg": bpg_val,
        "val_floor_bpg": round(grade.val_atomic_floor_bpg, 5),
        "beats_atomic_floor": grade.beats_atomic_floor,
        "individual_mapping_accuracy": round(grade.individual_mapping_accuracy, 4),
        "whole_identifiable_key_exact": grade.whole_identifiable_key_exact,
        "identifiable_mappings_checked": grade.identifiable_mappings_checked,
        "representable_identifiable_mappings": grade.representable_identifiable_mappings,
        "planted_p_mark": grade.planted_p_mark,
        "fitted_p_mark": round(grade.fitted_p_mark, 4),
        "mark_code_recall": round(grade.mark_code_recall, 4),
        "mark_false_positives": grade.mark_false_positives,
        "syllable_weight_gt_1e_minus_4": grade.syllable_weight_gt_1e_minus_4,
        "syllable_code_recovered": grade.syllable_code_recovered,
        "planted_syllables_total": grade.planted_syllables_total,
        "share_4digit_of_lexical_null": round(grade.share_4digit_of_lexical_null, 4),
        "share_4digit_of_all_pieces": round(grade.share_4digit_of_all_pieces, 4),
        "fitted_rho_escape": round(float(best_p.rho_escape), 4),
        "fitted_rho_null_mid": round(float(best_p.rho_null_mid), 4),
        "fitted_rho_null_space": round(float(best_p.rho_null_space), 4),
        "best_start_status": res.analysis.summaries[best_i].status,
        "certificate_scope": res.certificates[best_i].certificate_scope,
        "arrival_mode_used": res.arrival_mode_used,
        "rescued_starts_count": len(res.rescued_starts_ever),
        "wall_seconds": round(res.analysis.wall_seconds, 3),
        "peak_gpu_mb": round(res.analysis.peak_gpu_bytes / (1024.0 * 1024.0), 2),
    }


def _fit_one_shuffle_bpg(
    op: CompiledReadingOperator,
    base_cipher: PapalPlantedCipher,
    rep_idx: int,
    schedule: V2Schedule,
    device: Device,
) -> tuple[float, float]:
    s_seed = schedule.seed + 1009 * (rep_idx + 1)
    sh_train = shuffle_ciphertext(base_cipher.train_passages, "hidden", s_seed)
    sh_val = shuffle_ciphertext(base_cipher.val_passages, "hidden", s_seed + 1)
    codes = _collect_unspaced_codes(sh_train, max_code_len=4, min_count=2)
    c2i = {c: i for i, c in enumerate(codes)}
    esc = build_atomic_escape_model(sh_train)
    tr_runs, tr_occ, tr_oc = build_wall2_runs(sh_train, c2i, 4, esc)
    va_runs, va_occ, _ = build_wall2_runs(sh_val, c2i, 4, esc)
    cfg = Wall2CohortConfig(
        starts=schedule.shuffle_starts,
        max_updates=max(30, schedule.shuffle_updates),
        regularization="pr1",
        escape_mode="on",
        wave_size=schedule.wave_size,
        seed=s_seed,
    )
    res = analyze_wall2_hills(
        op, tr_runs, tr_occ, tr_oc, codes, sh_train, cfg,
        val_runs=va_runs, val_occurrences=va_occ, val_passages=sh_val,
        escape_model=esc, device=device,
    )
    best_i = res.analysis.best_start
    if best_i is None or res.val_bpg_scores is None:
        return math.inf, res.analysis.wall_seconds
    return float(res.val_bpg_scores[best_i]), res.analysis.wall_seconds


def _lookup_papal_spec(name: str) -> PapalCellSpec:
    if name == GROUP_A_STYLE_CELL.name:
        return GROUP_A_STYLE_CELL
    for sp in PAPAL_STRESS_SUITE:
        if sp.name == name:
            return sp
    raise ValueError(f"Unknown papal cell name {name!r}")


def build_v2_manifest(
    policy_hash: str,
    inventory_hash: str,
    prose_input_hash: str,
    giannone_hash: str,
    schedule: V2Schedule,
) -> dict[str, object]:
    """Build the frozen pre-confirmation V2 29-fit qualification manifest."""
    if min(schedule.tiny_updates, schedule.papal_updates, schedule.shuffle_updates) < 30:
        raise ValueError("All V2 schedules must run >= 30 updates (past update-25 escape warmup)")
    return {
        "stage": "V2_SYNTHETIC_QUALIFICATION",
        "total_planned_fits": 2 + len(V2_PAPAL_CELL_NAMES) + V2_SHUFFLE_COUNT,
        "policy_hash": policy_hash,
        "inventory_hash": inventory_hash,
        "prose_input_hash": prose_input_hash,
        "giannone_control_hash": giannone_hash,
        "schedule": asdict(schedule),
        "papal_cells": list(V2_PAPAL_CELL_NAMES),
        "shuffle_count": V2_SHUFFLE_COUNT,
        "pass_criteria": {
            "tiny_both_pass_100pct_and_tol_0p15": True,
            "all_8_papal_cells_finite": True,
            "floor_required_cells": sorted(V2_FLOOR_REQUIRED_CELLS),
            "pe_0_mark_false_positives_eq_0": True,
            "all_19_shuffles_finite_and_intact_strictly_smallest_p_0p05": True,
        },
    }


def run_v2_synthetic_qualification(
    prose_works: Sequence[Sequence[str]],
    giannone_words: Sequence[str],
    *,
    policy_hash: str,
    prose_input_hash: str,
    giannone_hash: str,
    schedule: V2Schedule,
    device: Device = "cuda",
) -> dict[str, object]:
    """Run all 29 frozen V2 synthetic qualification fits and evaluate exact PASS/FAIL."""
    t0 = perf_counter()
    all_words = [w for wk in prose_works for w in wk]
    lm = build_char_trie_lm(
        all_words,
        order=6,
        max_contexts=DEFAULT_CHAR_CONTEXTS,
        boundary_marks="optional",
        ortho_fold="latin_uv_ij",
        work_word_lists=prose_works,
    )
    inv = build_v2_reading_inventory(
        all_words, max_unit_length=4, ortho_fold="latin_uv_ij", boundary_marks="optional"
    )
    op = compile_reading_operator(lm, inv, allow_nulls=True)
    inv_hash = reading_inventory_hash(op.units)
    manifest = build_v2_manifest(policy_hash, inv_hash, prose_input_hash, giannone_hash, schedule)

    tiny_res = _run_tiny_model_matched_pair(schedule, device=device)
    print(
        f"[V2] tiny pair done passed={tiny_res['passed']} t={perf_counter() - t0:.1f}s",
        flush=True,
    )

    papal_results: dict[str, dict[str, object]] = {}
    base_cipher: PapalPlantedCipher | None = None
    for idx, cell_name in enumerate(V2_PAPAL_CELL_NAMES):
        spec = _lookup_papal_spec(cell_name)
        cipher = generate_papal_stress_cipher(giannone_words, spec, seed=schedule.seed + idx)
        if cell_name == "base":
            base_cipher = cipher
        papal_results[cell_name] = _fit_one_papal_cipher(
            op, cipher,
            starts=schedule.papal_starts,
            updates=schedule.papal_updates,
            wave_size=schedule.wave_size,
            seed=schedule.seed + idx,
            device=device,
        )
        print(
            f"[V2] papal {idx + 1}/{len(V2_PAPAL_CELL_NAMES)} {cell_name} "
            f"bpg={papal_results[cell_name]['val_bpg']} "
            f"floor={papal_results[cell_name]['val_floor_bpg']} "
            f"t={perf_counter() - t0:.1f}s",
            flush=True,
        )
    assert base_cipher is not None

    shuf_bpgs: list[float] = []
    shuf_times: list[float] = []
    for rep in range(V2_SHUFFLE_COUNT):
        b_rep, t_rep = _fit_one_shuffle_bpg(
            op, base_cipher, rep, schedule, device=device
        )
        shuf_bpgs.append(b_rep)
        shuf_times.append(round(t_rep, 3))
        if (rep + 1) % 5 == 0 or rep + 1 == V2_SHUFFLE_COUNT:
            print(
                f"[V2] shuffles {rep + 1}/{V2_SHUFFLE_COUNT} last_bpg={b_rep:.4f} "
                f"t={perf_counter() - t0:.1f}s",
                flush=True,
            )

    base_bpg_raw = papal_results["base"]["val_bpg"]
    base_bpg = float(base_bpg_raw) if isinstance(base_bpg_raw, (int, float)) else math.inf
    shuf_chk = evaluate_shuffle_control_bpg(
        base_bpg, shuf_bpgs, expected_shuffles=V2_SHUFFLE_COUNT
    )

    all_papal_finite = all(papal_results[c]["val_bpg"] is not None for c in V2_PAPAL_CELL_NAMES)
    floors_ok = all(bool(papal_results[c]["beats_atomic_floor"]) for c in V2_FLOOR_REQUIRED_CELLS)
    pe0_fp_ok = papal_results["pe_0"]["mark_false_positives"] == 0
    shuf_ok = shuf_chk.all_scorable and shuf_chk.intact_strictly_smallest
    passed = bool(tiny_res["passed"]) and all_papal_finite and floors_ok and pe0_fp_ok and shuf_ok

    return {
        "manifest": manifest,
        "passed": passed,
        "checks": {
            "tiny_passed": bool(tiny_res["passed"]),
            "all_8_papal_finite": all_papal_finite,
            "required_5_beat_floor": floors_ok,
            "pe_0_zero_mark_fp": pe0_fp_ok,
            "shuffles_19_strictly_smallest": shuf_ok,
        },
        "tiny_model_matched": tiny_res,
        "papal_cells": papal_results,
        "base_shuffle_check": {
            "original_bpg": round(shuf_chk.original_bpg, 5)
            if math.isfinite(shuf_chk.original_bpg)
            else None,
            "shuffle_bpgs": [
                round(v, 5) if math.isfinite(v) else None for v in shuf_chk.shuffle_bpgs
            ],
            "shuffle_wall_seconds": shuf_times,
            "count_le_original": shuf_chk.count_le_original,
            "one_sided_p": shuf_chk.one_sided_p,
            "intact_strictly_smallest": shuf_chk.intact_strictly_smallest,
            "all_scorable": shuf_chk.all_scorable,
            "expected_shuffles": shuf_chk.expected_shuffles,
        },
        "total_wall_seconds": round(perf_counter() - t0, 3),
    }
