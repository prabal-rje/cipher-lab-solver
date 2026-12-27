"""Wall 2 (M1-M4) optimization, PR1 dual projection, dormant-column profiling, and KKT certificates.

Implements the Rounds 1-5 signed-off optimization and certification contracts on top of
``wall2_model.py``:
- Exact MDL per-code PR1 budgets ``sigma_c = ln |U| + len(c) * H_1`` (excluding escape ``#``).
- Exact CPU PR1 damped projection + undamped zero-face projection (matching ``pr1_project_one``).
- M3 5-step simultaneous monotone generalized MM for multi-letter unit weights ``w_u in [0, 1]``
  (labeled as monotone generalized M-step with approximate convergence tolerance).
- M1/M2/M4 channel M-steps (``p_mark``, ``rho_null_mid``, ``rho_null_space`` with explicit
  identifiability reporting, and ``rho_escape`` with 25-update warmup under ``escape_mode="on"``).
- Exact profiled directional derivative ``min_{t in T*(x)} grad_x H(x, t) . d`` for arbitrary
  coupled box rays (e.g., ``(r_0, r_1)`` on the ``(0, 0)`` face).
- Full-simplex dormant-unit profiling ``max_{theta_u in Delta(A_u)} min_{t in T*(x)} g_u`` so
  multi-code mixtures (e.g., ``xy/xz``) are detected and activated cleanly.
- Exact common-witness box KKT upper bound ``UB_box`` obeying Round 5 Item 1 wording.

File map:
- Typed result records: ``WeightMStepResult``, ``ChannelMStepResult``, ``PR1ProjectionResult``,
  ``DormantUnitGainResult``, ``BoxKKTCertificate``, ``Wall2FitResult``.
- MDL budgets & PR1 projection: ``wall2_mdl_code_sigma``, ``wall2_pr1_project``.
- M-steps: ``wall2_m_step_weights``, ``wall2_m_step_channels``, ``wall2_m_step_theta``.
- Saddle-point profiling & certificates: ``wall2_profiled_ray_derivative``,
  ``wall2_dormant_unit_gain``, ``wall2_box_kkt_certificate``.
- CPU EM driver: ``wall2_fit_em``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Literal

import numpy as np
from attrs import define
from attrs import evolve as replace
from numpy.typing import NDArray

from ._wall2_logspace import wall2_structural_reachability
from .char_trie import CompiledReadingOperator, EscapeMode
from .wall2_model import Wall2Evaluation, Wall2Params, Wall2Run, wall2_e_step

_F64 = np.float64
_LOGIT_MIN = 1e-300
_LOGIT_MAX = 1.0 - 1e-15

type PMarkProbeScope = Literal["not_applicable", "working_value_probe", "full_face_profiled"]
type CertificateScope = Literal["exact_zero", "common_witness_tol_bound", "uncertified"]
type _TiltEvalFn = Callable[[NDArray[np.float64]], tuple[float, float]]
type _DormantMinFn = Callable[
    [NDArray[np.float64]], tuple[float, NDArray[np.float64], NDArray[np.float64]]
]


# === Typed result records ===


@define(frozen=True, slots=True)
class PR1ProjectionResult:
    """Exact CPU PR1 dual projection result matching ``pr1_project_one``."""

    next_tilt: NDArray[np.float64]  # (O, U)
    dual_gap_max: float
    dual_gap_sum: float
    dual_feasible: bool = True
    structurally_exact: bool = False


@define(frozen=True, slots=True)
class PR1DualGapReport:
    """Exact non-cancelling PR1 dual-gap measurement without advancing ``tilt``."""

    dual_gap_max: float
    dual_gap_sum: float
    dual_feasible: bool
    structurally_exact: bool


@define(frozen=True, slots=True)
class WeightMStepResult:
    """Result of the M3 simultaneous monotone generalized MM update for ``w_u in [0, 1]``."""

    weights: NDArray[np.float64]
    iterations: int
    max_step: float
    kkt_residual: float
    auxiliary_gain: float
    converged_approx: bool


@define(frozen=True, slots=True)
class ChannelMStepResult:
    """Result of M1/M2/M4 scalar channel updates with explicit identifiability reporting."""

    p_mark: float
    p_mark_identified: bool
    rho_null_mid: float
    rho_null_mid_identified: bool
    rho_null_space: float
    rho_null_space_identified: bool
    rho_null_space_estimate: float | None
    rho_escape: float
    escape_warmup_active: bool


@define(frozen=True, slots=True)
class DormantUnitGainResult:
    """Numerical primal-dual search estimate for ``d log Z / d w_u`` over ``Delta(A_u)``."""

    unit_id: int
    best_gain: float
    best_theta_col: NDArray[np.float64]
    upper_bound_gain: float
    primal_dual_gap: float  # raw signed best_ub - best_gain (never clamped to 0)
    best_corner_gain: float
    best_corner_code: int
    estimates_crossed: bool = False


@define(frozen=True, slots=True)
class BoxKKTCertificate:
    """Common-witness KKT diagnostic and strict certificate scope (Rounds 1-5).

    ``certificate_scope`` is ``"exact_zero"`` or ``"common_witness_tol_bound"`` ONLY when
    likelihood is finite, no gradient overflowed, dual feasibility holds, ``dual_gap_sum == 0``,
    and structural complementarity rules out rounded FP64 posterior/gradient ties and unsaturated
    singletons. Otherwise ``certificate_scope == "uncertified"``, while fixed-tilt FP64
    diagnostics (``ub_box_per_glyph``, ``ub_joint_per_glyph``, ``dual_gap_sum_per_glyph``,
    ``fixed_tilt_diagnostic_below_tol``) are reported separately.
    """

    ub_box_per_glyph: float
    weight_kkt_per_glyph: float
    p_mark_kkt_per_glyph: float
    rho_null_mid_kkt_per_glyph: float
    rho_null_space_kkt_per_glyph: float
    rho_escape_kkt_per_glyph: float
    theta_kkt_per_glyph: float
    dual_gap_sum_per_glyph: float | None
    tol: float
    common_witness_bound_certified: bool
    exact_first_order_stationary: bool
    p_mark_opening_scope: PMarkProbeScope
    theta_kkt_sum_per_glyph: float = 0.0
    ub_joint_per_glyph: float = 0.0
    certificate_scope: CertificateScope = "uncertified"
    fixed_tilt_diagnostic_below_tol: bool = False


@define(frozen=True, slots=True)
class Wall2FitResult:
    """Outputs of a CPU EM + PR1 + Wall 2 fit evaluated on one consistent final witness."""

    params: Wall2Params
    tilt: NDArray[np.float64]
    objective: float
    log_z_sum: float
    dual_gap_sum: float | None
    iterations: int
    certificate: BoxKKTCertificate
    channel_report: ChannelMStepResult


# === MDL budgets & PR1 projection ===


def wall2_mdl_code_sigma(
    codes: Sequence[str],
    num_pr1_units: int,
    train_passages: Sequence[str],
) -> NDArray[np.float64]:
    """Compute exact per-code MDL budgets ``sigma_c = ln |U| + len(c) * H_1`` (excluding ``#``).

    Examples:
        >>> sig = wall2_mdl_code_sigma(["x", "y", "xy"], 2, ["xy", "xz"])
        >>> round(float(sig[0]) / math.log(2.0), 6), round(float(sig[2]) / math.log(2.0), 6)
        (2.5, 4.0)
    """
    if num_pr1_units < 1:
        raise ValueError(f"num_pr1_units must be >= 1 (got {num_pr1_units})")
    counts: dict[str, int] = {}
    total = 0
    for p in train_passages:
        for ch in p:
            if not ch.isspace():
                counts[ch] = counts.get(ch, 0) + 1
                total += 1
    if total <= 0:
        raise ValueError("train_passages must contain at least one glyph")
    h1 = -sum((cnt / total) * math.log(cnt / total) for cnt in counts.values())
    log_u = math.log(float(num_pr1_units))
    return np.array([log_u + float(len(c)) * h1 for c in codes], dtype=_F64)


def _clamp_logit(val: float) -> float:
    c = min(max(val, _LOGIT_MIN), _LOGIT_MAX)
    return math.log(c / (1.0 - c))


def _waterfill_l1_ball(vals: NDArray[np.float64], sigma: float) -> NDArray[np.float64]:
    """Exact projection ``proj_i = max(0, v_i - tau)`` with ``sum_i proj_i == sigma``."""
    out = np.zeros_like(vals, dtype=_F64)
    finite_idx = np.flatnonzero(np.isfinite(vals))
    if finite_idx.size == 0 or sigma <= 0.0:
        return out
    order = finite_idx[np.argsort(vals[finite_idx])[::-1]]
    s_vals = vals[order]
    cum = 0.0
    level = float(s_vals[0]) - sigma
    for k in range(s_vals.size):
        v_k = float(s_vals[k])
        cum += v_k
        cand = (cum - sigma) / float(k + 1)
        if v_k > cand:
            level = cand
    proj = np.maximum(0.0, vals[finite_idx] - level)
    p_sum = float(proj.sum())
    n_pos = int(np.count_nonzero(proj > 0.0))
    if n_pos > 0 and sigma > 0.0:
        safe_lim = sigma * (1.0 - 4.440892098500626e-16 * float(n_pos + 2))
        if p_sum > safe_lim:
            proj = proj * max(0.0, min(1.0, safe_lim / p_sum))
    out[finite_idx] = proj
    return out


def _build_code_occ_groups(occ_codes: NDArray[np.int64], num_codes: int) -> list[NDArray[np.int64]]:
    buckets: list[list[int]] = [[] for _ in range(num_codes)]
    for occ_i in range(occ_codes.size):
        cid = int(occ_codes[occ_i])
        if 0 <= cid < num_codes:
            buckets[cid].append(occ_i)
    return [np.asarray(b, dtype=np.int64) for b in buckets]


def _is_zero_face_block(
    op: CompiledReadingOperator, params: Wall2Params, code: int, u: int
) -> bool:
    if float(params.theta[code, u]) == 0.0:
        return True
    if u == op.space_unit and float(params.p_mark) == 0.0:
        return True
    null_off = float(params.rho_null_mid) == 0.0 and float(params.rho_null_space) == 0.0
    if u == op.null_unit and null_off:
        return True
    is_dormant_multi = (
        u < op.num_lexical_units
        and bool(op.is_multi_unit[u])
        and float(params.unit_weights[u]) == 0.0
    )
    return is_dormant_multi


def _block_dual_gap_exact(
    olds: NDArray[np.float64],
    vals: NDArray[np.float64],
    sigma: float,
    *,
    is_face: bool,
    reachable_mask: NDArray[np.bool_] | None,
) -> tuple[float, bool, bool]:
    """Return ``(non_cancelling_gap, dual_feasible, structurally_exact)`` for one PR1 block."""
    if olds.size == 0:
        return 0.0, True, True
    if not (bool(np.isfinite(olds).all()) and bool(np.all(olds >= 0.0))):
        return math.inf, False, False
    f_sig = Fraction(float(sigma))
    f_olds = [Fraction(float(o)) for o in olds.tolist()]
    f_sum_t = sum(f_olds, Fraction(0))
    feasible = f_sum_t <= f_sig
    if not feasible:
        return math.inf, False, False
    if sigma <= 0.0 or is_face:
        return 0.0, True, True
    if not bool(np.isfinite(vals).all()):
        return math.inf, True, False
    max_p = float(vals.max())
    comp_gap = math.fsum(
        float(o) * (max_p - float(v)) for o, v in zip(olds.tolist(), vals.tolist(), strict=True)
    )
    slack = max(0.0, float(sigma) - math.fsum(float(o) for o in olds.tolist()))
    gap = comp_gap + slack * max_p
    if gap == 0.0:
        f_qmax = Fraction(max_p)
        f_exact = sum(
            fo * (f_qmax - Fraction(float(v))) for fo, v in zip(f_olds, vals.tolist(), strict=True)
        ) + (f_sig - f_sum_t) * f_qmax
        if f_exact > 0:
            gap = float(f_exact)
    struct_ok = _block_structurally_exact(olds, sigma, reachable_mask)
    return gap, True, struct_ok


def _block_structurally_exact(
    olds: NDArray[np.float64], sigma: float, reachable_mask: NDArray[np.bool_] | None
) -> bool:
    """Verify structural complementarity (never trusting FP64 ties or unsaturated singletons)."""
    if sigma <= 0.0 or olds.size == 0:
        return True
    if reachable_mask is None:
        if olds.size == 1:
            return float(olds[0]) == float(sigma)
        return False
    reach_idx = np.flatnonzero(reachable_mask)
    if reach_idx.size == 0:
        return True
    if reach_idx.size == 1:
        sole = int(reach_idx[0])
        others_zero = all(float(olds[i]) == 0.0 for i in range(olds.size) if i != sole)
        return float(olds[sole]) == float(sigma) and others_zero
    return False


def _project_one_pr1_block(
    occs: NDArray[np.int64],
    post_col: NDArray[np.float64],
    old_col: NDArray[np.float64],
    sigma: float,
    *,
    use_logits: bool,
    undamped: bool,
    reachable_mask: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], float, bool, bool]:
    vals = post_col[occs]
    olds = old_col[occs]
    imbalance, feasible, struct_ok = _block_dual_gap_exact(
        olds, vals, sigma, is_face=use_logits, reachable_mask=reachable_mask
    )
    if use_logits:
        v_vec = np.where(np.isfinite(vals), vals, -math.inf)
    else:
        v_vec = np.array(
            [
                (_clamp_logit(float(p)) + float(o)) if p > 0.0 else -math.inf
                for p, o in zip(vals, olds, strict=True)
            ],
            dtype=_F64,
        )
    proj = _waterfill_l1_ball(v_vec, sigma)
    next_t = proj if undamped else 0.5 * (olds + proj)
    return next_t, imbalance, feasible, struct_ok


def wall2_measure_pr1_dual_gap(
    op: CompiledReadingOperator,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64],
    tilt: NDArray[np.float64],
    posterior: NDArray[np.float64],
    params: Wall2Params,
    *,
    glyphs: int,
    zero_face_mode: bool = True,
    occ_unit_reachable: NDArray[np.bool_] | None = None,
) -> PR1DualGapReport:
    """Measure exact non-cancelling PR1 dual gap without mutating ``tilt``."""
    num_codes = int(params.theta.shape[0])
    groups = _build_code_occ_groups(occ_codes, num_codes)
    max_imb = 0.0
    sum_imb = 0.0
    all_feas = True
    all_struct = True
    for c in range(num_codes):
        occs = groups[c]
        if occs.size == 0:
            continue
        sig = float(code_sigma[c])
        for u in range(op.num_units):
            is_face = zero_face_mode and _is_zero_face_block(op, params, c, u)
            rmask = None if occ_unit_reachable is None else occ_unit_reachable[occs, u]
            imb, feas, s_ok = _block_dual_gap_exact(
                tilt[occs, u], posterior[occs, u], sig, is_face=is_face, reachable_mask=rmask
            )
            all_feas = all_feas and feas
            all_struct = all_struct and s_ok
            if imb > max_imb:
                max_imb = imb
            sum_imb += imb
    denom = float(max(1, glyphs))
    return PR1DualGapReport(
        dual_gap_max=max_imb / denom,
        dual_gap_sum=sum_imb / denom,
        dual_feasible=all_feas,
        structurally_exact=all_struct,
    )


def wall2_pr1_project(
    op: CompiledReadingOperator,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64],
    tilt: NDArray[np.float64],
    posterior: NDArray[np.float64],
    params: Wall2Params,
    *,
    glyphs: int,
    zero_face_mode: bool = True,
    occ_unit_reachable: NDArray[np.bool_] | None = None,
) -> PR1ProjectionResult:
    """Run exact CPU PR1 projection across all ``(code, u)`` blocks (escape ``#`` excluded)."""
    num_codes = int(params.theta.shape[0])
    groups = _build_code_occ_groups(occ_codes, num_codes)
    next_tilt = tilt.copy()
    max_imb = 0.0
    sum_imb = 0.0
    all_feas = True
    all_struct = True
    for c in range(num_codes):
        occs = groups[c]
        if occs.size == 0:
            continue
        sig = float(code_sigma[c])
        for u in range(op.num_units):
            is_face = zero_face_mode and _is_zero_face_block(op, params, c, u)
            rmask = None if occ_unit_reachable is None else occ_unit_reachable[occs, u]
            nt, imb, feas, s_ok = _project_one_pr1_block(
                occs, posterior[:, u], tilt[:, u], sig,
                use_logits=is_face, undamped=is_face, reachable_mask=rmask,
            )
            next_tilt[occs, u] = nt
            all_feas = all_feas and feas
            all_struct = all_struct and s_ok
            if imb > max_imb:
                max_imb = imb
            sum_imb += imb
    denom = float(max(1, glyphs))
    return PR1ProjectionResult(
        next_tilt=next_tilt,
        dual_gap_max=max_imb / denom,
        dual_gap_sum=sum_imb / denom,
        dual_feasible=all_feas,
        structurally_exact=all_struct,
    )


# === M-steps (M3 weights, M1/M2/M4 channels, emission theta) ===


def _weights_aux_objective(
    a_multi: NDArray[np.float64],
    n_multi: NDArray[np.float64],
    n_dep: NDArray[np.float64],
    w_multi: NDArray[np.float64],
) -> float:
    z_vec = 1.0 + w_multi @ a_multi
    pos_term = 0.0
    for nu, wu in zip(n_multi.tolist(), w_multi.tolist(), strict=True):
        if nu > 0.0:
            pos_term += nu * math.log(wu) if wu > 0.0 else -math.inf
    return pos_term - float(n_dep @ np.log(z_vec))


def _weights_kkt_residual(
    a_multi: NDArray[np.float64],
    n_multi: NDArray[np.float64],
    n_dep: NDArray[np.float64],
    w_multi: NDArray[np.float64],
) -> float:
    z_vec = 1.0 + w_multi @ a_multi
    denom = a_multi @ (n_dep / z_vec)
    worst = 0.0
    for nu, du, wu in zip(n_multi.tolist(), denom.tolist(), w_multi.tolist(), strict=True):
        if wu <= 0.0:
            gap = math.inf if nu > 0.0 else 0.0
        else:
            grad = nu / wu - du
            gap = max(grad * (1.0 - wu), -grad * wu, 0.0)
        if gap > worst:
            worst = gap
    return worst


def wall2_m_step_weights(
    op: CompiledReadingOperator,
    ev: Wall2Evaluation,
    prev_weights: NDArray[np.float64],
    *,
    max_iters: int = 5,
    tol: float = 1e-10,
) -> WeightMStepResult:
    """Run M3 simultaneous monotone generalized MM for multi-letter unit weights ``w_u in [0, 1]``.

    Maximizes ``Q(w) = sum_{|u|>=2} n_u ln w_u - sum_h N_h ln Z_h(w)`` monotonically.
    Obeys Round 4 Item 3: reports both the approximate step convergence flag and the exact
    auxiliary KKT residual without claiming exact M-step optimality from step size alone.

    Examples:
        >>> from cipher_methods.fast_gpu.char_trie import (
        ...     build_atomic_escape_model, build_char_trie_lm, compile_reading_operator,
        ... )
        >>> from cipher_methods.fast_gpu.wall2_model import build_wall2_runs
        >>> lm = build_char_trie_lm(["aba", "bab"] * 5, order=2, max_contexts=16)
        >>> op = compile_reading_operator(lm, ["a", "b", "ab"], allow_nulls=False)
        >>> esc = build_atomic_escape_model(["0101"])
        >>> runs, n_occ, _ = build_wall2_runs(["0101"], {"0": 0, "1": 1, "01": 2}, 2, esc)
        >>> p = Wall2Params.uniform(op, 3)
        >>> ev = wall2_e_step(op, runs, n_occ, p)
        >>> res = wall2_m_step_weights(op, ev, p.unit_weights)
        >>> res.auxiliary_gain >= -1e-12
        True
    """
    w_full = np.asarray(prev_weights, dtype=_F64).copy()
    multi_idx = np.flatnonzero(op.is_multi_unit)
    if multi_idx.size == 0 or max_iters <= 0:
        return WeightMStepResult(w_full, 0, 0.0, 0.0, 0.0, True)
    a_m = op.a_unit[multi_idx]  # (U_m, C)
    n_m = ev.unit_counts[multi_idx]
    n_dep = ev.lexical_departures
    w_m = w_full[multi_idx].copy()
    obj_before = _weights_aux_objective(a_m, n_m, n_dep, w_m)
    max_step = 0.0
    iters_done = 0
    for it in range(1, max_iters + 1):
        z_vec = 1.0 + w_m @ a_m
        denom = a_m @ (n_dep / z_vec)
        w_next = w_m.copy()
        for k in range(multi_idx.size):
            nk, dk = float(n_m[k]), float(denom[k])
            if dk <= 0.0:
                if nk > 0.0:
                    raise RuntimeError(f"M3 weight MM encountered n_u={nk} > 0 with D_u={dk}")
                continue
            w_next[k] = min(1.0, nk / dk)
        max_step = float(np.abs(w_next - w_m).max())
        w_m = w_next
        iters_done = it
        if max_step <= tol:
            break
    obj_after = _weights_aux_objective(a_m, n_m, n_dep, w_m)
    res_kkt = _weights_kkt_residual(a_m, n_m, n_dep, w_m)
    w_full[multi_idx] = w_m
    return WeightMStepResult(
        weights=w_full,
        iterations=iters_done,
        max_step=max_step,
        kkt_residual=res_kkt,
        auxiliary_gain=obj_after - obj_before,
        converged_approx=(max_step <= tol),
    )


def wall2_m_step_channels(
    op: CompiledReadingOperator,
    ev: Wall2Evaluation,
    prev_params: Wall2Params,
    *,
    escape_mode: EscapeMode = "on",
    max_null: float = 0.5,
    max_escape: float = 1.0,
    update_idx: int = 0,
    warmup_updates: int = 25,
    s_warmup: float = 0.02,
) -> ChannelMStepResult:
    """Update M1 ``p_mark``, M2 ``(rho_null_mid, rho_null_space)``, and M4 ``rho_escape``."""
    p_denom = ev.marked_space_count + ev.silent_space_count
    p_id = op.space_unit >= 0 and p_denom > 0.0
    p_mark = (
        min(1.0, max(0.0, ev.marked_space_count / p_denom))
        if p_id
        else (float(prev_params.p_mark) if op.space_unit >= 0 else 0.0)
    )
    r0_id = op.null_unit >= 0 and ev.null_mid_exposure > 0.0
    r0 = (
        min(max_null, max(0.0, ev.null_mid_count / ev.null_mid_exposure))
        if r0_id
        else (float(prev_params.rho_null_mid) if op.null_unit >= 0 else 0.0)
    )
    r1_id = op.null_unit >= 0 and ev.null_space_exposure > 0.0
    r1_est = (
        min(max_null, max(0.0, ev.null_space_count / ev.null_space_exposure)) if r1_id else None
    )
    r1 = (
        r1_est
        if r1_est is not None
        else (float(prev_params.rho_null_space) if op.null_unit >= 0 else 0.0)
    )
    warmup = escape_mode == "on" and 1 <= update_idx <= warmup_updates
    if escape_mode == "off":
        rho_esc = 0.0
    elif warmup:
        rho_esc = float(s_warmup)
    elif ev.total_pieces > 0.0:
        rho_esc = min(max_escape, max(0.0, ev.escape_count / ev.total_pieces))
    else:
        rho_esc = float(prev_params.rho_escape)
    return ChannelMStepResult(
        p_mark=p_mark,
        p_mark_identified=p_id,
        rho_null_mid=r0,
        rho_null_mid_identified=r0_id,
        rho_null_space=r1,
        rho_null_space_identified=r1_id,
        rho_null_space_estimate=r1_est,
        rho_escape=rho_esc,
        escape_warmup_active=warmup,
    )


def wall2_m_step_theta(
    ev: Wall2Evaluation, prev_theta: NDArray[np.float64], *, floor: float = 0.0
) -> NDArray[np.float64]:
    """Standard EM simplex update for active columns; preserves dormant zero-count columns."""
    out = np.asarray(prev_theta, dtype=_F64).copy()
    col_sums = ev.counts.sum(axis=0)
    for u in range(out.shape[1]):
        cs = float(col_sums[u])
        if cs > 0.0:
            col = np.maximum(ev.counts[:, u], floor)
            out[:, u] = col / float(col.sum())
    return out


# === Exact saddle-point profiling (coupled rays & full-simplex dormant columns) ===


def _find_degenerate_active_blocks(
    op: CompiledReadingOperator,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64],
    ev: Wall2Evaluation,
    params: Wall2Params,
) -> list[tuple[int, int, NDArray[np.int64], float]]:
    """Return active ``(code, u)`` blocks with ``>= 2`` maximal-posterior occurrences."""
    groups = _build_code_occ_groups(occ_codes, int(params.theta.shape[0]))
    out: list[tuple[int, int, NDArray[np.int64], float]] = []
    for c, occs in enumerate(groups):
        if occs.size < 2 or float(code_sigma[c]) <= 0.0:
            continue
        for u in range(op.num_units):
            if _is_zero_face_block(op, params, c, u):
                continue
            q = ev.posterior[occs, u]
            q_max = float(q.max())
            if q_max <= 0.0:
                continue
            if int(np.count_nonzero(q >= q_max - 1e-12)) >= 2:
                out.append((c, u, occs, float(code_sigma[c])))
    return out


def _project_simplex_sum(vec: NDArray[np.float64], target_sum: float) -> NDArray[np.float64]:
    """Euclidean projection onto ``{x >= 0 : sum(x) == target_sum}``."""
    if target_sum <= 0.0:
        return np.zeros_like(vec, dtype=_F64)
    u = np.sort(vec)[::-1]
    cssv = np.cumsum(u) - target_sum
    ind = np.arange(1, vec.size + 1, dtype=_F64)
    cond = u - cssv / ind > 0.0
    rho = int(np.flatnonzero(cond)[-1])
    theta = float(cssv[rho]) / float(rho + 1)
    return np.maximum(vec - theta, 0.0)


def _eval_zero_face_null_min_gain(
    op: CompiledReadingOperator,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64],
    ev: Wall2Evaluation,
    params: Wall2Params,
    d_r0: float,
    d_r1: float,
    *,
    escape_mode: EscapeMode = "on",
) -> float:
    """Exact minimum over free zero-face ``(c, null)`` tilts along ray ``(d_r0, d_r1) >= 0``."""
    if op.null_unit < 0:
        return 0.0
    un = op.null_unit
    s_eff = float(params.rho_escape) if escape_mode == "on" else 0.0
    keep_s = 1.0 - s_eff
    groups = _build_code_occ_groups(occ_codes, int(params.theta.shape[0]))
    pos_gain = 0.0
    for c, occs in enumerate(groups):
        th_n = float(params.theta[c, un])
        if occs.size == 0 or th_n <= 0.0:
            continue
        raw_a = keep_s * th_n * (
            d_r0 * ev.occ_null_mid_dot[occs] + d_r1 * ev.occ_null_space_dot[occs]
        )
        with np.errstate(divide="ignore"):
            log_a = np.where(raw_a > 0.0, np.log(raw_a), -math.inf)
        t_opt = _waterfill_l1_ball(log_a, float(code_sigma[c]))
        pos_gain += float(np.sum(raw_a * np.exp(-t_opt)))
    d0_den = max(1e-300, 1.0 - float(params.rho_null_mid))
    d1_den = max(1e-300, 1.0 - float(params.rho_null_space))
    # Exposure minus null count already includes (1 - s_eff) * (1 - r_h) * raw_lex_h.
    neg_term = -(
        d_r0 * (ev.null_mid_exposure - ev.null_mid_count) / d0_den
        + d_r1 * (ev.null_space_exposure - ev.null_space_count) / d1_den
    )
    return pos_gain + neg_term


def _ray_value_at_tilt(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occ: int,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64],
    params: Wall2Params,
    tilt: NDArray[np.float64],
    d_r0: float,
    d_r1: float,
    *,
    lam: float,
    escape_mode: EscapeMode,
) -> tuple[float, float]:
    ev = wall2_e_step(op, runs, total_occ, params, lam=lam, tilt=tilt, escape_mode=escape_mode)
    f_val = float(ev.log_z.sum())
    at_zero_null = float(params.rho_null_mid) == 0.0 and float(params.rho_null_space) == 0.0
    if at_zero_null and op.null_unit >= 0:
        val = _eval_zero_face_null_min_gain(
            op, occ_codes, code_sigma, ev, params, d_r0, d_r1, escape_mode=escape_mode
        )
    else:
        val = d_r0 * ev.grad_rho_null_mid + d_r1 * ev.grad_rho_null_space
    return f_val, val


def _fd_block_gradient(
    t_cur: NDArray[np.float64],
    u: int,
    occs: NDArray[np.int64],
    eval_fn: _TiltEvalFn,
    eps_fd: float = 1e-6,
) -> NDArray[np.float64]:
    grad_t = np.zeros(occs.size, dtype=_F64)
    base_block = t_cur[occs, u].copy()
    for j in range(occs.size):
        t_plus = t_cur.copy()
        t_plus[occs[j], u] = base_block[j] + eps_fd
        _, gp = eval_fn(t_plus)
        t_minus = t_cur.copy()
        t_minus[occs[j], u] = max(0.0, base_block[j] - eps_fd)
        _, gm = eval_fn(t_minus)
        dh = float(t_plus[occs[j], u] - t_minus[occs[j], u])
        grad_t[j] = (gp - gm) / dh if dh > 0.0 else 0.0
    return grad_t


def _line_search_block_tilt(
    t_cur: NDArray[np.float64],
    u: int,
    occs: NDArray[np.int64],
    sig: float,
    grad_t: NDArray[np.float64],
    step: float,
    f_star: float,
    best_val: float,
    eval_fn: _TiltEvalFn,
) -> tuple[bool, float, NDArray[np.float64]]:
    gnorm = float(np.linalg.norm(grad_t))
    if gnorm <= 1e-14:
        return False, best_val, t_cur
    base_block = t_cur[occs, u].copy()
    cand_scale = step * sig / gnorm
    for _ in range(12):
        t_cand = t_cur.copy()
        t_cand[occs, u] = _project_simplex_sum(base_block - cand_scale * grad_t, sig)
        f_c, g_c = eval_fn(t_cand)
        if f_c <= f_star + 1e-11 and g_c < best_val - 1e-13:
            return True, g_c, t_cand
        cand_scale *= 0.5
    return False, best_val, t_cur


def _minimize_over_degenerate_active_tilts(
    base_tilt: NDArray[np.float64],
    f_star: float,
    degen_blocks: list[tuple[int, int, NDArray[np.int64], float]],
    eval_fn: _TiltEvalFn,
    *,
    iters: int = 80,
) -> tuple[float, NDArray[np.float64]]:
    """Minimize a smooth convex objective ``eval_fn(tilt) -> (f_val, g_val)`` over ``T*(x)``."""
    t_cur = base_tilt.copy()
    _, best_val = eval_fn(t_cur)
    if not degen_blocks:
        return best_val, t_cur
    for it in range(iters):
        step = 0.5 / math.sqrt(1.0 + 0.15 * float(it))
        moved = False
        for _, u, occs, sig in degen_blocks:
            grad_t = _fd_block_gradient(t_cur, u, occs, eval_fn)
            ok, best_val, t_cur = _line_search_block_tilt(
                t_cur, u, occs, sig, grad_t, step, f_star, best_val, eval_fn
            )
            moved = moved or ok
        if not moved:
            break
    return best_val, t_cur


def wall2_profiled_ray_derivative(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occ: int,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64],
    params: Wall2Params,
    base_tilt: NDArray[np.float64],
    *,
    d_r0: float,
    d_r1: float,
    lam: float = 0.0,
    escape_mode: EscapeMode = "on",
) -> tuple[float, NDArray[np.float64]]:
    """Compute exact profiled directional derivative ``min_{t in T*(x)} grad H(x, t) . d``."""
    ev0 = wall2_e_step(
        op, runs, total_occ, params, lam=lam, tilt=base_tilt, escape_mode=escape_mode
    )
    f_star = float(ev0.log_z.sum())
    degen = _find_degenerate_active_blocks(op, occ_codes, code_sigma, ev0, params)

    def _eval(t_mat: NDArray[np.float64]) -> tuple[float, float]:
        return _ray_value_at_tilt(
            op, runs, total_occ, occ_codes, code_sigma, params, t_mat,
            d_r0, d_r1, lam=lam, escape_mode=escape_mode,
        )

    return _minimize_over_degenerate_active_tilts(base_tilt, f_star, degen, _eval)


def _unit_z_denom(
    op: CompiledReadingOperator, params: Wall2Params, ev: Wall2Evaluation, unit_id: int
) -> float:
    z_vec = np.ones(op.num_contexts, dtype=_F64)
    if bool(op.is_multi_unit.any()):
        z_vec = z_vec + params.unit_weights[op.is_multi_unit] @ op.a_unit[op.is_multi_unit]
    return float(op.a_unit[unit_id] @ (ev.lexical_departures / z_vec))


def _dormant_code_coefficients(
    op: CompiledReadingOperator,
    params: Wall2Params,
    ev: Wall2Evaluation,
    groups: list[NDArray[np.int64]],
    code_sigma: NDArray[np.float64],
    unit_id: int,
    allowed_codes: NDArray[np.int64],
) -> tuple[NDArray[np.float64], float]:
    """Compute ``c_e(t) = sum_{i in occ(e)} raw_dot[i, u] * exp(-t_zero_opt[i])`` and ``D_u``."""
    coeffs = np.zeros(allowed_codes.size, dtype=_F64)
    for k in range(allowed_codes.size):
        cid = int(allowed_codes[k])
        occs = groups[cid]
        if occs.size == 0:
            continue
        raw_d = ev.occ_lex_raw_dot[occs, unit_id]
        with np.errstate(divide="ignore"):
            log_d = np.where(raw_d > 0.0, np.log(raw_d), -math.inf)
        t_opt = _waterfill_l1_ball(log_d, float(code_sigma[cid]))
        coeffs[k] = float(raw_d @ np.exp(-t_opt))
    return coeffs, _unit_z_denom(op, params, ev, unit_id)


def _dormant_eval_for_theta(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occ: int,
    groups: list[NDArray[np.int64]],
    code_sigma: NDArray[np.float64],
    params: Wall2Params,
    unit_id: int,
    allowed_codes: NDArray[np.int64],
    theta_sub: NDArray[np.float64],
    tilt: NDArray[np.float64],
    *,
    lam: float,
    escape_mode: EscapeMode,
) -> tuple[float, float, NDArray[np.float64]]:
    ev = wall2_e_step(op, runs, total_occ, params, lam=lam, tilt=tilt, escape_mode=escape_mode)
    coeffs, denom_u = _dormant_code_coefficients(
        op, params, ev, groups, code_sigma, unit_id, allowed_codes
    )
    return float(ev.log_z.sum()), float(theta_sub @ coeffs) - denom_u, coeffs


def _dormant_best_corner(
    ac: NDArray[np.int64],
    min_over_t: _DormantMinFn,
) -> tuple[float, int]:
    best_gain = -math.inf
    best_code = int(ac[0])
    for k in range(ac.size):
        cid = int(ac[k])
        e_k = np.zeros(ac.size, dtype=_F64)
        e_k[k] = 1.0
        g_k, _, _ = min_over_t(e_k)
        if g_k > best_gain:
            best_gain = g_k
            best_code = cid
    return best_gain, best_code


def _dormant_mirror_ascent(
    ac_size: int,
    denom_u: float,
    outer_iters: int,
    min_over_t: _DormantMinFn,
) -> tuple[float, NDArray[np.float64], float]:
    th_sub = np.full(ac_size, 1.0 / float(ac_size), dtype=_F64)
    best_gain = -math.inf
    best_sub = th_sub.copy()
    best_ub = math.inf
    avg_coeffs = np.zeros(ac_size, dtype=_F64)
    for it in range(1, outer_iters + 1):
        val, _, coeffs = min_over_t(th_sub)
        if val > best_gain:
            best_gain = val
            best_sub = th_sub.copy()
        ub_cur = float(coeffs.max()) - denom_u
        avg_coeffs += coeffs
        ub_avg = float((avg_coeffs / float(it)).max()) - denom_u
        best_ub = min(best_ub, ub_cur, ub_avg)
        if best_ub - best_gain <= 1e-11:
            break
        eta = 1.0 / (math.sqrt(float(it)) * max(1.0, float(np.linalg.norm(coeffs))))
        logits = np.log(np.maximum(th_sub, 1e-300)) + eta * coeffs
        logits -= float(logits.max())
        w_exp = np.exp(logits)
        th_sub = w_exp / float(w_exp.sum())
    return best_gain, best_sub, best_ub


def wall2_dormant_unit_gain(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occ: int,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64],
    params: Wall2Params,
    base_tilt: NDArray[np.float64],
    unit_id: int,
    *,
    allowed_codes: Sequence[int] | None = None,
    lam: float = 0.0,
    escape_mode: EscapeMode = "on",
    outer_iters: int = 40,
) -> DormantUnitGainResult:
    """Maximize profiled ``d log Z / d w_u`` over the full allowed emission simplex ``Delta(A_u)``.

    Handles both single-code corners and multi-code mixtures that share active PR1 tilt budgets
    (Round 4 Item 2), returning the certified primal lower bound and common-witness upper bound.
    """
    if not (0 <= unit_id < op.num_lexical_units and bool(op.is_multi_unit[unit_id])):
        raise ValueError(f"unit_id {unit_id} is not a multi-letter lexical unit")
    num_codes = int(params.theta.shape[0])
    ac = (
        np.arange(num_codes, dtype=np.int64)
        if allowed_codes is None
        else np.asarray(sorted({int(c) for c in allowed_codes}), dtype=np.int64)
    )
    if ac.size == 0:
        raise ValueError("allowed_codes must be nonempty")
    groups = _build_code_occ_groups(occ_codes, num_codes)
    ev0 = wall2_e_step(
        op, runs, total_occ, params, lam=lam, tilt=base_tilt, escape_mode=escape_mode
    )
    f_star = float(ev0.log_z.sum())
    degen = _find_degenerate_active_blocks(op, occ_codes, code_sigma, ev0, params)

    def _min_over_t(
        th_sub: NDArray[np.float64],
    ) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
        def _ef(t_mat: NDArray[np.float64]) -> tuple[float, float]:
            fv, gv, _ = _dormant_eval_for_theta(
                op, runs, total_occ, groups, code_sigma, params, unit_id, ac, th_sub, t_mat,
                lam=lam, escape_mode=escape_mode,
            )
            return fv, gv

        val, t_opt = _minimize_over_degenerate_active_tilts(base_tilt, f_star, degen, _ef)
        _, _, coeffs = _dormant_eval_for_theta(
            op, runs, total_occ, groups, code_sigma, params, unit_id, ac, th_sub, t_opt,
            lam=lam, escape_mode=escape_mode,
        )
        return val, t_opt, coeffs

    best_corner_gain, best_corner_code = _dormant_best_corner(ac, _min_over_t)
    denom_u = _unit_z_denom(op, params, ev0, unit_id)
    best_gain, best_sub, best_ub = _dormant_mirror_ascent(
        ac.size, denom_u, outer_iters, _min_over_t
    )
    full_col = np.zeros(num_codes, dtype=_F64)
    full_col[ac] = best_sub
    raw_gap = best_ub - best_gain
    return DormantUnitGainResult(
        unit_id=unit_id,
        best_gain=best_gain,
        best_theta_col=full_col,
        upper_bound_gain=best_ub,
        primal_dual_gap=raw_gap,
        best_corner_gain=best_corner_gain,
        best_corner_code=best_corner_code,
        estimates_crossed=(raw_gap < -1e-12),
    )


# === Common-witness KKT certificate (Rounds 1-5) ===


def _box_coord_gap(grad: float, val: float, lo: float, hi: float) -> float:
    if not (math.isfinite(grad) and math.isfinite(val)):
        return math.inf
    return max(grad * (hi - val), grad * (lo - val), 0.0)


def _theta_simplex_kkt(
    ev: Wall2Evaluation,
    theta: NDArray[np.float64],
    *,
    pin_mask: NDArray[np.bool_] | None = None,
) -> tuple[float, float, bool]:
    """Return ``(max_col_gap, sum_col_gap, structurally_exact)`` with exact candidate-zero check."""
    worst = 0.0
    total = 0.0
    struct_ok = True
    for u in range(theta.shape[1]):
        allowed = (
            np.arange(theta.shape[0], dtype=np.int64)
            if pin_mask is None
            else np.flatnonzero(pin_mask[:, u])
        )
        if allowed.size <= 1:
            continue
        g_col = ev.gradient[allowed, u]
        th_col = theta[allowed, u]
        if not (bool(np.isfinite(g_col).all()) and bool(np.isfinite(th_col).all())):
            return math.inf, math.inf, False
        g_max = float(g_col.max())
        gap = float(np.sum(th_col * (g_max - g_col), dtype=_F64))
        if gap == 0.0:
            f_gmax = Fraction(g_max)
            f_exact = sum(
                Fraction(float(th)) * (f_gmax - Fraction(float(g)))
                for th, g in zip(th_col.tolist(), g_col.tolist(), strict=True)
            )
            if f_exact > 0:
                gap = float(f_exact)
        # Multi-code columns with a floating-point gradient tie cannot prove exact complementarity.
        n_tied = int(np.count_nonzero(g_col == g_max))
        if n_tied >= 2:
            struct_ok = False
        if gap > worst:
            worst = gap
        total += gap
    return worst, total, struct_ok


def wall2_box_kkt_certificate(
    op: CompiledReadingOperator,
    ev: Wall2Evaluation,
    params: Wall2Params,
    *,
    glyphs: int,
    max_null: float = 0.5,
    max_escape: float = 1.0,
    escape_mode: EscapeMode = "on",
    escape_pinned: bool = False,
    update_weights: bool = True,
    p_mark_fixed: bool = False,
    learn_null_fraction: bool = True,
    pin_mask: NDArray[np.bool_] | None = None,
    dual_gap_sum: float | None = None,
    dual_feasible: bool = True,
    pr1_structurally_exact: bool | None = None,
    tol: float = 1e-6,
    p_mark_opening_scope: PMarkProbeScope | None = None,
    saddle_point_certified_zero: bool = False,
) -> BoxKKTCertificate:
    """Compute common-witness KKT diagnostics and strict certificate scope (Rounds 1-5)."""
    denom = float(max(1, glyphs))
    finite_lz = bool(np.isfinite(ev.log_z).all())
    if p_mark_opening_scope is not None:
        scope: PMarkProbeScope = p_mark_opening_scope
    elif op.space_unit >= 0 and float(params.p_mark) == 0.0:
        scope = "working_value_probe"
    else:
        scope = "not_applicable"
    if not finite_lz or ev.gradient_overflow:
        return BoxKKTCertificate(
            ub_box_per_glyph=math.inf,
            weight_kkt_per_glyph=math.inf,
            p_mark_kkt_per_glyph=math.inf,
            rho_null_mid_kkt_per_glyph=math.inf,
            rho_null_space_kkt_per_glyph=math.inf,
            rho_escape_kkt_per_glyph=math.inf,
            theta_kkt_per_glyph=math.inf,
            dual_gap_sum_per_glyph=dual_gap_sum,
            tol=tol,
            common_witness_bound_certified=False,
            exact_first_order_stationary=False,
            p_mark_opening_scope=scope,
            theta_kkt_sum_per_glyph=math.inf,
            ub_joint_per_glyph=math.inf,
            certificate_scope="uncertified",
            fixed_tilt_diagnostic_below_tol=False,
        )

    w_gaps = (
        [
            _box_coord_gap(float(ev.grad_unit_weights[u]), float(params.unit_weights[u]), 0.0, 1.0)
            for u in np.flatnonzero(op.is_multi_unit).tolist()
        ]
        if update_weights
        else []
    )
    w_sum = math.fsum(w_gaps)
    w_max = max(w_gaps, default=0.0)
    p_gap = (
        _box_coord_gap(ev.grad_p_mark, params.p_mark, 0.0, 1.0)
        if (op.space_unit >= 0 and not p_mark_fixed)
        else 0.0
    )
    r0_gap = (
        _box_coord_gap(ev.grad_rho_null_mid, params.rho_null_mid, 0.0, max_null)
        if (op.null_unit >= 0 and learn_null_fraction)
        else 0.0
    )
    r1_gap = (
        _box_coord_gap(ev.grad_rho_null_space, params.rho_null_space, 0.0, max_null)
        if (op.null_unit >= 0 and learn_null_fraction)
        else 0.0
    )
    s_gap = (
        _box_coord_gap(ev.grad_rho_escape, params.rho_escape, 0.0, max_escape)
        if (escape_mode == "on" and not escape_pinned)
        else 0.0
    )
    ub_box = (w_sum + p_gap + r0_gap + r1_gap + s_gap) / denom
    th_max, th_sum, th_struct = _theta_simplex_kkt(ev, params.theta, pin_mask=pin_mask)
    th_max_g = th_max / denom
    th_sum_g = th_sum / denom
    ub_joint = ub_box + th_sum_g

    pr1_exact = bool(pr1_structurally_exact) if pr1_structurally_exact is not None else False
    dg_zero = dual_feasible and dual_gap_sum is not None and dual_gap_sum == 0.0
    dg_below = (
        dual_feasible
        and dual_gap_sum is not None
        and math.isfinite(dual_gap_sum)
        and dual_gap_sum <= tol
    )
    diag_below = dg_below and math.isfinite(ub_joint) and ub_joint <= tol

    if saddle_point_certified_zero and math.isfinite(ub_joint) and ub_joint == 0.0 and dg_zero:
        cert_scope: CertificateScope = "exact_zero"
    elif dg_zero and pr1_exact and th_struct and ub_joint == 0.0:
        cert_scope = "exact_zero"
    elif dg_zero and pr1_exact and math.isfinite(ub_joint) and ub_joint <= tol:
        cert_scope = "common_witness_tol_bound"
    else:
        cert_scope = "uncertified"

    return BoxKKTCertificate(
        ub_box_per_glyph=ub_box,
        weight_kkt_per_glyph=w_max / denom,
        p_mark_kkt_per_glyph=p_gap / denom,
        rho_null_mid_kkt_per_glyph=r0_gap / denom,
        rho_null_space_kkt_per_glyph=r1_gap / denom,
        rho_escape_kkt_per_glyph=s_gap / denom,
        theta_kkt_per_glyph=th_max_g,
        dual_gap_sum_per_glyph=dual_gap_sum,
        tol=tol,
        common_witness_bound_certified=(cert_scope != "uncertified"),
        exact_first_order_stationary=(cert_scope == "exact_zero"),
        p_mark_opening_scope=scope,
        theta_kkt_sum_per_glyph=th_sum_g,
        ub_joint_per_glyph=ub_joint,
        certificate_scope=cert_scope,
        fixed_tilt_diagnostic_below_tol=diag_below,
    )


# === CPU EM + PR1 + Wall 2 driver ===


def _wall2_inner_pr1(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occ: int,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64],
    params: Wall2Params,
    tilt: NDArray[np.float64],
    *,
    pr1_iters: int,
    lam: float,
    escape_mode: EscapeMode,
    glyphs: int,
    tol: float,
) -> NDArray[np.float64]:
    cur_t = tilt
    for _ in range(pr1_iters):
        ev = wall2_e_step(
            op, runs, total_occ, params, lam=lam, tilt=cur_t,
            zero_face_slots=True, escape_mode=escape_mode,
        )
        proj = wall2_pr1_project(
            op, occ_codes, code_sigma, cur_t, ev.posterior, params, glyphs=glyphs
        )
        cur_t = proj.next_tilt
        if proj.dual_gap_sum <= tol:
            break
    return cur_t


def _wall2_eval_witness(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occ: int,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64] | None,
    params: Wall2Params,
    tilt: NDArray[np.float64],
    *,
    use_pr1: bool,
    lam: float,
    escape_mode: EscapeMode,
    glyphs: int,
    max_null: float,
    max_escape: float,
    escape_pinned: bool,
    update_weights: bool,
    update_channels: bool,
    tol: float,
    check_reachability: bool,
) -> tuple[Wall2Evaluation, float | None, BoxKKTCertificate]:
    ev = wall2_e_step(
        op, runs, total_occ, params, lam=lam, tilt=tilt,
        zero_face_slots=use_pr1, escape_mode=escape_mode,
    )
    if use_pr1 and code_sigma is not None:
        reach_mask = (
            wall2_structural_reachability(
                op, runs, total_occ, params, tilt=tilt, escape_mode=escape_mode
            ).occ_unit_reachable
            if check_reachability
            else None
        )
        rep = wall2_measure_pr1_dual_gap(
            op, occ_codes, code_sigma, tilt, ev.posterior, params,
            glyphs=glyphs, occ_unit_reachable=reach_mask,
        )
        dgs: float | None = rep.dual_gap_sum
        feas = rep.dual_feasible
        s_ok = rep.structurally_exact
    else:
        dgs, feas, s_ok = 0.0, True, True
    cert = wall2_box_kkt_certificate(
        op, ev, params, glyphs=glyphs, max_null=max_null, max_escape=max_escape,
        escape_mode=escape_mode, escape_pinned=escape_pinned,
        update_weights=update_weights, p_mark_fixed=not update_channels,
        learn_null_fraction=update_channels, dual_gap_sum=dgs,
        dual_feasible=feas, pr1_structurally_exact=s_ok, tol=tol,
    )
    return ev, dgs, cert


def wall2_fit_em(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occ: int,
    occ_codes: NDArray[np.int64],
    code_sigma: NDArray[np.float64] | None,
    init_params: Wall2Params,
    *,
    max_iters: int = 80,
    pr1_iters: int = 12,
    lam: float = 0.0,
    escape_mode: EscapeMode = "on",
    max_null: float = 0.5,
    max_escape: float = 1.0,
    warmup_updates: int = 25,
    s_warmup: float = 0.02,
    tol: float = 1e-6,
    update_weights: bool = True,
    update_channels: bool = True,
) -> Wall2FitResult:
    """Run exact CPU EM + optional PR1 + Wall 2 (M1-M4) fitting on one consistent final witness."""
    glyphs = sum(r.length for r in runs)
    params = init_params
    tilt = np.zeros((total_occ, op.num_units), dtype=_F64)
    use_pr1 = code_sigma is not None and bool(np.any(code_sigma > 0.0))
    ev0 = wall2_e_step(op, runs, total_occ, params, lam=lam, tilt=tilt, escape_mode=escape_mode)
    ch_rep = wall2_m_step_channels(op, ev0, params, escape_mode=escape_mode, max_null=max_null)
    iters_done = 0
    for it in range(1, max_iters + 1):
        if use_pr1 and code_sigma is not None:
            tilt = _wall2_inner_pr1(
                op, runs, total_occ, occ_codes, code_sigma, params, tilt,
                pr1_iters=pr1_iters, lam=lam, escape_mode=escape_mode, glyphs=glyphs, tol=tol,
            )
        ev = wall2_e_step(op, runs, total_occ, params, lam=lam, tilt=tilt, escape_mode=escape_mode)
        new_th = wall2_m_step_theta(ev, params.theta)
        new_w = (
            wall2_m_step_weights(op, ev, params.unit_weights).weights
            if update_weights
            else params.unit_weights
        )
        if update_channels:
            ch_rep = wall2_m_step_channels(
                op, ev, params, escape_mode=escape_mode, max_null=max_null,
                max_escape=max_escape, update_idx=it, warmup_updates=warmup_updates,
                s_warmup=s_warmup,
            )
            params = Wall2Params(
                theta=new_th, unit_weights=new_w, p_mark=ch_rep.p_mark,
                rho_null_mid=ch_rep.rho_null_mid, rho_null_space=ch_rep.rho_null_space,
                rho_escape=ch_rep.rho_escape,
            )
        else:
            params = replace(params, theta=new_th, unit_weights=new_w)
        iters_done = it
        if not ch_rep.escape_warmup_active and it >= 2:
            _, _, cert_chk = _wall2_eval_witness(
                op, runs, total_occ, occ_codes, code_sigma, params, tilt,
                use_pr1=use_pr1, lam=lam, escape_mode=escape_mode, glyphs=glyphs,
                max_null=max_null, max_escape=max_escape, escape_pinned=False,
                update_weights=update_weights, update_channels=update_channels,
                tol=tol, check_reachability=False,
            )
            if cert_chk.fixed_tilt_diagnostic_below_tol:
                break

    ev_final, final_dgs, cert = _wall2_eval_witness(
        op, runs, total_occ, occ_codes, code_sigma, params, tilt,
        use_pr1=use_pr1, lam=lam, escape_mode=escape_mode, glyphs=glyphs,
        max_null=max_null, max_escape=max_escape, escape_pinned=ch_rep.escape_warmup_active,
        update_weights=update_weights, update_channels=update_channels,
        tol=tol, check_reachability=True,
    )
    lz_sum = float(ev_final.log_z.sum())
    return Wall2FitResult(
        params=params,
        tilt=tilt,
        objective=lz_sum,
        log_z_sum=lz_sum,
        dual_gap_sum=final_dgs,
        iterations=iters_done,
        certificate=cert,
        channel_report=ch_rep,
    )
