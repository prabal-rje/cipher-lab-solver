"""Fast pure-FP64 batched optimizer: quadratic Newton lambda, zero-face escape.

File map:
- Configuration & records: ``FastFitConfig``, ``StartSummary``, ``CohortResult``.
- Newton multiplier solver: lockstep quadratic ``solve_lambda_batch`` using exact variance.
- Update mechanics: Frank-Wolfe zero-face escape, PR1 coupling.
- Stage 1 & Stage 2 modes: ``exact`` (full model throughout) and ``passages`` (SVRG warm-start).
- Checkpointing & chunking: atomic ``save_checkpoint``/``load_checkpoint`` and ``chunk_texts``.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Sequence
from itertools import count
from pathlib import Path
from time import perf_counter
from typing import Literal

import torch
from attrs import define
from attrs import evolve as replace
from torch import Tensor

from .engine import (
    FastEvaluation,
    FastPrepared,
    FitNumericalError,
    NoExplanation,
    PR1Result,
    WorkerScratch,
    choose_pr1_tile_units,
    e_step,
    e_step_pr1_tiled,
    kkt_gap,
    log_partition,
    null_kkt_gap,
    pr1_step,
    scalar_probe,
    should_tile_pr1,
)
from .ngram import MAX_NULL_FRACTION

type ResolvedFitMode = Literal["exact", "passages"]
type FitMode = Literal["exact", "passages", "staged"]
type Regularization = Literal["pr1", "none"]
type StartStatus = Literal[
    "running", "stationary", "capped", "uncertified", "support_lost", "numerical_failure"
]

_F64 = torch.float64
_I64 = torch.int64
_ROUNDOFF = 8.0 * float(torch.finfo(_F64).eps)
_LAM_MIN = -60.0
_LAM_MAX = 60.0
_NEWTON_MAX_ITERS = 24
_STABLE_REQUIRED = 3
_ZERO_FACE_THRESH = 1e-10
_FW_STEPS = (1e-2, 1e-3, 1e-4)
_FW_MAX_DUAL_STEPS = 6
_FW_COOLDOWN_CHECKS = 4
_FW_MAX_COOLDOWN_CHECKS = 16
_DEFAULT_STAGE1_UPDATES = 120


def normalize_fit_mode(mode: str, *, warn: bool = True) -> ResolvedFitMode:
    """Validate an optimization mode, aliasing deprecated ``'staged'`` to ``'exact'``.

    Args:
        mode: User-supplied mode (``'exact'``, ``'passages'``, or deprecated ``'staged'``).
        warn: Emit a ``UserWarning`` when mapping ``'staged'`` to ``'exact'``.

    Returns:
        Normalized ``'exact'`` or ``'passages'``.

    Raises:
        ValueError: ``mode`` is not recognized.

    Examples:
        >>> normalize_fit_mode("exact"), normalize_fit_mode("passages")
        ('exact', 'passages')
    """
    match mode:
        case "exact":
            return "exact"
        case "passages":
            return "passages"
        case "staged":
            if warn:
                warnings.warn(
                    "mode='staged' is deprecated and treated as mode='exact' "
                    "(n-gram models run certified exact optimization directly).",
                    UserWarning,
                    stacklevel=3,
                )
            return "exact"
        case _:
            raise ValueError(f"Unsupported fit mode {mode!r}; expected 'exact' or 'passages'")


@define(frozen=True, slots=True)
class FastFitConfig:
    """Configuration for batched pure-FP64 cipher optimization.

    Args:
        mean_length: Target average glyphs per emitted cipher code (e.g. ``3.25``).
        max_updates: Optional cap on committed updates per start across all stages.
            ``None`` (default) runs Stage 2 until every start reaches certified five-check
            KKT stationarity at ``tolerance``.
        mode: ``"exact"`` (full model throughout, default) or ``"passages"``
            (SVRG passage minibatching followed by exact certification). Deprecated
            ``"staged"`` is accepted as an alias to ``"exact"`` with a warning.
        regularization: ``"pr1"`` for occurrence-wise posterior regularization or ``"none"``.
        tolerance: Stock stationarity threshold across all five convergence criteria.
        zero_face_escape: Enable exact-gradient Frank-Wolfe revival of suppressed codes.
        stage1_updates: Explicit warm-start update budget for ``"passages"``
            (default chooses 65% of ``max_updates`` when capped, or 120 when uncapped).
        passages_per_batch: Intact passages sampled per Stage-1 step in ``"passages"`` mode.
        anchor_interval: Full-data anchor refresh cadence in ``"passages"`` mode.
        seed: Deterministic RNG seed for passage sampling.
        checkpoint_path: Optional file path for atomic checkpoint persistence.
        checkpoint_every: Save checkpoint every this many updates when path is given.
        learn_null_fraction: Update each start's context-preserving null probability via exact
            box-constrained EM on ``[0, max_null_fraction]`` whenever nulls are enabled.
        max_null_fraction: Upper ceiling on the learned null fraction in ``(0, 0.5]`` (default 0.5).
        pr1_inner_steps: Total PR1 dual updates performed per outer EM step when PR1 is active
            (default 1 = single alternating PR1 step; values > 1 run ``pr1_inner_steps - 1``
            extra fixed-key E-step + PR1 dual updates).

    Examples:
        >>> cfg = FastFitConfig(mean_length=3.25, max_updates=64, mode="exact")
        >>> cfg.mode, cfg.tolerance
        ('exact', 1e-06)
    """

    mean_length: float = 3.25
    max_updates: int | None = None
    mode: FitMode = "exact"
    regularization: Regularization = "pr1"
    tolerance: float = 1e-6
    zero_face_escape: bool = True
    constrain_mean_length: bool = True
    stage1_updates: int | None = None
    passages_per_batch: int = 10
    anchor_interval: int = 8
    seed: int = 0
    checkpoint_path: Path | None = None
    checkpoint_every: int = 16
    learn_null_fraction: bool = True
    max_null_fraction: float = MAX_NULL_FRACTION
    stage1_anchor_floor: float = 0.05
    stage1_rolling_pr1: bool = True
    pr1_inner_steps: int = 1


@define(frozen=True, slots=True)
class StartSummary:
    """Final full-data exact certification diagnostics for one start in a cohort.

    Examples:
        >>> "kkt_gap" in StartSummary.__annotations__
        True
    """

    index: int
    status: StartStatus
    updates: int
    stable_updates: int
    objective: float
    lam: float
    pieces: float
    kkt_gap: float
    dual_gap: float
    held_residual: float
    map_residual: float
    objective_change: float | None
    zero_face_escapes: int
    null_fraction: float = 0.0
    dual_gap_sum: float | None = None


@define(frozen=True, slots=True)
class CohortResult:
    """Batched fitting result across all starts in coalesced ``(B, S, U)`` layout.

    Examples:
        >>> "summaries" in CohortResult.__annotations__
        True
    """

    theta: Tensor
    tilt: Tensor | None
    lam: Tensor
    summaries: tuple[StartSummary, ...]
    wall_seconds: float
    e_steps: int
    scalar_probes: int
    peak_gpu_bytes: int
    null_prob: Tensor | None = None
    snapshot: CohortResult | None = None
    exact_rollbacks: int = 0
    surprise_fallbacks: int = 0
    discarded_updates: int = 0


@define(frozen=True, slots=True)
class CheckpointState:
    """Typed atomic cohort checkpoint including optional per-start null probabilities.

    Examples:
        >>> "null_prob" in CheckpointState.__annotations__
        True
    """

    theta: Tensor
    tilt: Tensor | None
    lam: Tensor
    updates: int
    null_prob: Tensor | None = None


@define(frozen=True, slots=True)
class LambdaSolution:
    """Output of lockstep batched quadratic Newton multiplier search.

    Examples:
        >>> "probes" in LambdaSolution.__annotations__
        True
    """

    lam: Tensor
    log_z: Tensor
    pieces: Tensor
    variance: Tensor
    probes: int


@define(slots=True)
class _LaneState:
    theta: Tensor
    tilt: Tensor | None
    lam: Tensor
    status: list[StartStatus]
    updates: list[int]
    stable: list[int]
    prev_obj: list[float]
    has_prev: list[bool]
    fw_escapes: list[int]
    fw_cooldown: list[int]
    fw_rejects: list[int]
    last_kkt: list[float]
    last_dual: list[float]
    last_dual_sum: list[float | None]
    last_held: list[float]
    last_map: list[float]
    last_change: list[float]
    last_pieces: list[float]
    last_obj: list[float]
    prev_dual: Tensor
    dual_stall_streak: Tensor
    dual_safeguard_ttl: Tensor
    pin_mask: Tensor | None = None
    null_prob: Tensor | None = None
    code_sigma: Tensor | None = None
    learn_null: bool = False
    max_null: float = MAX_NULL_FRACTION
    e_steps: int = 0
    scalar_probes: int = 0
    exact_rollbacks: int = 0
    surprise_fallbacks: int = 0
    discarded_updates: int = 0


@define(slots=True)
class _Stage1Anchor:
    counts: Tensor
    run_code_counts: Tensor
    logit_cache: Tensor | None
    theta: Tensor
    null_prob: Tensor | None
    lam: Tensor
    tilt: Tensor | None
    commits: list[int]
    valid: list[bool]
    exact_fallback: list[bool]


def chunk_texts(texts: list[str], chunk_len: int, stride: int | None = None) -> list[str]:
    """Split long passages into sub-passages to raise block parallelism for small batches.

    Args:
        texts: Ordered unspaced ciphertext passages.
        chunk_len: Target chunk length in glyphs (must be positive).
        stride: Step between consecutive chunk starts (defaults to ``chunk_len``).

    Returns:
        Flattened list of sub-passages preserving glyph order within each chunk.

    Examples:
        >>> chunk_texts(["abcdefghij"], 4, 4)
        ['abcd', 'efgh', 'ij']
    """
    if chunk_len < 1:
        raise ValueError("chunk_len must be positive")
    step = chunk_len if stride is None else stride
    if step < 1:
        raise ValueError("stride must be positive")
    out: list[str] = []
    for text in texts:
        if len(text) <= chunk_len:
            out.append(text)
            continue
        pos = 0
        while pos < len(text):
            out.append(text[pos : pos + chunk_len])
            if pos + chunk_len >= len(text):
                break
            pos += step
    return out


def _normalize_simplex(
    theta: Tensor, fallback: Tensor, pin_mask: Tensor | None = None
) -> Tensor:
    clamped = theta.clamp_min(0.0)
    if pin_mask is not None:
        clamped = clamped.masked_fill(~pin_mask.unsqueeze(0), 0.0)
    sums = clamped.sum(dim=1, keepdim=True)
    good = sums > 0.0
    safe = torch.where(good, sums, 1.0)
    return torch.where(good, clamped / safe, fallback)


def _remap_lane_error(
    error: NoExplanation | FitNumericalError, sub: Tensor
) -> NoExplanation | FitNumericalError:
    if not error.failed_lanes:
        return error
    mapped = tuple(sorted({int(sub[k].item()) for k in error.failed_lanes if k < sub.numel()}))
    return type(error)(str(error), failed_lanes=mapped)


def _newton_step(
    lam: Tensor,
    diff: Tensor,
    var: Tensor,
    lo: Tensor,
    hi: Tensor,
    step_cap: float,
) -> Tensor:
    has_var = var > 1e-18
    raw = torch.where(has_var, diff / torch.where(has_var, var, 1.0), torch.sign(diff) * step_cap)
    raw = raw.clamp(-step_cap, step_cap)
    cand = lam + raw
    both = torch.isfinite(lo) & torch.isfinite(hi)
    mid = 0.5 * (lo + hi)
    outside = both & ((cand <= lo) | (cand >= hi))
    nxt = torch.where(outside, mid, cand)
    only_lo = torch.isfinite(lo) & ~torch.isfinite(hi) & (nxt <= lo)
    only_hi = torch.isfinite(hi) & ~torch.isfinite(lo) & (nxt >= hi)
    nxt = torch.where(only_lo, lo + step_cap, nxt)
    nxt = torch.where(only_hi, hi - step_cap, nxt)
    return nxt.clamp(_LAM_MIN, _LAM_MAX)


def _cpu_ints(tensor: Tensor) -> list[int]:
    arr = tensor.detach().cpu().numpy()
    return [int(arr[i]) for i in range(int(arr.size))]


def _cpu_floats(tensor: Tensor) -> list[float]:
    arr = tensor.detach().cpu().numpy()
    return [float(arr[i]) for i in range(int(arr.size))]


def _cpu_bool_rows2(a: Tensor, b: Tensor) -> tuple[list[bool], list[bool]]:
    arr = torch.stack((a, b), dim=0).detach().cpu().numpy()
    n = int(arr.shape[1])
    return [bool(arr[0, i]) for i in range(n)], [bool(arr[1, i]) for i in range(n)]


def _cpu_float_rows(tensors: tuple[Tensor, ...]) -> list[list[float]]:
    arr = torch.stack(tensors, dim=0).detach().cpu().numpy()
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    return [[float(arr[r, c]) for c in range(cols)] for r in range(rows)]


def _select_opt(tensor: Tensor | None, idx: Tensor, *, full: bool) -> Tensor | None:
    if tensor is None:
        return None
    return tensor if full else tensor.index_select(0, idx)


def _select_target(
    target_pieces: float | Tensor, idx: Tensor, *, full: bool
) -> float | Tensor:
    if isinstance(target_pieces, Tensor):
        return target_pieces if full else target_pieces.index_select(0, idx)
    return target_pieces


def _target_vec(target_pieces: float | Tensor, batch: int, device: torch.device) -> Tensor:
    if isinstance(target_pieces, Tensor):
        if target_pieces.shape != (batch,) or target_pieces.dtype != _F64:
            raise ValueError(f"target_pieces tensor must be float64 with shape ({batch},)")
        if target_pieces.device != device:
            raise ValueError(f"target_pieces tensor must reside on {device}")
        return target_pieces.contiguous()
    return torch.full((batch,), float(target_pieces), dtype=_F64, device=device)


def _call_pr1(
    prep: FastPrepared,
    tilt: Tensor,
    posterior: Tensor,
    *,
    code_sigma: Tensor | None,
    theta: Tensor | None = None,
    null_prob: Tensor | None = None,
    precomputed_logits: bool = False,
    in_place: bool = False,
) -> PR1Result:
    return pr1_step(
        prep,
        tilt,
        posterior,
        code_sigma=code_sigma,
        theta=theta,
        null_prob=null_prob,
        precomputed_logits=precomputed_logits,
        in_place=in_place,
        validate_inputs=False,
    )


def _has_zero_face(prep: FastPrepared, theta: Tensor, null_prob: Tensor | None) -> bool:
    if bool((theta == 0.0).any().item()):
        return True
    if prep.ngram.null_unit >= 0 and null_prob is not None:
        return bool((null_prob == 0.0).any().item())
    return False


def _zero_face_occ_mask(
    prep: FastPrepared, theta: Tensor, null_prob: Tensor | None
) -> Tensor:
    face_su = theta == 0.0
    if prep.ngram.null_unit >= 0 and null_prob is not None:
        face_su = face_su.clone()
        face_su[:, :, prep.ngram.null_unit] |= (null_prob == 0.0).unsqueeze(1)
    return face_su[:, prep.arrays.occ_codes, :]


def _refresh_zero_face_tilts_with_pr1(
    prep: FastPrepared,
    theta: Tensor,
    null_prob: Tensor | None,
    tilt: Tensor,
    ev_post: Tensor,
    code_sigma: Tensor | None,
) -> tuple[Tensor, PR1Result, bool]:
    pr1 = _call_pr1(
        prep, tilt, ev_post, code_sigma=code_sigma, theta=theta, null_prob=null_prob
    )
    if not _has_zero_face(prep, theta, null_prob):
        return tilt, pr1, False
    face_ou = _zero_face_occ_mask(prep, theta, null_prob)
    diff = pr1.next_tilt - tilt
    diff.abs_()
    diff.masked_fill_(~face_ou, 0.0)
    changed = bool((diff > 1e-12).any().item())
    del diff
    if not changed:
        return tilt, pr1, False
    return torch.where(face_ou, pr1.next_tilt, tilt), pr1, True


def _refresh_zero_face_tilts(
    prep: FastPrepared,
    theta: Tensor,
    null_prob: Tensor | None,
    tilt: Tensor,
    ev_post: Tensor,
    code_sigma: Tensor | None,
) -> tuple[Tensor, Tensor, bool]:
    updated, pr1, changed = _refresh_zero_face_tilts_with_pr1(
        prep, theta, null_prob, tilt, ev_post, code_sigma
    )
    return updated, pr1.dual_gap, changed


def _emission_scale_per_unit(
    prep: FastPrepared, batch: int, null_prob: Tensor | None
) -> Tensor:
    nu = prep.ngram.null_unit
    if nu >= 0 and null_prob is not None:
        s_real = (1.0 - null_prob) / (1.0 - prep.ngram.base_null_prob)
        scale = s_real.view(-1, 1, 1).expand(-1, 1, prep.units).clone()
        scale[:, 0, nu] = null_prob
        return scale
    return torch.ones((batch, 1, prep.units), dtype=_F64, device=prep.device)


def _refresh_zero_face_null_grad(
    prep: FastPrepared,
    ev: FastEvaluation,
    theta: Tensor,
    null_prob: Tensor | None,
    w_face: Tensor,
) -> Tensor | None:
    nu = prep.ngram.null_unit
    if ev.null_gradient is None or nu < 0 or null_prob is None:
        return ev.null_gradient
    zero_null = null_prob == 0.0
    if not bool(zero_null.any().item()):
        return ev.null_gradient
    th_null_occ = theta[:, prep.arrays.occ_codes, nu]
    total_g_null = (w_face[:, :, nu] * th_null_occ).sum(dim=1)
    total_real = ev.pieces.sum(dim=0)
    ng_new = ev.null_gradient.clone()
    ng_new[:, zero_null] = 0.0
    ng_new[0, zero_null] = total_g_null[zero_null] - total_real[zero_null]
    return ng_new


def _apply_zero_face_gradient(
    prep: FastPrepared,
    ev: FastEvaluation,
    theta: Tensor,
    null_prob: Tensor | None,
    tilt_ref: Tensor,
) -> FastEvaluation:
    """Analytically update zero-face gradients after Danskin tilt refresh (zero extra E-steps)."""
    if ev.gradient is None or ev.posterior is None:
        return ev
    face_su = theta == 0.0
    nu = prep.ngram.null_unit
    if nu >= 0 and null_prob is not None:
        face_su = face_su.clone()
        face_su[:, :, nu] |= (null_prob == 0.0).unsqueeze(1)
    face_ou = face_su[:, prep.arrays.occ_codes, :]
    valid_face = face_ou & torch.isfinite(ev.posterior)
    w_face = ev.posterior - tilt_ref
    w_face.masked_fill_(~valid_face, 0.0)
    w_face.exp_()
    w_face.masked_fill_(~valid_face, 0.0)
    scale = _emission_scale_per_unit(prep, theta.shape[0], null_prob)
    g_face = torch.zeros_like(ev.gradient)
    codes_exp = prep.arrays.occ_codes.view(1, -1, 1).expand(theta.shape[0], -1, prep.units)
    g_face.scatter_add_(1, codes_exp, w_face * scale)
    grad_new = torch.where(face_su, g_face, ev.gradient)
    ng_new = _refresh_zero_face_null_grad(prep, ev, theta, null_prob, w_face)
    return replace(ev, gradient=grad_new, null_gradient=ng_new)


def _dual_fw_vertex(
    prep: FastPrepared,
    posterior: Tensor,
    zero_face_tilt: Tensor,
    theta: Tensor,
    null_prob: Tensor | None,
    code_sigma: Tensor | None,
) -> Tensor:
    """Vectorized exact convex dual Frank-Wolfe vertex allocating sigma_e to argmax_o q_o(u)."""
    face_ou = _zero_face_occ_mask(prep, theta, null_prob)
    q = posterior.masked_fill(face_ou, 0.0)
    batch = q.shape[0]
    codes_exp = prep.arrays.occ_codes.view(1, -1, 1).expand(batch, -1, prep.units)
    max_q = torch.full((batch, prep.codes, prep.units), -1.0, dtype=_F64, device=prep.device)
    max_q.scatter_reduce_(1, codes_exp, q, reduce="amax", include_self=True)
    is_max = (q == max_q[:, prep.arrays.occ_codes, :]) & (q > 0.0)
    sent = prep.occurrences
    occ_ids = torch.arange(sent, dtype=_I64, device=prep.device).view(1, -1, 1)
    best_occ = torch.full((batch, prep.codes, prep.units), sent, dtype=_I64, device=prep.device)
    best_occ.scatter_reduce_(
        1, codes_exp, torch.where(is_max, occ_ids, sent), reduce="amin", include_self=True
    )
    has_pos = best_occ < sent
    safe_occ = torch.where(has_pos, best_occ, 0)
    sig_t = (
        torch.full((1, prep.codes, prep.units), prep.sigma, dtype=_F64, device=prep.device)
        if code_sigma is None
        else code_sigma.view(1, -1, 1)
    ).expand(batch, -1, prep.units)
    src = torch.where(has_pos & (sig_t > 0.0), sig_t, 0.0)
    vertex = torch.zeros_like(zero_face_tilt)
    vertex.scatter_add_(1, safe_occ, src)
    return torch.where(face_ou, zero_face_tilt, vertex)


def _merge_face_tilts_tiled(
    prep: FastPrepared,
    theta: Tensor,
    null_prob: Tensor | None,
    tilt_old: Tensor,
    tilt_new: Tensor,
    *,
    tile_units: int,
) -> Tensor:
    """Copy only zero-face entries from ``tilt_new`` into ``tilt_old`` without (B, O, U) masks."""
    out = tilt_old.clone()
    nu = prep.ngram.null_unit
    for u0 in range(0, prep.units, tile_units):
        u1 = min(prep.units, u0 + tile_units)
        face_su = (theta[:, :, u0:u1] == 0.0).clone()
        if nu >= u0 and nu < u1 and null_prob is not None:
            face_su[:, :, nu - u0] |= (null_prob == 0.0).unsqueeze(1)
        if bool(face_su.any().item()):
            face_ou = face_su[:, prep.arrays.occ_codes, :]
            out[:, :, u0:u1] = torch.where(face_ou, tilt_new[:, :, u0:u1], out[:, :, u0:u1])
    return out


def _eval_dual_objective(
    prep: FastPrepared,
    theta: Tensor,
    null_prob: Tensor | None,
    lam: Tensor,
    target_pieces: float | Tensor,
    tilt: Tensor,
    *,
    constrain_mean_length: bool,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor, int]:
    lam_t, obj_t, ok_t, probes = _probe_trial_objective(
        prep,
        theta,
        lam,
        target_pieces,
        tilt=tilt,
        run_ids=None,
        constrain_mean_length=constrain_mean_length,
        root_tol=1e-7,
        max_iters=8,
        scratch=scratch,
        null_prob=null_prob,
    )
    bad = ~ok_t | ~torch.isfinite(obj_t)
    return lam_t, torch.where(bad, math.inf, obj_t), probes


def _backtrack_dual_direction(
    prep: FastPrepared,
    th_s: Tensor,
    p_s: Tensor | None,
    lam_s: Tensor,
    tp_s: float | Tensor,
    old_s: Tensor,
    target_d: Tensor,
    etas: tuple[float, ...],
    best_tilt: Tensor,
    best_h: Tensor,
    *,
    constrain_mean_length: bool,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor, int]:
    probes = 0
    for eta in etas:
        cand = target_d if eta == 1.0 else (1.0 - eta) * old_s + eta * target_d
        _, h_cand, p_c = _eval_dual_objective(
            prep,
            th_s,
            p_s,
            lam_s,
            tp_s,
            cand,
            constrain_mean_length=constrain_mean_length,
            scratch=scratch,
        )
        probes += p_c
        better = h_cand < best_h - _ROUNDOFF * best_h.abs().clamp_min(1.0)
        if bool(better.any().item()):
            best_tilt = torch.where(better[:, None, None], cand, best_tilt)
            best_h = torch.where(better, h_cand, best_h)
    return best_tilt, best_h, probes


def _safeguard_dual_stage(
    prep: FastPrepared,
    rem: Tensor,
    th_s: Tensor,
    p_s: Tensor | None,
    lam_s: Tensor,
    tp_s: float | Tensor,
    old_s: Tensor,
    target_s: Tensor,
    etas: tuple[float, ...],
    best_tilt: Tensor,
    best_h: Tensor,
    *,
    constrain_mean_length: bool,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor, int]:
    sub_bt, sub_bh, probes = _backtrack_dual_direction(
        prep,
        th_s.index_select(0, rem),
        None if p_s is None else p_s.index_select(0, rem),
        lam_s.index_select(0, rem),
        _select_target(tp_s, rem, full=False),
        old_s.index_select(0, rem),
        target_s,
        etas,
        best_tilt.index_select(0, rem),
        best_h.index_select(0, rem),
        constrain_mean_length=constrain_mean_length,
        scratch=scratch,
    )
    out_tilt = best_tilt.clone()
    out_h = best_h.clone()
    out_tilt[rem] = sub_bt
    out_h[rem] = sub_bh
    return out_tilt, out_h, probes


def _safeguard_dual_oscillation_raw(
    prep: FastPrepared,
    sub_local: Tensor,
    th: Tensor,
    cur_p: Tensor | None,
    lam: Tensor,
    target_pieces: float | Tensor,
    old_tilt: Tensor,
    prop_tilt: Tensor,
    ev_post: Tensor | None,
    code_sigma: Tensor | None,
    *,
    constrain_mean_length: bool,
    scratch: WorkerScratch,
    h_old_pre: Tensor | None = None,
) -> tuple[Tensor, int]:
    """Guarantee lane-independent monotone convex dual descent H(next) <= H(old) on PR1 updates."""
    th_s = th.index_select(0, sub_local)
    p_s = None if cur_p is None else cur_p.index_select(0, sub_local)
    lam_s = lam.index_select(0, sub_local)
    tp_s = _select_target(target_pieces, sub_local, full=False)
    old_s = old_tilt.index_select(0, sub_local)
    prop_s = prop_tilt.index_select(0, sub_local)
    if h_old_pre is None:
        _, h_old, probes = _eval_dual_objective(
            prep,
            th_s,
            p_s,
            lam_s,
            tp_s,
            old_s,
            constrain_mean_length=constrain_mean_length,
            scratch=scratch,
        )
    else:
        h_old, probes = h_old_pre.index_select(0, sub_local), 0
    best_tilt, best_h, p_one = _backtrack_dual_direction(
        prep,
        th_s,
        p_s,
        lam_s,
        tp_s,
        old_s,
        prop_s,
        (1.0,),
        old_s.clone(),
        h_old.clone(),
        constrain_mean_length=constrain_mean_length,
        scratch=scratch,
    )
    probes += p_one
    margin = _ROUNDOFF * h_old.abs().clamp_min(1.0)
    rem = (best_h >= h_old - margin).nonzero(as_tuple=False).flatten()
    if rem.numel() > 0:
        best_tilt, best_h, p_prop = _safeguard_dual_stage(
            prep,
            rem,
            th_s,
            p_s,
            lam_s,
            tp_s,
            old_s,
            prop_s.index_select(0, rem),
            (0.5, 0.25),
            best_tilt,
            best_h,
            constrain_mean_length=constrain_mean_length,
            scratch=scratch,
        )
        probes += p_prop
        rem = (best_h >= h_old - margin).nonzero(as_tuple=False).flatten()
    if rem.numel() > 0:
        if ev_post is not None:
            post_rem = ev_post.index_select(0, sub_local.index_select(0, rem))
        else:
            ev_rem = e_step(
                prep,
                th_s.index_select(0, rem),
                lam_s.index_select(0, rem),
                tilt=old_s.index_select(0, rem),
                want_grad=False,
                want_post=True,
                zero_face_slots=True,
                scratch=scratch,
                null_prob=None if p_s is None else p_s.index_select(0, rem),
                validate_inputs=False,
            )
            assert ev_rem.posterior is not None
            post_rem = ev_rem.posterior
        s_fw = _dual_fw_vertex(
            prep,
            post_rem,
            prop_s.index_select(0, rem),
            th_s.index_select(0, rem),
            None if p_s is None else p_s.index_select(0, rem),
            code_sigma,
        )
        best_tilt, _, p_fw = _safeguard_dual_stage(
            prep,
            rem,
            th_s,
            p_s,
            lam_s,
            tp_s,
            old_s,
            s_fw,
            (0.25, 0.0625, 0.015625, 0.002),
            best_tilt,
            best_h,
            constrain_mean_length=constrain_mean_length,
            scratch=scratch,
        )
        probes += p_fw
    if sub_local.numel() == prop_tilt.shape[0]:
        return best_tilt, probes
    out = prop_tilt.clone()
    out[sub_local] = best_tilt
    return out, probes


def _safeguard_dual_oscillation(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    sub_local: Tensor,
    chosen_th: Tensor,
    chosen_p: Tensor | None,
    chosen_lam: Tensor,
    target_pieces: float | Tensor,
    old_tilt: Tensor,
    prop_tilt: Tensor,
    *,
    constrain_mean_length: bool,
    scratch: WorkerScratch,
) -> Tensor:
    """Break fixed-key 2-cycles and coupled (theta, tilt) limit cycles at chosen_th."""
    th_s = chosen_th.index_select(0, sub_local)
    p_s = None if chosen_p is None else chosen_p.index_select(0, sub_local)
    lam_s = chosen_lam.index_select(0, sub_local)
    tp_s = _select_target(target_pieces, sub_local, full=False)
    cur_t = old_tilt.index_select(0, sub_local)
    sub_global = idx.index_select(0, sub_local)
    prev_sg = torch.zeros(sub_local.numel(), dtype=_F64, device=prep.device)
    for _ in range(2):
        lam_s, _, sum_gap, cur_t, _, probes = _profiled_dual_step(
            prep,
            sub_global,
            th_s,
            p_s,
            lam_s,
            tp_s,
            cur_t,
            prev_sg,
            constrain_mean_length=constrain_mean_length,
            code_sigma=state.code_sigma,
            scratch=scratch,
        )
        state.e_steps += 1
        state.scalar_probes += probes
        if not bool((sum_gap > 1e-10).any().item()):
            break
    out = prop_tilt.clone()
    out[sub_local] = cur_t
    return out


_SUBNORMAL_FLOOR: float = 1e-300


def _null_prob_map(
    prep: FastPrepared,
    ev: FastEvaluation,
    cur_null: Tensor | None,
    *,
    learn_null: bool,
    max_null: float,
) -> Tensor | None:
    if cur_null is None or not learn_null or prep.ngram.null_unit < 0:
        return cur_null
    e_null = ev.counts[:, :, prep.ngram.null_unit].sum(dim=1)
    e_tot = ev.pieces.sum(dim=0)
    raw = torch.where(e_tot > 0.0, e_null / e_tot.clamp_min(1e-30), cur_null)
    raw = torch.where(raw < _SUBNORMAL_FLOOR, 0.0, raw)
    return raw.clamp(0.0, max_null)


@torch.no_grad()
def solve_lambda_batch(
    prep: FastPrepared,
    theta: Tensor,
    lam_init: Tensor,
    target_pieces: float | Tensor,
    *,
    tilt: Tensor | None = None,
    damp: Tensor | None = None,
    run_ids: Tensor | None = None,
    root_tolerance: float = 1e-9,
    max_iters: int = _NEWTON_MAX_ITERS,
    scratch: WorkerScratch | None = None,
    allow_unexplained: bool = False,
    null_prob: Tensor | None = None,
) -> LambdaSolution:
    """Solve ``E[pieces | lam] == target_pieces`` in lockstep via exact-variance Newton.

    Args:
        prep: Prepared device factors.
        theta: Key tensor ``(B, S, U)``.
        lam_init: Initial multiplier estimate ``(B,)``.
        target_pieces: Desired total expected pieces across selected runs (scalar or ``(B,)``).
        tilt: Optional occurrence tilts ``(B, O, U)``.
        damp: Optional precomputed ``exp(-tilt)`` avoiding redundant ``exp()`` across probes.
        run_ids: Optional selected passage subset.
        root_tolerance: Relative piece tolerance ``|pieces - target| / max(1, target)``.
        max_iters: Maximum safeguarded Newton iterations.
        scratch: Reusable worker scratch pool.
        allow_unexplained: Allow unexplained runs to return ``-inf`` instead of raising.
        null_prob: Optional per-start null probabilities ``(B,)`` for null-enabled n-gram models.

    Returns:
        Converged per-key ``lam``, ``log_z``, ``pieces``, ``variance`` and probe count.

    Examples:
        >>> from cipher_methods.fast_gpu.engine import prepare_ngram
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
        >>> runs = build_runs(["xxxx"], {"x": 0, "xx": 1}, max_code_length=2, boundaries="hidden")
        >>> p = prepare_ngram(lm, runs, 2, device="cpu")
        >>> th = torch.full((1, 2, 1), 0.5, dtype=torch.float64)
        >>> sol = solve_lambda_batch(p, th, torch.zeros(1, dtype=torch.float64), 3.0)
        >>> abs(sol.pieces.item() - 3.0) < 1e-8
        True
    """
    batch = theta.shape[0]
    dev = prep.device
    lam = lam_init.clone()
    tp_all = _target_vec(target_pieces, batch, dev)
    lo = torch.full((batch,), -math.inf, dtype=_F64, device=dev)
    hi = torch.full((batch,), math.inf, dtype=_F64, device=dev)
    log_z = torch.empty(batch, dtype=_F64, device=dev)
    pieces = torch.empty(batch, dtype=_F64, device=dev)
    variance = torch.empty(batch, dtype=_F64, device=dev)
    active = torch.ones(batch, dtype=torch.bool, device=dev)
    tol_abs = (root_tolerance * tp_all.abs().clamp_min(1.0)).clamp_min(1e-12)
    probes = 0

    for it in range(max_iters):
        idx = active.nonzero(as_tuple=False).flatten()
        if idx.numel() == 0:
            break
        full = idx.numel() == batch
        th_sub = theta if full else theta.index_select(0, idx)
        lam_sub = lam if full else lam.index_select(0, idx)
        tp_sub = tp_all if full else tp_all.index_select(0, idx)
        tol_sub = tol_abs if full else tol_abs.index_select(0, idx)
        tilt_sub = _select_opt(tilt, idx, full=full)
        damp_sub = _select_opt(damp, idx, full=full)
        null_sub = _select_opt(null_prob, idx, full=full)
        try:
            res = scalar_probe(
                prep,
                th_sub,
                lam_sub,
                tilt=tilt_sub,
                damp=damp_sub,
                run_ids=run_ids,
                scratch=scratch,
                allow_unexplained=allow_unexplained,
                null_prob=null_sub,
                validate_inputs=False,
            )
        except (NoExplanation, FitNumericalError) as err:
            raise (err if full else _remap_lane_error(err, idx)) from None
        probes += 1
        lz = res.log_z.sum(dim=0)
        pc = res.pieces.sum(dim=0)
        vr = res.variance.sum(dim=0)
        log_z[idx], pieces[idx], variance[idx] = lz, pc, vr

        bad = ~torch.isfinite(lz) | ~torch.isfinite(pc)
        diff = torch.where(bad, 0.0, tp_sub - pc)
        lo_sub = torch.where(~bad & (diff > 0.0), torch.maximum(lo[idx], lam_sub), lo[idx])
        hi_sub = torch.where(~bad & (diff <= 0.0), torch.minimum(hi[idx], lam_sub), hi[idx])
        lo[idx], hi[idx] = lo_sub, hi_sub

        narrow = torch.isfinite(lo_sub) & torch.isfinite(hi_sub) & (
            (hi_sub - lo_sub) <= 1e-13 * lam_sub.abs().clamp_min(1.0)
        )
        done = bad | (diff.abs() <= tol_sub) | narrow
        if bool(done.all().item()) or it + 1 == max_iters:
            break
        still = ~done
        rem = idx[still]
        step_cap = min(8.0, 2.0 * (1.5 ** min(it, 6)))
        lam[rem] = _newton_step(
            lam_sub[still], diff[still], vr[still], lo_sub[still], hi_sub[still], step_cap
        )
        active[idx[done]] = False

    return LambdaSolution(lam=lam, log_z=log_z, pieces=pieces, variance=variance, probes=probes)


def _eval_batch(
    prep: FastPrepared,
    theta: Tensor,
    lam: Tensor,
    target_pieces: float | Tensor,
    *,
    tilt: Tensor | None,
    run_ids: Tensor | None,
    want_grad: bool,
    want_post: bool,
    root_tol: float,
    max_newton: int,
    scratch: WorkerScratch,
    constrain_mean_length: bool = True,
    null_prob: Tensor | None = None,
    zero_face_slots: bool = False,
) -> tuple[FastEvaluation, Tensor, Tensor, int]:
    if not constrain_mean_length:
        lam_zero = torch.zeros_like(lam)
        ev = e_step(
            prep,
            theta,
            lam_zero,
            tilt=tilt,
            run_ids=run_ids,
            want_grad=want_grad,
            want_post=want_post,
            zero_face_slots=zero_face_slots,
            scratch=scratch,
            null_prob=null_prob,
            validate_inputs=False,
        )
        return ev, lam_zero, ev.log_z.sum(dim=0), 0
    sol = solve_lambda_batch(
        prep,
        theta,
        lam,
        target_pieces,
        tilt=tilt,
        run_ids=run_ids,
        root_tolerance=root_tol,
        max_iters=max_newton,
        scratch=scratch,
        null_prob=null_prob,
    )
    ev = e_step(
        prep,
        theta,
        sol.lam,
        tilt=tilt,
        run_ids=run_ids,
        want_grad=want_grad,
        want_post=want_post,
        zero_face_slots=zero_face_slots,
        scratch=scratch,
        null_prob=null_prob,
        validate_inputs=False,
    )
    obj = ev.log_z.sum(dim=0) - sol.lam * target_pieces
    return ev, sol.lam, obj, sol.probes


def _eval_batch_pr1_tiled(
    prep: FastPrepared,
    theta: Tensor,
    lam: Tensor,
    target_pieces: float | Tensor,
    tilt: Tensor,
    *,
    want_grad: bool,
    zero_face_slots: bool,
    apply_face_grad: bool,
    code_sigma: Tensor | None,
    root_tol: float,
    max_newton: int,
    scratch: WorkerScratch,
    constrain_mean_length: bool = True,
    null_prob: Tensor | None = None,
    in_place: bool = False,
) -> tuple[FastEvaluation, PR1Result, Tensor, Tensor, int]:
    if not constrain_mean_length:
        lam_cur = torch.zeros_like(lam)
        probes = 0
    else:
        sol = solve_lambda_batch(
            prep,
            theta,
            lam,
            target_pieces,
            tilt=tilt,
            run_ids=None,
            root_tolerance=root_tol,
            max_iters=max_newton,
            scratch=scratch,
            null_prob=null_prob,
        )
        lam_cur = sol.lam
        probes = sol.probes
    tile_u = choose_pr1_tile_units(prep, theta.shape[0])
    ev, pr = e_step_pr1_tiled(
        prep,
        theta,
        lam_cur,
        tilt,
        tile_units=tile_u,
        code_sigma=code_sigma,
        want_grad=want_grad,
        zero_face_slots=zero_face_slots,
        apply_face_grad=apply_face_grad,
        in_place=in_place,
        scratch=scratch,
        null_prob=null_prob,
        validate_inputs=False,
    )
    obj = (
        ev.log_z.sum(dim=0) - lam_cur * target_pieces
        if constrain_mean_length
        else ev.log_z.sum(dim=0)
    )
    return ev, pr, lam_cur, obj, probes


def _count_map(theta: Tensor, counts: Tensor, pin_mask: Tensor | None = None) -> Tensor:
    eff = counts if pin_mask is None else counts.masked_fill(~pin_mask.unsqueeze(0), 0.0)
    row_sum = eff.sum(dim=1, keepdim=True)
    positive = row_sum > 0.0
    denom = torch.where(positive, row_sum, 1.0)
    ratio = torch.where(positive, eff / denom, theta)
    flushed = torch.where(ratio < _SUBNORMAL_FLOOR, 0.0, ratio)
    f_sum = flushed.sum(dim=1, keepdim=True)
    f_pos = f_sum > 0.0
    return torch.where(f_pos, flushed / torch.where(f_pos, f_sum, 1.0), ratio)


def _zero_face_targets(
    theta: Tensor,
    grad: Tensor,
    glyphs: int,
    tolerance: float,
    map_residual: Tensor | None,
    pin_mask: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor]:
    if pin_mask is None:
        max_g, argmax_g = grad.max(dim=1)  # (B, U)
        exp_g = (theta * grad).sum(dim=1)  # (B, U)
    else:
        pm = pin_mask.unsqueeze(0)
        max_g, argmax_g = grad.masked_fill(~pm, -math.inf).max(dim=1)
        exp_g = torch.where(pm, theta * grad, 0.0).sum(dim=1)
    row_gap = torch.where(torch.isfinite(max_g), (max_g - exp_g).clamp_min(0.0), 0.0) / float(
        glyphs
    )
    best_th = theta.gather(1, argmax_g.unsqueeze(1)).squeeze(1)
    trapped = (best_th < _ZERO_FACE_THRESH) & (row_gap > 0.5 * tolerance)
    lane_hit = trapped.any(dim=1)
    if map_residual is not None:
        lane_hit = lane_hit & (map_residual < 1e-2)
    return argmax_g, trapped, lane_hit


def _null_zero_face_trapped(
    null_prob: Tensor | None,
    null_grad: Tensor | None,
    glyphs: int,
    tolerance: float,
    max_null: float,
    learn_null: bool,
) -> Tensor | None:
    if not learn_null or null_prob is None or null_grad is None:
        return None
    p_gap = null_kkt_gap(null_prob, null_grad, glyphs, max_null)
    return (null_prob < _ZERO_FACE_THRESH) & (p_gap > 0.5 * tolerance)


def _probe_trial_objective(
    prep: FastPrepared,
    cand: Tensor,
    lam_ref: Tensor,
    target_pieces: float | Tensor,
    *,
    tilt: Tensor | None,
    run_ids: Tensor | None,
    constrain_mean_length: bool,
    root_tol: float,
    max_iters: int,
    scratch: WorkerScratch,
    null_prob: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, int]:
    if not constrain_mean_length:
        lam_z = torch.zeros_like(lam_ref)
        lz = log_partition(
            prep,
            cand,
            lam_z,
            tilt=tilt,
            run_ids=run_ids,
            scratch=scratch,
            allow_unexplained=True,
            null_prob=null_prob,
            validate_inputs=False,
        )
        obj = lz.sum(dim=0)
        return lam_z, obj, torch.isfinite(obj), 1
    sol = solve_lambda_batch(
        prep,
        cand,
        lam_ref,
        target_pieces,
        tilt=tilt,
        run_ids=run_ids,
        root_tolerance=root_tol,
        max_iters=max_iters,
        scratch=scratch,
        allow_unexplained=True,
        null_prob=null_prob,
    )
    obj = sol.log_z - sol.lam * target_pieces
    conv = torch.isfinite(obj) & ((sol.pieces - target_pieces).abs() <= 1e-4 * float(prep.glyphs))
    return sol.lam, obj, conv, sol.probes


def _apply_fw_step(
    out_theta: Tensor,
    sub: Tensor,
    trapped: Tensor,
    argmax_g: Tensor,
    gamma: float,
) -> Tensor:
    cand = out_theta.index_select(0, sub).clone()
    sub_trapped = trapped.index_select(0, sub)
    sub_arg = argmax_g.index_select(0, sub)
    scale = torch.where(sub_trapped, 1.0 - gamma, 1.0).to(dtype=_F64).unsqueeze(1)
    cand.mul_(scale)
    add = torch.where(sub_trapped, gamma, 0.0).to(dtype=_F64).unsqueeze(1)
    cand.scatter_add_(1, sub_arg.unsqueeze(1), add)
    return cand


def _probe_fw_subset(
    prep: FastPrepared,
    sub: Tensor,
    cand: Tensor,
    out_lam: Tensor,
    target_pieces: float | Tensor,
    *,
    tilt: Tensor | None,
    run_ids: Tensor | None,
    constrain_mean_length: bool,
    scratch: WorkerScratch,
    cand_p: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, int]:
    try:
        return _probe_trial_objective(
            prep,
            cand,
            out_lam.index_select(0, sub),
            _select_target(target_pieces, sub, full=False),
            tilt=_select_opt(tilt, sub, full=False),
            run_ids=run_ids,
            constrain_mean_length=constrain_mean_length,
            root_tol=1e-5,
            max_iters=3,
            scratch=scratch,
            null_prob=cand_p,
        )
    except (NoExplanation, FitNumericalError) as err:
        raise _remap_lane_error(err, sub) from None


def _profiled_dual_step(
    prep: FastPrepared,
    sub: Tensor,
    cand: Tensor,
    cand_p: Tensor | None,
    cur_lam: Tensor,
    tp_s: float | Tensor,
    cur_tilt: Tensor,
    prev_sum_gap: Tensor,
    *,
    constrain_mean_length: bool,
    code_sigma: Tensor | None,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, int]:
    try:
        if should_tile_pr1(prep, cand.shape[0]):
            ev, pr, nxt_lam, obj_t, probes = _eval_batch_pr1_tiled(
                prep,
                cand,
                cur_lam,
                tp_s,
                cur_tilt,
                want_grad=False,
                zero_face_slots=True,
                apply_face_grad=False,
                code_sigma=code_sigma,
                root_tol=1e-6,
                max_newton=6,
                scratch=scratch,
                constrain_mean_length=constrain_mean_length,
                null_prob=cand_p,
                in_place=False,
            )
        else:
            ev, nxt_lam, obj_t, probes = _eval_batch(
                prep,
                cand,
                cur_lam,
                tp_s,
                tilt=cur_tilt,
                run_ids=None,
                want_grad=False,
                want_post=True,
                zero_face_slots=True,
                root_tol=1e-6,
                max_newton=6,
                scratch=scratch,
                constrain_mean_length=constrain_mean_length,
                null_prob=cand_p,
            )
            assert ev.posterior is not None
            pr = _call_pr1(
                prep,
                cur_tilt,
                ev.posterior,
                code_sigma=code_sigma,
                theta=cand,
                null_prob=cand_p,
                in_place=False,
            )
    except (NoExplanation, FitNumericalError) as err:
        raise _remap_lane_error(err, sub) from None
    sum_gap = (
        pr.dual_gap_sum
        if pr.dual_gap_sum is not None
        else torch.full((cand.shape[0],), math.inf, dtype=_F64, device=prep.device)
    )
    next_tilt = pr.next_tilt
    need_guard = (sum_gap > 1e-10) & (sum_gap >= 0.98 * prev_sum_gap)
    if bool(need_guard.any().item()):
        next_tilt, p_sg = _safeguard_dual_oscillation_raw(
            prep,
            need_guard.nonzero(as_tuple=False).flatten(),
            cand,
            cand_p,
            nxt_lam,
            tp_s,
            cur_tilt,
            next_tilt,
            ev.posterior,
            code_sigma,
            constrain_mean_length=constrain_mean_length,
            scratch=scratch,
            h_old_pre=obj_t,
        )
        probes += p_sg
    return nxt_lam, obj_t, sum_gap, next_tilt, ev.posterior, probes


def _eval_fw_profiled_accept(
    prep: FastPrepared,
    sub: Tensor,
    cand: Tensor,
    cand_p: Tensor | None,
    lam_init: Tensor,
    base_obj: Tensor,
    target_pieces: float | Tensor,
    tilt_sub: Tensor,
    *,
    constrain_mean_length: bool,
    code_sigma: Tensor | None,
    scratch: WorkerScratch,
    max_dual_steps: int = _FW_MAX_DUAL_STEPS,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int]:
    """Certify strict profiled objective J(cand) > H(base) via dual lower bound."""
    tp_s = _select_target(target_pieces, sub, full=False)
    cur_tilt = tilt_sub.clone()
    out_tilt = tilt_sub.clone()
    cur_lam = lam_init.clone()
    out_lam = lam_init.clone()
    probes = 0
    e_steps = 0
    margin = _ROUNDOFF * base_obj.abs().clamp_min(1.0)
    accepted = torch.zeros(sub.numel(), dtype=torch.bool, device=prep.device)
    out_obj = base_obj.clone()
    prev_sum_gap = torch.full((sub.numel(),), math.inf, dtype=_F64, device=prep.device)
    rem_local = torch.arange(sub.numel(), dtype=_I64, device=prep.device)
    for _ in range(max_dual_steps):
        full_r = rem_local.numel() == sub.numel()
        sub_r = sub if full_r else sub.index_select(0, rem_local)
        cand_r = cand if full_r else cand.index_select(0, rem_local)
        cand_p_r = _select_opt(cand_p, rem_local, full=full_r)
        tp_r = _select_target(tp_s, rem_local, full=full_r)
        nxt_lam, obj_t, sum_gap, prop_tilt, _, p_t = _profiled_dual_step(
            prep,
            sub_r,
            cand_r,
            cand_p_r,
            cur_lam,
            tp_r,
            cur_tilt,
            prev_sum_gap,
            constrain_mean_length=constrain_mean_length,
            code_sigma=code_sigma,
            scratch=scratch,
        )
        probes += p_t
        e_steps += 1
        base_r = base_obj if full_r else base_obj.index_select(0, rem_local)
        margin_r = margin if full_r else margin.index_select(0, rem_local)
        lower_j = obj_t - float(prep.glyphs) * sum_gap
        still_possible = torch.isfinite(obj_t) & (obj_t > base_r + margin_r)
        now_ok = still_possible & (lower_j > base_r + margin_r)
        if bool(now_ok.any().item()):
            ok_idx = rem_local[now_ok]
            accepted[ok_idx] = True
            out_obj[ok_idx] = obj_t[now_ok]
            out_lam[ok_idx] = nxt_lam[now_ok]
            out_tilt[ok_idx] = cur_tilt[now_ok]
        keep = still_possible & ~now_ok
        if not bool(keep.any().item()):
            break
        rem_local = rem_local[keep]
        cur_lam = nxt_lam[keep]
        cur_tilt = prop_tilt[keep]
        prev_sum_gap = sum_gap[keep]
    return out_lam, out_obj, out_tilt, accepted, probes, e_steps


def _evaluate_fw_trial(
    prep: FastPrepared,
    sub: Tensor,
    cand: Tensor,
    cand_p: Tensor | None,
    out_lam: Tensor,
    base_obj: Tensor,
    target_pieces: float | Tensor,
    *,
    tilt: Tensor | None,
    run_ids: Tensor | None,
    constrain_mean_length: bool,
    code_sigma: Tensor | None,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor, int, int]:
    if tilt is not None and run_ids is None:
        lam_t, trial_obj, trial_tilt, accept, p_t, e_t = _eval_fw_profiled_accept(
            prep,
            sub,
            cand,
            cand_p,
            out_lam.index_select(0, sub),
            base_obj,
            target_pieces,
            tilt.index_select(0, sub),
            constrain_mean_length=constrain_mean_length,
            code_sigma=code_sigma,
            scratch=scratch,
        )
        return lam_t, trial_obj, trial_tilt, accept, p_t, e_t
    lam_t, trial_obj, conv_t, p_t = _probe_fw_subset(
        prep,
        sub,
        cand,
        out_lam,
        target_pieces,
        tilt=tilt,
        run_ids=run_ids,
        constrain_mean_length=constrain_mean_length,
        scratch=scratch,
        cand_p=cand_p,
    )
    accept = (
        conv_t
        & torch.isfinite(base_obj)
        & (trial_obj > base_obj + _ROUNDOFF * base_obj.abs().clamp_min(1.0))
    )
    return lam_t, trial_obj, None, accept, p_t, 0


def _commit_fw_accept(
    sub: Tensor,
    accept: Tensor,
    cand: Tensor,
    cand_p: Tensor | None,
    lam_t: Tensor,
    trial_obj: Tensor,
    trial_tilt: Tensor | None,
    out_theta: Tensor,
    out_p: Tensor | None,
    out_lam: Tensor,
    out_obj: Tensor,
    out_tilt: Tensor | None,
    escaped: Tensor,
) -> None:
    if not bool(accept.any().item()):
        return
    good = sub[accept]
    out_theta[good] = cand[accept]
    if out_p is not None and cand_p is not None:
        out_p[good] = cand_p[accept]
    out_lam[good] = lam_t[accept]
    out_obj[good] = trial_obj[accept]
    if out_tilt is not None and trial_tilt is not None:
        out_tilt[good] = trial_tilt[accept]
    escaped[good] = True


def _run_fw_fused(
    prep: FastPrepared,
    idx: Tensor,
    trapped: Tensor,
    argmax_g: Tensor,
    p_trapped: Tensor | None,
    target_pieces: float | Tensor,
    *,
    tilt: Tensor | None,
    run_ids: Tensor | None,
    constrain_mean_length: bool,
    max_null: float,
    code_sigma: Tensor | None,
    scratch: WorkerScratch,
    out_theta: Tensor,
    out_p: Tensor | None,
    out_lam: Tensor,
    out_obj: Tensor,
    out_tilt: Tensor | None,
    escaped: Tensor,
) -> tuple[int, int]:
    """Evaluate all FW step sizes in one fused GPU call when ``k_steps * n_idx <= batch``."""
    n_idx = idx.numel()
    k_steps = len(_FW_STEPS)
    sub_all = idx.repeat(k_steps)
    cand_all = torch.cat(
        [_apply_fw_step(out_theta, idx, trapped, argmax_g, g) for g in _FW_STEPS], dim=0
    )
    cand_p_all: Tensor | None = None
    if out_p is not None:
        parts = [_fw_null_candidate(out_p, idx, p_trapped, g, max_null) for g in _FW_STEPS]
        cand_p_all = torch.cat([p for p in parts if p is not None], dim=0)
    lam_t, trial_obj, trial_tilt, accept, probes, e_steps = _evaluate_fw_trial(
        prep,
        sub_all,
        cand_all,
        cand_p_all,
        out_lam,
        out_obj.index_select(0, sub_all),
        target_pieces,
        tilt=tilt,
        run_ids=run_ids,
        constrain_mean_length=constrain_mean_length,
        code_sigma=code_sigma,
        scratch=scratch,
    )
    for g_idx in range(k_steps):
        s0, s1 = g_idx * n_idx, (g_idx + 1) * n_idx
        acc_g = accept[s0:s1] & ~escaped[idx]
        _commit_fw_accept(
            idx,
            acc_g,
            cand_all[s0:s1],
            None if cand_p_all is None else cand_p_all[s0:s1],
            lam_t[s0:s1],
            trial_obj[s0:s1],
            None if trial_tilt is None else trial_tilt[s0:s1],
            out_theta,
            out_p,
            out_lam,
            out_obj,
            out_tilt,
            escaped,
        )
    return probes, e_steps


def _run_fw_sequential(
    prep: FastPrepared,
    idx: Tensor,
    trapped: Tensor,
    argmax_g: Tensor,
    p_trapped: Tensor | None,
    target_pieces: float | Tensor,
    *,
    tilt: Tensor | None,
    run_ids: Tensor | None,
    constrain_mean_length: bool,
    max_null: float,
    code_sigma: Tensor | None,
    scratch: WorkerScratch,
    out_theta: Tensor,
    out_p: Tensor | None,
    out_lam: Tensor,
    out_obj: Tensor,
    out_tilt: Tensor | None,
    escaped: Tensor,
) -> tuple[int, int]:
    """Evaluate FW step sizes sequentially so peak batch never exceeds the admitted wave size."""
    probes = 0
    e_steps = 0
    for gamma in _FW_STEPS:
        rem = idx[~escaped[idx]]
        if rem.numel() == 0:
            break
        cand = _apply_fw_step(out_theta, rem, trapped, argmax_g, gamma)
        cand_p = _fw_null_candidate(out_p, rem, p_trapped, gamma, max_null)
        lam_t, trial_obj, trial_tilt, accept, p_g, e_g = _evaluate_fw_trial(
            prep,
            rem,
            cand,
            cand_p,
            out_lam,
            out_obj.index_select(0, rem),
            target_pieces,
            tilt=tilt,
            run_ids=run_ids,
            constrain_mean_length=constrain_mean_length,
            code_sigma=code_sigma,
            scratch=scratch,
        )
        probes += p_g
        e_steps += e_g
        _commit_fw_accept(
            rem,
            accept,
            cand,
            cand_p,
            lam_t,
            trial_obj,
            trial_tilt,
            out_theta,
            out_p,
            out_lam,
            out_obj,
            out_tilt,
            escaped,
        )
    return probes, e_steps


def _apply_zero_face_escape(
    prep: FastPrepared,
    theta: Tensor,
    grad: Tensor,
    lam: Tensor,
    obj: Tensor,
    target_pieces: float | Tensor,
    *,
    tilt: Tensor | None,
    run_ids: Tensor | None,
    tolerance: float,
    map_residual: Tensor | None = None,
    pin_mask: Tensor | None = None,
    scratch: WorkerScratch,
    constrain_mean_length: bool = True,
    null_prob: Tensor | None = None,
    null_grad: Tensor | None = None,
    learn_null: bool = False,
    max_null: float = MAX_NULL_FRACTION,
    code_sigma: Tensor | None = None,
) -> tuple[Tensor, Tensor | None, Tensor, Tensor, Tensor | None, Tensor, Tensor, int, int]:
    """Revive suppressed coordinates where exact Danskin gradient strictly improves J."""
    argmax_g, trapped, lane_hit = _zero_face_targets(
        theta, grad, prep.glyphs, tolerance, map_residual, pin_mask
    )
    p_trapped = _null_zero_face_trapped(
        null_prob, null_grad, prep.glyphs, tolerance, max_null, learn_null
    )
    if p_trapped is not None:
        lane_hit = lane_hit | p_trapped
    if not bool(lane_hit.any().item()):
        return theta, null_prob, lam, obj, tilt, lane_hit, lane_hit, 0, 0

    idx = lane_hit.nonzero(as_tuple=False).flatten()
    out_theta, out_lam, out_obj = theta.clone(), lam.clone(), obj.clone()
    out_p = None if null_prob is None else null_prob.clone()
    out_tilt = None if tilt is None else tilt.clone()
    escaped = torch.zeros_like(lane_hit)
    runner = _run_fw_fused if idx.numel() * len(_FW_STEPS) <= theta.shape[0] else _run_fw_sequential
    probes, e_steps = runner(
        prep,
        idx,
        trapped,
        argmax_g,
        p_trapped,
        target_pieces,
        tilt=tilt,
        run_ids=run_ids,
        constrain_mean_length=constrain_mean_length,
        max_null=max_null,
        code_sigma=code_sigma,
        scratch=scratch,
        out_theta=out_theta,
        out_p=out_p,
        out_lam=out_lam,
        out_obj=out_obj,
        out_tilt=out_tilt,
        escaped=escaped,
    )
    return out_theta, out_p, out_lam, out_obj, out_tilt, lane_hit, escaped, probes, e_steps


def _fw_null_candidate(
    out_p: Tensor | None,
    sub: Tensor,
    p_trapped: Tensor | None,
    gamma: float,
    max_null: float,
) -> Tensor | None:
    if out_p is None:
        return None
    cand_p = out_p.index_select(0, sub).clone()
    if p_trapped is None:
        return cand_p
    sub_pt = p_trapped.index_select(0, sub)
    return torch.where(sub_pt, (1.0 - gamma) * cand_p + gamma * max_null, cand_p)


def _init_null_prob(
    prep: FastPrepared,
    batch: int,
    config: FastFitConfig,
    null_prob_init: Tensor | None,
) -> tuple[Tensor | None, bool]:
    if prep.ngram.null_unit < 0:
        return None, False
    learn = bool(config.learn_null_fraction)
    hi = config.max_null_fraction if learn else 1.0
    if null_prob_init is None:
        base = prep.ngram.base_null_prob
        if learn and base > config.max_null_fraction:
            raise ValueError(
                f"Initial null_prior ({base}) exceeds max_null_fraction "
                f"({config.max_null_fraction})"
            )
        return torch.full((batch,), base, dtype=_F64, device=prep.device), learn
    arr = null_prob_init.to(device=prep.device, dtype=_F64).contiguous().clone()
    if arr.shape != (batch,):
        raise ValueError(f"null_prob_init must have shape ({batch},), got {tuple(arr.shape)}")
    bad = ~torch.isfinite(arr) | (arr < 0.0) | ((arr > hi) if learn else (arr >= 1.0))
    if bool(bad.any().item()):
        raise ValueError(f"null_prob_init entries must lie in [0.0, {hi}]")
    return arr, learn


def _init_state(
    prep: FastPrepared,
    theta: Tensor,
    config: FastFitConfig,
    tilt_init: Tensor | None,
    lam_init: Tensor | None,
    pin_mask: Tensor | None = None,
    null_prob_init: Tensor | None = None,
    code_sigma: Tensor | None = None,
) -> _LaneState:
    th = theta.unsqueeze(0) if theta.ndim == 2 else theta
    pm = (
        None
        if pin_mask is None
        else pin_mask.to(device=prep.device, dtype=torch.bool).contiguous()
    )
    if pm is not None and tuple(pm.shape) != (prep.codes, prep.units):
        raise ValueError(
            f"pin_mask must have shape ({prep.codes}, {prep.units}), got {tuple(pm.shape)}"
        )
    th_dev = th.to(device=prep.device, dtype=_F64).contiguous()
    fallback = th_dev
    if pm is not None:
        allowed_cnt = pm.sum(dim=0, keepdim=True).clamp_min(1).to(_F64)
        fallback = torch.where(pm, 1.0 / allowed_cnt, 0.0).unsqueeze(0).expand_as(th_dev)
    th = _normalize_simplex(th_dev, fallback, pin_mask=pm)
    batch = th.shape[0]
    tilt = (
        None
        if config.regularization == "none"
        else (
            torch.zeros((batch, prep.occurrences, prep.units), dtype=_F64, device=prep.device)
            if tilt_init is None
            else tilt_init.to(device=prep.device, dtype=_F64).contiguous().clone()
        )
    )
    lam = (
        torch.zeros(batch, dtype=_F64, device=prep.device)
        if lam_init is None
        else lam_init.to(device=prep.device, dtype=_F64).contiguous().clone()
    )
    null_prob, learn_null = _init_null_prob(prep, batch, config, null_prob_init)
    cs_dev: Tensor | None = None
    if code_sigma is not None:
        cs_dev = code_sigma.to(device=prep.device, dtype=_F64).contiguous()
        if cs_dev.shape != (prep.codes,):
            raise ValueError(f"code_sigma must be float64 with shape ({prep.codes},)")
        if bool((~torch.isfinite(cs_dev) | (cs_dev < 0.0)).any().item()):
            raise ValueError("code_sigma entries must be finite and nonnegative")
    init_dual_sum: list[float | None] = (
        [0.0] * batch if config.regularization == "none" else [None] * batch
    )
    return _LaneState(
        theta=th.clone(),
        tilt=tilt,
        lam=lam,
        status=["running"] * batch,
        updates=[0] * batch,
        stable=[0] * batch,
        prev_obj=[0.0] * batch,
        has_prev=[False] * batch,
        fw_escapes=[0] * batch,
        fw_cooldown=[0] * batch,
        fw_rejects=[0] * batch,
        last_kkt=[0.0] * batch,
        last_dual=[0.0] * batch,
        last_dual_sum=init_dual_sum,
        last_held=[0.0] * batch,
        last_map=[0.0] * batch,
        last_change=[math.nan] * batch,
        last_pieces=[0.0] * batch,
        last_obj=[0.0] * batch,
        prev_dual=torch.full((batch,), math.inf, dtype=_F64, device=prep.device),
        dual_stall_streak=torch.zeros(batch, dtype=_I64, device=prep.device),
        dual_safeguard_ttl=torch.zeros(batch, dtype=_I64, device=prep.device),
        pin_mask=pm,
        null_prob=null_prob,
        code_sigma=cs_dev,
        learn_null=learn_null,
        max_null=config.max_null_fraction,
    )


def _active_indices(
    state: _LaneState, dev: torch.device, *, max_updates: int | None = None
) -> Tensor:
    ids = [
        i
        for i, st in enumerate(state.status)
        if st == "running" and (max_updates is None or state.updates[i] < max_updates)
    ]
    return torch.tensor(ids, dtype=_I64, device=dev)


def _active_svrg_indices(
    state: _LaneState,
    anchor: _Stage1Anchor,
    dev: torch.device,
    *,
    max_updates: int | None = None,
) -> Tensor:
    ids = [
        i
        for i, st in enumerate(state.status)
        if st == "running"
        and not anchor.exact_fallback[i]
        and (max_updates is None or state.updates[i] < max_updates)
    ]
    return torch.tensor(ids, dtype=_I64, device=dev)


def _active_exact_fallback_indices(
    state: _LaneState,
    anchor: _Stage1Anchor,
    dev: torch.device,
    *,
    max_updates: int | None = None,
) -> Tensor:
    ids = [
        i
        for i, st in enumerate(state.status)
        if st == "running"
        and anchor.exact_fallback[i]
        and (max_updates is None or state.updates[i] < max_updates)
    ]
    return torch.tensor(ids, dtype=_I64, device=dev)


def _probe_single_lane_failure(
    prep: FastPrepared,
    state: _LaneState,
    i: int,
    *,
    run_ids: Tensor | None,
    want_grad: bool,
    want_post: bool,
    target_pieces: float | Tensor | None,
    constrain_mean_length: bool,
    root_tol: float,
    max_newton: int,
) -> StartStatus | None:
    tilt_i = None if state.tilt is None else state.tilt[i : i + 1]
    null_i = None if state.null_prob is None else state.null_prob[i : i + 1]
    tp_i = (
        float(target_pieces[i].item())
        if isinstance(target_pieces, Tensor)
        else target_pieces
    )
    try:
        if tp_i is not None:
            _eval_batch(
                prep,
                state.theta[i : i + 1],
                state.lam[i : i + 1],
                tp_i,
                tilt=tilt_i,
                run_ids=run_ids,
                want_grad=want_grad,
                want_post=want_post,
                root_tol=root_tol,
                max_newton=max_newton,
                scratch=WorkerScratch(),
                constrain_mean_length=constrain_mean_length,
                null_prob=null_i,
            )
        else:
            e_step(
                prep,
                state.theta[i : i + 1],
                state.lam[i : i + 1],
                tilt=tilt_i,
                run_ids=run_ids,
                want_grad=want_grad,
                want_post=want_post,
                null_prob=null_i,
            )
    except NoExplanation:
        return "support_lost"
    except FitNumericalError:
        return "numerical_failure"
    return None


def _mark_reported_lanes(
    state: _LaneState, idx: Tensor, failed_lanes: tuple[int, ...], flag: StartStatus
) -> int:
    marked = 0
    for local in failed_lanes:
        if 0 <= local < idx.numel():
            lane = int(idx[local].item())
            state.stable[lane] = 0
            state.status[lane] = flag
            marked += 1
    return marked


def _handle_batch_failure(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    error: NoExplanation | FitNumericalError,
    *,
    run_ids: Tensor | None = None,
    want_grad: bool = False,
    want_post: bool = False,
    target_pieces: float | Tensor | None = None,
    constrain_mean_length: bool = False,
    root_tol: float = 1e-4,
    max_newton: int = _NEWTON_MAX_ITERS,
) -> None:
    """Isolate failing lane(s) so healthy lanes in the cohort keep converging."""
    flag: StartStatus = "support_lost" if isinstance(error, NoExplanation) else "numerical_failure"
    if idx.numel() == 1:
        lane = int(idx[0].item())
        state.stable[lane] = 0
        state.status[lane] = flag
        return
    if error.failed_lanes and _mark_reported_lanes(state, idx, error.failed_lanes, flag) > 0:
        return
    marked = 0
    for k in range(idx.numel()):
        i = int(idx[k].item())
        failed = _probe_single_lane_failure(
            prep,
            state,
            i,
            run_ids=run_ids,
            want_grad=want_grad,
            want_post=want_post,
            target_pieces=target_pieces,
            constrain_mean_length=constrain_mean_length,
            root_tol=root_tol,
            max_newton=max_newton,
        )
        if failed is not None:
            state.stable[i] = 0
            state.status[i] = failed
            marked += 1
    if marked == 0:
        for k in range(idx.numel()):
            lane = int(idx[k].item())
            state.stable[lane] = 0
            state.status[lane] = flag


def _joint_kkt_and_map(
    prep: FastPrepared,
    state: _LaneState,
    th: Tensor,
    one_th: Tensor,
    cur_p: Tensor | None,
    one_p: Tensor | None,
    ev: FastEvaluation,
) -> tuple[Tensor, Tensor]:
    map_res = (one_th - th).abs().amax(dim=(1, 2))
    kkt = (
        kkt_gap(th, ev.gradient, prep.glyphs, pin_mask=state.pin_mask)
        if ev.gradient is not None
        else torch.full((th.shape[0],), math.inf, dtype=_F64, device=prep.device)
    )
    if state.learn_null and cur_p is not None and one_p is not None:
        map_res = torch.maximum(map_res, (one_p - cur_p).abs())
        if ev.null_gradient is not None:
            p_kkt = null_kkt_gap(
                cur_p, ev.null_gradient.sum(dim=0), prep.glyphs, state.max_null
            )
            kkt = torch.maximum(kkt, p_kkt)
    return kkt, map_res


def _maybe_fw_escape(
    prep: FastPrepared,
    state: _LaneState,
    chosen_th: Tensor,
    chosen_p: Tensor | None,
    chosen_lam: Tensor,
    chosen_obj: Tensor,
    map_res_now: Tensor,
    target_pieces: float | Tensor,
    config: FastFitConfig,
    *,
    tilt: Tensor | None,
    run_ids: Tensor | None,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor | None, Tensor, Tensor, Tensor | None, Tensor, Tensor]:
    use_face = tilt is not None and run_ids is None
    base_lam = chosen_lam
    if config.constrain_mean_length:
        base_lam, base_obj, _, p_base = _probe_trial_objective(
            prep,
            chosen_th,
            chosen_lam,
            target_pieces,
            tilt=tilt,
            run_ids=run_ids,
            constrain_mean_length=True,
            root_tol=1e-6,
            max_iters=6,
            scratch=scratch,
            null_prob=chosen_p,
        )
        state.scalar_probes += p_base
    else:
        base_lam = torch.zeros_like(chosen_lam)
        base_obj = torch.empty_like(chosen_lam)
    tilt_fw = tilt
    if use_face and tilt is not None and should_tile_pr1(prep, chosen_th.shape[0]):
        tile_u = choose_pr1_tile_units(prep, chosen_th.shape[0])
        ev_fw, pr_fw = e_step_pr1_tiled(
            prep,
            chosen_th,
            base_lam,
            tilt,
            tile_units=tile_u,
            code_sigma=state.code_sigma,
            want_grad=True,
            zero_face_slots=True,
            apply_face_grad=True,
            in_place=False,
            scratch=scratch,
            null_prob=chosen_p,
            validate_inputs=False,
        )
        state.e_steps += 1
        if not config.constrain_mean_length:
            base_obj = ev_fw.log_z.sum(dim=0)
        if pr_fw.face_changed:
            tilt_fw = _merge_face_tilts_tiled(
                prep, chosen_th, chosen_p, tilt, pr_fw.next_tilt, tile_units=tile_u
            )
    else:
        ev_fw = e_step(
            prep,
            chosen_th,
            base_lam,
            tilt=tilt,
            run_ids=run_ids,
            want_grad=True,
            want_post=use_face,
            zero_face_slots=use_face,
            scratch=scratch,
            null_prob=chosen_p,
            validate_inputs=False,
        )
        state.e_steps += 1
        if not config.constrain_mean_length:
            base_obj = ev_fw.log_z.sum(dim=0)
        if use_face and tilt is not None and ev_fw.posterior is not None:
            tilt_fw, _, changed = _refresh_zero_face_tilts(
                prep, chosen_th, chosen_p, tilt, ev_fw.posterior, state.code_sigma
            )
            if changed:
                ev_fw = _apply_zero_face_gradient(prep, ev_fw, chosen_th, chosen_p, tilt_fw)
    assert ev_fw.gradient is not None
    grad_fw = ev_fw.gradient
    ng_fw = None if ev_fw.null_gradient is None else ev_fw.null_gradient.sum(dim=0)
    del ev_fw
    out_th, out_p, out_lam, out_obj, out_tilt, fw_tested, fw_won, p_fw, e_fw = (
        _apply_zero_face_escape(
            prep,
            chosen_th,
            grad_fw,
            base_lam,
            base_obj,
            target_pieces,
            tilt=tilt_fw,
            run_ids=run_ids,
            tolerance=config.tolerance,
            map_residual=map_res_now,
            pin_mask=state.pin_mask,
            scratch=scratch,
            constrain_mean_length=config.constrain_mean_length,
            null_prob=chosen_p,
            null_grad=ng_fw,
            learn_null=state.learn_null,
            max_null=state.max_null,
            code_sigma=state.code_sigma,
        )
    )
    state.scalar_probes += p_fw
    state.e_steps += e_fw
    final_lam = torch.where(fw_won, out_lam, chosen_lam)
    final_obj = torch.where(fw_won, out_obj, chosen_obj)
    return out_th, out_p, final_lam, final_obj, out_tilt, fw_tested, fw_won


def _eval_and_refresh_zero_faces_tiled(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    th: Tensor,
    cur_p: Tensor | None,
    lam: Tensor,
    tp: float | Tensor,
    tilt: Tensor,
    *,
    full: bool,
    want_grad: bool,
    use_face: bool,
    refresh_face: bool,
    root_tol: float,
    max_newton: int,
    constrain_mean_length: bool,
    scratch: WorkerScratch,
) -> tuple[FastEvaluation, Tensor, Tensor, Tensor, PR1Result]:
    ev0, cached_pr1, lam0, obj0, p0 = _eval_batch_pr1_tiled(
        prep,
        th,
        lam,
        tp,
        tilt,
        want_grad=want_grad,
        zero_face_slots=use_face,
        apply_face_grad=refresh_face and use_face,
        code_sigma=state.code_sigma,
        root_tol=root_tol,
        max_newton=max_newton,
        scratch=scratch,
        constrain_mean_length=constrain_mean_length,
        null_prob=cur_p,
        in_place=False,
    )
    state.e_steps += 1
    state.scalar_probes += p0
    if not (refresh_face and use_face and cached_pr1.face_changed):
        return ev0, lam0, obj0, tilt, cached_pr1
    tile_u = choose_pr1_tile_units(prep, th.shape[0])
    tilt_ref = _merge_face_tilts_tiled(
        prep, th, cur_p, tilt, cached_pr1.next_tilt, tile_units=tile_u
    )
    if full and state.tilt is not None:
        state.tilt.copy_(tilt_ref)
        return ev0, lam0, obj0, state.tilt, cached_pr1
    if state.tilt is not None:
        state.tilt[idx] = tilt_ref
    return ev0, lam0, obj0, tilt_ref, cached_pr1


def _eval_and_refresh_zero_faces(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    th: Tensor,
    cur_p: Tensor | None,
    lam: Tensor,
    tp: float | Tensor,
    tilt: Tensor | None,
    *,
    full: bool,
    run_ids: Tensor | None,
    want_grad: bool,
    want_post: bool,
    use_face: bool,
    refresh_face: bool,
    root_tol: float,
    max_newton: int,
    constrain_mean_length: bool,
    scratch: WorkerScratch,
) -> tuple[FastEvaluation, Tensor, Tensor, Tensor | None, PR1Result | None]:
    if want_post and run_ids is None and tilt is not None and should_tile_pr1(prep, th.shape[0]):
        return _eval_and_refresh_zero_faces_tiled(
            prep,
            state,
            idx,
            th,
            cur_p,
            lam,
            tp,
            tilt,
            full=full,
            want_grad=want_grad,
            use_face=use_face,
            refresh_face=refresh_face,
            root_tol=root_tol,
            max_newton=max_newton,
            constrain_mean_length=constrain_mean_length,
            scratch=scratch,
        )
    ev0, lam0, obj0, p0 = _eval_batch(
        prep,
        th,
        lam,
        tp,
        tilt=tilt,
        run_ids=run_ids,
        want_grad=want_grad,
        want_post=want_post,
        zero_face_slots=use_face,
        root_tol=root_tol,
        max_newton=max_newton,
        scratch=scratch,
        constrain_mean_length=constrain_mean_length,
        null_prob=cur_p,
    )
    state.e_steps += 1
    state.scalar_probes += p0
    if not (refresh_face and use_face and tilt is not None and ev0.posterior is not None):
        return ev0, lam0, obj0, tilt, None
    tilt_ref, cached_pr1, face_changed = _refresh_zero_face_tilts_with_pr1(
        prep, th, cur_p, tilt, ev0.posterior, state.code_sigma
    )
    if not face_changed:
        return ev0, lam0, obj0, tilt, cached_pr1
    if full and state.tilt is not None:
        state.tilt.copy_(tilt_ref)
        tilt_out: Tensor = state.tilt
    else:
        if state.tilt is not None:
            state.tilt[idx] = tilt_ref
        tilt_out = tilt_ref
    ev0 = _apply_zero_face_gradient(prep, ev0, th, cur_p, tilt_ref)
    return ev0, lam0, obj0, tilt_out, cached_pr1


def _compute_step_pr1_tilt(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    th: Tensor,
    one: Tensor,
    cur_p: Tensor | None,
    one_p: Tensor | None,
    chosen_th: Tensor,
    chosen_p: Tensor | None,
    chosen_lam: Tensor,
    tp: float | Tensor,
    tilt: Tensor | None,
    ev0: FastEvaluation,
    config: FastFitConfig,
    *,
    use_face: bool,
    update_pr1: bool,
    certify: bool,
    run_ids: Tensor | None,
    fw_won: Tensor,
    scratch: WorkerScratch,
    cached_pr1: PR1Result | None = None,
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    zeros = torch.zeros(idx.numel(), dtype=_F64, device=prep.device)
    has_pr1 = (
        state.tilt is not None
        and tilt is not None
        and update_pr1
        and (cached_pr1 is not None or ev0.posterior is not None)
    )
    if not has_pr1:
        return zeros, (zeros if state.tilt is None else None), None
    assert tilt is not None
    if cached_pr1 is not None:
        pr1 = cached_pr1
    else:
        assert ev0.posterior is not None
        pr1 = _call_pr1(
            prep,
            tilt,
            ev0.posterior,
            code_sigma=state.code_sigma,
            theta=th if use_face else None,
            null_prob=cur_p if use_face else None,
            in_place=False,
        )
    dual = pr1.dual_gap
    dual_sum = pr1.dual_gap_sum
    next_tilt = pr1.next_tilt
    if certify and run_ids is None:
        step_map = (one - th).abs().amax(dim=(1, 2))
        if state.learn_null and cur_p is not None and one_p is not None:
            step_map = torch.maximum(step_map, (one_p - cur_p).abs())
        prev_d = state.prev_dual.index_select(0, idx)
        ttl = state.dual_safeguard_ttl.index_select(0, idx)
        near_cycle = step_map <= 1e-3
        improved = dual < 0.99 * prev_d
        stalled_now = (dual > config.tolerance) & ~improved & near_cycle & ~fw_won
        streak = torch.where(stalled_now, state.dual_stall_streak.index_select(0, idx) + 1, 0)
        state.dual_stall_streak[idx] = streak
        newly_stalled = streak >= 4
        guard = (
            (dual > config.tolerance)
            & near_cycle
            & (newly_stalled | (ttl > 0))
            & ~fw_won
        )
        next_ttl = torch.where(newly_stalled | guard, 4, (ttl - 1).clamp_min(0))
        next_ttl = torch.where((dual <= config.tolerance) | ~near_cycle, 0, next_ttl)
        state.dual_safeguard_ttl[idx] = next_ttl
        if bool(guard.any().item()):
            next_tilt = _safeguard_dual_oscillation(
                prep,
                state,
                idx,
                guard.nonzero(as_tuple=False).flatten(),
                chosen_th,
                chosen_p,
                chosen_lam,
                tp,
                tilt,
                next_tilt,
                constrain_mean_length=config.constrain_mean_length,
                scratch=scratch,
            )
        next_best = torch.where(
            near_cycle & ~fw_won, torch.minimum(prev_d, dual), math.inf
        )
        state.prev_dual[idx] = next_best
    return dual, dual_sum, next_tilt


def _fw_eligible_subset(
    state: _LaneState,
    idx_list: list[int],
    map_res_now: Tensor,
    chosen_p: Tensor | None,
    *,
    has_tilt: bool,
    device: torch.device,
) -> tuple[list[int], Tensor]:
    """Identify FW-eligible local lanes while enforcing per-lane failure cooldown."""
    map_list = _cpu_floats(map_res_now)
    p_list = None if chosen_p is None else _cpu_floats(chosen_p)
    elig_locals: list[int] = []
    eff_vals: list[float] = []
    for local, lane in enumerate(idx_list):
        mr = map_list[local]
        if mr >= 1e-3:
            state.fw_cooldown[lane] = 0
            state.fw_rejects[lane] = 0
        if state.fw_cooldown[lane] > 0:
            state.fw_cooldown[lane] -= 1
            continue
        d_sum = state.last_dual_sum[lane]
        d_sum_val = math.inf if d_sum is None else d_sum
        code_ok = (mr < 1e-3 and d_sum_val <= 1e-3) if has_tilt else (mr < 1e-2)
        null_ok = (
            state.learn_null
            and p_list is not None
            and p_list[local] < _ZERO_FACE_THRESH
            and (d_sum_val <= 1e-2 if has_tilt else True)
        )
        if code_ok or null_ok:
            elig_locals.append(local)
            eff_vals.append(mr if code_ok else 1.0)
    return elig_locals, torch.tensor(eff_vals, dtype=_F64, device=device)


def _update_fw_cooldowns(
    state: _LaneState,
    idx_list: list[int],
    elig_locals: list[int],
    fw_tested: Tensor,
    sub_won: Tensor,
) -> bool:
    tested_list, won_list = _cpu_bool_rows2(fw_tested, sub_won)
    any_won = False
    for pos, local in enumerate(elig_locals):
        lane = idx_list[local]
        if won_list[pos]:
            state.fw_cooldown[lane] = 0
            state.fw_rejects[lane] = 0
            any_won = True
        elif tested_list[pos]:
            state.fw_rejects[lane] += 1
            shift = min(state.fw_rejects[lane] - 1, 2)
            state.fw_cooldown[lane] = min(_FW_MAX_COOLDOWN_CHECKS, _FW_COOLDOWN_CHECKS << shift)
    return any_won


def _merge_subset_fw_outputs(
    fw_loc: Tensor,
    sub_won: Tensor,
    all_elig: bool,
    chosen_th: Tensor,
    chosen_p: Tensor | None,
    chosen_lam: Tensor,
    chosen_obj: Tensor,
    chosen_tilt: Tensor | None,
    fw_tilt_base: Tensor | None,
    out_th: Tensor,
    out_p: Tensor | None,
    out_lam: Tensor,
    out_obj: Tensor,
    fw_tilt_out: Tensor | None,
) -> tuple[Tensor, Tensor | None, Tensor, Tensor, Tensor | None, Tensor]:
    if all_elig:
        merged_tilt = chosen_tilt
        if fw_tilt_out is not None and fw_tilt_base is not None:
            merged_tilt = torch.where(sub_won[:, None, None], fw_tilt_out, fw_tilt_base)
        return out_th, out_p, out_lam, out_obj, merged_tilt, sub_won
    fw_won = torch.zeros(chosen_th.shape[0], dtype=torch.bool, device=chosen_th.device)
    won_loc = fw_loc[sub_won]
    fw_won[won_loc] = True
    res_th = chosen_th.clone()
    res_th[won_loc] = out_th[sub_won]
    res_p = None if chosen_p is None else chosen_p.clone()
    if res_p is not None and out_p is not None:
        res_p[won_loc] = out_p[sub_won]
    res_lam = chosen_lam.clone()
    res_lam[won_loc] = out_lam[sub_won]
    res_obj = chosen_obj.clone()
    res_obj[won_loc] = out_obj[sub_won]
    res_tilt = chosen_tilt
    if fw_tilt_out is not None and fw_tilt_base is not None:
        res_tilt = fw_tilt_base.clone()
        res_tilt[won_loc] = fw_tilt_out[sub_won]
    return res_th, res_p, res_lam, res_obj, res_tilt, fw_won


def _run_subset_fw_escape(
    prep: FastPrepared,
    state: _LaneState,
    idx_list: list[int],
    elig_locals: list[int],
    sub_eff_map: Tensor,
    chosen_th: Tensor,
    chosen_p: Tensor | None,
    chosen_lam: Tensor,
    chosen_obj: Tensor,
    chosen_tilt: Tensor | None,
    tp: float | Tensor,
    config: FastFitConfig,
    *,
    tilt: Tensor | None,
    run_ids: Tensor | None,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor | None, Tensor, Tensor, Tensor | None, Tensor]:
    """Run Frank-Wolfe zero-face escape strictly on the eligible lane subset."""
    n_act = chosen_th.shape[0]
    all_elig = len(elig_locals) == n_act
    fw_loc = torch.tensor(elig_locals, dtype=_I64, device=prep.device)
    fw_tilt_base = chosen_tilt if chosen_tilt is not None else tilt
    sub_th = chosen_th if all_elig else chosen_th.index_select(0, fw_loc)
    sub_p = _select_opt(chosen_p, fw_loc, full=all_elig)
    sub_lam = chosen_lam if all_elig else chosen_lam.index_select(0, fw_loc)
    sub_obj = chosen_obj if all_elig else chosen_obj.index_select(0, fw_loc)
    sub_tp = _select_target(tp, fw_loc, full=all_elig)
    sub_tilt = _select_opt(fw_tilt_base, fw_loc, full=all_elig)
    out_th, out_p, out_lam, out_obj, fw_tilt_out, fw_tested, sub_won = _maybe_fw_escape(
        prep,
        state,
        sub_th,
        sub_p,
        sub_lam,
        sub_obj,
        sub_eff_map,
        sub_tp,
        config,
        tilt=sub_tilt,
        run_ids=run_ids,
        scratch=scratch,
    )
    if not _update_fw_cooldowns(state, idx_list, elig_locals, fw_tested, sub_won):
        return (
            chosen_th,
            chosen_p,
            chosen_lam,
            chosen_obj,
            chosen_tilt,
            torch.zeros(n_act, dtype=torch.bool, device=prep.device),
        )
    return _merge_subset_fw_outputs(
        fw_loc,
        sub_won,
        all_elig,
        chosen_th,
        chosen_p,
        chosen_lam,
        chosen_obj,
        chosen_tilt,
        fw_tilt_base,
        out_th,
        out_p,
        out_lam,
        out_obj,
        fw_tilt_out,
    )


def _step_em(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    target_pieces: float | Tensor,
    config: FastFitConfig,
    *,
    run_ids: Tensor | None,
    root_tol: float,
    max_newton: int,
    update_pr1: bool,
    certify: bool,
    check_zero_face: bool,
    prev_theta: Tensor | None,
    prev_null_prob: Tensor | None,
    prev_obj: Tensor | None,
    step: int,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor | None, Tensor]:
    full = idx.numel() == state.theta.shape[0]
    idx_list = _cpu_ints(idx)
    th = state.theta if full else state.theta.index_select(0, idx)
    lam = state.lam if full else state.lam.index_select(0, idx)
    tp = _select_target(target_pieces, idx, full=full)
    cur_p = _select_opt(state.null_prob, idx, full=full)
    tilt = _select_opt(state.tilt, idx, full=full)

    want_post = tilt is not None and (update_pr1 or certify)
    use_face = want_post and run_ids is None
    ev0, lam0, obj0, tilt, cached_pr1 = _eval_and_refresh_zero_faces(
        prep,
        state,
        idx,
        th,
        cur_p,
        lam,
        tp,
        tilt,
        full=full,
        run_ids=run_ids,
        want_grad=certify or (config.zero_face_escape and check_zero_face),
        want_post=want_post,
        use_face=use_face,
        refresh_face=certify,
        root_tol=root_tol,
        max_newton=max_newton,
        constrain_mean_length=config.constrain_mean_length,
        scratch=scratch,
    )

    one = _count_map(th, ev0.counts, pin_mask=state.pin_mask)
    one_p = _null_prob_map(
        prep, ev0, cur_p, learn_null=state.learn_null, max_null=state.max_null
    )
    chosen_th, chosen_p, chosen_lam, chosen_obj = one, one_p, lam0, obj0
    chosen_tilt: Tensor | None = None


    fw_won = torch.zeros(idx.numel(), dtype=torch.bool, device=prep.device)
    if config.zero_face_escape and check_zero_face and ev0.gradient is not None:
        _, map_res_now = _joint_kkt_and_map(prep, state, th, one, cur_p, one_p, ev0)
        elig_locals, sub_eff_map = _fw_eligible_subset(
            state, idx_list, map_res_now, chosen_p, has_tilt=(tilt is not None), device=prep.device
        )
        if elig_locals:
            chosen_th, chosen_p, chosen_lam, chosen_obj, chosen_tilt, fw_won = (
                _run_subset_fw_escape(
                    prep,
                    state,
                    idx_list,
                    elig_locals,
                    sub_eff_map,
                    chosen_th,
                    chosen_p,
                    chosen_lam,
                    chosen_obj,
                    chosen_tilt,
                    tp,
                    config,
                    tilt=tilt,
                    run_ids=run_ids,
                    scratch=scratch,
                )
            )

    dual, dual_sum, next_tilt = _compute_step_pr1_tilt(
        prep,
        state,
        idx,
        th,
        one,
        cur_p,
        one_p,
        chosen_th,
        chosen_p,
        chosen_lam,
        tp,
        tilt,
        ev0,
        config,
        use_face=use_face,
        update_pr1=update_pr1,
        certify=certify,
        run_ids=run_ids,
        fw_won=fw_won,
        scratch=scratch,
        cached_pr1=cached_pr1,
    )
    if next_tilt is not None and chosen_tilt is not None:
        jumped_any = fw_won
        if bool(jumped_any.any().item()):
            next_tilt = torch.where(jumped_any[:, None, None], chosen_tilt, next_tilt)

    prev_th_out = state.theta.clone()
    prev_p_out = None if state.null_prob is None else state.null_prob.clone()
    fw_list = _record_step_metrics(
        prep,
        state,
        idx_list,
        prev_th_out if full else th,
        one,
        prev_p_out if full else cur_p,
        one_p,
        ev0,
        obj0,
        dual,
        tp,
        config,
        certify,
        fw_won,
        dual_sum=dual_sum,
    )
    next_tilt, chosen_lam = _maybe_refine_pr1_inner(
        prep,
        state,
        idx,
        idx_list,
        chosen_th,
        chosen_p,
        chosen_lam,
        tp,
        next_tilt,
        config,
        use_face=use_face,
        update_pr1=update_pr1,
        run_ids=run_ids,
        root_tol=root_tol,
        max_newton=max_newton,
        scratch=scratch,
    )
    _commit_em_step(
        state, idx, idx_list, chosen_th, chosen_p, chosen_lam, lam0, next_tilt, fw_list
    )
    out_obj = torch.zeros(state.theta.shape[0], dtype=_F64, device=prep.device)
    out_obj[idx] = obj0
    return prev_th_out, prev_p_out, out_obj


def _refine_pr1_inner_loop(
    prep: FastPrepared,
    state: _LaneState,
    th: Tensor,
    null_prob: Tensor | None,
    lam: Tensor,
    tp: float | Tensor,
    tilt: Tensor,
    config: FastFitConfig,
    *,
    use_face: bool,
    run_ids: Tensor | None,
    root_tol: float,
    max_newton: int,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor]:
    cur_tilt = tilt
    cur_lam = lam
    for _ in range(config.pr1_inner_steps - 1):
        if run_ids is None and should_tile_pr1(prep, th.shape[0]):
            _, pr1_in, cur_lam, _, p_in = _eval_batch_pr1_tiled(
                prep,
                th,
                cur_lam,
                tp,
                cur_tilt,
                want_grad=False,
                zero_face_slots=use_face,
                apply_face_grad=False,
                code_sigma=state.code_sigma,
                root_tol=root_tol,
                max_newton=max_newton,
                scratch=scratch,
                constrain_mean_length=config.constrain_mean_length,
                null_prob=null_prob,
                in_place=False,
            )
            state.e_steps += 1
            state.scalar_probes += p_in
            cur_tilt = pr1_in.next_tilt
            continue
        ev_in, cur_lam, _, p_in = _eval_batch(
            prep,
            th,
            cur_lam,
            tp,
            tilt=cur_tilt,
            run_ids=run_ids,
            want_grad=False,
            want_post=True,
            zero_face_slots=use_face,
            root_tol=root_tol,
            max_newton=max_newton,
            scratch=scratch,
            constrain_mean_length=config.constrain_mean_length,
            null_prob=null_prob,
        )
        state.e_steps += 1
        state.scalar_probes += p_in
        assert ev_in.posterior is not None
        pr1_in = _call_pr1(
            prep,
            cur_tilt,
            ev_in.posterior,
            code_sigma=state.code_sigma,
            theta=th if use_face else None,
            null_prob=null_prob if use_face else None,
            in_place=False,
        )
        cur_tilt = pr1_in.next_tilt
    return cur_tilt, cur_lam


def _maybe_refine_pr1_inner(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    idx_list: list[int],
    chosen_th: Tensor,
    chosen_p: Tensor | None,
    chosen_lam: Tensor,
    tp: float | Tensor,
    next_tilt: Tensor | None,
    config: FastFitConfig,
    *,
    use_face: bool,
    update_pr1: bool,
    run_ids: Tensor | None,
    root_tol: float,
    max_newton: int,
    scratch: WorkerScratch,
) -> tuple[Tensor | None, Tensor]:
    if config.pr1_inner_steps <= 1 or not update_pr1 or next_tilt is None or state.tilt is None:
        return next_tilt, chosen_lam
    running_locals = [
        local for local, lane in enumerate(idx_list) if state.status[lane] == "running"
    ]
    if not running_locals:
        return next_tilt, chosen_lam
    if len(running_locals) == len(idx_list):
        return _refine_pr1_inner_loop(
            prep,
            state,
            chosen_th,
            chosen_p,
            chosen_lam,
            tp,
            next_tilt,
            config,
            use_face=use_face,
            run_ids=run_ids,
            root_tol=root_tol,
            max_newton=max_newton,
            scratch=scratch,
        )
    loc = torch.tensor(running_locals, dtype=_I64, device=idx.device)
    sub_tp = tp.index_select(0, loc) if isinstance(tp, Tensor) else tp
    ref_tilt, ref_lam = _refine_pr1_inner_loop(
        prep,
        state,
        chosen_th.index_select(0, loc),
        None if chosen_p is None else chosen_p.index_select(0, loc),
        chosen_lam.index_select(0, loc),
        sub_tp,
        next_tilt.index_select(0, loc),
        config,
        use_face=use_face,
        run_ids=run_ids,
        root_tol=root_tol,
        max_newton=max_newton,
        scratch=scratch,
    )
    out_tilt = next_tilt.clone()
    out_lam = chosen_lam.clone()
    out_tilt.index_copy_(0, loc, ref_tilt)
    out_lam.index_copy_(0, loc, ref_lam)
    return out_tilt, out_lam


def _bump_commit_counters(
    state: _LaneState,
    idx_list: list[int],
    running_locals: list[int],
    fw_list: list[bool],
) -> None:
    for local in running_locals:
        lane = idx_list[local]
        state.updates[lane] += 1
        if fw_list[local]:
            state.fw_escapes[lane] += 1


def _commit_em_step(
    state: _LaneState,
    idx: Tensor,
    idx_list: list[int],
    chosen_th: Tensor,
    chosen_p: Tensor | None,
    chosen_lam: Tensor,
    lam0: Tensor,
    next_tilt: Tensor | None,
    fw_list: list[bool],
) -> None:
    running_locals = [
        local for local, lane in enumerate(idx_list) if state.status[lane] == "running"
    ]
    stationary_locals = [
        local for local, lane in enumerate(idx_list) if state.status[lane] == "stationary"
    ]
    if stationary_locals:
        st_loc = torch.tensor(stationary_locals, dtype=_I64, device=idx.device)
        state.lam[idx.index_select(0, st_loc)] = lam0.index_select(0, st_loc)
    if not running_locals:
        return
    all_running = len(running_locals) == len(idx_list)
    if all_running:
        run_idx = idx
        sel_th, sel_p, sel_lam, sel_tilt = chosen_th, chosen_p, chosen_lam, next_tilt
    else:
        loc = torch.tensor(running_locals, dtype=_I64, device=idx.device)
        run_idx = idx.index_select(0, loc)
        sel_th = chosen_th.index_select(0, loc)
        sel_p = None if chosen_p is None else chosen_p.index_select(0, loc)
        sel_lam = chosen_lam.index_select(0, loc)
        sel_tilt = None if next_tilt is None else next_tilt.index_select(0, loc)
    state.theta[run_idx] = sel_th
    if state.learn_null and state.null_prob is not None and sel_p is not None:
        state.null_prob[run_idx] = sel_p.clone()
    state.lam[run_idx] = sel_lam
    if state.tilt is not None and sel_tilt is not None:
        state.tilt[run_idx] = sel_tilt
    _bump_commit_counters(state, idx_list, running_locals, fw_list)


def _all_within_tolerance(values: tuple[float, ...], tolerance: float) -> bool:
    return all(math.isfinite(v) and v <= tolerance for v in values)


def _update_lane_certificate(
    state: _LaneState,
    i: int,
    *,
    cur_obj: float,
    pieces_v: float,
    kkt_v: float,
    dual_v: float,
    dual_sum_v: float | None,
    held_v: float,
    map_v: float,
    glyphs: int,
    tolerance: float,
    escaped: bool,
) -> None:
    had_prev = state.has_prev[i]
    change = abs(cur_obj - state.prev_obj[i]) / float(glyphs) if had_prev else math.nan
    state.prev_obj[i] = cur_obj
    state.has_prev[i] = True
    state.last_obj[i] = cur_obj
    state.last_pieces[i] = pieces_v
    state.last_kkt[i] = kkt_v
    state.last_dual[i] = dual_v
    state.last_dual_sum[i] = dual_sum_v
    state.last_held[i] = held_v
    state.last_map[i] = map_v
    state.last_change[i] = change
    required_finite = (cur_obj, pieces_v, kkt_v, dual_v, held_v, map_v)
    bad_dsum = dual_sum_v is not None and not math.isfinite(dual_sum_v)
    if (
        not all(math.isfinite(v) for v in required_finite)
        or bad_dsum
        or (had_prev and not math.isfinite(change))
    ):
        state.stable[i] = 0
        state.status[i] = "numerical_failure"
        return
    if escaped:
        state.stable[i] = 0
        return
    qualifies = had_prev and _all_within_tolerance(
        (kkt_v, dual_v, held_v, map_v, change), tolerance
    )
    state.stable[i] = state.stable[i] + 1 if qualifies else 0
    if state.stable[i] >= _STABLE_REQUIRED:
        state.status[i] = "stationary"


def _record_step_metrics(
    prep: FastPrepared,
    state: _LaneState,
    idx_list: list[int],
    th: Tensor,
    one: Tensor,
    cur_p: Tensor | None,
    one_p: Tensor | None,
    ev0: FastEvaluation,
    obj0: Tensor,
    dual: Tensor,
    target_pieces: float | Tensor,
    config: FastFitConfig,
    certify: bool,
    fw_won: Tensor,
    *,
    dual_sum: Tensor | None = None,
) -> list[bool]:
    fw_list = [bool(v) for v in fw_won.detach().cpu().numpy()]
    if not certify:
        return fw_list
    pieces_sum = ev0.pieces.sum(dim=0)
    held = (
        (pieces_sum - target_pieces).abs() / float(prep.glyphs)
        if config.constrain_mean_length
        else torch.zeros_like(pieces_sum)
    )
    kkt, map_res = _joint_kkt_and_map(prep, state, th, one, cur_p, one_p, ev0)
    obj_l, pcs_l, kkt_l, dual_l, held_l, map_l = _cpu_float_rows(
        (obj0, pieces_sum, kkt, dual, held, map_res)
    )
    dsum_l = None if dual_sum is None else _cpu_floats(dual_sum)
    for local, i in enumerate(idx_list):
        _update_lane_certificate(
            state,
            i,
            cur_obj=float(obj_l[local]),
            pieces_v=float(pcs_l[local]),
            kkt_v=float(kkt_l[local]),
            dual_v=float(dual_l[local]),
            dual_sum_v=None if dsum_l is None else float(dsum_l[local]),
            held_v=float(held_l[local]),
            map_v=float(map_l[local]),
            glyphs=prep.glyphs,
            tolerance=config.tolerance,
            escaped=fw_list[local],
        )
    return fw_list


_PR1_LOW: float = 1e-300
_PR1_HIGH: float = 1.0 - 1e-15


def _compute_pr1_logits(posterior: Tensor, tilt: Tensor) -> Tensor:
    """Compute exact PR1 rolling logit scores matching kernels.cu clamp_logit(q) + d."""
    clipped = posterior.clamp(min=_PR1_LOW, max=_PR1_HIGH)
    scores = torch.log(clipped / (1.0 - clipped)) + tilt
    return torch.where(posterior > 0.0, scores, -math.inf)


def _batch_occ_indices(prep: FastPrepared, run_ids: Sequence[int]) -> Tensor:
    occ_off = prep.arrays.run_occ_offsets
    parts = [
        torch.arange(occ_off[r], occ_off[r + 1], dtype=_I64, device=prep.device)
        for r in run_ids
        if occ_off[r + 1] > occ_off[r]
    ]
    if not parts:
        return torch.empty(0, dtype=_I64, device=prep.device)
    return torch.cat(parts)


def _aggregate_run_code_counts(prep: FastPrepared, posterior: Tensor) -> Tensor:
    """Sum occurrence posteriors into sparse (B, R_rc, U) per-(run, code) anchor counts."""
    rc_n = int(prep.arrays.run_code_ids.numel())
    out = torch.zeros((posterior.shape[0], rc_n, prep.units), dtype=_F64, device=prep.device)
    out.index_add_(1, prep.arrays.occ_to_run_code, posterior)
    return out


def _gather_anchor_batch_counts(
    prep: FastPrepared,
    run_code_counts: Tensor,
    idx: Tensor,
    run_ids: Sequence[int],
    *,
    full: bool,
) -> Tensor:
    """Extract exact anchor batch counts C_S(bar x) from sparse per-(run, code) cache."""
    rc_off = prep.arrays.run_code_offsets
    parts = [
        torch.arange(rc_off[r], rc_off[r + 1], dtype=_I64, device=prep.device)
        for r in run_ids
        if rc_off[r + 1] > rc_off[r]
    ]
    batch_n = run_code_counts.shape[0] if full else idx.numel()
    out = torch.zeros((batch_n, prep.codes, prep.units), dtype=_F64, device=prep.device)
    if not parts:
        return out
    rc_sel = torch.cat(parts)
    code_sel = prep.arrays.run_code_ids.index_select(0, rc_sel)
    rc_sub = run_code_counts if full else run_code_counts.index_select(0, idx)
    out.index_add_(1, code_sel, rc_sub.index_select(1, rc_sel))
    return out


def _svrg_raw_counts(
    anchor_counts: Tensor,
    cur_batch_counts: Tensor,
    anc_batch_counts: Tensor,
    n_runs: int,
    k_runs: int,
) -> Tensor:
    """Unbiased Horvitz-Thompson SVRG count estimator before nonnegative/anchor floor."""
    scale = float(n_runs) / float(k_runs)
    return anchor_counts + scale * (cur_batch_counts - anc_batch_counts)


def _apply_anchor_count_floor(
    raw_vr: Tensor,
    anchor_counts: Tensor,
    floor: float,
    pin_mask: Tensor | None,
) -> Tensor:
    """Apply Stage-1 anchor-count support floor on allowed entries, keeping structural zeros."""
    lower = (floor * anchor_counts).clamp_min(0.0) if floor > 0.0 else torch.zeros_like(raw_vr)
    c_star = torch.maximum(raw_vr, lower)
    if pin_mask is not None:
        c_star = c_star.masked_fill(~pin_mask.unsqueeze(0), 0.0)
    return c_star


def _null_prob_from_counts(
    prep: FastPrepared,
    counts: Tensor,
    cur_null: Tensor | None,
    *,
    learn_null: bool,
    max_null: float,
) -> Tensor | None:
    if cur_null is None or not learn_null or prep.ngram.null_unit < 0:
        return cur_null
    tot = counts.sum(dim=(1, 2))
    null_mass = counts[:, :, prep.ngram.null_unit].sum(dim=1)
    raw = torch.where(tot > 0.0, null_mass / tot.clamp_min(1e-30), cur_null)
    raw = torch.where(raw < _SUBNORMAL_FLOOR, 0.0, raw)
    return raw.clamp(0.0, max_null)


def _mdl_surprise_mask(
    prep: FastPrepared,
    post_s: Tensor,
    cached_h: Tensor,
    d_plus: Tensor,
    occ_s: Tensor,
    code_sigma: Tensor | None,
    tolerance: float,
) -> Tensor:
    """Flag MDL lanes where zero-to-positive sampled posteriors with d+=0 exceed G * tol."""
    if occ_s.numel() == 0:
        return torch.zeros(post_s.shape[0], dtype=torch.bool, device=prep.device)
    q_s = post_s.index_select(1, occ_s)
    h_s = cached_h.index_select(1, occ_s)
    dp_s = d_plus.index_select(1, occ_s)
    surp_q = torch.where(torch.isneginf(h_s) & (dp_s == 0.0) & (q_s > 0.0), q_s, 0.0)
    if not bool((surp_q > 0.0).any().item()):
        return torch.zeros(post_s.shape[0], dtype=torch.bool, device=prep.device)
    codes_s = prep.arrays.occ_codes.index_select(0, occ_s)
    idx_exp = codes_s.view(1, -1, 1).expand(post_s.shape[0], -1, prep.units)
    max_q = torch.zeros((post_s.shape[0], prep.codes, prep.units), dtype=_F64, device=prep.device)
    max_q.scatter_reduce_(1, idx_exp, surp_q, reduce="amax", include_self=True)
    sig = prep.sigma if code_sigma is None else code_sigma.view(1, -1, 1)
    score = (max_q * sig).sum(dim=(1, 2))
    return score > float(prep.glyphs) * float(tolerance)


def _restore_logit_slice(
    anchor: _Stage1Anchor,
    lanes: Tensor,
    occ_p: Tensor,
    old_slice: Tensor | None,
    local_mask: Tensor | None = None,
) -> None:
    if anchor.logit_cache is None or old_slice is None or occ_p.numel() == 0:
        return
    if local_mask is None:
        anchor.logit_cache[lanes[:, None], occ_p[None, :], :] = old_slice
        return
    if bool(local_mask.any().item()):
        sub_lanes = lanes[local_mask]
        anchor.logit_cache[sub_lanes[:, None], occ_p[None, :], :] = old_slice[local_mask]


def _validate_svrg_proposal(
    nxt_th: Tensor,
    nxt_p: Tensor | None,
    d_plus: Tensor | None,
) -> Tensor:
    ok = torch.isfinite(nxt_th).all(dim=(1, 2)) & (nxt_th >= 0.0).all(dim=(1, 2))
    if nxt_p is not None:
        ok = ok & torch.isfinite(nxt_p) & (nxt_p >= 0.0) & (nxt_p < 1.0)
    if d_plus is not None:
        ok = ok & torch.isfinite(d_plus).all(dim=(1, 2)) & (d_plus >= 0.0).all(dim=(1, 2))
    return ok


def _commit_svrg_lanes(
    state: _LaneState,
    rem_idx: Tensor,
    nxt_th: Tensor,
    nxt_p: Tensor | None,
    d_plus: Tensor | None,
    ok_mask: Tensor,
) -> None:
    good = rem_idx[ok_mask]
    if good.numel() > 0:
        state.theta[good] = nxt_th[ok_mask]
        if state.learn_null and state.null_prob is not None and nxt_p is not None:
            state.null_prob[good] = nxt_p[ok_mask]
        if state.tilt is not None and d_plus is not None:
            state.tilt[good] = d_plus[ok_mask]
        for lane in _cpu_ints(good):
            state.updates[lane] += 1
    bad = rem_idx[~ok_mask]
    if bad.numel() > 0:
        for lane in _cpu_ints(bad):
            state.stable[lane] = 0
            state.status[lane] = "numerical_failure"


def _run_mdl_surprise_fallback(
    prep: FastPrepared,
    state: _LaneState,
    anchor: _Stage1Anchor,
    surp_idx: Tensor,
    scratch: WorkerScratch,
) -> None:
    """Discard stale MDL minibatch proposal and run full posterior, PR1, and count update."""
    th_s = state.theta.index_select(0, surp_idx)
    lam_s = state.lam.index_select(0, surp_idx)
    p_s = _select_opt(state.null_prob, surp_idx, full=False)
    tilt_s = _select_opt(state.tilt, surp_idx, full=False)
    ev0 = e_step(
        prep,
        th_s,
        lam_s,
        tilt=tilt_s,
        run_ids=None,
        want_grad=False,
        want_post=True,
        scratch=scratch,
        null_prob=p_s,
    )
    state.e_steps += 1
    assert tilt_s is not None and ev0.posterior is not None
    pr_full = _call_pr1(prep, tilt_s, ev0.posterior, code_sigma=state.code_sigma, in_place=False)
    d_full = pr_full.next_tilt
    if anchor.logit_cache is not None:
        anchor.logit_cache[surp_idx] = _compute_pr1_logits(ev0.posterior, tilt_s)
    ev1 = e_step(
        prep,
        th_s,
        lam_s,
        tilt=d_full,
        run_ids=None,
        want_grad=False,
        want_post=False,
        scratch=scratch,
        null_prob=p_s,
    )
    state.e_steps += 1
    nxt_th = _count_map(th_s, ev1.counts, pin_mask=state.pin_mask)
    nxt_p = _null_prob_from_counts(
        prep, ev1.counts, p_s, learn_null=state.learn_null, max_null=state.max_null
    )
    ok_mask = _validate_svrg_proposal(nxt_th, nxt_p, d_full)
    _commit_svrg_lanes(state, surp_idx, nxt_th, nxt_p, d_full, ok_mask)
    state.surprise_fallbacks += int(surp_idx.numel())


def _svrg_pilot_tilt(
    prep: FastPrepared,
    state: _LaneState,
    anchor: _Stage1Anchor,
    idx: Tensor,
    th: Tensor,
    cur_p: Tensor | None,
    lam: Tensor,
    tilt: Tensor | None,
    pilot_runs: Tensor,
    occ_p: Tensor,
    *,
    full: bool,
    rolling_pr1: bool,
    scratch: WorkerScratch,
) -> tuple[Tensor | None, Tensor | None]:
    if not (rolling_pr1 and tilt is not None and anchor.logit_cache is not None):
        return tilt, None
    ev_p = e_step(
        prep,
        th,
        lam,
        tilt=tilt,
        run_ids=pilot_runs,
        want_grad=False,
        want_post=True,
        scratch=scratch,
        null_prob=cur_p,
    )
    state.e_steps += 1
    assert ev_p.posterior is not None
    old_h = anchor.logit_cache[idx[:, None], occ_p[None, :], :].clone()
    if occ_p.numel() > 0:
        q_p = ev_p.posterior.index_select(1, occ_p)
        d_p = tilt.index_select(1, occ_p)
        anchor.logit_cache[idx[:, None], occ_p[None, :], :] = _compute_pr1_logits(q_p, d_p)
    h_sub = anchor.logit_cache if full else anchor.logit_cache.index_select(0, idx)
    pr_p = _call_pr1(
        prep,
        tilt,
        h_sub,
        code_sigma=state.code_sigma,
        precomputed_logits=True,
        in_place=False,
    )
    return pr_p.next_tilt, old_h


def _step_svrg_passages(
    prep: FastPrepared,
    state: _LaneState,
    anchor: _Stage1Anchor,
    idx: Tensor,
    config: FastFitConfig,
    pilot_runs: Tensor,
    pilot_run_list: tuple[int, ...],
    count_runs: Tensor,
    count_run_list: tuple[int, ...],
    scratch: WorkerScratch,
) -> None:
    """Independent pilot+count SVRG step with rolling PR1 cache, MDL guard, and 5% floor."""
    full = idx.numel() == state.theta.shape[0]
    th = state.theta if full else state.theta.index_select(0, idx)
    lam = state.lam if full else state.lam.index_select(0, idx)
    cur_p = _select_opt(state.null_prob, idx, full=full)
    tilt = _select_opt(state.tilt, idx, full=full)
    occ_p = _batch_occ_indices(prep, pilot_run_list)
    old_h: Tensor | None = None
    try:
        d_plus, old_h = _svrg_pilot_tilt(
            prep,
            state,
            anchor,
            idx,
            th,
            cur_p,
            lam,
            tilt,
            pilot_runs,
            occ_p,
            full=full,
            rolling_pr1=config.stage1_rolling_pr1,
            scratch=scratch,
        )
        check_surp = (
            not config.constrain_mean_length
            and d_plus is not None
            and config.stage1_rolling_pr1
            and anchor.logit_cache is not None
        )
        ev_s = e_step(
            prep,
            th,
            lam,
            tilt=d_plus,
            run_ids=count_runs,
            want_grad=False,
            want_post=check_surp,
            scratch=scratch,
            null_prob=cur_p,
        )
        state.e_steps += 1
    except (NoExplanation, FitNumericalError):
        _restore_logit_slice(anchor, idx, occ_p, old_h)
        raise

    rem_mask = torch.ones(idx.numel(), dtype=torch.bool, device=prep.device)
    has_surp = (
        check_surp
        and ev_s.posterior is not None
        and d_plus is not None
        and anchor.logit_cache is not None
    )
    if has_surp:
        assert ev_s.posterior is not None and d_plus is not None and anchor.logit_cache is not None
        occ_s = _batch_occ_indices(prep, count_run_list)
        h_sub = anchor.logit_cache if full else anchor.logit_cache.index_select(0, idx)
        surp = _mdl_surprise_mask(
            prep, ev_s.posterior, h_sub, d_plus, occ_s, state.code_sigma, config.tolerance
        )
        if bool(surp.any().item()):
            _restore_logit_slice(anchor, idx, occ_p, old_h, local_mask=surp)
            _run_mdl_surprise_fallback(prep, state, anchor, idx[surp], scratch)
            rem_mask = ~surp
    if not bool(rem_mask.any().item()):
        return

    all_rem = bool(rem_mask.all().item())
    rem_idx = idx if all_rem else idx[rem_mask]
    rem_full = full and all_rem
    th_r = th if all_rem else th[rem_mask]
    p_r = cur_p if (all_rem or cur_p is None) else cur_p[rem_mask]
    counts_r = ev_s.counts if all_rem else ev_s.counts[rem_mask]
    d_r = d_plus if (all_rem or d_plus is None) else d_plus[rem_mask]

    anc_full = anchor.counts if rem_full else anchor.counts.index_select(0, rem_idx)
    c_s_anc = _gather_anchor_batch_counts(
        prep, anchor.run_code_counts, rem_idx, count_run_list, full=rem_full
    )
    raw_vr = _svrg_raw_counts(anc_full, counts_r, c_s_anc, len(prep.lengths), count_runs.numel())
    c_star = _apply_anchor_count_floor(raw_vr, anc_full, config.stage1_anchor_floor, state.pin_mask)
    nxt_th = _count_map(th_r, c_star, pin_mask=state.pin_mask)
    nxt_p = _null_prob_from_counts(
        prep, c_star, p_r, learn_null=state.learn_null, max_null=state.max_null
    )
    ok_mask = _validate_svrg_proposal(nxt_th, nxt_p, d_r)
    if not bool(ok_mask.all().item()):
        bad_local = torch.zeros(idx.numel(), dtype=torch.bool, device=prep.device)
        bad_local[rem_mask] = ~ok_mask
        _restore_logit_slice(anchor, idx, occ_p, old_h, local_mask=bad_local)
    _commit_svrg_lanes(state, rem_idx, nxt_th, nxt_p, d_r, ok_mask)


def _record_final_diagnostics(
    state: _LaneState,
    idx: Tensor | list[int],
    obj_f: Tensor,
    pieces_sum: Tensor,
    kkt: Tensor,
    dual: Tensor,
    held: Tensor,
    map_res: Tensor,
    tolerance: float,
    dual_sum: Tensor | None = None,
) -> None:
    idx_list = _cpu_ints(idx) if isinstance(idx, Tensor) else idx
    obj_l, pcs_l, kkt_l, dual_l, held_l, map_l = _cpu_float_rows(
        (obj_f, pieces_sum, kkt, dual, held, map_res)
    )
    dsum_l = None if dual_sum is None else _cpu_floats(dual_sum)
    for local, i in enumerate(idx_list):
        kkt_v = float(kkt_l[local])
        dual_v = float(dual_l[local])
        held_v = float(held_l[local])
        map_v = float(map_l[local])
        obj_v = float(obj_l[local])
        pieces_v = float(pcs_l[local])
        dual_sum_v: float | None = None if dsum_l is None else float(dsum_l[local])
        state.last_obj[i] = obj_v
        state.last_pieces[i] = pieces_v
        state.last_kkt[i] = kkt_v
        state.last_dual[i] = dual_v
        state.last_dual_sum[i] = dual_sum_v
        state.last_held[i] = held_v
        state.last_map[i] = map_v
        all_finite = all(
            math.isfinite(v) for v in (obj_v, pieces_v, kkt_v, dual_v, held_v, map_v)
        ) and (dual_sum_v is None or math.isfinite(dual_sum_v))
        if not all_finite:
            state.stable[i] = 0
            state.status[i] = "numerical_failure"
            continue
        meets_final = _all_within_tolerance((kkt_v, dual_v, held_v, map_v), tolerance)
        if state.status[i] == "running":
            state.status[i] = "capped"
        elif state.status[i] == "stationary" and not meets_final:
            state.status[i] = "uncertified"


def _certify_final(
    prep: FastPrepared,
    state: _LaneState,
    target_pieces: float | Tensor,
    config: FastFitConfig,
    scratch: WorkerScratch,
) -> None:
    """Compute final exact full-data unmodified-model diagnostics for every non-failed lane."""
    root_tol = min(1e-9, config.tolerance * 0.01)
    while True:
        ok = [i for i, st in enumerate(state.status) if st in ("running", "stationary", "capped")]
        if not ok:
            return
        idx = torch.tensor(ok, dtype=_I64, device=prep.device)
        th = state.theta.index_select(0, idx)
        lam = state.lam.index_select(0, idx)
        tp = _select_target(target_pieces, idx, full=False)
        cur_p = _select_opt(state.null_prob, idx, full=False)
        tilt = _select_opt(state.tilt, idx, full=False)
        try:
            ev, lam_f, obj_f, tilt, cached_pr1 = _eval_and_refresh_zero_faces(
                prep,
                state,
                idx,
                th,
                cur_p,
                lam,
                tp,
                tilt,
                full=False,
                run_ids=None,
                want_grad=True,
                want_post=tilt is not None,
                use_face=tilt is not None,
                refresh_face=True,
                root_tol=root_tol,
                max_newton=_NEWTON_MAX_ITERS,
                constrain_mean_length=config.constrain_mean_length,
                scratch=scratch,
            )
            break
        except (NoExplanation, FitNumericalError) as error:
            before = len(ok)
            _handle_batch_failure(
                prep,
                state,
                idx,
                error,
                want_grad=True,
                want_post=tilt is not None,
                target_pieces=target_pieces,
                constrain_mean_length=config.constrain_mean_length,
                root_tol=root_tol,
                max_newton=_NEWTON_MAX_ITERS,
            )
            after = sum(
                1 for st in state.status if st in ("running", "stationary", "capped")
            )
            if after == 0 or after >= before:
                return

    one = _count_map(th, ev.counts, pin_mask=state.pin_mask)
    one_p = _null_prob_map(
        prep, ev, cur_p, learn_null=state.learn_null, max_null=state.max_null
    )
    kkt, map_res = _joint_kkt_and_map(prep, state, th, one, cur_p, one_p, ev)
    if tilt is not None and (cached_pr1 is not None or ev.posterior is not None):
        if cached_pr1 is not None:
            pr_f = cached_pr1
        else:
            assert ev.posterior is not None
            pr_f = _call_pr1(
                prep,
                tilt,
                ev.posterior,
                code_sigma=state.code_sigma,
                theta=th,
                null_prob=cur_p,
            )
        dual = pr_f.dual_gap
        dual_sum = pr_f.dual_gap_sum
    else:
        dual = torch.zeros(idx.numel(), dtype=_F64, device=prep.device)
        dual_sum = dual if tilt is None else None
    pieces_sum = ev.pieces.sum(dim=0)
    held = (
        (pieces_sum - tp).abs() / float(prep.glyphs)
        if config.constrain_mean_length
        else torch.zeros_like(pieces_sum)
    )
    state.lam[idx] = lam_f
    _record_final_diagnostics(
        state, ok, obj_f, pieces_sum, kkt, dual, held, map_res, config.tolerance, dual_sum=dual_sum
    )


def save_checkpoint(
    path: Path,
    theta: Tensor,
    tilt: Tensor | None,
    lam: Tensor,
    updates: int,
    *,
    null_prob: Tensor | None = None,
) -> None:
    """Atomically persist accepted cohort state for resumable GPU sessions.

    Examples:
        >>> callable(save_checkpoint)
        True
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload: dict[str, object] = {
        "theta": theta.detach().cpu(),
        "tilt": None if tilt is None else tilt.detach().cpu(),
        "lam": lam.detach().cpu(),
        "updates": int(updates),
        "null_prob": None if null_prob is None else null_prob.detach().cpu(),
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint_state(path: Path, device: torch.device) -> CheckpointState:
    """Load an atomic cohort checkpoint onto ``device``, including optional ``null_prob``.

    Examples:
        >>> callable(load_checkpoint_state)
        True
    """
    raw: dict[str, object] = torch.load(path, map_location="cpu", weights_only=True)
    theta = raw["theta"]
    tilt = raw["tilt"]
    lam = raw["lam"]
    updates = raw["updates"]
    null_prob = raw.get("null_prob")
    assert isinstance(theta, Tensor) and isinstance(lam, Tensor) and isinstance(updates, int)
    tilt_dev = tilt.to(device=device, dtype=_F64) if isinstance(tilt, Tensor) else None
    null_dev = null_prob.to(device=device, dtype=_F64) if isinstance(null_prob, Tensor) else None
    return CheckpointState(
        theta=theta.to(device=device, dtype=_F64),
        tilt=tilt_dev,
        lam=lam.to(device=device, dtype=_F64),
        updates=updates,
        null_prob=null_dev,
    )


def load_checkpoint(path: Path, device: torch.device) -> tuple[Tensor, Tensor | None, Tensor, int]:
    """Load an atomic cohort checkpoint onto ``device`` (4-tuple compatibility wrapper).

    Examples:
        >>> callable(load_checkpoint)
        True
    """
    state = load_checkpoint_state(path, device)
    return state.theta, state.tilt, state.lam, state.updates


def _stage1_budget(mode: ResolvedFitMode, config: FastFitConfig) -> int:
    if mode == "exact":
        return 0
    cap = config.max_updates
    if cap is None:
        if config.stage1_updates is not None:
            return max(0, config.stage1_updates)
        return _DEFAULT_STAGE1_UPDATES
    if config.stage1_updates is not None:
        return max(0, min(config.stage1_updates, cap - 1))
    return 0 if cap < 4 else round(0.65 * cap)


def _commit_stage1_step(
    state: _LaneState,
    idx: Tensor,
    chosen_th: Tensor,
    chosen_p: Tensor | None,
    chosen_lam: Tensor,
    fw_won: Tensor,
) -> tuple[Tensor, Tensor | None]:
    prev_th_out = state.theta.clone()
    prev_p_out = None if state.null_prob is None else state.null_prob.clone()
    state.theta[idx] = chosen_th
    if state.learn_null and state.null_prob is not None and chosen_p is not None:
        state.null_prob[idx] = chosen_p.clone()
    state.lam[idx] = chosen_lam
    idx_l = _cpu_ints(idx)
    fw_l = [bool(v) for v in fw_won.detach().cpu().numpy()]
    for local, i in enumerate(idx_l):
        state.updates[i] += 1
        if fw_l[local]:
            state.fw_escapes[i] += 1
    return prev_th_out, prev_p_out


def _eval_stage1_fast_batch(
    prep: FastPrepared,
    state: _LaneState,
    th: Tensor,
    lam: Tensor,
    tp: float | Tensor,
    cur_p: Tensor | None,
    tilt: Tensor | None,
    config: FastFitConfig,
    *,
    step: int,
    do_fw: bool,
    scratch: WorkerScratch,
) -> tuple[FastEvaluation, PR1Result | None, Tensor, Tensor, int]:
    max_newton = 6 if step > 0 else 8
    if tilt is not None and should_tile_pr1(prep, th.shape[0]):
        return _eval_batch_pr1_tiled(
            prep,
            th,
            lam,
            tp,
            tilt,
            want_grad=do_fw,
            zero_face_slots=False,
            apply_face_grad=False,
            code_sigma=state.code_sigma,
            root_tol=1e-5,
            max_newton=max_newton,
            scratch=scratch,
            constrain_mean_length=config.constrain_mean_length,
            null_prob=cur_p,
            in_place=False,
        )
    ev, lam0, obj0, p0 = _eval_batch(
        prep,
        th,
        lam,
        tp,
        tilt=tilt,
        run_ids=None,
        want_grad=do_fw,
        want_post=tilt is not None,
        root_tol=1e-5,
        max_newton=max_newton,
        scratch=scratch,
        constrain_mean_length=config.constrain_mean_length,
        null_prob=cur_p,
    )
    return ev, None, lam0, obj0, p0


def _commit_stage1_pr1(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    tilt: Tensor | None,
    ev: FastEvaluation,
    tiled_pr1: PR1Result | None,
    *,
    full: bool,
) -> None:
    if state.tilt is None or tilt is None:
        return
    if tiled_pr1 is not None:
        if full:
            state.tilt.copy_(tiled_pr1.next_tilt)
        else:
            state.tilt[idx] = tiled_pr1.next_tilt
    elif ev.posterior is not None:
        pr1 = _call_pr1(prep, tilt, ev.posterior, code_sigma=state.code_sigma, in_place=full)
        if not full:
            state.tilt[idx] = pr1.next_tilt


def _step_stage1_fast(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    target_pieces: float | Tensor,
    config: FastFitConfig,
    *,
    step: int,
    prev_theta: Tensor | None,
    prev_null_prob: Tensor | None,
    prev_obj: Tensor | None,
    scratch: WorkerScratch,
) -> tuple[Tensor, Tensor | None, Tensor, Tensor]:
    """Single-E-step Stage-1 update."""
    full = idx.numel() == state.theta.shape[0]
    th = state.theta if full else state.theta.index_select(0, idx)
    lam = state.lam if full else state.lam.index_select(0, idx)
    tp = _select_target(target_pieces, idx, full=full)
    cur_p = _select_opt(state.null_prob, idx, full=full)
    tilt = _select_opt(state.tilt, idx, full=full)
    do_fw = config.zero_face_escape and (step % 8 == 0)
    ev, tiled_pr1, lam0, obj0, p0 = _eval_stage1_fast_batch(
        prep,
        state,
        th,
        lam,
        tp,
        cur_p,
        tilt,
        config,
        step=step,
        do_fw=do_fw,
        scratch=scratch,
    )
    state.e_steps += 1
    state.scalar_probes += p0
    nxt = _count_map(th, ev.counts, pin_mask=state.pin_mask)
    nxt_p = _null_prob_map(
        prep, ev, cur_p, learn_null=state.learn_null, max_null=state.max_null
    )
    chosen_th, chosen_p, chosen_lam, chosen_obj = nxt, nxt_p, lam0, obj0


    fw_won = torch.zeros(idx.numel(), dtype=torch.bool, device=prep.device)
    if do_fw and ev.gradient is not None:
        _, map_res_now = _joint_kkt_and_map(prep, state, th, nxt, cur_p, nxt_p, ev)
        chosen_th, chosen_p, chosen_lam, chosen_obj, _, _, fw_won = _maybe_fw_escape(
            prep,
            state,
            chosen_th,
            chosen_p,
            chosen_lam,
            chosen_obj,
            map_res_now,
            tp,
            config,
            tilt=tilt,
            run_ids=None,
            scratch=scratch,
        )

    _commit_stage1_pr1(prep, state, idx, tilt, ev, tiled_pr1, full=full)
    prev_th_out, prev_p_out = _commit_stage1_step(
        state, idx, chosen_th, chosen_p, chosen_lam, fw_won
    )
    out_obj = torch.zeros(state.theta.shape[0], dtype=_F64, device=prep.device)
    out_obj[idx] = obj0
    return prev_th_out, prev_p_out, out_obj, ev.counts


def _restore_lane_from_anchor(state: _LaneState, anchor: _Stage1Anchor, lane: int) -> None:
    state.theta[lane] = anchor.theta[lane].clone()
    if state.null_prob is not None and anchor.null_prob is not None:
        state.null_prob[lane] = anchor.null_prob[lane].clone()
    state.lam[lane] = anchor.lam[lane].clone()
    if state.tilt is not None and anchor.tilt is not None:
        state.tilt[lane] = anchor.tilt[lane].clone()
    state.discarded_updates += max(0, state.updates[lane] - anchor.commits[lane])
    state.updates[lane] = anchor.commits[lane]
    state.stable[lane] = 0
    state.status[lane] = "running"
    anchor.exact_fallback[lane] = True
    state.exact_rollbacks += 1


def _identify_failed_lanes(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    error: NoExplanation | FitNumericalError,
    *,
    run_ids: Tensor | None,
    want_grad: bool,
    want_post: bool,
    target_pieces: float | Tensor | None,
    constrain_mean_length: bool,
    root_tol: float,
    max_newton: int,
) -> list[tuple[int, StartStatus]]:
    flag: StartStatus = "support_lost" if isinstance(error, NoExplanation) else "numerical_failure"
    if idx.numel() == 1:
        return [(int(idx[0].item()), flag)]
    if error.failed_lanes:
        reported: list[tuple[int, StartStatus]] = [
            (int(idx[local].item()), flag)
            for local in error.failed_lanes
            if 0 <= local < idx.numel()
        ]
        if reported:
            return reported
    found: list[tuple[int, StartStatus]] = []
    for k in range(idx.numel()):
        lane = int(idx[k].item())
        reason = _probe_single_lane_failure(
            prep,
            state,
            lane,
            run_ids=run_ids,
            want_grad=want_grad,
            want_post=want_post,
            target_pieces=target_pieces,
            constrain_mean_length=constrain_mean_length,
            root_tol=root_tol,
            max_newton=max_newton,
        )
        if reason is not None:
            found.append((lane, reason))
    if found:
        return found
    return [(int(idx[k].item()), flag) for k in range(idx.numel())]


def _handle_recoverable_failure(
    prep: FastPrepared,
    state: _LaneState,
    anchor: _Stage1Anchor | None,
    idx: Tensor,
    error: NoExplanation | FitNumericalError,
    *,
    run_ids: Tensor | None = None,
    want_grad: bool = False,
    want_post: bool = False,
    target_pieces: float | Tensor | None = None,
    constrain_mean_length: bool = False,
    root_tol: float = 1e-4,
    max_newton: int = _NEWTON_MAX_ITERS,
) -> int:
    """Isolate failed lanes, restoring eligible NoExplanation lanes to last full anchor."""
    failures = _identify_failed_lanes(
        prep,
        state,
        idx,
        error,
        run_ids=run_ids,
        want_grad=want_grad,
        want_post=want_post,
        target_pieces=target_pieces,
        constrain_mean_length=constrain_mean_length,
        root_tol=root_tol,
        max_newton=max_newton,
    )
    recovered = 0
    for lane, reason in failures:
        can_recover = (
            reason == "support_lost"
            and anchor is not None
            and anchor.valid[lane]
            and not anchor.exact_fallback[lane]
        )
        if can_recover:
            assert anchor is not None
            _restore_lane_from_anchor(state, anchor, lane)
            recovered += 1
        else:
            state.stable[lane] = 0
            state.status[lane] = reason
    return recovered


def _refresh_stage1_anchor(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    target_pieces: float | Tensor,
    config: FastFitConfig,
    prev_anchor: _Stage1Anchor | None,
    scratch: WorkerScratch,
) -> _Stage1Anchor:
    """Solve committed full lambda, evaluate full posteriors, and cache sparse anchor state."""
    batch = state.theta.shape[0]
    full = idx.numel() == batch
    th = state.theta if full else state.theta.index_select(0, idx)
    lam = state.lam if full else state.lam.index_select(0, idx)
    tp = _select_target(target_pieces, idx, full=full)
    cur_p = _select_opt(state.null_prob, idx, full=full)
    tilt = _select_opt(state.tilt, idx, full=full)
    ev_a, lam_a, _, p_a = _eval_batch(
        prep,
        th,
        lam,
        tp,
        tilt=tilt,
        run_ids=None,
        want_grad=False,
        want_post=True,
        root_tol=1e-6,
        max_newton=10,
        scratch=scratch,
        constrain_mean_length=config.constrain_mean_length,
        null_prob=cur_p,
    )
    state.e_steps += 1
    state.scalar_probes += p_a
    state.lam[idx] = lam_a
    assert ev_a.posterior is not None
    rc_sub = _aggregate_run_code_counts(prep, ev_a.posterior)
    logits_sub = None if tilt is None else _compute_pr1_logits(ev_a.posterior, tilt)
    return _update_stage1_anchor_store(
        prep, state, idx, prev_anchor, ev_a.counts, rc_sub, logits_sub, full=full
    )


def _update_stage1_anchor_store(
    prep: FastPrepared,
    state: _LaneState,
    idx: Tensor,
    prev_anchor: _Stage1Anchor | None,
    counts_sub: Tensor,
    rc_sub: Tensor,
    logits_sub: Tensor | None,
    *,
    full: bool,
) -> _Stage1Anchor:
    batch = state.theta.shape[0]
    if prev_anchor is None:
        rc_n = int(prep.arrays.run_code_ids.numel())
        counts = (
            counts_sub
            if full
            else torch.zeros((batch, prep.codes, prep.units), dtype=_F64, device=prep.device)
        )
        rc = (
            rc_sub
            if full
            else torch.zeros((batch, rc_n, prep.units), dtype=_F64, device=prep.device)
        )
        l_cache: Tensor | None = None
        if logits_sub is not None:
            l_cache = (
                logits_sub
                if full
                else torch.full(
                    (batch, prep.occurrences, prep.units), -math.inf, dtype=_F64, device=prep.device
                )
            )
        anchor = _Stage1Anchor(
            counts=counts,
            run_code_counts=rc,
            logit_cache=l_cache,
            theta=state.theta.clone(),
            null_prob=None if state.null_prob is None else state.null_prob.clone(),
            lam=state.lam.clone(),
            tilt=None if state.tilt is None else state.tilt.clone(),
            commits=list(state.updates),
            valid=[False] * batch,
            exact_fallback=[False] * batch,
        )
    else:
        anchor = prev_anchor
    if not full or prev_anchor is not None:
        anchor.counts[idx] = counts_sub
        anchor.run_code_counts[idx] = rc_sub
        if anchor.logit_cache is not None and logits_sub is not None:
            anchor.logit_cache[idx] = logits_sub
        anchor.theta[idx] = state.theta[idx]
        if anchor.null_prob is not None and state.null_prob is not None:
            anchor.null_prob[idx] = state.null_prob[idx]
        anchor.lam[idx] = state.lam[idx]
        if anchor.tilt is not None and state.tilt is not None:
            anchor.tilt[idx] = state.tilt[idx]
    for lane in _cpu_ints(idx):
        anchor.commits[lane] = state.updates[lane]
        anchor.valid[lane] = True
    return anchor


def _refresh_stage1_anchor_safe(
    prep: FastPrepared,
    state: _LaneState,
    target_pieces: float | Tensor,
    config: FastFitConfig,
    prev_anchor: _Stage1Anchor | None,
    scratch: WorkerScratch,
) -> _Stage1Anchor | None:
    while True:
        idx = _active_indices(state, prep.device, max_updates=config.max_updates)
        if idx.numel() == 0:
            return prev_anchor
        try:
            return _refresh_stage1_anchor(
                prep, state, idx, target_pieces, config, prev_anchor, scratch
            )
        except (NoExplanation, FitNumericalError) as error:
            before = int(idx.numel())
            recovered = _handle_recoverable_failure(
                prep,
                state,
                prev_anchor,
                idx,
                error,
                want_post=True,
                target_pieces=target_pieces,
                constrain_mean_length=config.constrain_mean_length,
                root_tol=1e-6,
                max_newton=10,
            )
            after = int(_active_indices(state, prep.device, max_updates=config.max_updates).numel())
            if recovered == 0 and (after == 0 or after >= before):
                return prev_anchor


def _run_stage1_anchor_step(
    prep: FastPrepared,
    state: _LaneState,
    anchor: _Stage1Anchor | None,
    target_pieces: float | Tensor,
    config: FastFitConfig,
    step: int,
    prev_theta: Tensor | None,
    prev_null_prob: Tensor | None,
    prev_obj: Tensor | None,
    scratch: WorkerScratch,
    *,
    exact_fallback_only: bool = False,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, bool]:
    while True:
        if exact_fallback_only and anchor is not None:
            idx = _active_exact_fallback_indices(
                state, anchor, prep.device, max_updates=config.max_updates
            )
        else:
            idx = _active_indices(state, prep.device, max_updates=config.max_updates)
        if idx.numel() == 0:
            return prev_theta, prev_null_prob, prev_obj, False
        try:
            p_th, p_np, p_obj, _ = _step_stage1_fast(
                prep,
                state,
                idx,
                target_pieces,
                config,
                step=step,
                prev_theta=prev_theta,
                prev_null_prob=prev_null_prob,
                prev_obj=prev_obj,
                scratch=scratch,
            )
            return p_th, p_np, p_obj, True
        except (NoExplanation, FitNumericalError) as error:
            before = int(idx.numel())
            do_fw = config.zero_face_escape and (step % 8 == 0)
            recovered = _handle_recoverable_failure(
                prep,
                state,
                anchor,
                idx,
                error,
                want_grad=do_fw,
                want_post=state.tilt is not None,
                target_pieces=target_pieces,
                constrain_mean_length=config.constrain_mean_length,
                root_tol=1e-5,
                max_newton=6 if step > 0 else 8,
            )
            if recovered > 0:
                prev_theta, prev_null_prob, prev_obj = None, None, None
            after = int(_active_indices(state, prep.device, max_updates=config.max_updates).numel())
            if recovered == 0 and (after == 0 or after >= before):
                return prev_theta, prev_null_prob, prev_obj, False


def _run_stage1_svrg_step(
    prep: FastPrepared,
    state: _LaneState,
    anchor: _Stage1Anchor,
    config: FastFitConfig,
    pilot_runs: Tensor,
    pilot_run_list: tuple[int, ...],
    count_runs: Tensor,
    count_run_list: tuple[int, ...],
    scratch: WorkerScratch,
) -> bool:
    while True:
        idx = _active_svrg_indices(state, anchor, prep.device, max_updates=config.max_updates)
        if idx.numel() == 0:
            return False
        try:
            _step_svrg_passages(
                prep,
                state,
                anchor,
                idx,
                config,
                pilot_runs,
                pilot_run_list,
                count_runs,
                count_run_list,
                scratch,
            )
            return True
        except (NoExplanation, FitNumericalError) as error:
            before = int(idx.numel())
            _handle_recoverable_failure(
                prep,
                state,
                anchor,
                idx,
                error,
                run_ids=count_runs,
                want_grad=False,
                want_post=False,
            )
            after = int(
                _active_svrg_indices(
                    state, anchor, prep.device, max_updates=config.max_updates
                ).numel()
            )
            if after == 0 or after >= before:
                return False


def _sample_passage_batch(
    n_runs: int, k_runs: int, gen: torch.Generator, dev: torch.device
) -> tuple[Tensor, tuple[int, ...]]:
    perm = torch.randperm(n_runs, generator=gen)[:k_runs].sort().values
    return perm.to(device=dev, dtype=_I64), tuple(int(perm[i].item()) for i in range(perm.numel()))


def _run_stage1(
    prep: FastPrepared,
    state: _LaneState,
    target_pieces: float | Tensor,
    config: FastFitConfig,
    budget: int,
    scratch: WorkerScratch,
) -> _Stage1Anchor | None:
    if budget <= 0:
        return None
    gen = torch.Generator(device="cpu").manual_seed(config.seed)
    n_runs = len(prep.lengths)
    k_runs = max(1, min(n_runs, config.passages_per_batch))
    interval = max(1, config.anchor_interval)
    anchor: _Stage1Anchor | None = None
    prev_theta: Tensor | None = None
    prev_null_prob: Tensor | None = None
    prev_obj: Tensor | None = None

    for step in range(budget):
        if step % interval == 0 or anchor is None:
            if interval > 1:
                prev_theta, prev_null_prob, prev_obj = None, None, None
            prev_theta, prev_null_prob, prev_obj, ok = _run_stage1_anchor_step(
                prep,
                state,
                anchor,
                target_pieces,
                config,
                step,
                prev_theta,
                prev_null_prob,
                prev_obj,
                scratch,
            )
            if not ok:
                return anchor
            anchor = _refresh_stage1_anchor_safe(
                prep, state, target_pieces, config, anchor, scratch
            )
            if anchor is None:
                return None
        else:
            pilot_runs, pilot_list = _sample_passage_batch(n_runs, k_runs, gen, prep.device)
            count_runs, count_list = _sample_passage_batch(n_runs, k_runs, gen, prep.device)
            _run_stage1_svrg_step(
                prep,
                state,
                anchor,
                config,
                pilot_runs,
                pilot_list,
                count_runs,
                count_list,
                scratch,
            )
            _run_stage1_anchor_step(
                prep,
                state,
                anchor,
                target_pieces,
                config,
                step,
                None,
                None,
                None,
                scratch,
                exact_fallback_only=True,
            )
            if _active_indices(state, prep.device, max_updates=config.max_updates).numel() == 0:
                return anchor
    return anchor


def _build_summaries(state: _LaneState) -> tuple[StartSummary, ...]:
    lam_list = _cpu_floats(state.lam)
    nf_list = (
        [0.0] * len(state.status)
        if state.null_prob is None
        else _cpu_floats(state.null_prob)
    )
    out: list[StartSummary] = []
    for i, st in enumerate(state.status):
        ch = state.last_change[i]
        out.append(
            StartSummary(
                index=i,
                status=st,
                updates=state.updates[i],
                stable_updates=state.stable[i],
                objective=state.last_obj[i],
                lam=lam_list[i],
                pieces=state.last_pieces[i],
                kkt_gap=state.last_kkt[i],
                dual_gap=state.last_dual[i],
                held_residual=state.last_held[i],
                map_residual=state.last_map[i],
                objective_change=None if math.isnan(ch) else ch,
                zero_face_escapes=state.fw_escapes[i],
                null_fraction=nf_list[i],
                dual_gap_sum=state.last_dual_sum[i],
            )
        )
    return tuple(out)


def _run_stage2_step(
    prep: FastPrepared,
    state: _LaneState,
    target_pieces: float | Tensor,
    cfg: FastFitConfig,
    root_tol: float,
    step: int,
    prev_theta: Tensor | None,
    prev_null_prob: Tensor | None,
    prev_obj: Tensor | None,
    scratch: WorkerScratch,
    *,
    handoff_anchor: _Stage1Anchor | None = None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, bool]:
    while True:
        idx = _active_indices(state, prep.device, max_updates=cfg.max_updates)
        if idx.numel() == 0:
            return prev_theta, prev_null_prob, prev_obj, False
        try:
            p_th, p_np, p_obj = _step_em(
                prep,
                state,
                idx,
                target_pieces,
                cfg,
                run_ids=None,
                root_tol=root_tol,
                max_newton=_NEWTON_MAX_ITERS,
                update_pr1=True,
                certify=True,
                check_zero_face=(step % 8 == 0),
                prev_theta=prev_theta,
                prev_null_prob=prev_null_prob,
                prev_obj=prev_obj,
                step=step,
                scratch=scratch,
            )
            return p_th, p_np, p_obj, True
        except (NoExplanation, FitNumericalError) as error:
            before = int(idx.numel())
            recovered = _handle_recoverable_failure(
                prep,
                state,
                handoff_anchor,
                idx,
                error,
                want_grad=True,
                want_post=state.tilt is not None,
                target_pieces=target_pieces,
                constrain_mean_length=cfg.constrain_mean_length,
                root_tol=root_tol,
                max_newton=_NEWTON_MAX_ITERS,
            )
            if recovered > 0:
                prev_theta, prev_null_prob, prev_obj = None, None, None
            after = int(_active_indices(state, prep.device, max_updates=cfg.max_updates).numel())
            if recovered == 0 and (after == 0 or after >= before):
                return prev_theta, prev_null_prob, prev_obj, False


def _clone_lane_state(state: _LaneState) -> _LaneState:
    return _LaneState(
        theta=state.theta.clone(),
        tilt=None if state.tilt is None else state.tilt.clone(),
        lam=state.lam.clone(),
        status=list(state.status),
        updates=list(state.updates),
        stable=list(state.stable),
        prev_obj=list(state.prev_obj),
        has_prev=list(state.has_prev),
        fw_escapes=list(state.fw_escapes),
        fw_cooldown=list(state.fw_cooldown),
        fw_rejects=list(state.fw_rejects),
        last_kkt=list(state.last_kkt),
        last_dual=list(state.last_dual),
        last_dual_sum=list(state.last_dual_sum),
        last_held=list(state.last_held),
        last_map=list(state.last_map),
        last_change=list(state.last_change),
        last_pieces=list(state.last_pieces),
        last_obj=list(state.last_obj),
        prev_dual=state.prev_dual.clone(),
        dual_stall_streak=state.dual_stall_streak.clone(),
        dual_safeguard_ttl=state.dual_safeguard_ttl.clone(),
        pin_mask=state.pin_mask,
        null_prob=None if state.null_prob is None else state.null_prob.clone(),
        code_sigma=state.code_sigma,
        learn_null=state.learn_null,
        max_null=state.max_null,
        e_steps=state.e_steps,
        scalar_probes=state.scalar_probes,
        exact_rollbacks=state.exact_rollbacks,
        surprise_fallbacks=state.surprise_fallbacks,
        discarded_updates=state.discarded_updates,
    )


def _capture_cohort_snapshot(
    prep: FastPrepared,
    state: _LaneState,
    target_pieces: float | Tensor,
    cfg: FastFitConfig,
    t0: float,
) -> tuple[CohortResult, float]:
    if prep.device.type == "cuda":
        torch.cuda.synchronize(prep.device)
    t_enter = perf_counter()
    snap_state = _clone_lane_state(state)
    _certify_final(prep, snap_state, target_pieces, cfg, WorkerScratch())
    if prep.device.type == "cuda":
        torch.cuda.synchronize(prep.device)
    t_exit = perf_counter()
    peak = int(torch.cuda.max_memory_allocated(prep.device)) if prep.device.type == "cuda" else 0
    snap = CohortResult(
        theta=snap_state.theta,
        tilt=snap_state.tilt,
        lam=snap_state.lam,
        summaries=_build_summaries(snap_state),
        wall_seconds=t_exit - t0,
        e_steps=snap_state.e_steps,
        scalar_probes=snap_state.scalar_probes,
        peak_gpu_bytes=peak,
        null_prob=snap_state.null_prob,
    )
    return snap, t_exit - t_enter


def _run_stage2(
    prep: FastPrepared,
    state: _LaneState,
    target_pieces: float | Tensor,
    cfg: FastFitConfig,
    s1_budget: int,
    scratch: WorkerScratch,
    *,
    stage1_anchor: _Stage1Anchor | None = None,
    snapshot_updates: int | None = None,
    t0: float = 0.0,
) -> tuple[CohortResult | None, float]:
    steps = count() if cfg.max_updates is None else range(cfg.max_updates)
    root_tol = min(1e-9, cfg.tolerance * 0.01)
    prev_theta: Tensor | None = None
    prev_null_prob: Tensor | None = None
    prev_obj: Tensor | None = None
    snap_res: CohortResult | None = None
    snap_overhead = 0.0
    handoff = stage1_anchor
    for step in steps:
        prev_theta, prev_null_prob, prev_obj, ok = _run_stage2_step(
            prep,
            state,
            target_pieces,
            cfg,
            root_tol,
            step,
            prev_theta,
            prev_null_prob,
            prev_obj,
            scratch,
            handoff_anchor=handoff,
        )
        handoff = None
        if not ok:
            break
        total_done = s1_budget + step + 1
        if snapshot_updates is not None and total_done == snapshot_updates:
            snap_res, snap_overhead = _capture_cohort_snapshot(
                prep, state, target_pieces, cfg, t0
            )
        if cfg.checkpoint_path is not None and total_done % max(1, cfg.checkpoint_every) == 0:
            save_checkpoint(
                cfg.checkpoint_path,
                state.theta,
                state.tilt,
                state.lam,
                total_done,
                null_prob=state.null_prob,
            )
    return snap_res, snap_overhead


def _resolve_target_pieces(
    prep: FastPrepared,
    cfg: FastFitConfig,
    batch: int,
    mean_lengths: Tensor | None,
) -> float | Tensor:
    if not cfg.constrain_mean_length:
        return float(prep.glyphs)
    if mean_lengths is None:
        if not (math.isfinite(cfg.mean_length) and cfg.mean_length > 0.0):
            raise ValueError("mean_length and max_updates must be positive")
        return float(prep.glyphs) / float(cfg.mean_length)
    ml = mean_lengths.to(device=prep.device, dtype=_F64).contiguous()
    if ml.shape != (batch,):
        raise ValueError(f"mean_lengths must have shape ({batch},), got {tuple(ml.shape)}")
    if bool((~torch.isfinite(ml) | (ml <= 0.0)).any().item()):
        raise ValueError("mean_lengths entries must be finite and positive")
    return float(prep.glyphs) / ml


def _validate_fit_config(cfg: FastFitConfig) -> ResolvedFitMode:
    eff_mode = normalize_fit_mode(cfg.mode)
    if cfg.max_updates is not None and cfg.max_updates < 1:
        raise ValueError("mean_length and max_updates must be positive")
    if not (math.isfinite(cfg.tolerance) and cfg.tolerance > 0.0):
        raise ValueError(f"tolerance must be finite and positive (got {cfg.tolerance!r})")
    if not (0.0 < cfg.max_null_fraction <= MAX_NULL_FRACTION):
        raise ValueError(
            f"max_null_fraction must lie in (0.0, {MAX_NULL_FRACTION}] "
            f"(got {cfg.max_null_fraction!r})"
        )
    if not (0.0 <= cfg.stage1_anchor_floor <= 1.0):
        raise ValueError(
            f"stage1_anchor_floor must lie in [0.0, 1.0] (got {cfg.stage1_anchor_floor!r})"
        )
    if cfg.pr1_inner_steps < 1:
        raise ValueError(f"pr1_inner_steps must be >= 1 (got {cfg.pr1_inner_steps!r})")
    return eff_mode


@torch.no_grad()
def fit_cohort(
    prep: FastPrepared,
    theta_init: Tensor,
    config: FastFitConfig | None = None,
    *,
    tilt_init: Tensor | None = None,
    lam_init: Tensor | None = None,
    pin_mask: Tensor | None = None,
    null_prob_init: Tensor | None = None,
    mean_lengths: Tensor | None = None,
    code_sigma: Tensor | None = None,
    snapshot_updates: int | None = None,
) -> CohortResult:
    """Fit a cohort of ``B`` independent starts in lockstep pure-FP64 until certified stationarity.

    Args:
        prep: Prepared device factors and observation indices.
        theta_init: Initial keys shaped ``(B, S, U)`` (or ``(S, U)``).
        config: Optimizer settings (defaults to exact FP64 with PR1).
        tilt_init: Optional resumed occurrence tilts ``(B, O, U)``.
        lam_init: Optional resumed piece multipliers ``(B,)``.
        pin_mask: Optional boolean mask ``(S, U)`` restricting allowed ``(code, unit)`` support.
        null_prob_init: Optional initial per-start null probabilities shaped ``(B,)``.
        mean_lengths: Optional per-start target mean code lengths shaped ``(B,)`` overriding
            ``config.mean_length`` when ``config.constrain_mean_length`` is True.
        code_sigma: Optional per-code PR1 dual budget tensor shaped ``(S,)``.

    Returns:
        Final coalesced keys, tilts, multipliers, per-start certified summaries and timing.

    Examples:
        >>> from cipher_methods.fast_gpu.engine import prepare_ngram
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
        >>> runs = build_runs(
        ...     ["xyxyxyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden"
        ... )
        >>> p = prepare_ngram(lm, runs, 2, device="cpu")
        >>> th = torch.tensor([[[0.7, 0.3], [0.3, 0.7]]], dtype=torch.float64)
        >>> cfg = FastFitConfig(mean_length=1.0, max_updates=16, regularization="none")
        >>> res = fit_cohort(p, th, cfg)
        >>> res.summaries[0].status in ("stationary", "capped")
        True
    """
    cfg = FastFitConfig() if config is None else config
    eff_mode = _validate_fit_config(cfg)
    batch = 1 if theta_init.ndim == 2 else theta_init.shape[0]
    target_pieces = _resolve_target_pieces(prep, cfg, batch, mean_lengths)
    state = _init_state(
        prep,
        theta_init,
        cfg,
        tilt_init,
        lam_init,
        pin_mask=pin_mask,
        null_prob_init=null_prob_init,
        code_sigma=code_sigma,
    )
    scratch = WorkerScratch()
    if prep.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(prep.device)
        torch.cuda.synchronize(prep.device)
    t0 = perf_counter()

    s1_budget = _stage1_budget(eff_mode, cfg)
    s1_anchor = _run_stage1(prep, state, target_pieces, cfg, s1_budget, scratch)
    snap_res, snap_overhead = _run_stage2(
        prep,
        state,
        target_pieces,
        cfg,
        s1_budget,
        scratch,
        stage1_anchor=s1_anchor,
        snapshot_updates=snapshot_updates,
        t0=t0,
    )
    del s1_anchor
    _certify_final(prep, state, target_pieces, cfg, scratch)

    if prep.device.type == "cuda":
        torch.cuda.synchronize(prep.device)
    elapsed = max(0.0, perf_counter() - t0 - snap_overhead)
    peak = int(torch.cuda.max_memory_allocated(prep.device)) if prep.device.type == "cuda" else 0
    final_summaries = _build_summaries(state)
    if snapshot_updates is not None and snap_res is None:
        snap_res = CohortResult(
            theta=state.theta.clone(),
            tilt=None if state.tilt is None else state.tilt.clone(),
            lam=state.lam.clone(),
            summaries=final_summaries,
            wall_seconds=elapsed,
            e_steps=state.e_steps,
            scalar_probes=state.scalar_probes,
            peak_gpu_bytes=peak,
            null_prob=None if state.null_prob is None else state.null_prob.clone(),
        )
    if cfg.checkpoint_path is not None:
        save_checkpoint(
            cfg.checkpoint_path,
            state.theta,
            state.tilt,
            state.lam,
            max(state.updates, default=0),
            null_prob=state.null_prob,
        )
    return CohortResult(
        theta=state.theta,
        tilt=state.tilt,
        lam=state.lam,
        summaries=final_summaries,
        wall_seconds=elapsed,
        e_steps=state.e_steps,
        scalar_probes=state.scalar_probes,
        peak_gpu_bytes=peak,
        null_prob=state.null_prob,
        snapshot=snap_res,
        exact_rollbacks=state.exact_rollbacks,
        surprise_fallbacks=state.surprise_fallbacks,
        discarded_updates=state.discarded_updates,
    )
