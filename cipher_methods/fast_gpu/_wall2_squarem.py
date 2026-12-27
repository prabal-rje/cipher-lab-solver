"""Opt-in SQUAREM acceleration for the character model.

Pair successive EM updates, project a longer step onto the feasible set and score
all candidates at the same tilt. Keep the ordinary EM result if neither attempt
improves both reference scores. Recheck unstable baselines in log space.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import torch
from attrs import define
from torch import Tensor

from ._wall2_logspace import wall2_probe_logspace
from ._wall2_tc import (
    Wall2BatchData,
    Wall2BatchParams,
    Wall2CompactOperator,
    Wall2RescueRefused,
    _extract_start_params,  # pyright: ignore[reportPrivateUsage]
    format_rescue_diagnostic,
    w2_tc_e_step,
)
from ._wall2_wave import (
    Wall2WaveState,
    batch_params_valid_mask,
    clone_batch_params,
    select_wave_params,
    slice_batch_params,
    slice_opt_tilt,
)

if TYPE_CHECKING:
    from .wall2_cohort import Wall2CohortConfig

_ROUNDOFF: Final = 8.0 * float(torch.finfo(torch.float64).eps)
_SQUAREM_MAX_ALPHA: Final = 8.0
_SQUAREM_MIN_NORM_SQ: Final = 1e-30
_SCALAR_FLUSH: Final = 1e-300


@define(slots=True)
class SquaremStats:
    """Count proposals per start and extra objective evaluations per batch.

    Examples:
        >>> SquaremStats().accepts
        0
    """

    proposals: int = 0
    accepts: int = 0
    eval_calls: int = 0


@define(slots=True)
class SquaremWave(Wall2WaveState):
    """Store the initial point for each pair of EM updates.

    Active starts advance together. A failed start never rejoins the batch.
    """

    anchor_bp: Wall2BatchParams
    stats: SquaremStats
    ready: bool = False

    def advance(
        self,
        cop: Wall2CompactOperator,
        train_batch: Wall2BatchData,
        current: Wall2BatchParams,
        ordinary: Wall2BatchParams,
        objective: Tensor,
        tilt: Tensor | None,
        pin_mask: Tensor | None,
        cfg: Wall2CohortConfig,
        *,
        update_idx: int,
        wave_offset: int,
        rescued_ever: set[int],
    ) -> Wall2BatchParams:
        """Finish a pair of EM updates and keep only strictly better feasible steps.

        Args:
            cop: Compiled character transitions.
            train_batch: Fitting passages.
            current: Parameters before the ordinary EM update.
            ordinary: Parameters after that update.
            objective: Fitting objective before the update.
            tilt: Fixed consistency penalty for all comparisons.
            pin_mask: Permitted readings for known plaintext clues.
            cfg: Channel and fitting settings.
            update_idx: One-based update index.
            wave_offset: First random start in this batch.
            rescued_ever: Starts checked in log space.

        Returns:
            The chosen parameters for every start in the batch.

        Examples:
            >>> SquaremWave.__annotations__["ready"]
            'bool'
        """
        # The escape probability first becomes free after warmup. A pair cannot
        # straddle the change in the set of coordinates that EM can update.
        if _reset_after_warmup(cfg, update_idx):
            self.ready = False
            self.anchor_bp = clone_batch_params(ordinary)
            return ordinary
        if not self.ready:
            self.ready = True
            return ordinary
        self.ready = False
        active = [b for b, failed in enumerate(self.lane_failed) if not failed]
        chosen = _try_step(
            cop,
            train_batch,
            current,
            ordinary,
            objective,
            tilt,
            pin_mask,
            cfg,
            active,
            self,
            update_idx=update_idx,
            wave_offset=wave_offset,
            rescued_ever=rescued_ever,
        )
        self.anchor_bp = clone_batch_params(chosen)
        return chosen


def _reset_after_warmup(cfg: Wall2CohortConfig, update_idx: int) -> bool:
    return (
        cfg.update_channels
        and cfg.escape_mode == "on"
        and cfg.warmup_updates > 0
        and update_idx == cfg.warmup_updates + 1
    )


def _improves(value: float, before: float, ordinary: float) -> bool:
    reference = max(before, ordinary)
    return math.isfinite(value) and value > reference + _ROUNDOFF * max(1.0, abs(reference))


def _install_subset_params(
    dst: Wall2BatchParams,
    sub_idx: Tensor,
    src: Wall2BatchParams,
    accept_sub: Tensor,
) -> Wall2BatchParams:
    if not bool(accept_sub.any().item()):
        return dst
    sel_src = accept_sub.nonzero(as_tuple=False).flatten()
    sel_dst = sub_idx.index_select(0, sel_src)
    out = clone_batch_params(dst)
    out.theta.index_copy_(0, sel_dst, src.theta.index_select(0, sel_src))
    out.unit_weights.index_copy_(0, sel_dst, src.unit_weights.index_select(0, sel_src))
    out.p_mark.index_copy_(0, sel_dst, src.p_mark.index_select(0, sel_src))
    out.rho_null_mid.index_copy_(0, sel_dst, src.rho_null_mid.index_select(0, sel_src))
    out.rho_null_space.index_copy_(0, sel_dst, src.rho_null_space.index_select(0, sel_src))
    out.rho_escape.index_copy_(0, sel_dst, src.rho_escape.index_select(0, sel_src))
    out.lam.index_copy_(0, sel_dst, src.lam.index_select(0, sel_src))
    return out


def _is_escape_free(opts: Wall2CohortConfig, update_idx: int) -> bool:
    """Return True iff ``rho_escape`` is a free coordinate on ``update_idx``."""
    return opts.update_channels and opts.escape_mode == "on" and update_idx > opts.warmup_updates


def _add_scalar_sq_norms(
    base_s: Tensor, one_s: Tensor, two_s: Tensor, r_norm: Tensor, v_norm: Tensor
) -> tuple[Tensor, Tensor]:
    r_s = one_s - base_s
    v_s = (two_s - one_s) - r_s
    return r_norm + r_s.square(), v_norm + v_s.square()


def _step_sizes(
    cop: Wall2CompactOperator,
    base: Wall2BatchParams,
    one: Wall2BatchParams,
    two: Wall2BatchParams,
    opts: Wall2CohortConfig,
    *,
    esc_free: bool,
) -> tuple[Tensor, Tensor]:
    """Compute per-start S3 step sizes ``alpha in [1, 8]`` and eligibility over free coords."""
    r_th = one.theta - base.theta
    v_th = (two.theta - one.theta) - r_th
    r_norm = r_th.square().sum(dim=(1, 2))
    v_norm = v_th.square().sum(dim=(1, 2))
    if opts.update_weights and bool(cop.is_multi_unit.any().item()):
        m_u = cop.is_multi_unit
        r_w = one.unit_weights[:, m_u] - base.unit_weights[:, m_u]
        v_w = (two.unit_weights[:, m_u] - one.unit_weights[:, m_u]) - r_w
        r_norm = r_norm + r_w.square().sum(dim=1)
        v_norm = v_norm + v_w.square().sum(dim=1)
    if opts.update_channels and cop.space_unit >= 0:
        r_norm, v_norm = _add_scalar_sq_norms(base.p_mark, one.p_mark, two.p_mark, r_norm, v_norm)
    if opts.update_channels and cop.null_unit >= 0 and opts.learn_null_fraction:
        r_norm, v_norm = _add_scalar_sq_norms(
            base.rho_null_mid, one.rho_null_mid, two.rho_null_mid, r_norm, v_norm
        )
        r_norm, v_norm = _add_scalar_sq_norms(
            base.rho_null_space, one.rho_null_space, two.rho_null_space, r_norm, v_norm
        )
    if esc_free:
        r_norm, v_norm = _add_scalar_sq_norms(
            base.rho_escape, one.rho_escape, two.rho_escape, r_norm, v_norm
        )
    valid = (v_norm > _SQUAREM_MIN_NORM_SQ) & (r_norm > _SQUAREM_MIN_NORM_SQ)
    safe_v = torch.where(valid, v_norm, 1.0)
    alpha = torch.where(valid, (r_norm / safe_v).sqrt(), 1.0).clamp(1.0, _SQUAREM_MAX_ALPHA)
    use = valid & (alpha > 1.0 + _ROUNDOFF)
    return alpha, use


def _project_theta_candidate(
    base_th: Tensor,
    one_th: Tensor,
    two_th: Tensor,
    alpha: Tensor,
    pin_mask: Tensor | None,
) -> Tensor:
    a = alpha.view(-1, 1, 1)
    r = one_th - base_th
    v = (two_th - one_th) - r
    raw = (base_th + 2.0 * a * r + (a * a) * v).clamp_min(0.0)
    raw = raw.masked_fill(one_th == 0.0, 0.0)
    if pin_mask is not None:
        raw = torch.where(pin_mask.unsqueeze(0), raw, 0.0)
    col_sums = raw.sum(dim=1, keepdim=True)
    active = col_sums > 0.0
    safe_sums = torch.where(active, col_sums, 1.0)
    return torch.where(active, raw / safe_sums, two_th).contiguous()


def _project_weights_candidate(
    cop: Wall2CompactOperator,
    base_w: Tensor,
    one_w: Tensor,
    two_w: Tensor,
    alpha: Tensor,
    *,
    update_weights: bool,
) -> Tensor:
    if not update_weights or not bool(cop.is_multi_unit.any().item()):
        return two_w.contiguous()
    a = alpha.view(-1, 1)
    r = one_w - base_w
    v = (two_w - one_w) - r
    raw = (base_w + 2.0 * a * r + (a * a) * v).clamp(0.0, 1.0)
    raw = torch.where(one_w == 0.0, 0.0, raw)
    return torch.where(cop.is_multi_unit.unsqueeze(0), raw, 1.0).contiguous()


def _project_scalar_closed(
    base_s: Tensor,
    one_s: Tensor,
    two_s: Tensor,
    alpha: Tensor,
    *,
    hi: float,
    active: bool,
    lo: float = 0.0,
) -> Tensor:
    if not active:
        return two_s.contiguous()
    r = one_s - base_s
    v = (two_s - one_s) - r
    cand = (base_s + 2.0 * alpha * r + (alpha * alpha) * v).clamp(lo, hi)
    cand = torch.where(one_s == 0.0, 0.0, cand)
    if hi >= 1.0:
        cand = torch.where(one_s >= 1.0, 1.0, cand)
    return torch.where((cand < _SCALAR_FLUSH) & (one_s < 1.0), 0.0, cand).contiguous()


def _project_candidate(
    cop: Wall2CompactOperator,
    base: Wall2BatchParams,
    one: Wall2BatchParams,
    two: Wall2BatchParams,
    alpha: Tensor,
    pin_mask: Tensor | None,
    opts: Wall2CohortConfig,
    *,
    esc_free: bool,
) -> Wall2BatchParams:
    """Project S3 trial point onto Wall 2 simplex/box preserving zero and complement faces."""
    th = _project_theta_candidate(base.theta, one.theta, two.theta, alpha, pin_mask)
    w = _project_weights_candidate(
        cop,
        base.unit_weights,
        one.unit_weights,
        two.unit_weights,
        alpha,
        update_weights=opts.update_weights,
    )
    pm = _project_scalar_closed(
        base.p_mark,
        one.p_mark,
        two.p_mark,
        alpha,
        hi=1.0,
        active=opts.update_channels and cop.space_unit >= 0,
    )
    null_on = opts.update_channels and cop.null_unit >= 0 and opts.learn_null_fraction
    r0 = _project_scalar_closed(
        base.rho_null_mid,
        one.rho_null_mid,
        two.rho_null_mid,
        alpha,
        hi=opts.max_null_fraction,
        active=null_on,
    )
    r1 = _project_scalar_closed(
        base.rho_null_space,
        one.rho_null_space,
        two.rho_null_space,
        alpha,
        hi=opts.max_null_fraction,
        active=null_on,
    )
    s_esc = _project_scalar_closed(
        base.rho_escape,
        one.rho_escape,
        two.rho_escape,
        alpha,
        hi=opts.max_escape,
        active=esc_free,
        lo=opts.min_escape,
    )
    return Wall2BatchParams(
        theta=th,
        unit_weights=w,
        p_mark=pm,
        rho_null_mid=r0,
        rho_null_space=r1,
        rho_escape=s_esc,
        lam=two.lam.contiguous(),
    )


def _eval_subset_objective(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp_sub: Wall2BatchParams,
    tilt_sub: Tensor | None,
    opts: Wall2CohortConfig,
    *,
    sub_lanes: list[int],
    wave_offset: int,
    rescued_ever: set[int],
    state: SquaremWave,
) -> Tensor:
    ev_sub = w2_tc_e_step(
        cop,
        train_batch,
        bp_sub,
        tilt=tilt_sub,
        want_grad=False,
        want_post=False,
        zero_face=False,
        save_beta_all=False,
        escape_mode=opts.escape_mode,
        arrival_mode=opts.arrival_mode,
        rescue=opts.logspace_rescue,
    )
    state.stats.eval_calls += 1
    rescued_ever.update(wave_offset + sub_lanes[i] for i in ev_sub.rescued_starts)
    return ev_sub.log_z.sum(dim=0)


def _baseline_ok(oc: float, on: float) -> bool:
    if not (math.isfinite(oc) and math.isfinite(on)):
        return False
    return on >= oc - _ROUNDOFF * max(1.0, abs(oc))


def _recheck_lane_baseline_logspace(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp_one: Wall2BatchParams,
    bp_two: Wall2BatchParams,
    tilt_in: Tensor | None,
    opts: Wall2CohortConfig,
    b: int,
) -> tuple[float, float, bool]:
    p_one, lam_one = _extract_start_params(bp_one, b)
    p_two, lam_two = _extract_start_params(bp_two, b)
    t_b = None if tilt_in is None else tilt_in[b].detach().cpu().numpy()
    pr_one = wall2_probe_logspace(
        cop.op, train_batch.runs, p_one, lam=lam_one, tilt=t_b, escape_mode=opts.escape_mode
    )
    pr_two = wall2_probe_logspace(
        cop.op, train_batch.runs, p_two, lam=lam_two, tilt=t_b, escape_mode=opts.escape_mode
    )
    ls_cur = float(pr_one.log_z.sum())
    ls_nxt = float(pr_two.log_z.sum())
    return ls_cur, ls_nxt, _baseline_ok(ls_cur, ls_nxt)


def _validate_ordinary_baselines(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp_one: Wall2BatchParams,
    bp_two: Wall2BatchParams,
    obj_cur: Tensor,
    tilt_in: Tensor | None,
    pin_mask_t: Tensor | None,
    opts: Wall2CohortConfig,
    cand_lanes: list[int],
    state: SquaremWave,
    *,
    update_idx: int,
    wave_offset: int,
    rescued_ever: set[int],
) -> tuple[list[int], dict[int, float], dict[int, float]]:
    two_valid = batch_params_valid_mask(
        bp_two,
        pin_mask=pin_mask_t,
        max_null=opts.max_null_fraction,
        max_escape=opts.max_escape,
    )
    eval_lanes: list[int] = []
    for b in cand_lanes:
        if bool(two_valid[b].item()):
            eval_lanes.append(b)
        else:
            state.lane_failed[b] = True
            state.completed_updates[b] = update_idx - 1
    if not eval_lanes:
        return [], {}, {}
    idx_t = torch.tensor(eval_lanes, dtype=torch.long, device=cop.device)
    obj_nxt_sub = _eval_subset_objective(
        cop,
        train_batch,
        slice_batch_params(bp_two, idx_t),
        slice_opt_tilt(tilt_in, idx_t),
        opts,
        sub_lanes=eval_lanes,
        wave_offset=wave_offset,
        rescued_ever=rescued_ever,
        state=state,
    )
    valid_lanes: list[int] = []
    cur_map: dict[int, float] = {}
    nxt_map: dict[int, float] = {}
    for pos, b in enumerate(eval_lanes):
        oc = float(obj_cur[b].item())
        on = float(obj_nxt_sub[pos].item())
        if _baseline_ok(oc, on):
            valid_lanes.append(b)
            cur_map[b], nxt_map[b] = oc, on
            continue
        if opts.logspace_rescue == "refuse":
            reason = f"score_fell(update={update_idx},start={wave_offset + b})"
            raise Wall2RescueRefused(
                format_rescue_diagnostic(bp_two, {b: reason}, context="squarem_baseline")
            )
        rescued_ever.add(wave_offset + b)
        ls_c, ls_n, ok = _recheck_lane_baseline_logspace(
            cop, train_batch, bp_one, bp_two, tilt_in, opts, b
        )
        if ok:
            valid_lanes.append(b)
            cur_map[b], nxt_map[b] = ls_c, ls_n
        else:
            state.lane_failed[b] = True
            state.completed_updates[b] = update_idx - 1
    return valid_lanes, cur_map, nxt_map


def _eval_valid_candidates(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    cand_sub: Wall2BatchParams,
    sub_t: Tensor,
    tilt_in: Tensor | None,
    pin_mask_t: Tensor | None,
    opts: Wall2CohortConfig,
    remaining: list[int],
    *,
    wave_offset: int,
    rescued_ever: set[int],
    state: SquaremWave,
) -> tuple[list[bool], list[float]]:
    valid_mask = batch_params_valid_mask(
        cand_sub,
        pin_mask=pin_mask_t,
        max_null=opts.max_null_fraction,
        max_escape=opts.max_escape,
    )
    valid_flags = [bool(valid_mask[i].item()) for i in range(len(remaining))]
    valid_pos = [i for i, ok in enumerate(valid_flags) if ok]
    scores = [-math.inf] * len(remaining)
    if not valid_pos:
        return valid_flags, scores
    vp_t = torch.tensor(valid_pos, dtype=torch.long, device=cop.device)
    v_lanes = [remaining[i] for i in valid_pos]
    v_orig_t = sub_t.index_select(0, vp_t)
    obj_v = _eval_subset_objective(
        cop,
        train_batch,
        slice_batch_params(cand_sub, vp_t),
        slice_opt_tilt(tilt_in, v_orig_t),
        opts,
        sub_lanes=v_lanes,
        wave_offset=wave_offset,
        rescued_ever=rescued_ever,
        state=state,
    )
    for k, pos in enumerate(valid_pos):
        scores[pos] = float(obj_v[k].item())
    return valid_flags, scores


def _run_squarem_attempts(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp_one: Wall2BatchParams,
    bp_two: Wall2BatchParams,
    chosen: Wall2BatchParams,
    alpha_full: Tensor,
    tilt_in: Tensor | None,
    pin_mask_t: Tensor | None,
    opts: Wall2CohortConfig,
    valid_lanes: list[int],
    cur_map: dict[int, float],
    nxt_map: dict[int, float],
    state: SquaremWave,
    *,
    esc_free: bool,
    update_idx: int,
    wave_offset: int,
    rescued_ever: set[int],
) -> Wall2BatchParams:
    remaining = list(valid_lanes)
    cur_alpha = alpha_full.clone()
    for attempt in range(2):
        if not remaining:
            break
        if attempt == 0:
            state.stats.proposals += len(remaining)
        sub_t = torch.tensor(remaining, dtype=torch.long, device=cop.device)
        a_sub = cur_alpha.index_select(0, sub_t)
        cand_sub = _project_candidate(
            cop,
            slice_batch_params(state.anchor_bp, sub_t),
            slice_batch_params(bp_one, sub_t),
            slice_batch_params(bp_two, sub_t),
            a_sub,
            pin_mask_t,
            opts,
            esc_free=esc_free,
        )
        valid_flags, cand_scores = _eval_valid_candidates(
            cop,
            train_batch,
            cand_sub,
            sub_t,
            tilt_in,
            pin_mask_t,
            opts,
            remaining,
            wave_offset=wave_offset,
            rescued_ever=rescued_ever,
            state=state,
        )
        acc_flags: list[bool] = []
        next_rem: list[int] = []
        for pos, b in enumerate(remaining):
            cv = cand_scores[pos]
            ok = valid_flags[pos] and _improves(cv, cur_map[b], nxt_map[b])
            acc_flags.append(ok)
            if ok:
                state.stats.accepts += 1
            else:
                next_a = 1.0 + 0.5 * (float(cur_alpha[b].item()) - 1.0)
                if next_a > 1.0 + _ROUNDOFF:
                    cur_alpha[b] = next_a
                    next_rem.append(b)
        acc_t = torch.tensor(acc_flags, dtype=torch.bool, device=cop.device)
        chosen = _install_subset_params(chosen, sub_t, cand_sub, acc_t)
        remaining = next_rem
    return chosen


def _try_step(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp_one: Wall2BatchParams,
    bp_two: Wall2BatchParams,
    obj_cur: Tensor,
    tilt_in: Tensor | None,
    pin_mask_t: Tensor | None,
    opts: Wall2CohortConfig,
    ready_lanes: list[int],
    state: SquaremWave,
    *,
    update_idx: int,
    wave_offset: int,
    rescued_ever: set[int],
) -> Wall2BatchParams:
    """Evaluate the S3 proposal for each surviving random start."""
    esc_free = _is_escape_free(opts, update_idx)
    alpha_full, use_mask = _step_sizes(
        cop, state.anchor_bp, bp_one, bp_two, opts, esc_free=esc_free
    )
    cand_lanes = [b for b in ready_lanes if bool(use_mask[b].item())]
    chosen = clone_batch_params(bp_two)
    if cand_lanes:
        valid_lanes, cur_map, nxt_map = _validate_ordinary_baselines(
            cop,
            train_batch,
            bp_one,
            bp_two,
            obj_cur,
            tilt_in,
            pin_mask_t,
            opts,
            cand_lanes,
            state,
            update_idx=update_idx,
            wave_offset=wave_offset,
            rescued_ever=rescued_ever,
        )
        if valid_lanes:
            chosen = _run_squarem_attempts(
                cop,
                train_batch,
                bp_one,
                bp_two,
                chosen,
                alpha_full,
                tilt_in,
                pin_mask_t,
                opts,
                valid_lanes,
                cur_map,
                nxt_map,
                state,
                esc_free=esc_free,
                update_idx=update_idx,
                wave_offset=wave_offset,
                rescued_ever=rescued_ever,
            )
    failed = torch.tensor(state.lane_failed, dtype=torch.bool, device=cop.device)
    return select_wave_params(failed, bp_one, chosen)
