"""Batched GPU/Host multi-start Wall 2 (M1-M4) EM + tiled PR1 cohort optimizer.

Fit with monotone batched EM and unit-tiled PR1. Recover invalid lanes in log space.
- Width-stratified start generation respecting ``pin_mask`` and dormant zero-count columns.
- M3 5-step simultaneous monotone generalized MM in FP64 (fixed-statistics auxiliary objective).
- M1/M2/M4 channel M-steps with explicit 25-update escape warmup (``s = 0.02`` on updates
  ``1..25``, free at ``26+``, pinned ``0.0`` when ``escape_mode="off"``).
- Exact single-state final witness evaluation (objective, gradient, non-cancelling dual gap
  without advancing tilt, strict ``BoxKKTCertificate``) and training-only MDL interval ranking.

File map:
- Config & result records: ``Wall2CohortConfig``, ``Wall2CohortResult``.
- Batched M-steps & tiled PR1 sweep: ``_batch_m_step_theta``, ``_batch_m_step_weights``,
  ``_batch_m_step_channels``, ``_run_pr1_sweep_for_wave``.
- Final witness certification & ranking: ``_certify_wave_final_state``, ``analyze_wall2_hills``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from attrs import define
from attrs import evolve as replace
from numpy.typing import NDArray
from torch import Tensor

from ._wall2_logspace import (
    SupportCache,
    wall2_e_step_logspace,
    wall2_structural_reachability,
)
from ._wall2_squarem import SquaremStats, SquaremWave
from ._wall2_tc import (
    ArrivalMode,
    LogspaceRescueMode,
    ResolvedArrivalMode,
    Wall2BatchData,
    Wall2BatchEvaluation,
    Wall2BatchParams,
    Wall2CompactOperator,
    Wall2RescueRefused,
    Wall2TileRescueNeeded,
    _build_wall2_face_theta,  # pyright: ignore[reportPrivateUsage]
    _extract_start_params,  # pyright: ignore[reportPrivateUsage]
    admit_wall2_wave_size,
    build_wall2_code_occ_csr,
    build_wall2_compact_operator,
    format_rescue_diagnostic,
    prepare_wall2_batch,
    w2_pr1_project_tile,
    w2_tc_e_step,
    w2_tc_post_tile,
)
from ._wall2_wave import (
    Wall2WaveState,
    batch_params_valid_mask,
    clone_batch_params,
    recover_invalid_current_lanes,
    select_wave_params,
    slice_batch_params,
    slice_opt_tilt,
)
from .char_trie import (
    AtomicEscapeModel,
    BoundaryMarkMode,
    CompiledReadingOperator,
    EscapeMode,
)
from .engine import Device
from .hills import (
    ELIGIBLE_START_STATUSES,
    HillAnalysis,
    cluster_hills,
    generate_starts,
    generate_width_stratified_starts,
    profiled_training_lower_bound,
    train_start_rank_key,
)
from .optimizer import Regularization, StartStatus, StartSummary
from .wall2_model import (
    Wall2Evaluation,
    Wall2Params,
    Wall2Run,
    augment_wall2_params_reserved_oov,
)
from .wall2_optim import (
    BoxKKTCertificate,
    _block_dual_gap_exact,  # pyright: ignore[reportPrivateUsage]
    _build_code_occ_groups,  # pyright: ignore[reportPrivateUsage]
    _is_zero_face_block,  # pyright: ignore[reportPrivateUsage]
    wall2_box_kkt_certificate,
    wall2_mdl_code_sigma,
)

_F64 = torch.float64
_NP_F64 = np.float64
# A zero escape rate is absorbing. It also leaves the positions that only an escape reaches
# without mass, and the scaled kernels then report an underflow. Four forced escapes in a row
# cost about 380 nats at this floor, below the 500-nat exponent guard of the kernels.
_ESCAPE_FLOOR = 1e-40

# Only interactive requests opt in. Library and benchmark calls retain the full schedule.
interactive_kkt: ContextVar[bool] = ContextVar("interactive_kkt", default=False)


@define(slots=True)
class InteractiveSchedule:
    """Share the seeded start matrix and progress clock across one UI job.

    Examples:
        >>> InteractiveSchedule(4, lambda *_: None).offset
        0
    """

    total: int
    notify: Callable[[int, int, int], None]
    offset: int = 0
    initial: Tensor | None = None


interactive_schedule: ContextVar[InteractiveSchedule | None] = ContextVar(
    "interactive_schedule", default=None
)


def _check_wave(update: int, cfg: Wall2CohortConfig) -> bool:
    return (
        interactive_kkt.get()
        and cfg.warmup_updates < update < cfg.max_updates
        and update in (32, 64, 128, 256, 512, 768)
    )


# === Config and result records ===


@define(frozen=True, slots=True)
class Wall2CohortConfig:
    """Frozen schedule and channel settings for batched multi-start Wall 2 fitting."""

    starts: int = 32
    max_updates: int = 80
    pr1_inner_steps: int = 1
    tile_units: int = 64
    tolerance: float = 1e-6
    profiling_tolerance: float = 1e-6
    max_null_fraction: float = 0.5
    learn_null_fraction: bool = True
    max_escape: float = 1.0
    warmup_updates: int = 25
    s_warmup: float = 0.02
    escape_mode: EscapeMode = "on"
    boundary_marks: BoundaryMarkMode = "optional"
    regularization: Regularization = "pr1"
    arrival_mode: ArrivalMode = "auto"
    logspace_rescue: LogspaceRescueMode = "logspace"
    wave_size: int = 64
    seed: int = 0
    start_kind: Literal["auto", "dirichlet", "width_stratified"] = "auto"
    multi_weight_init: float = 0.5
    p_mark_init: float = 0.5
    null_prior: float = 0.05
    mdl_length_scale: float = 1.0
    update_weights: bool = True
    update_channels: bool = True
    fixed_sweeps: bool = False
    price_constructed_only: bool = False
    observer: Callable[[str, int], None] | None = None

    @property
    def min_escape(self) -> float:
        """Return the lowest learned escape rate, which is never zero for a positive cap.

        Examples:
            >>> Wall2CohortConfig().min_escape, Wall2CohortConfig(max_escape=0.0).min_escape
            (1e-40, 0.0)
        """
        return min(_ESCAPE_FLOOR, self.max_escape)

    def mark(self, event: str, index: int) -> None:
        """Notify an optional timing observer at a wave boundary or after an update.

        Args:
            event: Boundary name.
            index: Start offset or one-based update number.
        Examples:
            >>> Wall2CohortConfig().mark("setup", 0)
        """
        if self.observer is not None:
            self.observer(event, index)


@define(frozen=True, slots=True)
class Wall2CohortResult:
    """Complete multi-start Wall 2 analysis, fitted parameters, and held-out BPG scores."""

    analysis: HillAnalysis
    all_params: tuple[Wall2Params, ...]
    all_train_counts: Tensor  # (B_total, S, U) on CPU
    certificates: tuple[BoxKKTCertificate, ...]
    val_bpg_scores: tuple[float, ...] | None
    val_atomic_floor_bpg: float | None
    rescued_starts_ever: frozenset[int]
    arrival_mode_used: ResolvedArrivalMode
    warnings: tuple[str, ...] = ()
    squarem_proposals: int = 0
    squarem_accepts: int = 0


# === Batched M-steps ===


def _batch_m_step_theta(counts: Tensor, prev_theta: Tensor, pin_mask: Tensor | None) -> Tensor:
    masked = counts if pin_mask is None else torch.where(pin_mask.unsqueeze(0), counts, 0.0)
    col_sums = masked.sum(dim=1, keepdim=True)
    active = col_sums > 0.0
    safe_sums = torch.where(active, col_sums, 1.0)
    return torch.where(active, masked / safe_sums, prev_theta).contiguous()


def _check_weight_denominator(counts: Tensor, positive: Tensor, active: Tensor | None) -> None:
    impossible = (counts > 0.0) & ~positive
    check = impossible if active is None else impossible[active]
    if bool(check.any().item()):
        raise ArithmeticError("Positive reading count without lexical exposure")


def _batch_m_step_weights(
    cop: Wall2CompactOperator,
    ev: Wall2BatchEvaluation,
    prev_weights: Tensor,
    *,
    max_iters: int = 5,
    tol: float = 1e-10,
    fixed_sweeps: bool = False,
    active_mask: Tensor | None = None,
) -> Tensor:
    """M3 5-step simultaneous monotone generalized MM on the fixed-statistics auxiliary."""
    if not bool(cop.is_multi_unit.any().item()) or max_iters <= 0:
        return prev_weights
    a_m = cop.a_unit[cop.is_multi_unit]  # (U_m, C)
    n_m = ev.unit_counts[:, cop.is_multi_unit]  # (B, U_m)
    n_dep = ev.lexical_departures  # (B, C)
    w_m = prev_weights[:, cop.is_multi_unit].clone()
    has_act = active_mask is not None and bool(active_mask.any().item())
    for _ in range(max_iters):
        z_c = 1.0 + w_m @ a_m  # (B, C)
        denom = (n_dep / z_c) @ a_m.t()  # (B, U_m)
        pos_d = denom > 0.0
        safe_d = torch.where(pos_d, denom, 1.0)
        cand = torch.clamp(n_m / safe_d, min=0.0, max=1.0)
        w_next = torch.where(pos_d, cand, w_m)
        if fixed_sweeps:
            _check_weight_denominator(n_m, pos_d, active_mask)
            w_m = w_next
            continue
        diff = (w_next - w_m).abs()
        max_t = diff[active_mask].max() if (has_act and active_mask is not None) else diff.max()
        w_m = w_next
        if float(max_t.item()) <= tol:
            break
    out = prev_weights.clone()
    out[:, cop.is_multi_unit] = w_m
    return out.contiguous()


def _batch_m_step_channels(
    cop: Wall2CompactOperator,
    ev: Wall2BatchEvaluation,
    bp: Wall2BatchParams,
    cfg: Wall2CohortConfig,
    update_idx: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    b_cnt = int(bp.theta.shape[0])
    dev = cop.device
    if cop.space_unit >= 0:
        p_den = ev.marked_space_count + ev.silent_space_count
        p_ok = p_den > 0.0
        p_mark = torch.where(
            p_ok,
            (ev.marked_space_count / torch.where(p_ok, p_den, 1.0)).clamp(0.0, 1.0),
            bp.p_mark,
        )
    else:
        p_mark = torch.zeros(b_cnt, dtype=_F64, device=dev)

    if cop.null_unit >= 0 and cfg.learn_null_fraction:
        r0_ok = ev.null_mid_exposure > 0.0
        r0 = torch.where(
            r0_ok,
            (ev.null_mid_count / torch.where(r0_ok, ev.null_mid_exposure, 1.0)).clamp(
                0.0, cfg.max_null_fraction
            ),
            bp.rho_null_mid,
        )
        r1_ok = ev.null_space_exposure > 0.0
        r1 = torch.where(
            r1_ok,
            (ev.null_space_count / torch.where(r1_ok, ev.null_space_exposure, 1.0)).clamp(
                0.0, cfg.max_null_fraction
            ),
            bp.rho_null_space,
        )
    elif cop.null_unit >= 0:
        r0, r1 = bp.rho_null_mid, bp.rho_null_space
    else:
        r0 = torch.zeros(b_cnt, dtype=_F64, device=dev)
        r1 = torch.zeros(b_cnt, dtype=_F64, device=dev)

    if cfg.escape_mode == "off":
        s_esc = torch.zeros(b_cnt, dtype=_F64, device=dev)
    elif 1 <= update_idx <= cfg.warmup_updates:
        s_esc = torch.full((b_cnt,), float(cfg.s_warmup), dtype=_F64, device=dev)
    else:
        tot_p = ev.pieces.sum(dim=0)
        p_pos = tot_p > 0.0
        s_esc = torch.where(
            p_pos,
            (ev.escape_count / torch.where(p_pos, tot_p, 1.0)).clamp(0.0, cfg.max_escape),
            bp.rho_escape,
        )
    if cfg.escape_mode == "on":
        s_esc = s_esc.clamp_min(cfg.min_escape)
    return (
        torch.where(p_mark < 1e-300, 0.0, p_mark).contiguous(),
        torch.where(r0 < 1e-300, 0.0, r0).contiguous(),
        torch.where(r1 < 1e-300, 0.0, r1).contiguous(),
        torch.where(s_esc < 1e-300, 0.0, s_esc).contiguous(),
    )


# === Tiled PR1 sweep with tile-failure restart ===


def _augment_ev_with_rescued(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    ev: Wall2BatchEvaluation,
    tilt_in: Tensor,
    failed_starts: tuple[int, ...],
    escape_mode: EscapeMode,
) -> Wall2BatchEvaluation:
    st = ev.saved_state
    assert st is not None
    new_wit = dict(st.rescued_witnesses)
    new_par = dict(st.rescued_params)
    new_res = set(st.rescued_starts)
    for b in failed_starts:
        p_b, lam_b = _extract_start_params(bp, b)
        t_b = tilt_in[b].detach().cpu().numpy()
        res = wall2_e_step_logspace(
            cop.op,
            train_batch.runs,
            train_batch.total_occurrences,
            p_b,
            lam=lam_b,
            tilt=t_b,
            zero_face_slots=True,
            escape_mode=escape_mode,
            materialize_posterior=False,
        )
        new_par[b] = p_b
        new_wit[b] = res.run_witnesses
        new_res.add(b)
    new_st = replace(
        st,
        rescued_starts=frozenset(new_res),
        rescued_witnesses=new_wit,
        rescued_params=new_par,
    )
    return replace(ev, saved_state=new_st, rescued_starts=frozenset(new_res))


def _enforce_tile_pr1_feasibility(
    tilt_tile: Tensor,
    occ_codes: Tensor,
    code_sigma: Tensor,
) -> None:
    """Shave 1-2 ULP FP64 projection overshoot so exact rational block sums stay <= sigma."""
    o_cnt = int(tilt_tile.shape[1])
    if o_cnt == 0:
        return
    b_cnt, u_len = int(tilt_tile.shape[0]), int(tilt_tile.shape[2])
    s_cnt = int(code_sigma.shape[0])
    dev = tilt_tile.device
    idx = occ_codes.view(1, o_cnt, 1).expand(b_cnt, o_cnt, u_len)
    sum_t = torch.zeros((b_cnt, s_cnt, u_len), dtype=_F64, device=dev)
    sum_t.scatter_add_(1, idx, tilt_tile)
    pos_cnt = torch.zeros((b_cnt, s_cnt, u_len), dtype=_F64, device=dev)
    pos_cnt.scatter_add_(1, idx, (tilt_tile > 0.0).to(_F64))
    safe_lim = code_sigma.view(1, s_cnt, 1) * (1.0 - 4.440892098500626e-16 * (pos_cnt + 2.0))
    over = (sum_t > safe_lim) & (sum_t > 0.0) & (safe_lim > 0.0)
    if bool(over.any().item()):
        sc = torch.where(over, (safe_lim / torch.where(over, sum_t, 1.0)).clamp(0.0, 1.0), 1.0)
        tilt_tile.mul_(sc.gather(1, idx))


def _sweep_pr1_tiles_once(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    ev: Wall2BatchEvaluation,
    code_offsets: Tensor,
    code_occurrences: Tensor,
    code_sigma: Tensor,
    tilt_in: Tensor,
    tilt_out: Tensor,
    *,
    tile_units: int,
    glyphs: int,
    escape_mode: EscapeMode,
) -> tuple[Tensor, Tensor]:
    b_cnt = int(bp.theta.shape[0])
    dg_max = torch.zeros(b_cnt, dtype=_F64, device=cop.device)
    dg_sum = torch.zeros(b_cnt, dtype=_F64, device=cop.device)
    step = max(1, min(tile_units, cop.u_total))
    for u0 in range(0, cop.u_total, step):
        u_len = min(step, cop.u_total - u0)
        p_tile = w2_tc_post_tile(
            cop, train_batch, bp, ev, u_start=u0, u_tile=u_len, tilt=tilt_in, zero_face=True
        )
        t_max, t_sum = w2_pr1_project_tile(
            cop,
            bp,
            code_offsets,
            code_occurrences,
            code_sigma,
            tilt_in,
            p_tile,
            tilt_out,
            u_start=u0,
            u_tile=u_len,
            glyphs=glyphs,
            zero_face=True,
            escape_mode=escape_mode,
        )
        _enforce_tile_pr1_feasibility(
            tilt_out[:, :, u0 : u0 + u_len], train_batch.occ_codes, code_sigma
        )
        dg_max = torch.maximum(dg_max, t_max)
        dg_sum = dg_sum + t_sum
    return dg_max, dg_sum


def _run_pr1_sweep_for_wave(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    code_offsets: Tensor,
    code_occurrences: Tensor,
    code_sigma: Tensor,
    tilt_in: Tensor,
    tilt_out: Tensor,
    cfg: Wall2CohortConfig,
    rescued_ever: set[int],
    wave_offset: int,
    *,
    steps_override: int | None = None,
    lane_indices: Sequence[int] | None = None,
) -> tuple[Tensor, Tensor, int]:
    e_steps = 0
    n_steps = cfg.pr1_inner_steps if steps_override is None else steps_override
    for _ in range(n_steps):
        ev = w2_tc_e_step(
            cop,
            train_batch,
            bp,
            tilt=tilt_in,
            want_grad=False,
            want_post=False,
            zero_face=True,
            save_beta_all=True,
            escape_mode=cfg.escape_mode,
            arrival_mode=cfg.arrival_mode,
            rescue=cfg.logspace_rescue,
        )
        e_steps += 1
        rescued_ever.update(
            wave_offset + (b if lane_indices is None else lane_indices[b])
            for b in ev.rescued_starts
        )
        try:
            _, dgs = _sweep_pr1_tiles_once(
                cop,
                train_batch,
                bp,
                ev,
                code_offsets,
                code_occurrences,
                code_sigma,
                tilt_in,
                tilt_out,
                tile_units=cfg.tile_units,
                glyphs=train_batch.total_glyphs,
                escape_mode=cfg.escape_mode,
            )
        except Wall2TileRescueNeeded as err:
            if cfg.logspace_rescue == "refuse":
                reasons = {b: f"post_tile_rescue({err})" for b in err.failed_starts}
                raise Wall2RescueRefused(
                    format_rescue_diagnostic(bp, reasons, context="pr1_tile_sweep")
                ) from err
            rescued_ever.update(
                wave_offset + (b if lane_indices is None else lane_indices[b])
                for b in err.failed_starts
            )
            ev = _augment_ev_with_rescued(
                cop, train_batch, bp, ev, tilt_in, err.failed_starts, cfg.escape_mode
            )
            _, dgs = _sweep_pr1_tiles_once(
                cop,
                train_batch,
                bp,
                ev,
                code_offsets,
                code_occurrences,
                code_sigma,
                tilt_in,
                tilt_out,
                tile_units=cfg.tile_units,
                glyphs=train_batch.total_glyphs,
                escape_mode=cfg.escape_mode,
            )
        tilt_in, tilt_out = tilt_out, tilt_in
        if not cfg.fixed_sweeps and float(dgs.max().item()) <= cfg.tolerance:
            break
    return tilt_in, tilt_out, e_steps


# === Final single-state witness certification ===


def _accumulate_tile_dual_gap_vec(
    p_tile: Tensor,
    t_tile: Tensor,
    occ_codes: Tensor,
    has_occ: Tensor,
    code_sigma_t: Tensor,
    active_blk: Tensor,
    sum_imbs: Tensor,
    feas: Tensor,
) -> None:
    """Accumulate non-cancelling FP64 PR1 dual gap and feasibility for one unit tile on device."""
    b_cnt, o_cnt, u_len = int(p_tile.shape[0]), int(p_tile.shape[1]), int(p_tile.shape[2])
    s_cnt = int(code_sigma_t.shape[0])
    dev = p_tile.device
    if o_cnt == 0:
        return
    bad_t = (t_tile < 0.0) | (~torch.isfinite(t_tile))
    feas.logical_and_(~bad_t.any(dim=(1, 2)))
    idx = occ_codes.view(1, o_cnt, 1).expand(b_cnt, o_cnt, u_len)
    sum_t = torch.zeros((b_cnt, s_cnt, u_len), dtype=_F64, device=dev)
    sum_t.scatter_add_(1, idx, torch.where(torch.isfinite(t_tile), t_tile, 0.0))
    sig_3d = code_sigma_t.view(1, s_cnt, 1)
    sum_gt = (sum_t > sig_3d) & has_occ.view(1, s_cnt, 1)
    feas.logical_and_(~sum_gt.any(dim=(1, 2)))

    occ_active = active_blk.gather(1, idx)
    bad_p = (occ_active & (~torch.isfinite(p_tile))).any(dim=(1, 2))
    p_fin = torch.where(torch.isfinite(p_tile), p_tile, 0.0)
    max_p = torch.full((b_cnt, s_cnt, u_len), -float("inf"), dtype=_F64, device=dev)
    max_p.scatter_reduce_(1, idx, p_fin, reduce="amax", include_self=False)
    max_p = torch.where(has_occ.view(1, s_cnt, 1), max_p, 0.0)
    comp_occ = torch.where(occ_active, t_tile * (max_p.gather(1, idx) - p_fin), 0.0)
    comp_gap = torch.zeros((b_cnt, s_cnt, u_len), dtype=_F64, device=dev)
    comp_gap.scatter_add_(1, idx, comp_occ)
    slack = (sig_3d - sum_t).clamp_min(0.0)
    blk_gap = torch.where(active_blk, comp_gap + slack * max_p, 0.0)
    tile_sum = blk_gap.sum(dim=(1, 2))
    sum_imbs.add_(torch.where(bad_p | (~feas), float("inf"), tile_sum))


def _verify_candidate_start_exact(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    ev_final: Wall2BatchEvaluation,
    groups: list[NDArray[np.int64]],
    code_sigma_np: NDArray[np.float64],
    tilt_in: Tensor,
    cfg: Wall2CohortConfig,
    b: int,
    support: SupportCache,
) -> tuple[float, bool, bool]:
    """Run exact Fraction + structural reachability audit on a candidate-stationary start."""
    p_b, _ = _extract_start_params(bp, b)
    t_b = tilt_in[b].detach().cpu().numpy()
    r_b = wall2_structural_reachability(
        cop.op,
        train_batch.runs,
        train_batch.total_occurrences,
        p_b,
        tilt=t_b,
        escape_mode=cfg.escape_mode,
        support=support,
    ).occ_unit_reachable
    sum_imb = 0.0
    all_feas = True
    all_struct = True
    step = max(1, min(cfg.tile_units, cop.u_total))
    for u0 in range(0, cop.u_total, step):
        u_len = min(step, cop.u_total - u0)
        p_tile = (
            w2_tc_post_tile(
                cop,
                train_batch,
                bp,
                ev_final,
                u_start=u0,
                u_tile=u_len,
                tilt=tilt_in,
                zero_face=True,
            )[b]
            .detach()
            .cpu()
            .numpy()
        )
        for c, occs in enumerate(groups):
            if occs.size == 0:
                continue
            sig = float(code_sigma_np[c])
            for du in range(u_len):
                u = u0 + du
                is_f = _is_zero_face_block(cop.op, p_b, c, u)
                imb, feas, s_ok = _block_dual_gap_exact(
                    t_b[occs, u], p_tile[occs, du], sig, is_face=is_f, reachable_mask=r_b[occs, u]
                )
                sum_imb += imb
                all_feas = all_feas and feas
                all_struct = all_struct and s_ok
    return sum_imb, all_feas, all_struct


def _measure_wave_exact_dual_gaps(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    ev_final: Wall2BatchEvaluation,
    occ_codes_np: NDArray[np.int64],
    code_sigma_np: NDArray[np.float64],
    tilt_in: Tensor,
    cfg: Wall2CohortConfig,
) -> tuple[list[float], list[bool], list[bool]]:
    """Measure non-cancelling PR1 dual gaps vectorized on device, auditing candidates exactly."""
    b_cnt, s_cnt = int(bp.theta.shape[0]), int(bp.theta.shape[1])
    dev = cop.device
    occ_codes_t = train_batch.occ_codes
    code_sigma_t = torch.tensor(code_sigma_np, dtype=_F64, device=dev)
    has_occ = torch.zeros(s_cnt, dtype=torch.bool, device=dev)
    if int(occ_codes_t.numel()) > 0:
        has_occ.index_fill_(0, occ_codes_t, True)
    face_th = _build_wall2_face_theta(cop, bp, cfg.escape_mode)
    sig_pos = code_sigma_t > 0.0

    sum_imbs_t = torch.zeros(b_cnt, dtype=_F64, device=dev)
    feas_t = torch.ones(b_cnt, dtype=torch.bool, device=dev)
    step = max(1, min(cfg.tile_units, cop.u_total))
    for u0 in range(0, cop.u_total, step):
        u_len = min(step, cop.u_total - u0)
        p_tile = w2_tc_post_tile(
            cop, train_batch, bp, ev_final, u_start=u0, u_tile=u_len, tilt=tilt_in, zero_face=True
        )
        t_tile = tilt_in[:, :, u0 : u0 + u_len]
        active_blk = (
            (face_th[:, :, u0 : u0 + u_len] > 0.0)
            & has_occ.view(1, s_cnt, 1)
            & sig_pos.view(1, s_cnt, 1)
        )
        _accumulate_tile_dual_gap_vec(
            p_tile, t_tile, occ_codes_t, has_occ, code_sigma_t, active_blk, sum_imbs_t, feas_t
        )

    denom = float(max(1, train_batch.total_glyphs))
    dgs_list = [float(sum_imbs_t[b].item()) / denom for b in range(b_cnt)]
    feas_list = [bool(feas_t[b].item()) for b in range(b_cnt)]
    struct_list = [False] * b_cnt

    # Run exact Fraction + structural reachability audit ONLY for starts that could certify.
    cand_starts = [
        b
        for b in range(b_cnt)
        if feas_list[b] and math.isfinite(dgs_list[b]) and dgs_list[b] <= cfg.profiling_tolerance
    ]
    if cand_starts:
        support = SupportCache.from_operator(cop.op)
        groups = _build_code_occ_groups(occ_codes_np, s_cnt)
        for b in cand_starts:
            ex_sum, ex_feas, ex_struct = _verify_candidate_start_exact(
                cop, train_batch, bp, ev_final, groups, code_sigma_np, tilt_in, cfg, b, support
            )
            dgs_list[b] = ex_sum / denom if ex_feas else math.inf
            feas_list[b] = ex_feas
            struct_list[b] = ex_struct
    return dgs_list, feas_list, struct_list


def _build_start_eval_cpu(
    cop: Wall2CompactOperator, ev: Wall2BatchEvaluation, b: int
) -> Wall2Evaluation:
    lz = ev.log_z[:, b].detach().cpu().numpy()
    pc = ev.pieces[:, b].detach().cpu().numpy()
    cv = ev.coverage[:, b].detach().cpu().numpy()
    return Wall2Evaluation(
        log_z=lz,
        counts=ev.counts[b].detach().cpu().numpy(),
        gradient=ev.gradient[b].detach().cpu().numpy(),
        posterior=np.empty((0, cop.u_total), dtype=_NP_F64),
        pieces=pc,
        coverage=cv,
        unit_counts=ev.unit_counts[b].detach().cpu().numpy(),
        lexical_departures=ev.lexical_departures[b].detach().cpu().numpy(),
        grad_unit_weights=ev.grad_unit_weights[b].detach().cpu().numpy(),
        marked_space_count=float(ev.marked_space_count[b].item()),
        silent_space_count=float(ev.silent_space_count[b].item()),
        grad_p_mark=float(ev.grad_p_mark[b].item()),
        null_mid_count=float(ev.null_mid_count[b].item()),
        null_mid_exposure=float(ev.null_mid_exposure[b].item()),
        grad_rho_null_mid=float(ev.grad_rho_null_mid[b].item()),
        null_space_count=float(ev.null_space_count[b].item()),
        null_space_exposure=float(ev.null_space_exposure[b].item()),
        grad_rho_null_space=float(ev.grad_rho_null_space[b].item()),
        escape_count=float(ev.escape_count[b].item()),
        total_pieces=float(pc.sum()),
        grad_rho_escape=float(ev.grad_rho_escape[b].item()),
        occ_null_mid_dot=np.empty(0, dtype=_NP_F64),
        occ_null_space_dot=np.empty(0, dtype=_NP_F64),
        occ_lex_raw_dot=np.empty((0, cop.u_lex), dtype=_NP_F64),
        gradient_overflow=bool(ev.gradient_overflow[b].item()),
        rescued_logspace=(b in ev.rescued_starts),
    )


def _status_from_cert(lz_sum: float, cert: BoxKKTCertificate) -> StartStatus:
    if not math.isfinite(lz_sum):
        return "numerical_failure"
    if cert.certificate_scope != "uncertified":
        return "stationary"
    if cert.fixed_tilt_diagnostic_below_tol:
        return "uncertified"
    return "capped"


def _make_failed_cert(tol: float) -> BoxKKTCertificate:
    return BoxKKTCertificate(
        ub_box_per_glyph=math.inf,
        weight_kkt_per_glyph=math.inf,
        p_mark_kkt_per_glyph=math.inf,
        rho_null_mid_kkt_per_glyph=math.inf,
        rho_null_space_kkt_per_glyph=math.inf,
        rho_escape_kkt_per_glyph=math.inf,
        theta_kkt_per_glyph=math.inf,
        dual_gap_sum_per_glyph=None,
        tol=tol,
        common_witness_bound_certified=False,
        exact_first_order_stationary=False,
        p_mark_opening_scope="not_applicable",
        theta_kkt_sum_per_glyph=math.inf,
        ub_joint_per_glyph=math.inf,
        certificate_scope="uncertified",
        fixed_tilt_diagnostic_below_tol=False,
    )


def _make_failed_summary(start_idx: int, updates_done: int) -> StartSummary:
    return StartSummary(
        index=start_idx,
        status="numerical_failure",
        updates=updates_done,
        stable_updates=0,
        objective=-math.inf,
        lam=0.0,
        pieces=0.0,
        kkt_gap=math.inf,
        dual_gap=math.inf,
        held_residual=0.0,
        map_residual=0.0,
        objective_change=None,
        zero_face_escapes=0,
        null_fraction=0.0,
        dual_gap_sum=None,
    )


def _certify_surviving_subset(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp_sub: Wall2BatchParams,
    occ_codes_np: NDArray[np.int64],
    code_sigma_np: NDArray[np.float64] | None,
    tilt_sub: Tensor | None,
    cfg: Wall2CohortConfig,
    wave_offset: int,
    surv_lanes: list[int],
    rescued_ever: set[int],
) -> tuple[Wall2BatchEvaluation, list[float], list[bool], list[bool]]:
    use_pr1 = code_sigma_np is not None and tilt_sub is not None
    ev_final = w2_tc_e_step(
        cop,
        train_batch,
        bp_sub,
        tilt=tilt_sub if use_pr1 else None,
        want_grad=True,
        want_post=False,
        zero_face=use_pr1,
        save_beta_all=use_pr1,
        escape_mode=cfg.escape_mode,
        arrival_mode=cfg.arrival_mode,
        rescue=cfg.logspace_rescue,
    )
    rescued_ever.update(wave_offset + surv_lanes[i] for i in ev_final.rescued_starts)
    s_cnt = len(surv_lanes)
    if not (use_pr1 and code_sigma_np is not None and tilt_sub is not None):
        return ev_final, [0.0] * s_cnt, [True] * s_cnt, [True] * s_cnt
    try:
        dgs_list, feas_list, struct_list = _measure_wave_exact_dual_gaps(
            cop, train_batch, bp_sub, ev_final, occ_codes_np, code_sigma_np, tilt_sub, cfg
        )
    except Wall2TileRescueNeeded as err:
        if cfg.logspace_rescue == "refuse":
            reasons = {b: f"certify_tile_rescue({err})" for b in err.failed_starts}
            raise Wall2RescueRefused(
                format_rescue_diagnostic(bp_sub, reasons, context="certify_dual_gaps")
            ) from err
        rescued_ever.update(wave_offset + surv_lanes[i] for i in err.failed_starts)
        ev_final = _augment_ev_with_rescued(
            cop, train_batch, bp_sub, ev_final, tilt_sub, err.failed_starts, cfg.escape_mode
        )
        dgs_list, feas_list, struct_list = _measure_wave_exact_dual_gaps(
            cop, train_batch, bp_sub, ev_final, occ_codes_np, code_sigma_np, tilt_sub, cfg
        )
    return ev_final, dgs_list, feas_list, struct_list


def _certify_wave_final_state(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    occ_codes_np: NDArray[np.int64],
    code_sigma_np: NDArray[np.float64] | None,
    tilt_in: Tensor | None,
    pin_mask_np: NDArray[np.bool_] | None,
    cfg: Wall2CohortConfig,
    wave_offset: int,
    state: Wall2WaveState,
    rescued_ever: set[int],
) -> tuple[
    list[Wall2Params], list[BoxKKTCertificate], list[StartSummary], Tensor, ResolvedArrivalMode, int
]:
    b_cnt, s_cnt = int(bp.theta.shape[0]), int(bp.theta.shape[1])
    surv = [b for b in range(b_cnt) if not state.lane_failed[b]]
    counts_full = torch.zeros((b_cnt, s_cnt, cop.u_total), dtype=_F64, device="cpu")
    if not surv:
        params_f = [_extract_start_params(bp, b)[0] for b in range(b_cnt)]
        certs_f = [_make_failed_cert(cfg.profiling_tolerance) for _ in range(b_cnt)]
        sums_f = [
            _make_failed_summary(wave_offset + b, state.completed_updates[b]) for b in range(b_cnt)
        ]
        return params_f, certs_f, sums_f, counts_full, "saved", 0

    if len(surv) == b_cnt:
        bp_sub, tilt_sub = bp, tilt_in
    else:
        sub_t = torch.tensor(surv, dtype=torch.long, device=cop.device)
        bp_sub = slice_batch_params(bp, sub_t)
        tilt_sub = slice_opt_tilt(tilt_in, sub_t)
    ev_final, dgs_list, feas_list, struct_list = _certify_surviving_subset(
        cop,
        train_batch,
        bp_sub,
        occ_codes_np,
        code_sigma_np,
        tilt_sub,
        cfg,
        wave_offset,
        surv,
        rescued_ever,
    )
    surv_pos = {b: pos for pos, b in enumerate(surv)}
    cnt_cpu = ev_final.counts.detach().cpu()
    params_out: list[Wall2Params] = []
    certs_out: list[BoxKKTCertificate] = []
    summaries_out: list[StartSummary] = []
    for b in range(b_cnt):
        p_b, _ = _extract_start_params(bp, b)
        params_out.append(p_b)
        if b not in surv_pos:
            certs_out.append(_make_failed_cert(cfg.profiling_tolerance))
            summaries_out.append(_make_failed_summary(wave_offset + b, state.completed_updates[b]))
            continue
        pos = surv_pos[b]
        counts_full[b] = cnt_cpu[pos]
        ev_b = _build_start_eval_cpu(cop, ev_final, pos)
        upd_b = state.completed_updates[b]
        esc_pinned = cfg.escape_mode == "on" and (
            (not cfg.update_channels) or upd_b <= cfg.warmup_updates
        )
        cert = wall2_box_kkt_certificate(
            cop.op,
            ev_b,
            p_b,
            glyphs=train_batch.total_glyphs,
            max_null=cfg.max_null_fraction,
            max_escape=cfg.max_escape,
            escape_mode=cfg.escape_mode,
            escape_pinned=esc_pinned,
            update_weights=cfg.update_weights,
            p_mark_fixed=not cfg.update_channels,
            learn_null_fraction=cfg.learn_null_fraction and cfg.update_channels,
            pin_mask=pin_mask_np,
            dual_gap_sum=dgs_list[pos],
            dual_feasible=feas_list[pos],
            pr1_structurally_exact=struct_list[pos],
            tol=cfg.profiling_tolerance,
        )
        lz_sum = float(ev_b.log_z.sum())
        status = _status_from_cert(lz_sum, cert)
        null_tot = ev_b.null_mid_count + ev_b.null_space_count
        null_frac = null_tot / max(1e-300, ev_b.total_pieces) if ev_b.total_pieces > 0.0 else 0.0
        summaries_out.append(
            StartSummary(
                index=wave_offset + b,
                status=status,
                updates=upd_b,
                stable_updates=1 if status == "stationary" else 0,
                objective=lz_sum,
                lam=0.0,
                pieces=ev_b.total_pieces,
                kkt_gap=cert.ub_joint_per_glyph,
                dual_gap=dgs_list[pos],
                held_residual=0.0,
                map_residual=0.0,
                objective_change=None,
                zero_face_escapes=0,
                null_fraction=null_frac,
                dual_gap_sum=dgs_list[pos],
            )
        )
        certs_out.append(cert)
    return params_out, certs_out, summaries_out, counts_full, ev_final.arrival_mode_used, 1


# === Multi-start driver ===


def _build_initial_wave_params(
    cop: Wall2CompactOperator,
    theta_slice: Tensor,
    cfg: Wall2CohortConfig,
    override_slice: Sequence[Wall2Params] | None,
    *,
    wave_offset: int = 0,
    total_starts: int = 1,
) -> Wall2BatchParams:
    if override_slice is not None:
        bp_ovr = Wall2BatchParams.from_list(override_slice, device=cop.device, lam=0.0)
        if cfg.update_channels and cfg.escape_mode == "on" and cfg.warmup_updates > 0:
            s_t = torch.full(
                (int(bp_ovr.theta.shape[0]),), float(cfg.s_warmup), dtype=_F64, device=cop.device
            )
            return replace(bp_ovr, rho_escape=s_t)
        return bp_ovr
    b_cnt = int(theta_slice.shape[0])
    dev = cop.device
    w_init = torch.where(
        cop.is_multi_unit.unsqueeze(0),
        torch.full((b_cnt, cop.u_lex), float(cfg.multi_weight_init), dtype=_F64, device=dev),
        torch.ones((b_cnt, cop.u_lex), dtype=_F64, device=dev),
    )
    if cop.space_unit >= 0 and total_starts >= 2 and float(cfg.p_mark_init) > 0.0:
        pm_t = torch.tensor(
            [0.0 if (wave_offset + i) % 2 == 0 else float(cfg.p_mark_init) for i in range(b_cnt)],
            dtype=_F64,
            device=dev,
        )
    else:
        pm_v = float(cfg.p_mark_init) if cop.space_unit >= 0 else 0.0
        pm_t = torch.full((b_cnt,), pm_v, dtype=_F64, device=dev)
    n_v = min(float(cfg.null_prior), float(cfg.max_null_fraction)) if cop.null_unit >= 0 else 0.0
    s_v = float(cfg.s_warmup) if cfg.escape_mode == "on" else 0.0
    return Wall2BatchParams(
        theta=theta_slice.to(device=dev, dtype=_F64).contiguous(),
        unit_weights=w_init.contiguous(),
        p_mark=pm_t,
        rho_null_mid=torch.full((b_cnt,), n_v, dtype=_F64, device=dev),
        rho_null_space=torch.full((b_cnt,), n_v, dtype=_F64, device=dev),
        rho_escape=torch.full((b_cnt,), s_v, dtype=_F64, device=dev),
        lam=torch.zeros(b_cnt, dtype=_F64, device=dev),
    )


def _check_training_order_resolved(
    summaries: Sequence[StartSummary], best_idx: int, glyphs: int, use_pr1: bool
) -> bool:
    if not use_pr1:
        return True
    winner_lb = profiled_training_lower_bound(summaries[best_idx], glyphs)
    if winner_lb is None or not math.isfinite(winner_lb):
        return False
    for s in summaries:
        if s.index == best_idx or s.status not in ELIGIBLE_START_STATUSES:
            continue
        if not math.isfinite(s.objective):
            continue
        if winner_lb <= float(s.objective):
            return False
    return True


def _compute_ordinary_em_next(
    cop: Wall2CompactOperator,
    ev: Wall2BatchEvaluation,
    bp: Wall2BatchParams,
    pin_mask_t: Tensor | None,
    cfg: Wall2CohortConfig,
    update_idx: int,
    active_mask: Tensor,
) -> Wall2BatchParams:
    new_th = _batch_m_step_theta(ev.counts, bp.theta, pin_mask_t)
    new_w = (
        _batch_m_step_weights(
            cop, ev, bp.unit_weights, active_mask=active_mask, fixed_sweeps=cfg.fixed_sweeps
        )
        if cfg.update_weights
        else bp.unit_weights
    )
    if cfg.update_channels:
        pm, r0, r1, s_esc = _batch_m_step_channels(cop, ev, bp, cfg, update_idx)
        nxt = Wall2BatchParams(
            theta=new_th,
            unit_weights=new_w,
            p_mark=pm,
            rho_null_mid=r0,
            rho_null_space=r1,
            rho_escape=s_esc,
            lam=bp.lam,
        )
    else:
        nxt = replace(bp, theta=new_th, unit_weights=new_w)
    return select_wave_params(active_mask, nxt, bp)


def _run_pr1_on_active(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    code_offsets: Tensor,
    code_occurrences: Tensor,
    code_sigma_t: Tensor,
    tilt_in: Tensor,
    tilt_out: Tensor,
    cfg: Wall2CohortConfig,
    state: Wall2WaveState,
    wave_offset: int,
    rescued_ever: set[int],
    *,
    steps_override: int | None = None,
) -> tuple[Tensor, Tensor, int]:
    b_cnt = int(bp.theta.shape[0])
    surv = [b for b in range(b_cnt) if not state.lane_failed[b]]
    if not surv:
        return tilt_in, tilt_out, 0
    if len(surv) == b_cnt:
        return _run_pr1_sweep_for_wave(
            cop,
            train_batch,
            bp,
            code_offsets,
            code_occurrences,
            code_sigma_t,
            tilt_in,
            tilt_out,
            cfg,
            rescued_ever,
            wave_offset,
            steps_override=steps_override,
        )
    sub_t = torch.tensor(surv, dtype=torch.long, device=cop.device)
    t_sub_in = tilt_in.index_select(0, sub_t).contiguous()
    t_sub_out = torch.empty_like(t_sub_in)
    t_sub_in, _, pr_e = _run_pr1_sweep_for_wave(
        cop,
        train_batch,
        slice_batch_params(bp, sub_t),
        code_offsets,
        code_occurrences,
        code_sigma_t,
        t_sub_in,
        t_sub_out,
        cfg,
        rescued_ever,
        wave_offset,
        steps_override=steps_override,
        lane_indices=surv,
    )
    tilt_in.index_copy_(0, sub_t, t_sub_in)
    return tilt_in, tilt_out, pr_e


def _validate_proposed_wave_params(
    bp_prev: Wall2BatchParams,
    bp_nxt: Wall2BatchParams,
    pin_mask_t: Tensor | None,
    cfg: Wall2CohortConfig,
    state: Wall2WaveState,
    *,
    update_idx: int,
    device: torch.device,
) -> Wall2BatchParams:
    """Freeze any active lane whose M-step produced non-finite, unnormalized, or invalid params."""
    b_cnt = int(bp_nxt.theta.shape[0])
    valid_m = batch_params_valid_mask(
        bp_nxt,
        pin_mask=pin_mask_t,
        max_null=cfg.max_null_fraction,
        max_escape=cfg.max_escape,
    )
    bad_flags = [False] * b_cnt
    any_bad = False
    for b in range(b_cnt):
        if state.lane_failed[b]:
            continue
        if not bool(valid_m[b].item()):
            state.lane_failed[b] = True
            state.completed_updates[b] = update_idx - 1
            bad_flags[b] = True
            any_bad = True
    if not any_bad:
        return bp_nxt
    bad_m = torch.tensor(bad_flags, dtype=torch.bool, device=device)
    return select_wave_params(bad_m, bp_prev, bp_nxt)


def _run_m_estep_on_active(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    tilt_in: Tensor | None,
    pin_mask_t: Tensor | None,
    cfg: Wall2CohortConfig,
    state: Wall2WaveState,
    *,
    update_idx: int,
    wave_offset: int,
    rescued_ever: set[int],
) -> tuple[Wall2BatchParams, Tensor, int]:
    b_cnt = int(bp.theta.shape[0])
    surv = [b for b in range(b_cnt) if not state.lane_failed[b]]
    if len(surv) == b_cnt:
        ev = w2_tc_e_step(
            cop,
            train_batch,
            bp,
            tilt=tilt_in,
            want_grad=False,
            want_post=False,
            zero_face=False,
            save_beta_all=False,
            escape_mode=cfg.escape_mode,
            arrival_mode=cfg.arrival_mode,
            rescue=cfg.logspace_rescue,
        )
        rescued_ever.update(wave_offset + b for b in ev.rescued_starts)
        ev = recover_invalid_current_lanes(
            cop,
            train_batch,
            bp,
            ev,
            tilt_in,
            cfg.escape_mode,
            state,
            update_idx=update_idx,
            wave_offset=wave_offset,
            rescued_ever=rescued_ever,
            rescue=cfg.logspace_rescue,
        )
        act_m = state.active_mask(cop.device)
        bp_nxt = _compute_ordinary_em_next(cop, ev, bp, pin_mask_t, cfg, update_idx, act_m)
        bp_nxt = _validate_proposed_wave_params(
            bp, bp_nxt, pin_mask_t, cfg, state, update_idx=update_idx, device=cop.device
        )
        return bp_nxt, ev.log_z.sum(dim=0), 1

    sub_t = torch.tensor(surv, dtype=torch.long, device=cop.device)
    bp_sub = slice_batch_params(bp, sub_t)
    t_sub = slice_opt_tilt(tilt_in, sub_t)
    ev_sub = w2_tc_e_step(
        cop,
        train_batch,
        bp_sub,
        tilt=t_sub,
        want_grad=False,
        want_post=False,
        zero_face=False,
        save_beta_all=False,
        escape_mode=cfg.escape_mode,
        arrival_mode=cfg.arrival_mode,
        rescue=cfg.logspace_rescue,
    )
    rescued_ever.update(wave_offset + surv[i] for i in ev_sub.rescued_starts)
    sub_state = Wall2WaveState(
        lane_failed=[False] * len(surv),
        completed_updates=[0] * len(surv),
    )
    sub_rescued: set[int] = set()
    ev_sub = recover_invalid_current_lanes(
        cop,
        train_batch,
        bp_sub,
        ev_sub,
        t_sub,
        cfg.escape_mode,
        sub_state,
        update_idx=update_idx,
        wave_offset=0,
        rescued_ever=sub_rescued,
        rescue=cfg.logspace_rescue,
    )
    rescued_ever.update(wave_offset + surv[pos] for pos in sub_rescued)
    for pos, orig_b in enumerate(surv):
        if pos in ev_sub.rescued_starts:
            rescued_ever.add(wave_offset + orig_b)
        if sub_state.lane_failed[pos]:
            state.lane_failed[orig_b] = True
            state.completed_updates[orig_b] = update_idx - 1
    sub_act = sub_state.active_mask(cop.device)
    bp_sub_nxt = _compute_ordinary_em_next(
        cop, ev_sub, bp_sub, pin_mask_t, cfg, update_idx, sub_act
    )
    bp_nxt = clone_batch_params(bp)
    bp_nxt.theta.index_copy_(0, sub_t, bp_sub_nxt.theta)
    bp_nxt.unit_weights.index_copy_(0, sub_t, bp_sub_nxt.unit_weights)
    bp_nxt.p_mark.index_copy_(0, sub_t, bp_sub_nxt.p_mark)
    bp_nxt.rho_null_mid.index_copy_(0, sub_t, bp_sub_nxt.rho_null_mid)
    bp_nxt.rho_null_space.index_copy_(0, sub_t, bp_sub_nxt.rho_null_space)
    bp_nxt.rho_escape.index_copy_(0, sub_t, bp_sub_nxt.rho_escape)
    bp_nxt = _validate_proposed_wave_params(
        bp, bp_nxt, pin_mask_t, cfg, state, update_idx=update_idx, device=cop.device
    )
    obj_cur = torch.full((b_cnt,), -math.inf, dtype=_F64, device=cop.device)
    obj_cur.index_copy_(0, sub_t, ev_sub.log_z.sum(dim=0))
    return bp_nxt, obj_cur, 1


def _record_updates(state: Wall2WaveState, update: int, wave_offset: int) -> None:
    for lane, failed in enumerate(state.lane_failed):
        if not failed:
            state.completed_updates[lane] = update
    if (ui := interactive_schedule.get()) is not None:
        ui.notify(wave_offset, len(state.lane_failed), update)


def _run_one_wave(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    code_offsets: Tensor,
    code_occurrences: Tensor,
    code_sigma_t: Tensor | None,
    code_sigma_np: NDArray[np.float64] | None,
    occ_codes_np: NDArray[np.int64],
    pin_mask_t: Tensor | None,
    pin_mask_np: NDArray[np.bool_] | None,
    cfg: Wall2CohortConfig,
    wave_offset: int,
    rescued_ever: set[int],
    acceleration: SquaremStats | None,
) -> tuple[
    list[Wall2Params],
    list[BoxKKTCertificate],
    list[StartSummary],
    Tensor,
    int,
    ResolvedArrivalMode,
]:
    use_pr1 = code_sigma_t is not None and code_sigma_np is not None
    b_cnt = int(bp.theta.shape[0])
    tilt_in = (
        torch.zeros(
            (b_cnt, train_batch.total_occurrences, cop.u_total),
            dtype=_F64,
            device=cop.device,
        )
        if use_pr1
        else None
    )
    tilt_out = torch.empty_like(tilt_in) if tilt_in is not None else None
    state: Wall2WaveState = (
        Wall2WaveState([False] * b_cnt, [0] * b_cnt)
        if acceleration is None
        else SquaremWave([False] * b_cnt, [0] * b_cnt, clone_batch_params(bp), acceleration)
    )
    e_steps = 0
    cfg.mark("ready", wave_offset)
    for it in range(1, cfg.max_updates + 1):
        if all(state.lane_failed):
            break
        if use_pr1 and tilt_in is not None and tilt_out is not None and code_sigma_t is not None:
            tilt_in, tilt_out, pr_e = _run_pr1_on_active(
                cop,
                train_batch,
                bp,
                code_offsets,
                code_occurrences,
                code_sigma_t,
                tilt_in,
                tilt_out,
                cfg,
                state,
                wave_offset,
                rescued_ever,
            )
            e_steps += pr_e
            cfg.mark("projected", it)
        bp_nxt, objective, me = _run_m_estep_on_active(
            cop,
            train_batch,
            bp,
            tilt_in,
            pin_mask_t,
            cfg,
            state,
            update_idx=it,
            wave_offset=wave_offset,
            rescued_ever=rescued_ever,
        )
        e_steps += me
        if isinstance(state, SquaremWave):
            bp_nxt = state.advance(
                cop,
                train_batch,
                bp,
                bp_nxt,
                objective,
                tilt_in,
                pin_mask_t,
                cfg,
                update_idx=it,
                wave_offset=wave_offset,
                rescued_ever=rescued_ever,
            )
        _record_updates(state, it, wave_offset)
        bp = bp_nxt
        cfg.mark("update", it)
        if acceleration is not None and _check_wave(it, cfg):
            # Use the final certificate itself. A small score change alone cannot
            # establish stationarity. Keep the current parameters and tilt on a miss.
            params, certs, summaries, counts, mode, extra = _certify_wave_final_state(
                cop,
                train_batch,
                bp,
                occ_codes_np,
                code_sigma_np,
                tilt_in,
                pin_mask_np,
                cfg,
                wave_offset,
                state,
                rescued_ever,
            )
            e_steps += extra
            if all(s.status == "stationary" for s in summaries):
                cfg.mark("measured", wave_offset)
                return params, certs, summaries, counts, e_steps, mode
    cfg.mark("terminal", wave_offset)
    if (
        use_pr1
        and tilt_in is not None
        and tilt_out is not None
        and code_sigma_t is not None
        and not all(state.lane_failed)
    ):
        tilt_in, tilt_out, pr_pol = _run_pr1_on_active(
            cop,
            train_batch,
            bp,
            code_offsets,
            code_occurrences,
            code_sigma_t,
            tilt_in,
            tilt_out,
            cfg,
            state,
            wave_offset,
            rescued_ever,
            steps_override=4,
        )
        e_steps += pr_pol
    params_w, certs_w, sums_w, cnts_w, mode_w, cert_e = _certify_wave_final_state(
        cop,
        train_batch,
        bp,
        occ_codes_np,
        code_sigma_np,
        tilt_in,
        pin_mask_np,
        cfg,
        wave_offset,
        state,
        rescued_ever,
    )
    e_steps += cert_e
    cfg.mark("measured", wave_offset)
    return params_w, certs_w, sums_w, cnts_w, e_steps, mode_w


def _score_val_starts(
    cop: Wall2CompactOperator,
    val_runs: Sequence[Wall2Run],
    val_occ: int,
    val_passages: Sequence[str] | None,
    escape_model: AtomicEscapeModel | None,
    all_params: Sequence[Wall2Params],
    summaries: Sequence[StartSummary],
    cfg: Wall2CohortConfig,
    wave_size: int,
    *,
    reserved_oov_prob: float = 0.0,
    val_smoothing: float = 0.0,
    pin_mask_np: NDArray[np.bool_] | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...], float | None]:
    if not (math.isfinite(reserved_oov_prob) and 0.0 <= reserved_oov_prob < 1.0):
        raise ValueError(f"reserved_oov_prob must lie in [0.0, 1.0) (got {reserved_oov_prob!r})")
    val_batch = prepare_wall2_batch(val_runs, val_occ, device=cop.device)
    val_glyphs = val_batch.total_glyphs
    denom = float(max(1, val_glyphs)) * math.log(2.0)
    eligible_idx = [i for i, s in enumerate(summaries) if s.status in ELIGIBLE_START_STATUSES]
    val_lz = [-math.inf] * len(all_params)
    for off in range(0, len(eligible_idx), wave_size):
        chunk_idx = eligible_idx[off : off + wave_size]
        sub = [
            augment_wall2_params_reserved_oov(
                all_params[i],
                eta=reserved_oov_prob,
                smoothing=val_smoothing,
                pin_mask=pin_mask_np,
            )
            if reserved_oov_prob > 0.0
            else all_params[i]
            for i in chunk_idx
        ]
        bp_v = Wall2BatchParams.from_list(sub, device=cop.device, lam=0.0)
        ev_v = w2_tc_e_step(
            cop,
            val_batch,
            bp_v,
            tilt=None,
            want_grad=False,
            want_post=False,
            zero_face=False,
            save_beta_all=False,
            escape_mode=cfg.escape_mode,
            arrival_mode=cfg.arrival_mode,
            rescue=cfg.logspace_rescue,
        )
        lz_sum = ev_v.log_z.sum(dim=0).detach().cpu()
        for pos, orig_i in enumerate(chunk_idx):
            val_lz[orig_i] = float(lz_sum[pos].item())
    val_bpg = tuple(-v / denom if math.isfinite(v) else math.inf for v in val_lz)
    floor_bpg: float | None = None
    if cfg.escape_mode == "on" and escape_model is not None and val_passages is not None:
        floor_bpg = -escape_model.log_floor(val_passages) / denom
    return tuple(val_lz), val_bpg, floor_bpg


def _generate_cohort_start_thetas(
    codes: Sequence[str],
    num_units: int,
    cfg: Wall2CohortConfig,
    pin_mask_t: Tensor | None,
) -> Tensor:
    use_ws = cfg.start_kind == "width_stratified" or (
        cfg.start_kind == "auto" and any(len(c) > 1 for c in codes)
    )
    if use_ws:
        starts = generate_width_stratified_starts(
            [len(c) for c in codes], num_units, cfg.starts, cfg.seed
        )
    else:
        starts = generate_starts(len(codes), num_units, cfg.starts, cfg.seed, kind="dirichlet")
    if pin_mask_t is not None:
        pm_cpu = pin_mask_t.detach().cpu()
        starts = torch.where(pm_cpu.unsqueeze(0), starts, 0.0)
        sums = starts.sum(dim=1, keepdim=True)
        starts = torch.where(sums > 0.0, starts / torch.where(sums > 0.0, sums, 1.0), starts)
    return starts.contiguous()


def _resolve_cohort_code_sigma(
    codes: Sequence[str],
    num_units: int,
    train_passages: Sequence[str],
    cfg: Wall2CohortConfig,
    dev: torch.device,
) -> tuple[NDArray[np.float64] | None, Tensor | None]:
    if cfg.regularization != "pr1":
        return None, None
    base_sig = wall2_mdl_code_sigma(codes, num_units, train_passages)
    if cfg.mdl_length_scale != 1.0:
        log_u = math.log(float(num_units)) if num_units > 1 else 0.0
        sig_np = log_u + float(cfg.mdl_length_scale) * (base_sig - log_u)
    else:
        sig_np = base_sig
    if cfg.price_constructed_only:
        single = np.array([len(c) == 1 for c in codes], dtype=np.bool_)
        sig_np[single] = math.log(num_units)
    return sig_np, torch.tensor(sig_np, dtype=_F64, device=dev)


def _select_cohort_best(
    all_summaries: Sequence[StartSummary], total_glyphs: int, use_pr1: bool
) -> tuple[int | None, bool]:
    eligible = [
        s
        for s in all_summaries
        if s.status in ELIGIBLE_START_STATUSES and math.isfinite(s.objective)
    ]
    if not eligible:
        return None, False
    ranked = sorted(
        eligible,
        key=lambda s: train_start_rank_key(s, glyphs=total_glyphs, use_lower_bound=use_pr1),
    )
    best_idx = ranked[0].index
    return best_idx, _check_training_order_resolved(all_summaries, best_idx, total_glyphs, use_pr1)


def _resolve_effective_wave(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    total_starts: int,
    cfg: Wall2CohortConfig,
    use_pr1: bool,
) -> int:
    req_wave = min(total_starts, max(1, cfg.wave_size))
    if cop.device.type != "cuda":
        return req_wave
    torch.cuda.empty_cache()
    free_b, _ = torch.cuda.mem_get_info(cop.device)
    eff_wave = admit_wall2_wave_size(
        cop,
        train_batch,
        req_wave,
        int(free_b),
        save_beta_all=use_pr1,
        u_tile=cfg.tile_units,
        double_buffer_tilt=use_pr1,
        arrival_mode=cfg.arrival_mode,
    )
    if cfg.observer is None:
        torch.cuda.reset_peak_memory_stats(cop.device)
    return eff_wave


def analyze_wall2_hills(
    op: CompiledReadingOperator,
    train_runs: Sequence[Wall2Run],
    total_occurrences: int,
    occ_codes: NDArray[np.int64],
    codes: Sequence[str],
    train_passages: Sequence[str],
    cfg: Wall2CohortConfig,
    *,
    val_runs: Sequence[Wall2Run] | None = None,
    val_occurrences: int = 0,
    val_passages: Sequence[str] | None = None,
    escape_model: AtomicEscapeModel | None = None,
    pin_mask: Tensor | None = None,
    device: Device = "cpu",
    init_params_override: Sequence[Wall2Params] | None = None,
    reserved_oov_prob: float = 0.0,
    val_smoothing: float = 0.0,
    squarem: bool = False,
) -> Wall2CohortResult:
    """Run batched GPU/host multi-start Wall 2 EM + tiled PR1 fitting and MDL ranking."""
    t0 = perf_counter()
    warn_log: list[str] = []
    dev = (
        torch.device(f"cuda:{torch.cuda.current_device()}")
        if device == "cuda"
        else torch.device(device)
    )
    cop = build_wall2_compact_operator(op, device=dev)
    train_batch = prepare_wall2_batch(train_runs, total_occurrences, device=dev)
    pin_t = None if pin_mask is None else pin_mask.to(device=dev, dtype=torch.bool).contiguous()
    pin_np = None if pin_mask is None else pin_mask.detach().cpu().numpy().astype(np.bool_)
    use_pr1 = cfg.regularization == "pr1"
    code_sigma_np, code_sigma_t = _resolve_cohort_code_sigma(
        codes, op.num_units, train_passages, cfg, dev
    )
    code_offsets, code_occurrences = build_wall2_code_occ_csr(occ_codes, len(codes), dev)

    total_starts = len(init_params_override) if init_params_override is not None else cfg.starts
    ui = interactive_schedule.get()
    if init_params_override is not None:
        all_init_th = torch.empty(0, dtype=_F64)
    elif ui is None:
        all_init_th = _generate_cohort_start_thetas(codes, op.num_units, cfg, pin_t)
    else:
        if ui.initial is None:
            ui.initial = _generate_cohort_start_thetas(
                codes, op.num_units, replace(cfg, starts=ui.total), pin_t
            )
        all_init_th = ui.initial[ui.offset : ui.offset + total_starts].clone()
    eff_wave = _resolve_effective_wave(cop, train_batch, total_starts, cfg, use_pr1)

    all_params: list[Wall2Params] = []
    all_certs: list[BoxKKTCertificate] = []
    all_summaries: list[StartSummary] = []
    all_counts_parts: list[Tensor] = []
    rescued_ever: set[int] = set()
    total_e_steps = 0
    acceleration = SquaremStats() if squarem else None
    mode_used: ResolvedArrivalMode = "saved"

    for off in range(0, total_starts, eff_wave):
        cfg.mark("setup", off)
        end = min(total_starts, off + eff_wave)
        ovr = None if init_params_override is None else init_params_override[off:end]
        bp = _build_initial_wave_params(
            cop,
            all_init_th[off:end],
            cfg,
            ovr,
            wave_offset=off if ui is None else ui.offset + off,
            total_starts=total_starts if ui is None else ui.total,
        )
        pw, cw, sw, cntw, ew_steps, mw = _run_one_wave(
            cop,
            train_batch,
            bp,
            code_offsets,
            code_occurrences,
            code_sigma_t,
            code_sigma_np,
            occ_codes,
            pin_t,
            pin_np,
            cfg,
            off,
            rescued_ever,
            acceleration,
        )
        all_params.extend(pw)
        all_certs.extend(cw)
        all_summaries.extend(sw)
        all_counts_parts.append(cntw)
        total_e_steps += ew_steps
        if mw == "ring":
            mode_used = "ring"

    all_theta_cpu = torch.tensor(np.stack([p.theta for p in all_params]), dtype=_F64, device="cpu")
    all_counts_cpu = torch.cat(all_counts_parts, dim=0)
    best_idx, order_resolved = _select_cohort_best(all_summaries, train_batch.total_glyphs, use_pr1)
    cfg.mark("validation", total_starts)
    val_scores, val_bpg, floor_bpg = (
        _score_val_starts(
            cop,
            val_runs,
            val_occurrences,
            val_passages,
            escape_model,
            all_params,
            all_summaries,
            cfg,
            eff_wave,
            reserved_oov_prob=reserved_oov_prob,
            val_smoothing=val_smoothing,
            pin_mask_np=pin_np,
        )
        if (val_runs is not None and len(val_runs) > 0)
        else (None, None, None)
    )
    cfg.mark("validated", total_starts)

    hills, start_to_hill = cluster_hills(
        all_theta_cpu,
        tuple(all_summaries),
        train_batch.total_glyphs,
        val_scores=val_scores,
        use_lower_bound=use_pr1,
    )
    wall_s = perf_counter() - t0
    peak_bytes = int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else 0
    stat_n = sum(1 for s in all_summaries if s.status == "stationary")
    cap_n = sum(1 for s in all_summaries if s.status == "capped")
    unc_n = sum(1 for s in all_summaries if s.status == "uncertified")
    fail_n = len(all_summaries) - stat_n - cap_n - unc_n
    analysis = HillAnalysis(
        total_starts=total_starts,
        stationary_starts=stat_n,
        capped_starts=cap_n,
        failed_starts=fail_n,
        hills=hills,
        start_to_hill=start_to_hill,
        best_start=best_idx,
        val_scores=val_scores,
        wall_seconds=wall_s,
        peak_gpu_bytes=peak_bytes,
        start_updates_per_second=(float(total_starts * cfg.max_updates) / max(1e-9, wall_s)),
        summaries=tuple(all_summaries),
        theta=all_theta_cpu,
        uncertified_starts=unc_n,
        e_steps=total_e_steps,
        scalar_probes=acceleration.eval_calls if acceleration else 0,
        effective_wave_size=eff_wave,
        training_order_resolved=order_resolved,
        train_glyphs=train_batch.total_glyphs,
    )
    return Wall2CohortResult(
        analysis=analysis,
        all_params=tuple(all_params),
        all_train_counts=all_counts_cpu,
        certificates=tuple(all_certs),
        val_bpg_scores=val_bpg,
        val_atomic_floor_bpg=floor_bpg,
        rescued_starts_ever=frozenset(rescued_ever),
        arrival_mode_used=mode_used,
        warnings=tuple(warn_log),
        squarem_proposals=acceleration.proposals if acceleration else 0,
        squarem_accepts=acceleration.accepts if acceleration else 0,
    )
