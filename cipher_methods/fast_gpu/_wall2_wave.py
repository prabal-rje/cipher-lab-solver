"""Parameter selection, lane validation and log-space recovery for batched EM."""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import torch
from attrs import define
from attrs import evolve as replace
from torch import Tensor

from ._wall2_logspace import wall2_e_step_logspace
from ._wall2_tc import (
    LogspaceRescueMode,
    Wall2BatchData,
    Wall2BatchEvaluation,
    Wall2BatchParams,
    Wall2CompactOperator,
    Wall2RescueRefused,
    _extract_start_params,  # pyright: ignore[reportPrivateUsage]
    format_rescue_diagnostic,
    )
from .char_trie import EscapeMode
from .wall2_model import Wall2Evaluation

_F64: Final[torch.dtype] = torch.float64
@define(slots=True)
class Wall2WaveState:
    """Per-lane mutable state carried inside one Wall 2 wave loop."""

    lane_failed: list[bool]
    completed_updates: list[int]

    def active_mask(self, device: torch.device) -> Tensor:
        """Return boolean ``(B,)`` mask of non-failed lanes on ``device``."""
        return torch.tensor([not f for f in self.lane_failed], dtype=torch.bool, device=device)

def clone_batch_params(bp: Wall2BatchParams) -> Wall2BatchParams:
    """Return a deep contiguous clone of all batched parameter tensors.

    Examples:
        >>> z = torch.zeros(2, dtype=torch.float64)
        >>> batch = Wall2BatchParams(z.new_ones(2, 1, 1), z[:, None], z, z, z, z, z)
        >>> copied = clone_batch_params(batch)
        >>> copied.theta.data_ptr() != batch.theta.data_ptr()
        True
    """
    return Wall2BatchParams(
        theta=bp.theta.clone().contiguous(),
        unit_weights=bp.unit_weights.clone().contiguous(),
        p_mark=bp.p_mark.clone().contiguous(),
        rho_null_mid=bp.rho_null_mid.clone().contiguous(),
        rho_null_space=bp.rho_null_space.clone().contiguous(),
        rho_escape=bp.rho_escape.clone().contiguous(),
        lam=bp.lam.clone().contiguous(),
    )


def slice_batch_params(bp: Wall2BatchParams, idx: Tensor) -> Wall2BatchParams:
    """Index all batched parameter tensors along dimension 0 using ``idx``.

    Examples:
        >>> z = torch.zeros(2, dtype=torch.float64)
        >>> batch = Wall2BatchParams(z.new_ones(2, 1, 1), z[:, None], z, z, z, z, z)
        >>> slice_batch_params(batch, torch.tensor([1])).theta.shape
        torch.Size([1, 1, 1])
    """
    return Wall2BatchParams(
        theta=bp.theta.index_select(0, idx).contiguous(),
        unit_weights=bp.unit_weights.index_select(0, idx).contiguous(),
        p_mark=bp.p_mark.index_select(0, idx).contiguous(),
        rho_null_mid=bp.rho_null_mid.index_select(0, idx).contiguous(),
        rho_null_space=bp.rho_null_space.index_select(0, idx).contiguous(),
        rho_escape=bp.rho_escape.index_select(0, idx).contiguous(),
        lam=bp.lam.index_select(0, idx).contiguous(),
    )


def slice_opt_tilt(tilt: Tensor | None, idx: Tensor) -> Tensor | None:
    """Index optional ``(B, O, U)`` tilt tensor along dimension 0.

    Examples:
        >>> slice_opt_tilt(torch.tensor([[1], [3]]), torch.tensor([1])).tolist()
        [[3]]
    """
    return None if tilt is None else tilt.index_select(0, idx).contiguous()


def select_wave_params(
    mask: Tensor, chosen: Wall2BatchParams, fallback: Wall2BatchParams
) -> Wall2BatchParams:
    """Elementwise select ``chosen`` where ``mask`` is True, else ``fallback``.

    Examples:
        >>> z = torch.zeros(2, dtype=torch.float64)
        >>> batch = Wall2BatchParams(z.new_ones(2, 1, 1), z[:, None], z, z, z, z, z)
        >>> marked = replace(batch, p_mark=z + 1)
        >>> select_wave_params(torch.tensor([True, False]), marked, batch).p_mark.tolist()
        [1.0, 0.0]
    """
    m3 = mask.view(-1, 1, 1)
    m2 = mask.view(-1, 1)
    return Wall2BatchParams(
        theta=torch.where(m3, chosen.theta, fallback.theta).contiguous(),
        unit_weights=torch.where(m2, chosen.unit_weights, fallback.unit_weights).contiguous(),
        p_mark=torch.where(mask, chosen.p_mark, fallback.p_mark).contiguous(),
        rho_null_mid=torch.where(mask, chosen.rho_null_mid, fallback.rho_null_mid).contiguous(),
        rho_null_space=torch.where(
            mask, chosen.rho_null_space, fallback.rho_null_space
        ).contiguous(),
        rho_escape=torch.where(mask, chosen.rho_escape, fallback.rho_escape).contiguous(),
        lam=torch.where(mask, chosen.lam, fallback.lam).contiguous(),
    )


def _patch_ev_from_logspace(
    cop: Wall2CompactOperator,
    ev: Wall2BatchEvaluation,
    b: int,
    ls_ev: object,
) -> Wall2BatchEvaluation:
    from .wall2_model import Wall2Evaluation

    assert isinstance(ls_ev, Wall2Evaluation)
    dev = cop.device
    log_z = ev.log_z.clone()
    counts = ev.counts.clone()
    pieces = ev.pieces.clone()
    coverage = ev.coverage.clone()
    unit_counts = ev.unit_counts.clone()
    lex_dep = ev.lexical_departures.clone()
    pm_c = ev.marked_space_count.clone()
    ps_c = ev.silent_space_count.clone()
    n0_c = ev.null_mid_count.clone()
    n0_e = ev.null_mid_exposure.clone()
    n1_c = ev.null_space_count.clone()
    n1_e = ev.null_space_exposure.clone()
    esc_c = ev.escape_count.clone()
    log_z[:, b] = torch.tensor(ls_ev.log_z, dtype=_F64, device=dev)
    counts[b] = torch.tensor(ls_ev.counts, dtype=_F64, device=dev)
    pieces[:, b] = torch.tensor(ls_ev.pieces, dtype=_F64, device=dev)
    coverage[:, b] = torch.tensor(ls_ev.coverage, dtype=_F64, device=dev)
    unit_counts[b] = torch.tensor(ls_ev.unit_counts, dtype=_F64, device=dev)
    lex_dep[b] = torch.tensor(ls_ev.lexical_departures, dtype=_F64, device=dev)
    pm_c[b] = ls_ev.marked_space_count
    ps_c[b] = ls_ev.silent_space_count
    n0_c[b] = ls_ev.null_mid_count
    n0_e[b] = ls_ev.null_mid_exposure
    n1_c[b] = ls_ev.null_space_count
    n1_e[b] = ls_ev.null_space_exposure
    esc_c[b] = ls_ev.escape_count
    return replace(
        ev,
        log_z=log_z,
        counts=counts,
        pieces=pieces,
        coverage=coverage,
        unit_counts=unit_counts,
        lexical_departures=lex_dep,
        marked_space_count=pm_c,
        silent_space_count=ps_c,
        null_mid_count=n0_c,
        null_mid_exposure=n0_e,
        null_space_count=n1_c,
        null_space_exposure=n1_e,
        escape_count=esc_c,
        rescued_starts=ev.rescued_starts | frozenset({b}),
    )


def _lane_eval_is_finite(ev: Wall2BatchEvaluation, b: int) -> bool:
    """Verify every sufficient statistic consumed by M-steps is finite for lane ``b``."""
    tensors = (
        ev.log_z[:, b],
        ev.counts[b],
        ev.pieces[:, b],
        ev.coverage[:, b],
        ev.unit_counts[b],
        ev.lexical_departures[b],
    )
    if not all(bool(torch.isfinite(t).all().item()) for t in tensors):
        return False
    scalars = (
        float(ev.log_z[:, b].sum().item()),
        float(ev.pieces[:, b].sum().item()),
        float(ev.marked_space_count[b].item()),
        float(ev.silent_space_count[b].item()),
        float(ev.null_mid_count[b].item()),
        float(ev.null_mid_exposure[b].item()),
        float(ev.null_space_count[b].item()),
        float(ev.null_space_exposure[b].item()),
        float(ev.escape_count[b].item()),
    )
    return all(math.isfinite(x) for x in scalars)


def _logspace_eval_is_finite(ls_ev: Wall2Evaluation) -> bool:
    """Verify every sufficient statistic returned by log-space rescue is finite."""
    arrays = (
        ls_ev.log_z,
        ls_ev.counts,
        ls_ev.pieces,
        ls_ev.coverage,
        ls_ev.unit_counts,
        ls_ev.lexical_departures,
    )
    if not all(bool(np.isfinite(a).all()) for a in arrays):
        return False
    scalars = (
        float(ls_ev.log_z.sum()),
        float(ls_ev.pieces.sum()),
        float(ls_ev.marked_space_count),
        float(ls_ev.silent_space_count),
        float(ls_ev.null_mid_count),
        float(ls_ev.null_mid_exposure),
        float(ls_ev.null_space_count),
        float(ls_ev.null_space_exposure),
        float(ls_ev.escape_count),
    )
    return all(math.isfinite(x) for x in scalars)


def batch_params_valid_mask(
    bp: Wall2BatchParams,
    *,
    pin_mask: Tensor | None = None,
    max_null: float = 1.0,
    max_escape: float = 1.0,
) -> Tensor:
    """Return bool mask ``(B,)`` identifying lanes with finite, normalized, in-domain params.

    Examples:
        >>> z = torch.zeros(2, dtype=torch.float64)
        >>> batch = Wall2BatchParams(z.new_ones(2, 1, 1), z[:, None], z, z, z, z, z)
        >>> batch_params_valid_mask(batch).tolist()
        [True, True]
    """
    th = bp.theta
    w = bp.unit_weights
    th_fin = torch.isfinite(th).all(dim=(1, 2))
    th_nonneg = (th >= 0.0).all(dim=(1, 2))
    col_sums = th.sum(dim=1)
    th_norm = torch.isfinite(col_sums).all(dim=1) & ((col_sums - 1.0).abs() <= 1e-6).all(dim=1)
    if pin_mask is not None:
        disallowed = (~pin_mask).unsqueeze(0)
        th_pin = (~(disallowed & (th > 0.0))).all(dim=(1, 2))
    else:
        th_pin = torch.ones_like(th_fin)
    w_ok = torch.isfinite(w).all(dim=1) & (w >= 0.0).all(dim=1) & (w <= 1.0 + 1e-12).all(dim=1)
    pm_ok = torch.isfinite(bp.p_mark) & (bp.p_mark >= 0.0) & (bp.p_mark <= 1.0 + 1e-12)
    r0_ok = (
        torch.isfinite(bp.rho_null_mid)
        & (bp.rho_null_mid >= 0.0)
        & (bp.rho_null_mid <= max_null + 1e-12)
    )
    r1_ok = (
        torch.isfinite(bp.rho_null_space)
        & (bp.rho_null_space >= 0.0)
        & (bp.rho_null_space <= max_null + 1e-12)
    )
    sc_ok = (
        torch.isfinite(bp.rho_escape)
        & (bp.rho_escape >= 0.0)
        & (bp.rho_escape <= max_escape + 1e-12)
    )
    return th_fin & th_nonneg & th_norm & th_pin & w_ok & pm_ok & r0_ok & r1_ok & sc_ok


def recover_invalid_current_lanes(
    cop: Wall2CompactOperator,
    train_batch: Wall2BatchData,
    bp: Wall2BatchParams,
    ev: Wall2BatchEvaluation,
    tilt_in: Tensor | None,
    escape_mode: EscapeMode,
    state: Wall2WaveState,
    *,
    update_idx: int,
    wave_offset: int,
    rescued_ever: set[int],
    rescue: LogspaceRescueMode = "logspace",
) -> Wall2BatchEvaluation:
    """Recover full E-step statistics in log space for invalid active lanes, else fail them."""
    b_cnt = int(bp.theta.shape[0])
    cur_ev = ev
    for b in range(b_cnt):
        if state.lane_failed[b] or _lane_eval_is_finite(cur_ev, b):
            continue
        if rescue == "refuse":
            reason = f"nonfinite_lane_eval(update={update_idx},start={wave_offset + b})"
            raise Wall2RescueRefused(
                format_rescue_diagnostic(bp, {b: reason}, context="recover_invalid_current_lanes")
            )
        rescued_ever.add(wave_offset + b)
        p_b, lam_b = _extract_start_params(bp, b)
        t_b = None if tilt_in is None else tilt_in[b].detach().cpu().numpy()
        res = wall2_e_step_logspace(
            cop.op, train_batch.runs, train_batch.total_occurrences, p_b,
            lam=lam_b, tilt=t_b, zero_face_slots=False, escape_mode=escape_mode,
            materialize_posterior=False,
        )
        if _logspace_eval_is_finite(res.evaluation):
            cur_ev = _patch_ev_from_logspace(cop, cur_ev, b, res.evaluation)
        else:
            state.lane_failed[b] = True
            state.completed_updates[b] = update_idx - 1
    return cur_ev
