"""Exact log-domain Wall 2 (M1-M4) rescue engine, tiled posterior, probe, and support checks.

Eliminates subnormal underflow, channel probability rounding (`(1-s)*r -> 0`), and catastrophic
variance cancellation across arbitrary tilts and extreme parameter corners while keeping
host rescue memory strictly tiled (`O(L * C)` saved witness + `O(O * u_tile)` tile output).

File map:
- Support & risk predicates: ``wall2_params_need_logspace``, ``wall2_structural_reachability``.
- Log-domain E-step & tiled posterior: ``Wall2LogspaceRunWitness``,
  ``Wall2LogspaceResult``, ``wall2_e_step_logspace``, ``wall2_post_tile_logspace``.
- Log-domain centered-moment probe: ``wall2_probe_logspace``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from attrs import define
from numpy.typing import NDArray

from .char_trie import CompiledReadingOperator, EscapeMode
from .wall2_model import (
    DerivedWall2,
    Wall2Evaluation,
    Wall2Params,
    Wall2ProbeResult,
    Wall2Run,
    derive_wall2,
)

_F64 = np.float64
_SAFE_LINEAR_FLOOR = 2.2250738585072014e-308
_SAFE_TILT_LIMIT = 680.0


# === Pure log-domain numerical primitives ===


def _log_safe(val: float) -> float:
    return math.log(val) if val > 0.0 else -math.inf


def _log1p_neg(val: float) -> float:
    return math.log1p(-val) if val < 1.0 else -math.inf


def _log_array(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    with np.errstate(divide="ignore"):
        return np.where(arr > 0.0, np.log(arr), -math.inf).astype(_F64)


def _logsumexp_1d(vals: NDArray[np.float64]) -> float:
    if vals.size == 0:
        return -math.inf
    m = float(np.max(vals))
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(vals - m))))


def _logsumexp_axis0(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Columnwise ``logsumexp`` over axis 0 handling all-``-inf`` columns cleanly."""
    if mat.shape[0] == 0:
        return np.full(mat.shape[1], -math.inf, dtype=_F64)
    m = np.max(mat, axis=0)
    finite = np.isfinite(m)
    out = np.full(mat.shape[1], -math.inf, dtype=_F64)
    if bool(finite.any()):
        sub = mat[:, finite] - m[None, finite]
        out[finite] = m[finite] + np.log(np.sum(np.exp(sub), axis=0))
    return out


def _safe_exp_prob(log_val: float) -> float:
    if not math.isfinite(log_val):
        return 0.0 if log_val < 0.0 else math.inf
    if log_val < -745.0:
        return 0.0
    try:
        return math.exp(log_val)
    except OverflowError:
        return math.inf


def _safe_exp_grad(log_val: float) -> tuple[float, bool]:
    """Materialize gradient at the exact FP64 ``DBL_MAX`` limit (preserving ``exp(709.5)``)."""
    if not math.isfinite(log_val):
        return (0.0, False) if log_val < 0.0 else (math.inf, True)
    try:
        val = math.exp(log_val)
    except OverflowError:
        return math.inf, True
    if not math.isfinite(val):
        return math.inf, True
    return val, False


@define(frozen=True, slots=True)
class _LogWall2Params:
    d: DerivedWall2
    s_eff: float
    log_s: float
    log_keep_s: float
    log_r0: float
    log_r1: float
    log_r: NDArray[np.float64]  # (C,)
    log_1mr: NDArray[np.float64]  # (C,)
    log_n: NDArray[np.float64]  # (C,)
    log_g: NDArray[np.float64]  # (C,)
    log_inv_z: NDArray[np.float64]  # (C,)
    log_1mpm: float
    log_eff_w: NDArray[np.float64]  # (U_lex,)
    log_t_space: NDArray[np.float64]  # (C, C)
    log_p0: NDArray[np.float64]  # (Q, C)


def _prepare_log_params(
    op: CompiledReadingOperator, params: Wall2Params, escape_mode: EscapeMode
) -> _LogWall2Params:
    d = derive_wall2(op, params, escape_mode=escape_mode)
    s_eff = float(d.rho_escape)
    log_keep_s = _log1p_neg(s_eff)
    log_r0 = _log_safe(d.rho_null_mid)
    log_r1 = _log_safe(d.rho_null_space)
    log_1mr0 = _log1p_neg(d.rho_null_mid)
    log_1mr1 = _log1p_neg(d.rho_null_space)
    sp = op.ctx_ends_with_space
    log_r = np.where(sp, log_r1, log_r0).astype(_F64)
    log_1mr = np.where(sp, log_1mr1, log_1mr0).astype(_F64)
    log_n = np.where(np.isfinite(log_r) & math.isfinite(log_keep_s), log_keep_s + log_r, -math.inf)
    log_g = np.where(
        np.isfinite(log_1mr) & math.isfinite(log_keep_s), log_keep_s + log_1mr, -math.inf
    )
    return _LogWall2Params(
        d=d,
        s_eff=s_eff,
        log_s=_log_safe(s_eff),
        log_keep_s=log_keep_s,
        log_r0=log_r0,
        log_r1=log_r1,
        log_r=log_r,
        log_1mr=log_1mr,
        log_n=log_n.astype(_F64),
        log_g=log_g.astype(_F64),
        log_inv_z=-np.log(d.z_vec).astype(_F64),
        log_1mpm=_log1p_neg(d.p_mark) if op.space_unit >= 0 else -math.inf,
        log_eff_w=_log_array(d.eff_w),
        log_t_space=_log_array(op.t_space),
        log_p0=_log_array(op.p0),
    )


# === Subnormal risk & structural reachability predicates ===


def _scalar_is_subnormal_risk(val: float) -> bool:
    return val > 0.0 and val < _SAFE_LINEAR_FLOOR


def _channel_gates_risk_underflow(op: CompiledReadingOperator, d: DerivedWall2) -> bool:
    s = d.rho_escape
    scalars = (
        s,
        1.0 - s if s < 1.0 else 0.0,
        d.rho_null_mid,
        1.0 - d.rho_null_mid if d.rho_null_mid < 1.0 else 0.0,
        d.rho_null_space,
        1.0 - d.rho_null_space if d.rho_null_space < 1.0 else 0.0,
        d.p_mark if op.space_unit >= 0 else 0.0,
        (1.0 - d.p_mark) if (op.space_unit >= 0 and d.p_mark < 1.0) else 0.0,
    )
    if any(_scalar_is_subnormal_risk(v) for v in scalars):
        return True
    if s < 1.0:
        for rv in (d.rho_null_mid, d.rho_null_space):
            if rv > 0.0 and (1.0 - s) * rv < _SAFE_LINEAR_FLOOR:
                return True
            if rv < 1.0 and (1.0 - s) * (1.0 - rv) < _SAFE_LINEAR_FLOOR:
                return True
    return False


def wall2_params_need_logspace(
    op: CompiledReadingOperator,
    params: Wall2Params,
    *,
    tilt: NDArray[np.float64] | None = None,
    escape_mode: EscapeMode = "on",
) -> bool:
    """Return True when raw channel values or tilts risk subnormal/zero linear products.

    Examples:
        >>> from cipher_methods.fast_gpu.char_trie import (
        ...     build_char_trie_lm, compile_reading_operator,
        ... )
        >>> lm = build_char_trie_lm(["aba"] * 4, order=2, max_contexts=16)
        >>> op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
        >>> p = Wall2Params.uniform(
        ...     op, 2, rho_escape=math.nextafter(1.0, 0.0), rho_null_mid=2**-1023
        ... )
        >>> wall2_params_need_logspace(op, p)
        True
    """
    d = derive_wall2(op, params, escape_mode=escape_mode)
    if _channel_gates_risk_underflow(op, d):
        return True
    if tilt is not None and tilt.size > 0:
        fin = tilt[np.isfinite(tilt)]
        if fin.size > 0 and float(fin.max()) >= _SAFE_TILT_LIMIT:
            return True
    return False


@define(frozen=True, slots=True)
class Wall2Reachability:
    """Exact boolean structural reachability from raw parameters (no linear rounding)."""

    run_reachable: tuple[bool, ...]
    occ_unit_reachable: NDArray[np.bool_]  # (O, U)


@define(frozen=True, slots=True)
class SupportCache:
    """Pack both directions of the two positive transition relations for one operator.

    Examples:
        >>> callable(SupportCache.from_operator)
        True
    """

    source: CompiledReadingOperator
    arrivals: NDArray[np.uint8]
    departures: NDArray[np.uint8]
    space_out: NDArray[np.uint8]
    space_in: NDArray[np.uint8]

    @classmethod
    def from_operator(cls, op: CompiledReadingOperator) -> SupportCache:
        """Pack positive transitions without thresholding small probabilities.

        Examples:
            >>> callable(SupportCache.from_operator)
            True
        """
        p = op.p0 > 0.0
        s = op.t_space > 0.0
        return cls(
            op,
            np.packbits(p.T, axis=1),
            np.packbits(p, axis=1),
            np.packbits(s, axis=1),
            np.packbits(s.T, axis=1),
        )


def _union(rows: NDArray[np.uint8], mask: NDArray[np.bool_], size: int) -> NDArray[np.bool_]:
    packed = np.bitwise_or.reduce(rows[mask], axis=0)
    return np.unpackbits(packed, count=size).view(np.bool_)


def _struct_fwd_step(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    run: Wall2Run,
    tilt: NDArray[np.float64] | None,
    fwd: NDArray[np.bool_],
    pos: int,
    support: SupportCache,
) -> NDArray[np.bool_]:
    cur = np.zeros(op.num_contexts, dtype=np.bool_)
    g_ok = np.isfinite(lp.log_g)
    n_ok = np.isfinite(lp.log_n)
    sp_silent = op.space_unit >= 0 and math.isfinite(lp.log_1mpm)
    for w in range(1, min(run.max_width, pos) + 1):
        prev = pos - w
        if not bool(fwd[prev].any()):
            continue
        if w == 1 and lp.s_eff > 0.0 and float(run.escape_probs[prev]) > 0.0:
            cur |= fwd[prev]
        code, occ = int(run.win[pos, w]), int(run.occ[pos, w])
        if code < 0 or occ < 0:
            continue
        tilt_ok = np.ones(op.num_units, dtype=np.bool_) if tilt is None else np.isfinite(tilt[occ])
        null_ok = (
            op.null_unit >= 0
            and float(th[code, op.null_unit]) > 0.0
            and bool(tilt_ok[op.null_unit])
        )
        if null_ok:
            cur |= fwd[prev] & n_ok
        fg = fwd[prev] & g_ok
        f_dep = fg | _union(support.space_out, fg, op.num_contexts) if sp_silent else fg
        if bool(f_dep.any()) and op.num_slots > 0:
            a_ok = _union(support.arrivals, f_dep, op.num_slots)
            u_ok = (
                (th[code, : op.num_lexical_units] > 0.0)
                & (lp.d.eff_w > 0.0)
                & tilt_ok[: op.num_lexical_units]
            )
            active_slots = np.flatnonzero(a_ok & u_ok[op.slot_unit])
            if active_slots.size > 0:
                cur[op.slot_dst[active_slots]] = True
    return cur


def _struct_bwd_code_edge(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    tilt: NDArray[np.float64] | None,
    fwd_p: NDArray[np.bool_],
    bwd_nxt: NDArray[np.bool_],
    n_ok: NDArray[np.bool_],
    a_ok: NDArray[np.bool_] | None,
    code: int,
    occ: int,
    b_slots: NDArray[np.bool_],
    b_cur: NDArray[np.bool_],
    occ_reach: NDArray[np.bool_],
) -> None:
    tilt_ok = np.ones(op.num_units, dtype=np.bool_) if tilt is None else np.isfinite(tilt[occ])
    if op.null_unit >= 0 and float(th[code, op.null_unit]) > 0.0 and bool(tilt_ok[op.null_unit]):
        b_cur |= bwd_nxt & n_ok
        if bool((fwd_p & n_ok & bwd_nxt).any()):
            occ_reach[occ, op.null_unit] = True
    if op.num_slots <= 0:
        return
    u_ok = (
        (th[code, : op.num_lexical_units] > 0.0)
        & (lp.d.eff_w > 0.0)
        & tilt_ok[: op.num_lexical_units]
    )
    slot_b = u_ok[op.slot_unit] & bwd_nxt[op.slot_dst]
    b_slots |= slot_b
    if a_ok is not None:
        hit = np.flatnonzero(a_ok & slot_b)
        if hit.size > 0:
            occ_reach[occ, op.slot_unit[hit]] = True


def _struct_bwd_and_occ(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    run: Wall2Run,
    tilt: NDArray[np.float64] | None,
    fwd: NDArray[np.bool_],
    support: SupportCache,
    occ_reach: NDArray[np.bool_],
) -> None:
    l_len = run.length
    bwd = np.zeros((l_len + 1, op.num_contexts), dtype=np.bool_)
    bwd[l_len] = True
    g_ok = np.isfinite(lp.log_g)
    n_ok = np.isfinite(lp.log_n)
    sp_silent = op.space_unit >= 0 and math.isfinite(lp.log_1mpm)
    for pos in range(l_len - 1, -1, -1):
        fg = fwd[pos] & g_ok
        f_dep = fg | _union(support.space_out, fg, op.num_contexts) if sp_silent else fg
        a_ok = (
            _union(support.arrivals, f_dep, op.num_slots)
            if bool(f_dep.any()) and op.num_slots > 0
            else None
        )
        b_slots = np.zeros(op.num_slots, dtype=np.bool_)
        b_cur = np.zeros(op.num_contexts, dtype=np.bool_)
        for w in range(1, min(run.max_width, l_len - pos) + 1):
            nxt = pos + w
            if not bool(bwd[nxt].any()):
                continue
            if w == 1 and lp.s_eff > 0.0 and float(run.escape_probs[pos]) > 0.0:
                b_cur |= bwd[nxt]
            code, occ = int(run.win[nxt, w]), int(run.occ[nxt, w])
            if code >= 0 and occ >= 0:
                _struct_bwd_code_edge(
                    op,
                    lp,
                    th,
                    tilt,
                    fwd[pos],
                    bwd[nxt],
                    n_ok,
                    a_ok,
                    code,
                    occ,
                    b_slots,
                    b_cur,
                    occ_reach,
                )
        if bool(b_slots.any()):
            b_r = _union(support.departures, b_slots, op.num_contexts)
            b_lex = b_r | _union(support.space_in, b_r, op.num_contexts) if sp_silent else b_r
            b_cur |= g_ok & b_lex
        bwd[pos] = b_cur


def wall2_structural_reachability(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occurrences: int,
    params: Wall2Params,
    *,
    tilt: NDArray[np.float64] | None = None,
    escape_mode: EscapeMode = "on",
    support: SupportCache | None = None,
) -> Wall2Reachability:
    """Compute exact boolean positive-support reachability without linear rounding."""
    lp = _prepare_log_params(op, params, escape_mode)
    th = np.asarray(params.theta, dtype=_F64)
    if support is None:
        support = SupportCache.from_operator(op)
    if support.source is not op:
        raise ValueError("Support cache belongs to another reading operator")
    run_ok: list[bool] = []
    occ_reach = np.zeros((total_occurrences, op.num_units), dtype=np.bool_)
    for run in runs:
        l_len = run.length
        if l_len == 0:
            run_ok.append(True)
            continue
        fwd = np.zeros((l_len + 1, op.num_contexts), dtype=np.bool_)
        fwd[0, 0] = True
        for pos in range(1, l_len + 1):
            fwd[pos] = _struct_fwd_step(op, lp, th, run, tilt, fwd, pos, support)
        ok = bool(fwd[l_len].any())
        run_ok.append(ok)
        if ok:
            _struct_bwd_and_occ(op, lp, th, run, tilt, fwd, support, occ_reach)
    return Wall2Reachability(run_reachable=tuple(run_ok), occ_unit_reachable=occ_reach)


# === Log-domain E-step & compact witness for tiled posterior ===


@define(frozen=True, slots=True)
class Wall2LogspaceRunWitness:
    """Compact ``O(L * C)`` log-domain forward/backward witness (independent of ``U``)."""

    log_alpha: NDArray[np.float64]  # (L + 1, C)
    log_beta: NDArray[np.float64]  # (L + 1, C)
    log_z: float


@define(frozen=True, slots=True)
class Wall2LogspaceResult:
    """Full log-domain E-step result plus compact ``O(L * C)`` witnesses for tiled posterior."""

    evaluation: Wall2Evaluation
    run_witnesses: tuple[Wall2LogspaceRunWitness, ...]


def _log_departures(
    op: CompiledReadingOperator, lp: _LogWall2Params, log_alpha_pos: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    log_fg = np.where(
        np.isfinite(log_alpha_pos) & np.isfinite(lp.log_g), log_alpha_pos + lp.log_g, -math.inf
    )
    if op.space_unit >= 0 and math.isfinite(lp.log_1mpm):
        src = log_fg + lp.log_1mpm + lp.log_inv_z
        log_fgs = _logsumexp_axis0(src[:, None] + lp.log_t_space)
    else:
        log_fgs = np.full(op.num_contexts, -math.inf, dtype=_F64)
    log_f_lex_d = np.logaddexp(log_fg, log_fgs) + lp.log_inv_z
    return log_fg, log_fgs, log_f_lex_d


def _log_slots_from_dep(
    log_f_lex_d: NDArray[np.float64], log_p0_slice: NDArray[np.float64]
) -> NDArray[np.float64]:
    if log_p0_slice.shape[0] == 0:
        return np.empty(0, dtype=_F64)
    return _logsumexp_axis0(log_f_lex_d[:, None] + log_p0_slice.T)


def _log_forward_add_code(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    log_th: NDArray[np.float64],
    log_al_prev: NDArray[np.float64],
    log_as_prev: NDArray[np.float64],
    t_row: NDArray[np.float64],
    code: int,
    lam: float,
    acc: NDArray[np.float64],
) -> NDArray[np.float64]:
    if op.null_unit >= 0 and math.isfinite(float(log_th[code, op.null_unit])):
        emit_n = float(log_th[code, op.null_unit]) - float(t_row[op.null_unit]) + lam
        if math.isfinite(emit_n):
            acc = np.logaddexp(acc, log_al_prev + lp.log_n + emit_n)
    if op.num_slots <= 0:
        return acc
    u_lex = op.num_lexical_units
    u_emit = lp.log_eff_w + log_th[code, :u_lex] - t_row[:u_lex] + lam
    slot_val = log_as_prev + u_emit[op.slot_unit]
    for dst_c in range(op.num_contexts):
        lo = int(op.dst_slot_offsets[dst_c])
        hi = int(op.dst_slot_offsets[dst_c + 1])
        if hi > lo:
            sub_val = _logsumexp_1d(slot_val[op.dst_slot_indices[lo:hi]])
            acc[dst_c] = float(np.logaddexp(acc[dst_c], sub_val))
    return acc


def _log_forward_step(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    log_th: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
    log_alpha: NDArray[np.float64],
    log_a_slots: NDArray[np.float64],
    pos: int,
) -> NDArray[np.float64]:
    acc = np.full(op.num_contexts, -math.inf, dtype=_F64)
    zeros_u = np.zeros(op.num_units, dtype=_F64)
    for w in range(1, min(run.max_width, pos) + 1):
        prev = pos - w
        if not bool(np.isfinite(log_alpha[prev]).any()):
            continue
        if w == 1 and math.isfinite(lp.log_s):
            lep = _log_safe(float(run.escape_probs[prev]))
            if math.isfinite(lep):
                acc = np.logaddexp(acc, log_alpha[prev] + (lp.log_s + lep + lam))
        code, occ = int(run.win[pos, w]), int(run.occ[pos, w])
        if code >= 0 and occ >= 0:
            t_row = zeros_u if tilt is None else tilt[occ]
            acc = _log_forward_add_code(
                op, lp, log_th, log_alpha[prev], log_a_slots[prev], t_row, code, lam, acc
            )
    return acc


def _log_forward_run(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    l_len, c_cnt = run.length, op.num_contexts
    log_alpha = np.full((l_len + 1, c_cnt), -math.inf, dtype=_F64)
    log_fg_all = np.full((l_len + 1, c_cnt), -math.inf, dtype=_F64)
    log_fgs_all = np.full((l_len + 1, c_cnt), -math.inf, dtype=_F64)
    log_a_slots = np.full((l_len + 1, op.num_slots), -math.inf, dtype=_F64)
    log_alpha[0, 0] = 0.0
    if l_len == 0:
        return log_alpha, log_fg_all, log_fgs_all, log_a_slots, np.array([0.0], dtype=_F64)
    log_fg_all[0], log_fgs_all[0], f_dep0 = _log_departures(op, lp, log_alpha[0])
    log_a_slots[0] = _log_slots_from_dep(f_dep0, lp.log_p0)
    log_th = _log_array(th)
    for pos in range(1, l_len + 1):
        acc = _log_forward_step(op, lp, log_th, run, lam, tilt, log_alpha, log_a_slots, pos)
        log_alpha[pos] = acc
        if pos < l_len and bool(np.isfinite(acc).any()):
            log_fg_all[pos], log_fgs_all[pos], f_dep = _log_departures(op, lp, acc)
            log_a_slots[pos] = _log_slots_from_dep(f_dep, lp.log_p0)
    lz_end = np.array([_logsumexp_1d(log_alpha[l_len])], dtype=_F64)
    return log_alpha, log_fg_all, log_fgs_all, log_a_slots, lz_end


@define(slots=True)
class _LogAccum:
    counts: NDArray[np.float64]
    gradient: NDArray[np.float64]
    posterior: NDArray[np.float64] | None
    unit_counts: NDArray[np.float64]
    lex_dep: NDArray[np.float64]
    d_w_pos: NDArray[np.float64]
    occ_null_mid_dot: NDArray[np.float64]
    occ_null_space_dot: NDArray[np.float64]
    occ_lex_raw_dot: NDArray[np.float64]
    marked_space: float = 0.0
    silent_space: float = 0.0
    d_p_marked: float = 0.0
    d_p_silent: float = 0.0
    null_mid_cnt: float = 0.0
    null_space_cnt: float = 0.0
    lex_mid_cnt: float = 0.0
    lex_space_cnt: float = 0.0
    d_r0: float = 0.0
    d_r1: float = 0.0
    escape_cnt: float = 0.0
    d_s: float = 0.0
    gradient_overflow: bool = False


def _prefill_zero_face_posterior(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    runs: Sequence[Wall2Run],
    post: NDArray[np.float64],
    *,
    u_start: int = 0,
    u_tile: int | None = None,
) -> None:
    """Pre-fill every structural zero-face ``(occ, u)`` entry with ``-inf``."""
    u_len = op.num_units if u_tile is None else u_tile
    null_off = lp.d.rho_null_mid == 0.0 and lp.d.rho_null_space == 0.0
    for run in runs:
        for pos in range(1, run.length + 1):
            for w in range(1, min(run.max_width, pos) + 1):
                code, occ = int(run.win[pos, w]), int(run.occ[pos, w])
                if code < 0 or occ < 0:
                    continue
                for du in range(u_len):
                    u = u_start + du
                    is_f = (
                        float(th[code, u]) == 0.0
                        or (u < op.num_lexical_units and float(lp.d.eff_w[u]) == 0.0)
                        or (u == op.null_unit and null_off)
                    )
                    if is_f:
                        post[occ, du] = -math.inf


def _log_accum_one_lex_unit(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th_u: float,
    lth_u: float,
    tu: float,
    log_u_dot: float,
    *,
    u: int,
    code: int,
    occ: int,
    shift: float,
    zero_face: bool,
    acc: _LogAccum,
) -> float:
    ew_u = float(lp.d.eff_w[u])
    is_face = zero_face and (th_u == 0.0 or ew_u == 0.0)
    q_u = 0.0
    if math.isfinite(log_u_dot) and math.isfinite(tu):
        if th_u > 0.0 and ew_u > 0.0:
            q_u = _safe_exp_prob(log_u_dot + float(lp.log_eff_w[u]) + lth_u - tu + shift)
            acc.counts[code, u] += q_u
            acc.unit_counts[u] += q_u
        if ew_u > 0.0:
            g_u, ov_g = _safe_exp_grad(log_u_dot + float(lp.log_eff_w[u]) - tu + shift)
            acc.gradient[code, u] += g_u
            acc.gradient_overflow = acc.gradient_overflow or ov_g
        if th_u > 0.0:
            dw_u, ov_w = _safe_exp_grad(log_u_dot + lth_u - tu + shift)
            acc.d_w_pos[u] += dw_u
            acc.gradient_overflow = acc.gradient_overflow or ov_w
            if u == op.space_unit:
                acc.marked_space += q_u
                acc.d_p_marked += dw_u
    if acc.posterior is not None:
        if is_face:
            has_c = (ew_u > 0.0 and th_u == 0.0) or (ew_u == 0.0 and th_u > 0.0)
            acc.posterior[occ, u] = (
                (log_u_dot + shift) if (has_c and math.isfinite(log_u_dot)) else -math.inf
            )
        else:
            acc.posterior[occ, u] = q_u
    return q_u


def _log_accum_lex_edge(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    log_th: NDArray[np.float64],
    log_a_p: NDArray[np.float64],
    log_b_nxt: NDArray[np.float64],
    t_row: NDArray[np.float64],
    *,
    code: int,
    occ: int,
    w: int,
    lam: float,
    log_z: float,
    zero_face: bool,
    acc: _LogAccum,
) -> tuple[float, float]:
    shift = lam - log_z
    tot_q = 0.0
    for u in range(op.num_lexical_units):
        lo, hi = int(op.unit_slot_offsets[u]), int(op.unit_slot_offsets[u + 1])
        log_u_dot = (
            _logsumexp_1d(log_a_p[lo:hi] + log_b_nxt[op.slot_dst[lo:hi]]) if hi > lo else -math.inf
        )
        raw_val, raw_ov = _safe_exp_grad(log_u_dot + shift)
        acc.occ_lex_raw_dot[occ, u] = raw_val
        acc.gradient_overflow = acc.gradient_overflow or raw_ov
        tot_q += _log_accum_one_lex_unit(
            op,
            lp,
            float(th[code, u]),
            float(log_th[code, u]),
            float(t_row[u]),
            log_u_dot,
            u=u,
            code=code,
            occ=occ,
            shift=shift,
            zero_face=zero_face,
            acc=acc,
        )
    return tot_q, float(w) * tot_q


def _log_accum_escape_only(
    lp: _LogWall2Params,
    log_ab: NDArray[np.float64],
    esc_prob: float,
    shift: float,
    acc: _LogAccum,
) -> tuple[float, float]:
    log_dot_e = _logsumexp_1d(log_ab)
    lep = _log_safe(esc_prob)
    if not (math.isfinite(log_dot_e) and math.isfinite(lep)):
        return 0.0, 0.0
    pieces = 0.0
    if math.isfinite(lp.log_s):
        q_e = _safe_exp_prob(log_dot_e + lp.log_s + lep + shift)
        acc.escape_cnt += q_e
        pieces = q_e
    ds_e, ov_e = _safe_exp_grad(log_dot_e + lep + shift)
    acc.d_s += ds_e
    acc.gradient_overflow = acc.gradient_overflow or ov_e
    return pieces, pieces


def _write_log_null_posterior(
    lp: _LogWall2Params,
    th_n: float,
    q_n: float,
    log_dot_w: float,
    log_d0: float,
    log_d1: float,
    shift: float,
    zero_face: bool,
    acc: _LogAccum,
    occ: int,
    un: int,
) -> None:
    if acc.posterior is None:
        return
    null_off = lp.d.rho_null_mid == 0.0 and lp.d.rho_null_space == 0.0
    if zero_face and (th_n == 0.0 or null_off):
        log_d01 = float(np.logaddexp(log_d0, log_d1))
        has_c = (th_n == 0.0 and math.isfinite(log_dot_w)) or (
            th_n > 0.0 and math.isfinite(log_d01) and lp.s_eff < 1.0
        )
        base_log = log_dot_w if math.isfinite(log_dot_w) else log_d01
        acc.posterior[occ, un] = (base_log + shift) if has_c else -math.inf
    else:
        acc.posterior[occ, un] = q_n


def _log_accum_null_and_escape(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    log_th: NDArray[np.float64],
    log_al_p: NDArray[np.float64],
    log_b_nxt: NDArray[np.float64],
    t_row: NDArray[np.float64],
    *,
    code: int,
    occ: int,
    w: int,
    esc_prob: float,
    lam: float,
    log_z: float,
    zero_face: bool,
    acc: _LogAccum,
) -> tuple[float, float]:
    shift = lam - log_z
    log_ab = log_al_p + log_b_nxt
    pieces, cov = _log_accum_escape_only(lp, log_ab, esc_prob, shift, acc) if w == 1 else (0.0, 0.0)
    if code < 0 or occ < 0 or op.null_unit < 0:
        return pieces, cov
    un = op.null_unit
    sp = op.ctx_ends_with_space
    log_d0, log_d1 = _logsumexp_1d(log_ab[~sp]), _logsumexp_1d(log_ab[sp])
    acc.occ_null_mid_dot[occ], ov0 = _safe_exp_grad(log_d0 + shift)
    acc.occ_null_space_dot[occ], ov1 = _safe_exp_grad(log_d1 + shift)
    acc.gradient_overflow = acc.gradient_overflow or ov0 or ov1
    th_n, lth_n, tn = float(th[code, un]), float(log_th[code, un]), float(t_row[un])
    log_w0, log_w1 = lp.log_keep_s + lp.log_r0 + log_d0, lp.log_keep_s + lp.log_r1 + log_d1
    log_dot_w = float(np.logaddexp(log_w0, log_w1))
    q_n = 0.0
    if math.isfinite(tn):
        g_n, ov_gn = _safe_exp_grad(log_dot_w - tn + shift)
        acc.gradient[code, un] += g_n
        acc.gradient_overflow = acc.gradient_overflow or ov_gn
        if th_n > 0.0:
            q_n = _safe_exp_prob(log_dot_w + lth_n - tn + shift)
            acc.counts[code, un] += q_n
            acc.null_mid_cnt += _safe_exp_prob(log_w0 + lth_n - tn + shift)
            acc.null_space_cnt += _safe_exp_prob(log_w1 + lth_n - tn + shift)
            pieces += q_n
            cov += float(w) * q_n
            dr0, ov_r0 = _safe_exp_grad(lp.log_keep_s + log_d0 + lth_n - tn + shift)
            dr1, ov_r1 = _safe_exp_grad(lp.log_keep_s + log_d1 + lth_n - tn + shift)
            ds0, ov_s0 = _safe_exp_grad(lp.log_r0 + log_d0 + lth_n - tn + shift)
            ds1, ov_s1 = _safe_exp_grad(lp.log_r1 + log_d1 + lth_n - tn + shift)
            acc.d_r0 += dr0
            acc.d_r1 += dr1
            acc.d_s -= ds0 + ds1
            acc.gradient_overflow = acc.gradient_overflow or ov_r0 or ov_r1 or ov_s0 or ov_s1
    _write_log_null_posterior(
        lp, th_n, q_n, log_dot_w, log_d0, log_d1, shift, zero_face, acc, occ, un
    )
    return pieces, cov


def _log_backward_departures(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    log_al_p: NDArray[np.float64],
    log_fg_p: NDArray[np.float64],
    log_fgs_p: NDArray[np.float64],
    log_b_r: NDArray[np.float64],
    log_b_s_d: NDArray[np.float64],
    log_b_lex_tot: NDArray[np.float64],
    lam: float,
    log_z: float,
    acc: _LogAccum,
) -> None:
    shift = lam - log_z
    for h in range(op.num_contexts):
        d_lex = _safe_exp_prob(float(log_fg_p[h] + log_b_r[h]) + shift)
        s_from = (
            _safe_exp_prob(float(log_fg_p[h] + lp.log_1mpm + log_b_s_d[h]) + shift)
            if op.space_unit >= 0
            else 0.0
        )
        a_sil = _safe_exp_prob(float(log_fgs_p[h] + log_b_r[h]) + shift)
        acc.lex_dep[h] += d_lex + s_from + a_sil
        if op.space_unit >= 0:
            acc.silent_space += s_from
            dps, ov_p = _safe_exp_grad(float(log_fg_p[h] + log_b_s_d[h]) + shift)
            acc.d_p_silent -= dps
            acc.gradient_overflow = acc.gradient_overflow or ov_p
        lex_cnt_h = _safe_exp_prob(float(log_fg_p[h] + log_b_lex_tot[h]) + shift)
        dr_h, ov_r = _safe_exp_grad(float(lp.log_keep_s + log_al_p[h] + log_b_lex_tot[h]) + shift)
        ds_h, ov_s = _safe_exp_grad(float(lp.log_1mr[h] + log_al_p[h] + log_b_lex_tot[h]) + shift)
        acc.gradient_overflow = acc.gradient_overflow or ov_r or ov_s
        if bool(op.ctx_ends_with_space[h]):
            acc.lex_space_cnt += lex_cnt_h
            acc.d_r1 -= dr_h
        else:
            acc.lex_mid_cnt += lex_cnt_h
            acc.d_r0 -= dr_h
        acc.d_s -= ds_h


def _log_backward_code_contrib(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    log_th: NDArray[np.float64],
    log_b_nxt: NDArray[np.float64],
    t_row: NDArray[np.float64],
    code: int,
    lam: float,
    log_b_slots: NDArray[np.float64],
    log_b_null: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if op.null_unit >= 0 and math.isfinite(float(log_th[code, op.null_unit])):
        emit_n = float(log_th[code, op.null_unit]) - float(t_row[op.null_unit]) + lam
        if math.isfinite(emit_n):
            log_b_null = np.logaddexp(log_b_null, lp.log_n + log_b_nxt + emit_n)
    if op.num_slots > 0:
        u_lex = op.num_lexical_units
        u_em = lp.log_eff_w + log_th[code, :u_lex] - t_row[:u_lex] + lam
        log_b_slots = np.logaddexp(log_b_slots, u_em[op.slot_unit] + log_b_nxt[op.slot_dst])
    return log_b_slots, log_b_null


def _log_backward_step_edges(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    log_th: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
    log_al_p: NDArray[np.float64],
    log_as_p: NDArray[np.float64],
    log_beta: NDArray[np.float64],
    pos: int,
    pos_live: bool,
    log_z: float,
    zero_face: bool,
    acc: _LogAccum,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float, float]:
    c_cnt = op.num_contexts
    log_b_slots = np.full(op.num_slots, -math.inf, dtype=_F64)
    log_b_null = np.full(c_cnt, -math.inf, dtype=_F64)
    log_b_esc = np.full(c_cnt, -math.inf, dtype=_F64)
    zeros_u = np.zeros(op.num_units, dtype=_F64)
    sp, sc = 0.0, 0.0
    for w in range(1, min(run.max_width, run.length - pos) + 1):
        nxt = pos + w
        if not bool(np.isfinite(log_beta[nxt]).any()):
            continue
        if w == 1 and math.isfinite(lp.log_s):
            lep = _log_safe(float(run.escape_probs[pos]))
            if math.isfinite(lep):
                log_b_esc = np.logaddexp(log_b_esc, log_beta[nxt] + (lp.log_s + lep + lam))
        code, occ = int(run.win[nxt, w]), int(run.occ[nxt, w])
        valid = code >= 0 and occ >= 0
        t_row = zeros_u if (not valid or tilt is None) else tilt[occ]
        if valid:
            log_b_slots, log_b_null = _log_backward_code_contrib(
                op, lp, log_th, log_beta[nxt], t_row, code, lam, log_b_slots, log_b_null
            )
        if not pos_live:
            continue
        if valid:
            pl, cl = _log_accum_lex_edge(
                op,
                lp,
                th,
                log_th,
                log_as_p,
                log_beta[nxt],
                t_row,
                code=code,
                occ=occ,
                w=w,
                lam=lam,
                log_z=log_z,
                zero_face=zero_face,
                acc=acc,
            )
            sp += pl
            sc += cl
        pne, cne = _log_accum_null_and_escape(
            op,
            lp,
            th,
            log_th,
            log_al_p,
            log_beta[nxt],
            t_row,
            code=code,
            occ=occ,
            w=w,
            esc_prob=float(run.escape_probs[pos]),
            lam=lam,
            log_z=log_z,
            zero_face=zero_face,
            acc=acc,
        )
        sp += pne
        sc += cne
    return log_b_slots, log_b_null, log_b_esc, sp, sc


def _log_backward_run(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
    log_alpha: NDArray[np.float64],
    log_fg_all: NDArray[np.float64],
    log_fgs_all: NDArray[np.float64],
    log_a_slots: NDArray[np.float64],
    log_z: float,
    *,
    zero_face: bool,
    acc: _LogAccum,
) -> tuple[NDArray[np.float64], float, float]:
    l_len, c_cnt = run.length, op.num_contexts
    log_beta = np.full((l_len + 1, c_cnt), -math.inf, dtype=_F64)
    if l_len == 0:
        log_beta[0] = 0.0
        return log_beta, 0.0, 0.0
    if not math.isfinite(log_z):
        return log_beta, 0.0, 0.0
    log_beta[l_len] = 0.0
    log_th = _log_array(th)
    run_pieces = 0.0
    run_cov = 0.0
    for pos in range(l_len - 1, -1, -1):
        pos_live = bool(np.isfinite(log_alpha[pos]).any())
        log_b_slots, log_b_null, log_b_esc, sp, sc = _log_backward_step_edges(
            op,
            lp,
            th,
            log_th,
            run,
            lam,
            tilt,
            log_alpha[pos],
            log_a_slots[pos],
            log_beta,
            pos,
            pos_live,
            log_z,
            zero_face,
            acc,
        )
        run_pieces += sp
        run_cov += sc
        log_b_r = (
            lp.log_inv_z + _logsumexp_axis0(log_b_slots[:, None] + lp.log_p0)
            if op.num_slots > 0
            else np.full(c_cnt, -math.inf, dtype=_F64)
        )
        log_b_s_d = (
            lp.log_inv_z + _logsumexp_axis0(lp.log_t_space.T + log_b_r[:, None])
            if op.space_unit >= 0
            else np.full(c_cnt, -math.inf, dtype=_F64)
        )
        log_b_lex = np.logaddexp(log_b_r, lp.log_1mpm + log_b_s_d)
        if pos_live:
            _log_backward_departures(
                op,
                lp,
                log_alpha[pos],
                log_fg_all[pos],
                log_fgs_all[pos],
                log_b_r,
                log_b_s_d,
                log_b_lex,
                lam,
                log_z,
                acc,
            )
        log_beta[pos] = np.logaddexp(lp.log_g + log_b_lex, np.logaddexp(log_b_null, log_b_esc))
    return log_beta, run_pieces, run_cov


def wall2_e_step_logspace(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occurrences: int,
    params: Wall2Params,
    *,
    lam: float = 0.0,
    tilt: NDArray[np.float64] | None = None,
    zero_face_slots: bool = False,
    escape_mode: EscapeMode = "on",
    materialize_posterior: bool = True,
) -> Wall2LogspaceResult:
    """Exact log-domain Wall 2 E-step returning compact ``O(L * C)`` tiled-rescue witnesses."""
    lp = _prepare_log_params(op, params, escape_mode)
    th = np.asarray(params.theta, dtype=_F64)
    post = (
        np.zeros((total_occurrences, op.num_units), dtype=_F64) if materialize_posterior else None
    )
    if post is not None and zero_face_slots:
        _prefill_zero_face_posterior(op, lp, th, runs, post)
    acc = _LogAccum(
        counts=np.zeros_like(th),
        gradient=np.zeros_like(th),
        posterior=post,
        unit_counts=np.zeros(op.num_lexical_units, dtype=_F64),
        lex_dep=np.zeros(op.num_contexts, dtype=_F64),
        d_w_pos=np.zeros(op.num_lexical_units, dtype=_F64),
        occ_null_mid_dot=np.zeros(total_occurrences, dtype=_F64),
        occ_null_space_dot=np.zeros(total_occurrences, dtype=_F64),
        occ_lex_raw_dot=np.zeros((total_occurrences, op.num_lexical_units), dtype=_F64),
    )
    log_z = np.empty(len(runs), dtype=_F64)
    pieces = np.empty(len(runs), dtype=_F64)
    coverage = np.empty(len(runs), dtype=_F64)
    witnesses: list[Wall2LogspaceRunWitness] = []
    for r_i, run in enumerate(runs):
        log_al, log_fg, log_fgs, log_as, lz_arr = _log_forward_run(op, lp, th, run, lam, tilt)
        lz = float(lz_arr[0])
        log_bt, pc, cv = _log_backward_run(
            op,
            lp,
            th,
            run,
            lam,
            tilt,
            log_al,
            log_fg,
            log_fgs,
            log_as,
            lz,
            zero_face=zero_face_slots,
            acc=acc,
        )
        log_z[r_i], pieces[r_i], coverage[r_i] = lz, pc, cv
        witnesses.append(Wall2LogspaceRunWitness(log_alpha=log_al, log_beta=log_bt, log_z=lz))
    denom_u = op.a_unit @ (acc.lex_dep * lp.d.inv_z)
    grad_w = np.where(op.is_multi_unit, acc.d_w_pos - denom_u, 0.0)
    ev = Wall2Evaluation(
        log_z=log_z,
        counts=acc.counts,
        gradient=acc.gradient,
        posterior=(post if post is not None else np.empty((0, op.num_units), dtype=_F64)),
        pieces=pieces,
        coverage=coverage,
        unit_counts=acc.unit_counts,
        lexical_departures=acc.lex_dep,
        grad_unit_weights=grad_w,
        marked_space_count=acc.marked_space,
        silent_space_count=acc.silent_space,
        grad_p_mark=acc.d_p_marked + acc.d_p_silent,
        null_mid_count=acc.null_mid_cnt,
        null_mid_exposure=acc.null_mid_cnt + acc.lex_mid_cnt,
        grad_rho_null_mid=acc.d_r0 if op.null_unit >= 0 else 0.0,
        null_space_count=acc.null_space_cnt,
        null_space_exposure=acc.null_space_cnt + acc.lex_space_cnt,
        grad_rho_null_space=acc.d_r1 if op.null_unit >= 0 else 0.0,
        escape_count=acc.escape_cnt,
        total_pieces=float(pieces.sum()),
        grad_rho_escape=acc.d_s if escape_mode == "on" else 0.0,
        occ_null_mid_dot=acc.occ_null_mid_dot,
        occ_null_space_dot=acc.occ_null_space_dot,
        occ_lex_raw_dot=acc.occ_lex_raw_dot,
        gradient_overflow=acc.gradient_overflow,
        rescued_logspace=True,
    )
    return Wall2LogspaceResult(evaluation=ev, run_witnesses=tuple(witnesses))


def _fill_log_tile_for_run(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th: NDArray[np.float64],
    log_th: NDArray[np.float64],
    run: Wall2Run,
    wit: Wall2LogspaceRunWitness,
    log_p0_sub: NDArray[np.float64],
    slot_lo: int,
    slot_hi: int,
    *,
    u_start: int,
    u_tile: int,
    lam: float,
    tilt: NDArray[np.float64] | None,
    zero_face: bool,
    null_off: bool,
    tile: NDArray[np.float64],
) -> None:
    if run.length == 0 or not math.isfinite(wit.log_z):
        return
    sp = op.ctx_ends_with_space
    for pos in range(run.length):
        if not bool(np.isfinite(wit.log_alpha[pos]).any()):
            continue
        _, _, f_dep = _log_departures(op, lp, wit.log_alpha[pos])
        a_sub = (
            _log_slots_from_dep(f_dep, log_p0_sub) if slot_hi > slot_lo else np.empty(0, dtype=_F64)
        )
        for w in range(1, min(run.max_width, run.length - pos) + 1):
            nxt = pos + w
            code, occ = int(run.win[nxt, w]), int(run.occ[nxt, w])
            if code < 0 or occ < 0 or not bool(np.isfinite(wit.log_beta[nxt]).any()):
                continue
            for du in range(u_tile):
                u = u_start + du
                tu = 0.0 if tilt is None else float(tilt[occ, u])
                if u == op.null_unit:
                    _fill_log_tile_null(
                        lp,
                        float(th[code, u]),
                        float(log_th[code, u]),
                        tu,
                        wit.log_alpha[pos],
                        wit.log_beta[nxt],
                        sp,
                        lam,
                        wit.log_z,
                        zero_face,
                        null_off,
                        tile,
                        occ,
                        du,
                    )
                else:
                    lo = int(op.unit_slot_offsets[u]) - slot_lo
                    hi = int(op.unit_slot_offsets[u + 1]) - slot_lo
                    _fill_log_tile_lex(
                        op,
                        lp,
                        float(th[code, u]),
                        float(log_th[code, u]),
                        tu,
                        u,
                        a_sub,
                        lo,
                        hi,
                        slot_lo,
                        wit.log_beta[nxt],
                        lam,
                        wit.log_z,
                        zero_face,
                        tile,
                        occ,
                        du,
                    )


def wall2_post_tile_logspace(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occurrences: int,
    params: Wall2Params,
    witnesses: Sequence[Wall2LogspaceRunWitness],
    *,
    u_start: int,
    u_tile: int,
    lam: float = 0.0,
    tilt: NDArray[np.float64] | None = None,
    zero_face_slots: bool = False,
    escape_mode: EscapeMode = "on",
) -> NDArray[np.float64]:
    """Compute exact ``(O, u_tile)`` posterior tile on demand from ``O(L * C)`` witnesses."""
    lp = _prepare_log_params(op, params, escape_mode)
    th = np.asarray(params.theta, dtype=_F64)
    log_th = _log_array(th)
    tile = np.zeros((total_occurrences, u_tile), dtype=_F64)
    if zero_face_slots:
        _prefill_zero_face_posterior(op, lp, th, runs, tile, u_start=u_start, u_tile=u_tile)
    null_off = lp.d.rho_null_mid == 0.0 and lp.d.rho_null_space == 0.0
    lex_end = min(op.num_lexical_units, u_start + u_tile)
    slot_lo = int(op.unit_slot_offsets[u_start]) if u_start < lex_end else 0
    slot_hi = int(op.unit_slot_offsets[lex_end]) if u_start < lex_end else 0
    log_p0_sub = lp.log_p0[slot_lo:slot_hi]
    for run, wit in zip(runs, witnesses, strict=True):
        _fill_log_tile_for_run(
            op,
            lp,
            th,
            log_th,
            run,
            wit,
            log_p0_sub,
            slot_lo,
            slot_hi,
            u_start=u_start,
            u_tile=u_tile,
            lam=lam,
            tilt=tilt,
            zero_face=zero_face_slots,
            null_off=null_off,
            tile=tile,
        )
    return tile


def _fill_log_tile_null(
    lp: _LogWall2Params,
    th_n: float,
    lth_n: float,
    tu: float,
    log_al_p: NDArray[np.float64],
    log_b_nxt: NDArray[np.float64],
    sp: NDArray[np.bool_],
    lam: float,
    log_z: float,
    zero_face: bool,
    null_off: bool,
    tile: NDArray[np.float64],
    occ: int,
    du: int,
) -> None:
    log_ab = log_al_p + log_b_nxt
    log_d0 = _logsumexp_1d(log_ab[~sp])
    log_d1 = _logsumexp_1d(log_ab[sp])
    log_w0 = lp.log_keep_s + lp.log_r0 + log_d0
    log_w1 = lp.log_keep_s + lp.log_r1 + log_d1
    log_dot_w = float(np.logaddexp(log_w0, log_w1))
    if zero_face and (th_n == 0.0 or null_off):
        log_d01 = float(np.logaddexp(log_d0, log_d1))
        has_c = (th_n == 0.0 and math.isfinite(log_dot_w)) or (
            th_n > 0.0 and math.isfinite(log_d01) and lp.s_eff < 1.0
        )
        base_log = log_dot_w if math.isfinite(log_dot_w) else log_d01
        tile[occ, du] = (base_log + lam - log_z) if has_c else -math.inf
    elif math.isfinite(log_dot_w) and th_n > 0.0 and math.isfinite(tu):
        tile[occ, du] = _safe_exp_prob(log_dot_w + lth_n - tu + lam - log_z)
    else:
        tile[occ, du] = 0.0


def _fill_log_tile_lex(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    th_u: float,
    lth_u: float,
    tu: float,
    u: int,
    a_sub: NDArray[np.float64],
    lo: int,
    hi: int,
    slot_lo: int,
    log_b_nxt: NDArray[np.float64],
    lam: float,
    log_z: float,
    zero_face: bool,
    tile: NDArray[np.float64],
    occ: int,
    du: int,
) -> None:
    ew_u = float(lp.d.eff_w[u])
    dsts = op.slot_dst[slot_lo + lo : slot_lo + hi]
    log_u_dot = _logsumexp_1d(a_sub[lo:hi] + log_b_nxt[dsts]) if hi > lo else -math.inf
    if zero_face and (th_u == 0.0 or ew_u == 0.0):
        has_c = (ew_u > 0.0 and th_u == 0.0) or (ew_u == 0.0 and th_u > 0.0)
        tile[occ, du] = (
            (log_u_dot + lam - log_z) if (has_c and math.isfinite(log_u_dot)) else -math.inf
        )
    elif math.isfinite(log_u_dot) and th_u > 0.0 and ew_u > 0.0 and math.isfinite(tu):
        tile[occ, du] = _safe_exp_prob(
            log_u_dot + float(lp.log_eff_w[u]) + lth_u - tu + lam - log_z
        )
    else:
        tile[occ, du] = 0.0


# === Exact log-domain centered-moment piece probe ===


def _merge_log_moments(
    lw_a: float,
    mu_a: float,
    var_a: float,
    lw_b: float,
    mu_b: float,
    var_b: float,
) -> tuple[float, float, float]:
    """Exact law-of-total-variance merge of two log-weighted distributions (always ``var >= 0``)."""
    if not math.isfinite(lw_b):
        return lw_a, mu_a, var_a
    if not math.isfinite(lw_a):
        return lw_b, mu_b, var_b
    lw_tot = float(np.logaddexp(lw_a, lw_b))
    pa = math.exp(lw_a - lw_tot)
    pb = math.exp(lw_b - lw_tot)
    mu = pa * mu_a + pb * mu_b
    da = mu_a - mu
    db = mu_b - mu
    var = max(0.0, pa * (var_a + da * da) + pb * (var_b + db * db))
    return lw_tot, mu, var


def _merge_log_moment_arrays(
    lw_vec: NDArray[np.float64], mu_vec: NDArray[np.float64], var_vec: NDArray[np.float64]
) -> tuple[float, float, float]:
    fin = np.flatnonzero(np.isfinite(lw_vec))
    if fin.size == 0:
        return -math.inf, 0.0, 0.0
    lws = lw_vec[fin]
    m_max = float(np.max(lws))
    ws = np.exp(lws - m_max)
    w_sum = float(ws.sum())
    ps = ws / w_sum
    mus = mu_vec[fin]
    vrs = var_vec[fin]
    mu_tot = float(ps @ mus)
    diff = mus - mu_tot
    var_tot = max(0.0, float(ps @ (vrs + diff * diff)))
    return m_max + math.log(w_sum), mu_tot, var_tot


def _probe_log_departures(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    lw_p: NDArray[np.float64],
    mu_p: NDArray[np.float64],
    var_p: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    c_cnt = op.num_contexts
    lw_fg = np.where(np.isfinite(lw_p) & np.isfinite(lp.log_g), lw_p + lp.log_g, -math.inf)
    lw_dep = lw_fg + lp.log_inv_z
    mu_dep = mu_p.copy()
    var_dep = var_p.copy()
    if op.space_unit >= 0 and math.isfinite(lp.log_1mpm):
        src_lw = lw_fg + lp.log_1mpm + lp.log_inv_z
        for d in range(c_cnt):
            cand_lw = src_lw + lp.log_t_space[:, d] + lp.log_inv_z[d]
            slw, smu, svar = _merge_log_moment_arrays(cand_lw, mu_p, var_p)
            lw_dep[d], mu_dep[d], var_dep[d] = _merge_log_moments(
                float(lw_dep[d]), float(mu_dep[d]), float(var_dep[d]), slw, smu, svar
            )
    s_lw = np.full(op.num_slots, -math.inf, dtype=_F64)
    s_mu = np.zeros(op.num_slots, dtype=_F64)
    s_vr = np.zeros(op.num_slots, dtype=_F64)
    for q in range(op.num_slots):
        s_lw[q], s_mu[q], s_vr[q] = _merge_log_moment_arrays(lw_dep + lp.log_p0[q], mu_dep, var_dep)
    return s_lw, s_mu, s_vr


def _probe_log_add_code(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    log_th: NDArray[np.float64],
    t_row: NDArray[np.float64],
    code: int,
    lam: float,
    lw_prev: NDArray[np.float64],
    mu_prev: NDArray[np.float64],
    vr_prev: NDArray[np.float64],
    s_lw_prev: NDArray[np.float64],
    s_mu_prev: NDArray[np.float64],
    s_vr_prev: NDArray[np.float64],
    lw_cur: NDArray[np.float64],
    mu_cur: NDArray[np.float64],
    vr_cur: NDArray[np.float64],
) -> None:
    if op.null_unit >= 0 and math.isfinite(float(log_th[code, op.null_unit])):
        em_n = float(log_th[code, op.null_unit]) - float(t_row[op.null_unit]) + lam
        if math.isfinite(em_n):
            for d in range(op.num_contexts):
                cand = float(lw_prev[d] + lp.log_n[d]) + em_n
                lw_cur[d], mu_cur[d], vr_cur[d] = _merge_log_moments(
                    float(lw_cur[d]),
                    float(mu_cur[d]),
                    float(vr_cur[d]),
                    cand,
                    float(mu_prev[d]) + 1.0,
                    float(vr_prev[d]),
                )
    if op.num_slots <= 0:
        return
    u_lex = op.num_lexical_units
    u_em = lp.log_eff_w + log_th[code, :u_lex] - t_row[:u_lex] + lam
    for q in range(op.num_slots):
        cand = float(s_lw_prev[q] + u_em[int(op.slot_unit[q])])
        if not math.isfinite(cand):
            continue
        d = int(op.slot_dst[q])
        lw_cur[d], mu_cur[d], vr_cur[d] = _merge_log_moments(
            float(lw_cur[d]),
            float(mu_cur[d]),
            float(vr_cur[d]),
            cand,
            float(s_mu_prev[q]) + 1.0,
            float(s_vr_prev[q]),
        )


def _probe_log_step_pos(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    log_th: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
    lw: NDArray[np.float64],
    mu: NDArray[np.float64],
    vr: NDArray[np.float64],
    s_lw: NDArray[np.float64],
    s_mu: NDArray[np.float64],
    s_vr: NDArray[np.float64],
    pos: int,
) -> None:
    zeros_u = np.zeros(op.num_units, dtype=_F64)
    for w in range(1, min(run.max_width, pos) + 1):
        prev = pos - w
        if not bool(np.isfinite(lw[prev]).any()):
            continue
        if w == 1 and math.isfinite(lp.log_s):
            lep = _log_safe(float(run.escape_probs[prev]))
            if math.isfinite(lep):
                for d in range(op.num_contexts):
                    cand = float(lw[prev, d]) + lp.log_s + lep + lam
                    lw[pos, d], mu[pos, d], vr[pos, d] = _merge_log_moments(
                        float(lw[pos, d]),
                        float(mu[pos, d]),
                        float(vr[pos, d]),
                        cand,
                        float(mu[prev, d]) + 1.0,
                        float(vr[prev, d]),
                    )
        code, occ = int(run.win[pos, w]), int(run.occ[pos, w])
        if code >= 0 and occ >= 0:
            t_row = zeros_u if tilt is None else tilt[occ]
            _probe_log_add_code(
                op,
                lp,
                log_th,
                t_row,
                code,
                lam,
                lw[prev],
                mu[prev],
                vr[prev],
                s_lw[prev],
                s_mu[prev],
                s_vr[prev],
                lw[pos],
                mu[pos],
                vr[pos],
            )


def _probe_log_one_run(
    op: CompiledReadingOperator,
    lp: _LogWall2Params,
    log_th: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
) -> tuple[float, float, float]:
    l_len, c_cnt = run.length, op.num_contexts
    if l_len == 0:
        return 0.0, 0.0, 0.0
    lw = np.full((l_len + 1, c_cnt), -math.inf, dtype=_F64)
    mu = np.zeros((l_len + 1, c_cnt), dtype=_F64)
    vr = np.zeros((l_len + 1, c_cnt), dtype=_F64)
    s_lw = np.full((l_len + 1, op.num_slots), -math.inf, dtype=_F64)
    s_mu = np.zeros((l_len + 1, op.num_slots), dtype=_F64)
    s_vr = np.zeros((l_len + 1, op.num_slots), dtype=_F64)
    lw[0, 0] = 0.0
    s_lw[0], s_mu[0], s_vr[0] = _probe_log_departures(op, lp, lw[0], mu[0], vr[0])
    for pos in range(1, l_len + 1):
        _probe_log_step_pos(op, lp, log_th, run, lam, tilt, lw, mu, vr, s_lw, s_mu, s_vr, pos)
        if pos < l_len and bool(np.isfinite(lw[pos]).any()):
            s_lw[pos], s_mu[pos], s_vr[pos] = _probe_log_departures(
                op, lp, lw[pos], mu[pos], vr[pos]
            )
    return _merge_log_moment_arrays(lw[l_len], mu[l_len], vr[l_len])


def wall2_probe_logspace(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    params: Wall2Params,
    *,
    lam: float = 0.0,
    tilt: NDArray[np.float64] | None = None,
    escape_mode: EscapeMode = "on",
) -> Wall2ProbeResult:
    """Compute exact log-domain ``(log_z, E[pieces], Var[pieces])`` via centered moments."""
    lp = _prepare_log_params(op, params, escape_mode)
    log_th = _log_array(np.asarray(params.theta, dtype=_F64))
    lz = np.empty(len(runs), dtype=_F64)
    pc = np.empty(len(runs), dtype=_F64)
    vr = np.empty(len(runs), dtype=_F64)
    for i, run in enumerate(runs):
        lz[i], pc[i], vr[i] = _probe_log_one_run(op, lp, log_th, run, lam, tilt)
    return Wall2ProbeResult(log_z=lz, pieces=pc, variance=vr, rescued_logspace=True)
