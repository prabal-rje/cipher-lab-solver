"""Exact CPU rectangular ``(C, Q)`` + Wall 2 (M1-M4) inference, Viterbi, and brute-force oracle.

Implements the frozen Rounds 1-5 stochastic transition kernel:
    K_e = s b(e) I + N theta_null(e) + G (I + S) R_e
where:
- ``Z_h = 1 + sum_{|u|>=2} w_u A_u(h)``, ``D = diag(1 / Z_h)``
- ``S = (1 - p_mark) D T_space`` (strictly nilpotent ``S^2 == 0``)
- ``R_{e,u} = D w_u T_u theta_u(e)`` for ``u != "_"`` and ``R_{e,_} = D p_mark T_space theta_(e)``
- ``N = (1 - s) diag(r_{m(h)})``, ``G = (1 - s) diag(1 - r_{m(h)})``
- ``b(e) = p_1(g)`` on atomic width-1 glyphs only (zero on widths ``>= 2``), zero PR1 tilt.

File map:
- Typed records: ``Wall2Params``, ``Wall2Run``, ``Wall2Evaluation``, ``Wall2ProbeResult``,
  ``Wall2ViterbiResult``, ``Wall2ViterbiStep``.
- Exact forward-backward E-step: ``wall2_e_step`` (with exact raw derivatives at all faces).
- Exact piece-moment semiring probe: ``wall2_scalar_probe``.
- Exact labelled Viterbi decoder: ``wall2_viterbi`` (marginalizes silent skips per label).
- Independent exact brute-force path enumerator: ``wall2_bruteforce_oracle``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from attrs import define
from numpy.typing import NDArray

from .char_trie import AtomicEscapeModel, CompiledReadingOperator, EscapeMode

type LabelKind = Literal["lexical", "null", "escape"]

_F64 = np.float64
_I64 = np.int64


def _bincount_f64(
    indices: NDArray[np.int32], weights: NDArray[np.float64], minlength: int
) -> NDArray[np.float64]:
    return np.asarray(np.bincount(indices, weights=weights, minlength=minlength), dtype=_F64)


# === Typed records ===


@define(frozen=True, slots=True)
class Wall2Params:
    """Immutable parameter point for the rectangular ``(C, Q)`` + Wall 2 model.

    Examples:
        >>> from cipher_methods.fast_gpu.char_trie import (
        ...     build_char_trie_lm, compile_reading_operator,
        ... )
        >>> lm = build_char_trie_lm(["aba"] * 4, order=2, max_contexts=16)
        >>> op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
        >>> p = Wall2Params.uniform(op, codes=2)
        >>> p.theta.shape, p.unit_weights.shape
        ((2, 4), (3,))
    """

    theta: NDArray[np.float64]  # (S, U)
    unit_weights: NDArray[np.float64]  # (U_lex,)
    p_mark: float = 0.0
    rho_null_mid: float = 0.0
    rho_null_space: float = 0.0
    rho_escape: float = 0.0

    @staticmethod
    def uniform(
        op: CompiledReadingOperator,
        codes: int,
        *,
        p_mark: float = 0.5,
        rho_null_mid: float = 0.05,
        rho_null_space: float = 0.05,
        rho_escape: float = 0.02,
        multi_weight: float = 0.5,
    ) -> Wall2Params:
        """Create a valid uniform-emission parameter point respecting active channels."""
        th = np.full((codes, op.num_units), 1.0 / float(codes), dtype=_F64)
        w = np.where(op.is_multi_unit, float(multi_weight), 1.0).astype(_F64)
        return Wall2Params(
            theta=th,
            unit_weights=w,
            p_mark=float(p_mark) if op.space_unit >= 0 else 0.0,
            rho_null_mid=float(rho_null_mid) if op.null_unit >= 0 else 0.0,
            rho_null_space=float(rho_null_space) if op.null_unit >= 0 else 0.0,
            rho_escape=float(rho_escape),
        )


def augment_wall2_params_reserved_oov(
    params: Wall2Params,
    *,
    eta: float,
    smoothing: float = 0.0,
    pin_mask: NDArray[np.bool_] | None = None,
) -> Wall2Params:
    """Append one reserved unknown-token row ``eta`` to ``params.theta`` for fixed-cut evaluation.

    Preserves exact column normalization ``sum_c theta_eval[c, u] == 1.0`` across all lexical and
    null units, reproducing ordinary decoding identically on seen-only passages when
    ``smoothing == 0.0`` while giving finite probability ``eta`` to unseen supplied tokens.

    Examples:
        >>> import numpy as np
        >>> p = Wall2Params(theta=np.array([[0.8, 0.2], [0.2, 0.8]]), unit_weights=np.ones(2))
        >>> aug = augment_wall2_params_reserved_oov(p, eta=1e-6)
        >>> aug.theta.shape, bool(np.allclose(aug.theta.sum(axis=0), 1.0))
        ((3, 2), True)
    """
    if not (math.isfinite(eta) and 0.0 < eta < 1.0):
        raise ValueError(f"eta must lie strictly in (0, 1) (got {eta!r})")
    if not (math.isfinite(smoothing) and 0.0 <= smoothing < 1.0):
        raise ValueError(f"smoothing must lie in [0, 1) (got {smoothing!r})")
    th = np.asarray(params.theta, dtype=_F64)
    if smoothing > 0.0:
        keep = 1.0 - smoothing
        if pin_mask is not None:
            allowed_cnt = np.maximum(pin_mask.sum(axis=0, keepdims=True), 1).astype(_F64)
            base = np.where(pin_mask, th * keep + smoothing / allowed_cnt, 0.0)
        else:
            base = th * keep + smoothing / float(max(1, th.shape[0]))
    else:
        base = th
    scaled = base * (1.0 - eta)
    oov_row = np.full((1, th.shape[1]), eta, dtype=_F64)
    return Wall2Params(
        theta=np.ascontiguousarray(np.concatenate((scaled, oov_row), axis=0), dtype=_F64),
        unit_weights=params.unit_weights,
        p_mark=params.p_mark,
        rho_null_mid=params.rho_null_mid,
        rho_null_space=params.rho_null_space,
        rho_escape=params.rho_escape,
    )


@define(frozen=True, slots=True)
class Wall2Run:
    """One observation passage prepared for rectangular ``(C, Q)`` + atomic escape inference.

    Attributes:
        glyphs: Raw atomic glyph sequence of length ``L`` (no whitespace).
        win: ``(L + 1, K + 1)`` global code IDs ending at ``p`` with width ``w`` (``-1`` invalid).
        occ: ``(L + 1, K + 1)`` global occurrence indices matching ``win`` (``-1`` invalid).
        escape_probs: Length-``L`` positive atomic width-1 escape probabilities ``b(glyphs[p])``.
    """

    glyphs: str
    win: NDArray[np.int64]
    occ: NDArray[np.int64]
    escape_probs: NDArray[np.float64]

    @property
    def length(self) -> int:
        return len(self.glyphs)

    @property
    def max_width(self) -> int:
        return int(self.win.shape[1]) - 1


@define(frozen=True, slots=True)
class Wall2Evaluation:
    """Exact forward-backward E-step outputs and exact raw parameter derivatives."""

    log_z: NDArray[np.float64]  # (R,)
    counts: NDArray[np.float64]  # (S, U)
    gradient: NDArray[np.float64]  # (S, U)
    posterior: NDArray[np.float64]  # (O, U)
    pieces: NDArray[np.float64]  # (R,)
    coverage: NDArray[np.float64]  # (R,)
    unit_counts: NDArray[np.float64]  # (U_lex,)
    lexical_departures: NDArray[np.float64]  # (C,)
    grad_unit_weights: NDArray[np.float64]  # (U_lex,)
    marked_space_count: float
    silent_space_count: float
    grad_p_mark: float
    null_mid_count: float
    null_mid_exposure: float
    grad_rho_null_mid: float
    null_space_count: float
    null_space_exposure: float
    grad_rho_null_space: float
    escape_count: float
    total_pieces: float
    grad_rho_escape: float
    occ_null_mid_dot: NDArray[np.float64]  # (O,) raw mult * dot0 for boundary-ray profiling
    occ_null_space_dot: NDArray[np.float64]  # (O,) raw mult * dot1 for boundary-ray profiling
    occ_lex_raw_dot: NDArray[np.float64]  # (O, U_lex) raw mult * u_dots for dormant profiling
    gradient_overflow: bool = False
    rescued_logspace: bool = False


@define(frozen=True, slots=True)
class Wall2ProbeResult:
    """Exact piece-moment semiring outputs per run (counting observed pieces, 0 per silent skip)."""

    log_z: NDArray[np.float64]
    pieces: NDArray[np.float64]
    variance: NDArray[np.float64]
    rescued_logspace: bool = False


@define(frozen=True, slots=True)
class Wall2ViterbiStep:
    """One decoded span in a labelled Wall 2 Viterbi path."""

    start: int
    end: int
    kind: LabelKind
    unit_id: int  # lexical unit index, null_unit, or -1 for atomic escape
    code_id: int  # global code id, or -1 for unindexed atomic escape
    dst_ctx: int


@define(frozen=True, slots=True)
class Wall2ViterbiResult:
    """Exact labelled MAP decoding marginalizing silent boundary skips inside each label."""

    score: float
    steps: tuple[Wall2ViterbiStep, ...]


@define(frozen=True, slots=True)
class DerivedWall2:
    """Derived per-context and per-unit quantities for one ``Wall2Params`` point."""

    z_vec: NDArray[np.float64]
    inv_z: NDArray[np.float64]
    eff_w: NDArray[np.float64]
    r_vec: NDArray[np.float64]
    n_vec: NDArray[np.float64]
    g_vec: NDArray[np.float64]
    s_mat: NDArray[np.float64]
    p_mark: float
    rho_null_mid: float
    rho_null_space: float
    rho_escape: float


_DerivedWall2 = DerivedWall2


def _build_spaced_run_arrays(
    raw: str, code_to_id: dict[str, int], k_max: int, occ_cursor: int, occ_codes: list[int]
) -> tuple[str, NDArray[np.int64], NDArray[np.int64], int]:
    toks = [t for t in raw.split() if t]
    glyphs = "".join(toks)
    win = np.full((len(glyphs) + 1, k_max + 1), -1, dtype=_I64)
    occ = np.full((len(glyphs) + 1, k_max + 1), -1, dtype=_I64)
    pos = 0
    for tok in toks:
        w = len(tok)
        if 1 <= w <= k_max and tok in code_to_id:
            cid = code_to_id[tok]
            win[pos + w, w] = cid
            occ[pos + w, w] = occ_cursor
            occ_codes.append(cid)
            occ_cursor += 1
        pos += w
    return glyphs, win, occ, occ_cursor


def _build_hidden_run_arrays(
    raw: str, code_to_id: dict[str, int], k_max: int, occ_cursor: int, occ_codes: list[int]
) -> tuple[str, NDArray[np.int64], NDArray[np.int64], int]:
    glyphs = "".join(ch for ch in raw if not ch.isspace())
    l_len = len(glyphs)
    win = np.full((l_len + 1, k_max + 1), -1, dtype=_I64)
    occ = np.full((l_len + 1, k_max + 1), -1, dtype=_I64)
    for end_p in range(1, l_len + 1):
        for w in range(1, min(k_max, end_p) + 1):
            cid = code_to_id.get(glyphs[end_p - w : end_p])
            if cid is not None:
                win[end_p, w] = cid
                occ[end_p, w] = occ_cursor
                occ_codes.append(cid)
                occ_cursor += 1
    return glyphs, win, occ, occ_cursor


def build_wall2_runs(
    passages: Sequence[str],
    code_to_id: dict[str, int],
    max_code_length: int,
    escape_model: AtomicEscapeModel,
    *,
    boundaries: Literal["hidden", "codes"] = "hidden",
) -> tuple[list[Wall2Run], int, NDArray[np.int64]]:
    """Build ``Wall2Run`` objects, total occurrence count ``O``, and ``occ_codes[O]``.

    Examples:
        >>> from cipher_methods.fast_gpu.char_trie import build_atomic_escape_model
        >>> esc = build_atomic_escape_model(["0101"])
        >>> runs, n_occ, oc = build_wall2_runs(["0101"], {"0": 0, "1": 1, "01": 2}, 2, esc)
        >>> n_occ, len(runs[0].escape_probs)
        (6, 4)
    """
    runs: list[Wall2Run] = []
    occ_codes_list: list[int] = []
    occ_cursor = 0
    k_max = int(max_code_length)
    for raw in passages:
        if boundaries == "codes":
            glyphs, win, occ, occ_cursor = _build_spaced_run_arrays(
                raw, code_to_id, k_max, occ_cursor, occ_codes_list
            )
        else:
            glyphs, win, occ, occ_cursor = _build_hidden_run_arrays(
                raw, code_to_id, k_max, occ_cursor, occ_codes_list
            )
        runs.append(
            Wall2Run(
                glyphs=glyphs,
                win=win,
                occ=occ,
                escape_probs=escape_model.run_probs(glyphs),
            )
        )
    return runs, occ_cursor, np.asarray(occ_codes_list, dtype=_I64)


def derive_wall2(
    op: CompiledReadingOperator, params: Wall2Params, *, escape_mode: EscapeMode = "on"
) -> DerivedWall2:
    """Validate ``params`` and return derived Wall 2 channel vectors and ``Z_h``."""
    w = np.asarray(params.unit_weights, dtype=_F64)
    if w.shape != (op.num_lexical_units,):
        raise ValueError(f"unit_weights must have shape ({op.num_lexical_units},)")
    if bool(np.any(~np.isfinite(w) | (w < 0.0) | (w > 1.0))):
        raise ValueError("unit_weights must lie in [0, 1]")
    if bool(np.any(w[~op.is_multi_unit] != 1.0)):
        raise ValueError("Single-letter and boundary unit weights must equal 1.0")
    p_m = float(params.p_mark) if op.space_unit >= 0 else 0.0
    r0 = float(params.rho_null_mid) if op.null_unit >= 0 else 0.0
    r1 = float(params.rho_null_space) if op.null_unit >= 0 else 0.0
    s = float(params.rho_escape) if escape_mode == "on" else 0.0
    for name, val in (
        ("p_mark", p_m),
        ("rho_null_mid", r0),
        ("rho_null_space", r1),
        ("rho_escape", s),
    ):
        if not (math.isfinite(val) and 0.0 <= val <= 1.0):
            raise ValueError(f"{name} must lie in [0, 1] (got {val!r})")
    z_vec = np.ones(op.num_contexts, dtype=_F64)
    if bool(op.is_multi_unit.any()):
        z_vec = z_vec + w[op.is_multi_unit] @ op.a_unit[op.is_multi_unit]
    inv_z = 1.0 / z_vec
    eff_w = w.copy()
    if op.space_unit >= 0:
        eff_w[op.space_unit] = p_m
    r_vec = np.where(op.ctx_ends_with_space, r1, r0).astype(_F64)
    n_vec = (1.0 - s) * r_vec
    g_vec = (1.0 - s) * (1.0 - r_vec)
    s_mat = (
        (1.0 - p_m) * (inv_z[:, None] * op.t_space)
        if op.space_unit >= 0
        else np.zeros_like(op.t_space)
    )
    return DerivedWall2(
        z_vec=z_vec,
        inv_z=inv_z,
        eff_w=eff_w,
        r_vec=r_vec,
        n_vec=n_vec,
        g_vec=g_vec,
        s_mat=s_mat,
        p_mark=p_m,
        rho_null_mid=r0,
        rho_null_space=r1,
        rho_escape=s,
    )


_derive_wall2 = derive_wall2


def verify_stochastic_kernel(
    op: CompiledReadingOperator,
    params: Wall2Params,
    escape_model: AtomicEscapeModel,
    codes: Sequence[str],
    *,
    escape_mode: EscapeMode = "on",
) -> float:
    """Verify ``sum_e K_e 1 == 1`` across all contexts, returning max absolute error.

    Examples:
        >>> from cipher_methods.fast_gpu.char_trie import (
        ...     build_atomic_escape_model, build_char_trie_lm, compile_reading_operator,
        ... )
        >>> lm = build_char_trie_lm(["aba", "bab"] * 5, order=2, max_contexts=16)
        >>> op = compile_reading_operator(lm, ["a", "b", "ab"], allow_nulls=True)
        >>> esc = build_atomic_escape_model(["0101"])
        >>> verify_stochastic_kernel(op, Wall2Params.uniform(op, 2), esc, ["0", "1"]) < 1e-13
        True
    """
    d = _derive_wall2(op, params, escape_mode=escape_mode)
    th = np.asarray(params.theta, dtype=_F64)
    if th.shape != (len(codes), op.num_units):
        raise ValueError(f"theta shape {th.shape} does not match ({len(codes)}, {op.num_units})")
    u_col_sum = th[:, : op.num_lexical_units].sum(axis=0)
    r_one = d.inv_z * ((d.eff_w * u_col_sum) @ op.a_unit)
    lex_part = d.g_vec * (r_one + d.s_mat @ r_one)
    null_col = float(th[:, op.null_unit].sum()) if op.null_unit >= 0 else 0.0
    null_part = d.n_vec * null_col
    esc_total = float(sum(escape_model.probs.values()) + escape_model.oov_prob)
    esc_part = d.rho_escape * esc_total
    row_tot = lex_part + null_part + esc_part
    return float(np.abs(row_tot - 1.0).max())


# === Exact forward-backward E-step ===


def _damp_vec(tilt: NDArray[np.float64] | None, occ: int, num_units: int) -> NDArray[np.float64]:
    if tilt is None:
        return np.ones(num_units, dtype=_F64)
    return np.exp(-tilt[occ])


def _forward_add_code_terms(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    tilt: NDArray[np.float64] | None,
    alpha_prev: NDArray[np.float64],
    a_slots_prev: NDArray[np.float64],
    code: int,
    occ: int,
    fw: float,
    acc: NDArray[np.float64],
) -> None:
    dp = _damp_vec(tilt, occ, op.num_units)
    if op.null_unit >= 0:
        e_null = float(theta[code, op.null_unit]) * float(dp[op.null_unit])
        if e_null > 0.0:
            acc += (fw * e_null) * (alpha_prev * d.n_vec)
    if op.num_slots > 0:
        e_lex = d.eff_w * theta[code, : op.num_lexical_units] * dp[: op.num_lexical_units]
        acc += fw * _bincount_f64(op.slot_dst, a_slots_prev * e_lex[op.slot_unit], op.num_contexts)


def _forward_step_accumulate(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    run: Wall2Run,
    tilt: NDArray[np.float64] | None,
    alpha: NDArray[np.float64],
    a_slots: NDArray[np.float64],
    sig: NDArray[np.float64],
    live: NDArray[np.bool_],
    pos: int,
    ref: float,
) -> NDArray[np.float64]:
    acc: NDArray[np.float64] = np.zeros(op.num_contexts, dtype=_F64)
    for w in range(1, min(run.max_width, pos) + 1):
        prev = pos - w
        if not bool(live[prev]):
            continue
        fw = math.exp(float(sig[prev]) - ref)
        if fw == 0.0:
            continue
        if w == 1 and d.rho_escape > 0.0:
            acc += (fw * d.rho_escape * float(run.escape_probs[prev])) * alpha[prev]
        code, occ = int(run.win[pos, w]), int(run.occ[pos, w])
        if code >= 0 and occ >= 0:
            _forward_add_code_terms(
                op, d, theta, tilt, alpha[prev], a_slots[prev], code, occ, fw, acc
            )
    return acc


def _forward_run(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    l_len = run.length
    c_cnt = op.num_contexts
    alpha = np.zeros((l_len + 1, c_cnt), dtype=_F64)
    f_g_all = np.zeros((l_len + 1, c_cnt), dtype=_F64)
    f_gs_all = np.zeros((l_len + 1, c_cnt), dtype=_F64)
    a_slots = np.zeros((l_len + 1, op.num_slots), dtype=_F64)
    sig = np.full(l_len + 1, -math.inf, dtype=_F64)
    live = np.zeros(l_len + 1, dtype=np.bool_)
    alpha[0, 0] = 1.0
    sig[0] = 0.0
    live[0] = True

    def _prepare_departures(pos: int) -> None:
        fg = alpha[pos] * d.g_vec
        fgs = fg @ d.s_mat if op.space_unit >= 0 else np.zeros(c_cnt, dtype=_F64)
        f_g_all[pos] = fg
        f_gs_all[pos] = fgs
        a_slots[pos] = ((fg + fgs) * d.inv_z) @ op.p0.T

    _prepare_departures(0)
    for pos in range(1, l_len + 1):
        max_w = min(run.max_width, pos)
        live_prev = [pos - w for w in range(1, max_w + 1) if bool(live[pos - w])]
        if not live_prev:
            continue
        ref = max(float(sig[p0]) for p0 in live_prev)
        acc = _forward_step_accumulate(op, d, theta, run, tilt, alpha, a_slots, sig, live, pos, ref)
        tot = float(acc.sum())
        if tot > 0.0 and math.isfinite(tot):
            alpha[pos] = acc / tot
            sig[pos] = ref + lam + math.log(tot)
            live[pos] = True
            if pos < l_len:
                _prepare_departures(pos)
    return alpha, f_g_all, f_gs_all, a_slots, sig, live


@define(slots=True)
class _Wall2Accum:
    counts: NDArray[np.float64]
    gradient: NDArray[np.float64]
    posterior: NDArray[np.float64]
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


def _write_lex_posterior(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    th_row: NDArray[np.float64],
    u_dots: NDArray[np.float64],
    q_vec: NDArray[np.float64],
    occ: int,
    exp_arg: float,
    zero_face_slots: bool,
    posterior: NDArray[np.float64],
) -> None:
    u_lex = op.num_lexical_units
    if not zero_face_slots:
        posterior[occ, :u_lex] = q_vec
        return
    for u in range(u_lex):
        th_u = float(th_row[u])
        ew_u = float(d.eff_w[u])
        is_face = (th_u == 0.0) or (ew_u == 0.0)
        if not is_face:
            posterior[occ, u] = float(q_vec[u])
            continue
        has_c = (ew_u > 0.0 and th_u == 0.0) or (ew_u == 0.0 and th_u > 0.0)
        posterior[occ, u] = (
            math.log(float(u_dots[u])) + exp_arg
            if (has_c and float(u_dots[u]) > 0.0)
            else -math.inf
        )


def _safe_exp(val: float) -> float:
    return math.inf if val > 709.782712893384 else math.exp(val)


def _accumulate_lex_edge(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    a_slot_p: NDArray[np.float64],
    beta_nxt: NDArray[np.float64],
    *,
    code: int,
    occ: int,
    w: int,
    exp_arg: float,
    dp: NDArray[np.float64],
    zero_face_slots: bool,
    acc: _Wall2Accum,
) -> tuple[float, float]:
    """Accumulate lexical marginals, counts, gradients, and unit/mark derivatives for one edge."""
    u_lex = op.num_lexical_units
    mult = _safe_exp(exp_arg)
    slot_dots = a_slot_p * beta_nxt[op.slot_dst]
    u_dots = _bincount_f64(op.slot_unit, slot_dots, u_lex)
    th_row = theta[code, :u_lex]
    dp_lex = dp[:u_lex]
    g_vec = mult * (d.eff_w * dp_lex) * u_dots
    q_vec = g_vec * th_row
    acc.counts[code, :u_lex] += q_vec
    acc.gradient[code, :u_lex] += g_vec
    acc.unit_counts += q_vec
    acc.d_w_pos += mult * (th_row * dp_lex) * u_dots
    acc.occ_lex_raw_dot[occ] = mult * u_dots
    if op.space_unit >= 0:
        us = op.space_unit
        acc.marked_space += float(q_vec[us])
        acc.d_p_marked += mult * float(th_row[us] * dp_lex[us] * u_dots[us])
    _write_lex_posterior(op, d, th_row, u_dots, q_vec, occ, exp_arg, zero_face_slots, acc.posterior)
    tot_q = float(q_vec.sum())
    return tot_q, float(w) * tot_q


def _accumulate_null_and_escape(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    alpha_p: NDArray[np.float64],
    beta_nxt: NDArray[np.float64],
    *,
    code: int,
    occ: int,
    w: int,
    esc_prob: float,
    exp_arg: float,
    dp: NDArray[np.float64],
    zero_face_slots: bool,
    acc: _Wall2Accum,
) -> tuple[float, float]:
    """Accumulate null (split by M2 boundary mask) and atomic width-1 escape terms."""
    mult = _safe_exp(exp_arg)
    pieces = 0.0
    cov = 0.0
    ab = alpha_p * beta_nxt
    if w == 1:
        dot_esc = float(ab.sum())
        q_esc = mult * (d.rho_escape * esc_prob) * dot_esc
        acc.escape_cnt += q_esc
        acc.d_s += mult * esc_prob * dot_esc
        pieces += q_esc
        cov += q_esc
    if code < 0 or occ < 0 or op.null_unit < 0:
        return pieces, cov
    un = op.null_unit
    th_n = float(theta[code, un])
    dp_n = float(dp[un])
    sp_mask = op.ctx_ends_with_space
    dot0 = float(ab[~sp_mask].sum())
    dot1 = float(ab[sp_mask].sum())
    acc.occ_null_mid_dot[occ] = mult * dot0
    acc.occ_null_space_dot[occ] = mult * dot1
    dot_w = (1.0 - d.rho_escape) * (d.rho_null_mid * dot0 + d.rho_null_space * dot1)
    g_n = mult * dp_n * dot_w
    q_n = g_n * th_n
    acc.counts[code, un] += q_n
    acc.gradient[code, un] += g_n
    acc.null_mid_cnt += mult * th_n * dp_n * (1.0 - d.rho_escape) * d.rho_null_mid * dot0
    acc.null_space_cnt += mult * th_n * dp_n * (1.0 - d.rho_escape) * d.rho_null_space * dot1
    acc.d_r0 += mult * th_n * dp_n * (1.0 - d.rho_escape) * dot0
    acc.d_r1 += mult * th_n * dp_n * (1.0 - d.rho_escape) * dot1
    acc.d_s -= mult * th_n * dp_n * (d.rho_null_mid * dot0 + d.rho_null_space * dot1)
    is_null_face = zero_face_slots and (
        th_n == 0.0 or (d.rho_null_mid == 0.0 and d.rho_null_space == 0.0)
    )
    if is_null_face:
        has_c = (th_n == 0.0 and dot_w > 0.0) or (
            th_n > 0.0 and (dot0 + dot1) > 0.0 and d.rho_escape < 1.0
        )
        base_dot = dot_w if dot_w > 0.0 else (dot0 + dot1)
        acc.posterior[occ, un] = math.log(base_dot) + exp_arg if has_c else -math.inf
    else:
        acc.posterior[occ, un] = q_n
    return pieces + q_n, cov + float(w) * q_n


def _backward_accum_code_contrib(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    dp: NDArray[np.float64],
    beta_nxt: NDArray[np.float64],
    code: int,
    fw_b: float,
    b_slots: NDArray[np.float64],
    b_null: NDArray[np.float64],
) -> None:
    if op.null_unit >= 0:
        e_null = float(theta[code, op.null_unit]) * float(dp[op.null_unit])
        if e_null > 0.0:
            b_null += (fw_b * e_null) * (d.n_vec * beta_nxt)
    if op.num_slots > 0:
        e_lex = d.eff_w * theta[code, : op.num_lexical_units] * dp[: op.num_lexical_units]
        b_slots += fw_b * e_lex[op.slot_unit] * beta_nxt[op.slot_dst]


def _backward_step_edges(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
    alpha_p: NDArray[np.float64],
    a_slot_p: NDArray[np.float64],
    sig_p: float,
    pos_live: bool,
    log_z: float,
    beta: NDArray[np.float64],
    tau: NDArray[np.float64],
    bs_live: NDArray[np.bool_],
    pos: int,
    ref_b: float,
    zero_face_slots: bool,
    acc: _Wall2Accum,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float, float]:
    c_cnt = op.num_contexts
    b_slots = np.zeros(op.num_slots, dtype=_F64)
    b_null = np.zeros(c_cnt, dtype=_F64)
    b_esc = np.zeros(c_cnt, dtype=_F64)
    step_pieces = 0.0
    step_cov = 0.0
    ones_u = np.ones(op.num_units, dtype=_F64)
    for w in range(1, min(run.max_width, run.length - pos) + 1):
        nxt = pos + w
        if not bool(bs_live[nxt]):
            continue
        fw_b = math.exp(float(tau[nxt]) - ref_b)
        code, occ = int(run.win[nxt, w]), int(run.occ[nxt, w])
        valid = code >= 0 and occ >= 0
        dp = _damp_vec(tilt, occ, op.num_units) if valid else ones_u
        if w == 1 and d.rho_escape > 0.0:
            b_esc += (fw_b * d.rho_escape * float(run.escape_probs[pos])) * beta[nxt]
        if valid:
            _backward_accum_code_contrib(op, d, theta, dp, beta[nxt], code, fw_b, b_slots, b_null)
        if not pos_live:
            continue
        exp_arg = sig_p + float(tau[nxt]) + lam - log_z
        if valid:
            p_l, c_l = _accumulate_lex_edge(
                op, d, theta, a_slot_p, beta[nxt],
                code=code, occ=occ, w=w, exp_arg=exp_arg, dp=dp,
                zero_face_slots=zero_face_slots, acc=acc,
            )
            step_pieces += p_l
            step_cov += c_l
        p_ne, c_ne = _accumulate_null_and_escape(
            op, d, theta, alpha_p, beta[nxt],
            code=code, occ=occ, w=w, esc_prob=float(run.escape_probs[pos]),
            exp_arg=exp_arg, dp=dp, zero_face_slots=zero_face_slots, acc=acc,
        )
        step_pieces += p_ne
        step_cov += c_ne
    return b_slots, b_null, b_esc, step_pieces, step_cov


def _backward_step_departures(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    alpha_p: NDArray[np.float64],
    fg: NDArray[np.float64],
    fgs: NDArray[np.float64],
    b_r: NDArray[np.float64],
    b_s_d: NDArray[np.float64],
    b_lex_total: NDArray[np.float64],
    scale_b: float,
    acc: _Wall2Accum,
) -> None:
    sp_mask = op.ctx_ends_with_space
    direct_lex_h = scale_b * (fg * b_r)
    silent_from_h = scale_b * (fg * (1.0 - d.p_mark) * b_s_d)
    after_silent_h = scale_b * (fgs * b_r)
    acc.lex_dep += direct_lex_h + silent_from_h + after_silent_h
    if op.space_unit >= 0:
        acc.silent_space += float(silent_from_h.sum())
        acc.d_p_silent -= scale_b * float(fg @ b_s_d)
    raw_lex_h = scale_b * (alpha_p * b_lex_total)
    raw_mid = float(raw_lex_h[~sp_mask].sum())
    raw_sp = float(raw_lex_h[sp_mask].sum())
    keep_s = 1.0 - d.rho_escape
    acc.d_r0 -= keep_s * raw_mid
    acc.d_r1 -= keep_s * raw_sp
    acc.d_s -= float(((1.0 - d.r_vec) * raw_lex_h).sum())
    acc.lex_mid_cnt += keep_s * (1.0 - d.rho_null_mid) * raw_mid
    acc.lex_space_cnt += keep_s * (1.0 - d.rho_null_space) * raw_sp


def _backward_run(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
    alpha: NDArray[np.float64],
    f_g_all: NDArray[np.float64],
    f_gs_all: NDArray[np.float64],
    a_slots: NDArray[np.float64],
    sig: NDArray[np.float64],
    live: NDArray[np.bool_],
    *,
    zero_face_slots: bool,
    acc: _Wall2Accum,
) -> tuple[float, float, float]:
    l_len = run.length
    c_cnt = op.num_contexts
    if not bool(live[l_len]):
        return -math.inf, 0.0, 0.0
    log_z = float(sig[l_len])
    beta = np.zeros((l_len + 1, c_cnt), dtype=_F64)
    tau = np.full(l_len + 1, -math.inf, dtype=_F64)
    bs_live = np.zeros(l_len + 1, dtype=np.bool_)
    beta[l_len] = 1.0
    tau[l_len] = 0.0
    bs_live[l_len] = True
    run_pieces = 0.0
    run_cov = 0.0

    for pos in range(l_len - 1, -1, -1):
        max_w = min(run.max_width, l_len - pos)
        live_nxt = [pos + w for w in range(1, max_w + 1) if bool(bs_live[pos + w])]
        if not live_nxt:
            continue
        ref_b = max(float(tau[p1]) for p1 in live_nxt)
        b_slots, b_null, b_esc, sp, sc = _backward_step_edges(
            op, d, theta, run, lam, tilt, alpha[pos], a_slots[pos], float(sig[pos]),
            bool(live[pos]), log_z, beta, tau, bs_live, pos, ref_b, zero_face_slots, acc,
        )
        run_pieces += sp
        run_cov += sc
        b_r = d.inv_z * (b_slots @ op.p0) if op.num_slots > 0 else np.zeros(c_cnt, dtype=_F64)
        b_s_d = (
            d.inv_z * (op.t_space @ b_r) if op.space_unit >= 0 else np.zeros(c_cnt, dtype=_F64)
        )
        b_lex_total = b_r + (1.0 - d.p_mark) * b_s_d
        if bool(live[pos]):
            scale_b = _safe_exp(float(sig[pos]) + ref_b + lam - log_z)
            _backward_step_departures(
                op, d, alpha[pos], f_g_all[pos], f_gs_all[pos],
                b_r, b_s_d, b_lex_total, scale_b, acc,
            )
        b_unnorm = d.g_vec * b_lex_total + b_null + b_esc
        tot_b = float(b_unnorm.sum())
        if tot_b > 0.0 and math.isfinite(tot_b):
            beta[pos] = b_unnorm / tot_b
            tau[pos] = ref_b + lam + math.log(tot_b)
            bs_live[pos] = True
    return log_z, run_pieces, run_cov


def _prefill_cpu_zero_faces(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    th: NDArray[np.float64],
    runs: Sequence[Wall2Run],
    posterior: NDArray[np.float64],
) -> None:
    null_off = d.rho_null_mid == 0.0 and d.rho_null_space == 0.0
    for run in runs:
        for pos in range(1, run.length + 1):
            for w in range(1, min(run.max_width, pos) + 1):
                code, occ = int(run.win[pos, w]), int(run.occ[pos, w])
                if code < 0 or occ < 0:
                    continue
                for u in range(op.num_units):
                    is_f = (
                        float(th[code, u]) == 0.0
                        or (u < op.num_lexical_units and float(d.eff_w[u]) == 0.0)
                        or (u == op.null_unit and null_off)
                    )
                    if is_f:
                        posterior[occ, u] = -math.inf


def _linear_eval_needs_rescue(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occurrences: int,
    params: Wall2Params,
    tilt: NDArray[np.float64] | None,
    escape_mode: EscapeMode,
    log_z: NDArray[np.float64],
    coverage: NDArray[np.float64],
    counts: NDArray[np.float64],
    gradient: NDArray[np.float64],
) -> bool:
    from ._wall2_logspace import wall2_structural_reachability

    if not bool(np.isfinite(counts).all()) or not bool(np.isfinite(gradient).all()):
        return True
    reach = wall2_structural_reachability(
        op, runs, total_occurrences, params, tilt=tilt, escape_mode=escape_mode
    )
    for i, run in enumerate(runs):
        lz_i = float(log_z[i])
        cv_i = float(coverage[i])
        if reach.run_reachable[i] and not math.isfinite(lz_i):
            return True
        tol_cv = 1e-8 * max(1.0, float(run.length))
        if math.isfinite(lz_i) and abs(cv_i - float(run.length)) > tol_cv:
            return True
    return False


def wall2_e_step(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    total_occurrences: int,
    params: Wall2Params,
    *,
    lam: float = 0.0,
    tilt: NDArray[np.float64] | None = None,
    zero_face_slots: bool = False,
    escape_mode: EscapeMode = "on",
) -> Wall2Evaluation:
    """Run exact CPU FP64 forward-backward E-step for rectangular ``(C, Q)`` + Wall 2.

    Examples:
        >>> from cipher_methods.fast_gpu.char_trie import (
        ...     build_atomic_escape_model, build_char_trie_lm, compile_reading_operator,
        ... )
        >>> lm = build_char_trie_lm(["aba", "bab"] * 5, order=2, max_contexts=16)
        >>> op = compile_reading_operator(lm, ["a", "b", "ab"], allow_nulls=True)
        >>> esc = build_atomic_escape_model(["0101"])
        >>> runs, n_occ, _ = build_wall2_runs(["0101"], {"0": 0, "1": 1, "01": 2}, 2, esc)
        >>> ev = wall2_e_step(op, runs, n_occ, Wall2Params.uniform(op, 3))
        >>> abs(float(ev.coverage[0]) - 4.0) < 1e-12
        True
    """
    from ._wall2_logspace import wall2_e_step_logspace, wall2_params_need_logspace

    d = _derive_wall2(op, params, escape_mode=escape_mode)
    th = np.asarray(params.theta, dtype=_F64)
    if th.ndim != 2 or th.shape[1] != op.num_units:
        raise ValueError(f"theta must have shape (S, {op.num_units})")
    if wall2_params_need_logspace(op, params, tilt=tilt, escape_mode=escape_mode):
        return wall2_e_step_logspace(
            op, runs, total_occurrences, params,
            lam=lam, tilt=tilt, zero_face_slots=zero_face_slots, escape_mode=escape_mode,
        ).evaluation
    post = np.zeros((total_occurrences, op.num_units), dtype=_F64)
    if zero_face_slots:
        _prefill_cpu_zero_faces(op, d, th, runs, post)
    acc = _Wall2Accum(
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
    for r_i, run in enumerate(runs):
        if run.length == 0:
            log_z[r_i], pieces[r_i], coverage[r_i] = 0.0, 0.0, 0.0
            continue
        alpha, f_g, f_gs, a_slots, sig, live = _forward_run(op, d, th, run, lam, tilt)
        lz, pc, cv = _backward_run(
            op, d, th, run, lam, tilt, alpha, f_g, f_gs, a_slots, sig, live,
            zero_face_slots=zero_face_slots, acc=acc,
        )
        log_z[r_i] = lz
        pieces[r_i] = pc
        coverage[r_i] = cv
    if _linear_eval_needs_rescue(
        op, runs, total_occurrences, params, tilt, escape_mode,
        log_z, coverage, acc.counts, acc.gradient,
    ):
        return wall2_e_step_logspace(
            op, runs, total_occurrences, params,
            lam=lam, tilt=tilt, zero_face_slots=zero_face_slots, escape_mode=escape_mode,
        ).evaluation
    denom_u = op.a_unit @ (acc.lex_dep * d.inv_z)
    grad_w = np.where(op.is_multi_unit, acc.d_w_pos - denom_u, 0.0)
    return Wall2Evaluation(
        log_z=log_z,
        counts=acc.counts,
        gradient=acc.gradient,
        posterior=acc.posterior,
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
        gradient_overflow=False,
        rescued_logspace=False,
    )


# === Exact piece-moment semiring probe ===


def _add_piece_moment_term(
    a0: NDArray[np.float64],
    a1: NDArray[np.float64],
    a2: NDArray[np.float64],
    v0: NDArray[np.float64],
    v1: NDArray[np.float64],
    v2: NDArray[np.float64],
) -> None:
    a0 += v0
    a1 += v1 + v0
    a2 += v2 + 2.0 * v1 + v0


def _probe_add_code_terms(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    tilt: NDArray[np.float64] | None,
    m0_prev: NDArray[np.float64],
    m1_prev: NDArray[np.float64],
    m2_prev: NDArray[np.float64],
    s0_prev: NDArray[np.float64],
    s1_prev: NDArray[np.float64],
    s2_prev: NDArray[np.float64],
    code: int,
    occ: int,
    fw: float,
    a0: NDArray[np.float64],
    a1: NDArray[np.float64],
    a2: NDArray[np.float64],
) -> None:
    dp = _damp_vec(tilt, occ, op.num_units)
    if op.null_unit >= 0:
        en = float(theta[code, op.null_unit]) * float(dp[op.null_unit])
        if en > 0.0:
            sc_v = fw * en * d.n_vec
            _add_piece_moment_term(
                a0, a1, a2, sc_v * m0_prev, sc_v * m1_prev, sc_v * m2_prev
            )
    if op.num_slots > 0:
        u_lex = op.num_lexical_units
        eu = fw * (d.eff_w * theta[code, :u_lex] * dp[:u_lex])[op.slot_unit]
        c_cnt = op.num_contexts
        _add_piece_moment_term(
            a0,
            a1,
            a2,
            _bincount_f64(op.slot_dst, s0_prev * eu, c_cnt),
            _bincount_f64(op.slot_dst, s1_prev * eu, c_cnt),
            _bincount_f64(op.slot_dst, s2_prev * eu, c_cnt),
        )


def _probe_step_accumulate(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    run: Wall2Run,
    tilt: NDArray[np.float64] | None,
    m0: NDArray[np.float64],
    m1: NDArray[np.float64],
    m2: NDArray[np.float64],
    s0: NDArray[np.float64],
    s1: NDArray[np.float64],
    s2: NDArray[np.float64],
    sig: NDArray[np.float64],
    live: NDArray[np.bool_],
    pos: int,
    ref: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    c_cnt = op.num_contexts
    a0: NDArray[np.float64] = np.zeros(c_cnt, dtype=_F64)
    a1: NDArray[np.float64] = np.zeros(c_cnt, dtype=_F64)
    a2: NDArray[np.float64] = np.zeros(c_cnt, dtype=_F64)
    for w in range(1, min(run.max_width, pos) + 1):
        prev = pos - w
        if not bool(live[prev]):
            continue
        fw = math.exp(float(sig[prev]) - ref)
        if fw == 0.0:
            continue
        if w == 1 and d.rho_escape > 0.0:
            sc = fw * d.rho_escape * float(run.escape_probs[prev])
            _add_piece_moment_term(a0, a1, a2, sc * m0[prev], sc * m1[prev], sc * m2[prev])
        code, occ = int(run.win[pos, w]), int(run.occ[pos, w])
        if code >= 0 and occ >= 0:
            _probe_add_code_terms(
                op, d, theta, tilt,
                m0[prev], m1[prev], m2[prev], s0[prev], s1[prev], s2[prev],
                code, occ, fw, a0, a1, a2,
            )
    return a0, a1, a2


def _step_probe_moments(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    run: Wall2Run,
    lam: float,
    tilt: NDArray[np.float64] | None,
) -> tuple[float, float, float]:
    """Exact ``(m0, m1, m2)`` semiring (1 per observed piece, 0 per silent skip)."""
    l_len = run.length
    c_cnt = op.num_contexts
    q_cnt = op.num_slots
    m0 = np.zeros((l_len + 1, c_cnt), dtype=_F64)
    m1 = np.zeros((l_len + 1, c_cnt), dtype=_F64)
    m2 = np.zeros((l_len + 1, c_cnt), dtype=_F64)
    s0 = np.zeros((l_len + 1, q_cnt), dtype=_F64)
    s1 = np.zeros((l_len + 1, q_cnt), dtype=_F64)
    s2 = np.zeros((l_len + 1, q_cnt), dtype=_F64)
    sig = np.full(l_len + 1, -math.inf, dtype=_F64)
    live = np.zeros(l_len + 1, dtype=np.bool_)
    m0[0, 0] = 1.0
    sig[0] = 0.0
    live[0] = True

    def _slots_of(vec: NDArray[np.float64]) -> NDArray[np.float64]:
        fg = vec * d.g_vec
        fgs = fg @ d.s_mat if op.space_unit >= 0 else np.zeros(c_cnt, dtype=_F64)
        return ((fg + fgs) * d.inv_z) @ op.p0.T

    s0[0] = _slots_of(m0[0])
    for pos in range(1, l_len + 1):
        live_prev = [pos - w for w in range(1, min(run.max_width, pos) + 1) if bool(live[pos - w])]
        if not live_prev:
            continue
        ref = max(float(sig[p0]) for p0 in live_prev)
        a0, a1, a2 = _probe_step_accumulate(
            op, d, theta, run, tilt, m0, m1, m2, s0, s1, s2, sig, live, pos, ref
        )
        tot = float(a0.sum())
        if tot > 0.0 and math.isfinite(tot):
            m0[pos], m1[pos], m2[pos] = a0 / tot, a1 / tot, a2 / tot
            sig[pos] = ref + lam + math.log(tot)
            live[pos] = True
            if pos < l_len:
                s0[pos] = _slots_of(m0[pos])
                s1[pos] = _slots_of(m1[pos])
                s2[pos] = _slots_of(m2[pos])

    if not bool(live[l_len]):
        return -math.inf, 0.0, 0.0
    mean_p = float(m1[l_len].sum())
    var_p = max(0.0, float(m2[l_len].sum()) - mean_p * mean_p)
    return float(sig[l_len]), mean_p, var_p


def wall2_scalar_probe(
    op: CompiledReadingOperator,
    runs: Sequence[Wall2Run],
    params: Wall2Params,
    *,
    lam: float = 0.0,
    tilt: NDArray[np.float64] | None = None,
    escape_mode: EscapeMode = "on",
) -> Wall2ProbeResult:
    """Compute exact ``log_z``, ``E[pieces]``, and ``Var[pieces]`` per run."""
    from ._wall2_logspace import (
        wall2_params_need_logspace,
        wall2_probe_logspace,
        wall2_structural_reachability,
    )

    if wall2_params_need_logspace(op, params, tilt=tilt, escape_mode=escape_mode):
        return wall2_probe_logspace(op, runs, params, lam=lam, tilt=tilt, escape_mode=escape_mode)
    d = _derive_wall2(op, params, escape_mode=escape_mode)
    th = np.asarray(params.theta, dtype=_F64)
    lz = np.empty(len(runs), dtype=_F64)
    pc = np.empty(len(runs), dtype=_F64)
    vr = np.empty(len(runs), dtype=_F64)
    for i, run in enumerate(runs):
        if run.length == 0:
            lz[i], pc[i], vr[i] = 0.0, 0.0, 0.0
        else:
            lz[i], pc[i], vr[i] = _step_probe_moments(op, d, th, run, lam, tilt)
    total_occ = 0 if tilt is None else int(tilt.shape[0])
    if total_occ == 0:
        max_o = max((int(r.occ.max()) for r in runs if r.occ.size > 0), default=-1)
        total_occ = max(0, max_o + 1)
    reach = wall2_structural_reachability(
        op, runs, total_occ, params, tilt=tilt, escape_mode=escape_mode
    )
    need_rescue = any(
        (reach.run_reachable[i] and not math.isfinite(float(lz[i])))
        or (
            math.isfinite(float(lz[i]))
            and (not math.isfinite(float(pc[i])) or not math.isfinite(float(vr[i])))
        )
        for i in range(len(runs))
    )
    if need_rescue:
        return wall2_probe_logspace(op, runs, params, lam=lam, tilt=tilt, escape_mode=escape_mode)
    return Wall2ProbeResult(log_z=lz, pieces=pc, variance=vr, rescued_logspace=False)


# === Exact labelled Viterbi decoder ===


@define(frozen=True, slots=True)
class Wall2ViterbiPlan:
    """Precomputed log-space transition and sparse active-slot tables for ``wall2_viterbi``."""

    op: CompiledReadingOperator
    derived: _DerivedWall2
    theta: NDArray[np.float64]
    log_trans: NDArray[np.float64]
    log_n: NDArray[np.float64]
    code_slot_idx: tuple[NDArray[np.int32], ...]
    code_slot_dst: tuple[NDArray[np.int32], ...]
    code_slot_u: tuple[NDArray[np.int32], ...]
    code_slot_log_th: tuple[NDArray[np.float64], ...]


def _build_log_trans_matrix(
    op: CompiledReadingOperator, d: _DerivedWall2
) -> NDArray[np.float64]:
    """Compute exact log-space marginalized transitions ``log [G (I + S) D eff_w[u] T_u]``."""
    c_cnt, q_cnt = op.num_contexts, op.num_slots
    if q_cnt == 0:
        return np.empty((c_cnt, 0), dtype=_F64)
    log_keep_s = math.log1p(-d.rho_escape) if d.rho_escape < 1.0 else -math.inf
    with np.errstate(divide="ignore"):
        log_1mr: NDArray[np.float64] = np.where(
            d.r_vec < 1.0, np.log1p(-d.r_vec), -math.inf
        ).astype(_F64)
        log_g: NDArray[np.float64] = np.where(
            np.isfinite(log_1mr) & math.isfinite(log_keep_s), log_keep_s + log_1mr, -math.inf
        ).astype(_F64)
        log_inv_z: NDArray[np.float64] = (-np.log(d.z_vec)).astype(_F64)
        p0_t = np.ascontiguousarray(op.p0.T, dtype=_F64)
        log_p0_t: NDArray[np.float64] = np.where(p0_t > 0.0, np.log(p0_t), -math.inf).astype(_F64)
        log_ew: NDArray[np.float64] = np.where(
            d.eff_w > 0.0, np.log(d.eff_w), -math.inf
        ).astype(_F64)
    diag_wt = np.where(np.isfinite(log_g), log_g + log_inv_z, -math.inf)
    log_raw: NDArray[np.float64] = diag_wt[:, None] + log_p0_t
    if op.space_unit >= 0 and d.p_mark < 1.0:
        log_raw = _fold_silent_space_log_trans(op, d, log_g, log_inv_z, log_p0_t, log_raw)
    log_ew_q = log_ew[op.slot_unit]
    return np.where(np.isfinite(log_ew_q)[None, :], log_raw + log_ew_q[None, :], -math.inf).astype(
        _F64
    )


def _fold_silent_space_log_trans(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    log_g: NDArray[np.float64],
    log_inv_z: NDArray[np.float64],
    log_p0_t: NDArray[np.float64],
    log_raw: NDArray[np.float64],
) -> NDArray[np.float64]:
    c_cnt = op.num_contexts
    log_1mpm = math.log1p(-d.p_mark)
    sp_mask = op.t_space > 0.0
    max_nnz = int(sp_mask.sum(axis=1).max()) if c_cnt > 0 else 0
    if max_nnz <= 1:
        sp_has = sp_mask.any(axis=1)
        sp_dst = np.argmax(op.t_space, axis=1)
        sp_val = op.t_space[np.arange(c_cnt), sp_dst]
        with np.errstate(divide="ignore"):
            log_sp_val = np.where(sp_has, np.log(np.where(sp_has, sp_val, 1.0)), -math.inf)
        sp_wt = np.where(
            np.isfinite(log_g) & sp_has,
            log_g + log_1mpm + log_inv_z + log_sp_val + log_inv_z[sp_dst],
            -math.inf,
        )
        return np.logaddexp(log_raw, sp_wt[:, None] + log_p0_t[sp_dst]).astype(_F64)
    out = log_raw.copy()
    for h in range(c_cnt):
        if not math.isfinite(float(log_g[h])):
            continue
        base_h = float(log_g[h] + log_1mpm + log_inv_z[h])
        for k in np.flatnonzero(sp_mask[h]).tolist():
            wt = base_h + math.log(float(op.t_space[h, k])) + float(log_inv_z[k])
            out[h] = np.logaddexp(out[h], wt + log_p0_t[k])
    return out


def prepare_wall2_viterbi(
    op: CompiledReadingOperator,
    params: Wall2Params,
    *,
    escape_mode: EscapeMode = "on",
) -> Wall2ViterbiPlan:
    """Precompute reusable transition and active-slot tables across multiple runs."""
    d = _derive_wall2(op, params, escape_mode=escape_mode)
    th = np.asarray(params.theta, dtype=_F64)
    log_trans = _build_log_trans_matrix(op, d)
    log_keep_s = math.log1p(-d.rho_escape) if d.rho_escape < 1.0 else -math.inf
    with np.errstate(divide="ignore"):
        log_r = np.where(d.r_vec > 0.0, np.log(d.r_vec), -math.inf)
        log_n = np.where(
            np.isfinite(log_r) & math.isfinite(log_keep_s), log_keep_s + log_r, -math.inf
        ).astype(_F64)
    slot_u = op.slot_unit.astype(np.int32)
    slot_dst = op.slot_dst.astype(np.int32)
    eff_ok = d.eff_w[slot_u] > 0.0 if op.num_slots > 0 else np.zeros(0, dtype=np.bool_)
    u_lex = op.num_lexical_units
    idx_list: list[NDArray[np.int32]] = []
    dst_list: list[NDArray[np.int32]] = []
    u_list: list[NDArray[np.int32]] = []
    lth_list: list[NDArray[np.float64]] = []
    for cid in range(th.shape[0]):
        if op.num_slots == 0:
            idx_list.append(np.empty(0, dtype=np.int32))
            dst_list.append(np.empty(0, dtype=np.int32))
            u_list.append(np.empty(0, dtype=np.int32))
            lth_list.append(np.empty(0, dtype=_F64))
            continue
        th_lex = th[cid, :u_lex]
        active = eff_ok & (th_lex[slot_u] > 0.0)
        s_idx = np.flatnonzero(active).astype(np.int32)
        s_u = slot_u[s_idx]
        idx_list.append(s_idx)
        dst_list.append(slot_dst[s_idx])
        u_list.append(s_u)
        lth_list.append(np.log(th_lex[s_u]).astype(_F64))
    return Wall2ViterbiPlan(
        op=op,
        derived=d,
        theta=th,
        log_trans=log_trans,
        log_n=log_n,
        code_slot_idx=tuple(idx_list),
        code_slot_dst=tuple(dst_list),
        code_slot_u=tuple(u_list),
        code_slot_log_th=tuple(lth_list),
    )


def _viterbi_relax_escape(
    d: _DerivedWall2,
    run: Wall2Run,
    prev_scores: NDArray[np.float64],
    dp_pos: NDArray[np.float64],
    bp_pos: list[tuple[int, int, LabelKind, int, int] | None],
    prev: int,
    lam: float,
) -> None:
    ep = float(run.escape_probs[prev])
    if d.rho_escape <= 0.0 or ep <= 0.0:
        return
    cand_esc = prev_scores + (math.log(d.rho_escape) + math.log(ep) + lam)
    for h in np.flatnonzero(cand_esc > dp_pos).tolist():
        dp_pos[h] = float(cand_esc[h])
        bp_pos[h] = (h, 1, "escape", -1, -1)


def _viterbi_relax_null(
    plan: Wall2ViterbiPlan,
    prev_scores: NDArray[np.float64],
    dp_pos: NDArray[np.float64],
    bp_pos: list[tuple[int, int, LabelKind, int, int] | None],
    tilt: NDArray[np.float64] | None,
    w: int,
    code: int,
    occ: int,
    lam: float,
) -> None:
    nu = plan.op.null_unit
    if nu < 0:
        return
    th_n = float(plan.theta[code, nu])
    if th_n <= 0.0:
        return
    t_n = 0.0 if tilt is None else float(tilt[occ, nu])
    cand_n = prev_scores + plan.log_n + (math.log(th_n) - t_n + lam)
    for h in np.flatnonzero(cand_n > dp_pos).tolist():
        dp_pos[h] = float(cand_n[h])
        bp_pos[h] = (h, w, "null", nu, code)


def _viterbi_relax_lexical_edge(
    plan: Wall2ViterbiPlan,
    tilt: NDArray[np.float64] | None,
    dp_pos: NDArray[np.float64],
    bp_pos: list[tuple[int, int, LabelKind, int, int] | None],
    best_v_buf: NDArray[np.float64],
    best_h_buf: NDArray[np.int32],
    w: int,
    code: int,
    occ: int,
    lam: float,
) -> None:
    s_idx = plan.code_slot_idx[code]
    s_u = plan.code_slot_u[code]
    emit = plan.code_slot_log_th[code] + lam
    if tilt is not None:
        emit = emit - tilt[occ, s_u]
    cand = best_v_buf[s_idx] + emit
    dsts = plan.code_slot_dst[code]
    for k in np.flatnonzero(cand > dp_pos[dsts]).tolist():
        val = float(cand[k])
        dst_c = int(dsts[k])
        if val > float(dp_pos[dst_c]):
            dp_pos[dst_c] = val
            bp_pos[dst_c] = (int(best_h_buf[s_idx[k]]), w, "lexical", int(s_u[k]), code)


def _viterbi_push_from_prev(
    plan: Wall2ViterbiPlan,
    run: Wall2Run,
    tilt: NDArray[np.float64] | None,
    dp: NDArray[np.float64],
    bp: list[list[tuple[int, int, LabelKind, int, int] | None]],
    best_v_buf: NDArray[np.float64],
    best_h_buf: NDArray[np.int32],
    prev: int,
    lam: float,
) -> None:
    prev_scores = dp[prev]
    live_h = np.flatnonzero(np.isfinite(prev_scores))
    if live_h.size == 0:
        return
    max_w = min(run.max_width, run.length - prev)
    _viterbi_relax_escape(plan.derived, run, prev_scores, dp[prev + 1], bp[prev + 1], prev, lam)
    edges: list[tuple[int, int, int, int]] = []
    slot_chunks: list[NDArray[np.int32]] = []
    for w in range(1, max_w + 1):
        pos = prev + w
        code, occ = int(run.win[pos, w]), int(run.occ[pos, w])
        if code < 0 or occ < 0:
            continue
        _viterbi_relax_null(plan, prev_scores, dp[pos], bp[pos], tilt, w, code, occ, lam)
        s_idx = plan.code_slot_idx[code]
        if s_idx.size > 0:
            edges.append((w, pos, code, occ))
            slot_chunks.append(s_idx)
    if not edges:
        return
    q_union = slot_chunks[0] if len(slot_chunks) == 1 else np.unique(np.concatenate(slot_chunks))
    mat = prev_scores[live_h, None] + plan.log_trans[np.ix_(live_h, q_union)]
    loc = np.argmax(mat, axis=0)
    best_v_buf[q_union] = mat[loc, np.arange(q_union.size)]
    best_h_buf[q_union] = live_h[loc].astype(np.int32)
    for w, pos, code, occ in edges:
        _viterbi_relax_lexical_edge(
            plan, tilt, dp[pos], bp[pos], best_v_buf, best_h_buf, w, code, occ, lam
        )


def _viterbi_backtrack(
    l_len: int,
    dp_end: NDArray[np.float64],
    bp: list[list[tuple[int, int, LabelKind, int, int] | None]],
) -> Wall2ViterbiResult:
    best_end = int(np.argmax(dp_end))
    best_score = float(dp_end[best_end])
    if not math.isfinite(best_score):
        return Wall2ViterbiResult(score=-math.inf, steps=())
    steps: list[Wall2ViterbiStep] = []
    cur_p, cur_c = l_len, best_end
    while cur_p > 0:
        entry = bp[cur_p][cur_c]
        assert entry is not None
        prev_c, w, kind, uid, cid = entry
        steps.append(
            Wall2ViterbiStep(
                start=cur_p - w, end=cur_p, kind=kind, unit_id=uid, code_id=cid, dst_ctx=cur_c
            )
        )
        cur_p -= w
        cur_c = prev_c
    steps.reverse()
    return Wall2ViterbiResult(score=best_score, steps=tuple(steps))


def wall2_viterbi(
    op: CompiledReadingOperator,
    run: Wall2Run,
    params: Wall2Params,
    *,
    lam: float = 0.0,
    tilt: NDArray[np.float64] | None = None,
    escape_mode: EscapeMode = "on",
    plan: Wall2ViterbiPlan | None = None,
) -> Wall2ViterbiResult:
    """Exact labelled MAP Viterbi marginalizing silent ``_`` inside ``G (I + S) R_{e,u}``.

    Each labelled lexical edge scores ``[G (I + S) R_{e,u}]_{h, d}`` before maximizing over
    ``(prev_ctx, width, label)``, alongside separate null and atomic width-1 escape edges.
    """
    vp = prepare_wall2_viterbi(op, params, escape_mode=escape_mode) if plan is None else plan
    l_len = run.length
    c_cnt = op.num_contexts
    dp = np.full((l_len + 1, c_cnt), -math.inf, dtype=_F64)
    dp[0, 0] = 0.0
    bp: list[list[tuple[int, int, LabelKind, int, int] | None]] = [
        [None] * c_cnt for _ in range(l_len + 1)
    ]
    best_v_buf = np.full(op.num_slots, -math.inf, dtype=_F64)
    best_h_buf = np.zeros(op.num_slots, dtype=np.int32)
    for prev in range(l_len):
        _viterbi_push_from_prev(vp, run, tilt, dp, bp, best_v_buf, best_h_buf, prev, lam)
    return _viterbi_backtrack(l_len, dp[l_len], bp)


# === Independent exact brute-force path enumerator oracle ===


@define(frozen=True, slots=True)
class Wall2OracleResult:
    """Exact ground-truth values obtained by enumerating every valid path on a tiny lattice."""

    log_z: float
    counts: NDArray[np.float64]
    posterior: NDArray[np.float64]
    pieces: float
    variance: float
    viterbi_score: float
    path_count: int


type _StepEdge = tuple[int, int, LabelKind, int, int, int, float]


def _oracle_logsumexp_1d(vals: NDArray[np.float64]) -> float:
    m = float(np.max(vals)) if vals.size > 0 else -math.inf
    if not math.isfinite(m):
        return m
    return m + math.log(float(np.sum(np.exp(vals - m))))


def _enumerate_lexical_transitions(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta_row: NDArray[np.float64],
    tilt_row: NDArray[np.float64],
    log_is_d_row: NDArray[np.float64],
    log_p0: NDArray[np.float64],
    nxt: int,
    code: int,
    occ: int,
    lam: float,
    out: list[_StepEdge],
) -> None:
    for u in range(op.num_lexical_units):
        ew_u = float(d.eff_w[u])
        th_u = float(theta_row[u])
        tu = float(tilt_row[u])
        if ew_u <= 0.0 or th_u <= 0.0 or not math.isfinite(tu):
            continue
        log_em = math.log(ew_u) + math.log(th_u) - tu + lam
        lo, hi = int(op.unit_slot_offsets[u]), int(op.unit_slot_offsets[u + 1])
        for q_i in range(lo, hi):
            log_dst = _oracle_logsumexp_1d(log_is_d_row + log_p0[q_i])
            if math.isfinite(log_dst):
                out.append((nxt, int(op.slot_dst[q_i]), "lexical", u, code, occ, log_dst + log_em))


def _enumerate_code_transitions(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta_row: NDArray[np.float64],
    tilt_row: NDArray[np.float64],
    log_is_d_row: NDArray[np.float64],
    log_p0: NDArray[np.float64],
    log_n_h: float,
    ctx: int,
    nxt: int,
    code: int,
    occ: int,
    lam: float,
    out: list[_StepEdge],
) -> None:
    if op.null_unit >= 0 and math.isfinite(log_n_h):
        th_n = float(theta_row[op.null_unit])
        tn = float(tilt_row[op.null_unit])
        if th_n > 0.0 and math.isfinite(tn):
            lw_n = log_n_h + math.log(th_n) - tn + lam
            out.append((nxt, ctx, "null", op.null_unit, code, occ, lw_n))
    if bool(np.isfinite(log_is_d_row).any()):
        _enumerate_lexical_transitions(
            op, d, theta_row, tilt_row, log_is_d_row, log_p0, nxt, code, occ, lam, out
        )


def _enumerate_step_transitions(
    op: CompiledReadingOperator,
    d: _DerivedWall2,
    theta: NDArray[np.float64],
    run: Wall2Run,
    pos: int,
    ctx: int,
    lam: float,
    tilt: NDArray[np.float64] | None,
    log_p0: NDArray[np.float64],
    log_t_sp: NDArray[np.float64],
) -> list[_StepEdge]:
    """Return every legal single-piece transition ``(nxt, dst, kind, uid, code, occ, log_wt)``."""
    out: list[_StepEdge] = []
    log_keep_s = math.log1p(-d.rho_escape) if d.rho_escape < 1.0 else -math.inf
    r_h = float(d.r_vec[ctx])
    log_n_h = (
        log_keep_s + math.log(r_h) if (math.isfinite(log_keep_s) and r_h > 0.0) else -math.inf
    )
    log_g_h = (
        log_keep_s + math.log1p(-r_h) if (math.isfinite(log_keep_s) and r_h < 1.0) else -math.inf
    )
    log_inv_z = -np.log(d.z_vec)
    log_is_d_row = np.full(op.num_contexts, -math.inf, dtype=_F64)
    if math.isfinite(log_g_h):
        log_is_d_row[ctx] = log_g_h + float(log_inv_z[ctx])
        if op.space_unit >= 0 and d.p_mark < 1.0:
            sil_base = log_g_h + math.log1p(-d.p_mark) + float(log_inv_z[ctx])
            sil = sil_base + log_t_sp[ctx] + log_inv_z
            log_is_d_row = np.logaddexp(log_is_d_row, sil)
    zeros_u = np.zeros(op.num_units, dtype=_F64)
    for w in range(1, min(run.max_width, run.length - pos) + 1):
        nxt = pos + w
        if w == 1 and d.rho_escape > 0.0:
            ep = float(run.escape_probs[pos])
            if ep > 0.0:
                lw_e = math.log(d.rho_escape) + math.log(ep) + lam
                out.append((nxt, ctx, "escape", -1, -1, -1, lw_e))
        code, occ = int(run.win[nxt, w]), int(run.occ[nxt, w])
        if code >= 0 and occ >= 0:
            t_row = zeros_u if tilt is None else tilt[occ]
            _enumerate_code_transitions(
                op, d, theta[code], t_row, log_is_d_row, log_p0, log_n_h,
                ctx, nxt, code, occ, lam, out,
            )
    return out


def wall2_bruteforce_oracle(
    op: CompiledReadingOperator,
    run: Wall2Run,
    total_occurrences: int,
    params: Wall2Params,
    *,
    lam: float = 0.0,
    tilt: NDArray[np.float64] | None = None,
    escape_mode: EscapeMode = "on",
) -> Wall2OracleResult:
    """Independently enumerate every valid labelled path in component log-space."""
    d = _derive_wall2(op, params, escape_mode=escape_mode)
    th = np.asarray(params.theta, dtype=_F64)
    l_len = run.length
    counts = np.zeros_like(th)
    post = np.zeros((total_occurrences, op.num_units), dtype=_F64)
    if l_len == 0:
        return Wall2OracleResult(0.0, counts, post, 0.0, 0.0, 0.0, 1)
    with np.errstate(divide="ignore"):
        log_p0 = np.where(op.p0 > 0.0, np.log(op.p0), -math.inf)
        log_t_sp = np.where(op.t_space > 0.0, np.log(op.t_space), -math.inf)
    path_lws: list[float] = []
    path_pcs: list[int] = []
    path_used: list[list[tuple[int, int, int]]] = []
    stack: list[tuple[int, int, float, int, list[tuple[int, int, int]]]] = [(0, 0, 0.0, 0, [])]

    while stack:
        pos, ctx, log_w, n_pcs, used = stack.pop()
        if pos == l_len:
            path_lws.append(log_w)
            path_pcs.append(n_pcs)
            path_used.append(used)
            continue
        for nxt, dst_c, kind, uid, code, occ, step_lw in _enumerate_step_transitions(
            op, d, th, run, pos, ctx, lam, tilt, log_p0, log_t_sp
        ):
            nxt_used = used if kind == "escape" else [*used, (code, occ, uid)]
            stack.append((nxt, dst_c, log_w + step_lw, n_pcs + 1, nxt_used))

    if not path_lws:
        return Wall2OracleResult(-math.inf, counts, post, 0.0, 0.0, -math.inf, 0)
    lw_arr = np.asarray(path_lws, dtype=_F64)
    pcs_arr = np.asarray(path_pcs, dtype=_F64)
    best_log = float(np.max(lw_arr))
    shifted = np.exp(lw_arr - best_log)
    z_shift = float(shifted.sum())
    log_z = best_log + math.log(z_shift)
    probs = shifted / z_shift
    mean_p = float(probs @ pcs_arr)
    diff = pcs_arr - mean_p
    var_p = max(0.0, float(probs @ (diff * diff)))
    for prob_p, used in zip(probs.tolist(), path_used, strict=True):
        for code, occ, uid in used:
            counts[code, uid] += prob_p
            post[occ, uid] += prob_p
    return Wall2OracleResult(
        log_z=log_z,
        counts=counts,
        posterior=post,
        pieces=mean_p,
        variance=var_p,
        viterbi_score=best_log,
        path_count=len(path_lws),
    )
