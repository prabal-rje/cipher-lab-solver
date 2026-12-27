"""Samples drawn from the solver's own model, for the test that EM recovers a planted key."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from attrs import define

from cipher_methods.fast_gpu.char_trie import (
    AtomicEscapeModel,
    CompiledReadingOperator,
    EscapeMode,
)
from cipher_methods.fast_gpu.wall2_model import Wall2Params

__all__ = ["ModelMatchedControl", "generate_model_matched_control"]

_F64 = np.float64


@define(frozen=True, slots=True)
class ModelMatchedControl:
    """Exact synthetic sample drawn directly from the Wall 2 stochastic kernel."""

    passages: tuple[str, ...]
    token_streams: tuple[tuple[tuple[str, str], ...], ...]
    planted_params: Wall2Params
    codes: tuple[str, ...]


def _sample_one_lexical_unit(
    op: CompiledReadingOperator,
    params: Wall2Params,
    ctx: int,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Sample ``(unit_id, dst_ctx)`` from ``D (eff_w * T_u)`` with silent skip marginalized."""
    w = params.unit_weights
    eff_w = w.copy()
    if op.space_unit >= 0:
        eff_w[op.space_unit] = float(params.p_mark)
    m_mass = (
        float(w[op.is_multi_unit] @ op.a_unit[op.is_multi_unit, ctx])
        if op.is_multi_unit.any()
        else 0.0
    )
    z_h = 1.0 + m_mass
    # Check silent boundary first (probability (1 - p_mark) * T_space[ctx, :].sum() / Z_h)
    cur_ctx = ctx
    if op.space_unit >= 0 and params.p_mark < 1.0:
        sp_row = op.t_space[ctx]
        p_silent = (1.0 - float(params.p_mark)) * float(sp_row.sum()) / z_h
        if float(rng.random()) < p_silent:
            sp_probs = sp_row / float(sp_row.sum())
            cur_ctx = int(rng.choice(op.num_contexts, p=sp_probs))
            z_h = 1.0 + (
                float(w[op.is_multi_unit] @ op.a_unit[op.is_multi_unit, cur_ctx])
                if op.is_multi_unit.any()
                else 0.0
            )
    slot_weights = eff_w[op.slot_unit] * op.p0[:, cur_ctx]
    tot = float(slot_weights.sum())
    if tot <= 0.0:
        raise RuntimeError(f"Zero lexical departure mass from context {cur_ctx}")
    q_idx = int(rng.choice(op.num_slots, p=slot_weights / tot))
    return int(op.slot_unit[q_idx]), int(op.slot_dst[q_idx])


def _sample_one_model_matched_run(
    op: CompiledReadingOperator,
    params: Wall2Params,
    codes: Sequence[str],
    escape_model: AtomicEscapeModel,
    target_pieces: int,
    rng: np.random.Generator,
    escape_mode: EscapeMode,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    s_rate = float(params.rho_escape) if escape_mode == "on" else 0.0
    esc_glyphs = [*sorted(escape_model.probs.keys()), escape_model.oov_glyph]
    esc_p = np.array(
        [*(escape_model.probs[g] for g in esc_glyphs[:-1]), escape_model.oov_prob], dtype=_F64
    )
    esc_p /= float(esc_p.sum())
    ctx = 0
    chunks: list[str] = []
    trace: list[tuple[str, str]] = []
    for _ in range(target_pieces):
        u_draw = float(rng.random())
        if u_draw < s_rate:
            g = esc_glyphs[int(rng.choice(len(esc_glyphs), p=esc_p))]
            chunks.append(g)
            trace.append((g, "#"))
            continue
        is_sp = bool(op.ctx_ends_with_space[ctx])
        r_h = (
            float(params.rho_null_space if is_sp else params.rho_null_mid)
            if op.null_unit >= 0
            else 0.0
        )
        if op.null_unit >= 0 and float(rng.random()) < r_h:
            th_n = params.theta[:, op.null_unit]
            cid = int(rng.choice(len(codes), p=th_n / float(th_n.sum())))
            chunks.append(codes[cid])
            trace.append((codes[cid], ""))
            continue
        uid, nxt_ctx = _sample_one_lexical_unit(op, params, ctx, rng)
        th_u = params.theta[:, uid]
        cid = int(rng.choice(len(codes), p=th_u / float(th_u.sum())))
        chunks.append(codes[cid])
        trace.append((codes[cid], op.units[uid]))
        ctx = nxt_ctx
    return "".join(chunks), tuple(trace)


def generate_model_matched_control(
    op: CompiledReadingOperator,
    params: Wall2Params,
    codes: Sequence[str],
    escape_model: AtomicEscapeModel,
    run_piece_counts: Sequence[int],
    rng: np.random.Generator,
    *,
    escape_mode: EscapeMode = "on",
) -> ModelMatchedControl:
    """Sample exact model-matched passages directly from ``K_e`` for recovery verification.

    Examples:
        >>> from cipher_methods.fast_gpu.char_trie import (
        ...     build_char_trie_lm, compile_reading_operator,
        ... )
        >>> lm = build_char_trie_lm(["aba", "bab"] * 8, order=2, max_contexts=16)
        >>> op = compile_reading_operator(lm, ["a", "b"], allow_nulls=True)
        >>> esc = build_atomic_escape_model(["0101"])
        >>> ctl = generate_model_matched_control(
        ...     op, Wall2Params.uniform(op, 2), ["0", "1"], esc, [8, 8], np.random.default_rng(0)
        ... )
        >>> len(ctl.passages) == 2 and all(len(p) == 8 for p in ctl.passages)
        True
    """
    passages: list[str] = []
    streams: list[tuple[tuple[str, str], ...]] = []
    for n_pcs in run_piece_counts:
        text, trace = _sample_one_model_matched_run(
            op, params, codes, escape_model, int(n_pcs), rng, escape_mode
        )
        passages.append(text)
        streams.append(trace)
    return ModelMatchedControl(
        passages=tuple(passages),
        token_streams=tuple(streams),
        planted_params=params,
        codes=tuple(codes),
    )
