"""Independent pure-Python/NumPy/PyTorch reference checks for ``cipher_methods.fast_gpu``.

Provides self-contained mathematical oracles independent of the production C++/CUDA kernels
and production KKT/Viterbi helpers, used by both ``cipher-lab qualify`` and the test suite.

File map:
- Numeric helpers: finite-safe scalar/array/tensor discrepancy reducers.
- PR1 reference: ``occurrence_groups`` and ``project_tilt_reference``.
- N-gram reference: ``independent_backoff_matrix``, ``BruteforceNgramResult``,
  and ``bruteforce_ngram_exact``.
- KKT references: ``kkt_gap_reference`` and ``null_kkt_gap_reference``.
- End-to-end qualification: ``QualificationReport`` and ``qualify_ngram``.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
import torch
from attrs import define
from numpy.typing import NDArray
from torch import Tensor

from ._native import launch
from .engine import (
    Device,
    FastPrepared,
    NoExplanation,
    _csr_i64,  # pyright: ignore[reportPrivateUsage]
    e_step,
    kkt_gap,
    null_kkt_gap,
    pr1_step,
    prepare_ngram,
    scalar_probe,
)
from .hills import generate_starts
from .ngram import BoundaryMode, NgramLM, build_ngram_lm, viterbi_decode_ngram
from .optimizer import FastFitConfig, fit_cohort
from .sdk import build_runs

_F64 = torch.float64
_DEFAULT_UNKNOWN_LOG_PROB = math.log(1e-6)
type _PathStep = tuple[int, int, int]
type _DecodedSpan = tuple[str, str]


# === Numeric helpers ===


def _finite_max(values: Sequence[float]) -> float:
    if not values or not all(math.isfinite(v) for v in values):
        return math.nan
    return max(values)


def _abs_diff_scalar(actual: float, expected: float) -> float:
    if not (math.isfinite(actual) and math.isfinite(expected)):
        return math.nan
    return abs(actual - expected)


def _abs_diff_array(actual: NDArray[np.float64], expected: NDArray[np.float64]) -> float:
    if actual.shape != expected.shape:
        return math.nan
    if not (bool(np.all(np.isfinite(actual))) and bool(np.all(np.isfinite(expected)))):
        return math.nan
    if actual.size == 0:
        return 0.0
    return float(np.max(np.abs(actual - expected)))


def _abs_diff_tensor(actual: Tensor, expected: Tensor) -> float:
    if actual.shape != expected.shape:
        return math.nan
    if not (
        bool(torch.isfinite(actual).all().item()) and bool(torch.isfinite(expected).all().item())
    ):
        return math.nan
    if actual.numel() == 0:
        return 0.0
    return float((actual - expected).abs().amax().item())


# === PR1 reference ===


def occurrence_groups(raw: NDArray[np.int64], device: torch.device) -> tuple[Tensor, ...]:
    """Group occurrence positions by code multiplicity for independent PR1 checks.

    Args:
        raw: Code ID of each occurrence. Negative IDs mark unavailable spans.
        device: Torch device for the returned index tensors.

    Returns:
        Tuple of rectangular index tensors, one per distinct code multiplicity.

    Examples:
        >>> arr = np.array([0, -1, 0], dtype=np.int64)
        >>> occurrence_groups(arr, torch.device("cpu"))[0].tolist()
        [[0, 2]]
    """
    by_code: dict[int, list[int]] = defaultdict(list)
    for idx, code in enumerate(raw.tolist()):
        if int(code) >= 0:
            by_code[int(code)].append(idx)
    by_size: dict[int, list[list[int]]] = defaultdict(list)
    for members in by_code.values():
        by_size[len(members)].append(members)
    return tuple(torch.tensor(group, device=device) for group in by_size.values())


def project_tilt_reference(
    multiplicities: tuple[Tensor, ...],
    penalty: Tensor,
    posterior: Tensor,
    sigma: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute the independent PR1 damped step plus max and summed dual gaps.

    Args:
        multiplicities: Index groups returned by ``occurrence_groups``.
        penalty: Current occurrence tilts shaped ``(B, O, U)``.
        posterior: Current occurrence marginals shaped ``(B, O, U)``.
        sigma: Per-code-unit dual budget (typically ``log(2)``).

    Returns:
        Tuple ``(next_tilt, dual_gap_max, dual_gap_sum)``.

    Examples:
        >>> g = occurrence_groups(np.array([0, 0], dtype=np.int64), torch.device("cpu"))
        >>> z = torch.zeros((1, 2, 1), dtype=torch.float64)
        >>> nxt, gmax, gsum = project_tilt_reference(g, z, z + 0.5, 1.0)
        >>> nxt.flatten().tolist(), float(gmax.item()), float(gsum.item())
        ([0.25, 0.25], 0.5, 0.5)
    """
    output = torch.zeros_like(penalty)
    gap_max = penalty.new_zeros(len(penalty))
    gap_sum = penalty.new_zeros(len(penalty))
    for indices in multiplicities:
        p = posterior[:, indices]
        old = penalty[:, indices]
        positive = p > 0
        logits = torch.logit(p.clamp(1e-300, 1.0 - 1e-15)) + old
        ranked = logits.masked_fill(~positive, -torch.inf).sort(dim=2, descending=True).values
        ranks = torch.arange(1, indices.shape[1] + 1, device=posterior.device, dtype=_F64)[
            None, None, :, None
        ]
        levels = (ranked.masked_fill(~ranked.isfinite(), 0).cumsum(2) - sigma) / ranks
        k = (ranked > levels).sum(2, keepdim=True).clamp_min(1) - 1
        projected = (logits - levels.gather(2, k)).clamp_min(0).masked_fill(~positive, 0)
        output[:, indices] = (old + projected) * 0.5
        imbalance = sigma * p.amax(2) - (old * p).sum(2)
        gap_max = torch.maximum(gap_max, imbalance.amax((1, 2)))
        gap_sum = gap_sum + imbalance.clamp_min(0.0).sum((1, 2))
    return output, gap_max, gap_sum


def project_tilt_weighted_reference(
    raw_codes: NDArray[np.int64],
    penalty: Tensor,
    posterior: Tensor,
    code_sigma: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Independent per-code-budget PR1 reference oracle matching ``fast_pr1_project``.

    Args:
        raw_codes: Length-``O`` int64 array mapping each occurrence to its code ID.
        penalty: Current occurrence tilts ``(B, O, U)``.
        posterior: Current occurrence marginals ``(B, O, U)``.
        code_sigma: Nonnegative per-code dual budgets ``(S,)``.

    Returns:
        Tuple ``(next_tilt, dual_gap_max, dual_gap_sum)``.
    """
    dev = penalty.device
    output = torch.zeros_like(penalty)
    gap_max = penalty.new_zeros(len(penalty))
    gap_sum = penalty.new_zeros(len(penalty))
    by_code: dict[int, list[int]] = defaultdict(list)
    for idx, cid in enumerate(raw_codes.tolist()):
        if int(cid) >= 0:
            by_code[int(cid)].append(idx)
    for cid, members in by_code.items():
        sig = float(code_sigma[cid].item())
        idx_t = torch.tensor([members], device=dev)
        nxt, gmax, gsum = project_tilt_reference((idx_t,), penalty, posterior, sig)
        output[:, idx_t] = nxt[:, idx_t]
        gap_max = torch.maximum(gap_max, gmax)
        gap_sum = gap_sum + gsum
    return output, gap_max, gap_sum


# === N-gram reference ===


def _null_override_params(lm: NgramLM, null_prob: float | None) -> tuple[float, float] | None:
    if null_prob is None:
        return None
    if not (math.isfinite(null_prob) and 0.0 <= null_prob < 1.0):
        raise ValueError(f"null_prob must lie in [0.0, 1.0) (got {null_prob!r})")
    if lm.null_prior <= 0.0:
        if null_prob > 0.0:
            raise ValueError("null_prob > 0 requires an NgramLM built with null_prior > 0")
        return None
    if null_prob == lm.null_prior:
        return None
    return float(null_prob), (1.0 - float(null_prob)) / (1.0 - lm.null_prior)


def _state_has_null_edge(lm: NgramLM, state: int, null_uid: int) -> bool:
    start = int(lm.out_edge_offsets[state])
    end = int(lm.out_edge_offsets[state + 1])
    return any(
        int(lm.state_last_unit[int(lm.out_dst[edge])]) == null_uid for edge in range(start, end)
    )


def _compute_backoff_row(
    state: int,
    lm: NgramLM,
    override: tuple[float, float] | None,
    null_uid: int,
    cache: dict[int, NDArray[np.float64]],
) -> NDArray[np.float64]:
    hit = cache.get(state)
    if hit is not None:
        return hit
    vec = np.zeros(lm.num_states, dtype=np.float64)
    has_null_choice = override is not None and _state_has_null_edge(lm, state, null_uid)
    start = int(lm.out_edge_offsets[state])
    end = int(lm.out_edge_offsets[state + 1])
    for edge in range(start, end):
        dst = int(lm.out_dst[edge])
        prob = float(lm.out_prob[edge])
        if has_null_choice and override is not None:
            is_null_dst = int(lm.state_last_unit[dst]) == null_uid
            prob = override[0] if is_null_dst else prob * override[1]
        vec[dst] += prob
    bp = int(lm.bo_parent[state])
    bw = float(lm.bo_weight[state])
    if bp >= 0 and bw > 0.0:
        if has_null_choice and override is not None:
            bw = 1.0 - override[0]
        vec += bw * _compute_backoff_row(bp, lm, override, null_uid, cache)
    cache[state] = vec
    return vec


def independent_backoff_matrix(
    lm: NgramLM, *, null_prob: float | None = None
) -> NDArray[np.float64]:
    """Build the full dense transition matrix recursively without production LM helpers.

    Rescales transitions only at null-choice states so every row remains stochastic when
    ``null_prob`` overrides ``lm.null_prior``.

    Args:
        lm: Trained ``NgramLM`` automaton.
        null_prob: Optional per-start null probability overriding ``lm.null_prior``.

    Returns:
        Dense FP64 transition matrix of shape ``(M, M)``.

    Examples:
        >>> lm = build_ngram_lm([("a", "b", "a")] * 4, ["a", "b"], order=2, null_prior=0.1)
        >>> mat = independent_backoff_matrix(lm, null_prob=0.35)
        >>> bool(np.allclose(mat.sum(axis=1), 1.0))
        True
    """
    override = _null_override_params(lm, null_prob)
    null_uid = lm.num_units - 1
    cache: dict[int, NDArray[np.float64]] = {}
    return np.vstack(
        [_compute_backoff_row(c, lm, override, null_uid, cache) for c in range(lm.num_states)]
    )


@define(frozen=True, slots=True)
class BruteforceNgramResult:
    """Exact exhaustive path-enumeration moments and Viterbi optimum for one run."""

    log_z: float
    pieces: float
    variance: float
    counts: NDArray[np.float64]
    posterior: NDArray[np.float64]
    gradient: NDArray[np.float64]
    best_score: float
    best_path: tuple[_PathStep, ...]


@define(slots=True)
class _BruteforceContext:
    length: int
    max_w: int
    occ_map: dict[tuple[int, int], tuple[int, int]]
    edges_from: list[list[int]]
    state_last_unit: NDArray[np.int32]
    log_trans: NDArray[np.float64]
    th0: NDArray[np.float64]
    positive_th: NDArray[np.bool_]
    log_th: NDArray[np.float64]
    log_damp: NDArray[np.float64]
    lam0: float
    has_pos: bool
    ref_b: float
    ref_n: int
    z_scaled: float
    mean_pcs: float
    var_num: float
    cnt_scaled: NDArray[np.float64]
    post_scaled: NDArray[np.float64]
    grad_has: NDArray[np.bool_]
    grad_ref_b: NDArray[np.float64]
    grad_ref_n: NDArray[np.int64]
    grad_sum: NDArray[np.float64]
    best_path: tuple[_PathStep, ...]


def _occ_lookup(
    win0: NDArray[np.int64], occ0: NDArray[np.int64], length: int
) -> dict[tuple[int, int], tuple[int, int]]:
    max_w = int(occ0.shape[1]) - 1
    return {
        (p - w, p): (int(win0[p, w]), int(occ0[p, w]))
        for p in range(1, length + 1)
        for w in range(1, max_w + 1)
        if int(occ0[p, w]) >= 0
    }


def _safe_log_array(values: NDArray[np.float64]) -> NDArray[np.float64]:
    pos = values > 0.0
    safe = np.where(pos, values, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pos, np.log(safe), -math.inf)


def _record_grad_term(
    ctx: _BruteforceContext, s_i: int, u_i: int, base_lw: float, n_pcs: int
) -> None:
    if not bool(ctx.grad_has[s_i, u_i]):
        ctx.grad_has[s_i, u_i] = True
        ctx.grad_ref_b[s_i, u_i] = base_lw
        ctx.grad_ref_n[s_i, u_i] = n_pcs
        ctx.grad_sum[s_i, u_i] = 1.0
        return
    delta = (base_lw - float(ctx.grad_ref_b[s_i, u_i])) + float(
        n_pcs - int(ctx.grad_ref_n[s_i, u_i])
    ) * ctx.lam0
    if delta > 0.0:
        ctx.grad_sum[s_i, u_i] = float(ctx.grad_sum[s_i, u_i]) * math.exp(-delta) + 1.0
        ctx.grad_ref_b[s_i, u_i] = base_lw
        ctx.grad_ref_n[s_i, u_i] = n_pcs
    else:
        ctx.grad_sum[s_i, u_i] = float(ctx.grad_sum[s_i, u_i]) + math.exp(delta)


def _record_terminal(
    ctx: _BruteforceContext,
    base_lw: float,
    zero_step: _PathStep | None,
    used: list[_PathStep],
) -> None:
    if zero_step is not None:
        _record_grad_term(ctx, zero_step[0], zero_step[2], base_lw, len(used) + 1)
        return
    n_pcs = len(used)
    if not ctx.has_pos:
        ctx.has_pos = True
        ctx.ref_b = base_lw
        ctx.ref_n = n_pcs
        ctx.z_scaled = 1.0
        ctx.mean_pcs = float(n_pcs)
        ctx.var_num = 0.0
        ctx.best_path = tuple(used)
        weight = 1.0
    else:
        delta = (base_lw - ctx.ref_b) + float(n_pcs - ctx.ref_n) * ctx.lam0
        if delta > 0.0:
            shrink = math.exp(-delta)
            ctx.z_scaled *= shrink
            ctx.var_num *= shrink
            ctx.cnt_scaled *= shrink
            ctx.post_scaled *= shrink
            ctx.ref_b = base_lw
            ctx.ref_n = n_pcs
            ctx.best_path = tuple(used)
            weight = 1.0
        else:
            weight = math.exp(delta)
        old_z = ctx.z_scaled
        new_z = old_z + weight
        diff = float(n_pcs) - ctx.mean_pcs
        ctx.mean_pcs += (weight / new_z) * diff
        ctx.var_num += (old_z / new_z) * weight * (diff * diff)
        ctx.z_scaled = new_z
    for s_i, o_i, u_i in used:
        ctx.cnt_scaled[s_i, u_i] += weight
        ctx.post_scaled[o_i, u_i] += weight
        _record_grad_term(ctx, s_i, u_i, base_lw - float(ctx.log_th[s_i, u_i]), n_pcs)


def _expand_span(
    ctx: _BruteforceContext,
    next_pos: int,
    state: int,
    s_i: int,
    o_i: int,
    base_lw: float,
    zero_step: _PathStep | None,
    used: list[_PathStep],
) -> None:
    for dst in ctx.edges_from[state]:
        u_i = int(ctx.state_last_unit[dst])
        ld = float(ctx.log_damp[o_i, u_i])
        if not math.isfinite(ld):
            continue
        step_t = float(ctx.log_trans[state, dst]) + ld
        if bool(ctx.positive_th[s_i, u_i]):
            used.append((s_i, o_i, u_i))
            _dfs_paths(
                ctx,
                next_pos,
                dst,
                base_lw + step_t + float(ctx.log_th[s_i, u_i]),
                zero_step,
                used,
            )
            used.pop()
        elif zero_step is None:
            _dfs_paths(ctx, next_pos, dst, base_lw + step_t, (s_i, o_i, u_i), used)


def _dfs_paths(
    ctx: _BruteforceContext,
    pos: int,
    state: int,
    base_lw: float,
    zero_step: _PathStep | None,
    used: list[_PathStep],
) -> None:
    if pos == ctx.length:
        _record_terminal(ctx, base_lw, zero_step, used)
        return
    limit = min(ctx.max_w, ctx.length - pos)
    for w in range(1, limit + 1):
        pair = ctx.occ_map.get((pos, pos + w))
        if pair is None:
            continue
        _expand_span(ctx, pos + w, state, pair[0], pair[1], base_lw, zero_step, used)


def _summarize_bruteforce(ctx: _BruteforceContext) -> BruteforceNgramResult:
    if not ctx.has_pos:
        raise NoExplanation("No positive-probability path covers the lattice")
    log_z_scaled = math.log(ctx.z_scaled)
    best_score = ctx.ref_b + float(ctx.ref_n) * ctx.lam0
    log_z = (ctx.ref_b + log_z_scaled) + float(ctx.ref_n) * ctx.lam0
    counts = ctx.cnt_scaled / ctx.z_scaled
    posterior = ctx.post_scaled / ctx.z_scaled
    gradient = np.zeros_like(ctx.th0)
    for gs, gu in zip(*np.nonzero(ctx.grad_has), strict=True):
        delta_g = (float(ctx.grad_ref_b[gs, gu]) - ctx.ref_b) + float(
            int(ctx.grad_ref_n[gs, gu]) - ctx.ref_n
        ) * ctx.lam0
        log_grad = delta_g + (math.log(float(ctx.grad_sum[gs, gu])) - log_z_scaled)
        try:
            gradient[gs, gu] = math.exp(log_grad)
        except OverflowError:
            gradient[gs, gu] = math.inf
    return BruteforceNgramResult(
        log_z=log_z,
        pieces=ctx.mean_pcs,
        variance=max(0.0, ctx.var_num / ctx.z_scaled),
        counts=counts,
        posterior=posterior,
        gradient=gradient,
        best_score=best_score,
        best_path=ctx.best_path,
    )


def bruteforce_ngram_exact(
    length: int,
    lm: NgramLM,
    prep: FastPrepared,
    th0: NDArray[np.float64],
    damp0: NDArray[np.float64],
    lam0: float,
    *,
    null_prob: float | None = None,
) -> BruteforceNgramResult:
    """Enumerate every valid segmentation and state path in streaming shifted log domain.

    Args:
        length: Number of tokens/glyphs in run 0 of ``prep``.
        lm: Trained ``NgramLM``.
        prep: Prepared single-run ``FastPrepared`` on CPU.
        th0: Channel matrix ``(S, U)``.
        damp0: Positive PR1 damping factors ``exp(-tilt)`` shaped ``(O, U)``.
        lam0: Length multiplier.
        null_prob: Optional per-start null transition probability.

    Returns:
        Exact moments, marginals, gradients (including at zero emissions), and Viterbi path.

    Examples:
        >>> lm = build_ngram_lm([("a", "b", "a")] * 4, ["a", "b"], order=2)
        >>> runs = build_runs(["xy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
        >>> p = prepare_ngram(lm, runs, 2, device="cpu")
        >>> th = np.array([[0.7, 0.3], [0.3, 0.7]], dtype=np.float64)
        >>> bf = bruteforce_ngram_exact(2, lm, p, th, np.ones((2, 2)), 0.0)
        >>> math.isfinite(bf.log_z) and abs(bf.pieces - 2.0) < 1e-12
        True
    """
    trans = independent_backoff_matrix(lm, null_prob=null_prob)
    win0 = prep.arrays.windows.detach().cpu().numpy()
    occ0 = prep.arrays.occurrence.detach().cpu().numpy()
    ctx = _BruteforceContext(
        length=length,
        max_w=int(occ0.shape[1]) - 1,
        occ_map=_occ_lookup(win0, occ0, length),
        edges_from=[np.flatnonzero(trans[s] > 0.0).tolist() for s in range(lm.num_states)],
        state_last_unit=lm.state_last_unit,
        log_trans=_safe_log_array(trans),
        th0=th0,
        positive_th=th0 > 0.0,
        log_th=_safe_log_array(th0),
        log_damp=_safe_log_array(damp0),
        lam0=float(lam0),
        has_pos=False,
        ref_b=-math.inf,
        ref_n=0,
        z_scaled=0.0,
        mean_pcs=0.0,
        var_num=0.0,
        cnt_scaled=np.zeros_like(th0),
        post_scaled=np.zeros_like(damp0),
        grad_has=np.zeros(th0.shape, dtype=np.bool_),
        grad_ref_b=np.full(th0.shape, -math.inf, dtype=np.float64),
        grad_ref_n=np.zeros(th0.shape, dtype=np.int64),
        grad_sum=np.zeros(th0.shape, dtype=np.float64),
        best_path=(),
    )
    _dfs_paths(ctx, 0, 0, 0.0, None, [])
    return _summarize_bruteforce(ctx)


# === Independent Viterbi oracle ===


@define(slots=True)
class _ViterbiSearchState:
    length: int
    spans: dict[int, list[tuple[int, str]]]
    edges_from: list[list[int]]
    log_trans: NDArray[np.float64]
    state_last_unit: NDArray[np.int32]
    units: tuple[str, ...]
    code_ids: dict[str, int]
    log_th: NDArray[np.float64]
    unknown_log_prob: float
    best_score: float
    second_score: float
    best_path: tuple[_DecodedSpan, ...]


def _viterbi_spans_by_pos(
    passage: str,
    code_ids: dict[str, int],
    max_code_length: int,
    boundaries: BoundaryMode,
) -> tuple[int, dict[int, list[tuple[int, str]]]]:
    if boundaries == "codes":
        toks = passage.split()
        return len(toks), {i: [(i + 1, tok)] for i, tok in enumerate(toks)}
    words = passage.split() if boundaries == "words" else [passage]
    flat = "".join(words)
    word_of: list[int] = []
    for wi, word in enumerate(words):
        word_of.extend([wi] * len(word))
    spans: dict[int, list[tuple[int, str]]] = {}
    n = len(flat)
    for pos in range(n):
        row: list[tuple[int, str]] = []
        for w in range(1, min(max_code_length, n - pos) + 1):
            if word_of[pos + w - 1] != word_of[pos]:
                break
            code = flat[pos : pos + w]
            if w == 1 or code in code_ids:
                row.append((pos + w, code))
        spans[pos] = row
    return n, spans


def _viterbi_dfs(
    ctx: _ViterbiSearchState,
    pos: int,
    state: int,
    score: float,
    path: list[_DecodedSpan],
) -> None:
    if pos == ctx.length:
        if score > ctx.best_score:
            ctx.second_score = ctx.best_score
            ctx.best_score = score
            ctx.best_path = tuple(path)
        elif score > ctx.second_score:
            ctx.second_score = score
        return
    for next_pos, code in ctx.spans[pos]:
        cid = ctx.code_ids.get(code)
        for dst in ctx.edges_from[state]:
            u_i = int(ctx.state_last_unit[dst])
            if u_i < 0:
                continue
            em = ctx.unknown_log_prob if cid is None else float(ctx.log_th[cid, u_i])
            if not math.isfinite(em):
                continue
            nxt_score = score + float(ctx.log_trans[state, dst]) + em
            _viterbi_dfs(ctx, next_pos, dst, nxt_score, [*path, (code, ctx.units[u_i])])


def _bruteforce_viterbi(
    lm: NgramLM,
    passage: str,
    code_ids: dict[str, int],
    theta_su: NDArray[np.float64],
    *,
    max_code_length: int,
    boundaries: BoundaryMode,
    smoothing: float,
    null_prob: float,
    unknown_log_prob: float = _DEFAULT_UNKNOWN_LOG_PROB,
) -> tuple[float, float, tuple[_DecodedSpan, ...]]:
    trans = independent_backoff_matrix(lm, null_prob=null_prob)
    th = (
        (1.0 - smoothing) * theta_su + smoothing / float(max(1, theta_su.shape[0]))
        if smoothing > 0.0
        else theta_su
    )
    length, spans = _viterbi_spans_by_pos(passage, code_ids, max_code_length, boundaries)
    ctx = _ViterbiSearchState(
        length=length,
        spans=spans,
        edges_from=[np.flatnonzero(trans[s] > 0.0).tolist() for s in range(lm.num_states)],
        log_trans=_safe_log_array(trans),
        state_last_unit=lm.state_last_unit,
        units=lm.units,
        code_ids=code_ids,
        log_th=_safe_log_array(th),
        unknown_log_prob=unknown_log_prob,
        best_score=-math.inf,
        second_score=-math.inf,
        best_path=(),
    )
    _viterbi_dfs(ctx, 0, 0, 0.0, [])
    return ctx.best_score, ctx.second_score, ctx.best_path


def _covers_passage(
    passage: str, path: Sequence[_DecodedSpan], boundaries: BoundaryMode
) -> bool:
    if boundaries == "codes":
        return [code for code, _ in path] == passage.split()
    if boundaries == "hidden":
        return "".join(code for code, _ in path) == passage
    words = passage.split()
    if "".join(code for code, _ in path) != "".join(words):
        return False
    ends: set[int] = set()
    offset = 0
    for code, _ in path:
        offset += len(code)
        ends.add(offset)
    word_end = 0
    for word in words:
        word_end += len(word)
        if word_end not in ends:
            return False
    return True


def _check_viterbi_mode(
    lm: NgramLM,
    passage: str,
    code_ids: dict[str, int],
    theta_su: NDArray[np.float64],
    *,
    max_code_length: int,
    boundaries: BoundaryMode,
    smoothing: float,
    null_prob: float,
    device: Device,
) -> tuple[float, bool]:
    bf_best, bf_second, bf_path = _bruteforce_viterbi(
        lm,
        passage,
        code_ids,
        theta_su,
        max_code_length=max_code_length,
        boundaries=boundaries,
        smoothing=smoothing,
        null_prob=null_prob,
    )
    assert bf_best - bf_second > 1e-6, f"Tie in qualification fixture ({boundaries!r})"
    sc, paths = viterbi_decode_ngram(
        lm,
        [passage],
        code_ids,
        theta_su,
        max_code_length=max_code_length,
        boundaries=boundaries,
        smoothing=smoothing,
        null_prob=null_prob,
        device=device,
    )
    err = _abs_diff_scalar(sc, bf_best)
    ok = (
        len(paths) == 1
        and _covers_passage(passage, paths[0], boundaries)
        and paths[0] == list(bf_path)
    )
    return err, ok


# === KKT references ===


def kkt_gap_reference(theta: Tensor, gradient: Tensor, glyphs: int) -> Tensor:
    """Compute simplex KKT stationarity gap per start from first principles.

    Examples:
        >>> th = torch.tensor([[[0.5], [0.5]]], dtype=torch.float64)
        >>> g = torch.tensor([[[2.0], [2.0]]], dtype=torch.float64)
        >>> float(kkt_gap_reference(th, g, 4).item())
        0.0
    """
    max_g = gradient.amax(dim=1)
    inner = (theta * gradient).sum(dim=1)
    return ((max_g - inner) / float(max(1, glyphs))).amax(dim=1).clamp_min(0.0)


def null_kkt_gap_reference(
    null_prob: Tensor,
    null_grad: Tensor,
    glyphs: int,
    max_null_fraction: float,
) -> Tensor:
    """Compute projected box KKT stationarity gap for scalar ``null_prob`` per start.

    Examples:
        >>> np_t, ng_t = torch.tensor([0.0]), torch.tensor([-2.0])
        >>> float(null_kkt_gap_reference(np_t, ng_t, 4, 0.5).item())
        0.0
    """
    pos_step = (max_null_fraction - null_prob).clamp_min(0.0) * null_grad.clamp_min(0.0)
    neg_step = null_prob.clamp_min(0.0) * (-null_grad).clamp_min(0.0)
    return torch.maximum(pos_step, neg_step) / float(max(1, glyphs))


# === End-to-end qualification ===


@define(frozen=True, slots=True)
class QualificationReport:
    """Machine-readable pure-FP64 qualification summary for ``cipher-lab qualify``."""

    device: Device
    starts: int
    order: int
    states: int
    nulls_enabled: bool
    log_z_err: float
    pieces_err: float
    variance_err: float
    counts_err: float
    posterior_err: float
    gradient_err: float
    null_grad_fd_err: float
    pr1_tilt_err: float
    pr1_gap_err: float
    pr1_gap_sum_err: float
    kkt_err: float
    viterbi_err: float
    viterbi_paths_ok: bool
    cuda_host_err: float | None
    cuda_wave_err: float | None
    cuda_viterbi_err: float | None
    cuda_viterbi_paths_ok: bool | None
    passed: bool


def _check_ngram_bruteforce(
    device: Device,
) -> tuple[float, float, float, float, float, float, float, int]:
    seqs = [("a", "b", "a", "c", "a", "b")] * 6 + [("b", "c", "a", "b", "c")] * 4
    lm = build_ngram_lm(seqs, ["a", "b", "c"], order=6, max_states=128, null_prior=0.1)
    text = "xyzy"
    codes = sorted({text[i : i + w] for w in range(1, 3) for i in range(len(text) - w + 1)})
    code_map = {c: i for i, c in enumerate(codes)}
    runs = build_runs([text], code_map, max_code_length=2, boundaries="hidden")
    prep = prepare_ngram(lm, runs, len(codes), device=device)
    prep_cpu = prepare_ngram(lm, runs, len(codes), device="cpu")
    th = generate_starts(len(codes), len(lm.units), 2, seed=17, kind="dirichlet", spread=1.0)
    th[1, 0, 0] = 0.0
    th[1, :, 0] /= th[1, :, 0].sum()
    tilt = torch.linspace(0.0, 0.35, steps=2 * prep.occurrences * len(lm.units), dtype=_F64)
    tilt = tilt.reshape(2, prep.occurrences, len(lm.units))
    lam = torch.tensor([-0.25, 0.30], dtype=_F64)
    p_null = torch.tensor([0.0, 0.35], dtype=_F64)

    th_d, tilt_d = th.to(prep.device), tilt.to(prep.device)
    lam_d, p_d = lam.to(prep.device), p_null.to(prep.device)
    ev = e_step(prep, th_d, lam_d, tilt=tilt_d, want_grad=True, want_post=True, null_prob=p_d)
    sp = scalar_probe(prep, th_d, lam_d, tilt=tilt_d, null_prob=p_d)
    assert ev.gradient is not None and ev.posterior is not None and ev.null_gradient is not None

    lz_vals: list[float] = []
    pc_vals: list[float] = []
    vr_vals: list[float] = []
    ct_vals: list[float] = []
    ps_vals: list[float] = []
    gr_vals: list[float] = []
    for b in range(2):
        bf = bruteforce_ngram_exact(
            len(text),
            lm,
            prep_cpu,
            th[b].numpy(),
            np.exp(-tilt[b].numpy()),
            float(lam[b].item()),
            null_prob=float(p_null[b].item()),
        )
        lz_vals.append(_abs_diff_scalar(float(ev.log_z[0, b].item()), bf.log_z))
        lz_vals.append(_abs_diff_scalar(float(sp.log_z[0, b].item()), bf.log_z))
        pc_vals.append(_abs_diff_scalar(float(ev.pieces[0, b].item()), bf.pieces))
        pc_vals.append(_abs_diff_scalar(float(sp.pieces[0, b].item()), bf.pieces))
        vr_vals.append(_abs_diff_scalar(float(sp.variance[0, b].item()), bf.variance))
        ct_vals.append(_abs_diff_array(ev.counts[b].cpu().numpy(), bf.counts))
        ps_vals.append(_abs_diff_array(ev.posterior[b].cpu().numpy(), bf.posterior))
        gr_vals.append(_abs_diff_array(ev.gradient[b].cpu().numpy(), bf.gradient))

    eps = 1e-7
    sp_p = scalar_probe(prep, th_d, lam_d, tilt=tilt_d, null_prob=p_d + eps)
    p_minus = torch.tensor([0.0, 0.35 - eps], dtype=_F64, device=prep.device)
    sp_m = scalar_probe(prep, th_d, lam_d, tilt=tilt_d, null_prob=p_minus)
    fd_zero = float((sp_p.log_z[0, 0] - sp.log_z[0, 0]).item()) / eps
    fd_mid = float((sp_p.log_z[0, 1] - sp_m.log_z[0, 1]).item()) / (2.0 * eps)
    ng_e = _finite_max(
        [
            _abs_diff_scalar(float(ev.null_gradient[0, 0].item()), fd_zero),
            _abs_diff_scalar(float(ev.null_gradient[0, 1].item()), fd_mid),
        ]
    )
    return (
        _finite_max(lz_vals),
        _finite_max(pc_vals),
        _finite_max(vr_vals),
        _finite_max(ct_vals),
        _finite_max(ps_vals),
        _finite_max(gr_vals),
        ng_e,
        lm.num_states,
    )


def _check_pr1_reference(device: Device) -> tuple[float, float, float]:
    dev = torch.device(device)
    rng = np.random.default_rng(2026)
    codes = np.concatenate(
        [
            np.zeros(250, dtype=np.int64),
            np.ones(1, dtype=np.int64),
            np.full(19, 2, dtype=np.int64),
            np.full(32, 3, dtype=np.int64),
            np.full(33, 4, dtype=np.int64),
            np.full(64, 5, dtype=np.int64),
        ]
    )
    occ = len(codes)
    groups = occurrence_groups(codes, dev)
    post = torch.tensor(rng.uniform(0.0, 1.0, (2, occ, 4)), dtype=_F64, device=dev)
    post[:, :30, 0] = 0.0
    post[:, 30:55, 1] = 0.42
    post[:, :, 2] = 0.0
    tilt = torch.tensor(rng.uniform(0.0, 2.0, (2, occ, 4)), dtype=_F64, device=dev)
    code_off, code_occs = _csr_i64(codes, 7, dev)  # code 6 is intentionally empty

    tilt_errs: list[float] = []
    gap_errs: list[float] = []
    sum_errs: list[float] = []
    empty_cs = torch.empty(1, dtype=_F64, device=dev)
    for sigma in (0.0, math.log(4.0), 5.0):
        ref_t, ref_g, ref_s = project_tilt_reference(groups, tilt, post, sigma)
        out_t = torch.empty_like(tilt)
        imb = torch.empty((2, 7 * 4), dtype=_F64, device=dev)
        launch(
            dev,
            "fast_pr1_project",
            2 * 7 * 4,
            256,
            0,
            {
                "total_items": 2 * 7 * 4,
                "B": 2,
                "S": 7,
                "U": 4,
                "O": occ,
                "sigma": sigma,
                "use_code_sigma": 0,
                "code_sigma": empty_cs,
                "pr1_mode": 0,
                "null_unit": -1,
                "theta": empty_cs,
                "null_prob_arr": empty_cs,
                "code_offsets": code_off,
                "code_occurrences": code_occs,
                "tilt_in": tilt,
                "posterior": post,
                "tilt_out": out_t,
                "code_imbalance": imb,
            },
            elementwise=True,
        )
        fast_g = imb.amax(dim=1).clamp_min(0.0)
        fast_s = imb.clamp_min(0.0).sum(dim=1)
        tilt_errs.append(_abs_diff_tensor(out_t, ref_t))
        gap_errs.append(_abs_diff_tensor(fast_g, ref_g))
        sum_errs.append(_abs_diff_tensor(fast_s, ref_s))
    # Also qualify heterogeneous per-code MDL budgets across all three kernel branches.
    code_sig = torch.tensor([0.0, 2.5, 4.1, 6.2, 8.7, 11.4, 3.0], dtype=_F64, device=dev)
    ref_wt, ref_wg, ref_ws = project_tilt_weighted_reference(codes, tilt, post, code_sig)
    out_wt = torch.empty_like(tilt)
    imb_w = torch.empty((2, 7 * 4), dtype=_F64, device=dev)
    launch(
        dev,
        "fast_pr1_project",
        2 * 7 * 4,
        256,
        0,
        {
            "total_items": 2 * 7 * 4,
            "B": 2,
            "S": 7,
            "U": 4,
            "O": occ,
            "sigma": 0.0,
            "use_code_sigma": 1,
            "code_sigma": code_sig,
            "pr1_mode": 0,
            "null_unit": -1,
            "theta": empty_cs,
            "null_prob_arr": empty_cs,
            "code_offsets": code_off,
            "code_occurrences": code_occs,
            "tilt_in": tilt,
            "posterior": post,
            "tilt_out": out_wt,
            "code_imbalance": imb_w,
        },
        elementwise=True,
    )
    tilt_errs.append(_abs_diff_tensor(out_wt, ref_wt))
    gap_errs.append(_abs_diff_tensor(imb_w.amax(dim=1).clamp_min(0.0), ref_wg))
    sum_errs.append(_abs_diff_tensor(imb_w.clamp_min(0.0).sum(dim=1), ref_ws))
    return _finite_max(tilt_errs), _finite_max(gap_errs), _finite_max(sum_errs)


def _check_kkt_and_viterbi(device: Device) -> tuple[float, float, bool]:
    dev = torch.device(device)
    th = torch.tensor(
        [[[0.7, 0.2], [0.3, 0.8]], [[0.0, 1.0], [1.0, 0.0]]], dtype=_F64, device=dev
    )
    gr = torch.tensor(
        [[[4.0, 1.5], [2.5, 3.0]], [[6.0, 0.5], [1.0, 2.0]]], dtype=_F64, device=dev
    )
    np_vec = torch.tensor([0.0, 0.2, 0.5], dtype=_F64, device=dev)
    ng_vec = torch.tensor([-1.5, 0.8, 2.5], dtype=_F64, device=dev)
    kkt_e = _finite_max(
        [
            _abs_diff_tensor(kkt_gap(th, gr, 10), kkt_gap_reference(th, gr, 10)),
            _abs_diff_tensor(
                null_kkt_gap(np_vec, ng_vec, 10, 0.5),
                null_kkt_gap_reference(np_vec, ng_vec, 10, 0.5),
            ),
        ]
    )

    seqs = [("a", "b", "a")] * 7 + [("b", "a", "b")] * 4 + [("a", "a", "b")] * 2
    lm = build_ngram_lm(seqs, ["a", "b"], order=3, null_prior=0.05)
    cids = {"x": 0, "y": 1, "xy": 2}
    th_np = np.array(
        [[0.65, 0.21, 0.52], [0.24, 0.63, 0.29], [0.11, 0.16, 0.19]], dtype=np.float64
    )
    cases: tuple[tuple[str, BoundaryMode, float], ...] = (
        ("xyyx", "hidden", 0.0),
        ("x yyx", "words", 1e-6),
        ("x y z xy", "codes", 1e-6),
    )
    vit_errs: list[float] = []
    paths_ok = True
    for passage, mode, smooth in cases:
        err, ok = _check_viterbi_mode(
            lm,
            passage,
            cids,
            th_np,
            max_code_length=2,
            boundaries=mode,
            smoothing=smooth,
            null_prob=0.08,
            device=device,
        )
        vit_errs.append(err)
        paths_ok = paths_ok and ok
    return kkt_e, _finite_max(vit_errs), paths_ok


def _check_cuda_vs_host(starts_n: int) -> tuple[float, float, float, bool]:
    seqs = [("a", "b", "a")] * 12 + [("b", "a", "b")] * 12
    lm = build_ngram_lm(seqs, ["a", "b"], order=4, null_prior=0.05)
    text = "xyyxxyxyyxxyxyyxxy"
    cids = {"x": 0, "y": 1, "xy": 2, "yx": 3}
    runs = build_runs([text], cids, max_code_length=2, boundaries="hidden")
    prep_c = prepare_ngram(lm, runs, 4, device="cpu")
    prep_g = prepare_ngram(lm, runs, 4, device="cuda")
    b_cnt = max(4, starts_n)
    th = generate_starts(4, len(lm.units), b_cnt, seed=13, kind="dirichlet")
    lam = torch.zeros(b_cnt, dtype=_F64)
    tilt = torch.zeros((b_cnt, prep_c.occurrences, prep_c.units), dtype=_F64)
    p_n = torch.full((b_cnt,), 0.05, dtype=_F64)

    ev_c = e_step(prep_c, th, lam, tilt=tilt, want_grad=True, want_post=True, null_prob=p_n)
    ev_g = e_step(
        prep_g,
        th.cuda(),
        lam.cuda(),
        tilt=tilt.cuda(),
        want_grad=True,
        want_post=True,
        null_prob=p_n.cuda(),
    )
    sp_c = scalar_probe(prep_c, th, lam, tilt=tilt, null_prob=p_n)
    sp_g = scalar_probe(prep_g, th.cuda(), lam.cuda(), tilt=tilt.cuda(), null_prob=p_n.cuda())
    assert ev_c.posterior is not None and ev_g.posterior is not None
    pr_c = pr1_step(prep_c, tilt, ev_c.posterior)
    pr_g = pr1_step(prep_g, tilt.cuda(), ev_g.posterior)
    assert pr_c.dual_gap_sum is not None and pr_g.dual_gap_sum is not None
    host_e = _finite_max(
        [
            _abs_diff_tensor(ev_c.log_z, ev_g.log_z.cpu()),
            _abs_diff_tensor(sp_c.variance, sp_g.variance.cpu()),
            _abs_diff_tensor(pr_c.dual_gap, pr_g.dual_gap.cpu()),
            _abs_diff_tensor(pr_c.dual_gap_sum, pr_g.dual_gap_sum.cpu()),
        ]
    )

    cfg = FastFitConfig(
        mean_length=1.4,
        max_updates=10,
        mode="exact",
        regularization="pr1",
        learn_null_fraction=True,
        seed=13,
    )
    res_sub = fit_cohort(prep_g, th[:2].cuda(), cfg)
    res_all = fit_cohort(prep_g, th.cuda(), cfg)
    wave_e = _abs_diff_tensor(res_sub.theta, res_all.theta[:2])

    th_np = res_sub.theta[0].detach().cpu().numpy()
    sc_c, p_c = viterbi_decode_ngram(
        lm,
        [text],
        cids,
        th_np,
        max_code_length=2,
        boundaries="hidden",
        null_prob=0.05,
        device="cpu",
    )
    sc_g, p_g = viterbi_decode_ngram(
        lm,
        [text],
        cids,
        th_np,
        max_code_length=2,
        boundaries="hidden",
        null_prob=0.05,
        device="cuda",
    )
    vit_g_e = _abs_diff_scalar(sc_c, sc_g)
    vit_g_ok = len(p_g) == 1 and _covers_passage(text, p_g[0], "hidden") and p_c == p_g
    return host_e, wave_e, vit_g_e, vit_g_ok


def qualify_ngram(
    device: Device = "cpu",
    *,
    starts: int = 4,
    tol: float = 1e-10,
) -> QualificationReport:
    """Run independent pure-FP64 mathematical qualification on CPU or CUDA.

    Args:
        device: Target backend (``"cpu"`` host emulation or ``"cuda"``).
        starts: Start count exercised in CUDA wave checks (positive integer).
        tol: Strict FP64 error ceiling for exact identities.

    Returns:
        Frozen ``QualificationReport`` with per-check max absolute errors and overall ``passed``.

    Examples:
        >>> rep = qualify_ngram("cpu", starts=2)
        >>> rep.passed and rep.viterbi_paths_ok and rep.cuda_host_err is None
        True
    """
    if starts < 1:
        raise ValueError("starts must be positive")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError(f"tol must be finite and positive (got {tol!r})")
    lz_e, pc_e, vr_e, ct_e, ps_e, gr_e, ng_e, states = _check_ngram_bruteforce(device)
    pr1_t, pr1_g, pr1_s = _check_pr1_reference(device)
    kkt_e, vit_e, vit_ok = _check_kkt_and_viterbi(device)
    host_e: float | None = None
    wave_e: float | None = None
    vit_g_e: float | None = None
    vit_g_ok: bool | None = None
    exact_errs = [lz_e, pc_e, vr_e, ct_e, ps_e, gr_e, pr1_t, pr1_g, pr1_s, kkt_e, vit_e]
    if device == "cuda":
        host_e, wave_e, vit_g_e, vit_g_ok = _check_cuda_vs_host(starts)
        exact_errs.extend([host_e, wave_e, vit_g_e])
    worst_exact = _finite_max(exact_errs)
    paths_ok = vit_ok and (vit_g_ok is not False)
    passed = (
        math.isfinite(worst_exact)
        and worst_exact <= tol
        and math.isfinite(ng_e)
        and ng_e <= 1e-5
        and paths_ok
    )
    return QualificationReport(
        device=device,
        starts=starts,
        order=6,
        states=states,
        nulls_enabled=True,
        log_z_err=lz_e,
        pieces_err=pc_e,
        variance_err=vr_e,
        counts_err=ct_e,
        posterior_err=ps_e,
        gradient_err=gr_e,
        null_grad_fd_err=ng_e,
        pr1_tilt_err=pr1_t,
        pr1_gap_err=pr1_g,
        pr1_gap_sum_err=pr1_s,
        kkt_err=kkt_e,
        viterbi_err=vit_e,
        viterbi_paths_ok=vit_ok,
        cuda_host_err=host_e,
        cuda_wave_err=wave_e,
        cuda_viterbi_err=vit_g_e,
        cuda_viterbi_paths_ok=vit_g_ok,
        passed=passed,
    )
