"""Optional heuristic sparse-EM segmentation and joint-likelihood ICM warm-starting.

Provides an opt-in training-only warm-start key (injected as start 0 alongside random
Dirichlet starts before exact FP64 EM polishing and held-out scoring).
Coordinate updates are inspired by Iterated Conditional Modes (Besag 1986).

File map:
- Order-3 reference language table: ``build_dense_trigram_logp``.
- Two-part (whole vs. prefix+suffix) and unspaced heuristic sparse-EM segmenters:
  ``segment_spaced_sparse_em``, ``segment_unspaced_sparse_em``.
- Complete-data joint-likelihood ICM + 2-opt column swaps: ``solve_homophonic_icm``.
- End-to-end warm-start key builder: ``build_homophonic_warmstart``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from .ngram import BoundaryMode, validate_width

_F64 = torch.float64
_EPS = 1e-30
_LOG_CUTOFF = -35.0
_SMOOTH_O2 = 5.0
_SMOOTH_O3 = 8.0


def _xlogx(val: np.ndarray) -> np.ndarray:
    """Compute ``x * log(x)`` with ``0 * log(0) = 0`` in pure FP64."""
    return np.where(val > 0.0, val * np.log(np.maximum(val, _EPS)), 0.0)


def _logsumexp_pair(lhs: float, rhs: float) -> float:
    """Numerically stable two-term log-sum-exp."""
    if lhs < -1e20:
        return rhs
    if rhs < -1e20:
        return lhs
    if lhs >= rhs:
        diff = rhs - lhs
        return lhs + math.log1p(math.exp(diff)) if diff > _LOG_CUTOFF else lhs
    diff = lhs - rhs
    return rhs + math.log1p(math.exp(diff)) if diff > _LOG_CUTOFF else rhs


def build_dense_trigram_logp(
    sequences: Sequence[Sequence[str]],
    units: Sequence[str],
) -> np.ndarray:
    """Build a dense FP64 interpolated Order-3 log-probability tensor over ``units``.

    Args:
        sequences: Tokenized plaintext unit sequences from the reference corpus.
        units: Ordered plaintext unit inventory of size ``U``.

    Returns:
        FP64 array of shape ``(U, U, U)`` containing ``log P(u_t | u_{t-2}, u_{t-1})``.

    Examples:
        >>> lp = build_dense_trigram_logp([("a", "b", "a", "b")], ["a", "b"])
        >>> lp.shape
        (2, 2, 2)
    """
    num_units = len(units)
    uid = {unit: idx for idx, unit in enumerate(units)}
    flat = [uid[tok] for seq in sequences for tok in seq if tok in uid]
    if len(flat) < 3 or num_units == 0:
        return np.full(
            (max(1, num_units), max(1, num_units), max(1, num_units)),
            -math.log(max(1, num_units)),
            dtype=np.float64,
        )
    arr = np.asarray(flat, dtype=np.int32)
    c1 = np.bincount(arr, minlength=num_units).astype(np.float64) + 1.0
    p1 = c1 / c1.sum()
    c2 = np.zeros((num_units, num_units), dtype=np.float64)
    np.add.at(c2, (arr[:-1], arr[1:]), 1.0)
    p2 = (c2 + _SMOOTH_O2 * p1[None, :]) / (c2.sum(axis=1, keepdims=True) + _SMOOTH_O2)
    c3 = np.zeros((num_units, num_units, num_units), dtype=np.float64)
    np.add.at(c3, (arr[:-2], arr[1:-1], arr[2:]), 1.0)
    p3 = (c3 + _SMOOTH_O3 * p2[None, :, :]) / (c3.sum(axis=2, keepdims=True) + _SMOOTH_O3)
    return np.log(np.maximum(p3, _EPS))


def _chunk_overlong_word(word: str, max_code_length: int) -> list[str]:
    return [f"W:{word[i : i + max_code_length]}" for i in range(0, len(word), max_code_length)]


def segment_spaced_sparse_em(
    words: Sequence[str],
    *,
    max_code_length: int = 8,
    sparsity_gamma: float = 1.0,
    iters: int = 35,
) -> list[list[str]]:
    """Heuristic sparse-EM prefix+suffix / whole-word factorization of spaced tokens.

    Strictly respects ``max_code_length`` for every emitted piece.

    Args:
        words: Observed ciphertext words (without ground truth).
        max_code_length: Maximum glyphs per emitted piece (1..20).
        sparsity_gamma: Subtracted-count sparsity pruning strength.
        iters: Number of sparse-EM factorization passes.

    Returns:
        List of role-typed piece sequences (``"W:..."`` or ``["P:...", "S:..."]``) per word.

    Examples:
        >>> segs = segment_spaced_sparse_em(["abcd", "abef", "ghcd", "ghef"], iters=5)
        >>> len(segs)
        4
    """
    validate_width(max_code_length, "max_code_length")
    w_counts = Counter(w for w in words if w)
    short_words = [w for w in w_counts if len(w) <= max_code_length]
    whole_v = sorted(short_words)
    pre_c: Counter[str] = Counter()
    suf_c: Counter[str] = Counter()
    for word, cnt in w_counts.items():
        lim = len(word)
        for cut in range(1, lim):
            if cut <= max_code_length and (lim - cut) <= max_code_length:
                pre_c[word[:cut]] += cnt
                suf_c[word[cut:]] += cnt
    pre_v, suf_v = sorted(pre_c), sorted(suf_c)
    wid = {s: i for i, s in enumerate(whole_v)}
    pid = {s: i for i, s in enumerate(pre_v)}
    sid = {s: i for i, s in enumerate(suf_v)}
    uniq_w: list[str] = []
    uniq_n: list[int] = []
    w_opts: list[tuple[int | None, list[tuple[int, int]]]] = []
    for w, cnt in w_counts.items():
        pairs = [
            (pid[w[:k]], sid[w[k:]])
            for k in range(1, len(w))
            if w[:k] in pid and w[k:] in sid
        ]
        iw = wid.get(w)
        if iw is not None or pairs:
            uniq_w.append(w)
            uniq_n.append(cnt)
            w_opts.append((iw, pairs))
    if not pre_v or not suf_v:
        return [_chunk_overlong_word(w, max_code_length) for w in words if w]
    p_w = (
        np.array([w_counts[s] for s in whole_v], dtype=np.float64)
        if whole_v
        else np.ones(1, dtype=np.float64)
    )
    p_w /= p_w.sum()
    p_p = np.array([pre_c[s] for s in pre_v], dtype=np.float64)
    p_p /= p_p.sum()
    p_s = np.array([suf_c[s] for s in suf_v], dtype=np.float64)
    p_s /= p_s.sum()
    pi1, pi2 = (0.1, 0.9) if whole_v else (1e-6, 1.0 - 1e-6)
    avg_wc = float(sum(uniq_n)) / max(1, len(uniq_w))
    p_w, p_p, p_s, pi1, pi2 = _run_ps_em(
        w_opts, uniq_n, p_w, p_p, p_s, pi1, pi2, sparsity_gamma, iters, avg_wc
    )
    return _decode_ps_words(
        words, uniq_w, w_opts, pre_v, suf_v, p_w, p_p, p_s, pi1, pi2, max_code_length
    )


def _run_ps_em(
    w_opts: list[tuple[int | None, list[tuple[int, int]]]],
    uniq_n: list[int],
    p_w: np.ndarray,
    p_p: np.ndarray,
    p_s: np.ndarray,
    pi1: float,
    pi2: float,
    gamma: float,
    iters: int,
    avg_wc: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Run sparse EM iterations for whole-word vs prefix+suffix factorization."""
    w_scale = max(6.0, 1.2 * avg_wc)
    for it in range(iters):
        ramp = gamma * min(1.0, (it + 1) / 15.0)
        g_w, g_ps = ramp * w_scale, ramp * 1.5
        lp_w = np.log(np.maximum(p_w, _EPS)) + math.log(max(pi1, 1e-12))
        lp_p = np.log(np.maximum(p_p, _EPS))
        lp_s = np.log(np.maximum(p_s, _EPS))
        lpi2 = math.log(max(pi2, 1e-12))
        cw, cp, cs = np.zeros_like(p_w), np.zeros_like(p_p), np.zeros_like(p_s)
        for (iw, pairs), mult in zip(w_opts, uniq_n, strict=True):
            scores: list[float] = []
            if iw is not None:
                scores.append(float(lp_w[iw]))
            scores.extend(lpi2 + float(lp_p[ip]) + float(lp_s[isf]) for ip, isf in pairs)
            top = max(scores)
            ex = [math.exp(x - top) if x > top - 50.0 else 0.0 for x in scores]
            norm = sum(ex)
            off = 0
            if iw is not None:
                cw[iw] += mult * (ex[0] / norm)
                off = 1
            for (ip, isf), weight in zip(pairs, ex[off:], strict=True):
                if weight > 0.0:
                    mass = mult * (weight / norm)
                    cp[ip] += mass
                    cs[isf] += mass
        cw_s = np.maximum(cw - g_w, 0.0)
        cp_s = np.maximum(cp - g_ps, 0.0)
        cs_s = np.maximum(cs - g_ps, 0.0)
        sw = float(cw_s.sum())
        sp = float(cp_s.sum())
        ss = float(cs_s.sum())
        p_w = np.maximum(cw_s, 1e-12) / max(sw, 1e-12)
        p_p = np.maximum(cp_s, 1e-12) / max(sp, 1e-12)
        p_s = np.maximum(cs_s, 1e-12) / max(ss, 1e-12)
        denom = max(sw + min(sp, ss), 1e-12)
        pi1 = max(sw / denom, 1e-6)
        pi2 = max(min(sp, ss) / denom, 1e-6)
        p_sum = pi1 + pi2
        pi1, pi2 = pi1 / p_sum, pi2 / p_sum
    return p_w, p_p, p_s, pi1, pi2


def _decode_ps_words(
    words: Sequence[str],
    uniq_w: list[str],
    w_opts: list[tuple[int | None, list[tuple[int, int]]]],
    pre_v: list[str],
    suf_v: list[str],
    p_w: np.ndarray,
    p_p: np.ndarray,
    p_s: np.ndarray,
    pi1: float,
    pi2: float,
    max_code_length: int,
) -> list[list[str]]:
    """Viterbi-decode each unique word into width-respecting whole or prefix+suffix tokens."""
    lp_w = np.log(np.maximum(p_w, _EPS)) + math.log(max(pi1, 1e-12))
    lp_p = np.log(np.maximum(p_p, _EPS))
    lp_s = np.log(np.maximum(p_s, _EPS))
    lpi2 = math.log(max(pi2, 1e-12))
    seg_map: dict[str, list[str]] = {}
    for word, (iw, pairs) in zip(uniq_w, w_opts, strict=True):
        best_sc = -math.inf
        best_seg: list[str] = []
        if iw is not None:
            best_sc = float(lp_w[iw])
            best_seg = [f"W:{word}"]
        for ip, isf in pairs:
            sc = lpi2 + float(lp_p[ip]) + float(lp_s[isf])
            if sc > best_sc:
                best_sc = sc
                best_seg = [f"P:{pre_v[ip]}", f"S:{suf_v[isf]}"]
        seg_map[word] = best_seg if best_seg else _chunk_overlong_word(word, max_code_length)
    return [seg_map.get(w, _chunk_overlong_word(w, max_code_length)) for w in words if w]


def segment_unspaced_sparse_em(
    passages: Sequence[str],
    *,
    max_code_length: int = 8,
    min_count: int = 8,
    gamma: float = 6.0,
    piece_penalty: float = -0.4,
    iters: int = 18,
) -> list[str]:
    """Heuristic sparse Forward-Backward EM segmentation of unspaced ciphertext.

    Args:
        passages: Nonempty unspaced ciphertext passages.
        max_code_length: Maximum cipher glyphs per code (1..20).
        min_count: Minimum occurrences for multi-glyph candidate substrings.
        gamma: Subtracted-count pruning threshold suppressing rare boundary substrings.
        piece_penalty: Additive log-score per emitted code.
        iters: Number of sparse Forward-Backward EM passes.

    Returns:
        Flat segmented code stream across all passages.

    Examples:
        >>> seg = segment_unspaced_sparse_em(
        ...     ["ababab" * 4], max_code_length=4, min_count=2, gamma=0.5, iters=4
        ... )
        >>> "".join(seg) == "ababab" * 4
        True
    """
    validate_width(max_code_length, "max_code_length")
    clean = [p for p in passages if p]
    counts: Counter[str] = Counter()
    chars: set[str] = set()
    for text in clean:
        chars.update(text)
        lim_n = len(text)
        for i in range(lim_n):
            for width in range(1, min(max_code_length, lim_n - i) + 1):
                counts[text[i : i + width]] += 1
    vocab = sorted(chars | {c for c, n in counts.items() if n >= min_count})
    vid = {c: i for i, c in enumerate(vocab)}
    arcs_list = [_build_passage_arcs(p, vid, max_code_length) for p in clean]
    probs = np.array([counts.get(c, 1) * (1.0 + 0.2 * len(c)) for c in vocab], dtype=np.float64)
    probs /= probs.sum()
    single_mask = np.array([len(c) == 1 for c in vocab], dtype=bool)
    probs = _run_unspaced_fb_em(arcs_list, probs, single_mask, gamma, piece_penalty, iters)
    logp = np.log(np.maximum(probs, _EPS)) + piece_penalty
    return [c for arcs in arcs_list for c in _viterbi_unspaced(arcs, vocab, logp)]


def _build_passage_arcs(
    text: str,
    vid: dict[str, int],
    max_code_length: int,
) -> list[list[tuple[int, int]]]:
    """Precompute valid substring arcs at each position of one unspaced passage."""
    length = len(text)
    arcs: list[list[tuple[int, int]]] = [[] for _ in range(length)]
    for i in range(length):
        for width in range(1, min(max_code_length, length - i) + 1):
            idx = vid.get(text[i : i + width])
            if idx is not None:
                arcs[i].append((i + width, idx))
    return arcs


def _run_unspaced_fb_em(
    arcs_list: list[list[list[tuple[int, int]]]],
    probs: np.ndarray,
    single_mask: np.ndarray,
    gamma: float,
    piece_penalty: float,
    iters: int,
) -> np.ndarray:
    """Run exact Forward-Backward sparse EM on unspaced passages."""
    for it in range(iters):
        g_cur = gamma * min(1.0, (it + 1) / 10.0)
        logp = np.log(np.maximum(probs, _EPS)) + piece_penalty
        new_c = np.zeros_like(probs)
        for arcs in arcs_list:
            _accumulate_fb_counts(arcs, logp, new_c)
        pruned = np.maximum(new_c - g_cur, 1e-12)
        pruned[single_mask] = np.maximum(pruned[single_mask], 1e-6)
        probs = pruned / pruned.sum()
    return probs


def _fb_forward_backward(
    arcs: list[list[tuple[int, int]]],
    logp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute log-space forward and backward vectors for one unspaced passage."""
    n = len(arcs)
    alpha = np.full(n + 1, -1e30, dtype=np.float64)
    alpha[0] = 0.0
    for i in range(n):
        ai = float(alpha[i])
        if ai >= -1e20:
            for j, idx in arcs[i]:
                alpha[j] = _logsumexp_pair(float(alpha[j]), ai + float(logp[idx]))
    beta = np.full(n + 1, -1e30, dtype=np.float64)
    beta[n] = 0.0
    for i in range(n - 1, -1, -1):
        bi = -1e30
        for j, idx in arcs[i]:
            bi = _logsumexp_pair(bi, float(logp[idx]) + float(beta[j]))
        beta[i] = bi
    return alpha, beta


def _accumulate_fb_counts(
    arcs: list[list[tuple[int, int]]],
    logp: np.ndarray,
    counts_out: np.ndarray,
) -> None:
    """Exact log-space Forward-Backward accumulation for one passage."""
    alpha, beta = _fb_forward_backward(arcs, logp)
    norm = float(alpha[len(arcs)])
    for i, edges in enumerate(arcs):
        ai = float(alpha[i])
        for j, idx in edges:
            lp = ai + float(logp[idx]) + float(beta[j]) - norm
            if lp > _LOG_CUTOFF:
                counts_out[idx] += math.exp(lp)


def _viterbi_unspaced(
    arcs: list[list[tuple[int, int]]],
    vocab: list[str],
    logp: np.ndarray,
) -> list[str]:
    """Exact Viterbi segmentation of one unspaced passage."""
    n = len(arcs)
    dp = np.full(n + 1, -1e30, dtype=np.float64)
    back: list[tuple[int, int]] = [(-1, -1)] * (n + 1)
    dp[0] = 0.0
    for i in range(n):
        di = float(dp[i])
        for j, idx in arcs[i]:
            sc = di + float(logp[idx])
            if sc > float(dp[j]):
                dp[j] = sc
                back[j] = (i, idx)
    out: list[str] = []
    pos = n
    while pos > 0:
        prev, idx = back[pos]
        out.append(vocab[idx])
        pos = prev
    out.reverse()
    return out


def solve_homophonic_icm(
    stream: Sequence[str],
    log_p3: np.ndarray,
    *,
    restarts: int = 8,
    max_sweeps: int = 20,
    seed: int = 0,
    pinned_idx: Mapping[str, int] | None = None,
) -> tuple[dict[str, int], float]:
    """Exact complete-data joint-likelihood ICM + 2-opt column swaps on a code stream.

    Maximizes ``log P_LM(u_1..u_N) + sum_c n_c log(n_c / N_{u(c)})`` over discrete
    code-to-unit assignments with strictly non-decreasing moves.

    Args:
        stream: Segmented sequence of cipher code tokens.
        log_p3: Dense FP64 trigram log-probability tensor of shape ``(U, U, U)``.
        restarts: Number of independent random restarts.
        max_sweeps: Maximum coordinate-ascent sweeps per restart.
        seed: Deterministic RNG seed.
        pinned_idx: Optional mapping ``{stream_token: unit_idx}`` holding known tokens fixed.

    Returns:
        Tuple ``(code_to_unit_idx, best_joint_log_likelihood)``.

    Examples:
        >>> lp = build_dense_trigram_logp([("a", "b") * 10], ["a", "b"])
        >>> cmap, score = solve_homophonic_icm(["x", "y"] * 10, lp, restarts=2, seed=0)
        >>> len(cmap), cmap["x"] != cmap["y"]
        (2, True)
    """
    num_units = int(log_p3.shape[0])
    freq = Counter(stream)
    codes = [c for c, _ in freq.most_common()]
    num_codes = len(codes)
    if num_codes == 0 or len(stream) < 3:
        return {}, 0.0
    cid = {c: i for i, c in enumerate(codes)}
    fixed: dict[int, int] = {}
    if pinned_idx:
        for tok, uid in pinned_idx.items():
            if tok in cid and 0 <= uid < num_units:
                fixed[cid[tok]] = uid
    seq = np.asarray([cid[c] for c in stream], dtype=np.int32)
    c_counts = np.bincount(seq, minlength=num_codes).astype(np.float64)
    const_emit = float(np.sum(_xlogx(c_counts)))
    pos_by_code = [np.where(seq == c)[0] for c in range(num_codes)]
    rng = np.random.default_rng(seed)

    best_map = np.zeros(num_codes, dtype=np.int32)
    best_joint = -1e30
    for _ in range(max(1, restarts)):
        init = rng.integers(0, num_units, size=num_codes, dtype=np.int32)
        for ci, ui in fixed.items():
            init[ci] = ui
        cmap, joint = _icm_single_restart(
            seq, pos_by_code, log_p3, init, const_emit, max_sweeps, frozenset(fixed)
        )
        if joint > best_joint:
            best_joint = joint
            best_map = cmap
    return {codes[i]: int(best_map[i]) for i in range(num_codes)}, best_joint


def _icm_single_restart(
    seq: np.ndarray,
    pos_by_code: list[np.ndarray],
    log_p3: np.ndarray,
    code_map: np.ndarray,
    const_emit: float,
    max_sweeps: int,
    fixed_codes: frozenset[int] = frozenset(),
) -> tuple[np.ndarray, float]:
    """Run alternating exact single-code ICM updates and 2-opt column swaps."""
    num_units = int(log_p3.shape[0])
    n_tok = len(seq)
    dec_seq = code_map[seq].copy()
    n_u = np.bincount(dec_seq, minlength=num_units).astype(np.float64)

    for _ in range(max_sweeps):
        moves = _icm_code_sweep(
            seq, code_map, dec_seq, n_u, pos_by_code, log_p3, n_tok, fixed_codes
        )
        swaps = 0 if fixed_codes else _icm_column_swaps(code_map, dec_seq, log_p3)
        if swaps > 0:
            dec_seq = code_map[seq]
            n_u = np.bincount(dec_seq, minlength=num_units).astype(np.float64)
        if moves == 0 and swaps == 0:
            break
    lm_s = float(np.sum(log_p3[dec_seq[:-2], dec_seq[1:-1], dec_seq[2:]]))
    joint = lm_s + const_emit - float(np.sum(_xlogx(n_u)))
    return code_map, joint


def _score_code_lm(
    seq: np.ndarray,
    dec_seq: np.ndarray,
    code_idx: int,
    idxs: np.ndarray,
    log_p3: np.ndarray,
    n_tok: int,
) -> np.ndarray:
    """Compute exact trigram LM sum across all unique affected trigrams for each unit."""
    num_units = int(log_p3.shape[0])
    if len(idxs) <= 1 or not bool(np.any(np.diff(idxs) <= 2)):
        lm_u = np.zeros(num_units, dtype=np.float64)
        m2 = idxs[idxs >= 2]
        m1 = idxs[(idxs >= 1) & (idxs < n_tok - 1)]
        m0 = idxs[idxs < n_tok - 2]
        if len(m2) > 0:
            lm_u += log_p3[dec_seq[m2 - 2], dec_seq[m2 - 1], :].sum(axis=0)
        if len(m1) > 0:
            lm_u += log_p3[dec_seq[m1 - 1], :, dec_seq[m1 + 1]].sum(axis=0)
        if len(m0) > 0:
            lm_u += log_p3[:, dec_seq[m0 + 1], dec_seq[m0 + 2]].sum(axis=1)
        return lm_u
    # Exact simultaneous evaluation when the same code repeats within distance <= 2.
    starts = np.unique(np.concatenate((idxs - 2, idxs - 1, idxs)))
    starts = starts[(starts >= 0) & (starts <= n_tok - 3)]
    if len(starts) == 0:
        return np.zeros(num_units, dtype=np.float64)
    is0 = seq[starts] == code_idx
    is1 = seq[starts + 1] == code_idx
    is2 = seq[starts + 2] == code_idx
    d0, d1, d2 = dec_seq[starts], dec_seq[starts + 1], dec_seq[starts + 2]
    lm_u = np.empty(num_units, dtype=np.float64)
    for u in range(num_units):
        a0 = np.where(is0, u, d0)
        a1 = np.where(is1, u, d1)
        a2 = np.where(is2, u, d2)
        lm_u[u] = float(log_p3[a0, a1, a2].sum())
    return lm_u


def _icm_code_sweep(
    seq: np.ndarray,
    code_map: np.ndarray,
    dec_seq: np.ndarray,
    n_u: np.ndarray,
    pos_by_code: list[np.ndarray],
    log_p3: np.ndarray,
    n_tok: int,
    fixed_codes: frozenset[int] = frozenset(),
) -> int:
    """One exact monotonic joint-likelihood coordinate pass over all unpinned codes."""
    moves = 0
    for code_idx, idxs in enumerate(pos_by_code):
        if code_idx in fixed_codes:
            continue
        nc = float(len(idxs))
        if nc == 0.0:
            continue
        old_u = int(code_map[code_idx])
        lm_u = _score_code_lm(seq, dec_seq, code_idx, idxs, log_p3, n_tok)
        nu_wo = n_u.copy()
        nu_wo[old_u] -= nc
        em_u = -(_xlogx(nu_wo + nc) - _xlogx(nu_wo))
        total = lm_u + em_u
        best_u = int(np.argmax(total))
        if best_u != old_u and float(total[best_u]) > float(total[old_u]) + 1e-12:
            n_u[old_u] -= nc
            n_u[best_u] += nc
            code_map[code_idx] = best_u
            dec_seq[idxs] = best_u
            moves += 1
    return moves


def _icm_column_swaps(
    code_map: np.ndarray,
    dec_seq: np.ndarray,
    log_p3: np.ndarray,
) -> int:
    """Exact 2-opt letter-column swap pass (emission penalty is permutation-invariant)."""
    num_units = int(log_p3.shape[0])
    c3 = np.zeros((num_units, num_units, num_units), dtype=np.float64)
    np.add.at(c3, (dec_seq[:-2], dec_seq[1:-1], dec_seq[2:]), 1.0)
    perm = np.arange(num_units, dtype=np.int32)
    base_s = float(np.sum(c3 * log_p3))
    swaps = 0
    improved = True
    while improved:
        improved = False
        for i in range(num_units):
            for j in range(i + 1, num_units):
                perm[i], perm[j] = perm[j], perm[i]
                cand_s = float(np.sum(c3 * log_p3[perm][:, perm][:, :, perm]))
                if cand_s > base_s + 1e-9:
                    base_s = cand_s
                    swaps += 1
                    improved = True
                else:
                    perm[i], perm[j] = perm[j], perm[i]
    if swaps > 0:
        code_map[:] = perm[code_map]
    return swaps


def build_homophonic_warmstart(
    train_passages: Sequence[str],
    codes: Sequence[str],
    units: Sequence[str],
    reference_sequences: Sequence[Sequence[str]],
    *,
    boundaries: BoundaryMode,
    max_code_length: int,
    restarts: int = 8,
    seed: int = 0,
    pinned_codes: Mapping[str, str] | None = None,
) -> Tensor:
    """Construct an FP64 warm-start channel matrix via heuristic sparse-EM + joint-ICM.

    Args:
        train_passages: Training ciphertext passages (never validation/test).
        codes: Ordered cipher code inventory of size ``S``.
        units: Ordered plaintext unit inventory of size ``U``.
        reference_sequences: Segmented reference-language training sequences.
        boundaries: ``"hidden"``, ``"words"``, or ``"codes"``.
        max_code_length: Maximum cipher glyphs per code (1..20).
        restarts: Number of ICM restarts.
        seed: Deterministic RNG seed.
        pinned_codes: Optional mapping ``{code: unit}`` pinning known codes during ICM.

    Returns:
        Normalized FP64 channel tensor of shape ``(S, U)``.

    Examples:
        >>> th = build_homophonic_warmstart(
        ...     ["ab ab ab cd cd"], ["a", "b", "c", "d", "ab", "cd"],
        ...     ["x", "y"], [("x", "y") * 10], boundaries="words",
        ...     max_code_length=2, restarts=2, seed=0,
        ... )
        >>> tuple(th.shape)
        (6, 2)
    """
    validate_width(max_code_length, "max_code_length")
    num_codes, num_units = len(codes), len(units)
    if num_codes == 0 or num_units == 0:
        return torch.empty((num_codes, num_units), dtype=_F64)
    log_p3 = build_dense_trigram_logp(reference_sequences, units)
    stream = _segment_for_warmstart(train_passages, boundaries, max_code_length)
    uid = {u: i for i, u in enumerate(units)}
    pin_tok: dict[str, int] = {}
    if pinned_codes:
        for code, unit in pinned_codes.items():
            if unit in uid:
                pin_tok[code] = uid[unit]
                if boundaries == "words":
                    for prefix in ("W:", "P:", "S:"):
                        pin_tok[f"{prefix}{code}"] = uid[unit]
    cmap, _ = solve_homophonic_icm(
        stream, log_p3, restarts=restarts, seed=seed, pinned_idx=pin_tok or None
    )
    return _map_to_theta(
        stream, cmap, codes, num_units, strip_role_prefix=(boundaries == "words")
    )


def _segment_for_warmstart(
    train_passages: Sequence[str],
    boundaries: BoundaryMode,
    max_code_length: int,
) -> list[str]:
    """Select the appropriate heuristic sparse-EM segmenter for ``boundaries``."""
    match boundaries:
        case "codes":
            return [tok for p in train_passages for tok in p.split() if tok]
        case "words":
            words = [tok for p in train_passages for tok in p.split() if tok]
            segs = segment_spaced_sparse_em(words, max_code_length=max_code_length)
            return [tok for seg in segs for tok in seg]
        case "hidden":
            total_g = sum(len(p) for p in train_passages)
            min_c = max(2, min(12, total_g // 6000))
            gamma = max(1.0, min(8.0, total_g / 20000.0))
            return segment_unspaced_sparse_em(
                train_passages,
                max_code_length=max_code_length,
                min_count=min_c,
                gamma=gamma,
            )


def _map_to_theta(
    stream: Sequence[str],
    cmap: dict[str, int],
    codes: Sequence[str],
    num_units: int,
    *,
    strip_role_prefix: bool = False,
) -> Tensor:
    """Convert a role-typed or raw code-to-unit assignment into a smoothed ``(S, U)`` key."""
    cid = {c: i for i, c in enumerate(codes)}
    counts = np.full((len(codes), num_units), 1e-3, dtype=np.float64)
    freq = Counter(stream)
    for token, cnt in freq.items():
        unit_idx = cmap.get(token)
        if unit_idx is None:
            continue
        raw = (
            token[2:]
            if strip_role_prefix and len(token) > 2 and token[:2] in ("W:", "P:", "S:")
            else token
        )
        code_idx = cid.get(raw)
        if code_idx is not None:
            counts[code_idx, unit_idx] += float(cnt)
    counts /= np.maximum(counts.sum(axis=0, keepdims=True), _EPS)
    return torch.as_tensor(counts, dtype=_F64)
