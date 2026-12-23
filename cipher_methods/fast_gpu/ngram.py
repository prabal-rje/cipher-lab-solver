"""Silent-backoff absolute-discounting order-N language model automaton (order 1..6).

Builds a suffix-closed, count-pruned absolute-discounting automaton (inspired by
Ney, Essen & Kneser 1994) whose silent backoff edges and sparse explicit transitions
form an exact stochastic HMM over continuous or word-bounded plaintext units. Pairs
directly with ``fast_ngram_e_step`` and ``fast_ngram_probe`` for exact FP64 inference
up to width 20 on both sides, and includes an exact FP64 Viterbi state-path decoder
over the same automaton.

File map:
- Width validation: ``MAX_WIDTH = 20`` and ``validate_width``.
- Automaton records & builder: ``NgramLM``, ``build_ngram_lm``.
- Exact FP64 Viterbi decoding: ``viterbi_decode_ngram`` (supports unspaced & spaced widths 1..20).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Final, Literal

import numpy as np
from attrs import define
from numpy.typing import NDArray

MAX_WIDTH: Final[int] = 20
"""Maximum supported glyphs per cipher code and letters per plaintext unit."""

MAX_NGRAM_ORDER: Final[int] = 6
"""Maximum supported n-gram language model order."""

MAX_NULL_FRACTION: Final[float] = 0.5
"""Maximum supported fraction of ciphertext tokens absorbed by context-preserving nulls."""

type BoundaryMode = Literal["hidden", "codes", "words"]

_I32 = np.int32
_F64 = np.float64


def validate_width(value: int, name: str = "max_width") -> int:
    """Validate that a code or unit width lies in ``1..MAX_WIDTH`` (1..20).

    Args:
        value: Requested maximum glyphs per code or letters per unit.
        name: Parameter name included in the error message.

    Returns:
        The validated integer width.

    Raises:
        ValueError: ``value`` is not an integer in ``1..20``.

    Examples:
        >>> validate_width(20, "max_code_length")
        20
        >>> validate_width(21, "max_code_length")
        Traceback (most recent call last):
        ...
        ValueError: max_code_length must be an integer from 1 through 20 (got 21)
    """
    if type(value) is not int or not (1 <= value <= MAX_WIDTH):
        raise ValueError(f"{name} must be an integer from 1 through {MAX_WIDTH} (got {value!r})")
    return value


@define(frozen=True, slots=True)
class NgramLM:
    """Exact silent-backoff absolute-discounting language model automaton.

    Invariant:
        - State ``0`` is the empty context ``()``.
        - States ``1..U`` are the single-unit contexts ``(0,), ..., (U-1,)``.
        - States are ordered by non-decreasing depth, so every ``c >= 1`` has
          ``bo_parent[c] < c`` and ``state_last_unit[c] in 0..U-1``.
        - Every state ``c`` satisfies ``sum(out_prob[c]) + bo_weight[c] == 1.0``.

    Examples:
        >>> lm = build_ngram_lm([("a", "b", "a", "b")] * 5, ["a", "b"], order=3)
        >>> lm.order, lm.num_units
        (3, 2)
    """

    units: tuple[str, ...]
    order: int
    max_depth: int
    num_states: int
    num_units: int
    contexts: tuple[tuple[int, ...], ...]
    depth_offsets: NDArray[np.int32]
    bo_parent: NDArray[np.int32]
    bo_weight: NDArray[np.float64]
    bo_child_offsets: NDArray[np.int32]
    bo_children: NDArray[np.int32]
    in_edge_offsets: NDArray[np.int32]
    in_src: NDArray[np.int32]
    in_prob: NDArray[np.float64]
    out_edge_offsets: NDArray[np.int32]
    out_dst: NDArray[np.int32]
    out_prob: NDArray[np.float64]
    state_last_unit: NDArray[np.int32]
    unit_state_offsets: NDArray[np.int32]
    unit_states: NDArray[np.int32]
    null_prior: float = 0.0


def _accumulate_stream_counts(
    counts: list[Counter[tuple[int, ...]]],
    unigrams: Counter[int],
    sequences: Sequence[Sequence[int]],
    order: int,
    *,
    continuous: bool,
    weight: int = 1,
) -> None:
    if continuous:
        flat = [u for seq in sequences for u in seq]
        streams: list[list[int]] = [flat] if flat else []
    else:
        streams = [list(seq) for seq in sequences if seq]

    for stream in streams:
        n_len = len(stream)
        for u in stream:
            unigrams[u] += weight
        for k in range(1, min(order, n_len) + 1):
            ck = counts[k]
            for i in range(n_len - k + 1):
                ck[tuple(stream[i : i + k])] += weight


def _collect_ngram_counts(
    sequences: Sequence[Sequence[int]],
    order: int,
    *,
    continuous: bool,
    aux_sequences: Sequence[Sequence[int]] | None = None,
    primary_weight: int = 1,
) -> tuple[list[Counter[tuple[int, ...]]], Counter[int]]:
    counts: list[Counter[tuple[int, ...]]] = [Counter() for _ in range(order + 1)]
    unigrams: Counter[int] = Counter()
    _accumulate_stream_counts(
        counts, unigrams, sequences, order, continuous=continuous, weight=primary_weight
    )
    if aux_sequences is not None:
        _accumulate_stream_counts(
            counts, unigrams, aux_sequences, order, continuous=continuous, weight=1
        )
    return counts, unigrams


type Smoothing = Literal["fixed", "mkn"]
type _Discounts = tuple[float, float, float]


def _mkn_discounts(counts: Counter[tuple[int, ...]]) -> _Discounts:
    frequencies = Counter(counts.values())
    one, two, three, four = (frequencies[i] for i in range(1, 5))
    if not one or not two:
        return 0.75, 0.75, 0.75
    y = one / (one + 2 * two)
    d2 = 2 - 3 * y * three / two
    d3 = 3 - 4 * y * four / three if three else y
    return y, d2 if 0 < d2 < 2 else y, d3 if 0 < d3 < 3 else y


def _continuations(raw: list[Counter[tuple[int, ...]]]) -> list[Counter[tuple[int, ...]]]:
    # Iterating the keys counts distinct left extensions. Do not recurse on adjusted counts.
    tables = raw.copy()
    for n in range(1, len(raw) - 1):
        tables[n] = Counter(gram[1:] for gram in raw[n + 1])
    return tables


def _all_histories(counts: list[Counter[tuple[int, ...]]], num_units: int) -> list[tuple[int, ...]]:
    kept: set[tuple[int, ...]] = {(), *((u,) for u in range(num_units))}
    for table in counts[2:-1]:
        kept.update(table)
    return sorted(kept, key=lambda ctx: (len(ctx), ctx))


def _select_contexts(
    counts: list[Counter[tuple[int, ...]]],
    num_units: int,
    order: int,
    max_states: int,
) -> list[tuple[int, ...]]:
    min_states = 1 + num_units
    cap = max(min_states, int(max_states))
    kept: set[tuple[int, ...]] = {()}
    for u in range(num_units):
        kept.add((u,))

    # Rank candidate contexts by descending count across all orders 2..order-1 so high-frequency
    # higher-order contexts (up to order-1) enter alongside their required suffix chains.
    candidates: list[tuple[int, int, tuple[int, ...]]] = []
    for ctx_len in range(2, order):
        for ctx, cnt in counts[ctx_len].items():
            if cnt >= 2:
                candidates.append((-cnt, ctx_len, ctx))
    candidates.sort()

    for _, _, ctx in candidates:
        if ctx in kept:
            continue
        needed = [ctx[i:] for i in range(len(ctx) - 1) if ctx[i:] not in kept]
        if len(kept) + len(needed) <= cap:
            kept.update(needed)

    return sorted(kept, key=lambda c: (len(c), c))


def _unigram_probs(
    counts: list[Counter[tuple[int, ...]]], unigrams: Counter[int], num_units: int
) -> NDArray[np.float64]:
    # Preserve empirical token distribution on attested units and keep tiny floor on unseen units.
    del counts
    total = float(sum(unigrams.values()))
    if total <= 0.0:
        return np.full(num_units, 1.0 / float(num_units), dtype=_F64)
    eps = 1e-6 * total / float(num_units)
    vals = np.array(
        [float(unigrams[u]) if unigrams[u] > 0 else eps for u in range(num_units)], dtype=_F64
    )
    vals /= float(vals.sum())
    return vals


def _destination(ctx: tuple[int, ...], unit: int, ctx_to_id: dict[tuple[int, ...], int]) -> int:
    ext = (*ctx, unit)
    for start in range(len(ext)):
        sub = ext[start:]
        hit = ctx_to_id.get(sub)
        if hit is not None:
            return hit
    return ctx_to_id[(unit,)]


def _build_csr(
    num_rows: int, pairs: list[tuple[int, int, float]]
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
    buckets: list[list[tuple[int, float]]] = [[] for _ in range(num_rows)]
    for row, col, prob in pairs:
        buckets[row].append((col, prob))
    offsets = np.zeros(num_rows + 1, dtype=_I32)
    cols: list[int] = []
    probs: list[float] = []
    for r, items in enumerate(buckets):
        items.sort(key=lambda x: x[0])
        for col, prob in items:
            cols.append(col)
            probs.append(prob)
        offsets[r + 1] = len(cols)
    return offsets, np.asarray(cols, dtype=_I32), np.asarray(probs, dtype=_F64)


def _state_followers(
    counts: list[Counter[tuple[int, ...]]], ctx_to_id: dict[tuple[int, ...], int]
) -> dict[tuple[int, ...], list[tuple[int, int]]]:
    by_ctx: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for k in range(2, len(counts)):
        for gram, cnt in counts[k].items():
            prefix = gram[:-1]
            if prefix in ctx_to_id:
                by_ctx.setdefault(prefix, []).append((gram[-1], cnt))
    return by_ctx


def _discount_state(
    cid: int,
    ctx: tuple[int, ...],
    followers: list[tuple[int, int]],
    ctx_to_id: dict[tuple[int, ...], int],
    discount: float | _Discounts,
) -> tuple[float, list[tuple[int, int, float]]]:
    total = float(sum(cnt for _, cnt in followers))
    if total <= 0.0:
        return 1.0, []
    if isinstance(discount, tuple):
        rem = sum(discount[min(cnt, 3) - 1] for _, cnt in followers) / total
        edges = [
            (cid, _destination(ctx, u, ctx_to_id), (cnt - discount[min(cnt, 3) - 1]) / total)
            for u, cnt in followers
        ]
        return rem, edges
    d_eff = min(discount, 0.99)
    used = 0.0
    merged: dict[int, float] = {}
    for u, cnt in followers:
        num = max(float(cnt) - d_eff, 0.0)
        if num <= 0.0:
            continue
        prob = num / total
        dst = _destination(ctx, u, ctx_to_id)
        merged[dst] = merged.get(dst, 0.0) + prob
        used += prob
    rem = max(0.0, 1.0 - used)
    scale = (1.0 / used) if (rem == 0.0 and used > 0.0) else 1.0
    out_edges = [(cid, dst, prob * scale) for dst, prob in merged.items()]
    return (0.0 if scale != 1.0 else rem), out_edges


def _compute_state_edges(
    contexts: list[tuple[int, ...]],
    counts: list[Counter[tuple[int, ...]]],
    unigrams: Counter[int],
    num_units: int,
    discount: float,
    smoothing: Smoothing = "fixed",
) -> tuple[NDArray[np.float64], list[tuple[int, int, float]]]:
    if smoothing not in ("fixed", "mkn"):
        raise ValueError("Unknown smoothing rule")
    discounts: list[_Discounts] = []
    if smoothing == "mkn":
        counts = _continuations(counts)
        unigrams = Counter({h[0]: n for h, n in counts[1].items()})
        discounts = [_mkn_discounts(table) for table in counts]
    ctx_to_id = {c: i for i, c in enumerate(contexts)}
    bo_weight = np.zeros(len(contexts), dtype=_F64)
    p0 = _unigram_probs(counts, unigrams, num_units)
    edges: list[tuple[int, int, float]] = [
        (0, ctx_to_id[(u,)], float(p0[u])) for u in range(num_units)
    ]
    by_ctx = _state_followers(counts, ctx_to_id)
    for cid in range(1, len(contexts)):
        ctx = contexts[cid]
        rule = discounts[len(ctx) + 1] if discounts else discount
        rem, state_edges = _discount_state(cid, ctx, by_ctx.get(ctx, []), ctx_to_id, rule)
        bo_weight[cid] = rem
        edges.extend(state_edges)
    return bo_weight, edges


def _encode_sequences(
    unit_sequences: Sequence[Sequence[str]], u_to_id: dict[str, int]
) -> list[list[int]]:
    encoded: list[list[int]] = []
    for seq in unit_sequences:
        row: list[int] = []
        for tok in seq:
            uid = u_to_id.get(tok)
            if uid is None:
                raise ValueError(f"Unknown plaintext unit {tok!r} not in units inventory")
            row.append(uid)
        if row:
            encoded.append(row)
    return encoded


def _pack_index_lists(lists: list[list[int]]) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    offsets = np.zeros(len(lists) + 1, dtype=_I32)
    flat: list[int] = []
    for idx, items in enumerate(lists):
        flat.extend(items)
        offsets[idx + 1] = len(flat)
    return offsets, np.asarray(flat, dtype=_I32)


def _attach_null_states(
    contexts: list[tuple[int, ...]],
    bo_weight: NDArray[np.float64],
    edges: list[tuple[int, int, float]],
    num_units: int,
    null_prior: float,
) -> tuple[
    tuple[tuple[int, ...], ...],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.float64],
    NDArray[np.int32],
    list[tuple[int, int, float]],
]:
    """Build an exact context-preserving 3-layer null automaton (zero context degradation).

    Layout for ``m = len(contexts)`` base contexts (max length ``D``):
    - Index ``0`` (depth 0): initial empty context ``S_0`` emitting real unigrams with
      ``(1 - null_prior) * p0[u]`` and initial null ``N_0`` with ``null_prior``.
    - Indices ``1 .. m`` (depths ``0 .. D``): non-null backoff DAG ``B_0 .. B_{m-1}``
      carrying all original real-unit transitions into ``R_dst`` with zero null edges.
    - Indices ``m+1 .. 2m-1`` (depth ``D+1``): real-unit arrival states ``R_1 .. R_{m-1}``.
      Each ``R_c`` emits ``N_c`` with probability ``null_prior`` and backs off silently to
      ``B_c`` with weight ``1 - null_prior``.
    - Indices ``2m .. 3m-1`` (depth ``D+2``): null arrival states ``N_0 .. N_{m-1}``.
      ``N_0`` backs off with weight 1.0 to ``S_0``; ``N_c`` (``c >= 1``) backs off with
      weight 1.0 to ``R_c``, preserving full context ``c`` across any number of nulls.
    """
    m = len(contexts)
    keep = 1.0 - null_prior
    ctx_to_id = {c: i for i, c in enumerate(contexts)}
    max_d = max(len(c) for c in contexts)

    # Map base context c -> backoff state B_c = 1 + c, arrival R_c = m + c (c >= 1),
    # null arrival N_c = 2*m + c (c >= 0).
    total_states = 3 * m
    depth_counts = np.zeros(max_d + 4, dtype=_I32)
    depth_counts[1] = 2  # depth 0: S_0 (idx 0) and B_0 (idx 1)
    for c in range(1, m):
        depth_counts[len(contexts[c]) + 1] += 1  # B_c at depth len(c)
    depth_counts[max_d + 2] = m - 1  # R_1..R_{m-1} at depth max_d + 1
    depth_counts[max_d + 3] = m  # N_0..N_{m-1} at depth max_d + 2
    depth_offsets = np.cumsum(depth_counts, dtype=_I32)

    full_bo_parent = np.full(total_states, -1, dtype=_I32)
    full_bo_weight = np.zeros(total_states, dtype=_F64)
    full_last_u = np.full(total_states, -1, dtype=_I32)

    for c in range(1, m):
        b_id = 1 + c
        full_bo_parent[b_id] = 1 + ctx_to_id[contexts[c][1:]]
        full_bo_weight[b_id] = float(bo_weight[c])

    for c in range(1, m):
        r_id = m + c
        full_bo_parent[r_id] = 1 + c
        full_bo_weight[r_id] = keep
        full_last_u[r_id] = contexts[c][-1]

    # N_0 backs off to S_0 (0); N_c (c >= 1) backs off to R_c (m + c)
    full_bo_parent[2 * m] = 0
    full_bo_weight[2 * m] = 1.0
    full_last_u[2 * m] = num_units
    for c in range(1, m):
        n_id = 2 * m + c
        full_bo_parent[n_id] = m + c
        full_bo_weight[n_id] = 1.0
        full_last_u[n_id] = num_units

    new_edges: list[tuple[int, int, float]] = []
    # S_0 (0) emits initial real unigrams with (1 - null_prior) and initial null N_0 with null_prior
    for src, dst, prob in edges:
        if src == 0:
            new_edges.append((0, m + dst, prob * keep))
        new_edges.append((1 + src, m + dst, prob))
    new_edges.append((0, 2 * m, null_prior))
    for c in range(1, m):
        new_edges.append((m + c, 2 * m + c, null_prior))

    all_ctx = ((), *contexts, *contexts[1:], *((*c, num_units) for c in contexts))
    return all_ctx, depth_offsets, full_bo_parent, full_bo_weight, full_last_u, new_edges


def _build_base_topology(
    contexts: list[tuple[int, ...]],
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    ctx_to_id = {c: i for i, c in enumerate(contexts)}
    num_states = len(contexts)
    max_depth = max(len(c) for c in contexts)
    depth_offsets = np.zeros(max_depth + 2, dtype=_I32)
    for c in contexts:
        depth_offsets[len(c) + 1] += 1
    np.cumsum(depth_offsets, out=depth_offsets)
    bo_parent = np.full(num_states, -1, dtype=_I32)
    state_last_unit = np.full(num_states, -1, dtype=_I32)
    for cid in range(1, num_states):
        bo_parent[cid] = ctx_to_id[contexts[cid][1:]]
        state_last_unit[cid] = contexts[cid][-1]
    return depth_offsets, bo_parent, state_last_unit


def _validate_ngram_args(
    units: Sequence[str], order: int, discount: float, null_prior: float
) -> None:
    if type(order) is not int or not (1 <= order <= MAX_NGRAM_ORDER):
        raise ValueError(
            f"order must be an integer from 1 through {MAX_NGRAM_ORDER} (got {order!r})"
        )
    if not units:
        raise ValueError("units must be nonempty")
    if not (0.0 < discount < 1.0):
        raise ValueError("discount must lie strictly in (0, 1)")
    if not (0.0 <= null_prior <= MAX_NULL_FRACTION):
        raise ValueError(f"null_prior must lie in [0.0, {MAX_NULL_FRACTION}] (got {null_prior!r})")


def _pack_state_lists(
    num_states: int,
    num_units: int,
    bo_parent: NDArray[np.int32],
    state_last_unit: NDArray[np.int32],
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]]:
    bo_kids: list[list[int]] = [[] for _ in range(num_states)]
    unit_lists: list[list[int]] = [[] for _ in range(num_units)]
    for cid in range(1, num_states):
        bp = int(bo_parent[cid])
        if bp >= 0:
            bo_kids[bp].append(cid)
        lu = int(state_last_unit[cid])
        if lu >= 0:
            unit_lists[lu].append(cid)
    return (*_pack_index_lists(bo_kids), *_pack_index_lists(unit_lists))


def build_ngram_lm(
    unit_sequences: Sequence[Sequence[str]],
    units: Sequence[str],
    *,
    order: int = 6,
    max_states: int = 1024,
    continuous: bool = True,
    discount: float = 0.75,
    null_prior: float = 0.0,
    aux_sequences: Sequence[Sequence[str]] | None = None,
    primary_weight: int = 1,
    smoothing: Smoothing = "fixed",
    all_histories: bool = False,
) -> NgramLM:
    """Build a stochastic silent-backoff order-N automaton.

    Args:
        unit_sequences: Reference plaintext words already segmented into reading units.
        units: Ordered plaintext reading-unit vocabulary (length ``U``).
        order: Language-model n-gram order from 1 through 6 (default 6).
        max_states: Maximum automaton states ``M`` (always retains root + all ``U`` unigrams).
        continuous: If True (recommended for unspaced ciphers), train n-grams seamlessly
            across word boundaries; if False, reset context at each sequence boundary.
        discount: Absolute discount ``D`` in ``(0, 1)``.
        null_prior: Optional probability of emitting a context-preserving null unit ``""``
            (0.0 disables nulls; values in ``(0, 0.5]`` append ``""`` as the final unit).
        aux_sequences: Optional secondary reference sequences counted at weight 1 alongside
            ``unit_sequences`` (counted at ``primary_weight``) without inserting a seam.
        primary_weight: Positive integer count weight for ``unit_sequences`` (default 1).
        smoothing: Fixed absolute discount or modified Kneser-Ney with order-specific discounts.
        all_histories: Keep every raw history even if seen once, ignoring the cap.

    Returns:
        Immutable ``NgramLM`` ready for ``prepare_ngram`` and ``viterbi_decode_ngram``.

    Raises:
        ValueError: Invalid ``order``, empty ``units``, invalid ``null_prior``, invalid
            ``primary_weight``, or unknown unit.

    Examples:
        >>> lm = build_ngram_lm([("a", "b", "c")] * 10, ["a", "b", "c"], order=4)
        >>> lm.num_states >= 4 and lm.order == 4
        True
    """
    _validate_ngram_args(units, order, discount, null_prior)
    if type(primary_weight) is not int or primary_weight < 1:
        raise ValueError(f"primary_weight must be a positive integer (got {primary_weight!r})")

    unit_tuple = tuple(units)
    num_units = len(unit_tuple)
    u_to_id = {u: i for i, u in enumerate(unit_tuple)}
    encoded = _encode_sequences(unit_sequences, u_to_id)
    encoded_aux = None if aux_sequences is None else _encode_sequences(aux_sequences, u_to_id)
    counts, unigrams = _collect_ngram_counts(
        encoded,
        order,
        continuous=continuous,
        aux_sequences=encoded_aux,
        primary_weight=primary_weight,
    )
    base_cap = max(1 + num_units, max_states // 3) if null_prior > 0.0 else max_states
    contexts = (
        _all_histories(counts, num_units)
        if all_histories
        else _select_contexts(counts, num_units, order, base_cap)
    )
    bo_weight, edges = _compute_state_edges(
        contexts, counts, unigrams, num_units, discount, smoothing
    )

    if null_prior > 0.0:
        all_ctx, depth_offsets, bo_parent, bo_weight, state_last_unit, edges = _attach_null_states(
            contexts, bo_weight, edges, num_units, null_prior
        )
        unit_tuple = (*unit_tuple, "")
        num_units += 1
    else:
        all_ctx = tuple(contexts)
        depth_offsets, bo_parent, state_last_unit = _build_base_topology(contexts)

    num_states = len(all_ctx)
    max_depth = int(depth_offsets.size) - 2
    bo_child_offsets, bo_children, unit_state_offsets, unit_states = _pack_state_lists(
        num_states, num_units, bo_parent, state_last_unit
    )
    out_off, out_dst, out_prob = _build_csr(num_states, edges)
    in_off, in_src, in_prob = _build_csr(num_states, [(dst, src, p) for src, dst, p in edges])

    return NgramLM(
        units=unit_tuple,
        order=order,
        max_depth=max_depth,
        num_states=num_states,
        num_units=num_units,
        contexts=all_ctx,
        depth_offsets=depth_offsets,
        bo_parent=bo_parent,
        bo_weight=bo_weight,
        bo_child_offsets=bo_child_offsets,
        bo_children=bo_children,
        in_edge_offsets=in_off,
        in_src=in_src,
        in_prob=in_prob,
        out_edge_offsets=out_off,
        out_dst=out_dst,
        out_prob=out_prob,
        state_last_unit=state_last_unit,
        unit_state_offsets=unit_state_offsets,
        unit_states=unit_states,
        null_prior=float(null_prior),
    )


def _reweight_null_weights(
    lm: NgramLM, null_prob: float | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if null_prob is None:
        return lm.bo_weight, lm.out_prob
    if not (0.0 <= null_prob < 1.0):
        raise ValueError(f"null_prob must lie in [0.0, 1.0) (got {null_prob!r})")
    if lm.null_prior <= 0.0:
        if null_prob > 0.0:
            raise ValueError("null_prob > 0 requires an NgramLM built with null_prior > 0")
        return lm.bo_weight, lm.out_prob
    if null_prob == lm.null_prior:
        return lm.bo_weight, lm.out_prob
    base_m = lm.num_states // 3
    s_real = (1.0 - null_prob) / (1.0 - lm.null_prior)
    bo_w = lm.bo_weight.copy()
    bo_w[base_m + 1 : 2 * base_m] = 1.0 - null_prob
    out_p = lm.out_prob.copy()
    s0_lo, s0_hi = int(lm.out_edge_offsets[0]), int(lm.out_edge_offsets[1])
    s0_dst = lm.out_dst[s0_lo:s0_hi]
    out_p[s0_lo:s0_hi] = np.where(s0_dst == 2 * base_m, null_prob, out_p[s0_lo:s0_hi] * s_real)
    r_lo = int(lm.out_edge_offsets[base_m + 1])
    r_hi = int(lm.out_edge_offsets[2 * base_m])
    out_p[r_lo:r_hi] = null_prob
    return bo_w, out_p


def _lm_log_transition_matrix(
    lm: NgramLM, *, null_prob: float | None = None
) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    """Precompute dense ``log P(dst | state)`` backoff-resolved transition tables for Viterbi.

    For each state ``c`` and emitted unit ``u``, computes exact total probability into
    each destination state reachable by zero or more silent backoffs followed by one emit.
    """
    m = lm.num_states
    bo_w, out_p = _reweight_null_weights(lm, null_prob)
    # Exact backoff-collapsed transition probability: P_total(c -> dst)
    # Using exact silent-backoff DP: T[c, dst] = P_explicit(c -> dst) + bo_w[c] * T[bo[c], dst]
    trans = np.zeros((m, m), dtype=_F64)
    for c in range(m):
        bp = int(lm.bo_parent[c])
        if bp >= 0 and bo_w[c] > 0.0:
            trans[c] = bo_w[c] * trans[bp]
        for e in range(int(lm.out_edge_offsets[c]), int(lm.out_edge_offsets[c + 1])):
            trans[c, int(lm.out_dst[e])] += float(out_p[e])
    with np.errstate(divide="ignore"):
        log_t = np.where(trans > 0.0, np.log(trans), -math.inf)
    return log_t, lm.state_last_unit


def _viterbi_log_theta(
    theta_su: NDArray[np.float64],
    smoothing: float,
    unknown_log_prob: float,
    pin_mask: NDArray[np.bool_] | None,
) -> NDArray[np.float64]:
    del unknown_log_prob
    th = np.asarray(theta_su, dtype=_F64)
    if pin_mask is None:
        if smoothing > 0.0:
            th = (1.0 - smoothing) * th + smoothing / float(max(1, th.shape[0]))
        with np.errstate(divide="ignore"):
            return np.where(th > 0.0, np.log(th), -math.inf)
    pm = np.asarray(pin_mask, dtype=np.bool_)
    if smoothing > 0.0:
        allowed_cnt = np.maximum(pm.sum(axis=0, keepdims=True), 1).astype(_F64)
        th = np.where(pm, (1.0 - smoothing) * th + smoothing / allowed_cnt, 0.0)
    else:
        th = np.where(pm, th, 0.0)
    with np.errstate(divide="ignore"):
        return np.where(pm & (th > 0.0), np.log(th), -math.inf)


def _word_boundaries_for_run(run: str | list[str]) -> tuple[str, NDArray[np.int32]]:
    toks = run.split() if isinstance(run, str) else list(run)
    flat = "".join(toks)
    word_of = np.empty(len(flat), dtype=_I32)
    at = 0
    for wi, tok in enumerate(toks):
        word_of[at : at + len(tok)] = wi
        at += len(tok)
    return flat, word_of


_VITERBI_CSR_CACHE: list[tuple[NgramLM, float | None, str, tuple[object, ...]]] = []
_VITERBI_CSR_MAX: int = 8


def _cached_viterbi_csr_tensors(
    lm: NgramLM, null_prob: float | None, device: str
) -> tuple[object, object, object, object]:
    import torch

    for entry_lm, entry_np, entry_dev, tensors in _VITERBI_CSR_CACHE:
        if entry_lm is lm and entry_np == null_prob and entry_dev == device:
            return tensors[0], tensors[1], tensors[2], tensors[3]
    log_t, _ = _lm_log_transition_matrix(lm, null_prob=null_prob)
    log_t_t = np.ascontiguousarray(log_t.T)
    dst_idx, src_idx = np.nonzero(np.isfinite(log_t_t))
    counts = np.bincount(dst_idx, minlength=lm.num_states)
    v_off = np.r_[0, np.cumsum(counts)].astype(_I32)
    v_src = src_idx.astype(_I32)
    v_logp = log_t_t[dst_idx, src_idx].astype(_F64)
    dev = torch.device(device)
    tensors = (
        torch.tensor(np.ascontiguousarray(v_off), dtype=torch.int32, device=dev),
        torch.tensor(np.ascontiguousarray(v_src), dtype=torch.int32, device=dev),
        torch.tensor(np.ascontiguousarray(v_logp), dtype=torch.float64, device=dev),
        torch.tensor(np.ascontiguousarray(lm.state_last_unit), dtype=torch.int32, device=dev),
    )
    if len(_VITERBI_CSR_CACHE) >= _VITERBI_CSR_MAX:
        _VITERBI_CSR_CACHE.pop(0)
    _VITERBI_CSR_CACHE.append((lm, null_prob, device, tensors))
    return tensors


def _pack_unspaced_viterbi_window(
    text: str,
    code_ids: dict[str, int],
    max_code_length: int,
    unk_cid: int,
    word_of: NDArray[np.int32] | None,
) -> NDArray[np.int64]:
    n_len = len(text)
    win = np.full((n_len + 1, max_code_length + 1), -1, dtype=np.int64)
    for p in range(1, n_len + 1):
        wid_end = -1 if word_of is None else int(word_of[p - 1])
        max_w = p if p < max_code_length else max_code_length
        for w in range(1, max_w + 1):
            if word_of is not None and int(word_of[p - w]) != wid_end:
                break
            cid = code_ids.get(text[p - w : p])
            if cid is not None:
                win[p, w] = cid
            elif w == 1:
                win[p, 1] = unk_cid
    return win


def _pack_viterbi_runs(
    runs: Sequence[str] | Sequence[list[str]],
    code_ids: dict[str, int],
    max_code_length: int,
    boundaries: BoundaryMode,
    unk_cid: int,
) -> tuple[
    int,
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    NDArray[np.int64],
    list[str | list[str]],
]:
    eff_k = 1 if boundaries == "codes" else max_code_length
    win_parts: list[NDArray[np.int64]] = []
    lengths_list: list[int] = []
    raw_items: list[str | list[str]] = []
    for run in runs:
        if boundaries == "hidden":
            assert isinstance(run, str)
            win_parts.append(_pack_unspaced_viterbi_window(run, code_ids, eff_k, unk_cid, None))
            lengths_list.append(len(run))
            raw_items.append(run)
        elif boundaries == "words":
            flat, word_of = _word_boundaries_for_run(run)
            win_parts.append(_pack_unspaced_viterbi_window(flat, code_ids, eff_k, unk_cid, word_of))
            lengths_list.append(len(flat))
            raw_items.append(flat)
        else:
            toks = run.split() if isinstance(run, str) else list(run)
            win = np.full((len(toks) + 1, 2), -1, dtype=np.int64)
            for p, tok in enumerate(toks, start=1):
                win[p, 1] = code_ids.get(tok, unk_cid)
            win_parts.append(win)
            lengths_list.append(len(toks))
            raw_items.append(toks)
    lengths = np.asarray(lengths_list, dtype=np.int64)
    offsets = np.r_[0, np.cumsum(lengths + 1)].astype(np.int64)
    path_offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    windows = (
        np.concatenate(win_parts, axis=0) if win_parts else np.empty((0, eff_k + 1), dtype=np.int64)
    )
    return eff_k, offsets, lengths, path_offsets, windows, raw_items


def _unpack_viterbi_paths(
    raw_items: list[str | list[str]],
    boundaries: BoundaryMode,
    path_offsets: NDArray[np.int64],
    counts_np: NDArray[np.int32],
    widths_np: NDArray[np.int32],
    units_np: NDArray[np.int32],
    lm_units: tuple[str, ...],
) -> list[list[tuple[str, str]]]:
    paths: list[list[tuple[str, str]]] = []
    for r, item in enumerate(raw_items):
        cnt = int(counts_np[r])
        if cnt < 0:
            if boundaries == "codes":
                assert isinstance(item, list)
                paths.append([(tok, "?") for tok in item])
            else:
                assert isinstance(item, str)
                paths.append([(ch, "?") for ch in item])
            continue
        p_off = int(path_offsets[r])
        if boundaries == "codes":
            assert isinstance(item, list)
            paths.append([(item[i], lm_units[int(units_np[p_off + i])]) for i in range(cnt)])
        else:
            assert isinstance(item, str)
            out: list[tuple[str, str]] = []
            pos = 0
            for i in range(cnt):
                w = int(widths_np[p_off + i])
                out.append((item[pos : pos + w], lm_units[int(units_np[p_off + i])]))
                pos += w
            paths.append(out)
    return paths


def _viterbi_decode_native(
    lm: NgramLM,
    runs: Sequence[str] | Sequence[list[str]],
    code_ids: dict[str, int],
    log_th: NDArray[np.float64],
    *,
    max_code_length: int,
    boundaries: BoundaryMode,
    unknown_log_prob: float,
    null_prob: float | None,
    device: Literal["cpu", "cuda"],
) -> tuple[float, list[list[tuple[str, str]]]]:
    import torch

    from ._native import NativeArg, launch, max_shared_memory_bytes, recommended_workers

    if not runs:
        return 0.0, []
    unk_cid = int(log_th.shape[0])
    eff_k, offsets_np, lengths_np, path_off_np, windows_np, raw_items = _pack_viterbi_runs(
        runs, code_ids, max_code_length, boundaries, unk_cid
    )
    max_l = int(lengths_np.max()) if lengths_np.size > 0 else 0
    if max_l == 0:
        return 0.0, [[] for _ in runs]

    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device == "cuda"
        else torch.device("cpu")
    )
    v_off_t, v_src_t, v_logp_t, last_u_t = _cached_viterbi_csr_tensors(lm, null_prob, str(dev))
    assert isinstance(v_off_t, torch.Tensor)
    assert isinstance(v_src_t, torch.Tensor)
    assert isinstance(v_logp_t, torch.Tensor)
    assert isinstance(last_u_t, torch.Tensor)

    with torch.no_grad():
        unk_row = np.full((1, lm.num_units), unknown_log_prob, dtype=_F64)
        log_th_ext = torch.as_tensor(
            np.ascontiguousarray(np.vstack((log_th, unk_row))), dtype=torch.float64, device=dev
        )
        offsets_t = torch.as_tensor(offsets_np, dtype=torch.int64, device=dev)
        lengths_t = torch.as_tensor(lengths_np, dtype=torch.int64, device=dev)
        path_off_t = torch.as_tensor(path_off_np, dtype=torch.int64, device=dev)
        windows_t = torch.as_tensor(np.ascontiguousarray(windows_np), dtype=torch.int64, device=dev)

        num_runs = len(runs)
        m = lm.num_states
        ring_w = eff_k + 1
        vit_doubles = m + ring_w * m + ((ring_w * m) + 1) // 2
        smem_bytes = vit_doubles * 8
        use_smem = smem_bytes <= max_shared_memory_bytes(dev)
        per_worker_bytes = (max_l + 1) * m * 8 + (0 if use_smem else smem_bytes)
        workers = recommended_workers(
            dev, smem_bytes if use_smem else 32 * 1024, num_runs, bytes_per_worker=per_worker_bytes
        )
        block_x = 128 if m <= 512 else 256
        work_bp_state = torch.empty((workers, max_l + 1, m), dtype=torch.int32, device=dev)
        work_bp_width = torch.empty((workers, max_l + 1, m), dtype=torch.int32, device=dev)
        work_global_tmp = torch.empty(
            1 if use_smem else workers * vit_doubles, dtype=torch.float64, device=dev
        )
        total_l = int(path_off_np[-1])
        scores_out = torch.empty(num_runs, dtype=torch.float64, device=dev)
        out_counts = torch.empty(num_runs, dtype=torch.int32, device=dev)
        out_widths = torch.empty(max(1, total_l), dtype=torch.int32, device=dev)
        out_units = torch.empty(max(1, total_l), dtype=torch.int32, device=dev)

        args: dict[str, NativeArg] = {
            "num_runs": num_runs,
            "U": lm.num_units,
            "M": m,
            "S_ext": unk_cid + 1,
            "K": eff_k,
            "use_smem": int(use_smem),
            "max_L": max_l,
            "offsets": offsets_t,
            "lengths": lengths_t,
            "path_offsets": path_off_t,
            "windows": windows_t,
            "v_in_offsets": v_off_t,
            "v_in_src": v_src_t,
            "v_in_logp": v_logp_t,
            "state_last_unit": last_u_t,
            "log_theta_ext": log_th_ext,
            "work_bp_state": work_bp_state,
            "work_bp_width": work_bp_width,
            "work_global_tmp": work_global_tmp,
            "scores_out": scores_out,
            "out_counts": out_counts,
            "out_widths": out_widths,
            "out_units": out_units,
        }
        launch(dev, "fast_ngram_viterbi", workers, block_x, smem_bytes if use_smem else 0, args)

        scores_np = scores_out.cpu().numpy()
        counts_np = out_counts.cpu().numpy()
        widths_np = out_widths.cpu().numpy()
        units_np = out_units.cpu().numpy()

    total = float(sum(float(s) for s in scores_np))
    paths = _unpack_viterbi_paths(
        raw_items, boundaries, path_off_np, counts_np, widths_np, units_np, lm.units
    )
    return total, paths


def viterbi_decode_ngram(
    lm: NgramLM,
    runs: Sequence[str] | Sequence[list[str]],
    code_ids: dict[str, int],
    theta_su: NDArray[np.float64],
    *,
    max_code_length: int = 8,
    boundaries: BoundaryMode = "hidden",
    smoothing: float = 1e-6,
    unknown_log_prob: float = math.log(1e-6),
    pin_mask: NDArray[np.bool_] | None = None,
    null_prob: float | None = None,
    device: Literal["cpu", "cuda"] = "cpu",
) -> tuple[float, list[list[tuple[str, str]]]]:
    """Decode unspaced or spaced ciphertext runs using exact FP64 Order-N Viterbi.

    Supports widths 1 through 20 on both cipher and plaintext sides.

    Args:
        lm: Trained ``NgramLM`` automaton (order 1..6).
        runs: Sequence of unspaced strings (when ``boundaries == "hidden"``) or token
            lists (when ``boundaries in ("codes", "words")``).
        code_ids: Mapping from code string to column index in ``theta_su``.
        theta_su: Fitted key shaped ``(S, U)``.
        max_code_length: Maximum cipher glyphs per code (1..20).
        boundaries: ``"hidden"`` (unspaced) or ``"codes"``/``"words"`` (spaced tokens).
        smoothing: Small additive simplex floor applied only for held-out decoding.
        unknown_log_prob: Fallback log-probability for unseen single glyphs or tokens.
        pin_mask: Optional boolean array ``(S, U)`` where False forbids ``(code, unit)``
            assignments even under smoothing.
        null_prob: Optional learned null transition probability in ``[0.0, 1.0)`` overriding
            ``lm.null_prior`` during decoding.

    Returns:
        Tuple ``(total_score, paths)`` where each path is a list of ``(code, reading)`` pairs.

    Examples:
        >>> lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
        >>> th = np.array([[0.95, 0.05], [0.05, 0.95]], dtype=np.float64)
        >>> _, paths = viterbi_decode_ngram(lm, ["xyxy"], {"x": 0, "y": 1}, th, max_code_length=1)
        >>> "".join(r for _, r in paths[0])
        'abab'
    """
    validate_width(max_code_length, "max_code_length")
    log_th = _viterbi_log_theta(theta_su, smoothing, unknown_log_prob, pin_mask)
    return _viterbi_decode_native(
        lm,
        runs,
        code_ids,
        log_th,
        max_code_length=max_code_length,
        boundaries=boundaries,
        unknown_log_prob=unknown_log_prob,
        null_prob=null_prob,
        device=device,
    )
