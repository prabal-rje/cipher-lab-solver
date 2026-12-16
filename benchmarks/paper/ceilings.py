"""Exact theoretical representability ceiling calculators for EM and external SA solvers.

Computes exact upper bounds on held-out occurrence accuracy under each method's structural
constraints (reading inventory, null mode, supplied segmentation, and per-letter homophone
capacities) without any heuristic approximation.

File map:
- Typed records: ``CeilingReport``.
- Upstream SA capacity profiles: ``ctts_letter_capacities``, ``ct2_realized_capacities``.
- Exact bipartite capacity solver: ``max_weight_capacity_assignment``.
- Ceiling calculators: ``compute_em_ceiling``, ``compute_sa_ceiling``,
  ``compute_grade_b_single_letter_ceiling``.
"""

from __future__ import annotations

import unicodedata
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from typing import Final

from attrs import define

from .metrics import OccurrenceSpan
from .noise import NoisySpanMeta

# === Constants and typed records ===

# Exact upstream CrypToolProject/CTTS Cryptanalysis.MAX_HOMOPHONE_GROUP_SIZE table
# indexed by profile (1..7); index k inside row gives how many ranked letters get cap k.
_CTTS_GROUP_SIZES: Final[Mapping[int, tuple[int, ...]]] = {
    1: (-1, 26),
    2: (-1, 16, 10),
    3: (-1, 8, 8, 10),
    4: (-1, 5, 5, 6, 10),
    5: (-1, 4, 4, 4, 4, 10),
    6: (-1, 3, 3, 3, 3, 4, 10),
    7: (-1, 2, 2, 3, 3, 3, 3, 10),
}
_CTTS_VOWELS: Final[frozenset[str]] = frozenset("aeiouv")


@define(frozen=True, slots=True)
class CeilingReport:
    """Exact theoretical representability ceilings for one evaluated test stream."""

    structural_ceiling: float
    realized_ceiling: float
    structural_nonnull_ceiling: float | None
    realized_nonnull_ceiling: float | None
    aligned_span_share: float
    denominator: int
    nonnull_denominator: int
    method_note: str


# === Upstream SA capacity profiles ===


def ctts_letter_capacities(
    reference_words: Sequence[str], *, max_homophones: int = 7
) -> dict[str, int]:
    """Compute exact CTTS per-letter homophone capacities from reference frequencies.

    Matches upstream ``Cryptanalysis.java`` (commit ``d8b7d77b``): vowels ``a,e,i,o,u,v``
    rank ahead of consonants, ordered by descending reference count with alphabetical
    tie-breaking, then assigned capacities from ``max_homophones`` down to 1.

    Args:
        reference_words: Normalized reference prose words.
        max_homophones: CTTS profile in ``1..7`` (4 gives 73 slots, 7 gives 130 slots).

    Returns:
        Mapping ``{letter: max_homophone_slots}``.

    Examples:
        >>> caps = ctts_letter_capacities(["abcdefghijklmnopqrstuvwxyz"], max_homophones=7)
        >>> sum(caps.values()), caps["a"], min(caps.values())
        (130, 7, 1)
        >>> sum(ctts_letter_capacities(["abcdefghijklmnopqrstuvwxyz"], max_homophones=4).values())
        73
    """
    if max_homophones not in _CTTS_GROUP_SIZES:
        raise ValueError(f"CTTS max_homophones must lie in 1..7, got {max_homophones}")
    counts: Counter[str] = Counter()
    for word in reference_words:
        for ch in word.lower():
            if "a" <= ch <= "z":
                counts[ch] += 1
    p_list = sorted(counts)
    ranked = sorted(
        p_list,
        key=lambda ch: (0 if ch in _CTTS_VOWELS else 1, -counts[ch], ch),
    )
    row = _CTTS_GROUP_SIZES[max_homophones]
    caps: dict[str, int] = {}
    cursor = 0
    for mh in range(max_homophones, 0, -1):
        n_letters = row[mh]
        for _ in range(n_letters):
            if cursor >= len(ranked):
                return caps
            caps[ranked[cursor]] = mh
            cursor += 1
    return caps


def ct2_realized_capacities(key_string: str, *, use_nulls: bool) -> dict[str, int]:
    """Count realized per-letter (and optional null ``""``) slots in a CT2 key string.

    Examples:
        >>> ct2_realized_capacities("EEAT#", use_nulls=True)
        {'e': 2, 'a': 1, 't': 1, '': 1}
    """
    caps: dict[str, int] = {}
    for ch in key_string:
        if ch == "#":
            if use_nulls:
                caps[""] = caps.get("", 0) + 1
        elif ch.isalpha():
            low = ch.lower()
            caps[low] = caps.get(low, 0) + 1
    return caps


# === Exact maximum-weight capacity-bounded bipartite assignment ===


@define(slots=True)
class _FlowEdge:
    to: int
    rev: int
    cap: int
    cost: int


def _add_flow_edge(graph: list[list[_FlowEdge]], u: int, v: int, cap: int, cost: int) -> None:
    fwd = _FlowEdge(v, len(graph[v]), cap, cost)
    bwd = _FlowEdge(u, len(graph[u]), 0, -cost)
    graph[u].append(fwd)
    graph[v].append(bwd)


def _spfa_shortest_path(
    graph: list[list[_FlowEdge]], src: int, sink: int
) -> tuple[int, list[int], list[int]]:
    n = len(graph)
    inf = 10**18
    dist = [inf] * n
    prev_v = [-1] * n
    prev_e = [-1] * n
    in_q = [False] * n
    dist[src] = 0
    q: deque[int] = deque([src])
    in_q[src] = True
    while q:
        u = q.popleft()
        in_q[u] = False
        du = dist[u]
        for ei, edge in enumerate(graph[u]):
            if edge.cap > 0 and du + edge.cost < dist[edge.to]:
                dist[edge.to] = du + edge.cost
                prev_v[edge.to] = u
                prev_e[edge.to] = ei
                if not in_q[edge.to]:
                    q.append(edge.to)
                    in_q[edge.to] = True
    return dist[sink], prev_v, prev_e


def _build_flow_network(
    codes: Sequence[str],
    readings: Sequence[str],
    weights: Mapping[str, Mapping[str, int]],
    caps: Mapping[str, int] | None,
) -> tuple[list[list[_FlowEdge]], int, int]:
    src = 0
    code_off = 1
    read_off = code_off + len(codes)
    sink = read_off + len(readings)
    graph: list[list[_FlowEdge]] = [[] for _ in range(sink + 1)]
    r_idx = {r: read_off + i for i, r in enumerate(readings)}
    for ci, code in enumerate(codes):
        c_node = code_off + ci
        _add_flow_edge(graph, src, c_node, 1, 0)
        for reading, w in weights[code].items():
            if w > 0:
                _add_flow_edge(graph, c_node, r_idx[reading], 1, -w)
    for reading in readings:
        cap = len(codes) if caps is None else caps.get(reading, 0)
        if cap > 0:
            _add_flow_edge(graph, r_idx[reading], sink, cap, 0)
    return graph, src, sink


def _max_weight_general(
    weights: Mapping[str, Mapping[str, int]],
    caps: Mapping[str, int] | None,
) -> int:
    codes = sorted(weights)
    readings = sorted({r for rmap in weights.values() for r in rmap})
    if not codes or not readings:
        return 0
    graph, src, sink = _build_flow_network(codes, readings, weights, caps)
    total_cost = 0
    while True:
        path_cost, prev_v, prev_e = _spfa_shortest_path(graph, src, sink)
        if path_cost >= 0:
            break
        cur = sink
        while cur != src:
            u = prev_v[cur]
            ei = prev_e[cur]
            edge = graph[u][ei]
            edge.cap -= 1
            graph[cur][edge.rev].cap += 1
            cur = u
        total_cost += path_cost
    return -total_cost


def max_weight_capacity_assignment(
    weights: Mapping[str, Mapping[str, int]],
    caps: Mapping[str, int] | None,
) -> int:
    """Maximize weighted code-to-reading assignment under 1 reading/code and ``cap(u)`` limits.

    Uses exact greedy selection when every code has at most one positive-weight reading,
    and exact min-cost max-flow when any code has multiple readings (e.g. noisy substitutions).

    Examples:
        >>> w = {"c1": {"e": 10}, "c2": {"e": 5}, "c3": {"e": 3}, "c4": {"t": 4}}
        >>> max_weight_capacity_assignment(w, {"e": 2, "t": 1})
        19
        >>> poly = {"c1": {"a": 5, "b": 4}, "c2": {"a": 5}}
        >>> max_weight_capacity_assignment(poly, {"a": 1, "b": 1})
        9
    """
    is_monosemous = all(sum(1 for v in rmap.values() if v > 0) <= 1 for rmap in weights.values())
    if not is_monosemous:
        return _max_weight_general(weights, caps)
    by_reading: dict[str, list[int]] = {}
    for rmap in weights.values():
        for reading, w in rmap.items():
            if w > 0:
                by_reading.setdefault(reading, []).append(w)
    total = 0
    for reading, vals in by_reading.items():
        if caps is None:
            total += sum(vals)
        else:
            k = caps.get(reading, 0)
            if k > 0:
                vals.sort(reverse=True)
                total += sum(vals[:k])
    return total


# === Public ceiling calculators ===


def _safe_div(num: int, den: int) -> float | None:
    return None if den == 0 else float(num) / float(den)


def _span_key(sp: OccurrenceSpan) -> tuple[int, int, int]:
    return (sp.document, sp.start, sp.end)


def _eligible_code_reading_weights(
    gold_spans: Sequence[OccurrenceSpan],
    *,
    allowed_readings: frozenset[str] | None,
    aligned_spans: frozenset[tuple[int, int, int]] | None,
    train_vocab: frozenset[str] | None,
    nonnull_only: bool,
) -> tuple[dict[str, dict[str, int]], int]:
    weights: dict[str, dict[str, int]] = {}
    aligned_count = 0
    for sp in gold_spans:
        if nonnull_only and sp.reading == "":
            continue
        if aligned_spans is not None and _span_key(sp) not in aligned_spans:
            continue
        aligned_count += 1
        if train_vocab is not None and sp.code not in train_vocab:
            continue
        if allowed_readings is not None and sp.reading not in allowed_readings:
            continue
        rmap = weights.setdefault(sp.code, {})
        rmap[sp.reading] = rmap.get(sp.reading, 0) + 1
    return weights, aligned_count


def aligned_spans_from_offsets(
    token_offsets: Sequence[Sequence[tuple[int, int]]] | None,
) -> frozenset[tuple[int, int, int]] | None:
    """Convert per-document token ``(start, end)`` offsets into an aligned-span set.

    Examples:
        >>> sorted(aligned_spans_from_offsets([[(0, 2), (2, 4)]]) or ())
        [(0, 0, 2), (0, 2, 4)]
    """
    if token_offsets is None:
        return None
    return frozenset(
        (doc_id, start, end)
        for doc_id, doc_offs in enumerate(token_offsets)
        for start, end in doc_offs
    )


def surviving_original_spans(
    gold_spans: Sequence[OccurrenceSpan],
    gold_meta: Sequence[NoisySpanMeta] | None,
) -> tuple[OccurrenceSpan, ...]:
    """Filter out inserted noise spans so ceilings count surviving original events only.

    Examples:
        >>> sp = [OccurrenceSpan(0, 0, 2, "ab", "e"), OccurrenceSpan(0, 2, 4, "cd", "")]
        >>> meta = [NoisySpanMeta(0, "intact", "e"), NoisySpanMeta(None, "insert", "")]
        >>> len(surviving_original_spans(sp, meta))
        1
    """
    if gold_meta is None:
        return tuple(gold_spans)
    return tuple(
        sp for sp, m in zip(gold_spans, gold_meta, strict=True) if m.slip_kind != "insert"
    )


def compute_em_ceiling(
    gold_test_spans: Sequence[OccurrenceSpan],
    *,
    admitted_codes: Sequence[str],
    admitted_units: Sequence[str],
    allow_nulls: bool,
    aligned_spans: frozenset[tuple[int, int, int]] | None = None,
    original_total: int | None = None,
    original_nonnull: int | None = None,
    method_note: str = "joint_em",
) -> CeilingReport:
    """Compute exact structural and realized ceilings for Joint EM or Segment-then-EM.

    Examples:
        >>> g = [OccurrenceSpan(0, 0, 2, "ab", "e"), OccurrenceSpan(0, 2, 4, "cd", "")]
        >>> rep = compute_em_ceiling(
        ...     g, admitted_codes=["ab", "cd"], admitted_units=["e", ""], allow_nulls=True
        ... )
        >>> rep.structural_ceiling, rep.realized_ceiling
        (1.0, 1.0)
    """
    denom = len(gold_test_spans) if original_total is None else original_total
    nn_denom = (
        sum(1 for s in gold_test_spans if not s.is_null)
        if original_nonnull is None
        else original_nonnull
    )
    code_set = frozenset(admitted_codes)
    unit_set = frozenset(u for u in admitted_units if allow_nulls or u != "")
    struct_ok = 0
    real_ok = 0
    struct_nn = 0
    real_nn = 0
    aligned_all = 0
    for sp in gold_test_spans:
        is_aligned = aligned_spans is None or _span_key(sp) in aligned_spans
        if is_aligned:
            aligned_all += 1
        unit_ok = sp.reading in unit_set
        code_ok = sp.code in code_set
        if unit_ok and (aligned_spans is None or is_aligned):
            struct_ok += 1
            if not sp.is_null:
                struct_nn += 1
            if code_ok:
                real_ok += 1
                if not sp.is_null:
                    real_nn += 1
    return CeilingReport(
        structural_ceiling=1.0 if denom == 0 else float(struct_ok) / float(denom),
        realized_ceiling=1.0 if denom == 0 else float(real_ok) / float(denom),
        structural_nonnull_ceiling=_safe_div(struct_nn, nn_denom),
        realized_nonnull_ceiling=_safe_div(real_nn, nn_denom),
        aligned_span_share=1.0 if denom == 0 else float(aligned_all) / float(denom),
        denominator=denom,
        nonnull_denominator=nn_denom,
        method_note=method_note,
    )


def compute_sa_ceiling(
    gold_test_spans: Sequence[OccurrenceSpan],
    *,
    alphabet: str,
    train_vocab: Sequence[str],
    allow_nulls: bool,
    aligned_spans: frozenset[tuple[int, int, int]] | None = None,
    structural_caps: Mapping[str, int] | None = None,
    realized_caps: Mapping[str, int] | None = None,
    original_total: int | None = None,
    original_nonnull: int | None = None,
    method_note: str = "sa",
) -> CeilingReport:
    """Compute exact structural and realized ceilings for a single-letter SA baseline.

    Examples:
        >>> g = [OccurrenceSpan(0, 0, 1, "1", "e"), OccurrenceSpan(0, 1, 2, "2", "th")]
        >>> rep = compute_sa_ceiling(g, alphabet="et", train_vocab=["1", "2"], allow_nulls=False)
        >>> rep.structural_ceiling, rep.realized_ceiling
        (0.5, 0.5)
    """
    denom = len(gold_test_spans) if original_total is None else original_total
    nn_denom = (
        sum(1 for s in gold_test_spans if not s.is_null)
        if original_nonnull is None
        else original_nonnull
    )
    allowed = {ch.lower() for ch in alphabet if ch.isalpha()}
    if allow_nulls:
        allowed.add("")
    allowed_fs = frozenset(allowed)
    train_fs = frozenset(train_vocab)

    w_struct_all, aligned_all = _eligible_code_reading_weights(
        gold_test_spans,
        allowed_readings=allowed_fs,
        aligned_spans=aligned_spans,
        train_vocab=None,
        nonnull_only=False,
    )
    w_real_all, _ = _eligible_code_reading_weights(
        gold_test_spans,
        allowed_readings=allowed_fs,
        aligned_spans=aligned_spans,
        train_vocab=train_fs,
        nonnull_only=False,
    )
    w_struct_nn, _ = _eligible_code_reading_weights(
        gold_test_spans,
        allowed_readings=allowed_fs,
        aligned_spans=aligned_spans,
        train_vocab=None,
        nonnull_only=True,
    )
    w_real_nn, _ = _eligible_code_reading_weights(
        gold_test_spans,
        allowed_readings=allowed_fs,
        aligned_spans=aligned_spans,
        train_vocab=train_fs,
        nonnull_only=True,
    )

    eff_real_caps = realized_caps if realized_caps is not None else structural_caps
    s_all = max_weight_capacity_assignment(w_struct_all, structural_caps)
    r_all = max_weight_capacity_assignment(w_real_all, eff_real_caps)
    s_nn = max_weight_capacity_assignment(w_struct_nn, structural_caps)
    r_nn = max_weight_capacity_assignment(w_real_nn, eff_real_caps)
    return CeilingReport(
        structural_ceiling=1.0 if denom == 0 else float(s_all) / float(denom),
        realized_ceiling=1.0 if denom == 0 else float(r_all) / float(denom),
        structural_nonnull_ceiling=_safe_div(s_nn, nn_denom),
        realized_nonnull_ceiling=_safe_div(r_nn, nn_denom),
        aligned_span_share=1.0 if denom == 0 else float(aligned_all) / float(denom),
        denominator=denom,
        nonnull_denominator=nn_denom,
        method_note=method_note,
    )


def _orth_fold_reading(text: str) -> str:
    repl = (
        text.lower()
        .replace("\u0153", "oe")
        .replace("\u00e6", "ae")
        .replace("\u00df", "ss")
        .replace("\u017f", "s")
    )
    decomposed = unicodedata.normalize("NFKD", repl)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).replace(
        "v", "u"
    ).replace("j", "i")


def compute_grade_b_single_letter_ceiling(
    witness_key: Mapping[str, str],
    code_weights: Mapping[str, int],
    *,
    allow_nulls: bool = False,
) -> float | None:
    """Compute shared-denominator single-letter representability ceiling on a Grade-B witness.

    Normalizes readings with the same orthographic folding used by the historical key grader.

    Examples:
        >>> w = {"1": 6, "2": 2, "3": 2}
        >>> compute_grade_b_single_letter_ceiling({"1": "a", "2": "che", "3": ""}, w)
        0.6
        >>> compute_grade_b_single_letter_ceiling(
        ...     {"1": "a", "2": "che", "3": ""}, w, allow_nulls=True
        ... )
        0.8
    """
    if not witness_key:
        return None
    total_w = 0
    rep_w = 0
    for code, reading in witness_key.items():
        w = code_weights.get(code, 0)
        if w <= 0:
            continue
        total_w += w
        norm = _orth_fold_reading(reading)
        if len(norm) == 1 or (allow_nulls and norm == ""):
            rep_w += w
    return _safe_div(rep_w, total_w)
