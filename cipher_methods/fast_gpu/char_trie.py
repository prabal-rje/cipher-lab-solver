"""Pure-character 6-gram silent-backoff trie and compiled ``(C, Q)`` reading operator.

Decouples the character-level language model context state space (size ``C``, default 512)
from the plaintext reading inventory (size ``U``, arbitrary 31..2,500+ units), enforcing:
- Optional historical Latin orthographic folding (``v->u``, ``j->i``) applied consistently
  to both reference text and reading inventory.
- Optional word-boundary symbol ``"_"`` (M1) with strict nilpotency (``_ -> _`` zeroed on
  every space-ending context and surviving letter rows renormalized, so ``T_space^2 == 0``).
- Exact ``v1``-compatible stochastic landing for multi-letter units:
  ``T_u = T_{c1} @ bar_T_{c2} @ ... @ bar_T_{ck}`` with interior space excluded.
- Atomic width-1 background escape model ``b(g)`` with explicit ``<OOV>`` smoothing (M4).

File map:
- Normalization & reading deduplication: ``apply_ortho_fold``, ``deduplicate_reading_units``.
- Character 6-gram trie builder: ``CharTrieLM``, ``build_char_trie_lm``.
- Prefix-trie reading compiler: ``CompiledReadingOperator``, ``compile_reading_operator``.
- Atomic width-1 escape distribution: ``AtomicEscapeModel``, ``build_atomic_escape_model``.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from typing import Final, Literal

import numpy as np
from attrs import define
from numpy.typing import NDArray

from .ngram import MAX_NGRAM_ORDER, NgramLM, Smoothing, build_ngram_lm

SPACE_SYMBOL: Final[str] = "_"
"""Reserved word-boundary symbol in character-trie language models."""

DEFAULT_CHAR_CONTEXTS: Final[int] = 512
"""Default context budget ``C`` restoring active depth-5 histories alongside ``"_"``."""

type BoundaryMarkMode = Literal["off", "optional"]
type EscapeMode = Literal["off", "on"]
type OrthoFoldMode = Literal["none", "latin_uv_ij"]
type LmTopology = Literal["unit", "char_trie"]

_F64 = np.float64
_I32 = np.int32


# === Normalization & reading deduplication ===


def apply_ortho_fold(text: str, mode: OrthoFoldMode = "none") -> str:
    """Apply optional historical Latin orthographic folding (``v->u``, ``j->i``).

    Examples:
        >>> apply_ortho_fold("viva julia", "latin_uv_ij")
        'uiua iulia'
        >>> apply_ortho_fold("viva julia", "none")
        'viva julia'
    """
    if mode == "none":
        return text
    return text.replace("v", "u").replace("j", "i").replace("V", "U").replace("J", "I")


def _normalize_word_tokens(words: Sequence[str], *, fold: OrthoFoldMode) -> list[str]:
    out: list[str] = []
    for raw in words:
        w = apply_ortho_fold(raw.strip().lower(), fold)
        cleaned = "".join(ch for ch in w if ch != SPACE_SYMBOL and not ch.isspace())
        if cleaned:
            out.append(cleaned)
    return out


def _normalize_reading_unit(raw: str, fold: OrthoFoldMode) -> str | None:
    if raw == SPACE_SYMBOL:
        return None
    folded = apply_ortho_fold(raw.lower(), fold)
    if not folded:
        raise ValueError("Reading units must be nonempty strings (null is appended separately)")
    if SPACE_SYMBOL in folded:
        raise ValueError(f"Multi-character reading unit {raw!r} cannot contain {SPACE_SYMBOL!r}")
    return folded


def deduplicate_reading_units(
    units: Sequence[str],
    *,
    fold: OrthoFoldMode = "none",
    boundary_marks: BoundaryMarkMode = "optional",
) -> tuple[str, ...]:
    """Fold and deduplicate plaintext reading units consistently before computing MDL fees.

    Ensures single characters appear before multi-character readings, inserts
    ``SPACE_SYMBOL`` when ``boundary_marks == "optional"``, and rejects multi-character
    readings containing ``SPACE_SYMBOL``.

    Examples:
        >>> deduplicate_reading_units(
        ...     ["a", "v", "u", "va", "ua"], fold="latin_uv_ij", boundary_marks="optional"
        ... )
        ('a', 'u', '_', 'ua')
    """
    singles: list[str] = []
    multis: list[str] = []
    seen: set[str] = set()
    for raw in units:
        folded = _normalize_reading_unit(raw, fold)
        if folded is None or folded in seen:
            continue
        seen.add(folded)
        (singles if len(folded) == 1 else multis).append(folded)
    if not singles:
        raise ValueError("Reading unit inventory must contain at least one single-letter symbol")
    if boundary_marks == "optional":
        return (*singles, SPACE_SYMBOL, *multis)
    return (*singles, *multis)


def _resolve_v2_width_cap(
    width: int,
    by_len_override: dict[int, int],
    per_len_override: int | None,
    top_w2: int,
    top_w3: int,
    top_w4_plus: int,
) -> int:
    if width in by_len_override:
        return max(0, int(by_len_override[width]))
    if per_len_override is not None:
        return max(0, int(per_len_override))
    if width == 2:
        return max(0, int(top_w2))
    if width == 3:
        return max(0, int(top_w3))
    return max(0, int(top_w4_plus))


def _top_width_substrings(
    word_counts: Counter[str], width: int, cap: int, min_word_cnt: int
) -> list[str]:
    sub_counts: Counter[str] = Counter()
    for word, cnt in word_counts.items():
        w_len = len(word)
        if w_len < width:
            continue
        for pos in range(w_len - width + 1):
            sub_counts[word[pos : pos + width]] += cnt
    ranked = sorted(sub_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    picked = [s for s, _ in ranked[:cap]]
    if min_word_cnt > 0:
        frequent_words = sorted(
            (w for w, c in word_counts.items() if len(w) == width and c >= min_word_cnt),
            key=lambda w: (-word_counts[w], w),
        )
        picked.extend(frequent_words)
    return picked


def build_v2_reading_inventory(
    reference_words: Sequence[str],
    *,
    max_unit_length: int,
    ortho_fold: OrthoFoldMode = "none",
    boundary_marks: BoundaryMarkMode = "optional",
    top_width2: int = 120,
    top_width3: int = 120,
    top_width4_plus: int = 2,
    whole_word_min_share: float = 0.02,
    plain_units_per_length: int | None = None,
    plain_units_by_length: Sequence[tuple[int, int]] | None = None,
) -> tuple[str, ...]:
    """Build the frozen v2 reading inventory from folded reference words (token-weighted).

    Folds words via ``ortho_fold`` BEFORE counting, keeps every observed single letter,
    keeps top ``top_width2`` (default 120) substrings at width 2, top ``top_width3``
    (default 120) at width 3, top ``top_width4_plus`` (default 2) at widths ``4..K_p``,
    plus every whole word at or above ``whole_word_min_share`` (default 2%) at every
    eligible width, with lexicographical spelling tie-breaker. Deduplicates before fees.

    Examples:
        >>> inv = build_v2_reading_inventory(["che", "per", "che"] * 5, max_unit_length=3)
        >>> "ch" in inv and "che" in inv and "_" in inv
        True
    """
    norm_words = _normalize_word_tokens(reference_words, fold=ortho_fold)
    if not norm_words:
        raise ValueError("reference_words must contain at least one nonempty word")
    singles = sorted({ch for w in norm_words for ch in w})
    by_len_override = dict(plain_units_by_length) if plain_units_by_length is not None else {}
    chosen: list[str] = list(singles)
    if max_unit_length >= 2:
        word_counts = Counter(norm_words)
        n_words = float(len(norm_words))
        min_word_cnt = math.ceil(whole_word_min_share * n_words) if whole_word_min_share > 0 else 0
        for width in range(2, max_unit_length + 1):
            cap = _resolve_v2_width_cap(
                width,
                by_len_override,
                plain_units_per_length,
                top_width2,
                top_width3,
                top_width4_plus,
            )
            chosen.extend(_top_width_substrings(word_counts, width, cap, min_word_cnt))
    return deduplicate_reading_units(chosen, fold=ortho_fold, boundary_marks=boundary_marks)


def reading_inventory_hash(units: Sequence[str]) -> str:
    """Return canonical SHA-256 hex digest of a realized reading inventory.

    Examples:
        >>> len(reading_inventory_hash(["a", "b"]))
        64
    """
    return hashlib.sha256("\n".join(units).encode("utf-8")).hexdigest()


# === Character 6-gram trie builder ===


@define(frozen=True, slots=True)
class CharTrieLM:
    """Resolved character-level silent-backoff absolute-discounting automaton.

    Invariants:
        - ``contexts[0] == ()`` (root).
        - ``char_trans`` has shape ``(A, C, C)`` where ``char_trans[a, h, d]`` is the exact
          backoff-resolved probability of emitting character ``alphabet[a]`` from context
          ``h`` and landing in context ``d``.
        - Every context ``h`` has ``sum_{a, d} char_trans[a, h, d] == 1.0``.
        - When ``space_id >= 0`` (``boundary_marks == "optional"``):
          - ``ctx_ends_with_space[h]`` is True iff ``contexts[h]`` ends with ``space_id``.
          - Every space-ending context has ``char_trans[space_id, h, :] == 0``,
            guaranteeing strict nilpotency ``T_space @ T_space == 0``.
          - ``interior_char_trans[a, h, d] = char_trans[a, h, d] / (1 - b_h)`` for letters
            ``a != space_id`` where ``b_h = sum_d char_trans[space_id, h, d]``.

    Examples:
        >>> lm = build_char_trie_lm(["aba", "bab"] * 6, order=3, max_contexts=32)
        >>> lm.space_id >= 0 and lm.num_contexts <= 32
        True
    """

    alphabet: tuple[str, ...]
    order: int
    num_contexts: int
    contexts: tuple[tuple[int, ...], ...]
    space_id: int
    boundary_marks: BoundaryMarkMode
    ortho_fold: OrthoFoldMode
    ctx_ends_with_space: NDArray[np.bool_]
    char_trans: NDArray[np.float64]  # (A, C, C)
    interior_char_trans: NDArray[np.float64]  # (A, C, C)
    effective_depth: int
    active_max_order_contexts: int


def _resolve_ngram_char_transitions(ng: NgramLM) -> NDArray[np.float64]:
    """Compute exact backoff-resolved ``(A, C, C)`` transition tensor ``T_c[h, d]``."""
    c_cnt = ng.num_states
    num_chars = ng.num_units
    full_trans = np.zeros((c_cnt, c_cnt), dtype=_F64)
    for cid in range(c_cnt):
        bp = int(ng.bo_parent[cid])
        bw = float(ng.bo_weight[cid])
        if bp >= 0 and bw > 0.0:
            full_trans[cid] = bw * full_trans[bp]
        lo = int(ng.out_edge_offsets[cid])
        hi = int(ng.out_edge_offsets[cid + 1])
        for ei in range(lo, hi):
            full_trans[cid, int(ng.out_dst[ei])] += float(ng.out_prob[ei])

    char_trans = np.zeros((num_chars, c_cnt, c_cnt), dtype=_F64)
    for dst in range(1, c_cnt):
        ch = int(ng.state_last_unit[dst])
        char_trans[ch, :, dst] = full_trans[:, dst]
    return char_trans


def _enforce_no_double_space(
    char_trans: NDArray[np.float64],
    ctx_ends_with_space: NDArray[np.bool_],
    space_id: int,
) -> NDArray[np.float64]:
    """Zero ``_ -> _`` on every space-ending context and renormalize surviving letter mass."""
    if space_id < 0:
        return char_trans
    out = char_trans.copy()
    for h in range(out.shape[1]):
        if not bool(ctx_ends_with_space[h]):
            continue
        out[space_id, h, :] = 0.0
        surviving = float(out[:, h, :].sum())
        if not (surviving > 0.0 and math.isfinite(surviving)):
            raise RuntimeError(f"Space-ending context {h} has zero surviving letter mass")
        out[:, h, :] /= surviving
    t_space = out[space_id]
    if float(np.abs(t_space @ t_space).max()) > 1e-14:
        raise RuntimeError("Nilpotency invariant T_space^2 == 0 violated after grammar projection")
    return out


def _build_interior_transitions(
    char_trans: NDArray[np.float64], space_id: int
) -> NDArray[np.float64]:
    """Condition interior multi-letter transitions on non-space: ``T_c[h, d] / (1 - b_h)``."""
    if space_id < 0:
        return char_trans.copy()
    out = char_trans.copy()
    b_h = out[space_id].sum(axis=1)  # (C,)
    out[space_id] = 0.0
    for h in range(out.shape[1]):
        letter_mass = 1.0 - float(b_h[h])
        if letter_mass > 1e-15:
            out[:, h, :] /= letter_mass
        else:
            out[:, h, :] = 0.0
    return out


def _count_active_deep_contexts(
    contexts: tuple[tuple[int, ...], ...],
    char_trans: NDArray[np.float64],
    order: int,
) -> tuple[int, int]:
    """Report max context depth and how many depth-(order-1) contexts differ from their suffix."""
    ctx_to_id = {c: i for i, c in enumerate(contexts)}
    max_d = max((len(c) for c in contexts), default=0)
    target_d = order - 1
    active_deep = 0
    for cid, ctx in enumerate(contexts):
        if len(ctx) != target_d or target_d == 0:
            continue
        par = ctx_to_id[ctx[1:]]
        p_child = char_trans[:, cid, :].sum(axis=1)
        p_par = char_trans[:, par, :].sum(axis=1)
        if float(np.abs(p_child - p_par).max()) > 1e-12:
            active_deep += 1
    return max_d, active_deep


def _resolve_alphabet(
    norm_words: list[str],
    *,
    alphabet: Sequence[str] | None,
    ortho_fold: OrthoFoldMode,
    boundary_marks: BoundaryMarkMode,
) -> tuple[tuple[str, ...], int]:
    if alphabet is None:
        letters = sorted({ch for w in norm_words for ch in w})
    else:
        letters = list(
            dict.fromkeys(
                apply_ortho_fold(ch.lower(), ortho_fold) for ch in alphabet if ch != SPACE_SYMBOL
            )
        )
        if not letters or any(len(ch) != 1 for ch in letters):
            raise ValueError("alphabet must contain single-character letters only")
    if boundary_marks == "optional":
        return (*letters, SPACE_SYMBOL), len(letters)
    return tuple(letters), -1


def _build_token_sequences(
    norm_words: list[str],
    alpha_tuple: tuple[str, ...],
    *,
    boundary_marks: BoundaryMarkMode,
) -> list[list[str]]:
    allowed = set(alpha_tuple)
    if boundary_marks == "optional":
        joined: list[str] = []
        for w in norm_words:
            chars = [ch for ch in w if ch in allowed]
            if not chars:
                continue
            if joined:
                joined.append(SPACE_SYMBOL)
            joined.extend(chars)
        return [joined] if joined else []
    seqs = [[ch for ch in w if ch in allowed] for w in norm_words]
    return [s for s in seqs if s]


def _encode_one_work_tokens(
    work_words: Sequence[str],
    allowed: set[str],
    *,
    ortho_fold: OrthoFoldMode,
    boundary_marks: BoundaryMarkMode,
) -> list[str]:
    norm_w = _normalize_word_tokens(work_words, fold=ortho_fold)
    if not norm_w:
        return []
    if boundary_marks != "optional":
        return [ch for w in norm_w for ch in w if ch in allowed]
    joined: list[str] = []
    for w in norm_w:
        chars = [ch for ch in w if ch in allowed]
        if not chars:
            continue
        if joined:
            joined.append(SPACE_SYMBOL)
        joined.extend(chars)
    return joined


def _build_work_token_sequences(
    work_word_lists: Sequence[Sequence[str]],
    alpha_tuple: tuple[str, ...],
    *,
    ortho_fold: OrthoFoldMode,
    boundary_marks: BoundaryMarkMode,
) -> list[list[str]]:
    allowed = set(alpha_tuple)
    seqs = [
        _encode_one_work_tokens(
            wlist, allowed, ortho_fold=ortho_fold, boundary_marks=boundary_marks
        )
        for wlist in work_word_lists
    ]
    return [s for s in seqs if s]


def build_char_trie_lm(
    reference_words: Sequence[str],
    *,
    order: int = 6,
    max_contexts: int = DEFAULT_CHAR_CONTEXTS,
    discount: float = 0.75,
    boundary_marks: BoundaryMarkMode = "optional",
    ortho_fold: OrthoFoldMode = "none",
    alphabet: Sequence[str] | None = None,
    continuous: bool = True,
    work_word_lists: Sequence[Sequence[str]] | None = None,
    smoothing: Smoothing = "fixed",
    all_histories: bool = False,
) -> CharTrieLM:
    """Build a pure-character silent-backoff absolute-discounting order-N trie.

    Args:
        reference_words: Plaintext reference words (spaces between words are inserted as
            ``"_"`` when ``boundary_marks == "optional"``).
        order: Character n-gram order from 1 through 6 (default 6).
        max_contexts: Maximum number of context states ``C`` (default 512).
        discount: Absolute discount ``D`` in ``(0, 1)``.
        boundary_marks: ``"optional"`` includes ``"_"`` with strict ``_ -> _`` forbidden;
            ``"off"`` trains on stripped letter sequences matching ``v1`` singleton LMs.
        ortho_fold: ``"none"`` or ``"latin_uv_ij"`` (``v->u``, ``j->i``).
        alphabet: Optional explicit letter alphabet (excluding ``"_"``) to pin symbol order.
        continuous: Join stripped words into one continuous character stream when
            ``boundary_marks == "off"`` (matching ``v1`` ``continuous=True``).
        work_word_lists: Optional per-work word lists; when provided, preserves within-work
            character order and resets n-gram contexts strictly at work boundaries.
        smoothing: Raw fixed discount or modified Kneser-Ney continuation estimates.
        all_histories: Include singleton histories and ignore the context cap.

    Returns:
        Frozen ``CharTrieLM`` with stochastic character transitions and ``T_space^2 == 0``.

    Examples:
        >>> lm = build_char_trie_lm(["a", "a", "a", "a"], order=3, max_contexts=16)
        >>> float(lm.char_trans[lm.space_id, lm.ctx_ends_with_space].sum())
        0.0
    """
    if type(order) is not int or not (1 <= order <= MAX_NGRAM_ORDER):
        raise ValueError(f"order must be in 1..{MAX_NGRAM_ORDER} (got {order!r})")
    if not (0.0 < discount < 1.0):
        raise ValueError("discount must lie strictly in (0, 1)")
    flat_words = (
        [w for work in work_word_lists for w in work]
        if work_word_lists is not None
        else list(reference_words)
    )
    norm_words = _normalize_word_tokens(flat_words, fold=ortho_fold)
    if not norm_words:
        raise ValueError("reference_words must contain at least one nonempty word")
    alpha_tuple, space_id = _resolve_alphabet(
        norm_words, alphabet=alphabet, ortho_fold=ortho_fold, boundary_marks=boundary_marks
    )
    if work_word_lists is not None:
        sequences = _build_work_token_sequences(
            work_word_lists, alpha_tuple, ortho_fold=ortho_fold, boundary_marks=boundary_marks
        )
        ng_continuous = False
    else:
        sequences = _build_token_sequences(norm_words, alpha_tuple, boundary_marks=boundary_marks)
        ng_continuous = boundary_marks == "optional" or continuous
    ng = build_ngram_lm(
        sequences,
        alpha_tuple,
        order=order,
        max_states=max_contexts,
        continuous=ng_continuous,
        discount=discount,
        smoothing=smoothing,
        all_histories=all_histories,
        null_prior=0.0,
    )
    char_trans = _resolve_ngram_char_transitions(ng)
    ctx_ends_space = np.array(
        [bool(ctx) and ctx[-1] == space_id for ctx in ng.contexts], dtype=np.bool_
    )
    char_trans = _enforce_no_double_space(char_trans, ctx_ends_space, space_id)
    row_sums = char_trans.sum(axis=(0, 2))
    if not bool(np.allclose(row_sums, 1.0, atol=1e-13)):
        err = float(np.abs(row_sums - 1.0).max())
        raise RuntimeError(f"Character transition rows not stochastic: max err {err}")
    interior = _build_interior_transitions(char_trans, space_id)
    eff_depth, active_deep = _count_active_deep_contexts(ng.contexts, char_trans, order)
    return CharTrieLM(
        alphabet=alpha_tuple,
        order=order,
        num_contexts=ng.num_states,
        contexts=ng.contexts,
        space_id=space_id,
        boundary_marks=boundary_marks,
        ortho_fold=ortho_fold,
        ctx_ends_with_space=ctx_ends_space,
        char_trans=char_trans,
        interior_char_trans=interior,
        effective_depth=eff_depth,
        active_max_order_contexts=active_deep,
    )


# === Prefix-trie (C, Q) reading compiler ===


@define(frozen=True, slots=True)
class CompiledReadingOperator:
    """Compiled rectangular ``(C, Q)`` stochastic operator for arbitrary reading inventories.

    Layout:
        - Lexical units occupy indices ``0 .. num_lexical_units - 1`` (single letters,
          optional ``"_"`` at ``space_unit``, and multi-letter strings).
        - Optional null unit ``""`` occupies ``null_unit = num_lexical_units`` (not in ``Q``).
        - Escape ``"#"`` is NOT in ``units``, has zero PR1 tilt, and is excluded from ``|U|``.
        - ``p0`` has shape ``(Q, C)`` where slot ``q`` belongs to ``(slot_unit[q], slot_dst[q])``
          and ``p0[q, h] = T_u[h, d]`` under ``v1``-compatible stochastic landing.
        - ``a_unit`` has shape ``(num_lexical_units, C)`` with ``a_unit[u, h] = (T_u 1)_h``.

    Examples:
        >>> lm = build_char_trie_lm(["che", "chi", "per"] * 8, order=3, max_contexts=32)
        >>> op = compile_reading_operator(lm, ["c", "e", "h", "i", "p", "r", "ch", "che"])
        >>> op.num_contexts == lm.num_contexts and op.num_slots >= op.num_lexical_units
        True
    """

    lm: CharTrieLM
    units: tuple[str, ...]
    num_lexical_units: int
    num_units: int
    num_contexts: int
    num_slots: int
    space_unit: int
    null_unit: int
    is_multi_unit: NDArray[np.bool_]  # (num_lexical_units,)
    ctx_ends_with_space: NDArray[np.bool_]  # (C,)
    t_space: NDArray[np.float64]  # (C, C)
    p0: NDArray[np.float64]  # (Q, C)
    a_unit: NDArray[np.float64]  # (num_lexical_units, C)
    slot_unit: NDArray[np.int32]  # (Q,)
    slot_dst: NDArray[np.int32]  # (Q,)
    unit_slot_offsets: NDArray[np.int32]  # (num_lexical_units + 1,)
    dst_slot_offsets: NDArray[np.int32]  # (C + 1,)
    dst_slot_indices: NDArray[np.int32]  # (Q,)


def _collect_sorted_prefixes(lexical_units: tuple[str, ...]) -> list[str]:
    needed: set[str] = set()
    for u in lexical_units:
        for k in range(1, len(u) + 1):
            needed.add(u[:k])
    return sorted(needed, key=lambda s: (len(s), s))


def _compile_unit_matrices_via_prefix_trie(
    lm: CharTrieLM, lexical_units: tuple[str, ...]
) -> list[NDArray[np.float64]]:
    """Compute exact ``T_u = T_{c1} @ bar_T_{c2} @ ... @ bar_T_{ck}`` sharing prefix products."""
    c_to_id = {ch: i for i, ch in enumerate(lm.alphabet)}
    cache: dict[str, NDArray[np.float64]] = {ch: lm.char_trans[cid] for ch, cid in c_to_id.items()}
    for prefix in _collect_sorted_prefixes(lexical_units):
        if prefix in cache:
            continue
        last_ch = prefix[-1]
        if last_ch not in c_to_id:
            raise ValueError(f"Character {last_ch!r} in reading {prefix!r} missing from CharTrieLM")
        cache[prefix] = cache[prefix[:-1]] @ lm.interior_char_trans[c_to_id[last_ch]]
    return [cache[u] for u in lexical_units]


def _positive_products(lm: CharTrieLM, units: tuple[str, ...]) -> Iterator[NDArray[np.float64]]:
    """Keep only destinations ending in the last character, then expand one unit at a time."""
    ids = {c: i for i, c in enumerate(lm.alphabet)}
    columns = {c: np.flatnonzero(lm.char_trans[i].max(axis=0) > 0) for c, i in ids.items()}
    products = {c: lm.char_trans[i][:, columns[c]] for c, i in ids.items()}
    for prefix in _collect_sorted_prefixes(units):
        if prefix in products:
            continue
        last = prefix[-1]
        if last not in ids:
            raise ValueError(f"Character {last!r} missing from CharTrieLM")
        block = lm.interior_char_trans[ids[last]][np.ix_(columns[prefix[-2]], columns[last])]
        products[prefix] = products[prefix[:-1]] @ block
    for unit in units:
        mat = np.zeros((lm.num_contexts, lm.num_contexts), dtype=_F64)
        mat[:, columns[unit[-1]]] = products[unit]
        yield mat


def _pack_compiled_slots(
    unit_mats: Iterable[NDArray[np.float64]], num_contexts: int, u_lex: int
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
]:
    a_unit = np.zeros((u_lex, num_contexts), dtype=_F64)
    p0_rows: list[NDArray[np.float64]] = []
    slot_u: list[int] = []
    slot_d: list[int] = []
    u_off = np.zeros(u_lex + 1, dtype=_I32)
    dst_buckets: list[list[int]] = [[] for _ in range(num_contexts)]
    for u, mat in enumerate(unit_mats):
        a_unit[u] = mat.sum(axis=1)
        col_active = np.flatnonzero(mat.max(axis=0) > 0.0)
        for d in col_active.tolist():
            q_id = len(p0_rows)
            p0_rows.append(np.ascontiguousarray(mat[:, d], dtype=_F64))
            slot_u.append(u)
            slot_d.append(int(d))
            dst_buckets[int(d)].append(q_id)
        u_off[u + 1] = len(p0_rows)
    p0 = np.stack(p0_rows, axis=0) if p0_rows else np.zeros((0, num_contexts), dtype=_F64)
    dst_off = np.zeros(num_contexts + 1, dtype=_I32)
    dst_idx: list[int] = []
    for d, items in enumerate(dst_buckets):
        dst_idx.extend(items)
        dst_off[d + 1] = len(dst_idx)
    return (
        p0,
        a_unit,
        np.asarray(slot_u, dtype=_I32),
        np.asarray(slot_d, dtype=_I32),
        u_off,
        dst_off,
        np.asarray(dst_idx, dtype=_I32),
    )


def compile_reading_operator(
    lm: CharTrieLM,
    reading_units: Sequence[str],
    *,
    allow_nulls: bool = True,
    compact_products: bool = False,
) -> CompiledReadingOperator:
    """Compile arbitrary reading inventory ``U`` onto ``lm`` into rectangular ``(C, Q)`` form.

    Applies ``lm.ortho_fold`` and ``lm.boundary_marks`` consistently to ``reading_units`` so
    every single letter in ``lm.alphabet`` is covered and duplicates are collapsed before fees.

    Examples:
        >>> lm = build_char_trie_lm(["aba", "bab"] * 6, order=3, max_contexts=16)
        >>> op = compile_reading_operator(lm, ["a", "b", "ab"], allow_nulls=True)
        >>> op.units, op.null_unit, op.space_unit
        (('a', 'b', '_', 'ab', ''), 4, 2)
    """
    base_letters = [ch for ch in lm.alphabet if ch != SPACE_SYMBOL]
    lex_units = deduplicate_reading_units(
        (*base_letters, *reading_units),
        fold=lm.ortho_fold,
        boundary_marks=lm.boundary_marks,
    )
    unit_mats = (
        _positive_products(lm, lex_units)
        if compact_products
        else _compile_unit_matrices_via_prefix_trie(lm, lex_units)
    )
    p0, a_unit, slot_u, slot_d, u_off, dst_off, dst_idx = _pack_compiled_slots(
        unit_mats, lm.num_contexts, len(lex_units)
    )
    space_unit = lex_units.index(SPACE_SYMBOL) if lm.space_id >= 0 else -1
    t_space = (
        lm.char_trans[lm.space_id].copy()
        if lm.space_id >= 0
        else np.zeros((lm.num_contexts, lm.num_contexts), dtype=_F64)
    )
    is_multi = np.array([len(u) >= 2 for u in lex_units], dtype=np.bool_)
    singleton_sum = a_unit[~is_multi].sum(axis=0)
    if not bool(np.allclose(singleton_sum, 1.0, atol=1e-13)):
        raise RuntimeError(
            f"Singleton reading probabilities failed to sum to 1.0: "
            f"max err {float(np.abs(singleton_sum - 1.0).max())}"
        )
    all_units = (*lex_units, "") if allow_nulls else lex_units
    null_unit = len(lex_units) if allow_nulls else -1
    return CompiledReadingOperator(
        lm=lm,
        units=all_units,
        num_lexical_units=len(lex_units),
        num_units=len(all_units),
        num_contexts=lm.num_contexts,
        num_slots=int(p0.shape[0]),
        space_unit=space_unit,
        null_unit=null_unit,
        is_multi_unit=is_multi,
        ctx_ends_with_space=lm.ctx_ends_with_space,
        t_space=t_space,
        p0=p0,
        a_unit=a_unit,
        slot_unit=slot_u,
        slot_dst=slot_d,
        unit_slot_offsets=u_off,
        dst_slot_offsets=dst_off,
        dst_slot_indices=dst_idx,
    )


# === Atomic width-1 escape distribution (M4) ===


@define(frozen=True, slots=True)
class AtomicEscapeModel:
    """Frozen smoothed atomic width-1 background glyph distribution ``b(g)``.

    Guarantees ``sum_{g in train_alphabet} b(g) + oov_prob == 1.0`` and zero escape mass
    on spans of width ``>= 2``.

    Examples:
        >>> esc = build_atomic_escape_model(["0101"])
        >>> round(esc.prob("0") + esc.prob("1") + esc.oov_prob, 12)
        1.0
    """

    probs: dict[str, float]
    oov_prob: float
    alpha: float
    train_glyphs: int
    oov_glyph: str = "\x1f"

    def prob(self, glyph: str) -> float:
        """Return strictly positive atomic escape probability ``b(glyph)``.

        All glyphs outside ``probs`` map to one collapsed ``<OOV>`` bucket of mass ``oov_prob``
        so ``sum_{g in train_alphabet} b(g) + b(<OOV>) == 1.0``.
        """
        if len(glyph) != 1:
            return 0.0
        return self.probs.get(glyph, self.oov_prob)

    def run_probs(self, glyphs: str) -> NDArray[np.float64]:
        """Return length-``L`` array ``[b(glyphs[0]), ..., b(glyphs[L-1])]``."""
        return np.array([self.prob(ch) for ch in glyphs], dtype=_F64)

    def log_floor(self, passages: Sequence[str]) -> float:
        """Exact memoryless atomic digit floor ``sum_{p, i} log b(x_{p,i})``."""
        total = 0.0
        for p in passages:
            for ch in p:
                if not ch.isspace():
                    total += math.log(self.prob(ch))
        return total


def _pick_disjoint_oov_glyph(observed: Sequence[str]) -> str:
    obs_set = set(observed)
    for cand in ("\x1f", "\u00a4", "?", "~", "\u2423"):
        if cand not in obs_set:
            return cand
    for code in range(0xE000, 0xF8FF):
        ch = chr(code)
        if ch not in obs_set:
            return ch
    raise RuntimeError("Unable to allocate a disjoint single-character OOV symbol")


def build_atomic_escape_model(
    train_passages: Sequence[str], *, alpha: float = 1e-6
) -> AtomicEscapeModel:
    """Estimate and freeze smoothed atomic width-1 escape distribution from training glyphs.

    Args:
        train_passages: Training ciphertext strings (whitespace ignored).
        alpha: Additive smoothing mass per observed glyph plus one reserved ``<OOV>`` bucket.

    Returns:
        Frozen ``AtomicEscapeModel`` normalizing observed glyphs plus ``<OOV>`` to 1.0.

    Examples:
        >>> esc = build_atomic_escape_model(["0011"])
        >>> esc.prob("0") > esc.oov_prob > 0.0
        True
    """
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError(f"alpha must be finite and positive (got {alpha!r})")
    counts: Counter[str] = Counter(ch for p in train_passages for ch in p if not ch.isspace())
    n_train = sum(counts.values())
    if n_train <= 0:
        raise ValueError("train_passages must contain at least one non-whitespace glyph")
    denom = float(n_train) + alpha * float(len(counts) + 1)
    probs = {ch: (float(cnt) + alpha) / denom for ch, cnt in sorted(counts.items())}
    oov_prob = alpha / denom
    return AtomicEscapeModel(
        probs=probs,
        oov_prob=oov_prob,
        alpha=alpha,
        train_glyphs=n_train,
        oov_glyph=_pick_disjoint_oov_glyph(list(probs.keys())),
    )
