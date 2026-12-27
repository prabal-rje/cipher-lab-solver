"""Production high-level cipher-solving SDK supporting widths 1 through 20 on both sides.

Provides one zero-boilerplate entry point (``solve_cipher``) with sensible defaults,
hard validation up to 20 glyphs/letters per side (raising ``ValueError`` beyond 20),
explicit ``UserWarning`` diagnostics for non-obvious behavior, spaced and unspaced
support, Order-6 absolute-discounting n-gram language modeling, multi-start hill analysis,
and exact FP64 decoding.

File map:
- Vocabulary & run builders: ``build_unit_inventory``, ``segment_reference``, ``build_runs``.
- Configuration & solution records: ``CipherConfig``, ``CipherSolution``, ``ShuffleControlReport``.
- Final key and reading: ``final_key``, ``read_with_key``.
- Main SDK entry point & diagnostics: ``solve_cipher``, ``decode_solution_start``,
  ``consensus_code_pins``, ``count_boundary_positions``, ``run_shuffle_controls``.
"""

from __future__ import annotations

import hashlib
import math
import statistics
import warnings
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Final, Literal

import numpy as np
import torch
from attrs import define
from torch import Tensor

from .char_trie import (
    DEFAULT_CHAR_CONTEXTS,
    SPACE_SYMBOL,
    AtomicEscapeModel,
    BoundaryMarkMode,
    CompiledReadingOperator,
    EscapeMode,
    LmTopology,
    OrthoFoldMode,
    build_atomic_escape_model,
    build_char_trie_lm,
    build_v2_reading_inventory,
    compile_reading_operator,
    reading_inventory_hash,
)
from .engine import Device, RunData
from .hills import (
    ELIGIBLE_START_STATUSES,
    HillAnalysis,
    HillSummary,
    analyze_hills,
    build_mdl_code_sigma,
    generate_starts,
    generate_width_stratified_starts,
    train_start_rank_key,
)
from .homophonic import build_homophonic_warmstart
from .ngram import (
    MAX_NGRAM_ORDER,
    MAX_NULL_FRACTION,
    MAX_WIDTH,
    BoundaryMode,
    NgramLM,
    build_ngram_lm,
    validate_width,
    viterbi_decode_ngram,
)
from .optimizer import (
    FastFitConfig,
    FitMode,
    Regularization,
    ResolvedFitMode,
    StartSummary,
    chunk_texts,
    normalize_fit_mode,
)
from .wall2_cohort import Wall2CohortConfig, analyze_wall2_hills
from .wall2_model import (
    Wall2Params,
    Wall2Run,
    augment_wall2_params_reserved_oov,
    build_wall2_runs,
    prepare_wall2_viterbi,
    wall2_viterbi,
)
from .wall2_optim import BoxKKTCertificate

type DeviceChoice = Literal["auto", "cpu", "cuda"]
type CodeOovPolicy = Literal["legacy", "reserved"]
type MeanLengthPolicy = Literal["fixed", "mdl"]
type StartKind = Literal["auto", "dirichlet", "width_stratified"]
type ShuffleRunStatus = Literal["ok", "unscorable", "failed"]

_TEMPLATE_NULL_PRIOR: Final[float] = 0.05
_MAX_ESCAPE_RATE: Final[float] = 0.05
RESERVED_OOV_PROB: Final[float] = 1e-6
_SKIPPED: Final[str] = "#"  # The reading of a glyph that the model ignores.
_UNREAD: Final[str] = "?"  # The reading of an element without a key entry.
CONSENSUS_SENSITIVITY_AGREE_GRID: Final[tuple[float, ...]] = (0.70, 0.80, 0.90)
CONSENSUS_SENSITIVITY_POSTERIOR_GRID: Final[tuple[float, ...]] = (0.40, 0.50, 0.60)
_LM_CACHE_MAX: Final[int] = 16
type _LmCacheKey = tuple[
    bytes,
    int,
    int,
    tuple[tuple[int, int], ...] | None,
    int,
    int,
    float,
    tuple[str, ...] | None,
    str,
    float,
]
_LM_CACHE: OrderedDict[_LmCacheKey, tuple[tuple[str, ...], NgramLM]] = OrderedDict()


@define(frozen=True, slots=True)
class CipherConfig:
    """User-facing settings for ``solve_cipher`` with sensible defaults.

    Args:
        max_code_length: Maximum cipher glyphs per code (1..20, default 8).
        max_unit_length: Maximum plaintext letters per reading unit (1..20, default 8).
        boundaries: ``"hidden"`` (unspaced ciphertext) or ``"codes"``/``"words"`` (spaced tokens).
        lm_order: Language-model n-gram order from 1 through 6 (default 6).
        lm_max_states: Maximum automaton states for the n-gram language model (default 1024).
        plain_units_per_length: Multi-letter plaintext units retained per length 2..max_unit_length
            (default 2; set 0 for single-letter readings only).
        starts: Number of independent multi-start keys to fit and cluster (default 100).
        max_updates: Optional cap on EM updates per start; ``None`` (default) runs each
            start until five-check KKT stationarity at ``tolerance``.
        mode: Optimization schedule: ``"exact"`` (default) or ``"passages"``. Deprecated
            ``"staged"`` is accepted as an alias to ``"exact"`` with a warning.
        regularization: ``"pr1"`` (default) or ``"none"``.
        zero_face_escape: Enable periodic Frank-Wolfe zero-face escape steps (default True).
        constrain_mean_length: Enforce mean cipher-element length under ``"fixed"`` policy
            (default True; automatically disabled under ``mean_length_policy="mdl"``).
        mean_length: Expected cipher glyphs per code for unspaced text (auto-estimated if None;
            always 1.0 token/code for spaced text; must be ``None`` under ``"mdl"``).
        min_code_count: Minimum training occurrences for multi-glyph unspaced codes
            (defaults to 2 when ``max_code_length > 4`` on unspaced text, else 1).
        val_fraction: Held-out fraction carved from the end of ``ciphertext`` when
            ``val_ciphertext`` is not supplied explicitly (default 0.15).
        val_smoothing: Small uniform simplex floor applied only during validation scoring
            so converged sharp keys receive finite held-out scores (default 1e-3).
        tolerance: Stock stationarity threshold across all five KKT/dual/residual checks.
        device: ``"auto"`` (CUDA if available, else CPU with a warning), ``"cpu"`` or ``"cuda"``.
        wave_size: Target simultaneous starts per GPU wave (auto-clamped to free VRAM).
        seed: Deterministic RNG seed for start generation and passage sampling.
        passage_chunk_len: Chunk length in glyphs when splitting long unspaced streams.
        homophonic_warmstart: Opt-in heuristic sparse-EM + joint-likelihood ICM warm-start
            injected as start 0 alongside random Dirichlet starts (default False).
        allow_nulls: Enable a context-preserving null/spacer unit ``""`` for ciphers
            that insert null signs or encoded word dividers (default True).
        null_prior: Starting transition probability assigned to the null unit when
            ``allow_nulls=True`` (must lie in ``[0.0, 0.5]``, default 0.05). Passing ``0.0``
            with ``learn_null_fraction=False`` preserves the exact null-capable automaton
            topology and PR1 budget for an unconfounded zero-null ablation. Fixed during fitting
            when ``learn_null_fraction=False``.
        learn_null_fraction: Learn each start's null probability in ``[0, max_null_fraction]``
            via exact EM alongside the channel matrix (default True).
        max_null_fraction: Upper cap on the learned null fraction in ``(0, 0.5]`` (default 0.5,
            allowing up to 50% of ciphertext tokens to be nulls).
        code_oov_policy: Policy for unseen cipher codes in validation/evaluation: ``"legacy"``
            (default) or ``"reserved"`` (reserves ``1e-6`` probability mass for unseen tokens;
            used by the paper benchmark harness).
        plain_units_by_length: Optional explicit ``((length, count), ...)`` overrides for
            retained multi-letter plaintext readings per length.
        mean_length_policy: Cipher-element length policy: ``"fixed"`` (default, Lagrange mean
            length constraint) or ``"mdl"`` (paper method: automatic Shannon per-code PR1 budgets
            with width-stratified starts and no fixed Lagrange multiplier).
        start_kind: Start initialization distribution: ``"auto"`` (width-stratified when MDL is
            active, symmetric Dirichlet otherwise), ``"dirichlet"``, or ``"width_stratified"``.
        mdl_length_scale: Non-negative multiplier on the width-entropy term ``|e| * H_1`` inside
            ``build_mdl_code_sigma`` (default ``1.0``; ``0.0`` recovers width-blind scalar PR1
            ``ln|U|`` on the active MDL schedule).
        pr1_inner_steps: Total PR1 dual updates per outer EM step when PR1 is active (default 1).
        escape_mode: ``"on"`` (default) lets the character model ignore a wrong glyph. The learned
            rate stays at or below 5%, because without a limit the model can "explain" a text by
            ignoring every glyph. Supplied boundaries need ``"off"``.

    Examples:
        >>> CipherConfig().max_code_length, MAX_WIDTH
        (8, 20)
    """

    max_code_length: int = 8
    max_unit_length: int = 8
    boundaries: BoundaryMode = "hidden"
    lm_order: int = 6
    lm_max_states: int = 1024
    plain_units_per_length: int = 2
    starts: int = 100
    max_updates: int | None = None
    mode: FitMode = "exact"
    regularization: Regularization = "pr1"
    zero_face_escape: bool = True
    constrain_mean_length: bool = True
    mean_length: float | None = None
    min_code_count: int | None = None
    val_fraction: float = 0.15
    val_smoothing: float = 1e-3
    tolerance: float = 1e-6
    device: DeviceChoice = "auto"
    wave_size: int = 100
    seed: int = 0
    passage_chunk_len: int = 1000
    homophonic_warmstart: bool = False
    allow_nulls: bool = True
    null_prior: float = 0.05
    learn_null_fraction: bool = True
    max_null_fraction: float = MAX_NULL_FRACTION
    code_oov_policy: CodeOovPolicy = "legacy"
    plain_units_by_length: tuple[tuple[int, int], ...] | None = None
    mean_length_policy: MeanLengthPolicy = "fixed"
    start_kind: StartKind = "auto"
    mdl_length_scale: float = 1.0
    pr1_inner_steps: int = 1
    lm_topology: LmTopology = "unit"
    char_contexts: int = DEFAULT_CHAR_CONTEXTS
    boundary_marks: BoundaryMarkMode = "optional"
    escape_mode: EscapeMode = "on"
    ortho_fold: OrthoFoldMode = "none"


@define(frozen=True, slots=True)
class CipherSolution:
    """Complete result returned by ``solve_cipher`` without any ground-truth access.

    ``key`` gives each cipher element its reading in ``paths`` and its agreement.

    Examples:
        >>> "decoded_text" in CipherSolution.__annotations__
        True
    """

    decoded_text: str
    decoded_runs: tuple[str, ...]
    paths: tuple[tuple[tuple[str, str], ...], ...]
    key: tuple[tuple[str, tuple[str, float]], ...]
    best_start: int
    val_score: float
    train_objective: float
    hills: tuple[HillSummary, ...]
    summaries: tuple[StartSummary, ...]
    theta: Tensor
    all_theta: Tensor
    codes: tuple[str, ...]
    units: tuple[str, ...]
    device: Device
    mean_length: float
    wall_seconds: float
    warnings: tuple[str, ...]
    val_paths: tuple[tuple[tuple[str, str], ...], ...] = ()
    homophonic_warmstart_used: bool = False
    val_scores: tuple[float, ...] | None = None
    val_scorable: bool = True
    val_reused_train: bool = False
    constrain_mean_length: bool = True
    null_fraction: float = 0.0
    fit_wall_seconds: float = 0.0
    train_paths: tuple[tuple[tuple[str, str], ...], ...] = ()
    val_oov_tokens: int = 0
    eval_oov_tokens: int = 0
    val_oov_types: int = 0
    eval_oov_types: int = 0
    selection_informative: bool = True
    max_code_length: int = 8
    max_unit_length: int = 8
    mean_length_policy: MeanLengthPolicy = "fixed"
    e_steps: int = 0
    scalar_probes: int = 0
    start_kind_used: Literal["dirichlet", "width_stratified"] = "dirichlet"
    effective_wave_size: int = 0
    train_code_counts: tuple[tuple[str, int], ...] = ()
    train_unit_prior: tuple[float, ...] = ()
    training_order_resolved: bool = True
    train_glyphs: int = 0
    lm_topology: LmTopology = "unit"
    char_trie_op: CompiledReadingOperator | None = None
    escape_model: AtomicEscapeModel | None = None
    wall2_params: Wall2Params | None = None
    all_wall2_params: tuple[Wall2Params, ...] = ()
    wall2_certificates: tuple[BoxKKTCertificate, ...] = ()
    inventory_hash: str | None = None
    val_bits_per_glyph: float | None = None
    val_atomic_floor_bpg: float | None = None
    wall2_rescued_starts_count: int = 0
    val_seen_fallbacks: int = 0
    eval_seen_fallbacks: int = 0
    squarem_proposals: int = 0
    squarem_accepts: int = 0


@define(frozen=True, slots=True)
class ConsensusThresholdPoint:
    """Zero-refit consensus pin counts at one ``(min_agree, min_posterior)`` threshold pair."""

    min_agree: float
    min_posterior: float
    nonempty_count: int
    empty_count: int


@define(frozen=True, slots=True)
class ShuffleControlRun:
    """One equal-budget shuffled-ciphertext control fit.

    Examples:
        >>> ShuffleControlRun(0, 1009, -12.0, True, 0).consensus_count
        0
    """

    replicate: int
    shuffle_seed: int
    val_score: float
    val_scorable: bool
    consensus_count: int
    nonempty_consensus_count: int = 0
    empty_consensus_count: int = 0
    null_fraction: float = 0.0
    stationary_starts: int = 0
    capped_starts: int = 0
    failed_starts: int = 0
    best_start_status: str = ""
    status: ShuffleRunStatus = "ok"
    consensus_sensitivity: tuple[ConsensusThresholdPoint, ...] = ()


@define(frozen=True, slots=True)
class ShuffleControlReport:
    """Summary comparing a real fit against equal-budget shuffled copies.

    Examples:
        >>> "gap_bits_per_glyph" in ShuffleControlReport.__annotations__
        True
    """

    real_val_score: float
    real_val_scorable: bool
    val_glyphs: int
    median_shuffle_score: float | None
    gap_bits_per_glyph: float | None
    max_shuffle_consensus: int
    runs: tuple[ShuffleControlRun, ...]
    max_shuffle_nonempty_consensus: int = 0
    max_shuffle_empty_consensus: int = 0
    finite_shuffle_count: int = 0


def _top_substrings(word_counts: Counter[str], width: int, limit: int) -> list[str]:
    tally: Counter[str] = Counter()
    total_words = sum(word_counts.values())
    for word, cnt in word_counts.items():
        for i in range(len(word) - width + 1):
            tally[word[i : i + width]] += cnt
    top = sorted(tally, key=lambda s: (-tally[s], s))[:limit]
    # Keep frequent whole words (>=2% of tokens) even if substrings of one long word dominate.
    whole = [
        w for w, cnt in word_counts.items() if len(w) == width and cnt * 50 >= total_words
    ]
    return sorted(set(top) | set(whole))


def _validate_plain_units_by_length(
    by_length: tuple[tuple[int, int], ...] | None, max_unit_length: int
) -> dict[int, int] | None:
    if by_length is None:
        return None
    out: dict[int, int] = {}
    for width, limit in by_length:
        if not (2 <= width <= max_unit_length):
            raise ValueError(
                f"plain_units_by_length width {width} must lie in 2..{max_unit_length}"
            )
        if limit < 0:
            raise ValueError(f"plain_units_by_length count for width {width} must be nonnegative")
        out[width] = limit
    return out


def build_unit_inventory(
    words: Sequence[str],
    *,
    max_unit_length: int = 8,
    plain_units_per_length: int = 2,
    plain_units_by_length: tuple[tuple[int, int], ...] | None = None,
) -> tuple[str, ...]:
    """Build an ordered plaintext reading-unit menu supporting widths 1 through 20.

    Args:
        words: Normalized candidate-language words.
        max_unit_length: Maximum letters per reading unit (1..20).
        plain_units_per_length: Number of top frequent substrings kept at each length
            ``2..max_unit_length`` alongside every observed single letter.
        plain_units_by_length: Optional explicit ``((width, limit), ...)`` overrides for
            multi-letter substring limits (unlisted widths ``2..max_unit_length`` keep only
            whole words occurring in at least 2% of word tokens).

    Returns:
        Sorted tuple of unique reading units (shortest first, then alphabetical).

    Raises:
        ValueError: ``words`` is empty, ``max_unit_length`` exceeds 20, or
            ``plain_units_per_length`` / ``plain_units_by_length`` is invalid.

    Examples:
        >>> build_unit_inventory(["abba", "baba"], max_unit_length=3, plain_units_per_length=1)
        ('a', 'b', 'ba', 'aba')
    """
    validate_width(max_unit_length, "max_unit_length")
    if plain_units_per_length < 0:
        raise ValueError("plain_units_per_length must be nonnegative")
    per_len_map = _validate_plain_units_by_length(plain_units_by_length, max_unit_length)
    word_counts = Counter(w for w in words if w)
    if not word_counts:
        raise ValueError("Reference words must contain at least one nonempty token")
    menu: set[str] = {ch for w in word_counts for ch in w}
    if per_len_map is not None:
        for width in range(2, max_unit_length + 1):
            menu.update(_top_substrings(word_counts, width, per_len_map.get(width, 0)))
    elif plain_units_per_length > 0:
        for width in range(2, max_unit_length + 1):
            menu.update(_top_substrings(word_counts, width, plain_units_per_length))
    return tuple(sorted(menu, key=lambda u: (len(u), u)))


def segment_reference(
    words: Sequence[str], units: Sequence[str], max_unit_length: int
) -> list[tuple[str, ...]]:
    """Segment reference words left-to-right by longest matching unit (widths 1..20).

    Examples:
        >>> segment_reference(["alphabet"], ["a", "l", "p", "h", "b", "e", "t", "alphabet"], 8)
        [('alphabet',)]
    """
    validate_width(max_unit_length, "max_unit_length")
    menu = frozenset(units)
    cache: dict[str, tuple[str, ...]] = {}
    out: list[tuple[str, ...]] = []
    for word in words:
        if not word:
            continue
        hit = cache.get(word)
        if hit is None:
            parts: list[str] = []
            pos = 0
            n = len(word)
            while pos < n:
                lim = min(max_unit_length, n - pos)
                for width in range(lim, 0, -1):
                    piece = word[pos : pos + width]
                    if width == 1 or piece in menu:
                        parts.append(piece)
                        pos += width
                        break
            hit = tuple(parts)
            cache[word] = hit
        out.append(hit)
    return out


_LM_PRIMARY_TOKEN_RATIO: Final[float] = 3.0
"""Target longest-match to single-character token-mass ratio when multi-letter units fire."""


def _build_lm_reference_inputs(
    words: Sequence[str], units: Sequence[str], max_unit_length: int
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]] | None, int]:
    """Build primary longest-match sequences and token-balanced character sequences for the LM.

    When multi-letter readings match ``words``, returns ``(greedy, char_pass, primary_weight)``
    giving longest-match readings 75% of LM token mass (3:1 ratio) and single-character
    transitions 25%, restoring censored single-letter n-grams without evicting multi-letter
    contexts across widths up to 20.
    """
    greedy = segment_reference(words, units, max_unit_length)
    if max_unit_length <= 1 or not any(len(tok) > 1 for seq in greedy for tok in seq):
        return greedy, None, 1
    char_pass = [tuple(word) for word in words if word]
    greedy_tokens = max(1, sum(len(seq) for seq in greedy))
    char_tokens = sum(len(seq) for seq in char_pass)
    primary_weight = max(1, round(_LM_PRIMARY_TOKEN_RATIO * char_tokens / greedy_tokens))
    return greedy, char_pass, primary_weight


def _unspaced_run(text: str, code_ids: dict[str, int], max_code_length: int) -> RunData:
    n = len(text)
    local_ids: dict[int, int] = {}
    sids: list[int] = []
    win = np.full((n + 1, max_code_length + 1), -1, dtype=np.int64)
    for end in range(1, n + 1):
        for width in range(1, min(max_code_length, end) + 1):
            cid = code_ids.get(text[end - width : end])
            if cid is None:
                continue
            loc = local_ids.get(cid)
            if loc is None:
                loc = len(sids)
                local_ids[cid] = loc
                sids.append(cid)
            win[end, width] = loc
    return RunData(win=win, sids=np.asarray(sids, dtype=np.int64))


def _spaced_run(
    tokens: list[str],
    code_ids: dict[str, int],
    max_code_length: int,
    *,
    unknown_code_id: int | None = None,
) -> RunData:
    n = len(tokens)
    local_ids: dict[int, int] = {}
    sids: list[int] = []
    win = np.full((n + 1, 2), -1, dtype=np.int64)
    for pos, tok in enumerate(tokens, start=1):
        if len(tok) > max_code_length:
            raise ValueError(
                f"Spaced cipher token {tok!r} length {len(tok)} > max_code_length={max_code_length}"
            )
        cid = code_ids.get(tok, unknown_code_id)
        if cid is None:
            continue
        loc = local_ids.get(cid)
        if loc is None:
            loc = len(sids)
            local_ids[cid] = loc
            sids.append(cid)
        win[pos, 1] = loc
    return RunData(win=win, sids=np.asarray(sids, dtype=np.int64))


def _word_bounded_run(tokens: list[str], code_ids: dict[str, int], max_code_length: int) -> RunData:
    """Keep LM state continuous across cipher words while forbidding codes from crossing spaces."""
    text = "".join(tokens)
    n = len(text)
    word_of = np.empty(n, dtype=np.int32)
    at = 0
    for wi, tok in enumerate(tokens):
        word_of[at : at + len(tok)] = wi
        at += len(tok)
    local_ids: dict[int, int] = {}
    sids: list[int] = []
    win = np.full((n + 1, max_code_length + 1), -1, dtype=np.int64)
    for end in range(1, n + 1):
        wid_end = int(word_of[end - 1])
        for width in range(1, min(max_code_length, end) + 1):
            if int(word_of[end - width]) != wid_end:
                break
            cid = code_ids.get(text[end - width : end])
            if cid is None:
                continue
            loc = local_ids.get(cid)
            if loc is None:
                loc = len(sids)
                local_ids[cid] = loc
                sids.append(cid)
            win[end, width] = loc
    return RunData(win=win, sids=np.asarray(sids, dtype=np.int64))


def build_runs(
    passages: Sequence[str],
    code_ids: dict[str, int],
    *,
    max_code_length: int = 8,
    boundaries: BoundaryMode = "hidden",
    unknown_code_id: int | None = None,
) -> list[RunData]:
    """Convert unspaced, word-spaced or code-spaced ciphertext into ``RunData`` (widths 1..20).

    Examples:
        >>> cid = {"a": 0, "b": 1, "ab": 2}
        >>> build_runs(["a b ab"], cid, max_code_length=2, boundaries="codes")[0].win.shape
        (4, 2)
    """
    validate_width(max_code_length, "max_code_length")
    out: list[RunData] = []
    for text in passages:
        if boundaries == "hidden":
            clean = "".join(text.split())
            if clean:
                out.append(_unspaced_run(clean, code_ids, max_code_length))
        elif boundaries == "words":
            toks = text.split()
            if toks:
                out.append(_word_bounded_run(toks, code_ids, max_code_length))
        else:
            toks = text.split()
            if toks:
                out.append(
                    _spaced_run(toks, code_ids, max_code_length, unknown_code_id=unknown_code_id)
                )
    if not out:
        raise ValueError("Ciphertext contains no nonempty passages")
    return out


def _chunk_spaced(tokens: list[str], boundaries: BoundaryMode, chunk_len: int) -> list[str]:
    limit = max(16, chunk_len)
    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for tok in tokens:
        step = 1 if boundaries == "codes" else len(tok)
        if cur and cur_len + step > limit:
            out.append(" ".join(cur))
            cur = []
            cur_len = 0
        cur.append(tok)
        cur_len += step
    if cur:
        out.append(" ".join(cur))
    return out


def _normalize_passages(
    raw: str | Sequence[str], boundaries: BoundaryMode, chunk_len: int
) -> list[str]:
    items = [raw] if isinstance(raw, str) else list(raw)
    if boundaries == "hidden":
        cleaned = ["".join(item.split()) for item in items if "".join(item.split())]
        if not cleaned:
            raise ValueError("Ciphertext is empty")
        return chunk_texts(cleaned, max(16, chunk_len), max(16, chunk_len))
    out: list[str] = []
    for item in items:
        toks = item.split()
        if toks:
            out.extend(_chunk_spaced(toks, boundaries, chunk_len))
    if not out:
        raise ValueError("Ciphertext is empty")
    return out


def _split_train_val(
    passages: list[str], boundaries: BoundaryMode, val_fraction: float
) -> tuple[list[str], list[str], bool]:
    if len(passages) >= 2:
        n_val = max(1, round(len(passages) * val_fraction))
        n_val = min(n_val, len(passages) - 1)
        return passages[:-n_val], passages[-n_val:], False
    one = passages[0]
    if boundaries == "hidden":
        if len(one) < 2:
            return [one], [one], True
        cut = max(1, int(len(one) * (1.0 - val_fraction)))
        cut = min(cut, len(one) - 1)
        return [one[:cut]], [one[cut:]], False
    toks = one.split()
    if len(toks) < 2:
        return [one], [one], True
    cut = max(1, int(len(toks) * (1.0 - val_fraction)))
    cut = min(cut, len(toks) - 1)
    return [" ".join(toks[:cut])], [" ".join(toks[cut:])], False


def _collect_codes(
    train_passages: list[str],
    max_code_length: int,
    boundaries: BoundaryMode,
    min_code_count: int,
) -> tuple[tuple[str, ...], dict[str, int]]:
    """Build the training code inventory strictly from ``train_passages`` (zero val leakage)."""
    if boundaries == "codes":
        vocab = sorted({tok for p in train_passages for tok in p.split()})
        for tok in vocab:
            if len(tok) > max_code_length:
                raise ValueError(
                    f"Spaced token {tok!r} length {len(tok)} > max_code_length={max_code_length}"
                )
        return tuple(vocab), {c: i for i, c in enumerate(vocab)}

    counts: Counter[str] = Counter()
    singles: set[str] = set()
    train_chunks = (
        [tok for p in train_passages for tok in p.split()]
        if boundaries == "words"
        else train_passages
    )
    for text in train_chunks:
        n = len(text)
        for i, ch in enumerate(text):
            singles.add(ch)
            lim = min(max_code_length, n - i)
            for w in range(2, lim + 1):
                counts[text[i : i + w]] += 1
    kept = set(singles) | {s for s, c in counts.items() if c >= min_code_count}
    ordered = tuple(sorted(kept, key=lambda s: (len(s), s)))
    return ordered, {c: i for i, c in enumerate(ordered)}


def _max_feasible_mean_length(
    train_passages: list[str], max_code_length: int, boundaries: BoundaryMode
) -> float:
    if boundaries == "codes":
        return 1.0
    if boundaries == "words":
        toks = [tok for p in train_passages for tok in p.split() if tok]
        total_g = sum(len(t) for t in toks)
        min_pieces = sum((len(t) + max_code_length - 1) // max_code_length for t in toks)
        return float(total_g) / float(max(1, min_pieces))
    total_g = sum(len(p) for p in train_passages)
    min_pieces = sum((len(p) + max_code_length - 1) // max_code_length for p in train_passages)
    return float(total_g) / float(max(1, min_pieces))


def _estimate_mean_length(
    train_passages: list[str], max_code_length: int, boundaries: BoundaryMode
) -> float:
    if boundaries == "codes" or max_code_length == 1:
        return 1.0
    glyphs = "".join(
        tok for p in train_passages for tok in (p.split() if boundaries == "words" else (p,))
    )
    n_alpha = max(1, len(set(glyphs)))
    upper = _max_feasible_mean_length(train_passages, max_code_length, boundaries)
    raw = min(float(max_code_length), max(1.5, min(3.5, 16.0 / math.sqrt(float(n_alpha)))))
    feasible = max(1.0, min(raw, upper))
    return round(feasible, 2)


def _emit_warn(msg: str, log: list[str]) -> None:
    log.append(msg)
    warnings.warn(msg, UserWarning, stacklevel=3)


def _resolve_device(choice: DeviceChoice, log: list[str]) -> Device:
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device='cuda' was requested, but no CUDA GPU is available")
        return "cuda"
    if choice == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    _emit_warn(
        "No CUDA GPU detected with device='auto'; falling back to CPU host emulation "
        "(expect slower runtime on large cohorts).",
        log,
    )
    return "cpu"


def _parse_reference(reference_text: str | Sequence[str]) -> list[str]:
    if isinstance(reference_text, str):
        words = [w.lower() for w in reference_text.split() if w.strip()]
    else:
        words = [w.lower() for item in reference_text for w in item.split() if w.strip()]
    if not words:
        raise ValueError("reference_text must contain at least one word")
    return words


def _validate_null_config(cfg: CipherConfig) -> None:
    if not (0.0 < cfg.max_null_fraction <= MAX_NULL_FRACTION):
        raise ValueError(
            f"max_null_fraction must lie in (0, {MAX_NULL_FRACTION}] "
            f"(got {cfg.max_null_fraction!r})"
        )
    if not cfg.allow_nulls:
        return
    if not (0.0 <= cfg.null_prior <= MAX_NULL_FRACTION):
        raise ValueError(
            f"null_prior must lie in [0, {MAX_NULL_FRACTION}] (got {cfg.null_prior!r})"
        )
    if cfg.learn_null_fraction and cfg.null_prior > cfg.max_null_fraction:
        raise ValueError(
            f"null_prior ({cfg.null_prior}) must not exceed "
            f"max_null_fraction ({cfg.max_null_fraction})"
        )


def _validate_numeric_config(cfg: CipherConfig) -> None:
    if cfg.starts < 1 or (cfg.max_updates is not None and cfg.max_updates < 1):
        raise ValueError("starts and max_updates must be positive")
    if not (math.isfinite(cfg.val_fraction) and 0.0 < cfg.val_fraction < 0.5):
        raise ValueError("val_fraction must lie strictly in (0, 0.5)")
    if not (math.isfinite(cfg.tolerance) and cfg.tolerance > 0.0):
        raise ValueError(f"tolerance must be finite and positive (got {cfg.tolerance!r})")
    if cfg.mean_length is not None and not (
        math.isfinite(cfg.mean_length) and cfg.mean_length > 0.0
    ):
        raise ValueError(f"mean_length must be finite and positive (got {cfg.mean_length!r})")


def _validate_mean_length_policy(cfg: CipherConfig, eff_mode: ResolvedFitMode) -> None:
    del eff_mode
    if cfg.mean_length_policy == "fixed":
        return
    if cfg.mean_length_policy != "mdl":
        raise ValueError(
            f"Unsupported mean_length_policy {cfg.mean_length_policy!r}; expected 'fixed' or 'mdl'"
        )
    if cfg.mean_length is not None:
        raise ValueError(
            "Cannot combine explicit mean_length with mean_length_policy='mdl'; omit "
            "mean_length or use mean_length_policy='fixed'."
        )
    if cfg.regularization != "pr1":
        raise ValueError("mean_length_policy='mdl' requires regularization='pr1'.")


def _validate_ablation_config(cfg: CipherConfig) -> None:
    if cfg.start_kind not in ("auto", "dirichlet", "width_stratified"):
        raise ValueError(
            f"Unsupported start_kind {cfg.start_kind!r}; expected 'auto', 'dirichlet', or "
            "'width_stratified'"
        )
    if not (math.isfinite(cfg.mdl_length_scale) and cfg.mdl_length_scale >= 0.0):
        raise ValueError(
            f"mdl_length_scale must be finite and non-negative (got {cfg.mdl_length_scale!r})"
        )
    if cfg.pr1_inner_steps < 1:
        raise ValueError(f"pr1_inner_steps must be >= 1 (got {cfg.pr1_inner_steps!r})")


def _validate_char_trie_config(cfg: CipherConfig) -> None:
    if cfg.lm_topology != "char_trie":
        return
    if cfg.char_contexts < 2:
        raise ValueError(f"char_contexts must be >= 2 (got {cfg.char_contexts!r})")
    if cfg.boundaries == "words":
        raise ValueError("lm_topology='char_trie' does not support boundaries='words'")
    if cfg.boundaries == "codes" and cfg.escape_mode == "on":
        raise ValueError(
            "lm_topology='char_trie' with boundaries='codes' requires escape_mode='off'"
        )
    if cfg.mean_length_policy == "fixed" and cfg.constrain_mean_length:
        raise ValueError(
            "lm_topology='char_trie' does not support fixed mean_length Lagrange constraint; "
            "set mean_length_policy='mdl' or constrain_mean_length=False"
        )


def _validate_config(cfg: CipherConfig, log: list[str]) -> ResolvedFitMode:
    validate_width(cfg.max_code_length, "max_code_length")
    validate_width(cfg.max_unit_length, "max_unit_length")
    if not (1 <= cfg.lm_order <= MAX_NGRAM_ORDER):
        raise ValueError(f"lm_order must lie in 1..{MAX_NGRAM_ORDER} (got {cfg.lm_order!r})")
    _validate_numeric_config(cfg)
    _validate_ablation_config(cfg)
    _validate_char_trie_config(cfg)
    eff_mode = normalize_fit_mode(cfg.mode, warn=False)
    if cfg.mode == "staged":
        _emit_warn(
            "mode='staged' is deprecated and treated as mode='exact' "
            "(n-gram models run certified exact optimization directly).",
            log,
        )
    _validate_null_config(cfg)
    _validate_mean_length_policy(cfg, eff_mode)
    if cfg.max_code_length > 8 or cfg.max_unit_length > 8:
        _emit_warn(
            f"Using wide search limits (max_code_length={cfg.max_code_length}, "
            f"max_unit_length={cfg.max_unit_length} > 8, max allowed {MAX_WIDTH}): "
            "expect higher segmentation ambiguity and larger SRAM/VRAM usage; "
            "singleton multi-glyph pruning is recommended.",
            log,
        )
    return eff_mode


def _resolve_lm_null_prior(cfg: CipherConfig) -> float:
    if not cfg.allow_nulls:
        return 0.0
    return cfg.null_prior if cfg.null_prior > 0.0 else _TEMPLATE_NULL_PRIOR


def _freeze_lm_arrays(lm: NgramLM) -> NgramLM:
    for arr in (
        lm.depth_offsets,
        lm.bo_parent,
        lm.bo_weight,
        lm.bo_child_offsets,
        lm.bo_children,
        lm.in_edge_offsets,
        lm.in_src,
        lm.in_prob,
        lm.out_edge_offsets,
        lm.out_dst,
        lm.out_prob,
        lm.state_last_unit,
        lm.unit_state_offsets,
        lm.unit_states,
    ):
        arr.setflags(write=False)
    return lm


def _reference_digest(reference_text: str | Sequence[str]) -> bytes:
    raw = reference_text if isinstance(reference_text, str) else " ".join(reference_text)
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=16).digest()


def _cached_ngram_lm(
    reference_text: str | Sequence[str],
    cfg: CipherConfig,
    *,
    units_override: tuple[str, ...] | None = None,
) -> tuple[tuple[str, ...], NgramLM]:
    """Return cached ``(base_units, NgramLM)`` for identical reference text and LM settings."""
    lm_mix_mode = "balanced_3to1" if cfg.max_unit_length > 1 else "greedy"
    lm_discount = 0.75
    key: _LmCacheKey = (
        _reference_digest(reference_text),
        cfg.max_unit_length,
        cfg.plain_units_per_length,
        cfg.plain_units_by_length,
        cfg.lm_order,
        cfg.lm_max_states,
        _resolve_lm_null_prior(cfg),
        units_override,
        lm_mix_mode,
        lm_discount,
    )
    hit = _LM_CACHE.get(key)
    if hit is not None:
        _LM_CACHE.move_to_end(key)
        return hit
    words = _parse_reference(reference_text)
    unit_tuple = (
        build_unit_inventory(
            words,
            max_unit_length=cfg.max_unit_length,
            plain_units_per_length=cfg.plain_units_per_length,
            plain_units_by_length=cfg.plain_units_by_length,
        )
        if units_override is None
        else units_override
    )
    seqs, aux_seqs, primary_weight = _build_lm_reference_inputs(
        words, unit_tuple, cfg.max_unit_length
    )
    lm = _freeze_lm_arrays(
        build_ngram_lm(
            seqs,
            unit_tuple,
            order=cfg.lm_order,
            max_states=cfg.lm_max_states,
            continuous=True,
            null_prior=_resolve_lm_null_prior(cfg),
            aux_sequences=aux_seqs,
            primary_weight=primary_weight,
        )
    )
    entry = (unit_tuple, lm)
    _LM_CACHE[key] = entry
    if len(_LM_CACHE) > _LM_CACHE_MAX:
        _LM_CACHE.popitem(last=False)
    return entry


def build_sdk_ngram_lm(
    words: Sequence[str],
    config: CipherConfig,
    *,
    units: Sequence[str] | None = None,
) -> NgramLM:
    """Build the exact ``NgramLM`` used by ``solve_cipher`` for ``words`` and ``config``.

    Examples:
        >>> lm = build_sdk_ngram_lm(["ab", "ba"] * 4, CipherConfig(max_unit_length=1, lm_order=2))
        >>> "a" in lm.units and "b" in lm.units
        True
    """
    _, lm = _cached_ngram_lm(
        words, config, units_override=None if units is None else tuple(units)
    )
    return lm


def _maybe_inject_homophonic_start(
    starts: Tensor,
    train_p: list[str],
    codes: tuple[str, ...],
    units: tuple[str, ...],
    seqs: list[tuple[str, ...]],
    cfg: CipherConfig,
    pinned: Mapping[str, str],
) -> bool:
    """Replace start 0 with a training-only heuristic sparse-EM + joint-ICM warm-start."""
    real_units = tuple(u for u in units if u)
    if (
        cfg.homophonic_warmstart
        and cfg.starts >= 2
        and len(real_units) <= 64
        and sum(len(p) for p in train_p) >= 200
    ):
        warm = build_homophonic_warmstart(
            train_p,
            codes,
            real_units,
            seqs,
            boundaries=cfg.boundaries,
            max_code_length=cfg.max_code_length,
            restarts=min(8, max(2, cfg.starts // 2)),
            seed=cfg.seed,
            pinned_codes=pinned or None,
        )
        if len(units) == len(real_units) + 1:
            starts[0, :, :-1] = warm
            starts[0, :, -1] = 1.0 / float(max(1, len(codes)))
        else:
            starts[0] = warm
        return True
    return False


def _normalize_pinned_codes(
    pinned_codes: Mapping[str, str] | None, cfg: CipherConfig
) -> dict[str, str]:
    if not pinned_codes:
        return {}
    out: dict[str, str] = {}
    for raw_code, raw_unit in pinned_codes.items():
        code = str(raw_code).strip()
        unit = str(raw_unit).strip().lower()
        if not code or len(code) > cfg.max_code_length:
            raise ValueError(
                f"Pinned code {raw_code!r} length must lie in 1..{cfg.max_code_length}"
            )
        if unit == "":
            if not cfg.allow_nulls:
                raise ValueError("Pinning a code to '' (null) requires allow_nulls=True")
        elif len(unit) > cfg.max_unit_length:
            raise ValueError(
                f"Pinned unit {raw_unit!r} length {len(unit)} "
                f"> max_unit_length={cfg.max_unit_length}"
            )
        out[code] = unit
    return out


def _merge_pinned_vocab(
    codes: tuple[str, ...],
    code_ids: dict[str, int],
    units: tuple[str, ...],
    pinned: dict[str, str],
    boundaries: BoundaryMode,
) -> tuple[tuple[str, ...], dict[str, int], tuple[str, ...]]:
    if not pinned:
        return codes, code_ids, units
    extra_codes = [c for c in pinned if c not in code_ids]
    if extra_codes:
        all_codes = set(codes) | set(extra_codes)
        codes = (
            tuple(sorted(all_codes))
            if boundaries == "codes"
            else tuple(sorted(all_codes, key=lambda s: (len(s), s)))
        )
        code_ids = {c: i for i, c in enumerate(codes)}
    pinned_nonempty = {u for u in pinned.values() if u}
    if not pinned_nonempty.issubset(units):
        units = tuple(sorted(set(units) | pinned_nonempty, key=lambda u: (len(u), u)))
    return codes, code_ids, units


def _run_piece_bounds(run: RunData) -> tuple[int, int]:
    """Compute exact minimum and maximum feasible piece counts on one run lattice."""
    win = run.win
    n = int(win.shape[0]) - 1
    max_w = int(win.shape[1]) - 1
    inf = n + 1
    dp_min = [inf] * (n + 1)
    dp_max = [-1] * (n + 1)
    dp_min[0] = 0
    dp_max[0] = 0
    for end in range(1, n + 1):
        row = win[end]
        for w in range(1, min(max_w, end) + 1):
            if int(row[w]) < 0:
                continue
            prev = end - w
            if dp_min[prev] + 1 < dp_min[end]:
                dp_min[end] = dp_min[prev] + 1
            if dp_max[prev] >= 0 and dp_max[prev] + 1 > dp_max[end]:
                dp_max[end] = dp_max[prev] + 1
    return dp_min[n], dp_max[n]


def _lattice_piece_bounds(runs: Sequence[RunData]) -> tuple[int, int, int]:
    """Return ``(total_slots, min_pieces, max_pieces)`` across admitted training runs."""
    total = 0
    lo_sum = 0
    hi_sum = 0
    for run in runs:
        n = int(run.win.shape[0]) - 1
        lo, hi = _run_piece_bounds(run)
        if hi < 0 or lo > n:
            raise ValueError("Training ciphertext cannot be covered by the admitted code inventory")
        total += n
        lo_sum += lo
        hi_sum += hi
    return total, lo_sum, hi_sum


def _resolve_splits(
    ciphertext: str | Sequence[str],
    val_ciphertext: str | Sequence[str] | None,
    eval_ciphertext: str | Sequence[str] | None,
    cfg: CipherConfig,
    warn_log: list[str],
) -> tuple[list[str], list[str], list[str], bool]:
    raw_passages = _normalize_passages(ciphertext, cfg.boundaries, cfg.passage_chunk_len)
    reused = False
    if val_ciphertext is None:
        train_p, val_p, reused = _split_train_val(raw_passages, cfg.boundaries, cfg.val_fraction)
        if reused:
            _emit_warn(
                "Ciphertext is too short to split into separate train and validation slices; "
                "reusing the single passage for scoring.",
                warn_log,
            )
        else:
            _emit_warn(
                f"No val_ciphertext supplied; reserved the last {cfg.val_fraction:.0%} of "
                f"ciphertext ({len(val_p)} passage(s)) for held-out scoring.",
                warn_log,
            )
    else:
        train_p = raw_passages
        val_p = _normalize_passages(val_ciphertext, cfg.boundaries, cfg.passage_chunk_len)
    eval_p = (
        val_p
        if eval_ciphertext is None
        else _normalize_passages(eval_ciphertext, cfg.boundaries, cfg.passage_chunk_len)
    )
    return train_p, val_p, eval_p, reused


def _resolve_min_count(cfg: CipherConfig, warn_log: list[str]) -> int:
    min_cnt = (
        cfg.min_code_count
        if cfg.min_code_count is not None
        else (2 if cfg.boundaries == "hidden" and cfg.max_code_length > 4 else 1)
    )
    if cfg.boundaries == "hidden" and min_cnt > 1:
        _emit_warn(
            f"Pruning multi-glyph unspaced codes appearing fewer than {min_cnt} times in training "
            "(all single glyphs are retained; set min_code_count=1 to keep singletons).",
            warn_log,
        )
    return min_cnt


def _clamp_explicit_mean(
    req: float, lo_mean: float, hi_mean: float, warn_log: list[str], *, fixed_count: bool
) -> float:
    if not (lo_mean - 1e-6 <= req <= hi_mean + 1e-6):
        if fixed_count:
            raise ValueError(
                f"Requested mean_length={req} is infeasible for a fixed-count "
                f"lattice (only {lo_mean:.4f} is supported)."
            )
        raise ValueError(
            f"Requested mean_length={req} lies outside feasible lattice bounds "
            f"[{lo_mean:.4f}, {hi_mean:.4f}]."
        )
    clamped_req = max(lo_mean, min(req, hi_mean))
    if clamped_req != req:
        _emit_warn(
            f"Clamped near-boundary mean_length={req} to feasible bound "
            f"{clamped_req:.6f} glyphs/code.",
            warn_log,
        )
    return clamped_req


def _resolve_lattice_mean(
    train_p: list[str],
    train_runs: Sequence[RunData],
    cfg: CipherConfig,
    warn_log: list[str],
) -> tuple[float, bool]:
    total, min_pcs, max_pcs = _lattice_piece_bounds(train_runs)
    lo_mean = float(total) / float(max(1, max_pcs))
    hi_mean = float(total) / float(max(1, min_pcs))
    if not cfg.constrain_mean_length:
        return (lo_mean if cfg.mean_length is None else float(cfg.mean_length)), False
    if min_pcs == max_pcs:
        if cfg.mean_length is not None:
            return (
                _clamp_explicit_mean(
                    float(cfg.mean_length), lo_mean, lo_mean, warn_log, fixed_count=True
                ),
                False,
            )
        return lo_mean, False
    if cfg.mean_length is not None:
        return (
            _clamp_explicit_mean(
                float(cfg.mean_length), lo_mean, hi_mean, warn_log, fixed_count=False
            ),
            True,
        )
    raw = _estimate_mean_length(train_p, cfg.max_code_length, cfg.boundaries)
    clamped = max(lo_mean, min(raw, hi_mean))
    if cfg.boundaries in ("hidden", "words") and cfg.max_code_length > 1:
        _emit_warn(
            f"mean_length omitted for boundaries={cfg.boundaries!r}; estimated "
            f"mean_length={clamped:.4f} glyphs/code "
            f"(feasible range [{lo_mean:.2f}, {hi_mean:.2f}]; "
            "pass explicit mean_length if known or sweep a grid).",
            warn_log,
        )
    return clamped, True


def _draw_schedule_starts(
    codes: tuple[str, ...],
    units: tuple[str, ...],
    cfg: CipherConfig,
    *,
    use_mdl: bool,
) -> tuple[Tensor, Literal["dirichlet", "width_stratified"]]:
    use_width = cfg.start_kind == "width_stratified" or (cfg.start_kind == "auto" and use_mdl)
    if use_width:
        starts = generate_width_stratified_starts(
            [len(c) for c in codes], len(units), cfg.starts, seed=cfg.seed, gamma_range=(-0.5, 4.5)
        )
        return starts, "width_stratified"
    starts = generate_starts(len(codes), len(units), cfg.starts, seed=cfg.seed, kind="dirichlet")
    return starts, "dirichlet"


def _prepare_fit_schedule(
    train_p: list[str],
    train_runs: Sequence[RunData],
    codes: tuple[str, ...],
    units: tuple[str, ...],
    cfg: CipherConfig,
    warn_log: list[str],
) -> tuple[
    float,
    bool,
    Tensor,
    Tensor | None,
    int | None,
    bool,
    Literal["dirichlet", "width_stratified"],
]:
    """Build start keys, optional MDL code budgets, constraint flag, and update budget."""
    total, min_pcs, max_pcs = _lattice_piece_bounds(train_runs)
    use_mdl = (
        cfg.mean_length_policy == "mdl"
        and cfg.boundaries in ("hidden", "words")
        and cfg.max_code_length > 1
        and min_pcs != max_pcs
    )
    starts, start_kind_used = _draw_schedule_starts(codes, units, cfg, use_mdl=use_mdl)
    if use_mdl:
        lo_mean = float(total) / float(max(1, max_pcs))
        code_sigma = build_mdl_code_sigma(
            codes,
            train_p,
            len(units),
            variant="width_entropy",
            length_scale=cfg.mdl_length_scale,
        )
        eff_updates = 200 if cfg.max_updates is None else cfg.max_updates
        return lo_mean, False, starts, code_sigma, eff_updates, True, start_kind_used
    mean_len, effective_constrain = _resolve_lattice_mean(train_p, train_runs, cfg, warn_log)
    return mean_len, effective_constrain, starts, None, cfg.max_updates, False, start_kind_used


def _build_pin_mask(
    pinned: dict[str, str],
    codes: tuple[str, ...],
    units: tuple[str, ...],
    code_ids: dict[str, int],
) -> Tensor | None:
    if not pinned:
        return None
    u_to_id = {u: i for i, u in enumerate(units)}
    mask = torch.ones((len(codes), len(units)), dtype=torch.bool)
    for code, unit in pinned.items():
        cid = code_ids.get(code)
        uid = u_to_id.get(unit)
        if cid is None or uid is None:
            continue
        mask[cid, :] = False
        mask[cid, uid] = True
    if not bool(mask.any(dim=0).all().item()):
        raise ValueError("pinned_codes leaves at least one plaintext unit with no allowed codes")
    return mask


def _apply_pin_mask_starts(starts: Tensor, pin_mask: Tensor | None) -> None:
    if pin_mask is None:
        return
    pm = pin_mask.unsqueeze(0)
    starts.masked_fill_(~pm, 0.0)
    sums = starts.sum(dim=1, keepdim=True)
    allowed_cnt = pin_mask.sum(dim=0, keepdim=True).clamp_min(1).to(torch.float64)
    fallback = torch.where(pin_mask, 1.0 / allowed_cnt, 0.0).unsqueeze(0).expand_as(starts)
    good = sums > 0.0
    starts.copy_(torch.where(good, starts / torch.where(good, sums, 1.0), fallback))


def _warn_analysis_status(
    analysis: HillAnalysis, cfg: CipherConfig, warn_log: list[str]
) -> None:
    if analysis.capped_starts > 0 and analysis.stationary_starts == 0:
        _emit_warn(
            f"All {analysis.capped_starts} starts hit max_updates={cfg.max_updates} before "
            f"tolerance {cfg.tolerance}; increase max_updates for tighter convergence.",
            warn_log,
        )
    if analysis.uncertified_starts > 0:
        _emit_warn(
            f"{analysis.uncertified_starts} of {analysis.total_starts} starts stopped early "
            f"but exceeded final certification tolerance {cfg.tolerance}.",
            warn_log,
        )
    if analysis.failed_starts > 0:
        _emit_warn(
            f"{analysis.failed_starts} of {analysis.total_starts} starts terminated early due to "
            "support loss or numerical overflow; healthy starts were retained.",
            warn_log,
        )


def _reserved_decode_theta(
    theta_su: np.ndarray,
    *,
    smoothing: float,
    pin_mask: np.ndarray | None,
    eta: float,
) -> np.ndarray:
    keep = 1.0 - smoothing
    if pin_mask is not None:
        allowed_cnt = np.maximum(pin_mask.sum(axis=0, keepdims=True), 1).astype(np.float64)
        sm = np.where(pin_mask, theta_su * keep + smoothing / allowed_cnt, 0.0)
    elif smoothing > 0.0:
        sm = theta_su * keep + smoothing / float(max(1, theta_su.shape[0]))
    else:
        sm = theta_su
    return sm * (1.0 - eta)


def _mask_oov_readings(
    paths: list[list[tuple[str, str]]], code_ids: dict[str, int]
) -> list[list[tuple[str, str]]]:
    return [
        [(code, _UNREAD if code not in code_ids else reading) for code, reading in path]
        for path in paths
    ]


def _count_spaced_oov(passages: Sequence[str], code_ids: dict[str, int]) -> tuple[int, int, int]:
    total = 0
    oov = 0
    oov_types: set[str] = set()
    for p in passages:
        for tok in p.split():
            total += 1
            if tok not in code_ids:
                oov += 1
                oov_types.add(tok)
    return oov, len(oov_types), total


def _decode_for_solution(
    fit_model: NgramLM,
    passages: list[str],
    code_ids: dict[str, int],
    best_theta_np: np.ndarray,
    *,
    cfg: CipherConfig,
    pm_np: np.ndarray | None,
    dec_null_prob: float | None,
    use_reserved: bool,
    device: Device = "cpu",
) -> list[list[tuple[str, str]]]:
    if use_reserved:
        eff_th = _reserved_decode_theta(
            best_theta_np, smoothing=cfg.val_smoothing, pin_mask=pm_np, eta=RESERVED_OOV_PROB
        )
        _, raw = viterbi_decode_ngram(
            fit_model,
            passages,
            code_ids,
            eff_th,
            max_code_length=cfg.max_code_length,
            boundaries=cfg.boundaries,
            smoothing=0.0,
            unknown_log_prob=math.log(RESERVED_OOV_PROB),
            pin_mask=pm_np,
            null_prob=dec_null_prob,
            device=device,
        )
        return _mask_oov_readings(raw, code_ids)
    _, paths = viterbi_decode_ngram(
        fit_model,
        passages,
        code_ids,
        best_theta_np,
        max_code_length=cfg.max_code_length,
        boundaries=cfg.boundaries,
        smoothing=min(1e-6, cfg.val_smoothing),
        pin_mask=pm_np,
        null_prob=dec_null_prob,
        device=device,
    )
    return paths


def _best_train_start_index(analysis: HillAnalysis) -> int:
    candidates = [
        s
        for s in analysis.summaries
        if s.status in ELIGIBLE_START_STATUSES and math.isfinite(s.objective)
    ]
    if not candidates:
        return analysis.hills[0].representative_start
    best = min(
        candidates,
        key=lambda s: train_start_rank_key(
            s,
            glyphs=analysis.train_glyphs,
            use_lower_bound=not analysis.training_order_resolved,
        ),
    )
    return best.index


def _select_best_start(
    analysis: HillAnalysis, warn_log: list[str], *, all_val_oov: bool = False
) -> tuple[int, float, bool, bool]:
    best_i = (
        analysis.best_start
        if analysis.best_start is not None
        else _best_train_start_index(analysis)
    )
    if all_val_oov:
        _emit_warn(
            "All validation tokens are unseen in training; predictive validation score is "
            "unavailable while training-objective selection and consensus remain active.",
            warn_log,
        )
        return best_i, -math.inf, False, True
    if analysis.val_scores is None:
        return best_i, float(analysis.summaries[best_i].objective), True, True
    raw_val = float(analysis.val_scores[best_i])
    if math.isfinite(raw_val):
        return best_i, raw_val, True, True
    _emit_warn(
        "Validation ciphertext could not be scored by the training-selected start; "
        "reporting val_scorable=False.",
        warn_log,
    )
    return best_i, -math.inf, False, True


def _train_consensus_stats(
    train_paths: Sequence[Sequence[tuple[str, str]]],
    codes: tuple[str, ...],
    units: tuple[str, ...],
) -> tuple[tuple[tuple[str, int], ...], tuple[float, ...]]:
    known = set(codes)
    clean_paths = tuple(
        tuple((c, r) for c, r in path if c in known and r not in (_UNREAD, _SKIPPED))
        for path in train_paths
    )
    counts = Counter(c for path in clean_paths for c, _ in path)
    prior = _unit_prior_from_paths(clean_paths, units)
    return tuple(sorted(counts.items())), tuple(float(x) for x in prior)


def _most_frequent(votes: Counter[str]) -> str:
    # All blanks count for the empty reading, which sorts first and so wins every tie.
    pooled = {**votes, "": votes[""] + votes[SPACE_SYMBOL]}
    winner = min(pooled, key=lambda reading: (-pooled[reading], reading))
    return SPACE_SYMBOL if not winner and votes[SPACE_SYMBOL] > votes[""] else winner


def final_key(
    fitting_paths: Sequence[Sequence[tuple[str, str]]], clues: Mapping[str, str] | None = None
) -> dict[str, tuple[str, float]]:
    """Give each cipher element the reading that it has most often in the fitting text.

    Nulls and word breaks vote together as blanks. Blanks win a tie with letters, and a null
    wins a tie with a word break. Tied letters follow alphabetical order. A skipped glyph
    does not vote.

    Args:
        fitting_paths: Viterbi paths of the fitting text as ``(code, reading)`` pairs.
        clues: Known readings. They cover elements that the fitting text never uses.

    Returns:
        ``{code: (reading, agreement)}`` sorted by code. ``agreement`` is the share of the
        element's votes for that reading, and 1 for a clue without votes.

    Examples:
        >>> path = [("5", "aw"), ("5", "m"), ("5", "aw"), ("5", "aw"), ("8", "#")]
        >>> final_key([path], clues={"23": "_"})
        {'23': ('_', 1.0), '5': ('aw', 0.75)}
    """
    votes: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for path in fitting_paths:
        for code, reading in path:
            if reading != _SKIPPED:
                votes[code][reading] += 1
    key = {code: (unit, 1.0) for code, unit in (clues or {}).items()}
    for code, own in votes.items():
        reading = _most_frequent(own)
        key[code] = (reading, own[reading] / own.total())
    return dict(sorted(key.items()))


def read_with_key(
    paths: Sequence[Sequence[tuple[str, str]]], key: Mapping[str, tuple[str, float]]
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Read each path again with the final key and keep its cipher elements.

    A skipped glyph stays skipped. An element without a key entry reads ``?``.

    Args:
        paths: Viterbi paths as ``(code, reading)`` pairs.
        key: The result of ``final_key``.

    Returns:
        The same elements in the same order, each with its one reading.

    Examples:
        >>> key = final_key([[("04", "e"), ("04", "e"), ("04", "a")]])
        >>> read_with_key([[("04", "a"), ("8", "#"), ("31", "n")]], key)
        ((('04', 'e'), ('8', '#'), ('31', '?')),)
    """
    readings = {code: reading for code, (reading, _) in key.items()}
    return tuple(
        tuple(
            (code, _SKIPPED if reading == _SKIPPED else readings.get(code, _UNREAD))
            for code, reading in path
        )
        for path in paths
    )


def _build_spaced_wall2_runs(
    passages: Sequence[str],
    code_ids: Mapping[str, int],
    escape_model: AtomicEscapeModel,
    *,
    unknown_code_id: int | None = None,
) -> tuple[list[Wall2Run], int, np.ndarray]:
    runs: list[Wall2Run] = []
    occ_codes: list[int] = []
    for text in passages:
        toks = text.split()
        n = len(toks)
        win = np.full((n + 1, 2), -1, dtype=np.int64)
        occ = np.full((n + 1, 2), -1, dtype=np.int64)
        esc_p = np.full(n, float(escape_model.oov_prob), dtype=np.float64)
        for pos, tok in enumerate(toks, start=1):
            cid = code_ids.get(tok, unknown_code_id)
            if cid is not None:
                win[pos, 1] = cid
                occ[pos, 1] = len(occ_codes)
                occ_codes.append(cid)
            if len(tok) == 1:
                esc_p[pos - 1] = escape_model.prob(tok)
        runs.append(Wall2Run(glyphs="?" * n, win=win, occ=occ, escape_probs=esc_p))
    return runs, len(occ_codes), np.asarray(occ_codes, dtype=np.int64)


def _build_wall2_runs_for_boundaries(
    passages: Sequence[str],
    code_ids: Mapping[str, int],
    max_code_length: int,
    boundaries: BoundaryMode,
    escape_model: AtomicEscapeModel,
    *,
    unknown_code_id: int | None = None,
) -> tuple[list[Wall2Run], int, np.ndarray]:
    if boundaries == "codes":
        return _build_spaced_wall2_runs(
            passages, code_ids, escape_model, unknown_code_id=unknown_code_id
        )
    return build_wall2_runs(passages, dict(code_ids), max_code_length, escape_model)


def _decode_wall2_step(
    step_start: int,
    step_kind: Literal["lexical", "null", "escape"],
    step_code_id: int,
    step_unit_id: int,
    clean: Sequence[str] | str,
    codes: Sequence[str],
    units: Sequence[str],
    unk_id: int | None,
) -> tuple[str, str]:
    if unk_id is not None and step_code_id == unk_id:
        tok = clean[step_start] if step_start < len(clean) else "?"
        return (tok, _UNREAD)
    if step_kind == "escape":
        glyph = clean[step_start] if step_start < len(clean) else "?"
        return (glyph, _SKIPPED)
    if step_kind == "null":
        return (codes[step_code_id], "")
    return (codes[step_code_id], units[step_unit_id])


def _decode_wall2_viterbi_steps(
    vit_steps: Sequence[object],
    clean: Sequence[str] | str,
    codes: Sequence[str],
    units: Sequence[str],
    unk_id: int | None,
) -> list[tuple[str, str]]:
    from .wall2_model import Wall2ViterbiStep

    # Supplied elements are known without a path, so ``read_with_key`` can still read them.
    if not vit_steps and not isinstance(clean, str):
        return [(token, _UNREAD) for token in clean]
    out: list[tuple[str, str]] = []
    for step in vit_steps:
        assert isinstance(step, Wall2ViterbiStep)
        out.append(
            _decode_wall2_step(
                step.start,
                step.kind,
                step.code_id,
                step.unit_id,
                clean,
                codes,
                units,
                unk_id,
            )
        )
    return out


def _decode_wall2_passages_with_stats(
    op: CompiledReadingOperator,
    passages: Sequence[str],
    code_ids: Mapping[str, int],
    codes: Sequence[str],
    params: Wall2Params,
    escape_model: AtomicEscapeModel,
    *,
    max_code_length: int,
    boundaries: BoundaryMode,
    escape_mode: EscapeMode,
    reserved_oov_prob: float = 0.0,
    val_smoothing: float = 0.0,
    pin_mask_np: np.ndarray | None = None,
) -> tuple[list[list[tuple[str, str]]], int]:
    """Decode passages using ordinary-first hard Viterbi with smoothed reserved-OOV fallback.

    For ``boundaries == "codes"`` with ``reserved_oov_prob > 0``:
    - Seen-only passages decode first under the original ``params``, preserving exact bitwise
      ordinary decoding including FP64 tie-breaking. If the original passage has non-finite
      score (for example adjacent explicit space marks under ``T_space^2 == 0``), decoding
      falls back to the smoothed reserved distribution and increments ``seen_fallback_count``.
    - Passages containing at least one unseen token decode directly under the smoothed
      reserved distribution, emitting ``(token, "?")`` at every unseen position.
    """
    use_reserved = boundaries == "codes" and reserved_oov_prob > 0.0
    unk_id = len(codes) if use_reserved else None
    raw_runs, _, _ = _build_wall2_runs_for_boundaries(
        passages, code_ids, max_code_length, boundaries, escape_model
    )
    raw_plan = prepare_wall2_viterbi(op, params, escape_mode=escape_mode)
    if not use_reserved:
        plain_out = [
            _decode_wall2_viterbi_steps(
                wall2_viterbi(op, run, params, escape_mode=escape_mode, plan=raw_plan).steps,
                text.split() if boundaries == "codes" else "".join(text.split()),
                codes,
                op.units,
                None,
            )
            for text, run in zip(passages, raw_runs, strict=True)
        ]
        return plain_out, 0

    dec_params = augment_wall2_params_reserved_oov(
        params, eta=reserved_oov_prob, smoothing=val_smoothing, pin_mask=pin_mask_np
    )
    res_runs, _, _ = _build_spaced_wall2_runs(
        passages, code_ids, escape_model, unknown_code_id=unk_id
    )
    res_plan = prepare_wall2_viterbi(op, dec_params, escape_mode=escape_mode)
    out: list[list[tuple[str, str]]] = []
    seen_fallbacks = 0
    for text, raw_run, res_run in zip(passages, raw_runs, res_runs, strict=True):
        toks = text.split()
        has_oov = any(tok not in code_ids for tok in toks)
        if not has_oov:
            vit_raw = wall2_viterbi(op, raw_run, params, escape_mode=escape_mode, plan=raw_plan)
            if math.isfinite(vit_raw.score):
                out.append(
                    _decode_wall2_viterbi_steps(vit_raw.steps, toks, codes, op.units, None)
                )
                continue
            seen_fallbacks += 1
        vit_res = wall2_viterbi(op, res_run, dec_params, escape_mode=escape_mode, plan=res_plan)
        out.append(_decode_wall2_viterbi_steps(vit_res.steps, toks, codes, op.units, unk_id))
    return out, seen_fallbacks


def _decode_wall2_passages(
    op: CompiledReadingOperator,
    passages: Sequence[str],
    code_ids: Mapping[str, int],
    codes: Sequence[str],
    params: Wall2Params,
    escape_model: AtomicEscapeModel,
    *,
    max_code_length: int,
    boundaries: BoundaryMode,
    escape_mode: EscapeMode,
    reserved_oov_prob: float = 0.0,
    val_smoothing: float = 0.0,
    pin_mask_np: np.ndarray | None = None,
) -> list[list[tuple[str, str]]]:
    paths, _ = _decode_wall2_passages_with_stats(
        op,
        passages,
        code_ids,
        codes,
        params,
        escape_model,
        max_code_length=max_code_length,
        boundaries=boundaries,
        escape_mode=escape_mode,
        reserved_oov_prob=reserved_oov_prob,
        val_smoothing=val_smoothing,
        pin_mask_np=pin_mask_np,
    )
    return paths


def _solve_cipher_char_trie(
    ciphertext: str | Sequence[str],
    reference_text: str | Sequence[str],
    *,
    val_ciphertext: str | Sequence[str] | None,
    eval_ciphertext: str | Sequence[str] | None,
    cfg: CipherConfig,
    pinned: dict[str, str],
    decode_train: bool,
    reference_works: Sequence[Sequence[str]] | None,
    fixed_reading_inventory: Sequence[str] | None,
    fixed_alphabet: Sequence[str] | None,
    dev: Device,
    warn_log: list[str],
    t_total: float,
    squarem: bool,
) -> CipherSolution:
    train_p, val_p, eval_p, reused_val = _resolve_splits(
        ciphertext, val_ciphertext, eval_ciphertext, cfg, warn_log
    )
    min_cnt = _resolve_min_count(cfg, warn_log)
    codes, code_ids = _collect_codes(train_p, cfg.max_code_length, cfg.boundaries, min_cnt)
    words = (
        [w for wk in reference_works for w in wk if w.strip()]
        if reference_works is not None
        else _parse_reference(reference_text)
    )
    if fixed_reading_inventory is not None:
        from .char_trie import deduplicate_reading_units

        inv_units = deduplicate_reading_units(
            fixed_reading_inventory,
            fold=cfg.ortho_fold,
            boundary_marks=cfg.boundary_marks,
        )
    else:
        per_len_ovr = (
            None
            if (cfg.plain_units_by_length is not None or cfg.plain_units_per_length == 2)
            else cfg.plain_units_per_length
        )
        inv_units = build_v2_reading_inventory(
            words,
            max_unit_length=cfg.max_unit_length,
            ortho_fold=cfg.ortho_fold,
            boundary_marks=cfg.boundary_marks,
            plain_units_per_length=per_len_ovr,
            plain_units_by_length=cfg.plain_units_by_length,
        )
    codes, code_ids, merged_units = _merge_pinned_vocab(
        codes, code_ids, inv_units, pinned, cfg.boundaries
    )
    lm = build_char_trie_lm(
        words,
        order=cfg.lm_order,
        max_contexts=cfg.char_contexts,
        boundary_marks=cfg.boundary_marks,
        ortho_fold=cfg.ortho_fold,
        alphabet=fixed_alphabet,
        work_word_lists=reference_works,
    )
    op = compile_reading_operator(lm, merged_units, allow_nulls=cfg.allow_nulls)
    inv_hash = reading_inventory_hash(op.units)
    esc = build_atomic_escape_model(train_p)
    pin_mask = _build_pin_mask(pinned, codes, op.units, code_ids)
    pm_np = None if pin_mask is None else pin_mask.numpy()

    use_reserved = cfg.boundaries == "codes" and cfg.code_oov_policy == "reserved"
    val_oov_n, val_oov_types_n, val_tok_n = (
        _count_spaced_oov(val_p, code_ids) if cfg.boundaries == "codes" else (0, 0, 0)
    )
    eval_oov_n, eval_oov_types_n, _ = (
        _count_spaced_oov(eval_p, code_ids) if cfg.boundaries == "codes" else (0, 0, 0)
    )
    all_val_oov = use_reserved and val_tok_n > 0 and val_oov_n == val_tok_n
    oov_id = len(codes) if use_reserved else None
    oov_eta = RESERVED_OOV_PROB if use_reserved else 0.0
    eval_smooth = cfg.val_smoothing if use_reserved else 0.0

    train_runs, train_occ, train_occ_codes = _build_wall2_runs_for_boundaries(
        train_p, code_ids, cfg.max_code_length, cfg.boundaries, esc
    )
    val_runs, val_occ, _ = _build_wall2_runs_for_boundaries(
        val_p, code_ids, cfg.max_code_length, cfg.boundaries, esc, unknown_code_id=oov_id
    )
    cohort_cfg = Wall2CohortConfig(
        starts=cfg.starts,
        max_updates=200 if cfg.max_updates is None else cfg.max_updates,
        regularization=cfg.regularization,
        pr1_inner_steps=cfg.pr1_inner_steps,
        escape_mode=cfg.escape_mode,
        max_escape=_MAX_ESCAPE_RATE,
        null_prior=cfg.null_prior if cfg.allow_nulls else 0.0,
        learn_null_fraction=cfg.learn_null_fraction and cfg.allow_nulls,
        max_null_fraction=cfg.max_null_fraction if cfg.allow_nulls else 0.0,
        mdl_length_scale=cfg.mdl_length_scale,
        start_kind=cfg.start_kind,
        seed=cfg.seed,
        wave_size=cfg.wave_size,
        profiling_tolerance=cfg.tolerance,
    )
    cohort = analyze_wall2_hills(
        op,
        train_runs,
        train_occ,
        train_occ_codes,
        codes,
        train_p,
        cohort_cfg,
        val_runs=val_runs,
        val_occurrences=val_occ,
        val_passages=val_p,
        escape_model=esc,
        pin_mask=pin_mask,
        device=dev,
        reserved_oov_prob=oov_eta,
        val_smoothing=eval_smooth,
        squarem=squarem,
    )
    for w_msg in cohort.warnings:
        _emit_warn(w_msg, warn_log)
    analysis = cohort.analysis
    if not analysis.hills:
        raise RuntimeError("All v2 char-trie optimization starts failed to produce a valid key")
    _warn_analysis_status(analysis, cfg, warn_log)
    best_i, val_sc, val_scorable, sel_info = _select_best_start(
        analysis, warn_log, all_val_oov=all_val_oov
    )
    best_params = cohort.all_params[best_i]
    tr_slots = _count_boundary_units(train_p, cfg.boundaries)
    mean_len = float(tr_slots) / max(1e-9, float(analysis.summaries[best_i].pieces))
    raw_val_paths, val_seen_fb = _decode_wall2_passages_with_stats(
        op,
        val_p,
        code_ids,
        codes,
        best_params,
        esc,
        max_code_length=cfg.max_code_length,
        boundaries=cfg.boundaries,
        escape_mode=cfg.escape_mode,
        reserved_oov_prob=oov_eta,
        val_smoothing=eval_smooth,
        pin_mask_np=pm_np,
    )
    if eval_ciphertext is None:
        raw_paths, eval_seen_fb = raw_val_paths, val_seen_fb
    else:
        raw_paths, eval_seen_fb = _decode_wall2_passages_with_stats(
            op,
            eval_p,
            code_ids,
            codes,
            best_params,
            esc,
            max_code_length=cfg.max_code_length,
            boundaries=cfg.boundaries,
            escape_mode=cfg.escape_mode,
            reserved_oov_prob=oov_eta,
            val_smoothing=eval_smooth,
            pin_mask_np=pm_np,
        )
    raw_train_paths = _decode_wall2_passages(
        op,
        train_p,
        code_ids,
        codes,
        best_params,
        esc,
        max_code_length=cfg.max_code_length,
        boundaries=cfg.boundaries,
        escape_mode=cfg.escape_mode,
        reserved_oov_prob=0.0,
        val_smoothing=0.0,
        pin_mask_np=pm_np,
    )
    tr_counts, tr_prior = _train_consensus_stats(raw_train_paths, codes, op.units)
    key = final_key(raw_train_paths, pinned)
    paths = read_with_key(raw_paths, key)
    dec_runs = tuple("".join(reading for _, reading in path) for path in paths)
    sep = "" if cfg.boundaries == "hidden" else "\n"
    val_bpg_best = (
        None if cohort.val_bpg_scores is None else float(cohort.val_bpg_scores[best_i])
    )
    use_ws = cfg.start_kind == "width_stratified" or (
        cfg.start_kind == "auto" and any(len(c) > 1 for c in codes)
    )
    start_kind_used: Literal["dirichlet", "width_stratified"] = (
        "width_stratified" if use_ws else "dirichlet"
    )
    return CipherSolution(
        decoded_text=sep.join(dec_runs),
        decoded_runs=dec_runs,
        paths=paths,
        key=tuple(key.items()),
        best_start=best_i,
        val_score=val_sc,
        train_objective=float(analysis.summaries[best_i].objective),
        hills=analysis.hills,
        summaries=analysis.summaries,
        theta=analysis.theta[best_i],
        all_theta=analysis.theta,
        codes=codes,
        units=op.units,
        device=dev,
        mean_length=mean_len,
        wall_seconds=perf_counter() - t_total,
        warnings=tuple(warn_log),
        val_paths=read_with_key(raw_val_paths, key),
        homophonic_warmstart_used=False,
        val_scores=analysis.val_scores,
        val_scorable=val_scorable,
        val_reused_train=reused_val,
        constrain_mean_length=False,
        null_fraction=float(analysis.summaries[best_i].null_fraction),
        fit_wall_seconds=analysis.wall_seconds,
        train_paths=read_with_key(raw_train_paths, key) if decode_train else (),
        val_oov_tokens=val_oov_n,
        eval_oov_tokens=eval_oov_n,
        val_oov_types=val_oov_types_n,
        eval_oov_types=eval_oov_types_n,
        selection_informative=sel_info,
        max_code_length=cfg.max_code_length,
        max_unit_length=cfg.max_unit_length,
        mean_length_policy=cfg.mean_length_policy,
        e_steps=analysis.e_steps,
        scalar_probes=analysis.scalar_probes,
        start_kind_used=start_kind_used,
        effective_wave_size=analysis.effective_wave_size,
        train_code_counts=tr_counts,
        train_unit_prior=tr_prior,
        training_order_resolved=analysis.training_order_resolved,
        train_glyphs=analysis.train_glyphs,
        lm_topology="char_trie",
        char_trie_op=op,
        escape_model=esc,
        wall2_params=best_params,
        all_wall2_params=cohort.all_params,
        wall2_certificates=cohort.certificates,
        inventory_hash=inv_hash,
        val_bits_per_glyph=val_bpg_best,
        val_atomic_floor_bpg=cohort.val_atomic_floor_bpg,
        wall2_rescued_starts_count=len(cohort.rescued_starts_ever),
        val_seen_fallbacks=val_seen_fb,
        eval_seen_fallbacks=eval_seen_fb,
        squarem_proposals=cohort.squarem_proposals,
        squarem_accepts=cohort.squarem_accepts,
    )


def solve_cipher(
    ciphertext: str | Sequence[str],
    reference_text: str | Sequence[str],
    *,
    val_ciphertext: str | Sequence[str] | None = None,
    eval_ciphertext: str | Sequence[str] | None = None,
    config: CipherConfig | None = None,
    pinned_codes: Mapping[str, str] | None = None,
    decode_train: bool = False,
    reference_works: Sequence[Sequence[str]] | None = None,
    fixed_reading_inventory: Sequence[str] | None = None,
    fixed_alphabet: Sequence[str] | None = None,
    squarem: bool = False,
) -> CipherSolution:
    """Fit a blind or semi-supervised substitution cipher (widths 1..20) and decode held-out text.

    Args:
        ciphertext: Training ciphertext (or full ciphertext when ``val_ciphertext`` is None).
        reference_text: Independent candidate-language text (words separated by whitespace).
        val_ciphertext: Optional held-out ciphertext for scoring the fit after start selection.
        eval_ciphertext: Optional separate ciphertext decoded with the frozen selected key
            (defaults to ``val_ciphertext`` if omitted).
        config: Optional ``CipherConfig`` (defaults work out of the box).
        pinned_codes: Optional mapping ``{cipher_code: plain_unit}`` pinning known
            code assignments or null codes (``""`` with ``allow_nulls=True``)
            with exact simplex zero-masking while preserving homophones for every unit.
        squarem: Opt into safeguarded acceleration for the character model. Defaults to off.
        decode_train: Also Viterbi-decode ``train`` under the selected key and store paths in
            ``solution.train_paths`` (useful for freezing a training-only code map).

    Returns:
        ``CipherSolution`` containing decoded text, ordered spans, clustered hills, fitted key,
        and any warnings emitted during execution.

    Raises:
        ValueError: Invalid widths (> 20 or < 1), empty inputs, or invalid config/pin values.

    Examples:
        >>> ref = "ab ba ab ab ba ab ba ab ab ba " * 8
        >>> sol = solve_cipher(
        ...     "xyyxxyxyyxxyxyyxxyxy",
        ...     ref,
        ...     config=CipherConfig(
        ...         max_code_length=1, max_unit_length=1, starts=4, max_updates=20,
        ...         mode="exact", regularization="none", device="cpu", seed=3,
        ...     ),
        ... )
        >>> len(sol.decoded_text) > 0 and sol.best_start >= 0
        True
    """
    t_total = perf_counter()
    cfg = CipherConfig() if config is None else config
    warn_log: list[str] = []
    eff_mode = _validate_config(cfg, warn_log)
    pinned = _normalize_pinned_codes(pinned_codes, cfg)
    dev = _resolve_device(cfg.device, warn_log)
    if squarem and cfg.lm_topology != "char_trie":
        raise ValueError("SQUAREM requires the character language model")
    if cfg.lm_topology == "char_trie":
        return _solve_cipher_char_trie(
            ciphertext,
            reference_text,
            val_ciphertext=val_ciphertext,
            eval_ciphertext=eval_ciphertext,
            cfg=cfg,
            pinned=pinned,
            decode_train=decode_train,
            reference_works=reference_works,
            fixed_reading_inventory=fixed_reading_inventory,
            fixed_alphabet=fixed_alphabet,
            dev=dev,
            warn_log=warn_log,
            t_total=t_total,
            squarem=squarem,
        )

    train_p, val_p, eval_p, reused_val = _resolve_splits(
        ciphertext, val_ciphertext, eval_ciphertext, cfg, warn_log
    )
    min_cnt = _resolve_min_count(cfg, warn_log)

    codes, code_ids = _collect_codes(train_p, cfg.max_code_length, cfg.boundaries, min_cnt)
    if not cfg.homophonic_warmstart and not pinned:
        _, fit_model = _cached_ngram_lm(reference_text, cfg)
        seqs: list[tuple[str, ...]] = []
    else:
        words = _parse_reference(reference_text)
        base_units = build_unit_inventory(
            words,
            max_unit_length=cfg.max_unit_length,
            plain_units_per_length=cfg.plain_units_per_length,
            plain_units_by_length=cfg.plain_units_by_length,
        )
        codes, code_ids, merged_units = _merge_pinned_vocab(
            codes, code_ids, base_units, pinned, cfg.boundaries
        )
        seqs = segment_reference(words, merged_units, cfg.max_unit_length)
        _, fit_model = _cached_ngram_lm(reference_text, cfg, units_override=merged_units)
    units = fit_model.units
    pin_mask = _build_pin_mask(pinned, codes, units, code_ids)

    use_reserved = cfg.boundaries == "codes" and cfg.code_oov_policy == "reserved"
    val_oov_n, val_oov_types_n, val_tok_n = (
        _count_spaced_oov(val_p, code_ids) if cfg.boundaries == "codes" else (0, 0, 0)
    )
    eval_oov_n, eval_oov_types_n, _ = (
        _count_spaced_oov(eval_p, code_ids) if cfg.boundaries == "codes" else (0, 0, 0)
    )
    all_val_oov = use_reserved and val_tok_n > 0 and val_oov_n == val_tok_n

    train_runs = build_runs(
        train_p, code_ids, max_code_length=cfg.max_code_length, boundaries=cfg.boundaries
    )
    val_runs = build_runs(
        val_p,
        code_ids,
        max_code_length=cfg.max_code_length,
        boundaries=cfg.boundaries,
        unknown_code_id=len(codes) if use_reserved else None,
    )
    mean_len, effective_constrain, starts, code_sigma, eff_updates, used_mdl, start_kind_used = (
        _prepare_fit_schedule(train_p, train_runs, codes, units, cfg, warn_log)
    )
    warm_used = _maybe_inject_homophonic_start(starts, train_p, codes, units, seqs, cfg, pinned)
    _apply_pin_mask_starts(starts, pin_mask)
    null_init = (
        torch.full((cfg.starts,), float(cfg.null_prior), dtype=torch.float64)
        if cfg.allow_nulls
        else None
    )
    fit_cfg = FastFitConfig(
        mean_length=mean_len,
        max_updates=eff_updates,
        mode=eff_mode,
        regularization=cfg.regularization,
        tolerance=cfg.tolerance,
        zero_face_escape=cfg.zero_face_escape,
        constrain_mean_length=effective_constrain,
        seed=cfg.seed,
        learn_null_fraction=cfg.learn_null_fraction and cfg.allow_nulls,
        max_null_fraction=cfg.max_null_fraction,
        pr1_inner_steps=cfg.pr1_inner_steps,
    )
    analysis: HillAnalysis = analyze_hills(
        fit_model,
        train_runs,
        len(codes),
        starts,
        fit_cfg,
        device=dev,
        val_runs=val_runs,
        val_smoothing=cfg.val_smoothing,
        wave_size=cfg.wave_size,
        pin_mask=pin_mask,
        null_prob_init=null_init,
        reserved_oov_prob=RESERVED_OOV_PROB if use_reserved else 0.0,
        code_sigma=code_sigma,
    )
    if not analysis.hills:
        raise RuntimeError("All optimization starts failed to produce a valid key")
    _warn_analysis_status(analysis, cfg, warn_log)

    best_i, val_sc, val_scorable, sel_info = _select_best_start(
        analysis, warn_log, all_val_oov=all_val_oov
    )
    if used_mdl:
        tr_slots = _count_boundary_units(train_p, cfg.boundaries)
        mean_len = float(tr_slots) / max(1e-9, float(analysis.summaries[best_i].pieces))
    best_theta = analysis.theta[best_i]
    best_null_frac = float(analysis.summaries[best_i].null_fraction)
    dec_null_prob = best_null_frac if fit_model.null_prior > 0.0 else None
    pm_np = None if pin_mask is None else pin_mask.numpy()
    best_th_np = best_theta.numpy()
    raw_val_paths = _decode_for_solution(
        fit_model,
        val_p,
        code_ids,
        best_th_np,
        cfg=cfg,
        pm_np=pm_np,
        dec_null_prob=dec_null_prob,
        use_reserved=use_reserved,
        device=dev,
    )
    raw_paths = (
        raw_val_paths
        if eval_ciphertext is None
        else _decode_for_solution(
            fit_model,
            eval_p,
            code_ids,
            best_th_np,
            cfg=cfg,
            pm_np=pm_np,
            dec_null_prob=dec_null_prob,
            use_reserved=use_reserved,
            device=dev,
        )
    )
    raw_train_paths = _decode_for_solution(
        fit_model,
        train_p,
        code_ids,
        best_th_np,
        cfg=cfg,
        pm_np=pm_np,
        dec_null_prob=dec_null_prob,
        use_reserved=use_reserved,
        device=dev,
    )
    tr_counts, tr_prior = _train_consensus_stats(raw_train_paths, codes, units)
    key = final_key(raw_train_paths, pinned)
    paths = read_with_key(raw_paths, key)
    dec_runs = tuple("".join(reading for _, reading in path) for path in paths)
    sep = "" if cfg.boundaries == "hidden" else "\n"
    return CipherSolution(
        decoded_text=sep.join(dec_runs),
        decoded_runs=dec_runs,
        paths=paths,
        key=tuple(key.items()),
        best_start=best_i,
        val_score=val_sc,
        train_objective=float(analysis.summaries[best_i].objective),
        hills=analysis.hills,
        summaries=analysis.summaries,
        theta=best_theta,
        all_theta=analysis.theta,
        codes=codes,
        units=units,
        device=dev,
        mean_length=mean_len,
        wall_seconds=perf_counter() - t_total,
        warnings=tuple(warn_log),
        val_paths=read_with_key(raw_val_paths, key),
        homophonic_warmstart_used=warm_used,
        val_scores=analysis.val_scores,
        val_scorable=val_scorable,
        val_reused_train=reused_val,
        constrain_mean_length=effective_constrain,
        null_fraction=best_null_frac,
        fit_wall_seconds=analysis.wall_seconds,
        train_paths=read_with_key(raw_train_paths, key) if decode_train else (),
        val_oov_tokens=val_oov_n,
        eval_oov_tokens=eval_oov_n,
        val_oov_types=val_oov_types_n,
        eval_oov_types=eval_oov_types_n,
        selection_informative=sel_info,
        max_code_length=cfg.max_code_length,
        max_unit_length=cfg.max_unit_length,
        mean_length_policy=cfg.mean_length_policy,
        e_steps=analysis.e_steps,
        scalar_probes=analysis.scalar_probes,
        start_kind_used=start_kind_used,
        effective_wave_size=analysis.effective_wave_size,
        train_code_counts=tr_counts,
        train_unit_prior=tr_prior,
        training_order_resolved=analysis.training_order_resolved,
        train_glyphs=analysis.train_glyphs,
    )


def decode_solution_start(
    solution: CipherSolution,
    start_index: int,
    passages: str | Sequence[str],
    reference_text: str | Sequence[str],
    config: CipherConfig,
    *,
    pinned_codes: Mapping[str, str] | None = None,
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Viterbi-decode ``passages`` using one fitted start from ``solution``.

    The readings are those in context, before ``final_key`` gives each element one reading.

    Reuses the cached ``NgramLM`` and exact readout smoothing, OOV reservation, and learned
    null probability used by ``solve_cipher`` for ``solution.best_start``.

    Args:
        solution: Completed ``CipherSolution`` containing ``all_theta`` and ``summaries``.
        start_index: Zero-based start index in ``0..len(solution.summaries) - 1``.
        passages: Ciphertext passage(s) to decode under ``start_index``.
        reference_text: Exact reference corpus used to fit ``solution``.
        config: Exact ``CipherConfig`` used to fit ``solution``.
        pinned_codes: Optional pinned code assignments matching ``solve_cipher``.

    Returns:
        Per-passage tuple of ``(code, reading)`` Viterbi pairs.

    Raises:
        IndexError: ``start_index`` is outside ``0..len(solution.summaries) - 1``.

    Examples:
        >>> callable(decode_solution_start)
        True
    """
    if not (0 <= start_index < len(solution.summaries)):
        raise IndexError(
            f"start_index={start_index} outside 0..{len(solution.summaries) - 1}"
        )
    if solution.lm_topology == "char_trie":
        if (
            solution.char_trie_op is None
            or solution.escape_model is None
            or start_index >= len(solution.all_wall2_params)
        ):
            raise RuntimeError(
                "char_trie solution is missing char_trie_op, escape_model, or all_wall2_params"
            )
        norm_p = _normalize_passages(passages, config.boundaries, config.passage_chunk_len)
        code_ids = {c: i for i, c in enumerate(solution.codes)}
        use_res = config.boundaries == "codes" and config.code_oov_policy == "reserved"
        pinned = _normalize_pinned_codes(pinned_codes, config)
        pin_m = _build_pin_mask(pinned, solution.codes, solution.units, code_ids)
        pm_np = None if pin_m is None else pin_m.numpy()
        raw_v2 = _decode_wall2_passages(
            solution.char_trie_op,
            norm_p,
            code_ids,
            solution.codes,
            solution.all_wall2_params[start_index],
            solution.escape_model,
            max_code_length=config.max_code_length,
            boundaries=config.boundaries,
            escape_mode=config.escape_mode,
            reserved_oov_prob=RESERVED_OOV_PROB if use_res else 0.0,
            val_smoothing=config.val_smoothing if use_res else 0.0,
            pin_mask_np=pm_np,
        )
        return tuple(tuple(path) for path in raw_v2)
    warn_sink: list[str] = []
    dev = _resolve_device(config.device, warn_sink)
    pinned = _normalize_pinned_codes(pinned_codes, config)
    norm_p = _normalize_passages(passages, config.boundaries, config.passage_chunk_len)
    code_ids = {c: i for i, c in enumerate(solution.codes)}
    base_units = tuple(u for u in solution.units if u)
    _, fit_model = _cached_ngram_lm(reference_text, config, units_override=base_units)
    pin_mask = _build_pin_mask(pinned, solution.codes, fit_model.units, code_ids)
    pm_np = None if pin_mask is None else pin_mask.numpy()
    use_reserved = config.boundaries == "codes" and config.code_oov_policy == "reserved"
    null_frac = float(solution.summaries[start_index].null_fraction)
    dec_null_prob = null_frac if fit_model.null_prior > 0.0 else None
    theta_np = solution.all_theta[start_index].detach().cpu().numpy()
    raw_paths = _decode_for_solution(
        fit_model,
        norm_p,
        code_ids,
        theta_np,
        cfg=config,
        pm_np=pm_np,
        dec_null_prob=dec_null_prob,
        use_reserved=use_reserved,
        device=dev,
    )
    return tuple(tuple(path) for path in raw_paths)


def decoded_code_map(solution: CipherSolution) -> dict[str, tuple[str, int, float]]:
    """List the key entry of each cipher element in ``solution.paths``.

    The key comes from decoded readings instead of raw emission ``argmax_u P(code | unit)``, so
    rare or unused plaintext units cannot steal code labels from frequent units.

    Args:
        solution: Fitted ``CipherSolution`` returned by ``solve_cipher``.

    Returns:
        Mapping ``{code: (reading, count, agreement)}`` sorted by code. ``reading`` is ``""``
        for a null. ``count`` is the number of times that the element occurs in
        ``solution.paths``, without skipped glyphs. See ``final_key`` for ``agreement``.

    Examples:
        >>> ref = "ab ba ab ab ba ab ba ab ab ba " * 8
        >>> sol = solve_cipher(
        ...     "xyyxxyxyyxxyxyyxxyxy",
        ...     ref,
        ...     config=CipherConfig(
        ...         max_code_length=1, max_unit_length=1, starts=4, max_updates=20,
        ...         mode="exact", regularization="none", device="cpu", seed=3,
        ...     ),
        ... )
        >>> sorted(decoded_code_map(sol))
        ['x', 'y']
    """
    counts = Counter(
        code for path in solution.paths for code, reading in path if reading != _SKIPPED
    )
    return {
        code: (reading, counts[code], agreement)
        for code, (reading, agreement) in solution.key
        if code in counts
    }


def _unit_prior_from_paths(
    paths: Sequence[Sequence[tuple[str, str]]], units: tuple[str, ...]
) -> np.ndarray:
    counts: Counter[str] = Counter(reading for path in paths for _, reading in path)
    total = float(sum(counts.values()))
    n_units = max(1, len(units))
    if total <= 0.0:
        return np.full(n_units, 1.0 / float(n_units), dtype=np.float64)
    floor = 1e-6 / float(n_units)
    raw = np.array([counts.get(u, 0) / total + floor for u in units], dtype=np.float64)
    return raw / float(raw.sum())


def _consensus_vote(
    post: np.ndarray,
    units: tuple[str, ...],
    min_agree: float,
    min_posterior: float,
    allow_null: bool,
) -> str | None:
    sums = post.sum(axis=1)
    valid = sums > 1e-18
    n_valid = int(valid.sum())
    if n_valid < max(2, round(post.shape[0] * min_agree)):
        return None
    probs = post[valid] / sums[valid, None]
    winners = probs.argmax(axis=1)
    best_u, votes = Counter(int(w) for w in winners).most_common(1)[0]
    if votes / float(n_valid) < min_agree:
        return None
    agree_probs = probs[winners == best_u, best_u]
    if float(agree_probs.mean()) < min_posterior:
        return None
    unit = units[best_u]
    return None if (unit == "" and not allow_null) else unit


def _top_train_start_indices(solution: CipherSolution, top_k: int) -> list[int]:
    eligible = [
        s
        for s in solution.summaries
        if s.status in ELIGIBLE_START_STATUSES and math.isfinite(s.objective)
    ]
    if not eligible:
        return []
    eligible.sort(
        key=lambda s: train_start_rank_key(
            s,
            glyphs=solution.train_glyphs,
            use_lower_bound=not solution.training_order_resolved,
        )
    )
    return [s.index for s in eligible[:top_k]]


def _resolve_consensus_support(
    solution: CipherSolution,
) -> tuple[dict[str, int], np.ndarray] | None:
    if solution.train_code_counts and len(solution.train_unit_prior) == len(solution.units):
        return (
            dict(solution.train_code_counts),
            np.asarray(solution.train_unit_prior, dtype=np.float64),
        )
    if solution.train_paths:
        tr_counts, tr_prior = _train_consensus_stats(
            solution.train_paths, solution.codes, solution.units
        )
        return dict(tr_counts), np.asarray(tr_prior, dtype=np.float64)
    return None


def consensus_code_pins(
    solution: CipherSolution,
    *,
    top_k: int = 10,
    max_val_gap: float | None = None,
    min_agree: float = 0.80,
    min_posterior: float = 0.45,
    min_count: int = 3,
    min_polled: int = 2,
    allow_null: bool = False,
) -> dict[str, str]:
    """Extract training-only multi-start consensus code readings (zero validation/ground truth).

    Ranks eligible starts strictly by profiled penalized training objective, polls the top
    ``top_k`` starts, computes Bayes posteriors ``P(unit) * theta[code, unit]`` using the
    winning start's training Viterbi reading prior, and returns codes with training support
    at least ``min_count`` whose polled starts agree at least ``min_agree`` with mean
    posterior at least ``min_posterior``.

    Args:
        solution: Fitted ``CipherSolution`` returned by ``solve_cipher``.
        top_k: Maximum number of top training-ranked starts to poll (default 10).
        max_val_gap: Deprecated legacy parameter retained for API compatibility (ignored).
        min_agree: Minimum fraction of polled starts agreeing on the same unit in ``(0, 1]``.
        min_posterior: Minimum mean Bayes posterior across agreeing starts in ``(0, 1]``.
        min_count: Minimum training Viterbi occurrences of a code required to be eligible.
        min_polled: Minimum number of eligible starts required before emitting any pins (>= 2).
        allow_null: Whether to include consensus ``""`` (null) assignments.

    Returns:
        Mapping ``{code: unit}`` of high-confidence consensus assignments.

    Raises:
        ValueError: Invalid threshold arguments.

    Examples:
        >>> ref = "ab ba ab ab ba ab ba ab ab ba " * 8
        >>> sol = solve_cipher(
        ...     "xyyxxyxyyxxyxyyxxyxy",
        ...     ref,
        ...     config=CipherConfig(
        ...         max_code_length=1, max_unit_length=1, starts=4, max_updates=20,
        ...         mode="exact", regularization="none", device="cpu", seed=3,
        ...     ),
        ... )
        >>> isinstance(consensus_code_pins(sol, top_k=4, min_count=1), dict)
        True
    """
    if top_k < 2 or min_polled < 2 or not (0.0 < min_agree <= 1.0) or not (
        0.0 < min_posterior <= 1.0
    ):
        raise ValueError(
            "top_k and min_polled must be >= 2 and min_agree/min_posterior must lie in (0, 1]"
        )
    if min_count < 0 or (max_val_gap is not None and max_val_gap < 0.0):
        raise ValueError("min_count and max_val_gap must be nonnegative")
    order = _top_train_start_indices(solution, top_k)
    if len(order) < min_polled:
        return {}
    support = _resolve_consensus_support(solution)
    if support is None:
        return {}
    code_counts, prior = support
    thetas = solution.all_theta[order].numpy()
    pins: dict[str, str] = {}
    for cid, code in enumerate(solution.codes):
        if code_counts.get(code, 0) < min_count:
            continue
        chosen = _consensus_vote(
            thetas[:, cid, :] * prior[None, :],
            solution.units,
            min_agree,
            min_posterior,
            allow_null,
        )
        if chosen is not None:
            pins[code] = chosen
    return pins


def consensus_threshold_grid(
    solution: CipherSolution,
    *,
    allow_null: bool = False,
    agree_grid: Sequence[float] = CONSENSUS_SENSITIVITY_AGREE_GRID,
    posterior_grid: Sequence[float] = CONSENSUS_SENSITIVITY_POSTERIOR_GRID,
    top_k: int = 10,
    max_val_gap: float | None = None,
    min_count: int = 3,
    min_polled: int = 2,
) -> tuple[ConsensusThresholdPoint, ...]:
    """Evaluate zero-refit consensus pin counts over ``agree_grid x posterior_grid``.

    Examples:
        >>> callable(consensus_threshold_grid)
        True
    """
    pts: list[ConsensusThresholdPoint] = []
    for min_agree in agree_grid:
        for min_post in posterior_grid:
            pins = consensus_code_pins(
                solution,
                top_k=top_k,
                max_val_gap=max_val_gap,
                min_agree=min_agree,
                min_posterior=min_post,
                min_count=min_count,
                min_polled=min_polled,
                allow_null=allow_null,
            )
            ne_cnt = sum(1 for u in pins.values() if u != "")
            pts.append(
                ConsensusThresholdPoint(
                    min_agree=float(min_agree),
                    min_posterior=float(min_post),
                    nonempty_count=ne_cnt,
                    empty_count=len(pins) - ne_cnt,
                )
            )
    return tuple(pts)


def _shuffle_one_passage(passage: str, boundaries: BoundaryMode, rng: np.random.Generator) -> str:
    match boundaries:
        case "hidden":
            chars = list(passage)
            rng.shuffle(chars)
            return "".join(chars)
        case "words":
            words_out: list[str] = []
            for tok in passage.split():
                chars = list(tok)
                rng.shuffle(chars)
                words_out.append("".join(chars))
            return " ".join(words_out)
        case "codes":
            toks = passage.split()
            rng.shuffle(toks)
            return " ".join(toks)


def shuffle_ciphertext(
    passages: Sequence[str], boundaries: BoundaryMode, seed: int
) -> tuple[str, ...]:
    """Deterministically shuffle passages while preserving lengths and boundary structure.

    Args:
        passages: Ordered ciphertext passages (already split into train or validation).
        boundaries: ``"hidden"`` shuffles glyphs per passage; ``"words"`` shuffles glyphs
            inside each word; ``"codes"`` shuffles whole space-separated code tokens.
        seed: Deterministic NumPy RNG seed.

    Returns:
        Tuple of shuffled passages matching input lengths and boundary counts.

    Examples:
        >>> sorted(shuffle_ciphertext(["abcd"], "hidden", seed=0)[0])
        ['a', 'b', 'c', 'd']
    """
    rng = np.random.default_rng(seed)
    return tuple(_shuffle_one_passage(p, boundaries, rng) for p in passages)


def _count_boundary_units(passages: Sequence[str], boundaries: BoundaryMode) -> int:
    match boundaries:
        case "codes":
            return sum(len(p.split()) for p in passages)
        case "words":
            return sum(len(tok) for p in passages for tok in p.split())
        case "hidden":
            return sum(len(p) for p in passages)


def count_boundary_positions(passages: Sequence[str], boundaries: BoundaryMode) -> int:
    """Count scored positions for bits-per-position normalization under ``boundaries``.

    Counts code tokens when ``boundaries == "codes"`` (invariant to arbitrary sign label
    lengths such as ``"A"`` vs ``"LONG_SIGN_NAME"``), glyph characters inside words when
    ``boundaries == "words"``, and raw glyphs when ``boundaries == "hidden"``.

    Examples:
        >>> count_boundary_positions(["AR AI AB"], "codes")
        3
        >>> count_boundary_positions(["ab cd"], "words")
        4
        >>> count_boundary_positions(["abcd"], "hidden")
        4
    """
    return _count_boundary_units(passages, boundaries)


def _run_one_shuffle_replicate(
    rep: int,
    train_p: Sequence[str],
    val_p: Sequence[str],
    reference_text: str | Sequence[str],
    cfg: CipherConfig,
    *,
    reused: bool,
    pinned_codes: Mapping[str, str] | None,
) -> ShuffleControlRun:
    shuf_seed = cfg.seed + 1009 * (rep + 1)
    shuf_train = shuffle_ciphertext(train_p, cfg.boundaries, shuf_seed)
    shuf_val = shuf_train if reused else shuffle_ciphertext(val_p, cfg.boundaries, shuf_seed + 1)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shuf_sol = solve_cipher(
                shuf_train,
                reference_text,
                val_ciphertext=shuf_val,
                config=cfg,
                pinned_codes=pinned_codes,
            )
    except RuntimeError as exc:
        warnings.warn(
            f"Shuffle replicate {rep} (seed={shuf_seed}) failed all starts: {exc}",
            UserWarning,
            stacklevel=3,
        )
        return ShuffleControlRun(
            replicate=rep,
            shuffle_seed=shuf_seed,
            val_score=-math.inf,
            val_scorable=False,
            consensus_count=0,
            failed_starts=cfg.starts,
            best_start_status="failed",
            status="failed",
        )
    pins = consensus_code_pins(shuf_sol, allow_null=cfg.allow_nulls)
    nonempty_pins = sum(1 for u in pins.values() if u != "")
    empty_pins = len(pins) - nonempty_pins
    sens_pts = consensus_threshold_grid(shuf_sol, allow_null=cfg.allow_nulls)
    stat_n = sum(1 for s in shuf_sol.summaries if s.status == "stationary")
    cap_n = sum(1 for s in shuf_sol.summaries if s.status in ("capped", "uncertified"))
    fail_n = len(shuf_sol.summaries) - stat_n - cap_n
    best_status = shuf_sol.summaries[shuf_sol.best_start].status
    run_status: ShuffleRunStatus = (
        "ok" if (shuf_sol.val_scorable and math.isfinite(shuf_sol.val_score)) else "unscorable"
    )
    return ShuffleControlRun(
        replicate=rep,
        shuffle_seed=shuf_seed,
        val_score=shuf_sol.val_score,
        val_scorable=shuf_sol.val_scorable,
        consensus_count=len(pins),
        nonempty_consensus_count=nonempty_pins,
        empty_consensus_count=empty_pins,
        null_fraction=shuf_sol.null_fraction,
        stationary_starts=stat_n,
        capped_starts=cap_n,
        failed_starts=fail_n,
        best_start_status=best_status,
        status=run_status,
        consensus_sensitivity=sens_pts,
    )


def run_shuffle_controls(
    ciphertext: str | Sequence[str],
    reference_text: str | Sequence[str],
    *,
    real_solution: CipherSolution,
    num_shuffles: int = 5,
    val_ciphertext: str | Sequence[str] | None = None,
    config: CipherConfig | None = None,
    pinned_codes: Mapping[str, str] | None = None,
) -> ShuffleControlReport:
    """Run equal-budget shuffled-ciphertext controls paired with ``real_solution``.

    Splits train and validation first using the same rule as ``solve_cipher``, then shuffles
    each partition independently while preserving passage lengths and supplied boundaries.

    Args:
        ciphertext: Original training or full ciphertext passed to ``solve_cipher``.
        reference_text: Independent reference text used for ``real_solution``.
        real_solution: Fitted solution on the unshuffled ciphertext.
        num_shuffles: Number of independent shuffled replicates (must be >= 1).
        val_ciphertext: Optional explicit validation ciphertext matching ``solve_cipher``.
        config: Exact ``CipherConfig`` used for ``real_solution``.
        pinned_codes: Optional pinned code assignments matching ``real_solution``.

    Returns:
        ``ShuffleControlReport`` with per-replicate scores, consensus counts and shuffle gap.

    Examples:
        >>> callable(run_shuffle_controls)
        True
    """
    if num_shuffles < 1:
        raise ValueError("num_shuffles must be at least 1")
    cfg = CipherConfig() if config is None else config
    warn_sink: list[str] = []
    train_p, val_p, _, reused = _resolve_splits(ciphertext, val_ciphertext, None, cfg, warn_sink)
    val_units = max(1, _count_boundary_units(val_p, cfg.boundaries))
    runs = [
        _run_one_shuffle_replicate(
            rep,
            train_p,
            val_p,
            reference_text,
            cfg,
            reused=reused,
            pinned_codes=pinned_codes,
        )
        for rep in range(num_shuffles)
    ]
    finite_scores = sorted(
        r.val_score for r in runs if r.val_scorable and math.isfinite(r.val_score)
    )
    median_sc = float(statistics.median(finite_scores)) if finite_scores else None
    gap = (
        (real_solution.val_score - median_sc) / (float(val_units) * math.log(2.0))
        if (
            real_solution.val_scorable
            and math.isfinite(real_solution.val_score)
            and median_sc is not None
        )
        else None
    )
    return ShuffleControlReport(
        real_val_score=real_solution.val_score,
        real_val_scorable=real_solution.val_scorable,
        val_glyphs=val_units,
        median_shuffle_score=median_sc,
        gap_bits_per_glyph=gap,
        max_shuffle_consensus=max((r.consensus_count for r in runs), default=0),
        runs=tuple(runs),
        max_shuffle_nonempty_consensus=max((r.nonempty_consensus_count for r in runs), default=0),
        max_shuffle_empty_consensus=max((r.empty_consensus_count for r in runs), default=0),
        finite_shuffle_count=len(finite_scores),
    )
