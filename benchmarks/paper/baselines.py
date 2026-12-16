"""Matched baselines, known-boundaries/known-key controls, and Section 6.2 diagnostics.

Implements:
- Ciphertext-only width-capped Unigram and BPE segmenters (identity normalization, atomic glyphs,
  singleton coverage) feeding fixed cuts into ``solve_cipher(..., boundaries="codes")``.
- Joint inference runner (no interior passage chopping, frozen training-decode code map).
- Known-boundaries (hidden key) and known-key (hidden boundaries) controls.
- Section 6.2 known-key before/after EM diagnostic with matched multiplier optimization.

File map:
- Ciphertext segmenters: ``CipherSegmenter``, ``train_bpe_segmenter``, ``train_unigram_segmenter``,
  ``train_sentencepiece_segmenter``, ``segment_passages``.
- Runners & start grading: ``run_joint_solver``, ``run_segment_then_solve``,
  ``run_known_boundaries_control``, ``run_known_key_control``, ``grade_baseline_start``.
- Section 6.2 diagnostic: ``KnownKeyPoint``, ``KnownKeyDiagnostic``,
  ``run_known_key_em_diagnostic``.
"""

from __future__ import annotations

import io
import itertools
import math
from collections import Counter, OrderedDict
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Final, Literal, Protocol

import numpy as np
import torch
from attrs import define
from attrs import evolve as replace
from numpy.typing import NDArray

from cipher_methods.fast_gpu.engine import (
    Device,
    FastPrepared,
    FitNumericalError,
    NoExplanation,
    RunData,
    e_step,
    pr1_step,
    prepare_ngram,
)
from cipher_methods.fast_gpu.hills import build_mdl_code_sigma, score_validation
from cipher_methods.fast_gpu.ngram import NgramLM, viterbi_decode_ngram
from cipher_methods.fast_gpu.optimizer import (
    FastFitConfig,
    chunk_texts,
    fit_cohort,
    solve_lambda_batch,
)
from cipher_methods.fast_gpu.sdk import (
    CipherConfig,
    CipherSolution,
    build_runs,
    build_sdk_ngram_lm,
    consensus_code_pins,
    decode_solution_start,
    solve_cipher,
)

from .controls import ControlDataset, true_theta_matrix
from .metrics import (
    GradeReport,
    OccurrenceSpan,
    freeze_training_code_map,
    grade_occurrences,
    grade_solution_paths,
    spans_from_paths,
)

# === Records ===

type SegmenterKind = Literal["unigram", "bpe", "sp_unigram", "sp_bpe"]
type SpModelType = Literal["unigram", "bpe"]
type ProfileStatus = Literal["converged", "infeasible", "iteration_limit", "numerical_failure"]

_SP_MAX_VOCAB_REQUEST: Final[int] = 10_000
_SP_PROC_CACHE_MAX: Final[int] = 32


class _SpProcessorProto(Protocol):
    """Minimal structural typing boundary for ``sentencepiece.SentencePieceProcessor``."""

    def load_from_serialized_proto(self, serialized: bytes) -> bool: ...
    def get_piece_size(self) -> int: ...
    def encode(
        self, input: str, *, out_type: type[str] | type[int]
    ) -> list[object]: ...


_SP_PROC_CACHE: OrderedDict[bytes, _SpProcessorProto] = OrderedDict()


@define(frozen=True, slots=True)
class ProfileResult:
    """Certified result of optimizing length and PR1 multipliers at a fixed key."""

    objective: float | None
    status: ProfileStatus
    held_residual: float
    dual_gap: float
    dual_gap_sum: float
    iterations: int
    pieces: float | None = None


@define(frozen=True, slots=True)
class CipherSegmenter:
    """Frozen ciphertext-only subword segmenter preserving atomic glyphs and width cap."""

    kind: SegmenterKind
    max_width: int
    vocab_size: int
    log_probs: Mapping[str, float]
    merges: tuple[tuple[str, str], ...] = ()
    train_seconds: float = 0.0
    sp_model_proto: bytes = b""
    condition: str = ""


@define(frozen=True, slots=True)
class BaselineStartGrade:
    """Graded test recovery metrics for one selected cohort start on a ``ControlDataset``."""

    start_index: int
    exact_occ: float
    boundary_f1: float | None
    boundary_precision: float | None
    boundary_recall: float | None
    cer: float | None
    key_type_acc: float | None
    key_tok_acc: float | None


@define(frozen=True, slots=True)
class BaselineRunResult:
    """Complete result for one solver or baseline arm on a ``ControlDataset``."""

    arm: str
    grade: GradeReport
    val_score: float
    val_scorable: bool
    train_objective: float
    learned_null_fraction: float
    mean_length: float
    wall_seconds: float
    fit_wall_seconds: float
    train_vocab_size: int
    test_oov_tokens: int
    solution: CipherSolution | None = None
    effective_config: CipherConfig | None = None
    train_passages_used: tuple[str, ...] = ()
    test_passages_used: tuple[str, ...] = ()
    test_token_offsets: tuple[tuple[tuple[int, int], ...], ...] | None = None
    segmenter_vocab_size: int | None = None
    segmenter_max_width: int | None = None
    mdl_active: bool = False
    test_pred_spans: tuple[OccurrenceSpan, ...] = ()


@define(frozen=True, slots=True)
class KnownKeyPoint:
    """Comparable diagnostic metrics for one key point in Section 6.2."""

    label: str
    profiled_train_objective: float | None
    val_log_lik_per_glyph: float
    test_exact_occurrence: float
    test_cer: float | None
    null_fraction: float
    status: str
    feasible: bool
    profile_status: ProfileStatus = "converged"
    profile_dual_gap: float = 0.0
    profile_dual_gap_sum: float = 0.0
    profile_held_residual: float = 0.0
    realized_mean_length: float | None = None


@define(frozen=True, slots=True)
class KnownKeyDiagnostic:
    """Section 6.2 comparison separating search miss from score preference."""

    gold_before: KnownKeyPoint
    gold_after: KnownKeyPoint
    perturbed_before: KnownKeyPoint
    perturbed_after: KnownKeyPoint
    inventory_representability: float
    train_glyphs: int = 0
    mdl_active: bool = False
    effective_constrain_mean_length: bool = False


# === Width-capped ciphertext-only BPE and Unigram segmenters ===


def _apply_bpe_merge(
    seqs: list[list[str]], left: str, right: str
) -> list[list[str]]:
    merged = left + right
    out: list[list[str]] = []
    for seq in seqs:
        nxt: list[str] = []
        i = 0
        n = len(seq)
        while i < n:
            if i + 1 < n and seq[i] == left and seq[i + 1] == right:
                nxt.append(merged)
                i += 2
            else:
                nxt.append(seq[i])
                i += 1
        out.append(nxt)
    return out


def train_bpe_segmenter(
    train_texts: Sequence[str],
    *,
    vocab_size: int,
    max_width: int,
) -> CipherSegmenter:
    """Train a deterministic ciphertext-only BPE segmenter capped at ``max_width``.

    Examples:
        >>> seg = train_bpe_segmenter(["abababab"], vocab_size=3, max_width=2)
        >>> seg.merges
        (('a', 'b'),)
    """
    t0 = perf_counter()
    seqs = [list(t) for t in train_texts if t]
    vocab: set[str] = {ch for s in seqs for ch in s}
    merges: list[tuple[str, str]] = []
    while len(vocab) < vocab_size:
        pairs: Counter[tuple[str, str]] = Counter()
        for seq in seqs:
            for a, b in itertools.pairwise(seq):
                if len(a) + len(b) <= max_width:
                    pairs[(a, b)] += 1
        if not pairs:
            break
        best_pair = min(pairs, key=lambda p: (-pairs[p], p))
        if pairs[best_pair] < 2:
            break
        merges.append(best_pair)
        vocab.add(best_pair[0] + best_pair[1])
        seqs = _apply_bpe_merge(seqs, best_pair[0], best_pair[1])
    return CipherSegmenter(
        kind="bpe",
        max_width=max_width,
        vocab_size=len(vocab),
        log_probs={},
        merges=tuple(merges),
        train_seconds=perf_counter() - t0,
    )


def _viterbi_segment_one(
    text: str, log_probs: Mapping[str, float], max_width: int
) -> tuple[float, list[str]]:
    n = len(text)
    dp = [-math.inf] * (n + 1)
    bp = [0] * (n + 1)
    dp[0] = 0.0
    unk_lp = -30.0
    for end in range(1, n + 1):
        best_sc = -math.inf
        best_w = 1
        lo_w = min(max_width, end)
        for w in range(1, lo_w + 1):
            piece = text[end - w : end]
            lp = log_probs.get(piece, unk_lp if w == 1 else -math.inf)
            if not math.isfinite(lp):
                continue
            cand = dp[end - w] + lp
            if cand > best_sc:
                best_sc = cand
                best_w = w
        dp[end] = best_sc
        bp[end] = best_w
    toks: list[str] = []
    pos = n
    while pos > 0:
        w = bp[pos]
        toks.append(text[pos - w : pos])
        pos -= w
    toks.reverse()
    return dp[n], toks


def _unigram_em_step(
    texts: Sequence[str], log_probs: dict[str, float], max_width: int
) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for text in texts:
        _, toks = _viterbi_segment_one(text, log_probs, max_width)
        counts.update(toks)
    total = float(sum(counts.values())) + 1e-9 * float(len(log_probs))
    return {
        tok: math.log((float(counts.get(tok, 0)) + 1e-9) / total)
        for tok in log_probs
    }


def _prune_unigram_vocab(
    texts: Sequence[str],
    log_probs: dict[str, float],
    singletons: set[str],
    *,
    target_size: int,
    max_width: int,
) -> dict[str, float]:
    counts: Counter[str] = Counter()
    for text in texts:
        _, toks = _viterbi_segment_one(text, log_probs, max_width)
        counts.update(toks)
    removable = [t for t in log_probs if t not in singletons]
    # Estimate per-token Viterbi loss contribution: count * (-log p(tok) + sum char log p).
    scored: list[tuple[float, str]] = []
    for tok in removable:
        alt_lp = sum(log_probs[ch] for ch in tok)
        loss = float(counts.get(tok, 0)) * max(0.0, log_probs[tok] - alt_lp)
        scored.append((loss, tok))
    scored.sort(key=lambda item: (item[0], item[1]))
    drop_n = max(0, len(log_probs) - target_size)
    to_drop = {tok for _, tok in scored[:drop_n]}
    kept = {t: lp for t, lp in log_probs.items() if t not in to_drop}
    norm = math.log(sum(math.exp(lp) for lp in kept.values()))
    return {t: lp - norm for t, lp in kept.items()}


def train_unigram_segmenter(
    train_texts: Sequence[str],
    *,
    vocab_size: int,
    max_width: int,
    seed_multiplier: int = 4,
    em_iters: int = 6,
) -> CipherSegmenter:
    """Train a deterministic ciphertext-only width-capped Unigram-LM segmenter.

    Retains all atomic single glyphs for 100% coverage and prunes multi-glyph substrings
    iteratively down to ``vocab_size``.

    Examples:
        >>> seg = train_unigram_segmenter(["ababababab"], vocab_size=3, max_width=2)
        >>> "ab" in seg.log_probs and "a" in seg.log_probs
        True
    """
    t0 = perf_counter()
    singletons = {ch for t in train_texts for ch in t}
    sub_counts: Counter[str] = Counter()
    for text in train_texts:
        n = len(text)
        for w in range(2, max_width + 1):
            for i in range(n - w + 1):
                sub_counts[text[i : i + w]] += 1
    seed_cap = max(vocab_size, len(singletons)) * seed_multiplier
    top_multi = [
        tok
        for tok, cnt in sorted(sub_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt >= 2
    ][: max(0, seed_cap - len(singletons))]
    vocab = sorted(singletons) + top_multi
    raw_counts = {t: float(sub_counts.get(t, 1) if len(t) > 1 else 1) for t in vocab}
    tot = sum(raw_counts.values())
    log_probs = {t: math.log(c / tot) for t, c in raw_counts.items()}

    target = max(len(singletons), vocab_size)
    while len(log_probs) > target:
        for _ in range(2):
            log_probs = _unigram_em_step(train_texts, log_probs, max_width)
        step_target = max(target, round(len(log_probs) * 0.75))
        log_probs = _prune_unigram_vocab(
            train_texts, log_probs, singletons, target_size=step_target, max_width=max_width
        )
    for _ in range(em_iters):
        log_probs = _unigram_em_step(train_texts, log_probs, max_width)
    return CipherSegmenter(
        kind="unigram",
        max_width=max_width,
        vocab_size=len(log_probs),
        log_probs=log_probs,
        train_seconds=perf_counter() - t0,
    )


def _load_sp_processor(proto: bytes) -> _SpProcessorProto:
    hit = _SP_PROC_CACHE.get(proto)
    if hit is not None:
        _SP_PROC_CACHE.move_to_end(proto)
        return hit
    import sentencepiece as spm  # pyright: ignore[reportMissingTypeStubs]

    proc: _SpProcessorProto = spm.SentencePieceProcessor()  # pyright: ignore[reportAssignmentType,reportUnknownMemberType]
    proc.load_from_serialized_proto(proto)
    _SP_PROC_CACHE[proto] = proc
    if len(_SP_PROC_CACHE) > _SP_PROC_CACHE_MAX:
        _SP_PROC_CACHE.popitem(last=False)
    return proc


def _train_sp_proto(
    lines: Sequence[str],
    *,
    model_type: SpModelType,
    vocab_size: int,
    max_width: int,
) -> tuple[bytes, int]:
    import sentencepiece as spm  # pyright: ignore[reportMissingTypeStubs]

    max_bytes = max(len(line.encode("utf-8")) for line in lines)
    buf = io.BytesIO()
    spm.SentencePieceTrainer.train(  # pyright: ignore[reportUnknownMemberType]
        sentence_iterator=iter(lines),
        model_writer=buf,
        model_type=model_type,
        vocab_size=vocab_size,
        character_coverage=1.0,
        max_sentencepiece_length=max_width,
        max_sentence_length=max(16_384, max_bytes + 64),
        add_dummy_prefix=False,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        split_by_whitespace=False,
        split_by_unicode_script=False,
        split_by_number=False,
        byte_fallback=False,
        hard_vocab_limit=False,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        num_threads=1,
        shuffle_input_sentence=False,
        minloglevel=2,
    )
    proto = buf.getvalue()
    proc = _load_sp_processor(proto)
    return proto, int(proc.get_piece_size())


def train_sentencepiece_segmenter(
    train_texts: Sequence[str],
    *,
    model_type: SpModelType = "unigram",
    vocab_size: int | None = None,
    max_width: int = 16,
) -> CipherSegmenter:
    """Train a deterministic SentencePiece Unigram or BPE ciphertext segmenter.

    Matches Aldarrab & May (2022): ``character_coverage=1.0``, identity normalization,
    preserved line breaks, no dummy whitespace prefix, and single-threaded determinism.
    When ``vocab_size is None``, Unigram selects the largest valid vocabulary supported on
    ``train_texts``, and BPE matches that same training-ciphertext-derived vocabulary size.

    Args:
        train_texts: Training ciphertext passages only (no validation or test access).
        model_type: ``"unigram"`` or ``"bpe"``.
        vocab_size: Target vocabulary size, or ``None`` for largest valid Unigram vocabulary.
        max_width: Maximum piece length (``16`` for standard SentencePiece; ``4`` for
            width-4 matched Lampeter runs; must lie in ``1..20``).

    Returns:
        Frozen ``CipherSegmenter`` holding the serialized SentencePiece model protobuf.

    Raises:
        ValueError: Empty ``train_texts``, invalid ``max_width``, or nonpositive ``vocab_size``.

    Examples:
        >>> seg = train_sentencepiece_segmenter(
        ...     ["ababababab" * 4], model_type="unigram", vocab_size=8, max_width=4
        ... )
        >>> seg.kind == "sp_unigram" and seg.max_width == 4
        True
    """
    if not (1 <= max_width <= 20):
        raise ValueError(f"max_width must lie in 1..20, got {max_width}")
    if vocab_size is not None and vocab_size < 2:
        raise ValueError(f"vocab_size must be >= 2 when specified, got {vocab_size}")
    lines = tuple(t for t in train_texts if t)
    if not lines:
        raise ValueError("train_texts must contain at least one nonempty passage")
    t0 = perf_counter()
    if vocab_size is None:
        uni_proto, max_valid_v = _train_sp_proto(
            lines, model_type="unigram", vocab_size=_SP_MAX_VOCAB_REQUEST, max_width=max_width
        )
        if model_type == "unigram":
            proto, actual_v = uni_proto, max_valid_v
        else:
            proto, actual_v = _train_sp_proto(
                lines, model_type="bpe", vocab_size=max_valid_v, max_width=max_width
            )
        cond = f"std_maxw{max_width}_v{actual_v}"
    else:
        proto, actual_v = _train_sp_proto(
            lines, model_type=model_type, vocab_size=vocab_size, max_width=max_width
        )
        cond = f"matched_maxw{max_width}_v{actual_v}"
    kind: SegmenterKind = "sp_unigram" if model_type == "unigram" else "sp_bpe"
    return CipherSegmenter(
        kind=kind,
        max_width=max_width,
        vocab_size=actual_v,
        log_probs={},
        train_seconds=perf_counter() - t0,
        sp_model_proto=proto,
        condition=cond,
    )


def _segment_one_sp(text: str, proto: bytes) -> list[str]:
    proc = _load_sp_processor(proto)
    raw_pieces = proc.encode(text, out_type=str)
    raw_ids = proc.encode(text, out_type=int)
    toks: list[str] = []
    for piece_obj, pid_obj in zip(raw_pieces, raw_ids, strict=True):
        assert isinstance(piece_obj, str)
        assert isinstance(pid_obj, int)
        # Split consecutive UNK spans into atomic single glyphs to preserve width caps.
        if pid_obj == 0 and len(piece_obj) > 1:
            toks.extend(list(piece_obj))
        else:
            toks.append(piece_obj)
    return toks


def _segment_one_passage(text: str, segmenter: CipherSegmenter) -> list[str]:
    match segmenter.kind:
        case "bpe":
            seq = [list(text)]
            for left, right in segmenter.merges:
                seq = _apply_bpe_merge(seq, left, right)
            return seq[0]
        case "unigram":
            _, toks = _viterbi_segment_one(text, segmenter.log_probs, segmenter.max_width)
            return toks
        case "sp_unigram" | "sp_bpe":
            return _segment_one_sp(text, segmenter.sp_model_proto)


def segment_passages(
    passages: Sequence[str], segmenter: CipherSegmenter
) -> tuple[tuple[str, ...], tuple[tuple[tuple[int, int], ...], ...]]:
    """Apply a frozen ``CipherSegmenter`` and return spaced token strings plus raw offsets.

    Examples:
        >>> seg = train_bpe_segmenter(["abababab"], vocab_size=3, max_width=2)
        >>> spaced, offs = segment_passages(["abab"], seg)
        >>> spaced, offs
        (('ab ab',), (((0, 2), (2, 4)),))
    """
    spaced_out: list[str] = []
    offsets_out: list[tuple[tuple[int, int], ...]] = []
    for text in passages:
        toks = _segment_one_passage(text, segmenter)
        pos = 0
        doc_off: list[tuple[int, int]] = []
        for tok in toks:
            if not tok:
                raise AssertionError("Segmenter emitted an empty token")
            if len(tok) > segmenter.max_width:
                raise AssertionError(
                    f"Segmenter token {tok!r} exceeds max_width={segmenter.max_width}"
                )
            end = pos + len(tok)
            if text[pos:end] != tok:
                raise AssertionError(
                    f"Segmenter offset mismatch at {pos}:{end}: {text[pos:end]!r} != {tok!r}"
                )
            doc_off.append((pos, end))
            pos = end
        assert pos == len(text) and "".join(toks) == text, (
            "Segmented tokens failed byte-for-byte coverage of raw passage"
        )
        spaced_out.append(" ".join(toks))
        offsets_out.append(tuple(doc_off))
    return tuple(spaced_out), tuple(offsets_out)


# === Solver, baseline, and control runners ===


def _chunk_spaced_tokens(
    tokens: Sequence[str], boundaries: Literal["codes", "words"], limit: int
) -> list[str]:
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


def _chunk_train_passages(
    passages: Sequence[str],
    boundaries: Literal["hidden", "codes", "words"],
    chunk_len: int,
) -> tuple[str, ...]:
    """Chunk training passages at ``chunk_len`` while leaving validation and test intact."""
    limit = max(16, int(chunk_len))
    if boundaries == "hidden":
        cleaned = ["".join(p.split()) for p in passages if "".join(p.split())]
        return tuple(chunk_texts(cleaned, limit, limit))
    out: list[str] = []
    for item in passages:
        toks = item.split()
        if toks:
            out.extend(_chunk_spaced_tokens(toks, boundaries, limit))
    return tuple(out)


def _no_chop_config(dataset: ControlDataset, config: CipherConfig) -> CipherConfig:
    max_len = max(
        (len(p) for p in (*dataset.train_passages, *dataset.val_passages, *dataset.test_passages)),
        default=1000,
    )
    return replace(
        config,
        boundaries=dataset.boundaries,
        max_code_length=dataset.max_code_length,
        max_unit_length=dataset.max_unit_length,
        passage_chunk_len=max(config.passage_chunk_len, max_len + 16),
        code_oov_policy="reserved" if dataset.boundaries == "codes" else config.code_oov_policy,
    )


def _count_eligible_val_types(sol: CipherSolution, *, min_count: int = 3) -> int:
    known = set(sol.codes)
    counts = Counter(
        code
        for path in sol.val_paths
        for code, reading in path
        if code in known and reading != "?"
    )
    return sum(1 for cnt in counts.values() if cnt >= min_count)


def _count_test_oov(
    pred_spans: Sequence[OccurrenceSpan], train_codes: Sequence[str]
) -> int:
    known = set(train_codes)
    return sum(1 for s in pred_spans if s.code not in known)


def run_joint_solver(
    dataset: ControlDataset,
    config: CipherConfig,
    *,
    arm_name: str = "joint_em",
) -> BaselineRunResult:
    """Run ``solve_cipher`` with ``passage_chunk_len`` training chunks and intact val/test grading.

    Examples:
        >>> callable(run_joint_solver)
        True
    """
    tr_passages = _chunk_train_passages(
        dataset.train_passages, dataset.boundaries, config.passage_chunk_len
    )
    cfg = _no_chop_config(dataset, config)
    sol = solve_cipher(
        tr_passages,
        dataset.reference_words,
        val_ciphertext=dataset.val_passages,
        eval_ciphertext=dataset.test_passages,
        config=cfg,
        decode_train=True,
    )
    pred_spans = spans_from_paths(sol.paths, boundaries=cfg.boundaries)
    frozen_map = freeze_training_code_map(sol.train_paths)
    pins = consensus_code_pins(sol, allow_null=cfg.allow_nulls)
    grade = grade_solution_paths(
        dataset.test_gold,
        pred_spans,
        doc_lengths=dataset.test_doc_lengths,
        frozen_train_map=frozen_map,
        boundary_applicable=(dataset.boundaries == "hidden"),
        consensus_pins=pins,
        consensus_gold_spans=dataset.val_gold,
        eligible_types=_count_eligible_val_types(sol),
    )
    mdl_used = (
        cfg.mean_length_policy == "mdl"
        and cfg.regularization == "pr1"
        and cfg.boundaries in ("hidden", "words")
        and cfg.max_code_length > 1
        and lattice_has_variable_counts(
            tr_passages,
            sol.codes,
            max_code_length=cfg.max_code_length,
            boundaries=cfg.boundaries,
        )
    )
    return BaselineRunResult(
        arm=arm_name,
        grade=grade,
        val_score=sol.val_score,
        val_scorable=sol.val_scorable,
        train_objective=sol.train_objective,
        learned_null_fraction=sol.null_fraction,
        mean_length=sol.mean_length,
        wall_seconds=sol.wall_seconds,
        fit_wall_seconds=sol.fit_wall_seconds,
        train_vocab_size=len(sol.codes),
        test_oov_tokens=_count_test_oov(pred_spans, sol.codes),
        solution=sol,
        effective_config=cfg,
        train_passages_used=tr_passages,
        test_passages_used=dataset.test_passages,
        test_token_offsets=None,
        mdl_active=mdl_used,
    )


def run_segment_then_solve(
    dataset: ControlDataset,
    segmenter: CipherSegmenter,
    config: CipherConfig,
    *,
    arm_name: str | None = None,
) -> BaselineRunResult:
    """Run the matched segment-then-solve baseline and grade predicted cuts end to end.

    Examples:
        >>> callable(run_segment_then_solve)
        True
    """
    t0 = perf_counter()
    tr_spaced, _ = segment_passages(dataset.train_passages, segmenter)
    va_spaced, _ = segment_passages(dataset.val_passages, segmenter)
    te_spaced, te_offsets = segment_passages(dataset.test_passages, segmenter)

    max_tok_cnt = max(
        (len(p.split()) for p in (*tr_spaced, *va_spaced, *te_spaced)), default=1000
    )
    max_obs_len = max(
        (len(tok) for p in (*tr_spaced, *va_spaced, *te_spaced) for tok in p.split()),
        default=1,
    )
    eff_max_code = max(segmenter.max_width, max_obs_len)
    cfg = replace(
        config,
        boundaries="codes",
        max_code_length=eff_max_code,
        max_unit_length=dataset.max_unit_length,
        passage_chunk_len=max(config.passage_chunk_len, max_tok_cnt + 16),
        code_oov_policy="reserved",
    )
    tr_chunked = _chunk_train_passages(tr_spaced, "codes", config.passage_chunk_len)
    sol = solve_cipher(
        tr_chunked,
        dataset.reference_words,
        val_ciphertext=va_spaced,
        eval_ciphertext=te_spaced,
        config=cfg,
        decode_train=True,
    )
    pred_spans = spans_from_paths(sol.paths, boundaries="codes", token_offsets=te_offsets)
    frozen_map = freeze_training_code_map(sol.train_paths)
    pins = consensus_code_pins(sol, allow_null=cfg.allow_nulls)
    grade = grade_solution_paths(
        dataset.test_gold,
        pred_spans,
        doc_lengths=dataset.test_doc_lengths,
        frozen_train_map=frozen_map,
        boundary_applicable=(dataset.boundaries == "hidden"),
        consensus_pins=pins,
        consensus_gold_spans=dataset.val_gold,
        eligible_types=_count_eligible_val_types(sol),
    )
    resolved_arm = (
        f"seg_then_solve_{segmenter.kind}_v{segmenter.vocab_size}"
        if arm_name is None
        else arm_name
    )
    return BaselineRunResult(
        arm=resolved_arm,
        grade=grade,
        val_score=sol.val_score,
        val_scorable=sol.val_scorable,
        train_objective=sol.train_objective,
        learned_null_fraction=sol.null_fraction,
        mean_length=sol.mean_length,
        wall_seconds=(perf_counter() - t0) + segmenter.train_seconds,
        fit_wall_seconds=sol.fit_wall_seconds,
        train_vocab_size=len(sol.codes),
        test_oov_tokens=_count_test_oov(pred_spans, sol.codes),
        solution=sol,
        effective_config=cfg,
        train_passages_used=tr_chunked,
        test_passages_used=te_spaced,
        test_token_offsets=te_offsets,
        segmenter_vocab_size=segmenter.vocab_size,
        segmenter_max_width=segmenter.max_width,
    )


def _gold_to_spaced_passages(
    gold_spans: Sequence[OccurrenceSpan], n_docs: int
) -> tuple[tuple[str, ...], tuple[tuple[tuple[int, int], ...], ...]]:
    by_doc: dict[int, list[OccurrenceSpan]] = {i: [] for i in range(n_docs)}
    for sp in gold_spans:
        by_doc.setdefault(sp.document, []).append(sp)
    spaced: list[str] = []
    offsets: list[tuple[tuple[int, int], ...]] = []
    for doc_id in range(n_docs):
        ordered = sorted(by_doc[doc_id], key=lambda s: (s.start, s.end))
        spaced.append(" ".join(s.code for s in ordered))
        offsets.append(tuple((s.start, s.end) for s in ordered))
    return tuple(spaced), tuple(offsets)


def run_known_boundaries_control(
    dataset: ControlDataset, config: CipherConfig
) -> BaselineRunResult:
    """Run the known-boundaries (hidden key) control by feeding gold cuts in ``codes`` mode.

    Examples:
        >>> callable(run_known_boundaries_control)
        True
    """
    tr_spaced, _ = _gold_to_spaced_passages(dataset.train_gold, len(dataset.train_passages))
    va_spaced, _ = _gold_to_spaced_passages(dataset.val_gold, len(dataset.val_passages))
    te_spaced, te_offsets = _gold_to_spaced_passages(dataset.test_gold, len(dataset.test_passages))
    max_tok_cnt = max((len(p.split()) for p in (*tr_spaced, *va_spaced, *te_spaced)), default=1000)
    cfg = replace(
        config,
        boundaries="codes",
        max_code_length=dataset.max_code_length,
        max_unit_length=dataset.max_unit_length,
        passage_chunk_len=max(config.passage_chunk_len, max_tok_cnt + 16),
        code_oov_policy="reserved",
    )
    tr_chunked = _chunk_train_passages(tr_spaced, "codes", config.passage_chunk_len)
    sol = solve_cipher(
        tr_chunked,
        dataset.reference_words,
        val_ciphertext=va_spaced,
        eval_ciphertext=te_spaced,
        config=cfg,
        decode_train=True,
    )
    pred_spans = spans_from_paths(sol.paths, boundaries="codes", token_offsets=te_offsets)
    frozen_map = freeze_training_code_map(sol.train_paths)
    pins = consensus_code_pins(sol, allow_null=cfg.allow_nulls)
    grade = grade_solution_paths(
        dataset.test_gold,
        pred_spans,
        doc_lengths=dataset.test_doc_lengths,
        frozen_train_map=frozen_map,
        boundary_applicable=False,
        consensus_pins=pins,
        consensus_gold_spans=dataset.val_gold,
        eligible_types=_count_eligible_val_types(sol),
    )
    return BaselineRunResult(
        arm="known_boundaries_hidden_key",
        grade=grade,
        val_score=sol.val_score,
        val_scorable=sol.val_scorable,
        train_objective=sol.train_objective,
        learned_null_fraction=sol.null_fraction,
        mean_length=sol.mean_length,
        wall_seconds=sol.wall_seconds,
        fit_wall_seconds=sol.fit_wall_seconds,
        train_vocab_size=len(sol.codes),
        test_oov_tokens=_count_test_oov(pred_spans, sol.codes),
        solution=sol,
        effective_config=cfg,
        train_passages_used=tr_chunked,
        test_passages_used=te_spaced,
        test_token_offsets=te_offsets,
    )


def grade_baseline_start(
    dataset: ControlDataset,
    result: BaselineRunResult,
    start_index: int,
) -> BaselineStartGrade:
    """Decode and grade one cohort start from ``result`` under its exact effective settings.

    Reuses ``result.grade`` directly when ``start_index == result.solution.best_start`` to avoid
    redundant Viterbi decoding.

    Examples:
        >>> callable(grade_baseline_start)
        True
    """
    sol = result.solution
    if sol is None or result.effective_config is None:
        raise ValueError("grade_baseline_start requires result.solution and effective_config")
    if start_index == sol.best_start:
        g = result.grade
    else:
        cfg = result.effective_config
        tr_in = result.train_passages_used or dataset.train_passages
        te_in = result.test_passages_used or dataset.test_passages
        tr_paths = decode_solution_start(sol, start_index, tr_in, dataset.reference_words, cfg)
        te_paths = decode_solution_start(sol, start_index, te_in, dataset.reference_words, cfg)
        pred_spans = spans_from_paths(
            te_paths, boundaries=cfg.boundaries, token_offsets=result.test_token_offsets
        )
        g = grade_solution_paths(
            dataset.test_gold,
            pred_spans,
            doc_lengths=dataset.test_doc_lengths,
            frozen_train_map=freeze_training_code_map(tr_paths),
            boundary_applicable=result.grade.boundary.applicable,
        )
    return BaselineStartGrade(
        start_index=start_index,
        exact_occ=g.occurrence.exact_accuracy,
        boundary_f1=g.boundary.f1,
        boundary_precision=g.boundary.precision,
        boundary_recall=g.boundary.recall,
        cer=g.cer.cer,
        key_type_acc=g.key.type_accuracy,
        key_tok_acc=g.key.token_weighted_accuracy,
    )


def _resolve_diag_device(config: CipherConfig) -> Device:
    if config.device == "cuda":
        return "cuda"
    if config.device == "auto" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _build_reference_lm(dataset: ControlDataset, config: CipherConfig) -> NgramLM:
    pinned = replace(config, max_unit_length=dataset.max_unit_length)
    return build_sdk_ngram_lm(dataset.reference_words, pinned)


def run_known_key_control(
    dataset: ControlDataset,
    config: CipherConfig,
    *,
    supply_boundaries: bool = False,
) -> BaselineRunResult:
    """Decode with exact writer parameters ``(theta*, rho*)`` under the same reference LM.

    Uses ``smoothing=0.0`` and ``unknown_log_prob=-inf`` so only exact writer support is used.

    Examples:
        >>> callable(run_known_key_control)
        True
    """
    t0 = perf_counter()
    lm = _build_reference_lm(dataset, config)
    all_codes = tuple(
        sorted({c for dist in dataset.true_code_weights.values() for c in dist})
    )
    code_ids = {c: i for i, c in enumerate(all_codes)}
    theta_su, _ = true_theta_matrix(dataset, all_codes, lm.units)
    dec_null = dataset.true_null_rate if lm.null_prior > 0.0 else None

    if supply_boundaries or dataset.boundaries == "codes":
        te_in, te_off = _gold_to_spaced_passages(dataset.test_gold, len(dataset.test_passages))
        va_in, _ = _gold_to_spaced_passages(dataset.val_gold, len(dataset.val_passages))
        tr_in, _ = _gold_to_spaced_passages(dataset.train_gold, len(dataset.train_passages))
        b_mode: Literal["hidden", "codes"] = "codes"
    else:
        te_in, te_off = dataset.test_passages, None
        va_in = dataset.val_passages
        tr_in = dataset.train_passages
        b_mode = "hidden"

    # Zero-fit known_key oracle always runs on CPU (no EM fitting, zero GPU needed).
    val_dev: Device = "cpu"
    max_w = dataset.max_code_length
    _, tr_paths = viterbi_decode_ngram(
        lm,
        tr_in,
        code_ids,
        theta_su,
        max_code_length=max_w,
        boundaries=b_mode,
        smoothing=0.0,
        unknown_log_prob=-math.inf,
        null_prob=dec_null,
        device=val_dev,
    )
    _, te_paths = viterbi_decode_ngram(
        lm,
        te_in,
        code_ids,
        theta_su,
        max_code_length=max_w,
        boundaries=b_mode,
        smoothing=0.0,
        unknown_log_prob=-math.inf,
        null_prob=dec_null,
        device=val_dev,
    )
    va_runs = build_runs(list(va_in), code_ids, max_code_length=max_w, boundaries=b_mode)
    th_t = torch.tensor(theta_su, dtype=torch.float64).unsqueeze(0)
    p_t = (
        torch.tensor([dataset.true_null_rate], dtype=torch.float64)
        if lm.null_prior > 0.0
        else None
    )
    val_ll = float(
        score_validation(
            lm, va_runs, len(all_codes), th_t, device=val_dev, smoothing=0.0, null_prob=p_t
        )[0].item()
    )
    pred_spans = spans_from_paths(te_paths, boundaries=b_mode, token_offsets=te_off)
    frozen_map = freeze_training_code_map(tr_paths)
    grade = grade_solution_paths(
        dataset.test_gold,
        pred_spans,
        doc_lengths=dataset.test_doc_lengths,
        frozen_train_map=frozen_map,
        boundary_applicable=(b_mode == "hidden"),
    )
    arm = "known_key_known_boundaries" if b_mode == "codes" else "known_key_hidden_boundaries"
    return BaselineRunResult(
        arm=arm,
        grade=grade,
        val_score=val_ll,
        val_scorable=math.isfinite(val_ll),
        train_objective=math.nan,
        learned_null_fraction=dataset.true_null_rate,
        mean_length=float(dataset.realized_stats.get("train_true_mean_length", 1.0)),
        wall_seconds=perf_counter() - t0,
        fit_wall_seconds=0.0,
        train_vocab_size=len(all_codes),
        test_oov_tokens=_count_test_oov(pred_spans, all_codes),
        test_pred_spans=tuple(pred_spans),
    )


# === Section 6.2 known-key before/after EM diagnostic ===


def _run_support_bounds(run: RunData, active_code: NDArray[np.bool_]) -> tuple[int, int]:
    win = run.win
    sids = run.sids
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
            local_id = int(row[w])
            if local_id < 0 or not bool(active_code[int(sids[local_id])]):
                continue
            prev = end - w
            dp_min[end] = min(dp_min[end], dp_min[prev] + 1)
            if dp_max[prev] >= 0:
                dp_max[end] = max(dp_max[end], dp_max[prev] + 1)
    return dp_min[n], dp_max[n]


def _support_piece_range(
    tr_runs: Sequence[RunData],
    theta_su: NDArray[np.float64],
    lm: NgramLM,
    null_rate: float,
) -> tuple[int, int]:
    """Compute exact min/max path counts supported by positive ``(theta, rho, LM)`` weights."""
    has_null = lm.null_prior > 0.0
    active_code = (
        (theta_su[:, :-1] > 0.0).any(axis=1)
        if (has_null and null_rate <= 0.0)
        else (theta_su > 0.0).any(axis=1)
    )
    lo_sum = 0
    hi_sum = 0
    for run in tr_runs:
        n = int(run.win.shape[0]) - 1
        lo, hi = _run_support_bounds(run, active_code)
        if hi < 0 or lo > n:
            return (1, -1)
        lo_sum += lo
        hi_sum += hi
    return lo_sum, hi_sum


def _profile_feasible_bounds(
    lo_pcs: int,
    hi_pcs: int,
    target: float,
    *,
    constrained: bool,
) -> tuple[bool, bool]:
    if hi_pcs < 0 or lo_pcs > hi_pcs:
        return False, False
    if not constrained:
        return True, False
    if target < float(lo_pcs) - 1e-9 or target > float(hi_pcs) + 1e-9:
        return False, False
    if lo_pcs == hi_pcs:
        return abs(target - float(lo_pcs)) <= 1e-6, False
    return True, True


def _lattice_bounds_all_active(tr_runs: Sequence[RunData], num_codes: int) -> tuple[int, int]:
    all_on = np.ones(num_codes, dtype=np.bool_)
    lo_sum = 0
    hi_sum = 0
    for run in tr_runs:
        lo, hi = _run_support_bounds(run, all_on)
        lo_sum += lo
        hi_sum += hi
    return lo_sum, hi_sum


def lattice_has_variable_counts(
    passages: Sequence[str],
    codes: Sequence[str],
    *,
    max_code_length: int,
    boundaries: Literal["hidden", "codes", "words"],
) -> bool:
    """Return True iff the admitted lattice over ``passages`` permits multiple piece counts.

    Matches ``sdk._prepare_fit_schedule``'s ``min_pcs != max_pcs`` activation check exactly.

    Examples:
        >>> lattice_has_variable_counts(
        ...     ["ab"], ["a", "b", "ab"], max_code_length=2, boundaries="hidden"
        ... )
        True
        >>> lattice_has_variable_counts(["a"], ["a"], max_code_length=4, boundaries="hidden")
        False
    """
    if boundaries == "codes" or max_code_length <= 1 or not codes or not passages:
        return False
    code_ids = {c: i for i, c in enumerate(codes)}
    tr_runs = build_runs(
        list(passages),
        code_ids,
        max_code_length=max_code_length,
        boundaries=boundaries,
    )
    lo_pcs, hi_pcs = _lattice_bounds_all_active(tr_runs, len(code_ids))
    return lo_pcs != hi_pcs


def _diag_mdl_setup(
    tr_runs: Sequence[RunData],
    dataset: ControlDataset,
    code_ids: dict[str, int],
    num_units: int,
    config: CipherConfig,
    device: torch.device,
    train_passages: Sequence[str] | None = None,
) -> tuple[bool, torch.Tensor | None, bool, int | None]:
    lo_pcs, hi_pcs = _lattice_bounds_all_active(tr_runs, len(code_ids))
    variable_counts = lo_pcs != hi_pcs
    use_mdl = (
        config.mean_length_policy == "mdl"
        and config.regularization == "pr1"
        and dataset.boundaries in ("hidden", "words")
        and dataset.max_code_length > 1
        and variable_counts
    )
    if use_mdl:
        ordered_codes = [c for c, _ in sorted(code_ids.items(), key=lambda kv: kv[1])]
        mdl_passages = list(
            dataset.train_passages if train_passages is None else train_passages
        )
        cs = build_mdl_code_sigma(
            ordered_codes,
            mdl_passages,
            num_units,
            variant="width_entropy",
            length_scale=config.mdl_length_scale,
        )
        eff_updates = 200 if config.max_updates is None else config.max_updates
        return False, cs.to(device=device, dtype=torch.float64).contiguous(), True, eff_updates
    eff_constrain = bool(config.constrain_mean_length and variable_counts)
    return eff_constrain, None, False, config.max_updates


def _profile_step_eval(
    prep: FastPrepared,
    th: torch.Tensor,
    lam: torch.Tensor,
    tilt: torch.Tensor | None,
    p_vec: torch.Tensor | None,
    *,
    target: float,
    constrained: bool,
    need_root: bool,
    root_tol: float,
    code_sigma: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, float, float, float, float, float]:
    if need_root:
        sol_l = solve_lambda_batch(
            prep, th, lam, target, tilt=tilt, root_tolerance=root_tol, null_prob=p_vec
        )
        lam = sol_l.lam
    else:
        lam = torch.zeros_like(lam)
    ev = e_step(
        prep, th, lam, tilt=tilt, want_grad=False, want_post=(tilt is not None), null_prob=p_vec
    )
    pieces = float(ev.pieces.sum().item())
    held = abs(pieces - target) / float(prep.glyphs) if constrained else 0.0
    obj = float(ev.log_z.sum().item()) - (float(lam.item()) * target if constrained else 0.0)
    if tilt is None or ev.posterior is None:
        return lam, None, obj, held, 0.0, 0.0, pieces
    pr = pr1_step(prep, tilt, ev.posterior, code_sigma=code_sigma)
    gap_sum = (
        float(pr.dual_gap_sum.item())
        if pr.dual_gap_sum is not None
        else float(pr.dual_gap.item())
    )
    return lam, pr.next_tilt, obj, held, float(pr.dual_gap.item()), gap_sum, pieces


def _damped_tilt_update(
    cur_tilt: torch.Tensor,
    next_tilt: torch.Tensor,
    cur_gap: torch.Tensor,
    prev_gap: torch.Tensor,
) -> torch.Tensor:
    osc = (cur_gap > 1e-10) & (cur_gap >= 0.98 * prev_gap)
    if not bool(osc.any().item()):
        return next_tilt
    return torch.where(osc.view(-1, 1, 1), 0.5 * (cur_tilt + next_tilt), next_tilt)


def _profiled_fixed_key_objective(
    lm: NgramLM,
    dataset: ControlDataset,
    code_ids: dict[str, int],
    theta_su: NDArray[np.float64],
    null_rate: float,
    mean_length: float,
    config: CipherConfig,
    *,
    init_lam: torch.Tensor | None = None,
    init_tilt: torch.Tensor | None = None,
    max_profile_iters: int = 1500,
) -> ProfileResult:
    """Certify the profiled training objective ``H(lam, d)`` at a fixed key ``(theta, rho)``."""
    tr_passages = _chunk_train_passages(
        dataset.train_passages, dataset.boundaries, config.passage_chunk_len
    )
    tr_runs = build_runs(
        list(tr_passages),
        code_ids,
        max_code_length=dataset.max_code_length,
        boundaries=dataset.boundaries,
    )
    dev = _resolve_diag_device(config)
    prep = prepare_ngram(lm, tr_runs, len(code_ids), device=dev)
    constrained, code_sigma, _, _ = _diag_mdl_setup(
        tr_runs, dataset, code_ids, len(lm.units), config, prep.device, tr_passages
    )
    target = float(prep.glyphs) / float(mean_length)
    lo_pcs, hi_pcs = _support_piece_range(tr_runs, theta_su, lm, null_rate)
    is_feas, need_root = _profile_feasible_bounds(lo_pcs, hi_pcs, target, constrained=constrained)
    if not is_feas:
        return ProfileResult(None, "infeasible", math.inf, math.inf, math.inf, 0)

    th = torch.tensor(theta_su, dtype=torch.float64, device=prep.device).unsqueeze(0)
    p_vec = (
        torch.tensor([null_rate], dtype=torch.float64, device=prep.device)
        if lm.null_prior > 0.0
        else None
    )
    tilt = (
        (
            torch.zeros((1, prep.occurrences, prep.units), dtype=torch.float64, device=prep.device)
            if init_tilt is None
            else init_tilt.detach().to(device=prep.device, dtype=torch.float64).clone()
        )
        if config.regularization == "pr1"
        else None
    )
    lam = (
        torch.zeros(1, dtype=torch.float64, device=prep.device)
        if (not need_root or init_lam is None)
        else init_lam.detach().to(device=prep.device, dtype=torch.float64).clone()
    )
    root_tol = min(1e-9, config.tolerance * 0.01)
    last_held = math.inf
    last_gap = math.inf
    last_gap_sum = math.inf
    prev_gap_sum = math.inf
    last_pieces: float | None = None
    try:
        for it in range(1, max_profile_iters + 1):
            lam, next_tilt, obj, last_held, last_gap, last_gap_sum, last_pieces = (
                _profile_step_eval(
                    prep,
                    th,
                    lam,
                    tilt,
                    p_vec,
                    target=target,
                    constrained=constrained,
                    need_root=need_root,
                    root_tol=root_tol,
                    code_sigma=code_sigma,
                )
            )
            if (
                last_held <= config.tolerance
                and last_gap <= config.tolerance
                and last_gap_sum <= config.tolerance
            ):
                status: ProfileStatus = "converged" if math.isfinite(obj) else "numerical_failure"
                return ProfileResult(
                    obj if math.isfinite(obj) else None,
                    status,
                    last_held,
                    last_gap,
                    last_gap_sum,
                    it,
                    pieces=last_pieces,
                )
            if next_tilt is None or tilt is None:
                return ProfileResult(
                    None,
                    "numerical_failure",
                    last_held,
                    last_gap,
                    last_gap_sum,
                    it,
                    pieces=last_pieces,
                )
            tilt = (
                0.5 * (tilt + next_tilt)
                if (last_gap_sum > 1e-10 and last_gap_sum >= 0.98 * prev_gap_sum)
                else next_tilt
            )
            prev_gap_sum = last_gap_sum
        return ProfileResult(
            None,
            "iteration_limit",
            last_held,
            last_gap,
            last_gap_sum,
            max_profile_iters,
            pieces=last_pieces,
        )
    except (NoExplanation, FitNumericalError, ValueError):
        return ProfileResult(None, "numerical_failure", last_held, last_gap, last_gap_sum, 0)


def _evaluate_diagnostic_point(
    label: str,
    lm: NgramLM,
    dataset: ControlDataset,
    code_ids: dict[str, int],
    theta_su: NDArray[np.float64],
    null_rate: float,
    mean_length: float,
    config: CipherConfig,
    *,
    status: str,
    init_lam: torch.Tensor | None = None,
    init_tilt: torch.Tensor | None = None,
    terminal_pieces: float | None = None,
) -> KnownKeyPoint:
    max_w = dataset.max_code_length
    prof = _profiled_fixed_key_objective(
        lm,
        dataset,
        code_ids,
        theta_su,
        null_rate,
        mean_length,
        config,
        init_lam=init_lam,
        init_tilt=init_tilt,
    )
    va_runs = build_runs(
        list(dataset.val_passages),
        code_ids,
        max_code_length=max_w,
        boundaries=dataset.boundaries,
    )
    th_t = torch.tensor(theta_su, dtype=torch.float64).unsqueeze(0)
    p_t = torch.tensor([null_rate], dtype=torch.float64) if lm.null_prior > 0.0 else None
    val_dev = _resolve_diag_device(config)
    val_ll = float(
        score_validation(
            lm,
            va_runs,
            len(code_ids),
            th_t,
            device=val_dev,
            smoothing=config.val_smoothing,
            null_prob=p_t,
        )[0].item()
    )
    val_glyphs = max(1, sum(dataset.val_doc_lengths.values()))
    dec_null = null_rate if lm.null_prior > 0.0 else None
    dec_smooth = min(1e-6, config.val_smoothing)
    _, tr_paths = viterbi_decode_ngram(
        lm,
        dataset.train_passages,
        code_ids,
        theta_su,
        max_code_length=max_w,
        boundaries=dataset.boundaries,
        smoothing=dec_smooth,
        null_prob=dec_null,
        device=val_dev,
    )
    _, te_paths = viterbi_decode_ngram(
        lm,
        dataset.test_passages,
        code_ids,
        theta_su,
        max_code_length=max_w,
        boundaries=dataset.boundaries,
        smoothing=dec_smooth,
        null_prob=dec_null,
        device=val_dev,
    )
    pred_spans = spans_from_paths(te_paths, boundaries=dataset.boundaries)
    grade = grade_solution_paths(
        dataset.test_gold,
        pred_spans,
        doc_lengths=dataset.test_doc_lengths,
        frozen_train_map=freeze_training_code_map(tr_paths),
        boundary_applicable=(dataset.boundaries == "hidden"),
    )
    tr_glyphs = sum(dataset.train_doc_lengths.values())
    eff_pieces = (
        terminal_pieces
        if (terminal_pieces is not None and math.isfinite(terminal_pieces) and terminal_pieces > 0)
        else prof.pieces
    )
    realized_ml = (
        float(tr_glyphs) / max(1e-9, float(eff_pieces))
        if (eff_pieces is not None and math.isfinite(eff_pieces) and eff_pieces > 0.0)
        else None
    )
    return KnownKeyPoint(
        label=label,
        profiled_train_objective=prof.objective,
        val_log_lik_per_glyph=val_ll / float(val_glyphs),
        test_exact_occurrence=grade.occurrence.exact_accuracy,
        test_cer=grade.cer.cer,
        null_fraction=null_rate,
        status=status,
        feasible=(prof.status == "converged"),
        profile_status=prof.status,
        profile_dual_gap=prof.dual_gap,
        profile_dual_gap_sum=prof.dual_gap_sum,
        profile_held_residual=prof.held_residual,
        realized_mean_length=realized_ml,
    )


def run_known_key_em_diagnostic(
    dataset: ControlDataset,
    config: CipherConfig,
    *,
    codes: Sequence[str],
    mean_length: float,
    expected_units: Sequence[str] | None = None,
    perturb_eps: float = 0.05,
) -> KnownKeyDiagnostic:
    """Run the Section 6.2 gold-before, gold-after, and perturbed-before/after diagnostic.

    Places all endpoints on one shared training inventory ``codes`` and intact passages
    matching ``evaluate_cohort_starts`` so arbitrary chunk boundaries never sever planted
    multi-glyph codes.

    Examples:
        >>> callable(run_known_key_em_diagnostic)
        True
    """
    config = _no_chop_config(dataset, config)
    lm = _build_reference_lm(dataset, config)
    if expected_units is not None and tuple(lm.units) != tuple(expected_units):
        raise ValueError(
            f"Diagnostic LM units ({len(lm.units)}) do not match cohort units "
            f"({len(expected_units)})"
        )
    code_ids = {c: i for i, c in enumerate(codes)}
    gold_th, rep = true_theta_matrix(dataset, codes, lm.units)
    # Columns absent from writer weights (e.g. unused multi-letter units) get uniform support.
    col_sums = gold_th.sum(axis=0)
    for j in range(gold_th.shape[1]):
        if col_sums[j] <= 0.0:
            gold_th[:, j] = 1.0 / float(max(1, len(codes)))
    pert_th = (1.0 - perturb_eps) * gold_th + perturb_eps / float(max(1, len(codes)))
    pert_th /= pert_th.sum(axis=0, keepdims=True)

    gold_before = _evaluate_diagnostic_point(
        "gold_before",
        lm,
        dataset,
        code_ids,
        gold_th,
        dataset.true_null_rate,
        mean_length,
        config,
        status="initial",
    )
    pert_null = (
        min(0.01, config.max_null_fraction)
        if (lm.null_prior > 0.0 and config.learn_null_fraction and dataset.true_null_rate == 0.0)
        else dataset.true_null_rate
    )
    pert_before = _evaluate_diagnostic_point(
        "perturbed_before",
        lm,
        dataset,
        code_ids,
        pert_th,
        pert_null,
        mean_length,
        config,
        status="initial",
    )

    tr_passages = _chunk_train_passages(
        dataset.train_passages, dataset.boundaries, config.passage_chunk_len
    )
    tr_runs = build_runs(
        list(tr_passages),
        code_ids,
        max_code_length=dataset.max_code_length,
        boundaries=dataset.boundaries,
    )
    diag_dev = _resolve_diag_device(config)
    prep = prepare_ngram(lm, tr_runs, len(codes), device=diag_dev)
    constrained, code_sigma, used_mdl, eff_updates = _diag_mdl_setup(
        tr_runs, dataset, code_ids, len(lm.units), config, prep.device, tr_passages
    )
    th_batch = torch.tensor(
        np.stack([gold_th, pert_th], axis=0), dtype=torch.float64, device=prep.device
    )
    p_init = (
        torch.tensor([dataset.true_null_rate, pert_null], dtype=torch.float64, device=prep.device)
        if lm.null_prior > 0.0
        else None
    )
    fit_cfg = FastFitConfig(
        mean_length=mean_length,
        max_updates=eff_updates,
        mode=config.mode,
        regularization=config.regularization,
        tolerance=config.tolerance,
        zero_face_escape=config.zero_face_escape,
        constrain_mean_length=constrained,
        seed=config.seed,
        learn_null_fraction=config.learn_null_fraction and config.allow_nulls,
        max_null_fraction=config.max_null_fraction,
        pr1_inner_steps=config.pr1_inner_steps,
    )
    res = fit_cohort(prep, th_batch, fit_cfg, null_prob_init=p_init, code_sigma=code_sigma)
    gold_after = _evaluate_diagnostic_point(
        "gold_after",
        lm,
        dataset,
        code_ids,
        res.theta[0].cpu().numpy(),
        float(res.summaries[0].null_fraction),
        mean_length,
        config,
        status=res.summaries[0].status,
        init_lam=res.lam[0:1],
        init_tilt=None if res.tilt is None else res.tilt[0:1],
        terminal_pieces=float(res.summaries[0].pieces),
    )
    pert_after = _evaluate_diagnostic_point(
        "perturbed_after",
        lm,
        dataset,
        code_ids,
        res.theta[1].cpu().numpy(),
        float(res.summaries[1].null_fraction),
        mean_length,
        config,
        status=res.summaries[1].status,
        init_lam=res.lam[1:2],
        init_tilt=None if res.tilt is None else res.tilt[1:2],
        terminal_pieces=float(res.summaries[1].pieces),
    )
    return KnownKeyDiagnostic(
        gold_before=gold_before,
        gold_after=gold_after,
        perturbed_before=pert_before,
        perturbed_after=pert_after,
        inventory_representability=rep,
        train_glyphs=sum(dataset.train_doc_lengths.values()),
        mdl_active=used_mdl,
        effective_constrain_mean_length=constrained,
    )


@define(frozen=True, slots=True)
class CohortScatterPoint:
    """One profiled start endpoint for the Figure 5a search-vs-model scatter."""

    start_index: int
    status: str
    profile_status: str
    profiled_train_objective: float | None
    profile_dual_gap_sum: float | None
    test_exact_occurrence: float | None
    x_bits_per_glyph: float | None
    is_best_start: bool


@define(frozen=True, slots=True)
class CohortScatterDiagnostic:
    """Matched true-key anchor plus profiled endpoints for a multi-start cohort."""

    train_glyphs: int
    inventory_representability: float
    gold_before: KnownKeyPoint
    points: tuple[CohortScatterPoint, ...]


def _uniform_fallback_gold_theta(
    dataset: ControlDataset, codes: Sequence[str], units: Sequence[str]
) -> tuple[NDArray[np.float64], float]:
    gold_th, rep = true_theta_matrix(dataset, codes, units)
    col_sums = gold_th.sum(axis=0)
    for j in range(gold_th.shape[1]):
        if col_sums[j] <= 0.0:
            gold_th[:, j] = 1.0 / float(max(1, len(codes)))
    return gold_th, rep


def _profile_batch_active_step(
    prep: FastPrepared,
    th_a: torch.Tensor,
    lam_a: torch.Tensor,
    tilt_a: torch.Tensor | None,
    p_a: torch.Tensor | None,
    *,
    target: float,
    constrained: bool,
    any_need_root: bool,
    root_tol: float,
    code_sigma: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    if any_need_root:
        sol_l = solve_lambda_batch(
            prep, th_a, lam_a, target, tilt=tilt_a, root_tolerance=root_tol, null_prob=p_a
        )
        lam_a = sol_l.lam
    else:
        lam_a = torch.zeros_like(lam_a)
    ev = e_step(
        prep,
        th_a,
        lam_a,
        tilt=tilt_a,
        want_grad=False,
        want_post=(tilt_a is not None),
        null_prob=p_a,
    )
    held = (
        (ev.pieces.sum(dim=0) - target).abs() / float(prep.glyphs)
        if constrained
        else torch.zeros_like(lam_a)
    )
    obj = ev.log_z.sum(dim=0) - (lam_a * target if constrained else 0.0)
    if tilt_a is None or ev.posterior is None:
        zeros = torch.zeros_like(lam_a)
        return lam_a, None, obj, held, zeros, zeros
    pr = pr1_step(prep, tilt_a, ev.posterior, code_sigma=code_sigma)
    gap_sum = pr.dual_gap_sum if pr.dual_gap_sum is not None else pr.dual_gap
    return lam_a, pr.next_tilt, obj, held, pr.dual_gap, gap_sum


def _collect_feasible_batch_indices(
    tr_runs: Sequence[RunData],
    thetas: Sequence[NDArray[np.float64]],
    null_rates: Sequence[float],
    lm: NgramLM,
    target: float,
    *,
    constrained: bool,
) -> tuple[list[ProfileResult | None], list[int], dict[int, bool]]:
    results: list[ProfileResult | None] = [None] * len(thetas)
    active: list[int] = []
    need_roots: dict[int, bool] = {}
    for idx in range(len(thetas)):
        lo_pcs, hi_pcs = _support_piece_range(tr_runs, thetas[idx], lm, null_rates[idx])
        ok, nr = _profile_feasible_bounds(lo_pcs, hi_pcs, target, constrained=constrained)
        if not ok:
            results[idx] = ProfileResult(None, "infeasible", math.inf, math.inf, math.inf, 0)
        else:
            active.append(idx)
            need_roots[idx] = nr
    return results, active, need_roots


def _partition_converged_batch(
    active: Sequence[int],
    obj_l: Sequence[float],
    held_l: Sequence[float],
    gap_l: Sequence[float],
    gsum_l: Sequence[float],
    *,
    tol: float,
    has_tilt: bool,
    iteration: int,
    results: list[ProfileResult | None],
    last_stats: dict[int, tuple[float, float, float]],
) -> list[int]:
    still: list[int] = []
    for pos, orig_i in enumerate(active):
        o_f = float(obj_l[pos])
        h_f = float(held_l[pos])
        g_f = float(gap_l[pos])
        gs_f = float(gsum_l[pos])
        last_stats[orig_i] = (h_f, g_f, gs_f)
        if h_f <= tol and g_f <= tol and gs_f <= tol:
            st: ProfileStatus = "converged" if math.isfinite(o_f) else "numerical_failure"
            results[orig_i] = ProfileResult(
                o_f if math.isfinite(o_f) else None, st, h_f, g_f, gs_f, iteration
            )
        elif not has_tilt:
            results[orig_i] = ProfileResult(None, "numerical_failure", h_f, g_f, gs_f, iteration)
        else:
            still.append(orig_i)
    return still


def _fallback_profile_remaining(
    active: Sequence[int],
    lm: NgramLM,
    dataset: ControlDataset,
    code_ids: dict[str, int],
    thetas: Sequence[NDArray[np.float64]],
    null_rates: Sequence[float],
    mean_length: float,
    config: CipherConfig,
    max_profile_iters: int,
    results: list[ProfileResult | None],
) -> None:
    for orig_i in active:
        results[orig_i] = _profiled_fixed_key_objective(
            lm,
            dataset,
            code_ids,
            thetas[orig_i],
            null_rates[orig_i],
            mean_length,
            config,
            max_profile_iters=max_profile_iters,
        )


def _profiled_fixed_key_batch(
    lm: NgramLM,
    dataset: ControlDataset,
    code_ids: dict[str, int],
    thetas: Sequence[NDArray[np.float64]],
    null_rates: Sequence[float],
    mean_length: float,
    config: CipherConfig,
    *,
    init_lams: Sequence[float] | None = None,
    max_profile_iters: int = 1500,
) -> list[ProfileResult]:
    """Certify profiled training objectives for a batch of fixed keys in parallel on GPU."""
    n = len(thetas)
    if n == 0:
        return []
    tr_passages = _chunk_train_passages(
        dataset.train_passages, dataset.boundaries, config.passage_chunk_len
    )
    tr_runs = build_runs(
        list(tr_passages),
        code_ids,
        max_code_length=dataset.max_code_length,
        boundaries=dataset.boundaries,
    )
    dev = _resolve_diag_device(config)
    prep = prepare_ngram(lm, tr_runs, len(code_ids), device=dev)
    constrained, code_sigma, _, _ = _diag_mdl_setup(
        tr_runs, dataset, code_ids, len(lm.units), config, prep.device, tr_passages
    )
    target = float(prep.glyphs) / float(mean_length)

    results, active, need_roots = _collect_feasible_batch_indices(
        tr_runs, thetas, null_rates, lm, target, constrained=constrained
    )
    if not active:
        return [r for r in results if r is not None]

    th_all = torch.tensor(np.stack(thetas, axis=0), dtype=torch.float64, device=prep.device)
    p_all = (
        torch.tensor(null_rates, dtype=torch.float64, device=prep.device)
        if lm.null_prior > 0.0
        else None
    )
    init_lam_vals = [
        float(init_lams[i]) if (constrained and need_roots.get(i, False) and init_lams) else 0.0
        for i in range(n)
    ]
    lam_all = torch.tensor(init_lam_vals, dtype=torch.float64, device=prep.device)
    tilt_all = (
        torch.zeros((n, prep.occurrences, prep.units), dtype=torch.float64, device=prep.device)
        if config.regularization == "pr1"
        else None
    )
    root_tol = min(1e-9, config.tolerance * 0.01)
    last_stats: dict[int, tuple[float, float, float]] = {}
    prev_gsum_all = torch.full((n,), math.inf, dtype=torch.float64, device=prep.device)

    try:
        for it in range(1, max_profile_iters + 1):
            if not active:
                break
            act_t = torch.tensor(active, dtype=torch.long, device=prep.device)
            cur_tilt_a = None if tilt_all is None else tilt_all.index_select(0, act_t)
            lam_a, next_tilt, obj_v, held_v, gap_v, gsum_v = _profile_batch_active_step(
                prep,
                th_all.index_select(0, act_t),
                lam_all.index_select(0, act_t),
                cur_tilt_a,
                None if p_all is None else p_all.index_select(0, act_t),
                target=target,
                constrained=constrained,
                any_need_root=any(need_roots[i] for i in active),
                root_tol=root_tol,
                code_sigma=code_sigma,
            )
            lam_all.index_copy_(0, act_t, lam_a)
            if tilt_all is not None and cur_tilt_a is not None and next_tilt is not None:
                damped = _damped_tilt_update(
                    cur_tilt_a, next_tilt, gsum_v, prev_gsum_all.index_select(0, act_t)
                )
                tilt_all.index_copy_(0, act_t, damped)
            prev_gsum_all.index_copy_(0, act_t, gsum_v)
            n_act = len(active)
            active = _partition_converged_batch(
                active,
                [float(obj_v[k].item()) for k in range(n_act)],
                [float(held_v[k].item()) for k in range(n_act)],
                [float(gap_v[k].item()) for k in range(n_act)],
                [float(gsum_v[k].item()) for k in range(n_act)],
                tol=config.tolerance,
                has_tilt=(tilt_all is not None),
                iteration=it,
                results=results,
                last_stats=last_stats,
            )
    except (NoExplanation, FitNumericalError, ValueError):
        _fallback_profile_remaining(
            active,
            lm,
            dataset,
            code_ids,
            thetas,
            null_rates,
            mean_length,
            config,
            max_profile_iters,
            results,
        )
        active = []

    for orig_i in active:
        h_f, g_f, gs_f = last_stats.get(orig_i, (math.inf, math.inf, math.inf))
        results[orig_i] = ProfileResult(
            None, "iteration_limit", h_f, g_f, gs_f, max_profile_iters
        )
    return [r for r in results if r is not None]


def _decode_test_exact_occ(
    lm: NgramLM,
    dataset: ControlDataset,
    code_ids: dict[str, int],
    theta_su: NDArray[np.float64],
    null_rate: float,
    config: CipherConfig,
) -> float:
    dec_null = null_rate if lm.null_prior > 0.0 else None
    dec_smooth = min(1e-6, config.val_smoothing)
    _, te_paths = viterbi_decode_ngram(
        lm,
        dataset.test_passages,
        code_ids,
        theta_su,
        max_code_length=dataset.max_code_length,
        boundaries=dataset.boundaries,
        smoothing=dec_smooth,
        null_prob=dec_null,
        device=_resolve_diag_device(config),
    )
    pred_spans = spans_from_paths(te_paths, boundaries=dataset.boundaries)
    return grade_occurrences(dataset.test_gold, pred_spans).exact_accuracy


def evaluate_cohort_starts(
    dataset: ControlDataset,
    config: CipherConfig,
    solution: CipherSolution,
    *,
    mean_length: float,
    max_starts: int = 100,
) -> CohortScatterDiagnostic:
    """Profile up to ``max_starts`` cohort endpoints alongside the feasible true-key anchor.

    Batches all fixed-key PR1/lambda profiling in parallel on the target device for high
    throughput while evaluating identical constrained objectives.

    Examples:
        >>> callable(evaluate_cohort_starts)
        True
    """
    lm = _build_reference_lm(dataset, config)
    if tuple(lm.units) != tuple(solution.units):
        raise ValueError(
            f"Scatter LM units ({len(lm.units)}) do not match cohort units ({len(solution.units)})"
        )
    code_ids = {c: i for i, c in enumerate(solution.codes)}
    gold_th, rep = _uniform_fallback_gold_theta(dataset, solution.codes, lm.units)
    all_th = solution.all_theta.detach().cpu().numpy()
    limit = min(max_starts, len(solution.summaries), int(all_th.shape[0]))

    valid_pos: list[int] = []
    batch_thetas: list[NDArray[np.float64]] = [gold_th]
    batch_nulls: list[float] = [dataset.true_null_rate]
    batch_lams: list[float] = [0.0]
    for idx in range(limit):
        summ = solution.summaries[idx]
        if summ.status in ("stationary", "capped", "uncertified"):
            valid_pos.append(idx)
            batch_thetas.append(np.asarray(all_th[idx], dtype=np.float64))
            batch_nulls.append(float(summ.null_fraction))
            batch_lams.append(float(summ.lam))

    profs = _profiled_fixed_key_batch(
        lm,
        dataset,
        code_ids,
        batch_thetas,
        batch_nulls,
        mean_length,
        config,
        init_lams=batch_lams,
    )
    gold_prof = profs[0]
    gold_occ = _decode_test_exact_occ(
        lm, dataset, code_ids, gold_th, dataset.true_null_rate, config
    )
    gold_before = KnownKeyPoint(
        label="gold_before",
        profiled_train_objective=gold_prof.objective,
        val_log_lik_per_glyph=0.0,
        test_exact_occurrence=gold_occ,
        test_cer=None,
        null_fraction=dataset.true_null_rate,
        status="initial",
        feasible=(gold_prof.status == "converged"),
        profile_status=gold_prof.status,
        profile_dual_gap=gold_prof.dual_gap,
        profile_dual_gap_sum=gold_prof.dual_gap_sum,
        profile_held_residual=gold_prof.held_residual,
    )
    train_glyphs = sum(dataset.train_doc_lengths.values())
    denom_bits = float(train_glyphs) * math.log(2.0)
    gold_obj = gold_before.profiled_train_objective
    prof_by_idx = {orig: profs[1 + k] for k, orig in enumerate(valid_pos)}

    pts: list[CohortScatterPoint] = []
    for idx in range(limit):
        summ = solution.summaries[idx]
        is_best = summ.index == solution.best_start
        prof = prof_by_idx.get(idx)
        if prof is None:
            pts.append(
                CohortScatterPoint(
                    start_index=summ.index,
                    status=summ.status,
                    profile_status="failed",
                    profiled_train_objective=None,
                    profile_dual_gap_sum=None,
                    test_exact_occurrence=None,
                    x_bits_per_glyph=None,
                    is_best_start=is_best,
                )
            )
            continue
        occ = _decode_test_exact_occ(
            lm,
            dataset,
            code_ids,
            np.asarray(all_th[idx], dtype=np.float64),
            float(summ.null_fraction),
            config,
        )
        x_bpg = (
            (prof.objective - gold_obj) / denom_bits
            if (prof.objective is not None and gold_obj is not None and denom_bits > 0.0)
            else None
        )
        pts.append(
            CohortScatterPoint(
                start_index=summ.index,
                status=summ.status,
                profile_status=prof.status,
                profiled_train_objective=prof.objective,
                profile_dual_gap_sum=prof.dual_gap_sum,
                test_exact_occurrence=occ,
                x_bits_per_glyph=x_bpg,
                is_best_start=is_best,
            )
        )
    return CohortScatterDiagnostic(
        train_glyphs=train_glyphs,
        inventory_representability=rep,
        gold_before=gold_before,
        points=tuple(pts),
    )
