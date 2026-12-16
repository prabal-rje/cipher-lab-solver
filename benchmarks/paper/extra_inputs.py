"""Additional benchmark inputs and solver-independent shared witness weights.

Provides:
- Deterministic strided Modern English 100k reference loader (Leipzig Wikipedia 2016 1M).
- Görtz 1717 memorandum (DECODE R4350) loader keeping ASCII digit groups (809 tokens, 175 types).
- Shared-denominator witness code weights for Grade-B historical ciphers (exact token counts
  on given-cut ciphers, and deterministic witness-code-only DP parse on hidden streams).

File map:
- Modern English loader: ``load_english_modern_100k``.
- Görtz R4350 loader: ``load_goertz_r4350``.
- Shared-denominator weights: ``parse_hidden_witness_counts``, ``compute_shared_witness_weights``.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from .data_paths import resolve_english_modern_file, resolve_goertz_r4350_file
from .historical import HistoricalDataset

_ASCII_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[a-z]+")
_DEFAULT_MODERN_STRIDE: Final[int] = 200


# === Modern English 100k reference (strided Leipzig Wikipedia) ===


def _extract_ascii_words(line: str) -> list[str]:
    head, sep, rest = line.partition("\t")
    body = rest if (sep and head.strip().isdecimal()) else line
    decomposed = unicodedata.normalize("NFKD", body.lower())
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _ASCII_WORD_RE.findall(plain)


def load_english_modern_100k(
    *,
    path: Path | None = None,
    max_words: int = 100_000,
    stride: int = _DEFAULT_MODERN_STRIDE,
) -> tuple[str, ...]:
    """Load a deterministic strided Modern English reference from Leipzig Wikipedia sentences.

    Because the Leipzig 1M sentence file is sorted alphabetically, taking every ``stride``-th
    line samples evenly across the full alphabet without RNG dependence.

    Args:
        path: Optional explicit path overriding ``resolve_english_modern_file()``.
        max_words: Target word count (default ``100_000``).
        stride: Line stride across sorted sentences (default ``200``).

    Returns:
        Tuple of lowercase ASCII words (up to ``max_words``).

    Examples:
        >>> callable(load_english_modern_100k)
        True
    """
    if max_words < 1 or stride < 1:
        raise ValueError(f"max_words and stride must be >= 1, got {max_words}, {stride}")
    resolved = resolve_english_modern_file() if path is None else path
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Missing Modern English reference file: {resolved} "
            "(set CIPHER_LAB_ENGLISH_MODERN_FILE or download Leipzig eng_wikipedia_2016_1M; "
            "see benchmarks/paper/REPRODUCE.md)"
        )
    words: list[str] = []
    # Stride phase 0 covers ~100k+ words on the 1M-sentence file in a single pass;
    # fallback phases 1..stride-1 support small test fixtures deterministically.
    for phase in range(stride):
        with resolved.open("r", encoding="utf-8", errors="replace") as fh:
            for idx, raw in enumerate(fh):
                if idx % stride != phase:
                    continue
                words.extend(_extract_ascii_words(raw))
                if len(words) >= max_words:
                    return tuple(words[:max_words])
    return tuple(words)


# === Görtz 1717 (DECODE R4350) loader ===


def _extract_digit_runs(line: str) -> list[str]:
    runs: list[str] = []
    cur: list[str] = []
    for tok in line.split():
        if tok.isascii() and tok.isdigit():
            cur.append(tok)
        elif cur:
            runs.append(" ".join(cur))
            cur = []
    if cur:
        runs.append(" ".join(cur))
    return runs


def _parse_goertz_passages(raw_text: str) -> list[str]:
    passages: list[str] = []
    for raw in raw_text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("[cleartext]"):
            continue
        passages.extend(_extract_digit_runs(s))
    return passages


def _split_passages_85_15(passages: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    items = [p for p in passages if p]
    if len(items) < 2:
        raise ValueError("Need at least two nonempty passages for a disjoint train/val split")
    n_val = max(1, round(len(items) * 0.15))
    n_val = min(n_val, len(items) - 1)
    return tuple(items[:-n_val]), tuple(items[-n_val:])


def load_goertz_r4350(*, path: Path | None = None) -> HistoricalDataset:
    """Load the undeciphered 1717 Görtz German cipher (DECODE R4350, given cuts).

    Splits passages on blank lines, ``[cleartext]``, damaged ``?`` groups, and non-digit
    marks (dropping the lone ``A``), keeping ASCII digit groups only (809 tokens, 175 types).

    Examples:
        >>> callable(load_goertz_r4350)
        True
    """
    resolved = resolve_goertz_r4350_file() if path is None else path
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Missing Görtz R4350 file: {resolved} "
            "(set CIPHER_LAB_GOERTZ_FILE; see benchmarks/paper/REPRODUCE.md)"
        )
    passages = _parse_goertz_passages(resolved.read_text(encoding="utf-8", errors="replace"))
    train_p, val_p = _split_passages_85_15(passages)
    all_toks = [t for p in passages for t in p.split()]
    uniq = sorted(set(all_toks))
    n_tok = len(all_toks)
    n_types = len(uniq)
    return HistoricalDataset(
        name="goertz_r4350_1717",
        grade="negative",
        language="de",
        boundaries="codes",
        max_code_length=max((len(t) for t in uniq), default=3),
        max_unit_length=1,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=val_p,
        symbol_table={t: t for t in uniq},
        witness_key={},
        witness_plain_text=None,
        source_paths=(str(resolved),),
        realized_stats={
            "total_passages": len(passages),
            "total_tokens": n_tok,
            "distinct_signs": n_types,
            "tokens_per_type": round(float(n_tok) / float(max(1, n_types)), 4),
        },
    )


# === Shared-denominator witness code weights ===


def _matches_opaque(
    piece: str,
    opaque_codes: frozenset[str],
    opaque_prefixes: Sequence[tuple[str, int]],
    forbidden_inner: str,
) -> bool:
    if piece in opaque_codes:
        return True
    for pref, width in opaque_prefixes:
        if len(piece) == width and piece.startswith(pref):
            return not (forbidden_inner and forbidden_inner in piece[len(pref) :])
    return False


def _dp_parse_one_passage(
    text: str,
    code_set: frozenset[str],
    max_len: int,
    *,
    opaque_codes: frozenset[str] = frozenset(),
    opaque_prefixes: Sequence[tuple[str, int]] = (),
    forbidden_inner: str = "",
) -> Counter[str]:
    """Find witness-only parse maximizing (covered_glyphs, -num_codes, leftmost_longer).

    Consumes complete opaque nomenclator/punctuation codes before counting gradable codes.
    """
    n = len(text)
    # dp[i] = (covered_glyphs, -num_codes) for suffix text[i:].
    dp: list[tuple[int, int]] = [(0, 0)] * (n + 1)
    choice: list[int] = [0] * n  # 0 = skip 1 glyph; w > 0 = match code of length w.
    for i in range(n - 1, -1, -1):
        best_cov, best_neg = dp[i + 1]
        best_w = 0
        hi_w = min(max_len, n - i)
        for w in range(hi_w, 0, -1):
            piece = text[i : i + w]
            if piece in code_set or _matches_opaque(
                piece, opaque_codes, opaque_prefixes, forbidden_inner
            ):
                sub_cov, sub_neg_cnt = dp[i + w]
                if (sub_cov + w, sub_neg_cnt - 1, w) > (best_cov, best_neg, best_w):
                    best_cov = sub_cov + w
                    best_neg = sub_neg_cnt - 1
                    best_w = w
        dp[i] = (best_cov, best_neg)
        choice[i] = best_w

    counts: Counter[str] = Counter()
    pos = 0
    while pos < n:
        w = choice[pos]
        if w > 0:
            piece = text[pos : pos + w]
            if piece in code_set:
                counts[piece] += 1
            pos += w
        else:
            pos += 1
    return counts


def parse_hidden_witness_counts(
    passages: Sequence[str],
    witness_codes: Sequence[str],
    *,
    opaque_codes: frozenset[str] = frozenset(),
    opaque_prefixes: Sequence[tuple[str, int]] = (),
    forbidden_inner: str = "",
) -> dict[str, int]:
    """Compute solver-independent witness code frequencies on hidden-boundary passages.

    Examples:
        >>> parse_hidden_witness_counts(["123412"], ["12", "34"])
        {'12': 2, '34': 1}
        >>> parse_hidden_witness_counts(["1234"], ["12", "23", "123"])
        {'123': 1}
        >>> parse_hidden_witness_counts(["1765"], ["7", "65"], opaque_prefixes=(("1", 4),))
        {}
    """
    valid = [c for c in witness_codes if c]
    if not valid:
        return {}
    code_set = frozenset(valid)
    max_len = max(
        [len(c) for c in valid]
        + [len(c) for c in opaque_codes]
        + [w for _, w in opaque_prefixes]
    )
    total: Counter[str] = Counter()
    for p in passages:
        if p:
            total.update(
                _dp_parse_one_passage(
                    p,
                    code_set,
                    max_len,
                    opaque_codes=opaque_codes,
                    opaque_prefixes=opaque_prefixes,
                    forbidden_inner=forbidden_inner,
                )
            )
    return dict(total)


def compute_shared_witness_weights(dataset: HistoricalDataset) -> dict[str, int]:
    """Compute solver-independent token weights for every witness key entry in ``dataset``.

    Uses exact training token counts when boundaries are given, and a deterministic
    witness-code-only DP parse (consuming declared opaque nomenclator/punctuation spans
    before counting gradable codes) when boundaries are hidden.

    Examples:
        >>> callable(compute_shared_witness_weights)
        True
    """
    if not dataset.witness_key:
        return {}
    if dataset.witness_shared_code_weights and set(dataset.witness_shared_code_weights) == set(
        dataset.witness_key
    ):
        return {
            code: int(dataset.witness_shared_code_weights[code]) for code in dataset.witness_key
        }
    if dataset.boundaries == "codes":
        counts: Counter[str] = Counter()
        for passage in dataset.train_passages:
            counts.update(passage.split())
        return {code: counts.get(code, 0) for code in dataset.witness_key}
    parsed = parse_hidden_witness_counts(
        dataset.train_passages,
        sorted(dataset.witness_key),
        opaque_codes=dataset.witness_opaque_codes,
        opaque_prefixes=dataset.witness_opaque_code_prefixes,
        forbidden_inner=dataset.witness_opaque_forbidden_inner,
    )
    return {code: parsed.get(code, 0) for code in dataset.witness_key}
