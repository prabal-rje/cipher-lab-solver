"""Nested glyph errors: substitutions, deletions and insertions in equal shares.

Each position draws one uniform value, one operation and one replacement symbol,
whatever the error rate. The operation applies where the value is below ``pct / 100``.
So the 5% errors are a subset of the 10% errors, and every solver sees the same text.
The fitting text uses ``SeedSequence((seed, 2))``. The held-out and dev text add the
substreams 1 and 2.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from benchmarks.paper_suite.data.text import Lines

__all__ = [
    "DEV_SUBSTREAM",
    "HELDOUT_SUBSTREAM",
    "NOISE_STREAM",
    "corrupt",
    "corrupt_offsets",
    "symbols_of",
]

NOISE_STREAM = 2
HELDOUT_SUBSTREAM = 1
DEV_SUBSTREAM = 2


def symbols_of(passages: Sequence[str], *, segmented: bool) -> tuple[str, ...]:
    """Return the sorted symbol set (tokens when segmented, glyphs otherwise).

    Example:
        >>> symbols_of(["ba", "c"], segmented=False), symbols_of(["Z1 Z0"], segmented=True)
        (('a', 'b', 'c'), ('Z0', 'Z1'))
    """
    if segmented:
        return tuple(sorted({t for p in passages for t in p.split()}))
    return tuple(sorted({ch for p in passages for ch in p}))


def _edits(
    passages: Sequence[str],
    alphabet: Sequence[str],
    pct: int,
    seed: int,
    segmented: bool,
    substream: int | None,
) -> Iterator[tuple[list[str], list[int]]]:
    if not 0 <= pct <= 100 or len(alphabet) < 2:
        raise ValueError("pct must lie in 0..100 and the alphabet needs two symbols")
    entropy = (seed, NOISE_STREAM) if substream is None else (seed, NOISE_STREAM, substream)
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    threshold = pct / 100.0
    for passage in passages:
        symbols = passage.split() if segmented else list(passage)
        draws = rng.random(len(symbols))
        operations = rng.integers(0, 3, size=len(symbols))
        picks = rng.integers(0, len(alphabet) - 1, size=len(symbols))
        result: list[str] = []
        offsets = [0]
        for symbol, draw, operation, pick in zip(symbols, draws, operations, picks, strict=True):
            others = [s for s in alphabet if s != symbol]
            other = others[int(pick) % len(others)]
            if draw >= threshold:
                result.append(symbol)
            elif operation == 1:
                result.append(other)
            elif operation == 2:
                result.extend((other, symbol))
            offsets.append(len(result))
        yield result, offsets


def corrupt(
    passages: Sequence[str],
    alphabet: Sequence[str],
    pct: int,
    seed: int,
    *,
    segmented: bool = False,
    substream: int | None = None,
) -> Lines:
    """Inject nested errors at ``pct`` percent of the positions.

    The draws come from ``SeedSequence((seed, 2))``, or ``(seed, 2, substream)``.

    Example:
        >>> text = ("0123456789" * 20,)
        >>> clean = corrupt(text, "0123456789", 0, 1601)
        >>> clean == text
        True
        >>> low, high = (corrupt(text, "0123456789", p, 1601) for p in (5, 10))
        >>> low != text and high != low
        True
        >>> corrupt(text, "0123456789", 10, 1601, substream=HELDOUT_SUBSTREAM) != high
        True
    """
    edits = _edits(passages, alphabet, pct, seed, segmented, substream)
    return tuple(" ".join(out) if segmented else "".join(out) for out, _ in edits)


def corrupt_offsets(
    passages: Sequence[str],
    alphabet: Sequence[str],
    pct: int,
    seed: int,
    *,
    segmented: bool = False,
    substream: int | None = None,
) -> tuple[tuple[int, ...], ...]:
    """Return where each clean position lands in the output of ``corrupt``.

    Entry ``k`` of a passage is the corrupted length after its first ``k`` symbols, so the
    clean span ``[s, e)`` becomes ``[offsets[s], offsets[e])``. The draws equal those of
    ``corrupt`` with the same arguments.

    Example:
        >>> text = ("0123456789" * 20,)
        >>> noisy = corrupt(text, "0123456789", 10, 1601)[0]
        >>> offsets = corrupt_offsets(text, "0123456789", 10, 1601)[0]
        >>> len(offsets), offsets[-1] == len(noisy), offsets[:3]
        (201, True, (0, 1, 2))
    """
    edits = _edits(passages, alphabet, pct, seed, segmented, substream)
    return tuple(tuple(offsets) for _, offsets in edits)
