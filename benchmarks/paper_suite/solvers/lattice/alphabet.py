"""Training alphabet and one lattice of runs, built from fitting text only.

The inventory and skip law depend on the fitting text only.
A fixed token occupies one lattice position regardless of its printed width.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
from attrs import define
from numpy.typing import NDArray

from cipher_methods.fast_gpu.char_trie import AtomicEscapeModel
from cipher_methods.fast_gpu.wall2_model import Wall2Run, build_wall2_runs

__all__ = ["Alphabet", "Lattice", "vocabulary"]

type Lines = tuple[str, ...]


def vocabulary(passages: Lines, fixed: bool) -> Lines:
    """Keep singles, repeated wider substrings or every supplied token.

    Args:
        passages: Glyph strings, or single-space delimited fixed tokens.
        fixed: True for supplied boundaries.
    Returns:
        Types ordered as in the SDK.
    Raises:
        ValueError: Empty input, empty run or space in hidden input.
    Examples:
        >>> vocabulary(("abc", "ab"), False)
        ('a', 'b', 'c', 'ab')
        >>> vocabulary(("ab ab b",), True)
        ('ab', 'b')
    """
    if not passages or any(not p.strip() for p in passages):
        raise ValueError("Need at least one position per passage")
    if fixed:
        return tuple(sorted({token for p in passages for token in p.split()}))
    if any(ch.isspace() for p in passages for ch in p):
        raise ValueError("Unexpected boundary")
    counts = Counter(
        p[i : i + w] for p in passages for w in range(1, 5) for i in range(len(p) - w + 1)
    )
    kept = [s for s, n in counts.items() if len(s) == 1 or n >= 2]
    return tuple(sorted(kept, key=lambda s: (len(s), s)))


def _encode(passages: Lines, codes: Lines, fixed: bool) -> tuple[Lines, dict[str, int]]:
    if not fixed:
        return passages, {code: i for i, code in enumerate(codes)}
    # Keep unknowns distinct from all fitted types. The extra index is validation-only.
    tokens = {code: chr(0xE000 + i) for i, code in enumerate(codes)}
    unknown = chr(0xE000 + len(codes))
    lines = tuple("".join(tokens.get(t, unknown) for t in p.split()) for p in passages)
    return lines, {ch: i for i, ch in enumerate((*tokens.values(), unknown))}


@define(frozen=True, slots=True)
class Lattice:
    """One stream of runs with consecutive occurrence IDs.

    Examples:
        >>> callable(Lattice)
        True
    """

    runs: tuple[Wall2Run, ...]
    occurrences: int
    ids: NDArray[np.int64]


@define(frozen=True, slots=True)
class Alphabet:
    """Training codes, token convention and uniform atomic distribution.

    Examples:
        >>> Alphabet.build(("0001",), False).escape.oov_prob
        0.3333333333333333
    """

    codes: Lines
    fixed: bool
    escape: AtomicEscapeModel

    @classmethod
    def build(cls, passages: Lines, fixed: bool) -> Alphabet:
        """Allocate one equal-mass bucket per glyph plus one unknown bucket.

        Args:
            passages: Fitting stream.
            fixed: Disable skips on supplied tokens.
        Returns:
            Training alphabet.
        Examples:
            >>> Alphabet.build(("1110",), False).escape.prob("x")
            0.3333333333333333
        """
        codes = vocabulary(passages, fixed)
        lines, _ = _encode(passages, codes, fixed)
        chars = sorted(set("".join(lines)))
        p = 1.0 / (len(chars) + 1)
        escape = AtomicEscapeModel(dict.fromkeys(chars, p), p, 0.0, sum(map(len, lines)))
        return cls(codes, fixed, escape)

    def prepare(self, passages: Lines, *, reserved: bool = False) -> Lattice:
        """Map fresh input into existing IDs, respecting each reset.

        Args:
            passages: Input lines in the same format as training.
            reserved: Add an unknown code only for the augmented validation model.
        Returns:
            Indexed lattice for training, validation or hidden decoding.
        Examples:
            >>> Alphabet.build(("AB CD",), True).prepare(("AB X",)).runs[0].length
            2
        """
        lines, ids = _encode(passages, self.codes, self.fixed)
        if self.fixed and not reserved:
            ids.pop(chr(0xE000 + len(self.codes)))
        runs, n, occurrences = build_wall2_runs(lines, ids, 1 if self.fixed else 4, self.escape)
        return Lattice(tuple(runs), n, occurrences)
