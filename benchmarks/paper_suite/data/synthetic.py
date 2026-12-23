"""Seeded synthetic reference text and ciphertext for local runs and tests.

A syllable grammar makes a Zipf-weighted vocabulary. The cipher maps each letter to
two two-digit homophones and drops word breaks, so it has the shape of an
unsegmented archive. A segmented archive gets space-separated codes instead.
"""

from __future__ import annotations

import numpy as np

from benchmarks.paper_suite.data.archives import CipherText
from benchmarks.paper_suite.data.text import Lines, Works
from benchmarks.paper_suite.spec import SEGMENTED, Archive

__all__ = ["synthetic_cipher", "synthetic_key", "synthetic_works"]

_SYLLABLES = (
    "la",
    "re",
    "di",
    "co",
    "ne",
    "ta",
    "si",
    "mo",
    "pe",
    "ri",
    "na",
    "to",
    "ve",
    "ca",
    "lo",
)


def _rng(seed: int, stream: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence((seed, stream)))


def _vocabulary(seed: int) -> tuple[tuple[str, ...], np.ndarray]:
    rng = _rng(seed, 7)
    vocab = tuple(
        "".join(
            _SYLLABLES[int(i)]
            for i in rng.integers(0, len(_SYLLABLES), size=int(rng.integers(1, 4)))
        )
        for _ in range(240)
    )
    weights = 1.0 / np.arange(1, len(vocab) + 1)
    return vocab, weights / weights.sum()


def _words(seed: int, stream: int, count: int) -> Lines:
    vocab, weights = _vocabulary(seed)
    picks = _rng(seed, stream).choice(len(vocab), size=count, p=weights)
    return tuple(vocab[int(i)] for i in picks)


def synthetic_works(seed: int = 1601, words: int = 6000) -> Works:
    """Return two reference works of the synthetic language.

    Example:
        >>> [len(w) for w in synthetic_works(words=10)]
        [5, 5]
    """
    flat = _words(seed, 9, words)
    return (flat[: words // 2], flat[words // 2 :])


def _homophones(seed: int, rng: np.random.Generator) -> dict[str, tuple[str, str]]:
    letters = sorted({ch for word in _vocabulary(seed)[0] for ch in word})
    codes = rng.permutation(100)[: 2 * len(letters)]
    return {ch: (f"{codes[2 * i]:02d}", f"{codes[2 * i + 1]:02d}") for i, ch in enumerate(letters)}


def synthetic_key(seed: int = 1601) -> dict[str, str]:
    """Return the key of ``synthetic_cipher``: each two-digit code and its letter.

    Example:
        >>> key = synthetic_key()
        >>> len(key) == 2 * len(set(key.values())), all(len(code) == 2 for code in key)
        (True, True)
    """
    pairs = _homophones(seed, _rng(seed, 8))
    return {code: letter for letter, codes in pairs.items() for code in codes}


def synthetic_cipher(archive: Archive, seed: int = 1601, glyphs: int = 1500) -> CipherText:
    """Return a synthetic ciphertext with the shape of ``archive`` (about ``glyphs`` glyphs).

    Example:
        >>> text = synthetic_cipher(Archive.BAGNO, glyphs=300)
        >>> 300 <= text.glyphs(text.fit + text.heldout) < 420 and text.fit[0].isdigit()
        True
    """
    rng = _rng(seed, 8)
    homophones = _homophones(seed, rng)
    plain = _words(seed, 10, glyphs)
    passages: list[str] = []
    total = 0
    for start in range(0, len(plain), 12):
        letters_of = [ch for word in plain[start : start + 12] for ch in word]
        cipher = [homophones[ch][int(rng.integers(0, 2))] for ch in letters_of]
        passages.append(" ".join(cipher) if archive in SEGMENTED else "".join(cipher))
        total += len(cipher) if archive in SEGMENTED else 2 * len(cipher)
        if total >= glyphs:
            break
    cut = max(1, len(passages) // 10)
    return CipherText(archive, tuple(passages[:-cut]), (), tuple(passages[-cut:]))
