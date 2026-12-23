"""Shared text helpers: letter folding, word lists, passage pieces and pairs.

File map:

- Types: ``Lines`` and ``Works``.
- Letters and words: ``fold_latin_letters``, ``ascii_words``, ``fold_uv_ij``, ``histcorp_words``.
- Reference size: ``prefix_works``.
- Passages: ``pieces``, ``pairs``, ``split_85_15``, ``digit_runs``, ``glyph_count``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from pathlib import Path

__all__ = [
    "REFERENCE_WORDS",
    "Lines",
    "Works",
    "ascii_words",
    "digit_runs",
    "fold_latin_letters",
    "fold_uv_ij",
    "glyph_count",
    "histcorp_words",
    "pairs",
    "pieces",
    "prefix_works",
    "split_85_15",
]

type Lines = tuple[str, ...]
type Works = tuple[Lines, ...]

REFERENCE_WORDS = 100_000
_ASCII_WORD_RE = re.compile(r"[a-z]+")
_BRACKET_RE = re.compile(r"\[[^\]]*\]")


def fold_latin_letters(text: str) -> str:
    """Lowercase and fold ligatures and diacritics to plain ASCII letters.

    Example:
        >>> fold_latin_letters("Città Œuvre \u017ftraße")
        'citta oeuvre strasse'
    """
    lowered = text.lower().replace("œ", "oe").replace("æ", "ae").replace("ß", "ss")
    decomposed = unicodedata.normalize("NFKD", lowered.replace("\u017f", "s"))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def ascii_words(text: str) -> Lines:
    """Return the runs of ``a``-``z`` in a folded text.

    Example:
        >>> ascii_words("Già, l'anno 1632!")
        ('gia', 'l', 'anno')
    """
    return tuple(_ASCII_WORD_RE.findall(fold_latin_letters(text)))


def fold_uv_ij(words: Iterable[str]) -> Lines:
    """Merge ``v`` into ``u`` and ``j`` into ``i``.

    Example:
        >>> fold_uv_ij(("vjva",))
        ('uiua',)
    """
    return tuple(word.replace("v", "u").replace("j", "i") for word in words)


def histcorp_words(path: Path) -> Lines:
    """Read a HistCorp text file; skip ``#`` header lines.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     p = Path(tmp) / "a.txt"
        ...     _ = p.write_text("# author: x\\nLa Città", encoding="utf-8")
        ...     histcorp_words(p)
        ('la', 'citta')
    """
    words: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("#"):
            words.extend(ascii_words(line))
    return tuple(words)


def prefix_works(works: Sequence[Lines], total: int = REFERENCE_WORDS) -> Works:
    """Keep work boundaries and take the first ``total`` words.

    Example:
        >>> prefix_works((("a", "b"), ("c", "d")), total=3)
        (('a', 'b'), ('c',))
    """
    remaining = total
    selected: list[Lines] = []
    for work in works:
        if not remaining:
            break
        if work:
            selected.append(work[:remaining])
            remaining -= len(selected[-1])
    if remaining:
        raise ValueError(f"reference has fewer than {total} words")
    return tuple(selected)


def pieces(passages: Iterable[str], limit: int = 1000) -> Lines:
    """Cut glyph passages from the left at ``limit`` glyphs (the LM context reset).

    Example:
        >>> [len(p) for p in pieces(("0" * 1001, "1"))]
        [1000, 1, 1]
    """
    return tuple(p[i : i + limit] for p in passages for i in range(0, len(p), limit))


def pairs(passages: Iterable[str]) -> Lines:
    """Cut each passage into disjoint pairs; keep an odd final glyph.

    Example:
        >>> pairs(("001", "2"))
        ('00 1', '2')
    """
    return tuple(" ".join(p[i : i + 2] for i in range(0, len(p), 2)) for p in passages)


def split_85_15(passages: Sequence[str]) -> tuple[Lines, Lines]:
    """Split nonempty passages into an 85% prefix and a 15% suffix.

    Example:
        >>> split_85_15(tuple("abcdefghij"))
        (('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'), ('i', 'j'))
    """
    items = [p for p in passages if p]
    if len(items) < 2:
        raise ValueError("need at least two nonempty passages")
    n_tail = min(max(1, round(len(items) * 0.15)), len(items) - 1)
    return tuple(items[:-n_tail]), tuple(items[-n_tail:])


def digit_runs(lines: Iterable[str], min_len: int = 6) -> Lines:
    """Extract digit runs of at least ``min_len`` from a labelled transcription.

    Lines starting with ``#`` or ``[cleartext]`` are skipped; a ``C`` or ``L`` row label is
    dropped; bracketed notes break a run.

    Example:
        >>> digit_runs(["C1 123456[x]7890123", "# note", "12"])
        ('123456', '7890123')
    """
    runs: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(("#", "[cleartext]")):
            continue
        parts = line.split(" ", 1)
        body = parts[1] if len(parts) == 2 and parts[0].startswith(("C", "L")) else line
        runs.extend(
            s for s in re.findall(r"[0-9]+", _BRACKET_RE.sub(" ", body)) if len(s) >= min_len
        )
    return tuple(runs)


def glyph_count(passages: Iterable[str], *, segmented: bool) -> int:
    """Count tokens of segmented passages or glyphs of unsegmented ones.

    Example:
        >>> glyph_count(["Z01 Z02", "Z03"], segmented=True), glyph_count(["123"], segmented=False)
        (3, 3)
    """
    if segmented:
        return sum(len(p.split()) for p in passages)
    return sum(len(p) for p in passages)
