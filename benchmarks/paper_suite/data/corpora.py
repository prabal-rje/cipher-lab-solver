"""Reference corpora of the language models: 100,000 words each, work boundaries kept.

File map:

- Italian (six HistCorp works), Venetian (Sanudo), French (Paris and Bayart),
  English (Leipzig Wikipedia), Latin (Caesar), German (GerManC author pools).
- ``german_words``: the letters of German words.
- ``CorpusStats`` and ``load_corpus``.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from attrs import frozen

from benchmarks.paper_suite.data.paths import DataRoots
from benchmarks.paper_suite.data.text import (
    REFERENCE_WORDS,
    Lines,
    Works,
    fold_latin_letters,
    fold_uv_ij,
    histcorp_words,
    prefix_works,
)
from benchmarks.paper_suite.spec import Corpus

__all__ = ["CorpusStats", "corpus_stats", "german_words", "load_corpus"]

_ITALIAN_DIR = "histcorp-italian-gutenberg-20261102/italian/gutenberg/txt"
_ITALIAN_QUOTAS: tuple[tuple[str, int], ...] = (
    ("1783-morpurgo.txt", 13389),
    ("17nn-1823-radcliffe1.txt", 18064),
    ("1805-1810-law.txt", 18064),
    ("1817-bey1.txt", 18063),
    ("1841-sacchi.txt", 18063),
    ("1848-azeglio.txt", 14357),
)
_SANUDO_DIR = "corpus-sanudo-diarii-20261110/raw"
_SANUDO_FRONT_MATTER = 300
_FRENCH_DIR = "histcorp-french-paris-20261102/french/paris/txt"
_BAYART_FILE = "corpus-mcvf-ppchf-20261110/derived/text/mcvf.1527-bayart-penn-p.txt"
_ENGLISH_FILE = (
    "leipzig-english-wikipedia/eng_wikipedia_2016_1M/eng_wikipedia_2016_1M-sentences.txt"
)
_LATIN_ZIP = "corpus-latin-library-cltk-20261110/lat_text_latin_library-master.zip"
_GERMAN_DIR = "histcorp-german-germanc-20261102/german/germanc/txt"
_GERMAN_SUBS = (
    ("aͤ", "ae"),
    ("oͤ", "oe"),
    ("uͤ", "ue"),
    ("ä", "ae"),
    ("ö", "oe"),
    ("ü", "ue"),
    ("ß", "ss"),
    ("\u017f", "s"),
    ("ů", "u"),
)
_ANONYMOUS = frozenset({"", "unknown", "anon", "anon.", "anonymous"})
_POOL_SEED = 20261206
_POOL_COUNTS = (6, 4, 2, 3)


def _italian(roots: DataRoots) -> Works:
    folder = roots.corpus_file(_ITALIAN_DIR)
    books = tuple(histcorp_words(folder / name)[:quota] for name, quota in _ITALIAN_QUOTAS)
    if tuple(map(len, books)) != tuple(quota for _, quota in _ITALIAN_QUOTAS):
        raise ValueError("an Italian work is shorter than its quota")
    letters = sum(len(w) for book in books for w in book)
    types = len({w for book in books for w in book})
    if (letters, types) != (494_137, 15_083):
        raise ValueError(f"Italian reference changed: {letters} letters, {types} types")
    return tuple(fold_uv_ij(book) for book in books)


def _venetian(roots: DataRoots) -> Works:
    works: list[Lines] = []
    for path in sorted(roots.corpus_file(_SANUDO_DIR).glob("*.txt")):
        words = histcorp_words(path)
        works.append(words[_SANUDO_FRONT_MATTER:] if len(words) > _SANUDO_FRONT_MATTER else words)
    return tuple(fold_uv_ij(work) for work in prefix_works(works))


def _french(roots: DataRoots) -> Works:
    folder = roots.corpus_file(_FRENCH_DIR)
    paths = [p for p in sorted(folder.glob("*.txt")) if not p.name.endswith("-taille.txt")]
    works = [histcorp_words(p) for p in paths]
    works.append(histcorp_words(roots.corpus_file(_BAYART_FILE)))
    if (len(paths), sum(map(len, works[:-1])), len(works[-1])) != (8, 74_989, 56_776):
        raise ValueError("French reference sources changed")
    return tuple(fold_uv_ij(work) for work in prefix_works(works))


def _english(roots: DataRoots) -> Works:
    words: list[str] = []
    with roots.corpus_file(_ENGLISH_FILE).open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            words.extend(re.findall(r"[a-z]+", line.lower()))
            if len(words) >= REFERENCE_WORDS:
                break
    return prefix_works((tuple(words),))


def _latin(roots: DataRoots) -> Works:
    with ZipFile(roots.corpus_file(_LATIN_ZIP)) as archive:
        members = sorted(n for n in archive.namelist() if "/caesar/" in n and n.endswith(".txt"))
        books = tuple(
            tuple(
                re.findall(
                    "[a-z]+", fold_latin_letters(archive.read(n).decode("utf-8", errors="replace"))
                )
            )
            for n in members
        )
    if (len(members), sum(map(len, books))) != (14, 113_422):
        raise ValueError("Latin reference sources changed")
    return tuple(fold_uv_ij(book) for book in prefix_works(books))


@frozen
class _Work:
    group: str
    words: tuple[str, ...]


def german_words(text: str) -> Lines:
    """Return the words of a German text, with ``ae`` for ``ä`` and ``ss`` for ``ß``.

    Example:
        >>> german_words("Für die Straße")
        ('fuer', 'die', 'strasse')
    """
    folded = unicodedata.normalize("NFC", text).lower()
    for old, new in _GERMAN_SUBS:
        folded = folded.replace(old, new)
    return tuple(re.findall("[a-z]+", folded))


def _german_work(path: Path) -> _Work:
    author = ""
    body: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("# "):
            body.append(line)
        elif line.startswith("# author:"):
            author = line.split(":", 1)[1].strip()
    name = author.strip().lower()
    group = f"work:{path.stem}" if name in _ANONYMOUS else f"author:{name}"
    return _Work(group, german_words(" ".join(body)))


def _german(roots: DataRoots) -> Works:
    works = [_german_work(p) for p in sorted(roots.corpus_file(_GERMAN_DIR).glob("*.txt"))]
    groups: dict[str, list[_Work]] = {}
    for work in works:
        groups.setdefault(work.group, []).append(work)
    keys = sorted(groups)
    order: list[int] = np.random.default_rng(_POOL_SEED).permutation(len(keys)).tolist()
    filled = [0, 0, 0, 0]
    reference: list[_Work] = []
    for index in order:
        group = groups[keys[index]]
        slot = next((i for i, n in enumerate(_POOL_COUNTS) if filled[i] < n), None)
        if slot is None:
            reference.extend(group)
        else:
            filled[slot] += len(group)
    chosen = prefix_works(tuple(w.words for w in reference))
    flat = [w for work in chosen for w in work]
    if (len(works), sum(map(len, flat)), len(set(flat))) != (337, 544_374, 17_866):
        raise ValueError("German reference changed")
    return chosen


_LOADERS: dict[Corpus, Callable[[DataRoots], Works]] = {
    Corpus.IT: _italian,
    Corpus.IT_VENETIAN: _venetian,
    Corpus.FR: _french,
    Corpus.EN: _english,
    Corpus.LA: _latin,
    Corpus.DE: _german,
}


def load_corpus(corpus: Corpus, roots: DataRoots) -> Works:
    """Load one reference corpus as a tuple of works (word tuples)."""
    return _LOADERS[corpus](roots)


@frozen
class CorpusStats:
    """Size of a reference corpus."""

    works: int
    words: int
    letters: int
    types: int


def corpus_stats(works: Works) -> CorpusStats:
    """Count works, words, letters and word types.

    Example:
        >>> corpus_stats((("ab", "c"), ("ab",)))
        CorpusStats(works=2, words=3, letters=5, types=2)
    """
    flat = [w for work in works for w in work]
    return CorpusStats(len(works), len(flat), sum(map(len, flat)), len(set(flat)))
