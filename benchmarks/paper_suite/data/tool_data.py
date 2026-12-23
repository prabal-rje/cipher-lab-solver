"""The language data that CTTS and CrypTool 2 ship, for the jobs of the ``tooldata`` block.

Every solver of the paper gets the same reference corpus. A ``tooldata`` job gives a tool
its own data instead:

- ``ctts_text``: the text of one language, with the letters of the reference corpus.
- ``ct2_table``: the n-gram table of one language and order, as the tool ships it.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

from benchmarks.paper_suite.data.corpora import german_words
from benchmarks.paper_suite.data.paths import DataRoots
from benchmarks.paper_suite.data.text import Works, ascii_words, fold_uv_ij
from benchmarks.paper_suite.spec import Corpus

__all__ = ["ct2_table", "ctts_text"]

_CTTS_DIR: Final = "corpus-ctts-texts-20261222"
_CTTS_FILES: Final[Mapping[Corpus, str]] = MappingProxyType(
    {
        Corpus.IT: "italian.txt",
        Corpus.FR: "french.txt",
        Corpus.EN: "english.txt",
        Corpus.LA: "latin.txt",
        Corpus.DE: "german.txt",
    }
)
_CT2_DIR: Final = "corpus-cryptool2-tables-20261222"


def ctts_text(corpus: Corpus, roots: DataRoots) -> Works:
    """Load the text that CTTS ships for the language of ``corpus``, as one work."""
    path = roots.corpus_file(f"{_CTTS_DIR}/{_CTTS_FILES[corpus]}")
    text = path.read_text(encoding="utf-8", errors="replace")
    match corpus:
        case Corpus.DE:
            return (german_words(text),)
        case Corpus.EN:
            return (ascii_words(text),)
        case _:
            return (fold_uv_ij(ascii_words(text)),)


def ct2_table(corpus: Corpus, order: int, roots: DataRoots) -> Path:
    """Return the n-gram table that CrypTool 2 ships for the language of ``corpus``."""
    return roots.corpus_file(f"{_CT2_DIR}/{corpus}-{order}gram-nocs.gz")
