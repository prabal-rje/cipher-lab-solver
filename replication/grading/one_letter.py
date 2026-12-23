"""The best key of one letter per segment, chosen with the gold.

Some solvers read a segmented text with one letter for each segment type and no nulls.
``one_letter_accuracy`` searches for the best key of that kind on one cut:

- Each segment type starts with the gold letter that covers most of its glyphs.
- One entry changes at a time, to any letter, while the edit distance falls.

The search can miss the best key, so its score is a lower bound.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import accumulate, pairwise, product

from replication.grading.gold import GoldRun
from replication.grading.metrics import (
    UNREAD,
    Runs,
    SpanRow,
    char_accuracy,
    kept_rows,
    levenshtein,
    to_runs,
)

__all__ = ["one_letter_accuracy"]

type _Line = tuple[tuple[str, ...], str]  # the segments of one run, and its gold text

_FIRST = "e"  # the first letter of a segment type that covers no gold letter


def _segments(line: str) -> list[SpanRow]:
    tokens = line.split()
    spans = pairwise(accumulate(map(len, tokens), initial=0))
    return [(a, b, token, None, "unread") for token, (a, b) in zip(tokens, spans, strict=True)]


def _first_key(gold: Sequence[GoldRun], rows: Runs, vocabulary: frozenset[str]) -> dict[str, str]:
    covered: dict[str, Counter[str]] = {}
    for run, line in zip(gold, rows, strict=True):
        texts = [""] * len(run.glyphs)
        for element in run.elements:
            texts[element.start : element.end] = [element.text] * (element.end - element.start)
        for start, end, token, _, _ in line:
            if token in vocabulary:
                covered.setdefault(token, Counter()).update("".join(texts[start:end]))
    ranked = sorted(covered.items(), key=lambda item: -item[1].total())
    return {
        token: max(counts, key=lambda letter: counts[letter], default=_FIRST)
        for token, counts in ranked
    }


def _climb(
    first: Mapping[str, str], lines: Sequence[_Line], letters: Sequence[str]
) -> dict[str, str]:
    key = dict(first)

    def edits(line: _Line) -> int:
        segments, text = line
        return levenshtein("".join([key.get(segment, UNREAD) for segment in segments]), text)

    where = {token: [i for i, line in enumerate(lines) if token in line[0]] for token in key}
    best = [edits(line) for line in lines]
    improved = True
    while improved:
        improved = False
        for token, letter in product(key, letters):
            before, key[token] = key[token], letter
            found = {i: edits(lines[i]) for i in where[token]}
            if sum(found.values()) < sum(best[i] for i in found):
                improved = True
                best = [found.get(i, value) for i, value in enumerate(best)]
            else:
                key[token] = before
    return key


def one_letter_accuracy(
    gold: Sequence[GoldRun], lines: Sequence[str], vocabulary: frozenset[str], language: str
) -> float:
    """Return the character accuracy (%) of the best one-letter key found on one cut.

    ``lines`` is the cut text of the graded runs. ``vocabulary`` holds the segment types
    of the fitting text; any other type stays unread, as for every solver.

    Example:
        >>> from replication.grading.gold import GoldElement
        >>> pair = (GoldElement(0, 2, "12", "a", "letter"), GoldElement(2, 4, "34", "qu", "letter"))
        >>> run = GoldRun("1234", pair, "aqu")
        >>> round(one_letter_accuracy([run], ["12 34"], frozenset({"12", "34"}), "it"), 1)
        66.7
    """
    cut = [_segments(line) for line in lines]
    rows = to_runs(lines, cut, [run.glyphs for run in gold], segmented=False)
    kept = tuple(kept_rows(run, line) for run, line in zip(gold, rows, strict=True))
    texts = [
        (tuple(row[2] for row in line), run.text) for run, line in zip(gold, kept, strict=True)
    ]
    letters = sorted({letter for run in gold for letter in run.text})
    key = _climb(_first_key(gold, kept, vocabulary), texts, letters)
    read = tuple(
        tuple(
            (a, b, token, key.get(token), "letter" if token in key else "unread")
            for a, b, token, _, _ in line
        )
        for line in rows
    )
    return char_accuracy(gold, read, language).accuracy
