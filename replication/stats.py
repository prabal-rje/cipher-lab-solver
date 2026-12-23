"""Statistics of the graded archives, from the gold alone.

Table B2 prints the structure of each archive, and Table 2 the score of its true key.
Every number comes from the gold key, the shared gold weights and the gold runs, so it
is the same for every solver and costs no compute.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Sequence

from attrs import frozen

from benchmarks.paper_suite.spec import Archive
from replication.grading.gold import GoldArchive, GoldRun

__all__ = ["ArchiveStats", "archive_stats"]

_LONGEST_READING = 4  # letters per element, as in the EM arms


@frozen
class ArchiveStats:
    """Table B2 values and the true-key score of one archive.

    ``widths`` is empty on a segmented archive: its boundaries are given.
    ``reading_widths`` is ``(shortest, longest)`` over the key readings.
    ``true_key`` is the character accuracy (%) of the true key on the true boundaries,
    with readings of up to four letters. A longer reading stays blank.
    """

    archive: Archive
    entries: int
    graded_glyphs: int
    widths: tuple[int, ...]
    reading_widths: tuple[int, int]
    homophones_mean: float
    homophones_max: int
    observations: tuple[int, float, int]
    nulls: int
    breaks: int
    unvalued_spans: int
    true_key: float


def _break_codes(gold: GoldArchive) -> frozenset[str]:
    return frozenset(e.code for run in gold.runs for e in run.elements if e.kind == "break")


def _homophones(gold: GoldArchive) -> Counter[str]:
    letters: Counter[str] = Counter()
    for readings in gold.key.values():
        letters.update({reading for reading in readings if len(reading) == 1})
    return letters


def _true_key_accuracy(runs: Sequence[GoldRun]) -> float:
    # Each blank reading only deletes its letters, so the score is the share of the rest.
    lengths = [len(e.text) for run in runs for e in run.elements]
    read = sum(n for n in lengths if n <= _LONGEST_READING)
    return 100.0 * read / max(1, sum(lengths))


def archive_stats(gold: GoldArchive) -> ArchiveStats:
    """Return the Table B2 values and the true-key score of one archive.

    Example:
        >>> from replication.grading.gold import GoldElement, GoldRun
        >>> elements = (GoldElement(0, 1, "1", "a", "letter"),
        ...             GoldElement(1, 3, "23", "a", "letter"),
        ...             GoldElement(3, 4, "6", "", "break"))
        >>> key = {"1": ("a",), "23": ("a", "e"), "45": ("che",), "6": ()}
        >>> gold = GoldArchive(Archive.LABBE, "fit", "fr", key, {"1": 1, "23": 1, "6": 1},
        ...                    (GoldRun("1236", elements, "aa"),), {})
        >>> stats = archive_stats(gold)
        >>> stats.widths, stats.reading_widths, stats.homophones_mean, stats.homophones_max
        ((1, 2), (1, 3), 1.5, 2)
        >>> stats.observations, stats.nulls, stats.breaks
        ((0, 1.0, 1), 0, 1)
        >>> from attrs import evolve
        >>> words = (GoldElement(4, 6, "77", "primo", "word"),
        ...          GoldElement(6, 8, "78", "casa", "word"))
        >>> run = GoldRun("12367778", elements + words, "aaprimocasa")
        >>> round(archive_stats(evolve(gold, runs=(run,))).true_key, 1)  # reads "aacasa"
        54.5
    """
    readings = [len(r) for values in gold.key.values() for r in values]
    letters = _homophones(gold)
    counts = [gold.weights.get(code, 0) for code in gold.key]
    breaks = _break_codes(gold)
    return ArchiveStats(
        archive=gold.archive,
        entries=len(gold.key),
        graded_glyphs=sum(
            len(run.glyphs.split() if gold.segmented else run.glyphs) for run in gold.runs
        ),
        widths=() if gold.segmented else tuple(sorted({len(code) for code in gold.key})),
        reading_widths=(min(readings), max(readings)) if readings else (0, 0),
        homophones_mean=statistics.fmean(letters.values()) if letters else 0.0,
        homophones_max=max(letters.values(), default=0),
        observations=(min(counts), float(statistics.median(counts)), max(counts))
        if counts
        else (0, 0.0, 0),
        nulls=sum(1 for code, values in gold.key.items() if not values and code not in breaks),
        breaks=len(breaks),
        unvalued_spans=sum(len(run.unvalued()) for run in gold.runs),
        true_key=_true_key_accuracy(gold.runs),
    )
