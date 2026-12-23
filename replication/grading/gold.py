"""Canonical gold of the ten graded archives, placed on the runs that the solvers see.

File map:

- Records: ``GoldElement``, ``GoldRun`` and ``GoldArchive``.
- Contract: ``ArchiveContract`` and ``load_contract`` (``contract.toml``).
- Placement: ``place`` puts gold tokens on the loader runs.
- Builders by archive, in Table B2 order, and ``load_gold``.

Offsets are glyph offsets in a run (token offsets on a segmented archive). A gold element
of kind ``unvalued`` has no reading: the grader removes it and every predicted element
that starts inside it.
"""

from __future__ import annotations

import tomllib
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from difflib import SequenceMatcher
from pathlib import Path

from attrs import evolve, field, frozen

from benchmarks.paper_suite.data.archives import load_archive
from benchmarks.paper_suite.data.paths import DataRoots
from benchmarks.paper_suite.spec import SEGMENTED, Archive
from benchmarks.paper_suite.store import as_record, int_field, lines_field, text_field
from replication.grading.sources import (
    Key,
    Kind,
    Unit,
    acciaiuoli_units,
    bagno_units,
    borg_tokens,
    ceva_units,
    copiale_tokens,
    corrected,
    farnese_units,
    kauderbach_units,
    labbe_codes,
    normalize,
    nunzio_units,
    zodiac_tokens,
)

__all__ = [
    "CONTRACT",
    "GRADED",
    "ArchiveContract",
    "GoldArchive",
    "GoldElement",
    "GoldRun",
    "load_contract",
    "load_gold",
    "place",
    "shifted",
]

CONTRACT = Path(__file__).with_name("contract.toml")


@frozen
class GoldElement:
    """One gold element on a run: offsets, code, normalized reading and kind.

    ``exact`` is false when the gold glyphs differ from the run glyphs at this place.
    """

    start: int
    end: int
    code: str
    text: str
    kind: Kind
    exact: bool = True


@frozen
class GoldRun:
    """A graded run with its gold elements and its normalized gold reading."""

    glyphs: str
    elements: tuple[GoldElement, ...]
    text: str

    def unvalued(self) -> tuple[tuple[int, int], ...]:
        """Return the spans without a reading.

        Example:
            >>> GoldRun("123", (GoldElement(0, 2, "12", "", "unvalued"),), "").unvalued()
            ((0, 2),)
        """
        return tuple((e.start, e.end) for e in self.elements if e.kind == "unvalued")


@frozen
class GoldArchive:
    """Gold of one archive: key, shared occurrence weights and the graded runs."""

    archive: Archive
    split: str
    language: str
    key: Mapping[str, tuple[str, ...]]
    weights: Mapping[str, int]
    runs: tuple[GoldRun, ...]
    report: Mapping[str, float]

    @property
    def segmented(self) -> bool:
        """Whether runs are space-separated tokens."""
        return self.archive in SEGMENTED


@frozen
class ArchiveContract:
    """One archive of ``contract.toml``; ``corrected`` maps a code to its corrected value."""

    archive: Archive
    index: int
    split: str
    language: str
    regular: int
    graded_glyphs: int
    records: tuple[str, ...] = ()
    sections: tuple[str, ...] = ()
    page_order: tuple[str, ...] = ()
    rejected: tuple[str, ...] = ()
    nulls: tuple[str, ...] = ()
    corrected: Mapping[str, str] = field(factory=dict[str, str])


def _optional_lines(record: Mapping[str, object], key: str) -> tuple[str, ...]:
    return lines_field(record, key) if key in record else ()


def load_contract(path: Path = CONTRACT) -> dict[Archive, ArchiveContract]:
    """Read the gold contract.

    Example:
        >>> terms = load_contract()
        >>> terms[Archive.CEVA].regular, terms[Archive.LABBE].split, len(terms)
        (71, 'fit', 11)
    """
    tables = as_record(as_record(tomllib.loads(path.read_text("utf-8")))["archives"])
    out: dict[Archive, ArchiveContract] = {}
    for name, raw in tables.items():
        record = as_record(raw)
        values = as_record(record.get("corrected", {}))
        out[Archive(name)] = ArchiveContract(
            archive=Archive(name),
            index=int_field(record, "index"),
            split=text_field(record, "split"),
            language=text_field(record, "language"),
            regular=int_field(record, "regular"),
            graded_glyphs=int_field(record, "graded_glyphs"),
            records=_optional_lines(record, "records"),
            sections=_optional_lines(record, "sections"),
            page_order=_optional_lines(record, "page_order"),
            rejected=_optional_lines(record, "rejected"),
            nulls=_optional_lines(record, "nulls"),
            corrected={code: text_field(values, code) for code in values},
        )
    return out


GRADED: tuple[Archive, ...] = (
    Archive.CEVA,
    Archive.NUNZIO,
    Archive.FARNESE,
    Archive.ACCIAIUOLI,
    Archive.BAGNO,
    Archive.LABBE,
    Archive.KAUDERBACH,
    Archive.ZODIAC,
    Archive.BORG,
    Archive.COPIALE,
)

# === Placement ===


def _maps(stream: str, target: str) -> tuple[list[int], list[int], list[bool]]:
    """Map gold glyph boundaries to run offsets: as a token start, as a token end."""
    if stream == target:
        bounds = list(range(len(stream) + 1))
        return bounds, bounds, [True] * len(stream)
    start_at = [0] * (len(stream) + 1)
    end_at = [0] * (len(stream) + 1)
    exact = [False] * len(stream)
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, stream, target, autojunk=False).get_opcodes():
        for k in range(i1, i2 + 1):
            pos = j1 + round((k - i1) * (j2 - j1) / (i2 - i1)) if i2 > i1 else j1
            start_at[k] = pos if k < i2 else start_at[k]
            end_at[k] = pos if k > i1 else end_at[k]
        exact[i1:i2] = [tag == "equal"] * (i2 - i1)
    return start_at, end_at, exact


def _filled(
    glyphs: str, elements: Sequence[GoldElement], nulls: frozenset[str]
) -> tuple[GoldElement, ...]:
    covered = [False] * len(glyphs)
    for e in elements:
        covered[e.start : e.end] = [True] * (e.end - e.start)
    out = list(elements)
    gap: int | None = None
    for i in range(len(glyphs) + 1):
        hole = i < len(glyphs) and not covered[i] and glyphs[i] not in nulls
        if gap is not None and not hole:
            out.append(GoldElement(gap, i, glyphs[gap:i], "", "unvalued", exact=False))
            gap = None
        if hole and gap is None:
            gap = i
        if i < len(glyphs) and not covered[i] and glyphs[i] in nulls:
            out.append(GoldElement(i, i + 1, glyphs[i], "", "null", exact=False))
    return tuple(sorted(out, key=lambda e: e.start))


def _run(glyphs: str, elements: Sequence[GoldElement], nulls: frozenset[str]) -> GoldRun:
    full = _filled(glyphs, elements, nulls)
    return GoldRun(glyphs, full, "".join(e.text for e in full))


def place(
    units: Sequence[Unit], language: str, nulls: frozenset[str] = frozenset()
) -> tuple[tuple[GoldRun, ...], Counter[str]]:
    """Place each unit's gold tokens on its graded runs; uncovered glyphs become unvalued.

    Example:
        >>> from replication.grading.sources import GoldToken
        >>> unit = Unit((GoldToken("12", "12", "A", "letter"),), ("312",), (True,))
        >>> runs, report = place([unit], "it")
        >>> [(e.start, e.end, e.code, e.kind) for e in runs[0].elements], runs[0].text
        ([(0, 1, '3', 'unvalued'), (1, 3, '12', 'letter')], 'a')
    """
    runs: list[GoldRun] = []
    report: Counter[str] = Counter()
    for unit in units:
        stream = "".join(t.glyphs for t in unit.tokens)
        start_at, end_at, exact = _maps(stream, "".join(unit.segments))
        starts = [0]
        for segment in unit.segments:
            starts.append(starts[-1] + len(segment))
        placed: list[list[GoldElement]] = [[] for _ in unit.segments]
        pos = 0
        for token in unit.tokens:
            a, b = start_at[pos], end_at[pos + len(token.glyphs)]
            ok = all(exact[pos : pos + len(token.glyphs)])
            pos += len(token.glyphs)
            s = min(bisect_right(starts, a) - 1, len(unit.segments) - 1)
            end = min(b, starts[s + 1])
            if not token.glyphs or end <= a:
                report["dropped"] += bool(token.glyphs)
                continue
            report["inexact"] += not ok
            text = normalize(token.text, language)
            placed[s].append(
                GoldElement(a - starts[s], end - starts[s], token.code, text, token.kind, ok)
            )
        for segment, graded, elements in zip(unit.segments, unit.graded, placed, strict=True):
            report["tokens"] += len(elements) if graded else 0
            runs.extend([_run(segment, elements, nulls)] if graded else [])
    return tuple(runs), report


# === Builders ===

type _Built = tuple[Key, tuple[GoldRun, ...], Mapping[str, int] | None, Counter[str]]
type _Builder = Callable[[DataRoots, ArchiveContract, tuple[str, ...]], _Built]


def _ceva(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    key, units, costs = ceva_units(roots)
    runs, report = place(units, terms.language)
    report["parse_cost"] = round(sum(costs.values()))
    return key, runs, None, report


def _nunzio(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    key, units = nunzio_units(roots, dict(zip(terms.records, terms.sections, strict=True)))
    key, units = corrected(key, units, terms.corrected)
    runs, report = place(units, terms.language)
    return key, runs, None, report


def _acciaiuoli(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    key, units = acciaiuoli_units(roots, dict(zip(terms.records, terms.sections, strict=True)))
    key, units = corrected(key, units, terms.corrected)
    runs, report = place(units, terms.language)
    return key, runs, None, report


def _farnese(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    key, units = farnese_units(roots, graded)
    runs, report = place(units, terms.language)
    return key, runs, None, report


def _bagno(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    key, units = bagno_units(roots, graded, terms.page_order)
    runs, report = place(units, terms.language)
    return key, runs, None, report


def _labbe(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    key, placed, drafts = labbe_codes(roots)
    runs: list[GoldRun] = []
    for block, draft in drafts.items():
        offset = 0
        for part in draft.split("[?]"):
            elements = [
                GoldElement(
                    at - offset,
                    at - offset + len(code),
                    code,
                    "".join(key[code][:1]),
                    "letter" if key[code] else "break",
                )
                for code, at in placed.get(block, [])
                if offset <= at < offset + len(part)
            ]
            runs.append(_run(part, elements, frozenset()))
            offset += len(part) + 3
    weights = Counter(code for codes in placed.values() for code, _ in codes)
    return key, tuple(runs), dict(weights), Counter(tokens=weights.total())


def _kauderbach(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    records = tuple(int(r) for r in terms.records)
    key, units, weights = kauderbach_units(
        roots, graded, records, frozenset(terms.rejected), terms.nulls
    )
    runs, report = place(units, terms.language, frozenset(terms.nulls))
    return key, runs, weights, report


def _token_runs(
    passages: Sequence[str], key: Key, kinds: Mapping[str, str], texts: Sequence[str]
) -> tuple[GoldRun, ...]:
    runs: list[GoldRun] = []
    for passage, text in zip(passages, texts, strict=True):
        elements = tuple(
            GoldElement(i, i + 1, tok, "".join(key.get(tok, ())[:1]), _kind(kinds.get(tok, "")))
            for i, tok in enumerate(passage.split())
        )
        runs.append(GoldRun(passage, elements, text))
    return tuple(runs)


def _kind(name: str) -> Kind:
    match name:
        case "letter" | "null" | "break" | "word" | "punct":
            return name
        case _:
            return "unvalued"


def _zodiac(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    key, plain = zodiac_tokens(roots)
    tokens = graded[0].split()
    if len(tokens) != len(plain):
        raise ValueError("Zodiac plaintext and ciphertext differ in length")
    elements = tuple(GoldElement(i, i + 1, tok, plain[i], "letter") for i, tok in enumerate(tokens))
    run = GoldRun(graded[0], elements, normalize("".join(plain), terms.language))
    return key, (run,), None, Counter(tokens=len(tokens))


_BORG_FOLIOS = tuple(
    f"{n:04d}{side}" for n in range(2, 40) for side in "rv" if f"{n:04d}{side}" != "0007v"
)


def _borg(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    key, kinds, texts = borg_tokens(roots, _BORG_FOLIOS[50:75])
    runs = _token_runs(graded, key, kinds, texts)
    return key, runs, None, Counter(tokens=sum(len(r.elements) for r in runs))


def _copiale(roots: DataRoots, terms: ArchiveContract, graded: tuple[str, ...]) -> _Built:
    key, kinds, texts = copiale_tokens(roots)
    runs = _token_runs(graded, key, kinds, texts)
    return key, runs, None, Counter(tokens=sum(len(r.elements) for r in runs))


_BUILDERS: dict[Archive, _Builder] = {
    Archive.CEVA: _ceva,
    Archive.NUNZIO: _nunzio,
    Archive.FARNESE: _farnese,
    Archive.ACCIAIUOLI: _acciaiuoli,
    Archive.BAGNO: _bagno,
    Archive.LABBE: _labbe,
    Archive.KAUDERBACH: _kauderbach,
    Archive.ZODIAC: _zodiac,
    Archive.BORG: _borg,
    Archive.COPIALE: _copiale,
}


def _counted(key: Mapping[str, tuple[str, ...]], runs: Sequence[GoldRun]) -> dict[str, int]:
    counts = Counter(e.code for run in runs for e in run.elements)
    return {code: counts[code] for code in key}


def load_gold(
    archive: Archive, roots: DataRoots, terms: ArchiveContract | None = None
) -> GoldArchive:
    """Load the gold of one graded archive and check it against the contract.

    Raises:
        ValueError: The key size, the graded glyphs or the runs differ from the contract.
    """
    terms = terms if terms is not None else load_contract()[archive]
    text = load_archive(archive, roots)
    graded = text.fit if terms.split == "fit" else text.heldout
    key, runs, weights, report = _BUILDERS[archive](roots, terms, graded)
    if tuple(run.glyphs for run in runs) != graded:
        raise ValueError(f"{archive}: gold runs differ from the loader runs")
    glyphs = text.glyphs(graded)
    if (len(key), glyphs) != (terms.regular, terms.graded_glyphs):
        raise ValueError(
            f"{archive}: {len(key)} key entries and {glyphs} graded glyphs; "
            f"the contract says {terms.regular} and {terms.graded_glyphs}"
        )
    shared = dict(weights) if weights is not None else _counted(key, runs)
    return GoldArchive(archive, terms.split, terms.language, key, shared, runs, dict(report))


def shifted(
    runs: Sequence[GoldRun],
    glyphs: Sequence[str],
    offsets: Sequence[Sequence[int]],
    *,
    segmented: bool = False,
) -> tuple[GoldRun, ...]:
    """Move gold elements onto corrupted runs; each run keeps its clean gold reading.

    ``offsets[k]`` is the corrupted length after ``k`` clean glyphs (``corrupt_offsets``).
    An element whose glyphs were all deleted drops.

    Example:
        >>> pair = (GoldElement(0, 1, "1", "a", "letter"), GoldElement(1, 2, "2", "b", "letter"))
        >>> run = GoldRun("12", pair, "ab")
        >>> moved = shifted([run], ["912"], [(0, 2, 3)])[0]
        >>> [(e.start, e.end) for e in moved.elements], moved.text
        ([(0, 2), (2, 3)], 'ab')
    """
    out: list[GoldRun] = []
    for run, noisy, offset in zip(runs, glyphs, offsets, strict=True):
        if offset[-1] != len(noisy.split() if segmented else noisy):
            raise ValueError("offsets and corrupted run differ in length")
        moved = tuple(
            evolve(e, start=offset[e.start], end=offset[e.end])
            for e in run.elements
            if offset[e.end] > offset[e.start]
        )
        out.append(GoldRun(noisy, moved, run.text))
    return tuple(out)
