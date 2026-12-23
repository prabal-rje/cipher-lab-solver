"""Artificial copies of the unsegmented ciphers, for every solver of Table 2.

Usage: ``python -m replication.diagnostics.artificial_ciphers make --run-dir R --data-root D``,
then ``run --run-dir R --data-root D --max-usd USD [--execute]`` and ``table --run-dir R``.

- Each of the seven unsegmented ciphers gets two copies. A copy ends where its typical key
  entry occurs as often as in the original.
- The texts are passages of Sanudo's diaries, of reports of Venetian ambassadors and of
  Voltaire's letters. Random numbers choose the passages.
- The key is random. The glyphs of the original change places, so that its system of numbers
  stays. Readings change places when their codes have the same length and similar use.
- A copy uses nulls, word breaks, whole-word codes and each homophone as often as its
  original. Its lines have the same average length.
- As in the originals, a word takes the longest readings that fit, nulls and word breaks
  stand between words, and frequent words are more likely to have a code of their own.
  Kauderbach also has nulls inside codes, and so do its copies.
- 2% of the glyphs are errors, about as many as in the originals.
- ``make`` reads neither the reference text nor a language model. It writes
  ``R/ciphers.json`` once, before the first run, and prints the sizes of the originals and
  their copies side by side.
- ``run`` gives every solver the text, the cuts, the orders and the settings of the main
  runs, with one run per cell. Without ``--execute`` it only prints the price.
- ``table`` grades the outputs like the main runs. Each solver that needs a cut gets its
  best cut and order for each cipher. It writes ``R/graded.json`` and
  ``R/table-artificial.tex``.

It stands alone: no other table, figure or check reads these ciphers.

File map:

- Texts: ``Source``, ``SOURCES``, ``read_words``, ``read_works`` and ``choose_passage``.
- Originals: ``Model``, ``measure`` and ``originals``.
- Copies: ``new_key``, ``line_of``, ``encipher``, ``copy_of``, ``readings`` and
  ``with_errors``.
- Ciphers: ``Cipher``, ``median_uses``, ``start_of``, ``make``, ``to_json`` and
  ``read_ciphers``.
- Runs: ``cut_text``, ``cipher_jobs``, ``cipher_requests``, ``Limits`` and ``build_run``.
- Results: ``grade``, ``solver_ranges``, ``solver_scores`` and ``table``.
- Command: ``main``.
"""

from __future__ import annotations

import argparse
import fnmatch
import random
import re
import statistics
import sys
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Container, Iterable, Iterator, Mapping, Sequence
from itertools import batched, groupby, product
from pathlib import Path
from typing import Final

from attrs import evolve, frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.archives import CipherText, load_archive
from benchmarks.paper_suite.data.corpora import load_corpus
from benchmarks.paper_suite.data.cuts import ctts_capacity, fit_cutter, token_types
from benchmarks.paper_suite.data.noise import corrupt, corrupt_offsets, symbols_of
from benchmarks.paper_suite.data.paths import DataRoots, MissingSourceError, resolve_roots
from benchmarks.paper_suite.data.text import Lines, Works, ascii_words, fold_uv_ij, pieces
from benchmarks.paper_suite.matrix import (
    CT2_ORDERS,
    CTTS_ORDERS,
    FIXED_CUTS,
    SEEDS,
    em_job,
    sa_job,
)
from benchmarks.paper_suite.modal_app import billing, launch
from benchmarks.paper_suite.modal_app.billing import Ledger
from benchmarks.paper_suite.prepare import fitting_request
from benchmarks.paper_suite.spec import (
    HOME_CORPUS,
    SMALL_CUT,
    UNSEGMENTED,
    Archive,
    Block,
    Corpus,
    Cut,
    EmJob,
    SaJob,
    Solver,
)
from replication.grading.gold import (
    GoldArchive,
    GoldElement,
    GoldRun,
    load_contract,
    load_gold,
    shifted,
)
from replication.grading.rows import Graded, job_row
from replication.grading.select import select_winners
from replication.grading.sources import Kind
from replication.stats import archive_stats
from replication.tables import NAMES, percent, permutation_p

__all__ = [
    "COPIES",
    "ENOUGH",
    "ERRORS",
    "REAL_USES",
    "SEED",
    "SIGN_DIGITS",
    "SOLVERS",
    "SOURCES",
    "Cipher",
    "Limits",
    "Model",
    "Source",
    "build_run",
    "choose_passage",
    "cipher_jobs",
    "cipher_requests",
    "ciphers_path",
    "copy_of",
    "cut_text",
    "encipher",
    "grade",
    "line_of",
    "main",
    "make",
    "measure",
    "median_uses",
    "new_key",
    "originals",
    "read_ciphers",
    "read_words",
    "read_works",
    "readings",
    "solver_ranges",
    "solver_scores",
    "start_of",
    "table",
    "to_json",
    "with_errors",
]

SEED: Final = 20261223

type Job = EmJob | SaJob
type Request = tuple[Job, Mapping[str, object]]
type Code = tuple[str, str, str, Kind]  # the glyphs, the code, its reading and its kind
type Original = tuple[GoldArchive, Lines]  # the true key and readings, and the fitting text
type Place = tuple[int, range]
type Range = tuple[float, float, float]  # the lowest, the median and the highest value
type Row = Mapping[str, object]

# === Texts ===


@frozen
class Source:
    """A text source: its name in the table, its language, its folder and its common words.

    ``joined`` puts all files together. ``skip`` leaves out the first files.
    """

    title: str
    corpus: Corpus
    folder: str
    common: Lines
    joined: bool = False
    skip: int = 0


def _split(text: str) -> Lines:
    return tuple(text.split())


_ITALIAN: Final = _split("di la che e et il el in a per le li con lo se non da al del de si")
_FRENCH: Final = _split(
    "de la le et que les uous ie a est il en un ne des pas qui l d ce pour du se on"
)
SOURCES: Final[Mapping[str, Source]] = {
    # The ablation with Venetian text uses the first volume, so these ciphers skip it.
    "sanudo": Source("Sanudo", Corpus.IT, "corpus-sanudo-diarii-20261110/raw", _ITALIAN, skip=1),
    "reports": Source("Reports", Corpus.IT, "reports-venetian-wikisource-20261223", _ITALIAN),
    "voltaire": Source(
        "Voltaire", Corpus.FR, "letters-voltaire-1757-wikisource-20261223", _FRENCH, joined=True
    ),
}
_SPLIT_WORD: Final = re.compile(r"[-¬]\s*\n\s*")
_PAGE_HEADER: Final = re.compile(r"\bTom\.")  # as in "I Diarii di M. Sanuto. Tom. XLII."
_WINDOW: Final = 100
_PROSE_SHARE: Final = 0.2
_DRAWS: Final = 10_000


def _is_text(line: str) -> bool:
    """Return whether most letters of a line are small; titles and page headers fail."""
    letters = [char for char in line if char.isalpha()]
    small = sum(char.islower() for char in letters)
    title = line.startswith("#") or _PAGE_HEADER.search(line)
    return not title and 2 * small > len(letters)


def read_words(path: Path) -> Lines:
    """Read the words of a text file without its titles and page headers.

    A word that a line end splits becomes one word again.
    """
    lines = filter(_is_text, path.read_text(encoding="utf-8", errors="replace").splitlines())
    return fold_uv_ij(ascii_words(_SPLIT_WORD.sub("", "\n".join(lines))))


def read_works(source: Source, roots: DataRoots) -> Works:
    """Read the texts of a source, without the files that it skips."""
    folder = roots.corpus_file(source.folder)
    files = sorted(folder.glob("*.txt"))[source.skip :]
    if not files:
        raise MissingSourceError(f"no text files in {folder}")
    works = tuple(map(read_words, files))
    return (tuple(word for work in works for word in work),) if source.joined else works


def _is_prose(words: Lines, common: Lines) -> bool:
    """Return whether every stretch of 100 words holds enough common words of the language.

    Lists of names and texts in another language fail.
    """
    parts = (words[i : i + _WINDOW] for i in range(0, len(words), _WINDOW))
    return all(sum(w in common for w in part) >= _PROSE_SHARE * len(part) for part in parts)


def choose_passage(
    works: Works, count: int, common: Lines, taken: list[Place], rng: random.Random
) -> Lines:
    """Return a random passage of ``count`` words and add its place to ``taken``.

    A passage never overlaps a place in ``taken``, and it is prose in the language of
    ``common``.

    Raises:
        ValueError: No draw gives a free passage.

    Example:
        >>> taken: list[Place] = [(0, range(0, 4))]
        >>> work = ("no", "no", "no", "no", "di", "roma")
        >>> choose_passage((work,), 2, ("di",), taken, random.Random(0)), taken[1]
        (('di', 'roma'), (0, range(4, 6)))
    """
    for _ in range(_DRAWS):
        index = rng.randrange(len(works))
        start = rng.randrange(max(1, len(works[index]) - count + 1))
        words, place = works[index][start : start + count], range(start, start + count)
        used = any(i == index and p.start < place.stop and place.start < p.stop for i, p in taken)
        if len(words) == count and not used and _is_prose(words, common):
            taken.append((index, place))
            return words
    raise ValueError(f"no free passage of {count} words")


# === Originals ===

# The digits of the whole-word codes (Table B2). Some of these codes have no known reading.
SIGN_DIGITS: Final[Mapping[Archive, int]] = {
    Archive.CEVA: 3,
    Archive.NUNZIO: 4,
    Archive.ACCIAIUOLI: 4,
    Archive.BAGNO: 4,
}
# The median observations per key entry of the real ciphers: Table B2 of the paper.
REAL_USES: Final[Mapping[Archive, float]] = {
    Archive.CEVA: 82,
    Archive.NUNZIO: 41.5,
    Archive.FARNESE: 124,
    Archive.ACCIAIUOLI: 22,
    Archive.BAGNO: 15,
    Archive.LABBE: 15.5,
    Archive.KAUDERBACH: 38,
}

type Uses = tuple[tuple[str, int], ...]  # codes, each with its uses


@frozen
class Model:
    """What a copy takes from its original.

    - ``letters``: each code for one to four letters, with its reading and its uses.
    - ``nulls`` and ``breaks``: the nulls and the codes for word breaks, with their uses.
    - ``signs``: the numbers of the whole-word codes.
    - ``null_rate``, ``break_rate`` and ``sign_rate``: the nulls, the word breaks and the
      whole-word codes of the text, for each code with a reading.
    - ``inside_rate``: the share of the longer codes that have a null inside.
    - ``uses``: how often the typical key entry occurs in the text: the median.
    - ``glyphs`` and ``line``: the length of the text and the average length of its lines.
    """

    letters: tuple[tuple[str, str, int], ...]
    nulls: Uses
    breaks: Uses
    signs: Lines
    null_rate: float
    break_rate: float
    sign_rate: float
    inside_rate: float
    uses: float
    glyphs: int
    line: int


def _is_sign(element: GoldElement, original: Archive) -> bool:
    """Return whether an element is a whole-word code, with or without a known reading."""
    width = element.end - element.start
    return element.kind in ("word", "unvalued") and width == SIGN_DIGITS.get(original)


def _rate(kinds: Counter[str], kind: Kind) -> float:
    return kinds[kind] / (kinds["letter"] + kinds["word"])


def _null_inside(glyphs: str, code: str, nulls: Container[str]) -> bool:
    """Return whether ``glyphs`` are ``code`` with a one-glyph null inside."""
    places = range(1, len(glyphs) - 1)
    return any(glyphs[i] in nulls and glyphs[:i] + glyphs[i + 1 :] == code for i in places)


def measure(gold: GoldArchive, lines: Lines, uses: float) -> Model:
    """Measure an original: its key and habits in ``gold``, and the sizes of its text ``lines``.

    ``uses`` is the median number of uses of a key entry in the whole text.
    """
    signs = {
        run.glyphs[e.start : e.end]
        for run in gold.runs
        for e in run.elements
        if _is_sign(e, gold.archive)
    }
    elements = [e for run in gold.runs for e in run.elements]
    kinds = Counter("word" if _is_sign(e, gold.archive) else e.kind for e in elements)
    breaks = {e.code for e in elements if e.kind == "break"}
    seen = Counter(e.code for e in elements)
    key = [(code, "".join(texts[:1]), max(seen[code], 1)) for code, texts in gold.key.items()]
    nulls = tuple(sorted((c, n) for c, text, n in key if not text and c not in breaks))
    longer = [
        _null_inside(run.glyphs[e.start : e.end], e.code, dict(nulls))
        for run in gold.runs
        for e in run.elements
        if e.kind == "letter" and len(e.code) > 1
    ]
    glyphs = sum(map(len, lines))
    return Model(
        letters=tuple(sorted(entry for entry in key if entry[1])),
        nulls=nulls,
        breaks=tuple((code, seen[code]) for code in sorted(breaks)),
        signs=tuple(sorted(signs)),
        null_rate=_rate(kinds, "null"),
        break_rate=_rate(kinds, "break"),
        sign_rate=_rate(kinds, "word"),
        inside_rate=statistics.fmean(longer),
        uses=uses,
        glyphs=glyphs,
        line=round(glyphs / len(lines)),
    )


def originals(roots: DataRoots) -> dict[Archive, Original]:
    """Load the true key and the fitting text of the seven unsegmented ciphers."""
    contract = load_contract()
    return {
        archive: (load_gold(archive, roots, contract[archive]), load_archive(archive, roots).fit)
        for archive in UNSEGMENTED
    }


# === Copies ===

# Percent of the glyphs. In the originals, the glyphs that fit no key entry point to about 2%.
ERRORS: Final = 2
_SIGN_LETTERS: Final = 4  # the shortest word with a code of its own
_SIMILAR: Final = 8  # this many neighbours in the order of use change readings


def new_key(model: Model, rng: random.Random) -> Model:
    """Return the model with a random key of the same system.

    The glyphs change places in all codes at once. Then the readings change places among
    codes of the same length and similar use; each keeps its uses.

    Example:
        >>> letters = (("1", "e", 9), ("12", "a", 5), ("13", "che", 2))
        >>> model = Model(letters, (("4", 1),), (), (), 0.1, 0.0, 0.0, 0.0, 5, 100, 60)
        >>> key = new_key(model, random.Random(3))
        >>> key.letters, key.nulls
        ((('2', 'e', 9), ('23', 'a', 5), ('21', 'che', 2)), (('4', 1),))
    """
    marks = [code for code, _ in (*model.nulls, *model.breaks)]
    glyphs = sorted(set("".join([*(entry[0] for entry in model.letters), *marks, *model.signs])))
    names = str.maketrans("".join(glyphs), "".join(rng.sample(glyphs, len(glyphs))))
    ranked = sorted(model.letters, key=lambda entry: (len(entry[0]), -entry[2], entry[0]))
    dealt: dict[str, tuple[str, int]] = {}
    for _, same_length in groupby(ranked, key=lambda entry: len(entry[0])):
        for similar in batched(same_length, _SIMILAR):
            others = rng.sample(similar, len(similar))
            for (code, _, _), (_, reading, uses) in zip(similar, others, strict=True):
                dealt[code] = reading, uses
    return evolve(
        model,
        letters=tuple((code.translate(names), *dealt[code]) for code, _, _ in model.letters),
        nulls=tuple((code.translate(names), uses) for code, uses in model.nulls),
        breaks=tuple((code.translate(names), uses) for code, uses in model.breaks),
        signs=tuple(code.translate(names) for code in model.signs),
    )


def _spelled(word: str, known: Container[str]) -> Iterator[str]:
    """Split a word into the longest readings that fit; an unknown letter is left out."""
    at = 0
    while at < len(word):
        fits = (word[at : at + size] for size in (4, 3, 2, 1))
        reading = next((part for part in fits if part in known), "")
        if reading:
            yield reading
        at += len(reading) or 1


def _pick(choices: Iterable[tuple[str, int]], rng: random.Random) -> str:
    """Return a random code; its uses are its weight."""
    codes, uses = zip(*choices, strict=True)
    return rng.choices(codes, uses)[0]


def _written(code: str, key: Model, rng: random.Random) -> str:
    """Return the glyphs of a code; some of the longer codes get a null inside."""
    if len(code) == 1 or rng.random() >= key.inside_rate:
        return code
    one_glyph = [entry for entry in key.nulls if len(entry[0]) == 1]
    return code[:1] + _pick(one_glyph, rng) + code[1:]


def _codes(
    words: Lines, key: Model, signs: Mapping[str, str], rng: random.Random
) -> Iterator[Code]:
    options: defaultdict[str, list[tuple[str, int]]] = defaultdict(list)
    for code, reading, uses in key.letters:
        options[reading].append((code, uses))
    spelled = [(word,) if word in signs else tuple(_spelled(word, options)) for word in words]
    per_word = statistics.fmean(map(len, spelled))
    marks: tuple[tuple[Uses, float, Kind], ...] = (
        (key.nulls, key.null_rate, "null"),
        (key.breaks, key.break_rate, "break"),
    )
    for word, parts in zip(words, spelled, strict=True):
        if word in signs:
            yield signs[word], signs[word], word, "word"
        else:
            for text in parts:
                code = _pick(options[text], rng)
                yield _written(code, key, rng), code, text, "letter"
        for choices, rate, kind in marks:
            if rng.random() < rate * per_word:
                code = _pick(choices, rng)
                yield code, code, "", kind


def line_of(codes: Iterable[Code]) -> GoldRun:
    """Write codes one after the other; return the line with its true elements.

    Example:
        >>> line = line_of([("12", "12", "a", "letter"), ("7", "7", "", "null")])
        >>> line.glyphs, line.text, line.elements[1].start
        ('127', 'a', 2)
    """
    line = ""
    elements: list[GoldElement] = []
    for glyphs, code, text, kind in codes:
        elements.append(GoldElement(len(line), len(line) + len(glyphs), code, text, kind))
        line += glyphs
    return GoldRun(line, tuple(elements), "".join(e.text for e in elements))


def encipher(
    words: Lines, key: Model, signs: Mapping[str, str], rng: random.Random
) -> tuple[GoldRun, ...]:
    """Encipher ``words`` and return the lines, which never cut a code.

    ``signs`` holds the words with a code of their own.

    Example:
        >>> letters = (("1", "a", 1), ("23", "n", 1))
        >>> key = Model(letters, (), (), (), 0.0, 0.0, 0.0, 0.0, 1, 0, line=4)
        >>> lines = encipher(("anna", "anna"), key, {}, random.Random(0))
        >>> [(line.glyphs, line.text) for line in lines]
        [('123', 'an'), ('2311', 'naa'), ('2323', 'nn'), ('1', 'a')]
    """
    lines: list[list[Code]] = [[]]
    width = 0
    for item in _codes(words, key, signs, rng):
        if width + len(item[0]) > key.line:
            lines.append([])
            width = 0
        lines[-1].append(item)
        width += len(item[0])
    return tuple(map(line_of, lines))


def _sign_numbers(signs: Lines, rng: random.Random) -> Lines:
    """Return numbers like the whole-word codes, with the same glyphs in each place."""
    places = [sorted(set(place)) for place in zip(*signs, strict=True)]
    numbers = ["".join(number) for number in product(*places)] if signs else []
    rng.shuffle(numbers)
    return tuple(numbers)


def copy_of(model: Model, words: Lines, seed: str) -> tuple[Model, tuple[GoldRun, ...]]:
    """Encipher ``words`` like the original, without errors; return the new key and the lines.

    The words with a code of their own come from random places of the text, so frequent words
    come first. Their number is the smallest that reaches the rate of the original.
    """
    rng = random.Random(seed)
    key = new_key(model, rng)
    places = [word for word in words if len(word) >= _SIGN_LETTERS]
    rng.shuffle(places)
    signs = tuple(zip(dict.fromkeys(places), _sign_numbers(key.signs, rng), strict=False))

    def attempt(count: int) -> tuple[GoldRun, ...]:
        return encipher(words, key, dict(signs[:count]), random.Random(f"{seed}/text"))

    def sign_rate(count: int) -> float:
        kinds = Counter[str](e.kind for run in attempt(count) for e in run.elements)
        return _rate(kinds, "word")

    return key, attempt(bisect_left(range(len(signs)), model.sign_rate, key=sign_rate))


def readings(key: Model) -> dict[str, str]:
    """Return the reading of each code; a null and a word break have an empty one."""
    marks = {code: "" for code, _ in (*key.nulls, *key.breaks)}
    return {code: reading for code, reading, _ in key.letters} | marks


def with_errors(runs: Sequence[GoldRun], seed: int) -> tuple[GoldRun, ...]:
    """Add errors to ``ERRORS`` percent of the glyphs, with the rule of the error test.

    The true boundaries move with the glyphs. The plaintext stays.
    """
    lines = tuple(run.glyphs for run in runs)
    glyphs = symbols_of(lines, segmented=False)
    offsets = corrupt_offsets(lines, glyphs, ERRORS, seed)
    return shifted(runs, corrupt(lines, glyphs, ERRORS, seed), offsets)


# === Ciphers ===

# The source of each copy.
COPIES: Final[Mapping[Corpus, Lines]] = {
    Corpus.IT: ("sanudo", "reports"),
    Corpus.FR: ("voltaire", "voltaire"),
}
_GLYPHS_PER_WORD: Final = 3  # fewer than any copy needs, so each passage is long enough


@frozen
class Cipher:
    """An artificial cipher: its original, the source of its text, its key and its lines.

    ``seed`` is the seed of the solvers.
    """

    name: str
    source: str
    original: Archive
    key: Mapping[str, str]
    runs: tuple[GoldRun, ...]
    seed: int = SEEDS[0]

    @property
    def lines(self) -> Lines:
        """The ciphertext."""
        return tuple(run.glyphs for run in self.runs)

    @property
    def glyphs(self) -> int:
        """The length of the ciphertext."""
        return sum(map(len, self.lines))

    def gold(self) -> GoldArchive:
        """Return the true key and boundaries in the form of the real ciphers."""
        return GoldArchive(
            self.original,
            "fit",
            str(HOME_CORPUS[self.original]),
            {code: (text,) if text else () for code, text in self.key.items()},
            Counter(e.code for run in self.runs for e in run.elements if e.kind != "word"),
            self.runs,
            {},
        )


def median_uses(cipher: Cipher) -> float:
    """Return how often a key entry occurs in the text: the median, without whole-word codes."""
    return archive_stats(cipher.gold()).observations[1]


def start_of(cipher: Cipher, name: str, uses: float) -> Cipher:
    """Return the start of a cipher, up to the line where the median key entry has ``uses`` uses.

    Raises:
        ValueError: The whole cipher does not reach ``uses``.
    """

    def part(lines: int) -> Cipher:
        return evolve(cipher, name=name, runs=cipher.runs[:lines])

    count = bisect_left(range(len(cipher.runs)), uses, key=lambda n: median_uses(part(n)))
    if median_uses(part(count)) < uses:
        raise ValueError(f"the text of {name} is too short for {uses} uses of a key entry")
    return part(count)


def make(models: Mapping[Archive, Model], roots: DataRoots, seed: int = SEED) -> tuple[Cipher, ...]:
    """Return the two copies of each original."""
    works = {name: read_works(source, roots) for name, source in SOURCES.items()}
    taken: dict[str, list[Place]] = {name: [] for name in SOURCES}
    choices = {name: random.Random(f"{seed}/{name}") for name in SOURCES}
    ciphers: dict[Archive, tuple[Cipher, ...]] = {}
    # The long passages come first, so that they find room.
    for original in sorted(models, key=lambda archive: -models[archive].glyphs):
        model = models[original]
        whole: list[Cipher] = []
        for number, source in enumerate(COPIES[HOME_CORPUS[original]], start=1):
            words = choose_passage(
                works[source],
                model.glyphs // _GLYPHS_PER_WORD,
                SOURCES[source].common,
                taken[source],
                choices[source],
            )
            name = f"{original}-{number}"
            key, clean = copy_of(model, words, f"{seed}/{name}")
            errors = random.Random(f"{seed}/{name}/errors").randrange(2**32)
            runs = with_errors(clean, errors)
            whole.append(Cipher(name, source, original, readings(key), runs))
        ciphers[original] = tuple(start_of(copy, copy.name, model.uses) for copy in whole)
    return tuple(cipher for original in models for cipher in ciphers[original])


def to_json(ciphers: Iterable[Cipher]) -> list[dict[str, object]]:
    """Return the ciphers as JSON records; each element keeps its place, code and reading."""
    return [
        {
            "name": cipher.name,
            "source": cipher.source,
            "original": str(cipher.original),
            "seed": cipher.seed,
            "key": dict(cipher.key),
            "lines": [
                {
                    "glyphs": run.glyphs,
                    "text": run.text,
                    "elements": [[e.start, e.end, e.code, e.text, e.kind] for e in run.elements],
                }
                for run in cipher.runs
            ],
        }
        for cipher in ciphers
    ]


_KINDS: Final[Mapping[object, Kind]] = {
    "letter": "letter",
    "word": "word",
    "null": "null",
    "break": "break",
    "unvalued": "unvalued",
}


def ciphers_path(run_dir: Path) -> Path:
    """Return the path of the ciphers of a run folder."""
    return run_dir / "ciphers.json"


def _element(raw: object) -> GoldElement:
    start, end, code, text, kind = store.as_list(raw)
    if not (isinstance(start, int) and isinstance(end, int)):
        raise ValueError(f"malformed element {raw!r}")
    return GoldElement(start, end, str(code), str(text), _KINDS[kind])


def read_ciphers(run_dir: Path) -> tuple[Cipher, ...]:
    """Read ``ciphers.json``."""
    ciphers: list[Cipher] = []
    for item in store.as_list(store.read_json(ciphers_path(run_dir))):
        record = store.as_record(item)
        key = store.as_record(record["key"])
        runs = tuple(
            GoldRun(
                store.text_field(line, "glyphs"),
                tuple(map(_element, store.as_list(line["elements"]))),
                store.text_field(line, "text"),
            )
            for line in map(store.as_record, store.as_list(record["lines"]))
        )
        ciphers.append(
            Cipher(
                store.text_field(record, "name"),
                store.text_field(record, "source"),
                Archive(store.text_field(record, "original")),
                {code: store.text_field(key, code) for code in key},
                runs,
                store.int_field(record, "seed"),
            )
        )
    return tuple(ciphers)


# === Runs ===

# Seconds of a run: a fixed part and a part for each glyph, from earlier runs of this kind.
_SECONDS: Final[Mapping[Solver, tuple[float, float]]] = {
    Solver.JOINT: (71.0, 0.123),
    Solver.SEG: (77.0, 0.025),
    Solver.PLAIN: (47.0, 0.0076),
    Solver.CT2: (20.0, 0.155),
    Solver.CTTS: (301.0, 0.0),
}


def cut_text(cut: Cut, lines: Lines) -> Lines:
    """Return the lines with the cuts of a fixed segmentation, fitted on the same lines.

    Example:
        >>> cut_text(Cut.PAIRS, ("12345",))
        ('12 34 5',)
    """
    fit = pieces(lines)
    return fit_cutter(cut, fit).apply(fit)


def _cuts(lines: Lines) -> tuple[Cut, ...]:
    """Return the fixed cuts of the main runs; a small cut joins only where it differs."""
    small = [new for cut, new in SMALL_CUT.items() if cut_text(new, lines) != cut_text(cut, lines)]
    return (*FIXED_CUTS, *small)


def cipher_jobs(cipher: Cipher) -> tuple[Job, ...]:
    """Return the jobs of one cipher, with the settings of the main runs and its own seed."""
    cuts, archive, seed = _cuts(cipher.lines), cipher.original, cipher.seed
    jobs: list[Job] = [em_job(Block.MAIN, archive, Solver.JOINT, Cut.HIDDEN, seed=seed)]
    jobs += [
        em_job(Block.MAIN, archive, solver, cut, seed=seed)
        for solver, cut in product((Solver.SEG, Solver.PLAIN), cuts)
    ]
    for solver, orders in ((Solver.CT2, CT2_ORDERS), (Solver.CTTS, CTTS_ORDERS)):
        jobs += [
            sa_job(Block.MAIN, archive, solver, cut, order, seed=seed)
            for cut, order in product(cuts, orders)
        ]
    return tuple(_named(job, cipher) for job in jobs)


def _named(job: Job, cipher: Cipher) -> Job:
    fixed, per_glyph = _SECONDS[job.solver]
    seconds = fixed + per_glyph * cipher.glyphs
    name = job.job_id.replace(f"{Block.MAIN}.{cipher.original}", cipher.name, 1)
    if isinstance(job, EmJob):
        return evolve(job, job_id=name, est_fit_s=seconds, export_starts=False)
    return evolve(job, job_id=name, est_run_s=seconds)


def cipher_requests(cipher: Cipher, works: Works, run_dir: Path) -> list[Request]:
    """Write the inputs of one cipher; return its jobs with their request records.

    CTTS gets no cell with more symbols than it can use, as in the main runs.
    """
    text = CipherText(cipher.original, cipher.lines, (), ())
    capacity = ctts_capacity(works)

    def fits(cut: Cut) -> bool:  # the main runs refit ``unig`` below the capacity
        return cut == Cut.UNIG or token_types(cut_text(cut, cipher.lines)) <= capacity

    requests: list[Request] = []
    for job in cipher_jobs(cipher):
        if job.solver == Solver.CTTS and not fits(job.cut):
            continue
        record = fitting_request(job, text, works, run_dir / cipher.name)
        inputs = store.as_record(record["inputs"])
        paths = {name: f"{cipher.name}/{path}" for name, path in inputs.items()}
        requests.append((job, {**record, "inputs": paths}))
    return requests


@frozen
class Limits:
    """The spend cap and the number of containers."""

    max_usd: float
    gpus: int
    cpus: int


def build_run(run_dir: Path, requests: Iterable[Request], limits: Limits) -> launch.Run:
    """Write the request records and return the run of the jobs without a valid output."""
    records: dict[str, Mapping[str, object]] = {}
    jobs: dict[str, Job] = {}
    for job, record in requests:
        jobs[job.job_id], records[job.job_id] = job, record
        store.write_json(store.request_path(run_dir, job.job_id), record)
    configs = {name: store.as_record(record["config"]) for name, record in records.items()}
    done, _ = store.completed_jobs(run_dir, configs)
    seconds = {
        name: job.est_fit_s if isinstance(job, EmJob) else job.est_run_s
        for name, job in jobs.items()
    }
    todo = (job for name, job in jobs.items() if name not in done)
    return launch.Run(
        run_dir=run_dir,
        todo=tuple(sorted(todo, key=lambda job: -seconds[job.job_id])),
        done=done,
        records=records,
        resources={name: job.resource for name, job in jobs.items()},
        warmups={},
        seconds=seconds,
        p90={name: billing.p90_usd(job, seconds[name]) for name, job in jobs.items()},
        max_usd=limits.max_usd,
        gpu_cap=limits.gpus,
        cpu_cap=limits.cpus,
        max_attempts=2,
    )


# === Results ===

SOLVERS: Final[Mapping[Solver, str]] = {
    Solver.JOINT: "Joint EM",
    Solver.SEG: "Seg.\\ bef.\\ Joint EM",
    Solver.PLAIN: "Plain EM",
    Solver.CT2: "CrypTool~2",
    Solver.CTTS: "CTTS",
}
# The observations of the real cipher with the fewest.
ENOUGH: Final = min(REAL_USES.values())


def grade(run_dir: Path, ciphers: Iterable[Cipher]) -> tuple[list[Row], list[str]]:
    """Grade every finished job; return the rows and the IDs of the jobs without an output."""
    rows: list[Row] = []
    missing: list[str] = []
    for cipher in ciphers:
        graded = Graded(cipher.gold(), CipherText(cipher.original, cipher.lines, (), ()), 0)
        for path in sorted((run_dir / "requests").glob(f"{cipher.name}.*.json")):
            request = store.as_record(store.read_json(path))
            name = store.text_field(request, "job_id")
            output = store.output_path(run_dir, name)
            if not output.exists():
                missing.append(name)
                continue
            row = job_row(run_dir, request, store.as_record(store.read_json(output)), graded)
            rows.append({**row, "archive": cipher.name})
    return rows, missing


def solver_ranges(rows: Sequence[Row], names: Sequence[str]) -> dict[Solver, list[Range | None]]:
    """Return the lowest, the median and the highest accuracy of each solver on each cipher.

    They cover the runs at the best cut and order, which has the highest median. An accuracy
    below zero counts as 0. Both rules are those of the main table.
    """
    joint: defaultdict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["solver"] == Solver.JOINT:
            name = f"{Solver.JOINT}.{row['archive']}"
            joint[name].append(store.float_field(row, "char_accuracy"))
    found = {name: (min(v), statistics.median(v), max(v)) for name, v in joint.items()}
    for name, item in store.as_record(select_winners(rows)["cells"]).items():
        cell = store.as_record(item)
        low, median, high = (store.float_field(cell, key) for key in ("min", "median", "max"))
        found[name] = low, median, high
    known = {n: (max(a, 0.0), max(b, 0.0), max(c, 0.0)) for n, (a, b, c) in found.items()}
    return {solver: [known.get(f"{solver}.{name}") for name in names] for solver in SOLVERS}


def solver_scores(rows: Sequence[Row], names: Sequence[str]) -> dict[Solver, list[float | None]]:
    """Return the median of ``solver_ranges`` for each solver and cipher."""
    return {
        solver: [None if values is None else values[1] for values in ranges]
        for solver, ranges in solver_ranges(rows, names).items()
    }


def _printed(values: Sequence[float | None]) -> list[str]:
    texts = ["--" if value is None else percent(value) for value in values]
    top = percent(max((value for value in values if value is not None), default=0.0))
    return [f"\\textbf{{{text}}}" if text == top else text for text in texts]


def _summary(scores: Mapping[Solver, Sequence[float | None]]) -> list[str]:
    """Return the line of the averages, which take the printed tenths as in the main table."""
    whole = {s: [v for v in values if v is not None] for s, values in scores.items()}
    if any(len(whole[s]) < len(scores[s]) for s in scores):
        return []
    averages = _printed(
        [statistics.fmean(round(v, 1) for v in values) for values in whole.values()]
    )
    return ["\\addlinespace[2pt]", f"\\emph{{Average}} & & & & {' & '.join(averages)} \\\\"]


def _p_values(
    scores: Mapping[Solver, Sequence[float | None]], ciphers: Sequence[Cipher]
) -> list[str]:
    """Return the line of the p-values: joint EM against each solver, as in the main table.

    Two copies share an original, so the test compares the averages of the originals.
    """
    means: dict[Solver, list[float]] = {}
    for solver, values in scores.items():
        groups: defaultdict[Archive, list[float]] = defaultdict(list)
        for cipher, value in zip(ciphers, values, strict=True):
            if value is None:
                return []
            groups[cipher.original].append(round(value, 1))
        means[solver] = [statistics.fmean(group) for group in groups.values()]
    joint, *others = means.values()
    cells = [
        f"{permutation_p([a - b for a, b in zip(joint, other, strict=True)]):.3f}"
        for other in others
    ]
    return [f"\\emph{{$p$-value}} & & & & & {' & '.join(cells)} \\\\"]


def _key_line(rows: Sequence[Row], names: Sequence[str]) -> list[str]:
    """Return the line of the average weighted key accuracy, at the settings of the scores."""
    cells = store.as_record(select_winners(rows)["cells"])
    values: defaultdict[tuple[object, object], list[float]] = defaultdict(list)
    for row in rows:
        cell = store.as_record(cells.get(f"{row['solver']}.{row['archive']}", {}))
        setting = row["cut"], row.get("ngram_order", row.get("lm_order"))
        if not cell or setting == (cell["cut"], cell["order"]):
            pair = row["solver"], row["archive"]
            values[pair].append(store.float_field(row, "weighted_key"))
    averages = _printed(
        [
            statistics.fmean(statistics.median(values[solver, name]) for name in names)
            for solver in SOLVERS
        ]
    )
    label = "\\multicolumn{4}{@{}l}{\\emph{Average weighted key accuracy}}"
    return [f"{label} & {' & '.join(averages)} \\\\"]


def table(rows: Sequence[Row], ciphers: Sequence[Cipher], missing: int) -> str:
    """Render the table of the copies, with their averages and p-values.

    ``missing`` counts the jobs without an output. With any, the caption says PARTIAL.
    """
    names = [cipher.name for cipher in ciphers]
    scores = solver_scores(rows, names)
    lines: list[str] = []
    for i, cipher in enumerate(ciphers):
        uses = median_uses(cipher)
        cells = [
            f"\\cipher{{{NAMES[cipher.original]}}}",
            SOURCES[cipher.source].title,
            f"{cipher.glyphs:,}",
            f"{uses:.0f}" if uses == int(uses) else f"{uses:.1f}",
            *_printed([scores[solver][i] for solver in SOLVERS]),
        ]
        lines.append(f"{' & '.join(cells)} \\\\")
    if summary := _summary(scores):
        lines += [*summary, *_p_values(scores, ciphers), *_key_line(rows, names)]
    head = " & ".join(
        f"\\textbf{{{name}}}"
        for name in ("Copy of", "Text", "Glyphs", "Med.\\ obs.", *SOLVERS.values())
    )
    partial = f"\\textbf{{PARTIAL: {missing} jobs have no output.}} " if missing else ""
    body = "\n".join(f"    {line}" for line in lines)
    return (
        "\\begin{table*}[t]\n  \\centering\n  \\footnotesize\n"
        "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llrrrrrrr@{}}\n"
        f"    \\toprule\n    {head} \\\\\n    \\midrule\n{body}\n    \\bottomrule\n"
        "  \\end{tabular*}\n"
        f"  \\caption{{{partial}Character accuracy (\\%) on artificial ciphers.}}\n"
        "  \\label{tab:artificial}\n\\end{table*}\n"
    )


# === Command ===


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m replication.diagnostics.artificial_ciphers",
        description="Artificial copies of the unsegmented ciphers.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("make", "write R/ciphers.json (no spend)"),
        ("run", "run every solver on Modal; print only the price without --execute"),
        ("table", "grade the outputs and write the table (no spend)"),
    ):
        sub = commands.add_parser(name, help=text)
        sub.add_argument("--run-dir", type=Path, required=True)
        sub.add_argument("--data-root", type=Path, default=None)
        if name == "make":
            sub.add_argument("--cyphersolver-repo", type=Path, default=None)
            sub.add_argument("--transcriptions-repo", type=Path, default=None)
        if name == "run":
            sub.add_argument("--max-usd", type=float, required=True)
            sub.add_argument("--only", default="*", metavar="GLOB", help="ciphers to run")
            sub.add_argument("--gpus", type=int, default=10)
            sub.add_argument("--cpus", type=int, default=80)
            sub.add_argument("--execute", action="store_true", help="start Modal and spend")
    return parser


def _sizes(runs: Iterable[GoldRun], original: Archive) -> str:
    """Return the percent of elements with 1, 2, 3 and more glyphs, then the same for letters.

    A whole-word code without a known reading counts as a long reading.
    """
    glyphs: Counter[int] = Counter()
    letters: Counter[int] = Counter()
    for element in (e for run in runs for e in run.elements):
        sign = _is_sign(element, original)
        if element.kind == "unvalued" and not sign:
            continue
        glyphs[min(element.end - element.start, 4)] += 1
        if sign or element.text:
            letters[4 if sign else min(len(element.text), 4)] += 1
    parts = [
        " ".join(f"{100 * count[size] / count.total():5.1f}" for size in range(1, 5))
        for count in (glyphs, letters)
    ]
    return "   ".join(parts)


def _make_command(args: argparse.Namespace) -> int:
    path = ciphers_path(args.run_dir)
    if path.exists():
        print(f"error: {path} exists already; the ciphers are fixed", file=sys.stderr)
        return 1
    roots = resolve_roots(
        args.data_root,
        cyphersolver=args.cyphersolver_repo,
        transcriptions=args.transcriptions_repo,
    )
    found = originals(roots)
    models = {a: measure(gold, lines, REAL_USES[a]) for a, (gold, lines) in found.items()}
    ciphers = make(models, roots)
    store.write_json(path, to_json(ciphers), indent=None)
    print(f"{'':<17} glyphs  uses   1 / 2 / 3 / 4+ glyphs     1 / 2 / 3 / 4+ letters (%)")
    for original, (gold, lines) in found.items():
        length, uses = sum(map(len, lines)), REAL_USES[original]
        print(f"{original:<17}{length:>7} {uses:>5}  {_sizes(gold.runs, original)}")
        for cipher in (c for c in ciphers if c.original == original):
            sizes = _sizes(cipher.runs, original)
            print(f"  {cipher.name:<15}{cipher.glyphs:>7} {median_uses(cipher):>5}  {sizes}")
    return 0


def _run_command(args: argparse.Namespace) -> int:
    roots = resolve_roots(args.data_root)
    works = {corpus: load_corpus(corpus, roots) for corpus in (Corpus.IT, Corpus.FR)}
    requests = [
        request
        for cipher in read_ciphers(args.run_dir)
        if fnmatch.fnmatchcase(cipher.name, args.only)
        for request in cipher_requests(cipher, works[HOME_CORPUS[cipher.original]], args.run_dir)
    ]
    run = build_run(args.run_dir, requests, Limits(args.max_usd, args.gpus, args.cpus))
    ledger = Ledger.of(args.run_dir)
    if not args.execute:
        spent = billing.projected_spent_usd(ledger.events(), launch.SystemClock().now())
        print("\n".join(launch.dry_run_lines(run, launch.Scan((), (), ()), spent)))
        return launch.EXIT_BUDGET if launch.launch_problem(run, spent) else 0
    launch.settle_open_calls(ledger, launch.SystemClock().now())
    if problem := launch.launch_problem(run, billing.spent_usd(ledger.events())):
        print(f"error: {problem}", file=sys.stderr)
        return launch.EXIT_BUDGET
    from benchmarks.paper_suite.modal_app.backend import run_on_modal
    from benchmarks.paper_suite.solvers.payloads import RunFolderWorkers

    outcome = run_on_modal(run, RunFolderWorkers(args.run_dir), ledger)
    print(f"completed {len(outcome.completed)}; spent at most {outcome.spent_usd:.2f} USD")
    for name, reason in outcome.failed:
        print(f"failed {name}: {reason}")
    return outcome.code


def _table_command(args: argparse.Namespace) -> int:
    ciphers = read_ciphers(args.run_dir)
    rows, missing = grade(args.run_dir, ciphers)
    store.write_json(args.run_dir / "graded.json", [dict(row) for row in rows], indent=None)
    out = args.run_dir / "table-artificial.tex"
    store.write_text_atomic(out, table(rows, ciphers, len(missing)))
    print(f"graded {len(rows)} jobs, {len(missing)} without an output; wrote {out}")
    return 1 if missing else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code."""
    args = _parser().parse_args(argv)
    commands = {"make": _make_command, "run": _run_command, "table": _table_command}
    try:
        return commands[args.command](args)
    except MissingSourceError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
