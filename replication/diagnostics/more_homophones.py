# pyright: reportUnknownMemberType=false
# matplotlib's stubs leave **kwargs untyped, so most Axes members look partly unknown.
"""One letter with increasing homophony, for every solver of Table 2.

Usage: ``python -m replication.diagnostics.more_homophones make --run-dir R --data-root D``,
then the ``run`` command of ``artificial_ciphers`` with the same ``R``, and then
``python -m replication.diagnostics.more_homophones figure --run-dir R``.

- The letter is a passage of Voltaire's letters, enciphered as in the L'Abbé cipher: 21 letters
  and a word break. Of the seven unsegmented ciphers, L'Abbé has the fewest readings, so it
  leaves the most room for homophones. 2% of the glyphs are errors.
- Only the homophones change. The plaintext, the size of each code in the text and the places
  of the errors stay.
- At first, each letter has one code. As in the original, there are six one-digit codes, and
  they make up as much of the text.
- At each step, two of every three neighbors in the order of use get a homophone, which takes
  a random half of their uses. One-digit codes get none, because there are only ten digits.
  No letter gets more than seven codes, the limit of CTTS.
- Each step has three ciphers, one for each seed of the main runs. The seed chooses the
  homophones, and it is the seed of the solvers.
- ``make`` writes ``R/ciphers.json`` once, before the first run.
- ``figure`` takes the median of the three runs of each setting, and then the best setting of
  each solver, as in Table 2. It writes ``R/figure-homophones.pdf``, with one panel for each
  step, and prints the values.

File map:

- Ciphers: ``load_sources``, ``first_key``, ``first_letter``, ``with_homophones`` and ``make``.
- Results: ``Point``, ``points`` and ``draw_figure``.
- Command: ``main``.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import batched, product
from pathlib import Path
from typing import Final

from attrs import evolve, frozen
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.archives import load_archive
from benchmarks.paper_suite.data.paths import DataRoots, MissingSourceError, resolve_roots
from benchmarks.paper_suite.data.text import Lines
from benchmarks.paper_suite.matrix import SEEDS
from benchmarks.paper_suite.spec import SMALL_CUT, Archive, Solver
from replication.diagnostics.artificial_ciphers import (
    ENOUGH,
    REAL_USES,
    SOURCES,
    Cipher,
    Model,
    choose_passage,
    ciphers_path,
    encipher,
    grade,
    line_of,
    measure,
    median_uses,
    read_ciphers,
    read_works,
    readings,
    solver_ranges,
    start_of,
    to_json,
    with_errors,
)
from replication.grading.gold import GoldRun, load_contract, load_gold
from replication.style import (
    BLUE,
    CRIMSON,
    CRIMSON_LIGHT,
    GRAY,
    GRID,
    INK,
    WIDTH_IN,
    figure_style,
    save_pdf,
)

__all__ = [
    "FIRST_USES",
    "MOST_CODES",
    "SEED",
    "STEPS",
    "Point",
    "draw_figure",
    "first_key",
    "first_letter",
    "load_sources",
    "main",
    "make",
    "points",
    "with_homophones",
]

type Row = Mapping[str, object]  # a graded job
type Place = tuple[int, int]  # a line of the letter and an element of the line

# === Ciphers ===

SEED: Final = 20261224
STEPS: Final = 4
MOST_CODES: Final = 7  # for each letter: the limit of CTTS
# The observations per cipher element without homophones. They fall to 8 at the last step.
# The seven unsegmented ciphers have at least 15, and Zodiac-408 has 7.5.
FIRST_USES: Final = 45
_ORIGINAL: Final = Archive.LABBE
_SOURCE: Final = "voltaire"
_DIGITS: Final = "0123456789"
_WORDS: Final = 600  # more than the letter needs
_DRAWS: Final = 10_000
_CLOSE: Final = 0.01  # of the text


def load_sources(roots: DataRoots) -> tuple[Model, Lines]:
    """Measure the L'Abbé cipher and choose a passage of Voltaire's letters."""
    gold = load_gold(_ORIGINAL, roots, load_contract()[_ORIGINAL])
    lines, source = load_archive(_ORIGINAL, roots).fit, SOURCES[_SOURCE]
    words = choose_passage(
        read_works(source, roots), _WORDS, source.common, [], random.Random(f"{SEED}/text")
    )
    return measure(gold, lines, REAL_USES[_ORIGINAL]), words


def first_key(model: Model, rng: random.Random) -> Model:
    """Return a random key with one code for each letter of the original.

    There are as many one-digit codes as in the original, and they make up as much of the
    text. Every digit occurs in a code.

    Raises:
        ValueError: No draw gives such a key.
    """
    uses: Counter[str] = Counter()
    for _, letter, count in model.letters:
        uses[letter] += count
    short = [count for code, _, count in model.letters if len(code) == 1]
    text = uses.total() + sum(count for _, count in model.breaks)
    pairs = ["".join(pair) for pair in product(_DIGITS, repeat=2)]
    for _ in range(_DRAWS):
        letters = rng.sample(sorted(uses), len(uses))
        digits = rng.sample(_DIGITS, len(short) + len(model.breaks))
        codes = [*digits, *rng.sample(pairs, len(letters) - len(short))]
        breaks, rest = codes[: len(model.breaks)], codes[len(model.breaks) :]
        one_digit = sum(uses[letter] for letter in letters[: len(short)])
        if abs(one_digit - sum(short)) <= _CLOSE * text and set("".join(codes)) == set(_DIGITS):
            return evolve(
                model,
                letters=tuple((c, x, uses[x]) for c, x in zip(rest, letters, strict=True)),
                breaks=tuple((c, n) for c, (_, n) in zip(breaks, model.breaks, strict=True)),
            )
    raise ValueError("no key has the sizes of the original")


def first_letter(model: Model, words: Lines) -> Cipher:
    """Encipher ``words`` without homophones and errors, up to the wanted observations."""
    rng = random.Random(SEED)
    key = first_key(model, rng)
    whole = Cipher("letter", _SOURCE, _ORIGINAL, readings(key), encipher(words, key, {}, rng))
    return start_of(whole, whole.name, FIRST_USES)


def _renamed(letter: Cipher, codes: Mapping[Place, str]) -> tuple[GoldRun, ...]:
    """Return the lines with the new ``codes`` at their places."""
    return tuple(
        line_of(
            (codes[line, i], codes[line, i], e.text, e.kind) for i, e in enumerate(run.elements)
        )
        for line, run in enumerate(letter.runs)
    )


def _places(letter: Cipher) -> dict[str, list[Place]]:
    """Return where the letter has each code."""
    places: defaultdict[str, list[Place]] = defaultdict(list)
    for line, run in enumerate(letter.runs):
        for i, element in enumerate(run.elements):
            places[element.code].append((line, i))
    return dict(places)


def _split(
    key: Mapping[str, str], places: Mapping[str, list[Place]], rng: random.Random
) -> tuple[dict[str, str], dict[str, list[Place]]]:
    """Give two of every three neighbors in the order of use a homophone; return key and places."""
    key, places, codes = dict(key), dict(places), Counter(key.values())
    free = [pair for pair in map("".join, product(_DIGITS, repeat=2)) if pair not in key]
    rng.shuffle(free)
    two_digits = (code for code in places if len(code) == 2)
    for neighbors in batched(sorted(two_digits, key=lambda c: (-len(places[c]), c)), 3):
        left = round(2 * len(neighbors) / 3)
        for code in rng.sample(neighbors, len(neighbors)):
            if left and len(places[code]) > 1 and codes[key[code]] < MOST_CODES:
                homophone, uses = free.pop(), rng.sample(places[code], len(places[code]))
                half = len(uses) // 2
                key[homophone] = key[code]
                places[homophone], places[code] = uses[:half], uses[half:]
                codes[key[code]] += 1
                left -= 1
    return key, places


def with_homophones(letter: Cipher, seed: int) -> Iterator[Cipher]:
    """Yield the letter, and then the letter with more homophones at each step.

    At each step, two of every three neighbors in the order of use get a homophone, which
    takes a random half of their uses. A code with a single use gets none, and neither does a
    letter with ``MOST_CODES`` codes.
    """
    rng = random.Random(seed)
    key, places = dict(letter.key), _places(letter)
    for step in range(STEPS):
        if step:
            key, places = _split(key, places, rng)
        names = {place: code for code, found in places.items() for place in found}
        name = f"homophones{step}-{seed}"
        yield evolve(letter, name=name, key=key, runs=_renamed(letter, names), seed=seed)


def make(model: Model, words: Lines) -> tuple[Cipher, ...]:
    """Return every step, with one cipher for each seed. All have the same errors."""
    letter = first_letter(model, words)
    return tuple(
        evolve(cipher, runs=with_errors(cipher.runs, SEED))
        for step in zip(*(with_homophones(letter, seed) for seed in SEEDS), strict=True)
        for cipher in step
    )


# === Results ===


@frozen
class Point:
    """One step of the figure.

    ``uses`` is the median number of observations per cipher element. ``scores`` has the lowest,
    the median and the highest accuracy of each solver.
    """

    uses: float
    scores: tuple[tuple[float, float, float], ...]


def _codes_per_letter(cipher: Cipher) -> float:
    return statistics.fmean(Counter(text for text in cipher.key.values() if text).values())


def _step_name(name: str) -> str:
    """Return the name of a cipher or of one of its jobs without the seed.

    Example:
        >>> _step_name("homophones3-1602.joint.hidden")
        'homophones3'
    """
    return name.partition(".")[0].rpartition("-")[0]


def _full_settings(rows: Iterable[Row]) -> list[Row]:
    """Return the runs of each setting that has one for every cipher of its step.

    A small cut that is the same as the normal cut has no run of its own. There, the run of
    the normal cut counts for both.
    """
    runs: dict[tuple[str, str, str, object], Row] = {}
    for row in rows:
        order = row.get("ngram_order", row.get("lm_order"))
        runs[str(row["archive"]), str(row["solver"]), str(row["cut"]), order] = row
    for (name, solver, cut, order), row in tuple(runs.items()):
        for normal, small in SMALL_CUT.items():
            if cut == normal:
                runs.setdefault((name, solver, str(small), order), {**row, "cut": str(small)})
    found: defaultdict[tuple[str, str, str, object], list[Row]] = defaultdict(list)
    for (name, solver, cut, order), row in runs.items():
        step = _step_name(name)
        found[step, solver, cut, order].append({**row, "archive": step})
    return [row for group in found.values() if len(group) == len(SEEDS) for row in group]


def points(rows: Sequence[Row], ciphers: Iterable[Cipher], missing: Iterable[str]) -> list[Point]:
    """Return the point of each step, from many observations to few.

    A step counts only when every job of its three ciphers has an output. A setting counts
    only when it has a run for every one of them.
    """
    steps: defaultdict[str, list[Cipher]] = defaultdict(list)
    for cipher in ciphers:
        steps[_step_name(cipher.name)].append(cipher)
    graded, open_steps = {str(row["archive"]) for row in rows}, set(map(_step_name, missing))
    done = {
        name: group
        for name, group in steps.items()
        if name not in open_steps and graded >= {cipher.name for cipher in group}
    }
    scores = solver_ranges(_full_settings(rows), list(done))
    return [
        Point(
            statistics.median(map(median_uses, group)),
            tuple(values[i] or (0.0, 0.0, 0.0) for values in scores.values()),
        )
        for i, group in enumerate(done.values())
    ]


_NAMES: Final[Mapping[Solver, str]] = {
    Solver.JOINT: "Joint EM",
    Solver.SEG: "Segment before Joint EM",
    Solver.PLAIN: "Plain EM",
    Solver.CT2: "CrypTool 2",
    Solver.CTTS: "CTTS",
}
_HEAD: Final = "Observations per cipher element"  # the median
_FEW_AREA: Final = "#EBEBEB"
_FEW_NOTE: Final = "Fewer observations than the seven historical ciphers"
_VALUE_AT: Final = 156.0  # the right end of the numbers; the scale ends at 100


def _panel(axes: Axes, point: Point) -> None:
    """Draw one step: the median, the range and the number of each solver."""
    axes.set_facecolor(_FEW_AREA if point.uses < ENOUGH else "white")
    best = max(round(median, 1) for _, median, _ in point.scores)
    for row, (low, median, high) in enumerate(point.scores):
        color, light, marker = (CRIMSON, CRIMSON_LIGHT, "o") if row else (BLUE, BLUE, "D")
        axes.hlines(row, 0, 100, color=GRID, linewidth=0.75, zorder=1)
        axes.plot([low, high], [row, row], color=light, linewidth=1.8, marker="|", zorder=2)
        axes.plot(median, row, color=color, marker=marker, markersize=5.0, zorder=4)
        text = axes.text(_VALUE_AT, row, f"{median:.1f}", ha="right", va="center", fontsize=9.2)
        text.set(color=color, fontweight="bold" if round(median, 1) == best else "normal")
    axes.set_title(f"{point.uses:.0f}", fontsize=9.5, pad=4)
    axes.set_xlim(-6, _VALUE_AT + 3)
    axes.set_xticks([0, 50, 100], ["0", "50", "100"])
    axes.spines["bottom"].set_bounds(0, 100)
    axes.spines["bottom"].set_color(GRAY)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.tick_params(axis="x", length=3, color=GRAY)
    axes.tick_params(axis="y", length=0)


def draw_figure(found: Sequence[Point]) -> Figure:
    """Draw one panel for each step, with one row for each solver.

    A point is the median of the three runs, and a thin line is their range. The gray panels
    have fewer observations than any of the seven unsegmented ciphers.
    """
    with figure_style():
        figure = Figure(figsize=(WIDTH_IN, 1.95))
        panels = figure.subplots(1, len(found), sharey=True, squeeze=False)[0]
        figure.subplots_adjust(left=0.335, right=0.995, top=0.885, bottom=0.335, wspace=0.05)
        for axes, point in zip(panels, found, strict=True):
            _panel(axes, point)
        panels[0].set_ylim(len(_NAMES) - 0.45, -0.55)
        panels[0].set_yticks(range(len(_NAMES)), list(_NAMES.values()))
        panels[0].get_yticklabels()[0].set_fontweight("bold")
        height = 0.885 + 4 / 72 / figure.get_figheight()  # the pad of the titles
        figure.text(0.327, height, _HEAD, ha="right", va="baseline", fontsize=9.5, color=INK)
        figure.supxlabel("Character accuracy (%)", x=0.665, y=0.145, fontsize=9.5)
        figure.legend(
            handles=[
                Line2D([], [], color=CRIMSON, marker="o", markersize=5.0, linestyle="none"),
                Line2D([], [], color=CRIMSON_LIGHT, linewidth=1.8, marker="|"),
                Patch(facecolor=_FEW_AREA),
            ],
            labels=["Median of three runs", "Range", _FEW_NOTE],
            loc="lower right",
            bbox_to_anchor=(0.998, 0.0),
            ncols=3,
            facecolor="white",
            edgecolor="#D0D5DC",
            fontsize=9.0,
            borderpad=0.3,
            borderaxespad=0.1,
            columnspacing=1.4,
            handletextpad=0.5,
            handlelength=1.6,
        )
    return figure


# === Command ===


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m replication.diagnostics.more_homophones",
        description="One letter with increasing homophony.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    maker = commands.add_parser("make", help="write R/ciphers.json (no spend)")
    maker.add_argument("--data-root", type=Path, default=None)
    maker.add_argument("--cyphersolver-repo", type=Path, default=None)
    drawer = commands.add_parser("figure", help="grade the outputs and draw them (no spend)")
    for sub in (maker, drawer):
        sub.add_argument("--run-dir", type=Path, required=True)
    return parser


def _make_command(args: argparse.Namespace) -> int:
    path = ciphers_path(args.run_dir)
    if path.exists():
        print(f"error: {path} exists already; the ciphers are fixed", file=sys.stderr)
        return 1
    roots = resolve_roots(args.data_root, cyphersolver=args.cyphersolver_repo)
    ciphers = make(*load_sources(roots))
    store.write_json(path, to_json(ciphers), indent=None)
    print(f"{'':<20}glyphs  key entries  median uses  homophones")
    for cipher in ciphers:
        sizes = f"{cipher.glyphs:>6}{len(cipher.key):>13}{median_uses(cipher):>13.1f}"
        print(f"{cipher.name:<20}{sizes}{_codes_per_letter(cipher):>12.1f}")
    return 0


def _figure_command(args: argparse.Namespace) -> int:
    ciphers = read_ciphers(args.run_dir)
    rows, missing = grade(args.run_dir, ciphers)
    found = points(rows, ciphers, missing)
    print(f"{'uses':>8}{''.join(f'{solver:>20}' for solver in _NAMES)}")
    for point in found:
        scores = "".join(f"{b:>7.1f} ({a:4.1f}-{c:5.1f})" for a, b, c in point.scores)
        print(f"{point.uses:>8.1f}{scores}")
    out = args.run_dir / "figure-homophones.pdf"
    out.write_bytes(save_pdf(draw_figure(found)))
    print(f"graded {len(rows)} jobs, {len(missing)} without an output; wrote {out}")
    return 1 if missing else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return the exit code."""
    args = _parser().parse_args(argv)
    commands = {"make": _make_command, "figure": _figure_command}
    try:
        return commands[args.command](args)
    except MissingSourceError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
