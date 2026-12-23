"""One letter with increasing homophony, for every solver of the paper.

An invented original and invented words stand in for the real ones.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import pairwise, product
from pathlib import Path

import numpy as np
import pytest
from attrs import evolve
from hypothesis import example, given, settings
from hypothesis import strategies as st

from benchmarks.paper_suite.matrix import SEEDS
from benchmarks.paper_suite.solvers.sa_requests import CTTS_SETTINGS
from replication.diagnostics import more_homophones as more
from replication.diagnostics.artificial_ciphers import (
    ENOUGH,
    SOLVERS,
    Cipher,
    Model,
    median_uses,
    read_ciphers,
)
from replication.diagnostics.more_homophones import (
    MOST_CODES,
    STEPS,
    Point,
    draw_figure,
    first_key,
    first_letter,
    main,
    make,
    points,
    with_homophones,
)
from replication.figures import min_font_size
from replication.style import MIN_POINTS, figure_style

_SEEDS = st.integers(0, 10_000)
_DIGITS = "0123456789"
_LETTERS = "abcdefghilmnopqrstuxz"
_NAMES = ["Joint EM", "Segment before Joint EM", "Plain EM", "CrypTool 2", "CTTS"]


def _model(seed: int) -> Model:
    """Return an invented original: 21 letters, some with two codes, and a word break."""
    rng = random.Random(seed)
    pairs = rng.sample(["".join(pair) for pair in product(_DIGITS, repeat=2)], len(_LETTERS))
    end, *digits = rng.sample(_DIGITS, 6)
    letters = [(pair, x, rng.randint(2, 40)) for pair, x in zip(pairs, _LETTERS, strict=True)]
    short = rng.sample(_LETTERS, len(digits))
    letters += [(digit, x, rng.randint(10, 40)) for digit, x in zip(digits, short, strict=True)]
    return Model(tuple(letters), (), ((end, 54),), (), 0.0, 0.12, 0.0, 0.0, 15.5, 911, 28)


def _words(seed: int) -> tuple[str, ...]:
    """Return invented words, in which a letter near the start of the alphabet is frequent."""
    rng = random.Random(seed)
    weights = [60 // (i + 1) + 3 for i in range(len(_LETTERS))]
    return tuple("".join(rng.choices(_LETTERS, weights, k=rng.randint(1, 9))) for _ in range(600))


def _letter(seed: int) -> Cipher:
    return first_letter(_model(seed), _words(seed))


def _codes(cipher: Cipher) -> Counter[str]:
    return Counter(e.code for run in cipher.runs for e in run.elements)


@given(seed=_SEEDS)
@settings(max_examples=40, deadline=None)
def test_the_first_key_has_one_code_for_each_letter_and_the_sizes_of_the_original(
    seed: int,
) -> None:
    model = _model(seed)
    key = first_key(model, random.Random(seed))

    def short(item: Model) -> list[int]:
        return [uses for code, _, uses in item.letters if len(code) == 1]

    assert sorted(letter for _, letter, _ in key.letters) == sorted(_LETTERS)
    codes = [code for code, _, _ in key.letters] + [code for code, _ in key.breaks]
    assert len(set(codes)) == len(codes) and set("".join(codes)) == set(_DIGITS)
    assert len(short(key)) == len(short(model)) and len(key.breaks[0][0]) == 1
    text = sum(uses for _, _, uses in model.letters) + model.breaks[0][1]
    assert abs(sum(short(key)) - sum(short(model))) / text <= 0.01


def test_sizes_that_no_key_can_match_are_refused() -> None:
    model = _model(1)
    rare = tuple((code, x, 1 if len(code) == 1 else 40) for code, x, _ in model.letters)
    with pytest.raises(ValueError, match="sizes of the original"):
        first_key(evolve(model, letters=rare), random.Random(1))


@given(seed=_SEEDS)
@settings(max_examples=30, deadline=None)
def test_only_the_homophones_change(seed: int) -> None:
    letter = _letter(seed)
    steps = tuple(with_homophones(letter, seed))
    assert len(steps) == STEPS and steps[0].runs == letter.runs
    for before, after in pairwise(steps):
        added = after.key.keys() - before.key.keys()
        assert before.key.items() <= after.key.items() and after.seed == seed
        assert all(len(code) == 2 for code in added)
        moved: Counter[str] = Counter()
        for old, new in zip(before.runs, after.runs, strict=True):
            assert (new.text, len(new.glyphs)) == (old.text, len(old.glyphs))
            for was, now in zip(old.elements, new.elements, strict=True):
                assert (now.start, now.end, now.text, now.kind) == (
                    (was.start, was.end, was.text, was.kind)
                )
                assert new.glyphs[now.start : now.end] == now.code
                assert after.key[now.code] == now.text
                if now.code != was.code:
                    assert now.code in added
                    moved[was.code] += 1
        # A homophone takes half of the uses of one code, and no code gets two at once.
        uses = _codes(before)
        assert len(moved) == len(added)
        assert all(count == uses[code] // 2 for code, count in moved.items())


@given(seed=_SEEDS)
@example(seed=280)  # a letter goes from four codes to the limit in one step
@settings(max_examples=30, deadline=None)
def test_two_of_three_neighbors_in_the_order_of_use_get_a_homophone(seed: int) -> None:
    steps = tuple(with_homophones(_letter(seed), seed))
    for before, after in pairwise(steps):
        uses, left, per_letter = _codes(before), _codes(after), Counter(after.key.values())
        two = sorted((c for c in uses if len(c) == 2), key=lambda code: (-uses[code], code))
        for i in range(0, len(two) - 2, 3):
            whole = [code for code in two[i : i + 3] if left[code] == uses[code]]
            free = [c for c in whole if uses[c] > 1 and per_letter[after.key[c]] < MOST_CODES]
            assert len(whole) == 1 or (len(whole) > 1 and not free)


def test_no_letter_has_more_codes_than_ctts_allows() -> None:
    assert CTTS_SETTINGS["max_homophones"] == MOST_CODES
    for seed in range(30):
        *_, last = with_homophones(_letter(seed), seed)
        assert max(Counter(text for text in last.key.values() if text).values()) <= MOST_CODES


def _errors(cipher: Cipher) -> list[list[tuple[int, int, tuple[bool, ...]]]]:
    """Return the place of each element, and which of its glyphs are right."""
    return [
        [
            (
                e.start,
                e.end,
                tuple(g == c for g, c in zip(run.glyphs[e.start : e.end], e.code, strict=False)),
            )
            for e in run.elements
        ]
        for run in cipher.runs
    ]


def test_the_errors_stand_in_the_same_places_at_every_step() -> None:
    first, *others = make(_model(1), _words(1))
    wrong = sum(not all(right) for line in _errors(first) for _, _, right in line)
    assert wrong > 0.01 * first.glyphs
    for cipher in others:
        assert [run.text for run in cipher.runs] == [run.text for run in first.runs]
        assert [[(start, end) for start, end, _ in line] for line in _errors(cipher)] == [
            [(start, end) for start, end, _ in line] for line in _errors(first)
        ]


def test_each_step_has_one_cipher_for_each_seed() -> None:
    ciphers = make(_model(1), _words(1))
    assert len({cipher.name for cipher in ciphers}) == len(ciphers) == STEPS * len(SEEDS)
    assert [cipher.seed for cipher in ciphers] == list(SEEDS) * STEPS
    # Without homophones, there is one text. After that, each seed has its own homophones.
    assert len({cipher.lines for cipher in ciphers}) == 1 + (STEPS - 1) * len(SEEDS)
    uses = [median_uses(cipher) for cipher in ciphers]
    assert all(uses[i] > uses[i + len(SEEDS)] for i in range(len(uses) - len(SEEDS)))


def test_make_fixes_the_ciphers_and_prints_their_sizes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def invented(_: object) -> tuple[Model, tuple[str, ...]]:
        return _model(1), _words(1)

    monkeypatch.setattr(more, "load_sources", invented)
    command = ["make", "--data-root", str(tmp_path), "--run-dir", str(tmp_path / "run")]
    assert main(command) == 0
    ciphers, printed = read_ciphers(tmp_path / "run"), capsys.readouterr().out
    assert ciphers == make(_model(1), _words(1))
    assert all(cipher.name in printed for cipher in ciphers)
    # The ciphers are fixed before the first run: a second call changes nothing.
    assert main(command) == 1
    assert read_ciphers(tmp_path / "run") == ciphers


def _rows(cipher: Cipher, scores: Mapping[str, Mapping[str, float]]) -> list[dict[str, object]]:
    """Return a graded job for each solver and cut."""
    base: dict[str, object] = {"block": "main", "noise_pct": 0, "effort": 100, "lm_order": 3}
    return [
        {**base, "archive": cipher.name, "solver": solver, "cut": cut, "char_accuracy": value}
        for solver, cuts in scores.items()
        for cut, value in cuts.items()
    ]


def _same(value: float) -> dict[str, dict[str, float]]:
    return {str(solver): {"w2": value} for solver in SOLVERS}


def _step(number: int) -> list[Cipher]:
    """Return the three ciphers of one step."""
    ciphers = make(_model(1), _words(1))
    return list(ciphers[number * len(SEEDS) : (number + 1) * len(SEEDS)])


def test_a_point_has_the_median_and_the_range_of_three_runs_at_the_best_setting() -> None:
    ciphers = _step(2)
    runs = (
        {"joint": {"hidden": 30.0}, "seg": {"w2": 10.0, "unig": 40.0}},
        {"joint": {"hidden": 70.0}, "seg": {"w2": 50.0, "unig": 45.0}},
        {"joint": {"hidden": 40.0}, "seg": {"w2": 60.0, "unig": 90.0}},
    )
    rows = [
        row
        for cipher, scores in zip(ciphers, runs, strict=True)
        for row in _rows(cipher, {**_same(-5.0), **scores})
    ]
    (point,) = points(rows, ciphers, missing=())
    assert point.uses == sorted(map(median_uses, ciphers))[1]
    none = (0.0, 0.0, 0.0)  # an accuracy below zero counts as 0
    assert point.scores == ((30.0, 40.0, 70.0), (10.0, 50.0, 60.0), none, none, none)


def test_a_setting_counts_only_with_a_run_for_every_cipher() -> None:
    ciphers = _step(2)
    runs = (
        {"seg": {"w2": 10.0, "w2_small": 90.0}, "ctts": {"w2": 20.0, "pairs": 99.0}},
        # In these two ciphers, the small cut is the same as the normal cut and has no own run,
        # and CTTS cannot read the pairs.
        {"seg": {"w2": 30.0}, "ctts": {"w2": 30.0}},
        {"seg": {"w2": 50.0}, "ctts": {"w2": 40.0}},
    )
    rows = [
        row
        for cipher, scores in zip(ciphers, runs, strict=True)
        for row in _rows(cipher, {**_same(1.0), **scores})
    ]
    (point,) = points(rows, ciphers, missing=())
    one = (1.0, 1.0, 1.0)
    assert point.scores == (one, (30.0, 50.0, 90.0), one, one, (20.0, 30.0, 40.0))


def _graded(ciphers: Sequence[Cipher]) -> list[dict[str, object]]:
    return [row for cipher in ciphers for row in _rows(cipher, _same(median_uses(cipher)))]


def test_a_step_with_a_missing_job_is_not_drawn() -> None:
    ciphers = make(_model(1), _words(1))
    whole = points(_graded(ciphers), ciphers, missing=())
    assert len(whole) == STEPS
    assert [point.uses for point in whole] == sorted((p.uses for p in whole), reverse=True)
    open_job = f"{ciphers[4].name}.joint.hidden.x"
    found = points(_graded(ciphers), ciphers, missing=(open_job,))
    assert found == [whole[0], *whole[2:]]


def _invented_points() -> list[Point]:
    """Return four steps. The last one has a value at each end of the scale and a wide range."""
    first = ((90.0, 91.5, 93.0), (80.0, 86.6, 86.6), (70.0, 72.1, 73.0), (0.0, 87.9, 90.0))
    last = ((0.0, 0.0, 0.0), (0.0, 6.8, 20.0), (0.0, 0.0, 5.0), (3.0, 27.9, 60.0))
    ends = ((55.0, 82.4, 84.0), (0.0, 100.0, 100.0))
    return [
        Point(uses, (*scores, end))
        for uses, scores, end in (
            (45.0, first, ends[0]),
            (24.0, first, ends[0]),
            (13.0, last, ends[1]),
            (8.0, last, ends[1]),
        )
    ]


def test_each_panel_shows_the_median_the_range_and_the_value_of_every_solver() -> None:
    found = _invented_points()
    figure = draw_figure(found)
    assert min_font_size(figure) >= MIN_POINTS and len(figure.axes) == len(found)
    with figure_style():
        figure.draw_without_rendering()
        for axes, point in zip(figure.axes, found, strict=True):
            drawn = [np.asarray(line.get_xydata(), dtype=float).tolist() for line in axes.lines]
            assert drawn == [
                line
                for row, (low, median, high) in enumerate(point.scores)
                for line in ([[low, row], [high, row]], [[median, row]])
            ]
            assert [text.get_text() for text in axes.texts] == [
                f"{median:.1f}" for _, median, _ in point.scores
            ]
            # The values stand to the right of the scale, and inside their panel.
            for text in axes.texts:
                box = text.get_window_extent()
                assert axes.transData.transform((104, 0))[0] <= box.x0
                assert box.x1 <= axes.get_window_extent().x1


def test_the_best_value_of_each_panel_is_bold() -> None:
    for axes, best in zip(draw_figure(_invented_points()).axes, (0, 0, 4, 4), strict=True):
        assert [text.get_fontweight() == "bold" for text in axes.texts] == [
            row == best for row in range(len(SOLVERS))
        ]


def test_the_figure_explains_itself() -> None:
    figure = draw_figure(_invented_points())
    with figure_style():
        figure.draw_without_rendering()
        assert [label.get_text() for label in figure.axes[0].get_yticklabels()] == _NAMES
        # The line above the panels says what changes from step to step.
        head = figure.texts[0]
        assert head.get_text() == "Observations per cipher element"
        assert [axes.get_title() for axes in figure.axes] == ["45", "24", "13", "8"]
        boxes = [axes.title.get_window_extent() for axes in figure.axes]
        side = head.get_window_extent()
        assert side.x1 < boxes[0].x0
        assert (side.y0, side.y1) == pytest.approx((boxes[0].y0, boxes[0].y1), abs=3.0)
        # Panels with fewer observations than the real ciphers are gray, and the legend says so.
        (legend,) = figure.legends
        assert [text.get_text() for text in legend.get_texts()] == [
            "Median of three runs",
            "Range",
            "Fewer observations than the seven historical ciphers",
        ]
        gray = legend.get_patches()[0].get_facecolor()
        assert [axes.get_facecolor() == gray for axes in figure.axes] == [
            point.uses < ENOUGH for point in _invented_points()
        ]
        box, label = legend.get_window_extent(), figure.axes[0].get_xticklabels()[0]
        assert box.y0 >= 0 and box.y1 <= label.get_window_extent().y0


def test_the_figure_command_says_what_is_missing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def invented(_: object) -> tuple[Model, tuple[str, ...]]:
        return _model(1), _words(1)

    def graded(_: Path, ciphers: Sequence[Cipher]) -> tuple[list[dict[str, object]], list[str]]:
        return _graded(ciphers), [f"{ciphers[0].name}.joint.hidden.x"]

    monkeypatch.setattr(more, "load_sources", invented)
    monkeypatch.setattr(more, "grade", graded)
    run_dir = ["--run-dir", str(tmp_path)]
    assert main(["make", "--data-root", str(tmp_path), *run_dir]) == 0
    assert main(["figure", *run_dir]) == 1
    assert "1 without an output" in capsys.readouterr().out
    assert (tmp_path / "figure-homophones.pdf").read_bytes().startswith(b"%PDF")
