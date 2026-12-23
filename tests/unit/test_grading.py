"""Properties of the grading metrics, the gold placement, the ceilings and the true-key rates."""

from __future__ import annotations

import itertools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.paper_suite.solvers.em_arms import (
    FIXED_JOINT,
    JOINT,
    PLAIN,
    ArmSwitches,
    arm_switches,
)
from benchmarks.paper_suite.spec import Ablation, Archive, Solver
from replication.diagnostics.true_key import Scalars, calibrate
from replication.grading.ceilings import assignment_value
from replication.grading.gold import (
    GoldArchive,
    GoldElement,
    GoldRun,
    load_contract,
    place,
    shifted,
)
from replication.grading.metrics import (
    SpanRow,
    boundary_f1,
    char_accuracy,
    key_scores,
    levenshtein,
)
from replication.grading.one_letter import one_letter_accuracy
from replication.grading.sources import GoldToken, Kind, Unit, corrected, normalize

_KINDS: tuple[Kind, ...] = ("letter", "letter", "letter", "null", "break", "unvalued")
# Raw rates of this page: p_mark 1, rho_null_mid 1/3, rho_null_space 1, rho_escape 1/6.
_PAGE: tuple[Kind, ...] = ("null", "null", "letter", "break", "null", "unvalued")


@st.composite
def gold_runs(draw: st.DrawFn) -> tuple[GoldRun, ...]:
    runs: list[GoldRun] = []
    for _ in range(draw(st.integers(1, 4))):
        elements: list[GoldElement] = []
        start = 0
        for _ in range(draw(st.integers(1, 12))):
            width = draw(st.integers(1, 3))
            kind = draw(st.sampled_from(_KINDS))
            text = (
                draw(st.text("abcdeilmnorstu", min_size=1, max_size=3)) if kind == "letter" else ""
            )
            elements.append(GoldElement(start, start + width, str(start), text, kind))
            start += width
        text = "".join(e.text for e in elements)
        runs.append(GoldRun("7" * start, tuple(elements), text))
    return tuple(runs)


def _as_rows(run: GoldRun, garbage: str = "") -> tuple[SpanRow, ...]:
    rows: list[SpanRow] = []
    for e in run.elements:
        match e.kind:
            case "letter":
                rows.append((e.start, e.end, e.code, e.text, "letter"))
            case "unvalued":
                rows.append(
                    (e.start, e.end, e.code, garbage or None, "letter" if garbage else "unread")
                )
            case _:
                rows.append((e.start, e.end, e.code, "", "null"))
    return tuple(rows)


@given(st.text("abcdefghijklmnopqrstuvwxyzVJ .,_0123", max_size=30))
def test_normalize_folds_u_v_and_i_j(text: str) -> None:
    folded = normalize(text, "it")
    assert "v" not in folded and "j" not in folded
    assert folded == normalize(text.lower().replace("v", "u").replace("j", "i"), "it")
    assert normalize(folded, "it") == folded


@settings(max_examples=300)
@given(st.text("abc", max_size=9), st.text("abc", max_size=9))
def test_the_edit_distance_equals_the_full_table(a: str, b: str) -> None:
    table = {(i, 0): i for i in range(len(a) + 1)} | {(0, j): j for j in range(len(b) + 1)}
    for i, j in itertools.product(range(1, len(a) + 1), range(1, len(b) + 1)):
        change = table[i - 1, j - 1] + (a[i - 1] != b[j - 1])
        table[i, j] = min(table[i - 1, j] + 1, table[i, j - 1] + 1, change)
    assert levenshtein(a, b) == table[len(a), len(b)]


@settings(max_examples=60)
@given(gold_runs(), st.text("xyz", min_size=1, max_size=4))
def test_identity_scores_full_and_unvalued_spans_drop_on_both_sides(
    runs: tuple[GoldRun, ...], garbage: str
) -> None:
    exact = tuple(_as_rows(run) for run in runs)
    noisy = tuple(_as_rows(run, garbage) for run in runs)
    first, second = char_accuracy(runs, exact, "it"), char_accuracy(runs, noisy, "it")
    if first.length:
        assert first.accuracy == second.accuracy == 100.0
    assert (
        first.removed_gold_spans
        == second.removed_pred_spans
        == sum(len(r.unvalued()) for r in runs)
    )
    score = boundary_f1(runs, exact, archive_index=3)
    assert score == boundary_f1(runs, exact, archive_index=3)
    assert score.low <= score.f1 <= score.high


@given(
    st.dictionaries(
        st.sampled_from("0123456789"), st.sampled_from(("a", "e", "u/v", "")), min_size=1
    ),
    st.dictionaries(st.sampled_from("0123456789"), st.integers(0, 9)),
    st.dictionaries(st.sampled_from("0123456789"), st.sampled_from(("a", "e", "v", "x"))),
)
def test_key_identity_and_weights_do_not_follow_predictions(
    raw: dict[str, str], weights: dict[str, int], guesses: dict[str, str]
) -> None:
    key = {
        code: tuple(dict.fromkeys(normalize(f, "it") for f in v.split("/") if f))
        for code, v in raw.items()
    }
    truth = {c: (forms[0], "letter") if forms else ("", "break") for c, forms in key.items()}
    assert key_scores(key, weights, truth, "it").accuracy == 100.0
    predicted = {c: (t, "letter") for c, t in guesses.items()}
    score = key_scores(key, weights, predicted, "it")
    right = [c for c, forms in key.items() if c in guesses and normalize(guesses[c], "it") in forms]
    total = sum(weights.get(c, 0) for c in key)
    expected = 100.0 * sum(weights.get(c, 0) for c in right) / total if total else 0.0
    assert score.hits == len(right) and abs(score.weighted - expected) < 1e-9


@given(
    st.dictionaries(
        st.sampled_from(("c1", "c2", "c3", "c4")),
        st.dictionaries(st.sampled_from("abc"), st.integers(1, 9), min_size=1),
        min_size=1,
    ),
    st.dictionaries(st.sampled_from("abc"), st.integers(0, 2)),
)
def test_assignment_matches_brute_force(
    weights: dict[str, dict[str, int]], caps: dict[str, int]
) -> None:
    codes = sorted(weights)
    best = 0
    for choice in itertools.product([None, "a", "b", "c"], repeat=len(codes)):
        used = {r: choice.count(r) for r in "abc"}
        if all(used[r] <= caps.get(r, 0) for r in "abc"):
            best = max(
                best, sum(weights[c].get(r, 0) for c, r in zip(codes, choice, strict=True) if r)
            )
    assert assignment_value(weights, caps) == best


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        (JOINT, (1.0, 1 / 3, 0.5, 0.05)),
        (arm_switches(Solver.JOINT, False, Ablation.NO_NULLS), (1.0, 0.0, 0.0, 0.05)),
        (arm_switches(Solver.JOINT, False, Ablation.NO_WORD_BREAKS), (0.0, 1 / 3, 0.5, 0.05)),
        (arm_switches(Solver.JOINT, False, Ablation.NO_NULLS_OR_WORD_BREAKS), (0, 0, 0, 0.05)),
        (FIXED_JOINT, (1.0, 1 / 3, 0.5, 0.0)),
        (PLAIN, (1.0, 0.0, 0.0, 0.0)),
    ],
)
def test_true_key_rates_stay_inside_the_arm_box(
    arm: ArmSwitches, expected: tuple[float, float, float, float]
) -> None:
    elements = tuple(
        GoldElement(i, i + 1, str(i), "a" if kind == "letter" else "", kind)
        for i, kind in enumerate(_PAGE)
    )
    run = GoldRun("012345", elements, "a")
    gold = GoldArchive(Archive.CEVA, "heldout", "it", {}, {}, (run,), {})
    assert calibrate(gold, 1.0, arm) == Scalars(*expected)


@pytest.mark.parametrize(
    ("readings", "fitted", "expected"),
    [
        (("a", "", "b"), "123", 50.0),  # the null must give a letter: one letter too many
        (("ab", "", "c"), "123", 100.0),  # it may give a letter of the segment beside it
        (("a", "b", None), "123", 100.0),  # a segment without a gold value drops
        (("a", "b"), "1", 50.0),  # the fitting text never shows 2, so 2 stays unread
    ],
)
def test_the_best_one_letter_key_gives_every_segment_type_one_letter(
    readings: tuple[str | None, ...], fitted: str, expected: float
) -> None:
    glyphs = "123"[: len(readings)]
    kinds: list[Kind] = ["unvalued" if r is None else "letter" if r else "null" for r in readings]
    elements = tuple(
        GoldElement(i, i + 1, glyphs[i], reading or "", kind)
        for i, (reading, kind) in enumerate(zip(readings, kinds, strict=True))
    )
    run = GoldRun(glyphs, elements, "".join(e.text for e in elements))
    assert one_letter_accuracy([run], [" ".join(glyphs)], frozenset(fitted), "it") == expected


def test_place_covers_runs_and_noise_offsets_move_spans() -> None:
    tokens = (GoldToken("12", "12", "A", "letter"), GoldToken("3", "3", "", "null"))
    runs, report = place([Unit(tokens, ("1234", "56"), (True, False))], "it")
    assert [(e.start, e.end, e.kind) for e in runs[0].elements] == [
        (0, 2, "letter"),
        (2, 3, "null"),
        (3, 4, "unvalued"),
    ]
    assert len(runs) == 1 and report["tokens"] == 2 and runs[0].text == "a"
    moved = shifted(runs, ["91234"], [(0, 2, 3, 4, 5)])[0]
    assert [(e.start, e.end) for e in moved.elements] == [(0, 3), (3, 4), (4, 5)]


@given(
    st.lists(
        st.tuples(
            st.sampled_from(("12", "34", "56", "1234", "5678")),
            st.sampled_from(("letter", "null", "break", "word", "punct", "unvalued")),
        ),
        max_size=12,
    ),
    st.dictionaries(
        st.sampled_from(("12", "34", "1234")), st.text("aeiou", min_size=1), max_size=3
    ),
)
def test_a_corrected_value_replaces_each_wrong_value_and_nothing_else(
    uses: list[tuple[str, Kind]], values: dict[str, str]
) -> None:
    tokens = tuple(GoldToken(code, code, "x", kind) for code, kind in uses)
    unit = Unit(tokens, ("".join(code for code, _ in uses),), (True,))
    old = {"12": ("x",), "56": ("x",), "7": ()}
    key, (fixed,) = corrected(old, [unit], values)
    assert key == old | {code: (text,) for code, text in values.items() if len(code) == 2}
    assert (fixed.segments, fixed.graded) == (unit.segments, unit.graded)
    for before, after in zip(tokens, fixed.tokens, strict=True):
        wrong = before.code in values and before.kind in ("letter", "word", "punct")
        assert (after.glyphs, after.code) == (before.glyphs, before.code)
        assert after.text == (values[before.code] if wrong else before.text)
        assert after.kind == ("letter" if wrong and before.kind == "punct" else before.kind)


def test_only_two_filed_keys_are_corrected_and_to_graded_letters() -> None:
    terms = {archive: t.corrected for archive, t in load_contract().items() if t.corrected}
    assert set(terms) == {Archive.NUNZIO, Archive.ACCIAIUOLI}
    for values in terms.values():
        assert all(value == normalize(value, "it") for value in values.values())
