"""Start selection: the library rule, subsets, search effort and the JSON round trip."""

from __future__ import annotations

import json
import math

from hypothesis import given
from hypothesis import strategies as st

from benchmarks.paper_suite.solvers.em_worker import (
    StartRecord,
    effort_starts,
    select_best_start,
)
from cipher_methods.fast_gpu.optimizer import StartStatus, StartSummary
from cipher_methods.fast_gpu.wall2_cohort import (
    _select_cohort_best,  # pyright: ignore[reportPrivateUsage]
)

_STATUSES: tuple[StartStatus, ...] = (
    "stationary",
    "capped",
    "uncertified",
    "support_lost",
    "numerical_failure",
)
_OBJECTIVES = st.one_of(
    st.floats(-1e4, 0.0), st.sampled_from([-1000.0, -999.5, -math.inf, math.nan])
)
_GAPS = st.one_of(st.none(), st.floats(0.0, 0.5), st.sampled_from([0.0, math.inf]))


@st.composite
def _summaries(draw: st.DrawFn) -> list[StartSummary]:
    out: list[StartSummary] = []
    for i in range(draw(st.integers(1, 12))):
        gap = draw(_GAPS)
        status = draw(st.sampled_from(_STATUSES))
        extra = (0.0, 9.0, 0.0, 0.0 if gap is None else gap, 0.0, 0.0, None, 0, 0.0, gap)
        out.append(StartSummary(i, status, 5, 0, draw(_OBJECTIVES), *extra))
    return out


def _round_trip(summary: StartSummary) -> StartSummary:
    record = StartRecord(summary, None, None, 0.5, 0.05, 0.05, 0.02)
    text = json.dumps(record.to_json(), allow_nan=False)
    return StartRecord.from_json(json.loads(text)).summary


@given(_summaries(), st.integers(1, 5000), st.booleans())
def test_selection_is_the_library_rule(
    summaries: list[StartSummary], glyphs: int, use_lb: bool
) -> None:
    library, _ = _select_cohort_best(summaries, glyphs, use_lb)
    assert select_best_start(summaries, glyphs, use_lower_bound=use_lb) == library
    restored = [_round_trip(s) for s in summaries]
    assert select_best_start(restored, glyphs, use_lower_bound=use_lb) == library


@given(_summaries(), st.integers(1, 5000), st.booleans(), st.sets(st.integers(0, 11)))
def test_subset_selection_equals_selection_on_the_subset(
    summaries: list[StartSummary], glyphs: int, use_lb: bool, among: set[int]
) -> None:
    kept = [s for s in summaries if s.index in among]
    expected = select_best_start(kept, glyphs, use_lower_bound=use_lb)
    assert select_best_start(summaries, glyphs, among=among, use_lower_bound=use_lb) == expected


def test_search_effort_subsets() -> None:
    sizes = {r: effort_starts(r) for r in (1, 4, 16, 32, 100)}
    assert {r: len(s) for r, s in sizes.items()} == {1: 1, 4: 4, 16: 16, 32: 32, 100: 100}
    assert all(len(set(s)) == len(s) and max(s) < 100 for s in sizes.values())
    assert sizes[4] == (0, 1, 2, 3) and sizes[100] == tuple(range(100))
    assert sorted({i // 4 for i in sizes[16]}) == [0, 8, 16, 24]
    assert sorted({i // 4 for i in sizes[32]}) == [0, 3, 7, 10, 14, 17, 21, 24]
