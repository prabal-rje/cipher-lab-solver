"""Behaviour of the data layer on synthetic text: nested noise and the CTTS capacity rule."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.paper_suite.data.archives import CipherText
from benchmarks.paper_suite.data.cuts import (
    CttsCapacityError,
    ctts_cut,
    fit_cutter,
    token_types,
)
from benchmarks.paper_suite.data.synthetic import synthetic_cipher
from benchmarks.paper_suite.data.text import Lines
from benchmarks.paper_suite.matrix import sa_job
from benchmarks.paper_suite.prepare import fitting_request, source_text
from benchmarks.paper_suite.spec import Archive, Block, Cut, Solver

_DIGITS = "0123456789"


def _assert_nested(clean: Lines, low: Lines, high: Lines, every: Lines) -> None:
    assert all(a in (c, b) for c, a, b in zip(clean, low, high, strict=True))
    assert all(n != c for c, n in zip(clean, every, strict=True))


@settings(max_examples=60, deadline=None)
@given(
    glyphs=st.text(alphabet=_DIGITS, min_size=1, max_size=120),
    seed=st.integers(0, 2**32 - 1),
    rates=st.tuples(st.integers(0, 100), st.integers(0, 100)),
)
def test_noise_is_nested_on_fit_and_heldout(glyphs: str, seed: int, rates: tuple[int, int]) -> None:
    # One glyph per passage keeps the positions aligned.
    clean = CipherText(Archive.BAGNO, tuple(_DIGITS + glyphs), (), tuple(glyphs[::-1]))
    low, high, every = (source_text(clean, pct, seed, False) for pct in (*sorted(rates), 100))
    assert source_text(clean, 0, seed, False) == clean
    _assert_nested(clean.fit, low.fit, high.fit, every.fit)
    _assert_nested(clean.heldout, low.heldout, high.heldout, every.heldout)


def test_each_text_part_draws_its_own_noise() -> None:
    runs = (_DIGITS * 30,)
    noisy = source_text(CipherText(Archive.BAGNO, runs, runs, runs), 10, 1601, False)
    assert len({runs, noisy.fit, noisy.dev, noisy.heldout}) == 4


@pytest.mark.parametrize(
    ("glyphs", "cut", "width", "size"),
    [
        (600, Cut.UNIG, 4, 64),
        (600, Cut.W2, 2, 64),
        (600, Cut.UNIG_SMALL, 4, 36),
        (600, Cut.W2_SMALL, 2, 32),
        (1200, Cut.UNIG_SMALL, 4, 64),  # The longer list keeps the old sizes.
    ],
)
def test_a_small_cut_adds_small_sizes_to_the_list_of_its_rule(
    glyphs: int, cut: Cut, width: int, size: int
) -> None:
    cutter = fit_cutter(cut, synthetic_cipher(Archive.BAGNO, glyphs=glyphs).fit)
    assert (cutter.cut, cutter.max_width, cutter.vocab_size) == (cut, width, size)


def test_ctts_capacity_rule() -> None:
    fit = synthetic_cipher(Archive.BAGNO).fit
    cap = 20
    refit = ctts_cut(Archive.BAGNO, Cut.UNIG, fit, cap)
    assert refit is not None and refit.cut == Cut.UNIG_CTTS
    assert token_types(refit.apply(fit)) <= cap
    with pytest.raises(CttsCapacityError):
        ctts_cut(Archive.BAGNO, Cut.PAIRS, fit, cap)


def test_prepare_checks_ctts_capacity_on_a_segmented_archive(tmp_path: Path) -> None:
    job = sa_job(Block.MAIN, Archive.ZODIAC, Solver.CTTS, Cut.GIVEN, 5)
    with pytest.raises(CttsCapacityError):  # A one-letter corpus has 7 CTTS slots.
        fitting_request(job, synthetic_cipher(Archive.ZODIAC), (("a",),), tmp_path)
