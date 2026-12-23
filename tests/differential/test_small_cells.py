"""The plan runs a small cut on exactly the real ciphers whose choice the small sizes change."""

from __future__ import annotations

from itertools import product

from benchmarks.paper_suite.data.archives import load_archive
from benchmarks.paper_suite.data.cuts import fit_cutter
from benchmarks.paper_suite.data.text import Lines, pieces
from benchmarks.paper_suite.matrix import (
    NOISE_LEVELS,
    SEEDS,
    SMALL_CELLS,
    SMALL_NOISE_LEVELS,
)
from benchmarks.paper_suite.prepare import source_text
from benchmarks.paper_suite.spec import SMALL_CUT, UNSEGMENTED, Archive, Cut
from tests.differential.parity_inputs import archival_roots


def _changes(cut: Cut, fit: Lines) -> bool:
    return fit_cutter(SMALL_CUT[cut], fit).vocab_size != fit_cutter(cut, fit).vocab_size


def test_small_cells_are_the_choices_that_the_small_sizes_change() -> None:
    roots = archival_roots()
    fits = {archive: pieces(load_archive(archive, roots).fit) for archive in UNSEGMENTED}
    changed = {
        (a, SMALL_CUT[cut]) for a, fit in fits.items() for cut in SMALL_CUT if _changes(cut, fit)
    }
    assert changed == set(SMALL_CELLS)


def test_small_noise_levels_are_the_rates_that_change_the_ceva_choice() -> None:
    clean = load_archive(Archive.CEVA, archival_roots())
    changed = {
        (pct, seed)
        for pct, seed in product(NOISE_LEVELS, SEEDS)
        if _changes(Cut.UNIG, pieces(source_text(clean, pct, seed, False).fit))
    }
    assert changed == set(product(SMALL_NOISE_LEVELS, SEEDS))
