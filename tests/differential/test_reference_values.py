"""The reference values of the real ciphers, which use the gold and no solver."""

from __future__ import annotations

from benchmarks.paper_suite.spec import UNSEGMENTED, Archive
from replication.grading.gold import load_gold
from replication.stats import archive_stats
from tests.differential.parity_inputs import archival_roots


def test_the_true_key_reads_each_cipher_as_well_as_the_paper_says() -> None:
    roots = archival_roots()
    found = {a: round(archive_stats(load_gold(a, roots)).true_key, 1) for a in UNSEGMENTED}
    assert found == {
        Archive.CEVA: 88.6,
        Archive.NUNZIO: 89.7,
        Archive.FARNESE: 100.0,
        Archive.ACCIAIUOLI: 100.0,
        Archive.BAGNO: 85.4,
        Archive.LABBE: 100.0,
        Archive.KAUDERBACH: 100.0,
    }
