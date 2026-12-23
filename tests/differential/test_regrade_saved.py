"""Regrade three saved Joint EM keys; Nunzio uses the corrected key of the grading contract."""

from __future__ import annotations

import gzip
import json

import pytest

from benchmarks.paper_suite import store
from benchmarks.paper_suite.spec import Archive
from replication.grading.gold import load_gold
from replication.grading.metrics import key_scores
from replication.grading.rows import predicted_key
from tests.differential.parity_inputs import archival_roots, archival_source


@pytest.mark.parametrize(
    ("archive", "saved", "key", "weighted", "hits"),
    [
        (Archive.LABBE, "french_20261220/outputs/labbe_joint.json.gz", 89.29, 98.77, 25),
        (Archive.KAUDERBACH, "french_20261220/outputs/kauderbach_joint.json.gz", 46.43, 63.31, 26),
        (Archive.NUNZIO, "edge_20261220/outputs/part3_nunzio_joint.json.gz", 85.25, None, 52),
    ],
)
def test_saved_keys_regrade_to_the_audit_values(
    archive: Archive, saved: str, key: float, weighted: float | None, hits: int
) -> None:
    outputs = archival_source("CIPHERLAB_SAVED", "saved")
    if not (outputs / saved).exists():
        pytest.skip("the saved output is absent")
    gold = load_gold(archive, archival_roots())
    output = store.as_record(json.loads(gzip.decompress((outputs / saved).read_bytes())))
    score = key_scores(gold.key, gold.weights, predicted_key(output), gold.language)
    assert (score.hits, round(score.accuracy, 2)) == (hits, key)
    if weighted is not None:
        assert round(score.weighted, 2) == weighted
