"""Run-folder storage: atomic JSON, finite numbers only, stale moves without deletion."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from benchmarks.paper_suite import store


def _output(job_id: str, config: dict[str, object]) -> dict[str, object]:
    return {
        "job_id": job_id,
        "status": "complete",
        "worker_revision": store.WORKER_REVISION,
        "config": config,
    }


def test_round_trip_and_non_finite_rejection(tmp_path: Path) -> None:
    path = tmp_path / "deep" / "a.json"
    store.write_json(path, {"x": [1, 2.5, "é"]})
    assert store.read_json(path) == {"x": [1, 2.5, "é"]}
    assert not list(path.parent.glob(".*tmp*"))
    with pytest.raises(ValueError):
        store.write_json(path, {"x": math.nan})
    path.write_text('{"x": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        store.read_json(path)


def test_completed_jobs_moves_invalid_outputs_to_stale(tmp_path: Path) -> None:
    configs: dict[str, dict[str, object]] = {"a": {"k": 1}, "b": {"k": 2}, "c": {"k": 3}}
    store.write_json(store.output_path(tmp_path, "a"), _output("a", {"k": 1}))
    store.write_json(store.output_path(tmp_path, "b"), _output("b", {"k": 99}))
    done, moved = store.completed_jobs(tmp_path, configs)
    assert done == {"a"}
    assert moved == (("b", "config echo differs from the request"),)
    assert not store.output_path(tmp_path, "b").exists()
    store.write_json(store.output_path(tmp_path, "b"), _output("b", {"k": 98}))
    store.completed_jobs(tmp_path, configs)
    stale = sorted(p.name for p in (tmp_path / "outputs" / "stale").iterdir())
    assert stale == ["b.0.json", "b.1.json"]
