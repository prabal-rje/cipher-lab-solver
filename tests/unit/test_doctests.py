"""Run the doctest examples of every paper-suite, evaluator and script module."""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import pytest

import benchmarks.paper_suite as suite
import replication.diagnostics as diagnostics
import replication.grading as grading

_EVALUATOR = (
    "replication.build_paper_artifacts",
    "replication.checks",
    "replication.figures",
    "replication.grade",
    "replication.stats",
    "replication.style",
    "replication.tables",
    "scripts.check_anonymity",
    "scripts.export_anonymous_artifact",
)
_MODULES = sorted(
    info.name
    for package in (suite, grading, diagnostics)
    for info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}.")
    if ".modal_app.app" not in info.name
) + list(_EVALUATOR)


@pytest.mark.parametrize("name", _MODULES)
def test_doctests(name: str) -> None:
    result = doctest.testmod(importlib.import_module(name), optionflags=doctest.ELLIPSIS)
    assert result.failed == 0
