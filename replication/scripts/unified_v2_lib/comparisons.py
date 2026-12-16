"""Recompute the external comparisons and noise series from the individual runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from statistics import fmean
from typing import Final

from attrs import define
from attrs import evolve as replace

from .receipts import (
    CrosswalkClaim,
    MetricSeries,
    is_obj_dict,
    is_obj_list,
    summarize_metric,
)

Record = Mapping[str, object]
ORDERS: Final = {"ct2": (3, 4, 5), "ctts": (4, 5, 6)}


def record(data: Record, *path: str) -> Record:
    """Require a nested result object.

    Examples:
        >>> record({"nested": {"score": 0.5}}, "nested")["score"]
        0.5
    """
    for key in path:
        value = data.get(key)
        if not is_obj_dict(value):
            raise ValueError(f"Expected results at {path}")
        data = value
    return data


def number(data: Record, key: str) -> float:
    """Require a numeric result without assuming that a missing result was zero.

    Examples:
        >>> number({"rate": 0}, "rate")
        0.0
    """
    value = data.get(key)
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value):
        raise TypeError(f"Expected a number for {key}")
    return float(value)


def entries(data: Record, key: str) -> list[Record]:
    """Read an ordered set of measurements.

    Examples:
        >>> entries({"runs": [{"n": 5}]}, "runs")
        [{'n': 5}]
    """
    values = data.get(key)
    if not is_obj_list(values):
        raise ValueError(f"Expected a list for {key}")
    rows = [r for r in values if is_obj_dict(r)]
    if len(rows) != len(values):
        raise ValueError(f"Incomplete {key}")
    return rows


def _selected(row: Record, metric: str) -> float:
    runs = entries(row, "runs")
    pick = number(row, "selected")
    if not pick.is_integer() or not 1 <= pick <= len(runs):
        raise ValueError("Missing score-selected run")
    take = int(pick) - 1
    if "scores" in row:
        scores = row["scores"]
        if not is_obj_list(scores) or len(scores) != len(runs):
            raise ValueError("Missing tool scores")
        values = [float(str(s)) for s in scores]
        if not all(map(isfinite, values)) or values.index(max(values)) != take:
            raise ValueError("Wrong within-order selection")
    value = number(runs[take], metric)
    if not 0 <= value <= 1:
        raise ValueError("Invalid accuracy")
    return value


@define(frozen=True, slots=True)
class BestOrder:
    """One measure, with one winning order for all keys in the comparison."""

    order: int
    score: float
    sources: tuple[str, ...]

    def claim(self, label: str, key: str, tool: str, metric: str) -> CrosswalkClaim:
        """Keep the numerator independent of the number of search attempts.

        Examples:
            >>> BestOrder(4, .75, ("one",)).claim("A", "a", "ctts", "all").formatted_value
            '75.0'
        """
        return CrosswalkClaim(
            claim_id=f"T2_{key}_{tool}_{metric}",
            table_or_figure="Table2",
            row_label=label,
            metric_name=f"{metric}, best order {self.order} by mean across keys",
            formatted_value=f"{100 * self.score:.1f}",
            raw_value=self.score,
            numerator=None,
            denominator=None,
            rounding_rule="round_half_to_even_1dp_pct",
            receipt_ids=self.sources,
            receipt_sha256s=(),
        )


def _check_cohort(group: Sequence[Record], size: int) -> None:
    """Reject duplicated seeds even when the number of rows is right.

    Examples:
        >>> _check_cohort([{"name": "g_k201"}, {"name": "g_k202"}, {"name": "g_k203"}], 3)
        >>> _check_cohort([{"name": "g_k201"}] * 3, 3)
        Traceback (most recent call last):
        ...
        ValueError: Wrong set of artificial keys
    """
    if size == 1:
        return
    first = 101 if size == 6 else 201
    keys = {str(r["name"]).rsplit("_k", 1)[-1] for r in group}
    if keys != {str(k) for k in range(first, first + size)}:
        raise ValueError("Wrong set of artificial keys")


def _order_means(runs: Sequence[Record], tool: str, metric: str, size: int) -> dict[int, float]:
    result: dict[int, float] = {}
    for order in ORDERS[tool]:
        group = [r for r in runs if r["order"] == order]
        if len(group) != size:
            raise ValueError(f"Expected {size} keys at order {order}, saw {len(group)}")
        _check_cohort(group, size)
        result[order] = fmean(_selected(r, metric) for r in group)
    return result


def compare_orders(data: Record, key: str, tool: str, metric: str) -> BestOrder:
    """Select after averaging, then check against the separate grading pass.

    Args:
        data: All completed tool comparisons.
        key: Benchmark name.
        tool: External method.
        metric: Accuracy measure for one table cell.

    Examples:
        >>> _order_means([dict(order=i, selected=1, runs=[{"all": .6}]) for i in (3,4,5)],
        ...              "ct2", "all", 1)
        {3: 0.6, 4: 0.6, 5: 0.6}
    """
    sources = record(data, "sources")
    items = [record(sources, name) for name in sources]
    runs = [r for r in items if r["key"] == key and r["tool"] == tool]
    count = 6 if key.startswith("l") else 3 if key in {"g48", "g122"} else 1
    if len(runs) != len(ORDERS[tool]) * count:
        raise ValueError(f"Unexpected number of runs for {key}, {tool}")
    means = _order_means(runs, tool, metric, count)
    best = max(means, key=means.__getitem__)
    cell = record(data, "cells", f"{key}_{tool}")
    if str(best) != record(cell, "order")[metric]:
        raise ValueError(f"Wrong n-gram order for {key}, {tool}, {metric}")
    if means[best] != number(record(cell, "best"), metric):
        raise ValueError(f"Wrong average for {key}, {tool}, {metric}")
    return BestOrder(best, means[best], tuple(str(r["name"]) for r in runs))


def damage_series(jobs: Record, arm: str, prefix: str) -> MetricSeries:
    """Grade each noise level from raw occurrence counts, with six keys per level.

    Examples:
        >>> jobs = {f"l5_mix02_k{i}": {"seed": i, "noisy_occurrence_counts":
        ...         {"original_total": 1000, "original_matched": 700}} for i in range(101, 107)}
        >>> damage_series(jobs, "mix02", "original").min_val
        0.7
    """
    ids = tuple(f"l5_{arm}_k{i}" for i in range(101, 107))
    values: list[float] = []
    for seed, source in enumerate(ids, 101):
        item = record(jobs, source)
        raw = record(item, "noisy_occurrence_counts")
        hits = number(raw, prefix + "_matched")
        total = number(raw, prefix + "_total")
        if prefix == "original" and total != 1000:
            raise ValueError(f"Wrong reference length for {source}")
        if item["seed"] != seed or not (total > 0 and 0 <= hits <= total):
            raise ValueError(f"Invalid grade for {source}")
        values.append(hits / total)
    series = summarize_metric([None] * 6, values, expected_n=6)
    return replace(series, source_ids=ids)
