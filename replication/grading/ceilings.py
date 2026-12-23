"""Exact occurrence ceilings of the single-letter baselines (Table C3).

A baseline gives each cut token one reading. Its ceiling is the largest number of gold
elements that any key can read right on exactly the token spans of its cut:

- CT2: one letter or a null per token; no letter cap.
- CTTS: one letter per token, no nulls, at most the homophone slots of each letter.

File map:

- ``ceiling_weights``: aligned gold counts per code and reading.
- ``assignment_value``: maximum-weight assignment under reading capacities (greedy when
  each code has one reading, else min-cost flow).
- ``ceiling``: the ceiling of one graded job.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence

from attrs import define

from replication.grading.gold import GoldRun
from replication.grading.metrics import Runs, occurrence_counts

__all__ = ["assignment_value", "ceiling", "ceiling_weights"]

type Weights = dict[str, dict[str, int]]


def ceiling_weights(
    gold: Sequence[GoldRun], predicted: Runs, *, nulls: bool, vocabulary: frozenset[str] | None
) -> Weights:
    """Count gold readings on exactly the predicted token spans, per token code.

    Only single letters (and the null reading ``""`` when ``nulls``) can be assigned.
    ``vocabulary`` keeps the codes of the fitting text.

    Example:
        >>> from replication.grading.gold import GoldElement
        >>> pair = (GoldElement(0, 1, "1", "a", "letter"), GoldElement(1, 2, "2", "", "null"))
        >>> rows = ((0, 1, "1", None, "unread"), (1, 2, "2", None, "unread"))
        >>> ceiling_weights([GoldRun("12", pair, "a")], (rows,), nulls=False, vocabulary=None)
        {'1': {'a': 1}}
    """
    weights: Weights = {}
    for run, rows in zip(gold, predicted, strict=True):
        tokens = {(row[0], row[1]): row[2] for row in rows}
        for element in run.elements:
            code = tokens.get((element.start, element.end))
            if element.kind in ("unvalued", "punct") or code is None:
                continue
            reading = "" if element.kind in ("null", "break") else element.text
            allowed = len(reading) == 1 or (nulls and not reading)
            if allowed and (vocabulary is None or code in vocabulary):
                row = weights.setdefault(code, {})
                row[reading] = row.get(reading, 0) + 1
    return weights


@define
class _Edge:
    to: int
    rev: int
    cap: int
    cost: int


def _edge(graph: list[list[_Edge]], u: int, v: int, cap: int, cost: int) -> None:
    graph[u].append(_Edge(v, len(graph[v]), cap, cost))
    graph[v].append(_Edge(u, len(graph[u]) - 1, 0, -cost))


def _network(weights: Weights, caps: Mapping[str, int] | None) -> list[list[_Edge]]:
    codes = sorted(weights)
    readings = sorted({r for row in weights.values() for r in row})
    node = {r: 1 + len(codes) + i for i, r in enumerate(readings)}
    sink = 1 + len(codes) + len(readings)
    graph: list[list[_Edge]] = [[] for _ in range(sink + 1)]
    for i, code in enumerate(codes, 1):
        _edge(graph, 0, i, 1, 0)
        for reading, w in weights[code].items():
            _edge(graph, i, node[reading], 1, -w)
    for reading in readings:
        cap = len(codes) if caps is None else caps.get(reading, 0)
        _edge(graph, node[reading], sink, cap, 0)
    return graph


def _shortest(graph: list[list[_Edge]]) -> tuple[int, list[tuple[int, int]]]:
    sink = len(graph) - 1
    dist = [10**18] * len(graph)
    back: list[tuple[int, int]] = [(-1, -1)] * len(graph)
    dist[0] = 0
    queue, queued = deque([0]), [False] * len(graph)
    while queue:
        u = queue.popleft()
        queued[u] = False
        for index, edge in enumerate(graph[u]):
            if edge.cap > 0 and dist[u] + edge.cost < dist[edge.to]:
                dist[edge.to] = dist[u] + edge.cost
                back[edge.to] = (u, index)
                if not queued[edge.to]:
                    queue.append(edge.to)
                    queued[edge.to] = True
    return dist[sink], back


def _flow_value(weights: Weights, caps: Mapping[str, int] | None) -> int:
    graph = _network(weights, caps)
    total = 0
    while True:
        cost, back = _shortest(graph)
        if cost >= 0:
            return -total
        at = len(graph) - 1
        while at != 0:
            u, index = back[at]
            edge = graph[u][index]
            edge.cap -= 1
            graph[at][edge.rev].cap += 1
            at = u
        total += cost


def assignment_value(
    weights: Mapping[str, Mapping[str, int]], caps: Mapping[str, int] | None
) -> int:
    """Return the largest total weight of a one-reading-per-code assignment under caps.

    ``caps`` is ``None`` for no reading limit; a reading absent from ``caps`` has none.

    Example:
        >>> weights = {"c1": {"e": 10}, "c2": {"e": 5}, "c3": {"e": 3}, "c4": {"t": 4}}
        >>> assignment_value(weights, {"e": 2, "t": 1})
        19
        >>> assignment_value({"c1": {"a": 5, "b": 4}, "c2": {"a": 5}}, {"a": 1, "b": 1})
        9
    """
    clean = {c: {r: w for r, w in row.items() if w > 0} for c, row in weights.items()}
    if any(len(row) > 1 for row in clean.values()):
        return _flow_value({c: row for c, row in clean.items() if row}, caps)
    by_reading: dict[str, list[int]] = {}
    for row in clean.values():
        for reading, w in row.items():
            by_reading.setdefault(reading, []).append(w)
    return sum(
        sum(sorted(ws, reverse=True)[: _cap(caps, r, len(clean))]) for r, ws in by_reading.items()
    )


def _cap(caps: Mapping[str, int] | None, reading: str, default: int) -> int:
    return default if caps is None else caps.get(reading, 0)


def ceiling(
    gold: Sequence[GoldRun],
    predicted: Runs,
    language: str,
    *,
    nulls: bool,
    caps: Mapping[str, int] | None,
    vocabulary: frozenset[str] | None,
) -> tuple[int, int, int]:
    """Return (actual hits, ceiling hits, graded elements) of one baseline job.

    Example:
        >>> from replication.grading.gold import GoldElement
        >>> pair = (GoldElement(0, 1, "1", "a", "letter"), GoldElement(1, 2, "2", "b", "letter"))
        >>> rows = ((0, 1, "1", "a", "letter"), (1, 2, "2", "a", "letter"))
        >>> run = GoldRun("12", pair, "ab")
        >>> ceiling([run], (rows,), "it", nulls=True, caps=None, vocabulary=None)
        (1, 2, 2)
    """
    hits, total = occurrence_counts(gold, predicted, language)
    best = assignment_value(
        ceiling_weights(gold, predicted, nulls=nulls, vocabulary=vocabulary), caps
    )
    if hits > best:
        raise ValueError(f"actual hits {hits} exceed the ceiling {best}")
    return hits, best, total
