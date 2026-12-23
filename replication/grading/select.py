"""Winning cut and order of each pre-segmented solver and archive.

The winner has the highest median character accuracy over the seeds. Ties go to the
higher minimum, then to the cut order ``unig``, ``w2``, ``pairs``, ``unig_small``,
``w2_small``, then to the lower order. Only main-block rows with no noise and the full
search effort take part.
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping, Sequence

from benchmarks.paper_suite.spec import Archive, Solver

__all__ = ["CUT_ORDER", "PRESEGMENTED", "Cell", "cell_scores", "select_winners"]

CUT_ORDER = ("unig", "w2", "pairs", "unig_small", "w2_small", "given")
PRESEGMENTED = (Solver.SEG, Solver.PLAIN, Solver.CTTS, Solver.CT2)

type Cell = tuple[str, str]
type Option = tuple[str, int]


def _order(row: Mapping[str, object]) -> int:
    value = row.get("ngram_order", row.get("lm_order"))
    if not isinstance(value, int):
        raise ValueError(f"{row.get('job_id')}: no order")
    return value


def _eligible(row: Mapping[str, object]) -> bool:
    return (
        row.get("block") == "main"
        and row.get("noise_pct") == 0
        and row.get("effort") == 100
        and row.get("solver") in PRESEGMENTED
        and isinstance(row.get("char_accuracy"), float)
    )


def cell_scores(rows: Sequence[Mapping[str, object]]) -> dict[Cell, dict[Option, list[float]]]:
    """Group the character accuracy of eligible rows by (solver, archive) and (cut, order).

    Example:
        >>> row = {"block": "main", "noise_pct": 0, "effort": 100, "solver": "seg",
        ...        "archive": "ceva",
        ...        "cut": "w2", "lm_order": 3, "char_accuracy": 50.0}
        >>> cell_scores([row])
        {('seg', 'ceva'): {('w2', 3): [50.0]}}
    """
    cells: dict[Cell, dict[Option, list[float]]] = {}
    for row in filter(_eligible, rows):
        cell = (str(row["solver"]), str(row["archive"]))
        option = (str(row["cut"]), _order(row))
        accuracy = row["char_accuracy"]
        if isinstance(accuracy, float):
            cells.setdefault(cell, {}).setdefault(option, []).append(accuracy)
    return cells


def _rank(option: Option, scores: Sequence[float]) -> tuple[float, float, int, int]:
    cut, order = option
    return (-statistics.median(scores), -min(scores), CUT_ORDER.index(cut), order)


def select_winners(rows: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Return ``winners.json``: the Ceva winners at the top level and every cell winner.

    The five top-level keys appear only when the Ceva cells of all three pre-segmented
    stage-2 solvers have rows.

    Example:
        >>> base = {"block": "main", "noise_pct": 0, "effort": 100, "solver": "ct2"}
        >>> cells = (("w2", 40.0), ("unig", 40.0))
        >>> rows = [{**base, "archive": "bagno", "cut": c, "ngram_order": 3, "char_accuracy": a}
        ...         for c, a in cells]
        >>> select_winners(rows)["cells"]["ct2.bagno"]["cut"]
        'unig'
    """
    cells: dict[str, dict[str, object]] = {}
    for (solver, archive), options in sorted(cell_scores(rows).items()):
        option, scores = min(options.items(), key=lambda item: _rank(*item))
        cells[f"{solver}.{archive}"] = {
            "cut": option[0],
            "order": option[1],
            "median": statistics.median(scores),
            "min": min(scores),
            "max": max(scores),
            "seeds": len(scores),
        }
    out: dict[str, object] = {"cells": cells}
    ceva = {s: cells.get(f"{s}.{Archive.CEVA}") for s in (Solver.SEG, Solver.CTTS, Solver.CT2)}
    seg, ctts, ct2 = ceva[Solver.SEG], ceva[Solver.CTTS], ceva[Solver.CT2]
    if seg is not None and ctts is not None and ct2 is not None:
        out.update(
            seg_cut=seg["cut"],
            ctts_cut=ctts["cut"],
            ctts_order=ctts["order"],
            ct2_cut=ct2["cut"],
            ct2_order=ct2["order"],
        )
    return out
