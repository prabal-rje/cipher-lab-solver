"""Format search diagnostics, with a common denominator for each comparison."""

from __future__ import annotations

from statistics import median
from typing import cast

Row = dict[str, object]


def _get(d: Row, *names: str) -> Row:
    for key in names:
        d = cast(Row, d[key])
    return d


def _number(d: Row, key: str) -> float:
    x = d[key]
    assert type(x) in (float, int)
    return float(str(x))


def _row(*cells: object) -> str:
    return "    " + " & ".join(map(str, cells)) + r" \\"


def _span(x: list[float], digits: int) -> str:
    """Use a comma between signed limits to avoid an ambiguous chain of minus signs.

    Examples:
        >>> _span([1.25, -2.5], 2)
        '$[-2.50, 1.25]$'
    """
    limits = (min(x), max(x)) if len(x) > 1 else x
    values = [f"{v:.{digits}f}" for v in limits]
    return "$" + ("[" + ", ".join(values) + "]" if len(x) > 1 else values[0]) + "$"


def _pair(data: Row, tag: str, order: int, p: str) -> str:
    names = ["ceva"] if tag == "Ceva" else [f"lampeter_{k}_{order}" for k in range(101, 107)]
    results = [_get(data, k, p) for k in names]
    changes = [_get(r, "fitted_difference") for r in results]
    scores = [
        median(100 * _number(_get(r, channel, "grade"), "accuracy") for r in results)
        for channel in ("true_initial", "true_fit", "noisy_initial", "noisy_fit")
    ]
    return _row(
        r"\cipher{" + tag + "}",
        f"{order}-gram",
        p,
        *(f"{v:.1f}" for v in scores),
        _span([_number(x, "delta_pp") for x in changes], 1),
        _span([_number(x, "guaranteed_min_bpg") for x in changes], 4),
    )


def _scatter(data: Row, order: int) -> str:
    rows = _get(data, f"lampeter_101_{order}", "scatter")
    raw = _get(rows, "original_120")
    assert raw["original"] == raw["replay"] == {"capped": 100}
    final = _get(rows, "end")
    assert set(final) <= {"stationary", "uncertified", "capped"}
    n = int(str(final.get("stationary", 0)))
    counts = [n, sum(int(str(x)) for x in final.values()) - n]
    assert sum(counts) == 100
    lower = _get(rows, "lower")
    return _row(
        f"{order}-gram",
        *counts,
        *(len(cast(list[int], rows[k])) for k in ("above", "overlap", "below")),
        f"{100 * _number(lower, 'winner_accuracy'):.1f}",
        f"{100 * _number(rows, 'best_accuracy'):.1f}",
        *[f"{_number(lower, k):.2f}" for k in ("pearson", "spearman", "leave_best_out")],
    )


def _confirmation(blind: Row) -> str:
    key = _get(blind, "jobs", "ceva_fixed", "pooled")
    pct = 100 * _number(key, "type_accuracy_orth")
    cells = [r"\textbf{Fixed, matched (\%)}"]
    for k in (4, 5):
        r = _get(blind, "summary", f"l{k}_fixed")
        mean, lo, hi = (100 * _number(r, field) for field in ("mean", "lo", "hi"))
        cells.append(rf"\cipher{{Lampeter}} {k} (all) {mean:.1f} ({lo:.1f}--{hi:.1f})")
    cells.append(r"\cipher{Ceva} (key) " + f"{pct:.1f}")
    return _row(r"\multicolumn{9}{@{}l@{}}{" + r"\quad ".join(cells) + "}")


def _letters(jobs: Row, k: str, title: str) -> str:
    full = _get(jobs, k + "_full")
    languages = (
        (("it", "Italian"), ("de", "German"))
        if k == "branicki"
        else (("fr", "French"), ("la", "Latin"))
    )
    cells: list[str] = []
    for tag, name in languages:
        wrong = _get(jobs, k + "_" + tag)
        assert wrong["original"] == full["original"]
        delta = _number(wrong, "advantage_original_bpg")
        cells.extend([name, str(wrong["agreed"]), "$" + f"{delta:+.2f}" + "$"])
    return _row(
        r"\cipher{" + title + "}",
        full["original"],
        full["agreed"],
        full["exact_overlap"],
        int(_number(full, "changed")),
        *cells,
    )


def diagnostic_panels(extension: Row) -> dict[str, str]:
    """Prepare the additional table panels after all runs have been graded.

    Args:
        extension: Paired, random-start and language comparison results.

    Examples:
        >>> diagnostic_panels({"grid": []})
        {}
    """
    if "matched" not in extension:
        return {}
    data = _get(extension, "matched")
    blind = _get(extension, "blind")
    pairs = (("Lampeter~5", 6), ("Lampeter~5", 2), ("Ceva", 6))
    letters = (
        ("sforza1492", "Sforza-1492"),
        ("branicki", "Branicki--Potocki"),
        ("cosimo", "Cosimo~I"),
    )
    return {
        "scatter": "\n".join(_scatter(data, o) for o in (6, 2)),
        "paired": "\n".join(_pair(data, t, o, p) for t, o in pairs for p in ("0", "0.025")),
        "confirmation": _confirmation(blind),
        "letters": "\n".join(_letters(_get(blind, "jobs"), k, n) for k, n in letters),
    }
