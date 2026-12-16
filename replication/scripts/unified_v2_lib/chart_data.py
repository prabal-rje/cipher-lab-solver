"""Fill the numerical blocks of the standalone plots from the same data as the tables."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from math import isclose, log
from pathlib import Path
from statistics import median
from typing import Final

from .aggregators import ExportBundle, NoiseCurvePoint
from .comparisons import Record, entries, number, record
from .receipts import is_obj_list

FIGURES: Final = Path(__file__).resolve().parents[2] / "output" / "figures"
NOISE: Final = "noise-robustness-sample"
SEARCH: Final = "sec6-diagnostics-sample"


def _replace(source: str, key: str, lines: Sequence[str]) -> str:
    r"""Replace exactly one identified block, leaving the layout alone.

    Examples:
        >>> _replace("% Begin data: a\nold\n% End data: a", "a", ["new"]).splitlines()[1]
        'new'
    """
    start, end = f"% Begin data: {key}\n", f"% End data: {key}"
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError(f"Expected one block for {key}")
    head, rest = source.split(start)
    _, tail = rest.split(end)
    return head + start + "\n".join(lines) + "\n" + end + tail


def _locations(curve: Sequence[NoiseCurvePoint], left: int, right: int) -> dict[int, float]:
    # Even spacing keeps the low corruption rates separate on paper.
    levels = sorted({p.noise_pct for p in curve})
    return {k: left + (i + 0.5) * (right - left) / len(levels) for i, k in enumerate(levels)}


def _noise_values(
    curve: Sequence[NoiseCurvePoint], centers: dict[int, float], kind: int, offset: int
) -> list[str]:
    out: list[str] = []
    for item in curve:
        data = item.all_occ
        if data.mean is None or data.min_val is None or data.max_val is None:
            continue
        x = centers[item.noise_pct] + offset
        stats = (data.min_val, data.mean, data.max_val)
        out.append(f"showPoint({x:g},{kind}," + ",".join(f"{v * 100:.12f}" for v in stats) + ");")
    return out


def _ticks(centers: dict[int, float]) -> list[str]:
    return [rf"centered(btex \figLabel{{{k}\%}} etex,{x:g},4);" for k, x in centers.items()]


def noise_source(bundle: ExportBundle) -> str:
    """Return the source for Figure E1 with one mean and range per setting.

    Args:
        bundle: Full set of measured percentages or an isolated partial preview.

    Examples:
        >>> _ticks({5: 120.0})[0].endswith("120,4);")
        True
    """
    source = (FIGURES / f"{NOISE}.tex").read_text(encoding="utf-8")
    a = _locations(bundle.l5_noise_curve, 35, 224)
    b = _locations(bundle.l1_v2_noise_curve, 257, 451)
    mixed = [r for r in bundle.l5_noise_curve if r.noise_pct != 5]
    five = [r for r in bundle.l5_noise_curve if r.noise_pct == 5]
    lines = [
        *_ticks(a),
        *_ticks(b),
        *_noise_values(mixed, a, 1, 0),
        *_noise_values(five, a, 1, -5),
        *_noise_values(bundle.l5_insertions, a, 4, 5),
        *_noise_values(bundle.l1_v2_noise_curve, b, 1, -9),
        *_noise_values(bundle.l1_ctts_noise_curve, b, 2, 0),
        *_noise_values(bundle.l1_ct2_noise_curve, b, 3, 9),
    ]
    return _replace(source, "errors", lines)


_LEVELS: Final = (3.0, 5.0, 6.5, 8.0, 20.0)
_CONDITIONS: Final = ("codes2", "codes4", "hidden2", "jumbled")


def _measured_median(item: Record, key: str) -> float:
    """Check the plotted median against the individual test counts.

    Examples:
        >>> sample = {"values": [1., 0., 0.5, 1., 0.], "median": .5}
        >>> _measured_median(sample, "hidden2")
        0.5
        >>> _measured_median(sample, "jumbled")
        Traceback (most recent call last):
        ...
        ValueError: Need 10 runs for jumbled
    """
    count = 10 if key == "jumbled" else 5
    raw = item["values"]
    if not is_obj_list(raw) or len(raw) != count:
        raise ValueError(f"Need {count} runs for {key}")
    values = [float(str(v)) for v in raw]
    if any(not 0 <= v <= 1 for v in values):
        raise ValueError(f"Invalid test accuracy for {key}")
    observed = median(values)
    if number(item, "median") != observed:
        raise ValueError(f"Wrong median for {key}")
    return observed


def _grid(block: Record) -> list[str]:
    """Use the 15 observed medians without interpolating missing conditions.

    Examples:
        >>> _grid({"grid": []})
        Traceback (most recent call last):
        ...
        ValueError: Expected 15 distinct experimental conditions
    """
    data = entries(block, "grid")
    cells = {(d["condition"], number(d, "target")): d for d in data}
    if len(data) != 15 or len(cells) != len(data):
        raise ValueError("Expected 15 distinct experimental conditions")
    points: list[str] = []
    for i, key in enumerate(_CONDITIONS, 1):
        for j, level in enumerate(_LEVELS, 1):
            if (key, level) in cells:
                pct = 100 * _measured_median(cells[key, level], key)
                points.append(f"mark({j},{i},{pct:.12f});")
    if len(points) != 15:
        raise ValueError("Incomplete operating conditions")
    return points


def _drift(data: Record, order: int) -> list[str]:
    labels: list[str] = []
    for prefix in ("true", "noisy"):
        before, after = (
            number(record(data, "0", f"{prefix}_{state}", "grade"), "accuracy") * 100
            for state in ("initial", "fit")
        )
        text = rf"{before:.1f}\%\enspace$\to$\enspace\textbf{{{after:.1f}\%}}"
        labels.append(rf"drift({order},{int(prefix == 'noisy')},btex \figLabel{{{text}}} etex);")
    return labels


def _point(item: Record, order: int) -> str:
    """Keep every coordinate and reject starts inconsistent with the caption.

    Examples:
        >>> _point(dict(index=1, updates=500, delta_lower_bpg=0, accuracy=1), 6)
        Traceback (most recent call last):
        ...
        ValueError: Check Figure 5 caption for start 1
    """
    x = number(item, "delta_lower_bpg")
    y = number(item, "accuracy") * 100
    left, right = (-0.315, 0.050) if order == 6 else (-0.094, 0.064)
    if not (left <= x <= right and 0 <= y <= 100):
        raise ValueError(f"Adjust plot limits for {order}-gram start {item['index']}: {x}, {y}")
    if item["updates"] != 1000 or item["status"] != "capped":
        raise ValueError(f"Check Figure 5 caption for start {item['index']}")
    return f"pointAt({order},{x:.15f},{y:.3f}); % {item['index']}"


def _above(job: Record, rows: Sequence[Record]) -> list[Record]:
    """Count starts whose full intervals lie above the initial true key.

    Use the same comparison as Table E1. The shaded region has this meaning
    only when no interval overlaps the reference.

    Examples:
        >>> scores = {"L": 1., "H": 2.}
        >>> job = {"0": {"true_initial": {"score": scores}}, "scatter": {"above": [1]}}
        >>> picked = _above(job, [dict(index=1, L=3, H=4), dict(index=2, L=-1, H=0)])
        >>> [item["index"] for item in picked]
        [1]
        >>> _above(job, [dict(index=1, L=1.5, H=3)])
        Traceback (most recent call last):
        ...
        ValueError: Cannot label overlaps as keys above or below the true key
    """
    reference = record(job, "0", "true_initial", "score")
    higher = [r for r in rows if number(r, "L") > number(reference, "H")]
    below = sum(number(r, "H") < number(reference, "L") for r in rows)
    if len(higher) + below != len(rows):
        raise ValueError("Cannot label overlaps as keys above or below the true key")
    if not higher or [r["index"] for r in higher] != record(job, "scatter")["above"]:
        raise ValueError("Check the comparison with the initial true key in Table E1")
    return higher


def _callout(job: Record, rows: Sequence[Record], order: int) -> str:
    """Label the observed range above the reference or the overall maximum.

    Examples:
        >>> scores = {"L": 1., "H": 2.}
        >>> job = {"0": {"true_initial": {"score": scores}}, "scatter": {"above": [1, 2]}}
        >>> group = [dict(index=1, L=4, H=5, accuracy=.99), dict(index=2, L=3, H=4, accuracy=.982)]
        >>> "98.2--99.0" in _callout(job, group, 6)
        True
        >>> "85.8" in _callout(job, [dict(r, accuracy=.858) for r in group], 2)
        True
    """
    higher = _above(job, rows)
    group = [100 * number(r, "accuracy") for r in higher]
    peak = max(100 * number(r, "accuracy") for r in rows)
    if order == 6:
        label = rf"All \textbf{{{min(group):.1f}--{max(group):.1f}\%}} accurate"
    elif peak < 90 and peak == max(group):
        label = rf"Best \textbf{{{peak:.1f}\%}}, none $\geq$ 90\%"
    else:
        raise ValueError("Review the 2-gram accuracy annotation and accompanying text")
    return rf"callout({order},{len(group)},btex \figLabel{{{label}}} etex);"


def _check_scatter(job: Record, rows: Sequence[Record]) -> None:
    """Check the reference score, glyph denominator and stopping labels together."""
    if [r["index"] for r in rows] != list(range(100)):
        raise ValueError("Expected every random start in order")
    counts = Counter(str(r["status"]) for r in rows)
    if counts != record(job, "scatter", "end") or set(counts) - {"capped", "stationary"}:
        raise ValueError("Inconsistent stopping counts")
    baseline = number(record(job, "0", "true_initial", "score"), "L")
    scale = number(job, "n") * log(2.0)
    for item in rows:
        value = (number(item, "L") - baseline) / scale
        if not isclose(number(item, "delta_lower_bpg"), value, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"Wrong score difference for start {item['index']}")


def _scatter(block: Record, source: str) -> str:
    matches = record(block, "matched")
    points: list[str] = []
    labels: list[str] = []
    callouts: list[str] = []
    for order in (6, 2):
        job = record(matches, f"lampeter_101_{order}")
        rows = entries(record(job, "scatter"), "points")
        _check_scatter(job, rows)
        points.extend(_point(d, order) for d in rows)
        labels.extend(_drift(job, order))
        callouts.append(_callout(job, rows, order))
    source = _replace(source, "scatter", points)
    source = _replace(source, "drift", labels)
    return _replace(source, "callouts", callouts)


def search_source(bundle: ExportBundle) -> str:
    """Plot all starts and label scores relative to the initial true key.

    Args:
        bundle: Experiment tables and independently graded search results.

    Examples:
        >>> _CONDITIONS[-1]
        'jumbled'
    """
    source = (FIGURES / f"{SEARCH}.tex").read_text(encoding="utf-8")
    if bundle.control_results is None:
        return source
    block = record(bundle.control_results, "extension")
    return _scatter(block, _replace(source, "grid", _grid(block)))


def verify_figure_data(bundle: ExportBundle) -> None:
    """Check the published numerical blocks without writing any output.

    Examples:
        >>> SEARCH.endswith("sample")
        True
    """
    if bundle.control_results is None:
        raise ValueError("Missing graded controls")
    for stem, expected in ((NOISE, noise_source(bundle)), (SEARCH, search_source(bundle))):
        if (FIGURES / f"{stem}.tex").read_text(encoding="utf-8") != expected:
            raise ValueError(f"Stale data in {stem}.tex. Rebuild with --publish-figures.")
