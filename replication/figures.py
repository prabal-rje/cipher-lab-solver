# pyright: reportUnknownMemberType=false
# matplotlib's stubs leave **kwargs untyped, so most Axes members look partly unknown.
"""Figures 4 and C1 of the paper, drawn at the full text width (6.30 in).

File map:

- Values: ``Point``; ``FourRow`` and ``figure_four_rows`` (Figure 4); ``NoiseSeries``,
  ``StartSeries``, ``FigureC1`` and ``figure_c1_data`` (Figure C1); ``figure_data`` (the
  JSON record that the checks read).
- Drawing: ``draw_figure_four`` and ``draw_figure_c1``; ``style.save_pdf`` writes them.
- ``min_font_size``: the smallest visible text of a figure.

The full row and the Segment before Joint EM row of Figure 4 and the 0% points of
Figure C1(a) use the Table 2 cells. The Ceva 5% and 10% rows of Figure 4 are the Joint EM
points of Figure C1(a). A baseline of Figure C1(a) keeps its winning cut, or the small
version of that cut where it scores higher. Every value is a median over the seeds;
whiskers span the minimum and the maximum.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from attrs import frozen
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from benchmarks.paper_suite import store
from benchmarks.paper_suite.matrix import ABLATION_ARCHIVES
from benchmarks.paper_suite.spec import (
    HOME_CORPUS,
    SMALL_CUT,
    Ablation,
    Archive,
    Block,
    Corpus,
    Cut,
    Solver,
)
from replication.style import (
    BLUE,
    BLUE_BG,
    BLUE_LIGHT,
    CRIMSON,
    CRIMSON_LIGHT,
    GRAY,
    GRID,
    INK,
    MIN_POINTS,
    RULE,
    WIDTH_IN,
    ZEBRA,
    figure_style,
)
from replication.tables import NAMES, Cell, Results, cell_where, char_accuracy, main_cell

__all__ = [
    "FOUR_ARCHIVES",
    "NOISE_RATES",
    "FigureC1",
    "FourRow",
    "NoiseSeries",
    "Point",
    "StartSeries",
    "draw_figure_c1",
    "draw_figure_four",
    "figure_c1_data",
    "figure_data",
    "figure_four_rows",
    "min_font_size",
]

FOUR_ARCHIVES: tuple[Archive, ...] = ABLATION_ARCHIVES
NOISE_RATES: tuple[int, ...] = (0, 5, 10, 15)

type Selector = Callable[[Results, Archive], Cell | None]
type Kind = Literal["baseline", "header", "row"]


@frozen
class Point:
    """Median, minimum and maximum over the runs of one plotted cell."""

    median: float
    low: float
    high: float
    runs: int


def _point(cell: Cell | None) -> Point | None:
    return None if cell is None else Point(cell.median, cell.low, cell.high, len(cell.values))


# === Figure 4 values ===


@frozen
class FourRow:
    """One row of Figure 4: one point per archive of ``FOUR_ARCHIVES`` (none for headers)."""

    kind: Kind
    label: str
    points: tuple[Point | None, ...]


def _main(solver: Solver) -> Selector:
    def select(results: Results, archive: Archive) -> Cell | None:
        return main_cell(results, archive, solver, char_accuracy)

    return select


def _ablation(
    ablation: str = "full", lm_order: int = 3, corpus: Corpus | None = None, noise: int = 0
) -> Selector:
    def select(results: Results, archive: Archive) -> Cell | None:
        conditions = {
            "block": str(Block.ABL),
            "archive": str(archive),
            "solver": str(Solver.JOINT),
            "ablation": ablation,
            "lm_order": lm_order,
            "corpus": str(corpus or HOME_CORPUS[archive]),
            "noise_pct": noise,
            "effort": 100,
        }
        return cell_where(results, char_accuracy, conditions)

    return select


def _effort(starts: int) -> Selector:
    def select(results: Results, archive: Archive) -> Cell | None:
        conditions = {
            "block": str(Block.MAIN),
            "archive": str(archive),
            "solver": str(Solver.JOINT),
            "noise_pct": 0,
            "effort": starts,
        }
        return cell_where(results, char_accuracy, conditions)

    return select


_FOUR: tuple[tuple[Kind, str, Selector | None], ...] = (
    ("baseline", "Full Joint EM (3-gram, 100 starts)", _main(Solver.JOINT)),
    ("header", "Model components", None),
    ("row", "No consistency penalty", _ablation("no_consistency")),
    ("row", "No cipher element length penalty", _ablation("no_length_penalty")),
    ("row", "No support for nulls or word breaks", _ablation("no_nulls_or_word_breaks")),
    ("row", "Segment before Joint EM", _main(Solver.SEG)),
    ("row", "2-gram language model", _ablation(lm_order=2)),
    ("header", "Search effort (random starts)", None),
    ("row", "32 starts", _effort(32)),
    ("row", "16 starts", _effort(16)),
    ("row", "4 starts", _effort(4)),
    ("row", "1 start", _effort(1)),
    ("header", "Noise and LM mismatch", None),
    ("row", "5% glyph errors", _ablation(noise=5)),
    ("row", "10% glyph errors", _ablation(noise=10)),
    ("row", "Different dialect (Venetian LM)", _ablation(corpus=Corpus.IT_VENETIAN)),
    ("row", "Different language (French LM)", _ablation(corpus=Corpus.FR)),
)


def figure_four_rows(results: Results) -> tuple[FourRow, ...]:
    """Return the Figure 4 rows, in drawing order."""
    return tuple(
        FourRow(
            kind,
            label,
            () if select is None else tuple(_point(select(results, a)) for a in FOUR_ARCHIVES),
        )
        for kind, label, select in _FOUR
    )


# === Figure C1 values ===


@frozen
class NoiseSeries:
    """One solver of Figure C1(a): one point per rate of ``NOISE_RATES``."""

    solver: Solver
    label: str
    points: tuple[Point | None, ...]


@frozen
class StartSeries:
    """One LM order of Figure C1(b): (score rank, accuracy) per start, and the true key.

    ``true_key`` is the rank position of the true key's ``L(d)`` among the starts.
    """

    label: str
    lm_order: int
    points: tuple[tuple[int, float], ...]
    true_key: float | None


@frozen
class FigureC1:
    """Both panels of Figure C1."""

    noise: tuple[NoiseSeries, ...]
    starts: tuple[StartSeries, ...]


_NOISE_LABELS: Mapping[Solver, str] = {
    Solver.JOINT: "Joint EM",
    Solver.SEG: "Segment before Joint EM",
    Solver.CTTS: "CTTS",
    Solver.CT2: "CrypTool 2",
}


def _noise_cell(results: Results, solver: Solver, rate: int) -> Cell | None:
    ceva = Archive.CEVA
    if rate == 0:
        return main_cell(results, ceva, solver, char_accuracy)
    if solver == Solver.JOINT:
        block = Block.ABL if rate in (5, 10) else Block.NOISE
        conditions: dict[str, object] = {
            "block": str(block),
            "archive": str(ceva),
            "solver": str(solver),
            "ablation": "full",
            "lm_order": 3,
            "corpus": str(HOME_CORPUS[ceva]),
            "noise_pct": rate,
            "effort": 100,
        }
        return cell_where(results, char_accuracy, conditions)
    winner = results.winners.get(f"{solver}.{ceva}")
    if winner is None:
        return None
    order = winner.get("order")
    conditions = {"block": str(Block.NOISE), "archive": str(ceva), "solver": str(solver)}
    conditions.update(noise_pct=rate, effort=100)
    cut = Cut(str(winner.get("cut")))
    cells = [
        cell_where(
            results,
            char_accuracy,
            conditions,
            cut=str(option),
            order=order if isinstance(order, int) else None,
        )
        for option in (cut, SMALL_CUT.get(cut, cut))
    ]
    return max((c for c in cells if c is not None), key=lambda c: c.median, default=None)


def _number(record: Mapping[str, object], key: str) -> float | None:
    value = record.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _true_key(results: Results, lm_order: int) -> float | None:
    for row in results.rows:
        ceva = row.get("archive") == Archive.CEVA and row.get("block") == Block.TRUEKEY
        if ceva and row.get("lm_order") == lm_order and "true_key" in row:
            return _number(store.as_record(row["true_key"]), "lower_bound")
    return None


def _source_job(results: Results, lm_order: int, seed: int) -> str | None:
    """Return the job ID of the Ceva Joint EM row whose starts Figure C1(b) ranks."""
    conditions: dict[str, object] = {
        "block": str(Block.MAIN if lm_order == 3 else Block.ABL),
        "archive": str(Archive.CEVA),
        "solver": str(Solver.JOINT),
        "ablation": str(Ablation.FULL),
        "lm_order": lm_order,
        "corpus": str(HOME_CORPUS[Archive.CEVA]),
        "noise_pct": 0,
        "seed": seed,
        "effort": 100,
    }
    found = (
        row.get("job_id")
        for row in results.rows
        if all(row.get(name) == value for name, value in conditions.items())
    )
    return next((job_id for job_id in found if isinstance(job_id, str)), None)


def _start_series(
    results: Results, start_rows: Sequence[Mapping[str, object]], lm_order: int, seed: int
) -> StartSeries:
    source = _source_job(results, lm_order, seed)
    ranked = [
        row
        for row in start_rows
        if source is not None and row.get("job_id") == source and isinstance(row.get("rank"), int)
    ]
    points = sorted(
        (int(str(row["rank"])), accuracy)
        for row in ranked
        if (accuracy := _number(row, "char_accuracy")) is not None
    )
    bounds = [b for row in ranked if (b := _number(row, "lower_bound")) is not None]
    truth = _true_key(results, lm_order)
    position = None if truth is None or not bounds else 0.5 + sum(b < truth for b in bounds)
    return StartSeries(f"{lm_order}-gram", lm_order, tuple(points), position)


def figure_c1_data(
    results: Results, start_rows: Sequence[Mapping[str, object]], seed: int
) -> FigureC1:
    """Return both panels of Figure C1 (Ceva; the per-start panel uses ``seed``)."""
    noise = tuple(
        NoiseSeries(
            solver,
            _NOISE_LABELS[solver],
            tuple(_point(_noise_cell(results, solver, rate)) for rate in NOISE_RATES),
        )
        for solver in (Solver.JOINT, Solver.SEG, Solver.CTTS, Solver.CT2)
    )
    starts = tuple(_start_series(results, start_rows, order, seed) for order in (3, 2))
    return FigureC1(noise, starts)


def _point_json(point: Point | None) -> dict[str, object] | None:
    if point is None:
        return None
    return {"median": point.median, "low": point.low, "high": point.high, "runs": point.runs}


def figure_data(rows: Sequence[FourRow], c1: FigureC1) -> dict[str, object]:
    """Return the plotted values as one JSON record (``figure-data.json``)."""
    four = [
        {"kind": row.kind, "label": row.label, "points": [_point_json(p) for p in row.points]}
        for row in rows
    ]
    starts = [
        {
            "label": s.label,
            "lm_order": s.lm_order,
            "points": [list(p) for p in s.points],
            "true_key": s.true_key,
        }
        for s in c1.starts
    ]
    noise = {str(s.solver): [_point_json(p) for p in s.points] for s in c1.noise}
    return {
        "figure_four": {"columns": [str(a) for a in FOUR_ARCHIVES], "rows": four},
        "figure_c1": {"rates": list(NOISE_RATES), "noise": noise, "starts": starts},
    }


# === Drawing ===


def _positions(rows: Sequence[FourRow]) -> list[float]:
    ys: list[float] = []
    y = 0.0
    for index, row in enumerate(rows):
        if index:
            after_header = rows[index - 1].kind == "header"
            y += 0.90 if row.kind == "header" else 0.78 if after_header else 0.94
        ys.append(y)
    return ys


_WIDE = 30.0  # a label to the left of a wider range could touch the axis


def _absent(ax: Axes, y: float) -> None:
    ax.text(2.0, y, "n/a", va="center", ha="left", color=GRAY, fontsize=9.0, zorder=5)


def _value_label(ax: Axes, point: Point, y: float, color: str, background: str) -> None:
    style = {"facecolor": background, "edgecolor": "none", "pad": 0.3}
    right = point.high <= 55 or point.high - point.low > _WIDE
    x, align = (point.high + 5.8, "left") if right else (point.low - 5.8, "right")
    text = f"{point.median:.1f}"
    ax.text(x, y, text, va="center", ha=align, color=color, fontsize=9.0, zorder=5, bbox=style)


def _whisker(ax: Axes, point: Point, y: float, color: str) -> None:
    if point.high > point.low:
        ax.hlines(y, point.low, point.high, color=color, linewidth=1.8, zorder=2)
        ax.vlines([point.low, point.high], y - 0.15, y + 0.15, color=color, linewidth=1.1)


def _baseline(ax: Axes, point: Point | None, y: float) -> None:
    ax.axhspan(y - 0.45, y + 0.45, color=BLUE_BG, zorder=0)
    if point is None:
        _absent(ax, y)
        return
    ax.axvline(point.median, color=BLUE, linestyle="--", linewidth=1.0, alpha=0.65, zorder=1)
    _whisker(ax, point, y, BLUE)
    ax.plot(point.median, y, marker="D", markersize=5.4, color=BLUE, zorder=4)
    _value_label(ax, point, y, BLUE, BLUE_BG)


def _measured(ax: Axes, point: Point | None, y: float, background: str) -> None:
    if point is None:
        _absent(ax, y)
        return
    _whisker(ax, point, y, CRIMSON_LIGHT)
    ax.plot(point.median, y, marker="o", markersize=4.9, color=CRIMSON, zorder=4)
    _value_label(ax, point, y, CRIMSON, background)


def _frame(ax: Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(axis="both", length=3, color=GRAY)


def _four_column(
    ax: Axes, rows: Sequence[FourRow], ys: Sequence[float], column: int, title: str
) -> None:
    ax.set_title(title, fontweight="bold", pad=5, fontsize=10.5)
    ax.set_xlim(-3, 105)
    ax.set_ylim(ys[-1] + 0.52, -0.58)
    ax.set_xticks([0, 50, 100], ["0", "50", "100"], fontsize=9.2)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.75, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    _frame(ax)
    band = 0
    for row, y in zip(rows, ys, strict=True):
        match row.kind:
            case "header":
                band = 0
            case "baseline":
                _baseline(ax, row.points[column], y)
            case "row":
                background = ZEBRA if band % 2 else "white"
                if band % 2:
                    ax.axhspan(y - 0.43, y + 0.43, color=ZEBRA, zorder=0)
                band += 1
                _measured(ax, row.points[column], y, background)


def _row_labels(axes: Sequence[Axes], rows: Sequence[FourRow], ys: Sequence[float]) -> None:
    first = axes[0]
    first.set_yticks(list(ys), [row.label for row in rows])
    for label, row in zip(first.get_yticklabels(), rows, strict=True):
        label.set_fontsize(9.3 if row.kind == "baseline" else 9.2)
        if row.kind != "row":
            label.set_fontweight("bold")
        if row.kind == "header":
            label.set_fontstyle("italic")
            label.set_color(INK)
    for ax in axes:
        for tick, row in zip(ax.yaxis.get_major_ticks(), rows, strict=False):
            if row.kind == "header":
                tick.tick1line.set_visible(False)


def _rules(figure: Figure, ax: Axes, rows: Sequence[FourRow], ys: Sequence[float]) -> None:
    for index, row in enumerate(rows):
        if row.kind == "header" and index:
            middle = 0.5 * (ys[index - 1] + ys[index])
            shown = ax.transData.transform((0.0, middle))
            placed = figure.transFigure.inverted().transform(shown)
            height = float(placed[1])
            line = Line2D(
                [0.012, 0.988],
                [height, height],
                transform=figure.transFigure,
                color=RULE,
                linewidth=0.9,
                zorder=3,
            )
            figure.add_artist(line)


def _stamp(figure: Figure, ax: Axes) -> None:
    ax.text(
        0.5,
        0.5,
        "PARTIAL",
        transform=figure.transFigure,
        ha="center",
        va="center",
        fontsize=40,
        color=GRAY,
        alpha=0.18,
        rotation=20,
        zorder=10,
    )


def draw_figure_four(rows: Sequence[FourRow], *, partial: bool = False) -> Figure:
    """Draw Figure 4 (6.30 x 3.84 in): one column per archive of ``FOUR_ARCHIVES``."""
    with figure_style():
        figure = Figure(figsize=(WIDTH_IN, 3.84))
        grid = {"width_ratios": [1.0, 1.0, 1.0], "wspace": 0.14}
        axes: list[Axes] = list(figure.subplots(1, 3, sharey=True, gridspec_kw=grid))
        figure.subplots_adjust(left=0.355, right=0.988, top=0.912, bottom=0.108)
        ys = _positions(rows)
        for column, (ax, archive) in enumerate(zip(axes, FOUR_ARCHIVES, strict=True)):
            _four_column(ax, rows, ys, column, NAMES[archive])
        _row_labels(axes, rows, ys)
        _rules(figure, axes[0], rows, ys)
        axes[1].set_xlabel("Character accuracy (%)", fontweight="bold", fontsize=10.0, color=INK)
        if partial:
            _stamp(figure, axes[0])
    return figure


_NOISE_STYLE: Mapping[Solver, tuple[str, str, str, float, float]] = {
    Solver.JOINT: (BLUE, "-", "o", 5.2, 1.8),
    Solver.SEG: (BLUE_LIGHT, "--", "s", 4.8, 1.6),
    Solver.CTTS: (CRIMSON, "-.", "^", 5.0, 1.5),
    Solver.CT2: (GRAY, ":", "x", 5.2, 1.5),
}
_START_STYLE: Mapping[int, tuple[str, str, float, float]] = {
    3: (BLUE, "o", 14.0, 0.82),
    2: (CRIMSON, "^", 16.0, 0.68),
}


def _empty(ax: Axes, text: str) -> None:
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=GRAY)


def _percent_axis(ax: Axes, top: float) -> None:
    ax.set_ylabel("Character accuracy (%)")
    ax.set_ylim(-3, top)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(True, linestyle=":", linewidth=0.75, color=GRID, zorder=0)
    _frame(ax)


def _legend(
    ax: Axes,
    loc: Literal["upper right", "upper left"],
    anchor: tuple[float, float] | None = None,
) -> None:
    ax.legend(
        loc=loc,
        bbox_to_anchor=anchor,
        frameon=True,
        facecolor="white",
        edgecolor="#D0D5DC",
        framealpha=0.96,
        fontsize=9.0,
        borderpad=0.3,
        labelspacing=0.2,
        handlelength=1.7,
        handletextpad=0.4,
    )


def _noise_panel(ax: Axes, series: Sequence[NoiseSeries]) -> None:
    drawn = 0
    for s in series:
        xs = [rate for rate, p in zip(NOISE_RATES, s.points, strict=True) if p is not None]
        ys = [p.median for p in s.points if p is not None]
        if not xs:
            continue
        color, line, marker, size, width = _NOISE_STYLE[s.solver]
        ax.plot(
            xs,
            ys,
            color=color,
            linestyle=line,
            linewidth=width,
            marker=marker,
            markersize=size,
            markeredgewidth=1.4 if marker == "x" else 1.0,
            label=s.label,
            zorder=4 if s.solver == Solver.JOINT else 3,
        )
        drawn += 1
    ax.set_title("(a) Glyph errors on Ceva", fontweight="bold", pad=6)
    ax.set_xlabel("Glyph error rate (%)")
    ax.set_xlim(-0.8, 15.8)
    ax.set_xticks(list(NOISE_RATES))
    _percent_axis(ax, 114)
    if drawn:
        _legend(ax, "upper right", (1.0, 1.02))
    else:
        _empty(ax, "No Ceva runs in this plan")


def _rank_ticks(total: int) -> list[int]:
    if total < 25:
        return list(range(1, max(total, 1) + 1))
    return [1, *range(25, total + 1, 25)]


def _starts_panel(ax: Axes, series: Sequence[StartSeries]) -> None:
    total = max((len(s.points) for s in series), default=0)
    for s in series:
        if not s.points:
            continue
        color, marker, size, alpha = _START_STYLE[s.lm_order]
        ranks = [rank for rank, _ in s.points]
        accuracy = [value for _, value in s.points]
        ax.scatter(ranks, accuracy, s=size, color=color, marker=marker, alpha=alpha, label=s.label)
    ax.set_title("(b) Starts ranked by score", fontweight="bold", pad=6)
    ax.set_xlabel(f"Score rank (1 = worst, {total} = best)" if total else "Score rank")
    ax.set_xlim(0, total + 3)
    ax.set_xticks(_rank_ticks(total))
    _percent_axis(ax, 105)
    if total:
        _legend(ax, "upper left")
    else:
        _empty(ax, "No per-start runs in this plan")


def draw_figure_c1(data: FigureC1, *, partial: bool = False) -> Figure:
    """Draw Figure C1 (6.30 x 2.52 in): noise on Ceva and the ranked starts."""
    with figure_style():
        figure = Figure(figsize=(WIDTH_IN, 2.52))
        grid = {"width_ratios": [1.0, 1.0], "wspace": 0.28}
        left, right = figure.subplots(1, 2, gridspec_kw=grid)
        figure.subplots_adjust(left=0.095, right=0.985, top=0.875, bottom=0.195)
        _noise_panel(left, data.noise)
        _starts_panel(right, data.starts)
        if partial:
            _stamp(figure, left)
    return figure


def min_font_size(figure: Figure) -> float:
    """Return the smallest point size of the visible text in a figure.

    Example:
        >>> min_font_size(draw_figure_c1(FigureC1((), ()))) >= MIN_POINTS
        True
    """
    sizes = [
        text.get_fontproperties().get_size_in_points()
        for text in figure.findobj(Text)
        if text.get_visible() and text.get_text().strip()
    ]
    return min(sizes, default=MIN_POINTS)
