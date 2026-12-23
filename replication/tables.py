"""LaTeX tables and prose macros of the paper, built from the graded rows.

File map:

- Order and names: ``ARCHIVES`` (row order), ``COLUMNS`` (solver order), display names.
- Metrics of one graded row: ``char_accuracy``, ``key_accuracy``, ``weighted_key``,
  ``element_accuracy`` and ``ceiling_accuracy``.
- Cells: ``Results``, ``Cell``, ``planned_cells``, ``cell_where`` and ``main_cell``.
- Averages and tests over the unsegmented ciphers: ``permutation_p``.
- Tables: ``main_results`` (Table 2), ``cipher_stats`` (B2), ``baseline_breakdown`` (C1),
  ``full_metrics`` (C2), ``ceilings`` (C3), ``own_data`` (C4) and the macros of ``facts``.
- Reading a rendered table back: ``table_rows``, ``plain`` and ``ARCHIVE_OF``.

Table 2 prints the median over the seeds; Table C1 prints the minimum and maximum of the
same runs. A pre-segmented solver uses the cut and order of ``graded/winners.json``. A
cell prints ``--`` where the solver does not apply and ``n/a`` where the plan has no job.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Callable, Mapping, Sequence
from itertools import product

from attrs import frozen

from benchmarks.paper_suite.spec import (
    SEGMENTED,
    UNSEGMENTED,
    Archive,
    Block,
    EmJob,
    Plan,
    SaJob,
    Solver,
)
from replication.grading.select import PRESEGMENTED
from replication.stats import ArchiveStats

__all__ = [
    "ABSENT",
    "ARCHIVES",
    "ARCHIVE_OF",
    "COLUMNS",
    "NAMES",
    "NOT_RUN",
    "Cell",
    "Metric",
    "Results",
    "Row",
    "baseline_breakdown",
    "ceiling_accuracy",
    "ceilings",
    "cell_where",
    "char_accuracy",
    "choice_label",
    "cipher_stats",
    "element_accuracy",
    "facts",
    "full_metrics",
    "key_accuracy",
    "main_cell",
    "main_results",
    "number",
    "own_data",
    "percent",
    "permutation_p",
    "plain",
    "planned_cells",
    "table_rows",
    "weighted_key",
]

type Row = Mapping[str, object]
type Metric = Callable[[Row], float | None]

ARCHIVES: tuple[Archive, ...] = UNSEGMENTED + SEGMENTED
COLUMNS: tuple[Solver, ...] = (Solver.JOINT, Solver.SEG, Solver.PLAIN, Solver.CT2, Solver.CTTS)
NAMES: Mapping[Archive, str] = {
    Archive.CEVA: "Ceva",
    Archive.NUNZIO: "Nunzio",
    Archive.FARNESE: "Farnese",
    Archive.ACCIAIUOLI: "Acciaiuoli",
    Archive.BAGNO: "Bagno",
    Archive.LABBE: "L'Abb\\'e",
    Archive.KAUDERBACH: "Kauderbach",
    Archive.ZODIAC: "Zodiac-408",
    Archive.BORG: "Borg",
    Archive.COPIALE: "Copiale",
}
ARCHIVE_OF: Mapping[str, Archive] = {f"\\cipher{{{name}}}": a for a, name in NAMES.items()}
_HEADERS: Mapping[Solver, str] = {
    Solver.JOINT: "Joint EM",
    Solver.SEG: "Seg.\\ bef.\\ Joint EM",
    Solver.PLAIN: "Plain EM",
    Solver.CT2: "CrypTool~2",
    Solver.CTTS: "CTTS",
}
_LANGUAGES = {"it": "Italian", "fr": "French", "en": "English", "la": "Latin", "de": "German"}
_CUTS = {
    "unig": "Unig",
    "w2": "W2",
    "pairs": "Pairs",
    "unig_small": "Unig$^*$",
    "w2_small": "W2$^*$",
}
_RUN_WORDS = {1: "one run", 2: "two runs", 3: "three runs"}
NOT_RUN = "--"
ABSENT = "n/a"
_NUMBER = re.compile(r"-?\d+(\.\d+)?")
_ROW = re.compile(r"^\s*(\\cipher\{[^}]*\}) & (.*) \\\\\s*$")
_BOLD = re.compile(r"\\textbf\{(.*)\}")
_ACCURACY = "Character accuracy, \\%"
_TIE = 1e-9  # equal sums can differ by rounding


# === Metrics of one graded row ===


def _number(row: Row, key: str) -> float | None:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def _share(row: Row, hits: str, total: str) -> float | None:
    count, size = _number(row, hits), _number(row, total)
    return None if count is None or not size else 100.0 * count / size


def char_accuracy(row: Row) -> float | None:
    """Character accuracy (%) of a row.

    Example:
        >>> char_accuracy({"char_accuracy": 91.5}), char_accuracy({})
        (91.5, None)
    """
    return _number(row, "char_accuracy")


def key_accuracy(row: Row) -> float | None:
    """Key % of a row (regular entries)."""
    return _number(row, "key_accuracy")


def weighted_key(row: Row) -> float | None:
    """Weighted Key % of a row (shared gold weights)."""
    return _number(row, "weighted_key")


def element_accuracy(row: Row) -> float | None:
    """Share (%) of gold elements read right on their exact spans.

    Example:
        >>> element_accuracy({"occurrence_hits": 3, "occurrence_total": 4})
        75.0
    """
    return _share(row, "occurrence_hits", "occurrence_total")


def ceiling_accuracy(row: Row) -> float | None:
    """Single-letter ceiling (%) of a baseline row on the same spans."""
    return _share(row, "ceiling_hits", "ceiling_total")


# === Cells ===


@frozen
class Results:
    """Graded rows and what the tables need besides them.

    ``winners`` maps ``"solver.archive"`` to the winning cut and order. ``planned`` holds
    the main-block cells that the plan runs. ``runs`` is the number of seeds.
    """

    rows: tuple[Row, ...]
    winners: Mapping[str, Mapping[str, object]]
    planned: frozenset[tuple[Archive, Solver]]
    runs: int
    languages: Mapping[Archive, str]
    partial: bool = False


@frozen
class Cell:
    """Values of one table cell, one per seed in seed order, with the winning settings."""

    values: tuple[float, ...]
    cut: str | None = None
    order: int | None = None

    @property
    def median(self) -> float:
        """Median over the seeds."""
        return float(statistics.median(self.values))

    @property
    def low(self) -> float:
        """Minimum over the seeds."""
        return min(self.values)

    @property
    def high(self) -> float:
        """Maximum over the seeds."""
        return max(self.values)


def planned_cells(plan: Plan) -> frozenset[tuple[Archive, Solver]]:
    """Return the (archive, solver) cells of the main block without noise.

    Example:
        >>> from benchmarks.paper_suite.matrix import build_plan
        >>> from benchmarks.paper_suite.spec import INVENTORY_B, Mode
        >>> cells = planned_cells(build_plan(Mode.SMOKE, INVENTORY_B, max_usd=15.0))
        >>> (Archive.BAGNO, Solver.SEG) in cells, (Archive.CEVA, Solver.SEG) in cells
        (True, False)
    """
    return frozenset(
        (job.archive, job.solver)
        for job in plan.jobs
        if isinstance(job, EmJob | SaJob) and job.block == Block.MAIN and job.noise_pct == 0
    )


def _seed(row: Row) -> float:
    return _number(row, "seed") or 0.0


def _order(row: Row) -> int | None:
    value = row.get("ngram_order", row.get("lm_order"))
    return value if isinstance(value, int) else None


def cell_where(
    results: Results,
    metric: Metric,
    conditions: Mapping[str, object],
    *,
    cut: str | None = None,
    order: int | None = None,
) -> Cell | None:
    """Return the cell of the rows whose fields equal ``conditions`` (and the cut and order).

    Example:
        >>> rows = ({"block": "abl", "seed": 1602, "char_accuracy": 60.0},
        ...         {"block": "abl", "seed": 1601, "char_accuracy": 50.0})
        >>> results = Results(rows, {}, frozenset(), 2, {})
        >>> cell_where(results, char_accuracy, {"block": "abl"}).values
        (50.0, 60.0)
    """
    rows = [
        row
        for row in results.rows
        if all(row.get(name) == value for name, value in conditions.items())
        and (cut is None or row.get("cut") == cut)
        and (order is None or _order(row) == order)
    ]
    values = tuple(v for row in sorted(rows, key=_seed) if (v := metric(row)) is not None)
    return Cell(values, cut, order) if values else None


def _winner(results: Results, archive: Archive, solver: Solver) -> tuple[str, int] | None:
    winner = results.winners.get(f"{solver}.{archive}")
    if winner is None:
        return None
    order = winner.get("order")
    if not isinstance(order, int):
        raise ValueError(f"winners.json: {solver}.{archive} has no order")
    return str(winner.get("cut")), order


def main_cell(results: Results, archive: Archive, solver: Solver, metric: Metric) -> Cell | None:
    """Return a Table 2 cell: the main block, no noise, the full search effort.

    A pre-segmented solver keeps only the rows of its winning cut and order.
    """
    conditions = {
        "block": str(Block.MAIN),
        "archive": str(archive),
        "solver": str(solver),
        "noise_pct": 0,
        "effort": 100,
    }
    if solver not in PRESEGMENTED:
        return cell_where(results, metric, conditions)
    winner = _winner(results, archive, solver)
    if winner is None:
        return None
    return cell_where(results, metric, conditions, cut=winner[0], order=winner[1])


# === Rendering ===


def number(value: float, digits: int = 0) -> str:
    """Format a percentage or a count for a table cell.

    Example:
        >>> number(92.96), number(91.46, 1), number(7.0)
        ('93', '91.5', '7')
    """
    return f"{value:.{digits}f}"


def percent(value: float) -> str:
    """Format a character accuracy as Tables 2, C1 and C4 print it.

    Example:
        >>> percent(65.93), percent(100.0), percent(-4.25)
        ('65.9', '100.0', '-4.2')
    """
    return number(value, 1)


def _count(value: float) -> str:
    return number(value) if value == int(value) else number(value, 1)


def _mean_text(values: Sequence[float | None], digits: int = 0) -> str:
    known = [value for value in values if value is not None]
    return number(statistics.fmean(known), digits) if len(known) == len(values) else ABSENT


def _bolded(cells: Sequence[str], score: Callable[[str], float | None]) -> list[str]:
    scores = [score(cell) for cell in cells]
    top = max((s for s in scores if s is not None), default=None)
    return [
        f"\\textbf{{{cell}}}" if s is not None and s == top else cell
        for cell, s in zip(cells, scores, strict=True)
    ]


def _plain_score(cell: str) -> float | None:
    return float(cell) if _NUMBER.fullmatch(cell) else None


def _first_score(cell: str) -> float | None:
    return _plain_score(cell.split(" / ")[0])


def _row(archive: Archive, cells: Sequence[str]) -> str:
    return f"\\cipher{{{NAMES[archive]}}} & " + " & ".join(cells) + " \\\\"


@frozen
class _Layout:
    size: str
    colsep: str
    stretch: str
    columns: str
    header: str
    caption: str
    label: str


def _table(layout: _Layout, groups: Sequence[tuple[str, Sequence[str]]], partial: bool) -> str:
    width = len(layout.columns)
    lines = [
        "\\begin{table*}[t]",
        "  \\centering",
        f"  {layout.size}",
        f"  \\setlength{{\\tabcolsep}}{{{layout.colsep}}}",
        f"  \\renewcommand{{\\arraystretch}}{{{layout.stretch}}}",
        "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}" + layout.columns + "@{}}",
        "    \\toprule",
        f"    {layout.header} \\\\",
    ]
    for title, rows in groups:
        lines += [
            "    \\midrule",
            f"    \\multicolumn{{{width}}}{{@{{}}l}}{{{title}}} \\\\",
        ]
        lines += [f"    {row}" for row in rows]
    caption = ("\\textbf{PARTIAL.} " if partial else "") + layout.caption
    lines += [
        "    \\bottomrule",
        "  \\end{tabular*}",
        f"  \\caption{{{caption}}}",
        f"  \\label{{{layout.label}}}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def _head(*names: str) -> str:
    return " & ".join(f"\\textbf{{{name}}}" for name in names)


def _runs(results: Results) -> str:
    return _RUN_WORDS.get(results.runs, f"{results.runs} runs")


def _groups(
    rows: Mapping[Archive, str],
    archives: Sequence[Archive],
    unit: str = "",
    closing: Sequence[str] = (),
) -> list[tuple[str, list[str]]]:
    """Return the titled groups; the ``closing`` rows end the unsegmented one."""
    groups = [("Unsegmented ciphers", UNSEGMENTED, closing), ("Segmented ciphers", SEGMENTED, ())]
    return [
        (
            f"\\textbf{{{title}}}" + (f" \\quad ({unit})" if unit else ""),
            [*(rows[a] for a in members if a in archives), *last],
        )
        for title, members, last in groups
        if any(a in archives for a in members)
    ]


# === Averages and tests over the seven unsegmented ciphers ===


def permutation_p(differences: Sequence[float]) -> float:
    """Return the p-value of a two-sided exact paired permutation test.

    If two methods were equally good, each difference could as well have the other sign.
    The p-value is the share of all sign choices whose sum lies at least as far from zero
    as the observed sum.

    Example:
        >>> permutation_p([3.0, 2.0, 1.0]), permutation_p([3.0, -2.0, 1.0])
        (0.25, 0.75)
    """
    observed = abs(math.fsum(differences))
    choices = product((1.0, -1.0), repeat=len(differences))
    sums = [abs(math.sumprod(signs, differences)) for signs in choices]
    return sum(total >= observed - _TIE for total in sums) / len(sums)


def _medians(results: Results, solver: Solver) -> list[float | None]:
    cells = [main_cell(results, archive, solver, char_accuracy) for archive in UNSEGMENTED]
    return [None if cell is None else cell.median for cell in cells]


def _average_text(values: Sequence[float | None]) -> str:
    # The mean of the printed tenths, so that a reader can check it from the table alone.
    return _mean_text([None if value is None else round(value, 1) for value in values], 1)


def _p_text(joint: Sequence[float | None], other: Sequence[float | None]) -> str:
    pairs = zip(joint, other, strict=True)
    leads = [a - b for a, b in pairs if a is not None and b is not None]
    return number(permutation_p(leads), 3) if len(leads) == len(joint) else ABSENT


def _closing_rows(averages: Sequence[str], p_values: Sequence[str]) -> list[str]:
    return [
        "\\addlinespace[2pt]",
        f"\\emph{{Average}} & {' & '.join(averages)} \\\\",
        f"\\emph{{$p$-value}} & {' & '.join(p_values)} \\\\",
    ]


# === Table 2 ===


def _main_text(results: Results, archive: Archive, solver: Solver) -> str:
    if archive in SEGMENTED and solver == Solver.SEG:
        return NOT_RUN
    cell = main_cell(results, archive, solver, char_accuracy)
    return ABSENT if cell is None else percent(cell.median)


def _true_key_text(stats: Mapping[Archive, ArchiveStats], archive: Archive) -> str:
    if archive in SEGMENTED:
        return NOT_RUN
    return percent(stats[archive].true_key) if archive in stats else ABSENT


def _main_closing(results: Results, stats: Mapping[Archive, ArchiveStats]) -> list[str]:
    medians = [_medians(results, solver) for solver in COLUMNS]
    averages = _bolded([_average_text(values) for values in medians], _plain_score)
    truth = _average_text([stats[a].true_key if a in stats else None for a in UNSEGMENTED])
    p_values = [_p_text(medians[0], values) for values in medians[1:]]
    return _closing_rows(["", *averages, truth], ["", "", *p_values, ""])


def main_results(results: Results, stats: Mapping[Archive, ArchiveStats]) -> str:
    """Render Table 2: median character accuracy; bold marks the best solver of a row.

    The average and the p-values cover the seven unsegmented ciphers.
    """
    rows: dict[Archive, str] = {}
    previous = ""
    for archive in ARCHIVES:
        cells = _bolded([_main_text(results, archive, s) for s in COLUMNS], _plain_score)
        language = results.languages.get(archive, "")
        new_language = archive in UNSEGMENTED and previous not in ("", language)
        space = "\\addlinespace[2pt]\n    " if new_language else ""
        previous = language
        cells = [_LANGUAGES.get(language, ABSENT), *cells, _true_key_text(stats, archive)]
        rows[archive] = space + _row(archive, cells)
    layout = _Layout(
        "\\footnotesize",
        "2.3pt",
        "1.00",
        "llrrrrrr",
        "& \\multicolumn{2}{r}{\\textbf{Fixed settings}} "
        "& \\multicolumn{4}{c}{\\textbf{Best settings, chosen with gold plaintext}} "
        "& \\textbf{Theoretical maximum} \\\\\n    \\cmidrule(lr){4-7}\n    "
        + _head("Cipher", "Language", *(_HEADERS[s] for s in COLUMNS), "with true key"),
        f"Character accuracy (\\%), median of {_runs(results)}. The maximum with the true key "
        "assumes correct segmentation and no errors in the ciphertext; readings longer than "
        "four letters stay blank. The $p$-values compare joint EM with each method (two-sided "
        "exact paired permutation tests). --: the ciphertext is already segmented, so the "
        "column does not apply. Table~\\ref{tab:baseline-breakdown} gives the ranges and the "
        "chosen segmentations and LM orders.",
        "tab:main-results",
    )
    groups = _groups(rows, ARCHIVES, _ACCURACY, _main_closing(results, stats))
    return _table(layout, groups, results.partial)


# === Table C1 ===


def choice_label(solver: Solver, cut: str | None, order: int | None) -> str:
    """Return the Table C1 label of a winning cut and LM order ("" for given boundaries).

    Example:
        >>> choice_label(Solver.CTTS, "w2", 5), choice_label(Solver.SEG, "pairs", 3)
        ('W2, 5g', 'Pairs')
        >>> choice_label(Solver.CT2, "w2_small", 5), choice_label(Solver.PLAIN, "given", 3)
        ('W2$^*$, 5g', '')
    """
    parts = [_CUTS[cut]] if cut in _CUTS else []
    if solver in (Solver.CTTS, Solver.CT2) and order is not None:
        parts.append(f"{order}g")
    return ", ".join(parts)


def _range_text(results: Results, archive: Archive, solver: Solver) -> str:
    if archive in SEGMENTED and solver == Solver.SEG:
        return NOT_RUN
    cell = main_cell(results, archive, solver, char_accuracy)
    if cell is None:
        return ABSENT
    label = choice_label(solver, cell.cut, cell.order)
    return f"{percent(cell.low)}--{percent(cell.high)}" + (f" ({label})" if label else "")


def baseline_breakdown(results: Results) -> str:
    """Render Table C1: minimum and maximum over the seeds, with the winning settings."""
    rows = {a: _row(a, [_range_text(results, a, s) for s in COLUMNS]) for a in ARCHIVES}
    layout = _Layout(
        "\\footnotesize",
        "2.2pt",
        "1.12",
        "lccccc",
        _head("Cipher", *(_HEADERS[s] for s in COLUMNS)),
        f"Minimum and maximum character accuracy (\\%) over the {_runs(results)} of "
        "Table~\\ref{tab:main-results}. Parentheses give the cut (Unig, W2, Pairs; $^*$: "
        "with the vocabulary sizes 20 to 60 also in the list) and the LM order (3g--6g) of "
        "each pre-segmented solver. The choice uses the median accuracy on the gold, so it "
        "favors these solvers.",
        "tab:baseline-breakdown",
    )
    return _table(layout, _groups(rows, ARCHIVES, _ACCURACY), results.partial)


# === Table C2 ===


def _key_text(results: Results, archive: Archive, solver: Solver) -> str:
    key = main_cell(results, archive, solver, key_accuracy)
    weighted = main_cell(results, archive, solver, weighted_key)
    if key is None or weighted is None:
        return ABSENT
    return f"{number(key.median)} / {number(weighted.median)}"


def full_metrics(results: Results, stats: Mapping[Archive, ArchiveStats]) -> str:
    """Render Table C2: Key % and shared-gold weighted Key % (unsegmented archives)."""
    rows: dict[Archive, str] = {}
    for archive in UNSEGMENTED:
        entries = str(stats[archive].entries) if archive in stats else ABSENT
        cells = _bolded([_key_text(results, archive, s) for s in COLUMNS], _first_score)
        rows[archive] = _row(archive, [entries, *cells])
    layout = _Layout(
        "\\footnotesize",
        "3.0pt",
        "1.12",
        "lcccccc",
        _head("Cipher", "$n$", *(_HEADERS[s] for s in COLUMNS)).replace("\\textbf{$n$}", "$n$"),
        f"Key accuracy / weighted key accuracy (\\%, the median over {_runs(results)}) on "
        "the seven unsegmented ciphers. $n$: regular key entries. The weights are the gold "
        "occurrence counts of the entries, and all solvers share them. Bold marks the best "
        "key accuracy in each row.",
        "tab:full-metrics",
    )
    groups = _groups(rows, UNSEGMENTED, "Key \\% / Weighted Key \\%")
    return _table(layout, groups, results.partial)


# === Table C3 ===


def _ceiling_text(results: Results, archive: Archive, solver: Solver) -> str:
    actual = main_cell(results, archive, solver, element_accuracy)
    best = main_cell(results, archive, solver, ceiling_accuracy)
    if actual is None or best is None:
        return ABSENT
    return f"{number(actual.median)} / {number(best.median)}"


def ceilings(results: Results) -> str:
    """Render Table C3: cipher element accuracy of each baseline against its exact ceiling."""
    rows: dict[Archive, str] = {}
    for archive in UNSEGMENTED:
        joint = main_cell(results, archive, Solver.JOINT, element_accuracy)
        cells = [ABSENT if joint is None else number(joint.median)]
        cells += [_ceiling_text(results, archive, s) for s in (Solver.CT2, Solver.CTTS)]
        rows[archive] = _row(archive, cells)
    layout = _Layout(
        "\\footnotesize",
        "4.0pt",
        "1.12",
        "lccc",
        _head(
            "Cipher", "Joint EM (ref.)", "CrypTool~2 (actual / ceiling)", "CTTS (actual / ceiling)"
        ),
        f"Cipher element accuracy (\\%), median of {_runs(results)}. The \\emph{{ceiling}} is the "
        "highest value that each tool could reach with one letter per token under its best "
        "segmentation (CrypTool~2: nulls allowed; CTTS: at most seven homophones per letter "
        "and no nulls).",
        "tab:ceilings",
    )
    groups = _groups(rows, UNSEGMENTED, "Cipher element accuracy, \\%")
    return _table(layout, groups, results.partial)


# === Table C4 ===


def _own_closing(results: Results, own: Results) -> list[str]:
    joint = _medians(results, Solver.JOINT)
    tools = [_medians(run, s) for s in (Solver.CT2, Solver.CTTS) for run in (results, own)]
    first, *averages = _bolded([_average_text(v) for v in (joint, *tools)], _plain_score)
    p_values = [_p_text(joint, values) for values in tools]
    return _closing_rows(
        [first, *averages[:2], "", *averages[2:], ""], ["", *p_values[:2], "", *p_values[2:], ""]
    )


def own_data(results: Results, own: Results) -> str:
    """Render Table C4: CrypTool 2 and CTTS with our text and with their own language data.

    ``own`` holds the runs with the language data that each tool ships, as a main block.
    """
    rows: dict[Archive, str] = {}
    for archive in ARCHIVES:
        cells = [_main_text(results, archive, Solver.JOINT)]
        for solver in (Solver.CT2, Solver.CTTS):
            cells += [_main_text(run, archive, solver) for run in (results, own)]
            cells.append(_range_text(own, archive, solver))
        rows[archive] = _row(archive, _bolded(cells, _plain_score))
    tools = " & ".join(
        f"\\multicolumn{{3}}{{c}}{{\\textbf{{{_HEADERS[s]}}}}}" for s in (Solver.CT2, Solver.CTTS)
    )
    columns = ("Our text", "Own data", "Range (choice)")
    layout = _Layout(
        "\\footnotesize",
        "3.0pt",
        "1.12",
        "lrrrlrrl",
        f"& & {tools} \\\\\n    \\cmidrule(lr){{3-5}} \\cmidrule(l){{6-8}}\n    "
        + _head("Cipher", _HEADERS[Solver.JOINT], *columns, *columns),
        "CrypTool~2 and CTTS with our reference text (as in Table~\\ref{tab:main-results}) and "
        "with the language data that each tool ships: character accuracy (\\%), median of "
        f"{_runs(own)}, at the best segmentation and LM order. Ranges and choices belong to the "
        "tools' own data (notation as in Table~\\ref{tab:baseline-breakdown}). The $p$-values are "
        "defined as in Table~\\ref{tab:main-results}.",
        "tab:own-data",
    )
    groups = _groups(rows, ARCHIVES, _ACCURACY, _own_closing(results, own))
    return _table(layout, groups, results.partial or own.partial)


# === Table B2 ===


def _stats_cells(stats: ArchiveStats | None) -> list[str]:
    if stats is None:
        return [ABSENT] * 6
    low, high = stats.reading_widths
    least, median, most = stats.observations
    return [
        str(stats.entries),
        ", ".join(map(str, stats.widths)) if stats.widths else "given",
        str(low) if low == high else f"{low}--{high}",
        f"{number(stats.homophones_mean, 1)} / {stats.homophones_max}",
        f"{least} / {_count(median)} / {most}",
        f"{stats.nulls} / {stats.breaks}",
    ]


def _stacked(top: str, bottom: str) -> str:
    return f"\\textbf{{\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{top}\\\\{bottom}\\end{{tabular}}}}"


def cipher_stats(stats: Mapping[Archive, ArchiveStats], *, partial: bool = False) -> str:
    """Render Table B2 from the gold statistics."""
    rows = {a: _row(a, _stats_cells(stats.get(a))) for a in ARCHIVES}
    header = " & ".join(
        [
            "\\textbf{Cipher}",
            "$n$",
            _stacked("Width", "(glyphs)"),
            _stacked("Reading", "(letters)"),
            _stacked("Homophones", "(mean / max)"),
            _stacked("Obs.\\ / entry", "(min / med.\\ / max)"),
            _stacked("Nulls /", "breaks"),
        ]
    )
    layout = _Layout(
        "\\footnotesize",
        "3.0pt",
        "1.06",
        "lcccccc",
        header,
        "Structure of the graded gold. $n$: regular key entries. Width: code lengths in "
        "glyphs (given: the archive gives its boundaries). Reading: reading lengths in "
        "letters. Homophones: codes per single letter. Obs.\\ / entry: gold occurrences "
        "per entry. Nulls / breaks: null codes and word-break codes.",
        "tab:cipher-stats",
    )
    return _table(layout, _groups(rows, ARCHIVES), partial)


# === Prose macros ===


def _values(results: Results, field: str, conditions: Mapping[str, object]) -> list[float]:
    cell = cell_where(results, lambda row: _number(row, field), conditions)
    return [] if cell is None else list(cell.values)


def _span(values: Sequence[float], scale: float) -> tuple[str, str]:
    if not values:
        return ABSENT, ABSENT
    return number(min(values) / scale), number(max(values) / scale)


def _em_minutes(results: Results) -> list[float]:
    return [
        value
        for solver in (Solver.JOINT, Solver.SEG, Solver.PLAIN)
        for value in _values(
            results, "fit_seconds", {"block": "main", "solver": str(solver), "effort": 100}
        )
    ]


def _median_text(
    results: Results, conditions: Mapping[str, object], field: str, digits: int
) -> str:
    values = _values(results, field, conditions)
    return number(float(statistics.median(values)), digits) if values else ABSENT


def _kp_one_text(results: Results, archive: Archive, solver: Solver) -> str:
    cell = {"block": str(Block.KP1), "archive": str(archive), "solver": str(solver)}
    return _median_text(results, cell, "char_accuracy", 1)


def facts(
    results: Results,
    stats: Mapping[Archive, ArchiveStats],
    one_letter: Mapping[str, Mapping[str, float]],
    status: Mapping[str, object],
) -> str:
    """Render ``facts.tex``: one macro for each number in the prose and in Table B1.

    The two means cover the seven unsegmented archives: the Joint EM medians, and the best
    one-letter key of each archive over its cuts (``one_letter``).
    """
    ct2 = _values(results, "total_seconds", {"block": "main", "solver": "ct2"})
    ctts = _values(results, "total_seconds", {"block": "main", "solver": "ctts"})
    cosimo = {"block": "cosimo", "archive": "cosimo"}
    macros: dict[str, str] = {
        "ArtifactStatus": "PARTIAL" if results.partial else "COMPLETE",
        "RunsPerCell": str(results.runs),
        "PlannedJobs": str(status.get("planned", ABSENT)),
        "CompleteJobs": str(status.get("complete", ABSENT)),
        "CtTwoMinutesMin": _span(ct2, 60.0)[0],
        "CtTwoMinutesMax": _span(ct2, 60.0)[1],
        "CttsSecondsMin": _span(ctts, 1.0)[0],
        "CttsSecondsMax": _span(ctts, 1.0)[1],
        "EmFitMinutesMin": _span(_em_minutes(results), 60.0)[0],
        "EmFitMinutesMax": _span(_em_minutes(results), 60.0)[1],
        "KpOneZodiac": _kp_one_text(results, Archive.ZODIAC, Solver.JOINT),
        "KpOneZodiacPlain": _kp_one_text(results, Archive.ZODIAC, Solver.PLAIN),
        "KpOneBorg": _kp_one_text(results, Archive.BORG, Solver.JOINT),
        "JointEmMean": _mean_text(_medians(results, Solver.JOINT)),
        "OneLetterKeyMean": _mean_text(
            [max(one_letter.get(str(a), {}).values(), default=None) for a in UNSEGMENTED]
        ),
        "CosimoRuns": str(len(_values(results, "fit_seconds", cosimo))),
        "CosimoEligibleStarts": _median_text(results, cosimo, "eligible_count", 0),
        "CosimoHeldOutBitsPerGlyph": _median_text(results, cosimo, "val_bpg", 2),
    }
    for archive in ARCHIVES:
        name = str(archive).capitalize()
        entry = stats.get(archive)
        macros[f"KeyEntries{name}"] = ABSENT if entry is None else f"{entry.entries:,}"
        macros[f"GradedGlyphs{name}"] = ABSENT if entry is None else f"{entry.graded_glyphs:,}"
        macros[f"UnvaluedSpans{name}"] = ABSENT if entry is None else str(entry.unvalued_spans)
    lines = ["% Numbers of the prose and of Table B1, written by build_paper_artifacts."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in sorted(macros.items())]
    return "\n".join(lines) + "\n"


# === Reading a rendered table back ===


def table_rows(tex: str) -> list[tuple[str, tuple[str, ...]]]:
    """Return the (row label, cells) pairs of a rendered table, in order.

    Example:
        >>> table_rows("x\\n    \\\\cipher{Borg} & 1 & \\\\textbf{2} \\\\\\\\\\n")
        [('\\\\cipher{Borg}', ('1', '\\\\textbf{2}'))]
    """
    out: list[tuple[str, tuple[str, ...]]] = []
    for line in tex.splitlines():
        if (match := _ROW.match(line)) is not None:
            cells = tuple(cell.strip() for cell in match.group(2).split(" & "))
            out.append((match.group(1), cells))
    return out


def plain(cell: str) -> tuple[str, bool]:
    """Return the cell text without bold, and whether it was bold.

    Example:
        >>> plain("\\\\textbf{93}"), plain("84")
        (('93', True), ('84', False))
    """
    match = _BOLD.fullmatch(cell)
    return (match.group(1), True) if match is not None else (cell, False)
