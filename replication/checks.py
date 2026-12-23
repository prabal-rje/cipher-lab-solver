"""Consistency checks across the rendered tables, the figure values and the contract.

The checks read the rendered files, not the graded rows, so a value that drifts between
two files fails. ``run_checks`` runs them in this order:

0. ``complete``: every planned job has an output.
1. Each Table 2 value lies in the Table C1 range of the same cell.
2. The Table C1 settings equal ``winners.json``; bold marks the row maximum (Tables 2
   and C2).
3. Every table lists the archives in the same order (7 unsegmented, then 3 segmented)
   with the same number of cells in each row.
4. Entry and glyph counts equal the contract.
5. Figure 4 and Figure C1(a) plot the Table 2 values; the Ceva noise rows of Figure 4
   equal the Joint EM points of Figure C1(a).
6. Table C3: the actual value is at most the ceiling.
7. No ``firebrick``, ``TODO``, ``??``, NaN or empty cell; ``--`` and ``n/a`` only where
   the plan or the gold declares them.
8. A test page with every table and figure compiles with zero ``Overfull`` lines (when
   ``pdflatex`` is on ``PATH``).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from attrs import frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.spec import SEGMENTED, UNSEGMENTED, Archive, Solver
from replication.grading.gold import ArchiveContract
from replication.grading.select import PRESEGMENTED
from replication.stats import ArchiveStats
from replication.tables import (
    ABSENT,
    ARCHIVE_OF,
    ARCHIVES,
    COLUMNS,
    NOT_RUN,
    choice_label,
    percent,
    plain,
    table_rows,
)

__all__ = [
    "BREAKDOWN",
    "CEILINGS",
    "CHECKS",
    "FACTS",
    "FIGURE_C1",
    "FIGURE_FOUR",
    "MAIN",
    "METRICS",
    "STATS",
    "Artifacts",
    "Check",
    "Context",
    "latex_page",
    "run_checks",
]

MAIN = "table-main-results.tex"
STATS = "table-cipher-stats.tex"
BREAKDOWN = "table-baseline-breakdown.tex"
METRICS = "table-full-metrics.tex"
CEILINGS = "table-ceilings.tex"
FACTS = "facts.tex"
FIGURE_FOUR = "fig4-ablations.pdf"
FIGURE_C1 = "figC1-diagnostics.pdf"
_TABLES = (MAIN, STATS, BREAKDOWN, METRICS, CEILINGS)
_ORDER: Mapping[str, tuple[Archive, ...]] = {
    MAIN: ARCHIVES,
    STATS: ARCHIVES,
    BREAKDOWN: ARCHIVES,
    METRICS: UNSEGMENTED,
    CEILINGS: UNSEGMENTED,
}
# The solver of each cell; None marks a column that comes from the gold or the contract.
# The last column of Table 2 is the true key.
_SOLVERS: Mapping[str, tuple[Solver | None, ...]] = {
    MAIN: (None, *COLUMNS, None),
    STATS: (None,) * 6,
    BREAKDOWN: COLUMNS,
    METRICS: (None, *COLUMNS),
    CEILINGS: (Solver.JOINT, Solver.CT2, Solver.CTTS),
}
_RANGE = re.compile(r"(-?\d+(?:\.\d+)?)--(-?\d+(?:\.\d+)?)(?: \((.*)\))?")
_PAIR = re.compile(r"(\d+) / (\d+)")
_MACRO = re.compile(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}")
_BANNED = re.compile(r"firebrick|TODO|\?\?|\bnan\b|\binf\b", re.IGNORECASE)
_FULL = "Full Joint EM (3-gram, 100 starts)"
_SEG = "Segment before Joint EM"


@frozen
class Artifacts:
    """Rendered files: LaTeX text and PDF bytes by file name, and the plotted values."""

    texts: Mapping[str, str]
    pdfs: Mapping[str, bytes]
    figure_data: Mapping[str, object]


@frozen
class Context:
    """What the rendered files must agree with.

    ``planned`` holds the main-block (archive, solver) cells of the plan; ``stats`` the
    archives with gold; ``missing`` the planned jobs without an output.
    """

    winners: Mapping[str, Mapping[str, object]]
    contract: Mapping[Archive, ArchiveContract]
    stats: Mapping[Archive, ArchiveStats]
    planned: frozenset[tuple[Archive, Solver]]
    missing: tuple[str, ...]
    latex: bool = True


@frozen
class Check:
    """One result of ``checks.json``."""

    name: str
    passed: bool
    detail: str


def _check(name: str, problems: Sequence[str], ok: str = "ok") -> Check:
    if not problems:
        return Check(name, True, ok)
    more = f" (and {len(problems) - 5} more)" if len(problems) > 5 else ""
    return Check(name, False, "; ".join(problems[:5]) + more)


def _cells(text: str) -> dict[Archive, tuple[str, ...]]:
    return {ARCHIVE_OF[label]: cells for label, cells in table_rows(text) if label in ARCHIVE_OF}


def _score(cell: str) -> float | None:
    text = plain(cell)[0].split(" / ")[0]
    return float(text) if re.fullmatch(r"-?\d+(\.\d+)?", text) else None


def _shown(value: float | None) -> str:
    return ABSENT if value is None else percent(value)


# === 0 and 1: completeness and ranges ===


def check_complete(artifacts: Artifacts, context: Context) -> Check:
    """Every planned job has a graded output."""
    del artifacts
    count = len(context.missing)
    problems = [f"{count} planned jobs have no output, first {context.missing[0]}"] if count else []
    return _check("complete", problems)


def _range_problem(archive: Archive, solver: Solver, cell: str, span: str) -> str | None:
    value, match = _score(cell), _RANGE.fullmatch(span)
    if value is None or match is None:
        same = value is None and match is None
        return None if same else f"{archive} {solver}: Table 2 {cell!r} against C1 {span!r}"
    low, high = float(match.group(1)), float(match.group(2))
    if low <= value <= high:
        return None
    return f"{archive} {solver}: {value:g} outside {low:g}--{high:g}"


def check_main_inside_range(artifacts: Artifacts, context: Context) -> Check:
    """Check 1: each Table 2 value lies in the Table C1 range of the same cell."""
    del context
    ranges = _cells(artifacts.texts[BREAKDOWN])
    problems = [
        problem
        for archive, cells in _cells(artifacts.texts[MAIN]).items()
        for solver, cell, span in zip(COLUMNS, cells[1:], ranges.get(archive, ()), strict=False)
        if (problem := _range_problem(archive, solver, cell, span)) is not None
    ]
    return _check("main_inside_range", problems)


# === 2: winners and bold ===


def _label_problem(context: Context, archive: Archive, solver: Solver, cell: str) -> str | None:
    match = _RANGE.fullmatch(cell)
    if match is None or solver not in PRESEGMENTED:
        return None
    winner = context.winners.get(f"{solver}.{archive}")
    if winner is None:
        return f"{archive} {solver}: a range without a winner"
    order = winner.get("order")
    label = choice_label(solver, str(winner.get("cut")), order if isinstance(order, int) else None)
    found = match.group(3) or ""
    return None if found == label else f"{archive} {solver}: label {found!r}, winner {label!r}"


def _bold_problems(rows: Mapping[Archive, Sequence[str]], name: str) -> list[str]:
    problems: list[str] = []
    for archive, cells in rows.items():
        scores = [_score(cell) for cell in cells]
        top = max((s for s in scores if s is not None), default=None)
        for cell, score in zip(cells, scores, strict=True):
            if plain(cell)[1] != (score is not None and score == top):
                problems.append(f"{name} {archive}: bold on {cell!r}, row maximum {top}")
    return problems


def check_labels_and_bold(artifacts: Artifacts, context: Context) -> Check:
    """Check 2: Table C1 settings equal the winners; bold marks the row maximum."""
    problems = [
        problem
        for archive, cells in _cells(artifacts.texts[BREAKDOWN]).items()
        for solver, cell in zip(COLUMNS, cells, strict=False)
        if (problem := _label_problem(context, archive, solver, cell)) is not None
    ]
    main = {a: cells[1 : 1 + len(COLUMNS)] for a, cells in _cells(artifacts.texts[MAIN]).items()}
    metrics = {a: cells[1:] for a, cells in _cells(artifacts.texts[METRICS]).items()}
    problems += _bold_problems(main, "Table 2") + _bold_problems(metrics, "Table C2")
    return _check("labels_and_bold", problems)


# === 3 and 4: row order and counts ===


def check_row_order(artifacts: Artifacts, context: Context) -> Check:
    """Check 3: every table lists the archives in the same order, with full rows."""
    del context
    problems: list[str] = []
    for name, order in _ORDER.items():
        rows = table_rows(artifacts.texts[name])
        if tuple(ARCHIVE_OF.get(label) for label, _ in rows) != order:
            problems.append(f"{name}: rows {[label for label, _ in rows]}")
        width = len(_SOLVERS[name])
        problems += [f"{name} {label}: {len(c)} cells" for label, c in rows if len(c) != width]
    return _check("row_order", problems)


def _count_problems(
    archive: Archive, terms: ArchiveContract, artifacts: Artifacts, macros: Mapping[str, str]
) -> list[str]:
    name = str(archive).capitalize()
    found = {
        "Table B2 n": _cells(artifacts.texts[STATS]).get(archive, ("",))[0],
        "KeyEntries": macros.get(f"KeyEntries{name}", "").replace(",", ""),
        "GradedGlyphs": macros.get(f"GradedGlyphs{name}", "").replace(",", ""),
    }
    wanted = {
        "Table B2 n": terms.regular,
        "KeyEntries": terms.regular,
        "GradedGlyphs": terms.graded_glyphs,
    }
    if archive in UNSEGMENTED:
        found["Table C2 n"] = _cells(artifacts.texts[METRICS]).get(archive, ("",))[0]
        wanted["Table C2 n"] = terms.regular
    return [
        f"{archive} {field}: {found[field]!r}, contract {count}"
        for field, count in wanted.items()
        if found[field] != str(count)
    ]


def check_counts(artifacts: Artifacts, context: Context) -> Check:
    """Check 4: entry and glyph counts equal the contract (archives with gold)."""
    macros = dict(_MACRO.findall(artifacts.texts[FACTS]))
    problems = [
        problem
        for archive in context.stats
        for problem in _count_problems(archive, context.contract[archive], artifacts, macros)
    ]
    return _check("counts", problems)


# === 5: figures ===


def _medians(points: object) -> list[float | None]:
    out: list[float | None] = []
    for point in store.as_list(points):
        value = None if point is None else store.as_record(point).get("median")
        out.append(float(value) if isinstance(value, int | float) else None)
    return out


def _four(data: Mapping[str, object]) -> tuple[list[Archive], dict[str, list[float | None]]]:
    four = store.as_record(data.get("figure_four"))
    columns = [Archive(str(a)) for a in store.as_list(four.get("columns"))]
    rows = [store.as_record(row) for row in store.as_list(four.get("rows"))]
    return columns, {str(row.get("label")): _medians(row.get("points")) for row in rows}


def _noise(data: Mapping[str, object]) -> dict[str, list[float | None]]:
    noise = store.as_record(store.as_record(data.get("figure_c1")).get("noise"))
    return {solver: _medians(points) for solver, points in noise.items()}


def _table_value(main: Mapping[Archive, Sequence[str]], archive: Archive, solver: Solver) -> str:
    cells = main.get(archive, ())
    column = 1 + COLUMNS.index(solver)
    return plain(cells[column])[0] if column < len(cells) else ""


def _four_problems(main: Mapping[Archive, Sequence[str]], data: Mapping[str, object]) -> list[str]:
    columns, rows = _four(data)
    return [
        f"Figure 4 {label} {archive}: {_shown(value)}, Table 2 {cell}"
        for label, solver in ((_FULL, Solver.JOINT), (_SEG, Solver.SEG))
        for archive, value in zip(columns, rows.get(label, []), strict=False)
        if _shown(value) != (cell := _table_value(main, archive, solver))
    ]


def _c1_problems(main: Mapping[Archive, Sequence[str]], data: Mapping[str, object]) -> list[str]:
    noise = _noise(data)
    problems: list[str] = []
    for solver in (Solver.JOINT, Solver.SEG, Solver.CTTS, Solver.CT2):
        shown = _shown((noise.get(str(solver)) or [None])[0])
        if shown != (cell := _table_value(main, Archive.CEVA, solver)):
            problems.append(f"Figure C1(a) {solver} at 0%: {shown}, Table 2 {cell}")
    columns, rows = _four(data)
    if Archive.CEVA not in columns:
        return problems
    joint = noise.get(str(Solver.JOINT), [])
    for label, index in (("5% glyph errors", 1), ("10% glyph errors", 2)):
        ceva = rows.get(label, [None] * len(columns))[columns.index(Archive.CEVA)]
        if index < len(joint) and ceva != joint[index]:
            problems.append(f"Figure 4 {label} on Ceva: {ceva}, Figure C1(a) {joint[index]}")
    return problems


def check_figures(artifacts: Artifacts, context: Context) -> Check:
    """Check 5: the figures plot the Table 2 values and agree with each other."""
    del context
    main = _cells(artifacts.texts[MAIN])
    problems = _four_problems(main, artifacts.figure_data)
    problems += _c1_problems(main, artifacts.figure_data)
    return _check("figures_match_tables", problems)


# === 6 and 7: ceilings and clean text ===


def check_ceilings(artifacts: Artifacts, context: Context) -> Check:
    """Check 6: in Table C3 the actual value is at most the ceiling."""
    del context
    problems = [
        f"{archive} {solver}: {cell}"
        for archive, cells in _cells(artifacts.texts[CEILINGS]).items()
        for solver, cell in zip((Solver.CT2, Solver.CTTS), cells[1:], strict=False)
        if (match := _PAIR.fullmatch(cell)) is not None
        and int(match.group(1)) > int(match.group(2))
    ]
    return _check("ceilings", problems)


def _allowed(context: Context, name: str, archive: Archive, column: int) -> frozenset[str]:
    solvers = _SOLVERS[name]
    solver = solvers[column] if column < len(solvers) else None
    if name == MAIN and column == 0:  # the language
        return frozenset()
    true_key = name == MAIN and solver is None
    if archive in SEGMENTED and (true_key or solver == Solver.SEG):
        return frozenset({NOT_RUN})
    known = archive in context.stats if solver is None else (archive, solver) in context.planned
    return frozenset() if known else frozenset({ABSENT})


def _cell_problems(name: str, context: Context, text: str) -> list[str]:
    problems: list[str] = []
    for archive, cells in _cells(text).items():
        for column, cell in enumerate(cells):
            value = plain(cell)[0]
            allowed = _allowed(context, name, archive, column)
            if not value:
                problems.append(f"{name} {archive}: empty cell {column}")
            elif value in (ABSENT, NOT_RUN) and value not in allowed:
                problems.append(f"{name} {archive}: {value} in cell {column}")
    return problems


def check_clean(artifacts: Artifacts, context: Context) -> Check:
    """Check 7: no banned text or empty cell; ``--`` and ``n/a`` only where declared."""
    problems = [
        f"{name}: {match.group(0)!r}"
        for name, text in artifacts.texts.items()
        if (match := _BANNED.search(text)) is not None
    ]
    for name in _TABLES:
        problems += _cell_problems(name, context, artifacts.texts[name])
    return _check("clean", problems)


# === 8: LaTeX ===


def latex_page(names: Sequence[str]) -> str:
    """Return a test page in the paper geometry that inputs the tables and figures.

    Example:
        >>> page = latex_page([MAIN, FIGURE_FOUR])
        >>> "\\\\input{table-main-results}" in page, "\\\\textwidth]{fig4-ablations.pdf}" in page
        (True, True)
    """
    body: list[str] = []
    for name in names:
        if name.endswith(".pdf"):
            body += [
                "\\begin{figure*}[t]\\centering",
                f"\\includegraphics[width=\\textwidth]{{{name}}}",
                f"\\caption{{{Path(name).stem}}}\\end{{figure*}}",
            ]
        elif name != FACTS:
            body.append(f"\\input{{{Path(name).stem}}}")
    preamble = [
        "\\documentclass[11pt,a4paper,twocolumn]{article}",
        "\\usepackage[a4paper,textwidth=16cm,textheight=24.7cm,columnsep=0.6cm]{geometry}",
        "\\usepackage{times}",
        "\\usepackage[T1]{fontenc}",
        "\\usepackage{booktabs,array,graphicx}",
        "\\newcommand{\\cipher}[1]{\\textup{#1}}",
        "\\input{facts}",
        "\\begin{document}",
    ]
    return "\n".join([*preamble, *body, "\\clearpage", "\\end{document}", ""])


def _compile(artifacts: Artifacts, folder: Path, program: str) -> tuple[int, str]:
    for name, text in artifacts.texts.items():
        (folder / name).write_text(text, encoding="utf-8")
    for name, data in artifacts.pdfs.items():
        (folder / name).write_bytes(data)
    (folder / "page.tex").write_text(latex_page([*_TABLES, *sorted(artifacts.pdfs)]), "utf-8")
    command = [program, "-interaction=nonstopmode", "-halt-on-error", "page.tex"]
    done = subprocess.run(command, cwd=folder, capture_output=True, text=True, check=False)
    log = folder / "page.log"
    return done.returncode, log.read_text("utf-8", errors="replace") if log.exists() else ""


def check_latex(artifacts: Artifacts, context: Context) -> Check:
    """Check 8: the test page compiles with zero ``Overfull`` lines."""
    program = shutil.which("pdflatex")
    if not context.latex:
        return Check("latex", True, "not run: the caller turned it off")
    if program is None:
        return Check("latex", True, "not run: pdflatex is not on PATH")
    with tempfile.TemporaryDirectory(prefix="paper-latex-") as folder:
        code, log = _compile(artifacts, Path(folder), program)
    if code != 0:
        return Check("latex", False, f"pdflatex exit code {code}: {log[-300:]}")
    overfull = [line for line in log.splitlines() if line.startswith("Overfull")]
    return _check("latex", overfull, "0 Overfull lines")


type CheckFunction = Callable[[Artifacts, Context], Check]

CHECKS: tuple[CheckFunction, ...] = (
    check_complete,
    check_main_inside_range,
    check_labels_and_bold,
    check_row_order,
    check_counts,
    check_figures,
    check_ceilings,
    check_clean,
    check_latex,
)


def run_checks(artifacts: Artifacts, context: Context) -> tuple[Check, ...]:
    """Run the completeness check and the eight consistency checks, in order."""
    return tuple(check(artifacts, context) for check in CHECKS)
