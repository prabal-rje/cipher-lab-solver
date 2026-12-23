"""Table C6: boundaries and readings of the cipher elements, by the length of the reading.

Usage: ``python -m replication.diagnostics.reading_length_table --run-dir R --data-root D
[--cyphersolver-repo C] [--transcriptions-repo T] [--out FILE]``.

``R`` is the graded run of the paper. The command takes the runs behind Table 2 and pools the
cipher elements of the seven unsegmented ciphers. For each length of the reading it prints
two shares: the elements with correct boundaries, and those that also have the correct
reading. It writes ``R/paper/table-by-length.tex`` (or ``FILE``). It stands alone: no other
table, figure or check reads it. With a missing job, the table says PARTIAL and the exit
code is 1.

File map:

- ``GROUPS`` and ``counts``: the lengths, and the counts of one text.
- ``table`` and ``main``.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final

from attrs import evolve

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.paths import MissingSourceError, resolve_roots
from benchmarks.paper_suite.spec import UNSEGMENTED, Archive, Solver
from replication.build_paper_artifacts import BuildError, read_graded, results_of
from replication.grading.gold import GoldArchive, GoldElement, GoldRun, load_contract, load_gold
from replication.grading.metrics import Runs, occurrence_counts, to_runs
from replication.grading.rows import span_lists
from replication.tables import COLUMNS, Results, Row, main_cell, number

__all__ = ["GROUPS", "counts", "main", "table"]

type Keep = Callable[[GoldElement], bool]
type Counts = tuple[int, int, int]


def _regular(low: int, high: int) -> Keep:
    return lambda element: element.kind == "letter" and low <= len(element.text) <= high


_ALL: Final = "All, with nulls and word breaks"
GROUPS: Final[Mapping[str, Keep]] = {
    "One letter": _regular(1, 1),
    "Two letters": _regular(2, 2),
    "Three or more letters": _regular(3, 99),
    "Whole-word codes": lambda element: element.kind == "word",
    _ALL: lambda element: element.kind not in ("unvalued", "punct"),
}
_HEADERS: Final[Mapping[Solver, str]] = {
    Solver.JOINT: "Joint EM",
    Solver.SEG: "Seg.\\ bef.\\ Joint EM",
    Solver.PLAIN: "Plain EM",
    Solver.CT2: "CrypTool~2",
    Solver.CTTS: "CTTS",
}


def counts(runs: Sequence[GoldRun], predicted: Runs, language: str, keep: Keep) -> Counts:
    """Count the elements that ``keep`` accepts.

    Returns:
        The elements with correct boundaries, those that also have the correct reading, and
        all elements.

    Example:
        >>> run = GoldRun("12", (GoldElement(0, 2, "12", "co", "letter"),), "co")
        >>> counts([run], (((0, 2, "12", "c", "letter"),),), "it", GROUPS["Two letters"])
        (1, 0, 1)
    """
    chosen = [evolve(run, elements=tuple(filter(keep, run.elements))) for run in runs]
    right, total = occurrence_counts(chosen, predicted, language)
    exact = 0
    for run, rows in zip(chosen, predicted, strict=True):
        spans = {(row[0], row[1]) for row in rows}
        exact += sum((element.start, element.end) in spans for element in run.elements)
    return exact, right, total


def _jobs(results: Results, archive: Archive, solver: Solver) -> list[str]:
    """Return the jobs behind a cell of Table 2, in the order of their seeds."""
    jobs: list[str] = []

    def note(row: Row) -> float:
        jobs.append(store.text_field(row, "job_id"))
        return 0.0

    main_cell(results, archive, solver, note)
    return jobs


def _job_counts(run_dir: Path, job: str, gold: GoldArchive) -> list[Counts]:
    """Return the counts of one job for each group."""
    request = store.as_record(store.read_json(store.request_path(run_dir, job)))
    output = store.as_record(store.read_json(store.output_path(run_dir, job)))
    inputs = store.as_record(request["inputs"])
    cipher = store.as_record(store.read_json(run_dir / store.text_field(inputs, "cipher")))
    lines, spans = ("fit", "train_spans") if gold.split == "fit" else ("eval", "eval_spans")
    predicted = to_runs(
        store.lines_field(cipher, lines),
        span_lists(output.get(spans)),
        [run.glyphs for run in gold.runs],
        segmented=gold.segmented,
    )
    return [counts(gold.runs, predicted, gold.language, keep) for keep in GROUPS.values()]


def _cells(
    results: Results, golds: Mapping[Archive, GoldArchive], run_dir: Path, solver: Solver
) -> list[tuple[str, int]]:
    """Return the printed cell and the number of elements of each group."""
    jobs = [_jobs(results, archive, solver) for archive in golds]
    pooled = [  # one entry for each seed; the texts of all ciphers count together
        [tuple(map(sum, zip(*group, strict=True))) for group in zip(*texts, strict=True)]
        for texts in (
            [
                _job_counts(run_dir, job, gold)
                for job, gold in zip(seed, golds.values(), strict=True)
            ]
            for seed in zip(*jobs, strict=True)
        )
    ]
    out: list[tuple[str, int]] = []
    for group in zip(*pooled, strict=True):
        shares = [
            number(statistics.median(100 * seed[i] / seed[2] for seed in group)) for i in (0, 1)
        ]
        padded = [f"\\phantom{{0}}{share}" if len(share) == 1 else share for share in shares]
        out.append((" / ".join(padded), group[0][2]))
    return out


def table(results: Results, golds: Mapping[Archive, GoldArchive], run_dir: Path) -> str:
    """Render the table for the ciphers of ``golds``; bold marks joint EM, as in the paper."""
    columns = [_cells(results, golds, run_dir, solver) for solver in COLUMNS]
    lines: list[str] = []
    for name, (joint, *others) in zip(GROUPS, zip(*columns, strict=True), strict=True):
        if name == _ALL:
            lines.append("\\addlinespace[2pt]")
        cells = [f"{joint[1]:,}", f"\\textbf{{{joint[0]}}}", *(cell for cell, _ in others)]
        lines.append(f"{name} & {' & '.join(cells)} \\\\")
    body = "\n".join(f"    {line}" for line in lines)
    head = " & ".join(f"\\textbf{{{_HEADERS[solver]}}}" for solver in COLUMNS)
    partial = "\\textbf{PARTIAL.} " if results.partial else ""
    return (
        "\\begin{table*}[t]\n  \\centering\n  \\footnotesize\n"
        "  \\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lrccccc@{}}\n"
        f"    \\toprule\n    \\textbf{{Reading}} & $n$ & {head} \\\\\n    \\midrule\n{body}\n"
        "    \\bottomrule\n  \\end{tabular*}\n"
        f"  \\caption{{{partial}Cipher elements with correct boundaries / with correct boundaries "
        "and reading (\\%), by length of the reading.}\n"
        "  \\label{tab:by-length}\n\\end{table*}\n"
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m replication.diagnostics.reading_length_table", description=__doc__
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--cyphersolver-repo", type=Path, default=None)
    parser.add_argument("--transcriptions-repo", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; return the exit code."""
    args = _parser().parse_args(argv)
    contract = load_contract()
    try:
        run = read_graded(args.run_dir)
        roots = resolve_roots(
            args.data_root,
            cyphersolver=args.cyphersolver_repo,
            transcriptions=args.transcriptions_repo,
        )
        golds = {archive: load_gold(archive, roots, contract[archive]) for archive in UNSEGMENTED}
    except (BuildError, MissingSourceError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    out: Path = args.out or args.run_dir / "paper" / "table-by-length.tex"
    store.write_text_atomic(out, table(results_of(run, contract), golds, args.run_dir))
    print(f"wrote {out}")
    return 1 if run.missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
