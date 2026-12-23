"""Table C4: CTTS and CrypTool 2 with the language data that each tool ships.

Usage: ``python -m replication.diagnostics.tool_data_table --run-dir R --main-dir M
[--out FILE]``.

``R`` is a graded run of the ``tooldata`` block and ``M`` is the graded run of the paper.
The command chooses the cut and the order of each tool with the rule of Table 2. It writes
``R/paper/table-own-data.tex`` (or ``FILE``). It stands alone: no other table, figure or
check reads the ``tooldata`` rows. With a missing job in a folder, the table says PARTIAL
and the exit code is 1.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from benchmarks.paper_suite import store
from benchmarks.paper_suite.spec import Block
from replication.build_paper_artifacts import BuildError, read_graded, results_of
from replication.grading.gold import load_contract
from replication.grading.select import select_winners
from replication.tables import Results, Row, own_data

__all__ = ["main", "own_results"]


def own_results(rows: Sequence[Row], *, runs: int, partial: bool) -> Results:
    """Return the ``tooldata`` rows as a main block with its own winners.

    Example:
        >>> row = {"block": "tooldata", "solver": "ct2", "archive": "borg", "cut": "given",
        ...        "ngram_order": 3, "noise_pct": 0, "effort": 100, "char_accuracy": 40.0}
        >>> own = own_results([row, {**row, "block": "main"}], runs=1, partial=False)
        >>> len(own.rows), own.winners["ct2.borg"]["order"]
        (1, 3)
    """
    own = [row for row in rows if row.get("block") == str(Block.TOOLDATA)]
    as_main = tuple({**row, "block": str(Block.MAIN)} for row in own)
    cells = store.as_record(select_winners(as_main)["cells"])
    winners = {name: store.as_record(cell) for name, cell in cells.items()}
    return Results(as_main, winners, frozenset(), runs, {}, partial)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m replication.diagnostics.tool_data_table", description=__doc__
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--main-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; return the exit code."""
    args = _parser().parse_args(argv)
    try:
        run, paper = read_graded(args.run_dir), read_graded(args.main_dir)
    except BuildError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    own = own_results(run.rows, runs=len(run.plan.seeds), partial=bool(run.missing))
    out: Path = args.out or args.run_dir / "paper" / "table-own-data.tex"
    store.write_text_atomic(out, own_data(results_of(paper, load_contract()), own))
    print(f"wrote {out}")
    return 1 if run.missing or paper.missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
