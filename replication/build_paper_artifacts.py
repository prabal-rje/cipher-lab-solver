"""Build the paper tables, figures and prose macros from a graded run, then check them.

Usage: ``python -m replication.build_paper_artifacts --run-dir R --data-root D
[--cyphersolver-repo C] [--transcriptions-repo T] [--out-dir O] [--allow-partial]``.

Run ``python -m replication.grade`` first. The command refuses a run with missing planned
jobs unless ``--allow-partial`` is given; then every table and figure says PARTIAL and
the exit code is 1. It writes the five tables, ``facts.tex``, both figures,
``figure-data.json`` and ``checks.json`` into ``R/paper`` (or ``O``). The exit code is 0
only when every check of ``replication.checks`` passes.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from attrs import asdict, frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.cli import load_plan
from benchmarks.paper_suite.data.paths import MissingSourceError, resolve_roots
from benchmarks.paper_suite.spec import Archive, EmJob, Plan, SaJob
from replication.checks import (
    BREAKDOWN,
    CEILINGS,
    FACTS,
    FIGURE_C1,
    FIGURE_FOUR,
    MAIN,
    METRICS,
    STATS,
    Artifacts,
    Check,
    Context,
    run_checks,
)
from replication.figures import (
    draw_figure_c1,
    draw_figure_four,
    figure_c1_data,
    figure_data,
    figure_four_rows,
)
from replication.grading.gold import ArchiveContract, load_contract, load_gold
from replication.stats import ArchiveStats, archive_stats
from replication.style import save_pdf
from replication.tables import (
    ARCHIVES,
    Results,
    Row,
    baseline_breakdown,
    ceilings,
    cipher_stats,
    facts,
    full_metrics,
    main_results,
    planned_cells,
)

__all__ = [
    "BuildError",
    "GradedRun",
    "build",
    "load_stats",
    "main",
    "read_graded",
    "render",
    "results_of",
    "write_artifacts",
]


class BuildError(ValueError):
    """The run folder cannot give the paper artifacts."""


@frozen
class GradedRun:
    """The plan and the ``graded/`` files of one run folder."""

    plan: Plan
    rows: tuple[Row, ...]
    starts: tuple[Row, ...]
    winners: Mapping[str, Mapping[str, object]]
    one_letter: Mapping[str, Mapping[str, float]]
    status: Mapping[str, object]

    @property
    def missing(self) -> tuple[str, ...]:
        """Planned jobs without an output."""
        return tuple(str(job) for job in store.as_list(self.status.get("missing", [])))


def _no_constant(name: str) -> object:
    raise ValueError(f"non-finite JSON constant {name}")


def _jsonl(path: Path) -> tuple[Row, ...]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return tuple(
        store.as_record(json.loads(line, parse_constant=_no_constant))
        for line in lines
        if line.strip()
    )


def read_graded(run_dir: Path) -> GradedRun:
    """Read ``plan.json`` and the ``graded/`` files of a run folder."""
    folder = run_dir / "graded"
    names = ("rows.jsonl", "starts.jsonl", "winners.json", "one_letter.json", "status.json")
    if not all((folder / name).exists() for name in names):
        raise BuildError(f"{folder} is incomplete: run python -m replication.grade first")
    winners = store.as_record(store.read_json(folder / "winners.json"))
    cells = store.as_record(winners.get("cells"))
    one_letter = store.as_record(store.read_json(folder / "one_letter.json"))
    cuts = {archive: store.as_record(value) for archive, value in one_letter.items()}
    return GradedRun(
        plan=load_plan(run_dir),
        rows=_jsonl(folder / "rows.jsonl"),
        starts=_jsonl(folder / "starts.jsonl"),
        winners={key: store.as_record(value) for key, value in cells.items()},
        one_letter={a: {c: store.float_field(v, c) for c in v} for a, v in cuts.items()},
        status=store.as_record(store.read_json(folder / "status.json")),
    )


def results_of(run: GradedRun, contract: Mapping[Archive, ArchiveContract]) -> Results:
    """Return the table inputs of a graded run; a run with missing jobs is PARTIAL."""
    languages = {archive: contract[archive].language for archive in ARCHIVES}
    planned = planned_cells(run.plan)
    return Results(
        run.rows, run.winners, planned, len(run.plan.seeds), languages, bool(run.missing)
    )


def render(
    run: GradedRun,
    stats: Mapping[Archive, ArchiveStats],
    contract: Mapping[Archive, ArchiveContract],
) -> Artifacts:
    """Render the tables, the macros and the figures of one graded run."""
    results = results_of(run, contract)
    partial = results.partial
    four = figure_four_rows(results)
    c1 = figure_c1_data(results, run.starts, run.plan.seeds[0])
    texts = {
        MAIN: main_results(results, stats),
        STATS: cipher_stats(stats, partial=partial),
        BREAKDOWN: baseline_breakdown(results),
        METRICS: full_metrics(results, stats),
        CEILINGS: ceilings(results),
        FACTS: facts(results, stats, run.one_letter, run.status),
    }
    pdfs = {
        FIGURE_FOUR: save_pdf(draw_figure_four(four, partial=partial)),
        FIGURE_C1: save_pdf(draw_figure_c1(c1, partial=partial)),
    }
    return Artifacts(texts, pdfs, figure_data(four, c1))


def write_artifacts(out_dir: Path, artifacts: Artifacts, checks: Sequence[Check]) -> None:
    """Write every rendered file, ``figure-data.json`` and ``checks.json``."""
    for name, text in artifacts.texts.items():
        store.write_text_atomic(out_dir / name, text)
    for name, data in artifacts.pdfs.items():
        store.write_bytes_atomic(out_dir / name, data)
    store.write_json(out_dir / "figure-data.json", artifacts.figure_data)
    passed = all(check.passed for check in checks)
    store.write_json(
        out_dir / "checks.json", {"passed": passed, "checks": [asdict(c) for c in checks]}
    )


def build(
    run: GradedRun,
    out_dir: Path,
    stats: Mapping[Archive, ArchiveStats],
    contract: Mapping[Archive, ArchiveContract],
    *,
    latex: bool = True,
) -> tuple[Check, ...]:
    """Render, check and write the paper artifacts of a graded run; return the checks."""
    artifacts = render(run, stats, contract)
    context = Context(run.winners, contract, stats, planned_cells(run.plan), run.missing, latex)
    checks = run_checks(artifacts, context)
    write_artifacts(out_dir, artifacts, checks)
    return checks


def load_stats(
    args: argparse.Namespace,
    contract: Mapping[Archive, ArchiveContract],
    archives: Sequence[Archive] = ARCHIVES,
) -> dict[Archive, ArchiveStats]:
    """Load the gold of the given graded archives and return their Table B2 values."""
    roots = resolve_roots(
        args.data_root, cyphersolver=args.cyphersolver_repo, transcriptions=args.transcriptions_repo
    )
    return {a: archive_stats(load_gold(a, roots, contract[a])) for a in archives}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m replication.build_paper_artifacts", description=__doc__
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--cyphersolver-repo", type=Path, default=None)
    parser.add_argument("--transcriptions-repo", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--allow-partial", action="store_true")
    return parser


def _inputs(args: argparse.Namespace) -> tuple[GradedRun, dict[Archive, ArchiveStats]]:
    run = read_graded(args.run_dir)
    if run.missing and not args.allow_partial:
        raise BuildError(
            f"{len(run.missing)} planned jobs have no output (first {run.missing[0]}); "
            "pass --allow-partial to build a PARTIAL set"
        )
    used = {job.archive for job in run.plan.jobs if isinstance(job, EmJob | SaJob)}
    return run, load_stats(args, load_contract(), [a for a in ARCHIVES if a in used])


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; return the exit code."""
    args = _parser().parse_args(argv)
    try:
        run, stats = _inputs(args)
    except (BuildError, MissingSourceError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    out_dir: Path = args.out_dir or args.run_dir / "paper"
    checks = build(run, out_dir, stats, load_contract())
    for check in checks:
        print(f"{'pass' if check.passed else 'FAIL'}  {check.name}: {check.detail}")
    print(f"wrote {out_dir}")
    return 0 if all(check.passed for check in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
