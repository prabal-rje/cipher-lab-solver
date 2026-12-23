"""Grade every finished job of a run folder against the gold.

Usage: ``python -m replication.grade --run-dir R --data-root D [--cyphersolver-repo C]
[--transcriptions-repo T]``.

The command checks each output against the plan and the request config, and checks that
each CPU decode reproduces its EM job. It grades the search-effort subsets R = 1, 4, 16
and 32 (R = 100 must select the job's own start) and every decoded start. It also
searches for the best one-letter key on every fixed cut without noise. It writes
``graded/rows.jsonl``, ``graded/starts.jsonl``, ``graded/winners.json``,
``graded/one_letter.json`` and ``graded/status.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from itertools import product
from pathlib import Path

from attrs import frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.cli import load_plan
from benchmarks.paper_suite.data.archives import load_archive
from benchmarks.paper_suite.data.paths import MissingSourceError, resolve_roots
from benchmarks.paper_suite.matrix import FIXED_CUTS
from benchmarks.paper_suite.prepare import cipher_key
from benchmarks.paper_suite.solvers.decode_worker import selected_decode_problem
from benchmarks.paper_suite.solvers.em_worker import StartRecord, effort_starts, select_best_start
from benchmarks.paper_suite.spec import SMALL_CUT, Archive, DecodeJob, EmJob, Job, SaJob
from cipher_methods.fast_gpu.hills import train_start_rank_key
from replication.grading.gold import load_contract, load_gold
from replication.grading.one_letter import one_letter_accuracy
from replication.grading.rows import Graded, grade_fields, job_row, job_runs
from replication.grading.select import select_winners

__all__ = ["EFFORTS", "GradeError", "Grades", "grade_run", "load_graded", "main", "write_grades"]

EFFORTS = (1, 4, 16, 32, 100)


type _Pair = tuple[dict[str, object], dict[str, object]]


class GradeError(ValueError):
    """An output does not match its plan, its request or its EM job."""


def _read(path: Path) -> dict[str, object] | None:
    return store.as_record(store.read_json(path)) if path.exists() else None


def _checked(run_dir: Path, job: Job) -> tuple[dict[str, object], dict[str, object]] | None:
    request = _read(store.request_path(run_dir, job.job_id))
    output = _read(store.output_path(run_dir, job.job_id))
    if request is None or output is None:
        return None
    config = store.as_record(request.get("config"))
    problem = store.output_problem(output, job_id=job.job_id, config=config)
    if problem is not None:
        raise GradeError(f"{job.job_id}: {problem}")
    return request, output


@frozen
class _Starts:
    """The starts of one decoded EM job, each graded once."""

    records: tuple[StartRecord, ...]
    graded: dict[int, dict[str, object]]


def _graded_starts(
    run_dir: Path,
    request: Mapping[str, object],
    em: Mapping[str, object],
    decode: Mapping[str, object],
    graded: Graded,
) -> _Starts:
    records = tuple(
        StartRecord.from_json(store.as_record(s)) for s in store.as_list(em.get("starts"))
    )
    config = store.as_record(request.get("config"))
    inputs = store.as_record(request.get("inputs"))
    cipher = store.as_record(store.read_json(run_dir / store.text_field(inputs, "cipher")))
    runs = job_runs(graded, store.int_field(config, "noise_pct"), store.int_field(config, "seed"))
    lines = store.lines_field(cipher, "fit" if graded.gold.split == "fit" else "eval")
    fields: dict[int, dict[str, object]] = {}
    for raw in store.as_list(decode.get("starts")):
        start = store.as_record(raw)
        if start.get("decoded") is True:
            fields[store.int_field(start, "index")] = grade_fields(graded, runs, lines, start)
    return _Starts(records, fields)


def _efforts(total: int) -> tuple[int, ...]:
    return EFFORTS if total == EFFORTS[-1] else (1, total)


def _effort_rows(
    base: Mapping[str, object], em: Mapping[str, object], starts: _Starts
) -> list[dict[str, object]]:
    summaries = [record.summary for record in starts.records]
    glyphs, lower = store.int_field(em, "train_glyphs"), store.bool_field(em, "use_lower_bound")
    rows: list[dict[str, object]] = []
    for effort in _efforts(len(summaries)):
        among = effort_starts(effort, len(summaries))
        chosen = select_best_start(summaries, glyphs, among=among, use_lower_bound=lower)
        if effort == len(summaries) and chosen != em.get("selected_start"):
            raise GradeError(
                f"{base['job_id']}: R={effort} selects start {chosen}; "
                f"the job selected {em.get('selected_start')}"
            )
        if chosen is None or chosen not in starts.graded:
            raise GradeError(f"{base['job_id']}: no decoded start for R={effort}")
        if effort == len(summaries):
            continue  # the job row already holds the full-effort selection
        record = starts.records[chosen]
        bound = {"lower_bound": record.lower_bound, "val_bpg": record.val_bpg}
        rows.append(
            {**base, **bound, "effort": effort, "selected_start": chosen, **starts.graded[chosen]}
        )
    return rows


def _ranks(em: Mapping[str, object], starts: _Starts) -> dict[int, int]:
    """Rank the eligible starts by the selection rule: 1 is the worst, the selected start last."""
    glyphs, lower = store.int_field(em, "train_glyphs"), store.bool_field(em, "use_lower_bound")
    eligible = [record.summary for record in starts.records if record.eligible]
    order = sorted(
        eligible,
        key=lambda s: train_start_rank_key(s, glyphs=glyphs, use_lower_bound=lower),
        reverse=True,
    )
    return {summary.index: rank for rank, summary in enumerate(order, start=1)}


def _start_rows(job_id: str, em: Mapping[str, object], starts: _Starts) -> list[dict[str, object]]:
    ranks = _ranks(em, starts)
    return [
        {
            "job_id": job_id,
            "start": index,
            "rank": ranks.get(index),
            "status": starts.records[index].summary.status,
            "lower_bound": starts.records[index].lower_bound,
            "val_bpg": starts.records[index].val_bpg,
            "char_accuracy": fields["char_accuracy"],
            "key_accuracy": fields["key_accuracy"],
        }
        for index, fields in sorted(starts.graded.items())
    ]


def _decode_check(
    job: DecodeJob, em: Mapping[str, object] | None, decode: Mapping[str, object]
) -> None:
    if em is None:
        raise GradeError(f"{job.job_id}: the decode has no EM output {job.source_job_id}")
    problem = selected_decode_problem(em, decode)
    if problem is not None:
        raise GradeError(f"{job.job_id}: {problem}")


def _found(run_dir: Path, jobs: Sequence[Job]) -> tuple[dict[str, _Pair], list[str]]:
    found: dict[str, _Pair] = {}
    missing: list[str] = []
    for job in jobs:
        if isinstance(job, EmJob | SaJob | DecodeJob):
            pair = _checked(run_dir, job)
            if pair is None:
                missing.append(job.job_id)
            else:
                found[job.job_id] = pair
    return found, missing


def _decoded_rows(
    run_dir: Path,
    job: DecodeJob,
    found: Mapping[str, _Pair],
    rows: Sequence[Mapping[str, object]],
    graded: Graded | None,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    source = found.get(job.source_job_id)
    _decode_check(job, source[1] if source else None, found[job.job_id][1])
    if source is None or graded is None:
        return [], []
    base = next(r for r in rows if r["job_id"] == job.source_job_id)
    starts = _graded_starts(run_dir, source[0], source[1], found[job.job_id][1], graded)
    return _effort_rows(base, source[1], starts), _start_rows(job.source_job_id, source[1], starts)


def _one_letter(run_dir: Path, graded: Mapping[Archive, Graded]) -> dict[str, dict[str, float]]:
    """Score the best one-letter key of each archive on each fixed cut of the run."""
    out: dict[str, dict[str, float]] = {}
    for (archive, item), cut in product(graded.items(), (*FIXED_CUTS, *SMALL_CUT.values())):
        cipher = _read(run_dir / f"inputs/ciphers/{cipher_key(archive, cut, 0, 0, False)}.json")
        if cipher is None:
            continue
        gold = item.gold
        lines = store.lines_field(cipher, "fit" if gold.split == "fit" else "eval")
        vocabulary = frozenset(t for line in store.lines_field(cipher, "fit") for t in line.split())
        accuracy = one_letter_accuracy(gold.runs, lines, vocabulary, gold.language)
        out.setdefault(str(archive), {})[str(cut)] = accuracy
    return out


@frozen
class Grades:
    """Every graded row, the per-start rows of decoded jobs and the run status.

    ``one_letter`` holds the best one-letter key accuracy by archive and cut.
    """

    rows: list[dict[str, object]]
    starts: list[dict[str, object]]
    one_letter: dict[str, dict[str, float]]
    status: dict[str, object]


def grade_run(run_dir: Path, graded: Mapping[Archive, Graded]) -> Grades:
    """Grade every finished fitting job of a run folder.

    The plan needs no winners here: the stage-2 job IDs do not depend on them, and each
    row takes its cut and order from the request config.
    """
    plan = load_plan(run_dir)
    found, missing = _found(run_dir, plan.jobs)
    rows: list[dict[str, object]] = []
    starts: list[dict[str, object]] = []
    for job in plan.jobs:
        if isinstance(job, EmJob | SaJob) and job.job_id in found:
            request, output = found[job.job_id]
            rows.append(job_row(run_dir, request, output, graded.get(job.archive)))
    for job in plan.jobs:
        if isinstance(job, DecodeJob) and job.job_id in found:
            effort, per_start = _decoded_rows(run_dir, job, found, rows, graded.get(job.archive))
            rows.extend(effort)
            starts.extend(per_start)
    planned = sum(isinstance(j, EmJob | SaJob | DecodeJob) for j in plan.jobs)
    status: dict[str, object] = {"planned": planned, "complete": len(found), "missing": missing}
    return Grades(rows, starts, _one_letter(run_dir, graded), status)


def write_grades(run_dir: Path, grades: Grades) -> None:
    """Write every file of the ``graded`` folder."""
    folder = run_dir / "graded"
    for name, records in (("rows.jsonl", grades.rows), ("starts.jsonl", grades.starts)):
        text = "".join(
            json.dumps(r, sort_keys=True, allow_nan=False, ensure_ascii=False) + "\n"
            for r in records
        )
        store.write_text_atomic(folder / name, text)
    store.write_json(folder / "winners.json", select_winners(grades.rows))
    store.write_json(folder / "one_letter.json", grades.one_letter)
    store.write_json(folder / "status.json", grades.status)


def load_graded(
    roots_args: argparse.Namespace, archives: Sequence[Archive]
) -> dict[Archive, Graded]:
    """Load the gold of the graded archives that the plan uses."""
    roots = resolve_roots(
        roots_args.data_root,
        cyphersolver=roots_args.cyphersolver_repo,
        transcriptions=roots_args.transcriptions_repo,
    )
    contract = load_contract()
    out: dict[Archive, Graded] = {}
    for archive in archives:
        terms = contract[archive]
        if terms.split != "none":
            out[archive] = Graded(
                load_gold(archive, roots, terms), load_archive(archive, roots), terms.index
            )
    return out


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m replication.grade", description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--cyphersolver-repo", type=Path, default=None)
    parser.add_argument("--transcriptions-repo", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; return the exit code."""
    args = _parser().parse_args(argv)
    plan = load_plan(args.run_dir)
    archives = sorted(
        {job.archive for job in plan.jobs if isinstance(job, EmJob | SaJob)},
        key=list(Archive).index,
    )
    try:
        graded = load_graded(args, archives)
        grades = grade_run(args.run_dir, graded)
    except (MissingSourceError, GradeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    write_grades(args.run_dir, grades)
    status = grades.status
    print(
        f"graded {len(grades.rows)} rows; {status['complete']} of {status['planned']} jobs complete"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
