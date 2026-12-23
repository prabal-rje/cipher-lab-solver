"""Command line of the paper suite: ``cipher-lab-paper <command>``.

File map:

- The argument parser. The exit codes come from ``launch``.
- ``plan``: build the matrix, price it, write ``plan.json``.
- ``data-check`` and ``prepare``: check the sources; write inputs and requests.
- Plan parameters: ``plan_params`` and ``load_plan`` rebuild a plan from its run folder.
- ``run``: a dry run by default (no Modal call); ``--execute`` spends. With
  ``--backend local``, ``--execute`` runs the jobs on this machine's CPU and spends nothing.
- ``status``: outputs and ledger of a run folder, and the check against a bill.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from attrs import asdict

from benchmarks.paper_suite import cost, store
from benchmarks.paper_suite.data.cuts import CttsCapacityError
from benchmarks.paper_suite.data.paths import DataRoots, MissingSourceError, resolve_roots
from benchmarks.paper_suite.matrix import SEEDS, InventoryMismatchError, build_plan
from benchmarks.paper_suite.modal_app import billing, launch
from benchmarks.paper_suite.modal_app.billing import Ledger
from benchmarks.paper_suite.modal_app.launch import EXIT_ABORT, EXIT_BUDGET, EXIT_FAILED
from benchmarks.paper_suite.prepare import data_check, write_requests
from benchmarks.paper_suite.spec import (
    Archive,
    ArrivalMode,
    Block,
    Cut,
    DecodeJob,
    EmJob,
    Filters,
    Inventory,
    Job,
    Mode,
    Plan,
    SaJob,
    Solver,
    WarmupJob,
    Winners,
)

__all__ = [
    "EXIT_ABORT",
    "EXIT_BUDGET",
    "EXIT_FAILED",
    "load_plan",
    "load_winners",
    "main",
    "plan_params",
]


def _csv[T](parse: Callable[[str], T]) -> Callable[[str], tuple[T, ...]]:
    def convert(text: str) -> tuple[T, ...]:
        return tuple(parse(part) for part in text.split(",") if part)

    return convert


def _add_plan_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--mode", type=Mode, required=True)
    sub.add_argument("--inventory", type=Inventory.parse, required=True)
    sub.add_argument("--max-usd", type=float, required=True)
    sub.add_argument("--run-dir", type=Path, required=True)
    sub.add_argument("--seeds", type=_csv(int), default=())
    sub.add_argument("--blocks", type=_csv(Block), default=())
    sub.add_argument("--archives", type=_csv(Archive), default=())
    sub.add_argument("--solvers", type=_csv(Solver), default=())
    sub.add_argument(
        "--only",
        action="append",
        default=[],
        metavar="GLOB",
        help="part mode: keep only the jobs whose IDs match this glob (repeat for more globs)",
    )
    sub.add_argument("--cosimo-controls", action="store_true")
    sub.add_argument(
        "--arrival-mode",
        type=ArrivalMode,
        choices=tuple(ArrivalMode),
        default=ArrivalMode.AUTO,
        help="arrival mode of every EM job except the parity and probe jobs",
    )
    sub.add_argument("--gpus", type=int, default=10)
    sub.add_argument("--cpus", type=int, default=40)


def _add_data_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--data-root", type=Path, default=None)
    sub.add_argument("--cyphersolver-repo", type=Path, default=None)
    sub.add_argument("--transcriptions-repo", type=Path, default=None)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cipher-lab-paper", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    _add_plan_args(commands.add_parser("plan", help="build and price the job matrix"))
    _add_data_args(commands.add_parser("data-check", help="count Table B2 glyphs and corpora"))
    prepare = commands.add_parser("prepare", help="write inputs and requests (no spend)")
    _add_data_args(prepare)
    prepare.add_argument("--run-dir", type=Path, required=True)
    prepare.add_argument("--stage", type=int, choices=(1, 2), default=1)
    prepare.add_argument("--winners", type=Path, default=None)
    run = commands.add_parser("run", help="dispatch the jobs (a dry run unless --execute)")
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--stage", type=int, choices=(1, 2), default=1)
    run.add_argument("--winners", type=Path, default=None)
    spend = run.add_mutually_exclusive_group()
    spend.add_argument("--dry-run", action="store_true", help="price the run (the default)")
    spend.add_argument("--execute", action="store_true", help="start the Modal app and spend")
    run.add_argument(
        "--backend",
        choices=("modal", "local"),
        default="modal",
        help="modal: the Modal functions; local: this machine's CPU, with no spend",
    )
    run.add_argument("--force", default=None, help="rerun the jobs whose IDs match this glob")
    run.add_argument("--max-attempts", type=int, choices=(1, 2), default=2)
    status = commands.add_parser("status", help="outputs, ledger and bill of a run folder")
    status.add_argument("--run-dir", type=Path, required=True)
    status.add_argument("--winners", type=Path, default=None)
    status.add_argument("--billing-report", type=Path, default=None)
    return parser


def _roots(args: argparse.Namespace) -> DataRoots:
    return resolve_roots(
        args.data_root, cyphersolver=args.cyphersolver_repo, transcriptions=args.transcriptions_repo
    )


def _data_check_command(args: argparse.Namespace) -> int:
    try:
        roots = _roots(args)
    except MissingSourceError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED
    lines, passed = data_check(roots)
    print("\n".join(lines))
    return 0 if passed else EXIT_FAILED


def load_winners(path: Path) -> Winners:
    """Read ``graded/winners.json``."""
    record = store.as_record(store.read_json(path))
    return Winners(
        seg_cut=Cut(str(record["seg_cut"])),
        ctts_cut=Cut(str(record["ctts_cut"])),
        ctts_order=int(str(record["ctts_order"])),
        ct2_cut=Cut(str(record["ct2_cut"])),
        ct2_order=int(str(record["ct2_order"])),
    )


def _prepare_command(args: argparse.Namespace) -> int:
    winners = None if args.winners is None else load_winners(args.winners)
    plan = load_plan(args.run_dir, winners)
    try:
        count = write_requests(plan, _roots(args), args.run_dir, args.stage)
    except (MissingSourceError, CttsCapacityError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(f"wrote {count} requests to {args.run_dir / 'requests'}")
    return 0


def plan_params(args: argparse.Namespace) -> dict[str, object]:
    """Return the plan parameters that ``plan.json`` stores."""
    return {
        "mode": str(args.mode),
        "inventory": args.inventory.label(),
        "max_usd": args.max_usd,
        "seeds": list(args.seeds or SEEDS),
        "seed_filter": list(args.seeds) if args.mode == Mode.PART else [],
        "blocks": [str(b) for b in args.blocks],
        "archives": [str(a) for a in args.archives],
        "solvers": [str(s) for s in args.solvers],
        "only": list(args.only),
        "cosimo_controls": bool(args.cosimo_controls),
        "arrival_mode": str(args.arrival_mode),
        "gpu_cap": args.gpus,
        "cpu_cap": args.cpus,
    }


def _strings(params: dict[str, object], key: str) -> list[str]:
    items = store.as_list(params[key])
    if not all(isinstance(item, str) for item in items):
        raise ValueError(f"plan parameter {key} must be a list of strings")
    return [str(item) for item in items]


def _ints(params: dict[str, object], key: str) -> list[int]:
    items = store.as_list(params[key])
    numbers = [item for item in items if isinstance(item, int) and not isinstance(item, bool)]
    if len(numbers) != len(items):
        raise ValueError(f"plan parameter {key} must be a list of integers")
    return numbers


def _number(params: dict[str, object], key: str) -> float:
    value = params[key]
    if not isinstance(value, int | float):
        raise ValueError(f"plan parameter {key} must be a number")
    return float(value)


def _plan_from_params(params: dict[str, object], winners: Winners | None) -> Plan:
    seeds = _ints(params, "seeds")
    filters = Filters(
        blocks=frozenset(Block(b) for b in _strings(params, "blocks")),
        archives=frozenset(Archive(a) for a in _strings(params, "archives")),
        solvers=frozenset(Solver(s) for s in _strings(params, "solvers")),
        seeds=frozenset(_ints(params, "seed_filter")),
        # A plan written before this filter has no such key.
        only=frozenset(_strings(params, "only")) if "only" in params else frozenset(),
    )
    return build_plan(
        Mode(str(params["mode"])),
        Inventory.parse(str(params["inventory"])),
        max_usd=_number(params, "max_usd"),
        seeds=tuple(int(s) for s in seeds),
        filters=None if filters.is_empty() else filters,
        winners=winners,
        cosimo_controls=params["cosimo_controls"] is True,
        arrival_mode=ArrivalMode(str(params.get("arrival_mode", ArrivalMode.AUTO))),
        gpu_cap=int(_number(params, "gpu_cap")),
        cpu_cap=int(_number(params, "cpu_cap")),
    )


def load_plan(run_dir: Path, winners: Winners | None = None) -> Plan:
    """Rebuild the plan of a run folder from the parameters in ``plan.json``."""
    payload = store.as_record(store.read_json(run_dir / "plan.json"))
    return _plan_from_params(store.as_record(payload["params"]), winners)


def _job_record(job: Job) -> dict[str, object]:
    kinds: dict[type, str] = {EmJob: "em", SaJob: "sa", DecodeJob: "decode", WarmupJob: "warmup"}
    record: dict[str, object] = {"kind": kinds[type(job)], **asdict(job)}
    if isinstance(job, EmJob):
        record["inventory"] = job.inventory.label()
    return record


def _print_cost(plan: Plan, summary: cost.PlanCost) -> None:
    print(f"mode {plan.mode}, inventory {plan.inventory.label()}, seeds {list(plan.seeds)}")
    print(f"{'block':<10}{'GPU':>6}{'CPU':>6}{'USD':>10}")
    for name, gpu, cpu, usd in summary.by_block:
        print(f"{name:<10}{gpu:>6}{cpu:>6}{usd:>10.2f}")
    total = summary.gpu_jobs + summary.cpu_jobs
    print(f"{'total':<10}{summary.gpu_jobs:>6}{summary.cpu_jobs:>6}{summary.expected_usd:>10.2f}")
    print(f"jobs {total}; expected USD {summary.expected_usd:.2f}; P90 USD {summary.p90_usd:.2f}")
    print(
        f"ETA at {plan.gpu_cap} GPU and {plan.cpu_cap} CPU containers: {summary.eta_s / 3600:.1f} h"
    )


def _plan_command(args: argparse.Namespace) -> int:
    params = plan_params(args)
    try:
        plan = _plan_from_params(params, None)
    except InventoryMismatchError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_BUDGET
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_FAILED
    summary = cost.plan_cost(plan)
    _print_cost(plan, summary)
    payload = {
        "params": params,
        "summary": {
            "gpu_jobs": summary.gpu_jobs,
            "cpu_jobs": summary.cpu_jobs,
            "expected_usd": round(summary.expected_usd, 4),
            "p90_usd": round(summary.p90_usd, 4),
            "eta_hours": round(summary.eta_s / 3600, 3),
        },
        "jobs": [_job_record(job) for job in plan.jobs],
    }
    store.write_json(args.run_dir / "plan.json", payload)
    print(f"plan written to {args.run_dir / 'plan.json'}")
    if summary.p90_usd > plan.max_usd:
        print(
            f"error: P90 {summary.p90_usd:.2f} exceeds --max-usd {plan.max_usd:.2f}",
            file=sys.stderr,
        )
        return EXIT_BUDGET
    print(f"P90 USD {summary.p90_usd:.2f} is within --max-usd {plan.max_usd:.2f}")
    return 0


def _unresolved(plan: Plan, stage: int) -> list[str]:
    return [
        job.job_id
        for job in plan.jobs
        if job.stage <= stage and isinstance(job, EmJob | SaJob) and job.cut == Cut.WIN
    ]


def _print_outcome(outcome: launch.Outcome) -> None:
    print(
        f"spawned {outcome.spawned}; completed {len(outcome.completed)}; "
        f"failed {len(outcome.failed)}; ledger spend {outcome.spent_usd:.2f} USD"
    )
    for job_id, reason in outcome.failed:
        print(f"failed {job_id}: {reason}")
    for job_id in outcome.suspects:
        print(f"preemption suspect {job_id}: elapsed time above 1.5 x fit + 120 s")


def _execute(run: launch.Run, scan: launch.Scan, ledger: Ledger) -> int:
    if scan.missing:
        print(f"error: {len(scan.missing)} jobs have no request; run prepare", file=sys.stderr)
        return EXIT_FAILED
    settled = launch.settle_open_calls(ledger, launch.SystemClock().now())
    if settled:
        print(f"settled {settled:.2f} USD of calls that an earlier launcher left open")
    problem = launch.launch_problem(run, billing.spent_usd(ledger.events()))
    if problem is not None:
        print(f"error: {problem}", file=sys.stderr)
        return EXIT_BUDGET
    if not run.todo:
        print("every job of these stages has a valid output; nothing to dispatch")
        return 0
    from benchmarks.paper_suite.modal_app.backend import run_on_modal
    from benchmarks.paper_suite.solvers.payloads import RunFolderWorkers

    outcome = run_on_modal(run, RunFolderWorkers(run.run_dir), ledger)
    _print_outcome(outcome)
    return outcome.code


def _execute_local(run: launch.Run, scan: launch.Scan) -> int:
    if scan.missing:
        print(f"error: {len(scan.missing)} jobs have no request; run prepare", file=sys.stderr)
        return EXIT_FAILED
    from benchmarks.paper_suite.local_run import run_local

    outcome = run_local(run)
    _print_outcome(outcome)
    return outcome.code


def _local_dry_run(run: launch.Run, scan: launch.Scan) -> int:
    warmups = sum(1 for job in run.todo if isinstance(job, WarmupJob))
    print(
        f"local backend: {len(run.todo) - warmups} jobs to run on this CPU; "
        f"{warmups} warm-ups skipped; missing requests {len(scan.missing)}"
    )
    print("dry run: no job ran; --execute runs the jobs on this machine and spends nothing")
    return 0


def _modal_dry_run(run: launch.Run, scan: launch.Scan, ledger: Ledger) -> int:
    spent = billing.projected_spent_usd(ledger.events(), launch.SystemClock().now())
    print("\n".join(launch.dry_run_lines(run, scan, spent)))
    print("dry run: no Modal call was made; --execute starts the app and spends")
    return EXIT_BUDGET if launch.launch_problem(run, spent) else 0


def _run_command(args: argparse.Namespace) -> int:
    winners = None if args.winners is None else load_winners(args.winners)
    plan = load_plan(args.run_dir, winners)
    if unresolved := _unresolved(plan, args.stage):
        print(f"error: {unresolved[0]} and others need --winners", file=sys.stderr)
        return EXIT_FAILED
    run, scan = launch.load_run(
        args.run_dir,
        plan,
        stage=args.stage,
        force=args.force,
        max_attempts=args.max_attempts,
        execute=args.execute,
    )
    match args.backend, args.execute:
        case "local", True:
            return _execute_local(run, scan)
        case "local", _:
            return _local_dry_run(run, scan)
        case _, True:
            return _execute(run, scan, Ledger.of(args.run_dir))
        case _:
            return _modal_dry_run(run, scan, Ledger.of(args.run_dir))


def _status_command(args: argparse.Namespace) -> int:
    winners = None if args.winners is None else load_winners(args.winners)
    run, scan = launch.load_run(args.run_dir, load_plan(args.run_dir, winners), stage=2)
    events = Ledger.of(args.run_dir).events()
    print("\n".join(launch.status_lines(run, scan, events)))
    if args.billing_report is None:
        return 0
    rows = [store.as_record(row) for row in store.as_list(store.read_json(args.billing_report))]
    apps = frozenset(str(e["app_id"]) for e in events if e.get("event") == "session")
    check = billing.billing_check(billing.spent_usd(events), billing.billed_usd(rows, apps))
    verdict = "DIFFERS BY MORE THAN 10%" if check.flagged else "within 10%"
    print(f"ledger {check.ledger_usd:.2f} USD; bill {check.billed_usd:.2f} USD; {verdict}")
    return EXIT_FAILED if check.flagged else 0


_COMMANDS: dict[str, Callable[[argparse.Namespace], int]] = {
    "plan": _plan_command,
    "data-check": _data_check_command,
    "prepare": _prepare_command,
    "run": _run_command,
    "status": _status_command,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit code."""
    args = _parser().parse_args(argv)
    return _COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
