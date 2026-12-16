"""Modular CLI for selective paper replication (``python -m benchmarks.paper``).

Subcommands (zero cloud spend for ``list``, ``plan``, ``check-inputs``, ``status``,
``estimate``, and ``render``):
- ``list``: show all 16 groups, table/figure aliases, solvers, and backends.
- ``plan``: resolve the exact matching jobs with effective settings.
- ``check-inputs``: verify local availability of all 17 external corpora/ciphers.
- ``status``: summarize done, pending, missing-input, and incompatible jobs per group.
- ``estimate``: estimate pending compute seconds, wall time, and USD before launch.
- ``run``: execute selected pending jobs locally or on Modal (H100 + CPU auto-routed).
- ``render``: export ``paper_numbers.json``, Markdown, LaTeX tables, and figure CSV/JSON.

File map:
- Argument parsing & selection builder: ``build_parser``, ``criteria_from_args``.
- Read-only handlers: ``_cmd_list``, ``_cmd_plan``, ``_cmd_check_inputs``, ``_cmd_status``,
  ``_cmd_estimate``, ``_cmd_render``.
- Execution handlers: ``_run_local``, ``_run_modal``, ``_cmd_run``.
- Main entrypoint: ``main``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Final, Literal
from uuid import uuid4

from attrs import asdict, define
from attrs import evolve as replace

from cipher_methods.fast_gpu.engine import Device

from .data_paths import (
    InputStatus,
    check_local_inputs,
    format_input_check_report,
    missing_inputs_for_job,
    required_input_keys_for_job,
)
from .export import export_paper_artifacts
from .job_dispatch import DatasetStore, pack_resolved_job_bundle, run_single_job
from .job_payloads import (
    is_obj_dict,
    is_obj_list,
    round_opt,
    validate_saved_job_obj,
    verify_saved_job_matches,
)
from .paper_plan import (
    ALL_GROUPS,
    FIGURE_ALIASES,
    GROUP_DESCRIPTIONS,
    TABLE_ALIASES,
    SelectionCriteria,
    apply_overrides,
    build_paper_plan,
    estimate_plan,
    is_cpu_only_em_job,
    parse_csv_tokens,
    parse_int_ranges,
    parse_noise_rates,
    select_jobs,
)
from .sa_baselines import (
    SaJobPreparation,
    grade_sa_result,
    prepare_sa_job,
    run_sa_job_local,
)
from .suite import ReproPlan, RunJobSpec

# === Constants and helpers ===

type BackendId = Literal["local-cpu", "local-cuda", "modal-h100", "modal-cpu", "modal"]

_BACKENDS: Final[tuple[BackendId, ...]] = (
    "local-cpu",
    "local-cuda",
    "modal-h100",
    "modal-cpu",
    "modal",
)
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
_MODAL_SCRIPT: Final[Path] = Path(__file__).resolve().parent / "replicate_modal.py"


def _write_atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _as_profile(raw: str) -> Literal["paper", "verify"]:
    if raw == "paper":
        return "paper"
    if raw == "verify":
        return "verify"
    raise ValueError(f"Unsupported profile {raw!r}; expected 'paper' or 'verify'")


def _as_backend(raw: str) -> BackendId:
    for item in _BACKENDS:
        if item == raw:
            return item
    raise ValueError(f"Unsupported backend {raw!r}; expected one of {', '.join(_BACKENDS)}")


def _add_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile", choices=("paper", "verify"), default="paper", help="plan profile"
    )
    parser.add_argument(
        "--group",
        "--groups",
        dest="group",
        action="append",
        default=[],
        help="filter by group name(s)",
    )
    parser.add_argument(
        "--include-optional",
        action="append",
        default=[],
        help="include optional job group(s) (e.g. lampeter6-refcap)",
    )
    parser.add_argument("--table", action="append", default=[], help="filter by table alias(es)")
    parser.add_argument("--figure", action="append", default=[], help="filter by figure alias(es)")
    parser.add_argument(
        "--cipher",
        "--regime",
        dest="cipher",
        action="append",
        default=[],
        help="filter by cipher or regime ID(s)",
    )
    parser.add_argument("--solver", action="append", default=[], help="filter by solver(s)")
    parser.add_argument("--arm", action="append", default=[], help="filter by arm name(s)")
    parser.add_argument("--keys", action="append", default=[], help="filter by key seed(s)/ranges")
    parser.add_argument("--seeds", action="append", default=[], help="filter by search seed(s)")
    parser.add_argument("--noise", action="append", default=[], help="filter by noise rate (%%)")
    parser.add_argument(
        "--budget", action="append", default=[], help="filter by SA budget (1x/5x/3x5x)"
    )
    parser.add_argument("--kp", action="append", default=[], help="filter by max_unit_length K_p")
    parser.add_argument(
        "--replicate", action="append", default=[], help="filter by shuffle replicate index"
    )
    parser.add_argument("--run-id", action="append", default=[], help="filter by run_id glob(s)")
    parser.add_argument("--starts", type=int, default=None, help="override random-start count")
    parser.add_argument(
        "--max-updates", type=int, default=None, help="override EM update safety cap"
    )
    parser.add_argument(
        "--shuffles", type=int, default=None, help="cap shuffle replicates per target"
    )
    parser.add_argument("--noise-seed", type=int, default=None, help="override noise RNG seed")


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``python -m benchmarks.paper`` CLI argument parser.

    Examples:
        >>> p = build_parser()
        >>> p.prog
        'python -m benchmarks.paper'
    """
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.paper",
        description="Run selected experiments for paper replication.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List all 16 experiment groups, aliases, and solvers.")
    p_list.add_argument("--profile", choices=("paper", "verify"), default="paper")
    p_list.add_argument("--format", choices=("table", "json"), default="table")

    p_plan = sub.add_parser("plan", help="Resolve matching jobs and print effective settings.")
    _add_selection_args(p_plan)
    p_plan.add_argument("--format", choices=("table", "json"), default="table")

    p_chk = sub.add_parser("check-inputs", help="Check local readiness of required inputs.")
    _add_selection_args(p_chk)

    p_stat = sub.add_parser("status", help="Compare resolved jobs against saved JSON results.")
    _add_selection_args(p_stat)
    p_stat.add_argument("--out-dir", type=Path, default=Path.cwd() / "paper-results")

    p_est = sub.add_parser("estimate", help="Estimate compute time and USD cost without running.")
    _add_selection_args(p_est)
    p_est.add_argument("--out-dir", type=Path, default=None)
    p_est.add_argument("--backend", choices=_BACKENDS, default="modal")
    p_est.add_argument("--max-workers", type=int, default=4)
    p_est.add_argument("--overwrite", action="store_true")
    p_est.add_argument("--format", choices=("table", "json"), default="table")

    p_run = sub.add_parser("run", help="Execute selected pending jobs locally or on Modal.")
    _add_selection_args(p_run)
    p_run.add_argument("--backend", choices=_BACKENDS, default="local-cpu")
    p_run.add_argument("--out-dir", type=Path, default=Path.cwd() / "paper-results")
    p_run.add_argument("--skip-existing", dest="skip_existing", action="store_true", default=True)
    p_run.add_argument("--overwrite", dest="skip_existing", action="store_false")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--skip-missing", action="store_true")
    p_run.add_argument("--max-workers", type=int, default=4)
    p_run.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="cumulative Modal spend cap in USD across runs sharing --out-dir",
    )
    p_run.add_argument(
        "--em-timeout",
        type=int,
        default=3600,
        help="per-job Modal H100 EM timeout in seconds (min 30)",
    )
    p_run.add_argument(
        "--sa-timeout",
        type=int,
        default=1800,
        help="per-job Modal CPU SA timeout in seconds (min 30)",
    )

    p_ren = sub.add_parser("render", help="Render paper_numbers.json, Markdown, LaTeX, and CSVs.")
    _add_selection_args(p_ren)
    p_ren.add_argument("--out-dir", type=Path, default=Path.cwd() / "paper-results")
    p_ren.add_argument("--require-complete", action="store_true")

    p_pil = sub.add_parser(
        "check-pilot",
        help="Validate key-400 Tranche 2 pilots, simulate wave spend, and compute eval timeout.",
    )
    p_pil.add_argument("--profile", choices=("paper",), default="paper")
    p_pil.add_argument("--out-dir", type=Path, default=Path.cwd() / "paper-results-v2")
    p_pil.add_argument("--pre-pilot-usd", type=float, default=0.0)
    p_pil.add_argument("--allowance-usd", type=float, default=35.0)
    p_pil.add_argument("--max-workers", type=int, default=9)
    p_pil.add_argument("--print-timeout-only", action="store_true")
    return parser


def _str_list(obj: object) -> list[str]:
    if not is_obj_list(obj):
        return []
    return [str(x) for x in obj]


def criteria_from_args(ns: argparse.Namespace) -> SelectionCriteria:
    """Convert parsed CLI arguments into a ``SelectionCriteria`` object.

    Examples:
        >>> ns = build_parser().parse_args(["plan", "--group", "germanc", "--keys", "201..202"])
        >>> c = criteria_from_args(ns)
        >>> c.groups, sorted(c.keys)
        (('germanc',), [201, 202])
    """
    return SelectionCriteria(
        groups=parse_csv_tokens(_str_list(ns.group)),
        tables=parse_csv_tokens(_str_list(ns.table)),
        figures=parse_csv_tokens(_str_list(ns.figure)),
        ciphers=parse_csv_tokens(_str_list(ns.cipher)),
        solvers=parse_csv_tokens(_str_list(ns.solver)),
        arms=parse_csv_tokens(_str_list(ns.arm)),
        keys=parse_int_ranges(_str_list(ns.keys)),
        seeds=parse_int_ranges(_str_list(ns.seeds)),
        noise_rates=parse_noise_rates(_str_list(ns.noise)),
        budgets=parse_csv_tokens(_str_list(ns.budget)),
        kps=parse_int_ranges(_str_list(ns.kp)),
        replicates=parse_csv_tokens(_str_list(ns.replicate)),
        run_ids=parse_csv_tokens(_str_list(ns.run_id)),
    )


def _resolve_plan(ns: argparse.Namespace) -> ReproPlan:
    opt = parse_csv_tokens(_str_list(getattr(ns, "include_optional", [])))
    base = build_paper_plan(_as_profile(str(ns.profile)), include_optional=opt)
    crit = criteria_from_args(ns)
    selected = select_jobs(base, crit)
    overridden = apply_overrides(
        selected,
        starts=ns.starts if isinstance(ns.starts, int) else None,
        max_updates=ns.max_updates if isinstance(ns.max_updates, int) else None,
        shuffles=ns.shuffles if isinstance(ns.shuffles, int) else None,
        noise_seed=ns.noise_seed if isinstance(ns.noise_seed, int) else None,
    )
    if not overridden:
        raise ValueError("Selection matched 0 jobs. Check your --group / --table / --cipher flags.")
    return replace(base, jobs=overridden)


# === Read-only subcommands ===


def _cmd_list(ns: argparse.Namespace) -> int:
    plan = build_paper_plan(_as_profile(str(ns.profile)))
    by_group = Counter(j.group for j in plan.jobs)
    if str(ns.format) == "json":
        print(
            json.dumps(
                {
                    "profile": plan.profile,
                    "total_jobs": len(plan.jobs),
                    "groups": {
                        g: {"jobs": by_group.get(g, 0), "description": GROUP_DESCRIPTIONS[g]}
                        for g in ALL_GROUPS
                    },
                    "table_aliases": dict(TABLE_ALIASES),
                    "figure_aliases": dict(FIGURE_ALIASES),
                    "solvers": ["joint-em", "ct2", "ctts"],
                    "backends": list(_BACKENDS),
                },
                indent=2,
            )
        )
        return 0
    print(
        f"Profile: {plan.profile} ({len(plan.jobs)} total jobs across {len(ALL_GROUPS)} groups)\n"
    )
    print("Groups (--group):")
    for g in ALL_GROUPS:
        print(f"  {g:<20} {by_group.get(g, 0):>4} jobs | {GROUP_DESCRIPTIONS[g]}")
    print("\nCanonical tables (--table): " + ", ".join(sorted(set(TABLE_ALIASES.values()))))
    print("Canonical figures (--figure): " + ", ".join(sorted(set(FIGURE_ALIASES.values()))))
    print("Solvers (--solver): joint-em, ct2, ctts")
    print("Backends (--backend): " + ", ".join(_BACKENDS))
    return 0


def _cmd_plan(ns: argparse.Namespace) -> int:
    plan = _resolve_plan(ns)
    if str(ns.format) == "json":
        print(json.dumps([asdict(j) for j in plan.jobs], indent=2))
        return 0
    print(f"Resolved {len(plan.jobs)} job(s) in profile={plan.profile!r}:")
    for j in plan.jobs:
        rep_s = "intact" if j.replicate is None else f"shuf:{j.replicate:02d}"
        noise_s = f"n={j.noise_rate_pct}%" if j.noise_rate_pct > 0 else "clean"
        tags = ",".join((*j.tables, *j.figures)) or "-"
        print(
            f"  {j.run_id:<38} | {j.group:<18} | {j.solver:<8} | {j.cell:<15} | "
            f"k={j.key_seed:<3} | {noise_s:<5} | {rep_s:<7} | R={j.starts:<4} | {tags}"
        )
    return 0


def _cmd_check_inputs(ns: argparse.Namespace) -> int:
    plan = _resolve_plan(ns)
    req_keys = frozenset(
        k
        for j in plan.jobs
        for k in required_input_keys_for_job(j.section, j.regime, j.reference_tag)
    )
    report, all_ready = format_input_check_report(
        check_local_inputs(), profile=plan.profile, section="selected", required_keys=req_keys
    )
    print(report)
    return 0 if all_ready else 1


def _collect_status_counts(
    plan: ReproPlan, out_dir: Path
) -> tuple[dict[str, dict[str, int]], list[str]]:
    jobs_dir = out_dir / "jobs"
    by_key = {s.key: s for s in check_local_inputs()}
    stats: dict[str, dict[str, int]] = {}
    incompat_examples: list[str] = []
    for j in plan.jobs:
        st = stats.setdefault(
            j.group, {"total": 0, "done": 0, "pending": 0, "missing_input": 0, "incompatible": 0}
        )
        st["total"] += 1
        jpath = jobs_dir / f"{j.run_id}.json"
        if jpath.is_file():
            raw: object = json.loads(jpath.read_text(encoding="utf-8"))
            mm = (
                validate_saved_job_obj(raw, plan, j)
                if is_obj_dict(raw)
                else [f"corrupt JSON object in {jpath.name}"]
            )
            if mm:
                st["incompatible"] += 1
                if len(incompat_examples) < 5:
                    incompat_examples.append(f"{j.run_id}: {mm[0]}")
            else:
                st["done"] += 1
            continue
        miss = missing_inputs_for_job(j.section, j.regime, j.reference_tag, by_key)
        st["missing_input" if miss else "pending"] += 1
    return stats, incompat_examples


def _cmd_status(ns: argparse.Namespace) -> int:
    plan = _resolve_plan(ns)
    out_dir = Path(ns.out_dir)
    stats, incompat_examples = _collect_status_counts(plan, out_dir)
    print(f"Status for profile={plan.profile!r} in {out_dir}:")
    print(f"  {'Group':<20} {'Total':>6} {'Done':>6} {'Pending':>8} {'Missing':>8} {'Conflict':>9}")
    tot: Counter[str] = Counter()
    ordered_groups = [
        *(g for g in ALL_GROUPS if g in stats),
        *(g for g in sorted(stats) if g not in ALL_GROUPS),
    ]
    for g in ordered_groups:
        row = stats[g]
        for k, v in row.items():
            tot[k] += v
        print(
            f"  {g:<20} {row['total']:>6} {row['done']:>6} {row['pending']:>8} "
            f"{row['missing_input']:>8} {row['incompatible']:>9}"
        )
    print(
        f"  {'TOTAL':<20} {tot['total']:>6} {tot['done']:>6} {tot['pending']:>8} "
        f"{tot['missing_input']:>8} {tot['incompatible']:>9}"
    )
    if incompat_examples:
        print("\nConfig conflicts (use --overwrite or a fresh --out-dir):")
        for ex in incompat_examples:
            print(f"  - {ex}")
    return 0


def _pending_jobs(
    plan: ReproPlan,
    out_dir: Path | None,
    *,
    skip_existing: bool,
    skip_missing: bool,
) -> tuple[list[RunJobSpec], int, int]:
    jobs_dir = None if out_dir is None else (out_dir / "jobs")
    by_key: Mapping[str, InputStatus] = (
        {s.key: s for s in check_local_inputs()} if skip_missing else {}
    )
    pending: list[RunJobSpec] = []
    skipped_done = 0
    skipped_miss = 0
    for j in plan.jobs:
        if skip_existing and jobs_dir is not None:
            jpath = jobs_dir / f"{j.run_id}.json"
            if jpath.is_file():
                verify_saved_job_matches(jpath, plan, j)
                skipped_done += 1
                continue
        if skip_missing:
            miss = missing_inputs_for_job(j.section, j.regime, j.reference_tag, by_key)
            if miss:
                skipped_miss += 1
                continue
        pending.append(j)
    return pending, skipped_done, skipped_miss


def _cmd_estimate(ns: argparse.Namespace) -> int:
    plan = _resolve_plan(ns)
    out_dir = Path(ns.out_dir) if ns.out_dir is not None else None
    backend = _as_backend(str(ns.backend))
    pending, done_n, _ = _pending_jobs(
        plan, out_dir, skip_existing=not bool(ns.overwrite), skip_missing=False
    )
    _validate_backend_routing(pending, backend)
    est = estimate_plan(pending, backend=backend, max_workers=int(ns.max_workers))
    if str(ns.format) == "json":
        print(json.dumps({**asdict(est), "skipped_done": done_n, "backend": backend}, indent=2))
        return 0
    print(
        f"Estimate ({backend}, workers={ns.max_workers}): {est.total_jobs} pending "
        f"({done_n} already done) | EM={est.em_jobs}, CT2={est.ct2_jobs}, CTTS={est.ctts_jobs}"
    )
    print(
        f"  GPU-s: {est.est_gpu_seconds:.1f}s | CPU-s: {est.est_cpu_seconds:.1f}s | "
        f"Wall: ~{est.est_wall_seconds:.0f}s | Est. USD: ${est.est_usd:.3f}"
    )
    return 0


_H100_RATE_USD_PER_SEC: Final[float] = 0.00128
_PILOT_NONNULL_EVENTS: Final[float] = 1289.0
_WAVE_OVERHEAD_S: Final[int] = 65
_SCALEDOWN_S: Final[int] = 5
_MIN_EM_JOB_S: Final[int] = 20


@define(frozen=True, slots=True)
class PilotCheckResult:
    """Validated Tranche 2 dev-pilot timings, VRAM, wave-projected spend, and eval timeout."""

    pilot_seconds: Mapping[str, float]
    peak_cuda_memory_mb: float
    peak_cuda_reserved_mb: float
    pending_eval_jobs: int
    completed_in_sim: int
    pilot_spent_usd: float
    projected_eval_usd: float
    projected_total_usd: float
    allowance_usd: float
    eval_timeout_seconds: int
    within_allowance: bool


def _require_pos_float(raw: Mapping[str, object], key: str, run_id: str) -> float:
    v = raw.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        f = float(v)
        if math.isfinite(f) and f > 0.0:
            return f
    raise RuntimeError(f"Validated H100 pilot {run_id} is missing positive finite {key!r}")


def _validate_pilot_known_key(
    jobs_dir: Path, plan: ReproPlan, kk_jobs: Sequence[RunJobSpec]
) -> None:
    if len(kk_jobs) != 2:
        raise RuntimeError(f"Expected 2 key-400 known-key pilot controls, found {len(kk_jobs)}")
    for kj in kk_jobs:
        jpath = jobs_dir / f"{kj.run_id}.json"
        if not jpath.is_file():
            raise RuntimeError(f"Missing validated known-key pilot receipt: {kj.run_id}")
        raw: object = json.loads(jpath.read_text(encoding="utf-8"))
        if not is_obj_dict(raw):
            raise RuntimeError(f"Corrupt known-key pilot JSON: {kj.run_id}")
        errs = validate_saved_job_obj(raw, plan, kj)
        if errs:
            raise RuntimeError(f"Invalid known-key pilot {kj.run_id}: {errs[0]}")
        ea, en = raw.get("exact_all"), raw.get("exact_nonnull")
        ok = (
            isinstance(ea, (int, float))
            and not isinstance(ea, bool)
            and float(ea) >= 1.0 - 1e-6
            and isinstance(en, (int, float))
            and not isinstance(en, bool)
            and float(en) >= 1.0 - 1e-6
        )
        if not ok:
            raise RuntimeError(
                f"Known-key pilot {kj.run_id} failed 100% sanity check "
                f"(exact_all={ea!r}, exact_nonnull={en!r})"
            )


def _load_validated_h100_pilots(
    jobs_dir: Path, plan: ReproPlan, pilots: Sequence[RunJobSpec]
) -> tuple[dict[str, float], float, float]:
    times: dict[str, float] = {}
    alloc_mbs: list[float] = []
    res_mbs: list[float] = []
    for pj in pilots:
        jpath = jobs_dir / f"{pj.run_id}.json"
        if not jpath.is_file():
            raise RuntimeError(f"Missing validated H100 pilot receipt: {pj.run_id}")
        raw: object = json.loads(jpath.read_text(encoding="utf-8"))
        if not is_obj_dict(raw):
            raise RuntimeError(f"Corrupt pilot JSON object: {pj.run_id}")
        errs = validate_saved_job_obj(raw, plan, pj)
        if errs:
            raise RuntimeError(f"Invalid pilot receipt {pj.run_id}: {errs[0]}")
        times[pj.cell] = _require_pos_float(raw, "worker_wall_seconds", pj.run_id)
        alloc = _require_pos_float(raw, "peak_cuda_memory_mb", pj.run_id)
        res = _require_pos_float(raw, "peak_cuda_reserved_mb", pj.run_id)
        if res + 1e-6 < alloc:
            raise RuntimeError(
                f"Pilot {pj.run_id} has peak_cuda_reserved_mb ({res}) < "
                f"peak_cuda_memory_mb ({alloc})"
            )
        alloc_mbs.append(alloc)
        res_mbs.append(res)
    if "L7_dev_n15" not in times or "L7_dev_n45" not in times:
        raise RuntimeError(
            f"Expected both L7_dev_n15 and L7_dev_n45 pilot receipts, got {sorted(times)}"
        )
    return times, round(max(alloc_mbs), 2), round(max(res_mbs), 2)


def _pending_eval_jobs(
    jobs_dir: Path, plan: ReproPlan, evals: Sequence[RunJobSpec]
) -> list[RunJobSpec]:
    pending: list[RunJobSpec] = []
    for ej in evals:
        jpath = jobs_dir / f"{ej.run_id}.json"
        if not jpath.is_file():
            pending.append(ej)
            continue
        raw: object = json.loads(jpath.read_text(encoding="utf-8"))
        if not is_obj_dict(raw):
            raise RuntimeError(f"Corrupt evaluation receipt JSON: {ej.run_id}")
        errs = validate_saved_job_obj(raw, plan, ej)
        if errs:
            raise RuntimeError(f"Invalid existing evaluation receipt {ej.run_id}: {errs[0]}")
    return pending


def _fit_wave_sim(rem_items: int, max_w: int, job_to: int, rem_usd: float) -> tuple[int, int]:
    if rem_items <= 0 or not math.isfinite(rem_usd) or rem_usd <= 0.0:
        return 0, 0
    min_one = float(_MIN_EM_JOB_S + _WAVE_OVERHEAD_S) * _H100_RATE_USD_PER_SEC
    if rem_usd < min_one:
        return 0, 0
    per_full = float(job_to + _WAVE_OVERHEAD_S) * _H100_RATE_USD_PER_SEC
    if rem_usd >= per_full:
        return max(1, min(max_w, rem_items, int(rem_usd / per_full))), job_to
    cap_to = min(
        job_to, max(_MIN_EM_JOB_S, int(rem_usd / _H100_RATE_USD_PER_SEC) - _WAVE_OVERHEAD_S)
    )
    return 1, cap_to


def _plan_wave_sim(
    rem_items: int, pool_size: int, cur_to: int, rem_usd: float
) -> tuple[int, int, bool]:
    if rem_items <= 0 or not math.isfinite(rem_usd) or rem_usd <= 0.0:
        return 0, 0, False
    per_w = float(cur_to + _WAVE_OVERHEAD_S) * _H100_RATE_USD_PER_SEC
    if rem_usd >= per_w:
        return max(1, min(pool_size, rem_items, int(rem_usd / per_w))), cur_to, False
    new_to = int(rem_usd / _H100_RATE_USD_PER_SEC) - _WAVE_OVERHEAD_S
    if new_to < _MIN_EM_JOB_S:
        return 0, 0, False
    return 1, min(cur_to, new_to), True


def _simulate_modal_em_waves(
    durations_s: Sequence[float],
    *,
    max_workers: int,
    job_timeout: int,
    remaining_usd: float,
) -> tuple[float, int]:
    if not durations_s:
        return 0.0, 0
    first_n, first_to = _fit_wave_sim(
        len(durations_s), max(1, min(max_workers, 9)), job_timeout, remaining_usd
    )
    if first_n == 0:
        return 0.0, 0
    pool_size, cur_to, spent, prev_active, cursor = (
        min(first_n, len(durations_s)),
        first_to,
        0.0,
        0,
        0,
    )
    while cursor < len(durations_s):
        wave_n, wave_to, rebind = _plan_wave_sim(
            len(durations_s) - cursor, pool_size, cur_to, remaining_usd - spent
        )
        if rebind:
            spent += float(_SCALEDOWN_S * prev_active) * _H100_RATE_USD_PER_SEC
            prev_active = 0
            wave_n, wave_to, _ = _plan_wave_sim(
                len(durations_s) - cursor, 1, wave_to, remaining_usd - spent
            )
        if wave_n == 0:
            break
        if rebind:
            cur_to, pool_size = wave_to, 1
        wave = durations_s[cursor : cursor + wave_n]
        if any(d > float(cur_to) for d in wave):
            break
        cursor += wave_n
        active_c = min(wave_n, pool_size)
        spent += max(sum(wave), max(wave) * float(active_c)) * _H100_RATE_USD_PER_SEC
        prev_active = active_c
    spent += float(_SCALEDOWN_S * prev_active) * _H100_RATE_USD_PER_SEC
    return spent, cursor


def _project_eval_fit_seconds(job: RunJobSpec, t_15: float, t_45: float) -> float:
    scale_full = 1700.0 / _PILOT_NONNULL_EVENTS
    match job.cell:
        case "L7_n45":
            base = t_45 * scale_full
        case "L7_n30":
            base = 0.5 * (t_15 + t_45) * scale_full
        case "L7_n15":
            base = t_15 * scale_full
        case "L7_n45_e850":
            base = t_45 * (850.0 / _PILOT_NONNULL_EVENTS)
        case "L7_n45_e425":
            base = t_45 * (425.0 / _PILOT_NONNULL_EVENTS)
        case "L6":
            base = 0.65 * t_15 * scale_full
        case _:
            base = max(t_15, t_45) * scale_full
    return base if job.boundaries == "hidden" else 0.35 * base


def _pilot_ledger_delta_usd(out_dir: Path, pre_pilot_usd: float) -> float:
    rpath = out_dir / "modal_last_report.json"
    if not rpath.is_file():
        return 0.0
    rep: object = json.loads(rpath.read_text(encoding="utf-8"))
    if not is_obj_dict(rep):
        return 0.0
    est = rep.get("estimated_usd")
    if isinstance(est, (int, float)) and not isinstance(est, bool) and math.isfinite(float(est)):
        return max(0.0, float(est) - pre_pilot_usd)
    return 0.0


def evaluate_tranche2_pilot(
    out_dir: Path,
    *,
    profile: Literal["paper"] = "paper",
    pre_pilot_usd: float = 0.0,
    allowance_usd: float = 35.0,
    max_workers: int = 9,
) -> PilotCheckResult:
    """Validate key-400 Tranche 2 pilots + known-key controls and simulate Modal wave spend.

    Examples:
        >>> callable(evaluate_tranche2_pilot)
        True
    """
    plan = build_paper_plan(profile)
    hc_k400 = [j for j in plan.jobs if j.group == "hard-controls" and j.key_seed == 400]
    pilots = [j for j in hc_k400 if j.solver == "joint-em" and not is_cpu_only_em_job(j)]
    kk_pilots = [j for j in hc_k400 if is_cpu_only_em_job(j)]
    evals = [
        j
        for j in plan.jobs
        if j.group == "hard-controls"
        and j.key_seed != 400
        and j.solver == "joint-em"
        and not is_cpu_only_em_job(j)
    ]
    jobs_dir = out_dir / "jobs"
    _validate_pilot_known_key(jobs_dir, plan, kk_pilots)
    times, peak_alloc, peak_res = _load_validated_h100_pilots(jobs_dir, plan, pilots)
    pending = _pending_eval_jobs(jobs_dir, plan, evals)
    t_15, t_45 = times["L7_dev_n15"], times["L7_dev_n45"]
    all_eval_secs = [_project_eval_fit_seconds(ej, t_15, t_45) for ej in evals]
    pend_secs = [_project_eval_fit_seconds(ej, t_15, t_45) for ej in pending]
    slowest_s = max([*all_eval_secs, max(t_15, t_45) * (1700.0 / _PILOT_NONNULL_EVENTS)])
    eval_timeout = max(30, math.ceil(1.5 * slowest_s))
    spent_so_far = max(
        _pilot_ledger_delta_usd(out_dir, pre_pilot_usd),
        (t_15 + t_45) * _H100_RATE_USD_PER_SEC,
    )
    proj_wave_usd, sim_done = _simulate_modal_em_waves(
        pend_secs,
        max_workers=max_workers,
        job_timeout=eval_timeout,
        remaining_usd=max(0.0, allowance_usd - spent_so_far),
    )
    proj_tot = spent_so_far + proj_wave_usd
    can_finish = (sim_done == len(pending)) and (proj_tot <= allowance_usd + 1e-9)
    return PilotCheckResult(
        pilot_seconds=times,
        peak_cuda_memory_mb=peak_alloc,
        peak_cuda_reserved_mb=peak_res,
        pending_eval_jobs=len(pending),
        completed_in_sim=sim_done,
        pilot_spent_usd=round(spent_so_far, 2),
        projected_eval_usd=round(proj_wave_usd, 2),
        projected_total_usd=round(proj_tot, 2),
        allowance_usd=round(allowance_usd, 2),
        eval_timeout_seconds=eval_timeout,
        within_allowance=can_finish,
    )


def _cmd_check_pilot(ns: argparse.Namespace) -> int:
    try:
        res = evaluate_tranche2_pilot(
            Path(ns.out_dir),
            profile="paper",
            pre_pilot_usd=float(ns.pre_pilot_usd),
            allowance_usd=float(ns.allowance_usd),
            max_workers=int(ns.max_workers),
        )
    except RuntimeError as exc:
        print(f"[check-pilot] STOP: {exc}", file=sys.stderr)
        return 1
    summary = (
        f"[check-pilot] L7_dev_n15={res.pilot_seconds['L7_dev_n15']:.1f}s, "
        f"L7_dev_n45={res.pilot_seconds['L7_dev_n45']:.1f}s | "
        f"peak_alloc={res.peak_cuda_memory_mb} MB, peak_reserved={res.peak_cuda_reserved_mb} MB | "
        f"spent=${res.pilot_spent_usd:.2f} + "
        f"wave_eval({res.completed_in_sim}/{res.pending_eval_jobs})="
        f"${res.projected_eval_usd:.2f} -> ${res.projected_total_usd:.2f} "
        f"vs ${res.allowance_usd:.2f} | eval_timeout={res.eval_timeout_seconds}s"
    )
    if not res.within_allowance:
        print(summary, file=sys.stderr)
        print(
            f"[check-pilot] STOP: wave dispatcher completes {res.completed_in_sim}/"
            f"{res.pending_eval_jobs} pending fits under ${res.allowance_usd:.2f} "
            f"(projected ${res.projected_total_usd:.2f}); ask owner approval before evaluation.",
            file=sys.stderr,
        )
        return 1
    if bool(ns.print_timeout_only):
        print(summary, file=sys.stderr)
        print(res.eval_timeout_seconds)
    else:
        print(summary)
    return 0


def _cmd_render(ns: argparse.Namespace) -> int:
    plan = _resolve_plan(ns)
    res = export_paper_artifacts(
        Path(ns.out_dir),
        plan=plan,
        require_complete=bool(ns.require_complete),
    )
    print(
        f"Rendered {res.job_count} job(s) -> {res.numbers_json} "
        f"(missing={len(res.missing_run_ids)}, ceiling_violations={len(res.ceiling_violations)})"
    )
    print(res.summary_md.read_text(encoding="utf-8"))
    return 0


# === Execution subcommands ===


def _validate_backend_routing(jobs: Sequence[RunJobSpec], backend: BackendId) -> None:
    has_em = any(j.solver == "joint-em" for j in jobs)
    has_sa = any(j.solver in ("ct2", "ctts") for j in jobs)
    if backend == "modal-h100" and has_sa:
        raise ValueError(
            "Backend 'modal-h100' only runs Joint-EM jobs; use --backend modal or modal-cpu."
        )
    if backend == "modal-cpu" and has_em:
        raise ValueError(
            "Backend 'modal-cpu' only runs CT2/CTTS jobs; use --backend modal or modal-h100."
        )
    if backend == "local-cuda" and has_sa:
        raise ValueError(
            "Backend 'local-cuda' only runs Joint-EM jobs; use --backend local-cpu or modal."
        )


def _run_local(
    plan: ReproPlan,
    pending: Sequence[RunJobSpec],
    out_dir: Path,
    *,
    device: Device,
) -> int:
    jobs_dir = out_dir / "jobs"
    sa_raw_dir = out_dir / "sa_raw"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    store = DatasetStore(plan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, job in enumerate(pending, start=1):
            print(f"[local {idx}/{len(pending)}] RUN {job.run_id} ({job.solver})", flush=True)
            t0 = perf_counter()
            if job.solver == "joint-em":
                payload, _ = run_single_job(job, plan, store, device)
                payload["job_wall_seconds"] = round_opt(perf_counter() - t0, 2)
                _write_atomic_json(jobs_dir / f"{job.run_id}.json", payload)
            else:
                cache_dir = out_dir / "sa_subruns" / job.run_id if job.solver == "ctts" else None
                graded, raw_env = run_sa_job_local(
                    job, plan, store, subrun_cache_dir=cache_dir
                )
                graded["job_wall_seconds"] = round_opt(perf_counter() - t0, 2)
                _write_atomic_json(sa_raw_dir / f"{job.run_id}.json", raw_env)
                _write_atomic_json(jobs_dir / f"{job.run_id}.json", graded)
    return 0


def _resolve_modal_bin() -> str:
    found = shutil.which("modal")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "modal"
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("Could not find 'modal' CLI on PATH or ~/.local/bin/modal")


def _pack_modal_queues(
    plan: ReproPlan, pending: Sequence[RunJobSpec]
) -> tuple[
    list[tuple[str, bytes]],
    list[dict[str, object]],
    list[dict[str, object]],
    dict[str, SaJobPreparation],
]:
    store = DatasetStore(plan)
    em_items: list[tuple[str, bytes]] = []
    ct2_reqs: list[dict[str, object]] = []
    ctts_reqs: list[dict[str, object]] = []
    sa_preps: dict[str, SaJobPreparation] = {}
    for job in pending:
        if job.solver == "joint-em":
            em_items.append((job.run_id, pack_resolved_job_bundle(plan, job, store)))
            continue
        prep = prepare_sa_job(job, plan, store)
        sa_preps[job.run_id] = prep
        (ct2_reqs if job.solver == "ct2" else ctts_reqs).append(prep.request)
    return em_items, ct2_reqs, ctts_reqs, sa_preps


def _grade_completed_sa_raw(
    plan: ReproPlan,
    out_dir: Path,
    sa_preps: Mapping[str, SaJobPreparation],
    *,
    batch_id: str,
) -> None:
    if not sa_preps:
        return
    sa_raw_dir = out_dir / "sa_raw"
    jobs_dir = out_dir / "jobs"
    graded_n = 0
    for rid, prep in sa_preps.items():
        rpath = sa_raw_dir / f"{rid}.json"
        if not rpath.is_file():
            continue
        env_obj: object = json.loads(rpath.read_text(encoding="utf-8"))
        if not is_obj_dict(env_obj) or env_obj.get("batch_id") != batch_id:
            continue
        raw_out = env_obj.get("raw_output")
        if not is_obj_dict(raw_out):
            continue
        w_s = env_obj.get("worker_wall_seconds")
        wall_f = float(w_s) if isinstance(w_s, (int, float)) else None
        payload = grade_sa_result(prep, raw_out, plan, worker_wall_seconds=wall_f)
        _write_atomic_json(jobs_dir / f"{rid}.json", payload)
        graded_n += 1
    print(f"[modal] Graded {graded_n}/{len(sa_preps)} external SA job(s) locally.", flush=True)


def _modal_exit_code(
    proc_rc: int,
    report_path: Path,
    out_dir: Path,
    remote_pending: Sequence[RunJobSpec],
) -> int:
    stopped = False
    if report_path.is_file():
        rep: object = json.loads(report_path.read_text(encoding="utf-8"))
        if is_obj_dict(rep):
            stopped = bool(rep.get("stopped_for_budget", False))
    jobs_dir = out_dir / "jobs"
    missing = [j.run_id for j in remote_pending if not (jobs_dir / f"{j.run_id}.json").is_file()]
    if proc_rc == 0 and not stopped and not missing:
        return 0
    done_n = len(remote_pending) - len(missing)
    print(
        f"[modal] Partial completion ({done_n}/{len(remote_pending)} saved; rc={proc_rc}, "
        f"stopped_for_budget={stopped}, missing={len(missing)}). Completed jobs are preserved "
        "for resume.",
        flush=True,
    )
    return 1


def _validate_modal_args(
    max_workers: int, max_usd: float | None, em_timeout: int, sa_timeout: int
) -> float:
    if not (1 <= max_workers <= 9):
        raise ValueError(
            f"Modal --max-workers must lie in 1..9 (default 4), got {max_workers}."
        )
    if em_timeout < 30 or sa_timeout < 30:
        raise ValueError(
            f"Modal --em-timeout ({em_timeout}) and --sa-timeout ({sa_timeout}) "
            "must be at least 30 seconds."
        )
    if max_usd is None or not math.isfinite(max_usd) or max_usd <= 0.0:
        raise ValueError("Modal execution requires an explicit finite positive --max-usd cap.")
    return float(max_usd)


def _run_modal(
    plan: ReproPlan,
    pending: Sequence[RunJobSpec],
    out_dir: Path,
    *,
    max_workers: int,
    max_usd: float | None,
    em_timeout: int,
    sa_timeout: int,
) -> int:
    _validate_modal_args(max_workers, max_usd, em_timeout, sa_timeout)
    batch_id = uuid4().hex
    local_cpu_only = [j for j in pending if is_cpu_only_em_job(j)]
    remote_pending = [j for j in pending if not is_cpu_only_em_job(j)]
    if local_cpu_only:
        print(
            f"[modal] Running {len(local_cpu_only)} zero-fit known_key oracle job(s) "
            "locally on CPU ($0.00).",
            flush=True,
        )
        _run_local(plan, local_cpu_only, out_dir, device="cpu")
    if not remote_pending:
        return 0
    em_items, ct2_reqs, ctts_reqs, sa_preps = _pack_modal_queues(plan, remote_pending)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "modal_last_report.json"
    with tempfile.TemporaryDirectory(prefix="cipher_modal_pack_") as td:
        tdir = Path(td)
        em_pack = tdir / "em_pack.pkl"
        ct2_pack = tdir / "ct2_pack.json"
        ctts_pack = tdir / "ctts_pack.json"
        if em_items:
            em_pack.write_bytes(pickle.dumps(em_items, protocol=5))
        if ct2_reqs:
            ct2_pack.write_text(json.dumps(ct2_reqs), encoding="utf-8")
        if ctts_reqs:
            ctts_pack.write_text(json.dumps(ctts_reqs), encoding="utf-8")
        spec_path = tdir / "modal_spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "batch_id": batch_id,
                    "out_dir": str(out_dir.resolve()),
                    "report_path": str(report_path.resolve()),
                    "max_workers": max_workers,
                    "max_usd": max_usd,
                    "em_timeout": em_timeout,
                    "sa_timeout": sa_timeout,
                    "em_pack_path": str(em_pack) if em_items else None,
                    "ct2_pack_path": str(ct2_pack) if ct2_reqs else None,
                    "ctts_pack_path": str(ctts_pack) if ctts_reqs else None,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        cmd = [_resolve_modal_bin(), "run", str(_MODAL_SCRIPT), "--spec-file", str(spec_path)]
        proc = subprocess.run(cmd, check=False, cwd=_REPO_ROOT)

    _grade_completed_sa_raw(plan, out_dir, sa_preps, batch_id=batch_id)
    return _modal_exit_code(proc.returncode, report_path, out_dir, remote_pending)


def _cmd_run(ns: argparse.Namespace) -> int:
    plan = _resolve_plan(ns)
    backend = _as_backend(str(ns.backend))
    out_dir = Path(ns.out_dir)
    pending, done_n, miss_n = _pending_jobs(
        plan,
        out_dir,
        skip_existing=bool(ns.skip_existing),
        skip_missing=bool(ns.skip_missing),
    )
    _validate_backend_routing(pending, backend)
    est = estimate_plan(pending, backend=backend, max_workers=int(ns.max_workers))
    print(
        f"Plan: {len(pending)} pending ({done_n} done, {miss_n} missing) | "
        f"backend={backend} | est_usd=${est.est_usd:.3f}"
    )
    if bool(ns.dry_run):
        for j in pending:
            print(f"  [dry-run] {j.run_id} ({j.solver}, {j.group}, R={j.starts})")
        return 0
    if not pending:
        print("Nothing to run ($0.00).")
        return 0
    if backend == "local-cpu":
        return _run_local(plan, pending, out_dir, device="cpu")
    if backend == "local-cuda":
        return _run_local(plan, pending, out_dir, device="cuda")
    return _run_modal(
        plan,
        pending,
        out_dir,
        max_workers=int(ns.max_workers),
        max_usd=float(ns.max_usd) if ns.max_usd is not None else None,
        em_timeout=int(ns.em_timeout),
        sa_timeout=int(ns.sa_timeout),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the modular ``python -m benchmarks.paper`` CLI.

    Examples:
        >>> callable(main)
        True
    """
    parser = build_parser()
    ns = parser.parse_args(argv)
    cmd = str(ns.command)
    handlers = {
        "list": _cmd_list,
        "plan": _cmd_plan,
        "check-inputs": _cmd_check_inputs,
        "status": _cmd_status,
        "estimate": _cmd_estimate,
        "run": _cmd_run,
        "render": _cmd_render,
        "check-pilot": _cmd_check_pilot,
    }
    handler = handlers.get(cmd)
    if handler is None:
        raise ValueError(f"Unknown command: {cmd!r}")
    return handler(ns)
