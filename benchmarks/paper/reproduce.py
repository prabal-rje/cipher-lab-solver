"""Backwards-compatible paper benchmark replication runner and table exporter.

Preserves the legacy ``smoke``, ``mini``, and ``candidate-c`` profiles, CLI flags, and
internal helper exports while delegating payload serialization and dataset/job execution
to ``job_payloads.py`` and ``job_dispatch.py``. For the modular 13-group replication CLI,
use ``python -m benchmarks.paper``.

Usage:
    python -m benchmarks.paper.reproduce --check-inputs
    python -m benchmarks.paper.reproduce --profile smoke --out-dir ./paper-smoke --device cpu
    python -m benchmarks.paper.reproduce --render-only --out-dir ./paper-smoke

File map:
- Typed records & profiles: ``ReproProfile``, ``ReproPlan``, ``RenderedTables``.
- Profile manifest builders: ``build_repro_plan``, ``filter_plan_jobs``.
- Bundle packing & execution: ``build_per_job_bundles``, ``run_single_repro_job``,
  ``prepare_modal_pending_jobs``, ``execute_repro_plan``.
- Table rendering: ``render_tables_from_dir``.
- CLI entry point: ``main``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pickle
import warnings
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Final, Literal

import torch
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
from .job_dispatch import (
    DatasetStore,
    build_per_job_bundles,
    run_single_job,
)
from .job_payloads import (
    baseline_payload,
    historical_payload,
    is_obj_dict,
    is_obj_list,
    round_opt,
    verify_saved_job_matches,
)
from .suite import (
    DIAG_SEARCH_SEED,
    DIAGNOSTIC_STARTS,
    HEADLINE_STARTS,
    ReproPlan,
    ReproProfile,
    RunJobSpec,
    build_full_paper_manifest,
    save_cohort_endpoints,
)

# Backwards-compatible aliases imported by legacy callers and tests.
_DatasetStore = DatasetStore
_run_single_job = run_single_job
_baseline_payload = baseline_payload
_historical_payload = historical_payload
_verify_saved_job_matches = verify_saved_job_matches
_is_obj_dict = is_obj_dict
_is_obj_list = is_obj_list
_r = round_opt

# === Typed records and constants ===

_CANDIDATE_C_SAFETY_MAX_UPDATES: Final[int] = 1_000
_LAMPETER_SMOKE_EVENTS: Final[tuple[int, int, int]] = (340, 85, 170)
_LAMPETER_FULL_EVENTS: Final[tuple[int, int, int]] = (1700, 425, 850)
_GERMANC_SMOKE_EVENTS: Final[tuple[int, int, int]] = (240, 60, 120)
_GERMANC_FULL_EVENTS: Final[tuple[int, int, int]] = (790, 200, 400)

_VALID_SECTIONS: Final[tuple[str, ...]] = (
    "all",
    "sec5_grade_a",
    "sec5_historical",
    "sec6_1_ablation",
    "sec6_2_diag",
    "sec6_3_boundary",
)


@define(frozen=True, slots=True)
class RenderedTables:
    """Rendered Markdown/shell summary and LaTeX table strings."""

    markdown: str
    table1_tex: str
    table2_tex: str
    table3_tex: str


# === Legacy profile manifest builders ===


def _smoke_jobs() -> tuple[RunJobSpec, ...]:
    jobs: list[RunJobSpec] = []
    arm_specs: tuple[tuple[str, Literal["hidden", "codes"], int], ...] = (
        ("joint_em", "hidden", 4),
        ("seg_unigram", "codes", 4),
        ("sp_unigram_w4", "codes", 4),
        ("sp_bpe_w4", "codes", 4),
        ("known_boundaries", "codes", 4),
        ("known_key", "hidden", 4),
    )
    for null_rate, ntag in ((0.0, "null0"), (0.15, "null15")):
        for arm, bmode, max_c in arm_specs:
            jobs.append(
                RunJobSpec(
                    run_id=f"sec5_lamp_{ntag}_{arm}_k101_s11",
                    section="sec5_grade_a",
                    regime=f"lampeter_{ntag}",
                    arm=arm,
                    key_seed=101,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries=bmode,
                    null_rate=null_rate,
                    starts=4,
                    max_code_length=max_c,
                    max_unit_length=4,
                    max_updates=10,
                    lm_order=4,
                    wave_size=4,
                )
            )
    jobs.extend(
        (
            RunJobSpec(
                run_id="sec5_germanc_joint_k201_s11",
                section="sec5_grade_a",
                regime="germanc_homophonic",
                arm="joint_em",
                key_seed=201,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=4,
                max_code_length=3,
                max_unit_length=1,
                max_updates=10,
                lm_order=4,
                wave_size=4,
            ),
            RunJobSpec(
                run_id="sec61_lamp15_order2_k101",
                section="sec6_1_ablation",
                regime="lampeter_null15",
                arm="order2",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.15,
                starts=4,
                max_code_length=4,
                max_unit_length=4,
                max_updates=10,
                lm_order=2,
                wave_size=4,
            ),
            RunJobSpec(
                run_id="sec61_lamp15_nopr1_k101",
                section="sec6_1_ablation",
                regime="lampeter_null15",
                arm="pr1_off",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.15,
                starts=4,
                max_code_length=4,
                max_unit_length=4,
                max_updates=10,
                lm_order=4,
                regularization="none",
                constrain_mean_length=False,
                wave_size=4,
            ),
            RunJobSpec(
                run_id="sec61_lamp15_null0_k101",
                section="sec6_1_ablation",
                regime="lampeter_null15",
                arm="fixed_null_0",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.15,
                starts=4,
                max_code_length=4,
                max_unit_length=4,
                max_updates=10,
                lm_order=4,
                null_prior=0.0,
                learn_null_fraction=False,
                wave_size=4,
            ),
            RunJobSpec(
                run_id="sec62_diag_lamp15_order4_auto_k101",
                section="sec6_2_diag",
                regime="lampeter_null15",
                arm="known_key_em_order4_auto",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.15,
                starts=2,
                max_code_length=4,
                max_unit_length=4,
                max_updates=10,
                lm_order=4,
                mean_length_mode="auto",
                wave_size=2,
            ),
            RunJobSpec(
                run_id="sec63_codes_real_h2_nv3_k301",
                section="sec6_3_boundary",
                regime="lampeter_operating_boundary",
                arm="real",
                key_seed=301,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=4,
                max_code_length=4,
                max_unit_length=4,
                max_updates=10,
                lm_order=4,
                wave_size=4,
                extra=json.dumps(
                    {"target_nv": 3.0, "homophony": 2, "shuffled": False, "boundaries": "codes"}
                ),
            ),
        )
    )
    return tuple(jobs)


def _mini_grade_a_jobs() -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    arm_specs: tuple[tuple[str, Literal["hidden", "codes"], int], ...] = (
        ("joint_em", "hidden", 4),
        ("seg_unigram", "codes", 4),
        ("seg_bpe", "codes", 4),
        ("sp_unigram_std", "codes", 16),
        ("sp_unigram_w4", "codes", 4),
        ("sp_bpe_std", "codes", 16),
        ("sp_bpe_w4", "codes", 4),
        ("known_boundaries", "codes", 4),
        ("known_key", "hidden", 4),
    )
    for null_rate, ntag in ((0.0, "null0"), (0.15, "null15")):
        for arm, bmode, max_c in arm_specs:
            jobs.append(
                RunJobSpec(
                    run_id=f"sec5_lamp_{ntag}_{arm}_k101_s11",
                    section="sec5_grade_a",
                    regime=f"lampeter_{ntag}",
                    arm=arm,
                    key_seed=101,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries=bmode,
                    null_rate=null_rate,
                    starts=16,
                    max_code_length=max_c,
                    max_unit_length=4,
                    max_updates=16,
                    wave_size=16,
                )
            )
    jobs.append(
        RunJobSpec(
            run_id="sec5_germanc_joint_k201_s11",
            section="sec5_grade_a",
            regime="germanc_homophonic",
            arm="joint_em",
            key_seed=201,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="codes",
            null_rate=0.0,
            starts=16,
            max_code_length=3,
            max_unit_length=1,
            max_updates=16,
            wave_size=16,
        )
    )
    return jobs


def _mini_hist_and_sec6_jobs() -> list[RunJobSpec]:
    hist_specs: tuple[tuple[str, str, str, Literal["hidden", "codes"], str, int, int, int], ...] = (
        ("sec5_hist_morosini", "morosini", "grade_b", "hidden", "italian_tuscan_100k", 0, 8, 8),
        ("sec5_hist_ceva", "ceva", "grade_b", "hidden", "italian_tuscan_100k", 0, 8, 8),
        (
            "sec5_hist_sforza_r5488",
            "sforza_r5488",
            "grade_b",
            "codes",
            "italian_tuscan_100k",
            0,
            8,
            8,
        ),
        ("sec5_hist_bazin", "bazin", "grade_b", "codes", "french_historical_100k", 0, 8, 8),
        ("sec5_hist_zodiac408", "zodiac_408", "grade_b", "codes", "english_lampeter_100k", 0, 8, 8),
        ("sec5_hist_copiale", "copiale", "grade_b", "codes", "german_germanc_100k", 0, 12, 1),
        ("sec5_hist_borg", "borg", "grade_b", "codes", "latin_library_100k", 0, 2, 1),
        (
            "sec5_hist_sforza_r5521_p2",
            "sforza_r5521_p2",
            "grade_c",
            "codes",
            "italian_tuscan_100k",
            3,
            8,
            8,
        ),
        (
            "sec5_hist_cosimo_1538",
            "cosimo_1538",
            "grade_c",
            "hidden",
            "italian_tuscan_100k",
            3,
            8,
            8,
        ),
        (
            "sec5_hist_branicki_446",
            "branicki_446",
            "grade_c",
            "codes",
            "french_historical_100k",
            3,
            8,
            8,
        ),
        (
            "sec5_neg_ceva_french",
            "ceva",
            "neg_language",
            "hidden",
            "french_historical_100k",
            0,
            8,
            8,
        ),
        ("sec5_neg_biglia", "biglia", "neg_polyphony", "hidden", "italian_tuscan_100k", 0, 8, 8),
    )
    jobs: list[RunJobSpec] = [
        RunJobSpec(
            run_id=rid,
            section="sec5_historical",
            regime=reg,
            arm=arm,
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries=bmode,
            null_rate=0.0,
            starts=16,
            max_code_length=max_c,
            max_unit_length=max_u,
            max_updates=16,
            wave_size=16,
            num_shuffles=shuf,
            reference_tag=ref_tag,
        )
        for rid, reg, arm, bmode, ref_tag, shuf, max_c, max_u in hist_specs
    ]
    abl_tpl = RunJobSpec(
        run_id="",
        section="sec6_1_ablation",
        regime="lampeter_null15",
        arm="",
        key_seed=101,
        search_seed=DIAG_SEARCH_SEED,
        boundaries="hidden",
        null_rate=0.15,
        starts=8,
        max_code_length=4,
        max_unit_length=4,
        max_updates=16,
        wave_size=8,
    )
    jobs.extend(
        (
            replace(abl_tpl, run_id="sec61_lamp15_order2_k101", arm="order2", lm_order=2),
            replace(
                abl_tpl,
                run_id="sec61_lamp15_nopr1_k101",
                arm="pr1_off",
                regularization="none",
                constrain_mean_length=False,
            ),
            replace(
                abl_tpl,
                run_id="sec61_lamp15_nolen_k101",
                arm="length_off",
                constrain_mean_length=False,
            ),
            replace(
                abl_tpl,
                run_id="sec61_lamp15_null0_k101",
                arm="fixed_null_0",
                null_prior=0.0,
                learn_null_fraction=False,
            ),
            RunJobSpec(
                run_id="sec62_diag_lamp15_order6_auto_k101",
                section="sec6_2_diag",
                regime="lampeter_null15",
                arm="known_key_em_order6_auto",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.15,
                starts=2,
                max_code_length=4,
                max_unit_length=4,
                max_updates=16,
                mean_length_mode="auto",
                wave_size=2,
            ),
            RunJobSpec(
                run_id="sec62_diag_lamp15_order6_oracle_k101",
                section="sec6_2_diag",
                regime="lampeter_null15",
                arm="known_key_em_order6_oracle",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.15,
                starts=2,
                max_code_length=4,
                max_unit_length=4,
                max_updates=16,
                mean_length_mode="oracle",
                wave_size=2,
            ),
            RunJobSpec(
                run_id="sec62_diag_lamp15_order2_auto_k101",
                section="sec6_2_diag",
                regime="lampeter_null15",
                arm="known_key_em_order2_auto",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.15,
                starts=2,
                max_code_length=4,
                max_unit_length=4,
                max_updates=16,
                lm_order=2,
                mean_length_mode="auto",
                wave_size=2,
            ),
            RunJobSpec(
                run_id="sec62_diag_lamp15_order2_oracle_k101",
                section="sec6_2_diag",
                regime="lampeter_null15",
                arm="known_key_em_order2_oracle",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.15,
                starts=2,
                max_code_length=4,
                max_unit_length=4,
                max_updates=16,
                lm_order=2,
                mean_length_mode="oracle",
                wave_size=2,
            ),
            RunJobSpec(
                run_id="sec63_codes_real_h2_nv3_k301",
                section="sec6_3_boundary",
                regime="lampeter_operating_boundary",
                arm="real",
                key_seed=301,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=8,
                max_code_length=4,
                max_unit_length=4,
                max_updates=16,
                wave_size=8,
                extra=json.dumps(
                    {"target_nv": 3.0, "homophony": 2, "shuffled": False, "boundaries": "codes"}
                ),
            ),
            RunJobSpec(
                run_id="sec63_codes_shuf_h2_nv3_k301",
                section="sec6_3_boundary",
                regime="lampeter_operating_boundary",
                arm="shuf",
                key_seed=301,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=8,
                max_code_length=4,
                max_unit_length=4,
                max_updates=16,
                wave_size=8,
                extra=json.dumps(
                    {"target_nv": 3.0, "homophony": 2, "shuffled": True, "boundaries": "codes"}
                ),
            ),
        )
    )
    return jobs


def build_repro_plan(profile: ReproProfile) -> ReproPlan:
    """Build a deterministic replication plan for ``smoke``, ``mini``, or ``candidate-c``.

    Examples:
        >>> p = build_repro_plan("smoke")
        >>> p.profile, len(p.jobs) >= 10
        ('smoke', True)
        >>> c = build_repro_plan("candidate-c")
        >>> c.headline_starts, c.diagnostic_starts
        (1000, 100)
    """
    match profile:
        case "smoke":
            return ReproPlan(
                profile="smoke",
                headline_starts=4,
                diagnostic_starts=4,
                max_updates=10,
                lampeter_events=_LAMPETER_SMOKE_EVENTS,
                germanc_events=_GERMANC_SMOKE_EVENTS,
                slice_naibbe=True,
                lm_order_cap=4,
                lm_max_states=192,
                jobs=_smoke_jobs(),
            )
        case "mini":
            hist_and_sec6 = _mini_hist_and_sec6_jobs()
            mini_hist = [j for j in hist_and_sec6 if j.section == "sec5_historical"]
            mini_sec6 = [j for j in hist_and_sec6 if j.section != "sec5_historical"]
            return ReproPlan(
                profile="mini",
                headline_starts=16,
                diagnostic_starts=8,
                max_updates=16,
                lampeter_events=_LAMPETER_FULL_EVENTS,
                germanc_events=_GERMANC_FULL_EVENTS,
                slice_naibbe=True,
                lm_order_cap=6,
                lm_max_states=1024,
                jobs=(*mini_hist, *_mini_grade_a_jobs(), *mini_sec6),
            )
        case "candidate-c":
            manifest = build_full_paper_manifest(
                headline_starts=HEADLINE_STARTS,
                diagnostic_starts=DIAGNOSTIC_STARTS,
                include_historical=True,
            )
            return ReproPlan(
                profile="candidate-c",
                headline_starts=HEADLINE_STARTS,
                diagnostic_starts=DIAGNOSTIC_STARTS,
                max_updates=_CANDIDATE_C_SAFETY_MAX_UPDATES,
                lampeter_events=_LAMPETER_FULL_EVENTS,
                germanc_events=_GERMANC_FULL_EVENTS,
                slice_naibbe=False,
                lm_order_cap=6,
                lm_max_states=1024,
                jobs=manifest.jobs,
            )
        case "paper" | "verify":
            from .paper_plan import build_paper_plan

            return build_paper_plan(profile)


def filter_plan_jobs(plan: ReproPlan, section: str = "all") -> ReproPlan:
    """Return a copy of ``plan`` restricted to one section (or unchanged for ``"all"``).

    Examples:
        >>> p = filter_plan_jobs(build_repro_plan("smoke"), "sec6_2_diag")
        >>> len(p.jobs)
        1
    """
    if section not in _VALID_SECTIONS:
        raise ValueError(f"Unsupported section filter: {section!r}")
    if section == "all":
        return plan
    return replace(plan, jobs=tuple(j for j in plan.jobs if j.section == section))


# === Execution and Modal bundle helpers ===


def run_single_repro_job(
    plan: ReproPlan,
    run_id: str,
    *,
    device: Device = "cpu",
    preloaded_bundle: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Execute one job from ``plan`` by ``run_id`` and return its JSON-ready result dict.

    Examples:
        >>> callable(run_single_repro_job)
        True
    """
    job = next((j for j in plan.jobs if j.run_id == run_id), None)
    if job is None:
        raise ValueError(f"Unknown run_id {run_id!r} in profile {plan.profile!r}")
    store = DatasetStore(plan, preloaded=preloaded_bundle)
    t0 = perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        payload, _ = run_single_job(job, plan, store, device)
    payload["job_wall_seconds"] = round_opt(perf_counter() - t0, 2)
    return payload


def build_repro_bundle_bytes(profile: ReproProfile) -> bytes:
    """Serialize all datasets needed by ``profile`` into one gzipped pickle payload.

    Examples:
        >>> callable(build_repro_bundle_bytes)
        True
    """
    plan = build_repro_plan(profile)
    store = DatasetStore(plan)
    for job in plan.jobs:
        if job.section in ("sec5_grade_a", "sec6_1_ablation", "sec6_2_diag"):
            if job.regime in ("ceva", "ceva_francia346"):
                store.historical("ceva")
                store.reference("italian_tuscan_100k")
            else:
                store.control_for_job(job)
        elif job.section == "sec6_3_boundary":
            store.cell(job)
        elif job.section == "sec5_historical":
            store.historical(job.regime)
            store.reference(job.reference_tag)
    return gzip.compress(pickle.dumps(store.export_payload(), protocol=5))


def _write_merged_manifest(jobs: Sequence[RunJobSpec], path: Path) -> None:
    merged: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw: object = json.loads(line)
            if is_obj_dict(raw) and isinstance(raw.get("run_id"), str):
                merged[str(raw["run_id"])] = line
    for job in jobs:
        merged[job.run_id] = json.dumps(asdict(job), sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(merged.values()) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _modal_lpt_priority(job: RunJobSpec) -> tuple[int, int, int, int, int, str]:
    is_hist_bc = (
        1 if (job.section == "sec5_historical" and job.arm in ("grade_b", "grade_c")) else 0
    )
    is_diag = 1 if job.section == "sec6_2_diag" else 0
    is_heavy = (
        1
        if job.regime in ("naibbe_pliny", "ceva", "ceva_francia346", "copiale", "borg")
        else 0
    )
    return (-is_hist_bc, -is_diag, -job.num_shuffles, -is_heavy, -job.starts, job.run_id)


def _filter_by_run_ids(
    jobs: Sequence[RunJobSpec], run_ids: Sequence[str] | None
) -> tuple[RunJobSpec, ...]:
    if not run_ids:
        return tuple(jobs)
    wanted = frozenset(run_ids)
    matched = tuple(j for j in jobs if j.run_id in wanted)
    missing = sorted(wanted - {j.run_id for j in matched})
    if missing:
        raise ValueError(f"Unknown run_id(s) for selected plan: {', '.join(missing)}")
    return matched


def prepare_modal_pending_jobs(
    profile: ReproProfile,
    section: str,
    out_dir: Path,
    *,
    skip_missing: bool = False,
    run_ids: Sequence[str] | None = None,
) -> dict[str, object]:
    """Filter pending Modal jobs, validate saved JSONs, and pack per-job bundles in LPT order.

    Examples:
        >>> callable(prepare_modal_pending_jobs)
        True
    """
    base_plan = filter_plan_jobs(build_repro_plan(profile), section)
    plan = replace(base_plan, jobs=_filter_by_run_ids(base_plan.jobs, run_ids))
    jobs_dir = out_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    _write_merged_manifest(plan.jobs, out_dir / "runs.jsonl")
    by_key = {s.key: s for s in check_local_inputs()} if skip_missing else {}
    pending: list[RunJobSpec] = []
    skipped_done = 0
    skipped_missing = 0
    for job in plan.jobs:
        jpath = jobs_dir / f"{job.run_id}.json"
        if jpath.is_file():
            verify_saved_job_matches(jpath, plan, job)
            skipped_done += 1
            continue
        miss = (
            missing_inputs_for_job(job.section, job.regime, job.reference_tag, by_key)
            if skip_missing
            else ()
        )
        if miss:
            names = ", ".join(m.key for m in miss)
            print(f"[modal] SKIP {job.run_id} (missing: {names})", flush=True)
            skipped_missing += 1
            continue
        pending.append(job)
    pending.sort(key=_modal_lpt_priority)
    bundles = build_per_job_bundles(plan, pending) if pending else {}
    items = [(job.run_id, bundles[job.run_id]) for job in pending]
    return {
        "total": len(plan.jobs),
        "skipped_done": skipped_done,
        "skipped_missing": skipped_missing,
        "items": items,
    }


def _run_or_skip_job(
    idx: int,
    total: int,
    job: RunJobSpec,
    plan: ReproPlan,
    store: DatasetStore,
    device: Device,
    jobs_dir: Path,
    ep_dir: Path,
    *,
    save_endpoints: bool,
    status_by_key: Mapping[str, InputStatus] | None,
) -> None:
    jpath = jobs_dir / f"{job.run_id}.json"
    if jpath.is_file():
        verify_saved_job_matches(jpath, plan, job)
        print(f"[repro {idx}/{total}] SKIP {job.run_id} (already done)", flush=True)
        return
    if status_by_key is not None:
        missing = missing_inputs_for_job(job.section, job.regime, job.reference_tag, status_by_key)
        if missing:
            names = ", ".join(f"{m.key} ({m.source_url})" for m in missing)
            print(
                f"[repro {idx}/{total}] SKIP {job.run_id} (missing input: {names})",
                flush=True,
            )
            return
    print(f"[repro {idx}/{total}] RUN  {job.run_id} (R={job.starts})", flush=True)
    payload, sol = run_single_job(job, plan, store, device)
    if save_endpoints and sol is not None and job.starts >= 4:
        save_cohort_endpoints(ep_dir / f"{job.run_id}.pt", sol, run_id=job.run_id)
    tmp = jpath.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, jpath)


def execute_repro_plan(
    plan: ReproPlan,
    out_dir: Path,
    *,
    device: Device = "cpu",
    preloaded_bundle: Mapping[str, object] | None = None,
    save_endpoints: bool = True,
    skip_missing: bool = False,
) -> RenderedTables:
    """Run all unfinished jobs in ``plan`` with atomic skip-if-done and render tables.

    Examples:
        >>> callable(execute_repro_plan)
        True
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = out_dir / "jobs"
    ep_dir = out_dir / "endpoints"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    _write_merged_manifest(plan.jobs, out_dir / "runs.jsonl")
    (out_dir / "plan.json").write_text(
        json.dumps(
            {
                "profile": plan.profile,
                "headline_starts": plan.headline_starts,
                "diagnostic_starts": plan.diagnostic_starts,
                "created_utc": datetime.now(UTC).isoformat(),
                "job_count": len(plan.jobs),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    status_by_key = (
        {s.key: s for s in check_local_inputs()}
        if (skip_missing and preloaded_bundle is None)
        else None
    )
    store = DatasetStore(plan, preloaded=preloaded_bundle)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, job in enumerate(plan.jobs, start=1):
            _run_or_skip_job(
                idx,
                len(plan.jobs),
                job,
                plan,
                store,
                device,
                jobs_dir,
                ep_dir,
                save_endpoints=save_endpoints,
                status_by_key=status_by_key,
            )
    return render_tables_from_dir(out_dir)


# === Legacy Markdown / Shell and LaTeX table rendering ===


def _pct(val: object) -> str:
    if isinstance(val, (int, float)):
        return f"{100.0 * float(val):.1f}"
    return "---"


def _num(val: object, digits: int = 2) -> str:
    if isinstance(val, (int, float)):
        return f"{float(val):.{digits}f}"
    return "---"


def _load_job_records(out_dir: Path) -> list[dict[str, object]]:
    jobs_dir = out_dir / "jobs"
    if not jobs_dir.is_dir():
        return []
    out: list[dict[str, object]] = []
    for path in sorted(jobs_dir.glob("*.json")):
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if is_obj_dict(raw):
            out.append(raw)
    return out


def _render_grade_a(records: Sequence[dict[str, object]]) -> tuple[list[str], str]:
    rows = [r for r in records if r.get("section") == "sec5_grade_a"]
    md = [
        "## Table 1: Grade A Artificially Generated Controls",
        "",
        "| Regime | Key | Arm | Exact Occ (%) | Bnd F1 (%) | CER (%) | Key/Tok (%) | Starts | "
        "Fit (s) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_rows: list[str] = []
    for r in rows:
        reg = str(r.get("regime", ""))
        key_s = str(r.get("key_seed", "---"))
        arm = str(r.get("arm", ""))
        occ = _pct(r.get("exact_occ"))
        bf1 = _pct(r.get("boundary_f1"))
        cer = _pct(r.get("cer"))
        kt = f"{_pct(r.get('key_type_acc'))} / {_pct(r.get('key_tok_acc'))}"
        st = str(r.get("starts", ""))
        fit_s = _num(r.get("fit_wall_seconds"), 2)
        md.append(f"| {reg} | {key_s} | {arm} | {occ} | {bf1} | {cer} | {kt} | {st} | {fit_s} |")
        tex_rows.append(
            f"    {reg.replace('_', ' ')} (k{key_s}) & {arm.replace('_', ' ')} & "
            f"{occ} & {bf1} & {cer} & {kt} & {st} \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{tabular}{@{}llccccc@{}}",
            "  \\toprule",
            "  Control & Arm & Exact Occ. & Bnd F1 & CER & Key / Tok & Starts \\\\",
            "  \\midrule",
            *tex_rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )
    return md, tex


def _render_historical(records: Sequence[dict[str, object]]) -> tuple[list[str], str]:
    rows = [r for r in records if r.get("section") == "sec5_historical"]
    if not rows:
        return [], ""
    md = [
        "## Table 2: Grade B Historical Ciphers, Grade C Proposal, and Negative Controls",
        "",
        "| Cipher | Grade | Cuts | Key/Tok (%) | CER (%) | Gap (bpg) | Cons. | Starts | Fit (s) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_rows: list[str] = []
    for r in rows:
        reg = str(r.get("regime", ""))
        arm = str(r.get("arm", ""))
        ref = str(r.get("reference", ""))
        grade = str(r.get("grade", ""))
        label = f"{reg} ({arm})" if arm.startswith("neg_") else reg
        grade_disp = arm if arm.startswith("neg_") else grade
        cuts = str(r.get("boundaries", ""))
        kt = f"{_pct(r.get('key_type_orth'))} / {_pct(r.get('key_tok_orth'))}"
        cer = _pct(r.get("witness_cer_orth"))
        sgap = _num(r.get("shuffle_gap_bpg"), 3)
        cons = str(r.get("cons_nonempty", "---"))
        st = str(r.get("starts", ""))
        fit_s = _num(r.get("fit_wall_seconds"), 2)
        md.append(
            f"| {label} [{ref}] | {grade_disp} | {cuts} | {kt} | {cer} | {sgap} | {cons} | {st} "
            f"| {fit_s} |"
        )
        ref_clean = ref.replace("_", " ")
        tex_label = f"{label.replace('_', ' ')} [{ref_clean}]" if ref else label.replace("_", " ")
        tex_rows.append(
            f"    {tex_label} & {grade_disp.replace('_', ' ')} & {cuts} & "
            f"{kt} & {cer} & {sgap} & {st} \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{tabular}{@{}lllcccc@{}}",
            "  \\toprule",
            "  Cipher & Grade & Cuts & Key / Tok & CER & Shuffle Gap & Starts \\\\",
            "  \\midrule",
            *tex_rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )
    return md, tex


def _primary_ablation_score(rec: Mapping[str, object]) -> float | None:
    for key in ("exact_occ", "key_type_orth"):
        val = rec.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _ablation_baseline_key(rec: Mapping[str, object]) -> tuple[str, int | None]:
    reg = str(rec.get("regime", ""))
    if reg == "ceva_francia346":
        reg = "ceva"
    raw_k = rec.get("key_seed")
    return reg, int(raw_k) if isinstance(raw_k, int) else None


def _score_from_prefix_curve(
    rec: Mapping[str, object], target_starts: int
) -> float | None:
    pr = rec.get("prefix_replay")
    if not is_obj_dict(pr):
        return None
    curve_key = "prefix_train_curve" if "selection_rule" in rec else "prefix_val_curve"
    curve = pr.get(curve_key)
    if not is_obj_list(curve):
        curve = pr.get("prefix_val_curve")
    if not is_obj_list(curve):
        return None
    for pt in curve:
        if is_obj_dict(pt) and pt.get("budget_k") == target_starts:
            sc = pt.get("primary_score")
            if isinstance(sc, (int, float)):
                return float(sc)
    return None


def _score_from_prefix_fields(
    rec: Mapping[str, object], target_starts: int | None
) -> float | None:
    pref_k = rec.get("prefix_k")
    if target_starts is not None and pref_k != target_starts:
        return None
    for key in ("prefix_exact_occ", "prefix_key_type_orth"):
        val = rec.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


def _prefix_ablation_score_for_budget(
    rec: Mapping[str, object], target_starts: int | None
) -> float | None:
    rec_starts = rec.get("starts")
    if isinstance(rec_starts, int) and target_starts is not None and rec_starts == target_starts:
        return _primary_ablation_score(rec)
    if target_starts is not None:
        from_curve = _score_from_prefix_curve(rec, target_starts)
        if from_curve is not None:
            return from_curve
    from_fields = _score_from_prefix_fields(rec, target_starts)
    if from_fields is not None:
        return from_fields
    return _primary_ablation_score(rec)


def _build_ablation_baselines(
    records: Sequence[dict[str, object]],
) -> dict[tuple[str, int | None], dict[str, object]]:
    out: dict[tuple[str, int | None], dict[str, object]] = {}
    for rec in records:
        sec = rec.get("section")
        arm = rec.get("arm")
        if (sec == "sec5_grade_a" and arm in ("joint_em", "joint_em_cold")) or (
            sec == "sec5_historical" and arm == "grade_b"
        ):
            out[_ablation_baseline_key(rec)] = rec
    return out


def _render_ablations(records: Sequence[dict[str, object]]) -> tuple[list[str], str]:
    base_recs = _build_ablation_baselines(records)
    rows = [r for r in records if r.get("section") == "sec6_1_ablation"]
    md = [
        "## Table 3: Section 6.1 Mechanism Ablations",
        "",
        "| Regime | Key | Variant | Score (%) | Delta pp | CER (%) | Starts | Fit (s) |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_rows: list[str] = []
    for r in rows:
        reg = str(r.get("regime", ""))
        key_s = str(r.get("key_seed", "---"))
        arm = str(r.get("arm", ""))
        occ_v = _primary_ablation_score(r)
        raw_st = r.get("starts")
        st_int = raw_st if isinstance(raw_st, int) else None
        base_rec = base_recs.get(_ablation_baseline_key(r))
        base_occ = (
            None
            if base_rec is None
            else _prefix_ablation_score_for_budget(base_rec, st_int)
        )
        delta_s = (
            f"{100.0 * (occ_v - base_occ):+.1f}"
            if occ_v is not None and base_occ is not None
            else "---"
        )
        occ_s = _pct(occ_v)
        cer_s = _pct(r.get("cer") if r.get("cer") is not None else r.get("witness_cer_orth"))
        st = str(r.get("starts", ""))
        fit_s = _num(r.get("fit_wall_seconds"), 2)
        md.append(f"| {reg} | {key_s} | {arm} | {occ_s} | {delta_s} | {cer_s} | {st} | {fit_s} |")
        reg_clean = f"{reg.replace('_', ' ')} (k{key_s})"
        arm_clean = arm.replace("_", " ")
        tex_rows.append(f"    {reg_clean} & {arm_clean} & {occ_s} & {delta_s} & {st} \\\\")
    tex = "\n".join(
        [
            "\\begin{tabular}{@{}llccc@{}}",
            "  \\toprule",
            "  Regime & Variant & Score & $\\Delta$ pp & Starts \\\\",
            "  \\midrule",
            *tex_rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )
    return md, tex


def _format_replay_curve_summary(replay_val: object) -> str:
    if not is_obj_list(replay_val):
        return "---"
    parts: list[str] = []
    for pt in replay_val:
        if is_obj_dict(pt):
            parts.append(f"k={pt.get('budget_k')}:{_pct(pt.get('top_rank_win_prob'))}%")
    return ", ".join(parts) if parts else "---"


def _extract_first_16_objectives(
    records: Sequence[dict[str, object]], run_id: str
) -> list[object] | None:
    rec = next((r for r in records if r.get("run_id") == run_id), None)
    if rec is None:
        return None
    pr = rec.get("prefix_replay")
    if not is_obj_dict(pr):
        return None
    objs = pr.get("first_16_objectives")
    return objs if is_obj_list(objs) and len(objs) > 1 else None


def _naibbe_parity_line(replay_rows: Sequence[dict[str, object]]) -> str | None:
    c_obj = _extract_first_16_objectives(replay_rows, "sec5_naibbe_cold_s11")
    w_obj = _extract_first_16_objectives(replay_rows, "sec5_naibbe_warm_helper_s11")
    if c_obj is None or w_obj is None:
        return None
    parity = c_obj[1:] == w_obj[1:]
    status = "EXACT MATCH" if parity else "MISMATCH"
    return f"Naibbe warm/cold shared-starts parity (starts 1..{len(w_obj) - 1}): {status}"


def _render_replay_summary(records: Sequence[dict[str, object]]) -> list[str]:
    replay_rows = [
        r
        for r in records
        if r.get("section") == "sec5_grade_a" and is_obj_dict(r.get("prefix_replay"))
    ]
    if not replay_rows:
        return []
    lines = [
        "### Offline Restart Replay & Prefix Match (Zero Refits)",
        "",
        "| Run | Prefix Match | Train==Val | Top-1 Winner Hit Prob by Budget |",
        "| --- | --- | --- | --- |",
    ]
    for r in replay_rows:
        pr = r.get("prefix_replay")
        if not is_obj_dict(pr):
            continue
        pk = pr.get("prefix_k")
        pm = pr.get("prefix_matches_full_winner")
        tv = pr.get("train_matches_val_winner")
        curve_s = _format_replay_curve_summary(pr.get("replay_val"))
        lines.append(f"| {r.get('run_id')} | k={pk}: {pm} | {tv} | {curve_s} |")
    parity_line = _naibbe_parity_line(replay_rows)
    if parity_line is not None:
        lines.extend(["", parity_line])
    return lines


def _render_diagnostics_and_boundary(records: Sequence[dict[str, object]]) -> list[str]:
    diags = [r for r in records if r.get("section") == "sec6_2_diag"]
    cells = [r for r in records if r.get("section") == "sec6_3_boundary"]
    lines: list[str] = []
    if diags:
        lines.extend(
            [
                "## Section 6.2: Known-Key EM Diagnostics",
                "",
                "| Run | L Mode | Point | Status | Profile Obj | Dual Gap Sum | Test Occ (%) |",
                "| --- | --- | --- | --- | ---: | ---: | ---: |",
            ]
        )
        for d in diags:
            pts = d.get("points")
            if not is_obj_list(pts):
                continue
            for pt in pts:
                if not is_obj_dict(pt):
                    continue
                obj_s = _num(pt.get("profiled_train_obj"), 2)
                gap_s = _num(pt.get("profile_dual_gap_sum"), 7)
                occ_s = _pct(pt.get("test_exact_occ"))
                l_tag = str(d.get("mean_length_source") or d.get("mean_length_mode"))
                lines.append(
                    f"| {d.get('arm')} | {l_tag} | {pt.get('label')} "
                    f"| {pt.get('profile_status')} | {obj_s} | {gap_s} | {occ_s} |"
                )
        lines.append("")
    if cells:
        lines.extend(
            [
                "## Section 6.3: Operating-Boundary Cells",
                "",
                "| Cell | Cuts | h | Realized N/V | Shuffled | Exact Occ (%) | CER (%) |",
                "| --- | --- | ---: | ---: | --- | ---: | ---: |",
            ]
        )
        for c in cells:
            lines.append(
                f"| {c.get('run_id')} | {c.get('boundaries')} | {c.get('homophony', '---')} "
                f"| {_num(c.get('realized_nv'), 2)} | {c.get('shuffled', False)} "
                f"| {_pct(c.get('exact_occ'))} | {_pct(c.get('cer'))} |"
            )
    return lines


def render_tables_from_dir(out_dir: Path) -> RenderedTables:
    """Aggregate saved job JSON files under ``out_dir/jobs`` into Markdown and LaTeX tables.

    Examples:
        >>> callable(render_tables_from_dir)
        True
    """
    records = _load_job_records(out_dir)
    md1, tex1 = _render_grade_a(records)
    md2, tex2 = _render_historical(records)
    md3, tex3 = _render_ablations(records)
    md_rep = _render_replay_summary(records)
    md4 = _render_diagnostics_and_boundary(records)
    blocks = [b for b in (md1, md2, md3, md_rep, md4) if b]
    markdown = "\n\n".join("\n".join(b) for b in blocks).strip() + "\n"

    tdir = out_dir / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "tables_summary.md").write_text(markdown, encoding="utf-8")
    (tdir / "table1_grade_a.tex").write_text(tex1 + "\n", encoding="utf-8")
    (tdir / "table2_grade_b.tex").write_text(tex2 + "\n", encoding="utf-8")
    (tdir / "table3_ablations.tex").write_text(tex3 + "\n", encoding="utf-8")
    return RenderedTables(markdown=markdown, table1_tex=tex1, table2_tex=tex2, table3_tex=tex3)


# === CLI entry point ===


def _as_profile(raw: str) -> ReproProfile:
    match raw:
        case "smoke":
            return "smoke"
        case "mini":
            return "mini"
        case "candidate-c":
            return "candidate-c"
        case _:
            raise ValueError(f"Unsupported profile: {raw!r}")


def _resolve_device(raw: str) -> Device:
    if raw == "cpu":
        return "cpu"
    if raw == "cuda":
        return "cuda"
    if raw == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ValueError(f"Unsupported device: {raw!r}")


def main(argv: Sequence[str] | None = None) -> int:
    """Run one-command paper benchmark replication and print rendered Markdown tables.

    Examples:
        >>> callable(main)
        True
    """
    parser = argparse.ArgumentParser(prog="python -m benchmarks.paper.reproduce")
    parser.add_argument(
        "--profile", choices=("smoke", "mini", "candidate-c"), default="smoke"
    )
    parser.add_argument("--section", choices=_VALID_SECTIONS, default="all")
    parser.add_argument("--out-dir", type=Path, default=Path.cwd() / "paper-repro")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--no-endpoints", action="store_true")
    ns = parser.parse_args(argv)
    profile = _as_profile(str(ns.profile))
    section = str(ns.section)
    if bool(ns.check_inputs):
        sel_plan = filter_plan_jobs(build_repro_plan(profile), section)
        req_keys = frozenset(
            k
            for job in sel_plan.jobs
            for k in required_input_keys_for_job(job.section, job.regime, job.reference_tag)
        )
        report, all_ready = format_input_check_report(
            check_local_inputs(), profile=profile, section=section, required_keys=req_keys
        )
        print(report)
        return 0 if all_ready else 1
    out_dir = Path(ns.out_dir)
    if bool(ns.render_only):
        tables = render_tables_from_dir(out_dir)
    else:
        plan = filter_plan_jobs(build_repro_plan(profile), section)
        dev = _resolve_device(str(ns.device))
        tables = execute_repro_plan(
            plan,
            out_dir,
            device=dev,
            save_endpoints=not bool(ns.no_endpoints),
            skip_missing=bool(ns.skip_missing),
        )
    print(tables.markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
