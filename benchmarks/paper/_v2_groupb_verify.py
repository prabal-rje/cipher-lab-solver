"""Pure-stdlib pack, preflight, and receipt verifier for Stage 1 Group B verification.

Zero ``torch`` or ``numpy`` imports so standalone ``modal`` tool environments enforce
identical manifest, preflight, dispatch, and resume invariants.

File map:
- Constants: ``GROUPB_STAGE1_HARD_CAP_USD``, ``GROUPB_STAGE1_TIMEOUTS``,
  ``GROUPB_STAGE1_SCHEDULE``.
- Verifiers: ``verify_groupb_stage1_pack_manifest``,
  ``verify_groupb_stage1_preflight_receipt``, ``verify_groupb_stage1_receipt_dict``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Final, TypeGuard

GROUPB_STAGE1_HARD_CAP_USD: Final[float] = 25.00
GROUPB_STAGE1_VAL_SMOOTHING: Final[float] = 1e-6
GROUPB_STAGE1_PACK_SCHEMA: Final[str] = "v2_groupb_stage1_pack_manifest_v1"
GROUPB_STAGE1_PREFLIGHT_SCHEMA: Final[str] = "v2_groupb_stage1_preflight_v1"
GROUPB_STAGE1_WAVE_NAMES: Final[tuple[str, ...]] = ("1a", "1b", "1c")

GROUPB_STAGE1_TIMEOUTS: Final[dict[str, int]] = {
    "b1_r5488_p1": 240,
    "b1_r5488_p4": 240,
    "b1_r5579_p1": 270,
    "b1_r5579_p4": 270,
    "b1_bazin_p1": 1050,
    "b1_bazin_p4": 1050,
    "b1_acc_w250": 1200,
    "b1_acc_n250": 1200,
    "b1_acc_hi_s2": 2800,
    "b1_ceva_44_base": 650,
    "b1_ceva_44_hi_s0": 2300,
    "b1_ceva_44_u250": 1050,
    "b1_ceva_88_u250": 1050,
    "b1_acc_hi_s11": 2800,
    "b1_ceva_44_hi_s11": 2300,
}

# (wave, boundaries, kc, kp, starts, max_updates, seed, val_oov, eval_oov, prefix_starts)
GROUPB_STAGE1_SCHEDULE: Final[
    dict[str, tuple[str, str, int, int, int, int, int, int, int, int | None]]
] = {
    "b1_r5488_p1": ("1a", "codes", 4, 1, 128, 250, 11, 0, 0, None),
    "b1_r5488_p4": ("1a", "codes", 4, 4, 128, 250, 11, 0, 0, 48),
    "b1_r5579_p1": ("1a", "codes", 4, 1, 128, 250, 11, 1, 1, None),
    "b1_r5579_p4": ("1a", "codes", 4, 4, 128, 250, 11, 1, 1, 48),
    "b1_bazin_p1": ("1a", "codes", 4, 1, 128, 250, 11, 0, 0, None),
    "b1_bazin_p4": ("1a", "codes", 4, 4, 128, 250, 11, 0, 0, 48),
    "b1_acc_w250": ("1b", "hidden", 4, 4, 48, 250, 2, 0, 0, None),
    "b1_acc_n250": ("1b", "hidden", 4, 4, 48, 250, 2, 0, 0, None),
    "b1_acc_hi_s2": ("1b", "hidden", 4, 4, 128, 250, 2, 0, 0, None),
    "b1_ceva_44_base": ("1b", "hidden", 4, 4, 48, 120, 0, 0, 0, None),
    "b1_ceva_44_hi_s0": ("1b", "hidden", 4, 4, 128, 250, 0, 0, 0, None),
    "b1_ceva_44_u250": ("1b", "hidden", 4, 4, 48, 250, 0, 0, 0, None),
    "b1_ceva_88_u250": ("1b", "hidden", 8, 8, 48, 250, 0, 0, 0, None),
    "b1_acc_hi_s11": ("1c", "hidden", 4, 4, 128, 250, 11, 0, 0, None),
    "b1_ceva_44_hi_s11": ("1c", "hidden", 4, 4, 128, 250, 11, 0, 0, None),
}


def _is_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _is_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _is_strict_int(val: object) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val: object) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_status_counts(rec: Mapping[str, object], expected_starts: int) -> bool:
    counts = rec.get("start_status_counts")
    best_st = rec.get("best_start_status")
    if not (_is_dict(counts) and isinstance(best_st, str) and len(counts) > 0):
        return False
    total = 0
    for val in counts.values():
        if not (_is_strict_int(val) and val >= 0):
            return False
        total += val
    winner_cnt = counts.get(best_st)
    return total == expected_starts and _is_strict_int(winner_cnt) and winner_cnt >= 1


def _check_identity(
    rec: Mapping[str, object],
    *,
    job_id: str,
    expected_source_tree_sha256: str | None,
    expected_git_head: str | None,
    expected_policy_hash: str | None,
    expected_blob_sha256: str | None,
    expected_device: str | None,
) -> list[str]:
    errs: list[str] = []
    if rec.get("job_id") != job_id:
        errs.append(f"job_id mismatch: {rec.get('job_id')!r} != {job_id!r}")
    for field, exp in (
        ("source_tree_sha256", expected_source_tree_sha256),
        ("worker_source_tree_sha256", expected_source_tree_sha256),
        ("git_head", expected_git_head),
        ("policy_hash", expected_policy_hash),
        ("job_blob_sha256", expected_blob_sha256),
        ("device", expected_device),
    ):
        if exp is not None and rec.get(field) != exp:
            errs.append(f"{field} mismatch: {rec.get(field)!r} != {exp!r}")
    return errs


def _check_coverage_and_oov(
    rec: Mapping[str, object], boundaries: str, exp_vo: int, exp_eo: int
) -> list[str]:
    errs: list[str] = []
    for k in ("train_complete_coverage", "val_complete_coverage", "eval_complete_coverage"):
        if rec.get(k) is not True:
            errs.append(f"{k} is not True")
    if rec.get("val_scorable") is not True or not _is_finite_num(rec.get("val_score")):
        errs.append("val_scorable/val_score invalid")
    if rec.get("val_oov_tokens") != exp_vo or rec.get("eval_oov_tokens") != exp_eo:
        errs.append(
            f"OOV mismatch: ({rec.get('val_oov_tokens')}, {rec.get('eval_oov_tokens')}) "
            f"!= ({exp_vo}, {exp_eo})"
        )
    if boundaries == "codes" and rec.get("eval_unread_tokens") != exp_eo:
        errs.append(f"eval_unread_tokens={rec.get('eval_unread_tokens')} != {exp_eo}")
    return errs


def _check_codes_and_prefix(
    rec: Mapping[str, object],
    boundaries: str,
    prefix_starts: int | None,
    require_prod: bool,
) -> list[str]:
    errs: list[str] = []
    if boundaries == "codes":
        vs = rec.get("val_smoothing")
        if not (_is_finite_num(vs) and abs(float(vs) - GROUPB_STAGE1_VAL_SMOOTHING) <= 1e-12):
            errs.append(f"val_smoothing={vs!r} != {GROUPB_STAGE1_VAL_SMOOTHING}")
        if rec.get("code_oov_policy") != "reserved" or rec.get("escape_mode") != "off":
            errs.append("fixed-cut Stage 1 job missing reserved OOV or escape_mode='off'")
    if require_prod and prefix_starts is not None:
        p_best = rec.get("prefix48_best_start")
        if not (_is_strict_int(p_best) and 0 <= p_best < prefix_starts):
            errs.append(f"prefix48_best_start invalid: {p_best!r}")
    return errs


def _check_schedule_and_grade(
    rec: Mapping[str, object],
    *,
    exp_starts: int,
    exp_updates: int,
    require_prod: bool,
) -> list[str]:
    errs: list[str] = []
    if require_prod:
        if rec.get("starts") != exp_starts or rec.get("max_updates") != exp_updates:
            errs.append(
                f"schedule ({rec.get('starts')}, {rec.get('max_updates')}) "
                f"!= ({exp_starts}, {exp_updates})"
            )
        if not _check_status_counts(rec, exp_starts):
            errs.append("start_status_counts inconsistent with production starts")
    has_key = _is_finite_num(rec.get("key_type_accuracy_orth"))
    has_char = _is_finite_num(rec.get("witness_char_accuracy_orth"))
    if not (has_key or has_char):
        errs.append("missing finite primary archival grade")
    if not _is_dict(rec.get("eval_reading_length_histogram")):
        errs.append("missing eval_reading_length_histogram")
    return errs


def verify_groupb_stage1_receipt_dict(
    rec: Mapping[str, object],
    *,
    job_id: str,
    expected_source_tree_sha256: str | None = None,
    expected_git_head: str | None = None,
    expected_policy_hash: str | None = None,
    expected_blob_sha256: str | None = None,
    expected_device: str | None = "cuda",
    require_production_schedule: bool = True,
) -> list[str]:
    """Return validation errors for one Stage 1 Group B JSON receipt (empty = valid)."""
    sched = GROUPB_STAGE1_SCHEDULE.get(job_id)
    if sched is None:
        return [f"Unknown Stage 1 job_id: {job_id!r}"]
    wave, boundaries, kc, kp, exp_s, exp_u, exp_seed, exp_vo, exp_eo, pref = sched
    errs = _check_identity(
        rec,
        job_id=job_id,
        expected_source_tree_sha256=expected_source_tree_sha256,
        expected_git_head=expected_git_head,
        expected_policy_hash=expected_policy_hash,
        expected_blob_sha256=expected_blob_sha256,
        expected_device=expected_device,
    )
    if rec.get("wave") != wave or rec.get("boundaries") != boundaries:
        errs.append(f"wave/boundaries mismatch on {job_id}")
    if rec.get("max_unit_length") != kp or rec.get("reference_word_count") != 100_000:
        errs.append("max_unit_length or reference_word_count != 100000")
    if boundaries == "hidden" and rec.get("max_code_length") != kc:
        errs.append(f"hidden max_code_length={rec.get('max_code_length')} != {kc}")
    if rec.get("search_seed") != exp_seed:
        errs.append(f"search_seed={rec.get('search_seed')!r} != {exp_seed}")
    errs.extend(_check_codes_and_prefix(rec, boundaries, pref, require_production_schedule))
    errs.extend(_check_coverage_and_oov(rec, boundaries, exp_vo, exp_eo))
    errs.extend(
        _check_schedule_and_grade(
            rec,
            exp_starts=exp_s,
            exp_updates=exp_u,
            require_prod=require_production_schedule,
        )
    )
    return errs


def _verify_one_stage1_pack_entry(
    jid: str,
    blob: bytes,
    jobs_meta: Mapping[str, object],
    *,
    require_production_schedule: bool,
) -> dict[str, object]:
    jmeta = jobs_meta.get(jid)
    if not _is_dict(jmeta):
        raise RuntimeError(f"Stage 1 pack manifest missing entry for {jid}")
    if jmeta.get("job_blob_sha256") != hashlib.sha256(blob).hexdigest():
        raise RuntimeError(f"Blob SHA-256 mismatch for {jid}")
    wave, boundaries, _, kp, exp_s, exp_u, exp_seed, _, _, _ = GROUPB_STAGE1_SCHEDULE[jid]
    if jmeta.get("wave") != wave or jmeta.get("boundaries") != boundaries:
        raise RuntimeError(f"Pack manifest wave/boundaries mismatch for {jid}")
    if jmeta.get("max_unit_length") != kp or jmeta.get("reference_word_count") != 100_000:
        raise RuntimeError(f"Pack manifest unit width or reference mismatch for {jid}")
    if jmeta.get("seed") != exp_seed or jmeta.get("timeout_s") != GROUPB_STAGE1_TIMEOUTS[jid]:
        raise RuntimeError(f"Pack manifest seed/timeout mismatch for {jid}")
    if require_production_schedule and (
        jmeta.get("starts") != exp_s or jmeta.get("max_updates") != exp_u
    ):
        raise RuntimeError(
            f"Refusing non-production Stage 1 pack for {jid}: "
            f"({jmeta.get('starts')}, {jmeta.get('max_updates')}) != ({exp_s}, {exp_u})"
        )
    return jmeta


def verify_groupb_stage1_pack_manifest(
    manifest: Mapping[str, object],
    items: list[tuple[str, bytes]],
    *,
    require_production_schedule: bool = True,
) -> dict[str, dict[str, object]]:
    """Verify exact 15-job order, per-blob SHA-256 digests, and production schedules."""
    if tuple(jid for jid, _ in items) != tuple(GROUPB_STAGE1_TIMEOUTS.keys()):
        raise RuntimeError(f"Unexpected Stage 1 job list: {[j for j, _ in items]}")
    jobs_meta = manifest.get("jobs")
    if not _is_dict(jobs_meta):
        raise RuntimeError("Stage 1 pack manifest missing 'jobs' mapping")
    return {
        jid: _verify_one_stage1_pack_entry(
            jid, blob, jobs_meta, require_production_schedule=require_production_schedule
        )
        for jid, blob in items
    }


def _verify_stage1_preflight_jobs(jobs: list[object]) -> None:
    if len(jobs) != len(GROUPB_STAGE1_TIMEOUTS):
        raise RuntimeError("Stage 1 CPU preflight receipt does not cover all 15 jobs")
    seen: list[str] = []
    for entry in jobs:
        if not _is_dict(entry):
            raise RuntimeError("Invalid job entry in Stage 1 CPU preflight receipt")
        jid = str(entry.get("job_id", ""))
        seen.append(jid)
        sched = GROUPB_STAGE1_SCHEDULE.get(jid)
        if sched is None:
            raise RuntimeError(f"Unknown Stage 1 preflight job_id: {jid!r}")
        _, boundaries, _, _, _, _, _, exp_vo, exp_eo, _ = sched
        errs = _check_coverage_and_oov(entry, boundaries, exp_vo, exp_eo)
        if errs:
            raise RuntimeError(f"Stage 1 preflight failure on {jid}: {errs}")
        if jid == "b1_acc_n250" and entry.get("num_units") != 33:
            raise RuntimeError(
                f"Expected 33 narrow units on b1_acc_n250, got {entry.get('num_units')}"
            )
    if tuple(seen) != tuple(GROUPB_STAGE1_TIMEOUTS.keys()):
        raise RuntimeError("Stage 1 preflight job order mismatch")


def verify_groupb_stage1_preflight_receipt(
    receipt_path: Path,
    *,
    expected_source_tree_sha256: str,
    expected_git_head: str,
    require_clean_git: bool = True,
) -> dict[str, object]:
    """Refuse Stage 1 H100 dispatch unless committed-revision 15-job CPU preflight passed."""
    if not receipt_path.is_file():
        raise RuntimeError(f"Missing Stage 1 CPU preflight receipt: {receipt_path}")
    raw: object = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not _is_dict(raw):
        raise RuntimeError(f"Invalid Stage 1 preflight receipt JSON: {receipt_path}")
    if raw.get("schema") != GROUPB_STAGE1_PREFLIGHT_SCHEMA or raw.get("passed") is not True:
        raise RuntimeError("Stage 1 CPU preflight did not pass or has wrong schema")
    if raw.get("source_tree_sha256") != expected_source_tree_sha256:
        raise RuntimeError("Stage 1 CPU preflight source_tree_sha256 mismatch")
    if require_clean_git and (
        raw.get("git_dirty") is not False or raw.get("git_head") != expected_git_head
    ):
        raise RuntimeError("Stage 1 CPU preflight git revision mismatch or dirty tree")
    jobs = raw.get("jobs")
    if not _is_list(jobs):
        raise RuntimeError("Stage 1 CPU preflight receipt missing jobs list")
    _verify_stage1_preflight_jobs(jobs)
    return raw
