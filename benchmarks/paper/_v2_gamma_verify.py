"""Pure-stdlib receipt, preflight, and pack verification for the 16-job Gamma-Lean pilot.

Shared by both ``v2_modal.py`` (running inside Modal's standalone stdlib venv without
``torch`` or ``numpy``) and ``v2_gamma_pilot.py`` so local preflight, remote dispatch,
resume skipping, and final Go/No-Go scoring enforce identical invariants.

File map:
- Constants: ``GAMMA_PILOT_HARD_CAP_USD``, ``GAMMA_PILOT_TIMEOUTS``,
  ``GAMMA_PILOT_EXPECTED_OOV``, ``GAMMA_PILOT_PRODUCTION_SCHEDULE``.
- Verifiers: ``verify_gamma_pilot_pack_manifest``, ``verify_gamma_pilot_preflight_receipt``,
  ``verify_gamma_pilot_receipt_dict``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Final, TypeGuard

H100_USD_PER_SEC: Final[float] = 0.00128
OVERHEAD_RESERVE_S: Final[int] = 65
GAMMA_PILOT_HARD_CAP_USD: Final[float] = 12.00
GAMMA_PILOT_VAL_SMOOTHING: Final[float] = 1e-6
GAMMA_PILOT_PACK_SCHEMA: Final[str] = "v2_gamma_pilot_pack_manifest_v1"
GAMMA_PILOT_PREFLIGHT_SCHEMA: Final[str] = "v2_gamma_pilot_preflight_v1"

GAMMA_PILOT_TIMEOUTS: Final[dict[str, int]] = {
    "g_a_l1_k101": 400,
    "g_a_l3_k101": 400,
    "g_a_g48_k201": 400,
    "g_a_g122_k201": 400,
    "g_a_l4_k106": 400,
    "g_a_l4_seg_k106": 400,
    "g_a_l5_k106": 400,
    "g_a_l5_seg_k106": 400,
    "g_a_l5_k101": 400,
    "g_b_sforza_r5488": 400,
    "g_b_sforza_r5579": 400,
    "g_b_zodiac408": 400,
    "g_b_bazin": 800,
    "g_b_borg": 800,
    "g_b_copiale": 1500,
    "g_b_francia32_seg": 400,
}

# (group_role, boundaries, starts, max_updates, search_seed, val_oov, eval_oov)
GAMMA_PILOT_PRODUCTION_SCHEDULE: Final[dict[str, tuple[str, str, int, int, int, int, int]]] = {
    "g_a_l1_k101": ("group_a", "codes", 64, 120, 101, 0, 1),
    "g_a_l3_k101": ("group_a", "codes", 64, 120, 101, 0, 1),
    "g_a_g48_k201": ("group_a", "codes", 64, 120, 201, 4, 2),
    "g_a_g122_k201": ("group_a", "codes", 64, 120, 201, 4, 2),
    "g_a_l4_k106": ("group_a", "hidden", 64, 120, 106, 0, 0),
    "g_a_l4_seg_k106": ("group_a", "codes", 64, 120, 106, 0, 1),
    "g_a_l5_k106": ("group_a", "hidden", 64, 120, 106, 0, 0),
    "g_a_l5_seg_k106": ("group_a", "codes", 64, 120, 106, 0, 1),
    "g_a_l5_k101": ("group_a", "hidden", 64, 120, 101, 0, 0),
    "g_b_sforza_r5488": ("group_b", "codes", 48, 120, 11, 0, 0),
    "g_b_sforza_r5579": ("group_b", "codes", 48, 120, 11, 1, 1),
    "g_b_zodiac408": ("group_b", "codes", 48, 120, 11, 0, 0),
    "g_b_bazin": ("group_b", "codes", 48, 120, 11, 0, 0),
    "g_b_borg": ("group_b", "codes", 48, 120, 11, 4, 14),
    "g_b_copiale": ("group_b", "codes", 48, 120, 11, 4, 65),
    "g_b_francia32_seg": ("group_b", "codes", 48, 120, 104, 0, 4),
}


def _is_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _is_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _is_strict_int(val: object) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val: object) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _check_start_status_sum(rec: Mapping[str, object], expected_starts: int) -> bool:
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


def _check_primary_grade(rec: Mapping[str, object], group_role: str) -> bool:
    if group_role == "group_a":
        return _is_finite_num(rec.get("exact_accuracy")) and _is_finite_num(
            rec.get("nonempty_accuracy")
        )
    has_key = _is_finite_num(rec.get("key_type_accuracy_orth"))
    has_char = _is_finite_num(rec.get("witness_char_accuracy_orth"))
    return has_key or has_char


def _check_oov_and_coverage(
    rec: Mapping[str, object], boundaries: str, exp_val_oov: int, exp_eval_oov: int
) -> list[str]:
    errs: list[str] = []
    for k in ("train_complete_coverage", "val_complete_coverage", "eval_complete_coverage"):
        if rec.get(k) is not True:
            errs.append(f"{k} is not True")
    if rec.get("offsets_aligned") is not True:
        errs.append("offsets_aligned is not True")
    if rec.get("val_scorable") is not True or not _is_finite_num(rec.get("val_score")):
        errs.append("val_scorable/val_score invalid")
    if rec.get("val_oov_tokens") != exp_val_oov or rec.get("eval_oov_tokens") != exp_eval_oov:
        errs.append(
            f"OOV count mismatch: got ({rec.get('val_oov_tokens')}, {rec.get('eval_oov_tokens')}) "
            f"expected ({exp_val_oov}, {exp_eval_oov})"
        )
    if boundaries == "codes" and rec.get("eval_unread_tokens") != exp_eval_oov:
        errs.append(f"eval_unread_tokens={rec.get('eval_unread_tokens')} != {exp_eval_oov}")
    return errs


def _check_identity_fields(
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


def _check_codes_policy(rec: Mapping[str, object], boundaries: str) -> list[str]:
    if boundaries != "codes":
        return []
    errs: list[str] = []
    vs = rec.get("val_smoothing")
    if not (_is_finite_num(vs) and abs(float(vs) - GAMMA_PILOT_VAL_SMOOTHING) <= 1e-12):
        errs.append(f"val_smoothing={vs!r} != {GAMMA_PILOT_VAL_SMOOTHING}")
    if rec.get("code_oov_policy") != "reserved" or rec.get("escape_mode") != "off":
        errs.append("fixed-cut job missing reserved OOV or escape_mode='off'")
    return errs


def _check_schedule_fields(
    rec: Mapping[str, object], exp_starts: int, exp_updates: int, require_prod: bool
) -> list[str]:
    if not require_prod:
        return []
    errs: list[str] = []
    if rec.get("starts") != exp_starts or rec.get("max_updates") != exp_updates:
        errs.append(
            f"schedule ({rec.get('starts')}, {rec.get('max_updates')}) "
            f"!= ({exp_starts}, {exp_updates})"
        )
    if not _check_start_status_sum(rec, exp_starts):
        errs.append("start_status_counts inconsistent with production starts")
    return errs


def verify_gamma_pilot_receipt_dict(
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
    """Return a list of validation errors for one Gamma pilot JSON receipt (empty = valid)."""
    sched = GAMMA_PILOT_PRODUCTION_SCHEDULE.get(job_id)
    if sched is None:
        return [f"Unknown gamma pilot job_id: {job_id!r}"]
    role, boundaries, exp_starts, exp_updates, exp_seed, exp_val_oov, exp_eval_oov = sched
    errs = _check_identity_fields(
        rec,
        job_id=job_id,
        expected_source_tree_sha256=expected_source_tree_sha256,
        expected_git_head=expected_git_head,
        expected_policy_hash=expected_policy_hash,
        expected_blob_sha256=expected_blob_sha256,
        expected_device=expected_device,
    )
    if rec.get("boundaries") != boundaries or rec.get("reference_word_count") != 100_000:
        errs.append("boundaries or reference_word_count != 100000")
    if rec.get("search_seed") != exp_seed:
        errs.append(f"search_seed={rec.get('search_seed')!r} != {exp_seed}")
    errs.extend(_check_codes_policy(rec, boundaries))
    errs.extend(_check_schedule_fields(rec, exp_starts, exp_updates, require_production_schedule))
    errs.extend(_check_oov_and_coverage(rec, boundaries, exp_val_oov, exp_eval_oov))
    if not _check_primary_grade(rec, role):
        errs.append("missing finite primary scientific grade")
    return errs


def _verify_one_pack_entry(
    jid: str,
    blob: bytes,
    jobs_meta: Mapping[str, object],
    *,
    require_production_schedule: bool,
) -> dict[str, object]:
    jmeta = jobs_meta.get(jid)
    if not _is_dict(jmeta):
        raise RuntimeError(f"Pack manifest missing entry for {jid}")
    if jmeta.get("job_blob_sha256") != hashlib.sha256(blob).hexdigest():
        raise RuntimeError(f"Blob SHA-256 mismatch for {jid}")
    _, boundaries, exp_starts, exp_updates, exp_seed, _, _ = GAMMA_PILOT_PRODUCTION_SCHEDULE[jid]
    if jmeta.get("boundaries") != boundaries or jmeta.get("reference_word_count") != 100_000:
        raise RuntimeError(f"Pack manifest boundaries/reference mismatch for {jid}")
    if jmeta.get("seed") != exp_seed or jmeta.get("timeout_s") != GAMMA_PILOT_TIMEOUTS[jid]:
        raise RuntimeError(f"Pack manifest seed/timeout mismatch for {jid}")
    if require_production_schedule and (
        jmeta.get("starts") != exp_starts or jmeta.get("max_updates") != exp_updates
    ):
        raise RuntimeError(
            f"Refusing non-production pack for {jid}: "
            f"({jmeta.get('starts')}, {jmeta.get('max_updates')}) != ({exp_starts}, {exp_updates})"
        )
    return jmeta


def verify_gamma_pilot_pack_manifest(
    manifest: Mapping[str, object],
    items: list[tuple[str, bytes]],
    *,
    require_production_schedule: bool = True,
) -> dict[str, dict[str, object]]:
    """Verify exact 16-job order, per-blob SHA-256 digests, and production schedule."""
    if tuple(jid for jid, _ in items) != tuple(GAMMA_PILOT_TIMEOUTS.keys()):
        raise RuntimeError(f"Unexpected gamma-pilot job list: {[j for j, _ in items]}")
    jobs_meta = manifest.get("jobs")
    if not _is_dict(jobs_meta):
        raise RuntimeError("Pack manifest missing 'jobs' mapping")
    return {
        jid: _verify_one_pack_entry(
            jid, blob, jobs_meta, require_production_schedule=require_production_schedule
        )
        for jid, blob in items
    }


def _verify_preflight_job_list(jobs: list[object]) -> None:
    if len(jobs) != len(GAMMA_PILOT_TIMEOUTS):
        raise RuntimeError("CPU preflight receipt does not cover all 16 pilot jobs")
    val_oov_sum = 0
    eval_oov_sum = 0
    seen_ids: list[str] = []
    for entry in jobs:
        if not _is_dict(entry):
            raise RuntimeError("Invalid job entry in CPU preflight receipt")
        jid = str(entry.get("job_id", ""))
        seen_ids.append(jid)
        sched = GAMMA_PILOT_PRODUCTION_SCHEDULE.get(jid)
        if sched is None:
            raise RuntimeError(f"Unknown preflight job_id: {jid!r}")
        _, boundaries, _, _, _, exp_vo, exp_eo = sched
        errs = _check_oov_and_coverage(entry, boundaries, exp_vo, exp_eo)
        if errs:
            raise RuntimeError(f"Preflight invariant failure on {jid}: {errs}")
        val_oov_sum += exp_vo
        eval_oov_sum += exp_eo
    if tuple(seen_ids) != tuple(GAMMA_PILOT_TIMEOUTS.keys()):
        raise RuntimeError("Preflight job list mismatch")
    if val_oov_sum != 17 or eval_oov_sum != 92:
        raise RuntimeError(f"Unexpected preflight OOV totals ({val_oov_sum}, {eval_oov_sum})")


def verify_gamma_pilot_preflight_receipt(
    receipt_path: Path,
    *,
    expected_source_tree_sha256: str,
    expected_git_head: str,
    require_clean_git: bool = True,
) -> dict[str, object]:
    """Refuse H100 dispatch unless the committed-revision 16-job CPU preflight passed."""
    if not receipt_path.is_file():
        raise RuntimeError(f"Missing CPU preflight receipt: {receipt_path}")
    raw: object = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not _is_dict(raw):
        raise RuntimeError(f"Invalid preflight receipt JSON: {receipt_path}")
    if raw.get("schema") != GAMMA_PILOT_PREFLIGHT_SCHEMA or raw.get("passed") is not True:
        raise RuntimeError("CPU preflight receipt did not pass or has wrong schema")
    if raw.get("source_tree_sha256") != expected_source_tree_sha256:
        raise RuntimeError("CPU preflight receipt source_tree_sha256 mismatch")
    if require_clean_git and (
        raw.get("git_dirty") is not False or raw.get("git_head") != expected_git_head
    ):
        raise RuntimeError("CPU preflight receipt git revision mismatch or dirty tree")
    jobs = raw.get("jobs")
    if not _is_list(jobs):
        raise RuntimeError("CPU preflight receipt missing jobs list")
    _verify_preflight_job_list(jobs)
    return raw
