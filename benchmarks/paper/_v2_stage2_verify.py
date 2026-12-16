"""Pure-stdlib pack, preflight, receipt, and reuse-manifest verifiers for Stage 2 Option A.

Zero ``torch`` or ``numpy`` imports so standalone ``modal`` tool environments enforce identical
pack, preflight, dispatch, receipt, and cross-wave budget invariants.

File map:
- Pack & preflight verification: ``verify_stage2_pack_manifest``,
  ``verify_stage2_preflight_receipt``.
- Receipt verification: ``verify_stage2_receipt_dict``.
- Reuse & completeness audit: ``verify_stage2_reuse_pointers``,
  ``build_stage2_reuse_manifest_dict``.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeGuard

if TYPE_CHECKING or __package__:
    from ._v2_stage2_catalog import (
        PROSE_NARROW_INVENTORY_HASH_PREFIX,
        PROSE_WIDE_INVENTORY_HASH_PREFIX,
        STAGE2_PACK_SCHEMA,
        STAGE2_PREFLIGHT_SCHEMA,
        STAGE2_REUSE_SCHEMA,
        STAGE2_REUSED_RECEIPTS,
        STAGE2_SPECS_BY_ID,
        STAGE2_VAL_SMOOTHING,
        Stage2JobSpec,
        Stage2WaveName,
        specs_for_stage2_wave,
    )
else:
    _dir = str(Path(__file__).resolve().parent)
    if _dir not in sys.path:
        sys.path.insert(0, _dir)
    from _v2_stage2_catalog import (  # pyright: ignore[reportMissingImports]
        PROSE_NARROW_INVENTORY_HASH_PREFIX,
        PROSE_WIDE_INVENTORY_HASH_PREFIX,
        STAGE2_PACK_SCHEMA,
        STAGE2_PREFLIGHT_SCHEMA,
        STAGE2_REUSE_SCHEMA,
        STAGE2_REUSED_RECEIPTS,
        STAGE2_SPECS_BY_ID,
        STAGE2_VAL_SMOOTHING,
        Stage2JobSpec,
        Stage2WaveName,
        specs_for_stage2_wave,
    )

# === Expected structural invariants ===

_PALLOTTO_ORIG_PASSAGES: Final[tuple[int, int, int]] = (74, 15, 45)
_COPIALE_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "key_direct_roman_null_matched",
    "key_direct_roman_null_total",
    "key_explicit_roman_space_matched",
    "key_explicit_roman_space_total",
    "key_merged_roman_null_matched",
    "key_merged_roman_null_total",
    "key_explicit_space_mark_matched",
    "key_explicit_space_mark_total",
    "key_direct_space_null_matched",
    "key_direct_space_null_total",
    "key_merged_space_mark_matched",
    "key_merged_space_mark_total",
    "key_null_group_breakdown",
)
_GROUP_C_EXCERPT_COUNTS: Final[Mapping[str, int]] = {
    "cosimo_1538": 2,
    "sforza_r5521_p2": 1,
    "branicki_446": 2,
}


def _is_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _is_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _is_strict_int(val: object) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_num(val: object) -> TypeGuard[int | float]:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


# === Receipt verification helpers ===


def _check_identity(
    rec: Mapping[str, object],
    spec: Stage2JobSpec,
    *,
    expected_source_tree_sha256: str | None,
    expected_git_head: str | None,
    expected_policy_hash: str | None,
    expected_blob_sha256: str | None,
    expected_device: str | None,
) -> list[str]:
    errs: list[str] = []
    checks: tuple[tuple[str, object], ...] = (
        ("job_id", spec.job_id),
        ("wave", spec.wave),
        ("boundaries", spec.boundaries),
        ("max_unit_length", spec.max_unit_length),
        ("reference_word_count", spec.reference_word_cap),
        ("search_seed", spec.search_seed),
        ("source_tree_sha256", expected_source_tree_sha256),
        ("worker_source_tree_sha256", expected_source_tree_sha256),
        ("git_head", expected_git_head),
        ("policy_hash", expected_policy_hash),
        ("job_blob_sha256", expected_blob_sha256),
        ("device", expected_device),
    )
    for field, exp in checks:
        if exp is not None and rec.get(field) != exp:
            errs.append(f"{field} mismatch: {rec.get(field)!r} != {exp!r}")
    if spec.boundaries == "hidden" and rec.get("max_code_length") != spec.max_code_length:
        errs.append(
            f"hidden max_code_length={rec.get('max_code_length')} != {spec.max_code_length}"
        )
    return errs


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


def _check_codes_specific(rec: Mapping[str, object], spec: Stage2JobSpec) -> list[str]:
    if spec.boundaries != "codes":
        return []
    errs: list[str] = []
    vs = rec.get("val_smoothing")
    if not (_is_finite_num(vs) and abs(float(vs) - STAGE2_VAL_SMOOTHING) <= 1e-12):
        errs.append(f"val_smoothing={vs!r} != {STAGE2_VAL_SMOOTHING}")
    if rec.get("code_oov_policy") != "reserved" or rec.get("escape_mode") != "off":
        errs.append("codes job missing reserved OOV or escape_mode='off'")
    if rec.get("eval_unread_tokens") != spec.expected_eval_oov:
        errs.append(
            f"eval_unread_tokens={rec.get('eval_unread_tokens')} != {spec.expected_eval_oov}"
        )
    return errs


def _check_coverage_oov_and_codes(rec: Mapping[str, object], spec: Stage2JobSpec) -> list[str]:
    errs: list[str] = []
    for k in ("train_complete_coverage", "val_complete_coverage", "eval_complete_coverage"):
        if rec.get(k) is not True:
            errs.append(f"{k} is not True")
    if rec.get("val_scorable") is not True or not _is_finite_num(rec.get("val_score")):
        errs.append("val_scorable/val_score invalid")
    if (
        rec.get("val_oov_tokens") != spec.expected_val_oov
        or rec.get("eval_oov_tokens") != spec.expected_eval_oov
    ):
        errs.append(
            f"OOV mismatch: ({rec.get('val_oov_tokens')}, {rec.get('eval_oov_tokens')}) "
            f"!= ({spec.expected_val_oov}, {spec.expected_eval_oov})"
        )
    errs.extend(_check_codes_specific(rec, spec))
    if spec.chunk_passages_len is not None and spec.regime == "pallotto_1628":
        got_p = (
            rec.get("train_passages_reconstructed"),
            rec.get("val_passages_reconstructed"),
            rec.get("eval_passages_reconstructed"),
        )
        if got_p != _PALLOTTO_ORIG_PASSAGES:
            errs.append(f"Pallotto reconstructed passages {got_p} != {_PALLOTTO_ORIG_PASSAGES}")
    return errs


def _check_fixed_inv_prefix(
    rec: Mapping[str, object], spec: Stage2JobSpec, inv_h: str
) -> list[str]:
    errs: list[str] = []
    if spec.inventory_policy == "prose_wide_fixed" and not inv_h.startswith(
        PROSE_WIDE_INVENTORY_HASH_PREFIX
    ):
        errs.append(f"wide inventory_hash {inv_h[:16]} != {PROSE_WIDE_INVENTORY_HASH_PREFIX}")
    if spec.inventory_policy == "prose_narrow_fixed":
        if not inv_h.startswith(PROSE_NARROW_INVENTORY_HASH_PREFIX):
            errs.append(
                f"narrow inventory_hash {inv_h[:16]} != {PROSE_NARROW_INVENTORY_HASH_PREFIX}"
            )
        if rec.get("num_units") != 33:
            errs.append(f"narrow num_units={rec.get('num_units')} != 33")
    return errs


def _check_inventory_and_hashes(rec: Mapping[str, object], spec: Stage2JobSpec) -> list[str]:
    inv_h = rec.get("inventory_hash")
    if not isinstance(inv_h, str) or len(inv_h) != 64:
        return ["missing 64-hex inventory_hash"]
    errs = _check_fixed_inv_prefix(rec, spec, inv_h)
    if spec.inventory_policy != "native" or spec.arm.startswith(("pkgd_", "stress_")):
        for hk in ("alphabet_hash", "lm_hash", "work_boundaries_hash"):
            hv = rec.get(hk)
            if not isinstance(hv, str) or len(hv) != 64:
                errs.append(f"missing 64-hex {hk}")
    return errs


def _check_group_b_extras(rec: Mapping[str, object], spec: Stage2JobSpec) -> list[str]:
    errs: list[str] = []
    has_key = _is_finite_num(rec.get("key_type_accuracy_orth"))
    has_char = _is_finite_num(rec.get("witness_char_accuracy_orth"))
    if spec.regime != "biglia" and not (has_key or has_char):
        errs.append("missing finite Group B witness grade")
    if spec.regime == "copiale":
        for ck in _COPIALE_REQUIRED_KEYS:
            if rec.get(ck) is None:
                errs.append(f"missing Copiale null breakdown field {ck}")
    if spec.regime == "morosini":
        sec = rec.get("secondary_key_grades")
        if not _is_dict(sec) or not _is_dict(sec.get("legacy_34")):
            errs.append("missing Morosini secondary_key_grades['legacy_34']")
    return errs


def _check_group_c_excerpts(rec: Mapping[str, object], spec: Stage2JobSpec) -> list[str]:
    if spec.replicate is not None or spec.regime not in _GROUP_C_EXCERPT_COUNTS:
        return []
    ex = rec.get("excerpts")
    exp_n = _GROUP_C_EXCERPT_COUNTS[spec.regime]
    if not _is_list(ex) or len(ex) != exp_n:
        got = len(ex) if _is_list(ex) else None
        return [f"expected {exp_n} excerpts on {spec.regime}, got {got}"]
    return []


def _check_group_c_extras(rec: Mapping[str, object], spec: Stage2JobSpec) -> list[str]:
    errs: list[str] = []
    for k in ("val_bits_per_glyph", "val_bits_per_position"):
        if not _is_finite_num(rec.get(k)):
            errs.append(f"missing finite Group C metric {k}")
    pos = rec.get("val_scored_positions")
    if not (_is_strict_int(pos) and pos > 0):
        errs.append(f"invalid val_scored_positions={pos!r}")
    for ck in ("cons_lexical", "cons_mark", "cons_empty", "cons_nonempty_incl_mark"):
        val = rec.get(ck)
        if not (_is_strict_int(val) and val >= 0):
            errs.append(f"missing non-negative Group C consensus field {ck}")
    if not _is_dict(rec.get("consensus_sensitivity")):
        errs.append("missing consensus_sensitivity grid")
    errs.extend(_check_group_c_excerpts(rec, spec))
    return errs


def _check_replay_fields(rec: Mapping[str, object], spec: Stage2JobSpec) -> list[str]:
    if not spec.enable_replay:
        return []
    rep = rec.get("stage2_replay")
    if not _is_dict(rep):
        return ["missing stage2_replay payload"]
    errs: list[str] = []
    if rep.get("full_budget_matches_best_start") is not True:
        errs.append("stage2_replay full_budget_matches_best_start is not True")
    if rep.get("full_budget_grade_parity_ok") is not True:
        errs.append("stage2_replay full_budget_grade_parity_ok is not True")
    starts_tbl = rep.get("all_starts")
    if not _is_list(starts_tbl) or len(starts_tbl) < 1:
        errs.append("stage2_replay missing all_starts statistics")
    return errs


def _check_domain_grades(rec: Mapping[str, object], spec: Stage2JobSpec) -> list[str]:
    if spec.kind == "group_a":
        errs: list[str] = []
        if not (
            _is_finite_num(rec.get("exact_accuracy"))
            and _is_finite_num(rec.get("nonempty_accuracy"))
        ):
            errs.append("missing Group A exact/nonempty accuracy")
        if rec.get("offsets_aligned") is not True:
            errs.append("offsets_aligned is not True")
        if spec.noise_rate_pct > 0 and not _is_finite_num(rec.get("exact_intact_accuracy")):
            errs.append("noisy Group A job missing exact_intact_accuracy")
        return errs
    if spec.kind == "group_b":
        return _check_group_b_extras(rec, spec)
    return _check_group_c_extras(rec, spec)


def verify_stage2_receipt_dict(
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
    """Return strict validation errors for one Stage 2 Option A JSON receipt (empty = valid).

    Examples:
        >>> bool(verify_stage2_receipt_dict({}, job_id="unknown_id"))
        True
    """
    spec = STAGE2_SPECS_BY_ID.get(job_id)
    if spec is None:
        return [f"Unknown Stage 2 job_id: {job_id!r}"]
    errs = _check_identity(
        rec,
        spec,
        expected_source_tree_sha256=expected_source_tree_sha256,
        expected_git_head=expected_git_head,
        expected_policy_hash=expected_policy_hash,
        expected_blob_sha256=expected_blob_sha256,
        expected_device=expected_device,
    )
    errs.extend(_check_coverage_oov_and_codes(rec, spec))
    errs.extend(_check_inventory_and_hashes(rec, spec))
    errs.extend(_check_domain_grades(rec, spec))
    errs.extend(_check_replay_fields(rec, spec))
    if require_production_schedule:
        if rec.get("starts") != spec.starts or rec.get("max_updates") != spec.max_updates:
            errs.append(
                f"schedule ({rec.get('starts')}, {rec.get('max_updates')}) "
                f"!= ({spec.starts}, {spec.max_updates})"
            )
        if not _check_status_counts(rec, spec.starts):
            errs.append("start_status_counts inconsistent with production starts")
    return errs


# === Pack and preflight verifiers ===


def _verify_one_pack_entry(
    spec: Stage2JobSpec,
    blob: bytes,
    jobs_meta: Mapping[str, object],
    *,
    require_production_schedule: bool,
) -> dict[str, object]:
    jmeta = jobs_meta.get(spec.job_id)
    if not _is_dict(jmeta):
        raise RuntimeError(f"Stage 2 pack manifest missing entry for {spec.job_id}")
    if jmeta.get("job_blob_sha256") != hashlib.sha256(blob).hexdigest():
        raise RuntimeError(f"Blob SHA-256 mismatch for {spec.job_id}")
    if (
        jmeta.get("wave") != spec.wave
        or jmeta.get("boundaries") != spec.boundaries
        or jmeta.get("seed") != spec.search_seed
        or jmeta.get("timeout_s") != spec.timeout_s
        or jmeta.get("host_ram_gib") != spec.host_ram_gib
    ):
        raise RuntimeError(f"Pack manifest metadata mismatch for {spec.job_id}")
    if require_production_schedule and (
        jmeta.get("starts") != spec.starts or jmeta.get("max_updates") != spec.max_updates
    ):
        got_s, got_u = jmeta.get("starts"), jmeta.get("max_updates")
        raise RuntimeError(
            f"Refusing non-production Stage 2 pack for {spec.job_id}: "
            f"({got_s}, {got_u}) != ({spec.starts}, {spec.max_updates})"
        )
    return jmeta


def verify_stage2_pack_manifest(
    manifest: Mapping[str, object],
    items: list[tuple[str, bytes]],
    *,
    wave: Stage2WaveName,
    require_production_schedule: bool = True,
) -> dict[str, dict[str, object]]:
    """Verify exact wave job ordering, per-blob SHA-256 digests, and schedules.

    Examples:
        >>> callable(verify_stage2_pack_manifest)
        True
    """
    if manifest.get("schema") != STAGE2_PACK_SCHEMA or manifest.get("wave") != wave:
        got_sc, got_w = manifest.get("schema"), manifest.get("wave")
        raise RuntimeError(f"Pack manifest schema/wave mismatch: {got_sc!r}/{got_w!r}")
    expected_specs = specs_for_stage2_wave(wave)
    if tuple(jid for jid, _ in items) != tuple(s.job_id for s in expected_specs):
        raise RuntimeError(f"Unexpected Stage 2 wave {wave} job list ({len(items)} items)")
    jobs_meta = manifest.get("jobs")
    if not _is_dict(jobs_meta):
        raise RuntimeError("Stage 2 pack manifest missing 'jobs' mapping")
    return {
        spec.job_id: _verify_one_pack_entry(
            spec, blob, jobs_meta, require_production_schedule=require_production_schedule
        )
        for spec, (_, blob) in zip(expected_specs, items, strict=True)
    }


def _verify_preflight_jobs_list(jobs: object, wave: Stage2WaveName) -> None:
    exp_ids = tuple(s.job_id for s in specs_for_stage2_wave(wave))
    if not _is_list(jobs) or len(jobs) != len(exp_ids):
        raise RuntimeError(f"Stage 2 preflight wave {wave} does not cover all {len(exp_ids)} jobs")
    seen: list[str] = []
    for entry in jobs:
        if not _is_dict(entry) or entry.get("errors"):
            raise RuntimeError(f"Stage 2 preflight job error on wave {wave}: {entry!r}")
        seen.append(str(entry.get("job_id", "")))
    if tuple(seen) != exp_ids:
        raise RuntimeError(f"Stage 2 preflight wave {wave} job order mismatch")


def verify_stage2_preflight_receipt(
    receipt_path: Path,
    *,
    wave: Stage2WaveName,
    expected_source_tree_sha256: str,
    expected_git_head: str,
    require_clean_git: bool = True,
) -> dict[str, object]:
    """Refuse H100 wave dispatch unless committed-revision CPU preflight passed for ``wave``.

    Examples:
        >>> callable(verify_stage2_preflight_receipt)
        True
    """
    if not receipt_path.is_file():
        raise RuntimeError(f"Missing Stage 2 CPU preflight receipt: {receipt_path}")
    raw: object = json.loads(receipt_path.read_text(encoding="utf-8"))
    if not _is_dict(raw):
        raise RuntimeError(f"Invalid Stage 2 preflight JSON: {receipt_path}")
    if (
        raw.get("schema") != STAGE2_PREFLIGHT_SCHEMA
        or raw.get("wave") != wave
        or raw.get("passed") is not True
    ):
        raise RuntimeError(f"Stage 2 preflight for wave {wave} did not pass or has wrong schema")
    if raw.get("source_tree_sha256") != expected_source_tree_sha256:
        raise RuntimeError("Stage 2 preflight source_tree_sha256 mismatch")
    if require_clean_git and (
        raw.get("git_dirty") is not False or raw.get("git_head") != expected_git_head
    ):
        raise RuntimeError("Stage 2 preflight git revision mismatch or dirty tree")
    _verify_preflight_jobs_list(raw.get("jobs"), wave)
    return raw


# === Immutable reuse pointer audit ===


def verify_stage2_reuse_pointers(repo_root: Path) -> list[str]:
    """Validate all 19 immutable Pilot and Stage 1 reuse receipts against pinned hashes.

    Examples:
        >>> callable(verify_stage2_reuse_pointers)
        True
    """
    errs: list[str] = []
    seen_ids: set[str] = set()
    for ptr in STAGE2_REUSED_RECEIPTS:
        if ptr.job_id in seen_ids:
            errs.append(f"Duplicate reuse pointer: {ptr.job_id}")
        seen_ids.add(ptr.job_id)
        if ptr.job_id in STAGE2_SPECS_BY_ID:
            errs.append(f"Duplicate job scheduled in Stage 2 that is already reused: {ptr.job_id}")
        fpath = repo_root / ptr.relative_path
        if not fpath.is_file():
            errs.append(f"Missing immutable reused receipt: {ptr.relative_path}")
            continue
        raw: object = json.loads(fpath.read_text(encoding="utf-8"))
        if not _is_dict(raw):
            errs.append(f"Corrupted reused receipt JSON: {ptr.relative_path}")
            continue
        for field, exp in (
            ("job_id", ptr.job_id),
            ("policy_hash", ptr.expected_policy_hash),
            ("inventory_hash", ptr.expected_inventory_hash),
            ("job_blob_sha256", ptr.expected_job_blob_sha256),
        ):
            if raw.get(field) != exp:
                errs.append(f"{ptr.job_id}: {field}={raw.get(field)!r} != {exp!r}")
    return errs


def build_stage2_reuse_manifest_dict(repo_root: Path) -> dict[str, object]:
    """Build the versioned Stage 2 reuse and provenance manifest dict (failing on drift).

    Examples:
        >>> callable(build_stage2_reuse_manifest_dict)
        True
    """
    errs = verify_stage2_reuse_pointers(repo_root)
    if errs:
        raise RuntimeError(f"Immutable reuse manifest validation failed: {errs}")
    return {
        "schema": STAGE2_REUSE_SCHEMA,
        "reused_count": len(STAGE2_REUSED_RECEIPTS),
        "reused_receipts": [
            {
                "job_id": p.job_id,
                "source_suite": p.source_suite,
                "relative_path": p.relative_path,
                "regime": p.regime,
                "arm": p.arm,
                "manuscript_targets": list(p.manuscript_targets),
                "policy_hash": p.expected_policy_hash,
                "inventory_hash": p.expected_inventory_hash,
                "job_blob_sha256": p.expected_job_blob_sha256,
            }
            for p in STAGE2_REUSED_RECEIPTS
        ],
    }
