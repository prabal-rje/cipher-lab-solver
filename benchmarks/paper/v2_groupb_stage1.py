"""Stage 1 Group B verification harness ($25 hard cap, 15 jobs across Waves 1A, 1B, 1C).

Isolates the 15-job Group B verification tranche cleanly from the immutable
16-job pilot and the frozen baseline.

File map:
- Packing: ``pack_groupb_stage1_jobs``, ``write_groupb_stage1_pack``.
- Execution & grading: ``run_one_groupb_stage1_job``, ``select_prefix_best_start``,
  ``reading_length_histogram``.
- Preflight & decision evaluation: ``run_groupb_stage1_preflight``,
  ``evaluate_groupb_stage1``, ``main``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pickle
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypeGuard

from attrs import evolve as replace

from cipher_methods.fast_gpu.char_trie import DEFAULT_CHAR_CONTEXTS
from cipher_methods.fast_gpu.engine import Device
from cipher_methods.fast_gpu.hills import ELIGIBLE_START_STATUSES, train_start_rank_key
from cipher_methods.fast_gpu.sdk import (
    RESERVED_OOV_PROB,
    CipherConfig,
    CipherSolution,
    decode_solution_start,
    solve_cipher,
)

from ._v2_groupb_records import (
    GROUPB_STAGE1_HARD_CAP_USD,
    GROUPB_STAGE1_PACK_SCHEMA,
    GROUPB_STAGE1_PREFLIGHT_SCHEMA,
    GROUPB_STAGE1_SPECS,
    STAGE1_VAL_SMOOTHING,
    GroupBStage1Spec,
    V2GroupBStage1Job,
    compute_groupb_stage1_reservation_usd,
)
from ._v2_groupb_verify import (
    GROUPB_STAGE1_SCHEDULE,
    verify_groupb_stage1_receipt_dict,
)
from ._v2_provenance import (
    compute_source_tree_sha256,
    file_sha256,
    read_git_revision,
    sanitize_json_value,
)
from .extra_inputs import compute_shared_witness_weights
from .historical import (
    HistoricalDataset,
    grade_historical_paths,
    load_acciaiuoli_1757,
    load_bazin_1573,
    load_ceva_francia346,
    load_historical_reference,
    load_italian_tuscan_prose_bundle,
    load_sforza_record,
)
from .v2_gamma_pilot import (
    _coverage_stats,  # pyright: ignore[reportPrivateUsage]
    _direct_null_group_breakdown,  # pyright: ignore[reportPrivateUsage]
    _max_passage_span,  # pyright: ignore[reportPrivateUsage]
    _max_token_length,  # pyright: ignore[reportPrivateUsage]
    _sanitize_paths,  # pyright: ignore[reportPrivateUsage]
)
from .v2_qualify import compute_v2_policy_hash, default_v2_config


def _is_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _load_stage1_dataset(regime: str) -> HistoricalDataset:
    match regime:
        case "sforza_r5488":
            return load_sforza_record("R5488")
        case "sforza_r5579":
            return load_sforza_record("R5579")
        case "bazin":
            return load_bazin_1573()
        case "acciaiuoli_1757":
            return load_acciaiuoli_1757()
        case "ceva":
            return load_ceva_francia346()
        case _:
            raise ValueError(f"Unsupported Stage 1 regime: {regime!r}")


def _load_stage1_reference(
    selector: str,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...] | None, str]:
    if selector == "italian_tuscan_prose":
        bundle = load_italian_tuscan_prose_bundle(max_words=100_000)
        return bundle.words, bundle.work_word_lists, bundle.input_hash
    if selector == "french_historical_100k":
        words = load_historical_reference("french_historical", max_words=100_000)
        ref_hash = hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()
        return words, None, ref_hash
    raise ValueError(f"Unsupported Stage 1 reference selector: {selector!r}")


def _build_stage1_config(
    spec: GroupBStage1Spec,
    *,
    max_code_len: int,
    passage_chunk_len: int,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> CipherConfig:
    base = default_v2_config(
        starts=spec.starts if starts_override is None else starts_override,
        max_updates=spec.max_updates if max_updates_override is None else max_updates_override,
        max_code_length=max_code_len,
        max_unit_length=spec.max_unit_length,
        ortho_fold=spec.ortho_fold,
        device="cuda",
        wave_size=spec.wave_size if wave_size_override is None else wave_size_override,
        seed=spec.search_seed,
    )
    return replace(
        base,
        boundaries=spec.boundaries,
        escape_mode=spec.escape_mode,
        mdl_length_scale=spec.mdl_length_scale,
        start_kind=spec.start_kind,
        plain_units_by_length=spec.plain_units_by_length,
        code_oov_policy="reserved" if spec.boundaries == "codes" else "legacy",
        val_smoothing=STAGE1_VAL_SMOOTHING if spec.boundaries == "codes" else 0.0,
        char_contexts=DEFAULT_CHAR_CONTEXTS,
        passage_chunk_len=passage_chunk_len,
    )


def _build_one_stage1_job(
    spec: GroupBStage1Spec,
    ref_cache: dict[str, tuple[tuple[str, ...], tuple[tuple[str, ...], ...] | None, str]],
    *,
    source_tree_sha256: str,
    git_head: str,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> V2GroupBStage1Job:
    raw_ds = _load_stage1_dataset(spec.regime)
    shared_w = (
        dict(raw_ds.witness_shared_code_weights)
        if raw_ds.witness_shared_code_weights
        else (dict(compute_shared_witness_weights(raw_ds)) if raw_ds.witness_key else {})
    )
    sec_w = {
        name: dict(compute_shared_witness_weights(replace(raw_ds, witness_key=s_key)))
        for name, s_key in raw_ds.secondary_witness_keys.items()
        if s_key
    }
    ds = replace(raw_ds, source_paths=())
    eff_kc = (
        max(
            spec.max_code_length,
            _max_token_length((*ds.train_passages, *ds.val_passages, *ds.eval_passages)),
        )
        if spec.boundaries == "codes"
        else spec.max_code_length
    )
    ds = replace(ds, max_code_length=eff_kc, max_unit_length=spec.max_unit_length)
    if spec.reference_selector not in ref_cache:
        ref_cache[spec.reference_selector] = _load_stage1_reference(spec.reference_selector)
    ref_words, ref_works, ref_hash = ref_cache[spec.reference_selector]
    if len(ref_words) != 100_000:
        raise RuntimeError(f"{spec.job_id}: expected 100k ref words, got {len(ref_words)}")
    max_span = _max_passage_span(
        (*ds.train_passages, *ds.val_passages, *ds.eval_passages), spec.boundaries
    )
    cfg = _build_stage1_config(
        spec,
        max_code_len=eff_kc,
        passage_chunk_len=max(1000, max_span + 16),
        starts_override=starts_override,
        max_updates_override=max_updates_override,
        wave_size_override=wave_size_override,
    )
    return V2GroupBStage1Job(
        spec=spec,
        historical_dataset=ds,
        reference_words=ref_words,
        reference_works=ref_works,
        reference_hash=ref_hash,
        shared_code_weights=shared_w,
        secondary_shared_weights=sec_w,
        config=cfg,
        policy_hash=compute_v2_policy_hash(cfg),
        source_tree_sha256=source_tree_sha256,
        git_head=git_head,
    )


def pack_groupb_stage1_jobs(
    *,
    specs: Sequence[GroupBStage1Spec] = GROUPB_STAGE1_SPECS,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> tuple[list[tuple[str, bytes]], dict[str, object]]:
    """Build and gzip-pack all 15 Stage 1 Group B verification job envelopes."""
    src_sha = compute_source_tree_sha256()
    git_head, git_dirty = read_git_revision()
    ref_cache: dict[str, tuple[tuple[str, ...], tuple[tuple[str, ...], ...] | None, str]] = {}
    packed: list[tuple[str, bytes]] = []
    jobs_meta: dict[str, dict[str, object]] = {}
    for spec in specs:
        job = _build_one_stage1_job(
            spec,
            ref_cache,
            source_tree_sha256=src_sha,
            git_head=git_head,
            starts_override=starts_override,
            max_updates_override=max_updates_override,
            wave_size_override=wave_size_override,
        )
        blob = gzip.compress(pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL), mtime=0)
        packed.append((spec.job_id, blob))
        jobs_meta[spec.job_id] = {
            "wave": spec.wave,
            "regime": spec.regime,
            "boundaries": spec.boundaries,
            "max_code_length": job.config.max_code_length,
            "max_unit_length": job.config.max_unit_length,
            "plain_units_by_length": (
                None
                if spec.plain_units_by_length is None
                else [list(pair) for pair in spec.plain_units_by_length]
            ),
            "eval_prefix_starts": spec.eval_prefix_starts,
            "starts": job.config.starts,
            "max_updates": job.config.max_updates,
            "wave_size": job.config.wave_size,
            "seed": job.config.seed,
            "timeout_s": spec.timeout_s,
            "reference_selector": spec.reference_selector,
            "reference_word_count": len(job.reference_words),
            "ortho_fold": spec.ortho_fold,
            "escape_mode": spec.escape_mode,
            "mdl_length_scale": spec.mdl_length_scale,
            "start_kind": spec.start_kind,
            "code_oov_policy": job.config.code_oov_policy,
            "val_smoothing": job.config.val_smoothing,
            "policy_hash": job.policy_hash,
            "job_blob_sha256": hashlib.sha256(blob).hexdigest(),
        }
    manifest: dict[str, object] = {
        "schema": GROUPB_STAGE1_PACK_SCHEMA,
        "job_count": len(packed),
        "reservation_usd": round(compute_groupb_stage1_reservation_usd(specs), 4),
        "hard_cap_usd": GROUPB_STAGE1_HARD_CAP_USD,
        "reserved_oov_prob": RESERVED_OOV_PROB,
        "val_smoothing_codes": STAGE1_VAL_SMOOTHING,
        "source_tree_sha256": src_sha,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "jobs": jobs_meta,
    }
    return packed, manifest


def write_groupb_stage1_pack(
    out_path: Path,
    *,
    specs: Sequence[GroupBStage1Spec] = GROUPB_STAGE1_SPECS,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Serialize packed Stage 1 jobs and sidecar manifest with ``pack_bytes_sha256``."""
    packed, manifest = pack_groupb_stage1_jobs(
        specs=specs,
        starts_override=starts_override,
        max_updates_override=max_updates_override,
        wave_size_override=wave_size_override,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pickle.dumps(packed, protocol=pickle.HIGHEST_PROTOCOL))
    manifest["pack_bytes_sha256"] = file_sha256(out_path)
    man_path = out_path.with_suffix(out_path.suffix + ".manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path, man_path, manifest


# === Execution, diagnostics, and prefix-48 scoring ===


def reading_length_histogram(
    paths: Sequence[Sequence[tuple[str, str]]],
) -> dict[str, int]:
    """Count predicted token readings by category ('null', 'mark', 'escape', 'oov', 'len_k').

    Examples:
        >>> reading_length_histogram([[("a", ""), ("b", "_"), ("c", "e"), ("d", "che")]])
        {'len_1': 1, 'len_3': 1, 'mark': 1, 'null': 1}
    """
    counts: Counter[str] = Counter()
    for path in paths:
        for _, rd in path:
            if rd == "":
                counts["null"] += 1
            elif rd == "_":
                counts["mark"] += 1
            elif rd == "#":
                counts["escape"] += 1
            elif rd == "?":
                counts["oov"] += 1
            else:
                counts[f"len_{len(rd)}"] += 1
    return dict(sorted(counts.items()))


def select_prefix_best_start(sol: CipherSolution, prefix_starts: int) -> int:
    """Select training-score winner among the first ``prefix_starts`` starts identically to EM."""
    subset = sol.summaries[: min(prefix_starts, len(sol.summaries))]
    eligible = [
        s for s in subset if s.status in ELIGIBLE_START_STATUSES and math.isfinite(s.objective)
    ]
    if not eligible:
        return subset[0].index
    ranked = sorted(
        eligible,
        key=lambda s: train_start_rank_key(s, glyphs=sol.train_glyphs, use_lower_bound=True),
    )
    return ranked[0].index


def _grade_prefix_winner(
    job: V2GroupBStage1Job,
    ds: HistoricalDataset,
    sol: CipherSolution,
    cfg: CipherConfig,
    prefix_starts: int,
) -> dict[str, object]:
    p_idx = select_prefix_best_start(sol, prefix_starts)
    p_sum = sol.summaries[p_idx]
    tr_raw = decode_solution_start(sol, p_idx, ds.train_passages, job.reference_words, cfg)
    va_raw = decode_solution_start(sol, p_idx, ds.val_passages, job.reference_words, cfg)
    ev_raw = decode_solution_start(sol, p_idx, ds.eval_passages, job.reference_words, cfg)
    tr_m = _sanitize_paths(tr_raw, fold_space_mark_to_null=True)
    va_m = _sanitize_paths(va_raw, fold_space_mark_to_null=True)
    ev_m = _sanitize_paths(ev_raw, fold_space_mark_to_null=True)
    pg = grade_historical_paths(
        ds,
        tr_m,
        ev_m,
        val_paths=va_m,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        shared_code_weights=job.shared_code_weights or None,
        secondary_shared_weights=job.secondary_shared_weights or None,
    )
    kg = pg.key_grade
    return {
        "prefix48_requested_starts": prefix_starts,
        "prefix48_best_start": p_idx,
        "prefix48_best_status": p_sum.status,
        "prefix48_train_objective": _round_opt(p_sum.objective, 5),
        "prefix48_kkt_gap": _round_opt(p_sum.kkt_gap, 8),
        "prefix48_dual_gap_sum": _round_opt(p_sum.dual_gap_sum, 8),
        "prefix48_key_type_accuracy_orth": (
            None if kg is None else _round_opt(kg.type_accuracy_orth)
        ),
        "prefix48_key_token_accuracy_orth": (
            None if kg is None else _round_opt(kg.token_weighted_accuracy_orth)
        ),
        "prefix48_key_matched_types_orth": None if kg is None else kg.matched_types_orth,
        "prefix48_witness_cer_orth": _round_opt(pg.witness_cer_orth),
        "prefix48_witness_cer_orth_edit_errors": pg.witness_cer_orth_edit_errors,
        "prefix48_witness_char_accuracy_orth": (
            None
            if pg.witness_cer_orth is None
            else _round_opt(max(0.0, 1.0 - pg.witness_cer_orth))
        ),
    }


def _solution_header_fields(
    job: V2GroupBStage1Job,
    sol: CipherSolution,
    *,
    device: Device,
    worker_src: str,
    blob_sha256: str,
) -> dict[str, object]:
    spec = job.spec
    bp = sol.wall2_params
    best_sum = sol.summaries[sol.best_start]
    best_cert = (
        sol.wall2_certificates[sol.best_start]
        if sol.best_start < len(sol.wall2_certificates)
        else None
    )
    status_counts = dict(sorted(Counter(s.status for s in sol.summaries).items()))
    return {
        "job_id": spec.job_id,
        "group": "groupb_stage1",
        "wave": spec.wave,
        "regime": spec.regime,
        "device": device,
        "v1_run_id": spec.v1_run_id,
        "search_seed": spec.search_seed,
        "boundaries": spec.boundaries,
        "max_code_length": job.config.max_code_length,
        "max_unit_length": job.config.max_unit_length,
        "plain_units_by_length": (
            None
            if spec.plain_units_by_length is None
            else [list(p) for p in spec.plain_units_by_length]
        ),
        "reference_selector": spec.reference_selector,
        "reference_word_count": len(job.reference_words),
        "reference_hash": job.reference_hash,
        "ortho_fold": spec.ortho_fold,
        "escape_mode": spec.escape_mode,
        "code_oov_policy": job.config.code_oov_policy,
        "val_smoothing": job.config.val_smoothing,
        "mdl_length_scale": job.config.mdl_length_scale,
        "start_kind": job.config.start_kind,
        "start_kind_used": sol.start_kind_used,
        "policy_hash": job.policy_hash,
        "job_blob_sha256": blob_sha256,
        "source_tree_sha256": job.source_tree_sha256,
        "worker_source_tree_sha256": worker_src,
        "git_head": job.git_head,
        "inventory_hash": sol.inventory_hash,
        "num_units": len(sol.units),
        "num_codes": len(sol.codes),
        "starts": job.config.starts,
        "max_updates": job.config.max_updates,
        "effective_wave_size": sol.effective_wave_size,
        "e_steps": sol.e_steps,
        "val_oov_tokens": sol.val_oov_tokens,
        "eval_oov_tokens": sol.eval_oov_tokens,
        "val_oov_types": sol.val_oov_types,
        "eval_oov_types": sol.eval_oov_types,
        "val_scorable": sol.val_scorable,
        "val_score": _round_opt(sol.val_score, 5),
        "val_bits_per_glyph": _round_opt(sol.val_bits_per_glyph, 5),
        "val_atomic_floor_bpg": _round_opt(sol.val_atomic_floor_bpg, 5),
        "train_objective": _round_opt(sol.train_objective, 5),
        "best_start": sol.best_start,
        "best_start_status": best_sum.status,
        "best_kkt_gap": _round_opt(best_sum.kkt_gap, 8),
        "best_dual_gap_sum": _round_opt(best_sum.dual_gap_sum, 8),
        "training_order_resolved": sol.training_order_resolved,
        "certificate_scope": None if best_cert is None else best_cert.certificate_scope,
        "start_status_counts": status_counts,
        "learned_p_mark": None if bp is None else _round_opt(float(bp.p_mark), 4),
        "learned_rho_escape": None if bp is None else _round_opt(float(bp.rho_escape), 4),
        "learned_rho_null_mid": None if bp is None else _round_opt(float(bp.rho_null_mid), 4),
        "learned_rho_null_space": None if bp is None else _round_opt(float(bp.rho_null_space), 4),
        "wall_seconds": round(sol.wall_seconds, 3),
        "fit_wall_seconds": round(sol.fit_wall_seconds, 3),
        "warnings": list(sol.warnings),
    }


def run_one_groupb_stage1_job(
    bundle_gz: bytes, *, device: Device = "cuda", verify_source_hash: bool = True
) -> dict[str, object]:
    """Unpack, verify provenance, execute, and grade one Stage 1 Group B job."""
    worker_src = compute_source_tree_sha256()
    blob_sha = hashlib.sha256(bundle_gz).hexdigest()
    raw: object = pickle.loads(gzip.decompress(bundle_gz))
    assert isinstance(raw, V2GroupBStage1Job)
    if verify_source_hash and raw.source_tree_sha256 != worker_src:
        raise RuntimeError(
            f"Worker source_tree_sha256 mismatch on {raw.spec.job_id}: "
            f"worker={worker_src[:12]} != pack={raw.source_tree_sha256[:12]}"
        )
    ds = raw.historical_dataset
    assert isinstance(ds, HistoricalDataset)
    cfg = replace(raw.config, device=device)
    sol = solve_cipher(
        ds.train_passages,
        raw.reference_words,
        val_ciphertext=ds.val_passages,
        eval_ciphertext=ds.eval_passages,
        config=cfg,
        decode_train=True,
        reference_works=raw.reference_works,
    )
    tr_m = _sanitize_paths(sol.train_paths, fold_space_mark_to_null=True)
    ev_m = _sanitize_paths(sol.paths, fold_space_mark_to_null=True)
    va_m = _sanitize_paths(sol.val_paths, fold_space_mark_to_null=True)
    tr_raw = _sanitize_paths(sol.train_paths, fold_space_mark_to_null=False)
    ev_raw = _sanitize_paths(sol.paths, fold_space_mark_to_null=False)
    cov = _coverage_stats(
        ds.train_passages, ds.val_passages, ds.eval_passages, sol, raw.spec.boundaries
    )
    pgrade = grade_historical_paths(
        ds,
        tr_m,
        ev_m,
        val_paths=va_m,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        shared_code_weights=raw.shared_code_weights or None,
        secondary_shared_weights=raw.secondary_shared_weights or None,
    )
    rgrade = grade_historical_paths(
        ds,
        tr_raw,
        ev_raw,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        shared_code_weights=raw.shared_code_weights or None,
        secondary_shared_weights=raw.secondary_shared_weights or None,
    )
    kg = pgrade.key_grade
    rkg = rgrade.key_grade
    total_ev = max(1, sum(len(p) for p in sol.paths))
    raw_esc = sum(1 for p in sol.paths for _, r in p if r == "#")
    raw_mark = sum(1 for p in sol.paths for _, r in p if r == "_")
    prefix_extra: dict[str, object] = (
        _grade_prefix_winner(raw, ds, sol, cfg, raw.spec.eval_prefix_starts)
        if raw.spec.eval_prefix_starts is not None and len(sol.summaries) >= 1
        else {}
    )
    payload: dict[str, object] = {
        **_solution_header_fields(
            raw, sol, device=device, worker_src=worker_src, blob_sha256=blob_sha
        ),
        **cov,
        "dataset_name": ds.name,
        "key_type_accuracy_orth": None if kg is None else _round_opt(kg.type_accuracy_orth),
        "key_token_accuracy_orth": (
            None if kg is None else _round_opt(kg.token_weighted_accuracy_orth)
        ),
        "key_shared_accuracy_orth": (
            None if kg is None else _round_opt(kg.shared_weighted_accuracy_orth)
        ),
        "key_matched_types_orth": None if kg is None else kg.matched_types_orth,
        "key_gradable_types": None if kg is None else kg.gradable_types,
        "key_representable_types": None if kg is None else kg.representable_types,
        "key_matched_null_types": None if kg is None else kg.matched_null_types,
        "key_witness_null_types": None if kg is None else kg.witness_null_types,
        "key_false_positive_null_types": None if kg is None else kg.false_positive_null_types,
        "key_direct_null_matched_types": None if rkg is None else rkg.matched_null_types,
        "key_direct_null_false_positives": None if rkg is None else rkg.false_positive_null_types,
        **_direct_null_group_breakdown(ds, rgrade.frozen_train_map),
        "witness_cer": _round_opt(pgrade.witness_cer),
        "witness_cer_orth": _round_opt(pgrade.witness_cer_orth),
        "witness_cer_edit_errors": pgrade.witness_cer_edit_errors,
        "witness_cer_orth_edit_errors": pgrade.witness_cer_orth_edit_errors,
        "witness_cer_gold_chars": pgrade.witness_cer_gold_chars,
        "witness_char_accuracy_orth": (
            None
            if pgrade.witness_cer_orth is None
            else _round_opt(max(0.0, 1.0 - pgrade.witness_cer_orth))
        ),
        "eval_escape_share": round(float(raw_esc) / float(total_ev), 4),
        "eval_mark_share": round(float(raw_mark) / float(total_ev), 4),
        "eval_reading_length_histogram": reading_length_histogram(sol.paths),
        **prefix_extra,
    }
    clean = sanitize_json_value(payload)
    assert _is_obj_dict(clean)
    return clean


# === Local CPU preflight and Green/Amber/Red Stage 1 evaluation ===


def run_groupb_stage1_preflight(
    *, starts: int = 2, max_updates: int = 2, wave_size: int = 2
) -> dict[str, object]:
    """Run a $0 local CPU end-to-end preflight across all 15 Stage 1 Group B jobs."""
    packed, manifest = pack_groupb_stage1_jobs(
        starts_override=starts,
        max_updates_override=max_updates,
        wave_size_override=wave_size,
    )
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    for job_id, blob in packed:
        res = run_one_groupb_stage1_job(blob, device="cpu", verify_source_hash=True)
        errs = verify_groupb_stage1_receipt_dict(
            res,
            job_id=job_id,
            expected_source_tree_sha256=str(manifest["source_tree_sha256"]),
            expected_git_head=str(manifest["git_head"]),
            expected_device="cpu",
            require_production_schedule=False,
        )
        errors.extend(f"{job_id}: {e}" for e in errs)
        rows.append(
            {
                "job_id": job_id,
                "wave": res["wave"],
                "boundaries": res["boundaries"],
                "num_codes": res["num_codes"],
                "num_units": res["num_units"],
                "val_oov_tokens": res["val_oov_tokens"],
                "eval_oov_tokens": res["eval_oov_tokens"],
                "eval_unread_tokens": res["eval_unread_tokens"],
                "train_complete_coverage": res["train_complete_coverage"],
                "val_complete_coverage": res["val_complete_coverage"],
                "eval_complete_coverage": res["eval_complete_coverage"],
                "val_scorable": res["val_scorable"],
                "val_score": res["val_score"],
                "prefix48_best_start": res.get("prefix48_best_start"),
                "wall_seconds": res["wall_seconds"],
                "errors": errs,
            }
        )
    return {
        "schema": GROUPB_STAGE1_PREFLIGHT_SCHEMA,
        "passed": len(errors) == 0,
        "source_tree_sha256": manifest["source_tree_sha256"],
        "git_head": manifest["git_head"],
        "git_dirty": manifest["git_dirty"],
        "preflight_schedule": {
            "starts": starts,
            "max_updates": max_updates,
            "wave_size": wave_size,
        },
        "reservation_usd": manifest["reservation_usd"],
        "hard_cap_usd": GROUPB_STAGE1_HARD_CAP_USD,
        "job_count": len(rows),
        "errors": errors,
        "jobs": rows,
    }


def _read_json(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    return raw if _is_obj_dict(raw) else None


def _int_opt(rec: Mapping[str, object] | None, key: str) -> int | None:
    if rec is None:
        return None
    val = rec.get(key)
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _float_opt(rec: Mapping[str, object] | None, key: str) -> float | None:
    if rec is None:
        return None
    val = rec.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _best_min(a: int | None, b: int | None) -> int | None:
    vals = [v for v in (a, b) if v is not None]
    return min(vals) if vals else None


def _best_max(a: int | None, b: int | None) -> int | None:
    vals = [v for v in (a, b) if v is not None]
    return max(vals) if vals else None


def evaluate_groupb_stage1(
    stage1_dir: Path,
    *,
    expected_device: str | None = "cuda",
    require_production_schedule: bool = True,
) -> dict[str, object]:
    """Evaluate Green / Amber / Red restoration bars on Stage 1 receipts."""
    jobs_dir = stage1_dir / "jobs"
    recs: dict[str, dict[str, object]] = {}
    tech_issues: list[str] = []
    for jid in GROUPB_STAGE1_SCHEDULE:
        rec = _read_json(jobs_dir / f"{jid}.json")
        if rec is None:
            continue
        recs[jid] = rec
        errs = verify_groupb_stage1_receipt_dict(
            rec,
            job_id=jid,
            expected_device=expected_device,
            require_production_schedule=require_production_schedule,
        )
        tech_issues.extend(f"{jid}: {e}" for e in errs)
    bazin_best = _best_max(
        _int_opt(recs.get("b1_bazin_p1"), "key_matched_types_orth"),
        _int_opt(recs.get("b1_bazin_p4"), "key_matched_types_orth"),
    )
    r5488_best = _best_min(
        _int_opt(recs.get("b1_r5488_p1"), "witness_cer_orth_edit_errors"),
        _int_opt(recs.get("b1_r5488_p4"), "witness_cer_orth_edit_errors"),
    )
    r5579_best = _best_min(
        _int_opt(recs.get("b1_r5579_p1"), "witness_cer_orth_edit_errors"),
        _int_opt(recs.get("b1_r5579_p4"), "witness_cer_orth_edit_errors"),
    )
    wave1a_restored = (
        bazin_best is not None
        and bazin_best >= 20
        and r5488_best is not None
        and r5488_best <= 305
        and r5579_best is not None
        and r5579_best <= 707
    )
    ceva_s0 = _int_opt(recs.get("b1_ceva_44_hi_s0"), "key_matched_types_orth")
    ceva_s11 = _int_opt(recs.get("b1_ceva_44_hi_s11"), "key_matched_types_orth")
    ceva_s0_sh = _float_opt(recs.get("b1_ceva_44_hi_s0"), "key_shared_accuracy_orth")
    ceva_s11_sh = _float_opt(recs.get("b1_ceva_44_hi_s11"), "key_shared_accuracy_orth")
    ceva_strong = (
        ceva_s0 is not None
        and ceva_s0 >= 63
        and ceva_s11 is not None
        and ceva_s11 >= 63
    )
    acc_best = _best_max(
        _best_max(
            _int_opt(recs.get("b1_acc_hi_s2"), "key_matched_types_orth"),
            _int_opt(recs.get("b1_acc_hi_s11"), "key_matched_types_orth"),
        ),
        _best_max(
            _int_opt(recs.get("b1_acc_w250"), "key_matched_types_orth"),
            _int_opt(recs.get("b1_acc_n250"), "key_matched_types_orth"),
        ),
    )
    acc_restored = acc_best is not None and acc_best >= 21
    ledger = _read_json(stage1_dir / "spend_ledger.json")
    actual_usd = _float_opt(ledger, "actual_usd")
    unres_usd = _float_opt(ledger, "unresolved_reserved_usd")
    ledger_ok = (
        actual_usd is not None
        and unres_usd is not None
        and unres_usd <= 1e-6
        and actual_usd <= GROUPB_STAGE1_HARD_CAP_USD + 1e-6
    )
    all_15 = len(recs) == len(GROUPB_STAGE1_SCHEDULE) and len(tech_issues) == 0 and ledger_ok
    if not all_15:
        verdict = "INCOMPLETE"
    elif wave1a_restored and ceva_strong and acc_restored:
        verdict = "GREEN"
    elif wave1a_restored and ceva_strong:
        verdict = "AMBER"
    else:
        verdict = "RED"
    return {
        "verdict": verdict,
        "completed_jobs": len(recs),
        "expected_jobs": len(GROUPB_STAGE1_SCHEDULE),
        "technical_issues": tech_issues,
        "ledger_ok": ledger_ok,
        "actual_usd": actual_usd,
        "unresolved_reserved_usd": unres_usd,
        "wave1a_restored": wave1a_restored,
        "ceva_44_both_seeds_ge_63": ceva_strong,
        "acciaiuoli_restored_ge_21": acc_restored,
        "highlights": {
            "bazin_best_matched_of_22": bazin_best,
            "sforza_r5488_best_edits": r5488_best,
            "sforza_r5579_best_edits": r5579_best,
            "ceva_44_hi_s0_matched_of_71": ceva_s0,
            "ceva_44_hi_s0_shared": ceva_s0_sh,
            "ceva_44_hi_s11_matched_of_71": ceva_s11,
            "ceva_44_hi_s11_shared": ceva_s11_sh,
            "acciaiuoli_best_matched_of_65": acc_best,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``pack``, ``preflight``, and ``evaluate``."""
    parser = argparse.ArgumentParser(description="Stage 1 Group B 15-job verification harness")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pack = sub.add_parser("pack", help="Pack all 15 Stage 1 jobs and write manifest JSON")
    p_pack.add_argument("--out", type=Path, required=True)
    p_pre = sub.add_parser("preflight", help="Run $0 local CPU end-to-end preflight on all 15 jobs")
    p_pre.add_argument("--starts", type=int, default=2)
    p_pre.add_argument("--updates", type=int, default=2)
    p_pre.add_argument("--out", type=Path, default=None)
    p_eval = sub.add_parser("evaluate", help="Score Stage 1 receipts (Green / Amber / Red)")
    p_eval.add_argument("--stage1-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "pack":
        out_p, man_p, manifest = write_groupb_stage1_pack(args.out)
        print(json.dumps({"pack": str(out_p), "manifest": str(man_p), **manifest}, indent=2))
        return 0
    if args.cmd == "preflight":
        rep = run_groupb_stage1_preflight(starts=args.starts, max_updates=args.updates)
        txt = json.dumps(rep, indent=2, sort_keys=True)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0 if bool(rep["passed"]) else 1
    rep = evaluate_groupb_stage1(args.stage1_dir)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if rep["verdict"] in ("GREEN", "AMBER") else 1


if __name__ == "__main__":
    raise SystemExit(main())
