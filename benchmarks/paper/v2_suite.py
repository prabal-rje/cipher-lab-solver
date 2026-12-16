"""V2 selective Group A (Lampeter 5-7) & Group B (Italian archives) runner, grader, and CLI.

Enforces the frozen Rounds 1-5 verification prerequisites before executing selective runs:
- Verifies that BOTH V1 CUDA qualification and V2 29-fit synthetic control qualification
  passed cleanly with identical canonical ``policy_hash``.
- Selective Group A (8 paired fits, keys 101 & 102): Lampeter 5 (15% nulls), Lampeter 6
  (K_c=8, K_p=4, 15% nulls), Lampeter 7 (K_c=8, K_p=8, 15% and 45% nulls).
- Selective Group B (6 unsegmented Italian archival ciphers): Ceva, Nunzio 1736,
  Acciaiuoli 1757, Morosini, Francia 32, and Pallotto 1628 using ``italian_tuscan_prose``
  with work-boundary context resets and ``ortho_fold="latin_uv_ij"``.
- Grades strictly through shared control/historical graders (reporting ``None`` / N/A
  whenever a witness key or plaintext is absent) and compares side-by-side against
  exported locked ``v1`` records.

File map:
- Prerequisite verification & bundle packers: ``verify_v1_v2_prerequisites``,
  ``pack_v2_selective_group_a_jobs``, ``pack_v2_selective_group_b_jobs``.
- Execution & grading: ``run_one_v2_group_a_job``, ``run_one_v2_group_b_job``,
  ``build_v1_v2_comparison``.
- CLI: ``main`` (``plan``, ``v1``, ``v2``, ``selective-a``, ``selective-b``, ``compare``).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, TypeGuard

from attrs import evolve as replace

from cipher_methods.fast_gpu.engine import Device
from cipher_methods.fast_gpu.sdk import CipherConfig, solve_cipher

from .controls import ControlDataset, build_planted_lampeter_control
from .extra_inputs import compute_shared_witness_weights
from .hard_controls import (
    build_lampeter6_control,
    build_lampeter7_control,
    compute_directional_metrics,
)
from .historical import (
    HistoricalDataset,
    grade_historical_paths,
    load_acciaiuoli_1757,
    load_ceva_francia346,
    load_francia32_r5613_r5621,
    load_giannone_control_plaintext,
    load_italian_tuscan_prose_bundle,
    load_morosini_r31,
    load_nunzio_1736,
    load_pallotto_1628,
)
from .metrics import freeze_training_code_map, grade_solution_paths, spans_from_paths
from .v2_qualify import (
    GroupAKind,
    GroupBKind,
    V1ModalPayload,
    V2GroupAJob,
    V2GroupBJob,
    V2ModalPayload,
    V2Schedule,
    compute_v2_policy_hash,
    default_v2_config,
    default_v2_regime_policies,
    run_v1_cuda_qualification,
    run_v2_synthetic_qualification,
)

# === Specs and constants ===

SELECTIVE_GROUP_A_SPECS: Final[tuple[tuple[str, GroupAKind, int, str], ...]] = (
    ("v2_l5_n15_k101", "lampeter5_n15", 101, "p_grid_b4_em_k101.json"),
    ("v2_l5_n15_k102", "lampeter5_n15", 102, "p_grid_b4_em_k102.json"),
    ("v2_l6_n15_k101", "lampeter6_n15", 101, "p_hc_l6_em_k101.json"),
    ("v2_l6_n15_k102", "lampeter6_n15", 102, "p_hc_l6_em_k102.json"),
    ("v2_l7_n15_k101", "lampeter7_n15", 101, "p_hc_l7_n15_em_k101.json"),
    ("v2_l7_n15_k102", "lampeter7_n15", 102, "p_hc_l7_n15_em_k102.json"),
    ("v2_l7_n45_k101", "lampeter7_n45", 101, "p_hc_l7_n45_em_k101.json"),
    ("v2_l7_n45_k102", "lampeter7_n45", 102, "p_hc_l7_n45_em_k102.json"),
)

SELECTIVE_GROUP_B_SPECS: Final[tuple[tuple[str, GroupBKind, str], ...]] = (
    ("v2_histb_ceva", "ceva", "p_histb_ceva_em.json"),
    ("v2_histb_nunzio_1736", "nunzio_1736", "p_histb_nunzio_1736_em.json"),
    ("v2_histb_acciaiuoli_1757", "acciaiuoli_1757", "p_histb_acciaiuoli_1757_em.json"),
    ("v2_histb_morosini", "morosini", "p_histb_morosini_em.json"),
    ("v2_histb_francia32", "francia32", "p_histb_francia32_em.json"),
    ("v2_histb_pallotto_1628", "pallotto_1628", "p_histb_pallotto_1628_em.json"),
)


def _is_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


# === Prerequisite verification ===


def verify_v1_v2_prerequisites(verify_dir: Path, expected_policy_hash: str) -> None:
    """Refuse selective runs unless V1 and V2 both passed with matching ``policy_hash``."""
    v1_path = verify_dir / "v1_qualification.json"
    v2_path = verify_dir / "v2_qualification.json"
    if not v1_path.is_file():
        raise RuntimeError(f"Missing V1 qualification receipt: {v1_path}")
    if not v2_path.is_file():
        raise RuntimeError(f"Missing V2 qualification receipt: {v2_path}")
    v1_raw: object = json.loads(v1_path.read_text(encoding="utf-8"))
    v2_raw: object = json.loads(v2_path.read_text(encoding="utf-8"))
    if not _is_obj_dict(v1_raw) or not _is_obj_dict(v2_raw):
        raise RuntimeError("Invalid V1 or V2 qualification JSON structure")
    if not bool(v1_raw.get("passed")):
        raise RuntimeError("V1 CUDA qualification FAILED; selective runs remain closed")
    if not bool(v2_raw.get("passed")):
        raise RuntimeError("V2 synthetic qualification FAILED; selective runs remain closed")
    v1_hash = str(v1_raw.get("policy_hash", ""))
    manifest = v2_raw.get("manifest")
    v2_hash = str(manifest.get("policy_hash", "")) if _is_obj_dict(manifest) else ""
    if v1_hash != expected_policy_hash or v2_hash != expected_policy_hash:
        raise RuntimeError(
            f"Policy hash mismatch: expected {expected_policy_hash[:12]}, "
            f"V1={v1_hash[:12]}, V2={v2_hash[:12]}"
        )


# === Dataset loaders and packers ===


def _build_group_a_dataset(kind: GroupAKind, key_seed: int) -> ControlDataset:
    if kind == "lampeter5_n15":
        return build_planted_lampeter_control(key_seed=key_seed, null_rate=0.15)
    if kind == "lampeter6_n15":
        return build_lampeter6_control(key_seed=key_seed, null_rate=0.15)
    if kind == "lampeter7_n15":
        return build_lampeter7_control(key_seed=key_seed, null_rate=0.15)
    return build_lampeter7_control(key_seed=key_seed, null_rate=0.45)


def _load_group_b_dataset(kind: GroupBKind) -> HistoricalDataset:
    if kind == "ceva":
        return load_ceva_francia346()
    if kind == "nunzio_1736":
        return load_nunzio_1736()
    if kind == "acciaiuoli_1757":
        return load_acciaiuoli_1757()
    if kind == "morosini":
        return load_morosini_r31(require_meister40=True)
    if kind == "francia32":
        return load_francia32_r5613_r5621()
    return load_pallotto_1628()


def pack_v2_selective_group_a_jobs(
    base_cfg: CipherConfig,
    policy_hash: str,
    *,
    starts: int,
    max_updates: int,
    wave_size: int = 16,
) -> list[tuple[str, bytes]]:
    """Build and gzip-pack all 8 paired selective Group A Lampeter jobs."""
    packed: list[tuple[str, bytes]] = []
    for job_id, kind, key_seed, v1_file in SELECTIVE_GROUP_A_SPECS:
        ds = _build_group_a_dataset(kind, key_seed)
        max_len = max(
            (len(p) for p in (*ds.train_passages, *ds.val_passages, *ds.test_passages)),
            default=1000,
        )
        cfg = replace(
            base_cfg,
            boundaries="hidden",
            max_code_length=ds.max_code_length,
            max_unit_length=ds.max_unit_length,
            ortho_fold="none",
            starts=starts,
            max_updates=max_updates,
            wave_size=wave_size,
            passage_chunk_len=max(base_cfg.passage_chunk_len, max_len + 16),
            seed=key_seed,
        )
        job = V2GroupAJob(
            job_id=job_id,
            kind=kind,
            key_seed=key_seed,
            v1_job_file=v1_file,
            dataset=ds,
            config=cfg,
            policy_hash=policy_hash,
        )
        packed.append((job_id, gzip.compress(pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL))))
    return packed


def pack_v2_selective_group_b_jobs(
    base_cfg: CipherConfig,
    policy_hash: str,
    *,
    starts: int,
    max_updates: int,
    wave_size: int = 16,
) -> list[tuple[str, bytes]]:
    """Build and gzip-pack all 6 unsegmented Group B Italian archival jobs."""
    bundle = load_italian_tuscan_prose_bundle(max_words=100_000)
    packed: list[tuple[str, bytes]] = []
    for idx, (job_id, kind, v1_file) in enumerate(SELECTIVE_GROUP_B_SPECS):
        ds = _load_group_b_dataset(kind)
        shared_w = (
            dict(ds.witness_shared_code_weights)
            if ds.witness_shared_code_weights
            else dict(compute_shared_witness_weights(ds))
        )
        sec_w = {
            name: dict(compute_shared_witness_weights(replace(ds, witness_key=s_key)))
            for name, s_key in ds.secondary_witness_keys.items()
            if s_key
        }
        max_len = max(
            (len(p) for p in (*ds.train_passages, *ds.val_passages, *ds.eval_passages)),
            default=1000,
        )
        chunk_lim = (
            1000 if kind == "pallotto_1628" else max(base_cfg.passage_chunk_len, max_len + 16)
        )
        cfg = replace(
            base_cfg,
            boundaries="hidden",
            max_code_length=ds.max_code_length,
            max_unit_length=ds.max_unit_length,
            ortho_fold="latin_uv_ij",
            starts=starts,
            max_updates=max_updates,
            wave_size=wave_size,
            passage_chunk_len=chunk_lim,
            seed=base_cfg.seed + idx,
        )
        job = V2GroupBJob(
            job_id=job_id,
            kind=kind,
            v1_job_file=v1_file,
            dataset=ds,
            reference_words=bundle.words,
            reference_works=bundle.work_word_lists,
            prose_input_hash=bundle.input_hash,
            shared_code_weights=shared_w,
            secondary_shared_weights=sec_w,
            config=cfg,
            policy_hash=policy_hash,
        )
        packed.append((job_id, gzip.compress(pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL))))
    return packed


# === Job execution & grading ===


def _sanitize_paths_for_shared_grader(
    paths: Sequence[Sequence[tuple[str, str]]],
    *,
    fold_space_mark_to_null: bool,
) -> tuple[tuple[tuple[str, str], ...], ...]:
    """Map escape '#' -> '?' (unread error) and optionally fold word mark '_' -> ''."""
    out: list[tuple[tuple[str, str], ...]] = []
    for path in paths:
        row: list[tuple[str, str]] = []
        for code, rd in path:
            if rd == "#":
                row.append((code, "?"))
            elif fold_space_mark_to_null and rd == "_":
                row.append((code, ""))
            else:
                row.append((code, rd))
        out.append(tuple(row))
    return tuple(out)


def run_one_v2_group_a_job(bundle_gz: bytes, *, device: Device = "cuda") -> dict[str, object]:
    """Unpack and execute one selective Group A Lampeter job with shared exact grading."""
    raw: object = pickle.loads(gzip.decompress(bundle_gz))
    assert isinstance(raw, V2GroupAJob)
    ds = raw.dataset
    from .baselines import _chunk_train_passages  # pyright: ignore[reportPrivateUsage]

    train_p = _chunk_train_passages(ds.train_passages, ds.boundaries, 1000)
    cfg = replace(raw.config, device=device)
    sol = solve_cipher(
        train_p,
        ds.reference_words,
        val_ciphertext=ds.val_passages,
        eval_ciphertext=ds.test_passages,
        config=cfg,
        decode_train=True,
    )
    eval_paths = _sanitize_paths_for_shared_grader(sol.paths, fold_space_mark_to_null=False)
    train_paths = _sanitize_paths_for_shared_grader(sol.train_paths, fold_space_mark_to_null=False)
    pred_spans = spans_from_paths(eval_paths, boundaries="hidden")
    fmap = freeze_training_code_map(train_paths)
    grade = grade_solution_paths(
        ds.test_gold,
        pred_spans,
        doc_lengths=ds.test_doc_lengths,
        frozen_train_map=fmap,
    )
    dir_m = compute_directional_metrics(ds.test_gold, pred_spans)
    bp = sol.wall2_params
    escaped_toks = sum(1 for p in sol.paths for _, r in p if r == "#")
    marked_toks = sum(1 for p in sol.paths for _, r in p if r == "_")
    return {
        "job_id": raw.job_id,
        "group": "selective_group_a",
        "kind": raw.kind,
        "key_seed": raw.key_seed,
        "v1_job_file": raw.v1_job_file,
        "policy_hash": raw.policy_hash,
        "inventory_hash": sol.inventory_hash,
        "num_units": len(sol.units),
        "num_codes": len(sol.codes),
        "starts": cfg.starts,
        "max_updates": cfg.max_updates,
        "exact_accuracy": _round_opt(grade.occurrence.exact_accuracy),
        "nonempty_accuracy": _round_opt(grade.occurrence.nonempty_accuracy),
        "null_accuracy": _round_opt(grade.occurrence.null_accuracy),
        "null_precision": _round_opt(grade.occurrence.null_precision),
        "null_recall": _round_opt(grade.occurrence.null_recall),
        "boundary_f1": _round_opt(grade.boundary.f1),
        "cer": _round_opt(grade.cer.cer),
        "key_type_accuracy": _round_opt(grade.key.type_accuracy),
        "key_token_accuracy": _round_opt(grade.key.token_weighted_accuracy),
        "dir_8_to_1": _round_opt(dir_m.dir_8_to_1),
        "dir_1_to_8": _round_opt(dir_m.dir_1_to_8),
        "dir_8_to_8": _round_opt(dir_m.dir_8_to_8),
        "val_bits_per_glyph": _round_opt(sol.val_bits_per_glyph, 5),
        "val_atomic_floor_bpg": _round_opt(sol.val_atomic_floor_bpg, 5),
        "learned_p_mark": None if bp is None else round(float(bp.p_mark), 4),
        "learned_rho_escape": None if bp is None else round(float(bp.rho_escape), 4),
        "learned_rho_null_mid": None if bp is None else round(float(bp.rho_null_mid), 4),
        "learned_rho_null_space": None if bp is None else round(float(bp.rho_null_space), 4),
        "eval_escape_tokens": escaped_toks,
        "eval_mark_tokens": marked_toks,
        "best_start_status": sol.summaries[sol.best_start].status,
        "wall_seconds": round(sol.wall_seconds, 3),
        "fit_wall_seconds": round(sol.fit_wall_seconds, 3),
    }


def run_one_v2_group_b_job(bundle_gz: bytes, *, device: Device = "cuda") -> dict[str, object]:
    """Unpack and execute one selective Group B Italian archival job with shared grading."""
    raw: object = pickle.loads(gzip.decompress(bundle_gz))
    assert isinstance(raw, V2GroupBJob)
    ds = raw.dataset
    train_p = ds.train_passages
    if raw.kind == "pallotto_1628":
        from .baselines import _chunk_train_passages  # pyright: ignore[reportPrivateUsage]

        train_p = _chunk_train_passages(ds.train_passages, ds.boundaries, 1000)
    cfg = replace(raw.config, device=device)
    sol = solve_cipher(
        train_p,
        raw.reference_words,
        val_ciphertext=ds.val_passages,
        eval_ciphertext=ds.eval_passages,
        config=cfg,
        decode_train=True,
        reference_works=raw.reference_works,
    )
    # Historical witness keys treat word dividers as '' and plaintexts are spaceless;
    # keep '#' as '?' (unread error) and fold '_' -> '' for witness parity while logging raw counts.
    tr_san = _sanitize_paths_for_shared_grader(sol.train_paths, fold_space_mark_to_null=True)
    ev_san = _sanitize_paths_for_shared_grader(sol.paths, fold_space_mark_to_null=True)
    va_san = _sanitize_paths_for_shared_grader(sol.val_paths, fold_space_mark_to_null=True)
    pgrade = grade_historical_paths(
        ds,
        tr_san,
        ev_san,
        val_paths=va_san,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        shared_code_weights=raw.shared_code_weights or None,
        secondary_shared_weights=raw.secondary_shared_weights or None,
    )
    kg = pgrade.key_grade
    bp = sol.wall2_params
    escaped_toks = sum(1 for p in sol.paths for _, r in p if r == "#")
    marked_toks = sum(1 for p in sol.paths for _, r in p if r == "_")
    total_eval_toks = sum(len(p) for p in sol.paths)
    return {
        "job_id": raw.job_id,
        "group": "selective_group_b",
        "kind": raw.kind,
        "dataset_name": ds.name,
        "v1_job_file": raw.v1_job_file,
        "reference_selector": "italian_tuscan_prose",
        "reference_differs_from_v1_verse_prefix": True,
        "prose_input_hash": raw.prose_input_hash,
        "policy_hash": raw.policy_hash,
        "inventory_hash": sol.inventory_hash,
        "num_units": len(sol.units),
        "num_codes": len(sol.codes),
        "starts": cfg.starts,
        "max_updates": cfg.max_updates,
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
        "key_representable_reading_types": None if kg is None else kg.representable_reading_types,
        "witness_cer_orth": _round_opt(pgrade.witness_cer_orth),
        "witness_char_accuracy_orth": (
            None
            if pgrade.witness_cer_orth is None
            else _round_opt(max(0.0, 1.0 - pgrade.witness_cer_orth))
        ),
        "val_bits_per_glyph": _round_opt(sol.val_bits_per_glyph, 5),
        "val_atomic_floor_bpg": _round_opt(sol.val_atomic_floor_bpg, 5),
        "beats_atomic_floor": (
            sol.val_bits_per_glyph is not None
            and sol.val_atomic_floor_bpg is not None
            and sol.val_bits_per_glyph < sol.val_atomic_floor_bpg
        ),
        "learned_p_mark": None if bp is None else round(float(bp.p_mark), 4),
        "learned_rho_escape": None if bp is None else round(float(bp.rho_escape), 4),
        "learned_rho_null_mid": None if bp is None else round(float(bp.rho_null_mid), 4),
        "learned_rho_null_space": None if bp is None else round(float(bp.rho_null_space), 4),
        "eval_escape_share": round(float(escaped_toks) / float(max(1, total_eval_toks)), 4),
        "eval_mark_share": round(float(marked_toks) / float(max(1, total_eval_toks)), 4),
        "best_start_status": sol.summaries[sol.best_start].status,
        "wall_seconds": round(sol.wall_seconds, 3),
        "fit_wall_seconds": round(sol.fit_wall_seconds, 3),
    }


# === Side-by-side comparison against locked v1 exports ===


def _read_json_dict(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    return raw if _is_obj_dict(raw) else None


def _extract_v1_metrics(v1_rec: Mapping[str, object] | None) -> dict[str, object]:
    if v1_rec is None:
        return {"v1_present": False}
    metrics = v1_rec.get("metrics")
    src = metrics if _is_obj_dict(metrics) else v1_rec
    return {
        "v1_present": True,
        "v1_nonempty_accuracy": src.get("nonempty_accuracy", src.get("exact_nonnull")),
        "v1_exact_accuracy": src.get("exact_accuracy", src.get("exact_occ", src.get("exact_all"))),
        "v1_boundary_f1": src.get("boundary_f1"),
        "v1_cer": src.get("cer"),
        "v1_key_type_orth": src.get("key_type_orth", src.get("key_type_accuracy_orth")),
        "v1_key_shared_tok_orth": src.get(
            "key_shared_tok_orth", src.get("key_shared_accuracy_orth")
        ),
        "v1_witness_cer_orth": src.get("witness_cer_orth"),
    }


def build_v1_v2_comparison(
    v2_jobs_dir: Path,
    v1_jobs_dir: Path,
) -> dict[str, object]:
    """Compare completed v2 selective Group A and Group B records against locked v1 records."""
    rows_a: list[dict[str, object]] = []
    for job_id, kind, key_seed, v1_file in SELECTIVE_GROUP_A_SPECS:
        v2_rec = _read_json_dict(v2_jobs_dir / f"{job_id}.json")
        v1_rec = _read_json_dict(v1_jobs_dir / v1_file)
        rows_a.append(
            {
                "job_id": job_id,
                "kind": kind,
                "key_seed": key_seed,
                "v2_present": v2_rec is not None,
                "v2_nonempty_accuracy": None if v2_rec is None else v2_rec.get("nonempty_accuracy"),
                "v2_exact_accuracy": None if v2_rec is None else v2_rec.get("exact_accuracy"),
                "v2_boundary_f1": None if v2_rec is None else v2_rec.get("boundary_f1"),
                "v2_dir_8_to_1": None if v2_rec is None else v2_rec.get("dir_8_to_1"),
                "v2_dir_1_to_8": None if v2_rec is None else v2_rec.get("dir_1_to_8"),
                "v2_dir_8_to_8": None if v2_rec is None else v2_rec.get("dir_8_to_8"),
                **_extract_v1_metrics(v1_rec),
            }
        )
    rows_b: list[dict[str, object]] = []
    for job_id, kind, v1_file in SELECTIVE_GROUP_B_SPECS:
        v2_rec = _read_json_dict(v2_jobs_dir / f"{job_id}.json")
        v1_rec = _read_json_dict(v1_jobs_dir / v1_file)
        rows_b.append(
            {
                "job_id": job_id,
                "kind": kind,
                "reference_note": "v2 uses italian_tuscan_prose vs v1 italian_tuscan verse prefix",
                "v2_present": v2_rec is not None,
                "v2_key_type_orth": (
                    None if v2_rec is None else v2_rec.get("key_type_accuracy_orth")
                ),
                "v2_key_shared_orth": (
                    None if v2_rec is None else v2_rec.get("key_shared_accuracy_orth")
                ),
                "v2_witness_cer_orth": None if v2_rec is None else v2_rec.get("witness_cer_orth"),
                "v2_beats_floor": None if v2_rec is None else v2_rec.get("beats_atomic_floor"),
                "v2_learned_p_mark": None if v2_rec is None else v2_rec.get("learned_p_mark"),
                "v2_learned_rho_escape": (
                    None if v2_rec is None else v2_rec.get("learned_rho_escape")
                ),
                **_extract_v1_metrics(v1_rec),
            }
        )
    return {"group_a": rows_a, "group_b": rows_b}


# === CPU-only plan CLI ===


def build_plan_summary(base_cfg: CipherConfig) -> dict[str, object]:
    """Compute resolved jobs, canonical hashes, and gross budget ceilings without GPU calls."""
    policies = default_v2_regime_policies()
    p_hash = compute_v2_policy_hash(base_cfg, policies)
    prose_bundle = load_italian_tuscan_prose_bundle(max_words=100_000)
    _, giannone_words, giannone_hash = load_giannone_control_plaintext()
    from cipher_methods.fast_gpu.char_trie import (
        build_v2_reading_inventory,
        reading_inventory_hash,
    )

    it_inv = build_v2_reading_inventory(
        prose_bundle.words, max_unit_length=4, ortho_fold="latin_uv_ij", boundary_marks="optional"
    )
    return {
        "policy_hash": p_hash,
        "italian_prose_input_hash": prose_bundle.input_hash,
        "italian_prose_works": len(prose_bundle.source_names),
        "italian_prose_words": len(prose_bundle.words),
        "italian_v2_inventory_size": len(it_inv) + 1,
        "italian_v2_inventory_hash": reading_inventory_hash((*it_inv, "")),
        "giannone_control_words": len(giannone_words),
        "giannone_control_hash": giannone_hash,
        "budgets_gross_usd": {
            "v1_cuda_qualification": 0.50,
            "v2_29fit_qualification": 4.00,
            "verify_reserve": 0.50,
            "verify_total_cap": 5.00,
            "selective_group_a_8fits": 5.00,
            "selective_group_b_6fits": 9.00,
            "selective_reserve": 1.00,
            "selective_total_cap": 15.00,
        },
        "selective_group_a_jobs": [s[0] for s in SELECTIVE_GROUP_A_SPECS],
        "selective_group_b_jobs": [s[0] for s in SELECTIVE_GROUP_B_SPECS],
    }


def _cmd_pack(args: argparse.Namespace, base_cfg: CipherConfig) -> int:
    p_hash = compute_v2_policy_hash(base_cfg)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if args.cmd == "pack-v1":
        prose = load_italian_tuscan_prose_bundle(max_words=100_000)
        _, g_words, _ = load_giannone_control_plaintext()
        blob = gzip.compress(
            pickle.dumps(
                V1ModalPayload(
                    prose_works=prose.work_word_lists,
                    giannone_words=g_words,
                    policy_hash=p_hash,
                ),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )
        out_p.write_bytes(blob)
        print(json.dumps({"pack": str(out_p), "bytes": len(blob), "policy_hash": p_hash}))
        return 0
    if args.cmd == "pack-v2":
        prose = load_italian_tuscan_prose_bundle(max_words=100_000)
        _, g_words, g_hash = load_giannone_control_plaintext()
        sched = V2Schedule(
            tiny_starts=int(args.tiny_starts),
            tiny_updates=int(args.tiny_updates),
            papal_starts=int(args.papal_starts),
            papal_updates=int(args.papal_updates),
            shuffle_starts=int(args.shuffle_starts),
            shuffle_updates=int(args.shuffle_updates),
            wave_size=int(args.wave_size),
        )
        blob = gzip.compress(
            pickle.dumps(
                V2ModalPayload(
                    prose_works=prose.work_word_lists,
                    giannone_words=g_words,
                    policy_hash=p_hash,
                    prose_input_hash=prose.input_hash,
                    giannone_hash=g_hash,
                    schedule=sched,
                ),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )
        out_p.write_bytes(blob)
        print(json.dumps({"pack": str(out_p), "bytes": len(blob), "policy_hash": p_hash}))
        return 0
    verify_v1_v2_prerequisites(Path(args.verify_dir), p_hash)
    if args.cmd == "pack-selective-a":
        items = pack_v2_selective_group_a_jobs(
            base_cfg,
            p_hash,
            starts=int(args.starts),
            max_updates=int(args.updates),
            wave_size=int(args.wave_size),
        )
    else:
        items = pack_v2_selective_group_b_jobs(
            base_cfg,
            p_hash,
            starts=int(args.starts),
            max_updates=int(args.updates),
            wave_size=int(args.wave_size),
        )
    out_p.write_bytes(pickle.dumps(items, protocol=pickle.HIGHEST_PROTOCOL))
    print(
        json.dumps(
            {
                "pack": str(out_p),
                "jobs": [jid for jid, _ in items],
                "policy_hash": p_hash,
            }
        )
    )
    return 0


def _build_suite_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.paper.v2_suite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="Print resolved v2 jobs, hashes, and gross budget ceilings")
    p_v1 = sub.add_parser("v1-local", help="Run V1 qualification locally")
    p_v1.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_v1.add_argument("--out", type=Path, required=True)
    p_v2 = sub.add_parser("v2-local", help="Run V2 29-fit qualification locally")
    p_v2.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_v2.add_argument("--out", type=Path, required=True)
    p_pk1 = sub.add_parser("pack-v1", help="Pack V1 gzipped payload for Modal H100")
    p_pk1.add_argument("--out", type=Path, required=True)
    p_pk2 = sub.add_parser("pack-v2", help="Pack V2 29-fit gzipped payload for Modal H100")
    p_pk2.add_argument("--out", type=Path, required=True)
    p_pk2.add_argument("--tiny-starts", type=int, default=8)
    p_pk2.add_argument("--tiny-updates", type=int, default=40)
    p_pk2.add_argument("--papal-starts", type=int, default=8)
    p_pk2.add_argument("--papal-updates", type=int, default=35)
    p_pk2.add_argument("--shuffle-starts", type=int, default=8)
    p_pk2.add_argument("--shuffle-updates", type=int, default=35)
    p_pk2.add_argument("--wave-size", type=int, default=16)
    for name in ("pack-selective-a", "pack-selective-b"):
        p_s = sub.add_parser(name, help=f"Pack {name} jobs after verifying V1 & V2 receipts")
        p_s.add_argument("--verify-dir", type=Path, required=True)
        p_s.add_argument("--out", type=Path, required=True)
        p_s.add_argument("--starts", type=int, default=32)
        p_s.add_argument("--updates", type=int, default=80)
        p_s.add_argument("--wave-size", type=int, default=16)
    p_cmp = sub.add_parser("compare", help="Compare completed v2 records against locked v1")
    p_cmp.add_argument("--v2-dir", type=Path, required=True)
    p_cmp.add_argument("--v1-dir", type=Path, required=True)
    p_cmp.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for inspecting plans, packing Modal payloads, or running local checks."""
    args = _build_suite_parser().parse_args(argv)
    base_cfg = default_v2_config()
    if args.cmd == "plan":
        print(json.dumps(build_plan_summary(base_cfg), indent=2, sort_keys=True, allow_nan=False))
        return 0
    if args.cmd in ("pack-v1", "pack-v2", "pack-selective-a", "pack-selective-b"):
        return _cmd_pack(args, base_cfg)
    if args.cmd == "v1-local":
        prose = load_italian_tuscan_prose_bundle(max_words=100_000)
        _, g_words, _ = load_giannone_control_plaintext()
        dev: Device = "cuda" if str(args.device) == "cuda" else "cpu"
        res = run_v1_cuda_qualification(
            prose.work_word_lists, g_words, policy_hash=compute_v2_policy_hash(base_cfg), device=dev
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0 if bool(res["passed"]) else 1
    if args.cmd == "v2-local":
        prose = load_italian_tuscan_prose_bundle(max_words=100_000)
        _, g_words, g_hash = load_giannone_control_plaintext()
        dev = "cuda" if str(args.device) == "cuda" else "cpu"
        res = run_v2_synthetic_qualification(
            prose.work_word_lists,
            g_words,
            policy_hash=compute_v2_policy_hash(base_cfg),
            prose_input_hash=prose.input_hash,
            giannone_hash=g_hash,
            schedule=V2Schedule(),
            device=dev,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0 if bool(res["passed"]) else 1
    cmp_res = build_v1_v2_comparison(Path(args.v2_dir), Path(args.v1_dir))
    txt = json.dumps(cmp_res, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out is not None:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
