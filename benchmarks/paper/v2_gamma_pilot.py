"""Staged 16-job Gamma-Lean v2 pilot packer, executor, preflight, and Go/No-Go evaluator.

Implements the Round 3 diagnostic pilot (16 jobs inside the 152-job Gamma-Lean core,
central estimate $5.99, single-attempt H100 reservation $11.9552, hard cap $12.00) on
ordinary Wall 2 EM with prespecified reserved-OOV evaluation (eta=1e-6, eps=1e-6).

File map:
- Packing & manifest generation: ``pack_gamma_pilot_jobs``, ``write_gamma_pilot_pack``.
- Worker execution & grading: ``run_one_gamma_pilot_job``.
- Local preflight & criteria scoring: ``run_gamma_pilot_preflight``,
  ``evaluate_gamma_pilot_criteria``, ``main``.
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
from typing import Final, TypeGuard

from attrs import evolve as replace

from cipher_methods.fast_gpu.char_trie import DEFAULT_CHAR_CONTEXTS
from cipher_methods.fast_gpu.engine import Device
from cipher_methods.fast_gpu.ngram import BoundaryMode
from cipher_methods.fast_gpu.sdk import (
    RESERVED_OOV_PROB,
    CipherConfig,
    CipherSolution,
    solve_cipher,
)

from ._v2_gamma_records import (
    GAMMA_PILOT_EXPECTED_OOV as GAMMA_PILOT_EXPECTED_OOV,
)
from ._v2_gamma_records import (
    GAMMA_PILOT_HARD_CAP_USD as GAMMA_PILOT_HARD_CAP_USD,
)
from ._v2_gamma_records import (
    GAMMA_PILOT_JOB_IDS as GAMMA_PILOT_JOB_IDS,
)
from ._v2_gamma_records import (
    GAMMA_PILOT_PACK_SCHEMA as GAMMA_PILOT_PACK_SCHEMA,
)
from ._v2_gamma_records import (
    GAMMA_PILOT_PREFLIGHT_SCHEMA as GAMMA_PILOT_PREFLIGHT_SCHEMA,
)
from ._v2_gamma_records import (
    GAMMA_PILOT_SPECS as GAMMA_PILOT_SPECS,
)
from ._v2_gamma_records import (
    GAMMA_PILOT_TIMEOUTS as GAMMA_PILOT_TIMEOUTS,
)
from ._v2_gamma_records import (
    GAMMA_PILOT_VAL_SMOOTHING as GAMMA_PILOT_VAL_SMOOTHING,
)
from ._v2_gamma_records import (
    H100_USD_PER_SEC as H100_USD_PER_SEC,
)
from ._v2_gamma_records import (
    OVERHEAD_RESERVE_S as OVERHEAD_RESERVE_S,
)
from ._v2_gamma_records import (
    GammaPilotSpec as GammaPilotSpec,
)
from ._v2_gamma_records import (
    V2GammaPilotJob as V2GammaPilotJob,
)
from ._v2_gamma_records import (
    compute_gamma_pilot_reservation_usd as compute_gamma_pilot_reservation_usd,
)
from ._v2_gamma_verify import verify_gamma_pilot_receipt_dict
from ._v2_provenance import (
    compute_source_tree_sha256,
    file_sha256,
    read_git_revision,
    sanitize_json_value,
)
from .baselines import _chunk_train_passages, segment_passages  # pyright: ignore[reportPrivateUsage]
from .extra_inputs import compute_shared_witness_weights, load_english_modern_100k
from .hard_controls import fit_unigram_for_policy
from .historical import (
    HistoricalDataset,
    grade_historical_paths,
    load_bazin_1573,
    load_borg,
    load_copiale,
    load_francia32_r5613_r5621,
    load_historical_reference,
    load_italian_tuscan_prose_bundle,
    load_sforza_record,
    load_zodiac_408,
)
from .job_dispatch import DatasetStore
from .metrics import freeze_training_code_map, grade_solution_paths, spans_from_paths
from .paper_plan import build_paper_plan
from .v2_qualify import compute_v2_policy_hash, default_v2_config

# Already-measured frozen-v2 H100 ordinary-EM worker times (v2-selective-h100 spend_ledger.json).
_MEASURED_HIDDEN_ARCHIVE_WORKER_S: Final[Mapping[str, float]] = {
    "ceva": 391.565,
    "nunzio_1736": 375.389,
    "acciaiuoli_1757": 388.571,
    "morosini": 103.882,
    "francia32": 188.051,
    "pallotto_1628": 837.180,
}


def _is_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _is_obj_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


# === Dataset loading, segmentation, and bundle packing ===


def _build_pilot_config(
    spec: GammaPilotSpec,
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
        code_oov_policy="reserved" if spec.boundaries == "codes" else "legacy",
        val_smoothing=GAMMA_PILOT_VAL_SMOOTHING if spec.boundaries == "codes" else 0.0,
        char_contexts=DEFAULT_CHAR_CONTEXTS,
        passage_chunk_len=passage_chunk_len,
    )


def _load_historical_for_pilot(regime: str) -> HistoricalDataset:
    match regime:
        case "sforza_r5488":
            return load_sforza_record("R5488")
        case "sforza_r5579":
            return load_sforza_record("R5579")
        case "zodiac_408":
            return load_zodiac_408()
        case "bazin":
            return load_bazin_1573()
        case "borg":
            return load_borg()
        case "copiale":
            return load_copiale()
        case "francia32":
            return load_francia32_r5613_r5621()
        case _:
            raise ValueError(f"Unsupported pilot historical regime: {regime!r}")


def _load_reference_for_pilot(
    selector: str,
) -> tuple[tuple[str, ...], tuple[tuple[str, ...], ...] | None, str]:
    if selector == "italian_tuscan_prose":
        bundle = load_italian_tuscan_prose_bundle(max_words=100_000)
        return bundle.words, bundle.work_word_lists, bundle.input_hash
    if selector == "english_modern_100k":
        words = load_english_modern_100k(max_words=100_000)
    elif selector == "french_historical_100k":
        words = load_historical_reference("french_historical", max_words=100_000)
    elif selector == "latin_library_100k":
        words = load_historical_reference("latin_library", max_words=100_000)
    elif selector == "german_germanc_100k":
        words = load_historical_reference("german_germanc", max_words=100_000)
    else:
        raise ValueError(f"Unsupported historical pilot reference selector: {selector!r}")
    ref_hash = hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()
    return words, None, ref_hash


def _max_passage_span(passages: Sequence[str], boundaries: BoundaryMode) -> int:
    if boundaries == "codes":
        return max((len(p.split()) for p in passages), default=1000)
    return max((len(p) for p in passages), default=1000)


def _max_token_length(passages: Sequence[str]) -> int:
    return max((len(tok) for p in passages for tok in p.split()), default=1)


def _build_group_a_pilot_job(
    spec: GammaPilotSpec,
    store: DatasetStore,
    v1_jobs: Mapping[str, object],
    *,
    source_tree_sha256: str,
    git_head: str,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> V2GammaPilotJob:
    from .suite import RunJobSpec

    v1_spec = v1_jobs[spec.v1_run_id]
    assert isinstance(v1_spec, RunJobSpec)
    ds = store.control_for_job(v1_spec)
    if len(ds.reference_words) != 100_000:
        raise RuntimeError(f"{spec.job_id}: expected 100k ref words, got {len(ds.reference_words)}")
    offsets: tuple[tuple[tuple[int, int], ...], ...] | None = None
    raw_test: tuple[str, ...] | None = None
    seg_vocab: int | None = None
    seg_sec: float | None = None
    eff_kc = spec.max_code_length
    if spec.arm == "sp_unigram_mdl":
        raw_test = tuple(ds.test_passages)
        seg, _ = fit_unigram_for_policy(ds.train_passages, policy="mdl", max_width=4)
        tr_sp, _ = segment_passages(ds.train_passages, seg)
        va_sp, _ = segment_passages(ds.val_passages, seg)
        te_sp, te_offsets = segment_passages(ds.test_passages, seg)
        eff_kc = max(spec.max_code_length, _max_token_length((*tr_sp, *va_sp, *te_sp)))
        ds = replace(
            ds,
            boundaries="codes",
            max_code_length=eff_kc,
            max_unit_length=spec.max_unit_length,
            train_passages=tr_sp,
            val_passages=va_sp,
            test_passages=te_sp,
        )
        offsets = te_offsets
        seg_vocab = seg.vocab_size
        seg_sec = seg.train_seconds
    elif spec.boundaries == "codes":
        eff_kc = max(
            spec.max_code_length,
            _max_token_length((*ds.train_passages, *ds.val_passages, *ds.test_passages)),
        )
    max_span = _max_passage_span(
        (*ds.train_passages, *ds.val_passages, *ds.test_passages), spec.boundaries
    )
    cfg = _build_pilot_config(
        spec,
        max_code_len=eff_kc,
        passage_chunk_len=max(1000, max_span + 16),
        starts_override=starts_override,
        max_updates_override=max_updates_override,
        wave_size_override=wave_size_override,
    )
    ref_hash = hashlib.sha256(" ".join(ds.reference_words).encode("utf-8")).hexdigest()
    return V2GammaPilotJob(
        spec=spec,
        control_dataset=ds,
        historical_dataset=None,
        reference_words=ds.reference_words,
        reference_works=None,
        reference_hash=ref_hash,
        test_token_offsets=offsets,
        raw_test_passages=raw_test,
        shared_code_weights={},
        secondary_shared_weights={},
        config=cfg,
        policy_hash=compute_v2_policy_hash(cfg),
        source_tree_sha256=source_tree_sha256,
        git_head=git_head,
        segmenter_vocab_size=seg_vocab,
        segmenter_train_seconds=seg_sec,
    )


def _build_group_b_pilot_job(
    spec: GammaPilotSpec,
    ref_cache: dict[str, tuple[tuple[str, ...], tuple[tuple[str, ...], ...] | None, str]],
    *,
    source_tree_sha256: str,
    git_head: str,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> V2GammaPilotJob:
    raw_ds = _load_historical_for_pilot(spec.regime)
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
    raw_eval: tuple[str, ...] | None = None
    seg_vocab: int | None = None
    seg_sec: float | None = None
    ds = replace(raw_ds, source_paths=())
    if spec.arm == "sp_unigram_mdl":
        raw_eval = tuple(ds.eval_passages)
        seg, _ = fit_unigram_for_policy(ds.train_passages, policy="mdl", max_width=4)
        tr_sp, _ = segment_passages(ds.train_passages, seg)
        va_sp, _ = segment_passages(ds.val_passages, seg)
        ev_sp, _ = segment_passages(ds.eval_passages, seg)
        ds = replace(
            ds,
            boundaries="codes",
            train_passages=tr_sp,
            val_passages=va_sp,
            eval_passages=ev_sp,
        )
        seg_vocab = seg.vocab_size
        seg_sec = seg.train_seconds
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
        ref_cache[spec.reference_selector] = _load_reference_for_pilot(spec.reference_selector)
    ref_words, ref_works, ref_hash = ref_cache[spec.reference_selector]
    if len(ref_words) != 100_000:
        raise RuntimeError(f"{spec.job_id}: expected 100k ref words, got {len(ref_words)}")
    max_span = _max_passage_span(
        (*ds.train_passages, *ds.val_passages, *ds.eval_passages), spec.boundaries
    )
    cfg = _build_pilot_config(
        spec,
        max_code_len=eff_kc,
        passage_chunk_len=max(1000, max_span + 16),
        starts_override=starts_override,
        max_updates_override=max_updates_override,
        wave_size_override=wave_size_override,
    )
    return V2GammaPilotJob(
        spec=spec,
        control_dataset=None,
        historical_dataset=ds,
        reference_words=ref_words,
        reference_works=ref_works,
        reference_hash=ref_hash,
        test_token_offsets=None,
        raw_test_passages=raw_eval,
        shared_code_weights=shared_w,
        secondary_shared_weights=sec_w,
        config=cfg,
        policy_hash=compute_v2_policy_hash(cfg),
        source_tree_sha256=source_tree_sha256,
        git_head=git_head,
        segmenter_vocab_size=seg_vocab,
        segmenter_train_seconds=seg_sec,
    )


def pack_gamma_pilot_jobs(
    *,
    specs: Sequence[GammaPilotSpec] = GAMMA_PILOT_SPECS,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> tuple[list[tuple[str, bytes]], dict[str, object]]:
    """Build and gzip-pack all 16 self-contained Gamma-Lean pilot job envelopes."""
    plan = build_paper_plan("paper")
    store = DatasetStore(plan)
    v1_by_id: dict[str, object] = {j.run_id: j for j in plan.jobs}
    src_sha = compute_source_tree_sha256()
    git_head, git_dirty = read_git_revision()
    ref_cache: dict[str, tuple[tuple[str, ...], tuple[tuple[str, ...], ...] | None, str]] = {}
    packed: list[tuple[str, bytes]] = []
    jobs_meta: dict[str, dict[str, object]] = {}
    for spec in specs:
        job = (
            _build_group_a_pilot_job(
                spec,
                store,
                v1_by_id,
                source_tree_sha256=src_sha,
                git_head=git_head,
                starts_override=starts_override,
                max_updates_override=max_updates_override,
                wave_size_override=wave_size_override,
            )
            if spec.group_role == "group_a"
            else _build_group_b_pilot_job(
                spec,
                ref_cache,
                source_tree_sha256=src_sha,
                git_head=git_head,
                starts_override=starts_override,
                max_updates_override=max_updates_override,
                wave_size_override=wave_size_override,
            )
        )
        blob = gzip.compress(pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL), mtime=0)
        packed.append((spec.job_id, blob))
        jobs_meta[spec.job_id] = {
            "group_role": spec.group_role,
            "regime": spec.regime,
            "arm": spec.arm,
            "boundaries": spec.boundaries,
            "max_code_length": job.config.max_code_length,
            "max_unit_length": job.config.max_unit_length,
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
        "schema": GAMMA_PILOT_PACK_SCHEMA,
        "job_count": len(packed),
        "reservation_usd": round(compute_gamma_pilot_reservation_usd(specs), 4),
        "hard_cap_usd": GAMMA_PILOT_HARD_CAP_USD,
        "reserved_oov_prob": RESERVED_OOV_PROB,
        "val_smoothing_codes": GAMMA_PILOT_VAL_SMOOTHING,
        "source_tree_sha256": src_sha,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "jobs": jobs_meta,
    }
    return packed, manifest


def write_gamma_pilot_pack(
    out_path: Path,
    *,
    specs: Sequence[GammaPilotSpec] = GAMMA_PILOT_SPECS,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Serialize packed pilot jobs and sidecar manifest with canonical ``pack_bytes_sha256``."""
    packed, manifest = pack_gamma_pilot_jobs(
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


# === Position-sensitive coverage, offset checks, and grading ===


def _sanitize_paths(
    paths: Sequence[Sequence[tuple[str, str]]], *, fold_space_mark_to_null: bool
) -> tuple[tuple[tuple[str, str], ...], ...]:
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


def _check_single_passage_coverage(
    text: str,
    path: Sequence[tuple[str, str]],
    boundaries: BoundaryMode,
    train_code_set: frozenset[str],
    *,
    require_oov_placeholder: bool,
) -> bool:
    if boundaries == "codes":
        toks = text.split()
        if [c for c, _ in path] != toks:
            return False
        if require_oov_placeholder:
            return all((rd == "?") == (c not in train_code_set) for c, rd in path)
        return True
    raw_glyphs = "".join(text.split())
    return "".join(c for c, _ in path) == raw_glyphs


def _verify_split_coverage(
    passages: Sequence[str],
    paths: Sequence[Sequence[tuple[str, str]]],
    boundaries: BoundaryMode,
    train_codes: Sequence[str],
    *,
    require_oov_placeholder: bool,
) -> bool:
    if len(passages) != len(paths):
        return False
    code_set = frozenset(train_codes)
    return all(
        _check_single_passage_coverage(
            text,
            path,
            boundaries,
            code_set,
            require_oov_placeholder=require_oov_placeholder,
        )
        for text, path in zip(passages, paths, strict=True)
    )


def _verify_segmented_offsets(
    raw_passages: Sequence[str],
    eval_paths: Sequence[Sequence[tuple[str, str]]],
    offsets: Sequence[Sequence[tuple[int, int]]],
) -> bool:
    if not (len(raw_passages) == len(eval_paths) == len(offsets)):
        return False
    for raw_doc, path, doc_off in zip(raw_passages, eval_paths, offsets, strict=True):
        clean_raw = "".join(raw_doc.split())
        if len(path) != len(doc_off):
            return False
        cursor = 0
        for (code, _), (start, end) in zip(path, doc_off, strict=True):
            if start != cursor or end <= start or end > len(clean_raw):
                return False
            if clean_raw[start:end] != code:
                return False
            cursor = end
        if cursor != len(clean_raw):
            return False
    return True


def _verify_segmented_reconstruction(
    raw_passages: Sequence[str], eval_paths: Sequence[Sequence[tuple[str, str]]]
) -> bool:
    if len(raw_passages) != len(eval_paths):
        return False
    return all(
        "".join(c for c, _ in path) == "".join(raw_doc.split())
        for raw_doc, path in zip(raw_passages, eval_paths, strict=True)
    )


def _coverage_stats(
    train_passages: Sequence[str],
    val_passages: Sequence[str],
    eval_passages: Sequence[str],
    sol: CipherSolution,
    boundaries: BoundaryMode,
) -> dict[str, object]:
    is_codes = boundaries == "codes"
    train_ok = _verify_split_coverage(
        train_passages, sol.train_paths, boundaries, sol.codes, require_oov_placeholder=False
    )
    val_ok = _verify_split_coverage(
        val_passages, sol.val_paths, boundaries, sol.codes, require_oov_placeholder=is_codes
    )
    eval_ok = _verify_split_coverage(
        eval_passages, sol.paths, boundaries, sol.codes, require_oov_placeholder=is_codes
    )
    empty_eval = sum(
        1
        for text, path in zip(eval_passages, sol.paths, strict=True)
        if (len(text.split()) > 0 if is_codes else len("".join(text.split())) > 0)
        and len(path) == 0
    )
    return {
        "train_complete_coverage": train_ok,
        "val_complete_coverage": val_ok,
        "eval_complete_coverage": eval_ok,
        "eval_passages_total": len(eval_passages),
        "eval_passages_empty": empty_eval,
        "eval_decoded_steps": sum(len(path) for path in sol.paths),
        "eval_decoded_glyphs": sum(len(code) for path in sol.paths for code, _ in path),
        "eval_unread_tokens": sum(1 for path in sol.paths for _, rd in path if rd == "?"),
        "eval_escape_tokens": sum(1 for path in sol.paths for _, rd in path if rd == "#"),
        "eval_mark_tokens": sum(1 for path in sol.paths for _, rd in path if rd == "_"),
        "val_seen_fallbacks": sol.val_seen_fallbacks,
        "eval_seen_fallbacks": sol.eval_seen_fallbacks,
    }


def _common_solution_fields(
    job: V2GammaPilotJob,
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
        "group": "gamma_pilot",
        "group_role": spec.group_role,
        "regime": spec.regime,
        "arm": spec.arm,
        "device": device,
        "v1_run_id": spec.v1_run_id,
        "ctts_run_id": spec.ctts_run_id,
        "key_seed": spec.key_seed,
        "search_seed": spec.search_seed,
        "boundaries": spec.boundaries,
        "max_code_length": job.config.max_code_length,
        "max_unit_length": job.config.max_unit_length,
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
        "segmenter_vocab_size": job.segmenter_vocab_size,
        "segmenter_train_seconds": _round_opt(job.segmenter_train_seconds, 3),
        "wall_seconds": round(sol.wall_seconds, 3),
        "fit_wall_seconds": round(sol.fit_wall_seconds, 3),
        "warnings": list(sol.warnings),
    }


def _classify_raw_null_reading(code: str, raw_train_map: Mapping[str, str]) -> str:
    if code not in raw_train_map:
        return "absent"
    rd = raw_train_map[code]
    if rd == "":
        return "direct_empty"
    if rd == "_":
        return "explicit_mark"
    if rd in ("?", "#"):
        return "unread"
    return "other_lexical"


def _group_null_detail(
    codes: tuple[str, ...],
    raw_train_map: Mapping[str, str],
    merged_train_map: Mapping[str, str] | None,
    admitted: frozenset[str] | None,
) -> dict[str, int]:
    """Summarize raw and merged reading categories across one witness null group."""
    tally = Counter(_classify_raw_null_reading(c, raw_train_map) for c in codes)
    merged_null = (
        sum(1 for c in codes if merged_train_map.get(c) == "")
        if merged_train_map is not None
        else tally["direct_empty"] + tally["explicit_mark"]
    )
    admitted_cnt = len(codes) if admitted is None else sum(1 for c in codes if c in admitted)
    return {
        "total": len(codes),
        "admitted": admitted_cnt,
        "absent": tally["absent"],
        "unread": tally["unread"],
        "other_lexical": tally["other_lexical"],
        "direct_empty": tally["direct_empty"],
        "explicit_mark": tally["explicit_mark"],
        "merged_null": merged_null,
    }


def _direct_null_group_breakdown(
    ds: HistoricalDataset,
    raw_train_map: Mapping[str, str],
    merged_train_map: Mapping[str, str] | None = None,
    *,
    admitted_codes: Sequence[str] | None = None,
) -> dict[str, object]:
    roman_codes: tuple[str, ...] = ()
    space_codes: tuple[str, ...] = ()
    for ng in ds.null_groups:
        if ng.group == "roman_letter_nulls":
            roman_codes = ng.codes
        elif ng.group == "calligraphic_space_nulls":
            space_codes = ng.codes
    admitted = None if admitted_codes is None else frozenset(admitted_codes)
    r_det = _group_null_detail(roman_codes, raw_train_map, merged_train_map, admitted)
    s_det = _group_null_detail(space_codes, raw_train_map, merged_train_map, admitted)
    details: dict[str, dict[str, int]] = {}
    if roman_codes:
        details["roman_letter_nulls"] = r_det
    if space_codes:
        details["calligraphic_space_nulls"] = s_det
    return {
        "key_direct_roman_null_matched": r_det["direct_empty"] if roman_codes else None,
        "key_direct_roman_null_total": r_det["total"] if roman_codes else None,
        "key_explicit_roman_space_matched": r_det["explicit_mark"] if roman_codes else None,
        "key_explicit_roman_space_total": r_det["total"] if roman_codes else None,
        "key_merged_roman_null_matched": r_det["merged_null"] if roman_codes else None,
        "key_merged_roman_null_total": r_det["total"] if roman_codes else None,
        "key_explicit_space_mark_matched": s_det["explicit_mark"] if space_codes else None,
        "key_explicit_space_mark_total": s_det["total"] if space_codes else None,
        "key_direct_space_null_matched": s_det["direct_empty"] if space_codes else None,
        "key_direct_space_null_total": s_det["total"] if space_codes else None,
        "key_merged_space_mark_matched": s_det["merged_null"] if space_codes else None,
        "key_merged_space_mark_total": s_det["total"] if space_codes else None,
        "key_null_group_breakdown": details if details else None,
    }


def _execute_group_a_job(
    job: V2GammaPilotJob, *, device: Device, worker_src: str, blob_sha256: str
) -> dict[str, object]:
    ds = job.control_dataset
    assert ds is not None
    train_p = _chunk_train_passages(ds.train_passages, ds.boundaries, 1000)
    cfg = replace(job.config, device=device)
    sol = solve_cipher(
        train_p,
        job.reference_words,
        val_ciphertext=ds.val_passages,
        eval_ciphertext=ds.test_passages,
        config=cfg,
        decode_train=True,
        reference_works=job.reference_works,
    )
    eval_paths = _sanitize_paths(sol.paths, fold_space_mark_to_null=False)
    train_paths = _sanitize_paths(sol.train_paths, fold_space_mark_to_null=False)
    cov = _coverage_stats(train_p, ds.val_passages, ds.test_passages, sol, job.spec.boundaries)
    offsets_aligned = True
    offsets_mode = "not_applicable"
    if job.test_token_offsets is not None:
        assert job.raw_test_passages is not None
        offsets_aligned = _verify_segmented_offsets(
            job.raw_test_passages, eval_paths, job.test_token_offsets
        )
        offsets_mode = "segmented_offsets_verified"
    pred_spans = spans_from_paths(
        eval_paths, boundaries=job.spec.boundaries, token_offsets=job.test_token_offsets
    )
    fmap = freeze_training_code_map(train_paths)
    boundary_app = job.spec.boundaries == "hidden" or job.spec.arm == "sp_unigram_mdl"
    grade = grade_solution_paths(
        ds.test_gold,
        pred_spans,
        doc_lengths=ds.test_doc_lengths,
        frozen_train_map=fmap,
        boundary_applicable=boundary_app,
    )
    payload: dict[str, object] = {
        **_common_solution_fields(
            job, sol, device=device, worker_src=worker_src, blob_sha256=blob_sha256
        ),
        **cov,
        "offsets_aligned": offsets_aligned,
        "offsets_check_mode": offsets_mode,
        "exact_accuracy": _round_opt(grade.occurrence.exact_accuracy),
        "exact_matched": grade.occurrence.matched,
        "exact_gold_total": grade.occurrence.gold_total,
        "nonempty_accuracy": _round_opt(grade.occurrence.nonempty_accuracy),
        "nonempty_matched": grade.occurrence.nonempty_matched,
        "nonempty_gold": grade.occurrence.nonempty_gold,
        "null_accuracy": _round_opt(grade.occurrence.null_accuracy),
        "null_precision": _round_opt(grade.occurrence.null_precision),
        "null_recall": _round_opt(grade.occurrence.null_recall),
        "boundary_f1": _round_opt(grade.boundary.f1),
        "cer": _round_opt(grade.cer.cer),
        "cer_unread_predictions": grade.cer.unread_predictions,
        "key_type_accuracy": _round_opt(grade.key.type_accuracy),
        "key_token_accuracy": _round_opt(grade.key.token_weighted_accuracy),
    }
    clean = sanitize_json_value(payload)
    assert _is_obj_dict(clean)
    return clean


def _execute_group_b_job(
    job: V2GammaPilotJob, *, device: Device, worker_src: str, blob_sha256: str
) -> dict[str, object]:
    ds = job.historical_dataset
    assert ds is not None
    cfg = replace(job.config, device=device)
    sol = solve_cipher(
        ds.train_passages,
        job.reference_words,
        val_ciphertext=ds.val_passages,
        eval_ciphertext=ds.eval_passages,
        config=cfg,
        decode_train=True,
        reference_works=job.reference_works,
    )
    tr_merged = _sanitize_paths(sol.train_paths, fold_space_mark_to_null=True)
    ev_merged = _sanitize_paths(sol.paths, fold_space_mark_to_null=True)
    va_merged = _sanitize_paths(sol.val_paths, fold_space_mark_to_null=True)
    tr_raw = _sanitize_paths(sol.train_paths, fold_space_mark_to_null=False)
    ev_raw = _sanitize_paths(sol.paths, fold_space_mark_to_null=False)
    cov = _coverage_stats(
        ds.train_passages, ds.val_passages, ds.eval_passages, sol, job.spec.boundaries
    )
    offsets_aligned = True
    offsets_mode = "not_applicable"
    if job.raw_test_passages is not None:
        offsets_aligned = _verify_segmented_reconstruction(job.raw_test_passages, sol.paths)
        offsets_mode = "reconstruction_verified"
    pgrade = grade_historical_paths(
        ds,
        tr_merged,
        ev_merged,
        val_paths=va_merged,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        shared_code_weights=job.shared_code_weights or None,
        secondary_shared_weights=job.secondary_shared_weights or None,
    )
    raw_grade = grade_historical_paths(
        ds,
        tr_raw,
        ev_raw,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        shared_code_weights=job.shared_code_weights or None,
        secondary_shared_weights=job.secondary_shared_weights or None,
    )
    kg = pgrade.key_grade
    rkg = raw_grade.key_grade
    total_eval_toks = max(1, sum(len(p) for p in sol.paths))
    raw_esc = sum(1 for p in sol.paths for _, r in p if r == "#")
    raw_mark = sum(1 for p in sol.paths for _, r in p if r == "_")
    payload: dict[str, object] = {
        **_common_solution_fields(
            job, sol, device=device, worker_src=worker_src, blob_sha256=blob_sha256
        ),
        **cov,
        "offsets_aligned": offsets_aligned,
        "offsets_check_mode": offsets_mode,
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
        **_direct_null_group_breakdown(ds, raw_grade.frozen_train_map),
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
        "eval_escape_share": round(float(raw_esc) / float(total_eval_toks), 4),
        "eval_mark_share": round(float(raw_mark) / float(total_eval_toks), 4),
    }
    clean = sanitize_json_value(payload)
    assert _is_obj_dict(clean)
    return clean


def run_one_gamma_pilot_job(
    bundle_gz: bytes, *, device: Device = "cuda", verify_source_hash: bool = True
) -> dict[str, object]:
    """Unpack, verify provenance, execute, and grade one Gamma-Lean pilot job."""
    worker_src = compute_source_tree_sha256()
    blob_sha = hashlib.sha256(bundle_gz).hexdigest()
    raw: object = pickle.loads(gzip.decompress(bundle_gz))
    assert isinstance(raw, V2GammaPilotJob)
    if verify_source_hash and raw.source_tree_sha256 != worker_src:
        raise RuntimeError(
            f"Worker source_tree_sha256 mismatch on {raw.spec.job_id}: "
            f"worker={worker_src[:12]} != pack={raw.source_tree_sha256[:12]}"
        )
    if raw.spec.group_role == "group_a":
        return _execute_group_a_job(raw, device=device, worker_src=worker_src, blob_sha256=blob_sha)
    return _execute_group_b_job(raw, device=device, worker_src=worker_src, blob_sha256=blob_sha)


# === Local preflight and Go/No-Go evaluation ===


def run_gamma_pilot_preflight(
    *, starts: int = 2, max_updates: int = 4, wave_size: int = 2
) -> dict[str, object]:
    """Run a $0 local CPU end-to-end preflight across all 16 Gamma pilot jobs."""
    packed, manifest = pack_gamma_pilot_jobs(
        starts_override=starts,
        max_updates_override=max_updates,
        wave_size_override=wave_size,
    )
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    for job_id, blob in packed:
        res = run_one_gamma_pilot_job(blob, device="cpu", verify_source_hash=True)
        errs = verify_gamma_pilot_receipt_dict(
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
                "boundaries": res["boundaries"],
                "num_codes": res["num_codes"],
                "num_units": res["num_units"],
                "val_oov_tokens": res["val_oov_tokens"],
                "eval_oov_tokens": res["eval_oov_tokens"],
                "eval_unread_tokens": res["eval_unread_tokens"],
                "train_complete_coverage": res["train_complete_coverage"],
                "val_complete_coverage": res["val_complete_coverage"],
                "eval_complete_coverage": res["eval_complete_coverage"],
                "val_seen_fallbacks": res["val_seen_fallbacks"],
                "eval_seen_fallbacks": res["eval_seen_fallbacks"],
                "offsets_aligned": res["offsets_aligned"],
                "val_scorable": res["val_scorable"],
                "val_score": res["val_score"],
                "wall_seconds": res["wall_seconds"],
                "errors": errs,
            }
        )
    return {
        "schema": GAMMA_PILOT_PREFLIGHT_SCHEMA,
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
        "hard_cap_usd": GAMMA_PILOT_HARD_CAP_USD,
        "job_count": len(rows),
        "errors": errors,
        "jobs": rows,
    }


def _read_json_dict(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    raw: object = json.loads(path.read_text(encoding="utf-8"))
    return raw if _is_obj_dict(raw) else None


def _float_field(rec: Mapping[str, object] | None, key: str) -> float | None:
    if rec is None:
        return None
    val = rec.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return float(val)
    return None


def _int_field(rec: Mapping[str, object] | None, key: str) -> int | None:
    if rec is None:
        return None
    val = rec.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _exact_ratio(
    rec: Mapping[str, object] | None, num_k: str, den_k: str, fallback_k: str
) -> float | None:
    num = _int_field(rec, num_k)
    den = _int_field(rec, den_k)
    if num is not None and den is not None and den > 0:
        return float(num) / float(den)
    return _float_field(rec, fallback_k)


def _extract_reference_metric(
    rec: Mapping[str, object] | None, keys: Sequence[str]
) -> float | None:
    if rec is None:
        return None
    src = rec.get("metrics")
    target = src if _is_obj_dict(src) else rec
    for k in keys:
        v = _float_field(target, k)
        if v is not None:
            return v
    return None


def _check_technical_validity(
    recs: Mapping[str, dict[str, object]],
    *,
    expected_device: str | None = "cuda",
    require_production_schedule: bool = True,
) -> tuple[bool, list[str]]:
    issues: list[str] = []
    for spec in GAMMA_PILOT_SPECS:
        rec = recs.get(spec.job_id)
        if rec is None:
            issues.append(f"missing receipt: {spec.job_id}")
            continue
        errs = verify_gamma_pilot_receipt_dict(
            rec,
            job_id=spec.job_id,
            expected_device=expected_device,
            require_production_schedule=require_production_schedule,
        )
        issues.extend(f"{spec.job_id}: {e}" for e in errs)
    return len(issues) == 0, issues


def _sforza_pooled_char_acc(recs: Mapping[str, dict[str, object]]) -> float | None:
    r1, r2 = recs.get("g_b_sforza_r5488"), recs.get("g_b_sforza_r5579")
    e1 = _int_field(r1, "witness_cer_orth_edit_errors")
    e2 = _int_field(r2, "witness_cer_orth_edit_errors")
    g1 = _int_field(r1, "witness_cer_gold_chars")
    g2 = _int_field(r2, "witness_cer_gold_chars")
    if e1 is None or e2 is None or g1 is None or g2 is None or (g1 + g2) <= 0:
        return None
    return max(0.0, 1.0 - float(e1 + e2) / float(g1 + g2))


def _check_scientific_viability(
    recs: Mapping[str, dict[str, object]], v1_jobs_dir: Path | None
) -> dict[str, object]:
    l1 = _exact_ratio(
        recs.get("g_a_l1_k101"), "exact_matched", "exact_gold_total", "exact_accuracy"
    )
    l3_nn = _exact_ratio(
        recs.get("g_a_l3_k101"), "nonempty_matched", "nonempty_gold", "nonempty_accuracy"
    )
    l4 = _exact_ratio(
        recs.get("g_a_l4_k106"), "exact_matched", "exact_gold_total", "exact_accuracy"
    )
    l4_s = _exact_ratio(
        recs.get("g_a_l4_seg_k106"), "exact_matched", "exact_gold_total", "exact_accuracy"
    )
    l5_106 = _exact_ratio(
        recs.get("g_a_l5_k106"), "nonempty_matched", "nonempty_gold", "nonempty_accuracy"
    )
    l5_s = _exact_ratio(
        recs.get("g_a_l5_seg_k106"), "nonempty_matched", "nonempty_gold", "nonempty_accuracy"
    )
    l5_101 = _exact_ratio(
        recs.get("g_a_l5_k101"), "nonempty_matched", "nonempty_gold", "nonempty_accuracy"
    )
    g48 = _exact_ratio(
        recs.get("g_a_g48_k201"), "exact_matched", "exact_gold_total", "exact_accuracy"
    )
    g122 = _exact_ratio(
        recs.get("g_a_g122_k201"), "exact_matched", "exact_gold_total", "exact_accuracy"
    )
    cop_char = _float_field(recs.get("g_b_copiale"), "witness_char_accuracy_orth")
    cop_roman = _int_field(recs.get("g_b_copiale"), "key_direct_roman_null_matched")
    cop_space = _int_field(recs.get("g_b_copiale"), "key_explicit_space_mark_matched")
    ctts_g122 = (
        _extract_reference_metric(
            _read_json_dict(v1_jobs_dir / "p_germanc_g122_ctts_k201.json"),
            ("exact_accuracy", "exact_occ", "exact_all"),
        )
        if v1_jobs_dir is not None
        else None
    )
    sforza_pool = _sforza_pooled_char_acc(recs)
    zodiac = _float_field(recs.get("g_b_zodiac408"), "witness_char_accuracy_orth")
    bazin = _float_field(recs.get("g_b_bazin"), "key_type_accuracy_orth")
    borg = _float_field(recs.get("g_b_borg"), "witness_char_accuracy_orth")
    francia_seg = _float_field(recs.get("g_b_francia32_seg"), "witness_char_accuracy_orth")
    all_grades_present = all(
        v is not None
        for v in (
            l1, l3_nn, l4, l4_s, l5_106, l5_s, l5_101, g48, g122,
            cop_char, sforza_pool, zodiac, bazin, borg, francia_seg,
        )
    )
    checks: dict[str, bool] = {
        "all_16_grades_present": all_grades_present,
        "ctts_g122_comparator_present": ctts_g122 is not None,
        "l1_ge_95": l1 is not None and l1 >= 0.95,
        "l4_ge_95": l4 is not None and l4 >= 0.95,
        "l5_k106_ge_95": l5_106 is not None and l5_106 >= 0.95,
        "l5_k101_ge_95": l5_101 is not None and l5_101 >= 0.95,
        "l4_beats_seg_by_1pt": l4 is not None and l4_s is not None and (l4 - l4_s) >= 0.01,
        "l5_beats_seg_by_1pt": l5_106 is not None and l5_s is not None and (l5_106 - l5_s) >= 0.01,
        "g48_ge_90": g48 is not None and g48 >= 0.90,
        "g122_ge_50": g122 is not None and g122 >= 0.50,
        "g122_beats_ctts": g122 is not None and ctts_g122 is not None and g122 > ctts_g122,
        "copiale_ge_70_and_direct_roman_null": (
            cop_char is not None and cop_char >= 0.70 and cop_roman is not None and cop_roman >= 1
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "l1_exact": _round_opt(l1),
            "l3_nonempty": _round_opt(l3_nn),
            "l4_exact": _round_opt(l4),
            "l4_seg_exact": _round_opt(l4_s),
            "l5_k106_nn": _round_opt(l5_106),
            "l5_seg_k106_nn": _round_opt(l5_s),
            "l5_k101_nn": _round_opt(l5_101),
            "g48_exact": _round_opt(g48),
            "g122_exact": _round_opt(g122),
            "ctts_g122_k201_exact": _round_opt(ctts_g122),
            "copiale_char_orth": _round_opt(cop_char),
            "copiale_direct_roman_nulls": cop_roman,
            "copiale_explicit_space_marks": cop_space,
        },
        "remaining_classics_review": {
            "sforza_pooled_char_orth": _round_opt(sforza_pool),
            "zodiac408_char_orth": _round_opt(zodiac),
            "bazin_key_type_orth": _round_opt(bazin),
            "borg_char_orth": _round_opt(borg),
            "francia32_seg_char_orth": _round_opt(francia_seg),
        },
    }


def _job_gross_usd(worker_s: float) -> float:
    return (worker_s + float(OVERHEAD_RESERVE_S)) * H100_USD_PER_SEC


def _verify_pilot_ledger(
    ledger: Mapping[str, object] | None,
) -> tuple[bool, float | None, list[str]]:
    if ledger is None:
        return False, None, ["missing spend_ledger.json"]
    actual = _float_field(ledger, "actual_usd")
    unres = _float_field(ledger, "unresolved_reserved_usd")
    runs = ledger.get("runs")
    errs: list[str] = []
    if actual is None or unres is None:
        errs.append("ledger missing actual_usd or unresolved_reserved_usd")
    else:
        if unres > 1e-6:
            errs.append(f"unresolved_reserved_usd={unres} > 0")
        if actual > GAMMA_PILOT_HARD_CAP_USD + 1e-6:
            errs.append(f"actual_usd={actual} exceeds cap {GAMMA_PILOT_HARD_CAP_USD}")
    if not _is_obj_list(runs):
        errs.append("ledger missing runs list")
    else:
        ok_labels = {
            str(r.get("job_label"))
            for r in runs
            if _is_obj_dict(r) and r.get("succeeded") is True
        }
        missing = [jid for jid in GAMMA_PILOT_JOB_IDS if jid not in ok_labels]
        if missing:
            errs.append(f"ledger missing succeeded entries for {len(missing)} jobs")
    return len(errs) == 0, actual, errs


def _estimate_full_gamma_from_pilot(
    recs: Mapping[str, Mapping[str, object]], pilot_actual_usd: float | None
) -> dict[str, object]:
    """Class-by-class recalculation of full Gamma-Lean costs using all 16 measured worker times."""
    w: dict[str, float] = {}
    missing_w: list[str] = []
    for jid in GAMMA_PILOT_JOB_IDS:
        val = _float_field(recs.get(jid), "worker_wall_seconds")
        if val is None or val <= 0.0:
            missing_w.append(jid)
        else:
            w[jid] = val
    if missing_w or pilot_actual_usd is None:
        return {
            "passed": False,
            "missing_worker_timings": missing_w,
            "fits_strengthened_150": False,
            "fits_complete_220": False,
            "fits_ceiling_250": False,
        }
    short_a_ids = ("g_a_l1_k101", "g_a_l3_k101", "g_a_g48_k201", "g_a_g122_k201")
    gb_arch_ids = (
        "g_b_sforza_r5488", "g_b_sforza_r5579", "g_b_zodiac408",
        "g_b_bazin", "g_b_borg", "g_b_copiale",
    )
    mean_short_a = sum(w[j] for j in short_a_ids) / 4.0
    mean_hidden_a = sum(w[j] for j in ("g_a_l4_k106", "g_a_l5_k106", "g_a_l5_k101")) / 3.0
    mean_seg_a = sum(w[j] for j in ("g_a_l4_seg_k106", "g_a_l5_seg_k106")) / 2.0
    hidden_arch_pass = sum(_job_gross_usd(s) for s in _MEASURED_HIDDEN_ARCHIVE_WORKER_S.values())
    hidden_arch_2x = sum(
        _job_gross_usd(2.0 * s) for s in _MEASURED_HIDDEN_ARCHIVE_WORKER_S.values()
    )
    ceva_1x = _job_gross_usd(_MEASURED_HIDDEN_ARCHIVE_WORKER_S["ceva"])
    francia_scale = w["g_b_francia32_seg"] / _MEASURED_HIDDEN_ARCHIVE_WORKER_S["francia32"]
    seg_arch_6 = sum(
        _job_gross_usd(max(w["g_b_francia32_seg"], francia_scale * s))
        for s in _MEASURED_HIDDEN_ARCHIVE_WORKER_S.values()
    )
    # 152-job core includes all 16 pilot jobs; subtract pilot gross for remaining incremental work.
    core_gross_152 = (
        24.0 * _job_gross_usd(mean_short_a)
        + 3.0 * _job_gross_usd(2.0 * w["g_a_g122_k201"])
        + 6.0 * _job_gross_usd(w["g_a_g122_k201"])
        + 54.0 * _job_gross_usd(mean_hidden_a)
        + 12.0 * _job_gross_usd(2.0 * mean_hidden_a)
        + 12.0 * _job_gross_usd(mean_seg_a)
        + 2.0 * hidden_arch_pass
        + hidden_arch_2x
        + sum(_job_gross_usd(w[j]) for j in gb_arch_ids)
        + seg_arch_6
        + 11.0 * ceva_1x
    )
    pilot_gross_measured = sum(_job_gross_usd(w[j]) for j in GAMMA_PILOT_JOB_IDS)
    core_rem = max(0.0, core_gross_152 - pilot_gross_measured)
    streng_extra = (
        12.0 * _job_gross_usd(mean_short_a)
        + 12.0 * _job_gross_usd(mean_hidden_a)
        + hidden_arch_pass
    )
    group_c_120 = (
        60.0 * _job_gross_usd(max(w["g_b_sforza_r5488"], w["g_b_sforza_r5579"], w["g_b_bazin"]))
        + 60.0 * ceva_1x
    )
    contingency = 1.20
    tot_core = pilot_actual_usd + core_rem * contingency
    tot_streng = pilot_actual_usd + (core_rem + streng_extra) * contingency
    tot_complete = pilot_actual_usd + (core_rem + streng_extra + group_c_120) * contingency
    return {
        "passed": tot_streng <= 150.0 and tot_complete <= 250.0,
        "contingency_multiplier": contingency,
        "measured_mean_short_a_s": round(mean_short_a, 2),
        "measured_mean_hidden_a_s": round(mean_hidden_a, 2),
        "measured_mean_seg_a_s": round(mean_seg_a, 2),
        "measured_copiale_s": round(w["g_b_copiale"], 2),
        "measured_bazin_s": round(w["g_b_bazin"], 2),
        "measured_borg_s": round(w["g_b_borg"], 2),
        "projected_core_152_total_usd": round(tot_core, 2),
        "projected_strengthened_182_total_usd": round(tot_streng, 2),
        "projected_complete_302_total_usd": round(tot_complete, 2),
        "fits_strengthened_150": tot_streng <= 150.0,
        "fits_complete_220": tot_complete <= 220.0,
        "fits_ceiling_250": tot_complete <= 250.0,
    }


def evaluate_gamma_pilot_criteria(
    pilot_dir: Path,
    *,
    v1_jobs_dir: Path | None = None,
    expected_device: str | None = "cuda",
    require_production_schedule: bool = True,
) -> dict[str, object]:
    """Evaluate Technical, Scientific, and Economic Go/No-Go bars on completed pilot receipts."""
    jobs_dir = pilot_dir / "jobs"
    recs: dict[str, dict[str, object]] = {}
    for spec in GAMMA_PILOT_SPECS:
        rec = _read_json_dict(jobs_dir / f"{spec.job_id}.json")
        if rec is not None:
            recs[spec.job_id] = rec
    tech_ok, tech_issues = _check_technical_validity(
        recs,
        expected_device=expected_device,
        require_production_schedule=require_production_schedule,
    )
    sci = _check_scientific_viability(recs, v1_jobs_dir)
    ledger_ok, actual_usd, ledger_issues = _verify_pilot_ledger(
        _read_json_dict(pilot_dir / "spend_ledger.json")
    )
    econ = _estimate_full_gamma_from_pilot(recs, actual_usd)
    econ_ok = ledger_ok and bool(econ["passed"])
    overall = tech_ok and bool(sci["passed"]) and econ_ok
    return {
        "completed_jobs": len(recs),
        "expected_jobs": len(GAMMA_PILOT_SPECS),
        "pilot_actual_usd": actual_usd,
        "ledger_ok": ledger_ok,
        "ledger_issues": ledger_issues,
        "technical_validity": {"passed": tech_ok, "issues": tech_issues},
        "scientific_viability": sci,
        "economic_viability": {**econ, "passed": econ_ok},
        "overall_go": overall,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``pack``, ``preflight``, and ``evaluate``."""
    parser = argparse.ArgumentParser(description="Gamma-Lean v2 16-job pilot harness")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_pack = sub.add_parser("pack", help="Pack all 16 pilot jobs and write manifest JSON")
    p_pack.add_argument("--out", type=Path, required=True)
    p_pre = sub.add_parser("preflight", help="Run $0 local CPU end-to-end preflight on all 16 jobs")
    p_pre.add_argument("--starts", type=int, default=2)
    p_pre.add_argument("--updates", type=int, default=4)
    p_pre.add_argument("--out", type=Path, default=None)
    p_eval = sub.add_parser("evaluate", help="Score completed pilot receipts against Go/No-Go bars")
    p_eval.add_argument("--pilot-dir", type=Path, required=True)
    p_eval.add_argument("--v1-jobs-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.cmd == "pack":
        out_p, man_p, manifest = write_gamma_pilot_pack(args.out)
        print(json.dumps({"pack": str(out_p), "manifest": str(man_p), **manifest}, indent=2))
        return 0
    if args.cmd == "preflight":
        rep = run_gamma_pilot_preflight(starts=args.starts, max_updates=args.updates)
        txt = json.dumps(rep, indent=2, sort_keys=True)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(txt + "\n", encoding="utf-8")
        print(txt)
        return 0 if bool(rep["passed"]) else 1
    rep = evaluate_gamma_pilot_criteria(args.pilot_dir, v1_jobs_dir=args.v1_jobs_dir)
    print(json.dumps(rep, indent=2, sort_keys=True))
    return 0 if bool(rep["overall_go"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
