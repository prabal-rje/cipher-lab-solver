"""Stage 2 Option A unified v2 packer, executor, CPU preflight, and reuse audit CLI.

Implements the complete Stage 2 Option A suite (267 core + 15 optional
= 282 jobs across waves 2a, 2a-opt, 2b, 2b-opt, 2c, 2d) with zero duplication of immutable
Pilot (9 Group A) and Stage 1 (10 Group B) receipts.

File map:
- Reference & dataset builders: ``_load_stage2_reference``, ``_build_stage2_job``.
- Per-wave packing: ``pack_stage2_wave``, ``write_stage2_wave_pack``.
- Execution & grading: ``run_one_stage2_optiona_job``.
- Local CPU preflight & CLI: ``run_stage2_wave_preflight``, ``main``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import pickle
import resource
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Final, Literal, TypeGuard

import torch
from attrs import asdict
from attrs import evolve as replace

from cipher_methods.fast_gpu.char_trie import (
    DEFAULT_CHAR_CONTEXTS,
    apply_ortho_fold,
    build_v2_reading_inventory,
)
from cipher_methods.fast_gpu.engine import Device
from cipher_methods.fast_gpu.sdk import (
    RESERVED_OOV_PROB,
    CipherConfig,
    CipherSolution,
    count_boundary_positions,
    decode_solution_start,
    shuffle_ciphertext,
    solve_cipher,
)

from ._v2_provenance import (
    compute_source_tree_sha256,
    file_sha256,
    read_git_revision,
    sanitize_json_value,
)
from ._v2_stage2_catalog import (
    NARROW_PROSE_UNITS_BY_LENGTH,
    PRIOR_V2_SPEND_USD,
    STAGE2_ALL_WAVES,
    STAGE2_CORE_WAVES,
    STAGE2_PACK_SCHEMA,
    STAGE2_PREFLIGHT_SCHEMA,
    STAGE2_VAL_SMOOTHING,
    Stage2JobSpec,
    Stage2WaveName,
    compute_stage2_expected_ledger_usd,
    compute_stage2_expected_modal_usd,
    compute_stage2_reservation_usd,
    specs_for_stage2_wave,
)
from ._v2_stage2_records import V2Stage2OptionAJob
from ._v2_stage2_replay import (
    chunk_passages_with_counts,
    compute_lm_and_alphabet_hashes,
    compute_separated_consensus,
    compute_stage2_replay_summary,
    compute_work_boundaries_hash,
    reconstruct_chunked_paths,
)
from ._v2_stage2_verify import (
    build_stage2_reuse_manifest_dict,
    verify_stage2_receipt_dict,
)
from .baselines import _chunk_train_passages, segment_passages  # pyright: ignore[reportPrivateUsage]
from .controls import ControlDataset
from .extra_inputs import compute_shared_witness_weights, load_english_modern_100k
from .hard_controls import fit_unigram_for_policy
from .historical import (
    HistoricalDataset,
    _extract_all_excerpts,  # pyright: ignore[reportPrivateUsage]
    grade_historical_paths,
    load_historical_reference,
    load_italian_tuscan_prose_bundle,
)
from .job_dispatch import DatasetStore
from .metrics import freeze_training_code_map, grade_solution_paths, spans_from_paths
from .noise import NoisyControlBundle, corrupt_control, grade_noisy_solution
from .paper_plan import build_paper_plan
from .v2_gamma_pilot import (
    _coverage_stats,  # pyright: ignore[reportPrivateUsage]
    _direct_null_group_breakdown,  # pyright: ignore[reportPrivateUsage]
    _max_passage_span,  # pyright: ignore[reportPrivateUsage]
    _max_token_length,  # pyright: ignore[reportPrivateUsage]
    _sanitize_paths,  # pyright: ignore[reportPrivateUsage]
    _verify_segmented_offsets,  # pyright: ignore[reportPrivateUsage]
)
from .v2_groupb_stage1 import reading_length_histogram
from .v2_qualify import compute_v2_policy_hash, default_v2_config

type _RefTuple = tuple[tuple[str, ...], tuple[tuple[str, ...], ...] | None, str]
type _FixedInvTuple = tuple[tuple[str, ...], tuple[str, ...]]

_PROSE_CHUNK_WORDS: Final[int] = 3_125
_PROSE_CHUNK_COUNT: Final[int] = 32


def _is_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _is_obj_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _round_opt(val: float | None, digits: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def wave_file_slug(wave: Stage2WaveName) -> str:
    """Map a wave name to a clean filesystem slug (e.g. ``'2a-opt' -> '2a_opt'``).

    Examples:
        >>> wave_file_slug("2a-opt"), wave_file_slug("2d")
        ('2a_opt', '2d')
    """
    return wave.replace("-", "_")


# === Reference, fixed-inventory, and config builders ===


_HISTORICAL_REF_KINDS: Final[
    Mapping[str, Literal["italian_sanudo", "french_historical", "latin_library", "german_germanc"]]
] = {
    "italian_sanudo_100k": "italian_sanudo",
    "french_historical_100k": "french_historical",
    "latin_library_100k": "latin_library",
    "german_germanc_100k": "german_germanc",
}


def _load_stage2_reference(selector: str) -> _RefTuple:
    if selector == "italian_tuscan_prose":
        bundle = load_italian_tuscan_prose_bundle(max_words=100_000)
        return bundle.words, bundle.work_word_lists, bundle.input_hash
    if selector == "italian_tuscan_prose_1k":
        bundle = load_italian_tuscan_prose_bundle(max_words=1_000)
        return bundle.words, bundle.work_word_lists, bundle.input_hash
    if selector == "italian_tuscan_ariosto_32chunks":
        words = load_historical_reference("italian_tuscan", max_words=100_000)
        works = tuple(
            words[i * _PROSE_CHUNK_WORDS : (i + 1) * _PROSE_CHUNK_WORDS]
            for i in range(_PROSE_CHUNK_COUNT)
        )
        ref_h = hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()
        return words, works, ref_h
    if selector == "english_modern_100k":
        words = load_english_modern_100k(max_words=100_000)
    elif selector in _HISTORICAL_REF_KINDS:
        words = load_historical_reference(_HISTORICAL_REF_KINDS[selector], max_words=100_000)
    else:
        raise ValueError(f"Unsupported Stage 2 reference selector: {selector!r}")
    ref_h = hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest()
    return words, None, ref_h


def _fixed_prose_inventory(
    policy: str, cache: dict[str, _FixedInvTuple]
) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
    if policy == "native":
        return None, None
    if policy in cache:
        return cache[policy]
    bundle = load_italian_tuscan_prose_bundle(max_words=100_000)
    letters = tuple(
        sorted(
            {
                ch
                for w in bundle.words
                for ch in apply_ortho_fold(w.lower(), "latin_uv_ij")
                if ch.isalpha()
            }
        )
    )
    by_len = NARROW_PROSE_UNITS_BY_LENGTH if policy == "prose_narrow_fixed" else None
    inv = build_v2_reading_inventory(
        bundle.words,
        max_unit_length=4,
        ortho_fold="latin_uv_ij",
        boundary_marks="optional",
        plain_units_by_length=by_len,
    )
    cache[policy] = (inv, letters)
    return inv, letters


def _build_stage2_config(
    spec: Stage2JobSpec,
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
    is_no_pr1 = spec.regularization == "none"
    return replace(
        base,
        boundaries=spec.boundaries,
        lm_order=spec.lm_order,
        regularization=spec.regularization,
        mean_length_policy="fixed" if is_no_pr1 else "mdl",
        constrain_mean_length=False,
        allow_nulls=spec.allow_nulls,
        null_prior=spec.null_prior,
        learn_null_fraction=spec.learn_null_fraction,
        escape_mode=spec.escape_mode,
        mdl_length_scale=spec.mdl_length_scale,
        start_kind=spec.start_kind,
        plain_units_by_length=spec.plain_units_by_length,
        code_oov_policy="reserved" if spec.boundaries == "codes" else "legacy",
        val_smoothing=STAGE2_VAL_SMOOTHING if spec.boundaries == "codes" else 0.0,
        char_contexts=DEFAULT_CHAR_CONTEXTS,
        passage_chunk_len=passage_chunk_len,
    )


def _load_control_for_spec(spec: Stage2JobSpec, store: DatasetStore) -> ControlDataset:
    is_single = spec.regime in ("lampeter_a1", "lampeter_a2")
    null_r = 0.15 if spec.regime in ("lampeter_a2", "lampeter_null15") else 0.0
    total_c = 48 if spec.regime == "germanc_48" else (122 if spec.regime == "germanc_122" else None)
    want_b: Literal["codes", "hidden"] | None = (
        "codes"
        if (
            spec.regime.startswith("lampeter_")
            and spec.boundaries == "codes"
            and spec.arm != "sp_unigram_mdl"
        )
        else None
    )
    return store.control(
        spec.regime,
        spec.key_seed,
        null_r,
        single_letter=is_single,
        boundaries=want_b,
        total_codes=total_c,
        event_counts=spec.event_counts,
        reference_word_cap=spec.reference_word_cap,
    )


def _build_control_stage2_job(
    spec: Stage2JobSpec,
    store: DatasetStore,
    *,
    source_tree_sha256: str,
    git_head: str,
    starts_override: int | None,
    max_updates_override: int | None,
    wave_size_override: int | None,
) -> V2Stage2OptionAJob:
    clean_ds = _load_control_for_spec(spec, store)
    noisy_b: NoisyControlBundle | None = None
    work_ds = clean_ds
    if spec.noise_rate_pct > 0:
        noisy_b = corrupt_control(
            clean_ds,
            noise_rate_pct=spec.noise_rate_pct,
            noise_seed=spec.noise_seed,
            boundaries=clean_ds.boundaries,
        )
        work_ds = noisy_b.noisy
    shuf_seed: int | None = None
    if spec.replicate is not None:
        shuf_seed = spec.search_seed + 1009 * (spec.replicate + 1)
        work_ds = replace(
            work_ds,
            train_passages=shuffle_ciphertext(
                work_ds.train_passages, work_ds.boundaries, shuf_seed
            ),
            val_passages=shuffle_ciphertext(
                work_ds.val_passages, work_ds.boundaries, shuf_seed + 1
            ),
        )
    offsets: tuple[tuple[tuple[int, int], ...], ...] | None = None
    raw_test: tuple[str, ...] | None = None
    seg_vocab: int | None = None
    seg_sec: float | None = None
    eff_kc = spec.max_code_length
    if spec.arm == "sp_unigram_mdl":
        raw_test = tuple(work_ds.test_passages)
        seg, _ = fit_unigram_for_policy(work_ds.train_passages, policy="mdl", max_width=4)
        tr_sp, _ = segment_passages(work_ds.train_passages, seg)
        va_sp, _ = segment_passages(work_ds.val_passages, seg)
        te_sp, te_offsets = segment_passages(work_ds.test_passages, seg)
        eff_kc = max(spec.max_code_length, _max_token_length((*tr_sp, *va_sp, *te_sp)))
        work_ds = replace(
            work_ds,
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
            _max_token_length(
                (*work_ds.train_passages, *work_ds.val_passages, *work_ds.test_passages)
            ),
        )
    max_span = _max_passage_span(
        (*work_ds.train_passages, *work_ds.val_passages, *work_ds.test_passages), spec.boundaries
    )
    cfg = _build_stage2_config(
        spec,
        max_code_len=eff_kc,
        passage_chunk_len=max(1000, max_span + 16),
        starts_override=starts_override,
        max_updates_override=max_updates_override,
        wave_size_override=wave_size_override,
    )
    ref_h = hashlib.sha256(" ".join(work_ds.reference_words).encode("utf-8")).hexdigest()
    return V2Stage2OptionAJob(
        spec=spec,
        control_dataset=work_ds,
        noisy_bundle=noisy_b,
        historical_dataset=None,
        reference_words=work_ds.reference_words,
        reference_works=None,
        fixed_reading_inventory=None,
        fixed_alphabet=None,
        reference_hash=ref_h,
        work_boundaries_hash=compute_work_boundaries_hash(work_ds.reference_words, None),
        shared_code_weights={},
        secondary_shared_weights={},
        test_token_offsets=offsets,
        raw_test_passages=raw_test,
        config=cfg,
        policy_hash=compute_v2_policy_hash(cfg),
        source_tree_sha256=source_tree_sha256,
        git_head=git_head,
        segmenter_vocab_size=seg_vocab,
        segmenter_train_seconds=seg_sec,
        shuffle_seed=shuf_seed,
    )


def _build_historical_stage2_job(
    spec: Stage2JobSpec,
    store: DatasetStore,
    ref_cache: dict[str, _RefTuple],
    inv_cache: dict[str, _FixedInvTuple],
    *,
    source_tree_sha256: str,
    git_head: str,
    starts_override: int | None,
    max_updates_override: int | None,
    wave_size_override: int | None,
) -> V2Stage2OptionAJob:
    raw_ds = store.historical(spec.regime)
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
    seg_vocab: int | None = None
    seg_sec: float | None = None
    if spec.arm == "sp_unigram_mdl":
        seg, _ = fit_unigram_for_policy(ds.train_passages, policy="mdl", max_width=4)
        tr_sp, _ = segment_passages(ds.train_passages, seg)
        va_sp, _ = segment_passages(ds.val_passages, seg)
        ev_sp, _ = segment_passages(ds.eval_passages, seg)
        ds = replace(
            ds, boundaries="codes", train_passages=tr_sp, val_passages=va_sp, eval_passages=ev_sp
        )
        seg_vocab = seg.vocab_size
        seg_sec = seg.train_seconds
    shuf_seed: int | None = None
    if spec.replicate is not None:
        shuf_seed = spec.search_seed + 1009 * (spec.replicate + 1)
        ds = replace(
            ds,
            train_passages=shuffle_ciphertext(ds.train_passages, ds.boundaries, shuf_seed),
            val_passages=shuffle_ciphertext(ds.val_passages, ds.boundaries, shuf_seed + 1),
        )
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
        ref_cache[spec.reference_selector] = _load_stage2_reference(spec.reference_selector)
    ref_words, ref_works, ref_h = ref_cache[spec.reference_selector]
    if len(ref_words) != spec.reference_word_cap:
        raise RuntimeError(
            f"{spec.job_id}: expected {spec.reference_word_cap} ref words, got {len(ref_words)}"
        )
    fixed_inv, fixed_alpha = _fixed_prose_inventory(spec.inventory_policy, inv_cache)
    max_span = _max_passage_span(
        (*ds.train_passages, *ds.val_passages, *ds.eval_passages), spec.boundaries
    )
    chunk_len = (
        spec.chunk_passages_len if spec.chunk_passages_len is not None else max(1000, max_span + 16)
    )
    cfg = _build_stage2_config(
        spec,
        max_code_len=eff_kc,
        passage_chunk_len=chunk_len,
        starts_override=starts_override,
        max_updates_override=max_updates_override,
        wave_size_override=wave_size_override,
    )
    return V2Stage2OptionAJob(
        spec=spec,
        control_dataset=None,
        noisy_bundle=None,
        historical_dataset=ds,
        reference_words=ref_words,
        reference_works=ref_works,
        fixed_reading_inventory=fixed_inv,
        fixed_alphabet=fixed_alpha,
        reference_hash=ref_h,
        work_boundaries_hash=compute_work_boundaries_hash(ref_words, ref_works),
        shared_code_weights=shared_w,
        secondary_shared_weights=sec_w,
        test_token_offsets=None,
        raw_test_passages=None,
        config=cfg,
        policy_hash=compute_v2_policy_hash(cfg),
        source_tree_sha256=source_tree_sha256,
        git_head=git_head,
        segmenter_vocab_size=seg_vocab,
        segmenter_train_seconds=seg_sec,
        shuffle_seed=shuf_seed,
    )


# === Per-wave packing ===


def _job_manifest_entry(job: V2Stage2OptionAJob, blob: bytes) -> dict[str, object]:
    sp = job.spec
    return {
        "wave": sp.wave,
        "kind": sp.kind,
        "regime": sp.regime,
        "arm": sp.arm,
        "boundaries": sp.boundaries,
        "max_code_length": job.config.max_code_length,
        "max_unit_length": job.config.max_unit_length,
        "starts": job.config.starts,
        "max_updates": job.config.max_updates,
        "wave_size": job.config.wave_size,
        "seed": job.config.seed,
        "timeout_s": sp.timeout_s,
        "host_ram_gib": sp.host_ram_gib,
        "reference_selector": sp.reference_selector,
        "reference_word_count": len(job.reference_words),
        "inventory_policy": sp.inventory_policy,
        "noise_rate_pct": sp.noise_rate_pct,
        "replicate": sp.replicate,
        "enable_replay": sp.enable_replay,
        "is_optional": sp.is_optional,
        "manuscript_targets": list(sp.manuscript_targets),
        "policy_hash": job.policy_hash,
        "job_blob_sha256": hashlib.sha256(blob).hexdigest(),
    }


def pack_stage2_wave(
    wave: Stage2WaveName,
    *,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> tuple[list[tuple[str, bytes]], dict[str, object]]:
    """Build and gzip-pack all jobs for one Stage 2 Option A wave.

    Examples:
        >>> callable(pack_stage2_wave)
        True
    """
    specs = specs_for_stage2_wave(wave)
    src_sha = compute_source_tree_sha256()
    git_head, git_dirty = read_git_revision()
    store = DatasetStore(build_paper_plan("paper"))
    ref_cache: dict[str, _RefTuple] = {}
    inv_cache: dict[str, _FixedInvTuple] = {}
    packed: list[tuple[str, bytes]] = []
    jobs_meta: dict[str, dict[str, object]] = {}
    for sp in specs:
        if sp.kind in ("group_a", "group_c_control"):
            job = _build_control_stage2_job(
                sp,
                store,
                source_tree_sha256=src_sha,
                git_head=git_head,
                starts_override=starts_override,
                max_updates_override=max_updates_override,
                wave_size_override=wave_size_override,
            )
        else:
            job = _build_historical_stage2_job(
                sp,
                store,
                ref_cache,
                inv_cache,
                source_tree_sha256=src_sha,
                git_head=git_head,
                starts_override=starts_override,
                max_updates_override=max_updates_override,
                wave_size_override=wave_size_override,
            )
        blob = gzip.compress(pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL), mtime=0)
        packed.append((sp.job_id, blob))
        jobs_meta[sp.job_id] = _job_manifest_entry(job, blob)
    manifest: dict[str, object] = {
        "schema": STAGE2_PACK_SCHEMA,
        "wave": wave,
        "job_count": len(packed),
        "reservation_usd": round(compute_stage2_reservation_usd(specs), 4),
        "expected_ledger_usd": round(compute_stage2_expected_ledger_usd(specs), 4),
        "expected_modal_usd_15s_oh": round(compute_stage2_expected_modal_usd(specs), 4),
        "reserved_oov_prob": RESERVED_OOV_PROB,
        "val_smoothing_codes": STAGE2_VAL_SMOOTHING,
        "source_tree_sha256": src_sha,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "jobs": jobs_meta,
    }
    return packed, manifest


def write_stage2_wave_pack(
    out_dir: Path,
    wave: Stage2WaveName,
    *,
    starts_override: int | None = None,
    max_updates_override: int | None = None,
    wave_size_override: int | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Write one Stage 2 wave ``.pkl`` pack and verified ``.manifest.json`` sidecar."""
    packed, manifest = pack_stage2_wave(
        wave,
        starts_override=starts_override,
        max_updates_override=max_updates_override,
        wave_size_override=wave_size_override,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"stage2_wave{wave_file_slug(wave)}_pack.pkl"
    out_path.write_bytes(pickle.dumps(packed, protocol=pickle.HIGHEST_PROTOCOL))
    manifest["pack_bytes_sha256"] = file_sha256(out_path)
    manifest["pack_size_bytes"] = out_path.stat().st_size
    man_path = out_path.with_suffix(out_path.suffix + ".manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_path, man_path, manifest


# === Execution, memory statistics, and grading ===


def _memory_statistics(device: Device) -> dict[str, object]:
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = (
        float(rss_raw) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(rss_raw) / 1024.0
    )
    gpu_alloc: float | None = None
    gpu_res: float | None = None
    if device == "cuda" and torch.cuda.is_available():
        gpu_alloc = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        gpu_res = round(float(torch.cuda.max_memory_reserved()) / (1024.0 * 1024.0), 2)
    return {
        "host_peak_rss_mb": round(rss_mb, 2),
        "gpu_peak_allocated_mb": gpu_alloc,
        "gpu_peak_reserved_mb": gpu_res,
    }


def _common_header(
    job: V2Stage2OptionAJob,
    sol: CipherSolution,
    *,
    device: Device,
    worker_src: str,
    blob_sha256: str,
    val_positions: int,
) -> dict[str, object]:
    sp = job.spec
    bp = sol.wall2_params
    best_sum = sol.summaries[sol.best_start]
    best_cert = (
        sol.wall2_certificates[sol.best_start]
        if sol.best_start < len(sol.wall2_certificates)
        else None
    )
    alpha_h, lm_h = compute_lm_and_alphabet_hashes(sol)
    val_sc = float(sol.val_score) if (sol.val_scorable and math.isfinite(sol.val_score)) else None
    denom = float(max(1, val_positions)) * math.log(2.0)
    val_bpp = None if val_sc is None else val_sc / denom
    val_bpg = None if val_bpp is None else -val_bpp
    return {
        "job_id": sp.job_id,
        "group": "stage2_optiona",
        "wave": sp.wave,
        "kind": sp.kind,
        "regime": sp.regime,
        "arm": sp.arm,
        "manuscript_targets": list(sp.manuscript_targets),
        "device": device,
        "v1_run_id": sp.v1_run_id,
        "key_seed": sp.key_seed,
        "search_seed": sp.search_seed,
        "noise_rate_pct": sp.noise_rate_pct,
        "noise_seed": sp.noise_seed if sp.noise_rate_pct > 0 else None,
        "replicate": sp.replicate,
        "shuffle_seed": job.shuffle_seed,
        "boundaries": sp.boundaries,
        "max_code_length": job.config.max_code_length,
        "max_unit_length": job.config.max_unit_length,
        "lm_order": job.config.lm_order,
        "regularization": job.config.regularization,
        "allow_nulls": job.config.allow_nulls,
        "reference_selector": sp.reference_selector,
        "reference_word_count": len(job.reference_words),
        "reference_hash": job.reference_hash,
        "work_boundaries_hash": job.work_boundaries_hash,
        "inventory_policy": sp.inventory_policy,
        "alphabet_hash": alpha_h,
        "lm_hash": lm_h,
        "ortho_fold": sp.ortho_fold,
        "escape_mode": sp.escape_mode,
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
        "val_score": val_sc,
        "val_scored_positions": val_positions,
        "val_bits_per_glyph": val_bpg,
        "val_bits_per_position": val_bpp,
        "val_atomic_floor_bpg": _round_opt(sol.val_atomic_floor_bpg, 5),
        "train_objective": _round_opt(sol.train_objective, 6),
        "best_start": sol.best_start,
        "best_start_status": best_sum.status,
        "best_kkt_gap": _round_opt(best_sum.kkt_gap, 8),
        "best_dual_gap_sum": _round_opt(best_sum.dual_gap_sum, 8),
        "training_order_resolved": sol.training_order_resolved,
        "certificate_scope": None if best_cert is None else best_cert.certificate_scope,
        "start_status_counts": dict(sorted(Counter(s.status for s in sol.summaries).items())),
        "learned_p_mark": None if bp is None else _round_opt(float(bp.p_mark), 4),
        "learned_rho_escape": None if bp is None else _round_opt(float(bp.rho_escape), 4),
        "learned_rho_null_mid": None if bp is None else _round_opt(float(bp.rho_null_mid), 4),
        "learned_rho_null_space": None if bp is None else _round_opt(float(bp.rho_null_space), 4),
        "segmenter_vocab_size": job.segmenter_vocab_size,
        "segmenter_train_seconds": _round_opt(job.segmenter_train_seconds, 3),
        "wall_seconds": round(sol.wall_seconds, 3),
        "fit_wall_seconds": round(sol.fit_wall_seconds, 3),
        "warnings": list(sol.warnings),
        **_memory_statistics(device),
    }


def _grade_control_paths(
    job: V2Stage2OptionAJob,
    ds: ControlDataset,
    train_paths: Sequence[Sequence[tuple[str, str]]],
    eval_paths: Sequence[Sequence[tuple[str, str]]],
) -> tuple[dict[str, object], float | None]:
    pred_spans = spans_from_paths(
        eval_paths, boundaries=job.spec.boundaries, token_offsets=job.test_token_offsets
    )
    fmap = freeze_training_code_map(train_paths)
    b_app = job.spec.boundaries == "hidden" or job.spec.arm == "sp_unigram_mdl"
    if job.noisy_bundle is not None:
        ng = grade_noisy_solution(
            job.noisy_bundle,
            pred_spans,
            frozen_train_map=fmap,
            boundary_applicable=b_app,
        )
        occ = ng.occurrence
        return (
            {
                "exact_accuracy": _round_opt(occ.exact_original_accuracy),
                "exact_intact_accuracy": _round_opt(occ.exact_intact_accuracy),
                "nonempty_accuracy": _round_opt(occ.original_nonnull_accuracy),
                "null_accuracy": _round_opt(occ.original_null_accuracy),
                "exact_matched": occ.original_matched,
                "exact_gold_total": occ.original_total,
                "boundary_f1": _round_opt(ng.boundary.f1),
                "cer": _round_opt(ng.cer.cer),
                "cer_unread_predictions": ng.cer.unread_predictions,
                "key_type_accuracy": _round_opt(ng.key.type_accuracy),
                "key_token_accuracy": _round_opt(ng.key.token_weighted_accuracy),
                "noisy_occurrence_counts": asdict(occ),
            },
            occ.exact_original_accuracy,
        )
    grade = grade_solution_paths(
        ds.test_gold,
        pred_spans,
        doc_lengths=ds.test_doc_lengths,
        frozen_train_map=fmap,
        boundary_applicable=b_app,
    )
    return (
        {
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
        },
        grade.occurrence.exact_accuracy,
    )


def _execute_control_stage2(
    job: V2Stage2OptionAJob, *, device: Device, worker_src: str, blob_sha256: str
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
        fixed_reading_inventory=job.fixed_reading_inventory,
        fixed_alphabet=job.fixed_alphabet,
    )
    eval_paths = _sanitize_paths(sol.paths, fold_space_mark_to_null=False)
    train_paths = _sanitize_paths(sol.train_paths, fold_space_mark_to_null=False)
    cov = _coverage_stats(train_p, ds.val_passages, ds.test_passages, sol, job.spec.boundaries)
    offsets_ok = True
    if job.test_token_offsets is not None:
        assert job.raw_test_passages is not None
        offsets_ok = _verify_segmented_offsets(
            job.raw_test_passages, eval_paths, job.test_token_offsets
        )
    val_pos = count_boundary_positions(ds.val_passages, job.spec.boundaries)
    grade_fields, prim_val = _grade_control_paths(job, ds, train_paths, eval_paths)
    replay_extra: dict[str, object] = {}
    if job.spec.enable_replay:

        def _grade_s(idx: int) -> dict[str, float | None]:
            tr_i = _sanitize_paths(
                decode_solution_start(sol, idx, train_p, job.reference_words, cfg),
                fold_space_mark_to_null=False,
            )
            ev_i = _sanitize_paths(
                decode_solution_start(sol, idx, ds.test_passages, job.reference_words, cfg),
                fold_space_mark_to_null=False,
            )
            _, p_val = _grade_control_paths(job, ds, tr_i, ev_i)
            return {"primary": p_val}

        replay_extra["stage2_replay"] = compute_stage2_replay_summary(
            sol,
            val_positions=val_pos,
            reported_primary_metric=prim_val,
            grade_start=_grade_s,
            is_group_b=False,
        )
    cons_extra = compute_separated_consensus(sol) if job.spec.compute_consensus else {}
    return {
        **_common_header(
            job,
            sol,
            device=device,
            worker_src=worker_src,
            blob_sha256=blob_sha256,
            val_positions=val_pos,
        ),
        **cov,
        "offsets_aligned": offsets_ok,
        **grade_fields,
        "eval_reading_length_histogram": reading_length_histogram(sol.paths),
        **cons_extra,
        **replay_extra,
    }


def _secondary_key_grades_dict(
    sec_grades: Mapping[str, object],
) -> dict[str, dict[str, object]] | None:
    if not sec_grades:
        return None
    from .historical import HistoricalKeyGrade
    from .job_payloads import key_grade_payload

    out: dict[str, dict[str, object]] = {}
    for name, kg in sec_grades.items():
        if isinstance(kg, HistoricalKeyGrade):
            ser = key_grade_payload(kg)
            if ser is not None:
                out[name] = ser
    return out or None


def _excerpts_list(ds: HistoricalDataset, sol: CipherSolution) -> list[dict[str, object]]:
    excerpts = _extract_all_excerpts(ds, sol)
    return [
        {
            "excerpt_id": ex.excerpt_id,
            "coordinates": ex.coordinates,
            "split": ex.split,
            "line_indices": list(ex.line_indices),
            "line_labels": list(ex.line_labels),
            "line_splits": list(ex.line_splits),
            "raw_ciphertext": list(ex.raw_ciphertext),
            "raw_decoded_lines": list(ex.raw_decoded_lines),
            "raw_decoded_joined": ex.raw_decoded_joined,
            "raw_decoded_slice": ex.raw_decoded_slice,
        }
        for ex in excerpts
    ]


def _execute_historical_stage2(
    job: V2Stage2OptionAJob, *, device: Device, worker_src: str, blob_sha256: str
) -> dict[str, object]:
    ds = job.historical_dataset
    assert ds is not None
    chunk_lim = job.spec.chunk_passages_len
    if chunk_lim is not None:
        tr_in, tr_cnt = chunk_passages_with_counts(ds.train_passages, ds.boundaries, chunk_lim)
        va_in, va_cnt = chunk_passages_with_counts(ds.val_passages, ds.boundaries, chunk_lim)
        ev_in, ev_cnt = chunk_passages_with_counts(ds.eval_passages, ds.boundaries, chunk_lim)
    else:
        tr_in, va_in, ev_in = ds.train_passages, ds.val_passages, ds.eval_passages
        tr_cnt = va_cnt = ev_cnt = ()
    cfg = replace(job.config, device=device)
    sol = solve_cipher(
        tr_in,
        job.reference_words,
        val_ciphertext=va_in,
        eval_ciphertext=ev_in,
        config=cfg,
        decode_train=True,
        reference_works=job.reference_works,
        fixed_reading_inventory=job.fixed_reading_inventory,
        fixed_alphabet=job.fixed_alphabet,
    )
    tr_paths = (
        reconstruct_chunked_paths(sol.train_paths, tr_cnt)
        if chunk_lim is not None
        else sol.train_paths
    )
    va_paths = (
        reconstruct_chunked_paths(sol.val_paths, va_cnt) if chunk_lim is not None else sol.val_paths
    )
    ev_paths = reconstruct_chunked_paths(sol.paths, ev_cnt) if chunk_lim is not None else sol.paths
    sol_rec = replace(sol, train_paths=tr_paths, val_paths=va_paths, paths=ev_paths)
    cov = _coverage_stats(
        ds.train_passages, ds.val_passages, ds.eval_passages, sol_rec, job.spec.boundaries
    )
    tr_m = _sanitize_paths(tr_paths, fold_space_mark_to_null=True)
    va_m = _sanitize_paths(va_paths, fold_space_mark_to_null=True)
    ev_m = _sanitize_paths(ev_paths, fold_space_mark_to_null=True)
    tr_raw = _sanitize_paths(tr_paths, fold_space_mark_to_null=False)
    ev_raw = _sanitize_paths(ev_paths, fold_space_mark_to_null=False)
    pgrade = grade_historical_paths(
        ds,
        tr_m,
        ev_m,
        val_paths=va_m,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        shared_code_weights=job.shared_code_weights or None,
        secondary_shared_weights=job.secondary_shared_weights or None,
    )
    rgrade = grade_historical_paths(
        ds,
        tr_raw,
        ev_raw,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        shared_code_weights=job.shared_code_weights or None,
        secondary_shared_weights=job.secondary_shared_weights or None,
    )
    kg = pgrade.key_grade
    rkg = rgrade.key_grade
    val_pos = count_boundary_positions(ds.val_passages, job.spec.boundaries)
    prim_metric = (
        kg.type_accuracy_orth
        if kg is not None
        else (None if pgrade.witness_cer_orth is None else max(0.0, 1.0 - pgrade.witness_cer_orth))
    )
    replay_extra: dict[str, object] = {}
    if job.spec.enable_replay:

        def _grade_hist_start(idx: int) -> dict[str, float | None]:
            tr_i = decode_solution_start(sol, idx, tr_in, job.reference_words, cfg)
            ev_i = decode_solution_start(sol, idx, ev_in, job.reference_words, cfg)
            if chunk_lim is not None:
                tr_i = reconstruct_chunked_paths(tr_i, tr_cnt)
                ev_i = reconstruct_chunked_paths(ev_i, ev_cnt)
            pg_i = grade_historical_paths(
                ds,
                _sanitize_paths(tr_i, fold_space_mark_to_null=True),
                _sanitize_paths(ev_i, fold_space_mark_to_null=True),
                admitted_codes=sol.codes,
                admitted_units=sol.units,
                shared_code_weights=job.shared_code_weights or None,
            )
            kg_i = pg_i.key_grade
            p_i = (
                kg_i.type_accuracy_orth
                if kg_i is not None
                else (
                    None if pg_i.witness_cer_orth is None else max(0.0, 1.0 - pg_i.witness_cer_orth)
                )
            )
            return {
                "primary": p_i,
                "key_shared_accuracy_orth": None
                if kg_i is None
                else kg_i.shared_weighted_accuracy_orth,
                "witness_cer_orth": pg_i.witness_cer_orth,
            }

        replay_extra["stage2_replay"] = compute_stage2_replay_summary(
            sol,
            val_positions=val_pos,
            reported_primary_metric=prim_metric,
            grade_start=_grade_hist_start,
            is_group_b=True,
        )
    cons_extra = compute_separated_consensus(sol_rec) if job.spec.compute_consensus else {}
    excerpts_extra: dict[str, object] = (
        {"excerpts": _excerpts_list(ds, sol_rec)}
        if (job.spec.replicate is None and ds.excerpt_specs)
        else {}
    )
    total_ev = max(1, sum(len(p) for p in ev_paths))
    raw_esc = sum(1 for p in ev_paths for _, r in p if r == "#")
    raw_mark = sum(1 for p in ev_paths for _, r in p if r == "_")
    return {
        **_common_header(
            job,
            sol_rec,
            device=device,
            worker_src=worker_src,
            blob_sha256=blob_sha256,
            val_positions=val_pos,
        ),
        **cov,
        "dataset_name": ds.name,
        "train_passages_reconstructed": len(tr_paths),
        "val_passages_reconstructed": len(va_paths),
        "eval_passages_reconstructed": len(ev_paths),
        "key_type_accuracy_orth": None if kg is None else _round_opt(kg.type_accuracy_orth),
        "key_token_accuracy_orth": None
        if kg is None
        else _round_opt(kg.token_weighted_accuracy_orth),
        "key_shared_accuracy_orth": None
        if kg is None
        else _round_opt(kg.shared_weighted_accuracy_orth),
        "key_matched_types_orth": None if kg is None else kg.matched_types_orth,
        "key_gradable_types": None if kg is None else kg.gradable_types,
        "key_representable_types": None if kg is None else kg.representable_types,
        "key_matched_null_types": None if kg is None else kg.matched_null_types,
        "key_witness_null_types": None if kg is None else kg.witness_null_types,
        "key_false_positive_null_types": None if kg is None else kg.false_positive_null_types,
        "key_direct_null_matched_types": None if rkg is None else rkg.matched_null_types,
        "key_direct_null_false_positives": None if rkg is None else rkg.false_positive_null_types,
        **_direct_null_group_breakdown(
            ds,
            rgrade.frozen_train_map,
            merged_train_map=pgrade.frozen_train_map,
            admitted_codes=sol.codes,
        ),
        "secondary_key_grades": _secondary_key_grades_dict(pgrade.secondary_key_grades),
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
        "eval_reading_length_histogram": reading_length_histogram(ev_paths),
        **cons_extra,
        **excerpts_extra,
        **replay_extra,
    }


def run_one_stage2_optiona_job(
    bundle_gz: bytes, *, device: Device = "cuda", verify_source_hash: bool = True
) -> dict[str, object]:
    """Unpack, verify provenance, execute, and grade one Stage 2 Option A job.

    Examples:
        >>> callable(run_one_stage2_optiona_job)
        True
    """
    worker_src = compute_source_tree_sha256()
    blob_sha = hashlib.sha256(bundle_gz).hexdigest()
    raw: object = pickle.loads(gzip.decompress(bundle_gz))
    assert isinstance(raw, V2Stage2OptionAJob)
    if verify_source_hash and raw.source_tree_sha256 != worker_src:
        raise RuntimeError(
            f"Worker source_tree_sha256 mismatch on {raw.spec.job_id}: "
            f"worker={worker_src[:12]} != pack={raw.source_tree_sha256[:12]}"
        )
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if raw.spec.kind in ("group_a", "group_c_control"):
        payload = _execute_control_stage2(
            raw, device=device, worker_src=worker_src, blob_sha256=blob_sha
        )
    else:
        payload = _execute_historical_stage2(
            raw, device=device, worker_src=worker_src, blob_sha256=blob_sha
        )
    clean = sanitize_json_value(payload)
    assert _is_obj_dict(clean)
    return clean


# === Local CPU preflight and CLI ===


def _preflight_one_worker(
    args: tuple[str, bytes, str, str],
) -> tuple[dict[str, object], list[str]]:
    job_id, blob, src_sha, git_head = args
    res = run_one_stage2_optiona_job(blob, device="cpu", verify_source_hash=True)
    errs = verify_stage2_receipt_dict(
        res,
        job_id=job_id,
        expected_source_tree_sha256=src_sha,
        expected_git_head=git_head,
        expected_device="cpu",
        require_production_schedule=False,
    )
    row: dict[str, object] = {
        "job_id": job_id,
        "wave": res["wave"],
        "boundaries": res["boundaries"],
        "num_codes": res["num_codes"],
        "num_units": res["num_units"],
        "inventory_hash": res["inventory_hash"],
        "val_oov_tokens": res["val_oov_tokens"],
        "eval_oov_tokens": res["eval_oov_tokens"],
        "eval_unread_tokens": res["eval_unread_tokens"],
        "train_complete_coverage": res["train_complete_coverage"],
        "val_complete_coverage": res["val_complete_coverage"],
        "eval_complete_coverage": res["eval_complete_coverage"],
        "val_scorable": res["val_scorable"],
        "val_score": res["val_score"],
        "wall_seconds": res["wall_seconds"],
        "host_peak_rss_mb": res["host_peak_rss_mb"],
        "errors": errs,
    }
    return row, [f"{job_id}: {e}" for e in errs]


def run_stage2_wave_preflight(
    wave: Stage2WaveName,
    *,
    starts: int = 2,
    max_updates: int = 1,
    wave_size: int = 2,
    workers: int = 1,
) -> dict[str, object]:
    """Run a $0 local CPU end-to-end preflight across EVERY job in ``wave``."""
    packed, manifest = pack_stage2_wave(
        wave,
        starts_override=starts,
        max_updates_override=max_updates,
        wave_size_override=wave_size,
    )
    src_sha = str(manifest["source_tree_sha256"])
    git_head = str(manifest["git_head"])
    tasks = [(jid, blob, src_sha, git_head) for jid, blob in packed]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_preflight_one_worker, tasks))
    else:
        results = [_preflight_one_worker(t) for t in tasks]
    rows = [r for r, _ in results]
    errors = [e for _, elist in results for e in elist]
    return {
        "schema": STAGE2_PREFLIGHT_SCHEMA,
        "wave": wave,
        "passed": len(errors) == 0,
        "source_tree_sha256": src_sha,
        "git_head": git_head,
        "git_dirty": manifest["git_dirty"],
        "preflight_schedule": {
            "starts": starts,
            "max_updates": max_updates,
            "wave_size": wave_size,
        },
        "reservation_usd": manifest["reservation_usd"],
        "expected_ledger_usd": manifest["expected_ledger_usd"],
        "job_count": len(rows),
        "errors": errors,
        "jobs": rows,
    }


def _resolve_waves_arg(wave_arg: str) -> tuple[Stage2WaveName, ...]:
    if wave_arg == "core":
        return STAGE2_CORE_WAVES
    if wave_arg == "all":
        return STAGE2_ALL_WAVES
    if wave_arg in STAGE2_ALL_WAVES:
        for w in STAGE2_ALL_WAVES:
            if w == wave_arg:
                return (w,)
    raise ValueError(f"Unknown wave {wave_arg!r}; expected core, all, or one of {STAGE2_ALL_WAVES}")


def _cmd_pack(out_dir: Path, wave_arg: str) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    reuse_man = build_stage2_reuse_manifest_dict(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_p = out_dir / "stage2_reuse_manifest.json"
    reuse_p.write_text(json.dumps(reuse_man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for w in _resolve_waves_arg(wave_arg):
        p_out, m_out, man = write_stage2_wave_pack(out_dir, w)
        sz_mb = p_out.stat().st_size / (1024.0 * 1024.0)
        exp_l = man["expected_ledger_usd"]
        res_u = man["reservation_usd"]
        print(
            f"[packed {w}] {p_out.name} ({sz_mb:.2f} MiB, {man['job_count']} jobs, "
            f"exp_ledger=${exp_l}, res=${res_u}) -> {m_out.name}"
        )
    return 0


def _cmd_preflight(
    out_dir: Path, wave_arg: str, starts: int, max_updates: int, workers: int
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    any_fail = False
    for w in _resolve_waves_arg(wave_arg):
        rep = run_stage2_wave_preflight(
            w, starts=starts, max_updates=max_updates, wave_size=starts, workers=workers
        )
        out_p = out_dir / f"preflight_wave{wave_file_slug(w)}_cpu_receipt.json"
        out_p.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        errs_raw = rep["errors"]
        n_err = len(errs_raw) if _is_obj_list(errs_raw) else -1
        print(
            f"[preflight {w}] passed={rep['passed']} jobs={rep['job_count']} "
            f"errors={n_err} -> {out_p.name}"
        )
        if rep["passed"] is not True:
            any_fail = True
    return 1 if any_fail else 0


def _cmd_audit_reuse() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    man = build_stage2_reuse_manifest_dict(repo_root)
    print(f"[reuse audit] OK: {man['reused_count']} immutable Pilot+Stage 1 receipts verified")
    for w in STAGE2_ALL_WAVES:
        sp = specs_for_stage2_wave(w)
        mod_u = compute_stage2_expected_modal_usd(sp)
        led_u = compute_stage2_expected_ledger_usd(sp)
        res_u = compute_stage2_reservation_usd(sp)
        print(
            f"  wave {w:6s}: {len(sp):3d} jobs | modal~${mod_u:6.2f} "
            f"| ledger=${led_u:6.2f} | res=${res_u:6.2f}"
        )
    core = specs_for_stage2_wave("core")
    all_s = specs_for_stage2_wave("all")
    print(
        f"  CORE (+prior ${PRIOR_V2_SPEND_USD:.2f}): {len(core)} jobs | "
        f"ledger=${PRIOR_V2_SPEND_USD + compute_stage2_expected_ledger_usd(core):.2f} | "
        f"res=${PRIOR_V2_SPEND_USD + compute_stage2_reservation_usd(core):.2f}"
    )
    print(
        f"  ALL  (+prior ${PRIOR_V2_SPEND_USD:.2f}): {len(all_s)} jobs | "
        f"ledger=${PRIOR_V2_SPEND_USD + compute_stage2_expected_ledger_usd(all_s):.2f} | "
        f"res=${PRIOR_V2_SPEND_USD + compute_stage2_reservation_usd(all_s):.2f}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Stage 2 Option A packing, CPU preflight, and reuse auditing."""
    ap = argparse.ArgumentParser(description="Stage 2 Option A unified v2 harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_pack = sub.add_parser("pack")
    p_pack.add_argument("--wave", default="all")
    p_pack.add_argument("--out-dir", default="v2-stage2-optiona-h100")
    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--wave", default="all")
    p_pre.add_argument("--out-dir", default="v2-stage2-optiona-h100")
    p_pre.add_argument("--starts", type=int, default=2)
    p_pre.add_argument("--max-updates", type=int, default=1)
    p_pre.add_argument("--workers", type=int, default=4)
    sub.add_parser("audit-reuse")
    ns = ap.parse_args(argv)
    if ns.cmd == "pack":
        return _cmd_pack(Path(ns.out_dir), str(ns.wave))
    if ns.cmd == "preflight":
        return _cmd_preflight(
            Path(ns.out_dir), str(ns.wave), int(ns.starts), int(ns.max_updates), int(ns.workers)
        )
    return _cmd_audit_reuse()


if __name__ == "__main__":
    raise SystemExit(main())
