"""Dataset store, bundle packing, and single-job execution dispatch for paper runs.

Supports both legacy ``reproduce.py`` profiles (``smoke``, ``mini``, ``candidate-c``)
and the modular replication profiles (``paper``, ``verify``), including single-letter
Lampeter controls, 100k reference capping, GerManC 48/122, event-level noise corruption,
explicit historical ``(K_c, K_p)`` widths, ``Unigram -> EM`` on hidden historical ciphers,
individual shuffle replicate jobs, and Figure 5a 100-start scatter profiling.

File map:
- Dataset cache: ``DatasetStore``.
- Bundle packing: ``job_bundle_key_and_payload``, ``build_per_job_bundles``,
  ``pack_resolved_job_bundle``.
- Single-job dispatch: ``run_single_job``, ``run_resolved_em_job``.
"""

from __future__ import annotations

import gzip
import json
import pickle
import warnings
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Final

from attrs import evolve as replace

from cipher_methods.fast_gpu.engine import Device
from cipher_methods.fast_gpu.ngram import BoundaryMode
from cipher_methods.fast_gpu.sdk import (
    CipherConfig,
    CipherSolution,
    consensus_code_pins,
    shuffle_ciphertext,
)

from .baselines import (
    BaselineRunResult,
    evaluate_cohort_starts,
    run_joint_solver,
    run_known_boundaries_control,
    run_known_key_control,
    run_known_key_em_diagnostic,
    run_segment_then_solve,
    segment_passages,
    train_bpe_segmenter,
    train_sentencepiece_segmenter,
    train_unigram_segmenter,
)
from .ceilings import (
    CeilingReport,
    aligned_spans_from_offsets,
    compute_em_ceiling,
    compute_grade_b_single_letter_ceiling,
    surviving_original_spans,
)
from .controls import (
    ControlDataset,
    build_germanc_homophonic_control,
    build_planted_lampeter_control,
    load_naibbe_pliny_control,
)
from .extra_inputs import (
    compute_shared_witness_weights,
    load_english_modern_100k,
    load_goertz_r4350,
)
from .hard_controls import (
    build_lampeter6_control,
    build_lampeter7_control,
    fit_unigram_for_policy,
)
from .historical import (
    HistoricalDataset,
    ReferenceKind,
    load_acciaiuoli_1757,
    load_bazin_1573,
    load_biglia_1565,
    load_borg,
    load_branicki_446_grade_c,
    load_ceva_francia346,
    load_copiale,
    load_cosimo_1538_grade_c,
    load_francia32_r5613_r5621,
    load_historical_reference,
    load_morosini_r31,
    load_nunzio_1736,
    load_pallotto_1628,
    load_sforza_r5521_p2,
    load_sforza_record,
    load_zodiac_408,
    run_historical_benchmark,
)
from .job_payloads import (
    baseline_payload,
    cipher_cfg_for_job,
    diag_payload,
    historical_payload,
    is_obj_dict,
    is_obj_tuple,
    job_identity,
    mean_length_for_job,
    round_opt,
)
from .metrics import OccurrenceSpan, freeze_training_code_map, spans_from_paths
from .noise import NoisyControlBundle, corrupt_control, grade_noisy_solution
from .operating_boundary import BoundaryCell, build_operating_boundary_cell
from .suite import ReproPlan, RunJobSpec

# === Constants and helpers ===

_SINGLE_LETTER_UNITS: Final[tuple[str, ...]] = tuple("abcdefghijklmnopqrstuvwxyz")

_SEGMENTED_CONTROL_ARMS: Final[frozenset[str]] = frozenset(
    (
        "seg_unigram",
        "segment_then_solve",
        "seg_bpe",
        "sp_unigram_std",
        "sp_unigram_w4",
        "sp_unigram_mdl",
        "sp_bpe_std",
        "sp_bpe_w4",
    )
)

_JOINT_CONTROL_ARMS: Final[frozenset[str]] = frozenset(
    (
        "joint_em",
        "anchor_solved",
        "anchor_shuffle",
        "scatter_order2",
        "scatter_order6",
        "sensitivity_1k",
        "eff_fixed_oracle_L",
        "eff_full",
        "eff_no_escape",
        "eff_pr1_inner5",
        "fixed_null_0",
        "length_off",
        "mdl_flat_dirichlet",
        "order2",
        "pr1_off",
        "scalar_pr1_stratified",
        "real",
        "shuf",
    )
)


def _slice_naibbe_2400(full_naibbe: ControlDataset) -> ControlDataset:
    tr_gold = tuple(s for s in full_naibbe.train_gold if s.end <= 2400)
    tr_ct = full_naibbe.train_passages[0][: tr_gold[-1].end]
    va_gold = tuple(s for s in full_naibbe.val_gold if s.end <= 600)
    va_ct = full_naibbe.val_passages[0][: va_gold[-1].end]
    te_gold = tuple(s for s in full_naibbe.test_gold if s.end <= 600)
    te_ct = full_naibbe.test_passages[0][: te_gold[-1].end]
    stats = {
        "train_glyphs": len(tr_ct),
        "val_glyphs": len(va_ct),
        "test_glyphs": len(te_ct),
        "train_elem_events": len(tr_gold),
        "val_elem_events": len(va_gold),
        "test_elem_events": len(te_gold),
        "train_true_mean_length": round(len(tr_ct) / float(len(tr_gold)), 4),
        "test_max_elem_width": max(s.end - s.start for s in te_gold),
        "caesar_ref_words": len(full_naibbe.reference_words),
    }
    return replace(
        full_naibbe,
        name="naibbe_pliny_slice_2400",
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(te_ct)},
        realized_stats=stats,
    )


def _spaced_passages_from_gold(
    gold_spans: Sequence[OccurrenceSpan], n_docs: int
) -> tuple[str, ...]:
    by_doc: dict[int, list[OccurrenceSpan]] = {i: [] for i in range(n_docs)}
    for sp in gold_spans:
        by_doc.setdefault(sp.document, []).append(sp)
    out: list[str] = []
    for doc_id in range(n_docs):
        ordered = sorted(by_doc[doc_id], key=lambda s: (s.start, s.end))
        out.append(" ".join(s.code for s in ordered))
    return tuple(out)


def _convert_control_to_given_codes(ds: ControlDataset) -> ControlDataset:
    if ds.boundaries == "codes":
        return ds
    return replace(
        ds,
        boundaries="codes",
        train_passages=_spaced_passages_from_gold(ds.train_gold, len(ds.train_passages)),
        val_passages=_spaced_passages_from_gold(ds.val_gold, len(ds.val_passages)),
        test_passages=_spaced_passages_from_gold(ds.test_gold, len(ds.test_passages)),
    )


def _apply_ref_cap(ds: ControlDataset, cap: int | None) -> ControlDataset:
    if cap is None or len(ds.reference_words) <= cap:
        return ds
    return replace(ds, reference_words=ds.reference_words[:cap])


def _control_cache_key(
    regime: str,
    key_seed: int,
    null_rate: float,
    *,
    single_letter: bool = False,
    boundaries: BoundaryMode | None = None,
    total_codes: int | None = None,
    event_counts: tuple[int, int, int] | None = None,
    reference_word_cap: int | None = None,
    train_nonnull_events: int | None = None,
    use_dev_pool: bool = False,
) -> str:
    if (
        not single_letter
        and boundaries is None
        and total_codes is None
        and event_counts is None
        and reference_word_cap is None
        and train_nonnull_events is None
        and not use_dev_pool
        and null_rate == 0.0
        and regime not in ("lampeter6", "lampeter7")
    ):
        return f"{regime}:k{key_seed}"
    ev_tag = "plan" if event_counts is None else "x".join(str(x) for x in event_counts)
    n_tag = float(null_rate).hex()
    base = (
        f"{regime}:k{key_seed}:n{n_tag}:sl{int(single_letter)}:"
        f"b{boundaries or 'def'}:tc{total_codes or 0}:ev{ev_tag}:rc{reference_word_cap or 0}"
    )
    if train_nonnull_events is not None:
        base += f":tn{train_nonnull_events}"
    if use_dev_pool:
        base += ":dev1"
    return base


def _want_given_codes_for_job(job: RunJobSpec) -> BoundaryMode | None:
    is_lamp = job.regime.startswith(("lampeter_", "lampeter6", "lampeter7"))
    if (
        is_lamp
        and job.boundaries == "codes"
        and job.arm not in _SEGMENTED_CONTROL_ARMS
        and job.arm != "known_boundaries"
    ):
        return "codes"
    return None


# === Dataset cache ===


class DatasetStore:
    """Lazy cache of constructed controls and historical datasets for one run.

    Examples:
        >>> callable(DatasetStore)
        True
    """

    def __init__(
        self,
        plan: ReproPlan,
        preloaded: Mapping[str, object] | None = None,
    ) -> None:
        self._plan = plan
        self._controls: dict[str, ControlDataset] = {}
        self._cells: dict[str, BoundaryCell] = {}
        self._historical: dict[str, HistoricalDataset] = {}
        self._refs: dict[str, tuple[str, ...]] = {}
        if preloaded is not None:
            self._hydrate(preloaded)

    def _hydrate(self, raw: Mapping[str, object]) -> None:
        self._hydrate_controls(raw.get("controls"))
        self._hydrate_cells(raw.get("cells"))
        self._hydrate_historical(raw.get("historical"))
        self._hydrate_refs(raw.get("refs"))

    def _hydrate_controls(self, raw: object) -> None:
        if not is_obj_dict(raw):
            return
        for k, v in raw.items():
            if isinstance(v, ControlDataset):
                self._controls[k] = v

    def _hydrate_cells(self, raw: object) -> None:
        if not is_obj_dict(raw):
            return
        for k, v in raw.items():
            if isinstance(v, BoundaryCell):
                self._cells[k] = v

    def _hydrate_historical(self, raw: object) -> None:
        if not is_obj_dict(raw):
            return
        for k, v in raw.items():
            if isinstance(v, HistoricalDataset):
                self._historical[k] = v

    def _hydrate_refs(self, raw: object) -> None:
        if not is_obj_dict(raw):
            return
        for k, v in raw.items():
            if is_obj_tuple(v):
                self._refs[k] = tuple(str(x) for x in v)

    def export_payload(self) -> dict[str, object]:
        """Return a pickle-safe dict of all cached datasets."""
        return {
            "controls": dict(self._controls),
            "cells": dict(self._cells),
            "historical": dict(self._historical),
            "refs": dict(self._refs),
        }

    def control(
        self,
        regime: str,
        key_seed: int,
        null_rate: float,
        *,
        single_letter: bool = False,
        boundaries: BoundaryMode | None = None,
        total_codes: int | None = None,
        event_counts: tuple[int, int, int] | None = None,
        reference_word_cap: int | None = None,
        train_nonnull_events: int | None = None,
        use_dev_pool: bool = False,
    ) -> ControlDataset:
        """Load or construct a Grade-A control dataset."""
        key = _control_cache_key(
            regime,
            key_seed,
            null_rate,
            single_letter=single_letter,
            boundaries=boundaries,
            total_codes=total_codes,
            event_counts=event_counts,
            reference_word_cap=reference_word_cap,
            train_nonnull_events=train_nonnull_events,
            use_dev_pool=use_dev_pool,
        )
        if key in self._controls:
            return self._controls[key]
        ds = self._build_control(
            regime,
            key_seed,
            null_rate,
            single_letter=single_letter,
            boundaries=boundaries,
            total_codes=total_codes,
            event_counts=event_counts,
            reference_word_cap=reference_word_cap,
            train_nonnull_events=train_nonnull_events,
            use_dev_pool=use_dev_pool,
        )
        self._controls[key] = ds
        return ds

    def _build_control(
        self,
        regime: str,
        key_seed: int,
        null_rate: float,
        *,
        single_letter: bool,
        boundaries: BoundaryMode | None,
        total_codes: int | None,
        event_counts: tuple[int, int, int] | None,
        reference_word_cap: int | None,
        train_nonnull_events: int | None,
        use_dev_pool: bool,
    ) -> ControlDataset:
        if regime == "lampeter6":
            ev = self._plan.lampeter_events if event_counts is None else event_counts
            rc = 100_000 if reference_word_cap is None else reference_word_cap
            ds = build_lampeter6_control(
                key_seed=key_seed,
                null_rate=null_rate,
                event_counts=ev,
                use_dev_pool=use_dev_pool,
                reference_word_cap=rc,
            )
            return _convert_control_to_given_codes(ds) if boundaries == "codes" else ds
        if regime == "lampeter7":
            ds = build_lampeter7_control(
                key_seed=key_seed,
                null_rate=null_rate,
                train_nonnull_events=train_nonnull_events,
                use_dev_pool=use_dev_pool,
            )
            return _convert_control_to_given_codes(ds) if boundaries == "codes" else ds
        if regime.startswith("lampeter_"):
            ev = self._plan.lampeter_events if event_counts is None else event_counts
            gen_units = _SINGLE_LETTER_UNITS if single_letter else None
            ds = build_planted_lampeter_control(
                key_seed=key_seed,
                null_rate=null_rate,
                event_counts=ev,
                generator_units=gen_units,
                use_dev_pool=use_dev_pool,
            )
            if single_letter:
                ds = replace(ds, max_unit_length=1)
            if boundaries == "codes":
                ds = _convert_control_to_given_codes(ds)
            return _apply_ref_cap(ds, reference_word_cap)
        if regime.startswith("germanc"):
            ev = self._plan.germanc_events if event_counts is None else event_counts
            tc = 122 if total_codes is None else total_codes
            ds = build_germanc_homophonic_control(
                key_seed=key_seed, event_counts=ev, total_codes=tc
            )
            return _apply_ref_cap(ds, reference_word_cap)
        if regime == "naibbe_pliny":
            full_nb = load_naibbe_pliny_control()
            ds = _slice_naibbe_2400(full_nb) if self._plan.slice_naibbe else full_nb
            return _apply_ref_cap(ds, reference_word_cap)
        raise ValueError(f"Unsupported control regime: {regime}")

    def control_for_job(self, job: RunJobSpec) -> ControlDataset:
        """Resolve the clean ``ControlDataset`` configured for ``job``."""
        want_codes = _want_given_codes_for_job(job)
        return self.control(
            job.regime,
            job.key_seed,
            job.null_rate,
            single_letter=job.single_letter,
            boundaries=want_codes,
            total_codes=job.total_codes,
            event_counts=job.event_counts,
            reference_word_cap=job.reference_word_cap,
            train_nonnull_events=job.train_nonnull_events,
            use_dev_pool=job.use_dev_pool,
        )

    def cell(self, job: RunJobSpec) -> BoundaryCell:
        """Load or construct one Section 7.3 operating-limit cell."""
        if job.run_id in self._cells:
            return self._cells[job.run_id]
        raw_meta: object = json.loads(job.extra) if job.extra else {}
        assert is_obj_dict(raw_meta)
        nv_raw = raw_meta["target_nv"]
        h_raw = raw_meta["homophony"]
        shuf_raw = raw_meta["shuffled"]
        assert isinstance(nv_raw, (int, float))
        assert isinstance(h_raw, int)
        assert isinstance(shuf_raw, bool)
        raw_cell = build_operating_boundary_cell(
            target_nv=float(nv_raw),
            homophony=h_raw,
            key_seed=job.key_seed,
            shuffled=shuf_raw,
            boundaries=job.boundaries,
        )
        capped_ds = _apply_ref_cap(raw_cell.dataset, job.reference_word_cap)
        cell = replace(raw_cell, dataset=capped_ds)
        self._cells[job.run_id] = cell
        return cell

    def historical(self, regime: str) -> HistoricalDataset:
        """Load a Grade-B, Grade-C, or negative-control historical cipher dataset."""
        canon = "ceva" if regime == "ceva_francia346" else regime
        if canon in self._historical:
            return self._historical[canon]
        if regime in self._historical:
            return self._historical[regime]
        require_m40 = self._plan.profile in ("paper", "verify")
        loaders = {
            "morosini": lambda: load_morosini_r31(require_meister40=require_m40),
            "ceva": load_ceva_francia346,
            "francia32": load_francia32_r5613_r5621,
            "pallotto_1628": load_pallotto_1628,
            "nunzio_1736": load_nunzio_1736,
            "acciaiuoli_1757": load_acciaiuoli_1757,
            "sforza_r5488": lambda: load_sforza_record("R5488"),
            "sforza_r5579": lambda: load_sforza_record("R5579"),
            "bazin": load_bazin_1573,
            "zodiac_408": load_zodiac_408,
            "copiale": load_copiale,
            "borg": load_borg,
            "sforza_r5521_p2": load_sforza_r5521_p2,
            "cosimo_1538": load_cosimo_1538_grade_c,
            "branicki_446": load_branicki_446_grade_c,
            "biglia": load_biglia_1565,
            "goertz_r4350": load_goertz_r4350,
        }
        if canon not in loaders:
            raise ValueError(f"Unsupported historical regime: {regime}")
        ds = loaders[canon]()
        self._historical[canon] = ds
        return ds

    def reference(self, tag: str) -> tuple[str, ...]:
        """Load a named reference corpus word sequence."""
        if tag in self._refs:
            return self._refs[tag]
        if tag == "english_modern_100k":
            words = load_english_modern_100k(max_words=100_000)
            self._refs[tag] = words
            return words
        if tag == "italian_tuscan_prose":
            from .historical import load_italian_tuscan_prose_bundle

            words = load_italian_tuscan_prose_bundle(max_words=100_000).words
            self._refs[tag] = words
            return words
        mapping: dict[str, tuple[ReferenceKind, int]] = {
            "english_lampeter_100k": ("english_lampeter", 100_000),
            "german_germanc_100k": ("german_germanc", 100_000),
            "italian_tuscan_100k": ("italian_tuscan", 100_000),
            "italian_tuscan_1k": ("italian_tuscan", 1_000),
            "italian_sanudo_100k": ("italian_sanudo", 100_000),
            "french_historical_100k": ("french_historical", 100_000),
            "latin_library_100k": ("latin_library", 100_000),
        }
        if tag not in mapping:
            raise ValueError(f"Unsupported reference tag: {tag}")
        kind, n_words = mapping[tag]
        words = load_historical_reference(kind, max_words=n_words)
        self._refs[tag] = words
        return words


# === Bundle packing ===


def job_bundle_key_and_payload(
    job: RunJobSpec, store: DatasetStore
) -> tuple[str, dict[str, object]]:
    """Build the minimal preloaded dataset payload required by ``job``.

    Examples:
        >>> callable(job_bundle_key_and_payload)
        True
    """
    if job.section == "sec5_historical":
        canon = "ceva" if job.regime == "ceva_francia346" else job.regime
        ref_tag = job.reference_tag or "italian_tuscan_100k"
        return (
            f"hist:{canon}:{ref_tag}",
            {
                "historical": {canon: store.historical(canon)},
                "refs": {ref_tag: store.reference(ref_tag)},
            },
        )
    if job.section == "sec6_3_boundary":
        return (f"cell:{job.run_id}", {"cells": {job.run_id: store.cell(job)}})
    if job.regime in ("ceva", "ceva_francia346"):
        return (
            "hist:ceva:italian_tuscan_100k",
            {
                "historical": {"ceva": store.historical("ceva")},
                "refs": {"italian_tuscan_100k": store.reference("italian_tuscan_100k")},
            },
        )
    ds = store.control_for_job(job)
    want_codes = _want_given_codes_for_job(job)
    key = _control_cache_key(
        job.regime,
        job.key_seed,
        job.null_rate,
        single_letter=job.single_letter,
        boundaries=want_codes,
        total_codes=job.total_codes,
        event_counts=job.event_counts,
        reference_word_cap=job.reference_word_cap,
        train_nonnull_events=job.train_nonnull_events,
        use_dev_pool=job.use_dev_pool,
    )
    return (f"ctrl:{key}", {"controls": {key: ds}})


def strip_local_paths_from_payload(payload: Mapping[str, object]) -> dict[str, object]:
    """Strip absolute local filesystem paths from packed historical datasets.

    Examples:
        >>> strip_local_paths_from_payload({"refs": {}})
        {'refs': {}}
    """
    out = dict(payload)
    hist_obj = out.get("historical")
    if is_obj_dict(hist_obj):
        cleaned: dict[str, object] = {}
        for k, v in hist_obj.items():
            cleaned[k] = replace(v, source_paths=()) if isinstance(v, HistoricalDataset) else v
        out["historical"] = cleaned
    return out


def build_per_job_bundles(
    plan: ReproPlan, jobs: Sequence[RunJobSpec] | None = None
) -> dict[str, bytes]:
    """Pack minimal gzipped dataset bundles per job, reusing compressed bytes across shared inputs.

    Examples:
        >>> callable(build_per_job_bundles)
        True
    """
    target_jobs = plan.jobs if jobs is None else jobs
    store = DatasetStore(plan)
    gz_cache: dict[str, bytes] = {}
    out: dict[str, bytes] = {}
    for job in target_jobs:
        ckey, payload = job_bundle_key_and_payload(job, store)
        if ckey not in gz_cache:
            clean_payload = strip_local_paths_from_payload(payload)
            gz_cache[ckey] = gzip.compress(pickle.dumps(clean_payload, protocol=5))
        out[job.run_id] = gz_cache[ckey]
    return out


def pack_resolved_job_bundle(
    plan: ReproPlan, job: RunJobSpec, store: DatasetStore
) -> bytes:
    """Serialize resolved ``(plan_meta, job, dataset_payload)`` for Modal workers.

    Because the exact ``RunJobSpec`` (including CLI overrides) travels inside the bundle,
    remote workers never lose overrides or rebuild mismatched plans.

    Examples:
        >>> callable(pack_resolved_job_bundle)
        True
    """
    _, dataset_payload = job_bundle_key_and_payload(job, store)
    clean_payload = strip_local_paths_from_payload(dataset_payload)
    thin_plan = replace(plan, jobs=(job,))
    envelope = {"plan": thin_plan, "job": job, "datasets": clean_payload}
    return gzip.compress(pickle.dumps(envelope, protocol=5))


# === Single-job execution ===


def _run_segmented_control_arm(
    job: RunJobSpec, ds: ControlDataset, cfg: CipherConfig
) -> BaselineRunResult:
    match job.arm:
        case "seg_unigram" | "segment_then_solve":
            seg = train_unigram_segmenter(
                ds.train_passages, vocab_size=96, max_width=ds.max_code_length
            )
        case "seg_bpe":
            seg = train_bpe_segmenter(
                ds.train_passages, vocab_size=96, max_width=ds.max_code_length
            )
        case "sp_unigram_std":
            seg = train_sentencepiece_segmenter(
                ds.train_passages, model_type="unigram", vocab_size=None, max_width=16
            )
        case "sp_unigram_w4":
            seg = train_sentencepiece_segmenter(
                ds.train_passages, model_type="unigram", vocab_size=96, max_width=4
            )
        case "sp_unigram_mdl":
            seg, _ = fit_unigram_for_policy(
                ds.train_passages, policy="mdl", max_width=job.max_code_length
            )
        case "sp_bpe_std":
            seg = train_sentencepiece_segmenter(
                ds.train_passages, model_type="bpe", vocab_size=None, max_width=16
            )
        case "sp_bpe_w4":
            seg = train_sentencepiece_segmenter(
                ds.train_passages, model_type="bpe", vocab_size=96, max_width=4
            )
        case _:
            raise ValueError(f"Unsupported segmented arm: {job.arm!r}")
    return run_segment_then_solve(ds, seg, cfg, arm_name=job.arm)


def _shuffle_control_dataset(
    ds: ControlDataset, *, replicate: int, search_seed: int
) -> ControlDataset:
    shuf_seed = search_seed + 1009 * (replicate + 1)
    tr_s = shuffle_ciphertext(ds.train_passages, boundaries=ds.boundaries, seed=shuf_seed)
    va_s = shuffle_ciphertext(ds.val_passages, boundaries=ds.boundaries, seed=shuf_seed + 1)
    return replace(ds, train_passages=tr_s, val_passages=va_s)


def _shuffle_historical_dataset(
    ds: HistoricalDataset, *, replicate: int, search_seed: int
) -> HistoricalDataset:
    shuf_seed = search_seed + 1009 * (replicate + 1)
    tr_s = shuffle_ciphertext(ds.train_passages, boundaries=ds.boundaries, seed=shuf_seed)
    va_s = shuffle_ciphertext(ds.val_passages, boundaries=ds.boundaries, seed=shuf_seed + 1)
    return replace(ds, train_passages=tr_s, val_passages=va_s)


def _failed_shuffle_payload(
    job: RunJobSpec,
    plan: ReproPlan,
    *,
    effective_boundaries: str,
    error: str,
    wall_seconds: float = 0.0,
) -> dict[str, object]:
    assert job.replicate is not None
    return {
        "run_id": job.run_id,
        "section": job.section,
        "regime": job.regime,
        "arm": job.arm,
        **job_identity(plan, job, effective_boundaries=effective_boundaries),
        "shuffle_seed": job.search_seed + 1009 * (job.replicate + 1),
        "shuffle_status": "failed",
        "shuffle_error": error,
        "wall_seconds": round_opt(wall_seconds, 2),
        "val_score": None,
        "val_score_full": None,
        "val_bits_per_position": None,
        "val_scorable": False,
        "cons_nonempty": 0,
        "cons_empty": 0,
    }


def _compute_control_ceiling(
    job: RunJobSpec,
    ds: ControlDataset,
    res: BaselineRunResult,
    noisy_bundle: NoisyControlBundle | None,
) -> CeilingReport | None:
    sol = res.solution
    if sol is None or job.replicate is not None:
        return None
    raw_gold = noisy_bundle.noisy.test_gold if noisy_bundle is not None else ds.test_gold
    gold = surviving_original_spans(
        raw_gold, None if noisy_bundle is None else noisy_bundle.test_meta
    )
    orig_total = None if noisy_bundle is None else noisy_bundle.test_original_total
    orig_nn = None if noisy_bundle is None else noisy_bundle.test_original_nonnull
    eff_allow_nulls = job.allow_nulls and (job.learn_null_fraction or job.null_prior > 0.0)
    return compute_em_ceiling(
        gold,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        allow_nulls=eff_allow_nulls,
        aligned_spans=aligned_spans_from_offsets(res.test_token_offsets),
        original_total=orig_total,
        original_nonnull=orig_nn,
        method_note=job.arm,
    )


def _grade_noisy_result(
    bundle: NoisyControlBundle,
    res: BaselineRunResult,
    cfg: CipherConfig,
) -> tuple[object, NoisyControlBundle]:
    sol = res.solution
    assert sol is not None
    eff_b = cfg.boundaries if res.effective_config is None else res.effective_config.boundaries
    pred_spans = spans_from_paths(
        sol.paths, boundaries=eff_b, token_offsets=res.test_token_offsets
    )
    frozen_map = freeze_training_code_map(sol.train_paths)
    pins = consensus_code_pins(sol, allow_null=cfg.allow_nulls)
    ng = grade_noisy_solution(
        bundle,
        pred_spans,
        frozen_train_map=frozen_map,
        boundary_applicable=(bundle.noisy.boundaries == "hidden"),
        consensus_pins=pins,
        eligible_types=res.grade.consensus.eligible_types if res.grade.consensus else 0,
    )
    return ng, bundle


def _dispatch_control_arm(
    job: RunJobSpec, work_ds: ControlDataset, cfg: CipherConfig
) -> BaselineRunResult:
    if job.arm == "known_key":
        return run_known_key_control(work_ds, cfg, supply_boundaries=False)
    if job.arm == "known_boundaries":
        return run_known_boundaries_control(work_ds, cfg)
    if job.arm in _SEGMENTED_CONTROL_ARMS:
        return _run_segmented_control_arm(job, work_ds, cfg)
    if job.arm not in _JOINT_CONTROL_ARMS:
        raise ValueError(f"Unsupported control arm: {job.arm!r}")
    return run_joint_solver(work_ds, cfg, arm_name=job.arm)


def _run_control_job(
    job: RunJobSpec, plan: ReproPlan, store: DatasetStore, device: Device
) -> tuple[dict[str, object], CipherSolution | None]:
    clean_ds = store.control_for_job(job)
    noisy_bundle: NoisyControlBundle | None = None
    if job.noise_rate_pct > 0:
        noisy_bundle = corrupt_control(
            clean_ds,
            noise_rate_pct=job.noise_rate_pct,
            noise_seed=job.noise_seed,
            boundaries=clean_ds.boundaries,
        )
        work_ds = noisy_bundle.noisy
    else:
        work_ds = clean_ds
    if job.replicate is not None:
        work_ds = _shuffle_control_dataset(
            work_ds, replicate=job.replicate, search_seed=job.search_seed
        )
    ml_val = mean_length_for_job(job, work_ds)
    cfg = cipher_cfg_for_job(job, plan, device, mean_length=ml_val)
    t0_shuf = perf_counter()
    try:
        res = _dispatch_control_arm(job, work_ds, cfg)
    except RuntimeError as exc:
        if job.replicate is None:
            raise
        return _failed_shuffle_payload(
            job,
            plan,
            effective_boundaries=work_ds.boundaries,
            error=str(exc),
            wall_seconds=perf_counter() - t0_shuf,
        ), None

    noisy_grade = None
    if noisy_bundle is not None and res.solution is not None:
        ng_obj, _ = _grade_noisy_result(noisy_bundle, res, cfg)
        from .noise import NoisyGradeReport

        assert isinstance(ng_obj, NoisyGradeReport)
        noisy_grade = ng_obj
    ceil = _compute_control_ceiling(job, work_ds, res, noisy_bundle)
    scatter = None
    if job.scatter_starts > 0 and res.solution is not None and res.effective_config is not None:
        used_ml = res.mean_length if ml_val is None else ml_val
        scatter = evaluate_cohort_starts(
            work_ds,
            res.effective_config,
            res.solution,
            mean_length=used_ml,
            max_starts=job.scatter_starts,
        )
    payload = baseline_payload(
        job,
        res,
        plan,
        dataset=work_ds,
        ceiling=ceil,
        noisy_grade=noisy_grade,
        noisy_bundle=noisy_bundle,
        scatter=scatter,
    )
    if job.replicate is not None:
        payload["shuffle_seed"] = job.search_seed + 1009 * (job.replicate + 1)
    return payload, res.solution


def _run_diag_job(
    job: RunJobSpec, plan: ReproPlan, store: DatasetStore, device: Device
) -> dict[str, object]:
    t0 = perf_counter()
    ds = store.control_for_job(job)
    ml_val = mean_length_for_job(job, ds)
    cfg = cipher_cfg_for_job(job, plan, device, mean_length=ml_val)
    ref_sol = run_joint_solver(ds, replace(cfg, starts=2, max_updates=4), arm_name="diag_inv")
    assert ref_sol.solution is not None
    used_ml = ref_sol.mean_length if ml_val is None else ml_val
    diag = run_known_key_em_diagnostic(
        ds,
        cfg,
        codes=ref_sol.solution.codes,
        mean_length=used_ml,
        expected_units=ref_sol.solution.units,
    )
    return diag_payload(job, diag, perf_counter() - t0, plan)


def _apply_historical_widths(
    ds: HistoricalDataset, job: RunJobSpec, plan: ReproPlan
) -> HistoricalDataset:
    if plan.profile not in ("paper", "verify"):
        return ds
    eff_kp = job.max_unit_length
    if ds.boundaries == "codes":
        longest = max(
            (len(tok) for p in (*ds.train_passages, *ds.val_passages, *ds.eval_passages)
             for tok in p.split()),
            default=1,
        )
        eff_kc = max(job.max_code_length, longest)
    else:
        eff_kc = job.max_code_length
    return replace(ds, max_code_length=eff_kc, max_unit_length=eff_kp)


def _maybe_segment_historical(ds: HistoricalDataset, job: RunJobSpec) -> HistoricalDataset:
    if job.arm not in ("seg_unigram", "segment_then_solve", "sp_unigram_w4", "sp_unigram_mdl"):
        return ds
    if job.arm == "sp_unigram_mdl":
        seg, _ = fit_unigram_for_policy(
            ds.train_passages, policy="mdl", max_width=ds.max_code_length
        )
    elif job.arm == "sp_unigram_w4":
        seg = train_sentencepiece_segmenter(
            ds.train_passages,
            model_type="unigram",
            vocab_size=96,
            max_width=ds.max_code_length,
        )
    else:
        seg = train_unigram_segmenter(
            ds.train_passages, vocab_size=96, max_width=ds.max_code_length
        )
    tr_sp = segment_passages(ds.train_passages, seg)[0]
    va_sp = segment_passages(ds.val_passages, seg)[0]
    ev_sp = segment_passages(ds.eval_passages, seg)[0]
    return replace(
        ds,
        boundaries="codes",
        train_passages=tr_sp,
        val_passages=va_sp,
        eval_passages=ev_sp,
    )


def _run_historical_job(
    job: RunJobSpec, plan: ReproPlan, store: DatasetStore, device: Device
) -> tuple[dict[str, object], CipherSolution | None]:
    raw_ds = store.historical(job.regime)
    shared_w = compute_shared_witness_weights(raw_ds) if raw_ds.witness_key else {}
    sec_shared_w = {
        name: compute_shared_witness_weights(replace(raw_ds, witness_key=sk))
        for name, sk in raw_ds.secondary_witness_keys.items()
        if sk
    }
    ceil_no_null = (
        compute_grade_b_single_letter_ceiling(raw_ds.witness_key, shared_w, allow_nulls=False)
        if shared_w
        else None
    )
    ceil_with_null = (
        compute_grade_b_single_letter_ceiling(raw_ds.witness_key, shared_w, allow_nulls=True)
        if shared_w
        else None
    )
    ds_w = _apply_historical_widths(raw_ds, job, plan)
    ds_seg = _maybe_segment_historical(ds_w, job)
    ds_used = (
        _shuffle_historical_dataset(ds_seg, replicate=job.replicate, search_seed=job.search_seed)
        if job.replicate is not None
        else ds_seg
    )
    ref_tag = job.reference_tag or "italian_tuscan_100k"
    ref_w = store.reference(ref_tag)
    cfg_h = cipher_cfg_for_job(job, plan, device)
    t0_hshuf = perf_counter()
    try:
        hres = run_historical_benchmark(
            ds_used,
            ref_w,
            cfg_h,
            reference_label=ref_tag,
            num_shuffles=job.num_shuffles,
            shared_code_weights=shared_w or None,
            secondary_shared_weights=sec_shared_w or None,
        )
    except RuntimeError as exc:
        if job.replicate is None:
            raise
        return _failed_shuffle_payload(
            job,
            plan,
            effective_boundaries=ds_used.boundaries,
            error=str(exc),
            wall_seconds=perf_counter() - t0_hshuf,
        ), None
    payload = historical_payload(
        job,
        hres,
        plan,
        effective_boundaries=ds_used.boundaries,
        dataset=ds_used,
        reference_words=ref_w,
        ceiling_single_letter=ceil_no_null,
        ceiling_single_letter_with_nulls=ceil_with_null,
    )
    if job.replicate is not None:
        payload["shuffle_seed"] = job.search_seed + 1009 * (job.replicate + 1)
    return payload, hres.solution


def run_single_job(
    job: RunJobSpec, plan: ReproPlan, store: DatasetStore, device: Device
) -> tuple[dict[str, object], CipherSolution | None]:
    """Execute one Joint-EM ``RunJobSpec`` against ``store`` and return ``(payload, solution)``.

    Examples:
        >>> callable(run_single_job)
        True
    """
    if job.solver != "joint-em":
        raise ValueError(
            f"run_single_job only handles solver='joint-em', got {job.solver!r} ({job.run_id})"
        )
    if job.section == "sec5_historical" or job.regime in ("ceva", "ceva_francia346"):
        return _run_historical_job(job, plan, store, device)
    if job.section == "sec6_2_diag":
        return _run_diag_job(job, plan, store, device), None
    if job.section == "sec6_3_boundary":
        cell = store.cell(job)
        cfg_c = cipher_cfg_for_job(job, plan, device)
        cres = run_joint_solver(cell.dataset, cfg_c, arm_name=job.run_id)
        payload = baseline_payload(job, cres, plan, dataset=cell.dataset)
        payload["homophony"] = cell.homophony
        payload["target_nv"] = cell.target_nv
        payload["realized_nv"] = round_opt(cell.realized_train_nv, 2)
        payload["shuffled"] = cell.shuffled
        payload["pair_id"] = (
            f"{cell.boundaries}_h{cell.homophony}_nv{cell.target_nv:g}_k{cell.key_seed}"
        )
        return payload, cres.solution
    return _run_control_job(job, plan, store, device)


def run_resolved_em_job(
    bundle_bytes: bytes, *, device: Device = "cuda"
) -> dict[str, object]:
    """Unpack a gzipped resolved-job bundle and execute the Joint-EM job on ``device``.

    Examples:
        >>> callable(run_resolved_em_job)
        True
    """
    raw: object = pickle.loads(gzip.decompress(bundle_bytes))
    assert is_obj_dict(raw)
    plan = raw["plan"]
    job = raw["job"]
    datasets = raw["datasets"]
    assert isinstance(plan, ReproPlan)
    assert isinstance(job, RunJobSpec)
    assert is_obj_dict(datasets)
    store = DatasetStore(plan, preloaded=datasets)
    t0 = perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        payload, _ = run_single_job(job, plan, store, device)
    payload["job_wall_seconds"] = round_opt(perf_counter() - t0, 2)
    return payload
