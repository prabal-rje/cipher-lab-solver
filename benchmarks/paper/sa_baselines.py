"""External simulated annealing (CrypTool 2 & CTTS) request prep and shared grading.

Prepares strictly train-only opaque-token requests (applying a frozen train-only
SentencePiece Unigram segmenter on hidden streams identical to ``Unigram -> EM``),
dispatches via ``sa_worker.py`` (locally or on Modal CPU), and grades returned
mappings through the exact shared control, noise, ceiling, and historical graders.

File map:
- Typed preparation record: ``SaJobPreparation``.
- Request builder: ``prepare_sa_job``.
- Mapping decoder & grader: ``translate_sa_mapping``, ``grade_sa_result``, ``run_sa_job_local``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final

from attrs import asdict, define
from attrs import evolve as replace

from cipher_methods.fast_gpu.ngram import BoundaryMode

from .baselines import CipherSegmenter, segment_passages, train_sentencepiece_segmenter
from .ceilings import (
    CeilingReport,
    aligned_spans_from_offsets,
    compute_grade_b_single_letter_ceiling,
    compute_sa_ceiling,
    ct2_realized_capacities,
    ctts_letter_capacities,
    surviving_original_spans,
)
from .controls import ControlDataset
from .external_solvers.sa_worker import run_sa_request
from .extra_inputs import compute_shared_witness_weights
from .hard_controls import (
    BlindVocabPolicy,
    compute_directional_metrics,
    directional_to_json,
    fit_unigram_for_policy_status,
)
from .historical import HistoricalDataset, grade_historical_paths
from .job_dispatch import DatasetStore
from .job_payloads import (
    ceiling_fields,
    is_obj_dict,
    job_identity,
    key_grade_payload,
    round_opt,
)
from .metrics import grade_solution_paths, spans_from_paths
from .noise import NoisyControlBundle, corrupt_control, grade_noisy_solution
from .suite import Ct2Settings, CttsSettings, ReproPlan, RunJobSpec

# === Constants and typed records ===

_ASCII_LOWER_26: Final[tuple[str, ...]] = tuple("abcdefghijklmnopqrstuvwxyz")
_DEFAULT_ALPHABET: Final[str] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@define(frozen=True, slots=True)
class SaJobPreparation:
    """Self-contained local context plus stdlib-only worker request for one SA job."""

    job: RunJobSpec
    request: dict[str, object]
    token_to_id: Mapping[str, str]
    id_to_token: Mapping[str, str]
    reference_words: tuple[str, ...]
    effective_boundaries: BoundaryMode
    train_passages_used: tuple[str, ...]
    val_passages_used: tuple[str, ...]
    eval_passages_used: tuple[str, ...]
    test_token_offsets: tuple[tuple[tuple[int, int], ...], ...] | None
    segmenter_vocab_size: int | None
    segmenter_max_width: int | None
    requested_segmenter_vocab_size: int | None = None
    ctts_capacity: int | None = None
    ctts_capped_refit: bool = False
    cross_passage_5grams: int = 0
    control_ds: ControlDataset | None = None
    noisy_bundle: NoisyControlBundle | None = None
    historical_ds: HistoricalDataset | None = None


def count_cross_passage_ngrams(passages: Sequence[str], *, order: int = 5) -> int:
    """Count artificial cross-passage n-grams manufactured when lines are flattened.

    Examples:
        >>> count_cross_passage_ngrams(["a b c", "d e f"], order=5)
        2
        >>> count_cross_passage_ngrams(["a b c d e"], order=5)
        0
    """
    lens = [len(p.split()) for p in passages if p.split()]
    total = sum(lens)
    flat_ngrams = max(0, total - (order - 1))
    within_ngrams = sum(max(0, n_i - (order - 1)) for n_i in lens)
    return flat_ngrams - within_ngrams


# === Request preparation ===


def _encode_opaque_tokens(
    train_passages: Sequence[str],
) -> tuple[str, dict[str, str], dict[str, str]]:
    train_toks = [tok for p in train_passages for tok in p.split() if tok]
    uniq = sorted(set(train_toks))
    tok_to_id = {tok: f"T{i:04d}" for i, tok in enumerate(uniq)}
    id_to_tok = {oid: tok for tok, oid in tok_to_id.items()}
    encoded_lines = [
        " ".join(tok_to_id[tok] for tok in p.split() if tok) for p in train_passages
    ]
    return "\n".join(line for line in encoded_lines if line), tok_to_id, id_to_tok


def _fit_hidden_segmenter(
    train_p: tuple[str, ...],
    *,
    max_code_length: int,
    segmenter_policy: str,
    ctts_cap_target: int | None,
) -> tuple[CipherSegmenter, int | None, bool]:
    if segmenter_policy == "fixed_96":
        seg = train_sentencepiece_segmenter(
            train_p, model_type="unigram", vocab_size=96, max_width=max_code_length
        )
        return seg, 96, False
    if segmenter_policy == "ctts_cap":
        assert ctts_cap_target is not None
        seg = train_sentencepiece_segmenter(
            train_p, model_type="unigram", vocab_size=ctts_cap_target, max_width=max_code_length
        )
        return seg, ctts_cap_target, True
    assert segmenter_policy in ("auto", "fixed_192", "mdl")
    pol: BlindVocabPolicy = segmenter_policy
    return fit_unigram_for_policy_status(
        train_p, policy=pol, max_width=max_code_length, ctts_cap_target=ctts_cap_target
    )


def _segment_if_hidden(
    train_p: tuple[str, ...],
    val_p: tuple[str, ...],
    eval_p: tuple[str, ...],
    *,
    boundaries: BoundaryMode,
    max_code_length: int,
    segmenter_policy: str = "fixed_96",
    ctts_cap_target: int | None = None,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[tuple[tuple[int, int], ...], ...] | None,
    int | None,
    int | None,
    int | None,
    bool,
]:
    if boundaries == "codes":
        return train_p, val_p, eval_p, None, None, None, None, False
    seg, req_v, capped_refit = _fit_hidden_segmenter(
        train_p,
        max_code_length=max_code_length,
        segmenter_policy=segmenter_policy,
        ctts_cap_target=ctts_cap_target,
    )
    tr_sp, _ = segment_passages(train_p, seg)
    va_sp, _ = segment_passages(val_p, seg)
    ev_sp, ev_off = segment_passages(eval_p, seg)
    return tr_sp, va_sp, ev_sp, ev_off, seg.vocab_size, seg.max_width, req_v, capped_refit


def _build_worker_request(
    job: RunJobSpec,
    *,
    cipher_text: str,
    reference_words: Sequence[str],
    lang: str,
    n_train_types: int,
) -> dict[str, object]:
    corpus_text = " ".join(reference_words)
    if job.solver == "ct2":
        sa = job.sa if isinstance(job.sa, Ct2Settings) else Ct2Settings()
        return {
            "run_id": job.run_id,
            "solver": "ct2",
            "cipher_text": cipher_text,
            "corpus_text": corpus_text,
            "lang": lang,
            "alphabet": _DEFAULT_ALPHABET,
            "ngram_order": sa.ngram_order,
            "steps": sa.steps,
            "restarts": sa.restarts,
            "start_temp": sa.start_temp,
            "key_dist": sa.key_dist,
            "homophonicity": sa.homophonicity,
            "use_nulls": sa.use_nulls,
            "null_max": sa.null_max,
            "keylength_factor": sa.keylength_factor,
            "threads": sa.threads,
            "use_spaces": False,
        }
    if job.solver == "ctts":
        sa_c = job.sa if isinstance(job.sa, CttsSettings) else CttsSettings()
        caps = ctts_letter_capacities(reference_words, max_homophones=sa_c.max_homophones)
        total_slots = sum(caps.values())
        if n_train_types > total_slots:
            raise ValueError(
                f"CTTS job {job.run_id} has {n_train_types} distinct training tokens > "
                f"{total_slots} assignable slots (max_homophones={sa_c.max_homophones})"
            )
        return {
            "run_id": job.run_id,
            "solver": "ctts",
            "cipher_text": cipher_text,
            "corpus_text": corpus_text,
            "lang": lang,
            "ngram_order": sa_c.ngram_order,
            "max_homophones": sa_c.max_homophones,
            "seconds": sa_c.seconds,
            "threads": sa_c.threads,
            "runs": sa_c.runs,
            "use_spaces": False,
        }
    raise ValueError(f"prepare_sa_job requires solver 'ct2' or 'ctts', got {job.solver!r}")


def _ctts_capacity_for_job(job: RunJobSpec, reference_words: Sequence[str]) -> int | None:
    if job.solver != "ctts" and job.segmenter_policy != "ctts_cap":
        return None
    max_h = job.sa.max_homophones if isinstance(job.sa, CttsSettings) else 7
    return sum(ctts_letter_capacities(reference_words, max_homophones=max_h).values())


def _cap_target_for_job(job: RunJobSpec, ctts_cap: int | None) -> int | None:
    if ctts_cap is None or job.segmenter_policy == "fixed_96":
        return None
    return ctts_cap + 1


def prepare_sa_job(
    job: RunJobSpec, plan: ReproPlan, store: DatasetStore
) -> SaJobPreparation:
    """Build train-only SA request and retain local grading context for ``job``.

    Examples:
        >>> callable(prepare_sa_job)
        True
    """
    _ = plan
    if job.section == "sec5_historical":
        ds_h = store.historical(job.regime)
        ref_tag = job.reference_tag or "italian_tuscan_100k"
        ref_w = store.reference(ref_tag)
        ctts_cap = _ctts_capacity_for_job(job, ref_w)
        cap_target = _cap_target_for_job(job, ctts_cap)
        tr_u, va_u, ev_u, ev_off, seg_v, seg_w, req_v, cap_refit = _segment_if_hidden(
            ds_h.train_passages,
            ds_h.val_passages,
            ds_h.eval_passages,
            boundaries=ds_h.boundaries,
            max_code_length=job.max_code_length,
            segmenter_policy=job.segmenter_policy,
            ctts_cap_target=cap_target,
        )
        ct_txt, tok_to_id, id_to_tok = _encode_opaque_tokens(tr_u)
        req = _build_worker_request(
            job,
            cipher_text=ct_txt,
            reference_words=ref_w,
            lang=ds_h.language,
            n_train_types=len(tok_to_id),
        )
        return SaJobPreparation(
            job=job,
            request=req,
            token_to_id=tok_to_id,
            id_to_token=id_to_tok,
            reference_words=ref_w,
            effective_boundaries="codes",
            train_passages_used=tr_u,
            val_passages_used=va_u,
            eval_passages_used=ev_u,
            test_token_offsets=ev_off,
            segmenter_vocab_size=seg_v,
            segmenter_max_width=seg_w,
            requested_segmenter_vocab_size=req_v,
            ctts_capacity=ctts_cap,
            ctts_capped_refit=cap_refit,
            cross_passage_5grams=count_cross_passage_ngrams(tr_u, order=5),
            historical_ds=ds_h,
        )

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
    ctts_cap = _ctts_capacity_for_job(job, work_ds.reference_words)
    cap_target = _cap_target_for_job(job, ctts_cap)
    tr_u, va_u, ev_u, ev_off, seg_v, seg_w, req_v, cap_refit = _segment_if_hidden(
        work_ds.train_passages,
        work_ds.val_passages,
        work_ds.test_passages,
        boundaries=work_ds.boundaries,
        max_code_length=work_ds.max_code_length,
        segmenter_policy=job.segmenter_policy,
        ctts_cap_target=cap_target,
    )
    ct_txt, tok_to_id, id_to_tok = _encode_opaque_tokens(tr_u)
    req = _build_worker_request(
        job,
        cipher_text=ct_txt,
        reference_words=work_ds.reference_words,
        lang=work_ds.language,
        n_train_types=len(tok_to_id),
    )
    return SaJobPreparation(
        job=job,
        request=req,
        token_to_id=tok_to_id,
        id_to_token=id_to_tok,
        reference_words=work_ds.reference_words,
        effective_boundaries="codes",
        train_passages_used=tr_u,
        val_passages_used=va_u,
        eval_passages_used=ev_u,
        test_token_offsets=ev_off,
        segmenter_vocab_size=seg_v,
        segmenter_max_width=seg_w,
        requested_segmenter_vocab_size=req_v,
        ctts_capacity=ctts_cap,
        ctts_capped_refit=cap_refit,
        cross_passage_5grams=count_cross_passage_ngrams(tr_u, order=5),
        control_ds=work_ds,
        noisy_bundle=noisy_bundle,
    )


# === Decoding, ceilings, and shared grading ===


def translate_sa_mapping(
    raw_output: Mapping[str, object],
    id_to_token: Mapping[str, str],
) -> dict[str, str]:
    """Translate opaque SA token IDs to original tokens with ``# -> ""`` and unknown ``?``.

    Examples:
        >>> translate_sa_mapping(
        ...     {"mapping": {"T0000": "E", "T0001": "#"}}, {"T0000": "a1", "T0001": "b2"}
        ... )
        {'a1': 'e', 'b2': ''}
    """
    raw_map = raw_output.get("mapping")
    if not is_obj_dict(raw_map):
        return {}
    out: dict[str, str] = {}
    for oid, orig_tok in id_to_token.items():
        val = raw_map.get(oid)
        if not isinstance(val, str) or not val:
            continue
        if val == "#":
            out[orig_tok] = ""
        elif len(val) == 1 and val.isascii() and val.isalpha():
            out[orig_tok] = val.lower()
        else:
            out[orig_tok] = "?"
    return out


def _decode_passages_with_map(
    passages: Sequence[str], code_map: Mapping[str, str]
) -> tuple[tuple[tuple[str, str], ...], ...]:
    return tuple(
        tuple((tok, code_map.get(tok, "?")) for tok in p.split() if tok) for p in passages
    )


def _sa_meta_fields(raw_output: Mapping[str, object]) -> dict[str, object]:
    keep = (
        "solver",
        "ngram_order",
        "alphabet",
        "use_nulls",
        "null_max",
        "key_dist",
        "homophonicity",
        "max_homophones",
        "seconds",
        "steps_per_restart",
        "restarts",
        "start_temperature",
        "threads",
        "effective_threads",
        "available_processors",
        "elapsed_seconds",
        "steps_per_second",
        "best_cost",
        "best_score",
        "updates",
        "cipher_length",
        "distinct_symbols",
        "keylength",
        "key_string",
        "letter_limits",
        "multi_run_count",
        "multi_run_scores",
        "multi_run_selected",
        "selected_run_elapsed_seconds",
    )
    return {k: raw_output[k] for k in keep if k in raw_output}


def _compute_sa_control_ceiling(
    prep: SaJobPreparation, raw_output: Mapping[str, object]
) -> CeilingReport:
    assert prep.control_ds is not None
    nb = prep.noisy_bundle
    raw_gold = nb.noisy.test_gold if nb is not None else prep.control_ds.test_gold
    gold = surviving_original_spans(raw_gold, None if nb is None else nb.test_meta)
    aligned = aligned_spans_from_offsets(prep.test_token_offsets)
    orig_tot = None if nb is None else nb.test_original_total
    orig_nn = None if nb is None else nb.test_original_nonnull
    admitted = tuple(prep.token_to_id)
    if prep.job.solver == "ctts":
        sa_c = prep.job.sa if isinstance(prep.job.sa, CttsSettings) else CttsSettings()
        caps = ctts_letter_capacities(prep.reference_words, max_homophones=sa_c.max_homophones)
        return compute_sa_ceiling(
            gold,
            alphabet=_DEFAULT_ALPHABET,
            train_vocab=admitted,
            allow_nulls=False,
            aligned_spans=aligned,
            structural_caps=caps,
            realized_caps=caps,
            original_total=orig_tot,
            original_nonnull=orig_nn,
            method_note=f"ctts_p{sa_c.max_homophones}",
        )
    sa_2 = prep.job.sa if isinstance(prep.job.sa, Ct2Settings) else Ct2Settings()
    ks = raw_output.get("key_string")
    if not isinstance(ks, str) or not ks:
        raise RuntimeError(
            f"CrypTool 2 output for {prep.job.run_id} is missing a nonempty winning key_string"
        )
    real_caps = ct2_realized_capacities(ks, use_nulls=sa_2.use_nulls)
    return compute_sa_ceiling(
        gold,
        alphabet=_DEFAULT_ALPHABET,
        train_vocab=admitted,
        allow_nulls=sa_2.use_nulls,
        aligned_spans=aligned,
        structural_caps=None,
        realized_caps=real_caps,
        original_total=orig_tot,
        original_nonnull=orig_nn,
        method_note=f"ct2_nulls_{int(sa_2.use_nulls)}",
    )


def _grade_sa_control(
    prep: SaJobPreparation,
    raw_output: Mapping[str, object],
    plan: ReproPlan,
    frozen_map: Mapping[str, str],
    elapsed_s: float | None,
) -> dict[str, object]:
    assert prep.control_ds is not None
    test_paths = _decode_passages_with_map(prep.eval_passages_used, frozen_map)
    pred_spans = spans_from_paths(
        test_paths, boundaries="codes", token_offsets=prep.test_token_offsets
    )
    ceil = _compute_sa_control_ceiling(prep, raw_output)
    test_oov = sum(1 for sp in pred_spans if sp.code not in prep.token_to_id)
    nb = prep.noisy_bundle
    if nb is not None:
        ng = grade_noisy_solution(
            nb,
            pred_spans,
            frozen_train_map=frozen_map,
            boundary_applicable=(nb.noisy.boundaries == "hidden"),
        )
        raw_exact = ng.occurrence.exact_original_accuracy
        grade_part: dict[str, object] = {
            "exact_occ": round_opt(ng.occurrence.exact_original_accuracy),
            "exact_all": round_opt(ng.occurrence.exact_original_accuracy),
            "exact_nonnull": round_opt(ng.occurrence.original_nonnull_accuracy),
            "exact_null": round_opt(ng.occurrence.original_null_accuracy),
            "exact_intact_occ": round_opt(ng.occurrence.exact_intact_accuracy),
            "occurrence_counts": asdict(ng.occurrence),
            "boundary_f1": round_opt(ng.boundary.f1),
            "boundary_precision": round_opt(ng.boundary.precision),
            "boundary_recall": round_opt(ng.boundary.recall),
            "boundary_counts": asdict(ng.boundary),
            "cer": round_opt(ng.cer.cer),
            "cer_counts": asdict(ng.cer),
            "key_type_acc": round_opt(ng.key.type_accuracy),
            "key_tok_acc": round_opt(ng.key.token_weighted_accuracy),
            "key_counts": asdict(ng.key),
        }
    else:
        g = grade_solution_paths(
            prep.control_ds.test_gold,
            pred_spans,
            doc_lengths=prep.control_ds.test_doc_lengths,
            frozen_train_map=frozen_map,
            boundary_applicable=(prep.control_ds.boundaries == "hidden"),
        )
        raw_exact = g.occurrence.exact_accuracy
        grade_part = {
            "exact_occ": round_opt(g.occurrence.exact_accuracy),
            "exact_all": round_opt(g.occurrence.exact_accuracy),
            "exact_nonnull": round_opt(g.occurrence.nonempty_accuracy),
            "exact_null": round_opt(g.occurrence.null_accuracy),
            "null_precision": round_opt(g.occurrence.null_precision),
            "null_recall": round_opt(g.occurrence.null_recall),
            "exact_intact_occ": round_opt(g.occurrence.exact_accuracy),
            "occurrence_counts": asdict(g.occurrence),
            "directional": directional_to_json(
                compute_directional_metrics(pred_spans, prep.control_ds.test_gold)
            ),
            "boundary_f1": round_opt(g.boundary.f1),
            "boundary_precision": round_opt(g.boundary.precision),
            "boundary_recall": round_opt(g.boundary.recall),
            "boundary_counts": asdict(g.boundary),
            "cer": round_opt(g.cer.cer),
            "cer_counts": asdict(g.cer),
            "key_type_acc": round_opt(g.key.type_accuracy),
            "key_tok_acc": round_opt(g.key.token_weighted_accuracy),
            "key_counts": asdict(g.key),
        }
    return {
        "run_id": prep.job.run_id,
        "section": prep.job.section,
        "regime": prep.job.regime,
        "arm": prep.job.arm,
        **job_identity(plan, prep.job, effective_boundaries=prep.effective_boundaries),
        "effective_max_code_length": prep.job.max_code_length,
        "effective_max_unit_length": 1,
        **grade_part,
        **ceiling_fields(ceil, raw_exact),
        "train_vocab_size": len(prep.token_to_id),
        "test_oov_tokens": test_oov,
        "observed_train_types": len(prep.token_to_id),
        "requested_segmenter_vocab_size": prep.requested_segmenter_vocab_size,
        "segmenter_vocab_size": prep.segmenter_vocab_size,
        "segmenter_max_width": prep.segmenter_max_width,
        "ctts_capacity": prep.ctts_capacity,
        "ctts_capped_refit": prep.ctts_capped_refit,
        "cross_passage_5grams": prep.cross_passage_5grams,
        "wall_seconds": round_opt(elapsed_s, 2),
        "fit_wall_seconds": round_opt(elapsed_s, 2),
        "sa_meta": _sa_meta_fields(raw_output),
    }


def _grade_sa_historical(
    prep: SaJobPreparation,
    raw_output: Mapping[str, object],
    plan: ReproPlan,
    frozen_map: Mapping[str, str],
    elapsed_s: float | None,
) -> dict[str, object]:
    assert prep.historical_ds is not None
    ds_h = prep.historical_ds
    train_paths = _decode_passages_with_map(prep.train_passages_used, frozen_map)
    val_paths = _decode_passages_with_map(prep.val_passages_used, frozen_map)
    eval_paths = _decode_passages_with_map(prep.eval_passages_used, frozen_map)
    shared_w = compute_shared_witness_weights(ds_h) if ds_h.witness_key else {}
    sec_shared_w = {
        name: compute_shared_witness_weights(replace(ds_h, witness_key=sk))
        for name, sk in ds_h.secondary_witness_keys.items()
        if sk
    }
    ceil_no_null = (
        compute_grade_b_single_letter_ceiling(ds_h.witness_key, shared_w, allow_nulls=False)
        if shared_w
        else None
    )
    ceil_with_null = (
        compute_grade_b_single_letter_ceiling(ds_h.witness_key, shared_w, allow_nulls=True)
        if shared_w
        else None
    )
    allow_nulls = (
        prep.job.sa.use_nulls if isinstance(prep.job.sa, Ct2Settings) else False
    )
    admitted_units = (*_ASCII_LOWER_26, "") if allow_nulls else _ASCII_LOWER_26
    pgrade = grade_historical_paths(
        ds_h,
        train_paths,
        eval_paths,
        val_paths=val_paths,
        frozen_train_map=frozen_map,
        admitted_codes=tuple(prep.token_to_id),
        admitted_units=admitted_units,
        shared_code_weights=shared_w or None,
        secondary_shared_weights=sec_shared_w or None,
    )
    kg = pgrade.key_grade
    return {
        "run_id": prep.job.run_id,
        "section": prep.job.section,
        "regime": prep.job.regime,
        "arm": prep.job.arm,
        "grade": ds_h.grade,
        **job_identity(plan, prep.job, effective_boundaries=prep.effective_boundaries),
        "effective_max_code_length": prep.job.max_code_length,
        "effective_max_unit_length": 1,
        "reference": prep.job.reference_tag,
        "key_type_orth": None if kg is None else round_opt(kg.type_accuracy_orth),
        "key_tok_orth": None if kg is None else round_opt(kg.token_weighted_accuracy_orth),
        "key_shared_tok_orth": None if kg is None else round_opt(kg.shared_weighted_accuracy_orth),
        "ceiling_single_letter": round_opt(ceil_no_null),
        "ceiling_single_letter_with_nulls": round_opt(ceil_with_null),
        "witness_null_types": None if kg is None else kg.witness_null_types,
        "matched_null_types": None if kg is None else kg.matched_null_types,
        "false_positive_null_types": None if kg is None else kg.false_positive_null_types,
        "key_grade_details": key_grade_payload(kg),
        "secondary_key_grades": {
            name: key_grade_payload(skg) for name, skg in pgrade.secondary_key_grades.items()
        }
        if pgrade.secondary_key_grades
        else None,
        "frozen_train_map": dict(pgrade.frozen_train_map),
        "train_code_counts": dict(pgrade.train_code_counts),
        "witness_cer": round_opt(pgrade.witness_cer),
        "witness_cer_orth": round_opt(pgrade.witness_cer_orth),
        "witness_cer_edit_errors": pgrade.witness_cer_edit_errors,
        "witness_cer_orth_edit_errors": pgrade.witness_cer_orth_edit_errors,
        "witness_cer_gold_chars": pgrade.witness_cer_gold_chars,
        "witness_cer_leaf_details": (
            [asdict(d) for d in pgrade.witness_cer_leaf_details]
            if pgrade.witness_cer_leaf_details
            else None
        ),
        "witness_mean_passage_agreement": round_opt(pgrade.witness_mean_passage_agreement),
        "val_witness_cer_orth": round_opt(pgrade.val_witness_cer_orth),
        "train_vocab_size": len(prep.token_to_id),
        "observed_train_types": len(prep.token_to_id),
        "requested_segmenter_vocab_size": prep.requested_segmenter_vocab_size,
        "segmenter_vocab_size": prep.segmenter_vocab_size,
        "segmenter_max_width": prep.segmenter_max_width,
        "ctts_capacity": prep.ctts_capacity,
        "ctts_capped_refit": prep.ctts_capped_refit,
        "cross_passage_5grams": prep.cross_passage_5grams,
        "wall_seconds": round_opt(elapsed_s, 2),
        "fit_wall_seconds": round_opt(elapsed_s, 2),
        "sa_meta": _sa_meta_fields(raw_output),
    }


def grade_sa_result(
    prep: SaJobPreparation,
    raw_output: Mapping[str, object],
    plan: ReproPlan,
    *,
    worker_wall_seconds: float | None = None,
) -> dict[str, object]:
    """Grade one raw CrypTool 2 or CTTS JSON output through the shared benchmark graders.

    Examples:
        >>> callable(grade_sa_result)
        True
    """
    frozen_map = translate_sa_mapping(raw_output, prep.id_to_token)
    usable = sum(1 for v in frozen_map.values() if v != "?")
    if usable == 0:
        raise RuntimeError(
            f"External SA solver {prep.job.solver!r} returned no usable key assignments "
            f"for {prep.job.run_id}"
        )
    raw_el = raw_output.get("elapsed_seconds")
    elapsed_s = (
        float(raw_el)
        if isinstance(raw_el, (int, float))
        else worker_wall_seconds
    )
    if prep.historical_ds is not None:
        return _grade_sa_historical(prep, raw_output, plan, frozen_map, elapsed_s)
    return _grade_sa_control(prep, raw_output, plan, frozen_map, elapsed_s)


def run_sa_job_local(
    job: RunJobSpec,
    plan: ReproPlan,
    store: DatasetStore,
    *,
    subrun_cache_dir: Path | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Run one CT2 or CTTS job locally (requires binary on ``PATH``) and grade it.

    Returns ``(graded_payload, raw_worker_envelope)``. When ``subrun_cache_dir`` is given
    for multi-run CTTS, completed valid subruns persist across interruptions.

    Examples:
        >>> callable(run_sa_job_local)
        True
    """
    prep = prepare_sa_job(job, plan, store)
    req: dict[str, object] = dict(prep.request)
    if (
        subrun_cache_dir is not None
        and job.solver == "ctts"
        and isinstance(job.sa, CttsSettings)
        and job.sa.runs > 1
    ):
        req["subrun_cache_dir"] = str(subrun_cache_dir)
    env = run_sa_request(req)
    raw_out = env["raw_output"]
    assert is_obj_dict(raw_out)
    w_s = env.get("worker_wall_seconds")
    wall_f = float(w_s) if isinstance(w_s, (int, float)) else None
    graded = grade_sa_result(prep, raw_out, plan, worker_wall_seconds=wall_f)
    return graded, env
