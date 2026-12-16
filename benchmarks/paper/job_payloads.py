"""Payload builders and job-identity verification for paper benchmark runs.

Extracts all JSON serialization, prefix/offline replay curves, consensus sensitivity,
shuffle gap reporting, representability ceilings, and Figure 5a scatter records from
``reproduce.py`` into a single focused module shared by legacy and new CLI runners.

File map:
- Type guards & rounding: ``is_obj_dict``, ``is_obj_list``, ``is_obj_tuple``,
  ``finite_or_none``, ``round_opt``.
- Config & identity: ``mean_length_for_job``, ``cipher_cfg_for_job``, ``job_identity``,
  ``verify_saved_job_matches``, ``mean_length_source``.
- Summaries & replay: ``convergence_summary``, ``train_code_width_hist``,
  ``consensus_sensitivity_payload``, ``prefix_and_replay_summary``.
- Payloads: ``baseline_payload``, ``shuffle_control_payload``, ``key_grade_payload``,
  ``historical_payload``, ``diag_payload``, ``scatter_payload``.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, TypeGuard

from attrs import asdict
from attrs import evolve as replace

from cipher_methods.fast_gpu.engine import Device
from cipher_methods.fast_gpu.ngram import BoundaryMode
from cipher_methods.fast_gpu.sdk import (
    CONSENSUS_SENSITIVITY_AGREE_GRID,
    CONSENSUS_SENSITIVITY_POSTERIOR_GRID,
    CipherConfig,
    CipherSolution,
    ConsensusThresholdPoint,
    MeanLengthPolicy,
    ShuffleControlReport,
    consensus_code_pins,
    count_boundary_positions,
    decode_solution_start,
)

from .baselines import (
    BaselineRunResult,
    CohortScatterDiagnostic,
    KnownKeyDiagnostic,
    grade_baseline_start,
)
from .ceilings import CeilingReport
from .controls import ControlDataset
from .hard_controls import compute_directional_metrics, directional_to_json
from .historical import (
    ExtractedExcerpt,
    HistoricalDataset,
    HistoricalKeyGrade,
    HistoricalRunResult,
    _orth_normalize,  # pyright: ignore[reportPrivateUsage]
    grade_historical_start,
)
from .metrics import (
    OccurrenceSpan,
    freeze_training_code_map,
    grade_consensus_pins,
    spans_from_paths,
)
from .noise import NoisyControlBundle, NoisyGradeReport, grade_noisy_solution
from .paper_plan import DATASET_REVISIONS
from .replay import (
    ReplayCurve,
    StartRecord,
    build_replay_curve,
    build_stratified_replay_curve,
    rank_starts,
    stratified_start_indices,
)
from .suite import Ct2Settings, CttsSettings, ReproPlan, RunJobSpec

# === Type guards and rounding helpers ===

_REPLAY_BUDGETS: Final[tuple[int, ...]] = (1, 4, 5, 8, 10, 16, 20, 100, 250, 1_000)


def is_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    """Narrow an arbitrary JSON object to ``dict[str, object]``.

    Examples:
        >>> is_obj_dict({"a": 1})
        True
        >>> is_obj_dict([1])
        False
    """
    return isinstance(val, dict)


def is_obj_list(val: object) -> TypeGuard[list[object]]:
    """Narrow an arbitrary JSON object to ``list[object]``.

    Examples:
        >>> is_obj_list([1, 2])
        True
    """
    return isinstance(val, list)


def is_obj_tuple(val: object) -> TypeGuard[tuple[object, ...]]:
    """Narrow an arbitrary object to ``tuple[object, ...]``.

    Examples:
        >>> is_obj_tuple((1, 2))
        True
    """
    return isinstance(val, tuple)


def finite_or_none(val: float | None) -> float | None:
    """Return ``float(val)`` when finite, else ``None``.

    Examples:
        >>> finite_or_none(1.5)
        1.5
        >>> finite_or_none(float("nan")) is None
        True
    """
    if val is None or not math.isfinite(val):
        return None
    return float(val)


def round_opt(val: float | None, digits: int = 4) -> float | None:
    """Round a finite optional float or return ``None``.

    Examples:
        >>> round_opt(0.123456, 3)
        0.123
    """
    clean = finite_or_none(val)
    return None if clean is None else round(clean, digits)


# === Config, identity, and compatibility checks ===


def mean_length_policy_for_job(job: RunJobSpec) -> MeanLengthPolicy:
    """Resolve the SDK ``mean_length_policy`` for ``job`` (MDL default for headline runs).

    Returns ``"fixed"`` only for the two legal contrast exceptions: ``regularization != "pr1"``
    (required by SDK validation), ``constrain_mean_length=False`` (the length-off ablation),
    or explicit fixed-length contrast modes (``oracle``, ``scale_08``, ``scale_12``).

    Examples:
        >>> callable(mean_length_policy_for_job)
        True
    """
    if (
        job.regularization != "pr1"
        or not job.constrain_mean_length
        or job.mean_length_mode != "auto"
    ):
        return "fixed"
    return "mdl"


def mean_length_for_job(job: RunJobSpec, ds: ControlDataset) -> float | None:
    """Resolve explicit mean-length target for fixed-L contrast jobs (``None`` for MDL).

    Examples:
        >>> callable(mean_length_for_job)
        True
    """
    if mean_length_policy_for_job(job) == "mdl":
        return None
    if not job.constrain_mean_length or job.boundaries == "codes":
        return None
    true_l = float(ds.realized_stats.get("train_true_mean_length", 0.0))
    match job.mean_length_mode:
        case "auto":
            return None
        case "oracle":
            return true_l if true_l > 0.0 else None
        case "scale_08":
            return 0.8 * true_l if true_l > 0.0 else None
        case "scale_12":
            return 1.2 * true_l if true_l > 0.0 else None


def cipher_cfg_for_job(
    job: RunJobSpec, plan: ReproPlan, device: Device, *, mean_length: float | None = None
) -> CipherConfig:
    """Build the ``CipherConfig`` corresponding to ``job`` and ``plan``.

    Examples:
        >>> callable(cipher_cfg_for_job)
        True
    """
    policy = mean_length_policy_for_job(job)
    if policy == "mdl" and mean_length is not None:
        raise ValueError(
            f"Job {job.run_id!r} resolves to mean_length_policy='mdl' and must not pass "
            f"explicit mean_length={mean_length!r}"
        )
    plain_per_len = 0 if job.max_unit_length == 1 else 2
    max_upd = job.max_updates if job.max_updates is not None else plan.max_updates
    return CipherConfig(
        max_code_length=job.max_code_length,
        max_unit_length=job.max_unit_length,
        plain_units_per_length=plain_per_len,
        boundaries=job.boundaries,
        lm_order=min(job.lm_order, plan.lm_order_cap),
        lm_max_states=plan.lm_max_states,
        starts=job.starts,
        max_updates=max_upd,
        mode="exact",
        regularization=job.regularization,
        zero_face_escape=job.zero_face_escape,
        constrain_mean_length=job.constrain_mean_length,
        mean_length=None if policy == "mdl" else mean_length,
        mean_length_policy=policy,
        device=device,
        wave_size=job.wave_size,
        seed=job.search_seed,
        allow_nulls=job.allow_nulls,
        null_prior=job.null_prior,
        learn_null_fraction=job.learn_null_fraction,
        homophonic_warmstart=job.homophonic_warmstart,
        code_oov_policy=job.code_oov_policy,
        start_kind=job.start_kind,
        mdl_length_scale=job.mdl_length_scale,
        pr1_inner_steps=job.pr1_inner_steps,
    )


def _sa_identity(job: RunJobSpec) -> dict[str, object] | None:
    if job.sa is None:
        return None
    d = asdict(job.sa)
    if isinstance(job.sa, CttsSettings) and job.sa.runs == 1:
        d.pop("runs", None)
    return d


def job_identity(
    plan: ReproPlan, job: RunJobSpec, *, effective_boundaries: str | None = None
) -> dict[str, object]:
    """Return the canonical setting fields persisted in every job JSON record.

    Examples:
        >>> callable(job_identity)
        True
    """
    eff_upd = job.max_updates if job.max_updates is not None else plan.max_updates
    ident: dict[str, object] = {
        "run_id": job.run_id,
        "regime": job.regime,
        "arm": job.arm,
        "profile": plan.profile,
        "group": job.group,
        "cell": job.cell,
        "tables": list(job.tables),
        "figures": list(job.figures),
        "solver": job.solver,
        "key_seed": job.key_seed,
        "search_seed": job.search_seed,
        "starts": job.starts,
        "max_updates": eff_upd,
        "lm_order": min(job.lm_order, plan.lm_order_cap),
        "requested_boundaries": job.boundaries,
        "boundaries": job.boundaries if effective_boundaries is None else effective_boundaries,
        "requested_max_code_length": job.max_code_length,
        "requested_max_unit_length": job.max_unit_length,
        "null_rate": job.null_rate,
        "event_counts": None if job.event_counts is None else list(job.event_counts),
        "regularization": job.regularization,
        "zero_face_escape": job.zero_face_escape,
        "start_kind": job.start_kind,
        "mdl_length_scale": job.mdl_length_scale,
        "pr1_inner_steps": job.pr1_inner_steps,
        "constrain_mean_length": job.constrain_mean_length,
        "mean_length_mode": job.mean_length_mode,
        "mean_length_policy": mean_length_policy_for_job(job),
        "allow_nulls": job.allow_nulls,
        "null_prior": job.null_prior,
        "learn_null_fraction": job.learn_null_fraction,
        "homophonic_warmstart": job.homophonic_warmstart,
        "code_oov_policy": job.code_oov_policy,
        "noise_rate_pct": job.noise_rate_pct,
        "noise_seed": job.noise_seed,
        "replicate": job.replicate,
        "total_codes": job.total_codes,
        "single_letter": job.single_letter,
        "reference_tag": job.reference_tag,
        "reference_word_cap": job.reference_word_cap,
        "scatter_starts": job.scatter_starts,
        "grade_replay_starts": job.grade_replay_starts,
        "sa_settings": _sa_identity(job),
    }
    if job.regime in DATASET_REVISIONS:
        ident["dataset_revision"] = DATASET_REVISIONS[job.regime]
    if job.segmenter_policy != "fixed_96":
        ident["segmenter_policy"] = job.segmenter_policy
    if job.train_nonnull_events is not None:
        ident["train_nonnull_events"] = job.train_nonnull_events
    if job.use_dev_pool:
        ident["use_dev_pool"] = True
    if job.solver == "joint-em":
        ident["selection_rule"] = "profiled_train_objective_v1"
        ident["consensus_rule"] = "top10_train_viterbi_v1"
        ident["lm_mixture_mode"] = (
            "balanced_3to1_v1" if job.max_unit_length > 1 else "greedy_v1"
        )
    return ident


_LEGACY_REQUIRED_KEYS: Final[tuple[str, ...]] = (
    "profile",
    "starts",
    "max_updates",
    "lm_order",
    "key_seed",
    "regularization",
    "constrain_mean_length",
    "mean_length_mode",
    "mean_length_policy",
    "allow_nulls",
)

_STRICT_IDENTITY_KEYS: Final[tuple[str, ...]] = (
    *_LEGACY_REQUIRED_KEYS,
    "run_id",
    "group",
    "regime",
    "arm",
    "cell",
    "solver",
    "search_seed",
    "zero_face_escape",
    "start_kind",
    "mdl_length_scale",
    "pr1_inner_steps",
    "requested_max_code_length",
    "requested_max_unit_length",
    "null_rate",
    "event_counts",
    "null_prior",
    "learn_null_fraction",
    "homophonic_warmstart",
    "code_oov_policy",
    "noise_rate_pct",
    "noise_seed",
    "replicate",
    "total_codes",
    "single_letter",
    "reference_tag",
    "reference_word_cap",
    "scatter_starts",
    "grade_replay_starts",
    "sa_settings",
)


_KEYLESS_HISTORICAL_REGIMES: Final[frozenset[str]] = frozenset(
    {"cosimo_1538", "sforza_r5521_p2", "branicki_446", "goertz_r4350", "biglia"}
)


def _expected_op_limit_meta(job: RunJobSpec) -> tuple[float, str, int, bool] | None:
    if job.section != "sec6_3_boundary" and job.group != "operating-limit":
        return None
    parts = job.cell.split("_")
    h_tok = next((p for p in parts if p.startswith("h") and p[1:].isdigit()), None)
    nv_tok = next((p for p in parts if p.startswith("nv") and len(p) > 2), None)
    if h_tok is None or nv_tok is None:
        return None
    h_val = int(h_tok[1:])
    nv_val = float(nv_tok[2:])
    pair_id = f"{job.boundaries}_{h_tok}_nv{nv_val:g}_k{job.key_seed}"
    exp_shuf = job.arm == "shuf" or "shuf" in parts
    return nv_val, pair_id, h_val, exp_shuf


def _is_finite_num(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _missing_unsupervised_metrics(
    raw: Mapping[str, object], *, require_bpp_if_scorable: bool
) -> list[str]:
    miss: list[str] = []
    if not isinstance(raw.get("val_scorable"), bool):
        miss.append("val_scorable")
    if isinstance(raw.get("cons_nonempty"), bool) or not isinstance(raw.get("cons_nonempty"), int):
        miss.append("cons_nonempty")
    if (
        require_bpp_if_scorable
        and raw.get("val_scorable") is True
        and not _is_finite_num(raw.get("val_bits_per_position"))
    ):
        miss.append("val_bits_per_position")
    return miss


def _missing_diag_metrics(raw: Mapping[str, object]) -> list[str]:
    pts = raw.get("points")
    if not is_obj_list(pts) or len(pts) == 0:
        return ["points"]
    for pt in pts:
        if (
            not is_obj_dict(pt)
            or not isinstance(pt.get("label"), str)
            or not pt.get("label")
            or not _is_finite_num(pt.get("test_exact_occ"))
        ):
            return ["points"]
    return []


_KEY_AND_CER_REGIMES: Final[frozenset[str]] = frozenset({"acciaiuoli_1757"})
_KEY_ONLY_REGIMES: Final[frozenset[str]] = frozenset(
    {
        "morosini",
        "ceva",
        "ceva_francia346",
        "pallotto_1628",
        "nunzio_1736",
        "bazin",
        "copiale",
        "borg",
    }
)
_CER_ONLY_REGIMES: Final[frozenset[str]] = frozenset(
    {"francia32", "sforza_r5488", "sforza_r5579", "zodiac_408"}
)


def _is_nonneg_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_pos_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def _parse_leaf_cer_item(item: object, idx: int) -> tuple[int, int, int] | None:
    if (
        not is_obj_dict(item)
        or not _is_pos_int(item.get("gold_chars"))
        or not _is_nonneg_int(item.get("edit_errors_orth"))
        or not _is_nonneg_int(item.get("edit_errors"))
    ):
        return None
    lidx = item.get("leaf_index")
    if lidx is not None and (isinstance(lidx, bool) or lidx != idx):
        return None
    g_i = item["gold_chars"]
    eo_i = item["edit_errors_orth"]
    er_i = item["edit_errors"]
    assert isinstance(g_i, int) and isinstance(eo_i, int) and isinstance(er_i, int)
    if eo_i > er_i:
        return None
    return g_i, eo_i, er_i


def _missing_cer_leaf_details(
    raw: Mapping[str, object],
    regime: str,
    err_orth: int | None,
    err_raw: int | None,
    gold_chars: int | None,
) -> list[str]:
    leaves = raw.get("witness_cer_leaf_details")
    if leaves is None:
        return ["witness_cer_leaf_details"] if regime == "acciaiuoli_1757" else []
    if not is_obj_list(leaves) or not leaves:
        return ["witness_cer_leaf_details"]
    sum_gold = 0
    sum_err_orth = 0
    sum_err_raw = 0
    gold_seq: list[int] = []
    for idx, item in enumerate(leaves):
        parsed = _parse_leaf_cer_item(item, idx)
        if parsed is None:
            return ["witness_cer_leaf_details"]
        g_i, eo_i, er_i = parsed
        sum_gold += g_i
        sum_err_orth += eo_i
        sum_err_raw += er_i
        gold_seq.append(g_i)
    if (
        (gold_chars is not None and sum_gold != gold_chars)
        or (err_orth is not None and sum_err_orth != err_orth)
        or (err_raw is not None and sum_err_raw != err_raw)
    ):
        return ["witness_cer_leaf_details"]
    if regime == "acciaiuoli_1757" and gold_seq != [108, 342, 462]:
        return ["witness_cer_leaf_details"]
    return []


def _check_cer_pair(
    raw: Mapping[str, object],
    cer_key: str,
    err_key: str,
    gold_int: int | None,
) -> tuple[list[str], int | None]:
    miss: list[str] = []
    cer_v = raw.get(cer_key)
    err_v = raw.get(err_key)
    cer_ok = _is_finite_num(cer_v)
    err_ok = _is_nonneg_int(err_v)
    if not cer_ok:
        miss.append(cer_key)
    if not err_ok:
        miss.append(err_key)
    err_int = err_v if err_ok and isinstance(err_v, int) else None
    if cer_ok and err_int is not None and gold_int is not None:
        assert isinstance(cer_v, (int, float))
        if abs(float(cer_v) - float(err_int) / float(gold_int)) > 6e-5:
            miss.append(f"{cer_key}_ratio")
    return miss, err_int


def _missing_cer_counts(raw: Mapping[str, object], regime: str) -> list[str]:
    gold_raw = raw.get("witness_cer_gold_chars")
    gold_ok = _is_pos_int(gold_raw)
    gold_int = gold_raw if gold_ok and isinstance(gold_raw, int) else None
    miss_o, err_orth = _check_cer_pair(
        raw, "witness_cer_orth", "witness_cer_orth_edit_errors", gold_int
    )
    miss_r, err_raw = _check_cer_pair(raw, "witness_cer", "witness_cer_edit_errors", gold_int)
    miss = [*miss_o, *miss_r]
    if not gold_ok:
        miss.append("witness_cer_gold_chars")
    if err_orth is not None and err_raw is not None and err_orth > err_raw:
        miss.append("witness_cer_orth_exceeds_raw")
    miss.extend(_missing_cer_leaf_details(raw, regime, err_orth, err_raw, gold_int))
    return miss


def _missing_sa_hist_ceilings(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    if job.solver not in ("ct2", "ctts"):
        return []
    if job.regime not in (_KEY_ONLY_REGIMES | _KEY_AND_CER_REGIMES):
        return []
    miss: list[str] = []
    if not _is_finite_num(raw.get("ceiling_single_letter")):
        miss.append("ceiling_single_letter")
    uses_nulls = job.solver == "ct2" and (
        (isinstance(job.sa, Ct2Settings) and job.sa.use_nulls)
        or job.arm.endswith("nulls_on")
    )
    if uses_nulls and not _is_finite_num(raw.get("ceiling_single_letter_with_nulls")):
        miss.append("ceiling_single_letter_with_nulls")
    return miss


def _missing_secondary_witness(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    if job.regime != "morosini":
        return []
    sec = raw.get("secondary_key_grades")
    leg = sec.get("legacy_34") if is_obj_dict(sec) else None
    if not is_obj_dict(leg):
        return ["secondary_key_grades.legacy_34"]
    req_floats = (
        "type_accuracy_orth",
        "token_weighted_accuracy_orth",
        "shared_weighted_accuracy_orth",
    )
    if any(not _is_finite_num(leg.get(k)) for k in req_floats):
        return ["secondary_key_grades.legacy_34"]
    sh_tok = leg.get("shared_gradable_tokens")
    if isinstance(sh_tok, bool) or sh_tok != 3774:
        return ["secondary_key_grades.legacy_34"]
    return []


def _missing_revision_shared_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    if job.regime not in DATASET_REVISIONS:
        return []
    return [
        k for k in ("key_tok_orth", "key_shared_tok_orth") if not _is_finite_num(raw.get(k))
    ]


def _missing_primary_hist_metrics(raw: Mapping[str, object], regime: str) -> list[str]:
    if regime in _KEY_AND_CER_REGIMES:
        miss = [] if _is_finite_num(raw.get("key_type_orth")) else ["key_type_orth"]
        miss.extend(_missing_cer_counts(raw, regime))
        return miss
    if regime in _CER_ONLY_REGIMES:
        return _missing_cer_counts(raw, regime)
    if regime in _KEY_ONLY_REGIMES:
        return [] if _is_finite_num(raw.get("key_type_orth")) else ["key_type_orth"]
    has_hist = any(
        _is_finite_num(raw.get(k)) for k in ("key_type_orth", "witness_cer_orth", "witness_cer")
    )
    return [] if has_hist else ["key_type_orth|witness_cer_orth"]


def _missing_historical_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    if job.regime in _KEYLESS_HISTORICAL_REGIMES:
        return _missing_unsupervised_metrics(raw, require_bpp_if_scorable=True)
    miss = _missing_primary_hist_metrics(raw, job.regime)
    miss.extend(_missing_revision_shared_metrics(raw, job))
    miss.extend(_missing_sa_hist_ceilings(raw, job))
    miss.extend(_missing_secondary_witness(raw, job))
    if job.group == "negative-controls":
        miss.extend(_missing_unsupervised_metrics(raw, require_bpp_if_scorable=True))
    return miss


def _missing_scatter_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    if job.scatter_starts <= 0:
        return []
    sc = raw.get("scatter")
    if not is_obj_dict(sc):
        return ["scatter"]
    pts = sc.get("points")
    if not is_obj_list(pts) or len(pts) != job.scatter_starts:
        return ["scatter.points"]
    if not all(
        is_obj_dict(p)
        and isinstance(p.get("start_index"), int)
        and not isinstance(p.get("start_index"), bool)
        for p in pts
    ):
        return ["scatter.points"]
    return []


def _missing_sensitivity_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    if job.group != "budget-sensitivity":
        return []
    target_k = min(250, job.starts)
    pr = raw.get("prefix_replay")
    curve_key = "prefix_train_curve" if "selection_rule" in raw else "prefix_val_curve"
    curve = pr.get(curve_key) if is_obj_dict(pr) else None
    if not is_obj_list(curve):
        return [f"prefix_replay.{curve_key}"]
    pt = next(
        (
            p
            for p in curve
            if is_obj_dict(p)
            and isinstance(p.get("budget_k"), int)
            and not isinstance(p.get("budget_k"), bool)
            and p.get("budget_k") == target_k
        ),
        None,
    )
    if pt is None:
        return [f"{curve_key}[{target_k}]"]
    if (
        job.regime in _KEYLESS_HISTORICAL_REGIMES
        and raw.get("val_scorable") is True
        and (
            not _is_finite_num(pt.get("val_bits_per_position"))
            or isinstance(pt.get("cons_nonempty"), bool)
            or not isinstance(pt.get("cons_nonempty"), int)
        )
    ):
        return [f"{curve_key}[{target_k}].cosimo"]
    return []


def _missing_op_limit_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    miss: list[str] = []
    if not (_is_finite_num(raw.get("exact_occ")) or _is_finite_num(raw.get("exact_all"))):
        miss.append("exact_occ")
    if isinstance(raw.get("homophony"), bool) or not isinstance(raw.get("homophony"), int):
        miss.append("homophony")
    if not isinstance(raw.get("shuffled"), bool):
        miss.append("shuffled")
    for err in _op_limit_mismatches(raw, job):
        field = err.split(":", 1)[0]
        if field not in miss:
            miss.append(field)
    return miss


_OPTIONAL_IDENTITY_DEFAULTS: Final[Mapping[str, object]] = {
    "segmenter_policy": "fixed_96",
    "train_nonnull_events": None,
    "use_dev_pool": False,
}


def _missing_directional_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    dir_obj = raw.get("directional")
    if not is_obj_dict(dir_obj):
        return ["directional"]
    miss: list[str] = []
    for prefix in ("dir_8_to_1", "dir_1_to_8", "dir_8_to_8"):
        tot = dir_obj.get(f"{prefix}_total")
        if not _is_nonneg_int(tot):
            miss.append(f"directional.{prefix}_total")
            continue
        assert isinstance(tot, int)
        if job.regime == "lampeter7" and tot == 0:
            miss.append(f"directional.{prefix}_total")
        elif tot > 0 and not _is_finite_num(dir_obj.get(prefix)):
            miss.append(f"directional.{prefix}")
    return miss


def _as_finite_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _sa_allows_nulls_obj(raw: Mapping[str, object]) -> bool:
    if str(raw.get("solver", "")) != "ct2":
        return False
    sa = raw.get("sa_settings")
    if is_obj_dict(sa) and "use_nulls" in sa:
        return bool(sa.get("use_nulls"))
    return str(raw.get("arm", "")).endswith("nulls_on")


def _record_historical_ceiling_violations(raw: Mapping[str, object]) -> list[str]:
    rid = str(raw.get("run_id", ""))
    bad: list[str] = []
    c1 = _as_finite_float(raw.get("ceiling_single_letter"))
    c1n = _as_finite_float(raw.get("ceiling_single_letter_with_nulls"))
    if c1 is not None and not (-1e-6 <= c1 <= 1.0 + 1e-6):
        bad.append(f"{rid}: ceiling_single_letter={c1:.4f} out of [0,1]")
    if c1n is not None and not (-1e-6 <= c1n <= 1.0 + 1e-6):
        bad.append(f"{rid}: ceiling_single_letter_with_nulls={c1n:.4f} out of [0,1]")
    if c1 is not None and c1n is not None and c1 > c1n + 1e-6:
        bad.append(f"{rid}: C_1={c1:.4f} > C_1+eps={c1n:.4f}")
    sh_acc = _as_finite_float(raw.get("key_shared_tok_orth"))
    if str(raw.get("solver", "")) not in ("ct2", "ctts") or sh_acc is None:
        return bad
    bound = c1n if _sa_allows_nulls_obj(raw) else c1
    if bound is None:
        bad.append(f"{rid}: missing applicable SA ceiling for key_shared_tok_orth={sh_acc:.4f}")
    elif sh_acc > bound + 1e-4:
        bad.append(f"{rid}: key_shared_tok_orth={sh_acc:.4f} > SA ceiling={bound:.4f}")
    return bad


def record_ceiling_violations(raw: Mapping[str, object]) -> list[str]:
    """Return any representability ceiling violation for a single saved record.

    Examples:
        >>> record_ceiling_violations({"run_id": "x", "exact_all": 0.9, "ceiling_realized": 0.8})
        ['x: exact=0.9000 > ceiling=0.8000']
    """
    rid = str(raw.get("run_id", ""))
    bad: list[str] = []
    acc = _as_finite_float(raw.get("exact_all"))
    if acc is None:
        acc = _as_finite_float(raw.get("exact_occ"))
    ceil = _as_finite_float(raw.get("ceiling_realized"))
    if acc is not None and ceil is not None and acc > ceil + 1e-6:
        bad.append(f"{rid}: exact={acc:.4f} > ceiling={ceil:.4f}")
    nn_acc = _as_finite_float(raw.get("exact_nonnull"))
    nn_ceil = _as_finite_float(raw.get("ceiling_nonnull_realized"))
    if nn_acc is not None and nn_ceil is not None and nn_acc > nn_ceil + 1e-6:
        bad.append(f"{rid}: exact_nonnull={nn_acc:.4f} > ceiling_nonnull={nn_ceil:.4f}")
    elif (
        nn_acc is not None
        and ceil is not None
        and nn_ceil is None
        and str(raw.get("solver", "")) in ("ct2", "ctts")
    ):
        bad.append(f"{rid}: missing ceiling_nonnull_realized for exact_nonnull={nn_acc:.4f}")
    bad.extend(_record_historical_ceiling_violations(raw))
    return bad


def _check_null_total_ratio(
    occ: Mapping[str, object], pred_n: int | None, share: float | None
) -> bool:
    if "predicted_total" not in occ:
        return True
    tot = occ.get("predicted_total")
    if not (isinstance(tot, int) and not isinstance(tot, bool) and tot >= 0):
        return False
    if pred_n is not None and pred_n > tot:
        return False
    if tot == 0:
        return (pred_n is None or pred_n == 0) and (share is None or share == 0.0)
    if pred_n is not None and share is not None:
        return abs((float(pred_n) / float(tot)) - share) <= 1e-4
    return True


def _parse_occ_null_fields(
    occ: Mapping[str, object],
) -> tuple[int | None, float | None, bool]:
    pred_n: int | None = None
    share: float | None = None
    if "predicted_nulls" in occ:
        raw_n = occ.get("predicted_nulls")
        if not (isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n >= 0):
            return None, None, False
        pred_n = raw_n
    if "predicted_null_share" in occ:
        share = _as_finite_float(occ.get("predicted_null_share"))
        if share is None or not (0.0 <= share <= 1.0 + 1e-6):
            return None, None, False
    return pred_n, share, True


def _predicted_null_state(
    raw: Mapping[str, object],
) -> Literal["zero", "positive", "inconsistent", "unknown"]:
    occ = raw.get("occurrence_counts")
    if not is_obj_dict(occ):
        return "unknown"
    if "predicted_nulls" not in occ and "predicted_null_share" not in occ:
        return "unknown"
    pred_n, share, ok = _parse_occ_null_fields(occ)
    if not ok or not _check_null_total_ratio(occ, pred_n, share):
        return "inconsistent"
    if pred_n is not None and share is not None and (pred_n == 0) != (share == 0.0):
        return "inconsistent"
    is_zero = (pred_n == 0) if pred_n is not None else (share == 0.0)
    return "zero" if is_zero else "positive"


def _missing_null_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    if job.null_rate <= 0.0:
        return []
    miss: list[str] = []
    if not _is_finite_num(raw.get("null_recall")):
        miss.append("null_recall")
    state = _predicted_null_state(raw)
    np_val = raw.get("null_precision")
    if state == "inconsistent" or "null_precision" not in raw:
        miss.append("null_precision")
    elif state == "zero":
        if np_val is not None:
            miss.append("null_precision")
    elif not _is_finite_num(np_val):
        miss.append("null_precision")
    return miss


def _missing_hard_control_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    miss: list[str] = []
    if not _is_finite_num(raw.get("exact_nonnull")):
        miss.append("exact_nonnull")
    miss.extend(_missing_null_metrics(raw, job))
    if (job.boundaries == "hidden" or job.arm.startswith("sp_")) and not _is_finite_num(
        raw.get("boundary_f1")
    ):
        miss.append("boundary_f1")
    miss.extend(_missing_directional_metrics(raw, job))
    if job.solver in ("ct2", "ctts"):
        for ck in ("ceiling_structural", "ceiling_realized", "ceiling_nonnull_realized"):
            if not _is_finite_num(raw.get(ck)):
                miss.append(ck)
    return miss


def _ctts_scores_valid(scores: object, sel: object, runs: int) -> bool:
    if not is_obj_list(scores) or len(scores) != runs:
        return False
    if not all(_is_finite_num(v) for v in scores):
        return False
    if not (isinstance(sel, int) and not isinstance(sel, bool) and 0 <= sel < runs):
        return True
    vals = [float(str(v)) for v in scores]
    return vals[sel] >= max(vals) - 1e-9


def _missing_ctts_multi_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    if job.solver != "ctts" or not isinstance(job.sa, CttsSettings) or job.sa.runs <= 1:
        return []
    meta = raw.get("sa_meta")
    if not is_obj_dict(meta):
        return ["sa_meta"]
    miss: list[str] = []
    if meta.get("multi_run_count") != job.sa.runs:
        miss.append("sa_meta.multi_run_count")
    sel = meta.get("multi_run_selected")
    scores = meta.get("multi_run_scores")
    sel_ok = isinstance(sel, int) and not isinstance(sel, bool) and 0 <= sel < job.sa.runs
    if not sel_ok:
        miss.append("sa_meta.multi_run_selected")
    if not _ctts_scores_valid(scores, sel, job.sa.runs):
        miss.append("sa_meta.multi_run_scores")
    return miss


def _missing_grade_a_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    has_acc = _is_finite_num(raw.get("exact_occ")) or _is_finite_num(raw.get("exact_all"))
    miss = [] if has_acc else ["exact_occ"]
    if job.regime in ("lampeter6", "lampeter7"):
        miss.extend(_missing_hard_control_metrics(raw, job))
        return miss
    if (
        job.section == "sec5_grade_a"
        and job.null_rate > 0.0
        and any(t in ("T2_A", "E1") for t in job.tables)
    ):
        if not _is_finite_num(raw.get("exact_nonnull")):
            miss.append("exact_nonnull")
        if job.solver in ("ct2", "ctts"):
            for ck in ("ceiling_realized", "ceiling_nonnull_realized"):
                if not _is_finite_num(raw.get(ck)):
                    miss.append(ck)
    return miss


def _missing_group_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    if job.section == "sec6_2_diag":
        return _missing_diag_metrics(raw)
    if job.section == "sec6_3_boundary" or job.group == "operating-limit":
        return _missing_op_limit_metrics(raw, job)
    if job.replicate is not None:
        return _missing_unsupervised_metrics(raw, require_bpp_if_scorable=True)
    if job.section == "sec5_historical" or job.regime in ("ceva", "ceva_francia346"):
        return _missing_historical_metrics(raw, job)
    if job.group == "shuffle-anchors":
        miss = _missing_unsupervised_metrics(raw, require_bpp_if_scorable=True)
        if not (_is_finite_num(raw.get("exact_occ")) or _is_finite_num(raw.get("exact_all"))):
            miss.append("exact_occ")
        return miss
    return _missing_grade_a_metrics(raw, job)


def saved_job_missing_metrics(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    """Return missing required execution metrics for a completed job JSON (empty if valid).

    Prevents identity-only, truncated, or malformed JSON files from passing strict
    ``--require-complete`` rendering or resume skipping.

    Examples:
        >>> from benchmarks.paper.paper_plan import build_paper_plan
        >>> j = build_paper_plan("verify").jobs[0]
        >>> bool(saved_job_missing_metrics({"run_id": j.run_id}, j))
        True
    """
    missing: list[str] = []
    if not _is_finite_num(raw.get("wall_seconds")):
        missing.append("wall_seconds")
    missing.extend(_missing_group_metrics(raw, job))
    missing.extend(_missing_ctts_multi_metrics(raw, job))
    missing.extend(_missing_scatter_metrics(raw, job))
    missing.extend(_missing_sensitivity_metrics(raw, job))
    return missing


def _op_limit_mismatches(raw: Mapping[str, object], job: RunJobSpec) -> list[str]:
    op_meta = _expected_op_limit_meta(job)
    if op_meta is None:
        return []
    exp_nv, exp_pair, exp_h, exp_shuf = op_meta
    out: list[str] = []
    raw_nv = raw.get("target_nv")
    if not _is_finite_num(raw_nv) or abs(float(str(raw_nv)) - exp_nv) > 1e-6:
        out.append(f"target_nv: saved={raw_nv!r} != expected={exp_nv!r}")
    if raw.get("pair_id") != exp_pair:
        out.append(f"pair_id: saved={raw.get('pair_id')!r} != expected={exp_pair!r}")
    raw_h = raw.get("homophony")
    if isinstance(raw_h, bool) or raw_h != exp_h:
        out.append(f"homophony: saved={raw_h!r} != expected={exp_h!r}")
    raw_shuf = raw.get("shuffled")
    if raw_shuf is not exp_shuf:
        out.append(f"shuffled: saved={raw_shuf!r} != expected={exp_shuf!r}")
    return out


def _optional_identity_mismatches(
    raw: Mapping[str, object], expected: Mapping[str, object], *, is_modular: bool
) -> list[str]:
    if not is_modular:
        return []
    mismatches: list[str] = []
    for k, default in _OPTIONAL_IDENTITY_DEFAULTS.items():
        exp_val = expected.get(k, default)
        if exp_val != default:
            if k not in raw:
                mismatches.append(f"{k}: missing (expected={exp_val!r})")
            elif raw[k] != exp_val:
                mismatches.append(f"{k}: saved={raw[k]!r} != expected={exp_val!r}")
        else:
            saved_val = raw.get(k, default)
            if saved_val != default:
                mismatches.append(f"{k}: saved={saved_val!r} != expected={default!r}")
    return mismatches


def _extra_identity_keys(job: RunJobSpec, *, is_modular: bool) -> list[str]:
    if not is_modular:
        return []
    keys: list[str] = []
    if job.regime in DATASET_REVISIONS:
        keys.append("dataset_revision")
    if job.solver == "joint-em":
        keys.extend(("selection_rule", "consensus_rule", "lm_mixture_mode"))
    return keys


def saved_job_mismatches_from_obj(
    raw: Mapping[str, object], plan: ReproPlan, job: RunJobSpec
) -> list[str]:
    """Return config mismatches for an already-parsed saved job JSON object."""
    expected = job_identity(plan, job)
    is_modular = plan.profile in ("paper", "verify")
    bnd_key = (
        "requested_boundaries"
        if (is_modular or "requested_boundaries" in raw)
        else "boundaries"
    )
    extra_keys = _extra_identity_keys(job, is_modular=is_modular)
    required_keys = (
        *(_STRICT_IDENTITY_KEYS if is_modular else _LEGACY_REQUIRED_KEYS),
        bnd_key,
        *extra_keys,
    )
    mismatches: list[str] = []
    for k in required_keys:
        if k not in raw:
            mismatches.append(f"{k}: missing (expected={expected[k]!r})")
        elif raw[k] != expected[k]:
            mismatches.append(f"{k}: saved={raw[k]!r} != expected={expected[k]!r}")
    mismatches.extend(_optional_identity_mismatches(raw, expected, is_modular=is_modular))
    mismatches.extend(_op_limit_mismatches(raw, job))
    return mismatches


def validate_saved_job_obj(
    raw: Mapping[str, object], plan: ReproPlan, job: RunJobSpec
) -> list[str]:
    """Validate identity, required metrics, and ceiling invariants on one parsed job object."""
    mismatches = saved_job_mismatches_from_obj(raw, plan, job)
    if mismatches:
        return mismatches
    miss_m = saved_job_missing_metrics(raw, job)
    if miss_m:
        return [f"missing metric(s) {','.join(miss_m)}"]
    viol = record_ceiling_violations(raw)
    if viol:
        return [f"ceiling violation: {v}" for v in viol]
    return []


def saved_job_mismatches(jpath: Path, plan: ReproPlan, job: RunJobSpec) -> list[str]:
    """Return human-readable config mismatches for an existing job JSON (empty if compatible).

    Rejects missing required keys as well as value mismatches so empty or stale records
    from another profile or configuration never silently satisfy a run or render check.

    Examples:
        >>> callable(saved_job_mismatches)
        True
    """
    raw: object = json.loads(jpath.read_text(encoding="utf-8"))
    if not is_obj_dict(raw):
        return [f"corrupt JSON object in {jpath.name}"]
    return saved_job_mismatches_from_obj(raw, plan, job)


def verify_saved_job_matches(jpath: Path, plan: ReproPlan, job: RunJobSpec) -> None:
    """Reject resuming a job JSON with mismatched settings, missing metrics, or bad ceilings.

    Examples:
        >>> callable(verify_saved_job_matches)
        True
    """
    raw: object = json.loads(jpath.read_text(encoding="utf-8"))
    if not is_obj_dict(raw):
        mismatches = [f"corrupt JSON object in {jpath.name}"]
    else:
        mismatches = validate_saved_job_obj(raw, plan, job)
    if mismatches:
        detail = "; ".join(mismatches)
        raise ValueError(
            f"Refusing to mix incompatible saved result for {job.run_id} in {jpath.parent}: "
            f"{detail}. Use --overwrite or a separate --out-dir."
        )


_FIXED_ML_SOURCE: Final[dict[str, str]] = {
    "auto": "heuristic",
    "oracle": "oracle",
    "scale_08": "oracle_scale_08",
    "scale_12": "oracle_scale_12",
}


def mean_length_source(
    job: RunJobSpec,
    sol: CipherSolution | None,
    effective_boundaries: str,
    *,
    mdl_active: bool | None = None,
) -> str:
    """Describe how the mean-length control was determined for a fitted or decoded result.

    Examples:
        >>> callable(mean_length_source)
        True
    """
    if job.arm == "known_key":
        return "known_key_oracle"
    if effective_boundaries == "codes":
        return "fixed_codes"
    if mean_length_policy_for_job(job) == "mdl":
        return "fixed_count_fallback" if mdl_active is False else "mdl"
    if not job.constrain_mean_length:
        return "unconstrained"
    if sol is not None and not sol.constrain_mean_length:
        return "fixed_count_fallback"
    return _FIXED_ML_SOURCE[job.mean_length_mode]


# === Convergence, consensus, and offline replay ===


def _capped_zero_face_statistics(
    summaries: Sequence[object],
) -> tuple[int, float | None, float | None]:
    from cipher_methods.fast_gpu.optimizer import StartSummary

    flat_n = 0
    kkt_vals: list[float] = []
    for item in summaries:
        assert isinstance(item, StartSummary)
        if item.status != "capped":
            continue
        obj_delta = item.objective_change
        if obj_delta is not None and math.isfinite(obj_delta) and abs(obj_delta) <= 1e-12:
            flat_n += 1
        if math.isfinite(item.kkt_gap):
            kkt_vals.append(float(item.kkt_gap))
    med_kkt = statistics.median(kkt_vals) if kkt_vals else None
    max_kkt = max(kkt_vals) if kkt_vals else None
    return flat_n, med_kkt, max_kkt


def convergence_summary(sol: CipherSolution | None) -> dict[str, object] | None:
    """Summarize per-start convergence statuses and best-start residuals.

    Examples:
        >>> convergence_summary(None) is None
        True
    """
    if sol is None or not sol.summaries:
        return None
    counts = Counter(s.status for s in sol.summaries)
    stat_n = counts.get("stationary", 0)
    cap_n = counts.get("capped", 0)
    unc_n = counts.get("uncertified", 0)
    sup_n = counts.get("support_lost", 0)
    num_n = counts.get("numerical_failure", 0)
    valid_n = stat_n + cap_n + unc_n
    best = sol.summaries[sol.best_start]
    updates = [s.updates for s in sol.summaries]
    zf_escapes = [s.zero_face_escapes for s in sol.summaries]
    cap_flat_n, cap_med_kkt, cap_max_kkt = _capped_zero_face_statistics(sol.summaries)
    total_n = len(sol.summaries)
    return {
        "total_starts": total_n,
        "valid_starts": valid_n,
        "stationary_starts": stat_n,
        "capped_starts": cap_n,
        "capped_flat_starts": cap_flat_n,
        "capped_flat_frac": round_opt(float(cap_flat_n) / float(total_n), 4),
        "capped_median_kkt_gap": finite_or_none(cap_med_kkt),
        "capped_max_kkt_gap": finite_or_none(cap_max_kkt),
        "uncertified_starts": unc_n,
        "support_lost_starts": sup_n,
        "numerical_failure_starts": num_n,
        "other_failed_starts": total_n - valid_n - sup_n - num_n,
        "hill_count": len(sol.hills),
        "start_kind_used": sol.start_kind_used,
        "effective_wave_size": sol.effective_wave_size,
        "e_steps": sol.e_steps,
        "scalar_probes": sol.scalar_probes,
        "total_forward_passes": sol.e_steps + sol.scalar_probes,
        "total_updates": sum(updates),
        "median_updates": round_opt(statistics.median(updates), 2),
        "mean_updates": round_opt(statistics.fmean(updates), 2),
        "total_zero_face_escapes": sum(zf_escapes),
        "median_zero_face_escapes": round_opt(statistics.median(zf_escapes), 2),
        "mean_zero_face_escapes": round_opt(statistics.fmean(zf_escapes), 2),
        "best_start_index": sol.best_start,
        "best_start_status": best.status,
        "selected_start_status": best.status,
        "best_start_updates": best.updates,
        "best_start_held_residual": finite_or_none(best.held_residual),
        "best_start_dual_gap": finite_or_none(best.dual_gap),
        "best_start_kkt_gap": finite_or_none(best.kkt_gap),
    }


def train_code_width_hist(sol: CipherSolution | None) -> dict[str, int] | None:
    """Histogram of code widths emitted by the winning Viterbi training decode.

    Examples:
        >>> train_code_width_hist(None) is None
        True
    """
    if sol is None or not sol.train_paths:
        return None
    hist = Counter(len(code) for path in sol.train_paths for code, _ in path)
    return {str(w): cnt for w, cnt in sorted(hist.items())}


def _threshold_key(min_agree: float, min_posterior: float) -> str:
    return f"agree_{min_agree:.2f}_post_{min_posterior:.2f}"


def _witness_pin_precision(
    pins: Mapping[str, str], witness_key: Mapping[str, str]
) -> tuple[float | None, float | None, int, int]:
    ne_grad = [c for c, u in pins.items() if u != "" and c in witness_key]
    em_grad = [c for c, u in pins.items() if u == "" and c in witness_key]
    ne_ok = sum(1 for c in ne_grad if _orth_normalize(pins[c]) == _orth_normalize(witness_key[c]))
    em_ok = sum(1 for c in em_grad if witness_key[c] == "")
    ne_prec = None if not ne_grad else float(ne_ok) / float(len(ne_grad))
    em_prec = None if not em_grad else float(em_ok) / float(len(em_grad))
    return ne_prec, em_prec, ne_ok, len(ne_grad)


def _consensus_cell_entry(
    sol: CipherSolution,
    min_agree: float,
    min_posterior: float,
    *,
    allow_null: bool,
    gold_val_spans: Sequence[OccurrenceSpan] | None,
    witness_key: Mapping[str, str] | None,
) -> dict[str, object]:
    pins = consensus_code_pins(
        sol,
        top_k=10,
        min_agree=min_agree,
        min_posterior=min_posterior,
        min_count=3,
        allow_null=allow_null,
    )
    ne_cnt = sum(1 for u in pins.values() if u != "")
    em_cnt = len(pins) - ne_cnt
    entry: dict[str, object] = {
        "min_agree": min_agree,
        "min_posterior": min_posterior,
        "nonempty_count": ne_cnt,
        "empty_count": em_cnt,
    }
    if gold_val_spans is not None:
        cal = grade_consensus_pins(gold_val_spans, pins, eligible_types=max(1, len(pins)))
        entry["nonempty_precision"] = round_opt(cal.nonempty_precision)
        entry["empty_precision"] = round_opt(cal.empty_precision)
    elif witness_key:
        ne_p, em_p, ne_ok, ne_tot = _witness_pin_precision(pins, witness_key)
        entry["nonempty_precision"] = round_opt(ne_p)
        entry["empty_precision"] = round_opt(em_p)
        entry["witness_nonempty_matched"] = ne_ok
        entry["witness_nonempty_gradable"] = ne_tot
    return entry


def consensus_sensitivity_payload(
    sol: CipherSolution | None,
    *,
    allow_null: bool,
    gold_val_spans: Sequence[OccurrenceSpan] | None = None,
    witness_key: Mapping[str, str] | None = None,
) -> dict[str, dict[str, object]] | None:
    """Evaluate consensus pin count and precision over the standard threshold grid.

    Examples:
        >>> consensus_sensitivity_payload(None, allow_null=True) is None
        True
    """
    if sol is None or len(sol.summaries) < 2:
        return None
    out: dict[str, dict[str, object]] = {}
    for min_agree in CONSENSUS_SENSITIVITY_AGREE_GRID:
        for min_post in CONSENSUS_SENSITIVITY_POSTERIOR_GRID:
            key = _threshold_key(min_agree, min_post)
            out[key] = _consensus_cell_entry(
                sol,
                min_agree,
                min_post,
                allow_null=allow_null,
                gold_val_spans=gold_val_spans,
                witness_key=witness_key,
            )
    return out


def _shuffle_sensitivity_map(
    points: Sequence[ConsensusThresholdPoint],
) -> dict[str, dict[str, object]]:
    return {
        _threshold_key(pt.min_agree, pt.min_posterior): {
            "min_agree": pt.min_agree,
            "min_posterior": pt.min_posterior,
            "nonempty_count": pt.nonempty_count,
            "empty_count": pt.empty_count,
        }
        for pt in points
    }


def _max_shuffle_sensitivity_by_threshold(
    sh: ShuffleControlReport,
) -> dict[str, dict[str, object]]:
    agg: dict[str, dict[str, object]] = {}
    for r in sh.runs:
        for pt in r.consensus_sensitivity:
            key = _threshold_key(pt.min_agree, pt.min_posterior)
            prev = agg.get(key)
            if prev is None:
                agg[key] = {
                    "min_agree": pt.min_agree,
                    "min_posterior": pt.min_posterior,
                    "max_nonempty_count": pt.nonempty_count,
                    "max_empty_count": pt.empty_count,
                }
            else:
                prev_ne = prev["max_nonempty_count"]
                prev_em = prev["max_empty_count"]
                assert isinstance(prev_ne, int) and isinstance(prev_em, int)
                prev["max_nonempty_count"] = max(prev_ne, pt.nonempty_count)
                prev["max_empty_count"] = max(prev_em, pt.empty_count)
    return agg


def _select_prefix_winner(
    recs: Sequence[StartRecord], selector: Literal["validation", "training"]
) -> StartRecord | None:
    ranked = rank_starts(recs, selector)
    if ranked:
        return ranked[0]
    fallback = rank_starts(recs, "training")
    return fallback[0] if fallback else None


def _grade_unique_starts(
    indices: Sequence[int],
    grade_start: Callable[[int], dict[str, float | None]] | None,
) -> dict[int, dict[str, float | None]]:
    if grade_start is None:
        return {}
    out: dict[int, dict[str, float | None]] = {}
    for idx in dict.fromkeys(indices):
        out[idx] = grade_start(idx)
    return out


def _select_subset_records(
    recs: Sequence[StartRecord], budget_k: int, *, mdl_active: bool
) -> list[StartRecord]:
    if not mdl_active:
        return list(recs[:budget_k])
    return [recs[i] for i in stratified_start_indices(len(recs), budget_k)]


def _slice_solution_subset(
    sol: CipherSolution,
    sub_idx: tuple[int, ...],
    train_paths: tuple[tuple[tuple[str, str], ...], ...],
    winner_old_idx: int,
) -> CipherSolution:
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(sub_idx)}
    sub_summaries = tuple(
        replace(sol.summaries[old_i], index=new_i) for new_i, old_i in enumerate(sub_idx)
    )
    sub_val_scores = (
        None if sol.val_scores is None else tuple(sol.val_scores[old_i] for old_i in sub_idx)
    )
    sub_theta = sol.all_theta[list(sub_idx)]
    sub_hills = tuple(
        replace(
            h,
            representative_start=(
                old_to_new[h.representative_start]
                if h.representative_start in old_to_new
                else old_to_new[next(m for m in h.member_indices if m in old_to_new)]
            ),
            member_indices=tuple(old_to_new[m] for m in h.member_indices if m in old_to_new),
        )
        for h in sol.hills
        if h.representative_start in old_to_new
        or any(m in old_to_new for m in h.member_indices)
    )
    best_new = old_to_new.get(winner_old_idx, 0)
    return replace(
        sol,
        best_start=best_new,
        hills=sub_hills,
        summaries=sub_summaries,
        val_scores=sub_val_scores,
        all_theta=sub_theta,
        theta=sub_theta[best_new],
        train_paths=train_paths,
        train_code_counts=(),
        train_unit_prior=(),
    )


def _subset_consensus_nonempty(
    sol: CipherSolution | None,
    subset_indices: Sequence[int],
    *,
    winner_index: int | None = None,
    allow_null: bool = False,
    decode_train_start: Callable[[int], tuple[tuple[tuple[str, str], ...], ...]] | None = None,
    train_paths_cache: dict[int, tuple[tuple[tuple[str, str], ...], ...]] | None = None,
) -> int | None:
    if sol is None:
        return None
    sub_idx = tuple(sorted({i for i in subset_indices if 0 <= i < len(sol.summaries)}))
    if len(sub_idx) < 2:
        return 0
    win_i = sub_idx[0] if winner_index is None else winner_index
    cache = (
        train_paths_cache
        if train_paths_cache is not None
        else ({sol.best_start: sol.train_paths} if sol.train_paths else {})
    )
    if win_i in cache:
        win_paths = cache[win_i]
    elif decode_train_start is not None:
        win_paths = decode_train_start(win_i)
        cache[win_i] = win_paths
    else:
        return None
    if not win_paths:
        return 0
    sub_sol = _slice_solution_subset(sol, sub_idx, win_paths, win_i)
    pins = consensus_code_pins(sub_sol, allow_null=allow_null)
    return sum(1 for v in pins.values() if v != "")


def _build_prefix_curve_entries(
    recs: Sequence[StartRecord],
    budgets: Sequence[int],
    selector: Literal["validation", "training"],
    graded: Mapping[int, Mapping[str, float | None]],
    *,
    mdl_active: bool = False,
    val_positions: int | None = None,
    sol: CipherSolution | None = None,
    allow_null: bool = False,
    decode_train_start: Callable[[int], tuple[tuple[tuple[str, str], ...], ...]] | None = None,
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    denom_bits = (
        float(val_positions) * math.log(2.0)
        if val_positions is not None and val_positions > 0
        else None
    )
    train_paths_cache: dict[int, tuple[tuple[tuple[str, str], ...], ...]] = (
        {sol.best_start: sol.train_paths} if (sol is not None and sol.train_paths) else {}
    )
    for k in budgets:
        sub = _select_subset_records(recs, k, mdl_active=mdl_active)
        win = _select_prefix_winner(sub, selector)
        if win is None:
            out.append({"budget_k": k, "start_index": None})
            continue
        g_map = graded.get(win.start_index, {})
        val_sc = finite_or_none(win.val_score)
        val_bpp = (
            round_opt(val_sc / denom_bits, 5)
            if (val_sc is not None and denom_bits is not None)
            else None
        )
        sub_cons = (
            _subset_consensus_nonempty(
                sol,
                [r.start_index for r in sub],
                winner_index=win.start_index,
                allow_null=allow_null,
                decode_train_start=decode_train_start,
                train_paths_cache=train_paths_cache,
            )
            if (selector == "training" and sol is not None)
            else None
        )
        out.append(
            {
                "budget_k": k,
                "start_index": win.start_index,
                "status": win.status,
                "val_score": val_sc,
                "val_bits_per_position": val_bpp,
                "cons_nonempty": sub_cons,
                "train_objective": finite_or_none(win.train_objective),
                "primary_score": round_opt(g_map.get("primary")),
                "graded": {mk: round_opt(mv) for mk, mv in g_map.items()},
            }
        )
    return out


def _attach_prefix_grades_to_replay(
    points: Sequence[dict[str, object]],
    prefix_curve: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    by_k: dict[int, Mapping[str, object]] = {}
    for entry in prefix_curve:
        raw_k = entry.get("budget_k")
        if isinstance(raw_k, int):
            by_k[raw_k] = entry
    out: list[dict[str, object]] = []
    for pt in points:
        bk = pt.get("budget_k")
        entry = by_k.get(bk) if isinstance(bk, int) else None
        out.append(
            {
                **pt,
                "prefix_start_index": None if entry is None else entry.get("start_index"),
                "prefix_primary_score": None if entry is None else entry.get("primary_score"),
            }
        )
    return out


def _make_start_records(
    sol: CipherSolution,
    *,
    graded: Mapping[int, Mapping[str, float | None]] | None,
    fallback_kind: Literal["validation", "training"],
) -> list[StartRecord]:
    val_scores = sol.val_scores
    recs: list[StartRecord] = []
    for s in sol.summaries:
        vs = None if val_scores is None else val_scores[s.index]
        if graded is not None and s.index in graded:
            prim = graded[s.index].get("primary")
            metric = float(prim) if (prim is not None and math.isfinite(prim)) else 0.0
        elif fallback_kind == "validation":
            metric = float(vs) if (vs is not None and math.isfinite(vs)) else 0.0
        else:
            metric = s.objective if math.isfinite(s.objective) else 0.0
        recs.append(
            StartRecord(
                start_index=s.index,
                status=s.status,
                train_objective=s.objective,
                val_score=vs,
                metric_value=metric,
                val_informative=sol.selection_informative,
            )
        )
    return recs


_ELIGIBLE_START_STATUSES: Final[frozenset[str]] = frozenset(
    {"stationary", "capped", "uncertified"}
)


def _replay_pool_indices(
    n_starts: int, *, cap_100: bool, mdl_active: bool
) -> tuple[int, ...]:
    pool_n = min(100, n_starts) if cap_100 else n_starts
    if mdl_active:
        return stratified_start_indices(n_starts, pool_n)
    return tuple(range(pool_n))


def _collect_replay_indices(
    sol: CipherSolution,
    val_recs: Sequence[StartRecord],
    tr_recs: Sequence[StartRecord],
    budgets: Sequence[int],
    k_eff: int,
    *,
    grade_all_for_replay: bool,
    mdl_active: bool,
) -> list[int]:
    to_grade: list[int] = [sol.best_start]
    if grade_all_for_replay:
        for idx in _replay_pool_indices(
            len(sol.summaries), cap_100=True, mdl_active=mdl_active
        ):
            s = sol.summaries[idx]
            if s.status in _ELIGIBLE_START_STATUSES:
                to_grade.append(s.index)
    for k in (*budgets, k_eff):
        vw = _select_prefix_winner(
            _select_subset_records(val_recs, k, mdl_active=mdl_active), "validation"
        )
        tw = _select_prefix_winner(
            _select_subset_records(tr_recs, k, mdl_active=mdl_active), "training"
        )
        if vw is not None:
            to_grade.append(vw.start_index)
        if tw is not None:
            to_grade.append(tw.start_index)
    best_tr = _select_prefix_winner(tr_recs, "training")
    if best_tr is not None:
        to_grade.append(best_tr.start_index)
    return to_grade


def _build_selector_replay_curve(
    recs: Sequence[StartRecord],
    pool_indices: Sequence[int],
    *,
    selector: Literal["validation", "training"],
    replay_budgets: Sequence[int],
    forced_start_index: int | None,
    mdl_active: bool,
) -> ReplayCurve:
    pool_recs = [recs[i] for i in pool_indices]
    if mdl_active:
        return build_stratified_replay_curve(
            pool_recs,
            selector=selector,
            budgets=replay_budgets,
            forced_start_index=forced_start_index,
        )
    return build_replay_curve(
        pool_recs,
        selector=selector,
        budgets=replay_budgets,
        forced_start_index=forced_start_index,
    )


def prefix_and_replay_summary(
    sol: CipherSolution | None,
    prefix_k: int,
    *,
    forced_start_index: int | None = None,
    grade_start: Callable[[int], dict[str, float | None]] | None = None,
    grade_all_for_replay: bool = False,
    mdl_active: bool = False,
    val_positions: int | None = None,
    allow_null: bool = False,
    decode_train_start: Callable[[int], tuple[tuple[tuple[str, str], ...], ...]] | None = None,
) -> dict[str, object] | None:
    """Compute exact offline restart-budget replay and prefix-selection summaries.

    When ``grade_all_for_replay`` is True (Figure 4 cohorts), grades up to 100 eligible starts
    (evenly stratified across the full ``[-0.5, 4.5]`` width-slope grid when ``mdl_active`` is
    True, or the first 100 i.i.d. starts otherwise) and passes true held-out recovery into
    offline replay.

    Examples:
        >>> prefix_and_replay_summary(None, 16) is None
        True
    """
    if sol is None or len(sol.summaries) < 2:
        return None
    raw_val_recs = _make_start_records(sol, graded=None, fallback_kind="validation")
    raw_tr_recs = _make_start_records(sol, graded=None, fallback_kind="training")
    n_starts = len(raw_val_recs)
    k_eff = min(prefix_k, n_starts)
    budgets = tuple(sorted({k for k in _REPLAY_BUDGETS if k <= n_starts} | {k_eff}))
    to_grade = _collect_replay_indices(
        sol,
        raw_val_recs,
        raw_tr_recs,
        budgets,
        k_eff,
        grade_all_for_replay=grade_all_for_replay,
        mdl_active=mdl_active,
    )
    graded = _grade_unique_starts(to_grade, grade_start)
    use_acc = grade_all_for_replay and bool(graded)
    pool_indices = _replay_pool_indices(n_starts, cap_100=use_acc, mdl_active=mdl_active)
    replay_pool_n = len(pool_indices)
    val_recs = _make_start_records(
        sol, graded=graded if use_acc else None, fallback_kind="validation"
    )
    tr_recs = _make_start_records(
        sol, graded=graded if use_acc else None, fallback_kind="training"
    )
    replay_budgets = tuple(k for k in budgets if k <= replay_pool_n)
    val_curve = _build_selector_replay_curve(
        val_recs,
        pool_indices,
        selector="validation",
        replay_budgets=replay_budgets,
        forced_start_index=forced_start_index,
        mdl_active=mdl_active,
    )
    tr_curve = _build_selector_replay_curve(
        tr_recs,
        pool_indices,
        selector="training",
        replay_budgets=replay_budgets,
        forced_start_index=forced_start_index,
        mdl_active=mdl_active,
    )
    prefix_winner = _select_prefix_winner(
        _select_subset_records(tr_recs, k_eff, mdl_active=mdl_active), "training"
    )
    best_train_rec = _select_prefix_winner(tr_recs, "training")
    prefix_val_curve = _build_prefix_curve_entries(
        val_recs,
        budgets,
        "validation",
        graded,
        mdl_active=mdl_active,
        val_positions=val_positions,
    )
    prefix_tr_curve = _build_prefix_curve_entries(
        tr_recs,
        budgets,
        "training",
        graded,
        mdl_active=mdl_active,
        val_positions=val_positions,
        sol=sol,
        allow_null=allow_null,
        decode_train_start=decode_train_start,
    )
    best_val_rec = _select_prefix_winner(val_recs, "validation")
    best_val_idx = None if best_val_rec is None else best_val_rec.start_index
    pref_idx = None if prefix_winner is None else prefix_winner.start_index
    best_tr_idx = None if best_train_rec is None else best_train_rec.start_index
    pref_grade = (
        {}
        if pref_idx is None
        else {k: round_opt(v) for k, v in graded.get(pref_idx, {}).items()}
    )
    best_tr_grade = (
        {}
        if best_tr_idx is None
        else {k: round_opt(v) for k, v in graded.get(best_tr_idx, {}).items()}
    )
    return {
        "best_start": sol.best_start,
        "best_train_start": best_tr_idx,
        "best_val_start": best_val_idx,
        "train_matches_val_winner": best_tr_idx == best_val_idx,
        "prefix_k": k_eff,
        "prefix_best_start": pref_idx,
        "prefix_val_score": (
            None if prefix_winner is None else round_opt(prefix_winner.val_score, 3)
        ),
        "prefix_matches_full_winner": pref_idx == sol.best_start,
        "prefix_graded": pref_grade,
        "best_train_graded": best_tr_grade,
        "replay_sampling_mode": (
            "mdl_stratified_slope_grid" if mdl_active else "iid_hypergeometric"
        ),
        "replay_pool_size": replay_pool_n,
        "replay_pool_indices": list(pool_indices),
        "replay_val_metric": "primary_accuracy" if use_acc else "val_score",
        "replay_train_metric": "primary_accuracy" if use_acc else "train_objective",
        "first_16_objectives": [finite_or_none(s.objective) for s in sol.summaries[:16]],
        "prefix_val_curve": prefix_val_curve,
        "prefix_train_curve": prefix_tr_curve,
        "replay_val": _attach_prefix_grades_to_replay(
            [asdict(pt) for pt in val_curve.points], prefix_val_curve
        ),
        "replay_train": _attach_prefix_grades_to_replay(
            [asdict(pt) for pt in tr_curve.points], prefix_tr_curve
        ),
        "graded_starts": {
            str(idx): {mk: round_opt(mv) for mk, mv in gmap.items()}
            for idx, gmap in sorted(graded.items())
        },
    }


# === Baseline, historical, diagnostic, and scatter payloads ===


def _baseline_grade_callback(
    dataset: ControlDataset | None,
    res: BaselineRunResult,
    *,
    noisy_bundle: NoisyControlBundle | None = None,
) -> Callable[[int], dict[str, float | None]] | None:
    if dataset is None or res.solution is None or res.effective_config is None:
        return None
    sol = res.solution
    eff_cfg = res.effective_config

    def _grade(start_idx: int) -> dict[str, float | None]:
        if noisy_bundle is not None:
            if start_idx == sol.best_start:
                tr_p, te_p = sol.train_paths, sol.paths
            else:
                tr_p = decode_solution_start(
                    sol, start_idx, res.train_passages_used, dataset.reference_words, eff_cfg
                )
                te_p = decode_solution_start(
                    sol, start_idx, res.test_passages_used, dataset.reference_words, eff_cfg
                )
            pred_sp = spans_from_paths(
                te_p, boundaries=eff_cfg.boundaries, token_offsets=res.test_token_offsets
            )
            ng = grade_noisy_solution(
                noisy_bundle,
                pred_sp,
                frozen_train_map=freeze_training_code_map(tr_p),
                boundary_applicable=(noisy_bundle.noisy.boundaries == "hidden"),
            )
            return {
                "primary": ng.occurrence.exact_original_accuracy,
                "exact_occ": ng.occurrence.exact_original_accuracy,
                "boundary_f1": ng.boundary.f1,
                "boundary_precision": ng.boundary.precision,
                "boundary_recall": ng.boundary.recall,
                "cer": ng.cer.cer,
                "key_type_acc": ng.key.type_accuracy,
                "key_tok_acc": ng.key.token_weighted_accuracy,
            }
        sg = grade_baseline_start(dataset, res, start_idx)
        return {
            "primary": sg.exact_occ,
            "exact_occ": sg.exact_occ,
            "boundary_f1": sg.boundary_f1,
            "boundary_precision": sg.boundary_precision,
            "boundary_recall": sg.boundary_recall,
            "cer": sg.cer,
            "key_type_acc": sg.key_type_acc,
            "key_tok_acc": sg.key_tok_acc,
        }

    return _grade


def _baseline_train_decode_callback(
    dataset: ControlDataset | None, res: BaselineRunResult
) -> Callable[[int], tuple[tuple[tuple[str, str], ...], ...]] | None:
    if dataset is None or res.solution is None or res.effective_config is None:
        return None
    sol = res.solution
    eff_cfg = res.effective_config
    train_passages = (
        dataset.train_passages
        if eff_cfg.boundaries == dataset.boundaries
        else tuple(" ".join(c for c, _ in p) for p in sol.train_paths)
    )
    if not train_passages:
        return None

    def _dec(start_idx: int) -> tuple[tuple[tuple[str, str], ...], ...]:
        return decode_solution_start(
            sol, start_idx, train_passages, dataset.reference_words, eff_cfg
        )

    return _dec


def _historical_train_decode_callback(
    dataset: HistoricalDataset | None,
    reference_words: Sequence[str] | None,
    res: HistoricalRunResult,
) -> Callable[[int], tuple[tuple[tuple[str, str], ...], ...]] | None:
    if (
        dataset is None
        or reference_words is None
        or res.solution is None
        or res.effective_config is None
        or not dataset.train_passages
    ):
        return None
    sol = res.solution
    eff_cfg = res.effective_config

    def _dec(start_idx: int) -> tuple[tuple[tuple[str, str], ...], ...]:
        return decode_solution_start(
            sol, start_idx, dataset.train_passages, reference_words, eff_cfg
        )

    return _dec


def _val_positions_for_baseline(
    dataset: ControlDataset | None, sol: CipherSolution | None, eff_bmode: BoundaryMode
) -> int | None:
    if dataset is not None and eff_bmode == dataset.boundaries:
        return count_boundary_positions(dataset.val_passages, eff_bmode)
    if sol is not None and sol.val_paths and eff_bmode == "codes":
        return count_boundary_positions(
            tuple(" ".join(c for c, _ in p) for p in sol.val_paths), "codes"
        )
    return None


def ceiling_fields(
    ceiling: CeilingReport | None, exact_occ: float | None
) -> dict[str, object]:
    """Serialize ceiling fields and assert the runtime ``exact_occ <= hard_ceiling`` invariant.

    Examples:
        >>> ceiling_fields(None, 0.5)
        {}
    """
    if ceiling is None:
        return {}
    if (
        exact_occ is not None
        and math.isfinite(exact_occ)
        and exact_occ > ceiling.realized_ceiling + 1e-12
    ):
        raise ValueError(
            f"Exact accuracy {exact_occ:.6f} exceeds realized ceiling "
            f"{ceiling.realized_ceiling:.6f}"
        )
    return {
        "ceiling_structural": round_opt(ceiling.structural_ceiling),
        "ceiling_realized": round_opt(ceiling.realized_ceiling),
        "ceiling_nonnull_structural": round_opt(ceiling.structural_nonnull_ceiling),
        "ceiling_nonnull_realized": round_opt(ceiling.realized_nonnull_ceiling),
        "aligned_span_share": round_opt(ceiling.aligned_span_share),
        "ceiling_details": asdict(ceiling),
    }


def scatter_payload(scatter: CohortScatterDiagnostic | None) -> dict[str, object] | None:
    """Serialize a Figure 5a 100-start scatter diagnostic record.

    Examples:
        >>> scatter_payload(None) is None
        True
    """
    if scatter is None:
        return None
    gb = scatter.gold_before
    return {
        "train_glyphs": scatter.train_glyphs,
        "inventory_representability": round_opt(scatter.inventory_representability),
        "gold_before": {
            "profile_status": gb.profile_status,
            "profiled_train_obj": round_opt(gb.profiled_train_objective, 2),
            "profile_dual_gap_sum": round_opt(gb.profile_dual_gap_sum, 7),
            "test_exact_occ": round_opt(gb.test_exact_occurrence),
        },
        "points": [
            {
                "start_index": pt.start_index,
                "status": pt.status,
                "profile_status": pt.profile_status,
                "profiled_train_obj": round_opt(pt.profiled_train_objective, 2),
                "profile_dual_gap_sum": round_opt(pt.profile_dual_gap_sum, 7),
                "test_exact_occ": round_opt(pt.test_exact_occurrence),
                "x_bits_per_glyph": round_opt(pt.x_bits_per_glyph, 5),
                "is_best_start": pt.is_best_start,
            }
            for pt in scatter.points
        ],
    }


def _extract_grade_fields(
    res: BaselineRunResult, noisy_grade: NoisyGradeReport | None
) -> tuple[dict[str, object], float | None]:
    if noisy_grade is not None:
        n_occ = noisy_grade.occurrence
        cons = noisy_grade.consensus
        return (
            {
                "exact_occ": round_opt(n_occ.exact_original_accuracy),
                "exact_all": round_opt(n_occ.exact_original_accuracy),
                "exact_nonnull": round_opt(n_occ.original_nonnull_accuracy),
                "exact_null": round_opt(n_occ.original_null_accuracy),
                "exact_intact_occ": round_opt(n_occ.exact_intact_accuracy),
                "occurrence_counts": asdict(n_occ),
                "boundary_f1": round_opt(noisy_grade.boundary.f1),
                "boundary_precision": round_opt(noisy_grade.boundary.precision),
                "boundary_recall": round_opt(noisy_grade.boundary.recall),
                "boundary_counts": asdict(noisy_grade.boundary),
                "cer": round_opt(noisy_grade.cer.cer),
                "cer_counts": asdict(noisy_grade.cer),
                "key_type_acc": round_opt(noisy_grade.key.type_accuracy),
                "key_tok_acc": round_opt(noisy_grade.key.token_weighted_accuracy),
                "key_counts": asdict(noisy_grade.key),
                "cons_nonempty": None if cons is None else cons.nonempty_count,
                "cons_nonempty_prec": None if cons is None else round_opt(cons.nonempty_precision),
                "cons_empty": None if cons is None else cons.empty_count,
                "cons_empty_prec": None if cons is None else round_opt(cons.empty_precision),
                "cons_eligible_types": None if cons is None else cons.eligible_types,
            },
            n_occ.exact_original_accuracy,
        )
    g = res.grade
    cons = g.consensus
    return (
        {
            "exact_occ": round_opt(g.occurrence.exact_accuracy),
            "exact_all": round_opt(g.occurrence.exact_accuracy),
            "exact_nonnull": round_opt(g.occurrence.nonempty_accuracy),
            "exact_null": round_opt(g.occurrence.null_accuracy),
            "null_precision": round_opt(g.occurrence.null_precision),
            "null_recall": round_opt(g.occurrence.null_recall),
            "exact_intact_occ": round_opt(g.occurrence.exact_accuracy),
            "occurrence_counts": asdict(g.occurrence),
            "boundary_f1": round_opt(g.boundary.f1),
            "boundary_precision": round_opt(g.boundary.precision),
            "boundary_recall": round_opt(g.boundary.recall),
            "boundary_counts": asdict(g.boundary),
            "cer": round_opt(g.cer.cer),
            "cer_counts": asdict(g.cer),
            "key_type_acc": round_opt(g.key.type_accuracy),
            "key_tok_acc": round_opt(g.key.token_weighted_accuracy),
            "key_counts": asdict(g.key),
            "cons_nonempty": None if cons is None else cons.nonempty_count,
            "cons_nonempty_prec": None if cons is None else round_opt(cons.nonempty_precision),
            "cons_empty": None if cons is None else cons.empty_count,
            "cons_empty_prec": None if cons is None else round_opt(cons.empty_precision),
            "cons_eligible_types": None if cons is None else cons.eligible_types,
        },
        g.occurrence.exact_accuracy,
    )


def baseline_payload(
    job: RunJobSpec,
    res: BaselineRunResult,
    plan: ReproPlan,
    *,
    dataset: ControlDataset | None = None,
    ceiling: CeilingReport | None = None,
    noisy_grade: NoisyGradeReport | None = None,
    noisy_bundle: NoisyControlBundle | None = None,
    scatter: CohortScatterDiagnostic | None = None,
) -> dict[str, object]:
    """Serialize one Grade-A / ablation / operating-limit job result to JSON-ready dict.

    Examples:
        >>> callable(baseline_payload)
        True
    """
    sol = res.solution
    eff_cfg = res.effective_config
    eff_bmode: BoundaryMode = job.boundaries if eff_cfg is None else eff_cfg.boundaries
    val_positions = _val_positions_for_baseline(dataset, sol, eff_bmode)
    val_sc_clean = finite_or_none(res.val_score) if res.val_scorable else None
    val_bpp = (
        val_sc_clean / (float(val_positions) * math.log(2.0))
        if val_sc_clean is not None and val_positions is not None and val_positions > 0
        else None
    )
    forced = 0 if job.homophonic_warmstart else None
    starts_stratified = (
        sol.start_kind_used == "width_stratified"
        if sol is not None
        else (job.start_kind == "width_stratified" or (job.start_kind == "auto" and res.mdl_active))
    )
    pr = prefix_and_replay_summary(
        sol,
        plan.diagnostic_starts,
        forced_start_index=forced,
        grade_start=_baseline_grade_callback(dataset, res, noisy_bundle=noisy_bundle),
        grade_all_for_replay=job.grade_replay_starts,
        mdl_active=starts_stratified,
        val_positions=val_positions,
        allow_null=job.allow_nulls if eff_cfg is None else eff_cfg.allow_nulls,
        decode_train_start=_baseline_train_decode_callback(dataset, res),
    )
    pg_raw = pr.get("prefix_graded") if pr is not None else None
    pg = pg_raw if is_obj_dict(pg_raw) else {}
    grade_dict, raw_exact = _extract_grade_fields(res, noisy_grade)
    dir_dict: dict[str, object] | None = None
    if dataset is not None and noisy_grade is None:
        pred_sp: Sequence[OccurrenceSpan] = ()
        if sol is not None:
            pred_sp = spans_from_paths(
                sol.paths, boundaries=eff_bmode, token_offsets=res.test_token_offsets
            )
        elif res.test_pred_spans:
            pred_sp = res.test_pred_spans
        if pred_sp:
            dir_dict = directional_to_json(compute_directional_metrics(pred_sp, dataset.test_gold))
    cons_gold = (
        noisy_bundle.clean.val_gold
        if noisy_bundle is not None
        else (None if dataset is None else dataset.val_gold)
    )
    eff_constrain = (
        False
        if job.arm == "known_key"
        else (job.constrain_mean_length if sol is None else sol.constrain_mean_length)
    )
    return {
        "run_id": job.run_id,
        "section": job.section,
        "regime": job.regime,
        "arm": job.arm,
        **job_identity(plan, job, effective_boundaries=eff_bmode),
        "effective_max_code_length": (
            job.max_code_length if eff_cfg is None else eff_cfg.max_code_length
        ),
        "effective_max_unit_length": (
            job.max_unit_length if eff_cfg is None else eff_cfg.max_unit_length
        ),
        "realized_mean_length": round_opt(res.mean_length, 4),
        "mdl_active": res.mdl_active,
        "start_kind_used": None if sol is None else sol.start_kind_used,
        "e_steps": None if sol is None else sol.e_steps,
        "scalar_probes": None if sol is None else sol.scalar_probes,
        "total_forward_passes": None if sol is None else (sol.e_steps + sol.scalar_probes),
        "effective_constrain_mean_length": eff_constrain,
        "mean_length_source": mean_length_source(
            job, sol, eff_bmode, mdl_active=res.mdl_active
        ),
        "wave_size": job.wave_size,
        **grade_dict,
        "directional": dir_dict,
        **ceiling_fields(ceiling, raw_exact),
        "consensus_sensitivity": consensus_sensitivity_payload(
            sol,
            allow_null=job.allow_nulls,
            gold_val_spans=cons_gold,
        ),
        "val_score": round_opt(res.val_score, 2),
        "val_score_full": val_sc_clean,
        "val_scored_positions": val_positions,
        "val_bits_per_position": val_bpp,
        "val_scorable": res.val_scorable,
        "learned_null_frac": round_opt(res.learned_null_fraction),
        "train_vocab_size": res.train_vocab_size,
        "reading_inventory_size": None if sol is None else len(sol.units),
        "test_oov_tokens": res.test_oov_tokens,
        "segmenter_vocab_size": res.segmenter_vocab_size,
        "segmenter_max_width": res.segmenter_max_width,
        "convergence": convergence_summary(sol),
        "train_viterbi_code_width_hist": train_code_width_hist(sol),
        "wall_seconds": round_opt(res.wall_seconds, 2),
        "fit_wall_seconds": round_opt(res.fit_wall_seconds, 2),
        "prefix_k": None if pr is None else pr.get("prefix_k"),
        "prefix_best_start": None if pr is None else pr.get("prefix_best_start"),
        "prefix_exact_occ": pg.get("exact_occ"),
        "prefix_boundary_f1": pg.get("boundary_f1"),
        "prefix_cer": pg.get("cer"),
        "prefix_key_type_acc": pg.get("key_type_acc"),
        "prefix_key_tok_acc": pg.get("key_tok_acc"),
        "prefix_replay": pr,
        "scatter": scatter_payload(scatter),
    }


def _shuffle_rank_and_p(
    sh: ShuffleControlReport, real_sc: float | None
) -> tuple[int | None, int, float]:
    n_shuf = len(sh.runs)
    if real_sc is None:
        return None, 0, 1.0
    better = sum(
        1
        for r in sh.runs
        if r.val_scorable and math.isfinite(r.val_score) and r.val_score > real_sc
    )
    ties = sum(
        1
        for r in sh.runs
        if r.val_scorable and math.isfinite(r.val_score) and r.val_score == real_sc
    )
    unscorable = sum(1 for r in sh.runs if not (r.val_scorable and math.isfinite(r.val_score)))
    p_val = float(1 + better + ties + unscorable) / float(1 + n_shuf)
    return 1 + better, ties, p_val


def shuffle_control_payload(sh: ShuffleControlReport | None) -> dict[str, object] | None:
    """Serialize a bundled ``ShuffleControlReport`` with both best-shuffle and median gaps.

    Examples:
        >>> shuffle_control_payload(None) is None
        True
    """
    if sh is None:
        return None
    denom_bits = float(sh.val_glyphs) * math.log(2.0)
    pos_ok = sh.val_glyphs > 0
    real_sc = finite_or_none(sh.real_val_score) if sh.real_val_scorable else None
    real_bits = None if real_sc is None else real_sc / math.log(2.0)
    real_bpp = None if (real_sc is None or not pos_ok) else real_sc / denom_bits
    med_sc = finite_or_none(sh.median_shuffle_score)
    med_bpp = None if (med_sc is None or not pos_ok) else med_sc / denom_bits
    finite_scores = [
        float(r.val_score)
        for r in sh.runs
        if r.val_scorable and math.isfinite(r.val_score)
    ]
    max_sc = max(finite_scores) if finite_scores else None
    max_bpp = None if (max_sc is None or not pos_ok) else max_sc / denom_bits
    gap_bits = None if (real_sc is None or med_sc is None) else (real_sc - med_sc) / math.log(2.0)
    gap_best_bpp = None if (real_bpp is None or max_bpp is None) else real_bpp - max_bpp
    gap_med_bpp = finite_or_none(sh.gap_bits_per_glyph)
    real_rank, ties, mc_p = _shuffle_rank_and_p(sh, real_sc)
    replicates: list[dict[str, object]] = []
    for r in sh.runs:
        r_sc = finite_or_none(r.val_score) if r.val_scorable else None
        replicates.append(
            {
                "replicate": r.replicate,
                "shuffle_seed": r.shuffle_seed,
                "val_score": r_sc,
                "val_score_bits": None if r_sc is None else r_sc / math.log(2.0),
                "bits_per_position": None if (r_sc is None or not pos_ok) else r_sc / denom_bits,
                "val_scorable": r.val_scorable,
                "consensus_count": r.consensus_count,
                "nonempty_consensus_count": r.nonempty_consensus_count,
                "empty_consensus_count": r.empty_consensus_count,
                "null_fraction": finite_or_none(r.null_fraction),
                "stationary_starts": r.stationary_starts,
                "capped_starts": r.capped_starts,
                "failed_starts": r.failed_starts,
                "best_start_status": r.best_start_status,
                "status": r.status,
                "consensus_sensitivity": _shuffle_sensitivity_map(r.consensus_sensitivity),
            }
        )
    return {
        "scored_positions": sh.val_glyphs,
        "real_val_score": real_sc,
        "real_val_score_bits": real_bits,
        "real_bits_per_position": real_bpp,
        "real_val_scorable": sh.real_val_scorable,
        "median_shuffle_score": med_sc,
        "median_shuffle_bits_per_position": med_bpp,
        "max_shuffle_score": max_sc,
        "max_shuffle_bits_per_position": max_bpp,
        "gap_bits": gap_bits,
        "gap_bits_per_position": gap_med_bpp,
        "gap_over_median_bits_per_position": gap_med_bpp,
        "gap_over_best_bits_per_position": gap_best_bpp,
        "monte_carlo_p": mc_p,
        "num_shuffles": len(sh.runs),
        "total_compared": len(sh.runs) + 1,
        "finite_shuffle_count": sh.finite_shuffle_count,
        "real_rank": real_rank,
        "exact_tie_count": ties,
        "max_shuffle_consensus": sh.max_shuffle_consensus,
        "max_shuffle_nonempty_consensus": sh.max_shuffle_nonempty_consensus,
        "max_shuffle_empty_consensus": sh.max_shuffle_empty_consensus,
        "max_shuffle_nonempty_by_threshold": _max_shuffle_sensitivity_by_threshold(sh),
        "replicates": replicates,
    }


def key_grade_payload(kg: HistoricalKeyGrade | None) -> dict[str, object] | None:
    """Serialize ``HistoricalKeyGrade`` including shared-denominator fields.

    Examples:
        >>> key_grade_payload(None) is None
        True
    """
    if kg is None:
        return None
    return {
        "matched_types": kg.matched_types,
        "matched_types_orth": kg.matched_types_orth,
        "gradable_types": kg.gradable_types,
        "representable_types": kg.representable_types,
        "representable_reading_types": kg.representable_reading_types,
        "admitted_code_types": kg.admitted_code_types,
        "type_accuracy": finite_or_none(kg.type_accuracy),
        "type_accuracy_orth": finite_or_none(kg.type_accuracy_orth),
        "matched_tokens_orth": kg.matched_tokens_orth,
        "gradable_tokens": kg.gradable_tokens,
        "token_weighted_accuracy_orth": finite_or_none(kg.token_weighted_accuracy_orth),
        "shared_gradable_tokens": kg.shared_gradable_tokens,
        "shared_matched_tokens_orth": kg.shared_matched_tokens_orth,
        "shared_weighted_accuracy_orth": finite_or_none(kg.shared_weighted_accuracy_orth),
        "witness_null_types": kg.witness_null_types,
        "matched_null_types": kg.matched_null_types,
        "false_positive_null_types": kg.false_positive_null_types,
        "predicted_null_types_total": kg.predicted_null_types_total,
        "null_groups": {
            g.group: {"matched": g.matched, "total": g.total, "admitted": g.admitted}
            for g in kg.null_group_grades
        },
    }


def _excerpts_payload(excerpts: Sequence[ExtractedExcerpt]) -> list[dict[str, object]]:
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


def _historical_grade_callback(
    dataset: HistoricalDataset | None,
    reference_words: Sequence[str] | None,
    res: HistoricalRunResult,
) -> Callable[[int], dict[str, float | None]] | None:
    if (
        dataset is None
        or reference_words is None
        or res.solution is None
        or res.effective_config is None
    ):
        return None
    sol = res.solution
    eff_cfg = res.effective_config

    def _grade(start_idx: int) -> dict[str, float | None]:
        sg = grade_historical_start(dataset, sol, start_idx, reference_words, eff_cfg)
        return {
            "primary": sg.key_type_orth,
            "key_type_orth": sg.key_type_orth,
            "key_tok_orth": sg.key_tok_orth,
            "key_shared_tok_orth": sg.key_shared_tok_orth,
            "cer": sg.witness_cer_orth,
        }

    return _grade


def historical_payload(
    job: RunJobSpec,
    res: HistoricalRunResult,
    plan: ReproPlan,
    *,
    effective_boundaries: str | None = None,
    dataset: HistoricalDataset | None = None,
    reference_words: Sequence[str] | None = None,
    ceiling_single_letter: float | None = None,
    ceiling_single_letter_with_nulls: float | None = None,
) -> dict[str, object]:
    """Serialize one Grade-B / Grade-C / negative-control historical result.

    Examples:
        >>> callable(historical_payload)
        True
    """
    kg = res.key_grade
    sh = res.shuffle_report
    sol = res.solution
    eff_b_str = job.boundaries if effective_boundaries is None else effective_boundaries
    eff_bmode: BoundaryMode = (
        "codes" if eff_b_str == "codes" else ("words" if eff_b_str == "words" else "hidden")
    )
    val_positions = (
        sh.val_glyphs
        if sh is not None
        else (
            count_boundary_positions(dataset.val_passages, eff_bmode)
            if dataset is not None
            else None
        )
    )
    val_sc_clean = finite_or_none(res.val_score) if res.val_scorable else None
    val_bpp = (
        val_sc_clean / (float(val_positions) * math.log(2.0))
        if val_sc_clean is not None and val_positions is not None and val_positions > 0
        else None
    )
    starts_stratified = (
        sol.start_kind_used == "width_stratified"
        if sol is not None
        else (job.start_kind == "width_stratified" or (job.start_kind == "auto" and res.mdl_active))
    )
    pr = prefix_and_replay_summary(
        sol,
        plan.diagnostic_starts,
        grade_start=_historical_grade_callback(dataset, reference_words, res),
        grade_all_for_replay=job.grade_replay_starts,
        mdl_active=starts_stratified,
        val_positions=val_positions,
        allow_null=(
            job.allow_nulls if res.effective_config is None else res.effective_config.allow_nulls
        ),
        decode_train_start=_historical_train_decode_callback(dataset, reference_words, res),
    )
    pg_raw = pr.get("prefix_graded") if pr is not None else None
    pg = pg_raw if is_obj_dict(pg_raw) else {}
    sh_payload = shuffle_control_payload(sh)
    gap_best = (
        None if sh_payload is None else sh_payload.get("gap_over_best_bits_per_position")
    )
    return {
        "run_id": job.run_id,
        "section": job.section,
        "regime": job.regime,
        "arm": job.arm,
        "grade": res.grade,
        **job_identity(plan, job, effective_boundaries=eff_b_str),
        "effective_max_code_length": res.effective_max_code_length,
        "effective_max_unit_length": res.effective_max_unit_length,
        "realized_mean_length": round_opt(res.mean_length, 4),
        "mdl_active": res.mdl_active,
        "start_kind_used": None if sol is None else sol.start_kind_used,
        "e_steps": None if sol is None else sol.e_steps,
        "scalar_probes": None if sol is None else sol.scalar_probes,
        "total_forward_passes": None if sol is None else (sol.e_steps + sol.scalar_probes),
        "effective_constrain_mean_length": (
            job.constrain_mean_length if sol is None else sol.constrain_mean_length
        ),
        "mean_length_source": mean_length_source(
            job, sol, eff_b_str, mdl_active=res.mdl_active
        ),
        "reference": res.reference_label,
        "num_shuffles": job.num_shuffles,
        "key_type_orth": None if kg is None else round_opt(kg.type_accuracy_orth),
        "key_tok_orth": None if kg is None else round_opt(kg.token_weighted_accuracy_orth),
        "key_shared_tok_orth": None if kg is None else round_opt(kg.shared_weighted_accuracy_orth),
        "ceiling_single_letter": round_opt(ceiling_single_letter),
        "ceiling_single_letter_with_nulls": round_opt(ceiling_single_letter_with_nulls),
        "witness_null_types": None if kg is None else kg.witness_null_types,
        "matched_null_types": None if kg is None else kg.matched_null_types,
        "false_positive_null_types": None if kg is None else kg.false_positive_null_types,
        "key_grade_details": key_grade_payload(kg),
        "secondary_key_grades": {
            name: key_grade_payload(skg) for name, skg in res.secondary_key_grades.items()
        }
        if res.secondary_key_grades
        else None,
        "frozen_train_map": dict(res.frozen_train_map) if res.frozen_train_map else None,
        "train_code_counts": dict(res.train_code_counts) if res.train_code_counts else None,
        "dataset_stats": (
            dict(dataset.realized_stats) if dataset is not None and dataset.realized_stats else None
        ),
        "witness_cer": round_opt(res.witness_cer),
        "witness_cer_orth": round_opt(res.witness_cer_orth),
        "witness_cer_edit_errors": res.witness_cer_edit_errors,
        "witness_cer_orth_edit_errors": res.witness_cer_orth_edit_errors,
        "witness_cer_gold_chars": res.witness_cer_gold_chars,
        "witness_cer_leaf_details": (
            [asdict(d) for d in res.witness_cer_leaf_details]
            if res.witness_cer_leaf_details
            else None
        ),
        "witness_mean_passage_agreement": round_opt(res.witness_mean_passage_agreement),
        "val_witness_cer_orth": round_opt(res.val_witness_cer_orth),
        "cons_nonempty": res.consensus_nonempty,
        "cons_empty": res.consensus_empty,
        "consensus_sensitivity": consensus_sensitivity_payload(
            sol,
            allow_null=job.allow_nulls,
            witness_key=None if dataset is None else dataset.witness_key,
        ),
        "shuffle_gap_bpg": None if sh is None else round_opt(sh.gap_bits_per_glyph),
        "shuffle_gap_best_bpg": round_opt(gap_best) if isinstance(gap_best, float) else None,
        "shuffle_max_nonempty_pins": None if sh is None else sh.max_shuffle_nonempty_consensus,
        "shuffle_control": sh_payload,
        "excerpt_raw": res.excerpt_raw_output,
        "excerpts": _excerpts_payload(res.excerpts),
        "learned_null_frac": round_opt(res.learned_null_fraction),
        "train_vocab_size": res.train_vocab_size,
        "reading_inventory_size": None if sol is None else len(sol.units),
        "val_oov_tokens": res.val_oov_tokens,
        "eval_oov_tokens": res.eval_oov_tokens,
        "val_score": round_opt(res.val_score, 2),
        "val_score_full": val_sc_clean,
        "val_scored_positions": val_positions,
        "val_bits_per_position": val_bpp,
        "val_scorable": res.val_scorable,
        "convergence": convergence_summary(sol),
        "train_viterbi_code_width_hist": train_code_width_hist(sol),
        "wall_seconds": round_opt(res.wall_seconds, 2),
        "fit_wall_seconds": round_opt(res.fit_wall_seconds, 2),
        "prefix_k": None if pr is None else pr.get("prefix_k"),
        "prefix_best_start": None if pr is None else pr.get("prefix_best_start"),
        "prefix_key_type_orth": pg.get("key_type_orth"),
        "prefix_key_tok_orth": pg.get("key_tok_orth"),
        "prefix_cer": pg.get("cer"),
        "prefix_replay": pr,
    }


def _diag_point_payload(
    pt: object, gold_obj: float | None, denom_bits: float
) -> dict[str, object]:
    from .baselines import KnownKeyPoint

    assert isinstance(pt, KnownKeyPoint)
    delta_bpg = (
        (pt.profiled_train_objective - gold_obj) / denom_bits
        if (
            pt.profiled_train_objective is not None
            and gold_obj is not None
            and denom_bits > 0.0
        )
        else None
    )
    return {
        "label": pt.label,
        "status": pt.status,
        "fit_status": pt.status,
        "profile_status": pt.profile_status,
        "profiled_train_obj": round_opt(pt.profiled_train_objective, 2),
        "profiled_train_obj_full": finite_or_none(pt.profiled_train_objective),
        "x_bits_per_glyph": round_opt(delta_bpg, 5),
        "delta_bits_per_glyph": round_opt(delta_bpg, 5),
        "profile_dual_gap_sum": round_opt(pt.profile_dual_gap_sum, 7),
        "test_exact_occ": round_opt(pt.test_exact_occurrence),
        "realized_mean_length": round_opt(pt.realized_mean_length, 4),
    }


def diag_payload(
    job: RunJobSpec,
    diag: KnownKeyDiagnostic,
    wall_s: float,
    plan: ReproPlan,
    *,
    realized_mean_length: float | None = None,
) -> dict[str, object]:
    """Serialize one Section 7.2 known-key EM diagnostic job.

    Examples:
        >>> callable(diag_payload)
        True
    """
    pts = (diag.gold_before, diag.gold_after, diag.perturbed_before, diag.perturbed_after)
    denom_bits = float(diag.train_glyphs) * math.log(2.0)
    gold_obj = diag.gold_before.profiled_train_objective
    term_ml = (
        diag.gold_after.realized_mean_length
        if diag.gold_after.realized_mean_length is not None
        else realized_mean_length
    )
    return {
        "run_id": job.run_id,
        "section": job.section,
        "regime": job.regime,
        "arm": job.arm,
        **job_identity(plan, job),
        "effective_max_code_length": job.max_code_length,
        "effective_max_unit_length": job.max_unit_length,
        "train_glyphs": diag.train_glyphs,
        "mdl_active": diag.mdl_active,
        "realized_mean_length": round_opt(term_ml, 4),
        "gold_after_mean_length": round_opt(diag.gold_after.realized_mean_length, 4),
        "perturbed_after_mean_length": round_opt(diag.perturbed_after.realized_mean_length, 4),
        "effective_constrain_mean_length": diag.effective_constrain_mean_length,
        "mean_length_source": mean_length_source(
            job, None, job.boundaries, mdl_active=diag.mdl_active
        ),
        "inventory_representability": round_opt(diag.inventory_representability),
        "wall_seconds": round_opt(wall_s, 2),
        "points": [_diag_point_payload(pt, gold_obj, denom_bits) for pt in pts],
    }
