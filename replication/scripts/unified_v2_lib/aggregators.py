"""Aggregate verified Unified v2, Prose SA, and v1 receipts into tables, figures, and crosswalk.

File map:
- Typed output containers: frozen records holding Table 2, Table 3, Appendix E1-E4, figures,
  and claim-to-receipt crosswalk entries.
- Metric extractors: deterministic extraction and formatting helpers with explicit rounding rules.
- Table builders: Group A, Group B, Classics, Group C, Appendix E1/E2/E3/E4, Package D, and L6/L7.
- Figure series builders: Fig 4 ablations + replay curves, Fig E1 corruption, Fig E2 jumbles.
- Public entrypoint: ``build_export_bundle``.
"""

# pyright: strict

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Mapping, Sequence
from typing import Final

from attrs import define
from attrs import evolve as replace

from .comparisons import compare_orders, damage_series, record
from .receipts import (
    CrosswalkClaim,
    LoadedReceipt,
    MetricSeries,
    ReceiptCatalog,
    as_float,
    as_int,
    is_obj_dict,
    is_obj_list,
    summarize_metric,
)

# === Typed output containers ===


@define(frozen=True, slots=True)
class Table1Row:
    """One row of Main Table 2 (Group A, Group B unsegmented archives, or Classics Kp=1)."""

    section: str
    cipher: str
    lang: str
    features: tuple[bool, bool, bool, bool, bool]
    vocab_str: str
    nv_str: str
    metric_label: str
    joint_em_cell: str
    seg_em_cell: str
    ct2_cell: str
    ctts_cell: str
    joint_primary_mean: float | None
    joint_all_mean: float | None
    receipt_ids: tuple[str, ...]


@define(frozen=True, slots=True)
class Table2Row:
    """One row of Main Table 3 (Group C and calibration shuffle controls)."""

    section: str
    tag: str
    cipher: str
    lang: str
    boundaries: str
    real_val_bpp: float | None
    real_val_bpg: float | None
    best_shuf_bpp: float | None
    median_shuf_bpp: float | None
    gain_best_bpp: float | None
    gain_best_bpg: float | None
    gain_median_bpp: float | None
    rank: int | None
    total_runs: int
    monte_carlo_p: float | None
    num_shuffles_loaded: int
    finite_shuffles: int
    intact_cons_lexical: int | None
    intact_cons_mark: int | None
    intact_cons_empty: int | None
    intact_cons_nonempty_incl_mark: int | None
    max_jumbled_readings: int | None
    max_jumbled_nulls: int | None
    strongest_jumble_id: int | None
    strongest_jumble_cons_lexical: int | None
    strongest_jumble_cons_mark: int | None
    strongest_jumble_cons_empty: int | None
    strongest_jumble_cons_nonempty_incl_mark: int | None
    centered_jumble_offsets: tuple[float, ...]
    receipt_ids: tuple[str, ...]


@define(frozen=True, slots=True)
class ArchivalSeedComparisonRow:
    """Seed-1 vs Seed-2 stability and secondary diagnostics for one archival cipher."""

    cipher: str
    primary_job_id: str
    seed2_job_id: str
    primary_type_pct: float | None
    primary_shared_pct: float | None
    primary_char_pct: float | None
    seed2_type_pct: float | None
    seed2_shared_pct: float | None
    seed2_char_pct: float | None
    representable_types: int | None
    gradable_types: int | None
    wall_s_primary: float | None
    gpu_peak_mb_primary: float | None


@define(frozen=True, slots=True)
class NullBreakdownRow:
    """Raw vs merged null and explicit space-mark breakdown for Copiale and key-witness archives."""

    cipher: str
    job_id: str
    key_hits: int | None
    key_total: int | None
    witness_nulls: int | None
    merged_null_matched: int | None
    merged_null_fp: int | None
    direct_null_matched: int | None
    direct_null_fp: int | None
    direct_roman_null_matched: int | None
    direct_roman_null_total: int | None
    roman_spaces_matched: int | None
    roman_spaces_total: int | None
    explicit_space_mark_matched: int | None
    explicit_space_mark_total: int | None
    merged_roman_null_matched: int | None
    merged_roman_null_total: int | None
    merged_space_mark_matched: int | None
    merged_space_mark_total: int | None
    learned_rho_null_mid: float | None
    learned_rho_null_space: float | None
    learned_p_mark: float | None
    learned_rho_escape: float | None


@define(frozen=True, slots=True)
class PackageDFactorialRow:
    """One cell of the Package D 2x2 factorial (Ariosto vs Prose x Narrow vs Wide)."""

    cipher: str
    corpus: str
    menu: str
    job_id: str
    num_units: int | None
    key_type_pct: float | None
    key_shared_pct: float | None
    key_token_pct: float | None
    char_acc_pct: float | None
    learned_p_mark: float | None
    wall_seconds: float | None


@define(frozen=True, slots=True)
class StressCaseRow:
    """One row of Appendix E2 stress tests (Ceva dialect/1k + Biglia polyphonic)."""

    case_label: str
    condition: str
    job_id: str
    ref_words: int
    lm_order: int
    key_type_pct: float | None
    key_shared_pct: float | None
    cons_lexical: int | None
    cons_mark: int | None
    cons_empty: int | None
    cons_nonempty_incl_mark: int | None
    val_bpg: float | None


@define(frozen=True, slots=True)
class L67FailureRow:
    """One row of the 6-run selective L6/L7 failure disclosure."""

    job_id: str
    regime_label: str
    key_seed: int
    exact_all_pct: float | None
    nonempty_pct: float | None
    boundary_f1_pct: float | None
    cer_pct: float | None
    wall_seconds: float | None


@define(frozen=True, slots=True)
class SaSensitivityRow:
    """One row of Appendix Table E3 (locked-v1 SA setting/budget sensitivity)."""

    case_label: str
    nv_str: str
    nulls_str: str
    tool: str
    setting: str
    ceiling_pct: float | None
    score_1x_pct: float | None
    wall_1x_s: float | None
    score_5x_pct: float | None
    wall_5x_s: float | None
    receipt_ids: tuple[str, ...]


@define(frozen=True, slots=True)
class ExtendedBudgetRow:
    """Comparison of default 64x120 vs extended 64x240 update caps on Group A controls."""

    regime_label: str
    default_nonnull: MetricSeries
    default_all: MetricSeries
    ext240_nonnull: MetricSeries
    ext240_all: MetricSeries
    default_wall_s: MetricSeries
    ext240_wall_s: MetricSeries
    nv: str
    default_boundary_f1: float | None
    ext240_boundary_f1: float | None
    fixed_nonnull: MetricSeries | None
    fixed_all: MetricSeries | None
    fixed_wall_s: float | None
    fixed_boundary_f1: float | None


@define(frozen=True, slots=True)
class AblationPoint:
    """One plotted bar/dot entry in Figure 4 component ablations."""

    row_key: str
    row_label: str
    group: str
    l5_series: MetricSeries | None
    g122_series: MetricSeries | None
    ceva_series: MetricSeries | None


@define(frozen=True, slots=True)
class NoiseCurvePoint:
    """One noise-rate point in Figure E1 corruption sensitivity."""

    noise_pct: int
    nonnull: MetricSeries
    all_occ: MetricSeries
    intact: MetricSeries


@define(frozen=True, slots=True)
class ArchivalExtraContrastRow:
    """Extra Appendix E2 contrasts (Morosini 34 entries, Acciaiuoli clerk, Pallotto CTTS-cap)."""

    label: str
    setting: str
    joint_em_cell: str
    seg_em_cell: str
    ct2_cell: str
    ctts_cell: str
    receipt_ids: tuple[str, ...]


@define(frozen=True, slots=True)
class ExportBundle:
    """Complete aggregated output powering tables, crosswalk, summary, and figures."""

    table1_rows: tuple[Table1Row, ...]
    table2_rows: tuple[Table2Row, ...]
    archival_seeds: tuple[ArchivalSeedComparisonRow, ...]
    archival_extra_contrasts: tuple[ArchivalExtraContrastRow, ...]
    given_archival_rows: tuple[Table1Row, ...]
    classic_kp4_rows: tuple[Table1Row, ...]
    null_breakdowns: tuple[NullBreakdownRow, ...]
    pkgd_rows: tuple[PackageDFactorialRow, ...]
    stress_rows: tuple[StressCaseRow, ...]
    l67_rows: tuple[L67FailureRow, ...]
    sa_sens_rows: tuple[SaSensitivityRow, ...]
    ext_budget_rows: tuple[ExtendedBudgetRow, ...]
    ablation_points: tuple[AblationPoint, ...]
    l5_noise_curve: tuple[NoiseCurvePoint, ...]
    l5_insertions: tuple[NoiseCurvePoint, ...]
    l1_v2_noise_curve: tuple[NoiseCurvePoint, ...]
    l1_ct2_noise_curve: tuple[NoiseCurvePoint, ...]
    l1_ctts_noise_curve: tuple[NoiseCurvePoint, ...]
    crosswalk: tuple[CrosswalkClaim, ...]
    control_results: Mapping[str, object] | None = None


# === Metric extractors and formatting helpers ===


def fmt_pct1(val: float | None) -> str:
    """Format a [0, 1] fraction as 1-decimal percentage string (or ``n/a``).

    Examples:
        >>> fmt_pct1(0.9533)
        '95.3'
        >>> fmt_pct1(None)
        'n/a'
    """
    return "n/a" if val is None else f"{100.0 * val:.1f}"


def fmt_pair_pct1(a: float | None, b: float | None) -> str:
    """Format a pair of fractions as ``XX.X / YY.Y`` (or ``n/a`` if both absent).

    Examples:
        >>> fmt_pair_pct1(0.5, 0.125)
        '50.0 / 12.5'
    """
    if a is None and b is None:
        return "n/a"
    return f"{fmt_pct1(a)} / {fmt_pct1(b)}"


def _rate(rec: LoadedReceipt | None, matched: str, total: str, fraction: str) -> float | None:
    """Use counts before rounding. Some records store only the fraction."""
    if rec is None:
        return None
    n = as_int(rec.payload.get(total))
    hits = as_int(rec.payload.get(matched))
    if hits is not None and n is not None and n > 0:
        return hits / n
    return as_float(rec.payload.get(fraction))


def _v2_exact_all(rec: LoadedReceipt | None) -> float | None:
    return _rate(rec, "exact_matched", "exact_gold_total", "exact_accuracy")


def _v2_nonempty(rec: LoadedReceipt | None) -> float | None:
    val = _rate(rec, "nonempty_matched", "nonempty_gold", "nonempty_accuracy")
    return val if val is not None else _v2_exact_all(rec)


def _v2_intact(rec: LoadedReceipt | None) -> float | None:
    if rec is None:
        return None
    val = as_float(rec.payload.get("exact_intact_accuracy"))
    return val if val is not None else _v2_exact_all(rec)


def _v1_exact_all(rec: LoadedReceipt | None) -> float | None:
    if rec is None:
        return None
    val = as_float(rec.payload.get("exact_all"))
    return val if val is not None else as_float(rec.payload.get("exact_occ"))


def _v1_nonnull(rec: LoadedReceipt | None) -> float | None:
    if rec is None:
        return None
    val = as_float(rec.payload.get("exact_nonnull"))
    return val if val is not None else _v1_exact_all(rec)


def _v2_char_acc(rec: LoadedReceipt | None) -> float | None:
    if rec is None:
        return None
    errors = as_int(rec.payload.get("witness_cer_orth_edit_errors"))
    characters = as_int(rec.payload.get("witness_cer_gold_chars"))
    if errors is not None and characters is not None and characters > 0:
        return max(0.0, 1.0 - errors / characters)
    direct = as_float(rec.payload.get("witness_char_accuracy_orth"))
    if direct is not None:
        return direct
    cer = as_float(rec.payload.get("witness_cer_orth"))
    return (1.0 - cer) if cer is not None else None


def _v1_char_acc(rec: LoadedReceipt | None) -> float | None:
    if rec is None:
        return None
    cer = as_float(rec.payload.get("witness_cer_orth"))
    return (1.0 - cer) if cer is not None else None


def _v2_key_type(rec: LoadedReceipt | None) -> float | None:
    return _rate(rec, "key_matched_types_orth", "key_gradable_types", "key_type_accuracy_orth")


def _v2_key_shared(rec: LoadedReceipt | None) -> float | None:
    return None if rec is None else as_float(rec.payload.get("key_shared_accuracy_orth"))


def _v1_key_type(rec: LoadedReceipt | None) -> float | None:
    return None if rec is None else as_float(rec.payload.get("key_type_orth"))


def _v1_key_shared(rec: LoadedReceipt | None) -> float | None:
    return None if rec is None else as_float(rec.payload.get("key_shared_tok_orth"))


def _pool_sforza_char_acc(
    r1: LoadedReceipt | None, r2: LoadedReceipt | None
) -> tuple[float | None, int | None, int | None]:
    if r1 is None or r2 is None:
        return None, None, None
    e1 = as_int(r1.payload.get("witness_cer_orth_edit_errors"))
    e2 = as_int(r2.payload.get("witness_cer_orth_edit_errors"))
    g1 = as_int(r1.payload.get("witness_cer_gold_chars"))
    g2 = as_int(r2.payload.get("witness_cer_gold_chars"))
    if e1 is None or e2 is None or g1 is None or g2 is None or (g1 + g2) <= 0:
        return None, None, None
    errs = e1 + e2
    gold = g1 + g2
    return (1.0 - float(errs) / float(gold)), (gold - errs), gold


def _collect_v2(cat: ReceiptCatalog, job_ids: Sequence[str]) -> tuple[LoadedReceipt | None, ...]:
    return tuple(cat.get_v2(jid) for jid in job_ids)


def _collect_v1(cat: ReceiptCatalog, job_ids: Sequence[str]) -> tuple[LoadedReceipt | None, ...]:
    return tuple(cat.locked_v1.get(jid) for jid in job_ids)


def _record_claim(
    sink: list[CrosswalkClaim],
    *,
    claim_id: str,
    table_or_figure: str,
    row_label: str,
    metric_name: str,
    formatted_value: str,
    raw_value: float | str | None,
    receipts: Sequence[LoadedReceipt | None],
    rounding_rule: str = "round_half_to_even_1dp_pct",
    numerator: int | None = None,
    denominator: int | None = None,
) -> None:
    present = [r for r in receipts if r is not None]
    sink.append(
        CrosswalkClaim(
            claim_id=claim_id,
            table_or_figure=table_or_figure,
            row_label=row_label,
            metric_name=metric_name,
            formatted_value=formatted_value,
            raw_value=raw_value,
            numerator=numerator,
            denominator=denominator,
            rounding_rule=rounding_rule,
            receipt_ids=tuple(r.job_id for r in present),
            receipt_sha256s=tuple(r.sha256 for r in present),
        )
    )


# === Table 2 builders ===

_GROUP_A_SPECS: Final[
    tuple[
        tuple[
            str,
            str,
            str,
            tuple[bool, bool, bool, bool, bool],
            str,
            str,
            bool,
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
            tuple[str, ...],
        ],
        ...,
    ]
] = (
    (
        "l1",
        "Lampeter 1",
        "English",
        (False, False, False, False, False),
        "52",
        "32.7",
        False,
        ("g_a_l1_k101", *(f"s2b_l1_k{k}" for k in range(102, 107))),
        (),
        tuple(f"p_grid_a1_ct2_k{k}" for k in range(101, 107)),
        tuple(f"p_grid_a1_ctts_k{k}" for k in range(101, 107)),
    ),
    (
        "g48",
        "GerManC 1",
        "German",
        (False, False, False, False, False),
        "48",
        "16.5",
        False,
        ("g_a_g48_k201", "s2b_g48_k202", "s2b_g48_k203"),
        (),
        tuple(f"p_germanc_g48_ct2_k{k}" for k in (201, 202, 203)),
        tuple(f"p_germanc_g48_ctts_k{k}" for k in (201, 202, 203)),
    ),
    (
        "l2",
        "Lampeter 2",
        "English",
        (False, False, False, True, False),
        "52",
        "32.7",
        False,
        tuple(f"s2b_l2_n15_k{k}" for k in range(101, 107)),
        (),
        tuple(f"p_noise_a1_ct2_n15_k{k}" for k in range(101, 107)),
        tuple(f"p_noise_a1_ctts_n15_k{k}" for k in range(101, 107)),
    ),
    (
        "l3",
        "Lampeter 3 (15%)",
        "English",
        (False, False, True, False, False),
        "54",
        "37.0",
        True,
        ("g_a_l3_k101", *(f"s2b_l3_k{k}" for k in range(102, 107))),
        (),
        tuple(f"p_grid_a2_ct2_nulls_k{k}" for k in range(101, 107)),
        tuple(f"p_grid_a2_ctts_k{k}" for k in range(101, 107)),
    ),
    (
        "g122",
        "GerManC 2",
        "German",
        (False, False, False, False, False),
        "122",
        "6.5",
        False,
        ("g_a_g122_k201", "s2b_g122_k202", "s2b_g122_k203"),
        (),
        tuple(f"p_germanc_g122_ct2_k{k}" for k in (201, 202, 203)),
        tuple(f"p_germanc_g122_ctts_k{k}" for k in (201, 202, 203)),
    ),
    (
        "l4",
        "Lampeter 4",
        "English",
        (True, True, False, False, False),
        "70",
        "24.3",
        False,
        (*(f"s2b_l4_k{k}" for k in range(101, 106)), "g_a_l4_k106"),
        (*(f"s2b_l4_seg_k{k}" for k in range(101, 106)), "g_a_l4_seg_k106"),
        tuple(f"p_grid_b3_ct2_k{k}" for k in range(101, 107)),
        tuple(f"p_grid_b3_ctts_k{k}" for k in range(101, 107)),
    ),
    (
        "l5",
        "Lampeter 5 (15%)",
        "English",
        (True, True, True, False, False),
        "72",
        "27.8",
        True,
        ("g_a_l5_k101", *(f"s2b_l5_k{k}" for k in range(102, 106)), "g_a_l5_k106"),
        (*(f"s2b_l5_seg_k{k}" for k in range(101, 106)), "g_a_l5_seg_k106"),
        tuple(f"p_grid_b4_ct2_nulls_k{k}" for k in range(101, 107)),
        tuple(f"p_grid_b4_ctts_k{k}" for k in range(101, 107)),
    ),
)


def _format_group_a_cell(nn: MetricSeries, all_s: MetricSeries, *, has_nulls: bool) -> str:
    if has_nulls:
        return fmt_pair_pct1(nn.mean, all_s.mean)
    return "n/a" if all_s.mean is None else f"{fmt_pct1(all_s.mean)}%"


def _build_group_a_table1_rows(
    cat: ReceiptCatalog, claims: list[CrosswalkClaim]
) -> list[Table1Row]:
    rows: list[Table1Row] = []
    for (
        slug,
        label,
        lang,
        obs,
        v_s,
        nv_s,
        has_n,
        em_ids,
        seg_ids,
        ct2_ids,
        ctts_ids,
    ) in _GROUP_A_SPECS:
        em_recs = _collect_v2(cat, em_ids)
        seg_recs = _collect_v2(cat, seg_ids)
        ct2_recs = _collect_v1(cat, ct2_ids)
        ctts_recs = _collect_v1(cat, ctts_ids)

        em_nn = summarize_metric(
            em_recs, tuple(_v2_nonempty(r) for r in em_recs), expected_n=len(em_ids)
        )
        em_all = summarize_metric(
            em_recs, tuple(_v2_exact_all(r) for r in em_recs), expected_n=len(em_ids)
        )
        seg_nn = summarize_metric(
            seg_recs, tuple(_v2_nonempty(r) for r in seg_recs), expected_n=len(seg_ids)
        )
        seg_all = summarize_metric(
            seg_recs, tuple(_v2_exact_all(r) for r in seg_recs), expected_n=len(seg_ids)
        )
        ct2_nn = summarize_metric(
            ct2_recs, tuple(_v1_nonnull(r) for r in ct2_recs), expected_n=len(ct2_ids)
        )
        ct2_all = summarize_metric(
            ct2_recs, tuple(_v1_exact_all(r) for r in ct2_recs), expected_n=len(ct2_ids)
        )
        ctts_nn = summarize_metric(
            ctts_recs, tuple(_v1_nonnull(r) for r in ctts_recs), expected_n=len(ctts_ids)
        )
        ctts_all = summarize_metric(
            ctts_recs, tuple(_v1_exact_all(r) for r in ctts_recs), expected_n=len(ctts_ids)
        )

        em_cell = _format_group_a_cell(em_nn, em_all, has_nulls=has_n)
        seg_cell = "n/a" if not seg_ids else _format_group_a_cell(seg_nn, seg_all, has_nulls=has_n)
        ct2_cell = _format_group_a_cell(ct2_nn, ct2_all, has_nulls=has_n)
        ctts_cell = _format_group_a_cell(ctts_nn, ctts_all, has_nulls=has_n)

        _record_claim(
            claims,
            claim_id=f"T2_A_{slug}_joint_em",
            table_or_figure="Table2",
            row_label=label,
            metric_name="nn_and_all" if has_n else "exact_all",
            formatted_value=em_cell,
            raw_value=em_nn.mean if has_n else em_all.mean,
            receipts=em_recs,
        )
        if seg_ids:
            _record_claim(
                claims,
                claim_id=f"T2_A_{slug}_seg_em",
                table_or_figure="Table2",
                row_label=label,
                metric_name="nn_and_all" if has_n else "exact_all",
                formatted_value=seg_cell,
                raw_value=seg_nn.mean if has_n else seg_all.mean,
                receipts=seg_recs,
            )
        _record_claim(
            claims,
            claim_id=f"T2_A_{slug}_ct2",
            table_or_figure="Table2",
            row_label=label,
            metric_name="nn_and_all" if has_n else "exact_all",
            formatted_value=ct2_cell,
            raw_value=ct2_nn.mean if has_n else ct2_all.mean,
            receipts=ct2_recs,
        )
        _record_claim(
            claims,
            claim_id=f"T2_A_{slug}_ctts",
            table_or_figure="Table2",
            row_label=label,
            metric_name="nn_and_all" if has_n else "exact_all",
            formatted_value=ctts_cell,
            raw_value=ctts_nn.mean if has_n else ctts_all.mean,
            receipts=ctts_recs,
        )
        rows.append(
            Table1Row(
                section="Group A",
                cipher=label,
                lang=lang,
                features=obs,
                vocab_str=v_s,
                nv_str=nv_s,
                metric_label="Non-null / all" if has_n else "Exact",
                joint_em_cell=em_cell,
                seg_em_cell=seg_cell,
                ct2_cell=ct2_cell,
                ctts_cell=ctts_cell,
                joint_primary_mean=em_nn.mean if has_n else em_all.mean,
                joint_all_mean=em_all.mean,
                receipt_ids=tuple(
                    r.job_id for r in (*em_recs, *seg_recs, *ct2_recs, *ctts_recs) if r is not None
                ),
            )
        )
    return rows


_GROUP_B_HIDDEN_SPECS: Final[
    tuple[tuple[str, str, str, str, bool, str, str, str, str, str], ...]
] = (
    (
        "ceva",
        "Ceva",
        "10 glyphs",
        "~72",
        True,
        "b1_ceva_44_hi_s0",
        "b1_ceva_44_hi_s11",
        "s2a_ceva_seg",
        "p_histb_ceva_ct2",
        "p_histb_ceva_ctts",
    ),
    (
        "morosini",
        "Morosini",
        "19 glyphs",
        "~57",
        True,
        "s2a_morosini_s3",
        "s2a_morosini_s11",
        "s2a_morosini_seg",
        "p_histb_morosini_ct2",
        "p_histb_morosini_ctts",
    ),
    (
        "francia32",
        "Francia 32",
        "62 glyphs",
        "~58",
        False,
        "s2a_francia32_s4",
        "s2a_francia32_s11",
        "s2a_francia32_seg",
        "p_histb_francia32_ct2",
        "p_histb_francia32_ctts",
    ),
    (
        "nunzio_1736",
        "Nunzio 1736",
        "10 glyphs",
        "~38",
        True,
        "s2a_nunzio_s1",
        "s2a_nunzio_s11",
        "s2a_nunzio_seg",
        "p_histb_nunzio_1736_ct2",
        "p_histb_nunzio_1736_ctts",
    ),
    (
        "acciaiuoli_1757",
        "Acciaiuoli 1757",
        "10 glyphs",
        "~31",
        True,
        "b1_acc_hi_s2",
        "b1_acc_hi_s11",
        "s2a_acciaiuoli_seg",
        "p_histb_acciaiuoli_1757_ct2",
        "p_histb_acciaiuoli_1757_ctts",
    ),
    (
        "pallotto_1628",
        "Pallotto 1628",
        "10 glyphs",
        "~66",
        True,
        "s2a_pallotto_s5",
        "s2a_pallotto_s11",
        "s2a_pallotto_seg",
        "p_histb_pallotto_1628_ct2",
        "p_histb_pallotto_1628_ctts",
    ),
)


def _format_archival_cell(rec: LoadedReceipt | None, *, is_key: bool, is_v2: bool) -> str:
    if rec is None:
        return "n/a"
    if is_key:
        t_val = _v2_key_type(rec) if is_v2 else _v1_key_type(rec)
        s_val = _v2_key_shared(rec) if is_v2 else _v1_key_shared(rec)
        return fmt_pair_pct1(t_val, s_val)
    c_val = _v2_char_acc(rec) if is_v2 else _v1_char_acc(rec)
    return "n/a" if c_val is None else f"{fmt_pct1(c_val)}%"


def _build_group_b_hidden_rows(
    cat: ReceiptCatalog, claims: list[CrosswalkClaim]
) -> tuple[list[Table1Row], list[ArchivalSeedComparisonRow]]:
    rows: list[Table1Row] = []
    seeds: list[ArchivalSeedComparisonRow] = []
    for (
        slug,
        label,
        v_s,
        nv_s,
        is_key,
        p_id,
        s2_id,
        seg_id,
        ct2_id,
        ctts_id,
    ) in _GROUP_B_HIDDEN_SPECS:
        r_p = cat.get_v2(p_id)
        r_s2 = cat.get_v2(s2_id)
        r_seg = cat.get_v2(seg_id)
        r_ct2 = cat.prose_sa.get(ct2_id)
        r_ctts = cat.prose_sa.get(ctts_id)

        em_cell = _format_archival_cell(r_s2, is_key=is_key, is_v2=True)
        seg_cell = _format_archival_cell(r_seg, is_key=is_key, is_v2=True)
        ct2_cell = _format_archival_cell(r_ct2, is_key=is_key, is_v2=False)
        ctts_cell = _format_archival_cell(r_ctts, is_key=is_key, is_v2=False)

        prim_val = _v2_key_type(r_s2) if is_key else _v2_char_acc(r_s2)
        num = (
            as_int(r_s2.payload.get("key_matched_types_orth"))
            if (r_s2 is not None and is_key)
            else None
        )
        den = (
            as_int(r_s2.payload.get("key_gradable_types"))
            if (r_s2 is not None and is_key)
            else (as_int(r_s2.payload.get("witness_cer_gold_chars")) if r_s2 is not None else None)
        )
        _record_claim(
            claims,
            claim_id=f"T2_B_{slug}_joint_em",
            table_or_figure="Table2",
            row_label=label,
            metric_name="key_type_and_shared_orth" if is_key else "char_acc_orth",
            formatted_value=em_cell,
            raw_value=prim_val,
            numerator=num,
            denominator=den,
            receipts=(r_s2,),
        )
        _record_claim(
            claims,
            claim_id=f"T2_B_{slug}_seg_em",
            table_or_figure="Table2",
            row_label=label,
            metric_name="key_type_and_shared_orth" if is_key else "char_acc_orth",
            formatted_value=seg_cell,
            raw_value=_v2_key_type(r_seg) if is_key else _v2_char_acc(r_seg),
            receipts=(r_seg,),
        )
        _record_claim(
            claims,
            claim_id=f"T2_B_{slug}_prose_ct2",
            table_or_figure="Table2",
            row_label=label,
            metric_name="key_type_and_shared_orth" if is_key else "char_acc_orth",
            formatted_value=ct2_cell,
            raw_value=_v1_key_type(r_ct2) if is_key else _v1_char_acc(r_ct2),
            receipts=(r_ct2,),
        )
        _record_claim(
            claims,
            claim_id=f"T2_B_{slug}_prose_ctts",
            table_or_figure="Table2",
            row_label=label,
            metric_name="key_type_and_shared_orth" if is_key else "char_acc_orth",
            formatted_value=ctts_cell,
            raw_value=_v1_key_type(r_ctts) if is_key else _v1_char_acc(r_ctts),
            receipts=(r_ctts,),
        )
        rows.append(
            Table1Row(
                section="Group B",
                cipher=label,
                lang="Italian",
                features=(True, True, True, True, True),
                vocab_str=v_s,
                nv_str=nv_s,
                metric_label="Key / weighted key" if is_key else "Characters",
                joint_em_cell=em_cell,
                seg_em_cell=seg_cell,
                ct2_cell=ct2_cell,
                ctts_cell=ctts_cell,
                joint_primary_mean=prim_val,
                joint_all_mean=_v2_key_shared(r_s2) if is_key else prim_val,
                receipt_ids=tuple(r.job_id for r in (r_s2, r_seg, r_ct2, r_ctts) if r is not None),
            )
        )
        seeds.append(
            ArchivalSeedComparisonRow(
                cipher=label,
                primary_job_id=p_id,
                seed2_job_id=s2_id,
                primary_type_pct=_v2_key_type(r_p),
                primary_shared_pct=_v2_key_shared(r_p),
                primary_char_pct=_v2_char_acc(r_p),
                seed2_type_pct=_v2_key_type(r_s2),
                seed2_shared_pct=_v2_key_shared(r_s2),
                seed2_char_pct=_v2_char_acc(r_s2),
                representable_types=None
                if r_p is None
                else as_int(r_p.payload.get("key_representable_types")),
                gradable_types=None
                if r_p is None
                else as_int(r_p.payload.get("key_gradable_types")),
                wall_s_primary=None if r_p is None else as_float(r_p.payload.get("wall_seconds")),
                gpu_peak_mb_primary=None
                if r_p is None
                else as_float(r_p.payload.get("gpu_peak_allocated_mb")),
            )
        )
    return rows, seeds


_CLASSIC_SPECS: Final[
    tuple[
        tuple[str, str, str, tuple[bool, bool, bool, bool, bool], str, str, str, str, str, str], ...
    ]
] = (
    (
        "zodiac_408",
        "Zodiac-408",
        "English",
        (False, False, False, True, False),
        "54",
        "6.3",
        "s2a_zodiac408_p1",
        "s2a_opt_zodiac408_p4",
        "p_histb_zodiac_408_ct2",
        "p_histb_zodiac_408_ctts",
    ),
    (
        "borg",
        "Borg",
        "Latin",
        (False, False, False, True, True),
        "49",
        "251",
        "s2a_borg_p1",
        "s2a_opt_borg_p4",
        "p_histb_borg_ct2",
        "p_histb_borg_ctts",
    ),
    (
        "copiale",
        "Copiale",
        "German",
        (False, True, True, True, True),
        "136",
        "158",
        "s2a_copiale_p1",
        "s2a_opt_copiale_p4",
        "p_histb_copiale_ct2",
        "p_histb_copiale_ctts",
    ),
)


def _build_classics_rows(
    cat: ReceiptCatalog, claims: list[CrosswalkClaim]
) -> tuple[list[Table1Row], list[Table1Row]]:
    kp1_rows: list[Table1Row] = []
    kp4_rows: list[Table1Row] = []
    for slug, label, lang, obs, v_s, nv_s, p1_id, p4_id, ct2_id, ctts_id in _CLASSIC_SPECS:
        r_p1 = cat.get_v2(p1_id)
        r_p4 = cat.get_v2(p4_id)
        r_ct2 = cat.locked_v1.get(ct2_id)
        r_ctts = cat.locked_v1.get(ctts_id)

        em1 = _format_archival_cell(r_p1, is_key=False, is_v2=True)
        ct2_s = _format_archival_cell(r_ct2, is_key=False, is_v2=False)
        ctts_s = _format_archival_cell(r_ctts, is_key=False, is_v2=False)
        _record_claim(
            claims,
            claim_id=f"T2_C_{slug}_kp1",
            table_or_figure="Table2",
            row_label=label,
            metric_name="char_acc_orth",
            formatted_value=em1,
            raw_value=_v2_char_acc(r_p1),
            receipts=(r_p1,),
        )
        kp1_rows.append(
            Table1Row(
                section="Classics",
                cipher=label,
                lang=lang,
                features=obs,
                vocab_str=v_s,
                nv_str=nv_s,
                metric_label="Characters",
                joint_em_cell=em1,
                seg_em_cell="n/a",
                ct2_cell=ct2_s,
                ctts_cell=ctts_s,
                joint_primary_mean=_v2_char_acc(r_p1),
                joint_all_mean=_v2_char_acc(r_p1),
                receipt_ids=tuple(r.job_id for r in (r_p1, r_ct2, r_ctts) if r is not None),
            )
        )
        em4 = _format_archival_cell(r_p4, is_key=False, is_v2=True)
        kp4_rows.append(
            Table1Row(
                section="Classics Kp=4",
                cipher=label,
                lang=lang,
                features=obs,
                vocab_str=v_s,
                nv_str=nv_s,
                metric_label="Characters",
                joint_em_cell=em4,
                seg_em_cell="n/a",
                ct2_cell="n/a",
                ctts_cell="n/a",
                joint_primary_mean=_v2_char_acc(r_p4),
                joint_all_mean=_v2_char_acc(r_p4),
                receipt_ids=tuple(r.job_id for r in (r_p4,) if r is not None),
            )
        )
    return kp1_rows, kp4_rows


def _build_given_archival_rows(
    cat: ReceiptCatalog, claims: list[CrosswalkClaim]
) -> list[Table1Row]:
    rows: list[Table1Row] = []
    # Pooled Sforza (R5488 + R5579): Kp=4 and Kp=1 vs prose CT2/CTTS
    sf_p4, sf4_num, sf4_den = _pool_sforza_char_acc(
        cat.get_v2("b1_r5488_p4"), cat.get_v2("b1_r5579_p4")
    )
    sf_p1, sf1_num, sf1_den = _pool_sforza_char_acc(
        cat.get_v2("b1_r5488_p1"), cat.get_v2("b1_r5579_p1")
    )
    sf_ct2, _, _ = _pool_sforza_char_acc(
        cat.prose_sa.get("p_histb_sforza_r5488_ct2"), cat.prose_sa.get("p_histb_sforza_r5579_ct2")
    )
    sf_ctts, _, _ = _pool_sforza_char_acc(
        cat.prose_sa.get("p_histb_sforza_r5488_ctts"), cat.prose_sa.get("p_histb_sforza_r5579_ctts")
    )
    sf_cell = fmt_pair_pct1(sf_p4, sf_p1)
    _record_claim(
        claims,
        claim_id="E2_sforza_pooled_kp4_kp1",
        table_or_figure="TableE2",
        row_label="Sforza pooled (Kp=4 / Kp=1)",
        metric_name="char_acc_orth",
        formatted_value=sf_cell,
        raw_value=sf_p1,
        numerator=sf1_num if sf1_num is not None else sf4_num,
        denominator=sf1_den if sf1_den is not None else sf4_den,
        receipts=(
            cat.get_v2("b1_r5488_p4"),
            cat.get_v2("b1_r5579_p4"),
            cat.get_v2("b1_r5488_p1"),
            cat.get_v2("b1_r5579_p1"),
        ),
    )
    rows.append(
        Table1Row(
            section="Given Archival",
            cipher="Sforza (R5488, 5579)",
            lang="Italian",
            features=(False, True, True, True, False),
            vocab_str="42, 39",
            nv_str="26, 41",
            metric_label="Characters (Kp=4/1)",
            joint_em_cell=sf_cell,
            seg_em_cell="n/a",
            ct2_cell="n/a" if sf_ct2 is None else f"{fmt_pct1(sf_ct2)}%",
            ctts_cell="n/a" if sf_ctts is None else f"{fmt_pct1(sf_ctts)}%",
            joint_primary_mean=sf_p1,
            joint_all_mean=sf_p4,
            receipt_ids=tuple(
                r.job_id
                for r in (
                    cat.get_v2("b1_r5488_p4"),
                    cat.get_v2("b1_r5579_p4"),
                    cat.get_v2("b1_r5488_p1"),
                    cat.get_v2("b1_r5579_p1"),
                )
                if r is not None
            ),
        )
    )
    # Bazin (1573): Kp=4 and Kp=1 vs locked-v1 CT2/CTTS
    bz_p4 = cat.get_v2("b1_bazin_p4")
    bz_p1 = cat.get_v2("b1_bazin_p1")
    bz_ct2 = cat.locked_v1.get("p_histb_bazin_ct2")
    bz_ctts = cat.locked_v1.get("p_histb_bazin_ctts")
    bz_cell = (
        f"{fmt_pct1(_v2_key_type(bz_p4))}/{fmt_pct1(_v2_key_type(bz_p1))} "
        f"({fmt_pct1(_v2_key_shared(bz_p4))}/{fmt_pct1(_v2_key_shared(bz_p1))})"
    )
    _record_claim(
        claims,
        claim_id="E2_bazin_kp4_kp1",
        table_or_figure="TableE2",
        row_label="Bazin (1573)",
        metric_name="key_type_and_shared_orth",
        formatted_value=bz_cell,
        raw_value=_v2_key_type(bz_p1),
        receipts=(bz_p4, bz_p1),
    )
    rows.append(
        Table1Row(
            section="Given Archival",
            cipher="Bazin (1573)",
            lang="French",
            features=(False, False, False, True, False),
            vocab_str="53",
            nv_str="231",
            metric_label="Key (weighted key)",
            joint_em_cell=bz_cell,
            seg_em_cell="n/a",
            ct2_cell=_format_archival_cell(bz_ct2, is_key=True, is_v2=False),
            ctts_cell=_format_archival_cell(bz_ctts, is_key=True, is_v2=False),
            joint_primary_mean=_v2_key_type(bz_p1),
            joint_all_mean=_v2_key_shared(bz_p1),
            receipt_ids=tuple(r.job_id for r in (bz_p4, bz_p1, bz_ct2, bz_ctts) if r is not None),
        )
    )
    return rows


# === Table 3 (Group C & Calibration Jumbles) ===

_GROUP_C_SPECS: Final[tuple[tuple[str, str, str, str, str], ...]] = (
    ("Group C", "cosimo", "Cosimo I", "Italian", "hidden"),
    ("Group C", "sforza1492", "Sforza-1492", "Italian", "codes"),
    ("Group C", "branicki", "Branicki--Potocki", "French", "codes"),
    ("Calibration", "lampsmall", "Lampeter small", "English", "hidden"),
    ("Calibration", "ceva_fr", "Ceva (French LM)", "Italian", "hidden"),
    ("Calibration", "goertz", "Görtz", "German", "codes"),
)


def _extract_val_bpp(rec: LoadedReceipt | None) -> float | None:
    if rec is None or not bool(rec.payload.get("val_scorable")):
        return None
    bpp = as_float(rec.payload.get("val_bits_per_position"))
    if bpp is not None:
        return bpp
    bpg = as_float(rec.payload.get("val_bits_per_glyph"))
    return (-bpg) if bpg is not None else None


def _build_one_group_c_row(
    section: str,
    tag: str,
    cipher: str,
    lang: str,
    boundaries: str,
    cat: ReceiptCatalog,
    claims: list[CrosswalkClaim],
) -> Table2Row:
    intact = cat.get_v2(f"s2d_{tag}_intact")
    shuf_pairs: list[tuple[int, LoadedReceipt]] = []
    for rep in range(19):
        rec = cat.get_v2(f"s2d_{tag}_shuf_{rep:02d}")
        if rec is not None:
            shuf_pairs.append((rep, rec))

    real_bpp = _extract_val_bpp(intact)
    real_bpg = None if intact is None else as_float(intact.payload.get("val_bits_per_glyph"))

    scorable: list[tuple[int, float, LoadedReceipt]] = []
    for rep, rec in shuf_pairs:
        bpp = _extract_val_bpp(rec)
        if bpp is not None:
            scorable.append((rep, bpp, rec))

    best_entry = max(scorable, key=lambda x: (x[1], -x[0])) if scorable else None
    best_shuf_id = None if best_entry is None else best_entry[0]
    best_shuf_bpp = None if best_entry is None else best_entry[1]
    best_shuf_rec = None if best_entry is None else best_entry[2]
    med_shuf_bpp = statistics.median([x[1] for x in scorable]) if scorable else None

    gain_best_bpp = (
        None if (real_bpp is None or best_shuf_bpp is None) else (real_bpp - best_shuf_bpp)
    )
    gain_med_bpp = None if (real_bpp is None or med_shuf_bpp is None) else (real_bpp - med_shuf_bpp)
    n_loaded = len(shuf_pairs)
    unscorable = n_loaded - len(scorable)
    rank: int | None = None
    mc_p: float | None = None
    if real_bpp is not None and n_loaded > 0:
        beats_or_ties = sum(1 for _, b, _ in scorable if b >= real_bpp) + unscorable
        rank = 1 + beats_or_ties
        mc_p = float(rank) / float(1 + n_loaded)

    offsets = (
        tuple(sorted(b - best_shuf_bpp for _, b, _ in scorable))
        if best_shuf_bpp is not None
        else ()
    )
    all_recs: tuple[LoadedReceipt, ...] = ((intact,) if intact is not None else ()) + tuple(
        r for _, r in shuf_pairs
    )
    _record_claim(
        claims,
        claim_id=f"T3_GC_{tag}_gain",
        table_or_figure="Table3",
        row_label=cipher,
        metric_name="val_gain_over_best_jumble_bpp",
        formatted_value="n/a" if gain_best_bpp is None else f"{gain_best_bpp:+.2f}",
        raw_value=gain_best_bpp,
        numerator=rank,
        denominator=(1 + n_loaded) if n_loaded > 0 else None,
        rounding_rule="round_half_to_even_2dp_bpp",
        receipts=all_recs,
    )

    def _largest(field: str) -> int | None:
        counts = (as_int(r.payload.get(field)) for _, r in shuf_pairs)
        return max((c for c in counts if c is not None), default=None)

    return Table2Row(
        section=section,
        tag=tag,
        cipher=cipher,
        lang=lang,
        boundaries=boundaries,
        real_val_bpp=real_bpp,
        real_val_bpg=real_bpg,
        best_shuf_bpp=best_shuf_bpp,
        median_shuf_bpp=med_shuf_bpp,
        gain_best_bpp=gain_best_bpp,
        gain_best_bpg=gain_best_bpp,
        gain_median_bpp=gain_med_bpp,
        rank=rank,
        total_runs=(1 if intact is not None else 0) + n_loaded,
        monte_carlo_p=mc_p,
        num_shuffles_loaded=n_loaded,
        finite_shuffles=len(scorable),
        intact_cons_lexical=None if intact is None else as_int(intact.payload.get("cons_lexical")),
        intact_cons_mark=None if intact is None else as_int(intact.payload.get("cons_mark")),
        intact_cons_empty=None if intact is None else as_int(intact.payload.get("cons_empty")),
        intact_cons_nonempty_incl_mark=(
            None if intact is None else as_int(intact.payload.get("cons_nonempty_incl_mark"))
        ),
        max_jumbled_readings=_largest("cons_nonempty_incl_mark"),
        max_jumbled_nulls=_largest("cons_empty"),
        strongest_jumble_id=best_shuf_id,
        strongest_jumble_cons_lexical=(
            None if best_shuf_rec is None else as_int(best_shuf_rec.payload.get("cons_lexical"))
        ),
        strongest_jumble_cons_mark=(
            None if best_shuf_rec is None else as_int(best_shuf_rec.payload.get("cons_mark"))
        ),
        strongest_jumble_cons_empty=(
            None if best_shuf_rec is None else as_int(best_shuf_rec.payload.get("cons_empty"))
        ),
        strongest_jumble_cons_nonempty_incl_mark=(
            None
            if best_shuf_rec is None
            else as_int(best_shuf_rec.payload.get("cons_nonempty_incl_mark"))
        ),
        centered_jumble_offsets=offsets,
        receipt_ids=tuple(r.job_id for r in all_recs),
    )


def _build_table2_rows(cat: ReceiptCatalog, claims: list[CrosswalkClaim]) -> list[Table2Row]:
    return [
        _build_one_group_c_row(sec, tag, cip, lang, bnd, cat, claims)
        for sec, tag, cip, lang, bnd in _GROUP_C_SPECS
    ]


# === Appendix E2/E3/E4 builders ===


def _build_null_breakdowns(cat: ReceiptCatalog) -> list[NullBreakdownRow]:
    targets = (
        ("Copiale (Kp=1)", "s2a_copiale_p1"),
        ("Copiale (Kp=4)", "s2a_opt_copiale_p4"),
        ("Ceva (seeds 0 and 11)", "b1_ceva_44_hi_s0"),
        ("Morosini", "s2a_morosini_s3"),
        ("Nunzio 1736", "s2a_nunzio_s1"),
        ("Acciaiuoli 1757", "b1_acc_hi_s2"),
        ("Pallotto 1628", "s2a_pallotto_s5"),
    )
    out: list[NullBreakdownRow] = []
    for label, jid in targets:
        rec = cat.get_v2(jid)
        p: Mapping[str, object] = {} if rec is None else rec.payload
        out.append(
            NullBreakdownRow(
                cipher=label,
                job_id=jid,
                key_hits=as_int(p.get("key_matched_types_orth")),
                key_total=as_int(p.get("key_gradable_types")),
                witness_nulls=as_int(p.get("key_witness_null_types")),
                merged_null_matched=as_int(p.get("key_matched_null_types")),
                merged_null_fp=as_int(p.get("key_false_positive_null_types")),
                direct_null_matched=as_int(p.get("key_direct_null_matched_types")),
                direct_null_fp=as_int(p.get("key_direct_null_false_positives")),
                direct_roman_null_matched=as_int(p.get("key_direct_roman_null_matched")),
                direct_roman_null_total=as_int(p.get("key_direct_roman_null_total")),
                roman_spaces_matched=as_int(p.get("key_explicit_roman_space_matched")),
                roman_spaces_total=as_int(p.get("key_explicit_roman_space_total")),
                explicit_space_mark_matched=as_int(p.get("key_explicit_space_mark_matched")),
                explicit_space_mark_total=as_int(p.get("key_explicit_space_mark_total")),
                merged_roman_null_matched=as_int(p.get("key_merged_roman_null_matched")),
                merged_roman_null_total=as_int(p.get("key_merged_roman_null_total")),
                merged_space_mark_matched=as_int(p.get("key_merged_space_mark_matched")),
                merged_space_mark_total=as_int(p.get("key_merged_space_mark_total")),
                learned_rho_null_mid=as_float(p.get("learned_rho_null_mid")),
                learned_rho_null_space=as_float(p.get("learned_rho_null_space")),
                learned_p_mark=as_float(p.get("learned_p_mark")),
                learned_rho_escape=as_float(p.get("learned_rho_escape")),
            )
        )
    return out


def _build_pkgd_rows(
    cat: ReceiptCatalog, claims: list[CrosswalkClaim]
) -> list[PackageDFactorialRow]:
    cells = (
        ("Ceva", "Prose (32-work)", "Wide (268)", "b1_ceva_44_hi_s0"),
        ("Ceva", "Prose (32-work)", "Narrow (33)", "s2c_pkgd_ceva_prose_narrow"),
        ("Ceva", "Ariosto (32-chunk)", "Wide (268)", "s2c_pkgd_ceva_ariosto_wide"),
        ("Ceva", "Ariosto (32-chunk)", "Narrow (33)", "s2c_pkgd_ceva_ariosto_narrow"),
        ("Acciaiuoli 1757", "Prose (32-work)", "Wide (268)", "b1_acc_hi_s2"),
        ("Acciaiuoli 1757", "Prose (32-work)", "Narrow (33)", "s2c_pkgd_acc_prose_narrow"),
        ("Acciaiuoli 1757", "Ariosto (32-chunk)", "Wide (268)", "s2c_pkgd_acc_ariosto_wide"),
        ("Acciaiuoli 1757", "Ariosto (32-chunk)", "Narrow (33)", "s2c_pkgd_acc_ariosto_narrow"),
    )
    rows: list[PackageDFactorialRow] = []
    for cip, corp, menu, jid in cells:
        rec = cat.get_v2(jid)
        kt = _v2_key_type(rec)
        sh = _v2_key_shared(rec)
        _record_claim(
            claims,
            claim_id=f"E4_PkgD_{jid}",
            table_or_figure="TableE4_PkgD",
            row_label=f"{cip} | {corp} | {menu}",
            metric_name="key_type_and_shared_orth",
            formatted_value=fmt_pair_pct1(kt, sh),
            raw_value=kt,
            receipts=(rec,),
        )
        rows.append(
            PackageDFactorialRow(
                cipher=cip,
                corpus=corp,
                menu=menu,
                job_id=jid,
                num_units=None if rec is None else as_int(rec.payload.get("num_units")),
                key_type_pct=kt,
                key_shared_pct=sh,
                key_token_pct=None
                if rec is None
                else as_float(rec.payload.get("key_token_accuracy_orth")),
                char_acc_pct=_v2_char_acc(rec),
                learned_p_mark=None if rec is None else as_float(rec.payload.get("learned_p_mark")),
                wall_seconds=None if rec is None else as_float(rec.payload.get("wall_seconds")),
            )
        )
    return rows


def _build_stress_rows(cat: ReceiptCatalog, claims: list[CrosswalkClaim]) -> list[StressCaseRow]:
    specs = (
        ("Ceva", "Mixed Italian prose", "s2c_replay_ceva_s0", 100_000, 6),
        ("Ceva", "Venetian prose (Sanudo)", "s2c_stress_ceva_venetian", 100_000, 6),
        ("Ceva", "Short prose sample", "s2c_stress_ceva_1k_6g", 1_000, 6),
        ("Ceva", "Short prose sample", "s2c_stress_ceva_1k_2g", 1_000, 2),
        ("Biglia", "Polyphonic cipher", "s2c_stress_biglia", 100_000, 6),
    )
    rows: list[StressCaseRow] = []
    for label, cond, jid, rw, order in specs:
        rec = cat.get_v2(jid)
        p: Mapping[str, object] = {} if rec is None else rec.payload
        kt = _v2_key_type(rec)
        _record_claim(
            claims,
            claim_id=f"E2_Stress_{jid}",
            table_or_figure="TableE2_Stress",
            row_label=f"{label} ({cond})",
            metric_name="key_type_orth",
            formatted_value="n/a" if kt is None else f"{fmt_pct1(kt)}%",
            raw_value=kt,
            receipts=(rec,),
        )
        rows.append(
            StressCaseRow(
                case_label=label,
                condition=cond,
                job_id=jid,
                ref_words=rw,
                lm_order=order,
                key_type_pct=kt,
                key_shared_pct=_v2_key_shared(rec),
                cons_lexical=as_int(p.get("cons_lexical")),
                cons_mark=as_int(p.get("cons_mark")),
                cons_empty=as_int(p.get("cons_empty")),
                cons_nonempty_incl_mark=as_int(p.get("cons_nonempty_incl_mark")),
                val_bpg=as_float(p.get("val_bits_per_glyph")),
            )
        )
    return rows


def _build_l67_rows(cat: ReceiptCatalog, claims: list[CrosswalkClaim]) -> list[L67FailureRow]:
    labels = {
        "v2_l6_n15_k101": ("Lampeter 6 (15% nulls)", 101),
        "v2_l6_n15_k102": ("Lampeter 6 (15% nulls)", 102),
        "v2_l7_n15_k101": ("Lampeter 7 (15% nulls)", 101),
        "v2_l7_n15_k102": ("Lampeter 7 (15% nulls)", 102),
        "v2_l7_n45_k101": ("Lampeter 7 (45% nulls)", 101),
        "v2_l7_n45_k102": ("Lampeter 7 (45% nulls)", 102),
    }
    rows: list[L67FailureRow] = []
    for jid, (reg_lbl, kseed) in labels.items():
        rec = cat.selective_l67.get(jid)
        p: Mapping[str, object] = {} if rec is None else rec.payload
        nn = as_float(p.get("nonempty_accuracy"))
        ea = as_float(p.get("exact_accuracy"))
        _record_claim(
            claims,
            claim_id=f"E4_L67_{jid}",
            table_or_figure="TableE4_L67",
            row_label=f"{reg_lbl} k{kseed}",
            metric_name="nonempty_and_all",
            formatted_value=fmt_pair_pct1(nn, ea),
            raw_value=nn,
            receipts=(rec,),
        )
        rows.append(
            L67FailureRow(
                job_id=jid,
                regime_label=reg_lbl,
                key_seed=kseed,
                exact_all_pct=ea,
                nonempty_pct=nn,
                boundary_f1_pct=as_float(p.get("boundary_f1")),
                cer_pct=as_float(p.get("cer")),
                wall_seconds=as_float(p.get("wall_seconds")),
            )
        )
    return rows


def _build_sa_sensitivity_rows(cat: ReceiptCatalog) -> list[SaSensitivityRow]:
    specs: tuple[tuple[str, str, str, str, str, tuple[str, ...], tuple[str, ...], bool], ...] = (
        (
            "Lampeter 1",
            "32.7",
            "0%",
            "CrypTool 2",
            "Language frequencies",
            tuple(f"p_e6_a1_ct2_lang_1x_k{k}" for k in range(101, 107)),
            tuple(f"p_e6_a1_ct2_lang_5x_k{k}" for k in range(101, 107)),
            False,
        ),
        (
            "Lampeter 1",
            "32.7",
            "0%",
            "CrypTool 2",
            "Uniform start",
            tuple(f"p_grid_a1_ct2_k{k}" for k in range(101, 107)),
            tuple(f"p_e6_a1_ct2_unif_5x_k{k}" for k in range(101, 107)),
            False,
        ),
        (
            "Lampeter 1",
            "32.7",
            "0%",
            "CTTS",
            "Up to 4 per letter",
            tuple(f"p_e6_a1_ctts_p4_1x_k{k}" for k in range(101, 107)),
            tuple(f"p_e6_a1_ctts_p4_5x_k{k}" for k in range(101, 107)),
            False,
        ),
        (
            "Lampeter 1",
            "32.7",
            "0%",
            "CTTS",
            "Up to 7 per letter",
            tuple(f"p_e6_a1_ctts_p7_1x_k{k}" for k in range(101, 107)),
            tuple(f"p_e6_a1_ctts_p7_5x_k{k}" for k in range(101, 107)),
            False,
        ),
        (
            "Lampeter 3",
            "37.0",
            "15%",
            "CrypTool 2",
            "Nulls off",
            tuple(f"p_grid_a2_ct2_k{k}" for k in range(101, 107)),
            tuple(f"p_e6_a2_ct2_off_5x_k{k}" for k in range(101, 107)),
            False,
        ),
        (
            "Lampeter 3",
            "37.0",
            "15%",
            "CrypTool 2",
            "Nulls on",
            tuple(f"p_grid_a2_ct2_nulls_k{k}" for k in range(101, 107)),
            tuple(f"p_e6_a2_ct2_on_5x_k{k}" for k in range(101, 107)),
            False,
        ),
        (
            "GerManC 2",
            "6.5",
            "0%",
            "CrypTool 2",
            "Language frequencies",
            tuple(f"p_germanc_g122_ct2_k{k}" for k in (201, 202, 203)),
            tuple(f"p_e6_g122_ct2_5x_k{k}" for k in (201, 202, 203)),
            False,
        ),
        (
            "GerManC 2",
            "6.5",
            "0%",
            "CTTS",
            "Up to 7 per letter",
            tuple(f"p_e6_g122_ctts_1x_k{k}" for k in (201, 202, 203)),
            tuple(f"p_e6_g122_ctts_5x_k{k}" for k in (201, 202, 203)),
            False,
        ),
        (
            "Zodiac-408",
            "6.3",
            "0%",
            "CrypTool 2",
            "Modern English",
            ("p_histb_zodiac_408_ct2",),
            ("p_e6_zodiac_mod_ct2_5x",),
            True,
        ),
        (
            "Zodiac-408",
            "6.3",
            "0%",
            "CrypTool 2",
            "Early Modern English",
            ("p_e6_zodiac_early_ct2_1x",),
            (),
            True,
        ),
        (
            "Zodiac-408",
            "6.3",
            "0%",
            "CTTS",
            "Modern English",
            ("p_e6_zodiac_mod_ctts_1x",),
            ("p_e6_zodiac_mod_ctts_5x",),
            True,
        ),
        (
            "Zodiac-408",
            "6.3",
            "0%",
            "CTTS",
            "Early Modern English",
            ("p_e6_zodiac_early_ctts_1x",),
            (),
            True,
        ),
    )
    rows: list[SaSensitivityRow] = []
    for case, nv, nulls, tool, setting, ids_1x, ids_5x, is_char in specs:
        r1 = _collect_v1(cat, ids_1x)
        r5 = _collect_v1(cat, ids_5x)
        score_fn = _v1_char_acc if is_char else _v1_exact_all
        s1 = summarize_metric(r1, tuple(score_fn(r) for r in r1), expected_n=len(ids_1x))
        w1 = summarize_metric(
            r1,
            tuple(None if r is None else as_float(r.payload.get("wall_seconds")) for r in r1),
            expected_n=len(ids_1x),
        )
        s5 = summarize_metric(r5, tuple(score_fn(r) for r in r5), expected_n=len(ids_5x))
        w5 = summarize_metric(
            r5,
            tuple(None if r is None else as_float(r.payload.get("wall_seconds")) for r in r5),
            expected_n=len(ids_5x),
        )
        # The Zodiac records contain coverage of the unambiguous key entries.
        # The artificial tasks instead measure the attainable test accuracy.
        field = "ceiling_single_letter" if is_char else "ceiling_realized"
        ceil = summarize_metric(
            r1,
            tuple(None if r is None else as_float(r.payload.get(field)) for r in r1),
            expected_n=len(ids_1x),
        )
        rows.append(
            SaSensitivityRow(
                case_label=case,
                nv_str=nv,
                nulls_str=nulls,
                tool=tool,
                setting=setting,
                ceiling_pct=ceil.mean,
                score_1x_pct=s1.mean,
                wall_1x_s=w1.mean,
                score_5x_pct=s5.mean,
                wall_5x_s=w5.mean,
                receipt_ids=tuple(r.job_id for r in (*r1, *r5) if r is not None),
            )
        )
    return rows


def _field_mean(records: Sequence[LoadedReceipt | None], field: str) -> float | None:
    values = [as_float(r.payload.get(field)) for r in records if r is not None]
    observed = [v for v in values if v is not None]
    return statistics.mean(observed) if observed else None


def _per_key(
    records: Sequence[LoadedReceipt | None], getter: Callable[[LoadedReceipt | None], float | None]
) -> MetricSeries:
    return summarize_metric(records, tuple(map(getter, records)), expected_n=len(records))


def _wall_time(rec: LoadedReceipt | None) -> float | None:
    return None if rec is None else as_float(rec.payload.get("wall_seconds"))


def _build_ext_budget_rows(cat: ReceiptCatalog) -> list[ExtendedBudgetRow]:
    specs = (
        ("l4", "Lampeter 4 (0% nulls)", range(101, 107)),
        ("l5", "Lampeter 5 (15% nulls)", range(101, 107)),
        ("g122", "GerManC 2 (122 types)", range(201, 204)),
    )
    controls = {s[0]: s for s in _GROUP_A_SPECS}
    rows: list[ExtendedBudgetRow] = []
    for slug, label, keys in specs:
        _, _, _, _, _, nv, _, d_ids, fixed_ids, _, _ = controls[slug]
        dr = _collect_v2(cat, d_ids)
        er = _collect_v2(cat, tuple(f"s2b_{slug}_ext240_k{k}" for k in keys))
        fixed = _collect_v2(cat, fixed_ids)
        rows.append(
            ExtendedBudgetRow(
                regime_label=label,
                nv=nv.rstrip("*"),
                default_boundary_f1=_field_mean(dr, "boundary_f1") if fixed else None,
                ext240_boundary_f1=_field_mean(er, "boundary_f1") if fixed else None,
                fixed_nonnull=_per_key(fixed, _v2_nonempty) if fixed else None,
                fixed_all=_per_key(fixed, _v2_exact_all) if fixed else None,
                fixed_wall_s=_field_mean(fixed, "wall_seconds"),
                fixed_boundary_f1=_field_mean(fixed, "boundary_f1"),
                default_nonnull=_per_key(dr, _v2_nonempty),
                default_all=_per_key(dr, _v2_exact_all),
                ext240_nonnull=_per_key(er, _v2_nonempty),
                ext240_all=_per_key(er, _v2_exact_all),
                default_wall_s=_per_key(dr, _wall_time),
                ext240_wall_s=_per_key(er, _wall_time),
            )
        )
    return rows


# === Figure series builders ===


def _extract_replay_budget_value(
    rec: LoadedReceipt | None, curve_key: str, budget_k: int
) -> float | None:
    if rec is None:
        return None
    sr = rec.payload.get("stage2_replay")
    if not is_obj_dict(sr):
        return None
    curve = sr.get(curve_key)
    if not is_obj_list(curve):
        return None
    for pt in curve:
        if is_obj_dict(pt) and as_int(pt.get("budget_k")) == budget_k:
            return as_float(pt.get("primary_metric"))
    return None


def _subset_mean(ranked: tuple[float, ...], k: int) -> float:
    """Expected accuracy of the highest ranked start in a uniform k-subset.

    Examples:
        >>> _subset_mean((0.25, 1.0, 0.0), 2)
        0.5
        >>> _subset_mean((0.25, 1.0, 0.0), 3)
        0.25
    """
    n = len(ranked)
    if not 1 <= k <= n:
        raise ValueError("A subset must contain between one and all starts.")
    numerator = math.fsum(math.comb(n - i - 1, k - 1) * ranked[i] for i in range(n - k + 1))
    return numerator / math.comb(n, k)


def _search_series(
    catalog: ReceiptCatalog, recs: Sequence[LoadedReceipt | None], k: int
) -> MetricSeries:
    banks = catalog.ranked_accuracy or {}
    names = tuple(r.job_id for r in recs if r is not None and r.job_id in banks)
    values = tuple(_subset_mean(banks[name], k) for name in names)
    return MetricSeries(
        len(values),
        len(recs),
        statistics.mean(values) if values else None,
        min(values, default=None),
        max(values, default=None),
        values,
        tuple(f"{name}.h100" for name in names),
        (),
    )


def _build_ablation_points(cat: ReceiptCatalog) -> list[AblationPoint]:
    l5_full = _collect_v2(
        cat, ("g_a_l5_k101", *(f"s2b_l5_k{k}" for k in range(102, 106)), "g_a_l5_k106")
    )
    l5_replay = _collect_v2(
        cat,
        (
            "s2c_replay_l5_k101",
            *(f"s2b_l5_k{k}" for k in range(102, 106)),
            "s2c_replay_l5_k106",
        ),
    )
    g122_full = _collect_v2(cat, ("g_a_g122_k201", "s2b_g122_k202", "s2b_g122_k203"))
    g122_replay = _collect_v2(cat, ("s2c_replay_g122_k201", "s2b_g122_k202", "s2b_g122_k203"))
    ceva_full = _collect_v2(cat, ("b1_ceva_44_hi_s0",))
    ceva_replay = _collect_v2(cat, ("s2c_replay_ceva_s0",))

    def _s_v2_all(recs: Sequence[LoadedReceipt | None]) -> MetricSeries:
        return summarize_metric(recs, tuple(_v2_exact_all(r) for r in recs), expected_n=len(recs))

    def _s_v2_key(recs: Sequence[LoadedReceipt | None]) -> MetricSeries:
        return summarize_metric(recs, tuple(_v2_key_type(r) for r in recs), expected_n=len(recs))

    points: list[AblationPoint] = [
        AblationPoint(
            "full_model",
            "Full joint EM model",
            "Reference",
            _s_v2_all(l5_full),
            _s_v2_all(g122_full),
            _s_v2_key(ceva_full),
        ),
        AblationPoint(
            "order2",
            "2-gram LM (vs. 6-gram)",
            "Model ablations",
            _s_v2_all(_collect_v2(cat, tuple(f"s2c_abl_l5_order2_k{k}" for k in range(101, 107)))),
            _s_v2_all(
                _collect_v2(cat, tuple(f"s2c_abl_g122_order2_k{k}" for k in (201, 202, 203)))
            ),
            _s_v2_key(_collect_v2(cat, ("s2c_abl_ceva_order2",))),
        ),
        AblationPoint(
            "no_pr1",
            "No consistency penalty",
            "Model ablations",
            _s_v2_all(_collect_v2(cat, tuple(f"s2c_abl_l5_no_pr1_k{k}" for k in range(101, 107)))),
            _s_v2_all(
                _collect_v2(cat, tuple(f"s2c_abl_g122_no_pr1_k{k}" for k in (201, 202, 203)))
            ),
            _s_v2_key(_collect_v2(cat, ("s2c_abl_ceva_no_pr1",))),
        ),
        AblationPoint(
            "no_mdl_len",
            "No MDL length penalty",
            "Model ablations",
            _s_v2_all(
                _collect_v2(cat, tuple(f"s2c_abl_l5_no_mdl_len_k{k}" for k in range(101, 107)))
            ),
            None,
            _s_v2_key(_collect_v2(cat, ("s2c_abl_ceva_no_mdl_len",))),
        ),
        AblationPoint(
            "sp_unigram_mdl",
            "Segment then EM (Unigram)",
            "Model ablations",
            _s_v2_all(
                _collect_v2(
                    cat, (*(f"s2b_l5_seg_k{k}" for k in range(101, 106)), "g_a_l5_seg_k106")
                )
            ),
            None,
            _s_v2_key(_collect_v2(cat, ("s2a_ceva_seg",))),
        ),
        AblationPoint(
            "no_nulls",
            "Assume no nulls",
            "Model ablations",
            _s_v2_all(
                _collect_v2(cat, tuple(f"s2c_abl_l5_no_nulls_k{k}" for k in range(101, 107)))
            ),
            _s_v2_all(
                _collect_v2(cat, tuple(f"s2c_abl_g122_no_nulls_k{k}" for k in (201, 202, 203)))
            ),
            _s_v2_key(_collect_v2(cat, ("s2c_abl_ceva_no_nulls",))),
        ),
        AblationPoint(
            "dirichlet",
            "Uniform starts",
            "Start setup & selection",
            _s_v2_all(
                _collect_v2(cat, tuple(f"s2c_abl_l5_dirichlet_k{k}" for k in range(101, 107)))
            ),
            None,
            _s_v2_key(_collect_v2(cat, ("s2c_abl_ceva_dirichlet",))),
        ),
        AblationPoint(
            "val_select",
            "Select start on held-out portion",
            "Start setup & selection",
            summarize_metric(
                l5_replay,
                tuple(_extract_replay_budget_value(r, "subset_val_curve", 64) for r in l5_replay),
                expected_n=6,
            ),
            summarize_metric(
                g122_replay,
                tuple(_extract_replay_budget_value(r, "subset_val_curve", 64) for r in g122_replay),
                expected_n=3,
            ),
            summarize_metric(
                ceva_replay,
                tuple(
                    _extract_replay_budget_value(r, "subset_val_curve", 128) for r in ceva_replay
                ),
                expected_n=1,
            ),
        ),
    ]
    # The stored subsamples were not nested. Only the two synthetic controls
    # have all 64 grades per key, so no smaller search is plotted for Ceva.
    for label, k in (("low", 1), ("mid1", 4), ("mid2", 16), ("hi", 32)):
        points.append(
            AblationPoint(
                f"budget_{label}",
                "1 start" if k == 1 else f"{k} starts",
                "Expected accuracy over subsets",
                _search_series(cat, l5_replay, k),
                _search_series(cat, g122_replay, k),
                None,
            )
        )
    return points


def _build_noise_curves(
    cat: ReceiptCatalog,
) -> tuple[
    tuple[NoiseCurvePoint, ...],
    tuple[NoiseCurvePoint, ...],
    tuple[NoiseCurvePoint, ...],
    tuple[NoiseCurvePoint, ...],
]:
    l5_pts: list[NoiseCurvePoint] = []
    l5_id_map = {
        0: ("g_a_l5_k101", *(f"s2b_l5_k{k}" for k in range(102, 106)), "g_a_l5_k106"),
        15: tuple(f"s2b_l5_n15_k{k}" for k in range(101, 107)),
        30: tuple(f"s2b_l5_n30_k{k}" for k in range(101, 107)),
        50: tuple(f"s2b_l5_n50_k{k}" for k in range(101, 107)),
    }
    for rate, ids in l5_id_map.items():
        recs = _collect_v2(cat, ids)
        l5_pts.append(
            NoiseCurvePoint(
                noise_pct=rate,
                nonnull=summarize_metric(recs, tuple(_v2_nonempty(r) for r in recs), expected_n=6),
                all_occ=summarize_metric(recs, tuple(_v2_exact_all(r) for r in recs), expected_n=6),
                intact=summarize_metric(recs, tuple(_v2_intact(r) for r in recs), expected_n=6),
            )
        )

    l1_v2_map = {
        0: ("g_a_l1_k101", *(f"s2b_l1_k{k}" for k in range(102, 107))),
        15: tuple(f"s2b_l2_n15_k{k}" for k in range(101, 107)),
        30: tuple(f"s2b_opt_l1_n30_k{k}" for k in range(101, 107)),
        50: tuple(f"s2b_opt_l1_n50_k{k}" for k in range(101, 107)),
    }
    l1_v2: list[NoiseCurvePoint] = []
    l1_ct2: list[NoiseCurvePoint] = []
    l1_ctts: list[NoiseCurvePoint] = []
    for rate in (0, 15, 30, 50):
        v2_recs = _collect_v2(cat, l1_v2_map[rate])
        l1_v2.append(
            NoiseCurvePoint(
                noise_pct=rate,
                nonnull=summarize_metric(
                    v2_recs, tuple(_v2_nonempty(r) for r in v2_recs), expected_n=6
                ),
                all_occ=summarize_metric(
                    v2_recs, tuple(_v2_exact_all(r) for r in v2_recs), expected_n=6
                ),
                intact=summarize_metric(
                    v2_recs, tuple(_v2_intact(r) for r in v2_recs), expected_n=6
                ),
            )
        )
        ct2_ids = (
            tuple(f"p_grid_a1_ct2_k{k}" for k in range(101, 107))
            if rate == 0
            else tuple(f"p_noise_a1_ct2_n{rate:02d}_k{k}" for k in range(101, 107))
        )
        ctts_ids = (
            tuple(f"p_grid_a1_ctts_k{k}" for k in range(101, 107))
            if rate == 0
            else tuple(f"p_noise_a1_ctts_n{rate:02d}_k{k}" for k in range(101, 107))
        )
        r_c2 = _collect_v1(cat, ct2_ids)
        r_ct = _collect_v1(cat, ctts_ids)
        l1_ct2.append(
            NoiseCurvePoint(
                noise_pct=rate,
                nonnull=summarize_metric(r_c2, tuple(_v1_nonnull(r) for r in r_c2), expected_n=6),
                all_occ=summarize_metric(r_c2, tuple(_v1_exact_all(r) for r in r_c2), expected_n=6),
                intact=summarize_metric(
                    r_c2,
                    tuple(
                        None if r is None else as_float(r.payload.get("exact_intact_occ"))
                        for r in r_c2
                    ),
                    expected_n=6,
                ),
            )
        )
        l1_ctts.append(
            NoiseCurvePoint(
                noise_pct=rate,
                nonnull=summarize_metric(r_ct, tuple(_v1_nonnull(r) for r in r_ct), expected_n=6),
                all_occ=summarize_metric(r_ct, tuple(_v1_exact_all(r) for r in r_ct), expected_n=6),
                intact=summarize_metric(
                    r_ct,
                    tuple(
                        None if r is None else as_float(r.payload.get("exact_intact_occ"))
                        for r in r_ct
                    ),
                    expected_n=6,
                ),
            )
        )
    return tuple(l5_pts), tuple(l1_v2), tuple(l1_ct2), tuple(l1_ctts)


# === Public entrypoint ===


def _short_witness_cell(rec: LoadedReceipt | None) -> str:
    if rec is None:
        return "n/a"
    sec = rec.payload.get("secondary_key_grades")
    if not is_obj_dict(sec):
        return "n/a"
    leg = sec.get("legacy_34")
    if not is_obj_dict(leg):
        return "n/a"
    t_val = as_float(leg.get("type_accuracy_orth"))
    s_val = as_float(leg.get("shared_weighted_accuracy_orth"))
    return fmt_pair_pct1(t_val, s_val)


def _build_archival_extra_contrasts(cat: ReceiptCatalog) -> list[ArchivalExtraContrastRow]:
    m_em = cat.get_v2("s2a_morosini_s3")
    m_seg = cat.get_v2("s2a_morosini_seg")
    m_ct2 = cat.prose_sa.get("p_histb_morosini_ct2")
    m_ctts = cat.prose_sa.get("p_histb_morosini_ctts")

    a_em = cat.get_v2("b1_acc_hi_s11")
    a_seg = cat.get_v2("s2a_acciaiuoli_seg")
    a_ct2 = cat.prose_sa.get("p_histb_acciaiuoli_1757_ct2")
    a_ctts = cat.prose_sa.get("p_histb_acciaiuoli_1757_ctts")

    p_cap = cat.prose_sa.get("p_histb_pallotto_1628_ct2_cttscap")
    p_ctts = cat.prose_sa.get("p_histb_pallotto_1628_ctts")
    return [
        ArchivalExtraContrastRow(
            label="Morosini (34 entries)",
            setting="3,774 occurrences",
            joint_em_cell=_short_witness_cell(m_em),
            seg_em_cell=_short_witness_cell(m_seg),
            ct2_cell=_short_witness_cell(m_ct2),
            ctts_cell=_short_witness_cell(m_ctts),
            receipt_ids=tuple(r.job_id for r in (m_em, m_seg, m_ct2, m_ctts) if r is not None),
        ),
        ArchivalExtraContrastRow(
            label="Acciaiuoli (3 leaves)",
            setting="912 characters",
            joint_em_cell=_format_archival_cell(a_em, is_key=False, is_v2=True),
            seg_em_cell=_format_archival_cell(a_seg, is_key=False, is_v2=True),
            ct2_cell=_format_archival_cell(a_ct2, is_key=False, is_v2=False),
            ctts_cell=_format_archival_cell(a_ctts, is_key=False, is_v2=False),
            receipt_ids=tuple(r.job_id for r in (a_em, a_seg, a_ct2, a_ctts) if r is not None),
        ),
        ArchivalExtraContrastRow(
            label="Pallotto, CrypTool 2",
            setting="130 types",
            joint_em_cell="n/a",
            seg_em_cell="n/a",
            ct2_cell=_format_archival_cell(p_cap, is_key=True, is_v2=False),
            ctts_cell=_format_archival_cell(p_ctts, is_key=True, is_v2=False),
            receipt_ids=tuple(r.job_id for r in (p_cap, p_ctts) if r is not None),
        ),
    ]


def _order_metrics(row: Table1Row) -> tuple[str, ...]:
    match row.metric_label:
        case "Characters":
            return ("char",)
        case "Key / weighted key":
            return ("key", "weighted")
        case "Non-null / all":
            return ("letters", "all")
        case "Exact":
            return ("all",)
        case _:
            raise ValueError(row.metric_label)


def _strongest(
    orders: Mapping[str, object], row: Table1Row, key: str, claims: list[CrosswalkClaim]
) -> Table1Row:
    cells: list[str] = []
    ids = set(row.receipt_ids)
    for tool in ("ct2", "ctts"):
        scores: list[str] = []
        for metric in _order_metrics(row):
            result = compare_orders(orders, key, tool, metric)
            claim = result.claim(row.cipher, key, tool, metric)
            claims.append(claim)
            scores.append(claim.formatted_value)
            ids.update(result.sources)
        cells.append(" / ".join(scores))
    return replace(row, ct2_cell=cells[0], ctts_cell=cells[1], receipt_ids=tuple(sorted(ids)))


def _main_comparison(
    cat: ReceiptCatalog, rows: tuple[Table1Row, ...], claims: list[CrosswalkClaim]
) -> tuple[Table1Row, ...]:
    if cat.control_results is None:
        return rows
    sweep = record(cat.control_results, "extension", "orders")
    keys = [s[0] for s in (*_GROUP_A_SPECS, *_GROUP_B_HIDDEN_SPECS, *_CLASSIC_SPECS)]
    # Replace the archived single-order claims with one per measure.
    claims[:] = [
        c
        for c in claims
        if not (c.table_or_figure == "Table2" and c.claim_id.endswith(("_ct2", "_ctts")))
    ]
    return tuple(_strongest(sweep, row, name, claims) for row, name in zip(rows, keys, strict=True))


def _damage_point(jobs: Mapping[str, object], arm: str) -> NoiseCurvePoint:
    return NoiseCurvePoint(
        noise_pct=int(arm[-2:]),
        all_occ=damage_series(jobs, arm, "original"),
        nonnull=damage_series(jobs, arm, "original_nonnull"),
        intact=damage_series(jobs, arm, "intact"),
    )


def _extra_damage(
    cat: ReceiptCatalog, old: tuple[NoiseCurvePoint, ...]
) -> tuple[tuple[NoiseCurvePoint, ...], tuple[NoiseCurvePoint, ...]]:
    if cat.control_results is None:
        return old, ()
    results = record(cat.control_results, "extension", "blind")
    jobs, summary = record(results, "jobs"), record(results, "summary")
    rates = [name[3:] for name in summary if name.startswith("l5_mix")]
    if not {"mix02", "mix05"} <= set(rates):
        raise ValueError("Missing low-rate experiments")
    mixed = [*old, *(_damage_point(jobs, name) for name in rates)]
    return tuple(sorted(mixed, key=lambda r: r.noise_pct)), (_damage_point(jobs, "ins05"),)


def build_export_bundle(catalog: ReceiptCatalog) -> ExportBundle:
    """Aggregate all verified receipts into tables, figure series, and claim crosswalk.

    Args:
        catalog: Read-only verified ``ReceiptCatalog`` across all pools.

    Returns:
        Frozen ``ExportBundle`` ready for LaTeX/Markdown/JSON export and figure rendering.

    Examples:
        >>> callable(build_export_bundle)
        True
    """
    claims: list[CrosswalkClaim] = []
    t1_a = _build_group_a_table1_rows(catalog, claims)
    t1_b, archival_seeds = _build_group_b_hidden_rows(catalog, claims)
    t1_c, classic_kp4 = _build_classics_rows(catalog, claims)
    extra_arch = _build_archival_extra_contrasts(catalog)
    given_arch = _build_given_archival_rows(catalog, claims)
    t2_rows = _build_table2_rows(catalog, claims)
    null_rows = _build_null_breakdowns(catalog)
    pkgd_rows = _build_pkgd_rows(catalog, claims)
    stress_rows = _build_stress_rows(catalog, claims)
    l67_rows = _build_l67_rows(catalog, claims)
    sa_rows = _build_sa_sensitivity_rows(catalog)
    ext_rows = _build_ext_budget_rows(catalog)
    abl_pts = _build_ablation_points(catalog)
    l5_n, l1_v2, l1_ct2, l1_ctts = _build_noise_curves(catalog)
    l5_n, extra = _extra_damage(catalog, l5_n)
    main = _main_comparison(catalog, (*t1_a, *t1_b, *t1_c), claims)
    return ExportBundle(
        table1_rows=main,
        table2_rows=tuple(t2_rows),
        archival_seeds=tuple(archival_seeds),
        archival_extra_contrasts=tuple(extra_arch),
        given_archival_rows=tuple(given_arch),
        classic_kp4_rows=tuple(classic_kp4),
        null_breakdowns=tuple(null_rows),
        pkgd_rows=tuple(pkgd_rows),
        stress_rows=tuple(stress_rows),
        l67_rows=tuple(l67_rows),
        sa_sens_rows=tuple(sa_rows),
        ext_budget_rows=tuple(ext_rows),
        ablation_points=tuple(abl_pts),
        l5_noise_curve=l5_n,
        l5_insertions=extra,
        l1_v2_noise_curve=l1_v2,
        l1_ct2_noise_curve=l1_ct2,
        l1_ctts_noise_curve=l1_ctts,
        crosswalk=tuple(claims),
        control_results=catalog.control_results,
    )
