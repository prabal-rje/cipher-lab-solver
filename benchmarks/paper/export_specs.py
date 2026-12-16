"""Structured aggregation specs for all manuscript tables and figures.

Joins saved ``jobs/*.json`` records across paired multi-key sweeps, individual shuffle
replicates, pooled Sforza records, Figure 4 accuracy replay curves, Figure 5a 100-start
scatter cohorts, Figure 5b operating-limit cells, Figure E1 noise-robustness curves, and
Figure E2 jumbled-text score distributions into one deterministic JSON schema.

File map:
- Numeric aggregation helpers: ``summarize_series``, ``aggregate_shuffle_target``.
- Table builders: ``build_table_t1`` (T2_A), ``build_table_e1`` (E1), ``build_table_t2`` (T2_B),
  ``build_table_t3`` (T3), ``build_table_e2`` (E2 negative controls), ``build_table_e2_archival``,
  ``build_table_e6`` (E3 SA sensitivity), ``build_efficiency_table_series`` (E4 Panel 1),
  ``build_budget_sensitivity_table`` (E4 Panel 2).
- Figure series builders: ``build_fig4_series``, ``build_fig5a_series``,
  ``build_fig5b_series``, ``build_fig_e1_series`` (noise), ``build_fig_e2_series`` (jumbles).
- Master aggregator: ``build_paper_numbers``.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Final

from .job_payloads import is_obj_dict, is_obj_list, record_ceiling_violations, round_opt
from .paper_plan import GIVEN_BOUNDARY_ARCHIVAL_REGIMES, MAIN_TABLE2_ARCHIVAL_REGIMES

# === Numeric and shuffle aggregation helpers ===


def _as_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _as_int(val: object) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


def summarize_series(values: Sequence[float | None]) -> dict[str, object]:
    """Return count, mean, min, and max for finite floats (all ``None`` when empty).

    Examples:
        >>> summarize_series([0.8, 0.9, None])
        {'n': 2, 'mean': 0.85, 'min': 0.8, 'max': 0.9}
    """
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return {"n": 0, "mean": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "mean": round_opt(sum(clean) / float(len(clean)), 4),
        "min": round_opt(min(clean), 4),
        "max": round_opt(max(clean), 4),
    }


def _pick_strongest_replicate(
    candidates: Sequence[tuple[int, float, int]],
) -> tuple[int | None, float | None, int | None]:
    """Return ``(replicate_id, max_bpp, cons_nonempty)`` of the strongest scorable jumble."""
    if not candidates:
        return None, None, None
    best_id, best_bpp, best_pins = max(candidates, key=lambda item: (item[1], -item[0]))
    return best_id, best_bpp, best_pins


def _aggregate_legacy_shuffle(
    target_id: str, intact: Mapping[str, object], sh: Mapping[str, object]
) -> dict[str, object]:
    raw_reps = sh.get("replicates")
    rep_list = [r for r in raw_reps if is_obj_dict(r)] if is_obj_list(raw_reps) else []
    scorable: list[tuple[int, float, int]] = []
    max_all_pins = 0
    for idx, r in enumerate(rep_list):
        r_id = _as_int(r.get("replicate"))
        rid_eff = idx if r_id is None else r_id
        r_ok = bool(r.get("val_scorable"))
        r_bpp = _as_float(r.get("bits_per_position")) if r_ok else None
        r_pins = _as_int(r.get("nonempty_consensus_count")) or 0
        max_all_pins = max(max_all_pins, r_pins)
        if r_bpp is not None:
            scorable.append((rid_eff, r_bpp, r_pins))
    n_shuf = _as_int(sh.get("num_shuffles")) or len(rep_list)
    fin_shuf = _as_int(sh.get("finite_shuffle_count")) or len(scorable)
    win_id, win_bpp, win_pins = _pick_strongest_replicate(scorable)
    aligned_pins = (
        win_pins
        if rep_list
        else _as_int(sh.get("max_shuffle_nonempty_consensus"))
    )
    return {
        "target": target_id,
        "run_id": str(intact.get("run_id", "")),
        "boundaries": str(intact.get("boundaries", "")),
        "real_val_bpp": round_opt(_as_float(sh.get("real_bits_per_position")), 5),
        "max_shuffle_bpp": round_opt(
            win_bpp if win_bpp is not None else _as_float(sh.get("max_shuffle_bits_per_position")),
            5,
        ),
        "median_shuffle_bpp": round_opt(_as_float(sh.get("median_shuffle_bits_per_position")), 5),
        "gap_over_best_bpg": round_opt(_as_float(sh.get("gap_over_best_bits_per_position")), 5),
        "gap_over_median_bpg": round_opt(_as_float(sh.get("gap_over_median_bits_per_position")), 5),
        "monte_carlo_p": round_opt(_as_float(sh.get("monte_carlo_p")), 5),
        "num_shuffles": n_shuf,
        "finite_shuffles": fin_shuf,
        "unscorable_jumbles": max(0, n_shuf - fin_shuf),
        "strongest_jumble_id": win_id,
        "strongest_jumble_cons_nonempty": aligned_pins,
        "real_cons_nonempty": _as_int(intact.get("cons_nonempty")),
        "max_shuffle_nonempty_pins": aligned_pins,
        "max_over_all_shuffles_nonempty_pins": (
            max_all_pins if rep_list else _as_int(sh.get("max_shuffle_nonempty_consensus"))
        ),
        "replicate_bpps": [],
    }


def _collect_shuffle_replicates(
    replicates: Sequence[Mapping[str, object]],
) -> tuple[list[tuple[int, float, int]], list[dict[str, object]], int]:
    scorable: list[tuple[int, float, int]] = []
    rep_rows: list[dict[str, object]] = []
    max_all_pins = 0
    for idx, r in enumerate(
        sorted(replicates, key=lambda item: _as_int(item.get("replicate")) or 0)
    ):
        r_id = _as_int(r.get("replicate"))
        rid_eff = idx if r_id is None else r_id
        r_ok = bool(r.get("val_scorable"))
        r_bpp = _as_float(r.get("val_bits_per_position")) if r_ok else None
        r_pins = _as_int(r.get("cons_nonempty")) or 0
        max_all_pins = max(max_all_pins, r_pins)
        if r_bpp is not None:
            scorable.append((rid_eff, r_bpp, r_pins))
        rep_rows.append(
            {
                "replicate": r_id,
                "val_bits_per_position": round_opt(r_bpp, 5),
                "val_scorable": r_ok,
                "cons_nonempty": r_pins,
            }
        )
    return scorable, rep_rows, max_all_pins


def _shuffle_mc_p(
    real_bpp: float | None, valid_bpps: Sequence[float], n_shuf: int
) -> float | None:
    if real_bpp is None:
        return 1.0 if n_shuf > 0 else None
    if n_shuf == 0:
        return None
    better = sum(1 for b in valid_bpps if b > real_bpp)
    ties = sum(1 for b in valid_bpps if b == real_bpp)
    unscorable = n_shuf - len(valid_bpps)
    return float(1 + better + ties + unscorable) / float(1 + n_shuf)


def aggregate_shuffle_target(
    target_id: str,
    intact: Mapping[str, object] | None,
    replicates: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Join one intact run with its equal-budget shuffle replicates (aligned strongest jumble).

    Extracts both ``max_shuffle_bpp`` and ``strongest_jumble_cons_nonempty`` from the exact
    same winning scorable jumbled replicate (never separate column-wise maxima).

    Examples:
        >>> intact = {"run_id": "x", "boundaries": "codes", "val_scorable": True,
        ...           "val_bits_per_position": -1.5, "cons_nonempty": 10}
        >>> reps = [
        ...     {"replicate": 0, "val_scorable": True, "val_bits_per_position": -2.0,
        ...      "cons_nonempty": 4},
        ...     {"replicate": 1, "val_scorable": True, "val_bits_per_position": -1.8,
        ...      "cons_nonempty": 1},
        ... ]
        >>> row = aggregate_shuffle_target("demo", intact, reps)
        >>> (row["gap_over_best_bpg"], row["gap_over_median_bpg"], row["monte_carlo_p"],
        ...  row["strongest_jumble_id"], row["strongest_jumble_cons_nonempty"])
        (0.3, 0.4, 0.33333, 1, 1)
    """
    if intact is None:
        return {"target": target_id, "missing_intact": True, "num_shuffles": len(replicates)}
    if not replicates:
        legacy_sh = intact.get("shuffle_control")
        if is_obj_dict(legacy_sh):
            return _aggregate_legacy_shuffle(target_id, intact, legacy_sh)
    real_ok = bool(intact.get("val_scorable"))
    real_bpp = _as_float(intact.get("val_bits_per_position")) if real_ok else None
    scorable, rep_rows, max_all_pins = _collect_shuffle_replicates(replicates)
    valid_bpps = [item[1] for item in scorable]
    n_shuf = len(replicates)
    win_id, max_bpp, win_pins = _pick_strongest_replicate(scorable)
    med_bpp = statistics.median(valid_bpps) if valid_bpps else None
    gap_best = None if (real_bpp is None or max_bpp is None) else real_bpp - max_bpp
    gap_med = None if (real_bpp is None or med_bpp is None) else real_bpp - med_bpp
    mc_p = _shuffle_mc_p(real_bpp, valid_bpps, n_shuf)
    unscorable = n_shuf - len(valid_bpps)
    return {
        "target": target_id,
        "run_id": str(intact.get("run_id", "")),
        "boundaries": str(intact.get("boundaries", "")),
        "real_val_bpp": round_opt(real_bpp, 5),
        "max_shuffle_bpp": round_opt(max_bpp, 5),
        "median_shuffle_bpp": round_opt(med_bpp, 5),
        "gap_over_best_bpg": round_opt(gap_best, 5),
        "gap_over_median_bpg": round_opt(gap_med, 5),
        "monte_carlo_p": round_opt(mc_p, 5),
        "num_shuffles": n_shuf,
        "finite_shuffles": len(valid_bpps),
        "unscorable_jumbles": unscorable,
        "strongest_jumble_id": win_id,
        "strongest_jumble_cons_nonempty": win_pins,
        "real_cons_nonempty": _as_int(intact.get("cons_nonempty")),
        "max_shuffle_nonempty_pins": win_pins,
        "max_over_all_shuffles_nonempty_pins": max_all_pins if n_shuf > 0 else None,
        "replicates": rep_rows,
    }


# === Table builders ===


def _exact_val(rec: Mapping[str, object]) -> float | None:
    exact_all = _as_float(rec.get("exact_all"))
    return exact_all if exact_all is not None else _as_float(rec.get("exact_occ"))


def _directional_field(rec: Mapping[str, object], key: str) -> float | None:
    dm = rec.get("directional")
    return _as_float(dm.get(key)) if is_obj_dict(dm) else None


def _null_metric(rec: Mapping[str, object], key: str) -> float | None:
    direct = _as_float(rec.get(key))
    if direct is not None:
        return direct
    occ = rec.get("occurrence_counts")
    return _as_float(occ.get(key)) if is_obj_dict(occ) else None


def _summarize_grade_a_bucket(
    cell: str, solver: str, arm: str, noise_pct: int, recs: Sequence[Mapping[str, object]]
) -> dict[str, object]:
    return {
        "cell": cell,
        "solver": solver,
        "arm": arm,
        "noise_rate_pct": noise_pct,
        "keys": sorted(k for r in recs if (k := _as_int(r.get("key_seed"))) is not None),
        "exact_all": summarize_series([_exact_val(r) for r in recs]),
        "exact_nonnull": summarize_series([_as_float(r.get("exact_nonnull")) for r in recs]),
        "exact_null": summarize_series([_as_float(r.get("exact_null")) for r in recs]),
        "null_precision": summarize_series([_null_metric(r, "null_precision") for r in recs]),
        "null_recall": summarize_series([_null_metric(r, "null_recall") for r in recs]),
        "dir_8_to_1": summarize_series([_directional_field(r, "dir_8_to_1") for r in recs]),
        "dir_1_to_8": summarize_series([_directional_field(r, "dir_1_to_8") for r in recs]),
        "dir_8_to_8": summarize_series([_directional_field(r, "dir_8_to_8") for r in recs]),
        "ctts_capped_refit_count": sum(1 for r in recs if r.get("ctts_capped_refit") is True),
        "exact_intact": summarize_series([_as_float(r.get("exact_intact_occ")) for r in recs]),
        "boundary_f1": summarize_series([_as_float(r.get("boundary_f1")) for r in recs]),
        "boundary_precision": summarize_series(
            [_as_float(r.get("boundary_precision")) for r in recs]
        ),
        "boundary_recall": summarize_series([_as_float(r.get("boundary_recall")) for r in recs]),
        "cer": summarize_series([_as_float(r.get("cer")) for r in recs]),
        "key_type_acc": summarize_series([_as_float(r.get("key_type_acc")) for r in recs]),
        "key_tok_acc": summarize_series([_as_float(r.get("key_tok_acc")) for r in recs]),
        "cons_nonempty_prec": summarize_series(
            [_as_float(r.get("cons_nonempty_prec")) for r in recs]
        ),
        "ceiling_structural": summarize_series(
            [_as_float(r.get("ceiling_structural")) for r in recs]
        ),
        "ceiling_realized": summarize_series(
            [_as_float(r.get("ceiling_realized")) for r in recs]
        ),
        "ceiling_nonnull_realized": summarize_series(
            [_as_float(r.get("ceiling_nonnull_realized")) for r in recs]
        ),
        "aligned_span_share": summarize_series(
            [_as_float(r.get("aligned_span_share")) for r in recs]
        ),
        "wall_seconds": summarize_series([_as_float(r.get("wall_seconds")) for r in recs]),
    }


def _has_tag(rec: Mapping[str, object], field: str, tag: str) -> bool:
    raw = rec.get(field)
    return is_obj_list(raw) and tag in raw


def _has_any_tag(rec: Mapping[str, object], field: str, tags: tuple[str, ...]) -> bool:
    raw = rec.get(field)
    return is_obj_list(raw) and any(t in raw for t in tags)


def _bucket_grade_a_rows(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    buckets: dict[tuple[str, str, str, int], list[Mapping[str, object]]] = {}
    for r in rows:
        noise_i = _as_int(r.get("noise_rate_pct")) or 0
        cell = str(r.get("cell") or r.get("regime", ""))
        solver = str(r.get("solver", "joint-em"))
        arm = str(r.get("arm", ""))
        buckets.setdefault((cell, solver, arm, noise_i), []).append(r)
    return [
        _summarize_grade_a_bucket(cell, solver, arm, noise_i, recs)
        for (cell, solver, arm, noise_i), recs in sorted(buckets.items())
    ]


def build_table_t1(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Main Table 2 Group A headline rows (``T2_A``; accepts legacy ``T1`` tag).

    Examples:
        >>> build_table_t1([])
        []
    """
    rows = [
        r
        for r in records
        if _has_any_tag(r, "tables", ("T2_A", "T1"))
        or ("tables" not in r and r.get("section") == "sec5_grade_a" and r.get("replicate") is None)
    ]
    filtered = [
        r
        for r in rows
        if _has_any_tag(r, "tables", ("T2_A", "T1"))
        or ((_as_int(r.get("noise_rate_pct")) or 0) in (0, 15))
    ]
    return _bucket_grade_a_rows(filtered)


def build_table_e1(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Appendix Table E1 expanded Group A comparisons, ceilings, BPE, and upper bounds.

    Examples:
        >>> build_table_e1([])
        []
    """
    excluded_groups = {"historical-b", "historical-c", "classic-kp", "sa-sensitivity"}
    rows = [
        r
        for r in records
        if r.get("group") not in excluded_groups
        and str(r.get("regime", "")) != "zodiac_408"
        and (
            _has_any_tag(r, "tables", ("E1", "T2_A", "E5", "T1"))
            or (
                "tables" not in r
                and r.get("group") in ("lampeter-grid", "lampeter-baselines", "germanc")
                and r.get("replicate") is None
            )
        )
    ]
    return _bucket_grade_a_rows(rows)


def _a2_witness_count(r: Mapping[str, object], stats: Mapping[str, object]) -> int | None:
    st_n = _as_int(stats.get("witness_key_entries"))
    if st_n is not None:
        return st_n
    kg = r.get("key_grade_details")
    return _as_int(kg.get("gradable_types")) if is_obj_dict(kg) else None


def _a2_train_glyphs(r: Mapping[str, object], stats: Mapping[str, object]) -> int | None:
    st_n = _as_int(stats.get("train_glyphs"))
    if st_n is not None:
        return st_n
    hist = r.get("train_viterbi_code_width_hist")
    if not is_obj_dict(hist) or not hist:
        return None
    is_codes = str(r.get("boundaries", "")) == "codes"
    total = 0
    for width_s, cnt_raw in hist.items():
        cnt = _as_int(cnt_raw)
        if cnt is None or not str(width_s).isdigit():
            return None
        total += cnt if is_codes else int(str(width_s)) * cnt
    return total


def _a2_val_glyphs(r: Mapping[str, object], stats: Mapping[str, object]) -> int | None:
    st_n = _as_int(stats.get("val_glyphs"))
    if st_n is not None:
        return st_n
    return _as_int(r.get("val_scored_positions"))


def _a2_row_priority(r: Mapping[str, object]) -> tuple[int, str]:
    arm = str(r.get("arm", ""))
    rank = 0 if arm in ("grade_b", "intact") else 1
    return rank, str(r.get("run_id", ""))


_PLANTED_GROUP_A_VOCAB: Final[Mapping[str, int]] = {
    "A1": 52,
    "A2": 54,
    "A3": 54,
    "A5": 52,
    "B1": 70,
    "B3": 70,
    "B4": 72,
    "L6": 122,
    "L7_n15": 122,
    "L7_n30": 122,
    "L7_n45": 122,
    "L7_n45_e850": 122,
    "L7_n45_e425": 122,
    "G48": 48,
    "G122": 122,
}


def _a2_planted_vocab(r: Mapping[str, object], stats: Mapping[str, object]) -> int | None:
    st_v = _as_int(stats.get("planted_code_types"))
    if st_v is not None:
        return st_v
    tc = _as_int(r.get("total_codes"))
    if tc is not None:
        return tc
    return _PLANTED_GROUP_A_VOCAB.get(str(r.get("cell", "")))


def _a2_dedup_key(r: Mapping[str, object]) -> tuple[str, str, int]:
    reg = str(r.get("regime", ""))
    cell = str(r.get("cell") or reg)
    noise_i = _as_int(r.get("noise_rate_pct")) or 0
    return reg, cell, noise_i


def build_table_d2(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Table A2 (legacy D2) corpus/inventory metadata rows, deduplicated per condition.

    Examples:
        >>> build_table_d2([])
        []
    """
    picked: dict[tuple[str, str, int], Mapping[str, object]] = {}
    for r in sorted(records, key=_a2_row_priority):
        if r.get("group") == "classic-kp":
            continue
        if not _has_any_tag(r, "tables", ("A2", "D2")) or r.get("replicate") is not None:
            continue
        if str(r.get("solver", "joint-em")) != "joint-em":
            continue
        key = _a2_dedup_key(r)
        if key[0] and key not in picked:
            picked[key] = r
    out: list[dict[str, object]] = []
    for key in sorted(picked):
        r = picked[key]
        raw_stats = r.get("dataset_stats")
        stats = raw_stats if is_obj_dict(raw_stats) else {}
        raw_tabs = r.get("tables")
        tabs_list = [str(t) for t in raw_tabs] if is_obj_list(raw_tabs) else []
        out.append(
            {
                "run_id": str(r.get("run_id", "")),
                "cipher": key[0],
                "cell": key[1],
                "noise_rate_pct": key[2],
                "boundaries": str(r.get("boundaries", "")),
                "tables": tabs_list,
                "effective_kc": _as_int(r.get("effective_max_code_length")),
                "effective_kp": _as_int(r.get("effective_max_unit_length")),
                "reference": str(r.get("reference", "")),
                "train_vocab_size": _as_int(r.get("train_vocab_size")),
                "planted_vocab_size": _a2_planted_vocab(r, stats),
                "reading_inventory_size": _as_int(r.get("reading_inventory_size")),
                "train_glyphs": _a2_train_glyphs(r, stats),
                "val_glyphs": _a2_val_glyphs(r, stats),
                "eval_glyphs": _as_int(stats.get("eval_glyphs")),
                "distinct_atomic_glyphs": _as_int(stats.get("distinct_atomic_glyphs")),
                "witness_key_entries": _a2_witness_count(r, stats),
            }
        )
    return out


def _char_acc_from_cer(cer: float | None) -> float | None:
    return None if cer is None else round_opt(1.0 - cer, 4)


def _raw_cer_from_rec(rec: Mapping[str, object]) -> float | None:
    direct = _as_float(rec.get("witness_cer"))
    if direct is not None:
        return round_opt(direct, 4)
    errs = _as_int(rec.get("witness_cer_edit_errors"))
    gold = _as_int(rec.get("witness_cer_gold_chars"))
    if errs is not None and gold is not None and gold > 0:
        return round_opt(float(errs) / float(gold), 4)
    return None


def _fp_null_types(rec: Mapping[str, object]) -> int | None:
    top = _as_int(rec.get("false_positive_null_types"))
    if top is not None:
        return top
    kg = rec.get("key_grade_details")
    return _as_int(kg.get("false_positive_null_types")) if is_obj_dict(kg) else None


def _sforza_pool_key(r: Mapping[str, object]) -> tuple[str, str, str, str]:
    profile = str(r.get("profile", ""))
    solver = str(r.get("solver", "joint-em"))
    arm = str(r.get("arm", ""))
    sa = r.get("sa_settings")
    if is_obj_dict(sa):
        budget = str(sa.get("budget", "1x"))
    else:
        st_n = _as_int(r.get("starts"))
        upd_n = _as_int(r.get("max_updates"))
        budget = f"em_{st_n}x{upd_n}" if (st_n is not None or upd_n is not None) else "1x"
    return profile, solver, arm, budget


def _sforza_pooled_run_id(profile: str, solver: str, arm: str, budget: str) -> str:
    parts = ["pooled_sforza_1470s"]
    if profile:
        parts.append(profile)
    parts.append(solver)
    if arm:
        parts.append(arm)
    if budget != "1x":
        parts.append(budget)
    return "_".join(parts)


def _sforza_pooled_rows(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    by_key: dict[tuple[str, str, str, str], dict[str, Mapping[str, object]]] = {}
    for r in records:
        reg = str(r.get("regime", ""))
        if reg not in ("sforza_r5488", "sforza_r5579"):
            continue
        key = _sforza_pool_key(r)
        bucket = by_key.setdefault(key, {})
        if reg in bucket:
            raise ValueError(f"Duplicate {reg} record in Sforza pooling bucket {key!r}")
        bucket[reg] = r
    out: list[dict[str, object]] = []
    for (profile, solver, arm, budget), pair in sorted(by_key.items()):
        r1 = pair.get("sforza_r5488")
        r2 = pair.get("sforza_r5579")
        if r1 is None or r2 is None:
            continue
        e1 = _as_int(r1.get("witness_cer_orth_edit_errors"))
        e2 = _as_int(r2.get("witness_cer_orth_edit_errors"))
        g1 = _as_int(r1.get("witness_cer_gold_chars"))
        g2 = _as_int(r2.get("witness_cer_gold_chars"))
        if e1 is None or e2 is None or g1 is None or g2 is None or (g1 + g2) == 0:
            continue
        pooled_cer = float(e1 + e2) / float(g1 + g2)
        re1 = _as_int(r1.get("witness_cer_edit_errors"))
        re2 = _as_int(r2.get("witness_cer_edit_errors"))
        pooled_raw = (
            round_opt(float(re1 + re2) / float(g1 + g2), 4)
            if re1 is not None and re2 is not None
            else None
        )
        n1 = _as_float(r1.get("learned_null_frac"))
        n2 = _as_float(r2.get("learned_null_frac"))
        pooled_null = (
            round_opt((n1 * float(g1) + n2 * float(g2)) / float(g1 + g2), 4)
            if (n1 is not None and n2 is not None)
            else None
        )
        out.append(
            {
                "run_id": _sforza_pooled_run_id(profile, solver, arm, budget),
                "profile": profile,
                "cipher": "sforza_1470s_pooled",
                "solver": solver,
                "arm": arm or "pooled_r5488_r5579",
                "budget": budget,
                "boundaries": "codes",
                "effective_kp": _as_int(r1.get("effective_max_unit_length")),
                "reference": str(r1.get("reference", "")),
                "key_type_orth": None,
                "key_tok_orth": None,
                "key_shared_tok_orth": None,
                "char_acc_orth": _char_acc_from_cer(pooled_cer),
                "witness_cer": pooled_raw,
                "witness_cer_orth": round_opt(pooled_cer, 4),
                "witness_cer_edit_errors": None if (re1 is None or re2 is None) else (re1 + re2),
                "witness_cer_orth_edit_errors": e1 + e2,
                "witness_cer_gold_chars": g1 + g2,
                "matched_null_types": None,
                "witness_null_types": None,
                "false_positive_null_types": None,
                "learned_null_frac": pooled_null,
                "ceiling_single_letter": None,
                "ceiling_single_letter_with_nulls": None,
            }
        )
    return out


def _legacy34_scores(r: Mapping[str, object]) -> tuple[float | None, float | None]:
    sec = r.get("secondary_key_grades")
    if not is_obj_dict(sec):
        return None, None
    l34 = sec.get("legacy_34")
    if not is_obj_dict(l34):
        return None, None
    return (
        round_opt(_as_float(l34.get("type_accuracy_orth")), 4),
        round_opt(_as_float(l34.get("shared_weighted_accuracy_orth")), 4),
    )


def _historical_row(r: Mapping[str, object]) -> dict[str, object]:
    cer_orth = _as_float(r.get("witness_cer_orth"))
    leg34_type, leg34_shared = _legacy34_scores(r)
    return {
        "run_id": str(r.get("run_id", "")),
        "cipher": str(r.get("regime", "")),
        "solver": str(r.get("solver", "joint-em")),
        "arm": str(r.get("arm", "")),
        "boundaries": str(r.get("boundaries", "")),
        "effective_kc": _as_int(r.get("effective_max_code_length")),
        "effective_kp": _as_int(r.get("effective_max_unit_length")),
        "reference": str(r.get("reference", "")),
        "key_type_orth": round_opt(_as_float(r.get("key_type_orth")), 4),
        "key_tok_orth": round_opt(_as_float(r.get("key_tok_orth")), 4),
        "key_shared_tok_orth": round_opt(_as_float(r.get("key_shared_tok_orth")), 4),
        "legacy34_type_orth": leg34_type,
        "legacy34_shared_tok_orth": leg34_shared,
        "char_acc_orth": _char_acc_from_cer(cer_orth),
        "witness_cer": _raw_cer_from_rec(r),
        "witness_cer_orth": round_opt(cer_orth, 4),
        "witness_cer_edit_errors": _as_int(r.get("witness_cer_edit_errors")),
        "witness_cer_orth_edit_errors": _as_int(r.get("witness_cer_orth_edit_errors")),
        "witness_cer_gold_chars": _as_int(r.get("witness_cer_gold_chars")),
        "matched_null_types": _as_int(r.get("matched_null_types")),
        "witness_null_types": _as_int(r.get("witness_null_types")),
        "false_positive_null_types": _fp_null_types(r),
        "learned_null_frac": round_opt(_as_float(r.get("learned_null_frac")), 4),
        "ceiling_single_letter": round_opt(_as_float(r.get("ceiling_single_letter")), 4),
        "ceiling_single_letter_with_nulls": round_opt(
            _as_float(r.get("ceiling_single_letter_with_nulls")), 4
        ),
        "wall_seconds": round_opt(_as_float(r.get("wall_seconds")), 2),
    }


def build_table_t2(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Main Table 2 hidden archival Group B and classic ``K_p=1`` rows.

    Examples:
        >>> build_table_t2([])
        []
    """
    out: list[dict[str, object]] = []
    for r in sorted(records, key=lambda x: str(x.get("run_id", ""))):
        if r.get("group") == "classic-kp":
            continue
        reg = str(r.get("regime", ""))
        if reg not in MAIN_TABLE2_ARCHIVAL_REGIMES or reg in GIVEN_BOUNDARY_ARCHIVAL_REGIMES:
            continue
        if not _has_any_tag(r, "tables", ("T2_B", "T2")):
            continue
        out.append(_historical_row(r))
    return out


_SHUFFLE_TARGETS: Final[tuple[tuple[str, str], ...]] = (
    ("cosimo_1538", "p_histc_cosimo_1538_intact"),
    ("sforza_r5521_p2", "p_histc_sforza_r5521_p2_intact"),
    ("branicki_446", "p_histc_branicki_446_intact"),
    ("lampeter_small", "p_anchor_lamp_small_intact"),
    ("ceva_french", "p_neg_ceva_french"),
    ("goertz_r4350", "p_neg_goertz_r4350"),
)


def build_table_t3(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Table 3 Grade-C and 3 calibration shuffle-anchor rows.

    Examples:
        >>> build_table_t3([])
        []
    """
    by_rid = {str(r.get("run_id", "")): r for r in records}
    out: list[dict[str, object]] = []
    for target_cell, intact_rid in _SHUFFLE_TARGETS:
        intact = by_rid.get(intact_rid)
        reps = [
            r
            for r in records
            if str(r.get("cell", "")) == target_cell and r.get("replicate") is not None
        ]
        if intact is None and not reps:
            continue
        out.append(aggregate_shuffle_target(target_cell, intact, reps))
    return out


_E2_PANEL4_CELLS: Final[tuple[str, ...]] = (
    "ceva",
    "ceva_venetian",
    "ceva_1k_6g",
    "ceva_1k_2g",
    "biglia",
)


def _resolved_ref_words(r: Mapping[str, object]) -> int | None:
    cap = _as_int(r.get("reference_word_cap"))
    if cap is not None:
        return cap
    ref_s = str(r.get("reference") or r.get("reference_tag") or "")
    if ref_s.endswith("_1k"):
        return 1000
    if ref_s.endswith("_100k"):
        return 100000
    return None


def _stress_panel4_row(r: Mapping[str, object], cell_label: str) -> dict[str, object]:
    return {
        "run_id": str(r.get("run_id", "")),
        "cell": cell_label,
        "arm": str(r.get("arm", "")),
        "reference": str(r.get("reference", "")),
        "reference_word_cap": _resolved_ref_words(r),
        "lm_order": _as_int(r.get("lm_order")),
        "boundaries": str(r.get("boundaries", "")),
        "key_type_orth": round_opt(_as_float(r.get("key_type_orth")), 4),
        "key_shared_tok_orth": round_opt(_as_float(r.get("key_shared_tok_orth")), 4),
        "cons_nonempty": _as_int(r.get("cons_nonempty")),
        "val_bits_per_position": round_opt(_as_float(r.get("val_bits_per_position")), 5),
        "learned_null_frac": round_opt(_as_float(r.get("learned_null_frac")), 4),
    }


def build_table_e2(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Appendix Table E2 Panel 4 rows (matched Ceva + 4 dialect/low-data/polyphonic tests).

    Excludes ``ceva_french`` and ``goertz_r4350``, which belong to Main Table 3.


    Examples:
        >>> build_table_e2([])
        []
    """
    matched: dict[str, dict[str, object]] = {}
    for r in sorted(records, key=lambda x: str(x.get("run_id", ""))):
        if r.get("replicate") is not None:
            continue
        if (
            r.get("group") == "historical-b"
            and str(r.get("solver", "joint-em")) == "joint-em"
            and str(r.get("arm", "")) == "grade_b"
            and str(r.get("regime", "")) == "ceva"
        ):
            matched["ceva"] = _stress_panel4_row(r, "ceva")
            continue
        if r.get("group") != "negative-controls":
            continue
        cell = str(r.get("cell") or r.get("regime", ""))
        if cell in ("ceva_french", "goertz_r4350"):
            continue
        matched[cell] = _stress_panel4_row(r, cell)
    order = {c: i for i, c in enumerate(_E2_PANEL4_CELLS)}
    return [matched[k] for k in sorted(matched, key=lambda c: (order.get(c, 99), c))]


def build_table_e2_archival(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Build complete Appendix Table E2 across archival, given-boundary, null, and stress panels."""
    grade_b = [
        _historical_row(r)
        for r in sorted(records, key=lambda x: str(x.get("run_id", "")))
        if r.get("group") == "historical-b"
        and str(r.get("solver", "joint-em")) == "joint-em"
        and str(r.get("arm", "")) == "grade_b"
        and str(r.get("regime", "")) not in ("sforza_r5488", "sforza_r5579")
    ]
    grade_b.extend(
        row
        for row in _sforza_pooled_rows(records)
        if row.get("solver") == "joint-em" and row.get("arm") != "grade_b_kp1"
    )
    given_archival: list[dict[str, object]] = list(_sforza_pooled_rows(records))
    for r in sorted(records, key=lambda x: str(x.get("run_id", ""))):
        if r.get("group") not in ("historical-b", "archival-kp1"):
            continue
        if str(r.get("regime", "")) == "bazin":
            given_archival.append(_historical_row(r))
    null_recovery = [
        _historical_row(r)
        for r in sorted(records, key=lambda x: str(x.get("run_id", "")))
        if r.get("group") == "historical-b"
        and (_as_int(r.get("witness_null_types")) or 0) > 0
    ]
    morosini_leg34 = [
        _historical_row(r)
        for r in sorted(records, key=lambda x: str(x.get("run_id", "")))
        if r.get("group") == "historical-b" and str(r.get("regime", "")) == "morosini"
    ]
    acciaiuoli_clerk = [
        _historical_row(r)
        for r in sorted(records, key=lambda x: str(x.get("run_id", "")))
        if r.get("group") == "historical-b" and str(r.get("regime", "")) == "acciaiuoli_1757"
    ]
    ct2_cttscap = [
        _historical_row(r)
        for r in sorted(records, key=lambda x: str(x.get("run_id", "")))
        if str(r.get("arm", "")) == "ct2_cttscap_nulls_on"
    ]
    classic_kp4 = [
        _historical_row(r)
        for r in sorted(records, key=lambda x: str(x.get("run_id", "")))
        if r.get("group") == "classic-kp"
    ]
    return {
        "grade_b_secondary": grade_b,
        "morosini_legacy34": morosini_leg34,
        "acciaiuoli_clerk": acciaiuoli_clerk,
        "given_boundary_archival": given_archival,
        "null_recovery": null_recovery,
        "ct2_cttscap_companions": ct2_cttscap,
        "classic_kp4": classic_kp4,
        "stress_controls": build_table_e2(records),
    }


def _sa_setting_label(solver: str, sa: object, arm: str) -> str:
    if not is_obj_dict(sa):
        return arm
    if solver == "ct2":
        dist = str(sa.get("key_dist", "default"))
        nulls = "nulls_on" if bool(sa.get("use_nulls", False)) else "nulls_off"
        return f"{dist}:{nulls}"
    cap = sa.get("max_homophones")
    return f"cap_{cap}" if cap is not None else arm


def _sa_primary_metric(r: Mapping[str, object]) -> tuple[float | None, str]:
    ex = _exact_val(r)
    if ex is not None:
        return ex, "exact_all"
    cer_orth = _as_float(r.get("witness_cer_orth"))
    if cer_orth is not None:
        return 1.0 - cer_orth, "char_acc_orth"
    return _as_float(r.get("key_shared_tok_orth")), "key_shared_tok_orth"


def _sa_allows_nulls(r: Mapping[str, object]) -> bool:
    if str(r.get("solver", "")) != "ct2":
        return False
    sa = r.get("sa_settings")
    if is_obj_dict(sa) and "use_nulls" in sa:
        return bool(sa.get("use_nulls"))
    return str(r.get("arm", "")).endswith("nulls_on")


def applicable_historical_ceiling(r: Mapping[str, object]) -> float | None:
    """Return the 1-letter ceiling applicable to ``r`` (``None`` for multi-letter Joint EM).

    Examples:
        >>> applicable_historical_ceiling(
        ...     {"solver": "ct2", "arm": "ct2_nulls_on",
        ...      "ceiling_single_letter": 0.5, "ceiling_single_letter_with_nulls": 0.8}
        ... )
        0.8
        >>> applicable_historical_ceiling(
        ...     {"solver": "joint-em", "effective_kp": 4, "ceiling_single_letter_with_nulls": 0.8}
        ... ) is None
        True
    """
    solver = str(r.get("solver", "joint-em"))
    if solver in ("ct2", "ctts"):
        return _sa_ceiling_val(r)
    kp = _as_int(r.get("effective_kp")) or _as_int(r.get("effective_max_unit_length"))
    if kp is None or kp > 1:
        return None
    with_nulls = _as_float(r.get("ceiling_single_letter_with_nulls"))
    return with_nulls if with_nulls is not None else _as_float(r.get("ceiling_single_letter"))


def _sa_ceiling_val(r: Mapping[str, object]) -> float | None:
    realized = _as_float(r.get("ceiling_realized"))
    if realized is not None:
        return realized
    if _sa_allows_nulls(r):
        with_nulls = _as_float(r.get("ceiling_single_letter_with_nulls"))
        if with_nulls is not None:
            return with_nulls
    return _as_float(r.get("ceiling_single_letter"))


def build_table_e6(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Appendix Table E3 (legacy E6) SA settings and 1x/5x sensitivity rows.

    Pairs 1x and 5x rows by saved ``(cell, solver, sa_settings, reference)`` rather than
    arm strings so headline 1x runs join cleanly to 5x sensitivity runs.


    Examples:
        >>> build_table_e6([])
        []
    """
    rows = [
        r
        for r in records
        if _has_any_tag(r, "tables", ("E3", "E6"))
        and str(r.get("solver", "")) in ("ct2", "ctts")
    ]
    buckets: dict[tuple[str, str, str, str, str], list[Mapping[str, object]]] = {}
    for r in rows:
        sa = r.get("sa_settings")
        budget = str(sa.get("budget", "1x")) if is_obj_dict(sa) else "1x"
        cell = str(r.get("cell") or r.get("regime", ""))
        solver = str(r.get("solver", ""))
        arm = str(r.get("arm", ""))
        setting = _sa_setting_label(solver, sa, arm)
        ref = str(r.get("reference") or r.get("reference_tag", ""))
        buckets.setdefault((cell, solver, setting, ref, budget), []).append(r)
    out: list[dict[str, object]] = []
    for (cell, solver, setting, ref, budget), recs in sorted(buckets.items()):
        pairs = [_sa_primary_metric(r) for r in recs]
        metric_kind = pairs[0][1] if pairs else "exact_all"
        primary_vals = [p[0] for p in pairs]
        out.append(
            {
                "cell": cell,
                "solver": solver,
                "setting": setting,
                "arm": str(recs[0].get("arm", "")),
                "budget": budget,
                "reference": ref,
                "metric_kind": metric_kind,
                "primary_accuracy": summarize_series(primary_vals),
                "exact_nonnull": summarize_series(
                    [_as_float(r.get("exact_nonnull")) for r in recs]
                ),
                "ceiling_realized": summarize_series([_sa_ceiling_val(r) for r in recs]),
                "wall_seconds": summarize_series([_as_float(r.get("wall_seconds")) for r in recs]),
            }
        )
    return out


_EFF_ARM_ORDER: Final[tuple[str, ...]] = (
    "eff_full",
    "eff_no_escape",
    "eff_pr1_inner5",
    "eff_fixed_oracle_L",
)


def _conv_metric(rec: Mapping[str, object], key: str) -> float | None:
    top = _as_float(rec.get(key))
    if top is not None:
        return top
    conv = rec.get("convergence")
    return _as_float(conv.get(key)) if is_obj_dict(conv) else None


def _conv_status_pct(rec: Mapping[str, object], key: str) -> float | None:
    conv = rec.get("convergence")
    if not is_obj_dict(conv):
        return None
    total = _as_int(conv.get("total_starts"))
    cnt = _as_int(conv.get(key))
    if total is None or total <= 0 or cnt is None:
        return None
    return 100.0 * float(cnt) / float(total)


def _conv_str(rec: Mapping[str, object], key: str) -> str | None:
    conv = rec.get("convergence")
    if not is_obj_dict(conv):
        return None
    val = conv.get(key)
    return None if val is None else str(val)


def _conv_int(rec: Mapping[str, object], key: str) -> int | None:
    conv = rec.get("convergence")
    if not is_obj_dict(conv):
        return None
    return _as_int(conv.get(key))


def _forward_passes_val(rec: Mapping[str, object]) -> float | None:
    tot = _conv_metric(rec, "total_forward_passes")
    if tot is not None:
        return tot
    es = _conv_metric(rec, "e_steps")
    sp = _conv_metric(rec, "scalar_probes")
    if es is None or sp is None:
        return None
    return es + sp


def _summarize_eff_arm(arm: str, recs: Sequence[Mapping[str, object]]) -> dict[str, object]:
    waves = sorted(
        {
            w
            for r in recs
            if (w := _conv_int(r, "effective_wave_size") or _as_int(r.get("wave_size")))
            is not None
        }
    )
    sel_statuses = [
        st
        for r in recs
        if (st := _conv_str(r, "selected_start_status") or _conv_str(r, "best_start_status"))
        is not None
    ]
    return {
        "arm": arm,
        "n_runs": len(recs),
        "starts": _as_int(recs[0].get("starts")),
        "keys": sorted(k for r in recs if (k := _as_int(r.get("key_seed"))) is not None),
        "effective_wave_sizes": waves,
        "selected_start_statuses": sel_statuses,
        "wall_seconds": summarize_series([_as_float(r.get("wall_seconds")) for r in recs]),
        "fit_wall_seconds": summarize_series([_as_float(r.get("fit_wall_seconds")) for r in recs]),
        "total_forward_passes": summarize_series([_forward_passes_val(r) for r in recs]),
        "e_steps": summarize_series([_conv_metric(r, "e_steps") for r in recs]),
        "scalar_probes": summarize_series([_conv_metric(r, "scalar_probes") for r in recs]),
        "median_updates": summarize_series([_conv_metric(r, "median_updates") for r in recs]),
        "total_updates": summarize_series([_conv_metric(r, "total_updates") for r in recs]),
        "pct_stationary": summarize_series(
            [_conv_status_pct(r, "stationary_starts") for r in recs]
        ),
        "pct_capped": summarize_series([_conv_status_pct(r, "capped_starts") for r in recs]),
        "pct_flat_at_cap": summarize_series(
            [_conv_status_pct(r, "capped_flat_starts") for r in recs]
        ),
        "capped_median_kkt_gap": summarize_series(
            [_conv_metric(r, "capped_median_kkt_gap") for r in recs]
        ),
        "capped_max_kkt_gap": summarize_series(
            [_conv_metric(r, "capped_max_kkt_gap") for r in recs]
        ),
        "zero_face_escapes": summarize_series(
            [_conv_metric(r, "total_zero_face_escapes") for r in recs]
        ),
        "zero_face_escapes_per_start": summarize_series(
            [_conv_metric(r, "mean_zero_face_escapes") for r in recs]
        ),
        "exact_occ": summarize_series([_exact_val(r) for r in recs]),
    }


def build_efficiency_table_series(
    records: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Build Table E4 Panel 1 solver efficiency and convergence rows across ``eff_*`` arms.

    Canonical ``p_grid_b4_em_k101..k103`` records tagged with ``E4_Eff`` (or legacy
    ``AppC_Eff``) supply the ``eff_full`` baseline row without duplicate runs.

    Examples:
        >>> build_efficiency_table_series([])
        []
    """
    buckets: dict[str, list[Mapping[str, object]]] = {}
    for r in records:
        arm = str(r.get("arm", ""))
        if not (_has_any_tag(r, "tables", ("E4_Eff", "AppC_Eff")) or arm.startswith("eff_")):
            continue
        canon_arm = "eff_full" if arm == "joint_em" else arm
        buckets.setdefault(canon_arm, []).append(r)
    ordered_arms = [a for a in _EFF_ARM_ORDER if a in buckets] + sorted(
        a for a in buckets if a not in _EFF_ARM_ORDER
    )
    return [_summarize_eff_arm(arm, buckets[arm]) for arm in ordered_arms]


def build_efficiency_convergence_runs(
    records: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Return one per-run convergence statistics row for each Table E4 Panel 1 fit.

    Examples:
        >>> build_efficiency_convergence_runs([])
        []
    """
    out: list[dict[str, object]] = []
    for r in sorted(records, key=lambda x: str(x.get("run_id", ""))):
        arm = str(r.get("arm", ""))
        if not (_has_any_tag(r, "tables", ("E4_Eff", "AppC_Eff")) or arm.startswith("eff_")):
            continue
        canon_arm = "eff_full" if arm == "joint_em" else arm
        fp_val = _forward_passes_val(r)
        out.append(
            {
                "run_id": str(r.get("run_id", "")),
                "arm": canon_arm,
                "key_seed": _as_int(r.get("key_seed")),
                "starts": _as_int(r.get("starts")),
                "effective_wave_size": (
                    _conv_int(r, "effective_wave_size") or _as_int(r.get("wave_size"))
                ),
                "fit_wall_seconds": round_opt(_as_float(r.get("fit_wall_seconds")), 2),
                "median_updates": round_opt(_conv_metric(r, "median_updates"), 1),
                "total_updates": _conv_int(r, "total_updates"),
                "total_forward_passes": None if fp_val is None else round(fp_val),
                "pct_stationary": round_opt(_conv_status_pct(r, "stationary_starts"), 1),
                "pct_flat_at_cap": round_opt(_conv_status_pct(r, "capped_flat_starts"), 1),
                "pct_capped": round_opt(_conv_status_pct(r, "capped_starts"), 1),
                "capped_median_kkt_gap": _conv_metric(r, "capped_median_kkt_gap"),
                "capped_max_kkt_gap": _conv_metric(r, "capped_max_kkt_gap"),
                "selected_start_status": (
                    _conv_str(r, "selected_start_status") or _conv_str(r, "best_start_status")
                ),
                "exact_occ": round_opt(_exact_val(r), 4),
            }
        )
    return out


_SENS_TO_CANONICAL: Final[Mapping[str, str]] = {
    "p_sens_b4_k101_1k": "p_grid_b4_em_k101",
    "p_sens_g122_k201_1k": "p_germanc_g122_em_k201",
    "p_sens_ceva_1k": "p_histb_ceva_em",
    "p_sens_cosimo_1k": "p_histc_cosimo_1538_intact",
}


def _prefix_curve_entry(
    rec: Mapping[str, object], budget_k: int
) -> Mapping[str, object] | None:
    pr = rec.get("prefix_replay")
    curve_key = "prefix_train_curve" if "selection_rule" in rec else "prefix_val_curve"
    pv = pr.get(curve_key) if is_obj_dict(pr) else rec.get(curve_key)
    if not is_obj_list(pv) and curve_key != "prefix_val_curve":
        pv = pr.get("prefix_val_curve") if is_obj_dict(pr) else rec.get("prefix_val_curve")
    if not is_obj_list(pv):
        return None
    for item in pv:
        if is_obj_dict(item) and _as_int(item.get("budget_k")) == budget_k:
            return item
    return None


def _prefix_curve_metric(
    rec: Mapping[str, object], budget_k: int, *, metric_kind: str = "exact_occ"
) -> float | None:
    entry = _prefix_curve_entry(rec, budget_k)
    if entry is None:
        return None
    if metric_kind == "val_bits_per_position":
        vbpp = _as_float(entry.get("val_bits_per_position"))
        if vbpp is not None:
            return vbpp
        vsc = _as_float(entry.get("val_score"))
        vpos = _as_int(rec.get("val_scored_positions"))
        if vsc is not None and vpos is not None and vpos > 0:
            return vsc / (float(vpos) * math.log(2.0))
        return None
    primary = _as_float(entry.get("primary_score"))
    return primary if primary is not None else _as_float(entry.get("metric"))


def _prefix_curve_cons(rec: Mapping[str, object], budget_k: int) -> int | None:
    entry = _prefix_curve_entry(rec, budget_k)
    return None if entry is None else _as_int(entry.get("cons_nonempty"))


def _sens_primary_metric(rec: Mapping[str, object]) -> tuple[float | None, str]:
    occ = _exact_val(rec)
    if occ is not None:
        return occ, "exact_occ"
    kt = _as_float(rec.get("key_type_orth"))
    if kt is not None:
        return kt, "key_type_orth"
    return _as_float(rec.get("val_bits_per_position")), "val_bits_per_position"


def build_budget_sensitivity_table(
    records: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Build Table E4 Panel 2 budget sensitivity rows paired with canonical 250x500 fits.

    Examples:
        >>> build_budget_sensitivity_table([])
        []
    """
    by_rid = {str(r.get("run_id", "")): r for r in records}
    out: list[dict[str, object]] = []
    for r in sorted(records, key=lambda x: str(x.get("run_id", ""))):
        if not (
            _has_any_tag(r, "tables", ("E4_Sens", "AppC_Sens"))
            or r.get("group") == "budget-sensitivity"
        ):
            continue
        rid = str(r.get("run_id", ""))
        canon_rid = _SENS_TO_CANONICAL.get(rid)
        canon = None if canon_rid is None else by_rid.get(canon_rid)
        full_val, metric_kind = _sens_primary_metric(r)
        canon_val = None if canon is None else _sens_primary_metric(canon)[0]
        out.append(
            {
                "run_id": rid,
                "canonical_run_id": canon_rid,
                "cell": str(r.get("cell") or r.get("regime", "")),
                "metric_kind": metric_kind,
                "canonical_starts": None if canon is None else _as_int(canon.get("starts")),
                "canonical_max_updates": (
                    None if canon is None else _as_int(canon.get("max_updates"))
                ),
                "canonical_primary_metric": round_opt(canon_val, 4),
                "canonical_val_bpp": (
                    None
                    if canon is None
                    else round_opt(_as_float(canon.get("val_bits_per_position")), 5)
                ),
                "canonical_cons_nonempty": (
                    None if canon is None else _as_int(canon.get("cons_nonempty"))
                ),
                "starts": _as_int(r.get("starts")),
                "max_updates": _as_int(r.get("max_updates")),
                "subset_250_at_1k_metric": round_opt(
                    _prefix_curve_metric(r, 250, metric_kind=metric_kind),
                    5 if metric_kind == "val_bits_per_position" else 4,
                ),
                "subset_250_at_1k_cons_nonempty": _prefix_curve_cons(r, 250),
                "prefix_250_metric": round_opt(
                    _prefix_curve_metric(r, 250, metric_kind=metric_kind),
                    5 if metric_kind == "val_bits_per_position" else 4,
                ),
                "prefix_1000_metric": round_opt(
                    _prefix_curve_metric(r, 1_000, metric_kind=metric_kind),
                    5 if metric_kind == "val_bits_per_position" else 4,
                ),
                "full_primary_metric": round_opt(full_val, 4),
                "exact_occ": round_opt(_exact_val(r), 4),
                "key_type_orth": round_opt(_as_float(r.get("key_type_orth")), 4),
                "val_bits_per_position": round_opt(_as_float(r.get("val_bits_per_position")), 5),
                "cons_nonempty": _as_int(r.get("cons_nonempty")),
                "fit_wall_seconds": round_opt(_as_float(r.get("fit_wall_seconds")), 2),
                "median_updates": round_opt(_conv_metric(r, "median_updates"), 1),
                "pct_stationary": round_opt(_conv_status_pct(r, "stationary_starts"), 1),
                "pct_capped": round_opt(_conv_status_pct(r, "capped_starts"), 1),
                "pct_flat_at_cap": round_opt(_conv_status_pct(r, "capped_flat_starts"), 1),
                "selected_start_status": _conv_str(r, "selected_start_status")
                or _conv_str(r, "best_start_status"),
            }
        )
    return out


# === Figure series builders ===

_FIG4_REF_ARMS: Final[frozenset[str]] = frozenset(
    {"joint_em", "grade_b", "eff_full", "full_mdl_ref"}
)


def _is_fig4_record(r: Mapping[str, object]) -> bool:
    if _has_tag(r, "figures", "Fig4"):
        return True
    if "figures" in r:
        return False
    arm = str(r.get("arm", ""))
    return r.get("group") == "ablation" and not arm.startswith("eff_")


def _fig4_primary_metric(r: Mapping[str, object]) -> float | None:
    occ = _exact_val(r)
    return occ if occ is not None else _as_float(r.get("key_type_orth"))


def _fig4_role(r: Mapping[str, object]) -> str:
    arm = str(r.get("arm", ""))
    if arm in _FIG4_REF_ARMS:
        return "ablation_reference"
    return "ablation_arm"


def _build_fig4_ref_map(
    rows: Sequence[Mapping[str, object]],
) -> dict[tuple[str, int | None, int | None], Mapping[str, object]]:
    refs: dict[tuple[str, int | None, int | None], Mapping[str, object]] = {}
    for r in rows:
        if _fig4_role(r) != "ablation_reference":
            continue
        cell = str(r.get("cell") or r.get("regime", ""))
        refs[(cell, _as_int(r.get("key_seed")), _as_int(r.get("starts")))] = r
    return refs


def build_fig4_series(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Figure 4 ablation bars (matched-budget references only) and offline replay curves.

    Examples:
        >>> build_fig4_series([])
        []
    """
    fig4_rows = [
        r for r in sorted(records, key=lambda x: str(x.get("run_id", ""))) if _is_fig4_record(r)
    ]
    refs_by_key = _build_fig4_ref_map(fig4_rows)
    out: list[dict[str, object]] = []
    for r in fig4_rows:
        pr = r.get("prefix_replay")
        is_acc = is_obj_dict(pr) and pr.get("replay_val_metric") == "primary_accuracy"
        replay_pts = pr.get("replay_val") if (is_acc and is_obj_dict(pr)) else None
        replay_tr = pr.get("replay_train") if (is_acc and is_obj_dict(pr)) else None
        cell = str(r.get("cell") or r.get("regime", ""))
        ks = _as_int(r.get("key_seed"))
        starts = _as_int(r.get("starts"))
        role = _fig4_role(r)
        primary = _fig4_primary_metric(r)
        ref = refs_by_key.get((cell, ks, starts))
        ref_primary = None if ref is None else _fig4_primary_metric(ref)
        delta = (
            None
            if (primary is None or ref_primary is None)
            else (0.0 if role == "ablation_reference" else primary - ref_primary)
        )
        btg_raw = pr.get("best_train_graded") if is_obj_dict(pr) else None
        btg = btg_raw if is_obj_dict(btg_raw) else {}
        bt_primary = _as_float(btg.get("exact_occ"))
        if bt_primary is None:
            bt_primary = _as_float(btg.get("key_type_orth"))
        out.append(
            {
                "run_id": str(r.get("run_id", "")),
                "role": role,
                "cell": cell,
                "arm": str(r.get("arm", "")),
                "key_seed": ks,
                "starts": starts,
                "exact_occ": round_opt(_exact_val(r), 4),
                "key_type_orth": round_opt(_as_float(r.get("key_type_orth")), 4),
                "primary_metric": round_opt(primary, 4),
                "best_train_primary": round_opt(bt_primary, 4),
                "best_train_graded": btg,
                "reference_run_id": None if ref is None else str(ref.get("run_id", "")),
                "reference_starts": None if ref is None else _as_int(ref.get("starts")),
                "reference_primary": round_opt(ref_primary, 4),
                "delta_vs_ref": round_opt(delta, 4),
                "replay_val_metric": "primary_accuracy" if is_acc else None,
                "replay_sampling_mode": (
                    pr.get("replay_sampling_mode") if is_obj_dict(pr) else None
                ),
                "replay_pool_size": (
                    _as_int(pr.get("replay_pool_size")) if is_obj_dict(pr) else None
                ),
                "replay_val": replay_pts if is_obj_list(replay_pts) else [],
                "replay_train": replay_tr if is_obj_list(replay_tr) else [],
            }
        )
    return out


def _fig5a_rows_from_scatter(r: Mapping[str, object]) -> list[dict[str, object]]:
    sc = r.get("scatter")
    if not is_obj_dict(sc):
        return []
    pts = sc.get("points")
    if not is_obj_list(pts):
        return []
    return [
        {
            "kind": "scatter_start",
            "run_id": str(r.get("run_id", "")),
            "lm_order": _as_int(r.get("lm_order")),
            "key_seed": _as_int(r.get("key_seed")),
            "mean_length_policy": str(r.get("mean_length_policy", "")),
            "start_index": _as_int(pt.get("start_index")),
            "status": str(pt.get("status", "")),
            "fit_status": str(pt.get("status", "")),
            "profile_status": str(pt.get("profile_status", "")),
            "x_bits_per_glyph": _as_float(pt.get("x_bits_per_glyph")),
            "delta_bits_per_glyph": _as_float(pt.get("x_bits_per_glyph")),
            "test_exact_occ": _as_float(pt.get("test_exact_occ")),
            "is_best_start": bool(pt.get("is_best_start")),
        }
        for pt in pts
        if is_obj_dict(pt)
    ]


def _fig5a_rows_from_diag(r: Mapping[str, object]) -> list[dict[str, object]]:
    pts_d = r.get("points")
    if not is_obj_list(pts_d):
        return []
    return [
        {
            "kind": "known_key_diag",
            "run_id": str(r.get("run_id", "")),
            "lm_order": _as_int(r.get("lm_order")),
            "key_seed": _as_int(r.get("key_seed")),
            "mean_length_mode": str(r.get("mean_length_mode", "")),
            "mean_length_policy": str(r.get("mean_length_policy", "")),
            "label": str(pt.get("label", "")),
            "status": str(pt.get("status") or pt.get("fit_status", "")),
            "fit_status": str(pt.get("fit_status") or pt.get("status", "")),
            "profile_status": str(pt.get("profile_status", "")),
            "profiled_train_obj": _as_float(pt.get("profiled_train_obj")),
            "x_bits_per_glyph": _as_float(pt.get("x_bits_per_glyph")),
            "delta_bits_per_glyph": _as_float(
                pt.get("delta_bits_per_glyph")
                if pt.get("delta_bits_per_glyph") is not None
                else pt.get("x_bits_per_glyph")
            ),
            "test_exact_occ": _as_float(pt.get("test_exact_occ")),
            "realized_mean_length": _as_float(pt.get("realized_mean_length")),
        }
        for pt in pts_d
        if is_obj_dict(pt)
    ]


def build_fig5a_series(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Figure 5a 100-start scatter points + known-key EM diagnostic endpoints.

    Examples:
        >>> build_fig5a_series([])
        []
    """
    out: list[dict[str, object]] = []
    for r in sorted(records, key=lambda x: str(x.get("run_id", ""))):
        if not (_has_tag(r, "figures", "Fig5a") or r.get("group") == "search-diagnostic"):
            continue
        out.extend(_fig5a_rows_from_scatter(r))
        out.extend(_fig5a_rows_from_diag(r))
    return out


def build_fig5b_series(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Figure 5b operating-limit grid points.

    Examples:
        >>> build_fig5b_series([])
        []
    """
    out: list[dict[str, object]] = []
    for r in sorted(records, key=lambda x: str(x.get("run_id", ""))):
        if not (_has_tag(r, "figures", "Fig5b") or r.get("group") == "operating-limit"):
            continue
        fit_st = _conv_str(r, "selected_start_status") or _conv_str(r, "best_start_status")
        raw_shuf = r.get("shuffled")
        is_shuf_hint = str(r.get("arm", "")) == "shuf" or "_shuf_" in str(r.get("run_id", ""))
        shuf_val: bool | None = (
            raw_shuf if isinstance(raw_shuf, bool) else (True if is_shuf_hint else None)
        )
        out.append(
            {
                "run_id": str(r.get("run_id", "")),
                "key_seed": _as_int(r.get("key_seed")),
                "boundaries": str(r.get("boundaries", "")),
                "homophony": _as_int(r.get("homophony")),
                "target_nv": _as_float(r.get("target_nv")),
                "realized_nv": _as_float(r.get("realized_nv")),
                "shuffled": shuf_val,
                "pair_id": None if r.get("pair_id") is None else str(r.get("pair_id")),
                "fit_status": fit_st,
                "profile_status": (
                    None if r.get("profile_status") is None else str(r.get("profile_status"))
                ),
                "exact_occ": round_opt(_exact_val(r), 4),
                "cer": round_opt(_as_float(r.get("cer")), 4),
                "val_bits_per_position": round_opt(_as_float(r.get("val_bits_per_position")), 5),
                "cons_nonempty": _as_int(r.get("cons_nonempty")),
            }
        )
    return out


def build_fig_e1_series(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Build Figure E1 noise-robustness series across 0/15/30/50% corruption rates.

    Examples:
        >>> build_fig_e1_series([])
        []
    """
    rows = [
        r
        for r in records
        if r.get("group") == "noise"
        or (
            r.get("group") in ("lampeter-grid", None)
            and _has_any_tag(r, "figures", ("FigE1", "FigE2"))
            and r.get("replicate") is None
            and str(r.get("cell", "")) in ("A1", "B4", "B3")
        )
    ]
    buckets: dict[tuple[str, str, int], list[Mapping[str, object]]] = {}
    for r in rows:
        cell = str(r.get("cell", ""))
        solver = str(r.get("solver", "joint-em"))
        rate = _as_int(r.get("noise_rate_pct")) or 0
        if cell not in ("A1", "B4", "B3"):
            continue
        buckets.setdefault((cell, solver, rate), []).append(r)
    out: list[dict[str, object]] = []
    for (cell, solver, rate), recs in sorted(buckets.items()):
        occ = summarize_series([_exact_val(r) for r in recs])
        intact = summarize_series([_as_float(r.get("exact_intact_occ")) for r in recs])
        ceil = summarize_series([_as_float(r.get("ceiling_realized")) for r in recs])
        key_type = summarize_series([_as_float(r.get("key_type_acc")) for r in recs])
        key_tok = summarize_series([_as_float(r.get("key_tok_acc")) for r in recs])
        cons_p = summarize_series([_as_float(r.get("cons_nonempty_prec")) for r in recs])
        out.append(
            {
                "cell": cell,
                "solver": solver,
                "noise_rate_pct": rate,
                "n_keys": occ["n"],
                "exact_original_mean": occ["mean"],
                "exact_original_min": occ["min"],
                "exact_original_max": occ["max"],
                "exact_intact_mean": intact["mean"],
                "ceiling_realized_mean": ceil["mean"],
                "key_type_acc_mean": key_type["mean"],
                "key_tok_acc_mean": key_tok["mean"],
                "cons_nonempty_prec_mean": cons_p["mean"],
            }
        )
    return out


# Backwards-compatible alias for legacy callers importing build_fig_e2_series for noise.
build_fig_e2_series = build_fig_e1_series


def find_ceiling_violations(records: Sequence[Mapping[str, object]]) -> list[str]:
    """Return any controlled or historical job violating its representability ceiling.

    Examples:
        >>> find_ceiling_violations([])
        []
    """
    bad: list[str] = []
    for r in records:
        bad.extend(record_ceiling_violations(r))
    return bad


_L7_LADDER_CELLS: Final[tuple[str, ...]] = (
    "L7_n15",
    "L7_n30",
    "L7_n45",
    "L7_n45_e850",
    "L7_n45_e425",
)


_L7_LADDER_PRIMARY_ARMS: Final[frozenset[str]] = frozenset(
    ("joint_em", "sp_unigram_mdl", "ct2_nulls_on", "ctts_p7")
)


def build_fig_e1a_ladder_series(
    records: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Build Figure E1(a) Lampeter 7 degradation ladder series (4 primary methods x 5 settings).

    Examples:
        >>> build_fig_e1a_ladder_series([])
        []
    """
    rows = [
        r
        for r in records
        if str(r.get("cell", "")) in _L7_LADDER_CELLS
        and r.get("replicate") is None
        and _has_any_tag(r, "figures", ("FigE1", "FE1"))
        and str(r.get("arm", "")) in _L7_LADDER_PRIMARY_ARMS
    ]
    order = {c: i for i, c in enumerate(_L7_LADDER_CELLS)}
    buckets = _bucket_grade_a_rows(rows)
    return sorted(
        buckets,
        key=lambda b: (
            order.get(str(b.get("cell", "")), 99),
            str(b.get("solver", "")),
            str(b.get("arm", "")),
        ),
    )


def build_paper_numbers(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """Aggregate all saved job JSON records into the canonical ``paper_numbers.json`` tree.

    Examples:
        >>> out = build_paper_numbers([])
        >>> sorted(out.keys())
        ['ceiling_violations', 'figures', 'job_count', 'tables']
    """
    t2_a = build_table_t1(records)
    t2_b = build_table_t2(records)
    t3 = build_table_t3(records)
    e1 = build_table_e1(records)
    e2_neg = build_table_e2(records)
    e2_all = build_table_e2_archival(records)
    e3_sa = build_table_e6(records)
    e4_eff = build_efficiency_table_series(records)
    e4_eff_runs = build_efficiency_convergence_runs(records)
    e4_sens = build_budget_sensitivity_table(records)
    fig_e1_noise = build_fig_e1_series(records)
    fig_e1a_ladder = build_fig_e1a_ladder_series(records)
    return {
        "job_count": len(records),
        "ceiling_violations": find_ceiling_violations(records),
        "tables": {
            "A2": build_table_d2(records),
            "T2_A": t2_a,
            "T2_B": t2_b,
            "T3": t3,
            "E1": e1,
            "E2": e2_all,
            "E2_Stress": e2_neg,
            "E3": e3_sa,
            "E4_Eff": e4_eff,
            "E4_Eff_Runs": e4_eff_runs,
            "E4_Sens": e4_sens,
        },
        "figures": {
            "Fig4": build_fig4_series(records),
            "Fig5a": build_fig5a_series(records),
            "Fig5b": build_fig5b_series(records),
            "FigE1": fig_e1_noise,
            "FigE1_Ladder": fig_e1a_ladder,
            "FigE2": t3,
        },
    }
