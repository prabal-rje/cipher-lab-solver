"""Declarative 16-group replication plan, selective filters, overrides, and cost estimator.

Defines the canonical ``paper`` and fast ``verify`` experiment plans without duplicate runs:
each shared fit has one ``run_id`` and lists every table and figure that consumes it.
Canonical selection uses ``--group``; manuscript ``--table`` and ``--figure`` aliases live
in one compact declarative mapping so future manuscript renumbering is a 5-line edit.

File map:
- Group catalog & declarative table/figure aliases: ``ALL_GROUPS``, ``TABLE_ALIASES``,
  ``FIGURE_ALIASES``.
- Plan builders: ``build_paper_plan("paper" | "verify")``.
- Selection & overrides: ``SelectionCriteria``, ``select_jobs``, ``apply_overrides``.
- Cost estimation: ``PlanEstimate``, ``estimate_plan``.
"""

from __future__ import annotations

import fnmatch
import json
import math
from collections.abc import Mapping, Sequence
from typing import Final, Literal

from attrs import define
from attrs import evolve as replace

from .suite import (
    DIAG_SEARCH_SEED,
    DIAGNOSTIC_STARTS,
    Ct2Settings,
    CttsSettings,
    ReproPlan,
    RunJobSpec,
    SolverId,
    build_section6_ablation_manifest,
)

# === Group catalog and declarative table/figure aliases ===

ALL_GROUPS: Final[tuple[str, ...]] = (
    "lampeter-grid",
    "lampeter-baselines",
    "hard-controls",
    "germanc",
    "noise",
    "historical-b",
    "archival-kp1",
    "classic-kp",
    "historical-c",
    "shuffle-anchors",
    "negative-controls",
    "sa-sensitivity",
    "ablation",
    "budget-sensitivity",
    "search-diagnostic",
    "operating-limit",
)

OPTIONAL_GROUPS: Final[tuple[str, ...]] = ("lampeter6-refcap",)

GROUP_DESCRIPTIONS: Final[Mapping[str, str]] = {
    "lampeter-grid": "Lampeter 1/3/3b/1b/4b/4/5 across Joint EM, MDL Unigram->EM, CT2, 3x300s CTTS",
    "lampeter-baselines": "Lampeter 4/5 width-4 BPE, true-boundary EM, and CPU known-key oracle",
    "hard-controls": (
        "Lampeter 6 (Kc=8,Kp=4) and Lampeter 7 (Kc=8,Kp=8) hard decimal controls, "
        "degradation ladders, and key-400 dev pilot"
    ),
    "germanc": "GerManC 1 (48) and 2 (122) across Joint EM, CrypTool 2, and 3x300s CTTS",
    "noise": "Balanced sub/del/ins ciphertext noise sweeps on Lampeter 1 & 5 (15%, 30%, 50%)",
    "historical-b": (
        "12 Grade-B records (6 hidden archival, 3 classic, 3 given archival) "
        "across Joint EM, MDL Unigram->EM, CT2 (incl. Borg fix & CTTS-cap), 3x300s CTTS"
    ),
    "archival-kp1": "Sforza (R5488, R5579) and Bazin matched K_p=1 archival contrasts (Table E2)",
    "classic-kp": "Zodiac-408, Copiale, and Borg general K_p=4 contrasts (Table E2 Panel 3)",
    "historical-c": "Cosimo I, Sforza-1492, Branicki-Potocki intact + 19 individual shuffles",
    "shuffle-anchors": "3 calibration anchors (Lampeter small, Ceva French, Goertz) + 19 shuffles",
    "negative-controls": "Ceva Venetian/French/1k(6g,2g), Biglia, and Goertz R4350",
    "sa-sensitivity": "Table E3 external SA settings (dist/nulls/profile/ref) and 1x/5x budgets",
    "ablation": "Section 6.1 unconfounded ablations (Fig 4) + Table E4 Panel 1 efficiency suite",
    "budget-sensitivity": "Four 1,000-start x 1,000-update budget checks (Table E4 Panel 2)",
    "search-diagnostic": "Section 6.2 known-key EM diagnostics + Fig 5a 100-start scatter",
    "operating-limit": "Section 6.3 N/V x homophony operating-limit grid (Figure 5b)",
}

# Canonical manuscript display keys (with legacy crosswalk aliases).
TABLE_ALIASES: Final[Mapping[str, str]] = {
    "t2_a": "T2_A",
    "t2-a": "T2_A",
    "table2-a": "T2_A",
    "grade-a": "T2_A",
    "t1": "T2_A",
    "table1": "T2_A",
    "t2_b": "T2_B",
    "t2-b": "T2_B",
    "table2-b": "T2_B",
    "t2": "T2_B",
    "table2": "T2_B",
    "historical-b": "T2_B",
    "grade-b": "T2_B",
    "t3": "T3",
    "table3": "T3",
    "grade-c": "T3",
    "a2": "A2",
    "table-a2": "A2",
    "d2": "A2",
    "table-d2": "A2",
    "corpora": "A2",
    "e1": "E1",
    "table-e1": "E1",
    "controlled-ablation": "E1",
    "grade-a-expanded": "E1",
    "ceilings": "E1",
    "e5": "E1",
    "table-e5": "E1",
    "e2": "E2",
    "table-e2": "E2",
    "grade-b-expanded": "E2",
    "negative-controls": "E2",
    "e3": "E3",
    "table-e3": "E3",
    "sa-sensitivity": "E3",
    "e6": "E3",
    "table-e6": "E3",
    "e4": "E4_Eff",
    "table-e4": "E4_Eff",
    "e4-eff": "E4_Eff",
    "e4_eff": "E4_Eff",
    "efficiency": "E4_Eff",
    "appc-eff": "E4_Eff",
    "appc_eff": "E4_Eff",
    "table-appc-eff": "E4_Eff",
    "e4-sens": "E4_Sens",
    "e4_sens": "E4_Sens",
    "budget-sensitivity": "E4_Sens",
    "appc-sens": "E4_Sens",
    "appc_sens": "E4_Sens",
}

FIGURE_ALIASES: Final[Mapping[str, str]] = {
    "fig4": "Fig4",
    "figure4": "Fig4",
    "ablation": "Fig4",
    "fig5a": "Fig5a",
    "figure5a": "Fig5a",
    "search-vs-model": "Fig5a",
    "fig5b": "Fig5b",
    "figure5b": "Fig5b",
    "operating-limit": "Fig5b",
    "fige1": "FigE1",
    "figure-e1": "FigE1",
    "noise-robustness": "FigE1",
    "fige2": "FigE2",
    "figure-e2": "FigE2",
    "shuffle-null": "FigE2",
}

PAPER_HEADLINE_STARTS: Final[int] = 250
PAPER_MAX_UPDATES: Final[int] = 500
PAPER_DIAG_MAX_UPDATES: Final[int] = 1_000
PAPER_SENSITIVITY_STARTS: Final[int] = 1_000
_LAMPETER_FULL: Final[tuple[int, int, int]] = (1700, 425, 850)
_LAMPETER_MINI: Final[tuple[int, int, int]] = (340, 85, 170)
_GERMANC_FULL: Final[tuple[int, int, int]] = (790, 200, 400)
_GERMANC_MINI: Final[tuple[int, int, int]] = (240, 60, 120)
_REF_CAP_100K: Final[int] = 100_000
_NOISE_FULL: Final[tuple[int, ...]] = (15, 30, 50)
_NOISE_MINI: Final[tuple[int, ...]] = (15, 50)
# Modal published H100 ($0.001192/s) + 4 vCPU + 16 GiB RAM conservative all-in rate (~$4.61/hr).
_H100_USD_PER_SEC: Final[float] = 0.00128
_CPU4_USD_PER_SEC: Final[float] = 0.00062


@define(frozen=True, slots=True)
class _ScaleConfig:
    profile: Literal["paper", "verify"]
    headline_starts: int
    diagnostic_starts: int
    max_updates: int
    diag_max_updates: int
    wave_size: int
    lampeter_events: tuple[int, int, int]
    germanc_events: tuple[int, int, int]
    lamp_keys: tuple[int, ...]
    germanc_keys: tuple[int, ...]
    noise_rates: tuple[int, ...]
    n_shuffles: int
    ct2_steps_1x: int
    ct2_restarts_1x: int
    ct2_steps_5x: int
    ctts_sec_1x: int
    ctts_sec_5x: int
    scatter_starts: int


def _scale_for(profile: Literal["paper", "verify"]) -> _ScaleConfig:
    if profile == "paper":
        return _ScaleConfig(
            profile="paper",
            headline_starts=PAPER_HEADLINE_STARTS,
            diagnostic_starts=DIAGNOSTIC_STARTS,
            max_updates=PAPER_MAX_UPDATES,
            diag_max_updates=PAPER_DIAG_MAX_UPDATES,
            wave_size=1_000,
            lampeter_events=_LAMPETER_FULL,
            germanc_events=_GERMANC_FULL,
            lamp_keys=(101, 102, 103, 104, 105, 106),
            germanc_keys=(201, 202, 203),
            noise_rates=_NOISE_FULL,
            n_shuffles=19,
            ct2_steps_1x=500_000,
            ct2_restarts_1x=100,
            ct2_steps_5x=2_500_000,
            ctts_sec_1x=60,
            ctts_sec_5x=300,
            scatter_starts=100,
        )
    return _ScaleConfig(
        profile="verify",
        headline_starts=16,
        diagnostic_starts=8,
        max_updates=16,
        diag_max_updates=16,
        wave_size=16,
        lampeter_events=_LAMPETER_MINI,
        germanc_events=_GERMANC_MINI,
        lamp_keys=(101,),
        germanc_keys=(201,),
        noise_rates=_NOISE_MINI,
        n_shuffles=2,
        ct2_steps_1x=5_000,
        ct2_restarts_1x=4,
        ct2_steps_5x=25_000,
        ctts_sec_1x=2,
        ctts_sec_5x=10,
        scatter_starts=16,
    )


# === Group job builders ===


def _ct2_cfg(
    sc: _ScaleConfig,
    *,
    budget: Literal["1x", "5x"] = "1x",
    key_dist: Literal["language", "uniform"] = "uniform",
    homophonicity: int = 2,
    use_nulls: bool = False,
    null_max: int = 2,
) -> Ct2Settings:
    steps = sc.ct2_steps_1x if budget == "1x" else sc.ct2_steps_5x
    return Ct2Settings(
        ngram_order=5,
        steps=steps,
        restarts=sc.ct2_restarts_1x,
        start_temp=15_000.0,
        key_dist=key_dist,
        homophonicity=homophonicity,
        use_nulls=use_nulls,
        null_max=null_max,
        threads=4,
        budget=budget,
    )


def _ctts_cfg(
    sc: _ScaleConfig,
    *,
    budget: Literal["1x", "5x"] = "1x",
    max_homophones: int = 7,
) -> CttsSettings:
    sec = sc.ctts_sec_1x if budget == "1x" else sc.ctts_sec_5x
    return CttsSettings(
        ngram_order=5,
        max_homophones=max_homophones,
        seconds=sec,
        threads=4,
        budget=budget,
        runs=1,
    )


def _ctts_primary_cfg(
    sc: _ScaleConfig,
    *,
    max_homophones: int = 7,
) -> CttsSettings:
    if sc.profile == "verify":
        return CttsSettings(
            ngram_order=5,
            max_homophones=max_homophones,
            seconds=sc.ctts_sec_1x,
            threads=2,
            budget="3x5x",
            runs=2,
        )
    return CttsSettings(
        ngram_order=5,
        max_homophones=max_homophones,
        seconds=sc.ctts_sec_5x,
        threads=3,
        budget="3x5x",
        runs=3,
    )


@define(frozen=True, slots=True)
class _LampCellSpec:
    cell: str
    regime: str
    single_letter: bool
    boundaries: Literal["codes", "hidden"]
    null_rate: float
    max_unit_length: int
    has_null_ct2: bool
    verify_sa: bool
    verify_unigram: bool
    tables: tuple[str, ...]
    figures: tuple[str, ...]


_LAMP_CELLS: Final[tuple[_LampCellSpec, ...]] = (
    _LampCellSpec("A1", "lampeter_a1", True, "codes", 0.0, 1, False, True, False,
                  ("T2_A", "E1"), ("FigE1",)),
    _LampCellSpec("A2", "lampeter_a2", True, "codes", 0.15, 1, True, True, False,
                  ("T2_A", "E1"), ()),
    _LampCellSpec("A3", "lampeter_a3", True, "codes", 0.30, 1, True, True, False,
                  ("E1",), ()),
    _LampCellSpec("A5", "lampeter_a5", True, "hidden", 0.0, 1, False, True, True,
                  ("E1",), ()),
    _LampCellSpec("B1", "lampeter_null0", False, "codes", 0.0, 4, False, True, False,
                  ("E1",), ()),
    _LampCellSpec("B3", "lampeter_null0", False, "hidden", 0.0, 4, False, False, False,
                  ("T2_A", "E1"), ()),
    _LampCellSpec("B4", "lampeter_null15", False, "hidden", 0.15, 4, True, True, True,
                  ("T2_A", "E1"), ("Fig4", "FigE1")),
)


def _lampeter_cell_sa_jobs(
    sc: _ScaleConfig, spec: _LampCellSpec, k: int
) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    sa_base: tuple[str, ...] = ("T2_A", "E1") if "T2_A" in spec.tables else ("E1",)
    ct2_e3 = (*sa_base, "E3") if spec.cell in ("A1", "A2") else sa_base
    is_hidden = spec.boundaries == "hidden"
    seg_pol: Literal["fixed_96", "mdl"] = "mdl" if is_hidden else "fixed_96"
    use_blind_null_ct2 = is_hidden or spec.has_null_ct2
    ct2_off_tables = tuple(t for t in ct2_e3 if t != "T2_A") if use_blind_null_ct2 else ct2_e3
    sa_figs: tuple[str, ...] = ("FigE1",) if spec.cell == "A1" else ()
    ct2_dist: Literal["language", "uniform"] = "language" if is_hidden else "uniform"
    ct2_nmax = 26 if is_hidden else 2
    jobs.append(
        RunJobSpec(
            run_id=f"p_grid_{spec.cell.lower()}_ct2_k{k}",
            section="sec5_grade_a",
            regime=spec.regime,
            arm="ct2_nulls_off",
            key_seed=k,
            search_seed=DIAG_SEARCH_SEED,
            boundaries=spec.boundaries,
            null_rate=spec.null_rate,
            starts=1,
            max_code_length=4,
            max_unit_length=1,
            group="lampeter-grid",
            cell=spec.cell,
            tables=ct2_off_tables,
            figures=sa_figs,
            solver="ct2",
            sa=_ct2_cfg(
                sc, key_dist=ct2_dist, homophonicity=2, use_nulls=False, null_max=ct2_nmax
            ),
            single_letter=spec.single_letter,
            reference_word_cap=_REF_CAP_100K,
            segmenter_policy=seg_pol,
        )
    )
    if use_blind_null_ct2:
        jobs.append(
            RunJobSpec(
                run_id=f"p_grid_{spec.cell.lower()}_ct2_nulls_k{k}",
                section="sec5_grade_a",
                regime=spec.regime,
                arm="ct2_nulls_on",
                key_seed=k,
                search_seed=DIAG_SEARCH_SEED,
                boundaries=spec.boundaries,
                null_rate=spec.null_rate,
                starts=1,
                max_code_length=4,
                max_unit_length=1,
                group="lampeter-grid",
                cell=spec.cell,
                tables=ct2_e3,
                solver="ct2",
                sa=_ct2_cfg(
                    sc, key_dist=ct2_dist, homophonicity=2, use_nulls=True, null_max=ct2_nmax
                ),
                single_letter=spec.single_letter,
                reference_word_cap=_REF_CAP_100K,
                segmenter_policy=seg_pol,
            )
        )
    jobs.append(
        RunJobSpec(
            run_id=f"p_grid_{spec.cell.lower()}_ctts_k{k}",
            section="sec5_grade_a",
            regime=spec.regime,
            arm="ctts_p7",
            key_seed=k,
            search_seed=DIAG_SEARCH_SEED,
            boundaries=spec.boundaries,
            null_rate=spec.null_rate,
            starts=1,
            max_code_length=4,
            max_unit_length=1,
            group="lampeter-grid",
            cell=spec.cell,
            tables=sa_base,
            figures=sa_figs,
            solver="ctts",
            sa=_ctts_primary_cfg(sc, max_homophones=7),
            single_letter=spec.single_letter,
            reference_word_cap=_REF_CAP_100K,
            segmenter_policy=seg_pol,
        )
    )
    return jobs


def _lampeter_grid_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    for spec in _LAMP_CELLS:
        keys = (101, 102) if (sc.profile == "verify" and spec.cell == "B4") else sc.lamp_keys
        for k in keys:
            is_eff_full = spec.cell == "B4" and (
                k in (101, 102, 103) if sc.profile == "paper" else k == 101
            )
            em_tables = (*spec.tables, "E4_Eff") if is_eff_full else spec.tables
            if k == sc.lamp_keys[0]:
                em_tables = (*em_tables, "A2")
            jobs.append(
                RunJobSpec(
                    run_id=f"p_grid_{spec.cell.lower()}_em_k{k}",
                    section="sec5_grade_a",
                    regime=spec.regime,
                    arm="joint_em",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries=spec.boundaries,
                    null_rate=spec.null_rate,
                    starts=sc.headline_starts,
                    max_code_length=4,
                    max_unit_length=spec.max_unit_length,
                    max_updates=sc.max_updates,
                    wave_size=min(sc.wave_size, sc.headline_starts),
                    group="lampeter-grid",
                    cell=spec.cell,
                    tables=em_tables,
                    figures=spec.figures,
                    solver="joint-em",
                    single_letter=spec.single_letter,
                    reference_word_cap=_REF_CAP_100K,
                    grade_replay_starts=(spec.cell == "B4"),
                )
            )
            if (
                spec.boundaries == "hidden"
                and (sc.profile == "paper" or spec.verify_unigram)
                and k in sc.lamp_keys
            ):
                uni_tables: tuple[str, ...] = (
                    ("T2_A", "E1") if "T2_A" in spec.tables else ("E1",)
                )
                jobs.append(
                    RunJobSpec(
                        run_id=f"p_grid_{spec.cell.lower()}_unigram_mdl_em_k{k}",
                        section="sec5_grade_a",
                        regime=spec.regime,
                        arm="sp_unigram_mdl",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=spec.null_rate,
                        starts=sc.headline_starts,
                        max_code_length=4,
                        max_unit_length=spec.max_unit_length,
                        max_updates=sc.max_updates,
                        wave_size=sc.wave_size,
                        group="lampeter-grid",
                        cell=spec.cell,
                        tables=uni_tables,
                        figures=("Fig4",) if spec.cell == "B4" else (),
                        solver="joint-em",
                        single_letter=spec.single_letter,
                        reference_word_cap=_REF_CAP_100K,
                        segmenter_policy="mdl",
                    )
                )
            if k not in sc.lamp_keys:
                continue
            if sc.profile == "verify" and not spec.verify_sa:
                continue
            jobs.extend(_lampeter_cell_sa_jobs(sc, spec, k))
    return jobs


def _lampeter_baseline_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    if sc.profile == "verify":
        arms: tuple[tuple[str, str, float, Literal["codes", "hidden"], int], ...] = (
            ("B4", "sp_bpe_w4", 0.15, "codes", 4),
            ("B4", "known_key", 0.15, "hidden", 4),
        )
        for cell, arm, nr, bmode, max_c in arms:
            is_kk = arm == "known_key"
            jobs.append(
                RunJobSpec(
                    run_id=f"p_base_{cell.lower()}_{arm}_k101",
                    section="sec5_grade_a",
                    regime="lampeter_null15",
                    arm=arm,
                    key_seed=101,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries=bmode,
                    null_rate=nr,
                    starts=1 if is_kk else sc.headline_starts,
                    max_code_length=max_c,
                    max_unit_length=4,
                    max_updates=0 if is_kk else sc.max_updates,
                    wave_size=1 if is_kk else min(sc.wave_size, sc.headline_starts),
                    group="lampeter-baselines",
                    cell=cell,
                    tables=("E1",),
                    solver="joint-em",
                    reference_word_cap=_REF_CAP_100K,
                )
            )
        return jobs

    full_arms: tuple[tuple[str, Literal["codes", "hidden"], int], ...] = (
        ("sp_bpe_w4", "codes", 4),
        ("known_key", "hidden", 4),
    )
    for cell, reg, nr in (("B3", "lampeter_null0", 0.0), ("B4", "lampeter_null15", 0.15)):
        kb_arm: tuple[str, Literal["codes", "hidden"], int] = ("known_boundaries", "codes", 4)
        cell_arms: tuple[tuple[str, Literal["codes", "hidden"], int], ...] = (
            (*full_arms, kb_arm) if cell == "B4" else full_arms
        )
        for arm, bmode, max_c in cell_arms:
            is_kk = arm == "known_key"
            for k in sc.lamp_keys:
                jobs.append(
                    RunJobSpec(
                        run_id=f"p_base_{cell.lower()}_{arm}_k{k}",
                        section="sec5_grade_a",
                        regime=reg,
                        arm=arm,
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries=bmode,
                        null_rate=nr,
                        starts=1 if is_kk else sc.headline_starts,
                        max_code_length=max_c,
                        max_unit_length=4,
                        max_updates=0 if is_kk else sc.max_updates,
                        wave_size=1 if is_kk else min(sc.wave_size, sc.headline_starts),
                        group="lampeter-baselines",
                        cell=cell,
                        tables=("E1",),
                        solver="joint-em",
                        reference_word_cap=_REF_CAP_100K,
                    )
                )
    return jobs


def _hard_control_dev_pilot_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    rates = (0.15,) if sc.profile == "verify" else (0.15, 0.45)
    jobs: list[RunJobSpec] = []
    for nr in rates:
        ntag = f"n{round(nr * 100)}"
        cell = f"L7_dev_{ntag}"
        jobs.append(
            RunJobSpec(
                run_id=f"p_hc_l7_dev_{ntag}_em_k400",
                section="sec5_grade_a",
                regime="lampeter7",
                arm="joint_em",
                key_seed=400,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=nr,
                starts=sc.headline_starts,
                max_code_length=8,
                max_unit_length=8,
                max_updates=sc.max_updates,
                wave_size=min(sc.wave_size, sc.headline_starts),
                group="hard-controls",
                cell=cell,
                tables=(),
                figures=(),
                solver="joint-em",
                use_dev_pool=True,
            )
        )
        jobs.append(
            RunJobSpec(
                run_id=f"p_hc_l7_dev_{ntag}_known_key_k400",
                section="sec5_grade_a",
                regime="lampeter7",
                arm="known_key",
                key_seed=400,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=nr,
                starts=1,
                max_code_length=8,
                max_unit_length=8,
                max_updates=0,
                wave_size=1,
                group="hard-controls",
                cell=cell,
                tables=(),
                figures=(),
                solver="joint-em",
                use_dev_pool=True,
            )
        )
    return jobs


def _lampeter6_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    for k in sc.lamp_keys:
        base_em = RunJobSpec(
            run_id=f"p_hc_l6_em_k{k}",
            section="sec5_grade_a",
            regime="lampeter6",
            arm="joint_em",
            key_seed=k,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=0.15,
            starts=sc.headline_starts,
            max_code_length=8,
            max_unit_length=4,
            max_updates=sc.max_updates,
            wave_size=min(sc.wave_size, sc.headline_starts),
            group="hard-controls",
            cell="L6",
            tables=("T2_A", "E1", "A2") if k == sc.lamp_keys[0] else ("T2_A", "E1"),
            solver="joint-em",
            reference_word_cap=_REF_CAP_100K,
        )
        jobs.extend(
            (
                base_em,
                replace(
                    base_em,
                    run_id=f"p_hc_l6_unigram_mdl_em_k{k}",
                    arm="sp_unigram_mdl",
                    boundaries="codes",
                    segmenter_policy="mdl",
                ),
                replace(
                    base_em,
                    run_id=f"p_hc_l6_known_boundaries_k{k}",
                    arm="known_boundaries",
                    boundaries="codes",
                    tables=("E1",),
                ),
                replace(
                    base_em,
                    run_id=f"p_hc_l6_known_key_k{k}",
                    arm="known_key",
                    boundaries="hidden",
                    starts=1,
                    max_updates=0,
                    wave_size=1,
                    tables=("E1",),
                ),
                RunJobSpec(
                    run_id=f"p_hc_l6_ct2_k{k}",
                    section="sec5_grade_a",
                    regime="lampeter6",
                    arm="ct2_nulls_on",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="hidden",
                    null_rate=0.15,
                    starts=1,
                    max_code_length=8,
                    max_unit_length=1,
                    group="hard-controls",
                    cell="L6",
                    tables=("T2_A", "E1"),
                    solver="ct2",
                    sa=_ct2_cfg(sc, key_dist="language", use_nulls=True, null_max=26),
                    reference_word_cap=_REF_CAP_100K,
                    segmenter_policy="mdl",
                ),
                RunJobSpec(
                    run_id=f"p_hc_l6_ctts_k{k}",
                    section="sec5_grade_a",
                    regime="lampeter6",
                    arm="ctts_p7",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="hidden",
                    null_rate=0.15,
                    starts=1,
                    max_code_length=8,
                    max_unit_length=1,
                    group="hard-controls",
                    cell="L6",
                    tables=("T2_A", "E1"),
                    solver="ctts",
                    sa=_ctts_primary_cfg(sc, max_homophones=7),
                    reference_word_cap=_REF_CAP_100K,
                    segmenter_policy="mdl",
                ),
            )
        )
        if sc.profile == "paper":
            jobs.extend(
                (
                    RunJobSpec(
                        run_id=f"p_hc_l6_truecut_ct2_k{k}",
                        section="sec5_grade_a",
                        regime="lampeter6",
                        arm="ct2_truecut_nulls_on",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=0.15,
                        starts=1,
                        max_code_length=8,
                        max_unit_length=1,
                        group="hard-controls",
                        cell="L6",
                        tables=("E1",),
                        solver="ct2",
                        sa=_ct2_cfg(sc, key_dist="language", use_nulls=True, null_max=26),
                        reference_word_cap=_REF_CAP_100K,
                    ),
                    RunJobSpec(
                        run_id=f"p_hc_l6_truecut_ctts_k{k}",
                        section="sec5_grade_a",
                        regime="lampeter6",
                        arm="ctts_truecut_p7",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=0.15,
                        starts=1,
                        max_code_length=8,
                        max_unit_length=1,
                        group="hard-controls",
                        cell="L6",
                        tables=("E1",),
                        solver="ctts",
                        sa=_ctts_primary_cfg(sc, max_homophones=7),
                        reference_word_cap=_REF_CAP_100K,
                    ),
                )
            )
    return jobs


@define(frozen=True, slots=True)
class _Lamp7Setting:
    cell: str
    suffix: str
    null_rate: float
    train_nonnull_events: int | None
    in_t2: bool
    in_truecut: bool


_LAMP7_SETTINGS: Final[tuple[_Lamp7Setting, ...]] = (
    _Lamp7Setting("L7_n15", "n15", 0.15, None, True, True),
    _Lamp7Setting("L7_n30", "n30", 0.30, None, False, False),
    _Lamp7Setting("L7_n45", "n45", 0.45, None, True, True),
    _Lamp7Setting("L7_n45_e850", "n45_e850", 0.45, 850, False, False),
    _Lamp7Setting("L7_n45_e425", "n45_e425", 0.45, 425, False, False),
)


def _lampeter7_setting_jobs(
    sc: _ScaleConfig, st: _Lamp7Setting, k: int
) -> list[RunJobSpec]:
    tabs: tuple[str, ...] = ("T2_A", "E1") if st.in_t2 else ("E1",)
    em_tabs = (*tabs, "A2") if (k == 101 and st.train_nonnull_events is None) else tabs
    base_em = RunJobSpec(
        run_id=f"p_hc_l7_{st.suffix}_em_k{k}",
        section="sec5_grade_a",
        regime="lampeter7",
        arm="joint_em",
        key_seed=k,
        search_seed=DIAG_SEARCH_SEED,
        boundaries="hidden",
        null_rate=st.null_rate,
        starts=sc.headline_starts,
        max_code_length=8,
        max_unit_length=8,
        max_updates=sc.max_updates,
        wave_size=min(sc.wave_size, sc.headline_starts),
        group="hard-controls",
        cell=st.cell,
        tables=em_tabs,
        figures=("FigE1",),
        solver="joint-em",
        train_nonnull_events=st.train_nonnull_events,
    )
    jobs: list[RunJobSpec] = [
        base_em,
        replace(
            base_em,
            run_id=f"p_hc_l7_{st.suffix}_unigram_mdl_em_k{k}",
            arm="sp_unigram_mdl",
            boundaries="codes",
            tables=tabs,
            segmenter_policy="mdl",
        ),
        RunJobSpec(
            run_id=f"p_hc_l7_{st.suffix}_ct2_k{k}",
            section="sec5_grade_a",
            regime="lampeter7",
            arm="ct2_nulls_on",
            key_seed=k,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=st.null_rate,
            starts=1,
            max_code_length=8,
            max_unit_length=1,
            group="hard-controls",
            cell=st.cell,
            tables=tabs,
            figures=("FigE1",),
            solver="ct2",
            sa=_ct2_cfg(sc, key_dist="language", use_nulls=True, null_max=26),
            segmenter_policy="mdl",
            train_nonnull_events=st.train_nonnull_events,
        ),
        RunJobSpec(
            run_id=f"p_hc_l7_{st.suffix}_ctts_k{k}",
            section="sec5_grade_a",
            regime="lampeter7",
            arm="ctts_p7",
            key_seed=k,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=st.null_rate,
            starts=1,
            max_code_length=8,
            max_unit_length=1,
            group="hard-controls",
            cell=st.cell,
            tables=tabs,
            figures=("FigE1",),
            solver="ctts",
            sa=_ctts_primary_cfg(sc, max_homophones=7),
            segmenter_policy="mdl",
            train_nonnull_events=st.train_nonnull_events,
        ),
    ]
    if st.in_truecut:
        jobs.extend(
            (
                replace(
                    base_em,
                    run_id=f"p_hc_l7_{st.suffix}_known_boundaries_k{k}",
                    arm="known_boundaries",
                    boundaries="codes",
                    tables=("E1",),
                    figures=(),
                ),
                replace(
                    base_em,
                    run_id=f"p_hc_l7_{st.suffix}_known_key_k{k}",
                    arm="known_key",
                    boundaries="hidden",
                    starts=1,
                    max_updates=0,
                    wave_size=1,
                    tables=("E1",),
                    figures=(),
                ),
            )
        )
        if sc.profile == "paper":
            jobs.extend(
                (
                    RunJobSpec(
                        run_id=f"p_hc_l7_{st.suffix}_truecut_ct2_k{k}",
                        section="sec5_grade_a",
                        regime="lampeter7",
                        arm="ct2_truecut_nulls_on",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=st.null_rate,
                        starts=1,
                        max_code_length=8,
                        max_unit_length=1,
                        group="hard-controls",
                        cell=st.cell,
                        tables=("E1",),
                        solver="ct2",
                        sa=_ct2_cfg(sc, key_dist="language", use_nulls=True, null_max=26),
                        train_nonnull_events=st.train_nonnull_events,
                    ),
                    RunJobSpec(
                        run_id=f"p_hc_l7_{st.suffix}_truecut_ctts_k{k}",
                        section="sec5_grade_a",
                        regime="lampeter7",
                        arm="ctts_truecut_p7",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=st.null_rate,
                        starts=1,
                        max_code_length=8,
                        max_unit_length=1,
                        group="hard-controls",
                        cell=st.cell,
                        tables=("E1",),
                        solver="ctts",
                        sa=_ctts_primary_cfg(sc, max_homophones=7),
                        train_nonnull_events=st.train_nonnull_events,
                    ),
                )
            )
    return jobs


def _lampeter7_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    keys: tuple[int, ...] = (101,) if sc.profile == "verify" else (101, 102, 103)
    settings = (_LAMP7_SETTINGS[0],) if sc.profile == "verify" else _LAMP7_SETTINGS
    jobs: list[RunJobSpec] = []
    for st in settings:
        for k in keys:
            jobs.extend(_lampeter7_setting_jobs(sc, st, k))
    if sc.profile == "verify":
        # Exercise nested 45% prefix slicing in verify with a $0 CPU known_key check.
        jobs.append(
            RunJobSpec(
                run_id="p_hc_l7_n45_e425_known_key_k101",
                section="sec5_grade_a",
                regime="lampeter7",
                arm="known_key",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.45,
                starts=1,
                max_code_length=8,
                max_unit_length=8,
                max_updates=0,
                wave_size=1,
                group="hard-controls",
                cell="L7_n45_e425",
                tables=("E1",),
                solver="joint-em",
                train_nonnull_events=425,
            )
        )
    return jobs


def _hard_controls_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    return [
        *_hard_control_dev_pilot_jobs(sc),
        *_lampeter6_jobs(sc),
        *_lampeter7_jobs(sc),
    ]


def build_lampeter6_refcap_jobs(
    profile: Literal["paper", "verify"] = "paper",
) -> tuple[RunJobSpec, ...]:
    """Build the conditional 3-key Lampeter 6 ``18,720``-word reference sensitivity check.

    Triggered only if Joint EM on Lampeter 7 (15%) trails Lampeter 6 by more than 5 points
    on non-null exact accuracy.

    Examples:
        >>> len(build_lampeter6_refcap_jobs("paper"))
        3
    """
    sc = _scale_for(profile)
    keys: tuple[int, ...] = (101,) if profile == "verify" else (101, 102, 103)
    return tuple(
        RunJobSpec(
            run_id=f"p_hc_l6_ref18720_known_boundaries_k{k}",
            section="sec5_grade_a",
            regime="lampeter6",
            arm="known_boundaries",
            key_seed=k,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="codes",
            null_rate=0.15,
            starts=sc.headline_starts,
            max_code_length=8,
            max_unit_length=4,
            max_updates=sc.max_updates,
            wave_size=min(sc.wave_size, sc.headline_starts),
            group="lampeter6-refcap",
            cell="L6_ref18720",
            tables=("E1",),
            solver="joint-em",
            reference_word_cap=18_720,
        )
        for k in keys
    )


def _germanc_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    for cell, total_codes in (("G48", 48), ("G122", 122)):
        em_keys = (
            (201, 202) if (sc.profile == "verify" and cell == "G48") else sc.germanc_keys
        )
        tables = ("T2_A", "E1", "E3") if cell == "G122" else ("T2_A", "E1")
        for k in em_keys:
            is_fig4 = cell == "G122"
            g_tabs: tuple[str, ...] = ("T2_A", "E1", "A2") if k == em_keys[0] else ("T2_A", "E1")
            jobs.append(
                RunJobSpec(
                    run_id=f"p_germanc_{cell.lower()}_em_k{k}",
                    section="sec5_grade_a",
                    regime=f"germanc_{total_codes}",
                    arm="joint_em",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=sc.headline_starts,
                    max_code_length=3,
                    max_unit_length=1,
                    max_updates=sc.max_updates,
                    wave_size=sc.wave_size,
                    group="germanc",
                    cell=cell,
                    tables=g_tabs,
                    figures=("Fig4",) if is_fig4 else (),
                    solver="joint-em",
                    total_codes=total_codes,
                    reference_word_cap=_REF_CAP_100K,
                    grade_replay_starts=is_fig4,
                )
            )
        for k in sc.germanc_keys:
            jobs.append(
                RunJobSpec(
                    run_id=f"p_germanc_{cell.lower()}_ct2_k{k}",
                    section="sec5_grade_a",
                    regime=f"germanc_{total_codes}",
                    arm="ct2_nulls_off",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=1,
                    max_code_length=3,
                    max_unit_length=1,
                    group="germanc",
                    cell=cell,
                    tables=tables,
                    solver="ct2",
                    sa=_ct2_cfg(sc, key_dist="language", use_nulls=False),
                    total_codes=total_codes,
                    reference_word_cap=_REF_CAP_100K,
                )
            )
            jobs.append(
                RunJobSpec(
                    run_id=f"p_germanc_{cell.lower()}_ctts_k{k}",
                    section="sec5_grade_a",
                    regime=f"germanc_{total_codes}",
                    arm="ctts_p7",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=1,
                    max_code_length=3,
                    max_unit_length=1,
                    group="germanc",
                    cell=cell,
                    tables=("T2_A", "E1"),
                    solver="ctts",
                    sa=_ctts_primary_cfg(sc, max_homophones=7),
                    total_codes=total_codes,
                    reference_word_cap=_REF_CAP_100K,
                )
            )
    return jobs


def _noise_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    for rate in sc.noise_rates:
        tabs_a1 = ("T2_A", "E1") if rate == 15 else ()
        for k in sc.lamp_keys:
            # A1: Joint EM, CT2, CTTS (15% corruption = Main Table 2 Lampeter 2)
            em_tabs_a1 = (*tabs_a1, "A2") if (rate == 15 and k == sc.lamp_keys[0]) else tabs_a1
            jobs.append(
                RunJobSpec(
                    run_id=f"p_noise_a1_em_n{rate:02d}_k{k}",
                    section="sec5_grade_a",
                    regime="lampeter_a1",
                    arm="joint_em",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=sc.headline_starts,
                    max_code_length=4,
                    max_unit_length=1,
                    max_updates=sc.max_updates,
                    wave_size=sc.wave_size,
                    group="noise",
                    cell="A1",
                    tables=em_tabs_a1,
                    figures=("FigE1",),
                    solver="joint-em",
                    noise_rate_pct=rate,
                    single_letter=True,
                    reference_word_cap=_REF_CAP_100K,
                )
            )
            jobs.append(
                RunJobSpec(
                    run_id=f"p_noise_a1_ct2_n{rate:02d}_k{k}",
                    section="sec5_grade_a",
                    regime="lampeter_a1",
                    arm="ct2_nulls_off",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=1,
                    max_code_length=4,
                    max_unit_length=1,
                    group="noise",
                    cell="A1",
                    tables=tabs_a1,
                    figures=("FigE1",),
                    solver="ct2",
                    sa=_ct2_cfg(sc, key_dist="uniform", homophonicity=2, use_nulls=False),
                    noise_rate_pct=rate,
                    single_letter=True,
                    reference_word_cap=_REF_CAP_100K,
                )
            )
            jobs.append(
                RunJobSpec(
                    run_id=f"p_noise_a1_ctts_n{rate:02d}_k{k}",
                    section="sec5_grade_a",
                    regime="lampeter_a1",
                    arm="ctts_p7",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=1,
                    max_code_length=4,
                    max_unit_length=1,
                    group="noise",
                    cell="A1",
                    tables=tabs_a1,
                    figures=("FigE1",),
                    solver="ctts",
                    sa=_ctts_primary_cfg(sc, max_homophones=7),
                    noise_rate_pct=rate,
                    single_letter=True,
                    reference_word_cap=_REF_CAP_100K,
                )
            )
            # B4: Joint EM across all noise rates (Figure E1 panel a only; not Table 2)
            jobs.append(
                RunJobSpec(
                    run_id=f"p_noise_b4_em_n{rate:02d}_k{k}",
                    section="sec5_grade_a",
                    regime="lampeter_null15",
                    arm="joint_em",
                    key_seed=k,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="hidden",
                    null_rate=0.15,
                    starts=sc.headline_starts,
                    max_code_length=4,
                    max_unit_length=4,
                    max_updates=sc.max_updates,
                    wave_size=sc.wave_size,
                    group="noise",
                    cell="B4",
                    tables=(),
                    figures=("FigE1",),
                    solver="joint-em",
                    noise_rate_pct=rate,
                    reference_word_cap=_REF_CAP_100K,
                )
            )
    return jobs


type RosterRole = Literal["hidden_archival", "classic", "given_archival"]


@define(frozen=True, slots=True)
class _GradeBSpec:
    regime: str
    boundaries: Literal["hidden", "codes"]
    ref_tag: str
    kc: int
    kp: int
    ct2_nulls: bool
    ct2_null_max: int
    verify_sa: bool
    roster_role: RosterRole = "hidden_archival"
    extra_tables: tuple[str, ...] = ()
    extra_figures: tuple[str, ...] = ()
    grade_replay: bool = False
    ct2_key_dist: Literal["language", "uniform"] = "language"
    ct2_homophonicity: int = 2
    ct2_cttscap_companion: bool = False


_GRADE_B_SPECS: Final[tuple[_GradeBSpec, ...]] = (
    _GradeBSpec(
        "morosini", "hidden", "italian_tuscan_100k", 4, 4, True, 26, True, "hidden_archival"
    ),
    _GradeBSpec(
        "ceva",
        "hidden",
        "italian_tuscan_100k",
        4,
        4,
        True,
        26,
        False,
        "hidden_archival",
        (),
        ("Fig4",),
        True,
        ct2_cttscap_companion=True,
    ),
    _GradeBSpec(
        "francia32", "hidden", "italian_tuscan_100k", 4, 4, True, 26, False, "hidden_archival"
    ),
    _GradeBSpec(
        "pallotto_1628",
        "hidden",
        "italian_tuscan_100k",
        4,
        4,
        True,
        26,
        True,
        "hidden_archival",
        ct2_cttscap_companion=True,
    ),
    _GradeBSpec(
        "nunzio_1736",
        "hidden",
        "italian_tuscan_100k",
        4,
        4,
        True,
        26,
        True,
        "hidden_archival",
        ct2_cttscap_companion=True,
    ),
    _GradeBSpec(
        "acciaiuoli_1757", "hidden", "italian_tuscan_100k", 4, 4, True, 26, True, "hidden_archival"
    ),
    _GradeBSpec(
        "sforza_r5488", "codes", "italian_tuscan_100k", 4, 4, True, 26, True, "given_archival"
    ),
    _GradeBSpec(
        "sforza_r5579", "codes", "italian_tuscan_100k", 4, 4, True, 26, True, "given_archival"
    ),
    _GradeBSpec(
        "bazin", "codes", "french_historical_100k", 4, 4, True, 26, True, "given_archival"
    ),
    _GradeBSpec(
        "zodiac_408", "codes", "english_modern_100k", 3, 1, False, 2, True, "classic", ("E3",)
    ),
    _GradeBSpec("copiale", "codes", "german_germanc_100k", 12, 1, True, 26, True, "classic"),
    _GradeBSpec(
        "borg",
        "codes",
        "latin_library_100k",
        2,
        1,
        False,
        2,
        True,
        "classic",
        ct2_key_dist="uniform",
        ct2_homophonicity=1,
    ),
)

GIVEN_BOUNDARY_ARCHIVAL_REGIMES: Final[frozenset[str]] = frozenset(
    sp.regime for sp in _GRADE_B_SPECS if sp.roster_role == "given_archival"
)
MAIN_TABLE2_ARCHIVAL_REGIMES: Final[frozenset[str]] = frozenset(
    sp.regime for sp in _GRADE_B_SPECS if sp.roster_role in ("hidden_archival", "classic")
)
DATASET_REVISIONS: Final[Mapping[str, str]] = {
    "lampeter6": "lampeter6-v2-20261210",
    "lampeter7": "lampeter7-v2-20261210",
    "morosini": "r31_cleanroom_v2_meister40_legacy34",
    "pallotto_1628": "decode_r215_r228_cont_v1_bb124",
    "nunzio_1736": "decode_r26_r188_cont_v2_lasry60_filed",
    "acciaiuoli_1757": "decode_r25_r201_cont_v2_lasry65_leaf3_filed",
}


def _historical_b_sa_jobs(
    sc: _ScaleConfig,
    sp: _GradeBSpec,
    *,
    ct2_tabs: tuple[str, ...],
    ctts_tabs: tuple[str, ...],
) -> list[RunJobSpec]:
    seg_pol: Literal["fixed_96", "mdl"] = "mdl" if sp.boundaries == "hidden" else "fixed_96"
    jobs: list[RunJobSpec] = [
        RunJobSpec(
            run_id=f"p_histb_{sp.regime}_ct2",
            section="sec5_historical",
            regime=sp.regime,
            arm="ct2_nulls_on" if sp.ct2_nulls else "ct2_nulls_off",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries=sp.boundaries,
            null_rate=0.0,
            starts=1,
            max_code_length=sp.kc,
            max_unit_length=1,
            reference_tag=sp.ref_tag,
            group="historical-b",
            cell=sp.regime,
            tables=ct2_tabs,
            solver="ct2",
            sa=_ct2_cfg(
                sc,
                key_dist=sp.ct2_key_dist,
                homophonicity=sp.ct2_homophonicity,
                use_nulls=sp.ct2_nulls,
                null_max=sp.ct2_null_max,
            ),
            segmenter_policy=seg_pol,
        ),
        RunJobSpec(
            run_id=f"p_histb_{sp.regime}_ctts",
            section="sec5_historical",
            regime=sp.regime,
            arm="ctts_p7",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries=sp.boundaries,
            null_rate=0.0,
            starts=1,
            max_code_length=sp.kc,
            max_unit_length=1,
            reference_tag=sp.ref_tag,
            group="historical-b",
            cell=sp.regime,
            tables=ctts_tabs,
            solver="ctts",
            sa=_ctts_primary_cfg(sc, max_homophones=7),
            segmenter_policy=seg_pol,
        ),
    ]
    if sp.ct2_cttscap_companion and sc.profile == "paper":
        jobs.append(
            RunJobSpec(
                run_id=f"p_histb_{sp.regime}_ct2_cttscap",
                section="sec5_historical",
                regime=sp.regime,
                arm="ct2_cttscap_nulls_on",
                key_seed=0,
                search_seed=DIAG_SEARCH_SEED,
                boundaries=sp.boundaries,
                null_rate=0.0,
                starts=1,
                max_code_length=sp.kc,
                max_unit_length=1,
                reference_tag=sp.ref_tag,
                group="historical-b",
                cell=sp.regime,
                tables=("E2",),
                solver="ct2",
                sa=_ct2_cfg(
                    sc,
                    key_dist=sp.ct2_key_dist,
                    homophonicity=sp.ct2_homophonicity,
                    use_nulls=sp.ct2_nulls,
                    null_max=sp.ct2_null_max,
                ),
                segmenter_policy="ctts_cap",
            )
        )
    return jobs


def _historical_b_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    for sp in _GRADE_B_SPECS:
        in_main_t2 = sp.roster_role in ("hidden_archival", "classic")
        em_tabs = ("T2_B", "A2", "E2") if in_main_t2 else ("A2", "E2")
        uni_tabs = ("T2_B", "E2") if in_main_t2 else ("E2",)
        ct2_tabs = (
            ("T2_B", "E2", *sp.extra_tables) if in_main_t2 else ("E2", *sp.extra_tables)
        )
        ctts_tabs = ("T2_B", "E2") if in_main_t2 else ("E2",)
        jobs.append(
            RunJobSpec(
                run_id=f"p_histb_{sp.regime}_em",
                section="sec5_historical",
                regime=sp.regime,
                arm="grade_b",
                key_seed=0,
                search_seed=DIAG_SEARCH_SEED,
                boundaries=sp.boundaries,
                null_rate=0.0,
                starts=sc.headline_starts,
                max_code_length=sp.kc,
                max_unit_length=sp.kp,
                max_updates=sc.max_updates,
                wave_size=sc.wave_size,
                reference_tag=sp.ref_tag,
                group="historical-b",
                cell=sp.regime,
                tables=em_tabs,
                figures=sp.extra_figures,
                solver="joint-em",
                grade_replay_starts=sp.grade_replay,
            )
        )
        if sp.boundaries == "hidden":
            jobs.append(
                RunJobSpec(
                    run_id=f"p_histb_{sp.regime}_unigram_mdl_em",
                    section="sec5_historical",
                    regime=sp.regime,
                    arm="sp_unigram_mdl",
                    key_seed=0,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=sc.headline_starts,
                    max_code_length=sp.kc,
                    max_unit_length=sp.kp,
                    max_updates=sc.max_updates,
                    wave_size=sc.wave_size,
                    reference_tag=sp.ref_tag,
                    group="historical-b",
                    cell=sp.regime,
                    tables=uni_tabs,
                    figures=("Fig4",) if sp.regime == "ceva" else (),
                    solver="joint-em",
                    segmenter_policy="mdl",
                )
            )
        if sc.profile == "verify" and not sp.verify_sa:
            continue
        jobs.extend(_historical_b_sa_jobs(sc, sp, ct2_tabs=ct2_tabs, ctts_tabs=ctts_tabs))
    return jobs


def _archival_kp1_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    specs = (
        ("sforza_r5488", "italian_tuscan_100k", 4),
        ("sforza_r5579", "italian_tuscan_100k", 4),
        ("bazin", "french_historical_100k", 4),
    )
    return [
        RunJobSpec(
            run_id=f"p_kp1_{reg}_em",
            section="sec5_historical",
            regime=reg,
            arm="grade_b_kp1",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="codes",
            null_rate=0.0,
            starts=sc.headline_starts,
            max_code_length=kc,
            max_unit_length=1,
            max_updates=sc.max_updates,
            wave_size=sc.wave_size,
            reference_tag=ref_tag,
            group="archival-kp1",
            cell=reg,
            tables=("E2",),
            solver="joint-em",
        )
        for reg, ref_tag, kc in specs
    ]


def _classic_kp_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    specs = (
        ("zodiac_408", "english_modern_100k", 3),
        ("copiale", "german_germanc_100k", 12),
        ("borg", "latin_library_100k", 2),
    )
    return [
        RunJobSpec(
            run_id=f"p_kp4_{reg}_em",
            section="sec5_historical",
            regime=reg,
            arm="grade_b_kp4",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="codes",
            null_rate=0.0,
            starts=sc.headline_starts,
            max_code_length=kc,
            max_unit_length=4,
            max_updates=sc.max_updates,
            wave_size=sc.wave_size,
            reference_tag=ref_tag,
            group="classic-kp",
            cell=reg,
            tables=("A2", "E2"),
            solver="joint-em",
        )
        for reg, ref_tag, kc in specs
    ]


def _historical_c_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    c_specs: tuple[tuple[str, Literal["hidden", "codes"], str], ...] = (
        ("cosimo_1538", "hidden", "italian_tuscan_100k"),
        ("sforza_r5521_p2", "codes", "italian_tuscan_100k"),
        ("branicki_446", "codes", "french_historical_100k"),
    )
    jobs: list[RunJobSpec] = []
    for reg, bmode, ref_tag in c_specs:
        base = RunJobSpec(
            run_id=f"p_histc_{reg}_intact",
            section="sec5_historical",
            regime=reg,
            arm="grade_c",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries=bmode,
            null_rate=0.0,
            starts=sc.headline_starts,
            max_code_length=4,
            max_unit_length=4,
            max_updates=sc.max_updates,
            wave_size=sc.wave_size,
            reference_tag=ref_tag,
            group="historical-c",
            cell=reg,
            tables=("T3", "A2"),
            figures=("FigE2",),
            solver="joint-em",
        )
        jobs.append(base)
        for rep in range(sc.n_shuffles):
            jobs.append(
                replace(
                    base,
                    run_id=f"p_histc_{reg}_shuf_{rep:02d}",
                    arm="grade_c_shuffle",
                    replicate=rep,
                )
            )
    return jobs


def _negative_and_anchor_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    neg_jobs: list[RunJobSpec] = [
        RunJobSpec(
            run_id="p_neg_ceva_venetian",
            section="sec5_historical",
            regime="ceva",
            arm="neg_dialect",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=0.0,
            starts=sc.headline_starts,
            max_code_length=4,
            max_unit_length=4,
            max_updates=sc.max_updates,
            wave_size=sc.wave_size,
            reference_tag="italian_sanudo_100k",
            group="negative-controls",
            cell="ceva_venetian",
            tables=("E2",),
            solver="joint-em",
        ),
        RunJobSpec(
            run_id="p_neg_ceva_french",
            section="sec5_historical",
            regime="ceva",
            arm="neg_language",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=0.0,
            starts=sc.headline_starts,
            max_code_length=4,
            max_unit_length=4,
            max_updates=sc.max_updates,
            wave_size=sc.wave_size,
            reference_tag="french_historical_100k",
            group="negative-controls",
            cell="ceva_french",
            tables=("T3", "E2"),
            figures=("FigE2",),
            solver="joint-em",
        ),
        RunJobSpec(
            run_id="p_neg_ceva_1k_6g",
            section="sec5_historical",
            regime="ceva",
            arm="neg_low_ref_6g",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=0.0,
            starts=sc.headline_starts,
            max_code_length=4,
            max_unit_length=4,
            max_updates=sc.max_updates,
            lm_order=6,
            wave_size=sc.wave_size,
            reference_tag="italian_tuscan_1k",
            group="negative-controls",
            cell="ceva_1k_6g",
            tables=("E2",),
            solver="joint-em",
        ),
        RunJobSpec(
            run_id="p_neg_ceva_1k_2g",
            section="sec5_historical",
            regime="ceva",
            arm="neg_low_ref_2g",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=0.0,
            starts=sc.headline_starts,
            max_code_length=4,
            max_unit_length=4,
            max_updates=sc.max_updates,
            lm_order=2,
            wave_size=sc.wave_size,
            reference_tag="italian_tuscan_1k",
            group="negative-controls",
            cell="ceva_1k_2g",
            tables=("E2",),
            solver="joint-em",
        ),
        RunJobSpec(
            run_id="p_neg_biglia",
            section="sec5_historical",
            regime="biglia",
            arm="neg_polyphony",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=0.0,
            starts=sc.headline_starts,
            max_code_length=4,
            max_unit_length=4,
            max_updates=sc.max_updates,
            wave_size=sc.wave_size,
            reference_tag="italian_tuscan_100k",
            group="negative-controls",
            cell="biglia",
            tables=("A2", "E2"),
            solver="joint-em",
        ),
        RunJobSpec(
            run_id="p_neg_goertz_r4350",
            section="sec5_historical",
            regime="goertz_r4350",
            arm="neg_low_nv",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="codes",
            null_rate=0.0,
            starts=sc.headline_starts,
            max_code_length=4,
            max_unit_length=1,
            max_updates=sc.max_updates,
            wave_size=sc.wave_size,
            reference_tag="german_germanc_100k",
            group="negative-controls",
            cell="goertz_r4350",
            tables=("T3", "A2", "E2"),
            figures=("FigE2",),
            solver="joint-em",
        ),
    ]
    anchor_jobs: list[RunJobSpec] = []
    # Anchor 1: Lampeter small solved control (intact + shuffles)
    lamp_anchor = RunJobSpec(
        run_id="p_anchor_lamp_small_intact",
        section="sec5_grade_a",
        regime="lampeter_null15",
        arm="anchor_solved",
        key_seed=101,
        search_seed=DIAG_SEARCH_SEED,
        boundaries="hidden",
        null_rate=0.15,
        starts=sc.headline_starts,
        max_code_length=4,
        max_unit_length=4,
        max_updates=sc.max_updates,
        wave_size=sc.wave_size,
        group="shuffle-anchors",
        cell="lampeter_small",
        tables=("T3",),
        figures=("FigE2",),
        solver="joint-em",
        event_counts=_LAMPETER_MINI,
        reference_word_cap=_REF_CAP_100K,
    )
    anchor_jobs.append(lamp_anchor)
    for rep in range(sc.n_shuffles):
        anchor_jobs.append(
            replace(
                lamp_anchor,
                run_id=f"p_anchor_lamp_small_shuf_{rep:02d}",
                arm="anchor_shuffle",
                replicate=rep,
            )
        )
    # Anchor 2: Ceva French LM shuffles (intact reused from p_neg_ceva_french)
    ceva_fr = neg_jobs[1]
    for rep in range(sc.n_shuffles):
        anchor_jobs.append(
            replace(
                ceva_fr,
                run_id=f"p_anchor_ceva_french_shuf_{rep:02d}",
                arm="anchor_shuffle",
                group="shuffle-anchors",
                replicate=rep,
            )
        )
    # Anchor 3: Goertz R4350 shuffles (intact reused from p_neg_goertz_r4350)
    goertz = neg_jobs[5]
    for rep in range(sc.n_shuffles):
        anchor_jobs.append(
            replace(
                goertz,
                run_id=f"p_anchor_goertz_r4350_shuf_{rep:02d}",
                arm="anchor_shuffle",
                group="shuffle-anchors",
                replicate=rep,
            )
        )
    return [*neg_jobs, *anchor_jobs]


def _sa_sensitivity_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    # A1 CT2 language 1x & 5x; uniform 5x (uniform 1x reused from lampeter-grid)
    for k in sc.lamp_keys:
        jobs.append(
            RunJobSpec(
                run_id=f"p_e6_a1_ct2_lang_1x_k{k}",
                section="sec5_grade_a",
                regime="lampeter_a1",
                arm="ct2_language_1x",
                key_seed=k,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=1,
                max_code_length=4,
                max_unit_length=1,
                group="sa-sensitivity",
                cell="A1",
                tables=("E3",),
                solver="ct2",
                sa=_ct2_cfg(sc, budget="1x", key_dist="language"),
                single_letter=True,
                reference_word_cap=_REF_CAP_100K,
            )
        )
        jobs.append(
            RunJobSpec(
                run_id=f"p_e6_a1_ct2_unif_5x_k{k}",
                section="sec5_grade_a",
                regime="lampeter_a1",
                arm="ct2_uniform_5x",
                key_seed=k,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=1,
                max_code_length=4,
                max_unit_length=1,
                group="sa-sensitivity",
                cell="A1",
                tables=("E3",),
                solver="ct2",
                sa=_ct2_cfg(sc, budget="5x", key_dist="uniform", homophonicity=2),
                single_letter=True,
                reference_word_cap=_REF_CAP_100K,
            )
        )
        jobs.append(
            RunJobSpec(
                run_id=f"p_e6_a1_ctts_p4_1x_k{k}",
                section="sec5_grade_a",
                regime="lampeter_a1",
                arm="ctts_p4_1x",
                key_seed=k,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=1,
                max_code_length=4,
                max_unit_length=1,
                group="sa-sensitivity",
                cell="A1",
                tables=("E3",),
                solver="ctts",
                sa=_ctts_cfg(sc, budget="1x", max_homophones=4),
                single_letter=True,
                reference_word_cap=_REF_CAP_100K,
            )
        )
        jobs.append(
            RunJobSpec(
                run_id=f"p_e6_a1_ctts_p7_1x_k{k}",
                section="sec5_grade_a",
                regime="lampeter_a1",
                arm="ctts_p7_1x",
                key_seed=k,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=1,
                max_code_length=4,
                max_unit_length=1,
                group="sa-sensitivity",
                cell="A1",
                tables=("E3",),
                solver="ctts",
                sa=_ctts_cfg(sc, budget="1x", max_homophones=7),
                single_letter=True,
                reference_word_cap=_REF_CAP_100K,
            )
        )
        jobs.append(
            RunJobSpec(
                run_id=f"p_e6_a1_ctts_p7_5x_k{k}",
                section="sec5_grade_a",
                regime="lampeter_a1",
                arm="ctts_p7_5x",
                key_seed=k,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=1,
                max_code_length=4,
                max_unit_length=1,
                group="sa-sensitivity",
                cell="A1",
                tables=("E3",),
                solver="ctts",
                sa=_ctts_cfg(sc, budget="5x", max_homophones=7),
                single_letter=True,
                reference_word_cap=_REF_CAP_100K,
            )
        )
        if sc.profile == "paper":
            jobs.extend(
                (
                    RunJobSpec(
                        run_id=f"p_e6_a1_ct2_lang_5x_k{k}",
                        section="sec5_grade_a",
                        regime="lampeter_a1",
                        arm="ct2_language_5x",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=0.0,
                        starts=1,
                        max_code_length=4,
                        max_unit_length=1,
                        group="sa-sensitivity",
                        cell="A1",
                        tables=("E3",),
                        solver="ct2",
                        sa=_ct2_cfg(sc, budget="5x", key_dist="language"),
                        single_letter=True,
                        reference_word_cap=_REF_CAP_100K,
                    ),
                    RunJobSpec(
                        run_id=f"p_e6_a1_ctts_p4_5x_k{k}",
                        section="sec5_grade_a",
                        regime="lampeter_a1",
                        arm="ctts_p4_5x",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=0.0,
                        starts=1,
                        max_code_length=4,
                        max_unit_length=1,
                        group="sa-sensitivity",
                        cell="A1",
                        tables=("E3",),
                        solver="ctts",
                        sa=_ctts_cfg(sc, budget="5x", max_homophones=4),
                        single_letter=True,
                        reference_word_cap=_REF_CAP_100K,
                    ),
                    RunJobSpec(
                        run_id=f"p_e6_a2_ct2_off_5x_k{k}",
                        section="sec5_grade_a",
                        regime="lampeter_a2",
                        arm="ct2_nulls_off_5x",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=0.15,
                        starts=1,
                        max_code_length=4,
                        max_unit_length=1,
                        group="sa-sensitivity",
                        cell="A2",
                        tables=("E3",),
                        solver="ct2",
                        sa=_ct2_cfg(sc, budget="5x", key_dist="uniform", use_nulls=False),
                        single_letter=True,
                        reference_word_cap=_REF_CAP_100K,
                    ),
                    RunJobSpec(
                        run_id=f"p_e6_a2_ct2_on_5x_k{k}",
                        section="sec5_grade_a",
                        regime="lampeter_a2",
                        arm="ct2_nulls_on_5x",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=0.15,
                        starts=1,
                        max_code_length=4,
                        max_unit_length=1,
                        group="sa-sensitivity",
                        cell="A2",
                        tables=("E3",),
                        solver="ct2",
                        sa=_ct2_cfg(sc, budget="5x", key_dist="uniform", use_nulls=True),
                        single_letter=True,
                        reference_word_cap=_REF_CAP_100K,
                    ),
                )
            )
    if sc.profile == "paper":
        for k in sc.germanc_keys:
            jobs.extend(
                (
                    RunJobSpec(
                        run_id=f"p_e6_g122_ct2_5x_k{k}",
                        section="sec5_grade_a",
                        regime="germanc_122",
                        arm="ct2_5x",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=0.0,
                        starts=1,
                        max_code_length=3,
                        max_unit_length=1,
                        group="sa-sensitivity",
                        cell="G122",
                        tables=("E3",),
                        solver="ct2",
                        sa=_ct2_cfg(sc, budget="5x", key_dist="language", use_nulls=False),
                        total_codes=122,
                        reference_word_cap=_REF_CAP_100K,
                    ),
                    RunJobSpec(
                        run_id=f"p_e6_g122_ctts_1x_k{k}",
                        section="sec5_grade_a",
                        regime="germanc_122",
                        arm="ctts_p7_1x",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=0.0,
                        starts=1,
                        max_code_length=3,
                        max_unit_length=1,
                        group="sa-sensitivity",
                        cell="G122",
                        tables=("E3",),
                        solver="ctts",
                        sa=_ctts_cfg(sc, budget="1x", max_homophones=7),
                        total_codes=122,
                        reference_word_cap=_REF_CAP_100K,
                    ),
                    RunJobSpec(
                        run_id=f"p_e6_g122_ctts_5x_k{k}",
                        section="sec5_grade_a",
                        regime="germanc_122",
                        arm="ctts_p7_5x",
                        key_seed=k,
                        search_seed=DIAG_SEARCH_SEED,
                        boundaries="codes",
                        null_rate=0.0,
                        starts=1,
                        max_code_length=3,
                        max_unit_length=1,
                        group="sa-sensitivity",
                        cell="G122",
                        tables=("E3",),
                        solver="ctts",
                        sa=_ctts_cfg(sc, budget="5x", max_homophones=7),
                        total_codes=122,
                        reference_word_cap=_REF_CAP_100K,
                    ),
                )
            )
    # Zodiac-408 Early Mod vs Modern En + 5x
    jobs.extend(
        (
            RunJobSpec(
                run_id="p_e6_zodiac_early_ct2_1x",
                section="sec5_historical",
                regime="zodiac_408",
                arm="ct2_early_1x",
                key_seed=0,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=1,
                max_code_length=3,
                max_unit_length=1,
                reference_tag="english_lampeter_100k",
                group="sa-sensitivity",
                cell="zodiac_408",
                tables=("E3",),
                solver="ct2",
                sa=_ct2_cfg(sc, budget="1x", key_dist="language", use_nulls=False),
            ),
            RunJobSpec(
                run_id="p_e6_zodiac_mod_ct2_5x",
                section="sec5_historical",
                regime="zodiac_408",
                arm="ct2_modern_5x",
                key_seed=0,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="codes",
                null_rate=0.0,
                starts=1,
                max_code_length=3,
                max_unit_length=1,
                reference_tag="english_modern_100k",
                group="sa-sensitivity",
                cell="zodiac_408",
                tables=("E3",),
                solver="ct2",
                sa=_ct2_cfg(sc, budget="5x", key_dist="language", use_nulls=False),
            ),
        )
    )
    if sc.profile == "paper":
        jobs.extend(
            (
                RunJobSpec(
                    run_id="p_e6_zodiac_early_ctts_1x",
                    section="sec5_historical",
                    regime="zodiac_408",
                    arm="ctts_early_1x",
                    key_seed=0,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=1,
                    max_code_length=3,
                    max_unit_length=1,
                    reference_tag="english_lampeter_100k",
                    group="sa-sensitivity",
                    cell="zodiac_408",
                    tables=("E3",),
                    solver="ctts",
                    sa=_ctts_cfg(sc, budget="1x", max_homophones=7),
                ),
                RunJobSpec(
                    run_id="p_e6_zodiac_mod_ctts_1x",
                    section="sec5_historical",
                    regime="zodiac_408",
                    arm="ctts_modern_1x",
                    key_seed=0,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=1,
                    max_code_length=3,
                    max_unit_length=1,
                    reference_tag="english_modern_100k",
                    group="sa-sensitivity",
                    cell="zodiac_408",
                    tables=("E3",),
                    solver="ctts",
                    sa=_ctts_cfg(sc, budget="1x", max_homophones=7),
                ),
                RunJobSpec(
                    run_id="p_e6_zodiac_mod_ctts_5x",
                    section="sec5_historical",
                    regime="zodiac_408",
                    arm="ctts_modern_5x",
                    key_seed=0,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=1,
                    max_code_length=3,
                    max_unit_length=1,
                    reference_tag="english_modern_100k",
                    group="sa-sensitivity",
                    cell="zodiac_408",
                    tables=("E3",),
                    solver="ctts",
                    sa=_ctts_cfg(sc, budget="5x", max_homophones=7),
                ),
            )
        )
    return jobs


def _paper_sec61_job(j: RunJobSpec, sc: _ScaleConfig) -> RunJobSpec:
    is_ceva = j.regime in ("ceva", "ceva_francia346")
    is_germanc = j.regime in ("germanc_homophonic", "germanc_122")
    is_lamp = j.regime == "lampeter_null15"
    canon_regime = "ceva" if is_ceva else ("germanc_122" if is_germanc else j.regime)
    canon_cell = (
        "ceva"
        if is_ceva
        else ("G122" if is_germanc else ("B4" if is_lamp else j.regime))
    )
    if j.arm.startswith("eff_"):
        figs: tuple[str, ...] = ()
        tabs: tuple[str, ...] = ("E4_Eff",)
    else:
        figs = ("Fig4",)
        tabs = ()
    return replace(
        j,
        regime=canon_regime,
        group="ablation",
        cell=canon_cell,
        tables=tabs,
        figures=figs,
        max_code_length=4 if is_ceva else j.max_code_length,
        max_unit_length=4 if is_ceva else j.max_unit_length,
        max_updates=j.max_updates if j.max_updates is not None else sc.max_updates,
        wave_size=min(sc.wave_size, j.starts),
        total_codes=122 if is_germanc else j.total_codes,
        reference_tag="italian_tuscan_100k" if is_ceva else j.reference_tag,
        reference_word_cap=None if is_ceva else _REF_CAP_100K,
    )


def _verify_sec7_ablation_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    # Match headline_starts (16) so verify Figure 4 and Table E4 deltas join cleanly to B4.
    abl_tpl = RunJobSpec(
        run_id="",
        section="sec6_1_ablation",
        regime="lampeter_null15",
        arm="",
        key_seed=101,
        search_seed=DIAG_SEARCH_SEED,
        boundaries="hidden",
        null_rate=0.15,
        starts=sc.headline_starts,
        max_code_length=4,
        max_unit_length=4,
        max_updates=sc.max_updates,
        wave_size=min(sc.wave_size, sc.headline_starts),
        group="ablation",
        cell="B4",
        figures=("Fig4",),
        reference_word_cap=_REF_CAP_100K,
    )
    return [
        replace(abl_tpl, run_id="p_abl_b4_order2_k101", arm="order2", lm_order=2),
        replace(
            abl_tpl,
            run_id="p_abl_b4_pr1_off_k101",
            arm="pr1_off",
            regularization="none",
            constrain_mean_length=False,
            start_kind="width_stratified",
        ),
        replace(
            abl_tpl,
            run_id="p_abl_b4_scalar_pr1_k101",
            arm="scalar_pr1_stratified",
            mdl_length_scale=0.0,
            start_kind="width_stratified",
        ),
        replace(
            abl_tpl,
            run_id="p_abl_b4_flat_dir_k101",
            arm="mdl_flat_dirichlet",
            mdl_length_scale=1.0,
            start_kind="dirichlet",
        ),
        replace(
            abl_tpl,
            run_id="p_abl_b4_null0_k101",
            arm="fixed_null_0",
            null_prior=0.0,
            learn_null_fraction=False,
        ),
        replace(
            abl_tpl,
            run_id="p_abl_b4_eff_no_escape_k101",
            arm="eff_no_escape",
            zero_face_escape=False,
            tables=("E4_Eff",),
            figures=(),
        ),
        replace(
            abl_tpl,
            run_id="p_abl_b4_eff_pr1_inner5_k101",
            arm="eff_pr1_inner5",
            pr1_inner_steps=5,
            tables=("E4_Eff",),
            figures=(),
        ),
        replace(
            abl_tpl,
            run_id="p_abl_b4_eff_fixed_oracle_L_k101",
            arm="eff_fixed_oracle_L",
            mean_length_mode="oracle",
            start_kind="width_stratified",
            tables=("E4_Eff",),
            figures=(),
        ),
    ]


def _section7_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    if sc.profile == "paper":
        sec6 = build_section6_ablation_manifest(
            starts=sc.diagnostic_starts,
            ablation_starts=sc.headline_starts,
        )
        for j in sec6.jobs:
            if j.section == "sec6_1_ablation":
                if j.arm == "eff_full":
                    # Reuses canonical B4 headline fits (p_grid_b4_em_k101..k103) for AppC_Eff.
                    continue
                jobs.append(_paper_sec61_job(j, sc))
            elif j.section == "sec6_2_diag":
                jobs.append(
                    replace(
                        j,
                        group="search-diagnostic",
                        cell="B4" if j.regime == "lampeter_null15" else j.regime,
                        figures=("Fig5a",),
                        max_updates=sc.diag_max_updates,
                        wave_size=min(sc.wave_size, j.starts),
                        reference_word_cap=_REF_CAP_100K,
                    )
                )
            elif j.section == "sec6_3_boundary":
                jobs.append(
                    replace(
                        j,
                        group="operating-limit",
                        cell=j.run_id,
                        figures=("Fig5b",),
                        max_updates=sc.diag_max_updates,
                        wave_size=min(sc.wave_size, j.starts),
                        reference_word_cap=_REF_CAP_100K,
                    )
                )
    else:
        # Compact verify slice for Sec 7.1 (ablation + AppC_Eff), 7.2, 7.3
        jobs.extend(_verify_sec7_ablation_jobs(sc))
        jobs.extend(
            (
                RunJobSpec(
                    run_id="p_diag_b4_order6_auto_k101",
                    section="sec6_2_diag",
                    regime="lampeter_null15",
                    arm="known_key_em_order6_auto",
                    key_seed=101,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="hidden",
                    null_rate=0.15,
                    starts=2,
                    max_code_length=4,
                    max_unit_length=4,
                    max_updates=sc.max_updates,
                    mean_length_mode="auto",
                    wave_size=2,
                    group="search-diagnostic",
                    cell="B4",
                    figures=("Fig5a",),
                    reference_word_cap=_REF_CAP_100K,
                ),
                RunJobSpec(
                    run_id="p_diag_b4_order2_auto_k101",
                    section="sec6_2_diag",
                    regime="lampeter_null15",
                    arm="known_key_em_order2_auto",
                    key_seed=101,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="hidden",
                    null_rate=0.15,
                    starts=2,
                    max_code_length=4,
                    max_unit_length=4,
                    max_updates=sc.max_updates,
                    lm_order=2,
                    mean_length_mode="auto",
                    wave_size=2,
                    group="search-diagnostic",
                    cell="B4",
                    figures=("Fig5a",),
                    reference_word_cap=_REF_CAP_100K,
                ),
                RunJobSpec(
                    run_id="p_op_codes_real_h2_nv3_k301",
                    section="sec6_3_boundary",
                    regime="lampeter_operating_boundary",
                    arm="real",
                    key_seed=301,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=sc.diagnostic_starts,
                    max_code_length=4,
                    max_unit_length=4,
                    max_updates=sc.max_updates,
                    wave_size=sc.diagnostic_starts,
                    extra=json.dumps(
                        {"target_nv": 3.0, "homophony": 2, "shuffled": False, "boundaries": "codes"}
                    ),
                    group="operating-limit",
                    cell="codes_real_h2_nv3",
                    figures=("Fig5b",),
                    reference_word_cap=_REF_CAP_100K,
                ),
                RunJobSpec(
                    run_id="p_op_codes_shuf_h2_nv3_k301",
                    section="sec6_3_boundary",
                    regime="lampeter_operating_boundary",
                    arm="shuf",
                    key_seed=301,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=sc.diagnostic_starts,
                    max_code_length=4,
                    max_unit_length=4,
                    max_updates=sc.max_updates,
                    wave_size=sc.diagnostic_starts,
                    extra=json.dumps(
                        {"target_nv": 3.0, "homophony": 2, "shuffled": True, "boundaries": "codes"}
                    ),
                    group="operating-limit",
                    cell="codes_shuf_h2_nv3",
                    figures=("Fig5b",),
                    reference_word_cap=_REF_CAP_100K,
                ),
                RunJobSpec(
                    run_id="p_op_hidden_real_h2_nv3_k301",
                    section="sec6_3_boundary",
                    regime="lampeter_operating_boundary",
                    arm="real",
                    key_seed=301,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="hidden",
                    null_rate=0.0,
                    starts=sc.diagnostic_starts,
                    max_code_length=4,
                    max_unit_length=4,
                    max_updates=sc.max_updates,
                    wave_size=sc.diagnostic_starts,
                    extra=json.dumps(
                        {
                            "target_nv": 3.0,
                            "homophony": 2,
                            "shuffled": False,
                            "boundaries": "hidden",
                        }
                    ),
                    group="operating-limit",
                    cell="hidden_real_h2_nv3",
                    figures=("Fig5b",),
                    reference_word_cap=_REF_CAP_100K,
                ),
            )
        )

    # Dedicated Figure 5a 100-start (or 16-start in verify) scatter cohorts: 6-gram and 2-gram.
    for order in (6, 2):
        jobs.append(
            RunJobSpec(
                run_id=f"p_fig5a_scatter_b4_order{order}_k101",
                section="sec5_grade_a",
                regime="lampeter_null15",
                arm=f"scatter_order{order}",
                key_seed=101,
                search_seed=DIAG_SEARCH_SEED,
                boundaries="hidden",
                null_rate=0.15,
                starts=sc.scatter_starts,
                max_code_length=4,
                max_unit_length=4,
                max_updates=sc.diag_max_updates,
                lm_order=order,
                mean_length_mode="auto",
                wave_size=min(sc.wave_size, sc.scatter_starts),
                group="search-diagnostic",
                cell="B4",
                figures=("Fig5a",),
                solver="joint-em",
                reference_word_cap=_REF_CAP_100K,
                scatter_starts=sc.scatter_starts,
            )
        )
    return jobs


def _budget_sensitivity_jobs(sc: _ScaleConfig) -> list[RunJobSpec]:
    """Build separately labeled 1,000-start x 1,000-update budget sensitivity checks.

    Excluded from pooled headline means and permutation ranks (``tables=('AppC_Sens',)``).
    """
    sens_starts = PAPER_SENSITIVITY_STARTS if sc.profile == "paper" else sc.headline_starts
    sens_upd = sc.diag_max_updates
    sens_wave = min(sc.wave_size, sens_starts)
    b4 = RunJobSpec(
        run_id="p_sens_b4_k101_1k",
        section="sec5_grade_a",
        regime="lampeter_null15",
        arm="sensitivity_1k",
        key_seed=101,
        search_seed=DIAG_SEARCH_SEED,
        boundaries="hidden",
        null_rate=0.15,
        starts=sens_starts,
        max_code_length=4,
        max_unit_length=4,
        max_updates=sens_upd,
        wave_size=sens_wave,
        group="budget-sensitivity",
        cell="B4",
        tables=("E4_Sens",),
        figures=(),
        solver="joint-em",
        reference_word_cap=_REF_CAP_100K,
        grade_replay_starts=True,
    )
    if sc.profile == "verify":
        return [b4]
    return [
        b4,
        RunJobSpec(
            run_id="p_sens_g122_k201_1k",
            section="sec5_grade_a",
            regime="germanc_122",
            arm="sensitivity_1k",
            key_seed=201,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="codes",
            null_rate=0.0,
            starts=sens_starts,
            max_code_length=3,
            max_unit_length=1,
            max_updates=sens_upd,
            wave_size=sens_wave,
            group="budget-sensitivity",
            cell="G122",
            tables=("E4_Sens",),
            figures=(),
            solver="joint-em",
            total_codes=122,
            reference_word_cap=_REF_CAP_100K,
            grade_replay_starts=True,
        ),
        RunJobSpec(
            run_id="p_sens_ceva_1k",
            section="sec5_historical",
            regime="ceva",
            arm="sensitivity_1k",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=0.0,
            starts=sens_starts,
            max_code_length=4,
            max_unit_length=4,
            max_updates=sens_upd,
            wave_size=sens_wave,
            reference_tag="italian_tuscan_100k",
            group="budget-sensitivity",
            cell="ceva",
            tables=("E4_Sens",),
            figures=(),
            solver="joint-em",
            grade_replay_starts=True,
        ),
        RunJobSpec(
            run_id="p_sens_cosimo_1k",
            section="sec5_historical",
            regime="cosimo_1538",
            arm="sensitivity_1k",
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=0.0,
            starts=sens_starts,
            max_code_length=4,
            max_unit_length=4,
            max_updates=sens_upd,
            wave_size=sens_wave,
            reference_tag="italian_tuscan_100k",
            group="budget-sensitivity",
            cell="cosimo_1538",
            tables=("E4_Sens",),
            figures=(),
            solver="joint-em",
            grade_replay_starts=False,
        ),
    ]


def build_paper_plan(
    profile: Literal["paper", "verify"] = "paper",
    *,
    include_optional: Sequence[str] = (),
) -> ReproPlan:
    """Build the complete 16-group replication plan for ``paper`` or ``verify``.

    Pass ``include_optional=("lampeter6-refcap",)`` to append the conditional 3-key
    Lampeter 6 ``18,720``-word reference sensitivity check.

    Examples:
        >>> p = build_paper_plan("verify")
        >>> p.profile, len({j.run_id for j in p.jobs}) == len(p.jobs)
        ('verify', True)
        >>> len({j.group for j in p.jobs})
        16
    """
    sc = _scale_for(profile)
    jobs: list[RunJobSpec] = [
        *_lampeter_grid_jobs(sc),
        *_lampeter_baseline_jobs(sc),
        *_hard_controls_jobs(sc),
        *_germanc_jobs(sc),
        *_noise_jobs(sc),
        *_historical_b_jobs(sc),
        *_archival_kp1_jobs(sc),
        *_classic_kp_jobs(sc),
        *_historical_c_jobs(sc),
        *_negative_and_anchor_jobs(sc),
        *_sa_sensitivity_jobs(sc),
        *_section7_jobs(sc),
        *_budget_sensitivity_jobs(sc),
    ]
    for opt in include_optional:
        if opt == "lampeter6-refcap":
            jobs.extend(build_lampeter6_refcap_jobs(profile))
        else:
            valid_opt = ", ".join(OPTIONAL_GROUPS)
            raise ValueError(f"Unknown optional group {opt!r}; valid optional groups: {valid_opt}")
    seen: set[str] = set()
    for job in jobs:
        if job.run_id in seen:
            raise AssertionError(f"Duplicate run_id in {profile} plan: {job.run_id}")
        seen.add(job.run_id)
    return ReproPlan(
        profile=profile,
        headline_starts=sc.headline_starts,
        diagnostic_starts=sc.diagnostic_starts,
        max_updates=sc.max_updates,
        lampeter_events=sc.lampeter_events,
        germanc_events=sc.germanc_events,
        slice_naibbe=(profile == "verify"),
        lm_order_cap=6,
        lm_max_states=1024,
        jobs=tuple(jobs),
    )


# === Selective filters and overrides ===


def parse_csv_tokens(raw_values: Sequence[str] | None) -> tuple[str, ...]:
    """Split comma-separated CLI flag values into trimmed non-empty tokens.

    Examples:
        >>> parse_csv_tokens(["a,b", " c "])
        ('a', 'b', 'c')
    """
    if not raw_values:
        return ()
    out: list[str] = []
    for item in raw_values:
        for part in item.split(","):
            s = part.strip()
            if s:
                out.append(s)
    return tuple(out)


def parse_int_ranges(raw_values: Sequence[str] | None) -> frozenset[int]:
    """Parse integers and inclusive ``lo..hi[/step]`` ranges into a frozenset.

    Examples:
        >>> sorted(parse_int_ranges(["101..103", "201"]))
        [101, 102, 103, 201]
        >>> sorted(parse_int_ranges(["0..20/10"]))
        [0, 10, 20]
    """
    out: set[int] = set()
    for tok in parse_csv_tokens(raw_values):
        if ".." in tok:
            step = 1
            body = tok
            if "/" in tok:
                body, step_s = tok.split("/", 1)
                step = int(step_s)
            lo_s, hi_s = body.split("..", 1)
            lo, hi = int(lo_s), int(hi_s)
            if step <= 0 or hi < lo:
                raise ValueError(f"Invalid integer range: {tok!r}")
            out.update(range(lo, hi + 1, step))
        else:
            out.add(int(tok))
    return frozenset(out)


def parse_noise_rates(raw_values: Sequence[str] | None) -> frozenset[int]:
    """Parse noise rates accepting integer percents (``15``, ``0..50/5``) or floats (``0.15``).

    Examples:
        >>> sorted(parse_noise_rates(["0.15", "50"]))
        [15, 50]
    """
    out: set[int] = set()
    for tok in parse_csv_tokens(raw_values):
        if ".." in tok:
            out.update(parse_int_ranges([tok]))
        elif "." in tok:
            val = float(tok)
            pct = round(val * 100.0) if val <= 1.0 else round(val)
            out.add(pct)
        else:
            out.add(int(tok))
    return frozenset(out)


def resolve_table_alias(raw: str) -> str:
    """Resolve a table label or short alias to its canonical table key.

    Examples:
        >>> resolve_table_alias("grade-a"), resolve_table_alias("T2")
        ('T2_A', 'T2_B')
    """
    key = raw.strip().lower()
    if key in TABLE_ALIASES:
        return TABLE_ALIASES[key]
    valid = ", ".join(sorted(set(TABLE_ALIASES.values())))
    raise ValueError(f"Unknown table selector {raw!r}; valid tables: {valid}")


def resolve_figure_alias(raw: str) -> str:
    """Resolve a figure label or short alias to its canonical figure key.

    Examples:
        >>> resolve_figure_alias("noise-robustness"), resolve_figure_alias("Fig4")
        ('FigE1', 'Fig4')
    """
    key = raw.strip().lower()
    if key in FIGURE_ALIASES:
        return FIGURE_ALIASES[key]
    valid = ", ".join(sorted(set(FIGURE_ALIASES.values())))
    raise ValueError(f"Unknown figure selector {raw!r}; valid figures: {valid}")


@define(frozen=True, slots=True)
class SelectionCriteria:
    """Selective filters intersecting across flags and unioning within each flag."""

    groups: tuple[str, ...] = ()
    tables: tuple[str, ...] = ()
    figures: tuple[str, ...] = ()
    ciphers: tuple[str, ...] = ()
    solvers: tuple[str, ...] = ()
    arms: tuple[str, ...] = ()
    keys: frozenset[int] = frozenset()
    seeds: frozenset[int] = frozenset()
    noise_rates: frozenset[int] = frozenset()
    budgets: tuple[str, ...] = ()
    kps: frozenset[int] = frozenset()
    replicates: tuple[str, ...] = ()
    run_ids: tuple[str, ...] = ()


def _match_any_glob(value: str, patterns: Sequence[str]) -> bool:
    low = value.lower()
    return any(fnmatch.fnmatchcase(low, p.lower()) for p in patterns)


def _match_replicate(job: RunJobSpec, specs: Sequence[str]) -> bool:
    if not specs:
        return True
    want_intact = any(s.lower() == "intact" for s in specs)
    want_ints = parse_int_ranges([s for s in specs if s.lower() != "intact"])
    if job.replicate is None:
        return want_intact
    return job.replicate in want_ints


def _match_budget(job: RunJobSpec, budgets: Sequence[str]) -> bool:
    if not budgets:
        return True
    if job.sa is None:
        return False
    return job.sa.budget in budgets


def _job_matches(
    job: RunJobSpec,
    crit: SelectionCriteria,
    *,
    resolved_tables: frozenset[str],
    resolved_figures: frozenset[str],
) -> bool:
    if crit.groups and job.group not in crit.groups:
        return False
    if resolved_tables and not (resolved_tables & frozenset(job.tables)):
        return False
    if resolved_figures and not (resolved_figures & frozenset(job.figures)):
        return False
    if crit.ciphers and not (
        _match_any_glob(job.regime, crit.ciphers) or _match_any_glob(job.cell, crit.ciphers)
    ):
        return False
    if crit.solvers and job.solver not in crit.solvers:
        return False
    if crit.arms and not _match_any_glob(job.arm, crit.arms):
        return False
    return _job_matches_numeric(job, crit)


def _job_matches_numeric(job: RunJobSpec, crit: SelectionCriteria) -> bool:
    if crit.keys and job.key_seed not in crit.keys:
        return False
    if crit.seeds and job.search_seed not in crit.seeds:
        return False
    if crit.noise_rates and job.noise_rate_pct not in crit.noise_rates:
        return False
    if crit.budgets and not _match_budget(job, crit.budgets):
        return False
    if crit.kps and job.max_unit_length not in crit.kps:
        return False
    if crit.replicates and not _match_replicate(job, crit.replicates):
        return False
    return not (crit.run_ids and not _match_any_glob(job.run_id, crit.run_ids))


def select_jobs(plan: ReproPlan, criteria: SelectionCriteria) -> tuple[RunJobSpec, ...]:
    """Filter ``plan.jobs`` using ``criteria``, validating known selector names first.

    Examples:
        >>> p = build_paper_plan("verify")
        >>> sel = select_jobs(p, SelectionCriteria(groups=("germanc",), solvers=("ct2",)))
        >>> len(sel) >= 2 and all(j.solver == "ct2" for j in sel)
        True
    """
    valid_groups = frozenset(ALL_GROUPS) | frozenset(OPTIONAL_GROUPS)
    for g in criteria.groups:
        if g not in valid_groups:
            raise ValueError(f"Unknown group {g!r}; valid groups: {', '.join(ALL_GROUPS)}")
    valid_solvers: frozenset[SolverId] = frozenset(("joint-em", "ct2", "ctts"))
    for s in criteria.solvers:
        if s not in valid_solvers:
            raise ValueError(f"Unknown solver {s!r}; valid solvers: joint-em, ct2, ctts")
    resolved_tables = frozenset(resolve_table_alias(t) for t in criteria.tables)
    resolved_figures = frozenset(resolve_figure_alias(f) for f in criteria.figures)
    return tuple(
        j
        for j in plan.jobs
        if _job_matches(
            j,
            criteria,
            resolved_tables=resolved_tables,
            resolved_figures=resolved_figures,
        )
    )


def _override_one_job(
    job: RunJobSpec,
    *,
    starts: int | None,
    max_updates: int | None,
    noise_seed: int | None,
) -> RunJobSpec:
    j = job
    preserve_starts = is_cpu_only_em_job(j) or (
        j.section == "sec6_2_diag" and j.arm.startswith("known_key_em_")
    )
    if starts is not None and j.solver == "joint-em" and not preserve_starts:
        j = replace(
            j,
            starts=starts,
            wave_size=min(j.wave_size, starts),
            scatter_starts=min(j.scatter_starts, starts) if j.scatter_starts > 0 else 0,
        )
    if max_updates is not None and j.solver == "joint-em" and not is_cpu_only_em_job(j):
        j = replace(j, max_updates=max_updates)
    if noise_seed is not None and j.noise_rate_pct > 0:
        j = replace(j, noise_seed=noise_seed)
    return j


def apply_overrides(
    jobs: Sequence[RunJobSpec],
    *,
    starts: int | None = None,
    max_updates: int | None = None,
    shuffles: int | None = None,
    noise_seed: int | None = None,
) -> tuple[RunJobSpec, ...]:
    """Apply explicit runtime overrides cleanly to selected jobs.

    Preserves zero-fit ``known_key`` oracles (1 start, 0 updates) and two-start
    seeded Section 6.2 trajectories so diagnostic contracts stay intact.

    Examples:
        >>> p = build_paper_plan("verify")
        >>> sel = select_jobs(p, SelectionCriteria(groups=("germanc",), solvers=("joint-em",)))
        >>> out = apply_overrides(sel, starts=32, max_updates=50)
        >>> all(j.starts == 32 and j.max_updates == 50 for j in out)
        True
    """
    if shuffles is not None:
        max_rep = max((j.replicate for j in jobs if j.replicate is not None), default=-1)
        if max_rep >= 0 and shuffles > max_rep + 1:
            raise ValueError(
                f"Requested --shuffles {shuffles} exceeds planned replicates ({max_rep + 1}); "
                "use --profile paper for up to 19 replicates."
            )
    return tuple(
        _override_one_job(job, starts=starts, max_updates=max_updates, noise_seed=noise_seed)
        for job in jobs
        if not (shuffles is not None and job.replicate is not None and job.replicate >= shuffles)
    )


# === Cost estimation ===


@define(frozen=True, slots=True)
class PlanEstimate:
    """Estimated compute seconds, wall time, and Modal USD spend for a job slice."""

    total_jobs: int
    em_jobs: int
    ct2_jobs: int
    ctts_jobs: int
    est_gpu_seconds: float
    est_cpu_seconds: float
    est_wall_seconds: float
    est_usd: float


def is_cpu_only_em_job(job: RunJobSpec) -> bool:
    """Return True for zero-fit ``known_key`` oracle controls routed directly to local CPU.

    Examples:
        >>> p = build_paper_plan("verify")
        >>> any(is_cpu_only_em_job(j) for j in p.jobs)
        True
    """
    return job.solver == "joint-em" and job.arm == "known_key"


def _em_per_1k_1k_seconds(job: RunJobSpec) -> float:
    if job.regime == "lampeter7":
        return 5_600.0 if job.boundaries == "hidden" else 520.0
    if job.regime == "lampeter6":
        return 4_200.0 if job.boundaries == "hidden" else 420.0
    if job.regime == "pallotto_1628" and job.boundaries == "hidden":
        return 5_200.0
    if job.regime == "ceva" and job.boundaries == "hidden":
        return 2_960.0
    if (
        job.regime in ("cosimo_1538", "morosini", "francia32", "nunzio_1736", "acciaiuoli_1757")
        and job.boundaries == "hidden"
    ) or job.regime in ("copiale", "borg", "bazin"):
        return 1_450.0
    return 1_050.0 if job.boundaries == "hidden" else 210.0


def _estimate_one_job_seconds(job: RunJobSpec) -> float:
    if job.solver == "ctts":
        sa_c = job.sa if isinstance(job.sa, CttsSettings) else CttsSettings()
        return float(sa_c.seconds * sa_c.runs) + 6.0 * float(sa_c.runs)
    if job.solver == "ct2":
        sa_2 = job.sa if isinstance(job.sa, Ct2Settings) else Ct2Settings()
        total_steps = float(sa_2.steps * sa_2.restarts)
        # Empirically ~2.5M SA steps/sec on 4 vCPU + ~4s n-gram build overhead.
        return total_steps / 2_500_000.0 + 5.0
    if is_cpu_only_em_job(job):
        return 2.0
    # Calibrated to live H100 FP64 Tensor-Core auto-wave benchmarks (Dec 2026).
    upd = float(job.max_updates if job.max_updates is not None else PAPER_MAX_UPDATES)
    per_1k_1k = _em_per_1k_1k_seconds(job)
    ord_scale = 0.65 if job.lm_order <= 2 else 1.0
    pr1_scale = 1.0 + 0.55 * max(0, int(job.pr1_inner_steps) - 1)
    mode_scale = 0.75 if job.regularization == "none" else 1.0
    fit_s = (
        per_1k_1k
        * (float(job.starts) / 1000.0)
        * (upd / 1000.0)
        * ord_scale
        * pr1_scale
        * mode_scale
    )
    return max(2.0, fit_s + 2.0)


def _pool_wall_seconds(
    secs: Sequence[float],
    *,
    max_workers: int,
    cold_per_worker: float,
    is_modal: bool,
) -> tuple[float, int]:
    if not secs:
        return 0.0, 0
    if not is_modal:
        tot = sum(secs)
        return tot, math.ceil(tot)
    pool_w = max(1, min(max_workers, len(secs)))
    cold = cold_per_worker * float(pool_w)
    tot = sum(secs) + cold
    lb = max(secs) + cold_per_worker
    return tot, max(math.ceil(tot / float(pool_w)), math.ceil(lb))


def estimate_plan(
    jobs: Sequence[RunJobSpec],
    *,
    backend: str = "modal",
    max_workers: int = 4,
) -> PlanEstimate:
    """Estimate compute seconds, parallel wall time, and USD cost before dispatch.

    Local backends execute serially (1 worker). Modal executes EM, CT2, and CTTS pools
    with effective concurrency capped by pending jobs in each pool and wall time bounded
    below by the longest single job plus cold start.

    Examples:
        >>> p = build_paper_plan("verify")
        >>> est = estimate_plan(p.jobs, backend="modal", max_workers=4)
        >>> est.total_jobs == len(p.jobs) and est.est_usd > 0.0
        True
    """
    em_secs: list[float] = []
    ct2_secs: list[float] = []
    ctts_secs: list[float] = []
    oracle_secs: list[float] = []
    for j in jobs:
        sec = _estimate_one_job_seconds(j)
        if j.solver == "joint-em" and not is_cpu_only_em_job(j):
            em_secs.append(sec)
        elif j.solver == "joint-em":
            oracle_secs.append(sec)
        elif j.solver == "ct2":
            ct2_secs.append(sec)
        elif j.solver == "ctts":
            ctts_secs.append(sec)
    workers = max(1, max_workers)
    is_modal = backend.startswith("modal")
    tot_gpu, em_wall = _pool_wall_seconds(
        em_secs, max_workers=workers, cold_per_worker=15.0, is_modal=is_modal
    )
    tot_ct2, ct2_wall = _pool_wall_seconds(
        ct2_secs, max_workers=workers, cold_per_worker=12.0, is_modal=is_modal
    )
    tot_ctts, ctts_wall = _pool_wall_seconds(
        ctts_secs, max_workers=workers, cold_per_worker=12.0, is_modal=is_modal
    )
    oracle_cpu_s = sum(oracle_secs)
    oracle_wall = math.ceil(oracle_cpu_s) if oracle_secs else 0
    cloud_cpu = tot_ct2 + tot_ctts
    tot_cpu = cloud_cpu + oracle_cpu_s
    usd = (tot_gpu * _H100_USD_PER_SEC + cloud_cpu * _CPU4_USD_PER_SEC) if is_modal else 0.0
    wall_s = em_wall + ct2_wall + ctts_wall + oracle_wall
    return PlanEstimate(
        total_jobs=len(jobs),
        em_jobs=len(em_secs),
        ct2_jobs=len(ct2_secs),
        ctts_jobs=len(ctts_secs),
        est_gpu_seconds=round(tot_gpu, 1),
        est_cpu_seconds=round(tot_cpu, 1),
        est_wall_seconds=float(wall_s),
        est_usd=round(usd, 3),
    )
