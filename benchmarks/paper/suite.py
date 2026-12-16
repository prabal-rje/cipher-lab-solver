"""Deterministic manifest planner and atomic endpoint store for Sections 5 and 6.

Generates complete, zero-spend JSONL run manifests covering:
- Section 5 Grade-A paired Lampeter controls and GerManC homophonic controls.
- Section 6.1 three-column ablation matrix (including matched-topology null ablations,
  automatic vs exact mean-length sensitivity).
- Section 6.2 known-key before/after EM diagnostics on order-6 and order-2 regimes.
- Section 6.3 empirical operating-boundary sweep (90 cohorts by default).

Also provides atomic cohort endpoint persistence so paid runs can skip completed fits
and Section 6.1 restart/selection comparisons replay strictly offline with zero refits.

File map:
- Typed records: ``RunJobSpec``, ``SuiteManifest``.
- Manifest builders: ``build_section6_ablation_manifest``, ``build_full_paper_manifest``,
  ``write_manifest``.
- Atomic endpoint store: ``save_cohort_endpoints``, ``load_cohort_endpoints``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

import torch
from attrs import asdict, define
from attrs import evolve as replace

from cipher_methods.fast_gpu.sdk import CipherSolution

from .controls import ControlDataset
from .operating_boundary import (
    OperatingBoundarySpec,
    enumerate_operating_boundary_manifest,
)

# === Typed records ===

type SectionTag = Literal[
    "sec5_grade_a",
    "sec5_historical",
    "sec6_1_ablation",
    "sec6_2_diag",
    "sec6_3_boundary",
]
type ReproProfile = Literal["smoke", "mini", "candidate-c", "paper", "verify"]
type SolverId = Literal["joint-em", "ct2", "ctts"]

HEADLINE_STARTS: Final[int] = 1_000
DIAGNOSTIC_STARTS: Final[int] = 100
SINGLE_PASSAGE_WAVE_CAP: Final[int] = 125
SFORZA_R5521_JUMBLES: Final[int] = 19

LAMPETER_KEY_SEEDS: Final[tuple[int, ...]] = (101, 102, 103, 104, 105, 106)
LAMPETER_SEARCH_SEEDS: Final[tuple[int, ...]] = (11,)
DIAG_SEARCH_SEED: Final[int] = 11
GERMANC_KEY_SEEDS: Final[tuple[int, ...]] = (201, 202, 203)


@define(frozen=True, slots=True)
class Ct2Settings:
    """Typed settings for one CrypTool 2 simulated-annealing baseline job."""

    ngram_order: int = 5
    use_nulls: bool = False
    null_max: int = 2
    key_dist: Literal["language", "uniform"] = "language"
    homophonicity: int = 2
    steps: int = 500_000
    restarts: int = 100
    start_temp: float = 15_000.0
    keylength_factor: float = 1.3
    threads: int = 4
    budget: Literal["1x", "5x"] = "1x"


@define(frozen=True, slots=True)
class CttsSettings:
    """Typed settings for one CrypTool CTTS simulated-annealing baseline job."""

    ngram_order: int = 5
    max_homophones: int = 7
    seconds: int = 60
    threads: int = 4
    budget: Literal["1x", "5x", "3x5x"] = "1x"
    runs: int = 1


@define(frozen=True, slots=True)
class RunJobSpec:
    """One self-contained solver or diagnostic job entry in ``runs.jsonl``."""

    run_id: str
    section: SectionTag
    regime: str
    arm: str
    key_seed: int
    search_seed: int
    boundaries: Literal["hidden", "codes"]
    null_rate: float
    starts: int
    max_code_length: int = 8
    max_unit_length: int = 8
    max_updates: int | None = None
    lm_order: int = 6
    regularization: Literal["pr1", "none"] = "pr1"
    constrain_mean_length: bool = True
    mean_length_mode: Literal["auto", "oracle", "scale_08", "scale_12"] = "auto"
    allow_nulls: bool = True
    null_prior: float = 0.05
    learn_null_fraction: bool = True
    zero_face_escape: bool = True
    start_kind: Literal["auto", "dirichlet", "width_stratified"] = "auto"
    mdl_length_scale: float = 1.0
    pr1_inner_steps: int = 1
    homophonic_warmstart: bool = False
    code_oov_policy: Literal["legacy", "reserved"] = "reserved"
    wave_size: int = 100
    num_shuffles: int = 0
    reference_tag: str = ""
    extra: str = ""
    group: str = ""
    cell: str = ""
    tables: tuple[str, ...] = ()
    figures: tuple[str, ...] = ()
    solver: SolverId = "joint-em"
    sa: Ct2Settings | CttsSettings | None = None
    noise_rate_pct: int = 0
    noise_seed: int = 17
    replicate: int | None = None
    total_codes: int | None = None
    single_letter: bool = False
    event_counts: tuple[int, int, int] | None = None
    reference_word_cap: int | None = None
    scatter_starts: int = 0
    grade_replay_starts: bool = False
    segmenter_policy: Literal["fixed_96", "auto", "fixed_192", "mdl", "ctts_cap"] = "fixed_96"
    train_nonnull_events: int | None = None
    use_dev_pool: bool = False


@define(frozen=True, slots=True)
class ReproPlan:
    """Self-contained replication manifest and execution metadata."""

    profile: ReproProfile
    headline_starts: int
    diagnostic_starts: int
    max_updates: int | None
    lampeter_events: tuple[int, int, int]
    germanc_events: tuple[int, int, int]
    slice_naibbe: bool
    lm_order_cap: int
    lm_max_states: int
    jobs: tuple[RunJobSpec, ...]


@define(frozen=True, slots=True)
class SuiteManifest:
    """Complete deterministic benchmark run manifest grouped by section."""

    jobs: tuple[RunJobSpec, ...]

    def counts_by_section(self) -> dict[str, int]:
        """Count planned jobs per paper section."""
        out: dict[str, int] = {}
        for job in self.jobs:
            out[job.section] = out.get(job.section, 0) + 1
        return out


# === Manifest builders ===


def _single_wave(starts: int) -> int:
    return min(max(1, starts), SINGLE_PASSAGE_WAVE_CAP)


def _lampeter_sec5_jobs(starts: int) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    for null_rate in (0.0, 0.15):
        ntag = f"null{round(null_rate * 100)}"
        for ks in LAMPETER_KEY_SEEDS:
            for ss in LAMPETER_SEARCH_SEEDS:
                arm_specs: tuple[tuple[str, Literal["hidden", "codes"], int], ...] = (
                    ("joint_em", "hidden", 4),
                    ("seg_unigram", "codes", 4),
                    ("seg_bpe", "codes", 4),
                    ("sp_unigram_std", "codes", 16),
                    ("sp_unigram_w4", "codes", 4),
                    ("sp_bpe_std", "codes", 16),
                    ("sp_bpe_w4", "codes", 4),
                    ("known_boundaries", "codes", 4),
                    ("known_key", "hidden", 4),
                )
                for arm, bmode, max_c in arm_specs:
                    jobs.append(
                        RunJobSpec(
                            run_id=f"sec5_lamp_{ntag}_{arm}_k{ks}_s{ss}",
                            section="sec5_grade_a",
                            regime=f"lampeter_{ntag}",
                            arm=arm,
                            key_seed=ks,
                            search_seed=ss,
                            boundaries=bmode,
                            null_rate=null_rate,
                            starts=starts,
                            max_code_length=max_c,
                            max_unit_length=4,
                            wave_size=_single_wave(starts),
                        )
                    )
    return jobs


def _germanc_sec5_jobs(starts: int) -> list[RunJobSpec]:
    return [
        RunJobSpec(
            run_id=f"sec5_germanc_joint_k{ks}_s{DIAG_SEARCH_SEED}",
            section="sec5_grade_a",
            regime="germanc_homophonic",
            arm="joint_em",
            key_seed=ks,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="codes",
            null_rate=0.0,
            starts=starts,
            max_code_length=3,
            max_unit_length=1,
            wave_size=_single_wave(starts),
        )
        for ks in GERMANC_KEY_SEEDS
    ]


def _historical_sec5_jobs(starts: int) -> list[RunJobSpec]:
    """Candidate-C Section 5 archival Grade B, Grade C (+19 jumbles), and negative controls."""
    specs: tuple[tuple[str, str, str, Literal["hidden", "codes"], str, int, int, int], ...] = (
        ("sec5_hist_morosini", "morosini", "grade_b", "hidden", "italian_tuscan_100k", 0, 8, 8),
        ("sec5_hist_ceva", "ceva", "grade_b", "hidden", "italian_tuscan_100k", 0, 8, 8),
        ("sec5_hist_francia32", "francia32", "grade_b", "hidden", "italian_tuscan_100k", 0, 8, 8),
        (
            "sec5_hist_sforza_r5488",
            "sforza_r5488",
            "grade_b",
            "codes",
            "italian_tuscan_100k",
            0,
            8,
            8,
        ),
        (
            "sec5_hist_sforza_r5579",
            "sforza_r5579",
            "grade_b",
            "codes",
            "italian_tuscan_100k",
            0,
            8,
            8,
        ),
        ("sec5_hist_bazin", "bazin", "grade_b", "codes", "french_historical_100k", 0, 8, 8),
        ("sec5_hist_zodiac408", "zodiac_408", "grade_b", "codes", "english_lampeter_100k", 0, 8, 8),
        ("sec5_hist_copiale", "copiale", "grade_b", "codes", "german_germanc_100k", 0, 12, 1),
        ("sec5_hist_borg", "borg", "grade_b", "codes", "latin_library_100k", 0, 2, 1),
        (
            "sec5_hist_sforza_r5521_p2",
            "sforza_r5521_p2",
            "grade_c",
            "codes",
            "italian_tuscan_100k",
            SFORZA_R5521_JUMBLES,
            8,
            8,
        ),
        (
            "sec5_hist_cosimo_1538",
            "cosimo_1538",
            "grade_c",
            "hidden",
            "italian_tuscan_100k",
            SFORZA_R5521_JUMBLES,
            8,
            8,
        ),
        (
            "sec5_hist_branicki_446",
            "branicki_446",
            "grade_c",
            "codes",
            "french_historical_100k",
            SFORZA_R5521_JUMBLES,
            8,
            8,
        ),
        (
            "sec5_neg_ceva_sanudo",
            "ceva",
            "neg_language",
            "hidden",
            "italian_sanudo_100k",
            0,
            8,
            8,
        ),
        (
            "sec5_neg_ceva_french",
            "ceva",
            "neg_language",
            "hidden",
            "french_historical_100k",
            0,
            8,
            8,
        ),
        (
            "sec5_neg_ceva_lowref_1k",
            "ceva",
            "neg_low_ref",
            "hidden",
            "italian_tuscan_1k",
            0,
            8,
            8,
        ),
        ("sec5_neg_biglia", "biglia", "neg_polyphony", "hidden", "italian_tuscan_100k", 0, 8, 8),
    )
    return [
        RunJobSpec(
            run_id=rid,
            section="sec5_historical",
            regime=reg,
            arm=arm,
            key_seed=0,
            search_seed=DIAG_SEARCH_SEED,
            boundaries=bmode,
            null_rate=0.0,
            starts=starts,
            max_code_length=max_c,
            max_unit_length=max_u,
            wave_size=min(starts, 100),
            num_shuffles=shuf,
            reference_tag=ref_tag,
        )
        for rid, reg, arm, bmode, ref_tag, shuf, max_c, max_u in specs
    ]


def _lampeter_sec6_1_jobs(
    ablation_starts: int, *, eff_starts: int
) -> list[RunJobSpec]:
    """Unconfounded Lampeter 5 accuracy and efficiency ablations."""
    jobs: list[RunJobSpec] = []
    eff_keys: tuple[int, ...] = (101, 102, 103)
    abl_wave = min(ablation_starts, 100)
    eff_wave = min(eff_starts, 100)
    for ks in LAMPETER_KEY_SEEDS:
        tpl = RunJobSpec(
            run_id="",
            section="sec6_1_ablation",
            regime="lampeter_null15",
            arm="",
            key_seed=ks,
            search_seed=DIAG_SEARCH_SEED,
            boundaries="hidden",
            null_rate=0.15,
            starts=ablation_starts,
            max_code_length=4,
            max_unit_length=4,
            wave_size=abl_wave,
        )
        # Appendix C efficiency contrast arms run at matched budget on k101..103.
        if ks in eff_keys:
            eff_tpl = replace(tpl, starts=eff_starts, wave_size=eff_wave)
            jobs.extend(
                (
                    replace(eff_tpl, run_id=f"sec61_eff_lamp15_full_k{ks}", arm="eff_full"),
                    replace(
                        eff_tpl,
                        run_id=f"sec61_eff_lamp15_no_escape_k{ks}",
                        arm="eff_no_escape",
                        zero_face_escape=False,
                    ),
                    replace(
                        eff_tpl,
                        run_id=f"sec61_eff_lamp15_pr1_inner5_k{ks}",
                        arm="eff_pr1_inner5",
                        pr1_inner_steps=5,
                    ),
                    replace(
                        eff_tpl,
                        run_id=f"sec61_eff_lamp15_fixed_oracle_L_k{ks}",
                        arm="eff_fixed_oracle_L",
                        mean_length_mode="oracle",
                        start_kind="width_stratified",
                    ),
                )
            )
        jobs.extend(
            (
                replace(tpl, run_id=f"sec61_lamp15_order2_k{ks}", arm="order2", lm_order=2),
                replace(
                    tpl,
                    run_id=f"sec61_lamp15_nopr1_k{ks}",
                    arm="pr1_off",
                    regularization="none",
                    constrain_mean_length=False,
                    start_kind="width_stratified",
                ),
                replace(
                    tpl,
                    run_id=f"sec61_lamp15_scalar_pr1_k{ks}",
                    arm="scalar_pr1_stratified",
                    mdl_length_scale=0.0,
                    start_kind="width_stratified",
                ),
                replace(
                    tpl,
                    run_id=f"sec61_lamp15_flat_dir_k{ks}",
                    arm="mdl_flat_dirichlet",
                    mdl_length_scale=1.0,
                    start_kind="dirichlet",
                ),
                replace(
                    tpl,
                    run_id=f"sec61_lamp15_null0_k{ks}",
                    arm="fixed_null_0",
                    null_prior=0.0,
                    learn_null_fraction=False,
                ),
            )
        )
    return jobs


def _other_regimes_sec6_1_jobs(starts: int) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    w_sz = min(starts, 100)
    # Given-code GerManC 2 control across all 3 keys (201..203): order2 + pr1_off
    # (Section 5 headline runs supply the matched-budget No-change references).
    germanc_specs: tuple[tuple[str, int, Literal["pr1", "none"]], ...] = (
        ("order2", 2, "pr1"),
        ("pr1_off", 6, "none"),
    )
    for ks in GERMANC_KEY_SEEDS:
        for arm, lm_ord, reg in germanc_specs:
            jobs.append(
                RunJobSpec(
                    run_id=f"sec61_germanc_{arm}_k{ks}",
                    section="sec6_1_ablation",
                    regime="germanc_122",
                    arm=arm,
                    key_seed=ks,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="codes",
                    null_rate=0.0,
                    starts=starts,
                    max_code_length=3,
                    max_unit_length=1,
                    lm_order=lm_ord,
                    regularization=reg,
                    constrain_mean_length=(reg == "pr1"),
                    total_codes=122,
                    wave_size=w_sz,
                )
            )
    # Hidden Ceva (R75 + R5635): 5 unconfounded accuracy ablations at matched headline starts.
    ceva_tpl = RunJobSpec(
        run_id="",
        section="sec6_1_ablation",
        regime="ceva_francia346",
        arm="",
        key_seed=0,
        search_seed=DIAG_SEARCH_SEED,
        boundaries="hidden",
        null_rate=0.0,
        starts=starts,
        max_code_length=8,
        max_unit_length=8,
        reference_tag="italian_tuscan_100k",
        wave_size=w_sz,
    )
    jobs.extend(
        (
            replace(ceva_tpl, run_id="sec61_ceva_order2", arm="order2", lm_order=2),
            replace(
                ceva_tpl,
                run_id="sec61_ceva_nopr1",
                arm="pr1_off",
                regularization="none",
                constrain_mean_length=False,
                start_kind="width_stratified",
            ),
            replace(
                ceva_tpl,
                run_id="sec61_ceva_scalar_pr1",
                arm="scalar_pr1_stratified",
                mdl_length_scale=0.0,
                start_kind="width_stratified",
            ),
            replace(
                ceva_tpl,
                run_id="sec61_ceva_flat_dir",
                arm="mdl_flat_dirichlet",
                mdl_length_scale=1.0,
                start_kind="dirichlet",
            ),
            replace(
                ceva_tpl,
                run_id="sec61_ceva_null0",
                arm="fixed_null_0",
                null_prior=0.0,
                learn_null_fraction=False,
            ),
        )
    )
    return jobs


def _sec6_2_and_sec6_3_jobs(starts: int) -> list[RunJobSpec]:
    jobs: list[RunJobSpec] = []
    # Section 6.2: known-key + perturbed EM on Lampeter 15% (6-gram and 2-gram auto MDL).
    diag_modes: tuple[tuple[str, int], ...] = (
        ("order6_auto", 6),
        ("order2_auto", 2),
    )
    for tag, lm_ord in diag_modes:
        for ks in LAMPETER_KEY_SEEDS:
            jobs.append(
                RunJobSpec(
                    run_id=f"sec62_diag_lamp15_{tag}_k{ks}",
                    section="sec6_2_diag",
                    regime="lampeter_null15",
                    arm=f"known_key_em_{tag}",
                    key_seed=ks,
                    search_seed=DIAG_SEARCH_SEED,
                    boundaries="hidden",
                    null_rate=0.15,
                    starts=2,
                    max_code_length=4,
                    max_unit_length=4,
                    lm_order=lm_ord,
                    regularization="pr1",
                    constrain_mean_length=True,
                    mean_length_mode="auto",
                    wave_size=2,
                )
            )
    # Section 6.3: 90-cohort operating-boundary sweep.
    for row in enumerate_operating_boundary_manifest(OperatingBoundarySpec()):
        cid = str(row["cell_id"])
        bmode_raw = str(row["boundaries"])
        bmode: Literal["hidden", "codes"] = "hidden" if bmode_raw == "hidden" else "codes"
        ks_raw = row["key_seed"]
        assert isinstance(ks_raw, int)
        jobs.append(
            RunJobSpec(
                run_id=cid,
                section="sec6_3_boundary",
                regime="lampeter_operating_boundary",
                arm="shuf" if bool(row["shuffled"]) else "real",
                key_seed=ks_raw,
                search_seed=DIAG_SEARCH_SEED,
                boundaries=bmode,
                null_rate=0.0,
                starts=starts,
                max_code_length=4,
                max_unit_length=4,
                wave_size=_single_wave(starts),
                extra=json.dumps(row, sort_keys=True),
            )
        )
    return jobs


def build_section6_ablation_manifest(
    *, starts: int = DIAGNOSTIC_STARTS, ablation_starts: int | None = None
) -> SuiteManifest:
    """Build the complete Section 6 manifest (6.1 ablations + 6.2 diagnostics + 6.3 boundary).

    Examples:
        >>> m = build_section6_ablation_manifest()
        >>> m.counts_by_section()["sec6_3_boundary"]
        90
    """
    abl_n = HEADLINE_STARTS if ablation_starts is None else ablation_starts
    jobs = [
        *_lampeter_sec6_1_jobs(abl_n, eff_starts=abl_n),
        *_other_regimes_sec6_1_jobs(abl_n),
        *_sec6_2_and_sec6_3_jobs(starts),
    ]
    return SuiteManifest(tuple(jobs))


def build_full_paper_manifest(
    *,
    headline_starts: int = HEADLINE_STARTS,
    diagnostic_starts: int = DIAGNOSTIC_STARTS,
    include_historical: bool = True,
    starts: int | None = None,
) -> SuiteManifest:
    """Build the locked Candidate-C Section 5 + Section 6 deterministic run manifest.

    Assigns ``headline_starts`` (default ``1,000``) to every Section 5 evaluation, baseline,
    negative control, and Section 6.1 accuracy/efficiency ablation, and ``diagnostic_starts``
    (default ``100``) to Section 6.2/6.3 diagnostics. Passing ``starts``
    overrides both budgets uniformly.

    Examples:
        >>> m = build_full_paper_manifest()
        >>> m.counts_by_section()["sec5_historical"]
        16
    """
    h_starts = headline_starts if starts is None else starts
    d_starts = diagnostic_starts if starts is None else starts
    jobs = [
        *(_historical_sec5_jobs(h_starts) if include_historical else ()),
        *_lampeter_sec5_jobs(h_starts),
        *_germanc_sec5_jobs(h_starts),
        *build_section6_ablation_manifest(starts=d_starts, ablation_starts=h_starts).jobs,
    ]
    return SuiteManifest(tuple(jobs))


def write_manifest(manifest: SuiteManifest, path: Path) -> None:
    """Atomically write a ``SuiteManifest`` to JSONL without running any solver jobs.

    Examples:
        >>> callable(write_manifest)
        True
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    lines = [json.dumps(asdict(job), sort_keys=True) for job in manifest.jobs]
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, path)


# === Atomic cohort endpoint persistence for offline replay ===


def save_cohort_endpoints(
    path: Path,
    solution: CipherSolution,
    *,
    run_id: str,
    metadata: dict[str, object] | None = None,
) -> None:
    """Atomically persist all fitted cohort endpoints for zero-refit offline replay.

    Examples:
        >>> callable(save_cohort_endpoints)
        True
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload: dict[str, object] = {
        "run_id": run_id,
        "codes": solution.codes,
        "units": solution.units,
        "all_theta": solution.all_theta.detach().cpu(),
        "best_start": solution.best_start,
        "val_scores": solution.val_scores,
        "val_scorable": solution.val_scorable,
        "selection_informative": solution.selection_informative,
        "val_oov_tokens": solution.val_oov_tokens,
        "eval_oov_tokens": solution.eval_oov_tokens,
        "val_oov_types": solution.val_oov_types,
        "eval_oov_types": solution.eval_oov_types,
        "mean_length": solution.mean_length,
        "wall_seconds": solution.wall_seconds,
        "fit_wall_seconds": solution.fit_wall_seconds,
        "warnings": solution.warnings,
        "summaries": [asdict(s) for s in solution.summaries],
        "hills": [asdict(h) for h in solution.hills],
        "metadata": {} if metadata is None else metadata,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_cohort_endpoints(path: Path) -> dict[str, object]:
    """Load saved cohort endpoints from ``path`` on CPU.

    Examples:
        >>> callable(load_cohort_endpoints)
        True
    """
    raw: object = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected mapping in endpoint file {path}")
    out: dict[str, object] = {}
    for k, v in raw.items():  # pyright: ignore[reportUnknownVariableType]
        out[str(k)] = v  # pyright: ignore[reportUnknownArgumentType]
    return out


def _slice_naibbe_for_verify(full_naibbe: ControlDataset) -> ControlDataset:
    # 2,400-glyph train slice (~600 elements) keeps partial CUDA verification fast and bounded.
    tr_gold = tuple(s for s in full_naibbe.train_gold if s.end <= 2400)
    tr_ct = full_naibbe.train_passages[0][: tr_gold[-1].end]
    va_gold = tuple(s for s in full_naibbe.val_gold if s.end <= 600)
    va_ct = full_naibbe.val_passages[0][: va_gold[-1].end]
    te_gold = tuple(s for s in full_naibbe.test_gold if s.end <= 600)
    te_ct = full_naibbe.test_passages[0][: te_gold[-1].end]
    return replace(
        full_naibbe,
        name="naibbe_pliny_partial_verify",
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(te_ct)},
    )


def write_gpu_verify_bundle(out_path: Path) -> None:
    """Assemble local Grade A, Section 6.3, and historical datasets into a gzipped bundle.

    Examples:
        >>> callable(write_gpu_verify_bundle)
        True
    """
    import gzip
    import pickle

    from .controls import (
        build_germanc_homophonic_control,
        build_planted_lampeter_control,
        load_naibbe_pliny_control,
    )
    from .historical import (
        load_bazin_1573,
        load_biglia_1565,
        load_ceva_francia346,
        load_francia32_r5613_r5621,
        load_historical_reference,
        load_morosini_r31,
        load_sforza_r5521_p2,
        load_sforza_record,
    )
    from .operating_boundary import build_operating_boundary_cell

    lamp15 = build_planted_lampeter_control(
        key_seed=101, null_rate=0.15, event_counts=(1700, 425, 850)
    )
    germanc = build_germanc_homophonic_control(key_seed=201, event_counts=(790, 200, 400))
    naibbe_slice = _slice_naibbe_for_verify(load_naibbe_pliny_control())
    lamp_ref = lamp15.reference_words
    sec63_cells = tuple(
        replace(c, dataset=replace(c.dataset, reference_words=lamp_ref))
        for c in (
            build_operating_boundary_cell(target_nv=3.0, homophony=2, key_seed=301),
            build_operating_boundary_cell(target_nv=3.0, homophony=4, key_seed=301),
            build_operating_boundary_cell(target_nv=3.0, homophony=2, key_seed=301, shuffled=True),
            build_operating_boundary_cell(
                target_nv=5.0, homophony=2, key_seed=301, boundaries="hidden"
            ),
        )
    )
    historical = {
        "morosini": load_morosini_r31(),
        "ceva": load_ceva_francia346(),
        "francia32": load_francia32_r5613_r5621(),
        "sforza_r5488": load_sforza_record("R5488"),
        "bazin": load_bazin_1573(),
        "sforza_r5521_p2": load_sforza_r5521_p2(),
        "biglia": load_biglia_1565(),
    }
    payload: dict[str, object] = {
        "lamp15": lamp15,
        "germanc": germanc,
        "naibbe_slice": naibbe_slice,
        "sec63_cells": sec63_cells,
        "historical": historical,
        "ref_it_tuscan": load_historical_reference("italian_tuscan", max_words=100_000),
        "ref_it_sanudo": load_historical_reference("italian_sanudo", max_words=100_000),
        "ref_fr": load_historical_reference("french_historical", max_words=100_000),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(gzip.compress(pickle.dumps(payload, protocol=5)))
