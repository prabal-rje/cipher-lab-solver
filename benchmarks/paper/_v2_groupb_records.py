"""Canonical serialized records and 15-job manifest for Stage 1 Group B verification.

All serialized records live in this dedicated importable module so CLI invocations
(``python -m benchmarks.paper.v2_groupb_stage1 pack``) never pickle ``__main__`` types.

File map:
- Constants & schedule: ``GROUPB_STAGE1_SPECS``, ``GROUPB_STAGE1_JOB_IDS``,
  ``GROUPB_STAGE1_TIMEOUTS``, ``GROUPB_STAGE1_HARD_CAP_USD``.
- Records: ``GroupBStage1Spec``, ``V2GroupBStage1Job``.
- Budget helper: ``compute_groupb_stage1_reservation_usd``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal

from attrs import define

from cipher_methods.fast_gpu.char_trie import OrthoFoldMode
from cipher_methods.fast_gpu.sdk import (
    BoundaryMode,
    CipherConfig,
    EscapeMode,
    StartKind,
)

from ._v2_gamma_verify import (
    GAMMA_PILOT_VAL_SMOOTHING,
    H100_USD_PER_SEC,
    OVERHEAD_RESERVE_S,
)
from ._v2_groupb_verify import (
    GROUPB_STAGE1_HARD_CAP_USD,
    GROUPB_STAGE1_PACK_SCHEMA,
    GROUPB_STAGE1_PREFLIGHT_SCHEMA,
    GROUPB_STAGE1_WAVE_NAMES,
)

GroupBStage1Wave = Literal["1a", "1b", "1c"]
GroupBStage1Regime = Literal["sforza_r5488", "sforza_r5579", "bazin", "acciaiuoli_1757", "ceva"]

NARROW_PROSE_UNITS_BY_LENGTH: Final[tuple[tuple[int, int], ...]] = ((2, 2), (3, 2), (4, 2))
STAGE1_VAL_SMOOTHING: Final[float] = GAMMA_PILOT_VAL_SMOOTHING

__all__ = [
    "GROUPB_STAGE1_HARD_CAP_USD",
    "GROUPB_STAGE1_JOB_IDS",
    "GROUPB_STAGE1_PACK_SCHEMA",
    "GROUPB_STAGE1_PREFLIGHT_SCHEMA",
    "GROUPB_STAGE1_SPECS",
    "GROUPB_STAGE1_TIMEOUTS",
    "GROUPB_STAGE1_WAVE_NAMES",
    "NARROW_PROSE_UNITS_BY_LENGTH",
    "STAGE1_VAL_SMOOTHING",
    "GroupBStage1Regime",
    "GroupBStage1Spec",
    "GroupBStage1Wave",
    "V2GroupBStage1Job",
    "compute_groupb_stage1_reservation_usd",
    "specs_for_wave",
]


@define(frozen=True, slots=True)
class GroupBStage1Spec:
    """Frozen specification for one Stage 1 Group B verification job."""

    job_id: str
    wave: GroupBStage1Wave
    regime: GroupBStage1Regime
    v1_run_id: str
    boundaries: BoundaryMode
    max_code_length: int
    max_unit_length: int
    search_seed: int
    starts: int
    max_updates: int
    wave_size: int
    timeout_s: int
    reference_selector: str
    ortho_fold: OrthoFoldMode
    escape_mode: EscapeMode
    mdl_length_scale: float
    start_kind: StartKind
    plain_units_by_length: tuple[tuple[int, int], ...] | None = None
    eval_prefix_starts: int | None = None


GROUPB_STAGE1_SPECS: Final[tuple[GroupBStage1Spec, ...]] = (
    # === Wave 1A: 6 supplied-boundary Sforza/Bazin width & budget contrasts ($4.4928 res.) ===
    GroupBStage1Spec(
        job_id="b1_r5488_p1",
        wave="1a",
        regime="sforza_r5488",
        v1_run_id="p_histb_sforza_r5488_em",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=1,
        search_seed=11,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=240,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GroupBStage1Spec(
        job_id="b1_r5488_p4",
        wave="1a",
        regime="sforza_r5488",
        v1_run_id="p_histb_sforza_r5488_em",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        search_seed=11,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=240,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
        eval_prefix_starts=48,
    ),
    GroupBStage1Spec(
        job_id="b1_r5579_p1",
        wave="1a",
        regime="sforza_r5579",
        v1_run_id="p_histb_sforza_r5579_em",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=1,
        search_seed=11,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=270,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GroupBStage1Spec(
        job_id="b1_r5579_p4",
        wave="1a",
        regime="sforza_r5579",
        v1_run_id="p_histb_sforza_r5579_em",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        search_seed=11,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=270,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
        eval_prefix_starts=48,
    ),
    GroupBStage1Spec(
        job_id="b1_bazin_p1",
        wave="1a",
        regime="bazin",
        v1_run_id="p_histb_bazin_em",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=1,
        search_seed=11,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=1050,
        reference_selector="french_historical_100k",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GroupBStage1Spec(
        job_id="b1_bazin_p4",
        wave="1a",
        regime="bazin",
        v1_run_id="p_histb_bazin_em",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        search_seed=11,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=1050,
        reference_selector="french_historical_100k",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
        eval_prefix_starts=48,
    ),
    # === Wave 1B: 7 first-seed Acciaiuoli and Ceva diagnostics ($13.7024 res.) ===
    GroupBStage1Spec(
        job_id="b1_acc_w250",
        wave="1b",
        regime="acciaiuoli_1757",
        v1_run_id="p_histb_acciaiuoli_1757_em",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        search_seed=2,
        starts=48,
        max_updates=250,
        wave_size=16,
        timeout_s=1200,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    GroupBStage1Spec(
        job_id="b1_acc_n250",
        wave="1b",
        regime="acciaiuoli_1757",
        v1_run_id="p_histb_acciaiuoli_1757_em",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        search_seed=2,
        starts=48,
        max_updates=250,
        wave_size=16,
        timeout_s=1200,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
        plain_units_by_length=NARROW_PROSE_UNITS_BY_LENGTH,
    ),
    GroupBStage1Spec(
        job_id="b1_acc_hi_s2",
        wave="1b",
        regime="acciaiuoli_1757",
        v1_run_id="p_histb_acciaiuoli_1757_em",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        search_seed=2,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=2800,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    GroupBStage1Spec(
        job_id="b1_ceva_44_base",
        wave="1b",
        regime="ceva",
        v1_run_id="p_histb_ceva_em",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        search_seed=0,
        starts=48,
        max_updates=120,
        wave_size=16,
        timeout_s=650,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    GroupBStage1Spec(
        job_id="b1_ceva_44_hi_s0",
        wave="1b",
        regime="ceva",
        v1_run_id="p_histb_ceva_em",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        search_seed=0,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=2300,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    GroupBStage1Spec(
        job_id="b1_ceva_44_u250",
        wave="1b",
        regime="ceva",
        v1_run_id="p_histb_ceva_em",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        search_seed=0,
        starts=48,
        max_updates=250,
        wave_size=16,
        timeout_s=1050,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    GroupBStage1Spec(
        job_id="b1_ceva_88_u250",
        wave="1b",
        regime="ceva",
        v1_run_id="p_histb_ceva_em",
        boundaries="hidden",
        max_code_length=8,
        max_unit_length=8,
        search_seed=0,
        starts=48,
        max_updates=250,
        wave_size=16,
        timeout_s=1050,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    # === Wave 1C: 2 independent seed-11 confirmations ($6.6944 res.) ===
    GroupBStage1Spec(
        job_id="b1_acc_hi_s11",
        wave="1c",
        regime="acciaiuoli_1757",
        v1_run_id="p_histb_acciaiuoli_1757_em",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        search_seed=11,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=2800,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    GroupBStage1Spec(
        job_id="b1_ceva_44_hi_s11",
        wave="1c",
        regime="ceva",
        v1_run_id="p_histb_ceva_em",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        search_seed=11,
        starts=128,
        max_updates=250,
        wave_size=16,
        timeout_s=2300,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
)

GROUPB_STAGE1_JOB_IDS: Final[tuple[str, ...]] = tuple(s.job_id for s in GROUPB_STAGE1_SPECS)
GROUPB_STAGE1_TIMEOUTS: Final[Mapping[str, int]] = {
    s.job_id: s.timeout_s for s in GROUPB_STAGE1_SPECS
}


@define(frozen=True, slots=True)
class V2GroupBStage1Job:
    """Self-contained gzip-serialized Stage 1 Group B verification envelope."""

    spec: GroupBStage1Spec
    historical_dataset: object
    reference_words: tuple[str, ...]
    reference_works: tuple[tuple[str, ...], ...] | None
    reference_hash: str
    shared_code_weights: Mapping[str, int]
    secondary_shared_weights: Mapping[str, Mapping[str, int]]
    config: CipherConfig
    policy_hash: str
    source_tree_sha256: str
    git_head: str


def specs_for_wave(wave: str = "all") -> tuple[GroupBStage1Spec, ...]:
    """Return specs matching ``wave`` ('all', '1a', '1b', or '1c').

    Examples:
        >>> [len(specs_for_wave(w)) for w in ("1a", "1b", "1c", "all")]
        [6, 7, 2, 15]
    """
    if wave == "all":
        return GROUPB_STAGE1_SPECS
    if wave not in GROUPB_STAGE1_WAVE_NAMES:
        raise ValueError(f"Unknown Stage 1 wave {wave!r}; expected 'all', '1a', '1b', or '1c'")
    return tuple(s for s in GROUPB_STAGE1_SPECS if s.wave == wave)


def compute_groupb_stage1_reservation_usd(
    specs: Sequence[GroupBStage1Spec] = GROUPB_STAGE1_SPECS,
) -> float:
    """Return exact single-attempt H100 gross reservation in USD for ``specs``.

    Examples:
        >>> round(compute_groupb_stage1_reservation_usd(), 4)
        24.8896
        >>> round(compute_groupb_stage1_reservation_usd(specs_for_wave("1a")), 4)
        4.4928
        >>> round(compute_groupb_stage1_reservation_usd(specs_for_wave("1b")), 4)
        13.7024
        >>> round(compute_groupb_stage1_reservation_usd(specs_for_wave("1c")), 4)
        6.6944
    """
    total_s = sum(s.timeout_s + OVERHEAD_RESERVE_S for s in specs)
    return float(total_s) * H100_USD_PER_SEC
