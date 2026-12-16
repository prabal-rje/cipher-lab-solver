"""Canonical immutable specs, job envelope records, and budget constants for the Gamma pilot.

Lives in its own module so ``python -m benchmarks.paper.v2_gamma_pilot pack`` always
serializes ``V2GammaPilotJob`` and ``GammaPilotSpec`` under this canonical module path
rather than ``__main__``, ensuring remote Modal workers deserialize identically.

File map:
- Cost & budget constants: ``H100_USD_PER_SEC``, ``OVERHEAD_RESERVE_S``,
  ``GAMMA_PILOT_HARD_CAP_USD``, ``GAMMA_PILOT_VAL_SMOOTHING``.
- Frozen specs & job envelope: ``GammaPilotSpec``, ``V2GammaPilotJob``,
  ``GAMMA_PILOT_SPECS``, ``GAMMA_PILOT_EXPECTED_OOV``, ``compute_gamma_pilot_reservation_usd``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal

from attrs import define

from cipher_methods.fast_gpu.char_trie import EscapeMode, OrthoFoldMode
from cipher_methods.fast_gpu.ngram import BoundaryMode
from cipher_methods.fast_gpu.sdk import CipherConfig, StartKind

from .controls import ControlDataset
from .historical import HistoricalDataset
from .suite import DIAG_SEARCH_SEED

type PilotGroupRole = Literal["group_a", "group_b"]
type PilotArm = Literal["joint_em", "sp_unigram_mdl"]

H100_USD_PER_SEC: Final[float] = 0.00128
OVERHEAD_RESERVE_S: Final[int] = 65
GAMMA_PILOT_HARD_CAP_USD: Final[float] = 12.00
GAMMA_PILOT_VAL_SMOOTHING: Final[float] = 1e-6
GAMMA_PILOT_ARCHIVAL_COMMON_SEED: Final[int] = DIAG_SEARCH_SEED
GAMMA_PILOT_PACK_SCHEMA: Final[str] = "v2_gamma_pilot_pack_manifest_v1"
GAMMA_PILOT_PREFLIGHT_SCHEMA: Final[str] = "v2_gamma_pilot_preflight_v1"


@define(frozen=True, slots=True)
class GammaPilotSpec:
    """Declarative specification for one of the 16 Gamma-Lean diagnostic pilot jobs."""

    job_id: str
    group_role: PilotGroupRole
    regime: str
    arm: PilotArm
    v1_run_id: str
    ctts_run_id: str | None
    key_seed: int
    search_seed: int
    starts: int
    max_updates: int
    wave_size: int
    timeout_s: int
    boundaries: BoundaryMode
    max_code_length: int
    max_unit_length: int
    reference_selector: str
    ortho_fold: OrthoFoldMode
    escape_mode: EscapeMode
    mdl_length_scale: float
    start_kind: StartKind


GAMMA_PILOT_SPECS: Final[tuple[GammaPilotSpec, ...]] = (
    GammaPilotSpec(
        job_id="g_a_l1_k101",
        group_role="group_a",
        regime="lampeter_a1",
        arm="joint_em",
        v1_run_id="p_grid_a1_em_k101",
        ctts_run_id="p_grid_a1_ctts_k101",
        key_seed=101,
        search_seed=101,
        starts=64,
        max_updates=120,
        wave_size=32,
        timeout_s=400,
        boundaries="codes",
        max_code_length=4,
        max_unit_length=1,
        reference_selector="english_lampeter_100k",
        ortho_fold="none",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_a_l3_k101",
        group_role="group_a",
        regime="lampeter_a2",
        arm="joint_em",
        v1_run_id="p_grid_a2_em_k101",
        ctts_run_id="p_grid_a2_ctts_k101",
        key_seed=101,
        search_seed=101,
        starts=64,
        max_updates=120,
        wave_size=32,
        timeout_s=400,
        boundaries="codes",
        max_code_length=4,
        max_unit_length=1,
        reference_selector="english_lampeter_100k",
        ortho_fold="none",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_a_g48_k201",
        group_role="group_a",
        regime="germanc_48",
        arm="joint_em",
        v1_run_id="p_germanc_g48_em_k201",
        ctts_run_id="p_germanc_g48_ctts_k201",
        key_seed=201,
        search_seed=201,
        starts=64,
        max_updates=120,
        wave_size=32,
        timeout_s=400,
        boundaries="codes",
        max_code_length=3,
        max_unit_length=1,
        reference_selector="german_germanc_100k",
        ortho_fold="none",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_a_g122_k201",
        group_role="group_a",
        regime="germanc_122",
        arm="joint_em",
        v1_run_id="p_germanc_g122_em_k201",
        ctts_run_id="p_germanc_g122_ctts_k201",
        key_seed=201,
        search_seed=201,
        starts=64,
        max_updates=120,
        wave_size=32,
        timeout_s=400,
        boundaries="codes",
        max_code_length=3,
        max_unit_length=1,
        reference_selector="german_germanc_100k",
        ortho_fold="none",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_a_l4_k106",
        group_role="group_a",
        regime="lampeter_null0",
        arm="joint_em",
        v1_run_id="p_grid_b3_em_k106",
        ctts_run_id="p_grid_b3_ctts_k106",
        key_seed=106,
        search_seed=106,
        starts=64,
        max_updates=120,
        wave_size=32,
        timeout_s=400,
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        reference_selector="english_lampeter_100k",
        ortho_fold="none",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    GammaPilotSpec(
        job_id="g_a_l4_seg_k106",
        group_role="group_a",
        regime="lampeter_null0",
        arm="sp_unigram_mdl",
        v1_run_id="p_grid_b3_unigram_mdl_em_k106",
        ctts_run_id="p_grid_b3_ctts_k106",
        key_seed=106,
        search_seed=106,
        starts=64,
        max_updates=120,
        wave_size=32,
        timeout_s=400,
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        reference_selector="english_lampeter_100k",
        ortho_fold="none",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_a_l5_k106",
        group_role="group_a",
        regime="lampeter_null15",
        arm="joint_em",
        v1_run_id="p_grid_b4_em_k106",
        ctts_run_id="p_grid_b4_ctts_k106",
        key_seed=106,
        search_seed=106,
        starts=64,
        max_updates=120,
        wave_size=32,
        timeout_s=400,
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        reference_selector="english_lampeter_100k",
        ortho_fold="none",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    GammaPilotSpec(
        job_id="g_a_l5_seg_k106",
        group_role="group_a",
        regime="lampeter_null15",
        arm="sp_unigram_mdl",
        v1_run_id="p_grid_b4_unigram_mdl_em_k106",
        ctts_run_id="p_grid_b4_ctts_k106",
        key_seed=106,
        search_seed=106,
        starts=64,
        max_updates=120,
        wave_size=32,
        timeout_s=400,
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        reference_selector="english_lampeter_100k",
        ortho_fold="none",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_a_l5_k101",
        group_role="group_a",
        regime="lampeter_null15",
        arm="joint_em",
        v1_run_id="p_grid_b4_em_k101",
        ctts_run_id="p_grid_b4_ctts_k101",
        key_seed=101,
        search_seed=101,
        starts=64,
        max_updates=120,
        wave_size=32,
        timeout_s=400,
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        reference_selector="english_lampeter_100k",
        ortho_fold="none",
        escape_mode="on",
        mdl_length_scale=1.0,
        start_kind="auto",
    ),
    GammaPilotSpec(
        job_id="g_b_sforza_r5488",
        group_role="group_b",
        regime="sforza_r5488",
        arm="joint_em",
        v1_run_id="p_histb_sforza_r5488_em",
        ctts_run_id="p_histb_sforza_r5488_ctts",
        key_seed=0,
        search_seed=GAMMA_PILOT_ARCHIVAL_COMMON_SEED,
        starts=48,
        max_updates=120,
        wave_size=16,
        timeout_s=400,
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_b_sforza_r5579",
        group_role="group_b",
        regime="sforza_r5579",
        arm="joint_em",
        v1_run_id="p_histb_sforza_r5579_em",
        ctts_run_id="p_histb_sforza_r5579_ctts",
        key_seed=0,
        search_seed=GAMMA_PILOT_ARCHIVAL_COMMON_SEED,
        starts=48,
        max_updates=120,
        wave_size=16,
        timeout_s=400,
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_b_zodiac408",
        group_role="group_b",
        regime="zodiac_408",
        arm="joint_em",
        v1_run_id="p_histb_zodiac_408_em",
        ctts_run_id="p_histb_zodiac_408_ctts",
        key_seed=0,
        search_seed=GAMMA_PILOT_ARCHIVAL_COMMON_SEED,
        starts=48,
        max_updates=120,
        wave_size=16,
        timeout_s=400,
        boundaries="codes",
        max_code_length=3,
        max_unit_length=1,
        reference_selector="english_modern_100k",
        ortho_fold="none",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_b_bazin",
        group_role="group_b",
        regime="bazin",
        arm="joint_em",
        v1_run_id="p_histb_bazin_em",
        ctts_run_id="p_histb_bazin_ctts",
        key_seed=0,
        search_seed=GAMMA_PILOT_ARCHIVAL_COMMON_SEED,
        starts=48,
        max_updates=120,
        wave_size=16,
        timeout_s=800,
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        reference_selector="french_historical_100k",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_b_borg",
        group_role="group_b",
        regime="borg",
        arm="joint_em",
        v1_run_id="p_histb_borg_em",
        ctts_run_id="p_histb_borg_ctts",
        key_seed=0,
        search_seed=GAMMA_PILOT_ARCHIVAL_COMMON_SEED,
        starts=48,
        max_updates=120,
        wave_size=16,
        timeout_s=800,
        boundaries="codes",
        max_code_length=2,
        max_unit_length=1,
        reference_selector="latin_library_100k",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_b_copiale",
        group_role="group_b",
        regime="copiale",
        arm="joint_em",
        v1_run_id="p_histb_copiale_em",
        ctts_run_id="p_histb_copiale_ctts",
        key_seed=0,
        search_seed=GAMMA_PILOT_ARCHIVAL_COMMON_SEED,
        starts=48,
        max_updates=120,
        wave_size=16,
        timeout_s=1500,
        boundaries="codes",
        max_code_length=12,
        max_unit_length=1,
        reference_selector="german_germanc_100k",
        ortho_fold="none",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
    GammaPilotSpec(
        job_id="g_b_francia32_seg",
        group_role="group_b",
        regime="francia32",
        arm="sp_unigram_mdl",
        v1_run_id="p_histb_francia32_unigram_mdl_em",
        ctts_run_id="p_histb_francia32_ctts",
        key_seed=0,
        search_seed=104,
        starts=48,
        max_updates=120,
        wave_size=16,
        timeout_s=400,
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        reference_selector="italian_tuscan_prose",
        ortho_fold="latin_uv_ij",
        escape_mode="off",
        mdl_length_scale=0.0,
        start_kind="dirichlet",
    ),
)

GAMMA_PILOT_JOB_IDS: Final[tuple[str, ...]] = tuple(s.job_id for s in GAMMA_PILOT_SPECS)
GAMMA_PILOT_TIMEOUTS: Final[Mapping[str, int]] = {s.job_id: s.timeout_s for s in GAMMA_PILOT_SPECS}

# Exact prespecified (val_oov_tokens, eval_oov_tokens) verified against frozen splits (17 / 92).
GAMMA_PILOT_EXPECTED_OOV: Final[Mapping[str, tuple[int, int]]] = {
    "g_a_l1_k101": (0, 1),
    "g_a_l3_k101": (0, 1),
    "g_a_g48_k201": (4, 2),
    "g_a_g122_k201": (4, 2),
    "g_a_l4_k106": (0, 0),
    "g_a_l4_seg_k106": (0, 1),
    "g_a_l5_k106": (0, 0),
    "g_a_l5_seg_k106": (0, 1),
    "g_a_l5_k101": (0, 0),
    "g_b_sforza_r5488": (0, 0),
    "g_b_sforza_r5579": (1, 1),
    "g_b_zodiac408": (0, 0),
    "g_b_bazin": (0, 0),
    "g_b_borg": (4, 14),
    "g_b_copiale": (4, 65),
    "g_b_francia32_seg": (0, 4),
}


@define(frozen=True, slots=True)
class V2GammaPilotJob:
    """Self-contained gzip-serialized job envelope executed by local CPU or Modal H100."""

    spec: GammaPilotSpec
    control_dataset: ControlDataset | None
    historical_dataset: HistoricalDataset | None
    reference_words: tuple[str, ...]
    reference_works: tuple[tuple[str, ...], ...] | None
    reference_hash: str
    test_token_offsets: tuple[tuple[tuple[int, int], ...], ...] | None
    raw_test_passages: tuple[str, ...] | None
    shared_code_weights: Mapping[str, int]
    secondary_shared_weights: Mapping[str, Mapping[str, int]]
    config: CipherConfig
    policy_hash: str
    source_tree_sha256: str
    git_head: str
    segmenter_vocab_size: int | None = None
    segmenter_train_seconds: float | None = None


def compute_gamma_pilot_reservation_usd(
    specs: Sequence[GammaPilotSpec] = GAMMA_PILOT_SPECS,
) -> float:
    """Return worst-case single-attempt H100 reservation in USD for ``specs``.

    Examples:
        >>> round(compute_gamma_pilot_reservation_usd(), 4)
        11.9552
    """
    total_s = sum(s.timeout_s + OVERHEAD_RESERVE_S for s in specs)
    return float(total_s) * H100_USD_PER_SEC
