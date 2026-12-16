"""Pure-stdlib declarative Stage 2 Option A manifest, reuse pointers, and budget constants.

Zero ``torch`` or ``numpy`` imports so standalone ``modal`` tool environments share the exact
single source of truth for all 267 core + 15 optional Stage 2 jobs (282 total), all 19 immutable
Pilot/Stage 1 reuse pointers, per-job timeouts, host RAM rates, and wave/global budget caps.

File map:
- Cost, RAM & cap constants: ``H100_16G_USD_PER_SEC``, ``H100_32G_USD_PER_SEC``,
  ``OVERHEAD_RESERVE_S``, ``PRIOR_V2_SPEND_USD``, ``STAGE2_PLANNING_CEILING_USD``,
  ``STAGE2_ABSOLUTE_CEILING_USD``, ``STAGE2_WAVE_INITIAL_CAPS_USD``,
  ``STAGE2_WAVE_ABSOLUTE_CAPS_USD``.
- Typed specs & reuse records: ``Stage2JobSpec``, ``ReusedReceiptPointer``.
- Catalog builders & lookups: ``STAGE2_SPECS``, ``STAGE2_SPECS_BY_ID``,
  ``STAGE2_REUSED_RECEIPTS``, ``specs_for_stage2_wave``,
  ``compute_stage2_reservation_usd``, ``compute_stage2_expected_ledger_usd``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Final, Literal

from attrs import define

# === Type aliases and budget constants ===

type Stage2WaveName = Literal["2a", "2a-opt", "2b", "2b-opt", "2c", "2d"]
type Stage2CoreWaveName = Literal["2a", "2b", "2c", "2d"]
type Stage2Kind = Literal["group_a", "group_b", "group_c_control", "group_c_historical"]
type Stage2Boundary = Literal["hidden", "codes"]
type Stage2Arm = Literal[
    "joint_em",
    "sp_unigram_mdl",
    "abl_no_pr1",
    "abl_order2",
    "abl_no_mdl_len",
    "abl_no_nulls",
    "abl_dirichlet",
    "replay_backfill",
    "pkgd_prose_narrow",
    "pkgd_ariosto_narrow",
    "pkgd_ariosto_wide",
    "stress_venetian",
    "stress_1k_6g",
    "stress_1k_2g",
    "stress_biglia",
    "group_c_intact",
    "group_c_shuffle",
]
type Stage2OrthoFold = Literal["none", "latin_uv_ij"]
type Stage2EscapeMode = Literal["off", "on"]
type Stage2StartKind = Literal["auto", "dirichlet", "width_stratified"]
type Stage2InventoryPolicy = Literal[
    "native",
    "prose_wide_fixed",
    "prose_narrow_fixed",
]

H100_16G_USD_PER_SEC: Final[float] = 0.00128
H100_32G_USD_PER_SEC: Final[float] = 0.001316
STARTUP_RESERVE_S: Final[int] = 60
SCALEDOWN_WINDOW_S: Final[int] = 5
OVERHEAD_RESERVE_S: Final[int] = STARTUP_RESERVE_S + SCALEDOWN_WINDOW_S

PRIOR_V2_SPEND_USD: Final[float] = 22.6972
STAGE2_PLANNING_CEILING_USD: Final[float] = 220.00
STAGE2_ABSOLUTE_CEILING_USD: Final[float] = 250.00
STAGE2_VAL_SMOOTHING: Final[float] = 1e-6

STAGE2_PACK_SCHEMA: Final[str] = "v2_stage2_optiona_pack_manifest_v1"
STAGE2_PREFLIGHT_SCHEMA: Final[str] = "v2_stage2_optiona_preflight_v1"
STAGE2_REUSE_SCHEMA: Final[str] = "v2_stage2_optiona_reuse_manifest_v1"

STAGE2_CORE_WAVES: Final[tuple[Stage2CoreWaveName, ...]] = ("2a", "2b", "2c", "2d")
STAGE2_OPTIONAL_WAVES: Final[tuple[Stage2WaveName, ...]] = ("2a-opt", "2b-opt")
STAGE2_ALL_WAVES: Final[tuple[Stage2WaveName, ...]] = (
    "2a",
    "2a-opt",
    "2b",
    "2b-opt",
    "2c",
    "2d",
)
STAGE2_PARENT_WAVE: Final[Mapping[Stage2WaveName, Stage2CoreWaveName]] = {
    "2a": "2a",
    "2a-opt": "2a",
    "2b": "2b",
    "2b-opt": "2b",
    "2c": "2c",
    "2d": "2d",
}
STAGE2_WAVE_INITIAL_CAPS_USD: Final[Mapping[Stage2CoreWaveName, float]] = {
    "2a": 37.00,
    "2b": 45.00,
    "2c": 62.00,
    "2d": 53.00,
}
STAGE2_WAVE_ABSOLUTE_CAPS_USD: Final[Mapping[Stage2CoreWaveName, float]] = {
    "2a": 48.00,
    "2b": 52.00,
    "2c": 73.00,
    "2d": 54.00,
}

PROSE_WIDE_INVENTORY_HASH_PREFIX: Final[str] = "33e236edf3601512"
PROSE_NARROW_INVENTORY_HASH_PREFIX: Final[str] = "f2d715b6c5c18946"
NARROW_PROSE_UNITS_BY_LENGTH: Final[tuple[tuple[int, int], ...]] = ((2, 2), (3, 2), (4, 2))
LAMPETER_SMALL_EVENTS: Final[tuple[int, int, int]] = (340, 85, 170)
ARCHIVAL_COMMON_SEED: Final[int] = 11
DEFAULT_NOISE_SEED: Final[int] = 17

# === Typed specification records ===


@define(frozen=True, slots=True)
class Stage2JobSpec:
    """Complete immutable specification for one Stage 2 Option A GPU job."""

    job_id: str
    wave: Stage2WaveName
    kind: Stage2Kind
    regime: str
    arm: Stage2Arm
    v1_run_id: str | None
    manuscript_targets: tuple[str, ...]
    boundaries: Stage2Boundary
    max_code_length: int
    max_unit_length: int
    reference_selector: str
    reference_word_cap: int
    ortho_fold: Stage2OrthoFold
    escape_mode: Stage2EscapeMode
    mdl_length_scale: float
    start_kind: Stage2StartKind
    starts: int
    max_updates: int
    wave_size: int
    key_seed: int
    search_seed: int
    timeout_s: int
    expected_worker_s: int
    expected_val_oov: int
    expected_eval_oov: int
    host_ram_gib: Literal[16, 32] = 16
    lm_order: int = 6
    regularization: Literal["pr1", "none"] = "pr1"
    allow_nulls: bool = True
    null_prior: float = 0.05
    learn_null_fraction: bool = True
    noise_rate_pct: int = 0
    noise_seed: int = DEFAULT_NOISE_SEED
    replicate: int | None = None
    event_counts: tuple[int, int, int] | None = None
    inventory_policy: Stage2InventoryPolicy = "native"
    plain_units_by_length: tuple[tuple[int, int], ...] | None = None
    chunk_passages_len: int | None = None
    enable_replay: bool = False
    compute_consensus: bool = False
    is_optional: bool = False


@define(frozen=True, slots=True)
class ReusedReceiptPointer:
    """Immutable provenance pointer to an already-completed Pilot or Stage 1 receipt."""

    job_id: str
    source_suite: Literal["pilot", "stage1"]
    relative_path: str
    regime: str
    arm: str
    manuscript_targets: tuple[str, ...]
    expected_policy_hash: str
    expected_inventory_hash: str
    expected_job_blob_sha256: str


# === Immutable Pilot and Stage 1 reuse pointers ===

STAGE2_REUSED_RECEIPTS: Final[tuple[ReusedReceiptPointer, ...]] = (
    ReusedReceiptPointer(
        job_id="g_a_l1_k101",
        source_suite="pilot",
        relative_path="replication/inputs/reused/synthetic/jobs/g_a_l1_k101.json",
        regime="lampeter_a1",
        arm="joint_em",
        manuscript_targets=("T2_A", "E1", "FigE1"),
        expected_policy_hash="dea6604b7a9f7fb3441edfa2d312f32882978600832bc72059c0bdae7eab6a10",
        expected_inventory_hash="670d4a2c1569fce5a5f1137ec828a3eb9aa556f14cd436ec245a09e3d9bf1562",
        expected_job_blob_sha256="45a131d43976265d58cae35bb8e75b86522649a2fb13ec443da0fac360014fe5",
    ),
    ReusedReceiptPointer(
        job_id="g_a_l3_k101",
        source_suite="pilot",
        relative_path="replication/inputs/reused/synthetic/jobs/g_a_l3_k101.json",
        regime="lampeter_a2",
        arm="joint_em",
        manuscript_targets=("T2_A", "E1"),
        expected_policy_hash="96ab6ac81cf91ca197a8719eba0b29c8405ce5bc897e5b04942a605157e35183",
        expected_inventory_hash="670d4a2c1569fce5a5f1137ec828a3eb9aa556f14cd436ec245a09e3d9bf1562",
        expected_job_blob_sha256="857d656e4e67c13290938633031cc1f30dbee969dd847e41b94d0f046836ffb9",
    ),
    ReusedReceiptPointer(
        job_id="g_a_l4_k106",
        source_suite="pilot",
        relative_path="replication/inputs/reused/synthetic/jobs/g_a_l4_k106.json",
        regime="lampeter_null0",
        arm="joint_em",
        manuscript_targets=("T2_A", "E1"),
        expected_policy_hash="3bda5ffeb3d1df1a70d6f80063a74961b58974f71077a4f0e388d69fdc78fa40",
        expected_inventory_hash="2c433e0f9dd3194ea55a2e0de0d2fed39505200ef8fbcf38a18616be8f7e43ab",
        expected_job_blob_sha256="d41dbe8e268880fc5c3ff92f7114d6201f7418958b20038f5dfde26042b2b1f5",
    ),
    ReusedReceiptPointer(
        job_id="g_a_l4_seg_k106",
        source_suite="pilot",
        relative_path="replication/inputs/reused/synthetic/jobs/g_a_l4_seg_k106.json",
        regime="lampeter_null0",
        arm="sp_unigram_mdl",
        manuscript_targets=("T2_A", "E1"),
        expected_policy_hash="417554fabc9c8b7818954d8869c2d30d832e43ed8b1a9f45fa38fc826d33bd59",
        expected_inventory_hash="2c433e0f9dd3194ea55a2e0de0d2fed39505200ef8fbcf38a18616be8f7e43ab",
        expected_job_blob_sha256="15d929a59563db90d511ccf35476cea61499b50cef69484fb69cbeee76ee8132",
    ),
    ReusedReceiptPointer(
        job_id="g_a_l5_k101",
        source_suite="pilot",
        relative_path="replication/inputs/reused/synthetic/jobs/g_a_l5_k101.json",
        regime="lampeter_null15",
        arm="joint_em",
        manuscript_targets=("T2_A", "E1", "FigE1"),
        expected_policy_hash="13968c5ba40188b21150d303e50c342160a7ed7103b0c45ded53f9d15184b2e4",
        expected_inventory_hash="2c433e0f9dd3194ea55a2e0de0d2fed39505200ef8fbcf38a18616be8f7e43ab",
        expected_job_blob_sha256="3b8023ba8dd6a034435bf6d61ff739a4ae7c7a252f8471078b6fe5c69e71e241",
    ),
    ReusedReceiptPointer(
        job_id="g_a_l5_k106",
        source_suite="pilot",
        relative_path="replication/inputs/reused/synthetic/jobs/g_a_l5_k106.json",
        regime="lampeter_null15",
        arm="joint_em",
        manuscript_targets=("T2_A", "E1", "FigE1"),
        expected_policy_hash="2249edbc102def2e2943efb854d8fe8d37a836f82b503506df47219eeceded78",
        expected_inventory_hash="2c433e0f9dd3194ea55a2e0de0d2fed39505200ef8fbcf38a18616be8f7e43ab",
        expected_job_blob_sha256="ff7379f77285c7d3f27bb163cb7ec66cdf3b10c731e71ec26322caa0c44fe099",
    ),
    ReusedReceiptPointer(
        job_id="g_a_l5_seg_k106",
        source_suite="pilot",
        relative_path="replication/inputs/reused/synthetic/jobs/g_a_l5_seg_k106.json",
        regime="lampeter_null15",
        arm="sp_unigram_mdl",
        manuscript_targets=("T2_A", "E1"),
        expected_policy_hash="153affcdb40d98969133f4e584d03521aa5b83762de7b89a58f97385eb412bd9",
        expected_inventory_hash="2c433e0f9dd3194ea55a2e0de0d2fed39505200ef8fbcf38a18616be8f7e43ab",
        expected_job_blob_sha256="44e2ba6275b783f6fbaf72cbe0c7c9a3a82995b132dec90b27b081e96a31b934",
    ),
    ReusedReceiptPointer(
        job_id="g_a_g48_k201",
        source_suite="pilot",
        relative_path="replication/inputs/reused/synthetic/jobs/g_a_g48_k201.json",
        regime="germanc_48",
        arm="joint_em",
        manuscript_targets=("T2_A", "E1"),
        expected_policy_hash="d40395d737c6af48a34d8f953f706991046c1a544a40aca343c26cca6a9a7496",
        expected_inventory_hash="670d4a2c1569fce5a5f1137ec828a3eb9aa556f14cd436ec245a09e3d9bf1562",
        expected_job_blob_sha256="367e0c2391fad3221ddaf3cefb3885a6235f3b7885e6a455458cd039f3196a94",
    ),
    ReusedReceiptPointer(
        job_id="g_a_g122_k201",
        source_suite="pilot",
        relative_path="replication/inputs/reused/synthetic/jobs/g_a_g122_k201.json",
        regime="germanc_122",
        arm="joint_em",
        manuscript_targets=("T2_A", "E1"),
        expected_policy_hash="d40395d737c6af48a34d8f953f706991046c1a544a40aca343c26cca6a9a7496",
        expected_inventory_hash="670d4a2c1569fce5a5f1137ec828a3eb9aa556f14cd436ec245a09e3d9bf1562",
        expected_job_blob_sha256="97d9e2bac0e6142e52e8584d1e51319eda68b99a6b3f1e182f9745c647f3fc02",
    ),
    ReusedReceiptPointer(
        job_id="b1_bazin_p1",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_bazin_p1.json",
        regime="bazin",
        arm="joint_em_kp1",
        manuscript_targets=("T2_B", "E2"),
        expected_policy_hash="b216439e71db26f642a0a8c9ac0e9970a12b28ea9706452b8057d03d172e6749",
        expected_inventory_hash="e5ecb1e972a6774dcad464bb14a7ad10a127f4a43bc18b9ff92d117a4d216e1e",
        expected_job_blob_sha256="23c1d727680285c8935e155b7aa896207333ff9ca785adb8594c483953d1faf2",
    ),
    ReusedReceiptPointer(
        job_id="b1_bazin_p4",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_bazin_p4.json",
        regime="bazin",
        arm="joint_em_kp4",
        manuscript_targets=("E2",),
        expected_policy_hash="747b6fcdb3f3f93bbc850876dc68ae4b941ee6344a5d900b86c416c06daf195d",
        expected_inventory_hash="8402d05c4d5c4b35b4db63b15b3ce0b572fc4137be438641f9de852be8554caf",
        expected_job_blob_sha256="13b2f714040980a88c557c537ce93a4f2b958344d62efacb687604c9d09657ec",
    ),
    ReusedReceiptPointer(
        job_id="b1_r5488_p1",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_r5488_p1.json",
        regime="sforza_r5488",
        arm="joint_em_kp1",
        manuscript_targets=("T2_B", "E2"),
        expected_policy_hash="b216439e71db26f642a0a8c9ac0e9970a12b28ea9706452b8057d03d172e6749",
        expected_inventory_hash="e5ecb1e972a6774dcad464bb14a7ad10a127f4a43bc18b9ff92d117a4d216e1e",
        expected_job_blob_sha256="02357a1891b716b5b9bc490f7d4ec5822f5f3645c3ecd179d9fbe4e47ab5b18f",
    ),
    ReusedReceiptPointer(
        job_id="b1_r5488_p4",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_r5488_p4.json",
        regime="sforza_r5488",
        arm="joint_em_kp4",
        manuscript_targets=("E2",),
        expected_policy_hash="747b6fcdb3f3f93bbc850876dc68ae4b941ee6344a5d900b86c416c06daf195d",
        expected_inventory_hash="33e236edf36015125f1c9710c17558b104043f152b8644f0e8292a4d48636ef7",
        expected_job_blob_sha256="ea508a429984aa8685b2a50d7b3ad468964c3d748227d8f8fc3ccddef25ecf1c",
    ),
    ReusedReceiptPointer(
        job_id="b1_r5579_p1",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_r5579_p1.json",
        regime="sforza_r5579",
        arm="joint_em_kp1",
        manuscript_targets=("T2_B", "E2"),
        expected_policy_hash="b216439e71db26f642a0a8c9ac0e9970a12b28ea9706452b8057d03d172e6749",
        expected_inventory_hash="e5ecb1e972a6774dcad464bb14a7ad10a127f4a43bc18b9ff92d117a4d216e1e",
        expected_job_blob_sha256="ecf8489ad85ab93342de505d275a2f6744082beffa8548d1335d19eae3911983",
    ),
    ReusedReceiptPointer(
        job_id="b1_r5579_p4",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_r5579_p4.json",
        regime="sforza_r5579",
        arm="joint_em_kp4",
        manuscript_targets=("E2",),
        expected_policy_hash="747b6fcdb3f3f93bbc850876dc68ae4b941ee6344a5d900b86c416c06daf195d",
        expected_inventory_hash="33e236edf36015125f1c9710c17558b104043f152b8644f0e8292a4d48636ef7",
        expected_job_blob_sha256="c4d0bca281c16756e7600f1e5ce63aaf508f69cdf2447969e4169c279b7ae94f",
    ),
    ReusedReceiptPointer(
        job_id="b1_ceva_44_hi_s0",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_ceva_44_hi_s0.json",
        regime="ceva",
        arm="joint_em_primary_s0",
        manuscript_targets=("T2_B", "E2", "E4_PkgD"),
        expected_policy_hash="c221602baf0001a878a1c3893c824689afef92d40daab4adfaf3ee306215e18a",
        expected_inventory_hash="33e236edf36015125f1c9710c17558b104043f152b8644f0e8292a4d48636ef7",
        expected_job_blob_sha256="41f8e059de6f7f15c66b66d90f55ea6aa1247b9812f8b91b00f17f4056d2821a",
    ),
    ReusedReceiptPointer(
        job_id="b1_ceva_44_hi_s11",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_ceva_44_hi_s11.json",
        regime="ceva",
        arm="joint_em_seed2_s11",
        manuscript_targets=("T2_B", "E2", "Fig4"),
        expected_policy_hash="aae2aeb950edc25217e453c95c05ace7b0b699fb59bc8729eb2a41169f38eecc",
        expected_inventory_hash="33e236edf36015125f1c9710c17558b104043f152b8644f0e8292a4d48636ef7",
        expected_job_blob_sha256="2ba44525925c1901a796b6df731f3f32bd85e1277c339beb924611fcd3579bc8",
    ),
    ReusedReceiptPointer(
        job_id="b1_acc_hi_s2",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_acc_hi_s2.json",
        regime="acciaiuoli_1757",
        arm="joint_em_primary_s2",
        manuscript_targets=("T2_B", "E2", "E4_PkgD"),
        expected_policy_hash="c53e0632a43398496d29cfec780f9fec094232f4be9822b2556594c0365fba6c",
        expected_inventory_hash="33e236edf36015125f1c9710c17558b104043f152b8644f0e8292a4d48636ef7",
        expected_job_blob_sha256="7114540eea01e2670d4d92b2c4dc1bd035d4dbfe4a7bdb1ddf0d16e8abd76997",
    ),
    ReusedReceiptPointer(
        job_id="b1_acc_hi_s11",
        source_suite="stage1",
        relative_path="replication/inputs/reused/archival/jobs/b1_acc_hi_s11.json",
        regime="acciaiuoli_1757",
        arm="joint_em_seed2_s11",
        manuscript_targets=("T2_B", "E2"),
        expected_policy_hash="b2464727fbc975c64451b62ffcf97e8a0a0647b59cad7fee192d1748d855845a",
        expected_inventory_hash="33e236edf36015125f1c9710c17558b104043f152b8644f0e8292a4d48636ef7",
        expected_job_blob_sha256="d856298044a8d147f9760ec78af9859d9f92b66634da51ebcab6064a6d45fd82",
    ),
)

# === Per-wave manifest builders ===

_LAMP_CODES_OOV: Final[Mapping[int, tuple[int, int]]] = {
    101: (0, 1),
    102: (1, 0),
    103: (0, 0),
    104: (1, 1),
    105: (2, 0),
    106: (0, 0),
}
_LAMP_N50_OOV: Final[Mapping[int, tuple[int, int]]] = {
    **_LAMP_CODES_OOV,
    105: (1, 0),
}
_LAMP_SEG_OOV: Final[Mapping[int, tuple[int, int]]] = {
    101: (0, 0),
    102: (0, 0),
    103: (0, 0),
    104: (1, 0),
    105: (0, 0),
    106: (0, 1),
}


def _build_wave_2a_core() -> list[Stage2JobSpec]:
    specs: list[Stage2JobSpec] = []
    hidden_archives: tuple[
        tuple[str, str, int, int, int, int, Literal[16, 32], int | None], ...
    ] = (
        ("morosini", "morosini", 3, 32, 455, 780, 16, None),
        ("francia32", "francia32", 4, 32, 815, 1300, 16, None),
        ("nunzio", "nunzio_1736", 1, 16, 1785, 2600, 16, None),
        ("pallotto", "pallotto_1628", 5, 16, 3445, 4800, 32, 1000),
    )
    for tag, regime, primary_seed, wsize, exp_s, to_s, ram_gib, chunk_len in hidden_archives:
        for seed in (primary_seed, ARCHIVAL_COMMON_SEED):
            specs.append(
                Stage2JobSpec(
                    job_id=f"s2a_{tag}_s{seed}",
                    wave="2a",
                    kind="group_b",
                    regime=regime,
                    arm="joint_em",
                    v1_run_id=f"p_histb_{regime}_em",
                    manuscript_targets=("T2_B", "E2"),
                    boundaries="hidden",
                    max_code_length=4,
                    max_unit_length=4,
                    reference_selector="italian_tuscan_prose",
                    reference_word_cap=100_000,
                    ortho_fold="latin_uv_ij",
                    escape_mode="on",
                    mdl_length_scale=1.0,
                    start_kind="auto",
                    starts=128,
                    max_updates=250,
                    wave_size=wsize,
                    key_seed=0,
                    search_seed=seed,
                    timeout_s=to_s,
                    expected_worker_s=exp_s,
                    expected_val_oov=0,
                    expected_eval_oov=0,
                    host_ram_gib=ram_gib,
                    chunk_passages_len=chunk_len,
                )
            )
    classics: tuple[tuple[str, str, int, str, Stage2OrthoFold, int, int, int, int], ...] = (
        ("zodiac408", "zodiac_408", 3, "english_modern_100k", "none", 50, 180, 0, 0),
        ("borg", "borg", 2, "latin_library_100k", "latin_uv_ij", 805, 1300, 4, 14),
        ("copiale", "copiale", 12, "german_germanc_100k", "none", 695, 1200, 4, 65),
    )
    for tag, regime, kc, ref, fold, exp_s, to_s, vo, eo in classics:
        specs.append(
            Stage2JobSpec(
                job_id=f"s2a_{tag}_p1",
                wave="2a",
                kind="group_b",
                regime=regime,
                arm="joint_em",
                v1_run_id=f"p_histb_{regime}_em",
                manuscript_targets=("T2_B", "E2"),
                boundaries="codes",
                max_code_length=kc,
                max_unit_length=1,
                reference_selector=ref,
                reference_word_cap=100_000,
                ortho_fold=fold,
                escape_mode="off",
                mdl_length_scale=0.0,
                start_kind="dirichlet",
                starts=128,
                max_updates=250,
                wave_size=32,
                key_seed=0,
                search_seed=ARCHIVAL_COMMON_SEED,
                timeout_s=to_s,
                expected_worker_s=exp_s,
                expected_val_oov=vo,
                expected_eval_oov=eo,
            )
        )
    seg_archives: tuple[tuple[str, str, int, int, int, int, int], ...] = (
        ("morosini", "morosini", 32, 295, 600, 0, 0),
        ("francia32", "francia32", 32, 405, 720, 0, 4),
        ("acciaiuoli", "acciaiuoli_1757", 32, 260, 540, 0, 0),
        ("nunzio", "nunzio_1736", 32, 385, 720, 0, 0),
        ("ceva", "ceva", 32, 660, 1100, 0, 0),
        ("pallotto", "pallotto_1628", 16, 1250, 2100, 0, 0),
    )
    for tag, regime, wsize, exp_s, to_s, vo, eo in seg_archives:
        targs: tuple[str, ...] = ("T2_B", "E2", "Fig4") if regime == "ceva" else ("T2_B", "E2")
        specs.append(
            Stage2JobSpec(
                job_id=f"s2a_{tag}_seg",
                wave="2a",
                kind="group_b",
                regime=regime,
                arm="sp_unigram_mdl",
                v1_run_id=f"p_histb_{regime}_unigram_mdl_em",
                manuscript_targets=targs,
                boundaries="codes",
                max_code_length=4,
                max_unit_length=4,
                reference_selector="italian_tuscan_prose",
                reference_word_cap=100_000,
                ortho_fold="latin_uv_ij",
                escape_mode="off",
                mdl_length_scale=0.0,
                start_kind="dirichlet",
                starts=128,
                max_updates=250,
                wave_size=wsize,
                key_seed=0,
                search_seed=ARCHIVAL_COMMON_SEED,
                timeout_s=to_s,
                expected_worker_s=exp_s,
                expected_val_oov=vo,
                expected_eval_oov=eo,
            )
        )
    return specs


def _build_wave_2a_opt() -> list[Stage2JobSpec]:
    items: tuple[tuple[str, str, int, str, Stage2OrthoFold, int, int, int, int], ...] = (
        ("zodiac408", "zodiac_408", 3, "english_modern_100k", "none", 100, 300, 0, 0),
        ("borg", "borg", 2, "latin_library_100k", "latin_uv_ij", 1550, 2500, 4, 14),
        ("copiale", "copiale", 12, "german_germanc_100k", "none", 1250, 2200, 4, 65),
    )
    return [
        Stage2JobSpec(
            job_id=f"s2a_opt_{tag}_p4",
            wave="2a-opt",
            kind="group_b",
            regime=regime,
            arm="joint_em",
            v1_run_id=f"p_kp4_{regime}_em",
            manuscript_targets=("E2",),
            boundaries="codes",
            max_code_length=kc,
            max_unit_length=4,
            reference_selector=ref,
            reference_word_cap=100_000,
            ortho_fold=fold,
            escape_mode="off",
            mdl_length_scale=0.0,
            start_kind="dirichlet",
            starts=128,
            max_updates=250,
            wave_size=32,
            key_seed=0,
            search_seed=ARCHIVAL_COMMON_SEED,
            timeout_s=to_s,
            expected_worker_s=exp_s,
            expected_val_oov=vo,
            expected_eval_oov=eo,
            is_optional=True,
        )
        for tag, regime, kc, ref, fold, exp_s, to_s, vo, eo in items
    ]


def _group_a_spec(
    *,
    job_id: str,
    wave: Stage2WaveName,
    regime: str,
    arm: Stage2Arm,
    v1_run_id: str | None,
    targets: tuple[str, ...],
    boundaries: Stage2Boundary,
    kc: int,
    kp: int,
    ref: str,
    key_seed: int,
    timeout_s: int,
    expected_worker_s: int,
    oov: tuple[int, int],
    max_updates: int = 120,
    noise_rate_pct: int = 0,
    lm_order: int = 6,
    regularization: Literal["pr1", "none"] = "pr1",
    allow_nulls: bool = True,
    null_prior: float = 0.05,
    learn_null_fraction: bool = True,
    mdl_length_scale: float | None = None,
    start_kind: Stage2StartKind | None = None,
    enable_replay: bool = False,
    is_optional: bool = False,
) -> Stage2JobSpec:
    is_hidden = boundaries == "hidden"
    eff_mdl = (1.0 if is_hidden else 0.0) if mdl_length_scale is None else mdl_length_scale
    default_sk: Stage2StartKind = "auto" if is_hidden else "dirichlet"
    eff_sk: Stage2StartKind = default_sk if start_kind is None else start_kind
    return Stage2JobSpec(
        job_id=job_id,
        wave=wave,
        kind="group_a",
        regime=regime,
        arm=arm,
        v1_run_id=v1_run_id,
        manuscript_targets=targets,
        boundaries=boundaries,
        max_code_length=kc,
        max_unit_length=kp,
        reference_selector=ref,
        reference_word_cap=100_000,
        ortho_fold="none",
        escape_mode="on" if is_hidden else "off",
        mdl_length_scale=eff_mdl,
        start_kind=eff_sk,
        starts=64,
        max_updates=max_updates,
        wave_size=32,
        key_seed=key_seed,
        search_seed=key_seed,
        timeout_s=timeout_s,
        expected_worker_s=expected_worker_s,
        expected_val_oov=oov[0],
        expected_eval_oov=oov[1],
        lm_order=lm_order,
        regularization=regularization,
        allow_nulls=allow_nulls,
        null_prior=null_prior,
        learn_null_fraction=learn_null_fraction,
        noise_rate_pct=noise_rate_pct,
        enable_replay=enable_replay,
        is_optional=is_optional,
    )


def _build_wave_2b_clean_controls() -> list[Stage2JobSpec]:
    specs: list[Stage2JobSpec] = []
    for k in (102, 103, 104, 105, 106):
        specs.append(
            _group_a_spec(
                job_id=f"s2b_l1_k{k}",
                wave="2b",
                regime="lampeter_a1",
                arm="joint_em",
                v1_run_id=f"p_grid_a1_em_k{k}",
                targets=("T2_A", "E1", "FigE1"),
                boundaries="codes",
                kc=4,
                kp=1,
                ref="english_lampeter_100k",
                key_seed=k,
                timeout_s=300,
                expected_worker_s=135,
                oov=_LAMP_CODES_OOV[k],
            )
        )
    for k in range(101, 107):
        specs.append(
            _group_a_spec(
                job_id=f"s2b_l2_n15_k{k}",
                wave="2b",
                regime="lampeter_a1",
                arm="joint_em",
                v1_run_id=f"p_noise_a1_em_n15_k{k}",
                targets=("T2_A", "E1", "FigE1"),
                boundaries="codes",
                kc=4,
                kp=1,
                ref="english_lampeter_100k",
                key_seed=k,
                timeout_s=300,
                expected_worker_s=135,
                oov=_LAMP_CODES_OOV[k],
                noise_rate_pct=15,
            )
        )
    for k in (102, 103, 104, 105, 106):
        specs.append(
            _group_a_spec(
                job_id=f"s2b_l3_k{k}",
                wave="2b",
                regime="lampeter_a2",
                arm="joint_em",
                v1_run_id=f"p_grid_a2_em_k{k}",
                targets=("T2_A", "E1"),
                boundaries="codes",
                kc=4,
                kp=1,
                ref="english_lampeter_100k",
                key_seed=k,
                timeout_s=300,
                expected_worker_s=140,
                oov=_LAMP_CODES_OOV[k],
            )
        )
    for k in (101, 102, 103, 104, 105):
        specs.append(
            _group_a_spec(
                job_id=f"s2b_l4_k{k}",
                wave="2b",
                regime="lampeter_null0",
                arm="joint_em",
                v1_run_id=f"p_grid_b3_em_k{k}",
                targets=("T2_A", "E1"),
                boundaries="hidden",
                kc=4,
                kp=4,
                ref="english_lampeter_100k",
                key_seed=k,
                timeout_s=420,
                expected_worker_s=195,
                oov=(0, 0),
            )
        )
    for k in (102, 103, 104, 105):
        specs.append(
            _group_a_spec(
                job_id=f"s2b_l5_k{k}",
                wave="2b",
                regime="lampeter_null15",
                arm="joint_em",
                v1_run_id=f"p_grid_b4_em_k{k}",
                targets=("T2_A", "E1", "Fig4", "FigE1"),
                boundaries="hidden",
                kc=4,
                kp=4,
                ref="english_lampeter_100k",
                key_seed=k,
                timeout_s=480,
                expected_worker_s=215,
                oov=(0, 0),
                enable_replay=True,
            )
        )
    return specs


def _build_wave_2b_germanc_and_noise() -> list[Stage2JobSpec]:
    specs: list[Stage2JobSpec] = []
    for k in (202, 203):
        specs.append(
            _group_a_spec(
                job_id=f"s2b_g48_k{k}",
                wave="2b",
                regime="germanc_48",
                arm="joint_em",
                v1_run_id=f"p_germanc_g48_em_k{k}",
                targets=("T2_A", "E1"),
                boundaries="codes",
                kc=3,
                kp=1,
                ref="german_germanc_100k",
                key_seed=k,
                timeout_s=210,
                expected_worker_s=70,
                oov=(4, 2),
            )
        )
    for k in (202, 203):
        specs.append(
            _group_a_spec(
                job_id=f"s2b_g122_k{k}",
                wave="2b",
                regime="germanc_122",
                arm="joint_em",
                v1_run_id=f"p_germanc_g122_em_k{k}",
                targets=("T2_A", "E1", "Fig4"),
                boundaries="codes",
                kc=3,
                kp=1,
                ref="german_germanc_100k",
                key_seed=k,
                timeout_s=210,
                expected_worker_s=75,
                oov=(4, 2),
                enable_replay=True,
            )
        )
    for rate in (15, 30, 50):
        for k in range(101, 107):
            specs.append(
                _group_a_spec(
                    job_id=f"s2b_l5_n{rate:02d}_k{k}",
                    wave="2b",
                    regime="lampeter_null15",
                    arm="joint_em",
                    v1_run_id=f"p_noise_b4_em_n{rate:02d}_k{k}",
                    targets=("FigE1",),
                    boundaries="hidden",
                    kc=4,
                    kp=4,
                    ref="english_lampeter_100k",
                    key_seed=k,
                    timeout_s=450,
                    expected_worker_s=210,
                    oov=(0, 0),
                    noise_rate_pct=rate,
                )
            )
    return specs


def _build_wave_2b_seg_and_ext240() -> list[Stage2JobSpec]:
    specs: list[Stage2JobSpec] = []
    for tag, regime, v1_cell in (
        ("l4", "lampeter_null0", "b3"),
        ("l5", "lampeter_null15", "b4"),
    ):
        for k in (101, 102, 103, 104, 105):
            specs.append(
                _group_a_spec(
                    job_id=f"s2b_{tag}_seg_k{k}",
                    wave="2b",
                    regime=regime,
                    arm="sp_unigram_mdl",
                    v1_run_id=f"p_grid_{v1_cell}_unigram_mdl_em_k{k}",
                    targets=("T2_A", "E1"),
                    boundaries="codes",
                    kc=4,
                    kp=4,
                    ref="english_lampeter_100k",
                    key_seed=k,
                    timeout_s=270,
                    expected_worker_s=120,
                    oov=_LAMP_SEG_OOV[k],
                )
            )
    for tag, regime, exp_s, to_s in (
        ("l4", "lampeter_null0", 360, 720),
        ("l5", "lampeter_null15", 380, 750),
    ):
        for k in range(101, 107):
            specs.append(
                _group_a_spec(
                    job_id=f"s2b_{tag}_ext240_k{k}",
                    wave="2b",
                    regime=regime,
                    arm="joint_em",
                    v1_run_id=None,
                    targets=("E4_Sens",),
                    boundaries="hidden",
                    kc=4,
                    kp=4,
                    ref="english_lampeter_100k",
                    key_seed=k,
                    timeout_s=to_s,
                    expected_worker_s=exp_s,
                    oov=(0, 0),
                    max_updates=240,
                )
            )
    for k in (201, 202, 203):
        specs.append(
            _group_a_spec(
                job_id=f"s2b_g122_ext240_k{k}",
                wave="2b",
                regime="germanc_122",
                arm="joint_em",
                v1_run_id=None,
                targets=("E4_Sens",),
                boundaries="codes",
                kc=3,
                kp=1,
                ref="german_germanc_100k",
                key_seed=k,
                timeout_s=300,
                expected_worker_s=130,
                oov=(4, 2),
                max_updates=240,
            )
        )
    return specs


def _build_wave_2b_core() -> list[Stage2JobSpec]:
    return [
        *_build_wave_2b_clean_controls(),
        *_build_wave_2b_germanc_and_noise(),
        *_build_wave_2b_seg_and_ext240(),
    ]


def _build_wave_2b_opt() -> list[Stage2JobSpec]:
    specs: list[Stage2JobSpec] = []
    for rate in (30, 50):
        oov_map = _LAMP_N50_OOV if rate == 50 else _LAMP_CODES_OOV
        for k in range(101, 107):
            specs.append(
                _group_a_spec(
                    job_id=f"s2b_opt_l1_n{rate:02d}_k{k}",
                    wave="2b-opt",
                    regime="lampeter_a1",
                    arm="joint_em",
                    v1_run_id=f"p_noise_a1_em_n{rate:02d}_k{k}",
                    targets=("FigE1",),
                    boundaries="codes",
                    kc=4,
                    kp=1,
                    ref="english_lampeter_100k",
                    key_seed=k,
                    timeout_s=300,
                    expected_worker_s=135,
                    oov=oov_map[k],
                    noise_rate_pct=rate,
                    is_optional=True,
                )
            )
    return specs


def _build_wave_2c_ablations() -> list[Stage2JobSpec]:
    specs: list[Stage2JobSpec] = []
    # L5 (6 keys x 5 ablations = 30)
    l5_abls: tuple[
        tuple[
            str,
            Stage2Arm,
            int,
            Literal["pr1", "none"],
            bool,
            float,
            bool,
            float,
            Stage2StartKind,
            int,
            int,
        ],
        ...,
    ] = (
        ("no_pr1", "abl_no_pr1", 6, "none", True, 0.05, True, 1.0, "auto", 205, 450),
        ("order2", "abl_order2", 2, "pr1", True, 0.05, True, 1.0, "auto", 130, 360),
        (
            "no_mdl_len",
            "abl_no_mdl_len",
            6,
            "pr1",
            True,
            0.05,
            True,
            0.0,
            "width_stratified",
            205,
            450,
        ),
        ("no_nulls", "abl_no_nulls", 6, "pr1", False, 0.0, False, 1.0, "auto", 205, 450),
        ("dirichlet", "abl_dirichlet", 6, "pr1", True, 0.05, True, 1.0, "dirichlet", 205, 450),
    )
    for tag, arm, order, reg, allow_n, n_prior, learn_n, mdl_s, sk, exp_s, to_s in l5_abls:
        for k in range(101, 107):
            specs.append(
                _group_a_spec(
                    job_id=f"s2c_abl_l5_{tag}_k{k}",
                    wave="2c",
                    regime="lampeter_null15",
                    arm=arm,
                    v1_run_id=None,
                    targets=("Fig4",),
                    boundaries="hidden",
                    kc=4,
                    kp=4,
                    ref="english_lampeter_100k",
                    key_seed=k,
                    timeout_s=to_s,
                    expected_worker_s=exp_s,
                    oov=(0, 0),
                    lm_order=order,
                    regularization=reg,
                    allow_nulls=allow_n,
                    null_prior=n_prior,
                    learn_null_fraction=learn_n,
                    mdl_length_scale=mdl_s,
                    start_kind=sk,
                )
            )
    # G122 (3 keys x 3 non-trivial ablations = 9; omits no-op no_mdl_len & dirichlet)
    g122_abls: tuple[
        tuple[str, Stage2Arm, int, Literal["pr1", "none"], bool, float, bool, int, int], ...
    ] = (
        ("no_pr1", "abl_no_pr1", 6, "none", True, 0.05, True, 70, 210),
        ("order2", "abl_order2", 2, "pr1", True, 0.05, True, 50, 210),
        ("no_nulls", "abl_no_nulls", 6, "pr1", False, 0.0, False, 70, 210),
    )
    for tag, arm, order, reg, allow_n, n_prior, learn_n, exp_s, to_s in g122_abls:
        for k in (201, 202, 203):
            specs.append(
                _group_a_spec(
                    job_id=f"s2c_abl_g122_{tag}_k{k}",
                    wave="2c",
                    regime="germanc_122",
                    arm=arm,
                    v1_run_id=None,
                    targets=("Fig4",),
                    boundaries="codes",
                    kc=3,
                    kp=1,
                    ref="german_germanc_100k",
                    key_seed=k,
                    timeout_s=to_s,
                    expected_worker_s=exp_s,
                    oov=(4, 2),
                    lm_order=order,
                    regularization=reg,
                    allow_nulls=allow_n,
                    null_prior=n_prior,
                    learn_null_fraction=learn_n,
                )
            )
    # Ceva 128x250 s0 x 5 ablations
    ceva_abls: tuple[
        tuple[
            str,
            Stage2Arm,
            int,
            Literal["pr1", "none"],
            bool,
            float,
            bool,
            float,
            Stage2StartKind,
            int,
            int,
        ],
        ...,
    ] = (
        ("no_pr1", "abl_no_pr1", 6, "none", True, 0.05, True, 1.0, "auto", 1250, 1900),
        ("order2", "abl_order2", 2, "pr1", True, 0.05, True, 1.0, "auto", 600, 1100),
        (
            "no_mdl_len",
            "abl_no_mdl_len",
            6,
            "pr1",
            True,
            0.05,
            True,
            0.0,
            "width_stratified",
            1250,
            1900,
        ),
        ("no_nulls", "abl_no_nulls", 6, "pr1", False, 0.0, False, 1.0, "auto", 1250, 1900),
        ("dirichlet", "abl_dirichlet", 6, "pr1", True, 0.05, True, 1.0, "dirichlet", 1250, 1900),
    )
    for tag, arm, order, reg, allow_n, n_prior, learn_n, mdl_s, sk, exp_s, to_s in ceva_abls:
        specs.append(
            Stage2JobSpec(
                job_id=f"s2c_abl_ceva_{tag}",
                wave="2c",
                kind="group_b",
                regime="ceva",
                arm=arm,
                v1_run_id=None,
                manuscript_targets=("Fig4", "E2"),
                boundaries="hidden",
                max_code_length=4,
                max_unit_length=4,
                reference_selector="italian_tuscan_prose",
                reference_word_cap=100_000,
                ortho_fold="latin_uv_ij",
                escape_mode="on",
                mdl_length_scale=mdl_s,
                start_kind=sk,
                starts=128,
                max_updates=250,
                wave_size=32,
                key_seed=0,
                search_seed=0,
                timeout_s=to_s,
                expected_worker_s=exp_s,
                expected_val_oov=0,
                expected_eval_oov=0,
                lm_order=order,
                regularization=reg,
                allow_nulls=allow_n,
                null_prior=n_prior,
                learn_null_fraction=learn_n,
                compute_consensus=(tag == "order2"),
            )
        )
    return specs


def _build_wave_2c_replay_pkgd_stress() -> list[Stage2JobSpec]:
    specs: list[Stage2JobSpec] = [
        # 4 Fig 4 replay backfills (L5 k101/k106, G122 k201, Ceva s0)
        _group_a_spec(
            job_id="s2c_replay_l5_k101",
            wave="2c",
            regime="lampeter_null15",
            arm="replay_backfill",
            v1_run_id="p_grid_b4_em_k101",
            targets=("Fig4",),
            boundaries="hidden",
            kc=4,
            kp=4,
            ref="english_lampeter_100k",
            key_seed=101,
            timeout_s=500,
            expected_worker_s=230,
            oov=(0, 0),
            enable_replay=True,
        ),
        _group_a_spec(
            job_id="s2c_replay_l5_k106",
            wave="2c",
            regime="lampeter_null15",
            arm="replay_backfill",
            v1_run_id="p_grid_b4_em_k106",
            targets=("Fig4",),
            boundaries="hidden",
            kc=4,
            kp=4,
            ref="english_lampeter_100k",
            key_seed=106,
            timeout_s=500,
            expected_worker_s=230,
            oov=(0, 0),
            enable_replay=True,
        ),
        _group_a_spec(
            job_id="s2c_replay_g122_k201",
            wave="2c",
            regime="germanc_122",
            arm="replay_backfill",
            v1_run_id="p_germanc_g122_em_k201",
            targets=("Fig4",),
            boundaries="codes",
            kc=3,
            kp=1,
            ref="german_germanc_100k",
            key_seed=201,
            timeout_s=210,
            expected_worker_s=75,
            oov=(4, 2),
            enable_replay=True,
        ),
        Stage2JobSpec(
            job_id="s2c_replay_ceva_s0",
            wave="2c",
            kind="group_b",
            regime="ceva",
            arm="replay_backfill",
            v1_run_id="p_histb_ceva_em",
            manuscript_targets=("Fig4", "E2"),
            boundaries="hidden",
            max_code_length=4,
            max_unit_length=4,
            reference_selector="italian_tuscan_prose",
            reference_word_cap=100_000,
            ortho_fold="latin_uv_ij",
            escape_mode="on",
            mdl_length_scale=1.0,
            start_kind="auto",
            starts=128,
            max_updates=250,
            wave_size=32,
            key_seed=0,
            search_seed=0,
            timeout_s=2400,
            expected_worker_s=1500,
            expected_val_oov=0,
            expected_eval_oov=0,
            enable_replay=True,
            compute_consensus=True,
        ),
    ]
    # Package D Option D1 (128x250, 6 new jobs; reuses Stage 1 b1_ceva_44_hi_s0 & b1_acc_hi_s2)
    pkgd_cells: tuple[
        tuple[str, str, Stage2Arm, str, Stage2InventoryPolicy, int, int, int, int], ...
    ] = (
        (
            "ceva_prose_narrow",
            "ceva",
            "pkgd_prose_narrow",
            "italian_tuscan_prose",
            "prose_narrow_fixed",
            0,
            32,
            860,
            1400,
        ),
        (
            "ceva_ariosto_narrow",
            "ceva",
            "pkgd_ariosto_narrow",
            "italian_tuscan_ariosto_32chunks",
            "prose_narrow_fixed",
            0,
            32,
            860,
            1400,
        ),
        (
            "ceva_ariosto_wide",
            "ceva",
            "pkgd_ariosto_wide",
            "italian_tuscan_ariosto_32chunks",
            "prose_wide_fixed",
            0,
            32,
            1265,
            1900,
        ),
        (
            "acc_prose_narrow",
            "acciaiuoli_1757",
            "pkgd_prose_narrow",
            "italian_tuscan_prose",
            "prose_narrow_fixed",
            2,
            16,
            1340,
            2100,
        ),
        (
            "acc_ariosto_narrow",
            "acciaiuoli_1757",
            "pkgd_ariosto_narrow",
            "italian_tuscan_ariosto_32chunks",
            "prose_narrow_fixed",
            2,
            16,
            1340,
            2100,
        ),
        (
            "acc_ariosto_wide",
            "acciaiuoli_1757",
            "pkgd_ariosto_wide",
            "italian_tuscan_ariosto_32chunks",
            "prose_wide_fixed",
            2,
            16,
            2065,
            2900,
        ),
    )
    for tag, regime, arm, ref, inv_pol, seed, wsize, exp_s, to_s in pkgd_cells:
        narrow_ovr = NARROW_PROSE_UNITS_BY_LENGTH if inv_pol == "prose_narrow_fixed" else None
        specs.append(
            Stage2JobSpec(
                job_id=f"s2c_pkgd_{tag}",
                wave="2c",
                kind="group_b",
                regime=regime,
                arm=arm,
                v1_run_id=None,
                manuscript_targets=("E4_PkgD",),
                boundaries="hidden",
                max_code_length=4,
                max_unit_length=4,
                reference_selector=ref,
                reference_word_cap=100_000,
                ortho_fold="latin_uv_ij",
                escape_mode="on",
                mdl_length_scale=1.0,
                start_kind="auto",
                starts=128,
                max_updates=250,
                wave_size=wsize,
                key_seed=0,
                search_seed=seed,
                timeout_s=to_s,
                expected_worker_s=exp_s,
                expected_val_oov=0,
                expected_eval_oov=0,
                inventory_policy=inv_pol,
                plain_units_by_length=narrow_ovr,
            )
        )
    # 4 Stress cases at 128x250
    stress_cells: tuple[
        tuple[str, str, Stage2Arm, str, int, int, Stage2InventoryPolicy, int, int], ...
    ] = (
        (
            "ceva_venetian",
            "ceva",
            "stress_venetian",
            "italian_sanudo_100k",
            100_000,
            6,
            "native",
            1265,
            1900,
        ),
        (
            "ceva_1k_6g",
            "ceva",
            "stress_1k_6g",
            "italian_tuscan_prose_1k",
            1_000,
            6,
            "prose_wide_fixed",
            1000,
            1600,
        ),
        (
            "ceva_1k_2g",
            "ceva",
            "stress_1k_2g",
            "italian_tuscan_prose_1k",
            1_000,
            2,
            "prose_wide_fixed",
            550,
            1000,
        ),
        (
            "biglia",
            "biglia",
            "stress_biglia",
            "italian_tuscan_prose",
            100_000,
            6,
            "native",
            280,
            600,
        ),
    )
    for tag, regime, arm, ref, cap, order, inv_pol, exp_s, to_s in stress_cells:
        specs.append(
            Stage2JobSpec(
                job_id=f"s2c_stress_{tag}",
                wave="2c",
                kind="group_b",
                regime=regime,
                arm=arm,
                v1_run_id=f"p_neg_{tag}",
                manuscript_targets=("E2_Stress",),
                boundaries="hidden",
                max_code_length=4,
                max_unit_length=4,
                reference_selector=ref,
                reference_word_cap=cap,
                ortho_fold="latin_uv_ij",
                escape_mode="on",
                mdl_length_scale=1.0,
                start_kind="auto",
                starts=128,
                max_updates=250,
                wave_size=32,
                key_seed=0,
                search_seed=0,
                timeout_s=to_s,
                expected_worker_s=exp_s,
                expected_val_oov=0,
                expected_eval_oov=0,
                lm_order=order,
                inventory_policy=inv_pol,
                compute_consensus=True,
            )
        )
    return specs


def _build_wave_2d_group_c() -> list[Stage2JobSpec]:
    specs: list[Stage2JobSpec] = []
    sets: tuple[
        tuple[
            str,
            Stage2Kind,
            str,
            Stage2Boundary,
            int,
            str,
            Stage2OrthoFold,
            int,
            int,
            int,
            int,
            int,
            int,
            tuple[int, int, int] | None,
        ],
        ...,
    ] = (
        (
            "cosimo",
            "group_c_historical",
            "cosimo_1538",
            "hidden",
            4,
            "italian_tuscan_prose",
            "latin_uv_ij",
            0,
            ARCHIVAL_COMMON_SEED,
            145,
            330,
            0,
            0,
            None,
        ),
        (
            "sforza1492",
            "group_c_historical",
            "sforza_r5521_p2",
            "codes",
            1,
            "italian_tuscan_prose",
            "latin_uv_ij",
            0,
            ARCHIVAL_COMMON_SEED,
            65,
            180,
            0,
            0,
            None,
        ),
        (
            "branicki",
            "group_c_historical",
            "branicki_446",
            "codes",
            1,
            "french_historical_100k",
            "latin_uv_ij",
            0,
            ARCHIVAL_COMMON_SEED,
            50,
            180,
            4,
            4,
            None,
        ),
        (
            "lampsmall",
            "group_c_control",
            "lampeter_null15",
            "hidden",
            4,
            "english_lampeter_100k",
            "none",
            101,
            101,
            80,
            210,
            0,
            0,
            LAMPETER_SMALL_EVENTS,
        ),
        (
            "ceva_fr",
            "group_c_historical",
            "ceva",
            "hidden",
            4,
            "french_historical_100k",
            "latin_uv_ij",
            0,
            ARCHIVAL_COMMON_SEED,
            345,
            600,
            0,
            0,
            None,
        ),
        (
            "goertz",
            "group_c_historical",
            "goertz_r4350",
            "codes",
            1,
            "german_germanc_100k",
            "none",
            0,
            ARCHIVAL_COMMON_SEED,
            28,
            150,
            2,
            2,
            None,
        ),
    )
    for tag, kind, regime, bnd, kp, ref, fold, kseed, sseed, exp_s, to_s, vo, eo, ev_cnts in sets:
        is_hidden = bnd == "hidden"
        for rep in (None, *range(19)):
            jid = f"s2d_{tag}_intact" if rep is None else f"s2d_{tag}_shuf_{rep:02d}"
            specs.append(
                Stage2JobSpec(
                    job_id=jid,
                    wave="2d",
                    kind=kind,
                    regime=regime,
                    arm="group_c_intact" if rep is None else "group_c_shuffle",
                    v1_run_id=None,
                    manuscript_targets=("T3", "FigE2"),
                    boundaries=bnd,
                    max_code_length=4,
                    max_unit_length=kp,
                    reference_selector=ref,
                    reference_word_cap=100_000,
                    ortho_fold=fold,
                    escape_mode="on" if is_hidden else "off",
                    mdl_length_scale=1.0 if is_hidden else 0.0,
                    start_kind="auto" if is_hidden else "dirichlet",
                    starts=48,
                    max_updates=120,
                    wave_size=24 if is_hidden else 32,
                    key_seed=kseed,
                    search_seed=sseed,
                    timeout_s=to_s,
                    expected_worker_s=exp_s,
                    expected_val_oov=vo,
                    expected_eval_oov=eo,
                    replicate=rep,
                    event_counts=ev_cnts,
                    compute_consensus=True,
                )
            )
    return specs


STAGE2_SPECS: Final[tuple[Stage2JobSpec, ...]] = tuple(
    [
        *_build_wave_2a_core(),
        *_build_wave_2a_opt(),
        *_build_wave_2b_core(),
        *_build_wave_2b_opt(),
        *_build_wave_2c_ablations(),
        *_build_wave_2c_replay_pkgd_stress(),
        *_build_wave_2d_group_c(),
    ]
)

STAGE2_SPECS_BY_ID: Final[Mapping[str, Stage2JobSpec]] = {s.job_id: s for s in STAGE2_SPECS}

# === Lookup and budget arithmetic ===


def usd_per_sec_for_spec(spec: Stage2JobSpec) -> float:
    """Return Modal combined H100+4CPU+RAM rate for ``spec``.

    Examples:
        >>> usd_per_sec_for_spec(STAGE2_SPECS_BY_ID["s2a_pallotto_s5"])
        0.001316
        >>> usd_per_sec_for_spec(STAGE2_SPECS_BY_ID["s2a_morosini_s3"])
        0.00128
    """
    return H100_32G_USD_PER_SEC if spec.host_ram_gib == 32 else H100_16G_USD_PER_SEC


def specs_for_stage2_wave(
    wave: Stage2WaveName | Literal["core", "all"],
) -> tuple[Stage2JobSpec, ...]:
    """Return ordered specs belonging to one wave, all core waves (267), or all waves (282).

    Examples:
        >>> len(specs_for_stage2_wave("core")), len(specs_for_stage2_wave("all"))
        (267, 282)
        >>> tuple(len(specs_for_stage2_wave(w)) for w in STAGE2_ALL_WAVES)
        (17, 3, 72, 12, 58, 120)
    """
    if wave == "all":
        return STAGE2_SPECS
    if wave == "core":
        return tuple(s for s in STAGE2_SPECS if not s.is_optional)
    return tuple(s for s in STAGE2_SPECS if s.wave == wave)


def job_reservation_usd(spec: Stage2JobSpec) -> float:
    """Return exact worst-case single-attempt gross reservation for one Stage 2 job.

    Examples:
        >>> round(job_reservation_usd(STAGE2_SPECS_BY_ID["s2a_pallotto_s5"]), 4)
        6.4023
    """
    return float(spec.timeout_s + OVERHEAD_RESERVE_S) * usd_per_sec_for_spec(spec)


def compute_stage2_reservation_usd(specs: Sequence[Stage2JobSpec] = STAGE2_SPECS) -> float:
    """Sum exact single-attempt reservations across ``specs``.

    Examples:
        >>> round(compute_stage2_reservation_usd(specs_for_stage2_wave("core")), 2) <= 197.0
        True
    """
    return sum(job_reservation_usd(s) for s in specs)


def compute_stage2_expected_ledger_usd(specs: Sequence[Stage2JobSpec] = STAGE2_SPECS) -> float:
    """Sum expected conservative ledger-booked USD (``worker_s + 65s`` overhead) across ``specs``.

    Examples:
        >>> compute_stage2_expected_ledger_usd(specs_for_stage2_wave("2a")) > 20.0
        True
    """
    return sum(
        float(s.expected_worker_s + OVERHEAD_RESERVE_S) * usd_per_sec_for_spec(s) for s in specs
    )


def compute_stage2_expected_modal_usd(
    specs: Sequence[Stage2JobSpec] = STAGE2_SPECS, *, assumed_overhead_s: int = 15
) -> float:
    """Estimate expected Modal invoice USD assuming ``assumed_overhead_s`` container overhead.

    Examples:
        >>> compute_stage2_expected_modal_usd(specs_for_stage2_wave("2a")) > 20.0
        True
    """
    return sum(
        float(s.expected_worker_s + assumed_overhead_s) * usd_per_sec_for_spec(s) for s in specs
    )
