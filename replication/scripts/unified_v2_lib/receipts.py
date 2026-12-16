"""Read-only receipt loading, canonical SHA-256 pinning, and completeness validation.

File map:
- Types and source paths: frozen records for receipt pools, loaded receipts, and crosswalk claims.
- Expected manifests: declarative IDs for 267 core Stage 2, 15 additional, 19 reused, 17 prose SA,
  non-Italian locked-v1 baselines, and 6 selective L6/L7 failure receipts.
- JSON boundary helpers: strict narrowing utilities without Any or cast.
- Loader and completeness verification: read-only SHA-256 loading and strict vs partial-ok checks.
"""

# pyright: strict

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from enum import Enum, auto
from pathlib import Path
from types import MappingProxyType
from typing import Final, TypeGuard

from attrs import define

# === Types and source paths ===


class ReceiptPool(Enum):
    """Source pool tag identifying where an immutable receipt originated."""

    STAGE2_CORE = auto()
    STAGE2_OPTIONAL = auto()
    REUSED_PILOT_STAGE1 = auto()
    PROSE_SA_BASELINE = auto()
    LOCKED_V1_BASELINE = auto()
    SELECTIVE_L67_DISCLOSURE = auto()
    COMPLETE_SEARCHES = auto()
    CONTROL_RESULTS = auto()


@define(frozen=True, slots=True)
class ReceiptSources:
    """Read-only directory locations for all receipt pools."""

    stage2_jobs_dir: Path
    reuse_manifest_path: Path
    gamma_pilot_repo_root: Path
    prose_sa_jobs_dir: Path
    locked_v1_jobs_dir: Path
    selective_l67_jobs_dir: Path
    panel_dir: Path = Path(__file__).resolve().parents[2] / "inputs/panels"


@define(frozen=True, slots=True)
class LoadedReceipt:
    """One verified immutable JSON receipt with exact file SHA-256."""

    job_id: str
    pool: ReceiptPool
    path: Path
    sha256: str
    payload: Mapping[str, object]


@define(frozen=True, slots=True)
class MetricSeries:
    """Summary statistics across one or more finite scalar values."""

    n: int
    expected_n: int
    mean: float | None
    min_val: float | None
    max_val: float | None
    values: tuple[float, ...]
    source_ids: tuple[str, ...]
    source_sha256s: tuple[str, ...]


@define(frozen=True, slots=True)
class CrosswalkClaim:
    """Machine-readable binding from one manuscript claim cell to immutable receipts."""

    claim_id: str
    table_or_figure: str
    row_label: str
    metric_name: str
    formatted_value: str
    raw_value: float | int | str | None
    numerator: int | None
    denominator: int | None
    rounding_rule: str
    receipt_ids: tuple[str, ...]
    receipt_sha256s: tuple[str, ...]


@define(frozen=True, slots=True)
class PoolCompleteness:
    """Expected vs loaded receipt counts for one receipt pool."""

    pool: ReceiptPool
    expected: int
    loaded: int
    missing_ids: tuple[str, ...]
    required: bool


@define(frozen=True, slots=True)
class CompletenessReport:
    """Aggregate completeness audit across all receipt pools."""

    pools: tuple[PoolCompleteness, ...]
    reuse_hash_mismatches: tuple[str, ...]

    @property
    def all_required_complete(self) -> bool:
        return (
            all(p.loaded == p.expected for p in self.pools if p.required)
            and not self.reuse_hash_mismatches
        )


@define(frozen=True, slots=True)
class ReceiptCatalog:
    """Immutable indexed view of all loaded receipts and completeness status."""

    stage2: Mapping[str, LoadedReceipt]
    reused: Mapping[str, LoadedReceipt]
    prose_sa: Mapping[str, LoadedReceipt]
    locked_v1: Mapping[str, LoadedReceipt]
    selective_l67: Mapping[str, LoadedReceipt]
    completeness: CompletenessReport
    ranked_accuracy: Mapping[str, tuple[float, ...]] | None = None
    control_results: Mapping[str, object] | None = None

    def get_v2(self, job_id: str) -> LoadedReceipt | None:
        """Look up a unified v2 receipt across Stage 2 and reused Pilot/Stage 1 pools."""
        return self.stage2.get(job_id) or self.reused.get(job_id)


def default_receipt_sources() -> ReceiptSources:
    """Return the default read-only paths for all local experiment receipt directories.

    Examples:
        >>> src = default_receipt_sources()
        >>> src.stage2_jobs_dir.name
        'jobs'
    """
    workspace = Path(__file__).resolve().parents[3]
    public = workspace / "replication" / "inputs"
    return ReceiptSources(
        stage2_jobs_dir=public / "stage2" / "jobs",
        reuse_manifest_path=public / "stage2" / "stage2_reuse_manifest.json",
        gamma_pilot_repo_root=workspace,
        prose_sa_jobs_dir=public / "prose-sa" / "jobs",
        locked_v1_jobs_dir=public / "locked-v1" / "jobs",
        selective_l67_jobs_dir=public / "selective-l67" / "jobs",
        panel_dir=public / "panels",
    )


# === Expected manifests ===


def _expected_wave_2a_core_ids() -> tuple[str, ...]:
    hidden = (
        "s2a_morosini_s3",
        "s2a_morosini_s11",
        "s2a_francia32_s4",
        "s2a_francia32_s11",
        "s2a_nunzio_s1",
        "s2a_nunzio_s11",
        "s2a_pallotto_s5",
        "s2a_pallotto_s11",
    )
    classics = ("s2a_zodiac408_p1", "s2a_borg_p1", "s2a_copiale_p1")
    segs = (
        "s2a_morosini_seg",
        "s2a_francia32_seg",
        "s2a_acciaiuoli_seg",
        "s2a_nunzio_seg",
        "s2a_ceva_seg",
        "s2a_pallotto_seg",
    )
    return (*hidden, *classics, *segs)


def _expected_wave_2b_core_ids() -> tuple[str, ...]:
    ids: list[str] = []
    ids.extend(f"s2b_l1_k{k}" for k in (102, 103, 104, 105, 106))
    ids.extend(f"s2b_l2_n15_k{k}" for k in range(101, 107))
    ids.extend(f"s2b_l3_k{k}" for k in (102, 103, 104, 105, 106))
    ids.extend(f"s2b_l4_k{k}" for k in (101, 102, 103, 104, 105))
    ids.extend(f"s2b_l5_k{k}" for k in (102, 103, 104, 105))
    ids.extend(f"s2b_g48_k{k}" for k in (202, 203))
    ids.extend(f"s2b_g122_k{k}" for k in (202, 203))
    for rate in (15, 30, 50):
        ids.extend(f"s2b_l5_n{rate:02d}_k{k}" for k in range(101, 107))
    ids.extend(f"s2b_l4_seg_k{k}" for k in (101, 102, 103, 104, 105))
    ids.extend(f"s2b_l5_seg_k{k}" for k in (101, 102, 103, 104, 105))
    ids.extend(f"s2b_l4_ext240_k{k}" for k in range(101, 107))
    ids.extend(f"s2b_l5_ext240_k{k}" for k in range(101, 107))
    ids.extend(f"s2b_g122_ext240_k{k}" for k in (201, 202, 203))
    return tuple(ids)


def _expected_wave_2c_core_ids() -> tuple[str, ...]:
    ids: list[str] = []
    for tag in ("no_pr1", "order2", "no_mdl_len", "no_nulls", "dirichlet"):
        ids.extend(f"s2c_abl_l5_{tag}_k{k}" for k in range(101, 107))
    for tag in ("no_pr1", "order2", "no_nulls"):
        ids.extend(f"s2c_abl_g122_{tag}_k{k}" for k in (201, 202, 203))
    for tag in ("no_pr1", "order2", "no_mdl_len", "no_nulls", "dirichlet"):
        ids.append(f"s2c_abl_ceva_{tag}")
    ids.extend(
        (
            "s2c_replay_l5_k101",
            "s2c_replay_l5_k106",
            "s2c_replay_g122_k201",
            "s2c_replay_ceva_s0",
            "s2c_pkgd_ceva_prose_narrow",
            "s2c_pkgd_ceva_ariosto_narrow",
            "s2c_pkgd_ceva_ariosto_wide",
            "s2c_pkgd_acc_prose_narrow",
            "s2c_pkgd_acc_ariosto_narrow",
            "s2c_pkgd_acc_ariosto_wide",
            "s2c_stress_ceva_venetian",
            "s2c_stress_ceva_1k_6g",
            "s2c_stress_ceva_1k_2g",
            "s2c_stress_biglia",
        )
    )
    return tuple(ids)


def _expected_wave_2d_core_ids() -> tuple[str, ...]:
    ids: list[str] = []
    for tag in ("cosimo", "sforza1492", "branicki", "lampsmall", "ceva_fr", "goertz"):
        ids.append(f"s2d_{tag}_intact")
        ids.extend(f"s2d_{tag}_shuf_{rep:02d}" for rep in range(19))
    return tuple(ids)


EXPECTED_STAGE2_CORE_IDS: Final[tuple[str, ...]] = (
    *_expected_wave_2a_core_ids(),
    *_expected_wave_2b_core_ids(),
    *_expected_wave_2c_core_ids(),
    *_expected_wave_2d_core_ids(),
)

EXPECTED_STAGE2_OPT_IDS: Final[tuple[str, ...]] = (
    "s2a_opt_zodiac408_p4",
    "s2a_opt_borg_p4",
    "s2a_opt_copiale_p4",
    *(f"s2b_opt_l1_n30_k{k}" for k in range(101, 107)),
    *(f"s2b_opt_l1_n50_k{k}" for k in range(101, 107)),
)

EXPECTED_PROSE_SA_IDS: Final[tuple[str, ...]] = (
    "p_histb_ceva_ct2",
    "p_histb_ceva_ctts",
    "p_histb_morosini_ct2",
    "p_histb_morosini_ctts",
    "p_histb_francia32_ct2",
    "p_histb_francia32_ctts",
    "p_histb_nunzio_1736_ct2",
    "p_histb_nunzio_1736_ctts",
    "p_histb_acciaiuoli_1757_ct2",
    "p_histb_acciaiuoli_1757_ctts",
    "p_histb_pallotto_1628_ct2",
    "p_histb_pallotto_1628_ct2_cttscap",
    "p_histb_pallotto_1628_ctts",
    "p_histb_sforza_r5488_ct2",
    "p_histb_sforza_r5488_ctts",
    "p_histb_sforza_r5579_ct2",
    "p_histb_sforza_r5579_ctts",
)

EXPECTED_SELECTIVE_L67_IDS: Final[tuple[str, ...]] = (
    "v2_l6_n15_k101",
    "v2_l6_n15_k102",
    "v2_l7_n15_k101",
    "v2_l7_n15_k102",
    "v2_l7_n45_k101",
    "v2_l7_n45_k102",
)


def _expected_locked_v1_baseline_ids() -> tuple[str, ...]:
    ids: list[str] = []
    # Group A primary Lampeter 1-5 & GerManC 1-2 CT2/CTTS
    ids.extend(f"p_grid_a1_ct2_k{k}" for k in range(101, 107))
    ids.extend(f"p_grid_a1_ctts_k{k}" for k in range(101, 107))
    for cell in ("a2", "b3", "b4"):
        ids.extend(f"p_grid_{cell}_ct2_k{k}" for k in range(101, 107))
        ids.extend(f"p_grid_{cell}_ct2_nulls_k{k}" for k in range(101, 107))
        ids.extend(f"p_grid_{cell}_ctts_k{k}" for k in range(101, 107))
    for cell in ("g48", "g122"):
        ids.extend(f"p_germanc_{cell}_ct2_k{k}" for k in (201, 202, 203))
        ids.extend(f"p_germanc_{cell}_ctts_k{k}" for k in (201, 202, 203))
    # Lampeter 1 corruption 15/30/50% CT2 & CTTS
    for rate in (15, 30, 50):
        ids.extend(f"p_noise_a1_ct2_n{rate:02d}_k{k}" for k in range(101, 107))
        ids.extend(f"p_noise_a1_ctts_n{rate:02d}_k{k}" for k in range(101, 107))
    # Non-Italian classics & Bazin CT2/CTTS
    ids.extend(
        (
            "p_histb_bazin_ct2",
            "p_histb_bazin_ctts",
            "p_histb_zodiac_408_ct2",
            "p_histb_zodiac_408_ctts",
            "p_histb_borg_ct2",
            "p_histb_borg_ctts",
            "p_histb_copiale_ct2",
            "p_histb_copiale_ctts",
        )
    )
    # Table E3 SA sensitivity receipts
    for arm in (
        "a1_ct2_lang_1x",
        "a1_ct2_lang_5x",
        "a1_ct2_unif_5x",
        "a1_ctts_p4_1x",
        "a1_ctts_p4_5x",
        "a1_ctts_p7_1x",
        "a1_ctts_p7_5x",
        "a2_ct2_off_5x",
        "a2_ct2_on_5x",
    ):
        ids.extend(f"p_e6_{arm}_k{k}" for k in range(101, 107))
    for arm in ("g122_ct2_5x", "g122_ctts_1x", "g122_ctts_5x"):
        ids.extend(f"p_e6_{arm}_k{k}" for k in (201, 202, 203))
    ids.extend(
        (
            "p_e6_zodiac_early_ct2_1x",
            "p_e6_zodiac_mod_ct2_5x",
            "p_e6_zodiac_early_ctts_1x",
            "p_e6_zodiac_mod_ctts_1x",
            "p_e6_zodiac_mod_ctts_5x",
        )
    )
    return tuple(ids)


EXPECTED_LOCKED_V1_IDS: Final[tuple[str, ...]] = _expected_locked_v1_baseline_ids()


# === JSON boundary helpers ===


def is_obj_dict(val: object) -> TypeGuard[Mapping[str, object]]:
    """Return True when ``val`` is a string-keyed JSON object mapping.

    Examples:
        >>> is_obj_dict({"hits": 2})
        True
    """
    return isinstance(val, Mapping)


def is_obj_list(val: object) -> TypeGuard[list[object]]:
    """Return True when ``val`` is a JSON list.

    Examples:
        >>> is_obj_list([12, 15])
        True
    """
    return isinstance(val, list)


def as_float(val: object) -> float | None:
    """Parse a finite JSON float/int (excluding booleans).

    Examples:
        >>> as_float(12), as_float(float("nan"))
        (12.0, None)
    """
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def as_int(val: object) -> int | None:
    """Parse a JSON integer (excluding booleans).

    Examples:
        >>> as_int(True) is None
        True
    """
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


def as_str(val: object) -> str | None:
    """Parse a JSON string.

    Examples:
        >>> as_str("17594")
        '17594'
    """
    return val if isinstance(val, str) else None


def summarize_metric(
    receipts: Sequence[LoadedReceipt | None],
    extractor: Sequence[float | None],
    *,
    expected_n: int,
) -> MetricSeries:
    """Compute immutable mean/min/max and source provenance across receipts.

    Examples:
        >>> s = summarize_metric((None, None), (0.8, 1.0), expected_n=2)
        >>> (s.n, s.mean, s.min_val, s.max_val)
        (2, 0.9, 0.8, 1.0)
    """
    vals: list[float] = []
    ids: list[str] = []
    shas: list[str] = []
    for rec, val in zip(receipts, extractor, strict=True):
        if val is None or not math.isfinite(val):
            continue
        vals.append(float(val))
        if rec is not None:
            ids.append(rec.job_id)
            shas.append(rec.sha256)
    if not vals:
        return MetricSeries(0, expected_n, None, None, None, (), tuple(ids), tuple(shas))
    return MetricSeries(
        n=len(vals),
        expected_n=expected_n,
        mean=sum(vals) / float(len(vals)),
        min_val=min(vals),
        max_val=max(vals),
        values=tuple(vals),
        source_ids=tuple(ids),
        source_sha256s=tuple(shas),
    )


# === Loader and completeness verification ===


def _load_one_receipt(job_id: str, pool: ReceiptPool, path: Path) -> LoadedReceipt:
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    parsed: object = json.loads(raw_bytes.decode("utf-8"))
    if not is_obj_dict(parsed):
        raise ValueError(f"Expected JSON object in receipt {path}")
    return LoadedReceipt(
        job_id=job_id,
        pool=pool,
        path=path,
        sha256=digest,
        payload=MappingProxyType(dict(parsed)),
    )


def _load_id_pool(
    job_ids: Sequence[str],
    pool: ReceiptPool,
    jobs_dir: Path,
    *,
    required: bool,
) -> tuple[dict[str, LoadedReceipt], PoolCompleteness]:
    loaded: dict[str, LoadedReceipt] = {}
    missing: list[str] = []
    for jid in job_ids:
        path = jobs_dir / f"{jid}.json"
        if not path.is_file():
            missing.append(jid)
            continue
        loaded[jid] = _load_one_receipt(jid, pool, path)
    comp = PoolCompleteness(
        pool=pool,
        expected=len(job_ids),
        loaded=len(loaded),
        missing_ids=tuple(missing),
        required=required,
    )
    return loaded, comp


def _verify_reuse_entry(
    entry: Mapping[str, object],
    loaded: LoadedReceipt,
) -> list[str]:
    mismatches: list[str] = []
    jid = loaded.job_id
    for field in ("policy_hash", "inventory_hash", "job_blob_sha256"):
        exp = as_str(entry.get(field))
        got = as_str(loaded.payload.get(field))
        if exp is not None and got != exp:
            mismatches.append(f"{jid}.{field}: expected {exp}, got {got}")
    return mismatches


def _load_reused_pool(
    sources: ReceiptSources,
) -> tuple[dict[str, LoadedReceipt], PoolCompleteness, tuple[str, ...]]:
    manifest_raw: object = json.loads(sources.reuse_manifest_path.read_text(encoding="utf-8"))
    if not is_obj_dict(manifest_raw):
        raise ValueError(f"Corrupted reuse manifest: {sources.reuse_manifest_path}")
    entries_raw = manifest_raw.get("reused_receipts")
    if not is_obj_list(entries_raw):
        raise ValueError(f"Missing reused_receipts list in {sources.reuse_manifest_path}")
    loaded: dict[str, LoadedReceipt] = {}
    missing: list[str] = []
    mismatches: list[str] = []
    for item in entries_raw:
        if not is_obj_dict(item):
            continue
        jid = as_str(item.get("job_id")) or ""
        rel = as_str(item.get("relative_path")) or ""
        path = sources.gamma_pilot_repo_root / rel
        if not path.is_file():
            missing.append(jid)
            continue
        rec = _load_one_receipt(jid, ReceiptPool.REUSED_PILOT_STAGE1, path)
        mismatches.extend(_verify_reuse_entry(item, rec))
        loaded[jid] = rec
    comp = PoolCompleteness(
        pool=ReceiptPool.REUSED_PILOT_STAGE1,
        expected=len(entries_raw),
        loaded=len(loaded),
        missing_ids=tuple(missing),
        required=True,
    )
    return loaded, comp, tuple(mismatches)


_SEARCH_IDS: Final = (
    "s2c_replay_l5_k101",
    *(f"s2b_l5_k{k}" for k in range(102, 106)),
    "s2c_replay_l5_k106",
    "s2c_replay_g122_k201",
    "s2b_g122_k202",
    "s2b_g122_k203",
)


def _ranked(path: Path, name: str) -> tuple[float, ...]:
    """Require every start's grade and a complete ordering by the lower bound."""
    row: object = json.loads(path.read_text(encoding="utf-8"))
    if not is_obj_dict(row) or row.get("name") != name:
        raise ValueError(f"Wrong search results in {path}")
    ranks, grades = row.get("rank"), row.get("accuracy")
    if not is_obj_list(ranks) or not is_obj_list(grades):
        raise ValueError(f"Missing start ranks or grades in {path}")
    order = [i for i in map(as_int, ranks) if i is not None]
    scores = [x for x in map(as_float, grades) if x is not None and 0 <= x <= 1]
    if not len(ranks) == len(grades) == len(scores) == 64 or sorted(order) != list(range(64)):
        raise ValueError(f"Expected 64 finite grades and distinct start ranks in {path}")
    return tuple(scores[i] for i in order)


def _load_searches(root: Path) -> tuple[Mapping[str, tuple[float, ...]], PoolCompleteness]:
    files = {name: root / "banks" / f"{name}.h100.json" for name in _SEARCH_IDS}
    loaded = {name: _ranked(path, name) for name, path in files.items() if path.is_file()}
    missing = tuple(name for name in files if name not in loaded)
    report = PoolCompleteness(ReceiptPool.COMPLETE_SEARCHES, len(files), len(loaded), missing, True)
    return MappingProxyType(loaded), report


def _load_controls(root: Path) -> tuple[Mapping[str, object] | None, PoolCompleteness]:
    path = root / "panel_results.json"
    if not path.is_file():
        return None, PoolCompleteness(ReceiptPool.CONTROL_RESULTS, 1, 0, (path.name,), True)
    payload: object = json.loads(path.read_text(encoding="utf-8"))
    required = (
        "agreement",
        "archives",
        "checks",
        "unigram",
        "search",
        "diagnostics",
        "zodiac_full",
        "local",
        "saved_ct2",
        "saved_ctts",
        "tables",
        "score_traces",
        "paths",
        "search_expectations",
        "earlier_readings",
        "extension",
    )
    if not is_obj_dict(payload) or not all(
        is_obj_dict(payload.get(key)) and payload[key] for key in required
    ):
        raise ValueError(f"Incomplete controls in {path}")
    trials = payload["local"]
    if not is_obj_dict(trials) or len(trials) != 32:
        raise ValueError(f"Expected all 32 local settings in {path}")
    _validate_extension(payload["extension"])
    return payload, PoolCompleteness(ReceiptPool.CONTROL_RESULTS, 1, 1, (), True)


def _validate_extension(value: object) -> None:
    if not is_obj_dict(value):
        raise ValueError("Missing extended controls")
    for key, size in (("matched", 13), ("same_seed", 5), ("grid", 15)):
        items = value.get(key)
        if not (is_obj_dict(items) or is_obj_list(items)) or len(items) != size:
            raise ValueError(f"Incomplete {key} results")
    _validate_orders(value.get("orders"))
    _validate_blind(value.get("blind"))
    _validate_whole(value.get("whole"))


def _jumble_vector(value: object, count: int) -> list[float]:
    if not is_obj_list(value) or len(value) != count:
        raise ValueError(f"Expected {count} values for the whole-element control")
    out = [v for v in map(as_float, value) if v is not None]
    if len(out) != count:
        raise ValueError("Non-finite jumble result")
    return out


def _validate_whole(value: object) -> None:
    """Recalculate gain and rank including ties from all 19 matched copies.

    Examples:
        >>> x = dict(held_out_glyphs=251, nats=[-1.0] * 19, agreements=[0] * 19,
        ...          intact_replay_nats=-1., whole_gain=0., rank=20)
        >>> _validate_whole(x)
        >>> _validate_whole(dict(x, rank=1))
        Traceback (most recent call last):
        ...
        ValueError: Wrong intact rank
    """
    if not is_obj_dict(value) or value.get("held_out_glyphs") != 251:
        raise ValueError("Missing whole-element control")
    scores = _jumble_vector(value.get("nats"), 19)
    counts = _jumble_vector(value.get("agreements"), 19)
    if any(n < 0 or not n.is_integer() for n in counts):
        raise ValueError("Invalid agreement count")
    intact = as_float(value.get("intact_replay_nats"))
    if intact is None or value.get("rank") != 1 + sum(v >= intact for v in scores):
        raise ValueError("Wrong intact rank")
    if (intact - max(scores)) / (251 * math.log(2)) != value.get("whole_gain"):
        raise ValueError("Wrong intact gain")


def _validate_orders(value: object) -> None:
    if not is_obj_dict(value):
        raise ValueError("Missing n-gram sweep")
    for k, count in (("cells", 32), ("sources", 270)):
        x = value.get(k)
        if not is_obj_dict(x) or len(x) != count:
            raise ValueError(f"Expected {count} order {k}")


def _validate_blind(value: object) -> None:
    if not is_obj_dict(value):
        raise ValueError("Missing boundary and language comparisons")
    summaries, jobs = value.get("summary"), value.get("jobs")
    if not is_obj_dict(summaries) or not is_obj_dict(jobs):
        raise ValueError("Missing control grades")
    expected = {
        "cosimo_fr",
        "cosimo_la",
        "sforza1492_fr",
        "sforza1492_la",
        "branicki_it",
        "branicki_de",
        "branicki_full",
        "sforza1492_full",
        "cosimo_full",
        "ceva_fixed",
    }
    required = {"l4_fixed", "l5_fixed", "l5_mix02", "l5_mix05", "l5_ins05"}
    if not required <= set(summaries) <= required | {"l5_mix01", "l5_mix10"}:
        raise ValueError("Incomplete or unexpected corruption series")
    expected.update(f"{name}_k{k}" for name in summaries for k in range(101, 107))
    if set(jobs) != expected:
        raise ValueError("Incomplete language, noise or fixed-boundary searches")


def load_receipt_catalog(
    sources: ReceiptSources,
    *,
    partial_ok: bool = False,
) -> ReceiptCatalog:
    """Load and SHA-256-pin all receipts across Stage 2, Pilot/Stage 1, Prose SA, and v1 pools.

    Args:
        sources: Read-only directory paths for each receipt pool.
        partial_ok: When False (strict mode), raise ``RuntimeError`` if any required pool is
            incomplete or any reuse hash mismatches.

    Returns:
        Frozen ``ReceiptCatalog`` containing all loaded receipts and completeness statistics.

    Raises:
        RuntimeError: In strict mode if any required receipt is missing or hash-mismatched.

    Examples:
        >>> len(EXPECTED_STAGE2_CORE_IDS), len(EXPECTED_STAGE2_OPT_IDS), len(EXPECTED_PROSE_SA_IDS)
        (267, 15, 17)
    """
    s2_core, c_s2_core = _load_id_pool(
        EXPECTED_STAGE2_CORE_IDS, ReceiptPool.STAGE2_CORE, sources.stage2_jobs_dir, required=True
    )
    s2_opt, c_s2_opt = _load_id_pool(
        EXPECTED_STAGE2_OPT_IDS,
        ReceiptPool.STAGE2_OPTIONAL,
        sources.stage2_jobs_dir,
        required=True,  # These extra runs now appear in Tables E1 and E2.
    )
    reused, c_reused, reuse_errs = _load_reused_pool(sources)
    prose_sa, c_prose = _load_id_pool(
        EXPECTED_PROSE_SA_IDS,
        ReceiptPool.PROSE_SA_BASELINE,
        sources.prose_sa_jobs_dir,
        required=True,
    )
    locked_v1, c_v1 = _load_id_pool(
        EXPECTED_LOCKED_V1_IDS,
        ReceiptPool.LOCKED_V1_BASELINE,
        sources.locked_v1_jobs_dir,
        required=True,
    )
    sel_l67, c_l67 = _load_id_pool(
        EXPECTED_SELECTIVE_L67_IDS,
        ReceiptPool.SELECTIVE_L67_DISCLOSURE,
        sources.selective_l67_jobs_dir,
        required=True,
    )
    ranked, c_searches = _load_searches(sources.panel_dir)
    controls, c_controls = _load_controls(sources.panel_dir)
    report = CompletenessReport(
        pools=(c_s2_core, c_s2_opt, c_reused, c_prose, c_v1, c_l67, c_searches, c_controls),
        reuse_hash_mismatches=reuse_errs,
    )
    if not partial_ok and not report.all_required_complete:
        raise RuntimeError(_format_completeness_error(report))
    stage2_merged = MappingProxyType({**s2_core, **s2_opt})
    return ReceiptCatalog(
        stage2=stage2_merged,
        reused=MappingProxyType(reused),
        prose_sa=MappingProxyType(prose_sa),
        locked_v1=MappingProxyType(locked_v1),
        selective_l67=MappingProxyType(sel_l67),
        completeness=report,
        ranked_accuracy=ranked,
        control_results=controls,
    )


def _format_completeness_error(report: CompletenessReport) -> str:
    parts: list[str] = []
    for p in report.pools:
        if p.required and p.loaded != p.expected:
            sample = ", ".join(p.missing_ids[:6])
            parts.append(
                f"{p.pool.name}: {p.loaded}/{p.expected} (missing {len(p.missing_ids)}: {sample})"
            )
    if report.reuse_hash_mismatches:
        parts.append(f"reuse hash mismatches: {report.reuse_hash_mismatches[:4]}")
    return "Strict export requires 100% verified receipts: " + "; ".join(parts)
