"""Unit, subprocess-pickle, menu-size, and evaluator tests for Stage 1 Group B verification."""

from __future__ import annotations

import gzip
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

from benchmarks.paper import data_paths
from benchmarks.paper._v2_groupb_records import (
    GROUPB_STAGE1_HARD_CAP_USD,
    GROUPB_STAGE1_PACK_SCHEMA,
    GROUPB_STAGE1_SPECS,
    NARROW_PROSE_UNITS_BY_LENGTH,
    compute_groupb_stage1_reservation_usd,
    specs_for_wave,
)
from benchmarks.paper._v2_groupb_verify import (
    GROUPB_STAGE1_SCHEDULE,
    verify_groupb_stage1_pack_manifest,
    verify_groupb_stage1_receipt_dict,
)
from benchmarks.paper._v2_provenance import verify_pack_manifest_and_bytes
from benchmarks.paper.historical import (
    HistoricalDataset,
    NullGroupSpec,
    load_italian_tuscan_prose_bundle,
)
from benchmarks.paper.v2_gamma_pilot import (
    _direct_null_group_breakdown,  # pyright: ignore[reportPrivateUsage]
)
from benchmarks.paper.v2_groupb_stage1 import (
    evaluate_groupb_stage1,
    reading_length_histogram,
)
from benchmarks.paper.v2_modal import (
    _reserve_exact_single_attempt_budget,  # pyright: ignore[reportPrivateUsage]
)
from cipher_methods.fast_gpu.char_trie import build_v2_reading_inventory


def test_stage1_reservation_and_wave_arithmetic() -> None:
    """Exact single-attempt H100 reservations match the Stage 1 plan."""
    assert len(GROUPB_STAGE1_SPECS) == 15
    assert round(compute_groupb_stage1_reservation_usd(), 4) == 24.8896
    assert compute_groupb_stage1_reservation_usd() <= GROUPB_STAGE1_HARD_CAP_USD
    assert round(compute_groupb_stage1_reservation_usd(specs_for_wave("1a")), 4) == 4.4928
    assert round(compute_groupb_stage1_reservation_usd(specs_for_wave("1b")), 4) == 13.7024
    assert round(compute_groupb_stage1_reservation_usd(specs_for_wave("1c")), 4) == 6.6944


@pytest.mark.skipif(
    not data_paths.resolve_italian_tuscan_dir().is_dir(), reason="Requires Tuscan prose"
)
def test_narrow_prose_inventory_override_produces_exact_33_units() -> None:
    """Explicit plain_units_by_length=((2,2),(3,2),(4,2)) yields 33 units including null/mark."""
    bundle = load_italian_tuscan_prose_bundle(max_words=100_000)
    inv_narrow = build_v2_reading_inventory(
        bundle.words,
        max_unit_length=4,
        ortho_fold="latin_uv_ij",
        boundary_marks="optional",
        plain_units_by_length=NARROW_PROSE_UNITS_BY_LENGTH,
    )
    # op.units appends '' (null) when allow_nulls=True; inv_narrow has lexical + '_'.
    assert len(inv_narrow) + 1 == 33


def test_copiale_explicit_roman_space_counter_tracks_underscore_separately() -> None:
    """Raw Roman-letter '_' predictions are tracked separately from direct '' deletions."""
    ds = HistoricalDataset(
        name="copiale_check",
        grade="B",
        language="de",
        boundaries="codes",
        max_code_length=5,
        max_unit_length=1,
        train_passages=("a longs",),
        val_passages=("a longs",),
        eval_passages=("a longs",),
        symbol_table={"a": "a", "longs": "longs"},
        witness_key={"a": "", "longs": ""},
        witness_plain_text="",
        null_groups=(
            NullGroupSpec(group="roman_letter_nulls", codes=("a",)),
            NullGroupSpec(group="calligraphic_space_nulls", codes=("longs",)),
        ),
        source_paths=(),
        realized_stats={},
    )
    bd = _direct_null_group_breakdown(ds, {"a": "_", "longs": "_"})
    assert bd["key_direct_roman_null_matched"] == 0
    assert bd["key_explicit_roman_space_matched"] == 1
    assert bd["key_explicit_space_mark_matched"] == 1


@pytest.mark.skipif(
    not (data_paths.resolve_branicki_dir() / "sforza-160-records").is_dir(),
    reason="Requires Sforza transcriptions",
)
def test_stage1_cli_pack_fresh_interpreter_unpickle_and_manifest_verify(tmp_path: Path) -> None:
    """CLI pack serializes canonical _v2_groupb_records types and passes shared verifiers."""
    pack_p = tmp_path / "stage1_pack.pkl"
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(
        [sys.executable, "-m", "benchmarks.paper.v2_groupb_stage1", "pack", "--out", str(pack_p)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    man = verify_pack_manifest_and_bytes(
        pack_p, expected_schema=GROUPB_STAGE1_PACK_SCHEMA, require_clean_git=False
    )
    items: list[tuple[str, bytes]] = pickle.loads(pack_p.read_bytes())
    meta = verify_groupb_stage1_pack_manifest(man, items, require_production_schedule=True)
    assert len(meta) == 15
    # Verify explicit narrow override stored on b1_acc_n250 and prefix_starts=48 on p4 jobs.
    by_id = dict(items)
    acc_narrow = pickle.loads(gzip.decompress(by_id["b1_acc_n250"]))
    assert acc_narrow.config.plain_units_by_length == NARROW_PROSE_UNITS_BY_LENGTH
    bazin_p4 = pickle.loads(gzip.decompress(by_id["b1_bazin_p4"]))
    assert bazin_p4.spec.eval_prefix_starts == 48

    check_code = (
        "import gzip, pickle, sys; "
        "items = pickle.loads(open(sys.argv[1], 'rb').read()); "
        "obj = pickle.loads(gzip.decompress(items[0][1])); "
        "assert type(obj).__module__ == 'benchmarks.paper._v2_groupb_records'; "
        "print(obj.spec.job_id, len(items))"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", check_code, str(pack_p)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc2.stdout.strip() == "b1_r5488_p1 15"


def _make_valid_receipt(
    jid: str, *, overrides: dict[str, object] | None = None
) -> dict[str, object]:
    wave, boundaries, kc, kp, starts, upd, seed, vo, eo, pref = GROUPB_STAGE1_SCHEDULE[jid]
    rec: dict[str, object] = {
        "job_id": jid,
        "wave": wave,
        "boundaries": boundaries,
        "max_code_length": kc,
        "max_unit_length": kp,
        "reference_word_count": 100_000,
        "search_seed": seed,
        "starts": starts,
        "max_updates": upd,
        "device": "cuda",
        "start_status_counts": {"capped": starts},
        "best_start_status": "capped",
        "train_complete_coverage": True,
        "val_complete_coverage": True,
        "eval_complete_coverage": True,
        "val_scorable": True,
        "val_score": -100.0,
        "val_oov_tokens": vo,
        "eval_oov_tokens": eo,
        "eval_unread_tokens": eo if boundaries == "codes" else 0,
        "eval_reading_length_histogram": reading_length_histogram([[("a", "e")]]),
        "key_type_accuracy_orth": 0.9,
        "witness_char_accuracy_orth": 0.8,
    }
    if boundaries == "codes":
        rec["val_smoothing"] = 1e-6
        rec["code_oov_policy"] = "reserved"
        rec["escape_mode"] = "off"
    if pref is not None:
        rec["prefix48_best_start"] = 3
    if overrides:
        rec.update(overrides)
    return rec


def test_stage1_green_amber_red_evaluator_and_budget_guard(tmp_path: Path) -> None:
    """Green/Amber/Red verdict responds faithfully to Bazin, Sforza, Ceva, and Acciaiuoli."""
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True)
    (tmp_path / "spend_ledger.json").write_text(
        json.dumps({"actual_usd": 18.0, "unresolved_reserved_usd": 0.0, "runs": []}),
        encoding="utf-8",
    )
    # Build an AMBER set (Wave 1A restored + Ceva strong, Acciaiuoli stays weak at 5/65).
    for jid in GROUPB_STAGE1_SCHEDULE:
        ovr: dict[str, object] = {}
        if jid == "b1_bazin_p1":
            ovr["key_matched_types_orth"] = 21
        elif jid == "b1_r5488_p1":
            ovr["witness_cer_orth_edit_errors"] = 250
        elif jid == "b1_r5579_p1":
            ovr["witness_cer_orth_edit_errors"] = 570
        elif jid in ("b1_ceva_44_hi_s0", "b1_ceva_44_hi_s11"):
            ovr["key_matched_types_orth"] = 64
            ovr["key_shared_accuracy_orth"] = 0.95
        elif jid.startswith("b1_acc"):
            ovr["key_matched_types_orth"] = 5
        rec = _make_valid_receipt(jid, overrides=ovr)
        assert verify_groupb_stage1_receipt_dict(rec, job_id=jid) == []
        (jobs_dir / f"{jid}.json").write_text(json.dumps(rec), encoding="utf-8")

    rep_amber = evaluate_groupb_stage1(tmp_path)
    assert rep_amber["verdict"] == "AMBER"
    assert rep_amber["wave1a_restored"] is True
    assert rep_amber["ceva_44_both_seeds_ge_63"] is True
    assert rep_amber["acciaiuoli_restored_ge_21"] is False

    # Upgrade Acciaiuoli -> GREEN.
    acc_rec = _make_valid_receipt("b1_acc_hi_s2", overrides={"key_matched_types_orth": 25})
    (jobs_dir / "b1_acc_hi_s2.json").write_text(json.dumps(acc_rec), encoding="utf-8")
    assert evaluate_groupb_stage1(tmp_path)["verdict"] == "GREEN"

    # Drop Bazin -> RED.
    baz_rec = _make_valid_receipt("b1_bazin_p1", overrides={"key_matched_types_orth": 14})
    (jobs_dir / "b1_bazin_p1.json").write_text(json.dumps(baz_rec), encoding="utf-8")
    assert evaluate_groupb_stage1(tmp_path)["verdict"] == "RED"

    # Cap guard refuses exceeding $25.00.
    (tmp_path / "spend_ledger.json").write_text(
        json.dumps({"actual_usd": 23.0, "unresolved_reserved_usd": 0.0, "runs": []}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Exact-timeout budget refusal"):
        _reserve_exact_single_attempt_budget(
            tmp_path,
            hard_cap_usd=GROUPB_STAGE1_HARD_CAP_USD,
            job_label="b1_acc_hi_s2",
            timeout_s=2800,
        )
