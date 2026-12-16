"""Unit, property, regression, and provenance tests for Stage 2 Option A unified v2."""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TypeGuard

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.paper import data_paths
from benchmarks.paper._v2_provenance import verify_pack_manifest_and_bytes
from benchmarks.paper._v2_stage2_catalog import (
    H100_16G_USD_PER_SEC,
    H100_32G_USD_PER_SEC,
    LAMPETER_SMALL_EVENTS,
    PRIOR_V2_SPEND_USD,
    PROSE_NARROW_INVENTORY_HASH_PREFIX,
    PROSE_WIDE_INVENTORY_HASH_PREFIX,
    STAGE2_CORE_WAVES,
    STAGE2_PACK_SCHEMA,
    STAGE2_PLANNING_CEILING_USD,
    STAGE2_REUSED_RECEIPTS,
    STAGE2_SPECS,
    STAGE2_SPECS_BY_ID,
    STAGE2_WAVE_INITIAL_CAPS_USD,
    compute_stage2_reservation_usd,
    specs_for_stage2_wave,
    usd_per_sec_for_spec,
)
from benchmarks.paper._v2_stage2_ledger import (
    read_stage2_ledger,
    reconcile_stage2_budget,
    reserve_stage2_budget,
)
from benchmarks.paper._v2_stage2_replay import (
    chunk_passages_with_counts,
    compute_lm_and_alphabet_hashes,
    compute_separated_consensus,
    compute_stage2_replay_summary,
    reconstruct_chunked_paths,
)
from benchmarks.paper._v2_stage2_verify import (
    build_stage2_reuse_manifest_dict,
    verify_stage2_pack_manifest,
    verify_stage2_receipt_dict,
    verify_stage2_reuse_pointers,
)
from benchmarks.paper.controls import build_planted_lampeter_control
from benchmarks.paper.historical import (
    HistoricalDataset,
    NullGroupSpec,
    load_italian_tuscan_prose_bundle,
    load_pallotto_1628,
)
from benchmarks.paper.job_dispatch import DatasetStore
from benchmarks.paper.metrics import freeze_training_code_map
from benchmarks.paper.noise import corrupt_control, grade_noisy_solution
from benchmarks.paper.paper_plan import build_paper_plan
from benchmarks.paper.v2_gamma_pilot import (
    _coverage_stats,  # pyright: ignore[reportPrivateUsage]
    _direct_null_group_breakdown,  # pyright: ignore[reportPrivateUsage]
)
from benchmarks.paper.v2_modal import (
    _dispatch_verified_stage2_job,  # pyright: ignore[reportPrivateUsage]
)
from benchmarks.paper.v2_qualify import default_v2_config
from benchmarks.paper.v2_stage2_optiona import (
    _fixed_prose_inventory,  # pyright: ignore[reportPrivateUsage]
    _load_stage2_reference,  # pyright: ignore[reportPrivateUsage]
)
from cipher_methods.fast_gpu.optimizer import StartSummary
from cipher_methods.fast_gpu.sdk import (
    CipherSolution,
    _train_consensus_stats,  # pyright: ignore[reportPrivateUsage]
    solve_cipher,
)


def _is_dict(val: object) -> TypeGuard[dict[str, object]]:
    return isinstance(val, dict)


def _is_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def test_stage2_catalog_counts_uniqueness_and_caps() -> None:
    """267 core + 15 optional = 282 unique specs fit strictly inside wave/global caps."""
    core = specs_for_stage2_wave("core")
    all_s = specs_for_stage2_wave("all")
    assert len(core) == 267
    assert len(all_s) == 282
    assert len(STAGE2_SPECS_BY_ID) == len(STAGE2_SPECS) == 282
    reused_ids = {p.job_id for p in STAGE2_REUSED_RECEIPTS}
    assert len(reused_ids) == 19
    assert reused_ids.isdisjoint(STAGE2_SPECS_BY_ID.keys())

    # Pallotto 32 GiB billing rate vs standard 16 GiB
    assert usd_per_sec_for_spec(STAGE2_SPECS_BY_ID["s2a_pallotto_s5"]) == H100_32G_USD_PER_SEC
    assert usd_per_sec_for_spec(STAGE2_SPECS_BY_ID["s2a_pallotto_s11"]) == H100_32G_USD_PER_SEC
    assert usd_per_sec_for_spec(STAGE2_SPECS_BY_ID["s2a_morosini_s3"]) == H100_16G_USD_PER_SEC

    # Every core wave reservation stays under its initial wave cap
    for w in STAGE2_CORE_WAVES:
        w_res = compute_stage2_reservation_usd(specs_for_stage2_wave(w))
        assert w_res <= STAGE2_WAVE_INITIAL_CAPS_USD[w]
    assert PRIOR_V2_SPEND_USD + compute_stage2_reservation_usd(core) <= STAGE2_PLANNING_CEILING_USD

    # Group C policy checks
    assert STAGE2_SPECS_BY_ID["s2d_sforza1492_intact"].max_unit_length == 1
    assert STAGE2_SPECS_BY_ID["s2d_branicki_intact"].max_unit_length == 1
    assert STAGE2_SPECS_BY_ID["s2d_lampsmall_intact"].event_counts == LAMPETER_SMALL_EVENTS
    # No-op G122 ablations absent
    assert "s2c_abl_g122_no_mdl_len_k201" not in STAGE2_SPECS_BY_ID
    assert "s2c_abl_g122_dirichlet_k201" not in STAGE2_SPECS_BY_ID


@pytest.mark.skipif(
    not data_paths.resolve_pallotto_1628_dir().is_dir(), reason="Requires Pallotto (1628)"
)
def test_pallotto_real_splits_chunk_and_reconstruct_losslessly() -> None:
    """Real Pallotto 74/15/45 splits chunk to 91/19/47 at 1000 digits and stitch back exactly."""
    ds = load_pallotto_1628()
    tr_ch, tr_cnt = chunk_passages_with_counts(ds.train_passages, "hidden", 1000)
    va_ch, va_cnt = chunk_passages_with_counts(ds.val_passages, "hidden", 1000)
    ev_ch, ev_cnt = chunk_passages_with_counts(ds.eval_passages, "hidden", 1000)
    assert (len(ds.train_passages), len(ds.val_passages), len(ds.eval_passages)) == (74, 15, 45)
    assert (len(tr_ch), len(va_ch), len(ev_ch)) == (91, 19, 47)
    tr_paths = reconstruct_chunked_paths([[(ch, "a") for ch in p] for p in tr_ch], tr_cnt)
    va_paths = reconstruct_chunked_paths([[(ch, "a") for ch in p] for p in va_ch], va_cnt)
    ev_paths = reconstruct_chunked_paths([[(ch, "a") for ch in p] for p in ev_ch], ev_cnt)
    assert (len(tr_paths), len(va_paths), len(ev_paths)) == (74, 15, 45)
    fake_sol = SimpleNamespace(
        codes=tuple(sorted({ch for p in ds.train_passages for ch in p})),
        train_paths=tr_paths,
        val_paths=va_paths,
        paths=ev_paths,
        val_seen_fallbacks=0,
        eval_seen_fallbacks=0,
    )
    cov = _coverage_stats(
        ds.train_passages,
        ds.val_passages,
        ds.eval_passages,
        fake_sol,  # type: ignore[arg-type]
        "hidden",
    )
    assert cov["train_complete_coverage"] is True
    assert cov["val_complete_coverage"] is True
    assert cov["eval_complete_coverage"] is True


@given(
    passages=st.lists(
        st.text(alphabet="0123456789", min_size=1, max_size=65),
        min_size=1,
        max_size=8,
    ),
    max_len=st.integers(min_value=16, max_value=40),
)
@settings(max_examples=40)
def test_chunk_reconstruct_roundtrip_property(passages: list[str], max_len: int) -> None:
    """Chunking followed by path reconstruction is lossless for any hidden passage lengths."""
    chunks, counts = chunk_passages_with_counts(passages, "hidden", max_len)
    assert all(len(c) <= max_len for c in chunks)
    rec = reconstruct_chunked_paths([[(ch, "e") for ch in c] for c in chunks], counts)
    assert len(rec) == len(passages)
    assert ["".join(c for c, _ in path) for path in rec] == passages


def test_copiale_raw_vs_merged_counterexample_not_additive() -> None:
    """3 '' + 3 '_' + 4 'a' has raw majority 'a' but merged majority ''."""
    raw_paths = (tuple([("x", "")] * 3 + [("x", "_")] * 3 + [("x", "a")] * 4 + [("s", "_")] * 5),)
    merged_paths = (tuple([("x", "")] * 6 + [("x", "a")] * 4 + [("s", "")] * 5),)
    raw_map = freeze_training_code_map(raw_paths)
    merged_map = freeze_training_code_map(merged_paths)
    assert raw_map["x"] == "a"
    assert merged_map["x"] == ""
    ds = HistoricalDataset(
        name="copiale_counterexample",
        grade="B",
        language="de",
        boundaries="codes",
        max_code_length=5,
        max_unit_length=1,
        train_passages=("x s",),
        val_passages=("x s",),
        eval_passages=("x s",),
        symbol_table={"x": "x", "s": "s"},
        witness_key={"x": "", "s": ""},
        witness_plain_text="",
        null_groups=(
            NullGroupSpec(group="roman_letter_nulls", codes=("x", "missing_r")),
            NullGroupSpec(group="calligraphic_space_nulls", codes=("s",)),
        ),
        source_paths=(),
        realized_stats={},
    )
    bd = _direct_null_group_breakdown(
        ds, raw_map, merged_train_map=merged_map, admitted_codes=("x", "s")
    )
    assert bd["key_direct_roman_null_matched"] == 0
    assert bd["key_explicit_roman_space_matched"] == 0
    assert bd["key_direct_roman_null_total"] == 2
    assert bd["key_explicit_roman_space_total"] == 2
    assert bd["key_merged_roman_null_matched"] == 1
    assert bd["key_merged_roman_null_total"] == 2
    assert bd["key_explicit_space_mark_matched"] == 1
    assert bd["key_explicit_space_mark_total"] == 1
    assert bd["key_direct_space_null_matched"] == 0
    assert bd["key_direct_space_null_total"] == 1
    assert bd["key_merged_space_mark_matched"] == 1
    assert bd["key_merged_space_mark_total"] == 1
    detail = bd["key_null_group_breakdown"]
    assert _is_dict(detail)
    roman = detail["roman_letter_nulls"]
    assert _is_dict(roman)
    assert roman["other_lexical"] == 1 and roman["absent"] == 1 and roman["admitted"] == 1


def test_wave2b_corruption_grading_penalizes_deletions_and_ignores_insertions(
    tmp_path: Path,
) -> None:
    """A deletion loses a match, while an insertion adds no reference event."""
    for i in range(16):
        passage = "the river runs near the mill and the trees lean over the water " * 12
        (tmp_path / f"work_{i}.txt").write_text(f"# author: A{i}\n{passage}", encoding="utf-8")
    clean = build_planted_lampeter_control(
        key_seed=101, null_rate=0.0, event_counts=(200, 50, 100), lampeter_dir=tmp_path
    )
    bundle = corrupt_control(clean, noise_rate_pct=30, noise_seed=17, boundaries="hidden")
    ng = grade_noisy_solution(
        bundle,
        bundle.noisy.test_gold,
        frozen_train_map={},
        boundary_applicable=True,
    )
    ins_cnt = sum(1 for m in bundle.test_meta if m.slip_kind == "insert")
    surviving_orig = sum(1 for m in bundle.test_meta if m.original_index is not None)
    del_cnt = bundle.test_original_total - surviving_orig
    assert del_cnt > 0 and ins_cnt > 0
    assert ng.occurrence.exact_original_accuracy < 1.0
    assert ng.occurrence.original_matched <= surviving_orig


def test_replay_pr1_lower_bound_ranking_and_empty_subset_rejection() -> None:
    """Replay ranks by PR1 lower bound H - n*g, rejects empty subsets, and checks full parity."""
    # Start 0 has higher raw objective (-10.0) but huge dual_gap_sum (0.1 * 100 = 10 -> LB -20.0).
    # Start 1 has lower raw objective (-11.0) but zero dual_gap_sum (LB -11.0), so Start 1 wins!
    s0 = StartSummary(
        0, "capped", 10, 0, -10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, dual_gap_sum=0.1
    )
    s1 = StartSummary(
        1, "capped", 10, 0, -11.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, dual_gap_sum=0.0
    )
    fake_sol = SimpleNamespace(
        summaries=(s0, s1),
        val_scores=(-50.0, -45.0),
        best_start=1,
        train_glyphs=100,
        training_order_resolved=False,
        start_kind_used="width_stratified",
        char_trie_op=SimpleNamespace(space_unit=2),
    )
    grades = {0: {"primary": 0.4}, 1: {"primary": 0.9}}
    rep = compute_stage2_replay_summary(
        fake_sol,  # type: ignore[arg-type]
        val_positions=50,
        reported_primary_metric=0.9,
        grade_start=lambda idx: grades[idx],
        is_group_b=False,
    )
    assert rep["full_budget_matches_best_start"] is True
    assert rep["full_budget_grade_parity_ok"] is True
    assert rep["mark_balanced_k1_indices"] == [0, 1]
    assert rep["mark_balanced_k1_mean_primary"] == 0.65

    # Empty eligible subset raises ValueError (no silent fallback to index 0)
    bad_s = StartSummary(
        0, "numerical_failure", 1, 0, float("-inf"), 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    )
    bad_sol = SimpleNamespace(
        summaries=(bad_s,),
        val_scores=(float("-inf"),),
        best_start=0,
        train_glyphs=100,
        training_order_resolved=True,
        start_kind_used="dirichlet",
        char_trie_op=None,
    )
    with pytest.raises(ValueError, match="Empty eligible start subset"):
        compute_stage2_replay_summary(
            bad_sol,  # type: ignore[arg-type]
            val_positions=10,
            reported_primary_metric=0.0,
            grade_start=lambda _: {"primary": 0.0},
            is_group_b=False,
        )


@pytest.mark.skipif(
    not data_paths.resolve_italian_tuscan_dir().is_dir(), reason="Requires Tuscan prose"
)
def test_package_d_and_stress1k_fixed_inventory_and_lm_hashes() -> None:
    """Package D Ariosto/Prose & Stress 1k lock exact Prose inventory/alphabet while LMs differ."""
    inv_cache: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    inv_w, alpha = _fixed_prose_inventory("prose_wide_fixed", inv_cache)
    inv_n, _ = _fixed_prose_inventory("prose_narrow_fixed", inv_cache)
    assert inv_w is not None and inv_n is not None and alpha is not None
    p_words, p_works, _ = _load_stage2_reference("italian_tuscan_prose")
    a_words, a_works, _ = _load_stage2_reference("italian_tuscan_ariosto_32chunks")
    p1k_words, p1k_works, _ = _load_stage2_reference("italian_tuscan_prose_1k")

    cfg = default_v2_config(
        starts=2,
        max_updates=1,
        max_code_length=2,
        max_unit_length=4,
        device="cpu",
        wave_size=2,
        seed=0,
    )
    ct = ["12341234123412341234123412341234"]
    sol_pw = solve_cipher(
        ct,
        p_words,
        val_ciphertext=ct,
        config=cfg,
        reference_works=p_works,
        fixed_reading_inventory=inv_w,
        fixed_alphabet=alpha,
    )
    sol_aw = solve_cipher(
        ct,
        a_words,
        val_ciphertext=ct,
        config=cfg,
        reference_works=a_works,
        fixed_reading_inventory=inv_w,
        fixed_alphabet=alpha,
    )
    sol_1k = solve_cipher(
        ct,
        p1k_words,
        val_ciphertext=ct,
        config=cfg,
        reference_works=p1k_works,
        fixed_reading_inventory=inv_w,
        fixed_alphabet=alpha,
    )
    sol_an = solve_cipher(
        ct,
        a_words,
        val_ciphertext=ct,
        config=cfg,
        reference_works=a_works,
        fixed_reading_inventory=inv_n,
        fixed_alphabet=alpha,
    )
    assert sol_pw.inventory_hash == sol_aw.inventory_hash == sol_1k.inventory_hash
    assert sol_pw.inventory_hash is not None
    assert sol_pw.inventory_hash.startswith(PROSE_WIDE_INVENTORY_HASH_PREFIX)
    assert sol_an.inventory_hash is not None
    assert sol_an.inventory_hash.startswith(PROSE_NARROW_INVENTORY_HASH_PREFIX)
    assert len(sol_an.units) == 33 and len(sol_1k.units) == 268
    a_p, lm_p = compute_lm_and_alphabet_hashes(sol_pw)
    a_a, lm_a = compute_lm_and_alphabet_hashes(sol_aw)
    a_1k, lm_1k = compute_lm_and_alphabet_hashes(sol_1k)
    assert a_p == a_a == a_1k and a_p is not None
    assert lm_p != lm_a and lm_p != lm_1k


def test_train_consensus_stats_excludes_escape_and_separated_consensus() -> None:
    """_train_consensus_stats excludes '#' and '?', and consensus separates lexical/mark/empty."""
    paths = ((("c1", "a"), ("c1", "#"), ("c1", "?"), ("c2", "_"), ("c3", "")),)
    counts, _ = _train_consensus_stats(paths, ("c1", "c2", "c3"), ("a", "_", ""))
    assert dict(counts) == {"c1": 1, "c2": 1, "c3": 1}

    # End-to-end separated consensus on tiny Wall 2 solve
    cfg = default_v2_config(
        starts=2,
        max_updates=1,
        max_code_length=1,
        max_unit_length=1,
        ortho_fold="none",
        device="cpu",
        wave_size=2,
        seed=0,
    )
    sol: CipherSolution = solve_cipher(
        ["xyxyxyxyxyxyxyxy"],
        ["ab", "ba"] * 20,
        val_ciphertext=["xyxyxy"],
        config=cfg,
        decode_train=True,
    )
    cons = compute_separated_consensus(sol)
    assert isinstance(cons["cons_lexical"], int)
    assert isinstance(cons["cons_mark"], int)
    assert isinstance(cons["cons_empty"], int)
    assert cons["cons_nonempty_incl_mark"] == cons["cons_lexical"] + cons["cons_mark"]
    grid = cons["consensus_sensitivity"]
    assert _is_dict(grid) and len(grid) == 9


def test_global_stage2_ledger_caps_retry_refusal_and_verify_before_reconcile(
    tmp_path: Path,
) -> None:
    """Global ledger enforces wave/planning caps, blocks retries, and books bad receipts."""
    spec = STAGE2_SPECS_BY_ID["s2a_morosini_s3"]
    res = reserve_stage2_budget(tmp_path, spec)
    assert round(res, 4) == round((spec.timeout_s + 65) * H100_16G_USD_PER_SEC, 4)
    # Concurrent dispatch refused while unresolved reservation exists
    with pytest.raises(RuntimeError, match="unresolved_reserved_usd"):
        reserve_stage2_budget(tmp_path, STAGE2_SPECS_BY_ID["s2a_morosini_s11"])
    reconcile_stage2_budget(
        tmp_path, spec, reserved_usd=res, raw_worker_wall_s=100.0, succeeded=True
    )
    # Unauthorized retry refused
    with pytest.raises(RuntimeError, match="unauthorized retry"):
        reserve_stage2_budget(tmp_path, spec)
    # Verify-before-reconcile: bad returned receipt books full conservative reservation as failed!
    spec2 = STAGE2_SPECS_BY_ID["s2a_zodiac408_p1"]

    class _FakeFn:
        def with_options(self, *, timeout: int) -> _FakeFn:
            assert timeout == spec2.timeout_s
            return self

        def remote(self, _blob: bytes) -> bytes:
            return json.dumps({"job_id": spec2.job_id, "worker_wall_seconds": 1.0}).encode("utf-8")

    out_p = tmp_path / "jobs" / f"{spec2.job_id}.json"
    with pytest.raises(RuntimeError, match="failed strict verification"):
        _dispatch_verified_stage2_job(
            _FakeFn(),  # type: ignore[arg-type]
            spec2,
            b"blob",
            stage2_dir=tmp_path,
            out_path=out_p,
            local_src="abc",
            live_head="def",
            exp_policy="pol",
            exp_blob_sha="sha",
            allow_absolute_cap=False,
        )
    assert not out_p.is_file()
    ledger = read_stage2_ledger(tmp_path)
    runs = ledger["runs"]
    assert _is_list(runs) and len(runs) == 2
    failed_entry = runs[1]
    assert _is_dict(failed_entry)
    assert failed_entry["succeeded"] is False
    assert failed_entry["booked_usd"] == failed_entry["reserved_usd"]


def test_immutable_reuse_pointers() -> None:
    """All 19 immutable Pilot+Stage 1 receipts match pinned hashes."""
    repo_root = Path(__file__).resolve().parents[1]
    assert verify_stage2_reuse_pointers(repo_root) == []
    man = build_stage2_reuse_manifest_dict(repo_root)
    assert man["reused_count"] == 19


@pytest.mark.skipif(
    not data_paths.resolve_italian_tuscan_dir().is_dir(), reason="Requires Tuscan prose"
)
def test_prose_reference_store() -> None:
    """Confirm the reference store returns the exact prose bundle."""
    store = DatasetStore(build_paper_plan("paper"))
    prose_words = store.reference("italian_tuscan_prose")
    assert len(prose_words) == 100_000
    assert prose_words == load_italian_tuscan_prose_bundle(max_words=100_000).words


@pytest.mark.skipif(
    not data_paths.resolve_zodiac408_file().is_file(), reason="Requires the Z408 transcription"
)
def test_stage2_cli_pack_fresh_interpreter_unpickle_and_verify(tmp_path: Path) -> None:
    """CLI packs wave 2a-opt under canonical _v2_stage2_records and passes stdlib verifier."""
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.paper.v2_stage2_optiona",
            "pack",
            "--wave",
            "2a-opt",
            "--out-dir",
            str(tmp_path),
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    pack_p = tmp_path / "stage2_wave2a_opt_pack.pkl"
    man = verify_pack_manifest_and_bytes(
        pack_p, expected_schema=STAGE2_PACK_SCHEMA, require_clean_git=False
    )
    items: list[tuple[str, bytes]] = pickle.loads(pack_p.read_bytes())
    meta = verify_stage2_pack_manifest(man, items, wave="2a-opt", require_production_schedule=True)
    assert len(meta) == 3

    # Fresh interpreter unpickle verifies canonical module path
    check = (
        "import gzip, pickle, sys; "
        "items = pickle.loads(open(sys.argv[1], 'rb').read()); "
        "obj = pickle.loads(gzip.decompress(items[0][1])); "
        "assert type(obj).__module__ == 'benchmarks.paper._v2_stage2_records'; "
        "print(obj.spec.job_id, len(items))"
    )
    proc2 = subprocess.run(
        [sys.executable, "-c", check, str(pack_p)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc2.stdout.strip() == "s2a_opt_zodiac408_p4 3"
    # Receipt verifier rejects missing fields cleanly
    assert bool(
        verify_stage2_receipt_dict(
            {"job_id": "s2a_opt_zodiac408_p4"}, job_id="s2a_opt_zodiac408_p4"
        )
    )
