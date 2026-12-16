"""Hand-verified oracle, property, segmenter, and corpus-integrity tests for paper harness."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from benchmarks.paper.baselines import (  # noqa: E402
    run_known_key_control,
    run_known_key_em_diagnostic,
    segment_passages,
    train_bpe_segmenter,
    train_unigram_segmenter,
)
from benchmarks.paper.controls import (  # noqa: E402
    DEFAULT_GERMANC_DIR,
    DEFAULT_LAMPETER_DIR,
    DEFAULT_LATIN_ZIP,
    DEFAULT_NAIBBE_DIR,
    ControlDataset,
    SplitManifest,
    build_germanc_homophonic_control,
    build_planted_lampeter_control,
    load_naibbe_pliny_control,
)
from benchmarks.paper.metrics import (  # noqa: E402
    OccurrenceSpan,
    freeze_training_code_map,
    grade_boundaries,
    grade_cer,
    grade_consensus_pins,
    grade_key_map,
    grade_occurrences,
    grade_solution_paths,
    spans_from_paths,
)
from cipher_methods.fast_gpu.engine import e_step, prepare_ngram  # noqa: E402
from cipher_methods.fast_gpu.ngram import build_ngram_lm, viterbi_decode_ngram  # noqa: E402
from cipher_methods.fast_gpu.sdk import CipherConfig, build_runs  # noqa: E402


def _tiny_variable_width_dataset() -> ControlDataset:
    """Hand-construct a tiny unambiguous variable-width cipher with adjacent nulls."""
    ref = ("ab ba ab ab ba ab ba ab ab ba " * 8).split()
    # Codes: 'a' -> 'x' or 'xy', 'b' -> 'y' or 'yx' (wait: make uniquely decodable for oracle test!)
    # Use prefix-free codes with variable widths 1..3 + dedicated width-2 null 'zz':
    # 'a' -> '1', '01'; 'b' -> '2', '02'; '' -> 'zz'
    tr_seq = [
        ("1", "a"),
        ("2", "b"),
        ("zz", ""),
        ("zz", ""),
        ("01", "a"),
        ("02", "b"),
        ("1", "a"),
        ("2", "b"),
        ("01", "a"),
        ("zz", ""),
        ("02", "b"),
        ("1", "a"),
    ]
    va_seq = [("1", "a"), ("zz", ""), ("02", "b"), ("01", "a"), ("2", "b")]
    te_seq = [("01", "a"), ("zz", ""), ("zz", ""), ("02", "b"), ("1", "a"), ("2", "b")]

    def _pack(seq: list[tuple[str, str]]) -> tuple[str, tuple[OccurrenceSpan, ...]]:
        pos = 0
        spans: list[OccurrenceSpan] = []
        for code, unit in seq:
            spans.append(OccurrenceSpan(0, pos, pos + len(code), code, unit))
            pos += len(code)
        return "".join(c for c, _ in seq), tuple(spans)

    tr_ct, tr_gold = _pack(tr_seq)
    va_ct, va_gold = _pack(va_seq)
    te_ct, te_gold = _pack(te_seq)
    weights = {
        "a": {"1": 0.5, "01": 0.5},
        "b": {"2": 0.5, "02": 0.5},
        "": {"zz": 1.0},
    }
    return ControlDataset(
        name="tiny_hand_verified",
        language="toy",
        boundaries="hidden",
        max_code_length=2,
        max_unit_length=1,
        reference_words=tuple(ref),
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(te_ct)},
        true_null_rate=0.25,
        true_code_weights=weights,
        split_manifest=SplitManifest(("ref",), (), ("tr",), ("va",), ("te",)),
        realized_stats={"train_true_mean_length": len(tr_ct) / float(len(tr_gold))},
    )


def test_tiny_variable_width_exact_metrics_unread_polysemy_and_known_key() -> None:
    """Hand-verify every metric denominator, unread '?', adjacent nulls, and 100% oracle."""
    # Gold spans on a 9-glyph doc:
    # [0,2) 'ab'->'e', [2,4) 'zz'->'' (null), [4,6) 'zz'->'' (adjacent null),
    # [6,7) 'p'->'a', [7,8) 'p'->'b' (polysemous code 'p'!), [8,9) 'q'->'c' (unseen in train)
    gold = (
        OccurrenceSpan(0, 0, 2, "ab", "e"),
        OccurrenceSpan(0, 2, 4, "zz", ""),
        OccurrenceSpan(0, 4, 6, "zz", ""),
        OccurrenceSpan(0, 6, 7, "p", "a"),
        OccurrenceSpan(0, 7, 8, "p", "b"),
        OccurrenceSpan(0, 8, 9, "q", "c"),
    )
    # Predictions: match [0,2) and [2,4), merge [4,6) wrongly, decode [6,7) right,
    # [7,8) wrong, [8,9) unread '?'!
    pred = (
        OccurrenceSpan(0, 0, 2, "ab", "e"),
        OccurrenceSpan(0, 2, 4, "zz", ""),
        OccurrenceSpan(0, 4, 5, "z", ""),
        OccurrenceSpan(0, 5, 6, "z", ""),
        OccurrenceSpan(0, 6, 7, "p", "a"),
        OccurrenceSpan(0, 7, 8, "p", "a"),
        OccurrenceSpan(0, 8, 9, "q", "?"),
    )
    occ = grade_occurrences(gold, pred)
    # Matched exact tuples: (0,0,2,'e'), (0,2,4,''), (0,6,7,'a') -> 3 / 6 = 0.5
    assert occ.matched == 3 and occ.gold_total == 6
    assert occ.exact_accuracy == pytest.approx(0.5)
    # Nonempty gold: 4 items, matched 2 -> 0.5; Null gold: 2 items, matched 1 -> 0.5
    assert occ.nonempty_matched == 2 and occ.nonempty_gold == 4
    assert occ.null_matched == 1 and occ.null_gold == 2
    assert occ.null_recall == pytest.approx(0.5)
    # Predicted nulls: 3 items ((2,4), (4,5), (5,6)), 1 exact match -> null_precision = 1/3
    assert occ.null_precision == pytest.approx(1.0 / 3.0)

    # Internal cuts excluding doc end 9: gold = {2,4,6,7,8}, pred = {2,4,5,6,7,8}.
    # Exclude forced cut at 6 -> gold={2,4,7,8} (4), pred={2,4,5,7,8} (5), matched=4.
    bnd = grade_boundaries(gold, pred, doc_lengths={0: 9}, forced_cuts=frozenset({(0, 6)}))
    assert bnd.matched == 4 and bnd.gold_total == 4 and bnd.predicted_total == 5
    assert bnd.recall == pytest.approx(1.0)
    assert bnd.precision == pytest.approx(0.8)
    assert bnd.f1 == pytest.approx(8.0 / 9.0)

    # CER: gold text = 'eabc' (4 chars); pred text = 'eaa?' -> 'eaa\uE000' -> 2 subs (b->a, c->?)
    cer = grade_cer(gold, pred)
    assert cer.gold_chars == 4 and cer.edit_errors == 2 and cer.unread_predictions == 1
    assert cer.cer == pytest.approx(0.5)
    # Explicit check from grading spec: gold 'a' vs predicted '?a' -> 1 insertion (not 0!).
    cer_ins = grade_cer(
        [OccurrenceSpan(0, 0, 1, "x", "a")], [OccurrenceSpan(0, 0, 1, "x", "?a")]
    )
    assert cer_ins.edit_errors == 1 and cer_ins.cer == pytest.approx(1.0)

    # Key map frozen strictly from training paths: 'ab'->'e', 'zz'->'', 'q' absent!
    # Monosemous test types: {'ab': 'e' (1), 'zz': '' (2), 'q': 'c' (1)}; 'p' is ambiguous (1).
    frozen = freeze_training_code_map([[("ab", "e"), ("zz", ""), ("zz", "")]])
    km = grade_key_map(gold, frozen)
    assert km.ambiguous_gold_types == 1
    assert km.gradable_types == 3 and km.matched_types == 2 and km.unmapped_gold_types == 1
    assert km.type_accuracy == pytest.approx(2.0 / 3.0)
    # Gold token weights on monosemous codes: ab=1, zz=2, q=1 -> matched 3/4 = 0.75
    assert km.token_weighted_accuracy == pytest.approx(0.75)

    # Consensus split: 'ab'->'e' (correct nonempty), 'zz'->'' (correct empty), 'q'->'x' (wrong ne)
    cons = grade_consensus_pins(gold, {"ab": "e", "zz": "", "q": "x"}, eligible_types=3)
    assert cons.nonempty_count == 2 and cons.nonempty_precision == pytest.approx(0.5)
    assert cons.empty_count == 1 and cons.empty_precision == pytest.approx(1.0)

    # Known-key + known-boundaries and known-key + hidden-boundaries on tiny unambiguous cipher:
    ds = _tiny_variable_width_dataset()
    cfg = CipherConfig(
        max_code_length=2,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=3,
        lm_max_states=64,
        allow_nulls=True,
        device="cpu",
    )
    res_both = run_known_key_control(ds, cfg, supply_boundaries=True)
    res_hid = run_known_key_control(ds, cfg, supply_boundaries=False)
    assert res_both.grade.occurrence.exact_accuracy == pytest.approx(1.0)
    assert res_both.grade.cer.cer == pytest.approx(0.0)
    assert res_both.grade.key.type_accuracy == pytest.approx(1.0)
    assert res_hid.grade.occurrence.exact_accuracy == pytest.approx(1.0)
    assert res_hid.grade.boundary.f1 == pytest.approx(1.0)

    # Brute-force forward log_z parity on ambiguous cut '012' with adjacent null support.
    lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2, max_states=32, null_prior=0.25)
    text = "01z"
    cids = {"0": 0, "1": 1, "z": 2, "01": 3}
    runs = build_runs([text], cids, max_code_length=2, boundaries="hidden")
    prep = prepare_ngram(lm, runs, 4, device="cpu")
    th = torch.tensor(
        [[[0.4, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.0, 0.0]]],
        dtype=torch.float64,
    )
    ev = e_step(prep, th, 0.0, null_prob=torch.tensor([0.25], dtype=torch.float64))
    sc_v, paths_v = viterbi_decode_ngram(
        lm,
        [text],
        cids,
        th[0].numpy(),
        max_code_length=2,
        smoothing=0.0,
        unknown_log_prob=-math.inf,
        null_prob=0.25,
    )
    assert math.isfinite(float(ev.log_z.item())) and math.isfinite(sc_v)
    assert spans_from_paths(paths_v)[-1].reading == ""


@settings(max_examples=25, deadline=None)
@given(
    gold_letters=st.text(alphabet="abcde", min_size=1, max_size=20),
    n_unread=st.integers(0, 5),
)
def test_cer_and_boundary_invariants_property(gold_letters: str, n_unread: int) -> None:
    """Identical spans get 0 CER & 1.0 F1; prepending unread '?' adds exact edit errors."""
    gold = tuple(
        OccurrenceSpan(0, i, i + 1, f"c{i}", ch) for i, ch in enumerate(gold_letters)
    )
    rep = grade_solution_paths(
        gold,
        gold,
        doc_lengths={0: len(gold_letters)},
        frozen_train_map={s.code: s.reading for s in gold},
    )
    assert rep.occurrence.exact_accuracy == 1.0
    assert rep.cer.cer == 0.0
    if len(gold_letters) > 1:
        assert rep.boundary.f1 == 1.0

    pred_unread = (
        OccurrenceSpan(0, 0, 1, "c0", "?" * n_unread + gold_letters[0]),
        *gold[1:],
    )
    cer_u = grade_cer(gold, pred_unread)
    assert cer_u.unread_predictions == n_unread
    assert cer_u.edit_errors == n_unread

    # Empty gold text gives undefined CER (None).
    null_only = (OccurrenceSpan(0, 0, 2, "zz", ""),)
    assert grade_cer(null_only, null_only).cer is None


def test_bpe_and_unigram_segmenters_width_cap_and_exact_coverage() -> None:
    """Both BPE and Unigram enforce max_width, cover all glyphs, and preserve exact offsets."""
    train = ("ab12ab12cd34ab12cd34ef56ab12" * 6,)
    test = ("ab12cd34z9ef56",)  # includes unseen glyphs 'z', '9'!
    for seg in (
        train_bpe_segmenter(train, vocab_size=24, max_width=4),
        train_unigram_segmenter(train, vocab_size=24, max_width=4),
    ):
        spaced, offs = segment_passages(test, seg)
        toks = spaced[0].split()
        assert "".join(toks) == test[0]
        assert all(1 <= len(t) <= 4 for t in toks)
        assert len(toks) == len(offs[0])
        assert offs[0][0][0] == 0 and offs[0][-1][1] == len(test[0])
        for tok, (s, e) in zip(toks, offs[0], strict=True):
            assert test[0][s:e] == tok


def test_known_key_em_diagnostic_runs_cleanly_on_tiny_control() -> None:
    """Section 6.2 diagnostic evaluates gold-before, gold-after, and perturbed endpoints."""
    ds = _tiny_variable_width_dataset()
    cfg = CipherConfig(
        max_code_length=2,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=3,
        lm_max_states=64,
        max_updates=12,
        mode="exact",
        regularization="pr1",
        allow_nulls=True,
        device="cpu",
        seed=3,
    )
    codes = sorted(
        {
            ds.train_passages[0][i : i + w]
            for w in range(1, 3)
            for i in range(len(ds.train_passages[0]) - w + 1)
        }
    )
    diag = run_known_key_em_diagnostic(
        ds,
        cfg,
        codes=codes,
        mean_length=float(ds.realized_stats["train_true_mean_length"]),
    )
    assert diag.inventory_representability == pytest.approx(1.0)
    assert diag.gold_before.feasible is True
    assert diag.gold_before.profile_status == "converged"
    assert diag.gold_before.profile_dual_gap <= cfg.tolerance
    assert diag.gold_before.profile_dual_gap_sum <= cfg.tolerance
    assert diag.gold_before.profile_dual_gap_sum >= diag.gold_before.profile_dual_gap - 1e-15
    assert diag.gold_before.profile_held_residual <= cfg.tolerance
    assert diag.gold_before.profiled_train_objective is not None
    assert math.isfinite(diag.gold_before.val_log_lik_per_glyph)
    assert diag.gold_before.test_exact_occurrence == pytest.approx(1.0)
    assert diag.perturbed_after.profiled_train_objective is not None
    assert diag.perturbed_after.profile_status == "converged"
    assert diag.perturbed_after.profile_dual_gap_sum <= cfg.tolerance

    # Verify _count_eligible_val_types excludes unseen OOV '?' tokens.
    from benchmarks.paper.baselines import _count_eligible_val_types  # pyright: ignore[reportPrivateUsage]
    from cipher_methods.fast_gpu.sdk import CipherSolution

    fake_sol = CipherSolution(
        decoded_text="",
        decoded_runs=(),
        paths=(),
        best_start=0,
        val_score=-1.0,
        train_objective=-1.0,
        hills=(),
        summaries=(),
        theta=torch.zeros((1, 1)),
        all_theta=torch.zeros((1, 1, 1)),
        codes=("seen",),
        units=("a",),
        device="cpu",
        mean_length=1.0,
        wall_seconds=0.0,
        warnings=(),
        val_paths=(
            (("seen", "a"), ("seen", "a"), ("seen", "a"), ("oov", "?"), ("oov", "?"), ("oov", "?")),
        ),
    )
    assert _count_eligible_val_types(fake_sol, min_count=3) == 1


@pytest.mark.skipif(
    not (
        DEFAULT_LAMPETER_DIR.is_dir()
        and DEFAULT_GERMANC_DIR.is_dir()
        and DEFAULT_NAIBBE_DIR.is_dir()
        and DEFAULT_LATIN_ZIP.is_file()
    ),
    reason="Local historical corpora not present",
)
def test_real_corpus_builders_disjointness_and_naibbe_contract() -> None:
    """Verify real Lampeter, GerManC, and Naibbe builders enforce strict disjointness & counts."""
    lamp0 = build_planted_lampeter_control(
        key_seed=11, null_rate=0.0, event_counts=(340, 85, 170)
    )
    lamp15 = build_planted_lampeter_control(
        key_seed=11, null_rate=0.15, event_counts=(340, 85, 170)
    )
    # Paired 0% and 15% share exact identical nonempty (code, reading) sequences on ALL 3 splits!
    for s0, s15 in (
        (lamp0.train_gold, lamp15.train_gold),
        (lamp0.val_gold, lamp15.val_gold),
        (lamp0.test_gold, lamp15.test_gold),
    ):
        ne0 = [(s.code, s.reading) for s in s0 if not s.is_null]
        ne15 = [(s.code, s.reading) for s in s15 if not s.is_null]
        assert ne0 == ne15
    assert sum(s.is_null for s in lamp0.test_gold) == 0
    assert sum(s.is_null for s in lamp15.test_gold) == 30  # 30 / (170 + 30) = 15.0% exact!
    assert sum(s.is_null for s in lamp15.train_gold) == 60  # 60 / (340 + 60) = 15.0% exact!
    # Zero work overlap across all 5 disjoint pools.
    m = lamp0.split_manifest
    pools: list[set[str]] = [
        set(m.reference_works),
        set(m.dev_works),
        set(m.train_works),
        set(m.val_works),
        set(m.test_works),
    ]
    union_all: set[str] = set()
    for pool in pools:
        union_all |= pool
    assert sum(len(p) for p in pools) == len(union_all)
    # Zero polyphony in planted writer.
    seen_codes: set[str] = set()
    for dist in lamp15.true_code_weights.values():
        assert not (seen_codes & set(dist))
        seen_codes |= set(dist)

    germanc = build_germanc_homophonic_control(key_seed=22, event_counts=(790, 200, 400))
    assert germanc.name == "germanc_homophonic_k22_v122"
    assert germanc.realized_stats["planted_code_types"] == 122
    assert len(germanc.test_gold) == 400
    res_g = run_known_key_control(
        germanc,
        CipherConfig(
            max_code_length=3,
            max_unit_length=1,
            plain_units_per_length=0,
            boundaries="codes",
            lm_order=4,
            lm_max_states=128,
            allow_nulls=False,
            device="cpu",
        ),
        supply_boundaries=True,
    )
    assert res_g.grade.occurrence.exact_accuracy == pytest.approx(1.0)

    naibbe = load_naibbe_pliny_control()
    assert len(naibbe.train_gold) == 8730
    assert len(naibbe.val_gold) == 1465
    assert len(naibbe.test_gold) == 1450
    assert naibbe.realized_stats["test_max_elem_width"] == 8
    # Verify zero exact 25-character plaintext overlap between Caesar reference and Pliny test.
    caesar_flat = "".join(naibbe.reference_words)
    pliny_test = "".join(s.reading for s in naibbe.test_gold)
    pliny_grams = {pliny_test[i : i + 25] for i in range(0, len(pliny_test) - 24)}
    assert not any(g in caesar_flat for g in pliny_grams)


def test_naibbe_loader_falls_back_to_csv_and_honors_tables_path(tmp_path: Path) -> None:
    """Naibbe loader falls back to naibbe_tables.csv and honors explicit tables_path."""
    from unittest.mock import patch

    csv_text = (
        "code,glyphs\n"
        "unigram_alpha_a,qa\n"
        "prefix_alpha_a,ra\n"
        "suffix_alpha_a,sa\n"
        "unigram_alpha_b,qb\n"
        "prefix_alpha_b,rb\n"
        "suffix_alpha_b,sb\n"
    )
    (tmp_path / "naibbe_tables.csv").write_text(csv_text, encoding="utf-8")
    # Minimal alignment: single letter "a" -> "qa" (2 glyphs) repeated across splits.
    (tmp_path / "nathist_output_ciphertext.txt").write_text("qa qa qa\n", encoding="utf-8")
    (tmp_path / "nathist_pre_encryption_respaced_plaintext.txt").write_text(
        "a a a\n", encoding="utf-8"
    )
    with patch("benchmarks.paper.controls._load_caesar_reference", return_value=("ab", "ba")):
        ds = load_naibbe_pliny_control(naibbe_dir=tmp_path, splits=((0, 2), (2, 4), (4, 6)))
        assert ds.train_passages == ("qa",) and ds.test_passages == ("qa",)
        custom = tmp_path / "custom.csv"
        custom.write_text(csv_text, encoding="utf-8")
        ds_custom = load_naibbe_pliny_control(
            naibbe_dir=tmp_path, tables_path=custom, splits=((0, 2), (2, 4), (4, 6))
        )
        assert ds_custom.train_passages == ("qa",)


@settings(max_examples=20, deadline=None)
@given(
    metrics=st.lists(
        st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=8,
    ),
    n_failed=st.integers(0, 3),
)
def test_exact_replay_matches_bruteforce_subset_enumeration(
    metrics: list[float], n_failed: int
) -> None:
    """Hypergeometric replay matches brute-force average over all C(R, k) subsets."""
    import itertools

    from benchmarks.paper.replay import StartRecord, build_replay_curve

    recs = [
        StartRecord(i, "stationary", -float(i), -float(i), m) for i, m in enumerate(metrics)
    ] + [
        StartRecord(len(metrics) + j, "support_lost", -math.inf, None, 0.0)
        for j in range(n_failed)
    ]
    total = len(recs)
    curve = build_replay_curve(
        recs, selector="validation", budgets=tuple(range(1, total + 1)), failed_metric=0.0
    )
    curve_na = build_replay_curve(
        recs, selector="validation", budgets=tuple(range(1, total + 1)), failed_metric=None
    )
    for pt, pt_na in zip(curve.points, curve_na.points, strict=True):
        k = pt.budget_k
        subsets = list(itertools.combinations(range(total), k))
        bf_vals: list[float] = []
        bf_fail = 0
        for sub in subsets:
            valid = [i for i in sub if i < len(metrics)]
            if not valid:
                bf_fail += 1
            else:
                bf_vals.append(metrics[min(valid)])
        bf_sum = sum(bf_vals)
        assert pt.expected_metric_unconditional == pytest.approx(bf_sum / len(subsets), abs=1e-12)
        assert pt.all_failed_prob == pytest.approx(bf_fail / len(subsets), abs=1e-12)
        if bf_vals:
            mean_v = bf_sum / len(bf_vals)
            var_v = max(0.0, sum((x - mean_v) ** 2 for x in bf_vals) / len(bf_vals))
            assert pt.std_metric_given_valid == pytest.approx(math.sqrt(var_v), abs=1e-10)
        if bf_fail > 0:
            assert pt_na.expected_metric_unconditional is None
        else:
            assert pt_na.expected_metric_unconditional == pytest.approx(
                bf_sum / len(subsets), abs=1e-12
            )

    # Exact forced warm-start replay (forced_start_index=0) vs brute-force subsets containing 0.
    forced_curve = build_replay_curve(
        recs,
        selector="validation",
        budgets=tuple(range(1, total + 1)),
        failed_metric=0.0,
        forced_start_index=0,
    )
    for pt in forced_curve.points:
        k = pt.budget_k
        f_subsets = [
            (0, *rest) for rest in itertools.combinations(range(1, total), k - 1)
        ]
        f_vals = [metrics[min(i for i in sub if i < len(metrics))] for sub in f_subsets]
        mean_f = sum(f_vals) / len(f_vals)
        var_f = max(0.0, sum((x - mean_f) ** 2 for x in f_vals) / len(f_vals))
        assert pt.all_failed_prob == pytest.approx(0.0, abs=1e-12)
        assert pt.expected_metric_given_valid == pytest.approx(mean_f, abs=1e-12)
        assert pt.std_metric_given_valid == pytest.approx(math.sqrt(var_f), abs=1e-10)

    # Under training selection, highest profiled training objective wins; stationarity breaks ties.
    from benchmarks.paper.replay import rank_starts

    ranked_tr = rank_starts(
        [
            StartRecord(0, "uncertified", -1.0, -5.0, 0.1),
            StartRecord(1, "stationary", -2.0, -5.0, 0.9),
            StartRecord(2, "stationary", -1.0, -5.0, 0.8),
        ],
        "training",
    )
    assert [r.start_index for r in ranked_tr] == [2, 0, 1]


@pytest.mark.skipif(not DEFAULT_LAMPETER_DIR.is_dir(), reason="Lampeter corpus not present")
def test_operating_boundary_nested_prefixes_and_suite_manifest(tmp_path: object) -> None:
    """Section 6.3 training streams nest strictly across N/V and manifest writes cleanly."""
    from pathlib import Path

    from benchmarks.paper.operating_boundary import build_operating_boundary_cell
    from benchmarks.paper.suite import (
        build_full_paper_manifest,
        build_section6_ablation_manifest,
        write_manifest,
    )

    assert isinstance(tmp_path, Path)
    c3 = build_operating_boundary_cell(target_nv=3.0, homophony=2, key_seed=301)
    c8 = build_operating_boundary_cell(target_nv=8.0, homophony=2, key_seed=301)
    c8_k2 = build_operating_boundary_cell(target_nv=8.0, homophony=2, key_seed=302)
    c4_h4 = build_operating_boundary_cell(target_nv=3.0, homophony=4, key_seed=301)
    c8_hid = build_operating_boundary_cell(
        target_nv=8.0, homophony=2, key_seed=301, boundaries="hidden"
    )
    # Smaller N/V train AND val streams are exact prefixes of larger N/V; test stays identical.
    assert c8.dataset.train_gold[: len(c3.dataset.train_gold)] == c3.dataset.train_gold
    assert c8.dataset.val_gold[: len(c3.dataset.val_gold)] == c3.dataset.val_gold
    assert c3.val_events < c8.val_events and c3.val_events <= c3.train_events
    assert c3.dataset.test_gold == c8.dataset.test_gold
    # Distinct keys encipher disjoint plaintext windows (not one shared plaintext).
    assert [s.reading for s in c8.dataset.train_gold[:50]] != [
        s.reading for s in c8_k2.dataset.train_gold[:50]
    ]
    # h=4 builds cleanly on real 35-unit Lampeter inventory without exhausting 32 width-1 glyphs.
    assert c4_h4.planted_vocab_size == 4 * (c3.planted_vocab_size // 2)
    assert c4_h4.train_events == len(c4_h4.dataset.train_gold)
    # Hidden-boundary twin encodes the exact same (code, reading) stream as given-code cell.
    assert [(s.code, s.reading) for s in c8_hid.dataset.train_gold] == [
        (s.code, s.reading) for s in c8.dataset.train_gold
    ]

    sec6 = build_section6_ablation_manifest(starts=100)
    counts6 = sec6.counts_by_section()
    assert counts6["sec6_1_ablation"] == 53
    assert counts6["sec6_2_diag"] == 12
    assert counts6["sec6_3_boundary"] == 90
    sec6_ids = {j.run_id for j in sec6.jobs}
    assert not any("naibbe" in rid for rid in sec6_ids)
    assert "sec61_ceva_null005" not in sec6_ids
    assert "sec61_ceva_seg_then_solve" not in sec6_ids
    assert "sec61_eff_lamp15_full_k101" in sec6_ids
    assert "sec61_eff_lamp15_no_escape_k101" in sec6_ids
    assert "sec61_eff_lamp15_pr1_inner5_k101" in sec6_ids
    assert "sec61_eff_lamp15_fixed_oracle_L_k101" in sec6_ids
    assert "sec61_lamp15_scalar_pr1_k101" in sec6_ids
    assert "sec61_lamp15_flat_dir_k101" in sec6_ids
    assert "sec61_germanc_order2_k201" in sec6_ids
    assert "sec61_germanc_order2_k202" in sec6_ids
    assert "sec61_germanc_order2_k203" in sec6_ids
    assert "sec61_ceva_order2" in sec6_ids

    full = build_full_paper_manifest(starts=100)
    for job in full.jobs:
        if job.homophonic_warmstart:
            assert job.starts >= 2
        if job.regime.startswith("lampeter"):
            exp_max_c = 16 if job.arm in ("sp_unigram_std", "sp_bpe_std") else 4
            assert (job.max_code_length, job.max_unit_length) == (exp_max_c, 4)
        elif job.regime in ("germanc_homophonic", "germanc_122"):
            assert (job.max_code_length, job.max_unit_length) == (3, 1)
    out_jsonl = tmp_path / "runs.jsonl"
    write_manifest(full, out_jsonl)
    lines = out_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(full.jobs)
    assert len({job.run_id for job in full.jobs}) == len(full.jobs)


def test_historical_loaders_preserve_marks_and_grade_cleanly() -> None:
    """Verify Grade B/C/negative loaders preserve diacritics/marks and run cleanly on toy inputs."""
    import warnings

    from benchmarks.paper.historical import (
        HistoricalDataset,
        _grade_witness_cer,  # pyright: ignore[reportPrivateUsage]
        run_historical_benchmark,
        run_language_mismatch_control,
        run_low_reference_control,
    )
    from benchmarks.paper.reproduce import (
        _historical_payload,  # pyright: ignore[reportPrivateUsage]
        build_repro_plan,
    )

    # Tiny synthetic end-to-end check of historical runner, language mismatch, and low-ref control.
    tiny_ds = HistoricalDataset(
        name="tiny_hist",
        grade="B",
        language="it",
        boundaries="codes",
        max_code_length=2,
        max_unit_length=1,
        train_passages=("AA BB AA BB AA BB AA BB", "BB AA BB AA BB AA"),
        val_passages=("AA BB AA BB",),
        eval_passages=("AA BB AA BB",),
        symbol_table={"AA": "AA", "BB": "BB"},
        witness_key={"AA": "a", "BB": "b"},
        witness_plain_text="abab",
        source_paths=(),
        realized_stats={},
        excerpt_line_index=0,
        excerpt_token_slice=(0, 4),
    )
    ref_it = tuple(("ab ba ab ab ba ab ba ab ab ba " * 8).split())
    ref_decoy = tuple(("cd dc cd cd dc cd dc cd cd dc " * 8).split())
    tiny_cfg = CipherConfig(
        max_code_length=2,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=2,
        lm_max_states=32,
        starts=2,
        max_updates=8,
        mode="exact",
        regularization="none",
        device="cpu",
        seed=3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hr = run_historical_benchmark(tiny_ds, ref_it, tiny_cfg, num_shuffles=1)
        mm = run_language_mismatch_control(
            tiny_ds, {"match": ref_it, "decoy": ref_decoy}, tiny_cfg
        )
        lr = run_low_reference_control(tiny_ds, ref_it, (40, 10), tiny_cfg)
    assert hr.val_scorable is True and hr.key_grade is not None
    assert hr.witness_cer is not None and hr.excerpt_raw_output is not None
    assert hr.shuffle_report is not None and len(mm) == 2 and len(lr) == 2

    # Passage-summed CER matches per-passage Levenshtein and flags unread '?' as errors.
    cer_raw, cer_orth = _grade_witness_cer(
        None,
        [[("AA", "a"), ("BB", "b")], [("CC", "v"), ("DD", "?")]],
        witness_plain_passages=("ab", "ux"),
    )
    assert cer_raw == pytest.approx(0.5)  # v!=u and ?!=x -> 2/4
    assert cer_orth == pytest.approx(0.25)  # v==u orth, ?!=x -> 1/4
    with pytest.raises(ValueError, match="witness_plain_passages length"):
        _grade_witness_cer(None, [[("AA", "a")]], witness_plain_passages=("a", "b"))

    # Historical payload exposes learned_null_frac for all historical jobs.
    mini_p = build_repro_plan("mini")
    cop_job = next(j for j in mini_p.jobs if j.run_id == "sec5_hist_copiale")
    hp = _historical_payload(cop_job, hr, mini_p)
    assert "learned_null_frac" in hp and hp["learned_null_frac"] == round(
        hr.learned_null_fraction, 4
    )


def test_real_historical_archives_integrity() -> None:
    """Real local historical archives preserve marks/diacritics and exact split invariants."""
    from time import perf_counter

    from benchmarks.paper.data_paths import check_local_inputs
    from benchmarks.paper.historical import (
        _grade_witness_cer,  # pyright: ignore[reportPrivateUsage]
        load_bazin_1573,
        load_biglia_1565,
        load_borg,
        load_branicki_446_grade_c,
        load_ceva_francia346,
        load_copiale,
        load_cosimo_1538_grade_c,
        load_francia32_r5613_r5621,
        load_historical_reference,
        load_morosini_r31,
        load_sforza_r5521_p2,
        load_sforza_record,
        load_zodiac_408,
    )

    by_key = {s.key: s for s in check_local_inputs()}
    needed = (
        "branicki",
        "biglia_1565",
        "ceva_witness_key",
        "zodiac_408",
        "copiale",
        "borg",
        "lampeter",
        "germanc",
        "latin_zip",
        "italian_tuscan",
        "italian_sanudo",
        "french_historical",
    )
    if not all(by_key[k].ready for k in needed):
        pytest.skip("Full local historical archive inputs not present")

    # Real local archive integrity checks (strictly zero mark/diacritic stripping).
    mor = load_morosini_r31()
    assert mor.source_paths[0].endswith("R31_digits.txt")
    assert any(k.endswith("^.") for k in mor.symbol_table)
    assert len(mor.witness_key) >= 25 and int(mor.realized_stats["total_glyphs"]) > 7000

    ceva = load_ceva_francia346()
    assert any(p.endswith("R75_f081r_digits.txt") for p in ceva.source_paths)
    assert any(p.endswith("R75_f081v_digits.txt") for p in ceva.source_paths)
    assert len(ceva.witness_key) >= 40 and int(ceva.realized_stats["eval_glyphs"]) > 800

    fr32 = load_francia32_r5613_r5621()
    # Diacritics like 2̈, 5⁺, 4̄, 8̂ must remain distinct symbols (far more than 10 bare digits!).
    assert int(fr32.realized_stats["distinct_diacritic_symbols"]) > 20
    assert fr32.witness_plain_text is not None and len(fr32.witness_plain_text) > 400
    assert set("".join(fr32.val_passages)).issubset(set("".join(fr32.train_passages)))

    sf5488 = load_sforza_record("R5488")
    sf5579 = load_sforza_record("R5579")
    assert sf5488.boundaries == "codes" and sf5579.boundaries == "codes"
    assert sf5488.witness_plain_text is not None and sf5579.witness_plain_text is not None

    bazin = load_bazin_1573()
    assert bazin.language == "fr" and len(bazin.witness_key) >= 20

    r5521 = load_sforza_r5521_p2()
    assert r5521.grade == "C" and r5521.excerpt_line_index == 22
    assert r5521.excerpt_token_slice == (7, 37)
    assert [e.excerpt_id for e in r5521.excerpt_specs] == ["sforza_r5521_p2_c23"]
    assert r5521.excerpt_specs[0].line_splits == ("train",)
    excerpt_toks = r5521.eval_passages[22].split()[7:37]
    assert excerpt_toks[:5] == ["AR", "AI", "AB", "AI", "AG"]
    assert excerpt_toks[-4:] == ["AF", "AB", "AD", "AI"]

    biglia = load_biglia_1565()
    assert biglia.grade == "negative" and int(biglia.realized_stats["total_digits"]) == 2303

    z408 = load_zodiac_408()
    assert z408.grade == "B" and z408.boundaries == "codes"
    assert int(z408.realized_stats["total_tokens"]) == 408
    assert z408.witness_plain_text is not None and len(z408.witness_plain_text) == 408
    assert len(z408.witness_key) >= 50

    cosimo = load_cosimo_1538_grade_c()
    assert cosimo.grade == "C" and cosimo.boundaries == "hidden"
    assert int(cosimo.realized_stats["letters"]) == 14
    assert int(cosimo.realized_stats["total_digits"]) > 6000
    assert {e.excerpt_id for e in cosimo.excerpt_specs} == {
        "cosimo_r4039_f3_c11",
        "cosimo_r4054_img5_l14_l21",
    }

    bran446 = load_branicki_446_grade_c()
    assert bran446.grade == "C" and bran446.boundaries == "codes" and bran446.language == "fr"
    assert int(bran446.realized_stats["total_tokens"]) > 1000
    assert "^" not in bran446.symbol_table and "+" not in bran446.symbol_table
    assert {e.excerpt_id for e in bran446.excerpt_specs} == {
        "agad_446_first_line",
        "agad_446_first_val_line",
    }

    cop = load_copiale()
    assert cop.grade == "B" and cop.language == "de" and cop.boundaries == "codes"
    assert (cop.max_code_length, cop.max_unit_length) == (12, 1)
    assert len(cop.train_passages) == 450 and len(cop.val_passages) == 100
    assert len(cop.eval_passages) == 1219
    assert {g.group: len(g.codes) for g in cop.null_groups} == {
        "roman_letter_nulls": 21,
        "calligraphic_space_nulls": 5,
    }
    assert cop.witness_plain_passages is not None
    assert len(cop.witness_plain_passages) == len(cop.eval_passages)
    assert all(p.isascii() and (not p or p.isalpha()) for p in cop.witness_plain_passages)
    assert cop.witness_key["lam"] == "t" and cop.witness_key["bar"] == "s"
    assert cop.witness_key["a"] == "" and cop.witness_key["x"] == ""
    assert sum(1 for k, v in cop.witness_key.items() if len(k) == 1 and v == "") == 21
    # Passage-summed CER on all 1,219 Copiale eval lines stays well under 1s (no O(46k^2) hang).
    t0 = perf_counter()
    cop_paths = [[(t, cop.witness_key.get(t, "")) for t in p.split()] for p in cop.eval_passages]
    cop_cer, cop_cer_orth = _grade_witness_cer(
        cop.witness_plain_text, cop_paths, witness_plain_passages=cop.witness_plain_passages
    )
    assert perf_counter() - t0 < 1.0
    assert cop_cer is not None and cop_cer_orth is not None and cop_cer_orth < 0.25

    borg = load_borg()
    assert borg.grade == "B" and borg.language == "la" and borg.boundaries == "codes"
    assert (borg.max_code_length, borg.max_unit_length) == (2, 1)
    assert len(borg.train_passages) == 40 and len(borg.val_passages) == 10
    assert len(borg.eval_passages) == 25
    assert borg.witness_plain_passages is not None and len(borg.witness_plain_passages) == 25
    assert set(borg.train_passages).isdisjoint(borg.val_passages)
    assert set(borg.train_passages).isdisjoint(borg.eval_passages)
    assert set(borg.val_passages).isdisjoint(borg.eval_passages)
    assert len(borg.witness_key) == 22
    assert borg.witness_key["6"] == "a" and borg.witness_key["w"] == "e"
    t1 = perf_counter()
    borg_paths = [[(t, borg.witness_key.get(t, "")) for t in p.split()] for p in borg.eval_passages]
    borg_cer, borg_cer_orth = _grade_witness_cer(
        borg.witness_plain_text, borg_paths, witness_plain_passages=borg.witness_plain_passages
    )
    assert perf_counter() - t1 < 1.0
    assert borg_cer is not None and borg_cer_orth is not None and borg_cer_orth < 0.05

    en_w = load_historical_reference("english_lampeter", max_words=5000)
    de_w = load_historical_reference("german_germanc", max_words=5000)
    it_w = load_historical_reference("italian_tuscan", max_words=5000)
    sa_w = load_historical_reference("italian_sanudo", max_words=5000)
    fr_w = load_historical_reference("french_historical", max_words=5000)
    la_w = load_historical_reference("latin_library", max_words=5000)
    assert len(en_w) == 5000 and len(de_w) == 5000 and len(it_w) == 5000
    assert len(sa_w) == 5000 and len(fr_w) == 5000 and len(la_w) == 5000
    assert all(w.isascii() and w.isalpha() for w in (*de_w[:100], *la_w[:100]))


def test_wave_size_default_prefix_determinism_and_repro_rendering(tmp_path: Path) -> None:
    """Verify wave_size=100 default, bit-exact 100/1000 start prefix, and table rendering."""
    import json

    from benchmarks.paper.reproduce import (
        build_repro_plan,
        filter_plan_jobs,
        render_tables_from_dir,
    )
    from cipher_methods.fast_gpu.hills import generate_starts

    assert CipherConfig().wave_size == 100
    s100 = generate_starts(12, 6, 100, seed=11, kind="dirichlet")
    s1000 = generate_starts(12, 6, 1000, seed=11, kind="dirichlet")
    assert torch.equal(s100, s1000[:100])

    cand_c = build_repro_plan("candidate-c")
    assert cand_c.headline_starts == 1000
    assert cand_c.diagnostic_starts == 100
    assert cand_c.max_updates == 1000
    assert any(j.run_id == "sec5_germanc_joint_k201_s11" for j in cand_c.jobs)
    assert not any("goertz" in j.run_id or "goertz" in j.regime for j in cand_c.jobs)
    assert len(filter_plan_jobs(cand_c, "sec5_historical").jobs) == 16
    assert len(filter_plan_jobs(cand_c, "sec6_2_diag").jobs) == 12
    assert len(filter_plan_jobs(cand_c, "all").jobs) == len(cand_c.jobs)
    sec_counts: dict[str, int] = {}
    for job in cand_c.jobs:
        sec_counts[job.section] = sec_counts.get(job.section, 0) + 1
    assert sec_counts["sec5_grade_a"] == 111
    assert sec_counts["sec5_historical"] == 16
    assert sec_counts["sec6_1_ablation"] == 53
    assert sec_counts["sec6_2_diag"] == 12
    assert sec_counts["sec6_3_boundary"] == 90
    assert len(cand_c.jobs) == 282
    assert sum(1 for j in cand_c.jobs if j.arm == "known_key") == 12
    assert sum(1 for j in cand_c.jobs if j.arm.startswith("sp_")) == 48
    assert not any(j.regime == "naibbe_pliny" for j in cand_c.jobs)
    cop_c = next(j for j in cand_c.jobs if j.run_id == "sec5_hist_copiale")
    assert (cop_c.boundaries, cop_c.max_code_length, cop_c.max_unit_length) == ("codes", 12, 1)
    assert cop_c.reference_tag == "german_germanc_100k"
    borg_c = next(j for j in cand_c.jobs if j.run_id == "sec5_hist_borg")
    assert (borg_c.boundaries, borg_c.max_code_length, borg_c.max_unit_length) == ("codes", 2, 1)
    assert borg_c.reference_tag == "latin_library_100k"
    sforza_c = next(j for j in cand_c.jobs if j.run_id == "sec5_hist_sforza_r5521_p2")
    assert sforza_c.starts == 1000 and sforza_c.num_shuffles == 19
    mini_p = build_repro_plan("mini")
    assert len(mini_p.jobs) == 41
    assert not any(j.regime == "naibbe_pliny" for j in mini_p.jobs)
    assert any(j.run_id == "sec5_hist_zodiac408" for j in mini_p.jobs)
    assert any(j.run_id == "sec5_hist_copiale" for j in mini_p.jobs)
    assert any(j.run_id == "sec5_hist_borg" for j in mini_p.jobs)
    assert any(j.run_id == "sec5_hist_cosimo_1538" for j in mini_p.jobs)
    assert any(j.run_id == "sec5_hist_branicki_446" for j in mini_p.jobs)

    # Verify Grade B and Grade C historical ciphers are queued first locally and on Modal.
    from benchmarks.paper.reproduce import _modal_lpt_priority  # pyright: ignore[reportPrivateUsage]

    assert all(j.section == "sec5_historical" for j in cand_c.jobs[:16])
    assert all(j.section == "sec5_historical" for j in mini_p.jobs[:12])
    modal_sorted = sorted(cand_c.jobs, key=_modal_lpt_priority)
    assert all(
        j.section == "sec5_historical" and j.arm in ("grade_b", "grade_c")
        for j in modal_sorted[:12]
    )

    # Verify table renderer pairs multi-key ablations strictly by (regime, key_seed),
    # writes Markdown + LaTeX tables cleanly, and checks Naibbe parity.
    jobs_dir = tmp_path / "jobs"
    jobs_dir.mkdir(parents=True)
    sample_jobs = [
        {
            "run_id": "sec5_lamp_null15_joint_em_k101_s11",
            "section": "sec5_grade_a",
            "regime": "lampeter_null15",
            "key_seed": 101,
            "arm": "joint_em",
            "exact_occ": 0.90,
            "boundary_f1": 0.95,
            "cer": 0.05,
            "key_type_acc": 0.88,
            "key_tok_acc": 0.92,
            "starts": 16,
            "fit_wall_seconds": 1.25,
            "prefix_replay": {
                "prefix_k": 8,
                "prefix_matches_full_winner": True,
                "train_matches_val_winner": True,
                "first_16_objectives": [-1.0, -2.0],
                "replay_val": [{"budget_k": 1, "top_rank_win_prob": 0.25}],
            },
        },
        {
            "run_id": "sec5_lamp_null15_joint_em_k106_s11",
            "section": "sec5_grade_a",
            "regime": "lampeter_null15",
            "key_seed": 106,
            "arm": "joint_em",
            "exact_occ": 0.20,
            "boundary_f1": 0.40,
            "cer": 0.70,
            "key_type_acc": 0.15,
            "key_tok_acc": 0.22,
            "starts": 16,
            "fit_wall_seconds": 1.20,
        },
        {
            "run_id": "sec5_naibbe_cold_s11",
            "section": "sec5_grade_a",
            "regime": "naibbe_pliny",
            "key_seed": 0,
            "arm": "joint_em_cold",
            "exact_occ": 0.60,
            "boundary_f1": 0.70,
            "cer": 0.20,
            "key_type_acc": 0.55,
            "key_tok_acc": 0.62,
            "starts": 16,
            "fit_wall_seconds": 2.0,
            "prefix_replay": {
                "prefix_k": 8,
                "prefix_matches_full_winner": True,
                "train_matches_val_winner": True,
                "first_16_objectives": [-10.0, -11.5, -12.0],
                "replay_val": [{"budget_k": 1, "top_rank_win_prob": 0.1}],
            },
        },
        {
            "run_id": "sec5_naibbe_warm_helper_s11",
            "section": "sec5_grade_a",
            "regime": "naibbe_pliny",
            "key_seed": 0,
            "arm": "joint_em_warmstart",
            "exact_occ": 0.96,
            "boundary_f1": 0.98,
            "cer": 0.02,
            "key_type_acc": 0.95,
            "key_tok_acc": 0.97,
            "starts": 16,
            "fit_wall_seconds": 2.1,
            "prefix_replay": {
                "prefix_k": 8,
                "prefix_matches_full_winner": True,
                "train_matches_val_winner": True,
                "first_16_objectives": [-5.0, -11.5, -12.0],
                "replay_val": [{"budget_k": 1, "top_rank_win_prob": 1.0}],
            },
        },
        {
            "run_id": "sec5_hist_ceva",
            "section": "sec5_historical",
            "regime": "ceva",
            "key_seed": 0,
            "arm": "grade_b",
            "grade": "B",
            "boundaries": "hidden",
            "reference": "italian_tuscan_100k",
            "key_type_orth": 0.85,
            "key_tok_orth": 0.88,
            "witness_cer_orth": 0.15,
            "starts": 16,
            "fit_wall_seconds": 1.5,
        },
        {
            "run_id": "sec5_neg_ceva_french",
            "section": "sec5_historical",
            "regime": "ceva",
            "key_seed": 0,
            "arm": "neg_language",
            "grade": "B",
            "boundaries": "hidden",
            "reference": "french_historical_100k",
            "key_type_orth": 0.05,
            "key_tok_orth": 0.04,
            "witness_cer_orth": 0.92,
            "starts": 16,
            "fit_wall_seconds": 1.4,
        },
        {
            "run_id": "sec61_lamp15_order2_k101",
            "section": "sec6_1_ablation",
            "regime": "lampeter_null15",
            "key_seed": 101,
            "arm": "order2",
            "exact_occ": 0.40,
            "cer": 0.50,
            "starts": 8,
            "fit_wall_seconds": 0.5,
        },
        {
            "run_id": "sec61_ceva_nopr1",
            "section": "sec6_1_ablation",
            "regime": "ceva",
            "key_seed": 0,
            "arm": "pr1_off",
            "key_type_orth": 0.45,
            "witness_cer_orth": 0.55,
            "starts": 8,
            "fit_wall_seconds": 0.6,
        },
    ]
    for rec in sample_jobs:
        (jobs_dir / f"{rec['run_id']}.json").write_text(json.dumps(rec), encoding="utf-8")
    tables = render_tables_from_dir(tmp_path)
    assert "EXACT MATCH" in tables.markdown
    assert "k=1:25.0%" in tables.markdown
    # Key-101 ablation (40%) MUST pair with key-101 baseline (90% -> -50.0), not key-106 (20%).
    assert "-50.0" in tables.table3_tex
    assert "+20.0" not in tables.table3_tex
    # Ceva historical ablation pairs against Ceva grade_b (45% - 85% = -40.0).
    assert "-40.0" in tables.table3_tex
    # Table 2 LaTeX preserves reference label distinguishing Tuscan vs French Ceva rows.
    assert "french historical 100k" in tables.table2_tex
    assert (tmp_path / "tables" / "tables_summary.md").is_file()
    assert (tmp_path / "tables" / "table1_grade_a.tex").is_file()
    assert (tmp_path / "tables" / "table2_grade_b.tex").is_file()
    assert (tmp_path / "tables" / "table3_ablations.tex").is_file()


def test_data_paths_resolution_check_inputs_and_skip_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CIPHER_LAB_DATA_DIR resolution, --check-inputs exit codes, and --skip-missing."""
    from benchmarks.paper.data_paths import (
        check_local_inputs,
        format_input_check_report,
    )
    from benchmarks.paper.historical import load_biglia_1565
    from benchmarks.paper.reproduce import build_repro_plan, execute_repro_plan, main

    # Setting CIPHER_LAB_DATA_DIR alone isolates all 12 resolvers from local dev folders.
    empty_data = tmp_path / "data"
    empty_data.mkdir()
    monkeypatch.setenv("CIPHER_LAB_DATA_DIR", str(empty_data))
    for var in (
        "CIPHER_LAB_LAMPETER_DIR",
        "CIPHER_LAB_GERMANC_DIR",
        "CIPHER_LAB_LATIN_ZIP",
        "CIPHER_LAB_NAIBBE_DIR",
        "CIPHER_LAB_ITALIAN_TUSCAN_DIR",
        "CIPHER_LAB_ITALIAN_SANUDO_DIR",
        "CIPHER_LAB_FRENCH_HIST_DIR",
        "CIPHER_LAB_BRANICKI_DIR",
        "CIPHER_LAB_BIGLIA_FILE",
        "CIPHER_LAB_CEVA_KEY_FILE",
        "CIPHER_LAB_ZODIAC408_FILE",
        "CIPHER_LAB_MOROSINI_R31_FILE",
        "CIPHER_LAB_CEVA_R75_FILE",
        "CIPHER_LAB_COPIALE_DIR",
        "CIPHER_LAB_BORG_DIR",
        "CIPHER_LAB_ENGLISH_MODERN_FILE",
        "CIPHER_LAB_GOERTZ_FILE",
        "CIPHER_LAB_PALLOTTO_DIR",
        "CIPHER_LAB_NUNZIO1736_DIR",
        "CIPHER_LAB_ACCIAIUOLI_DIR",
        "CIPHER_LAB_MOROSINI_MEISTER40_FILE",
    ):
        monkeypatch.delenv(var, raising=False)

    statuses = check_local_inputs()
    assert len(statuses) == 21
    assert not any(s.ready for s in statuses)
    report, ok_smoke = format_input_check_report(statuses, profile="smoke")
    assert ok_smoke is False and "MISSING" in report
    assert main(["--check-inputs", "--profile", "smoke"]) == 1

    # Populate minimal Lampeter + GerManC directories inside CIPHER_LAB_DATA_DIR.
    lamp_dir = empty_data / "histcorp" / "english" / "lampeter" / "txt"
    germ_dir = empty_data / "histcorp" / "german" / "GerManC" / "txt"
    lamp_dir.mkdir(parents=True)
    germ_dir.mkdir(parents=True)
    (lamp_dir / "sample.txt").write_text("hello world\n", encoding="utf-8")
    (germ_dir / "sample.txt").write_text("hallo welt\n", encoding="utf-8")
    assert main(["--check-inputs", "--profile", "smoke"]) == 0
    assert main(["--check-inputs", "--profile", "mini"]) == 1

    # Verify Biglia parser accepts upstream cyphersolver transcription.txt with comments & folios.
    biglia_p = empty_data / "cyphersolver" / "biglia1565" / "transcription.txt"
    biglia_p.parent.mkdir(parents=True)
    biglia_p.write_text(
        "# header comment with 999 digits to ignore\n"
        "7r33 123456 78 # note: 42 ignored\n"
        "7r34 90123456\n"
        "\n"
        "7v01 77889900\n",
        encoding="utf-8",
    )
    biglia_ds = load_biglia_1565()
    all_lines = (*biglia_ds.train_passages, *biglia_ds.val_passages)
    assert all_lines == ("12345678", "90123456", "77889900")
    assert int(biglia_ds.realized_stats["total_digits"]) == 24

    # Verify --skip-missing skips jobs with missing inputs cleanly without raising.
    mini_plan = build_repro_plan("mini")
    ceva_only = [j for j in mini_plan.jobs if j.regime in ("ceva", "ceva_francia346")][:1]
    from attrs import evolve as replace

    tables = execute_repro_plan(
        replace(mini_plan, jobs=tuple(ceva_only)),
        tmp_path / "skip_out",
        device="cpu",
        skip_missing=True,
    )
    assert tables.markdown == "\n" or isinstance(tables.markdown, str)
    assert list((tmp_path / "skip_out" / "jobs").glob("*.json")) == []

    # Verify Morosini R31 falls back to decode/R31.txt when clean-room is absent, then prefers
    # clean-room R31_digits.txt (splitting [?] gaps while keeping [d?] best readings).
    from benchmarks.paper.historical import load_ceva_francia346, load_morosini_r31

    r31_p = empty_data / "decode" / "R31.txt"
    r31_p.parent.mkdir(parents=True)
    r31_p.write_text("# Record 31 header 999\n123456\n78902^.\n4_5678\n", encoding="utf-8")
    mor = load_morosini_r31()
    assert len((*mor.train_passages, *mor.val_passages)) == 3
    assert "999" not in "".join((*mor.train_passages, *mor.val_passages))

    clean_r31 = empty_data / "branicki-1757" / "morosini-1587" / "transcription" / "R31_digits.txt"
    clean_r31.parent.mkdir(parents=True)
    clean_r31.write_text("# clean-room\n12[3?]45[?]67890\n4_5678\n", encoding="utf-8")
    mor_clean = load_morosini_r31()
    assert mor_clean.source_paths[0] == str(clean_r31)
    assert (*mor_clean.train_passages, *mor_clean.val_passages) == ("12345", "67890", "o5678")

    # Verify Ceva prefers clean-room R75_f081{r,v}_digits.txt over legacy decode/R75.txt.
    fr346_dir = empty_data / "branicki-1757" / "francia-346-full" / "transcription"
    fr346_dir.mkdir(parents=True)
    (fr346_dir / "R75_f081r_digits.txt").write_text(
        "C01 11111111\nC02 22222222\n", encoding="utf-8"
    )
    (fr346_dir / "R75_f081v_digits.txt").write_text("C01 33333333\n", encoding="utf-8")
    (fr346_dir / "R5635_f205r_digits.txt").write_text("C01 44444444\n", encoding="utf-8")
    ceva_clean = load_ceva_francia346()
    assert any(p.endswith("R75_f081r_digits.txt") for p in ceva_clean.source_paths)
    assert any(p.endswith("R75_f081v_digits.txt") for p in ceva_clean.source_paths)
    assert len((*ceva_clean.train_passages, *ceva_clean.val_passages)) == 3

    # Verify prepare_modal_pending_jobs works cleanly (zero pending with skip_missing)
    # and rejects mixing incompatible profiles in the same --out-dir.
    import json

    from benchmarks.paper.reproduce import prepare_modal_pending_jobs

    prep = prepare_modal_pending_jobs(
        "mini", "sec5_historical", tmp_path / "modal_prep", skip_missing=True
    )
    assert prep["total"] == 12 and prep["skipped_missing"] == 12 and prep["items"] == []

    mix_dir = tmp_path / "mix_dir"
    (mix_dir / "jobs").mkdir(parents=True)
    cand_job = next(
        j for j in build_repro_plan("candidate-c").jobs if j.run_id == ceva_only[0].run_id
    )
    (mix_dir / "jobs" / f"{cand_job.run_id}.json").write_text(
        json.dumps({"run_id": cand_job.run_id, "profile": "mini", "starts": 16}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Refusing to mix incompatible saved result"):
        execute_repro_plan(
            replace(build_repro_plan("candidate-c"), jobs=(cand_job,)),
            mix_dir,
            device="cpu",
        )

    # Verify Ceva segment_then_solve actually segments into spaced codes (boundaries='codes').
    from benchmarks.paper.historical import HistoricalDataset
    from benchmarks.paper.reproduce import _DatasetStore, _run_single_job  # pyright: ignore[reportPrivateUsage]

    toy_ceva = HistoricalDataset(
        name="ceva_toy",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=2,
        max_unit_length=1,
        train_passages=("1212341212341234", "3412123412123412"),
        val_passages=("12341234",),
        eval_passages=("12341234",),
        symbol_table={"1": "1", "2": "2", "3": "3", "4": "4"},
        witness_key={},
        witness_plain_text=None,
        source_paths=(),
        realized_stats={},
    )
    from benchmarks.paper.suite import RunJobSpec

    toy_ref = tuple(("ab ba ab ab ba ab ba ab ab ba " * 8).split())
    tiny_ceva_job = RunJobSpec(
        run_id="test_ceva_seg_then_solve",
        section="sec5_historical",
        regime="ceva_francia346",
        arm="segment_then_solve",
        key_seed=0,
        search_seed=11,
        boundaries="codes",
        null_rate=0.0,
        starts=2,
        max_updates=4,
        lm_order=2,
        max_code_length=2,
        max_unit_length=1,
        wave_size=2,
        reference_tag="italian_tuscan_100k",
    )
    toy_plan = replace(build_repro_plan("smoke"), jobs=(tiny_ceva_job,))
    toy_store = _DatasetStore(
        toy_plan,
        preloaded={"historical": {"ceva": toy_ceva}, "refs": {"italian_tuscan_100k": toy_ref}},
    )
    ceva_payload, _ = _run_single_job(tiny_ceva_job, toy_plan, toy_store, "cpu")
    assert ceva_payload["boundaries"] == "codes"


def test_classic_benchmark_grader_nulls_folio_agreement_and_val_cer() -> None:
    """Verify null-type counts, macro mean passage agreement, and held-out val CER."""
    from benchmarks.paper.historical import (
        _grade_witness_key,  # pyright: ignore[reportPrivateUsage]
        _grade_witness_mean_agreement,  # pyright: ignore[reportPrivateUsage]
    )

    kgrade = _grade_witness_key(
        {"a": "e", "x": "", "y": ""},
        {"a": "e", "x": "", "y": "t"},
        [[("a", "e"), ("x", ""), ("y", "t")]],
    )
    assert kgrade is not None
    assert (kgrade.witness_null_types, kgrade.matched_null_types) == (2, 1)

    agree = _grade_witness_mean_agreement(
        ("ab", "cd"),
        [[("1", "a"), ("2", "b")], [("3", "c"), ("4", "x")]],
    )
    assert agree == pytest.approx(0.75)


def test_sentencepiece_baselines_and_matched_prefix_exports(tmp_path: Path) -> None:
    """Verify SentencePiece Unigram/BPE, matched prefix ablations, shuffles, and Copiale nulls."""
    import json
    import warnings

    from benchmarks.paper.baselines import (
        run_segment_then_solve,
        train_sentencepiece_segmenter,
    )
    from benchmarks.paper.historical import (
        HistoricalDataset,
        NullGroupSpec,
        _grade_witness_key,  # pyright: ignore[reportPrivateUsage]
        run_historical_benchmark,
    )
    from benchmarks.paper.reproduce import (
        _baseline_payload,  # pyright: ignore[reportPrivateUsage]
        _historical_payload,  # pyright: ignore[reportPrivateUsage]
        build_repro_plan,
        render_tables_from_dir,
    )

    # 1. SentencePiece Unigram & BPE: deterministic, UNK-safe, width-capped and unconstrained.
    train = ("ab12ab12cd34ab12cd34ef56ab12" * 8,)
    test = ("ab12cd34z9ef56",)
    sp_u_w4_a = train_sentencepiece_segmenter(
        train, model_type="unigram", vocab_size=24, max_width=4
    )
    sp_u_w4_b = train_sentencepiece_segmenter(
        train, model_type="unigram", vocab_size=24, max_width=4
    )
    assert sp_u_w4_a.sp_model_proto == sp_u_w4_b.sp_model_proto
    sp_u_std = train_sentencepiece_segmenter(
        train, model_type="unigram", vocab_size=None, max_width=16
    )
    sp_b_w4 = train_sentencepiece_segmenter(
        train, model_type="bpe", vocab_size=24, max_width=4
    )
    sp_b_std = train_sentencepiece_segmenter(
        train, model_type="bpe", vocab_size=None, max_width=16
    )
    assert sp_b_std.vocab_size <= sp_u_std.vocab_size
    for seg in (sp_u_w4_a, sp_u_std, sp_b_w4, sp_b_std):
        spaced, offs = segment_passages(test, seg)
        toks = spaced[0].split()
        assert "".join(toks) == test[0]
        assert all(1 <= len(t) <= seg.max_width for t in toks)
        assert "z" in toks and "9" in toks
        assert offs[0][0][0] == 0 and offs[0][-1][1] == len(test[0])

    # End-to-end SentencePiece run + rich Grade-A payload + true prefix grading.
    ds = _tiny_variable_width_dataset()
    cfg = CipherConfig(
        max_code_length=4,
        max_unit_length=1,
        plain_units_per_length=0,
        lm_order=2,
        lm_max_states=32,
        starts=4,
        max_updates=6,
        regularization="none",
        allow_nulls=True,
        device="cpu",
        seed=5,
    )
    seg_tiny = train_sentencepiece_segmenter(
        ds.train_passages, model_type="unigram", vocab_size=8, max_width=4
    )
    smoke_plan = build_repro_plan("smoke")
    job_sp = next(j for j in smoke_plan.jobs if j.arm == "sp_unigram_w4")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res_sp = run_segment_then_solve(ds, seg_tiny, cfg, arm_name="sp_unigram_w4")
    bp = _baseline_payload(job_sp, res_sp, smoke_plan, dataset=ds)
    assert bp["segmenter_vocab_size"] == seg_tiny.vocab_size
    assert bp["effective_max_code_length"] == 4
    assert bp["boundary_counts"] is not None
    assert bp["prefix_exact_occ"] is not None
    from typing import TypeGuard

    def _is_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
        return isinstance(val, dict)

    def _is_obj_list(val: object) -> TypeGuard[list[object]]:
        return isinstance(val, list)

    pr = bp["prefix_replay"]
    assert _is_obj_dict(pr)
    assert pr["replay_val_metric"] == "val_score"
    assert pr["replay_train_metric"] == "train_objective"
    pvc = pr["prefix_val_curve"]
    assert _is_obj_list(pvc) and len(pvc) >= 2
    cs_base = bp["consensus_sensitivity"]
    assert _is_obj_dict(cs_base) and len(cs_base) == 9
    assert "agree_0.70_post_0.40" in cs_base and "agree_0.90_post_0.60" in cs_base

    # 2. Matched prefix_k ablation comparator must use prefix score, NOT 1,000-start full score.
    jobs_dir = tmp_path / "matched_abl" / "jobs"
    jobs_dir.mkdir(parents=True)
    matched_records = [
        {
            "run_id": "sec5_lamp_null15_joint_em_k101_s11",
            "section": "sec5_grade_a",
            "regime": "lampeter_null15",
            "key_seed": 101,
            "arm": "joint_em",
            "exact_occ": 0.90,
            "prefix_k": 100,
            "prefix_exact_occ": 0.70,
            "starts": 1000,
            "fit_wall_seconds": 10.0,
        },
        {
            "run_id": "sec61_lamp15_order2_k101",
            "section": "sec6_1_ablation",
            "regime": "lampeter_null15",
            "key_seed": 101,
            "arm": "order2",
            "exact_occ": 0.40,
            "cer": 0.50,
            "starts": 100,
            "fit_wall_seconds": 1.0,
        },
        {
            "run_id": "sec5_hist_ceva",
            "section": "sec5_historical",
            "regime": "ceva",
            "key_seed": 0,
            "arm": "grade_b",
            "grade": "B",
            "boundaries": "hidden",
            "key_type_orth": 0.80,
            "prefix_k": 100,
            "prefix_key_type_orth": 0.60,
            "starts": 1000,
            "fit_wall_seconds": 12.0,
        },
        {
            "run_id": "sec61_ceva_nopr1",
            "section": "sec6_1_ablation",
            "regime": "ceva",
            "key_seed": 0,
            "arm": "pr1_off",
            "key_type_orth": 0.45,
            "starts": 100,
            "fit_wall_seconds": 1.2,
        },
    ]
    for rec in matched_records:
        (jobs_dir / f"{rec['run_id']}.json").write_text(json.dumps(rec), encoding="utf-8")
    tables = render_tables_from_dir(tmp_path / "matched_abl")
    assert "-30.0" in tables.table3_tex and "-50.0" not in tables.table3_tex
    assert "-15.0" in tables.table3_tex and "-35.0" not in tables.table3_tex

    # 3. Witness representability, Copiale null groups, false-positive nulls, and shuffle details.
    kg = _grade_witness_key(
        {"a": "", "ds": "", "p.": "a", "x": "zz"},
        {"a": "", "ds": "b", "p.": "", "x": "a", "extra": ""},
        [[("a", ""), ("ds", "b"), ("p.", ""), ("x", "a")]],
        admitted_codes=("a", "ds", "p.", "x"),
        admitted_units=("a", "b", ""),
        null_groups=(
            NullGroupSpec("roman_letter_nulls", ("a",)),
            NullGroupSpec("calligraphic_space_nulls", ("ds",)),
        ),
    )
    assert kg is not None
    assert (kg.representable_types, kg.gradable_types) == (3, 4)
    assert kg.false_positive_null_types == 1
    assert kg.predicted_null_types_total == 3
    by_grp = {g.group: g for g in kg.null_group_grades}
    assert (by_grp["roman_letter_nulls"].matched, by_grp["roman_letter_nulls"].total) == (1, 1)
    assert (
        by_grp["calligraphic_space_nulls"].matched,
        by_grp["calligraphic_space_nulls"].total,
    ) == (0, 1)

    # Full shuffle replicate export + rank + ties + excerpts.
    tiny_h = HistoricalDataset(
        name="tiny_shuf",
        grade="C",
        language="it",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=1,
        train_passages=("AA BB AA BB AA BB AA BB", "BB AA BB AA BB AA"),
        val_passages=("AA BB AA BB",),
        eval_passages=("AA BB AA BB",),
        symbol_table={"AA": "AA", "BB": "BB"},
        witness_key={},
        witness_plain_text=None,
        source_paths=(),
        realized_stats={},
        excerpt_line_index=0,
        excerpt_token_slice=(0, 4),
    )
    ref_it = tuple(("ab ba ab ab ba ab ba ab ab ba " * 8).split())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hres = run_historical_benchmark(tiny_h, ref_it, cfg, num_shuffles=2)
    hjob = next(j for j in build_repro_plan("mini").jobs if j.run_id == "sec5_hist_sforza_r5521_p2")
    hp = _historical_payload(
        hjob, hres, build_repro_plan("mini"), dataset=tiny_h, reference_words=ref_it
    )
    sc = hp["shuffle_control"]
    assert _is_obj_dict(sc)
    assert sc["scored_positions"] == 4
    assert sc["total_compared"] == 3
    assert sc["real_rank"] in (1, 2, 3)
    assert isinstance(sc["exact_tie_count"], int)
    reps = sc["replicates"]
    exs = hp["excerpts"]
    assert _is_obj_list(reps) and len(reps) == 2
    assert _is_obj_list(exs) and len(exs) == 1
    assert hp["effective_max_code_length"] == 4 and hp["effective_max_unit_length"] == 1
    cs_hist = hp["consensus_sensitivity"]
    assert _is_obj_dict(cs_hist) and len(cs_hist) == 9
    sh_thr = sc["max_shuffle_nonempty_by_threshold"]
    assert _is_obj_dict(sh_thr) and len(sh_thr) == 9

    # 4. Opt-in plain_units_by_length expands inventory without altering default (4, 2) output.
    from cipher_methods.fast_gpu.sdk import build_unit_inventory

    words = ("che", "con", "per", "della", "che", "con", "per", "questo", "quello") * 10 + (
        "rarissimo",
    )
    u_def = build_unit_inventory(words, max_unit_length=8, plain_units_per_length=2)
    u_exp = build_unit_inventory(
        words, max_unit_length=8, plain_units_by_length=((2, 8), (3, 8), (4, 2))
    )
    assert len(u_exp) >= len(u_def)
    assert "con" in u_exp and "per" in u_exp and "che" in u_exp
    assert "della" in u_exp and "rarissim" not in u_exp
    assert (
        build_unit_inventory(words, max_unit_length=4, plain_units_per_length=2)
        == build_unit_inventory(
            words, max_unit_length=4, plain_units_per_length=2, plain_units_by_length=None
        )
    )
