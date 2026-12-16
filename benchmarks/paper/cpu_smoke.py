"""Free local CPU end-to-end harness verification script for Grade-A controls.

Exercises the complete solver, matched Unigram/BPE segment-then-solve baselines,
known-boundaries and known-key controls, matched-topology fixed-zero null ablation,
equal-budget jumbled controls, and Section 6.2 known-key EM diagnostic on one real-text
Lampeter English key at 0% and 15% nulls using tiny CPU budgets (labeled ``harness_smoke``).

File map:
- Summary serialization: ``_summarize_arm``, ``_summarize_diagnostic``.
- Main smoke runner: ``run_cpu_smoke``, ``main``.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

from cipher_methods.fast_gpu.sdk import CipherConfig, run_shuffle_controls

from .baselines import (
    BaselineRunResult,
    KnownKeyDiagnostic,
    run_joint_solver,
    run_known_boundaries_control,
    run_known_key_control,
    run_known_key_em_diagnostic,
    run_segment_then_solve,
    train_bpe_segmenter,
    train_unigram_segmenter,
)
from .controls import ControlDataset, build_planted_lampeter_control

_DEFAULT_OUT_DIR: Final[Path] = Path(
    os.environ.get("CIPHER_LAB_OUT_DIR", str(Path.cwd() / "paper-cpu-smoke"))
)


def _r(val: float | None, digits: int = 4) -> float | None:
    return None if val is None else round(val, digits)


def _summarize_arm(res: BaselineRunResult) -> dict[str, object]:
    g = res.grade
    cons = g.consensus
    return {
        "arm": res.arm,
        "exact_occ": _r(g.occurrence.exact_accuracy),
        "nonempty_occ": _r(g.occurrence.nonempty_accuracy),
        "null_occ": _r(g.occurrence.null_accuracy),
        "null_precision": _r(g.occurrence.null_precision),
        "null_recall": _r(g.occurrence.null_recall),
        "pred_null_share": _r(g.occurrence.predicted_null_share),
        "boundary_f1": _r(g.boundary.f1),
        "cer": _r(g.cer.cer),
        "key_type_acc": _r(g.key.type_accuracy),
        "key_tok_acc": _r(g.key.token_weighted_accuracy),
        "val_score": _r(res.val_score, 2),
        "val_scorable": res.val_scorable,
        "learned_null_frac": _r(res.learned_null_fraction),
        "mean_length": _r(res.mean_length),
        "wall_seconds": _r(res.wall_seconds, 2),
        "fit_wall_seconds": _r(res.fit_wall_seconds, 2),
        "train_vocab": res.train_vocab_size,
        "test_oov": res.test_oov_tokens,
        "consensus_nonempty": None if cons is None else cons.nonempty_count,
        "consensus_nonempty_prec": None if cons is None else _r(cons.nonempty_precision),
        "consensus_empty": None if cons is None else cons.empty_count,
        "consensus_empty_prec": None if cons is None else _r(cons.empty_precision),
    }


def _summarize_diagnostic(diag: KnownKeyDiagnostic) -> dict[str, object]:
    pts = (diag.gold_before, diag.gold_after, diag.perturbed_before, diag.perturbed_after)
    return {
        "inventory_representability": _r(diag.inventory_representability),
        "points": [
            {
                "label": pt.label,
                "profiled_train_obj": _r(pt.profiled_train_objective, 2),
                "val_ll_per_glyph": _r(pt.val_log_lik_per_glyph, 4),
                "test_exact_occ": _r(pt.test_exact_occurrence),
                "test_cer": _r(pt.test_cer),
                "null_fraction": _r(pt.null_fraction),
                "status": pt.status,
                "feasible": pt.feasible,
                "profile_status": pt.profile_status,
                "profile_dual_gap": _r(pt.profile_dual_gap, 8),
                "profile_dual_gap_sum": _r(pt.profile_dual_gap_sum, 8),
                "profile_held_residual": _r(pt.profile_held_residual, 8),
            }
            for pt in pts
        ],
    }


def _run_condition_smoke(
    dataset: ControlDataset,
    base_cfg: CipherConfig,
    *,
    run_zero_null_ablation: bool,
    run_shuffle: bool,
) -> dict[str, object]:
    uni_seg = train_unigram_segmenter(dataset.train_passages, vocab_size=96, max_width=4)
    bpe_seg = train_bpe_segmenter(dataset.train_passages, vocab_size=96, max_width=4)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        joint = run_joint_solver(dataset, base_cfg, arm_name="joint_em")
        seg_uni = run_segment_then_solve(dataset, uni_seg, base_cfg)
        seg_bpe = run_segment_then_solve(dataset, bpe_seg, base_cfg)
        known_b = run_known_boundaries_control(dataset, base_cfg)
        known_k_hid = run_known_key_control(dataset, base_cfg, supply_boundaries=False)
        known_k_both = run_known_key_control(dataset, base_cfg, supply_boundaries=True)
        arms = [joint, seg_uni, seg_bpe, known_b, known_k_hid, known_k_both]
        if run_zero_null_ablation:
            zero_cfg = CipherConfig(
                max_code_length=base_cfg.max_code_length,
                max_unit_length=base_cfg.max_unit_length,
                plain_units_per_length=base_cfg.plain_units_per_length,
                lm_order=base_cfg.lm_order,
                lm_max_states=base_cfg.lm_max_states,
                starts=base_cfg.starts,
                max_updates=base_cfg.max_updates,
                mode=base_cfg.mode,
                regularization=base_cfg.regularization,
                mean_length_policy="mdl",
                device="cpu",
                seed=base_cfg.seed,
                allow_nulls=True,
                null_prior=0.0,
                learn_null_fraction=False,
            )
            arms.append(run_joint_solver(dataset, zero_cfg, arm_name="fixed_zero_null_matched"))

        shuf_summary: dict[str, object] | None = None
        if run_shuffle and joint.solution is not None:
            shuf = run_shuffle_controls(
                dataset.train_passages,
                dataset.reference_words,
                real_solution=joint.solution,
                num_shuffles=2,
                val_ciphertext=dataset.val_passages,
                config=CipherConfig(
                    max_code_length=base_cfg.max_code_length,
                    max_unit_length=base_cfg.max_unit_length,
                    plain_units_per_length=base_cfg.plain_units_per_length,
                    lm_order=base_cfg.lm_order,
                    lm_max_states=base_cfg.lm_max_states,
                    starts=base_cfg.starts,
                    max_updates=base_cfg.max_updates,
                    mode=base_cfg.mode,
                    regularization=base_cfg.regularization,
                    mean_length_policy="mdl",
                    device="cpu",
                    seed=base_cfg.seed,
                    passage_chunk_len=10_000,
                ),
            )
            shuf_summary = {
                "real_val_score": _r(shuf.real_val_score, 2),
                "median_shuffle_score": _r(shuf.median_shuffle_score, 2),
                "gap_bits_per_glyph": _r(shuf.gap_bits_per_glyph, 4),
                "finite_shuffles": shuf.finite_shuffle_count,
                "max_nonempty_consensus": shuf.max_shuffle_nonempty_consensus,
                "max_empty_consensus": shuf.max_shuffle_empty_consensus,
            }

        assert joint.solution is not None
        diag = run_known_key_em_diagnostic(
            dataset,
            base_cfg,
            codes=joint.solution.codes,
            mean_length=joint.mean_length,
            expected_units=joint.solution.units,
        )

    return {
        "dataset": dataset.name,
        "true_null_rate": dataset.true_null_rate,
        "realized_stats": dict(dataset.realized_stats),
        "arms": [_summarize_arm(a) for a in arms],
        "shuffle_control": shuf_summary,
        "section6_2_diagnostic": _summarize_diagnostic(diag),
    }


def run_cpu_smoke(
    out_dir: Path = _DEFAULT_OUT_DIR,
    *,
    write_manifest: bool = False,
) -> dict[str, object]:
    """Run the free local CPU verification smoke test and save JSON (plus optional MANIFEST).

    Examples:
        >>> callable(run_cpu_smoke)
        True
    """
    base_cfg = CipherConfig(
        max_code_length=4,
        max_unit_length=4,
        plain_units_per_length=2,
        lm_order=4,
        lm_max_states=192,
        starts=3,
        max_updates=16,
        mode="exact",
        regularization="pr1",
        mean_length_policy="mdl",
        device="cpu",
        seed=7,
        allow_nulls=True,
        null_prior=0.05,
        learn_null_fraction=True,
    )
    ds0 = build_planted_lampeter_control(
        key_seed=101, null_rate=0.0, event_counts=(340, 85, 170)
    )
    ds15 = build_planted_lampeter_control(
        key_seed=101, null_rate=0.15, event_counts=(340, 85, 170)
    )
    payload: dict[str, object] = {
        "kind": "harness_verification_smoke_not_paper_result",
        "created_utc": datetime.now(UTC).isoformat(),
        "budget": {"starts": base_cfg.starts, "max_updates": base_cfg.max_updates, "device": "cpu"},
        "conditions": [
            _run_condition_smoke(ds0, base_cfg, run_zero_null_ablation=False, run_shuffle=True),
            _run_condition_smoke(ds15, base_cfg, run_zero_null_ablation=True, run_shuffle=False),
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke_results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if write_manifest:
        manifest: dict[str, object] = {
            "project": "cipher_lab_paper",
            "created": datetime.now(UTC).strftime("%Y-%m-%d"),
            "tier": 2,
            "regenerable": True,
            "regen_cmd": "python -m benchmarks.paper.cpu_smoke --write-manifest",
            "ttl_days": 30,
            "cited_by": [],
            "holds_models": False,
        }
        (out_dir / "MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the free CPU end-to-end harness verification."""
    parser = argparse.ArgumentParser(prog="python -m benchmarks.paper.cpu_smoke")
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR)
    parser.add_argument("--write-manifest", action="store_true")
    ns = parser.parse_args(argv)
    res = run_cpu_smoke(out_dir=ns.out_dir, write_manifest=bool(ns.write_manifest))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
