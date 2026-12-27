"""Command-line entry point for solving ciphers and qualifying FP64 kernel parity.

Usage examples (CPU host emulation or CUDA GPU):
- ``cipher-lab solve --ciphertext C --reference R --out decoded.txt``
- ``python -m cipher_methods.fast_gpu solve --ciphertext C --reference R --out decoded.txt``
- ``cipher-lab qualify --device cpu``
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import TypeGuard

from attrs import asdict

from .char_trie import (
    DEFAULT_CHAR_CONTEXTS,
    BoundaryMarkMode,
    EscapeMode,
    LmTopology,
    OrthoFoldMode,
)
from .engine import Device
from .ngram import BoundaryMode
from .optimizer import FitMode, Regularization, normalize_fit_mode
from .reference import qualify_ngram
from .sdk import (
    CipherConfig,
    CipherSolution,
    DeviceChoice,
    MeanLengthPolicy,
    ShuffleControlReport,
    consensus_code_pins,
    run_shuffle_controls,
    solve_cipher,
)


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _as_device(raw: str) -> Device:
    match raw:
        case "cpu":
            return "cpu"
        case "cuda":
            return "cuda"
        case _:
            raise ValueError(f"Unsupported device {raw!r}")


def _as_device_choice(raw: str) -> DeviceChoice:
    match raw:
        case "auto":
            return "auto"
        case "cpu":
            return "cpu"
        case "cuda":
            return "cuda"
        case _:
            raise ValueError(f"Unsupported device {raw!r}")


def _as_boundary(raw: str) -> BoundaryMode:
    match raw:
        case "hidden":
            return "hidden"
        case "codes":
            return "codes"
        case "words":
            return "words"
        case _:
            raise ValueError(f"Unsupported boundary mode {raw!r}")


def _as_fit_mode(raw: str) -> FitMode:
    match raw:
        case "exact":
            return "exact"
        case "staged":
            return "staged"
        case "passages":
            return "passages"
        case _:
            raise ValueError(f"Unsupported fit mode {raw!r}")


def _as_regularization(raw: str) -> Regularization:
    match raw:
        case "pr1":
            return "pr1"
        case "none":
            return "none"
        case _:
            raise ValueError(f"Unsupported regularization {raw!r}")


def _as_mean_length_policy(raw: str) -> MeanLengthPolicy:
    match raw:
        case "fixed":
            return "fixed"
        case "mdl":
            return "mdl"
        case _:
            raise ValueError(f"Unsupported mean length policy {raw!r}")


def _as_lm_topology(raw: str) -> LmTopology:
    match raw:
        case "unit":
            return "unit"
        case "char_trie":
            return "char_trie"
        case _:
            raise ValueError(f"Unsupported lm_topology {raw!r}")


def _as_boundary_marks(raw: str) -> BoundaryMarkMode:
    match raw:
        case "off":
            return "off"
        case "optional":
            return "optional"
        case _:
            raise ValueError(f"Unsupported boundary_marks {raw!r}")


def _as_escape_mode(raw: str) -> EscapeMode:
    match raw:
        case "off":
            return "off"
        case "on":
            return "on"
        case _:
            raise ValueError(f"Unsupported escape_mode {raw!r}")


def _as_ortho_fold(raw: str) -> OrthoFoldMode:
    match raw:
        case "none":
            return "none"
        case "latin_uv_ij":
            return "latin_uv_ij"
        case _:
            raise ValueError(f"Unsupported ortho_fold {raw!r}")


def _sanitize_json_map(raw: dict[str, object]) -> dict[str, object]:
    return {
        key: _finite(val) if isinstance(val, float) else val
        for key, val in raw.items()
    }


def _cmd_qualify(args: argparse.Namespace) -> int:
    device = _as_device(str(args.device))
    report = qualify_ngram(device=device, starts=int(args.starts))
    payload = _sanitize_json_map(asdict(report))
    print(json.dumps(payload, indent=2, allow_nan=False))
    return 0 if report.passed else 1


def _is_mapping(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def _parse_pinned_codes(raw: str | None) -> dict[str, str] | None:
    if not raw:
        return None
    stripped = raw.strip()
    if stripped.startswith("{"):
        parsed_raw: object = json.loads(stripped)
        if not _is_mapping(parsed_raw):
            raise ValueError("--pinned-codes JSON must be an object mapping code -> unit")
        return {str(k): str(v) for k, v in parsed_raw.items()}
    out: dict[str, str] = {}
    for pair in stripped.split(","):
        if "=" not in pair:
            raise ValueError(f"Invalid --pinned-codes entry {pair!r}; expected code=unit")
        code, unit = pair.split("=", 1)
        out[code.strip()] = unit.strip()
    return out


def _start_diagnostics(sol: CipherSolution) -> dict[str, object]:
    best = sol.summaries[sol.best_start]
    return {
        "index": best.index,
        "status": best.status,
        "updates": best.updates,
        "stable_updates": best.stable_updates,
        "objective": _finite(best.objective),
        "lam": _finite(best.lam),
        "pieces": _finite(best.pieces),
        "kkt_gap": _finite(best.kkt_gap),
        "dual_gap": _finite(best.dual_gap),
        "held_residual": _finite(best.held_residual),
        "map_residual": _finite(best.map_residual),
        "objective_change": _finite(best.objective_change),
        "zero_face_escapes": best.zero_face_escapes,
        "null_fraction": _finite(best.null_fraction),
    }


def _shuffle_payload(report: ShuffleControlReport | None) -> dict[str, object] | None:
    if report is None:
        return None
    return {
        "real_val_score": _finite(report.real_val_score),
        "real_val_scorable": report.real_val_scorable,
        "val_glyphs": report.val_glyphs,
        "median_shuffle_score": _finite(report.median_shuffle_score),
        "gap_bits_per_glyph": _finite(report.gap_bits_per_glyph),
        "max_shuffle_consensus": report.max_shuffle_consensus,
        "runs": [
            {
                "replicate": r.replicate,
                "shuffle_seed": r.shuffle_seed,
                "val_score": _finite(r.val_score),
                "val_scorable": r.val_scorable,
                "consensus_count": r.consensus_count,
                "nonempty_consensus_count": r.nonempty_consensus_count,
                "empty_consensus_count": r.empty_consensus_count,
                "null_fraction": _finite(r.null_fraction),
            }
            for r in report.runs
        ],
    }


def _build_payload(
    cfg: CipherConfig,
    sol: CipherSolution,
    pins: dict[str, str],
    shuffle_report: ShuffleControlReport | None,
    *,
    include_full: bool,
) -> dict[str, object]:
    stat_n = sum(1 for s in sol.summaries if s.status == "stationary")
    cap_n = sum(1 for s in sol.summaries if s.status == "capped")
    uncert_n = sum(1 for s in sol.summaries if s.status == "uncertified")
    fail_n = len(sol.summaries) - stat_n - cap_n - uncert_n
    payload: dict[str, object] = {
        "device": sol.device,
        "effective_config": {
            "max_code_length": cfg.max_code_length,
            "max_unit_length": cfg.max_unit_length,
            "boundaries": cfg.boundaries,
            "lm_order": cfg.lm_order,
            "starts": cfg.starts,
            "max_updates": cfg.max_updates,
            "mode": normalize_fit_mode(cfg.mode, warn=False),
            "regularization": cfg.regularization,
            "zero_face_escape": cfg.zero_face_escape,
            "constrain_mean_length": sol.constrain_mean_length,
            "mean_length": sol.mean_length,
            "allow_nulls": cfg.allow_nulls,
            "null_prior": cfg.null_prior if cfg.allow_nulls else 0.0,
            "learn_null_fraction": cfg.learn_null_fraction and cfg.allow_nulls,
            "max_null_fraction": cfg.max_null_fraction if cfg.allow_nulls else 0.0,
            "homophonic_warmstart": cfg.homophonic_warmstart,
            "tolerance": cfg.tolerance,
            "lm_topology": cfg.lm_topology,
            "char_contexts": cfg.char_contexts,
            "boundary_marks": cfg.boundary_marks,
            "escape_mode": cfg.escape_mode,
            "ortho_fold": cfg.ortho_fold,
        },
        "inventory_hash": sol.inventory_hash,
        "val_bits_per_glyph": _finite(sol.val_bits_per_glyph),
        "val_atomic_floor_bpg": _finite(sol.val_atomic_floor_bpg),
        "mean_length": sol.mean_length,
        "null_fraction": _finite(sol.null_fraction),
        "best_start": sol.best_start,
        "val_scorable": sol.val_scorable,
        "val_reused_train": sol.val_reused_train,
        "val_score": _finite(sol.val_score),
        "train_objective": _finite(sol.train_objective),
        "hills": len(sol.hills),
        "start_counts": {
            "total": len(sol.summaries),
            "stationary": stat_n,
            "capped": cap_n,
            "uncertified": uncert_n,
            "failed": fail_n,
        },
        "best_start_diagnostics": _start_diagnostics(sol),
        "consensus_codes": pins,
        "consensus_rule": {
            "selection": "profiled_train_objective",
            "top_k": 10,
            "max_val_gap_nats": None,
            "support": "train_viterbi",
            "min_agree": 0.80,
            "min_posterior": 0.45,
            "min_count": 3,
            "allow_null": cfg.allow_nulls,
        },
        "shuffle_control": _shuffle_payload(shuffle_report),
        "wall_seconds": round(sol.wall_seconds, 3),
        "warnings": list(sol.warnings),
        "decoded_preview": sol.decoded_text[:200],
    }
    if include_full:
        payload["decoded_text"] = sol.decoded_text
        payload["spans"] = [
            [{"code": code, "reading": reading} for code, reading in path] for path in sol.paths
        ]
        payload["val_scores"] = (
            None if sol.val_scores is None else [_finite(v) for v in sol.val_scores]
        )
    return payload


def _config_from_args(args: argparse.Namespace) -> CipherConfig:
    return CipherConfig(
        max_code_length=int(args.max_code_length),
        max_unit_length=int(args.max_unit_length),
        boundaries=_as_boundary(str(args.boundaries)),
        lm_order=int(args.order),
        lm_max_states=int(args.max_states),
        plain_units_per_length=int(args.plain_units_per_length),
        starts=int(args.starts),
        max_updates=None if args.updates is None else int(args.updates),
        mode=_as_fit_mode(str(args.mode)),
        regularization=_as_regularization(str(args.regularization)),
        zero_face_escape=not bool(args.no_zero_face_escape),
        constrain_mean_length=not bool(args.no_length_constraint),
        mean_length=None if args.mean is None else float(args.mean),
        min_code_count=None if args.min_code_count is None else int(args.min_code_count),
        val_fraction=float(args.val_fraction),
        tolerance=float(args.tolerance),
        device=_as_device_choice(str(args.device)),
        wave_size=int(args.wave_size),
        seed=int(args.seed),
        homophonic_warmstart=bool(args.homophonic_warmstart),
        allow_nulls=bool(args.allow_nulls),
        null_prior=float(args.null_prior),
        learn_null_fraction=bool(args.learn_null_fraction),
        max_null_fraction=float(args.max_null_fraction),
        mean_length_policy=_as_mean_length_policy(str(args.mean_length_policy)),
        lm_topology=_as_lm_topology(str(args.lm_topology)),
        char_contexts=int(args.char_contexts),
        boundary_marks=_as_boundary_marks(str(args.boundary_marks)),
        escape_mode=_as_escape_mode(str(args.escape_mode)),
        ortho_fold=_as_ortho_fold(str(args.ortho_fold)),
    )


def _cmd_solve(args: argparse.Namespace) -> None:
    cipher_txt = Path(args.ciphertext).read_text(encoding="utf-8")
    ref_txt = Path(args.reference).read_text(encoding="utf-8")
    val_txt = None if args.validation is None else Path(args.validation).read_text(encoding="utf-8")
    eval_txt = (
        cipher_txt if args.evaluate is None else Path(args.evaluate).read_text(encoding="utf-8")
    )
    pinned = _parse_pinned_codes(args.pinned_codes)
    cfg = _config_from_args(args)
    sol = solve_cipher(
        cipher_txt,
        ref_txt,
        val_ciphertext=val_txt,
        eval_ciphertext=eval_txt,
        config=cfg,
        pinned_codes=pinned,
    )
    pins = consensus_code_pins(sol, allow_null=cfg.allow_nulls)
    shuffles = int(args.shuffle_controls)
    shuffle_report = (
        run_shuffle_controls(
            cipher_txt,
            ref_txt,
            real_solution=sol,
            num_shuffles=shuffles,
            val_ciphertext=val_txt,
            config=cfg,
            pinned_codes=pinned,
        )
        if shuffles > 0
        else None
    )
    if args.out is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(sol.decoded_text + "\n", encoding="utf-8")
    if args.out_json is not None:
        full_payload = _build_payload(cfg, sol, pins, shuffle_report, include_full=True)
        json_path = Path(args.out_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(full_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    summary = _build_payload(cfg, sol, pins, shuffle_report, include_full=False)
    print(json.dumps(summary, indent=2, allow_nan=False))


def _configure_solve_parser(p_s: argparse.ArgumentParser) -> None:
    p_s.add_argument("--ciphertext", type=Path, required=True, help="path to ciphertext file")
    p_s.add_argument("--reference", type=Path, required=True, help="path to reference prose file")
    p_s.add_argument("--validation", type=Path, default=None, help="optional validation ciphertext")
    p_s.add_argument("--evaluate", type=Path, default=None, help="optional evaluation ciphertext")
    p_s.add_argument("--out", type=Path, default=None, help="path to write decoded plaintext")
    p_s.add_argument("--out-json", type=Path, default=None, help="path to write JSON report")
    p_s.add_argument(
        "--max-code-length", type=int, default=8, help="max glyphs per cipher element (1..20)"
    )
    p_s.add_argument(
        "--max-unit-length", type=int, default=8, help="max letters per plaintext reading (1..20)"
    )
    p_s.add_argument(
        "--boundaries",
        choices=("hidden", "codes", "words"),
        default="hidden",
        help="ciphertext boundary mode (default: hidden)",
    )
    p_s.add_argument("--order", type=int, default=6, help="language model n-gram order (1..6)")
    p_s.add_argument("--max-states", type=int, default=1024, help="LM automaton state budget")
    p_s.add_argument(
        "--plain-units-per-length",
        type=int,
        default=2,
        help="multi-letter readings retained per length 2..max-unit-length",
    )
    p_s.add_argument("--starts", type=int, default=100, help="number of random starts")
    p_s.add_argument(
        "--updates",
        type=int,
        default=None,
        help="update cap per start (character model default 200)",
    )
    p_s.add_argument(
        "--mode",
        choices=("exact", "staged", "passages"),
        default="exact",
        help="optimization mode (default: exact)",
    )
    p_s.add_argument(
        "--regularization",
        choices=("pr1", "none"),
        default="pr1",
        help="occurrence consistency penalty (default: pr1)",
    )
    p_s.add_argument(
        "--mean-length-policy",
        choices=("fixed", "mdl"),
        default="fixed",
        help="length policy: fixed (default) or mdl (automatic paper length learning)",
    )
    p_s.add_argument(
        "--no-zero-face-escape",
        action="store_true",
        help="disable periodic Frank-Wolfe zero-face escape steps",
    )
    p_s.add_argument(
        "--no-length-constraint",
        action="store_true",
        help="disable mean-length constraint under fixed policy",
    )
    p_s.add_argument("--tolerance", type=float, default=1e-6, help="KKT stationarity tolerance")
    p_s.add_argument("--mean", type=float, default=None, help="explicit target mean code length")
    p_s.add_argument("--min-code-count", type=int, default=None, help="minimum multi-glyph count")
    p_s.add_argument(
        "--val-fraction", type=float, default=0.15, help="held-out validation fraction"
    )
    p_s.add_argument("--pinned-codes", type=str, default=None, help="optional pinned code map JSON")
    p_s.add_argument(
        "--homophonic-warmstart",
        action="store_true",
        help="inject optional sparse-EM/ICM warm start as start 0",
    )
    p_s.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="compute backend (default: auto)",
    )
    p_s.add_argument("--wave-size", type=int, default=100, help="target parallel starts per wave")
    p_s.add_argument("--seed", type=int, default=0, help="deterministic RNG seed")
    p_s.add_argument(
        "--allow-nulls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="enable context-preserving null readings (default: on)",
    )
    p_s.add_argument("--null-prior", type=float, default=0.05, help="initial null probability")
    p_s.add_argument(
        "--learn-null-fraction",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="learn per-start null fraction during fitting (default: on)",
    )
    p_s.add_argument(
        "--max-null-fraction",
        type=float,
        default=0.5,
        help="maximum learned null fraction in (0, 0.5] (default: 0.5)",
    )
    p_s.add_argument(
        "--shuffle-controls",
        type=int,
        default=0,
        help="optional equal-budget shuffled-ciphertext controls to run alongside the real fit",
    )
    p_s.add_argument(
        "--lm-topology",
        choices=("unit", "char_trie"),
        default="unit",
        help="language model topology: locked v1 unit (default) or v2 char_trie",
    )
    p_s.add_argument(
        "--char-contexts",
        type=int,
        default=DEFAULT_CHAR_CONTEXTS,
        help="character context budget C for lm-topology=char_trie (default: 512)",
    )
    p_s.add_argument(
        "--boundary-marks",
        choices=("off", "optional"),
        default="optional",
        help="optional word-boundary mark mode for char_trie (default: optional)",
    )
    p_s.add_argument(
        "--escape-mode",
        choices=("off", "on"),
        default="on",
        help="atomic width-1 escape channel for char_trie (default: on)",
    )
    p_s.add_argument(
        "--ortho-fold",
        choices=("none", "latin_uv_ij"),
        default="none",
        help="orthographic folding mode for char_trie (default: none)",
    )


def main(argv: list[str] | None = None, *, prog: str = "python -m cipher_methods.fast_gpu") -> int:
    """Parse arguments and run the solve or qualify subcommand.

    Examples:
        >>> callable(main)
        True
    """
    parser = argparse.ArgumentParser(prog=prog)
    sub = parser.add_subparsers(dest="command", required=True)
    p_s = sub.add_parser(
        "solve",
        help="Solve a spaced or unspaced variable-length homophonic cipher (widths 1..20)",
    )
    _configure_solve_parser(p_s)

    p_q = sub.add_parser(
        "qualify",
        help="Verify independent exact FP64 parity for order-6 n-gram, PR1, KKT, and Viterbi",
    )
    p_q.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_q.add_argument("--starts", type=int, default=4)

    ns = parser.parse_args(argv)
    try:
        if ns.command == "solve":
            _cmd_solve(ns)
            return 0
        return _cmd_qualify(ns)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"{prog}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
