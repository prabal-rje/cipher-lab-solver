"""Reference GPU workers of the earlier paper runs, kept for the parity test.

``run_edge`` is the Joint EM and Segment before Joint EM worker; ``run_plain`` is the
Plain EM branch of the French worker. The fitting and decoding statements are the
original ones. Only the request parsing, the progress printer and the error capture are
gone, and the imports point at the moved lattice modules.
"""

from __future__ import annotations

from collections import Counter
from typing import Literal

import numpy as np
from attrs import frozen
from numpy.typing import NDArray

from benchmarks.paper_suite.solvers.lattice import visible
from benchmarks.paper_suite.solvers.lattice.alphabet import Alphabet
from benchmarks.paper_suite.solvers.lattice.readout import Readout
from cipher_methods.fast_gpu.char_trie import (
    CompiledReadingOperator,
    build_char_trie_lm,
    build_v2_reading_inventory,
    compile_reading_operator,
)
from cipher_methods.fast_gpu.hills import profiled_training_lower_bound
from cipher_methods.fast_gpu.wall2_cohort import Wall2CohortConfig, analyze_wall2_hills
from cipher_methods.fast_gpu.wall2_model import Wall2Params, Wall2Run, prepare_wall2_viterbi

__all__ = ["Reference", "render", "run_edge", "run_plain"]

type Lines = tuple[str, ...]


@frozen
class Reference:
    """The fields of a reference output that the parity test compares."""

    selected_start: int
    best_lower_bound: float | None
    best_objective: float
    frozen_key: dict[str, dict[str, str | None]]
    train_code_counts: dict[str, int]
    num_units: int
    num_codes: int
    train_pred_passages: tuple[str, ...]
    eval_pred_passages: tuple[str, ...]
    eval_viterbi_passages: tuple[str, ...]


def _initial_theta(
    alphabet: Alphabet, units: int, seed: int, index: int, total_starts: int
) -> NDArray[np.float64]:
    widths = np.array([len(code) for code in alphabet.codes], dtype=np.int64)
    rng = np.random.default_rng(np.random.SeedSequence((seed, 1, index)))
    theta = rng.gamma(1.0, 1.0, size=(len(widths), units))
    if alphabet.fixed or index % 4 < 2:
        return theta / theta.sum(axis=0)
    n_blocks = max(1, (total_starts + 3) // 4)
    slope = -0.5 + 5.0 * (index // 4) / float(max(1, n_blocks - 1))
    present = np.unique(widths)
    masses = np.exp(-slope * (present - 1))
    for width, mass in zip(present, masses / masses.sum(), strict=True):
        rows = widths == width
        theta[rows] = (theta[rows] / theta[rows].sum(axis=0)) * mass
    return theta


def _initial_theta_plain(n_codes: int, n_units: int, seed: int, index: int) -> NDArray[np.float64]:
    rng = np.random.default_rng(np.random.SeedSequence((seed, 1, index)))
    theta = rng.gamma(1.0, 1.0, size=(n_codes, n_units))
    return theta / theta.sum(axis=0)


def _decode_paths(
    op: CompiledReadingOperator,
    params: Wall2Params,
    codes: tuple[str, ...],
    lines: Lines,
    runs: tuple[Wall2Run, ...],
    fixed: bool,
) -> tuple[visible.Passage, ...]:
    mode: Literal["on", "off"] = "off" if fixed else "on"
    plan = prepare_wall2_viterbi(op, params, escape_mode=mode)
    readout = Readout.prepare(plan)
    out: list[visible.Passage] = []
    for line, run in zip(lines, runs, strict=True):
        tokens = line.split() if fixed else line
        out.append(visible.contextual(readout.path(run), tokens, codes, op.units))
    return tuple(out)


def render(path: visible.Passage) -> str:
    """Render a decoded passage: letters, and one replacement mark per unread glyph."""
    parts: list[str] = []
    for ev in path:
        if ev.reading.role == "letter" and ev.reading.text:
            parts.append(ev.reading.text)
        elif ev.reading.role in ("skip", "unread", "failure"):
            parts.append("�")
    return "".join(parts)


def _operator(
    works: tuple[Lines, ...], max_unit_length: int, order: int, allow_nulls: bool
) -> CompiledReadingOperator:
    words = tuple(w for b in works for w in b)
    units = build_v2_reading_inventory(
        words,
        max_unit_length=max_unit_length,
        top_width2=150,
        top_width3=150,
        top_width4_plus=150,
    )
    lm = build_char_trie_lm(
        words,
        work_word_lists=works,
        order=order,
        max_contexts=512,
        all_histories=True,
        smoothing="fixed",
    )
    op = compile_reading_operator(lm, units, allow_nulls=allow_nulls, compact_products=True)
    rows = op.lm.char_trans.sum(axis=(0, 2))
    if float(np.max(np.abs(rows - 1.0))) > 1e-13:
        raise ArithmeticError("Non-stochastic character model")
    return op


def run_edge(
    *,
    fixed: bool,
    train_passages: Lines,
    val_passages: Lines,
    eval_passages: Lines,
    works: tuple[Lines, ...],
    starts: int,
    updates: int,
    seed: int,
    order: int = 3,
) -> Reference:
    """Run the Joint EM and Segment before Joint EM reference on CPU."""
    alphabet = Alphabet.build(train_passages, fixed=fixed)
    op = _operator(works, 4, order, True)
    tr_lat = alphabet.prepare(train_passages)
    val_lat = alphabet.prepare(val_passages, reserved=fixed) if val_passages else None
    cfg = Wall2CohortConfig(
        starts=starts,
        max_updates=updates,
        seed=seed,
        wave_size=starts,
        escape_mode="off" if fixed else "on",
        max_escape=0.05,
        warmup_updates=25,
        s_warmup=0.02,
        null_prior=0.05,
        max_null_fraction=0.5,
        learn_null_fraction=True,
        pr1_inner_steps=1,
        fixed_sweeps=True,
        price_constructed_only=True,
        mdl_length_scale=0.0 if fixed else 1.0,
    )
    initial = tuple(
        Wall2Params(
            theta=_initial_theta(alphabet, op.num_units, seed, i, starts),
            unit_weights=np.where(op.is_multi_unit, 0.5, 1.0),
            p_mark=0.5 * (i % 2),
            rho_null_mid=0.05,
            rho_null_space=0.05,
            rho_escape=0.0 if fixed else 0.02,
        )
        for i in range(starts)
    )
    smooth = 1e-6 if fixed else 0.0
    result = analyze_wall2_hills(
        op,
        tr_lat.runs,
        tr_lat.occurrences,
        tr_lat.ids,
        alphabet.codes,
        train_passages,
        cfg,
        val_runs=val_lat.runs if val_lat is not None else None,
        val_occurrences=val_lat.occurrences if val_lat is not None else 0,
        val_passages=val_passages if val_lat is not None else None,
        escape_model=alphabet.escape,
        device="cpu",
        init_params_override=initial,
        reserved_oov_prob=smooth,
        val_smoothing=smooth,
    )
    analysis = result.analysis
    best_idx = analysis.best_start
    if best_idx is None:
        raise ArithmeticError("No eligible best_start")
    best_params = result.all_params[best_idx]
    train_paths = _decode_paths(op, best_params, alphabet.codes, train_passages, tr_lat.runs, fixed)
    frozen_key = visible.freeze(train_paths)
    key_dict = dict(frozen_key)
    counts: Counter[str] = Counter()
    for p in train_paths:
        for ev in p:
            if ev.reading.text is not None:
                counts[ev.code] += 1
    train_frozen_paths = (
        tuple(visible.fixed(p.split(), key_dict) for p in train_passages)
        if fixed
        else tuple(visible.relabel(p, key_dict) for p in train_paths)
    )
    eval_ctx: tuple[visible.Passage, ...] = ()
    if fixed:
        eval_paths = tuple(visible.fixed(p.split(), key_dict) for p in eval_passages)
    else:
        eval_lat = alphabet.prepare(eval_passages)
        eval_ctx = _decode_paths(
            op, best_params, alphabet.codes, eval_passages, eval_lat.runs, False
        )
        eval_paths = tuple(visible.relabel(p, key_dict) for p in eval_ctx)
    summary = analysis.summaries[best_idx]
    return Reference(
        selected_start=best_idx,
        best_lower_bound=profiled_training_lower_bound(summary, analysis.train_glyphs),
        best_objective=float(summary.objective),
        frozen_key={c: {"text": r.text, "role": r.role} for c, r in frozen_key},
        train_code_counts=dict(sorted(counts.items())),
        num_units=op.num_units,
        num_codes=len(alphabet.codes),
        train_pred_passages=tuple(render(p) for p in train_frozen_paths),
        eval_pred_passages=tuple(render(p) for p in eval_paths),
        eval_viterbi_passages=tuple(render(p) for p in eval_ctx),
    )


def run_plain(
    *,
    train_passages: Lines,
    works: tuple[Lines, ...],
    starts: int,
    updates: int,
    seed: int,
    max_unit_length: int = 4,
    order: int = 3,
) -> Reference:
    """Run the Plain EM reference (fixed cut, no consistency penalty, no nulls) on CPU."""
    alphabet = Alphabet.build(train_passages, fixed=True)
    op = _operator(works, max_unit_length, order, False)
    tr_lat = alphabet.prepare(train_passages)
    cfg = Wall2CohortConfig(
        starts=starts,
        max_updates=updates,
        seed=seed,
        wave_size=starts,
        regularization="none",
        pr1_inner_steps=0,
        escape_mode="off",
        max_escape=0.0,
        warmup_updates=0,
        s_warmup=0.0,
        null_prior=0.0,
        max_null_fraction=0.0,
        learn_null_fraction=False,
        fixed_sweeps=True,
        price_constructed_only=True,
        mdl_length_scale=0.0,
    )
    initial = tuple(
        Wall2Params(
            theta=_initial_theta_plain(len(alphabet.codes), op.num_units, seed, i),
            unit_weights=np.where(op.is_multi_unit, 0.5, 1.0)
            if max_unit_length > 1
            else np.ones(op.num_units, dtype=np.float64),
            p_mark=0.0,
            rho_null_mid=0.0,
            rho_null_space=0.0,
            rho_escape=0.0,
        )
        for i in range(starts)
    )
    result = analyze_wall2_hills(
        op,
        tr_lat.runs,
        tr_lat.occurrences,
        tr_lat.ids,
        alphabet.codes,
        train_passages,
        cfg,
        val_runs=None,
        escape_model=alphabet.escape,
        device="cpu",
        init_params_override=initial,
        reserved_oov_prob=1e-6,
        val_smoothing=1e-6,
    )
    analysis = result.analysis
    best_idx = analysis.best_start
    if best_idx is None:
        raise ArithmeticError("No eligible best_start")
    best_params = result.all_params[best_idx]
    train_paths = _decode_paths(op, best_params, alphabet.codes, train_passages, tr_lat.runs, True)
    frozen_key = visible.freeze(train_paths)
    counts: Counter[str] = Counter()
    for p in train_paths:
        for ev in p:
            if ev.reading.text is not None:
                counts[ev.code] += 1
    summary = analysis.summaries[best_idx]
    key_dict = dict(frozen_key)
    return Reference(
        selected_start=best_idx,
        best_lower_bound=None,
        best_objective=float(summary.objective),
        frozen_key={c: {"text": r.text, "role": r.role} for c, r in frozen_key},
        train_code_counts=dict(sorted(counts.items())),
        num_units=op.num_units,
        num_codes=len(alphabet.codes),
        train_pred_passages=tuple(
            render(visible.fixed(p.split(), key_dict)) for p in train_passages
        ),
        eval_pred_passages=(),
        eval_viterbi_passages=(),
    )
