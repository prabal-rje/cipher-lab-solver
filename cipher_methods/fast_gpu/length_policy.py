"""Learnable target mean cipher-element length policies for unspaced substitution ciphers.

Implements the four candidate mechanisms from the coalesced design alongside diagnostic
helpers without breaking fixed-``mean_length`` fitting:
1. ``mdl_pr1`` / ``mdl_pr1_self_info``: direct in-EM learning with Shannon MDL per-code PR1
   budgets ``sigma(e) = log|U| + |e| * H_1(Sigma)`` (or empirical self-information),
   ``constrain_mean_length=False`` (zero Newton probes), and within-width stratified starts.
2. ``explore_commit_psi``: training-only van der Corput log-spaced exploration cohort scored
   by two-part MDL ``Psi_b = F_b - penalty * sum_(e,u) |e| * max_o q_(b,o)(u)``, committing
   to ``L_hat`` and running the full unchanged fixed-``L`` solver.
3. ``adaptive_predictive``: training-only 75/25 inner split ``F -> H`` (zero outer
   ``val_ciphertext`` leakage) with paired pilot cohort across 4 feasible log-spaced ``L_j``,
   one 2-point concave-quadratic / bracket refinement, then full fresh cohort on ``F U H``.
4. ``static_stratified_r``: single-wave per-start ``L_b`` stratified uniformly in piece rate
   ``r_b = 1 / L_b`` across feasible ``[L_lo, L_hi]``, selected by held-out validation.

File map:
- Types & records: ``LengthPolicyName``, ``LengthSearchTrace``, ``LengthPolicyResult``.
- Pure geometry & scoring helpers: ``van_der_corput``, ``stratified_lengths``,
  ``codebook_spelling_cost``, ``propose_refinement_lengths``, ``inner_train_split``.
- High-level policy runner: ``solve_with_length_policy``.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from time import perf_counter
from types import MappingProxyType
from typing import Literal

import numpy as np
import torch
from attrs import define, field
from attrs import evolve as replace
from torch import Tensor

from .engine import Device, FastPrepared, RunData, e_step, prepare_ngram
from .hills import (
    HillAnalysis,
    analyze_hills,
    build_mdl_code_sigma,
    build_width_aware_code_floor,
    generate_starts,
    generate_width_stratified_starts,
    score_validation,
)
from .ngram import BoundaryMode, NgramLM
from .optimizer import CohortResult, FastFitConfig, fit_cohort
from .sdk import (
    RESERVED_OOV_PROB,
    CipherConfig,
    CipherSolution,
    _apply_pin_mask_starts,  # pyright: ignore[reportPrivateUsage]
    _build_pin_mask,  # pyright: ignore[reportPrivateUsage]
    _cached_ngram_lm,  # pyright: ignore[reportPrivateUsage]
    _collect_codes,  # pyright: ignore[reportPrivateUsage]
    _count_spaced_oov,  # pyright: ignore[reportPrivateUsage]
    _decode_for_solution,  # pyright: ignore[reportPrivateUsage]
    _lattice_piece_bounds,  # pyright: ignore[reportPrivateUsage]
    _normalize_pinned_codes,  # pyright: ignore[reportPrivateUsage]
    _resolve_device,  # pyright: ignore[reportPrivateUsage]
    _resolve_min_count,  # pyright: ignore[reportPrivateUsage]
    _resolve_splits,  # pyright: ignore[reportPrivateUsage]
    _select_best_start,  # pyright: ignore[reportPrivateUsage]
    _train_consensus_stats,  # pyright: ignore[reportPrivateUsage]
    _validate_config,  # pyright: ignore[reportPrivateUsage]
    _warn_analysis_status,  # pyright: ignore[reportPrivateUsage]
    build_runs,
    final_key,
    read_with_key,
)

type LengthPolicyName = Literal[
    "mdl_pr1",
    "mdl_pr1_excess",
    "mdl_pr1_polish",
    "mdl_pr1_self_info",
    "explore_commit_psi_h1",
    "explore_commit_psi_logA",
    "adaptive_predictive",
    "adaptive_predictive_wfloor",
    "static_stratified_r",
    "static_stratified_r_wfloor",
]

_F64 = torch.float64


# === Types and records ===


@define(frozen=True, slots=True)
class LengthSearchTrace:
    """Training-only diagnostic trace recorded while inferring target mean length ``L``."""

    policy: LengthPolicyName
    feasible_lo: float
    feasible_hi: float
    selected_mean_length: float
    pilot_wall_seconds: float
    pilot_candidates: tuple[tuple[float, float], ...] = ()
    extra: Mapping[str, float | int | str] = field(factory=lambda: MappingProxyType({}))


@define(frozen=True, slots=True)
class LengthPolicyResult:
    """Returned solution paired with its length-search trace and multi-floor val diagnostics."""

    solution: CipherSolution
    trace: LengthSearchTrace
    val_scores_by_floor: Mapping[str, tuple[float, ...]]


# === Pure geometry and scoring helpers ===


def van_der_corput(n: int) -> tuple[float, ...]:
    """Return ``n`` low-discrepancy van der Corput values strictly inside ``(0, 1)``.

    Examples:
        >>> [round(v, 4) for v in van_der_corput(4)]
        [0.5, 0.25, 0.75, 0.125]
    """
    if n < 1:
        raise ValueError("n must be positive")
    out: list[float] = []
    for k in range(1, n + 1):
        val = 0.0
        denom = 1.0
        rem = k
        while rem > 0:
            denom *= 2.0
            if rem & 1:
                val += 1.0 / denom
            rem >>= 1
        out.append(val)
    return tuple(out)


def stratified_lengths(
    lo_mean: float,
    hi_mean: float,
    count: int,
    *,
    space: Literal["log", "rate"] = "log",
    low_discrepancy: bool = True,
) -> Tensor:
    """Generate ``count`` interior feasible target lengths on ``[lo_mean, hi_mean]``.

    Args:
        lo_mean: Lower feasible mean code length.
        hi_mean: Upper feasible mean code length.
        count: Number of target lengths ``B``.
        space: ``"log"`` (Jeffreys log-uniform) or ``"rate"`` (uniform piece rate ``1/L``).
        low_discrepancy: Use van der Corput ordering so every prefix covers the interval evenly.

    Examples:
        >>> ls = stratified_lengths(1.0, 4.0, 4, space="log")
        >>> ls.shape, float(ls.min()) >= 1.0 and float(ls.max()) <= 4.0
        (torch.Size([4]), True)
    """
    if count < 1:
        raise ValueError("count must be positive")
    if hi_mean <= lo_mean + 1e-9:
        return torch.full((count,), float(lo_mean), dtype=_F64)
    # Trim tiny margin off lattice extremes so Newton lambda remains interior and finite.
    span = hi_mean - lo_mean
    lo_in = lo_mean + 0.01 * span
    hi_in = hi_mean - 0.01 * span
    if hi_in <= lo_in:
        lo_in, hi_in = lo_mean, hi_mean
    if count == 1:
        u = np.array([0.5], dtype=np.float64)
    elif low_discrepancy:
        u = np.asarray(van_der_corput(count), dtype=np.float64)
    else:
        u = np.linspace(0.0, 1.0, count, dtype=np.float64)
    if space == "log":
        vals = lo_in * ((hi_in / lo_in) ** u)
    else:
        r_hi = 1.0 / lo_in
        r_lo = 1.0 / hi_in
        vals = 1.0 / (r_lo + u * (r_hi - r_lo))
    return torch.tensor(vals, dtype=_F64)


def _occ_to_code_index(prep: FastPrepared) -> Tensor:
    counts = prep.arrays.code_offsets[1:] - prep.arrays.code_offsets[:-1]
    cid_by_pos = torch.repeat_interleave(
        torch.arange(prep.codes, dtype=torch.int64, device=prep.device), counts
    )
    occ_to_code = torch.empty(prep.occurrences, dtype=torch.int64, device=prep.device)
    occ_to_code[prep.arrays.code_occurrences] = cid_by_pos
    return occ_to_code


@torch.no_grad()
def codebook_spelling_cost(
    prep: FastPrepared,
    posterior: Tensor,
    code_lengths: Sequence[int],
    *,
    per_glyph_nats: float,
) -> Tensor:
    """Compute two-part codebook spelling cost ``per_glyph_nats * sum_(e,u) |e| max_o q_o(u)``.

    Args:
        prep: Prepared device factors and occurrence tables.
        posterior: Occurrence posteriors shaped ``(B, O, U)`` on ``prep.device``.
        code_lengths: Positive glyph length of each code ``0..S-1``.
        per_glyph_nats: Cost per cipher glyph in nats (e.g. ``H_1(Sigma)`` or ``log(A)``).

    Returns:
        Per-start spelling cost tensor shaped ``(B,)`` on ``prep.device``.
    """
    if len(code_lengths) != prep.codes:
        raise ValueError(f"Expected {prep.codes} code lengths, got {len(code_lengths)}")
    batch = posterior.shape[0]
    occ_to_code = _occ_to_code_index(prep)
    idx = occ_to_code.view(1, prep.occurrences, 1).expand(batch, prep.occurrences, prep.units)
    max_q = torch.zeros((batch, prep.codes, prep.units), dtype=_F64, device=prep.device)
    max_q.scatter_reduce_(1, idx, posterior, reduce="amax", include_self=True)
    w = torch.tensor(code_lengths, dtype=_F64, device=prep.device).view(1, prep.codes, 1)
    return float(per_glyph_nats) * (max_q * w).sum(dim=(1, 2))


def glyph_entropy_and_alpha(train_passages: Sequence[str]) -> tuple[float, int]:
    """Return ``(empirical_unigram_entropy_nats, alphabet_size)`` from training passages only.

    Examples:
        >>> entropy, alphabet = glyph_entropy_and_alpha(["01 01"])
        >>> round(entropy, 5), alphabet
        (0.69315, 2)
    """
    counts = Counter(ch for p in train_passages for ch in p if not ch.isspace())
    total = float(sum(counts.values()))
    if total <= 0.0:
        return 0.0, 1
    probs = [float(c) / total for c in counts.values()]
    h1 = -sum(p * math.log(p) for p in probs if p > 0.0)
    return h1, len(counts)


def inner_train_split(
    train_passages: list[str], boundaries: BoundaryMode, holdout_frac: float = 0.25
) -> tuple[list[str], list[str]]:
    """Carve a deterministic training-only ``(fit_F, holdout_H)`` split with zero val leakage.

    Examples:
        >>> inner_train_split(["01581093"], "hidden")
        (['015810'], ['93'])
    """
    if len(train_passages) >= 2:
        n_h = max(1, min(len(train_passages) - 1, round(len(train_passages) * holdout_frac)))
        return train_passages[:-n_h], train_passages[-n_h:]
    one = train_passages[0]
    if boundaries == "hidden":
        cut = max(1, min(len(one) - 1, int(len(one) * (1.0 - holdout_frac))))
        return [one[:cut]], [one[cut:]]
    toks = one.split()
    cut = max(1, min(len(toks) - 1, int(len(toks) * (1.0 - holdout_frac))))
    return [" ".join(toks[:cut])], [" ".join(toks[cut:])]


def _concave_log_vertex(
    p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float]
) -> float | None:
    x0, y0 = math.log(p0[0]), p0[1]
    x1, y1 = math.log(p1[0]), p1[1]
    x2, y2 = math.log(p2[0]), p2[1]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    if abs(denom) <= 1e-12:
        return None
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
    if a >= -1e-12:
        return None
    xv = -b / (2.0 * a)
    return math.exp(xv) if x0 < xv < x2 else None


def _raw_refinement_candidates(
    pairs: list[tuple[float, float]], lo_mean: float, hi_mean: float
) -> list[float]:
    best_idx = max(range(len(pairs)), key=lambda i: pairs[i][1])
    if 0 < best_idx < len(pairs) - 1:
        vtx = _concave_log_vertex(pairs[best_idx - 1], pairs[best_idx], pairs[best_idx + 1])
        cands = [] if vtx is None else [vtx]
        cands.append(math.sqrt(pairs[best_idx - 1][0] * pairs[best_idx][0]))
        cands.append(math.sqrt(pairs[best_idx][0] * pairs[best_idx + 1][0]))
        return cands
    if best_idx == 0:
        cands = [math.sqrt(pairs[0][0] * pairs[1][0])]
        if pairs[0][0] > lo_mean * 1.03:
            cands.append(math.sqrt(lo_mean * pairs[0][0]))
        return cands
    cands = [math.sqrt(pairs[-2][0] * pairs[-1][0])]
    if pairs[-1][0] < hi_mean * 0.97:
        cands.append(math.sqrt(pairs[-1][0] * hi_mean))
    return cands


def propose_refinement_lengths(
    grid_l: Sequence[float],
    grid_scores: Sequence[float],
    lo_mean: float,
    hi_mean: float,
) -> tuple[float, ...]:
    """Propose up to 2 continuous refinement targets via concave quadratic vertex + midpoint.

    Examples:
        >>> propose_refinement_lengths([1.5], [0.8], 1.0, 2.0)
        ()
    """
    pairs = sorted(
        [
            (float(lv), float(sc))
            for lv, sc in zip(grid_l, grid_scores, strict=True)
            if math.isfinite(sc)
        ],
        key=lambda x: x[0],
    )
    if len(pairs) < 2:
        return ()
    clean: list[float] = []
    existing = [p[0] for p in pairs]
    for cand in _raw_refinement_candidates(pairs, lo_mean, hi_mean):
        clamped = max(lo_mean * 1.005, min(cand, hi_mean * 0.995))
        if all(abs(clamped - ex) > 0.03 * max(1.0, ex) for ex in (*existing, *clean)):
            clean.append(round(clamped, 4))
        if len(clean) >= 2:
            break
    return tuple(clean)


# === Shared preparation and solution packaging ===


@define(frozen=True, slots=True)
class _PreparedSolveInputs:
    cfg: CipherConfig
    dev: Device
    warn_log: list[str]
    train_p: list[str]
    val_p: list[str]
    eval_p: list[str]
    reused_val: bool
    min_cnt: int
    codes: tuple[str, ...]
    code_ids: dict[str, int]
    fit_model: NgramLM
    pinned: dict[str, str]
    pin_mask: Tensor | None
    train_runs: list[RunData]
    val_runs: list[RunData]
    lo_mean: float
    hi_mean: float
    fixed_count: bool
    use_reserved: bool
    val_oov_n: int
    val_oov_types_n: int
    eval_oov_n: int
    eval_oov_types_n: int
    all_val_oov: bool


def _prepare_inputs(
    ciphertext: str | Sequence[str],
    reference_text: str | Sequence[str],
    *,
    val_ciphertext: str | Sequence[str] | None,
    eval_ciphertext: str | Sequence[str] | None,
    config: CipherConfig,
    pinned_codes: Mapping[str, str] | None,
) -> _PreparedSolveInputs:
    warn_log: list[str] = []
    _validate_config(config, warn_log)
    pinned = _normalize_pinned_codes(pinned_codes, config)
    dev = _resolve_device(config.device, warn_log)
    train_p, val_p, eval_p, reused_val = _resolve_splits(
        ciphertext, val_ciphertext, eval_ciphertext, config, warn_log
    )
    min_cnt = _resolve_min_count(config, warn_log)
    codes, code_ids = _collect_codes(train_p, config.max_code_length, config.boundaries, min_cnt)
    _, fit_model = _cached_ngram_lm(reference_text, config)
    pin_mask = _build_pin_mask(pinned, codes, fit_model.units, code_ids)
    use_reserved = config.boundaries == "codes" and config.code_oov_policy == "reserved"
    val_oov_n, val_oov_types_n, val_tok_n = (
        _count_spaced_oov(val_p, code_ids) if config.boundaries == "codes" else (0, 0, 0)
    )
    eval_oov_n, eval_oov_types_n, _ = (
        _count_spaced_oov(eval_p, code_ids) if config.boundaries == "codes" else (0, 0, 0)
    )
    all_val_oov = use_reserved and val_tok_n > 0 and val_oov_n == val_tok_n
    train_runs = build_runs(
        train_p, code_ids, max_code_length=config.max_code_length, boundaries=config.boundaries
    )
    val_runs = build_runs(
        val_p,
        code_ids,
        max_code_length=config.max_code_length,
        boundaries=config.boundaries,
        unknown_code_id=len(codes) if use_reserved else None,
    )
    total, min_pcs, max_pcs = _lattice_piece_bounds(train_runs)
    lo_mean = float(total) / float(max(1, max_pcs))
    hi_mean = float(total) / float(max(1, min_pcs))
    return _PreparedSolveInputs(
        cfg=config,
        dev=dev,
        warn_log=warn_log,
        train_p=train_p,
        val_p=val_p,
        eval_p=eval_p,
        reused_val=reused_val,
        min_cnt=min_cnt,
        codes=codes,
        code_ids=code_ids,
        fit_model=fit_model,
        pinned=pinned,
        pin_mask=pin_mask,
        train_runs=train_runs,
        val_runs=val_runs,
        lo_mean=lo_mean,
        hi_mean=hi_mean,
        fixed_count=(min_pcs == max_pcs),
        use_reserved=use_reserved,
        val_oov_n=val_oov_n,
        val_oov_types_n=val_oov_types_n,
        eval_oov_n=eval_oov_n,
        eval_oov_types_n=eval_oov_types_n,
        all_val_oov=all_val_oov,
    )


def _score_all_val_floors(
    inp: _PreparedSolveInputs, analysis: HillAnalysis
) -> dict[str, tuple[float, ...]]:
    _, n_alpha = glyph_entropy_and_alpha(inp.train_p)
    w_floor = build_width_aware_code_floor(inp.codes, n_alpha)
    null_vec = (
        torch.tensor([s.null_fraction for s in analysis.summaries], dtype=_F64)
        if inp.cfg.allow_nulls
        else None
    )
    out: dict[str, tuple[float, ...]] = {}
    specs: tuple[tuple[str, float, Tensor | None], ...] = (
        ("flat_0", 0.0, None),
        ("flat_1e-6", 1e-6, None),
        ("flat_1e-4", 1e-4, None),
        ("flat_1e-3", 1e-3, None),
        ("wfloor_1e-3", 1e-3, w_floor),
        ("wfloor_1e-4", 1e-4, w_floor),
    )
    for label, eps, cf in specs:
        sc = score_validation(
            inp.fit_model,
            inp.val_runs,
            len(inp.codes),
            analysis.theta,
            device=inp.dev,
            wave_size=inp.cfg.wave_size,
            smoothing=eps,
            pin_mask=inp.pin_mask,
            null_prob=null_vec,
            reserved_oov_prob=RESERVED_OOV_PROB if inp.use_reserved else 0.0,
            code_floor=cf,
        )
        out[label] = tuple(float(sc[k].item()) for k in range(sc.numel()))
    return out


def _package_solution(
    inp: _PreparedSolveInputs,
    analysis: HillAnalysis,
    *,
    effective_mean_len: float,
    effective_constrain: bool,
    t_total: float,
    decode_train: bool,
    eval_supplied: bool,
    override_val_scores: tuple[float, ...] | None = None,
) -> CipherSolution:
    if override_val_scores is not None:
        # Preserve training-objective selection while attaching alternative validation floor scores.
        analysis = replace(analysis, val_scores=override_val_scores)
    if not analysis.hills:
        raise RuntimeError("All optimization starts failed to produce a valid key")
    _warn_analysis_status(analysis, inp.cfg, inp.warn_log)
    best_i, val_sc, val_scorable, sel_info = _select_best_start(
        analysis, inp.warn_log, all_val_oov=inp.all_val_oov
    )
    best_theta = analysis.theta[best_i]
    best_null = float(analysis.summaries[best_i].null_fraction)
    dec_null = best_null if inp.fit_model.null_prior > 0.0 else None
    pm_np = None if inp.pin_mask is None else inp.pin_mask.numpy()
    best_th_np = best_theta.numpy()
    raw_val_paths = _decode_for_solution(
        inp.fit_model,
        inp.val_p,
        inp.code_ids,
        best_th_np,
        cfg=inp.cfg,
        pm_np=pm_np,
        dec_null_prob=dec_null,
        use_reserved=inp.use_reserved,
        device=inp.dev,
    )
    raw_paths = (
        raw_val_paths
        if not eval_supplied
        else _decode_for_solution(
            inp.fit_model,
            inp.eval_p,
            inp.code_ids,
            best_th_np,
            cfg=inp.cfg,
            pm_np=pm_np,
            dec_null_prob=dec_null,
            use_reserved=inp.use_reserved,
            device=inp.dev,
        )
    )
    raw_train_paths = _decode_for_solution(
        inp.fit_model,
        inp.train_p,
        inp.code_ids,
        best_th_np,
        cfg=inp.cfg,
        pm_np=pm_np,
        dec_null_prob=dec_null,
        use_reserved=inp.use_reserved,
        device=inp.dev,
    )
    tr_counts, tr_prior = _train_consensus_stats(raw_train_paths, inp.codes, inp.fit_model.units)
    key = final_key(raw_train_paths, inp.pinned)
    paths = read_with_key(raw_paths, key)
    dec_runs = tuple("".join(r for _, r in path) for path in paths)
    sep = "" if inp.cfg.boundaries == "hidden" else "\n"
    return CipherSolution(
        decoded_text=sep.join(dec_runs),
        decoded_runs=dec_runs,
        paths=paths,
        key=tuple(key.items()),
        best_start=best_i,
        val_score=val_sc,
        train_objective=float(analysis.summaries[best_i].objective),
        hills=analysis.hills,
        summaries=analysis.summaries,
        theta=best_theta,
        all_theta=analysis.theta,
        codes=inp.codes,
        units=inp.fit_model.units,
        device=inp.dev,
        mean_length=effective_mean_len,
        wall_seconds=perf_counter() - t_total,
        warnings=tuple(inp.warn_log),
        val_paths=read_with_key(raw_val_paths, key),
        val_scores=analysis.val_scores,
        val_scorable=val_scorable,
        val_reused_train=inp.reused_val,
        constrain_mean_length=effective_constrain,
        null_fraction=best_null,
        fit_wall_seconds=analysis.wall_seconds,
        train_paths=read_with_key(raw_train_paths, key) if decode_train else (),
        val_oov_tokens=inp.val_oov_n,
        eval_oov_tokens=inp.eval_oov_n,
        val_oov_types=inp.val_oov_types_n,
        eval_oov_types=inp.eval_oov_types_n,
        selection_informative=sel_info,
        max_code_length=inp.cfg.max_code_length,
        max_unit_length=inp.cfg.max_unit_length,
        train_code_counts=tr_counts,
        train_unit_prior=tr_prior,
        training_order_resolved=analysis.training_order_resolved,
        train_glyphs=analysis.train_glyphs,
    )


# === Individual policy runners ===


def _make_fit_cfg(
    cfg: CipherConfig, *, mean_length: float, constrain: bool, max_updates: int | None
) -> FastFitConfig:
    return FastFitConfig(
        mean_length=mean_length,
        max_updates=max_updates,
        mode="exact" if cfg.mode == "staged" else cfg.mode,
        regularization=cfg.regularization,
        tolerance=cfg.tolerance,
        zero_face_escape=cfg.zero_face_escape,
        constrain_mean_length=constrain,
        seed=cfg.seed,
        learn_null_fraction=cfg.learn_null_fraction and cfg.allow_nulls,
        max_null_fraction=cfg.max_null_fraction,
    )


def mix_polish_starts(
    theta_stage1: Tensor,
    theta_init: Tensor,
    *,
    mix_eps: float = 1e-4,
    pin_mask: Tensor | None = None,
) -> Tensor:
    """Re-seed suppressed Stage-1 entries via ``(1 - eps) * theta_1 + eps * theta_0``.

    Restores training support for rare codes before standard fixed-``L`` polishing while
    leaving the final objective and column normalization intact.

    Examples:
        >>> a = torch.tensor([[[1.0], [0.0]]], dtype=torch.float64)
        >>> b = torch.tensor([[[0.5], [0.5]]], dtype=torch.float64)
        >>> m = mix_polish_starts(a, b, mix_eps=1e-4)
        >>> round(float(m[0, 1, 0].item()), 6), round(float(m.sum().item()), 12)
        (5e-05, 1.0)
    """
    if not (0.0 <= mix_eps < 1.0):
        raise ValueError(f"mix_eps must lie in [0, 1), got {mix_eps!r}")
    mixed = (1.0 - mix_eps) * theta_stage1.detach().cpu().to(dtype=_F64) + mix_eps * (
        theta_init.detach().cpu().to(dtype=_F64)
    )
    mixed = mixed.clamp_min(0.0)
    if pin_mask is not None:
        mixed = mixed.masked_fill(~pin_mask.cpu().unsqueeze(0), 0.0)
    sums = mixed.sum(dim=1, keepdim=True)
    safe = torch.where(sums > 0.0, sums, 1.0)
    fallback = theta_init.detach().cpu().to(dtype=_F64)
    return torch.where(sums > 0.0, mixed / safe, fallback).contiguous()


def _run_mdl_pr1(
    inp: _PreparedSolveInputs,
    *,
    variant: Literal["width_entropy", "excess_width_entropy", "self_info"],
) -> tuple[HillAnalysis, LengthSearchTrace, bool]:
    code_lengths = [len(c) for c in inp.codes]
    starts = generate_width_stratified_starts(
        code_lengths, len(inp.fit_model.units), inp.cfg.starts, seed=inp.cfg.seed
    )
    _apply_pin_mask_starts(starts, inp.pin_mask)
    code_sigma = build_mdl_code_sigma(
        inp.codes,
        inp.train_p,
        len(inp.fit_model.units),
        variant=variant,
        length_scale=inp.cfg.mdl_length_scale,
    )
    null_init = (
        torch.full((inp.cfg.starts,), float(inp.cfg.null_prior), dtype=_F64)
        if inp.cfg.allow_nulls
        else None
    )
    fit_cfg = _make_fit_cfg(
        inp.cfg, mean_length=inp.lo_mean, constrain=False, max_updates=inp.cfg.max_updates
    )
    analysis = analyze_hills(
        inp.fit_model,
        inp.train_runs,
        len(inp.codes),
        starts,
        fit_cfg,
        device=inp.dev,
        val_runs=inp.val_runs,
        val_smoothing=inp.cfg.val_smoothing,
        wave_size=inp.cfg.wave_size,
        pin_mask=inp.pin_mask,
        null_prob_init=null_init,
        reserved_oov_prob=RESERVED_OOV_PROB if inp.use_reserved else 0.0,
        code_sigma=code_sigma,
    )
    best_i = analysis.best_start if analysis.best_start is not None else 0
    tr_glyphs = sum(len(p) for p in inp.train_p)
    best_pcs = max(1e-9, float(analysis.summaries[best_i].pieces))
    learned_l = float(tr_glyphs) / best_pcs
    if variant == "width_entropy":
        policy_name: LengthPolicyName = "mdl_pr1"
    elif variant == "excess_width_entropy":
        policy_name = "mdl_pr1_excess"
    else:
        policy_name = "mdl_pr1_self_info"
    h1, n_alpha = glyph_entropy_and_alpha(inp.train_p)
    trace = LengthSearchTrace(
        policy=policy_name,
        feasible_lo=inp.lo_mean,
        feasible_hi=inp.hi_mean,
        selected_mean_length=learned_l,
        pilot_wall_seconds=0.0,
        extra={"h1_nats": round(h1, 6), "alphabet_size": n_alpha},
    )
    return analysis, trace, False


def extract_per_lane_lengths(
    summaries: Sequence[object],
    train_glyphs: int,
    lo_mean: float,
    hi_mean: float,
) -> Tensor:
    """Compute clamped per-lane training mean lengths ``G_train / E_q[N]`` (zero val access)."""
    vals: list[float] = []
    for s in summaries:
        pcs = float(getattr(s, "pieces", 0.0))
        if math.isfinite(pcs) and pcs > 0.0:
            lv = float(train_glyphs) / pcs
        else:
            lv = 0.5 * (lo_mean + hi_mean)
        vals.append(max(lo_mean, min(lv, hi_mean)))
    return torch.tensor(vals, dtype=_F64)


def _run_mdl_pr1_polish(
    inp: _PreparedSolveInputs, *, polish_updates: int = 32, mix_eps: float = 1e-4
) -> tuple[HillAnalysis, LengthSearchTrace, bool]:
    t0 = perf_counter()
    code_lengths = [len(c) for c in inp.codes]
    init_starts = generate_width_stratified_starts(
        code_lengths, len(inp.fit_model.units), inp.cfg.starts, seed=inp.cfg.seed
    )
    _apply_pin_mask_starts(init_starts, inp.pin_mask)
    code_sigma = build_mdl_code_sigma(
        inp.codes,
        inp.train_p,
        len(inp.fit_model.units),
        variant="width_entropy",
        length_scale=inp.cfg.mdl_length_scale,
    )
    null_init = (
        torch.full((inp.cfg.starts,), float(inp.cfg.null_prior), dtype=_F64)
        if inp.cfg.allow_nulls
        else None
    )
    prep = prepare_ngram(inp.fit_model, inp.train_runs, len(inp.codes), device=inp.dev)
    stage1_cfg = _make_fit_cfg(
        inp.cfg, mean_length=inp.lo_mean, constrain=False, max_updates=inp.cfg.max_updates
    )
    stage1 = fit_cohort(
        prep,
        init_starts.to(device=prep.device, dtype=_F64),
        stage1_cfg,
        pin_mask=inp.pin_mask,
        null_prob_init=null_init,
        code_sigma=code_sigma,
    )
    pilot_wall = perf_counter() - t0
    per_lane_ls = extract_per_lane_lengths(
        stage1.summaries, prep.glyphs, inp.lo_mean, inp.hi_mean
    )
    polish_starts = mix_polish_starts(
        stage1.theta, init_starts, mix_eps=mix_eps, pin_mask=inp.pin_mask
    )
    polish_null = (
        None
        if not inp.cfg.allow_nulls
        else (
            stage1.null_prob.detach().cpu().to(dtype=_F64)
            if stage1.null_prob is not None
            else null_init
        )
    )
    polish_cfg = _make_fit_cfg(
        inp.cfg, mean_length=inp.lo_mean, constrain=True, max_updates=polish_updates
    )
    analysis = analyze_hills(
        inp.fit_model,
        inp.train_runs,
        len(inp.codes),
        polish_starts,
        polish_cfg,
        device=inp.dev,
        val_runs=inp.val_runs,
        val_smoothing=inp.cfg.val_smoothing,
        wave_size=inp.cfg.wave_size,
        pin_mask=inp.pin_mask,
        null_prob_init=polish_null,
        reserved_oov_prob=RESERVED_OOV_PROB if inp.use_reserved else 0.0,
        mean_lengths=per_lane_ls,
    )
    best_i = analysis.best_start if analysis.best_start is not None else 0
    selected_l = float(per_lane_ls[best_i].item())
    h1, n_alpha = glyph_entropy_and_alpha(inp.train_p)
    trace = LengthSearchTrace(
        policy="mdl_pr1_polish",
        feasible_lo=inp.lo_mean,
        feasible_hi=inp.hi_mean,
        selected_mean_length=selected_l,
        pilot_wall_seconds=pilot_wall,
        extra={
            "h1_nats": round(h1, 6),
            "alphabet_size": n_alpha,
            "polish_updates": polish_updates,
            "mix_eps": mix_eps,
        },
    )
    return analysis, trace, True


def _run_explore_commit_psi(
    inp: _PreparedSolveInputs, *, use_h1: bool
) -> tuple[HillAnalysis, LengthSearchTrace, bool]:
    t0 = perf_counter()
    b_exp = min(inp.cfg.starts, 64)
    t_exp = (
        max(16, inp.cfg.max_updates // 4)
        if inp.cfg.max_updates is not None
        else 32
    )
    exp_ls = stratified_lengths(inp.lo_mean, inp.hi_mean, b_exp, space="log", low_discrepancy=True)
    exp_starts = generate_starts(
        len(inp.codes),
        len(inp.fit_model.units),
        b_exp,
        seed=inp.cfg.seed + 50_003,
        kind="dirichlet",
    )
    _apply_pin_mask_starts(exp_starts, inp.pin_mask)
    exp_null = (
        torch.full((b_exp,), float(inp.cfg.null_prior), dtype=_F64)
        if inp.cfg.allow_nulls
        else None
    )
    prep = prepare_ngram(inp.fit_model, inp.train_runs, len(inp.codes), device=inp.dev)
    exp_cfg = _make_fit_cfg(inp.cfg, mean_length=inp.lo_mean, constrain=True, max_updates=t_exp)
    exp_res: CohortResult = fit_cohort(
        prep,
        exp_starts.to(device=prep.device, dtype=_F64),
        exp_cfg,
        pin_mask=inp.pin_mask,
        null_prob_init=exp_null,
        mean_lengths=exp_ls,
    )
    ev = e_step(
        prep,
        exp_res.theta,
        exp_res.lam,
        tilt=exp_res.tilt,
        want_grad=False,
        want_post=True,
        null_prob=exp_res.null_prob,
    )
    assert ev.posterior is not None
    h1, n_alpha = glyph_entropy_and_alpha(inp.train_p)
    code_lens = [len(c) for c in inp.codes]
    cost_h1 = codebook_spelling_cost(prep, ev.posterior, code_lens, per_glyph_nats=h1).cpu()
    cost_log_a = codebook_spelling_cost(
        prep, ev.posterior, code_lens, per_glyph_nats=math.log(float(max(2, n_alpha)))
    ).cpu()
    n_glyphs = float(prep.glyphs)
    psi_h1_vals: list[float] = []
    psi_la_vals: list[float] = []
    for i, s in enumerate(exp_res.summaries):
        dgs = s.dual_gap_sum
        if math.isfinite(s.objective) and dgs is not None and math.isfinite(dgs):
            f_b = s.objective - n_glyphs * dgs
        else:
            f_b = -math.inf
        psi_h1_vals.append(f_b - float(cost_h1[i].item()))
        psi_la_vals.append(f_b - float(cost_log_a[i].item()))
    scores = psi_h1_vals if use_h1 else psi_la_vals
    best_exp = max(range(b_exp), key=lambda i: scores[i])
    l_hat = float(exp_ls[best_exp].item())
    pilot_wall = perf_counter() - t0

    # Phase 3: full fresh fixed-L cohort at L_hat, warm-starting lane 0 from b*.
    starts = generate_starts(
        len(inp.codes),
        len(inp.fit_model.units),
        inp.cfg.starts,
        seed=inp.cfg.seed,
        kind="dirichlet",
    )
    starts[0] = exp_res.theta[best_exp].detach().cpu()
    _apply_pin_mask_starts(starts, inp.pin_mask)
    null_init = (
        torch.full((inp.cfg.starts,), float(inp.cfg.null_prior), dtype=_F64)
        if inp.cfg.allow_nulls
        else None
    )
    if null_init is not None and exp_res.null_prob is not None:
        null_init[0] = float(exp_res.null_prob[best_exp].item())
    solve_cfg = _make_fit_cfg(
        inp.cfg, mean_length=l_hat, constrain=True, max_updates=inp.cfg.max_updates
    )
    analysis = analyze_hills(
        inp.fit_model,
        inp.train_runs,
        len(inp.codes),
        starts,
        solve_cfg,
        device=inp.dev,
        val_runs=inp.val_runs,
        val_smoothing=inp.cfg.val_smoothing,
        wave_size=inp.cfg.wave_size,
        pin_mask=inp.pin_mask,
        null_prob_init=null_init,
        reserved_oov_prob=RESERVED_OOV_PROB if inp.use_reserved else 0.0,
    )
    best_h1_l = float(exp_ls[max(range(b_exp), key=lambda i: psi_h1_vals[i])].item())
    best_la_l = float(exp_ls[max(range(b_exp), key=lambda i: psi_la_vals[i])].item())
    cands = tuple(
        (round(float(exp_ls[i].item()), 4), round(float(scores[i]), 3)) for i in range(b_exp)
    )
    policy_name: LengthPolicyName = (
        "explore_commit_psi_h1" if use_h1 else "explore_commit_psi_logA"
    )
    trace = LengthSearchTrace(
        policy=policy_name,
        feasible_lo=inp.lo_mean,
        feasible_hi=inp.hi_mean,
        selected_mean_length=l_hat,
        pilot_wall_seconds=pilot_wall,
        pilot_candidates=cands,
        extra={"l_hat_h1": round(best_h1_l, 4), "l_hat_logA": round(best_la_l, 4)},
    )
    return analysis, trace, True


def _eval_inner_pilot_batch(
    inp: _PreparedSolveInputs,
    pilot_prep: FastPrepared,
    h_runs: list[RunData],
    pilot_codes: tuple[str, ...],
    cand_ls: Sequence[float],
    paired_seeds: Tensor,
    *,
    pilot_updates: int,
    use_wfloor: bool,
) -> tuple[list[float], dict[float, float]]:
    n_rep = paired_seeds.shape[0]
    n_cands = len(cand_ls)
    batch_th = paired_seeds.repeat(n_cands, 1, 1).to(device=pilot_prep.device, dtype=_F64)
    batch_ls = torch.tensor(
        [lv for lv in cand_ls for _ in range(n_rep)], dtype=_F64, device=pilot_prep.device
    )
    null_init = (
        torch.full((n_cands * n_rep,), float(inp.cfg.null_prior), dtype=_F64)
        if inp.cfg.allow_nulls
        else None
    )
    p_cfg = _make_fit_cfg(
        inp.cfg, mean_length=float(cand_ls[0]), constrain=True, max_updates=pilot_updates
    )
    res = fit_cohort(
        pilot_prep, batch_th, p_cfg, null_prob_init=null_init, mean_lengths=batch_ls
    )
    _, n_alpha = glyph_entropy_and_alpha(inp.train_p)
    cf = build_width_aware_code_floor(pilot_codes, n_alpha) if use_wfloor else None
    null_vec = None if res.null_prob is None else res.null_prob.detach().cpu()
    sc = score_validation(
        inp.fit_model,
        h_runs,
        len(pilot_codes),
        res.theta.detach().cpu(),
        device=inp.dev,
        wave_size=max(8, n_cands * n_rep),
        smoothing=inp.cfg.val_smoothing,
        null_prob=null_vec,
        code_floor=cf,
    )
    best_by_l: dict[float, float] = {}
    out_scores: list[float] = []
    for ci, lv in enumerate(cand_ls):
        slice_sc = [float(sc[ci * n_rep + r].item()) for r in range(n_rep)]
        best_v = max(slice_sc)
        best_by_l[lv] = best_v
        out_scores.append(best_v)
    return out_scores, best_by_l


def _run_adaptive_predictive(
    inp: _PreparedSolveInputs, *, use_wfloor: bool
) -> tuple[HillAnalysis, LengthSearchTrace, bool]:
    t0 = perf_counter()
    fit_f, hold_h = inner_train_split(inp.train_p, inp.cfg.boundaries, holdout_frac=0.25)
    f_codes, f_code_ids = _collect_codes(
        fit_f, inp.cfg.max_code_length, inp.cfg.boundaries, inp.min_cnt
    )
    f_runs = build_runs(
        fit_f, f_code_ids, max_code_length=inp.cfg.max_code_length, boundaries=inp.cfg.boundaries
    )
    h_runs = build_runs(
        hold_h, f_code_ids, max_code_length=inp.cfg.max_code_length, boundaries=inp.cfg.boundaries
    )
    f_tot, f_min, f_max = _lattice_piece_bounds(f_runs)
    f_lo = float(f_tot) / float(max(1, f_max))
    f_hi = float(f_tot) / float(max(1, f_min))
    pilot_prep = prepare_ngram(inp.fit_model, f_runs, len(f_codes), device=inp.dev)

    # 4 log-spaced pilot L_j x 4 paired starts in ONE GPU batch (16 lanes).
    n_rep = 4
    pilot_updates = 24
    init_ls_t = stratified_lengths(f_lo, f_hi, 4, space="log", low_discrepancy=False)
    init_ls = [round(float(init_ls_t[k].item()), 4) for k in range(init_ls_t.numel())]
    paired_seeds = generate_starts(
        len(f_codes), len(inp.fit_model.units), n_rep, seed=inp.cfg.seed + 70_001, kind="dirichlet"
    )
    scores_1, score_map = _eval_inner_pilot_batch(
        inp,
        pilot_prep,
        h_runs,
        f_codes,
        init_ls,
        paired_seeds,
        pilot_updates=pilot_updates,
        use_wfloor=use_wfloor,
    )
    refine_ls = propose_refinement_lengths(init_ls, scores_1, f_lo, f_hi)
    if refine_ls:
        _, ref_map = _eval_inner_pilot_batch(
            inp,
            pilot_prep,
            h_runs,
            f_codes,
            refine_ls,
            paired_seeds,
            pilot_updates=pilot_updates,
            use_wfloor=use_wfloor,
        )
        score_map.update(ref_map)
    l_hat_raw = max(score_map, key=lambda lv: score_map[lv])
    l_hat = max(inp.lo_mean, min(l_hat_raw, inp.hi_mean))
    pilot_wall = perf_counter() - t0

    # Rebuild on full training set F U H and run full fresh multi-start cohort at L_hat.
    starts = generate_starts(
        len(inp.codes),
        len(inp.fit_model.units),
        inp.cfg.starts,
        seed=inp.cfg.seed,
        kind="dirichlet",
    )
    _apply_pin_mask_starts(starts, inp.pin_mask)
    null_init = (
        torch.full((inp.cfg.starts,), float(inp.cfg.null_prior), dtype=_F64)
        if inp.cfg.allow_nulls
        else None
    )
    solve_cfg = _make_fit_cfg(
        inp.cfg, mean_length=l_hat, constrain=True, max_updates=inp.cfg.max_updates
    )
    analysis = analyze_hills(
        inp.fit_model,
        inp.train_runs,
        len(inp.codes),
        starts,
        solve_cfg,
        device=inp.dev,
        val_runs=inp.val_runs,
        val_smoothing=inp.cfg.val_smoothing,
        wave_size=inp.cfg.wave_size,
        pin_mask=inp.pin_mask,
        null_prob_init=null_init,
        reserved_oov_prob=RESERVED_OOV_PROB if inp.use_reserved else 0.0,
    )
    cands = tuple((lv, round(sc, 3)) for lv, sc in sorted(score_map.items()))
    pol: LengthPolicyName = (
        "adaptive_predictive_wfloor" if use_wfloor else "adaptive_predictive"
    )
    trace = LengthSearchTrace(
        policy=pol,
        feasible_lo=inp.lo_mean,
        feasible_hi=inp.hi_mean,
        selected_mean_length=l_hat,
        pilot_wall_seconds=pilot_wall,
        pilot_candidates=cands,
        extra={"pilot_f_lo": round(f_lo, 4), "pilot_f_hi": round(f_hi, 4)},
    )
    return analysis, trace, True


def _run_static_stratified_r(
    inp: _PreparedSolveInputs, *, use_wfloor: bool
) -> tuple[HillAnalysis, LengthSearchTrace, bool]:
    per_start_ls = stratified_lengths(
        inp.lo_mean, inp.hi_mean, inp.cfg.starts, space="rate", low_discrepancy=True
    )
    starts = generate_starts(
        len(inp.codes),
        len(inp.fit_model.units),
        inp.cfg.starts,
        seed=inp.cfg.seed,
        kind="dirichlet",
    )
    _apply_pin_mask_starts(starts, inp.pin_mask)
    null_init = (
        torch.full((inp.cfg.starts,), float(inp.cfg.null_prior), dtype=_F64)
        if inp.cfg.allow_nulls
        else None
    )
    fit_cfg = _make_fit_cfg(
        inp.cfg, mean_length=inp.lo_mean, constrain=True, max_updates=inp.cfg.max_updates
    )
    analysis = analyze_hills(
        inp.fit_model,
        inp.train_runs,
        len(inp.codes),
        starts,
        fit_cfg,
        device=inp.dev,
        val_runs=inp.val_runs,
        val_smoothing=inp.cfg.val_smoothing,
        wave_size=inp.cfg.wave_size,
        pin_mask=inp.pin_mask,
        null_prob_init=null_init,
        reserved_oov_prob=RESERVED_OOV_PROB if inp.use_reserved else 0.0,
        mean_lengths=per_start_ls,
    )
    best_i = analysis.best_start if analysis.best_start is not None else 0
    l_hat = float(per_start_ls[best_i].item())
    pol: LengthPolicyName = (
        "static_stratified_r_wfloor" if use_wfloor else "static_stratified_r"
    )
    trace = LengthSearchTrace(
        policy=pol,
        feasible_lo=inp.lo_mean,
        feasible_hi=inp.hi_mean,
        selected_mean_length=l_hat,
        pilot_wall_seconds=0.0,
        extra={"best_start_index": best_i},
    )
    return analysis, trace, True


# === High-level entry point ===


def _dispatch_length_policy(
    inp: _PreparedSolveInputs, policy: LengthPolicyName
) -> tuple[HillAnalysis, LengthSearchTrace, bool]:
    if policy == "mdl_pr1":
        return _run_mdl_pr1(inp, variant="width_entropy")
    if policy == "mdl_pr1_excess":
        return _run_mdl_pr1(inp, variant="excess_width_entropy")
    if policy == "mdl_pr1_polish":
        return _run_mdl_pr1_polish(inp)
    if policy == "mdl_pr1_self_info":
        return _run_mdl_pr1(inp, variant="self_info")
    if policy in ("explore_commit_psi_h1", "explore_commit_psi_logA"):
        return _run_explore_commit_psi(inp, use_h1=(policy == "explore_commit_psi_h1"))
    if policy in ("adaptive_predictive", "adaptive_predictive_wfloor"):
        return _run_adaptive_predictive(inp, use_wfloor=(policy == "adaptive_predictive_wfloor"))
    return _run_static_stratified_r(inp, use_wfloor=(policy == "static_stratified_r_wfloor"))


def solve_with_length_policy(
    ciphertext: str | Sequence[str],
    reference_text: str | Sequence[str],
    policy: LengthPolicyName,
    *,
    val_ciphertext: str | Sequence[str] | None = None,
    eval_ciphertext: str | Sequence[str] | None = None,
    config: CipherConfig | None = None,
    pinned_codes: Mapping[str, str] | None = None,
    decode_train: bool = False,
) -> LengthPolicyResult:
    """Solve an unspaced cipher using one named learnable-``L`` policy plus floor diagnostics.

    Args:
        ciphertext: Training ciphertext (or full ciphertext when ``val_ciphertext`` is None).
        reference_text: Independent candidate-language text.
        policy: One of the four candidate length-learning mechanisms.
        val_ciphertext: Optional explicit held-out validation ciphertext.
        eval_ciphertext: Optional separate test ciphertext decoded with the frozen key.
        config: ``CipherConfig`` settings (``mean_length`` is inferred by ``policy``).
        pinned_codes: Optional pinned code assignments.
        decode_train: Also decode training passages for frozen code-map grading.

    Returns:
        ``LengthPolicyResult`` containing ``CipherSolution``, ``LengthSearchTrace``, and
        validation scores across all smoothing floors.
    """
    t_total = perf_counter()
    cfg = CipherConfig() if config is None else config
    inp = _prepare_inputs(
        ciphertext,
        reference_text,
        val_ciphertext=val_ciphertext,
        eval_ciphertext=eval_ciphertext,
        config=cfg,
        pinned_codes=pinned_codes,
    )
    analysis, trace, eff_constrain = _dispatch_length_policy(inp, policy)

    val_floors = _score_all_val_floors(inp, analysis)
    override_val = val_floors["wfloor_1e-3"] if policy.endswith("_wfloor") else None
    sol = _package_solution(
        inp,
        analysis,
        effective_mean_len=trace.selected_mean_length,
        effective_constrain=eff_constrain,
        t_total=t_total,
        decode_train=decode_train,
        eval_supplied=eval_ciphertext is not None,
        override_val_scores=override_val,
    )
    if policy in ("static_stratified_r", "static_stratified_r_wfloor"):
        # Update selected_mean_length to match final selected start after any floor re-ranking.
        per_ls = stratified_lengths(
            inp.lo_mean, inp.hi_mean, inp.cfg.starts, space="rate", low_discrepancy=True
        )
        sel_l = float(per_ls[sol.best_start].item())
        trace = replace(trace, selected_mean_length=sel_l)
        sol = replace(sol, mean_length=sel_l)
    return LengthPolicyResult(solution=sol, trace=trace, val_scores_by_floor=val_floors)
