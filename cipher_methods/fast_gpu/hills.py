"""Multi-start hill/basin analysis and held-out validation scoring for ``cipher_methods.fast_gpu``.

File map:
- Start generators: ``generate_starts`` for Dirichlet/log-uniform initializers (training-only).
- Held-out validation: ``score_validation`` computes exact forward likelihood on disjoint runs.
- Basin clustering: ``cluster_hills``, ``admit_wave_size``, and ``analyze_hills``.
"""

from __future__ import annotations

import math
import statistics
import warnings
from collections import Counter
from collections.abc import Sequence
from typing import Final, Literal

import numpy as np
import torch
from attrs import define
from attrs import evolve as replace
from torch import Tensor

from ._tensor_core import tc_chunk_metrics, tc_worst_case_chunk_metrics
from .engine import (
    Device,
    FastPrepared,
    FitNumericalError,
    NoExplanation,
    RunData,
    choose_pr1_tile_units,
    e_step,
    e_step_pr1_tiled,
    log_partition,
    pr1_step,
    prepare_ngram,
    should_tile_pr1,
)
from .ngram import NgramLM
from .optimizer import (
    CohortResult,
    FastFitConfig,
    StartSummary,
    fit_cohort,
    normalize_fit_mode,
    solve_lambda_batch,
)
from .tilt_store import HostKeyBuffer, SavedTiltArchive

type InitKind = Literal["dirichlet", "log_uniform", "perturbed"]
_F64 = torch.float64


# === Summary records ===


@define(frozen=True, slots=True)
class HillSummary:
    """Aggregate statistics for one clustered basin/hill of optimization endpoints.

    Examples:
        >>> "fraction" in HillSummary.__annotations__
        True
    """

    hill_id: int
    count: int
    fraction: float
    stationary_count: int
    best_objective: float
    median_objective: float
    best_val_score: float | None
    median_val_score: float | None
    worst_kkt_gap: float
    worst_dual_gap: float
    representative_start: int
    member_indices: tuple[int, ...]
    rep_val_score: float | None = None


@define(frozen=True, slots=True)
class HillAnalysis:
    """Complete multi-start landscape analysis without any evaluator access.

    Examples:
        >>> "hills" in HillAnalysis.__annotations__
        True
    """

    total_starts: int
    stationary_starts: int
    capped_starts: int
    failed_starts: int
    hills: tuple[HillSummary, ...]
    start_to_hill: tuple[int | None, ...]
    best_start: int | None
    val_scores: tuple[float, ...] | None
    wall_seconds: float
    peak_gpu_bytes: int
    start_updates_per_second: float
    summaries: tuple[StartSummary, ...]
    theta: Tensor
    uncertified_starts: int = 0
    e_steps: int = 0
    scalar_probes: int = 0
    effective_wave_size: int = 0
    training_order_resolved: bool = True
    train_glyphs: int = 0


ELIGIBLE_START_STATUSES: Final[frozenset[str]] = frozenset(
    {"stationary", "capped", "uncertified"}
)
_PROFILE_TOP_K: Final[int] = 10
_PROFILE_WAVE_KEEP: Final[int] = 16
_PROFILE_TOL: Final[float] = 1e-6
_PROFILE_MAX_ITERS: Final[int] = 64


def profiled_training_lower_bound(summary: StartSummary, glyphs: int) -> float | None:
    """Return certified lower bound ``H - glyphs * dual_gap_sum`` on profiled training score.

    Returns ``None`` whenever ``summary.objective`` is nonfinite or ``summary.dual_gap_sum``
    is missing or nonfinite (never silently returning ``H`` as a lower bound).

    Examples:
        >>> s = StartSummary(
        ...     0, "capped", 5, 0, -10.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.05
        ... )
        >>> lb = profiled_training_lower_bound(s, 20)
        >>> lb is not None and round(lb, 6) == -11.0
        True
        >>> missing = StartSummary(
        ...     0, "capped", 5, 0, -10.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, None
        ... )
        >>> profiled_training_lower_bound(missing, 20) is None
        True
    """
    if not math.isfinite(summary.objective):
        return None
    if summary.dual_gap_sum is None or not math.isfinite(summary.dual_gap_sum):
        return None
    gap_sum = float(summary.dual_gap_sum)
    if glyphs > 0 and gap_sum > 0.0:
        return float(summary.objective) - float(glyphs) * gap_sum
    return float(summary.objective)


def train_start_rank_key(
    summary: StartSummary,
    *,
    glyphs: int = 0,
    use_lower_bound: bool = False,
) -> tuple[float, int, int]:
    """Canonical training-objective comparator (highest score first; stationarity breaks ties).

    Examples:
        >>> a = StartSummary(0, "stationary", 5, 3, -10.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
        >>> b = StartSummary(1, "capped", 5, 0, -9.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
        >>> train_start_rank_key(b) < train_start_rank_key(a)
        True
    """
    if use_lower_bound:
        lb = profiled_training_lower_bound(summary, glyphs)
        score = -math.inf if lb is None else lb
    else:
        score = float(summary.objective)
    not_stat = 0 if summary.status == "stationary" else 1
    return (-score, not_stat, summary.index)


# === Start generators ===


def generate_starts(
    codes: int,
    units: int,
    count: int,
    seed: int,
    *,
    kind: InitKind = "log_uniform",
    base_theta: Tensor | np.ndarray | None = None,
    spread: float = 1.0,
    device: torch.device | None = None,
) -> Tensor:
    """Generate ``count`` valid FP64 simplex keys shaped ``(count, codes, units)``.

    Args:
        codes: Ciphertext-code vocabulary size ``S``.
        units: Plaintext reading-unit count ``U``.
        count: Number of independent starting keys ``B``.
        seed: Deterministic NumPy RNG seed.
        kind: ``"log_uniform"`` (broad multiplicative exploration), ``"dirichlet"``
            (symmetric Dirichlet), or ``"perturbed"`` (multiplicative jitter around
            ``base_theta``, keeping start 0 equal to ``base_theta``).
        base_theta: Optional base key shaped ``(S, U)`` or ``(U, S)`` for ``"perturbed"``.
        spread: Perturbation log-std or Dirichlet concentration parameter.
        device: Target PyTorch device.

    Returns:
        Normalized FP64 tensor ``(count, codes, units)``.

    Examples:
        >>> th = generate_starts(5, 3, 4, seed=7)
        >>> th.shape, round(th.sum(dim=1).min().item(), 12)
        (torch.Size([4, 5, 3]), 1.0)
    """
    if codes < 1 or units < 1 or count < 1:
        raise ValueError("codes, units and count must be positive")
    rng = np.random.default_rng(seed)
    if kind == "dirichlet":
        raw = rng.gamma(max(1e-3, spread), 1.0, size=(count, codes, units))
    elif kind == "log_uniform":
        raw = np.exp(rng.uniform(-spread, spread, size=(count, codes, units)))
    else:
        if base_theta is None:
            raise ValueError("base_theta is required for perturbed starts")
        base_np = (
            base_theta.detach().cpu().numpy()
            if isinstance(base_theta, Tensor)
            else np.asarray(base_theta, dtype=np.float64)
        )
        if base_np.shape == (units, codes):
            base_np = base_np.T
        if base_np.shape != (codes, units):
            raise ValueError(f"base_theta must have shape ({codes}, {units}) or ({units}, {codes})")
        noise = np.exp(rng.normal(0.0, spread, size=(count, codes, units)))
        raw = np.broadcast_to(base_np[None, :, :], (count, codes, units)) * noise
        raw[0] = base_np
    raw = np.maximum(raw, 0.0)
    dev = torch.device("cpu") if device is None else device
    out = torch.tensor(np.ascontiguousarray(raw), dtype=_F64, device=dev)
    sums = out.sum(dim=1, keepdim=True)
    out = torch.where(sums > 0.0, out / torch.where(sums > 0.0, sums, 1.0), 1.0 / float(codes))
    return out.contiguous()


def generate_width_stratified_starts(
    code_lengths: Sequence[int],
    units: int,
    count: int,
    seed: int,
    *,
    gamma_range: tuple[float, float] = (-0.5, 4.5),
    spread: float = 1.0,
    device: torch.device | None = None,
) -> Tensor:
    """Generate width-stratified FP64 simplex keys normalizing within each code width.

    Normalizing Dirichlet draws within each observed code width ``w`` before scaling by
    geometric width weights ``pi_b(w) proportional to exp(-gamma_b * (w - 1))`` prevents
    the exponential ``|S_w| ~ A^w`` vocabulary-volume bias from collapsing iteration 0 onto
    ``max_code_length``.

    Args:
        code_lengths: Positive glyph length for each code ``0..S-1``.
        units: Plaintext reading-unit count ``U``.
        count: Number of starts ``B``.
        seed: Deterministic NumPy RNG seed.
        gamma_range: Closed ``(lo, hi)`` range of stratified decay slopes across starts.
        spread: Dirichlet concentration parameter within each width class.
        device: Target PyTorch device.

    Returns:
        Normalized FP64 tensor ``(count, S, U)``.

    Examples:
        >>> th = generate_width_stratified_starts([1, 1, 2, 2, 2], 3, 4, seed=5)
        >>> th.shape, round(th.sum(dim=1).min().item(), 12)
        (torch.Size([4, 5, 3]), 1.0)
    """
    n_codes = len(code_lengths)
    if n_codes < 1 or units < 1 or count < 1:
        raise ValueError("code_lengths, units and count must be positive")
    widths = np.asarray(code_lengths, dtype=np.int64)
    if bool(np.any(widths < 1)):
        raise ValueError("All code lengths must be at least 1")
    uniq_w = sorted({int(w) for w in widths.tolist()})
    rng = np.random.default_rng(seed)
    raw = rng.gamma(max(1e-3, spread), 1.0, size=(count, n_codes, units))
    gammas = (
        np.array([0.5 * (gamma_range[0] + gamma_range[1])], dtype=np.float64)
        if count == 1
        else np.linspace(gamma_range[0], gamma_range[1], count, dtype=np.float64)
    )
    w_arr = np.asarray(uniq_w, dtype=np.float64)
    log_pi = -gammas[:, None] * (w_arr[None, :] - 1.0)
    log_pi -= log_pi.max(axis=1, keepdims=True)
    pi = np.exp(log_pi)
    pi /= pi.sum(axis=1, keepdims=True)
    out = np.zeros_like(raw)
    for col, w in enumerate(uniq_w):
        mask = widths == w
        sub = raw[:, mask, :]
        denom = np.maximum(sub.sum(axis=1, keepdims=True), 1e-300)
        out[:, mask, :] = (sub / denom) * pi[:, col, None, None]
    dev = torch.device("cpu") if device is None else device
    out_t = torch.tensor(np.ascontiguousarray(out), dtype=_F64, device=dev)
    sums = out_t.sum(dim=1, keepdim=True)
    out_t = torch.where(
        sums > 0.0, out_t / torch.where(sums > 0.0, sums, 1.0), 1.0 / float(n_codes)
    )
    return out_t.contiguous()


def build_mdl_code_sigma(
    codes: Sequence[str],
    train_passages: Sequence[str],
    num_units: int,
    *,
    variant: Literal["width_entropy", "excess_width_entropy", "self_info"] = "width_entropy",
    length_scale: float = 1.0,
) -> Tensor:
    """Compute exact Shannon MDL per-code PR1 budgets ``(S,)`` from training glyphs only.

    For ``variant="width_entropy"``: ``sigma(e) = log(U) + length_scale * |e| * H_1(Sigma)``.
    For ``variant="excess_width_entropy"``:
    ``sigma(e) = log(U) + length_scale * (|e| - 1) * H_1(Sigma)``.
    For ``variant="self_info"``: ``sigma(e) = log(U) + length_scale * sum_j (-log p_1(e_j))``.

    Examples:
        >>> sig = build_mdl_code_sigma(["a", "ab"], ["abab"], 4)
        >>> round(float(sig[1] - sig[0]), 6) == round(math.log(2.0), 6)
        True
    """
    if not codes or num_units < 1:
        raise ValueError("codes and num_units must be nonempty/positive")
    if not (math.isfinite(length_scale) and length_scale >= 0.0):
        raise ValueError(f"length_scale must be finite and nonnegative (got {length_scale!r})")
    counts = Counter(ch for p in train_passages for ch in p if not ch.isspace())
    total = float(sum(counts.values()))
    if total <= 0.0:
        raise ValueError("train_passages must contain at least one non-whitespace glyph")
    probs = {ch: float(cnt) / total for ch, cnt in counts.items()}
    h1 = -sum(p * math.log(p) for p in probs.values() if p > 0.0)
    base = math.log(num_units) if num_units > 1 else 0.0
    fallback_info = h1 if h1 > 0.0 else math.log(max(1, len(probs)))
    vals: list[float] = []
    for code in codes:
        if variant == "width_entropy":
            code_bits = float(len(code)) * h1
        elif variant == "excess_width_entropy":
            code_bits = float(max(0, len(code) - 1)) * h1
        else:
            code_bits = sum(-math.log(probs[ch]) if ch in probs else fallback_info for ch in code)
        vals.append(base + length_scale * code_bits)
    return torch.tensor(vals, dtype=_F64)


# === Held-out validation ===


def build_width_aware_code_floor(
    codes: Sequence[str],
    alphabet_size: int,
) -> Tensor:
    """Build a simplex-normalized width-aware validation floor ``p(e) proportional to A^(-|e|)``.

    Removes the flat ``1/S`` floor's per-glyph discount on wide unseen spans (e.g. width 8).

    Examples:
        >>> fl = build_width_aware_code_floor(["a", "b", "aa"], 2)
        >>> round(float(fl.sum().item()), 12), fl[0].item() > fl[2].item()
        (1.0, True)
    """
    if not codes or alphabet_size < 1:
        raise ValueError("codes must be nonempty and alphabet_size >= 1")
    log_a = math.log(float(max(2, alphabet_size)))
    log_w = np.array([-float(len(c)) * log_a for c in codes], dtype=np.float64)
    log_w -= log_w.max()
    w = np.exp(log_w)
    w /= w.sum()
    return torch.tensor(w, dtype=_F64)


def _apply_val_smoothing(
    chunk: Tensor,
    *,
    code_count: int,
    smoothing: float,
    pm: Tensor | None,
    floor_mat: Tensor | None,
    code_floor: Tensor | None,
    reserved_oov_prob: float,
) -> Tensor:
    keep = 1.0 - smoothing
    if pm is not None and floor_mat is not None:
        out = torch.where(pm.unsqueeze(0), chunk * keep + floor_mat.unsqueeze(0), 0.0)
    elif smoothing > 0.0 and code_floor is not None:
        out = chunk * keep + smoothing * code_floor.view(1, -1, 1)
    elif smoothing > 0.0:
        out = chunk * keep + (smoothing / float(code_count))
    else:
        out = chunk
    if reserved_oov_prob <= 0.0:
        return out.contiguous()
    scaled = out * (1.0 - reserved_oov_prob)
    oov_row = torch.full(
        (scaled.shape[0], 1, scaled.shape[2]),
        reserved_oov_prob,
        dtype=scaled.dtype,
        device=scaled.device,
    )
    return torch.cat((scaled, oov_row), dim=1).contiguous()


@torch.no_grad()
def score_validation(
    model: NgramLM,
    val_runs: list[RunData],
    code_count: int,
    theta: Tensor,
    *,
    device: Device = "cpu",
    wave_size: int = 128,
    smoothing: float = 0.0,
    pin_mask: Tensor | None = None,
    null_prob: Tensor | None = None,
    reserved_oov_prob: float = 0.0,
    code_floor: Tensor | None = None,
) -> Tensor:
    """Compute exact held-out validation log-likelihood for ``B`` frozen keys.

    Uses zero tilt and ``lam=0.0`` strictly on validation passages without any fitting
    or evaluator access. When ``smoothing > 0`` (e.g. ``1e-3``), blends
    ``(1 - smoothing) * theta + smoothing / S`` (or ``smoothing * code_floor[:, None]`` when
    ``code_floor`` is supplied) on the validation copy only so sharp converged keys retain
    finite support on unseen codes. When ``null_prob`` is supplied for a null-enabled
    ``NgramLM``, scores each start under its own learned null transition probability.

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
        >>> val = build_runs(["xx"], {"x": 0}, max_code_length=1, boundaries="hidden")
        >>> s = score_validation(lm, val, 1, torch.ones((2, 1, 1), dtype=torch.float64))
        >>> s.shape
        torch.Size([2])
    """
    if not (0.0 <= smoothing < 1.0):
        raise ValueError("smoothing must lie in [0.0, 1.0)")
    if not (0.0 <= reserved_oov_prob < 1.0):
        raise ValueError("reserved_oov_prob must lie in [0.0, 1.0)")
    val_codes = code_count + (1 if reserved_oov_prob > 0.0 else 0)
    val_prep = prepare_ngram(model, val_runs, val_codes, device=device)
    th = theta.unsqueeze(0) if theta.ndim == 2 else theta
    batch = th.shape[0]
    scores = torch.empty(batch, dtype=_F64, device=val_prep.device)
    pm = (
        None
        if pin_mask is None
        else pin_mask.to(device=val_prep.device, dtype=torch.bool).contiguous()
    )
    cf = (
        None
        if code_floor is None
        else code_floor.to(device=val_prep.device, dtype=_F64).contiguous()
    )
    if cf is not None and cf.shape != (code_count,):
        raise ValueError(f"code_floor must have shape ({code_count},), got {tuple(cf.shape)}")
    floor_mat = _build_pin_floor_mat(pm, cf, smoothing)
    for start in range(0, batch, max(1, wave_size)):
        end = min(batch, start + max(1, wave_size))
        raw_chunk = th[start:end].to(device=val_prep.device, dtype=_F64).contiguous()
        np_chunk = (
            None
            if null_prob is None
            else null_prob[start:end].to(device=val_prep.device, dtype=_F64).contiguous()
        )
        chunk = _apply_val_smoothing(
            raw_chunk,
            code_count=code_count,
            smoothing=smoothing,
            pm=pm,
            floor_mat=floor_mat,
            code_floor=cf,
            reserved_oov_prob=reserved_oov_prob,
        )
        lz = log_partition(
            val_prep,
            chunk,
            0.0,
            allow_unexplained=True,
            null_prob=np_chunk,
        )
        scores[start:end] = lz.sum(dim=0)
    return scores.cpu()


def _build_pin_floor_mat(
    pm: Tensor | None, cf: Tensor | None, smoothing: float
) -> Tensor | None:
    if pm is None:
        return None
    if cf is None:
        return torch.where(
            pm, smoothing / pm.sum(dim=0, keepdim=True).clamp_min(1).to(_F64), 0.0
        )
    weights = torch.where(pm, cf.view(-1, 1), 0.0)
    denom = weights.sum(dim=0, keepdim=True).clamp_min(1e-300)
    return smoothing * (weights / denom)


# === Basin clustering ===


def _key_l1_distance(left: Tensor, right: Tensor) -> float:
    return float((left - right).abs().sum(dim=0).mean().item())


def _is_finite_val(val_scores: tuple[float, ...] | None, member: int) -> bool:
    return val_scores is not None and math.isfinite(val_scores[member])


def _build_hill_summary(
    hill_id: int,
    members: list[int],
    total: int,
    summaries: tuple[StartSummary, ...],
    val_scores: tuple[float, ...] | None,
    *,
    glyphs: int = 0,
    use_lower_bound: bool = False,
) -> HillSummary:
    objs = sorted(summaries[m].objective for m in members)
    finite_members = [m for m in members if _is_finite_val(val_scores, m)]
    vals = sorted(val_scores[m] for m in finite_members) if val_scores is not None else None
    rep = min(
        members,
        key=lambda m: train_start_rank_key(
            summaries[m], glyphs=glyphs, use_lower_bound=use_lower_bound
        ),
    )
    best_val: float | None = max(vals) if vals else None
    med_val: float | None = float(statistics.median(vals)) if vals else None
    rep_val: float | None = (
        val_scores[rep] if (val_scores is not None and math.isfinite(val_scores[rep])) else None
    )
    return HillSummary(
        hill_id=hill_id,
        count=len(members),
        fraction=float(len(members)) / float(max(1, total)),
        stationary_count=sum(1 for m in members if summaries[m].status == "stationary"),
        best_objective=objs[-1],
        median_objective=float(statistics.median(objs)),
        best_val_score=best_val,
        median_val_score=med_val,
        worst_kkt_gap=max(summaries[m].kkt_gap for m in members),
        worst_dual_gap=max(summaries[m].dual_gap for m in members),
        representative_start=rep,
        member_indices=tuple(members),
        rep_val_score=rep_val,
    )


def _cluster_sort_key(
    group: list[int],
    summaries: tuple[StartSummary, ...],
    *,
    glyphs: int = 0,
    use_lower_bound: bool = False,
) -> tuple[float, int, int, int]:
    rep = min(
        group,
        key=lambda m: train_start_rank_key(
            summaries[m], glyphs=glyphs, use_lower_bound=use_lower_bound
        ),
    )
    neg_score, not_stat, idx = train_start_rank_key(
        summaries[rep], glyphs=glyphs, use_lower_bound=use_lower_bound
    )
    return (neg_score, not_stat, -len(group), idx)


def cluster_hills(
    theta: Tensor,
    summaries: tuple[StartSummary, ...],
    glyphs: int,
    *,
    val_scores: tuple[float, ...] | None = None,
    objective_tol: float = 1e-4,
    key_l1_tol: float = 0.05,
    stationary_only: bool = False,
    use_lower_bound: bool = False,
) -> tuple[tuple[HillSummary, ...], tuple[int | None, ...]]:
    """Cluster fitted endpoints into distinct hills ordered by profiled training objective.

    Examples:
        >>> th = torch.tensor(
        ...     [[[0.9, 0.1], [0.1, 0.9]], [[0.9, 0.1], [0.1, 0.9]]], dtype=torch.float64
        ... )
        >>> s0 = StartSummary(
        ...     0, "stationary", 5, 3, -10.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
        ... )
        >>> s1 = StartSummary(
        ...     1, "stationary", 5, 3, -10.0, 0.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0
        ... )
        >>> hills, assign = cluster_hills(th, (s0, s1), 10)
        >>> len(hills), assign
        (1, (0, 0))
    """
    th_cpu = theta.detach().cpu()
    eligible = [
        s.index
        for s in summaries
        if (
            s.status == "stationary"
            or (not stationary_only and s.status in ("capped", "uncertified"))
        )
        and math.isfinite(s.objective)
    ]
    eligible.sort(
        key=lambda i: train_start_rank_key(
            summaries[i], glyphs=glyphs, use_lower_bound=use_lower_bound
        )
    )
    clusters: list[list[int]] = []
    for idx in eligible:
        placed = False
        for group in clusters:
            rep = group[0]
            obj_diff = abs(summaries[idx].objective - summaries[rep].objective) / float(glyphs)
            key_dist = _key_l1_distance(th_cpu[idx], th_cpu[rep])
            null_diff = abs(summaries[idx].null_fraction - summaries[rep].null_fraction)
            if obj_diff <= objective_tol and key_dist <= key_l1_tol and null_diff <= key_l1_tol:
                group.append(idx)
                placed = True
                break
        if not placed:
            clusters.append([idx])

    clusters.sort(
        key=lambda g: _cluster_sort_key(
            g, summaries, glyphs=glyphs, use_lower_bound=use_lower_bound
        )
    )
    mapping: list[int | None] = [None] * len(summaries)
    out: list[HillSummary] = []
    for hid, group in enumerate(clusters):
        for m in group:
            mapping[m] = hid
        out.append(
            _build_hill_summary(
                hid,
                group,
                len(summaries),
                summaries,
                val_scores,
                glyphs=glyphs,
                use_lower_bound=use_lower_bound,
            )
        )
    return tuple(out), tuple(mapping)


_DEVICE_CEILING_BYTES: Final[int] = 54 * 1024 * 1024 * 1024
_CUBLAS_WORKSPACE_BYTES: Final[int] = 64 * 1024 * 1024


def _tc_scratch_peak_bytes(
    prep: FastPrepared,
    batch: int,
    *,
    save_beta_all: bool = False,
) -> int:
    """Worst-case Tensor-Core forward+backward scratch bytes across active counts ``1..batch``."""
    compact = prep.ngram.compact
    if compact is None:
        return 0
    max_rows, max_stride = tc_worst_case_chunk_metrics(prep.lengths, batch)
    r_pad = compact.real_pad
    n_pad = compact.ctx_pad
    ring_w = prep.max_count + 1
    fwd = max_rows * ((r_pad + n_pad + 2) * 8 + 4)
    beta_bytes = (
        max_rows * ((n_pad + 2) * 8 + 4)
        if save_beta_all
        else max_stride * ring_w * ((n_pad + 2) * 8 + 4)
    )
    bwd_work = max_stride * ((r_pad + n_pad + 10) * 8 + 4)
    static_mat = (r_pad * n_pad * 2 + r_pad) * 8 + _CUBLAS_WORKSPACE_BYTES
    return fwd + beta_bytes + bwd_work + static_mat


def _estimate_peak_bytes(
    prep: FastPrepared,
    batch: int,
    *,
    regularization: str,
    mode: str,
) -> int:
    """Estimate exact peak live device bytes including damp-free tilts, PR1 tiling, and TC rows."""
    su_copies = 8
    use_tiled = (
        regularization == "pr1" and mode != "passages" and should_tile_pr1(prep, batch)
    )
    if mode == "passages":
        # Damp removed; retains tilt, logit_cache, anchor tilt, working tilt, posterior.
        ou_copies = 11 if regularization == "pr1" else 2
        rc_count = int(prep.arrays.run_code_ids.numel())
        tile_bytes = 0
    elif regularization == "pr1":
        # Damp removed; tiled PR1 replaces dense (B, O, U) posterior/w_face with (B, O, J).
        ou_copies = 4 if use_tiled else 8
        rc_count = 0
        j_tile = choose_pr1_tile_units(prep, batch) if use_tiled else 0
        tile_bytes = (batch * prep.occurrences * j_tile * 8 * 2) if use_tiled else 0
    else:
        ou_copies = 0
        rc_count = 0
        tile_bytes = 0
    save_beta = use_tiled and tc_chunk_metrics(prep.lengths, batch)[2] == 1
    per_start = max(
        1, (su_copies * prep.codes + ou_copies * prep.occurrences + rc_count) * prep.units * 8
    )
    return batch * per_start + tile_bytes + _tc_scratch_peak_bytes(
        prep, batch, save_beta_all=save_beta
    )


def _admit_wave_for_budget(
    prep: FastPrepared,
    req: int,
    *,
    free_bytes: int,
    regularization: str,
    mode: str,
) -> tuple[int, int]:
    """Return balanced ``(wave_size, peak_bytes)`` staying inside device ceiling.

    Raises ``MemoryError`` if even a single lane (``batch == 1``) exceeds the budget
    across its reachable active subsets.
    """
    usable = min(_DEVICE_CEILING_BYTES, max(1, int(0.68 * float(max(0, free_bytes)))))
    peak_one = _estimate_peak_bytes(
        prep, 1, regularization=regularization, mode=mode
    )
    if peak_one > usable:
        raise MemoryError(
            f"Single lane requires est. {peak_one / (1024**3):.2f} GiB, exceeding usable "
            f"device budget {usable / (1024**3):.2f} GiB "
            f"(free {free_bytes / (1024**3):.2f} GiB)."
        )
    lo, hi, best = 1, req, 1
    while lo <= hi:
        mid = (lo + hi) // 2
        peak_mid = _estimate_peak_bytes(
            prep, mid, regularization=regularization, mode=mode
        )
        if peak_mid <= usable:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best < req:
        n_waves = math.ceil(req / best)
        best = math.ceil(req / n_waves)
    return best, _estimate_peak_bytes(
        prep, best, regularization=regularization, mode=mode
    )


def admit_wave_size(
    prep: FastPrepared,
    requested_wave_size: int,
    *,
    regularization: str = "pr1",
    mode: str = "exact",
) -> int:
    """Clamp wave batch size to stay within the free CUDA memory budget.

    Examples:
        >>> callable(admit_wave_size)
        True
    """
    req = max(1, int(requested_wave_size))
    if prep.device.type != "cuda":
        return req
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info(prep.device)
    admitted, peak_bytes = _admit_wave_for_budget(
        prep,
        req,
        free_bytes=free_bytes,
        regularization=regularization,
        mode=mode,
    )
    if admitted < req:
        warnings.warn(
            f"Reducing GPU wave_size from {req} to {admitted} to fit safely within "
            f"{free_bytes / (1024**3):.1f} GiB free VRAM "
            f"(est. peak {peak_bytes / (1024**3):.1f} GiB).",
            UserWarning,
            stacklevel=2,
        )
        return admitted
    return req


def _offset_summary(s: StartSummary, offset: int) -> StartSummary:
    return replace(s, index=offset + s.index)


def _slice_wave_opt(tensor: Tensor | None, start: int, end: int) -> Tensor | None:
    return None if tensor is None else tensor[start:end]


def _status_counts(summaries: tuple[StartSummary, ...]) -> tuple[int, int, int, int]:
    stationary_n = sum(1 for s in summaries if s.status == "stationary")
    capped_n = sum(1 for s in summaries if s.status == "capped")
    uncertified_n = sum(1 for s in summaries if s.status == "uncertified")
    failed_n = len(summaries) - stationary_n - capped_n - uncertified_n
    return stationary_n, capped_n, uncertified_n, failed_n


def _eligible_bounds(
    summaries: Sequence[StartSummary], glyphs: int
) -> tuple[list[StartSummary], dict[int, float | None]]:
    eligible = [
        s for s in summaries if s.status in ELIGIBLE_START_STATUSES and math.isfinite(s.objective)
    ]
    lbs = {s.index: profiled_training_lower_bound(s, glyphs) for s in eligible}
    return eligible, lbs


def _training_order_is_resolved(
    summaries: Sequence[StartSummary], glyphs: int, *, top_k: int = _PROFILE_TOP_K
) -> bool:
    """Determine exact training-rank separation from certified intervals alone.

    Independent of ``_PROFILE_TOL``: returns ``False`` if any competing start lacks a
    finite certified lower bound or if two score intervals overlap at the winner or
    ``top_k`` boundary.
    """
    eligible, lbs = _eligible_bounds(summaries, glyphs)
    if len(eligible) <= 1:
        return all(lb is not None for lb in lbs.values())
    finite_lbs = [lb for lb in lbs.values() if lb is not None]
    if not finite_lbs:
        return False
    best_lb = max(finite_lbs)
    winner_band = [s for s in eligible if s.objective >= best_lb]
    if len(winner_band) >= 2:
        return False
    if any(lbs[s.index] is None for s in winner_band):
        return False
    if len(eligible) > top_k:
        lb_vals = sorted((-math.inf if lb is None else lb for lb in lbs.values()), reverse=True)
        kth_lb = lb_vals[top_k - 1]
        kp1_ub = sorted((s.objective for s in eligible), reverse=True)[top_k]
        if not math.isfinite(kth_lb) or kp1_ub >= kth_lb:
            return False
    return True


def _overlapping_profile_candidates(
    summaries: Sequence[StartSummary], glyphs: int, *, top_k: int = _PROFILE_TOP_K
) -> tuple[list[int], float]:
    eligible, lbs = _eligible_bounds(summaries, glyphs)
    if not eligible:
        return [], -math.inf
    finite_lbs = [lb for lb in lbs.values() if lb is not None]
    best_lb = max(finite_lbs) if finite_lbs else -math.inf
    need: set[int] = set()
    winner_band = [s.index for s in eligible if s.objective >= best_lb]
    if len(winner_band) >= 2 or any(lbs[i] is None for i in winner_band):
        need.update(winner_band)
    thresh = best_lb
    if len(eligible) > top_k:
        lb_vals = sorted((-math.inf if lb is None else lb for lb in lbs.values()), reverse=True)
        kth_lb = lb_vals[top_k - 1]
        kp1_ub = sorted((s.objective for s in eligible), reverse=True)[top_k]
        thresh = kth_lb
        if not math.isfinite(kth_lb) or kp1_ub >= kth_lb:
            need.update(
                s.index
                for s in eligible
                if s.objective >= kth_lb and (lbs[s.index] is None or float(lbs[s.index]) <= kp1_ub)  # type: ignore[arg-type]
            )
    cands = [
        s.index
        for s in eligible
        if s.index in need
        and (
            s.dual_gap_sum is None
            or not math.isfinite(s.dual_gap_sum)
            or float(s.dual_gap_sum) > _PROFILE_TOL
        )
    ]
    return cands, thresh


def _profile_chunk_targets(
    prep: FastPrepared,
    chunk: Sequence[int],
    cfg: FastFitConfig,
    mean_lengths: Tensor | None,
) -> Tensor | None:
    if not cfg.constrain_mean_length:
        return None
    if mean_lengths is not None:
        ml = mean_lengths.index_select(0, torch.tensor(chunk, dtype=torch.long)).to(
            device=prep.device, dtype=_F64
        )
        return float(prep.glyphs) / ml.clamp_min(1e-9)
    target_val = float(prep.glyphs) / max(1e-9, float(cfg.mean_length))
    return torch.full((len(chunk),), target_val, dtype=_F64, device=prep.device)


@torch.no_grad()
def _profile_microbatch_step(
    prep: FastPrepared,
    theta_m: Tensor,
    null_m: Tensor | None,
    lam_m: Tensor,
    tilt_m: Tensor,
    csig: Tensor | None,
    target_m: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor]:
    """Run one exact PR1 profiling iteration on a resident microbatch (tiled when large)."""
    lam_cur = lam_m
    if target_m is not None:
        lam_cur = solve_lambda_batch(
            prep,
            theta_m,
            lam_cur,
            target_m,
            tilt=tilt_m,
            root_tolerance=_PROFILE_TOL,
            null_prob=null_m,
        ).lam
    if should_tile_pr1(prep, theta_m.shape[0]):
        er, pr = e_step_pr1_tiled(
            prep,
            theta_m,
            lam_cur,
            tilt_m,
            tile_units=choose_pr1_tile_units(prep, theta_m.shape[0]),
            code_sigma=csig,
            want_grad=False,
            zero_face_slots=True,
            in_place=False,
            null_prob=null_m,
        )
    else:
        er = e_step(
            prep,
            theta_m,
            lam_cur,
            tilt=tilt_m,
            want_grad=False,
            want_post=True,
            zero_face_slots=True,
            null_prob=null_m,
        )
        assert er.posterior is not None
        pr = pr1_step(
            prep, tilt_m, er.posterior, code_sigma=csig, theta=theta_m, null_prob=null_m
        )
    h_val = er.log_z.sum(dim=0) - (lam_cur * target_m if target_m is not None else 0.0)
    return lam_cur, h_val, pr.dual_gap, pr.dual_gap_sum, pr.next_tilt


def _run_profile_wave_iter(
    prep: FastPrepared,
    theta_b: Tensor,
    null_b: Tensor | None,
    lam_host: Tensor,
    tilt_host: Tensor,
    csig: Tensor | None,
    target_b: Tensor | None,
    mb: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor | None, Tensor] | None:
    """Run one full logical-wave iteration across microbatches; return None on any failure."""
    batch = theta_b.shape[0]
    iter_lam = lam_host.clone()
    iter_h = torch.empty(batch, dtype=_F64)
    iter_gmax = torch.empty(batch, dtype=_F64)
    iter_gsum: Tensor | None = torch.empty(batch, dtype=_F64)
    iter_next_tilt = torch.empty_like(tilt_host)
    for m0 in range(0, batch, mb):
        m1 = min(batch, m0 + mb)
        th_m = theta_b[m0:m1].to(device=prep.device, dtype=_F64).contiguous()
        np_m = (
            None
            if null_b is None
            else null_b[m0:m1].to(device=prep.device, dtype=_F64).contiguous()
        )
        lam_m = lam_host[m0:m1].to(device=prep.device, dtype=_F64).contiguous()
        tilt_m = tilt_host[m0:m1].to(device=prep.device, dtype=_F64).contiguous()
        tgt_m = (
            None
            if target_b is None
            else target_b[m0:m1].to(device=prep.device, dtype=_F64).contiguous()
        )
        try:
            nxt_lam, h_m, gmax_m, gsum_m, nxt_tilt = _profile_microbatch_step(
                prep, th_m, np_m, lam_m, tilt_m, csig, tgt_m
            )
        except (NoExplanation, FitNumericalError):
            return None
        iter_lam[m0:m1] = nxt_lam.cpu()
        iter_h[m0:m1] = h_m.cpu()
        iter_gmax[m0:m1] = gmax_m.cpu()
        if gsum_m is None:
            iter_gsum = None
        elif iter_gsum is not None:
            iter_gsum[m0:m1] = gsum_m.cpu()
        iter_next_tilt[m0:m1] = nxt_tilt.cpu()
    return iter_lam, iter_h, iter_gmax, iter_gsum, iter_next_tilt


@torch.no_grad()
def _profile_batch_pr1(
    prep: FastPrepared,
    theta_b: Tensor,
    null_b: Tensor | None,
    lam_b: Tensor,
    tilt_b: Tensor,
    code_sigma: Tensor | None,
    target_b: Tensor | None,
    *,
    max_iters: int = _PROFILE_MAX_ITERS,
    microbatch_size: int | None = None,
) -> tuple[Tensor, Tensor, Tensor | None]:
    """Tighten PR1 dual intervals synchronously across a logical wave in microbatches.

    Stopping checks ``all(gsum <= _PROFILE_TOL)`` across the full logical wave, and any
    ``NoExplanation`` or ``FitNumericalError`` rolls back the partial iteration cleanly
    to the last completed logical-wave iteration.
    """
    batch = theta_b.shape[0]
    mb = batch if microbatch_size is None else max(1, min(batch, int(microbatch_size)))
    csig = None if code_sigma is None else code_sigma.to(device=prep.device, dtype=_F64)
    lam_host = lam_b.detach().to(device="cpu", dtype=_F64).clone()
    tilt_host = tilt_b.detach().to(device="cpu", dtype=_F64).clone()
    prev_gsum = torch.full((batch,), math.inf, dtype=_F64)
    last_h = torch.full((batch,), -math.inf, dtype=_F64)
    last_gmax = torch.full((batch,), math.inf, dtype=_F64)
    last_gsum: Tensor | None = torch.full((batch,), math.inf, dtype=_F64)
    for _ in range(max_iters):
        step_out = _run_profile_wave_iter(
            prep, theta_b, null_b, lam_host, tilt_host, csig, target_b, mb
        )
        if step_out is None:
            break
        lam_host, last_h, last_gmax, last_gsum, iter_next_tilt = step_out
        if last_gsum is not None and bool((last_gsum <= _PROFILE_TOL).all().item()):
            break
        if last_gsum is not None:
            osc = (last_gsum > 1e-10) & (last_gsum >= 0.98 * prev_gsum)
            tilt_host = torch.where(
                osc.view(-1, 1, 1), 0.5 * (tilt_host + iter_next_tilt), iter_next_tilt
            )
            prev_gsum = last_gsum
        else:
            tilt_host = iter_next_tilt
    return last_h, last_gmax, last_gsum


def _tighten_top_training_bounds(
    prep: FastPrepared,
    all_theta: HostKeyBuffer | Tensor,
    all_null_prob: Tensor | None,
    summaries: list[StartSummary],
    saved_tilts: SavedTiltArchive | dict[int, Tensor],
    saved_lams: dict[int, float],
    *,
    cfg: FastFitConfig,
    code_sigma: Tensor | None,
    mean_lengths: Tensor | None,
    wave_size: int,
    logical_wave_size: int | None = None,
) -> tuple[tuple[StartSummary, ...], bool]:
    """Tighten overlapping PR1 dual upper bounds for top training candidates."""
    if cfg.regularization != "pr1":
        return tuple(summaries), _training_order_is_resolved(summaries, prep.glyphs)
    cands, _ = _overlapping_profile_candidates(summaries, prep.glyphs)
    if not cands:
        return tuple(summaries), _training_order_is_resolved(summaries, prep.glyphs)
    out = list(summaries)
    log_wave = max(1, wave_size if logical_wave_size is None else logical_wave_size)
    mb_size = max(1, wave_size)
    shape_ou = (prep.occurrences, prep.units)
    for start in range(0, len(cands), log_wave):
        chunk = cands[start : start + log_wave]
        if isinstance(all_theta, HostKeyBuffer):
            th_b = all_theta.read_indices(chunk)
        else:
            th_b = all_theta.index_select(0, torch.tensor(chunk, dtype=torch.long)).cpu()
        np_b = (
            None
            if all_null_prob is None
            else all_null_prob.index_select(0, torch.tensor(chunk, dtype=torch.long)).cpu()
        )
        lam_b = torch.tensor([saved_lams.get(i, 0.0) for i in chunk], dtype=_F64)
        tilt_b = torch.stack(
            [
                saved_tilts.get(i, shape_ou)
                if isinstance(saved_tilts, SavedTiltArchive)
                else (
                    saved_tilts[i]
                    if i in saved_tilts
                    else torch.zeros(shape_ou, dtype=_F64)
                )
                for i in chunk
            ],
            dim=0,
        )
        target_b = _profile_chunk_targets(prep, chunk, cfg, mean_lengths)
        h_v, gmax_v, gsum_v = _profile_batch_pr1(
            prep, th_b, np_b, lam_b, tilt_b, code_sigma, target_b, microbatch_size=mb_size
        )
        for pos, s_idx in enumerate(chunk):
            h_f = float(h_v[pos].item())
            if math.isfinite(h_f):
                gsum_f: float | None = None if gsum_v is None else float(gsum_v[pos].item())
                out[s_idx] = replace(
                    out[s_idx],
                    objective=h_f,
                    dual_gap=float(gmax_v[pos].item()),
                    dual_gap_sum=gsum_f,
                )
    return tuple(out), _training_order_is_resolved(out, prep.glyphs)


def _retain_wave_top_state(
    res: CohortResult,
    offset: int,
    saved_tilts: SavedTiltArchive,
    saved_lams: dict[int, float],
) -> None:
    if res.tilt is None or res.tilt.ndim != 3:
        return
    ranked = sorted(
        (
            s
            for s in res.summaries
            if s.status in ELIGIBLE_START_STATUSES and math.isfinite(s.objective)
        ),
        key=lambda s: (-s.objective, s.index),
    )
    for s in ranked[:_PROFILE_WAVE_KEEP]:
        saved_tilts.put(offset + s.index, res.tilt[s.index])
        saved_lams[offset + s.index] = float(res.lam[s.index].item())


def analyze_hills(
    model: NgramLM,
    train_runs: list[RunData],
    code_count: int,
    theta_starts: Tensor,
    config: FastFitConfig | None = None,
    *,
    device: Device = "cpu",
    val_runs: list[RunData] | None = None,
    val_smoothing: float = 1e-3,
    wave_size: int = 128,
    objective_tol: float = 1e-4,
    key_l1_tol: float = 0.05,
    pin_mask: Tensor | None = None,
    null_prob_init: Tensor | None = None,
    reserved_oov_prob: float = 0.0,
    mean_lengths: Tensor | None = None,
    code_sigma: Tensor | None = None,
) -> HillAnalysis:
    """Run a large multi-start cohort in memory-admitted waves and cluster discovered hills.

    Args:
        model: Trained ``NgramLM`` automaton.
        train_runs: Training passages only.
        code_count: Global code vocabulary size ``S``.
        theta_starts: Initial keys shaped ``(N, S, U)``.
        config: Optimizer settings (``"exact"`` or ``"passages"``).
        device: ``"cpu"`` or ``"cuda"``.
        val_runs: Optional disjoint passages for the held-out score.
        wave_size: Simultaneous starts per GPU wave (keeps VRAM bounded even for 1,000 starts).
        objective_tol: Per-glyph objective tolerance for merging two starts into one hill.
        key_l1_tol: Mean per-unit L1 key distance tolerance for basin membership.

    Returns:
        ``HillAnalysis`` with ranked hills, certification counts, timing and peak VRAM.

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=2)
        >>> runs = build_runs(
        ...     ["xyxyxyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden"
        ... )
        >>> starts = generate_starts(2, 2, 3, seed=1)
        >>> cfg = FastFitConfig(mean_length=1.0, max_updates=12, regularization="none")
        >>> report = analyze_hills(lm, runs, 2, starts, cfg, device="cpu")
        >>> report.total_starts == 3 and len(report.hills) >= 1
        True
    """
    prep = prepare_ngram(model, train_runs, code_count, device=device)
    total = theta_starts.shape[0]
    cfg = FastFitConfig() if config is None else config
    key_buf = HostKeyBuffer(total, code_count, prep.units)
    null_chunks: list[Tensor] = []
    all_summaries: list[StartSummary] = []
    saved_tilts = SavedTiltArchive()
    saved_lams: dict[int, float] = {}
    wall = 0.0
    peak_gpu = 0
    total_e_steps = 0
    total_scalar_probes = 0
    logical_wave = min(total, max(1, wave_size))
    eff_wave = admit_wave_size(
        prep,
        logical_wave,
        regularization=cfg.regularization,
        mode=normalize_fit_mode(cfg.mode, warn=False),
    )

    try:
        for offset in range(0, total, eff_wave):
            end = min(total, offset + eff_wave)
            wave_th = theta_starts[offset:end].to(device=prep.device, dtype=_F64).contiguous()
            wave_null = _slice_wave_opt(null_prob_init, offset, end)
            wave_ml = _slice_wave_opt(mean_lengths, offset, end)
            res: CohortResult = fit_cohort(
                prep,
                wave_th,
                cfg,
                pin_mask=pin_mask,
                null_prob_init=wave_null,
                mean_lengths=wave_ml,
                code_sigma=code_sigma,
            )
            key_buf.write_slice(offset, res.theta)
            if res.null_prob is not None:
                null_chunks.append(res.null_prob.cpu())
            if cfg.regularization == "pr1":
                _retain_wave_top_state(res, offset, saved_tilts, saved_lams)
            all_summaries.extend(_offset_summary(s, offset) for s in res.summaries)
            wall += res.wall_seconds
            peak_gpu = max(peak_gpu, res.peak_gpu_bytes)
            total_e_steps += res.e_steps
            total_scalar_probes += res.scalar_probes
            del res, wave_th
            if prep.device.type == "cuda":
                torch.cuda.empty_cache()

        all_null_prob = torch.cat(null_chunks, dim=0) if null_chunks else None
        summaries_t, training_resolved = _tighten_top_training_bounds(
            prep,
            key_buf,
            all_null_prob,
            all_summaries,
            saved_tilts,
            saved_lams,
            cfg=cfg,
            code_sigma=code_sigma,
            mean_lengths=mean_lengths,
            wave_size=eff_wave,
            logical_wave_size=logical_wave,
        )
    finally:
        saved_tilts.close()
        saved_lams.clear()
    all_theta = key_buf.as_tensor()
    val_tuple: tuple[float, ...] | None = None
    if val_runs is not None:
        val_t = score_validation(
            model,
            val_runs,
            code_count,
            all_theta,
            device=device,
            wave_size=eff_wave,
            smoothing=val_smoothing,
            pin_mask=pin_mask,
            null_prob=all_null_prob,
            reserved_oov_prob=reserved_oov_prob,
        )
        val_tuple = tuple(float(val_t[k].item()) for k in range(val_t.numel()))

    hills, mapping = cluster_hills(
        all_theta,
        summaries_t,
        prep.glyphs,
        val_scores=val_tuple,
        objective_tol=objective_tol,
        key_l1_tol=key_l1_tol,
        use_lower_bound=not training_resolved,
    )
    stationary_n, capped_n, uncertified_n, failed_n = _status_counts(summaries_t)
    best_start = hills[0].representative_start if hills else None
    total_updates = sum(s.updates for s in summaries_t)
    rate = float(total_updates) / max(wall, 1e-9)
    return HillAnalysis(
        total_starts=total,
        stationary_starts=stationary_n,
        capped_starts=capped_n,
        failed_starts=failed_n,
        hills=hills,
        start_to_hill=mapping,
        best_start=best_start,
        val_scores=val_tuple,
        wall_seconds=wall,
        peak_gpu_bytes=peak_gpu,
        start_updates_per_second=rate,
        summaries=summaries_t,
        theta=all_theta,
        uncertified_starts=uncertified_n,
        e_steps=total_e_steps,
        scalar_probes=total_scalar_probes,
        effective_wave_size=eff_wave,
        training_order_resolved=training_resolved,
        train_glyphs=prep.glyphs,
    )
