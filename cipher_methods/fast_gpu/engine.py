"""Pure-FP64 linear-space SRAM-resident n-gram inference, scalar probes, PR1 and KKT.

File map:
- Prepared layout: coalesced ``(B, S, U)`` code layout and immutable device factors.
- Workspace reuse: persistent worker-pool forward scratch sized to SM count, not ``B``.
- Public operations: ``prepare_ngram``, ``e_step``, ``scalar_probe``, ``log_partition``,
  ``pr1_step``, ``kkt_gap``, and ``null_kkt_gap``.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
from attrs import define
from torch import Tensor

from ._native import NativeArg, launch, max_shared_memory_bytes, recommended_workers
from ._tensor_core import (
    CompactTransition,
    TensorCoreScratch,
    build_compact_transition,
    tc_chunk_metrics,
    tc_e_step,
    tc_fill_post_tile,
    tc_log_partition,
)
from .ngram import NgramLM, validate_width

type Device = Literal["cpu", "cuda"]
_F64 = torch.float64
_I64 = torch.int64
_I32 = torch.int32
_BLOCK_THREADS = 256


# === Prepared layout ===


class NoExplanation(RuntimeError):
    """A checked inference pass has no positive-probability complete path.

    Examples:
        >>> issubclass(NoExplanation, RuntimeError)
        True
        >>> str(NoExplanation("No complete path"))
        'No complete path'
    """

    def __init__(self, message: str = "", *, failed_lanes: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.failed_lanes = failed_lanes


class FitNumericalError(RuntimeError):
    """A fit evaluation exhausted its numerical range or held-piece search.

    Examples:
        >>> str(FitNumericalError("Numerical failure"))
        'Numerical failure'
    """

    def __init__(self, message: str = "", *, failed_lanes: tuple[int, ...] = ()) -> None:
        super().__init__(message)
        self.failed_lanes = failed_lanes


@define(frozen=True, slots=True)
class RunData:
    """One prepared ciphertext run: global code IDs and local ending-window matrix.

    Examples:
        >>> r = RunData(sids=np.array([0], dtype=np.int64), win=np.full((2, 2), -1, dtype=np.int64))
        >>> r.win.shape
        (2, 2)
    """

    sids: np.ndarray
    win: np.ndarray


@define(frozen=True, slots=True)
class _DeviceArrays:
    offsets: Tensor
    offsets_host: tuple[int, ...]
    lengths: Tensor
    windows: Tensor
    occurrence: Tensor
    code_offsets: Tensor
    code_occurrences: Tensor
    all_run_ids: Tensor
    all_run_ids_host: tuple[int, ...]
    run_occ_offsets: tuple[int, ...]
    occ_codes: Tensor
    run_code_offsets: tuple[int, ...]
    run_code_ids: Tensor
    occ_to_run_code: Tensor


@define(frozen=True, slots=True)
class _NgramDeviceArrays:
    max_depth: int
    num_states: int
    depth_offsets: Tensor
    bo_parent: Tensor
    bo_weight: Tensor
    bo_child_offsets: Tensor
    bo_children: Tensor
    in_edge_offsets: Tensor
    in_src: Tensor
    in_prob: Tensor
    n_in_heavy: int
    in_heavy_dst: Tensor
    n_in_light: int
    in_light_dst: Tensor
    out_edge_offsets: Tensor
    out_dst: Tensor
    out_prob: Tensor
    n_out_heavy: int
    out_heavy_src: Tensor
    n_out_light: int
    out_light_src: Tensor
    state_last_unit: Tensor
    unit_state_offsets: Tensor
    unit_states: Tensor
    null_unit: int = -1
    base_null_prob: float = 0.0
    compact: CompactTransition | None = None


@define(frozen=True, slots=True)
class FastPrepared:
    """Resident immutable n-gram automaton factors and observation indices for FP64 kernels.

    Examples:
        >>> callable(prepare_ngram)
        True
    """

    device: torch.device
    units: int
    nodes: int
    codes: int
    occurrences: int
    max_count: int
    lengths: tuple[int, ...]
    max_length: int
    glyphs: int
    sigma: float
    arrays: _DeviceArrays
    ngram: _NgramDeviceArrays


@define(frozen=True, slots=True)
class FastEvaluation:
    """Resident FP64 batched E-step outputs in coalesced ``(B, S, U)`` layout.

    Examples:
        >>> "gradient" in FastEvaluation.__annotations__
        True
    """

    log_z: Tensor
    counts: Tensor
    gradient: Tensor | None
    posterior: Tensor | None
    pieces: Tensor
    coverage: Tensor
    run_ids: Tensor
    null_gradient: Tensor | None = None


@define(frozen=True, slots=True)
class ScalarProbeResult:
    """Exact log partition, expected piece count and piece variance per ``(run, key)``.

    Examples:
        >>> "variance" in ScalarProbeResult.__annotations__
        True
    """

    log_z: Tensor
    pieces: Tensor
    variance: Tensor
    run_ids: Tensor


@define(frozen=True, slots=True)
class PR1Result:
    """Exact updated occurrence tilts and per-key normalized PR1 dual gaps.

    ``dual_gap`` is the max group imbalance per glyph; ``dual_gap_sum`` is the summed
    group imbalance per glyph, directly bounding ``(H(lam, d) - F(theta, rho)) / glyphs``.

    Examples:
        >>> "dual_gap" in PR1Result.__annotations__
        True
        >>> "dual_gap_sum" in PR1Result.__annotations__
        True
    """

    next_tilt: Tensor
    dual_gap: Tensor
    dual_gap_sum: Tensor | None = None
    face_changed: bool = False


# === Workspace reuse ===


@define(slots=True)
class WorkerScratch:
    """Reusable persistent worker buffers avoiding per-step allocations.

    Examples:
        >>> WorkerScratch().ngram_workers
        0
    """

    sig: Tensor | None = None
    sig_lo: Tensor | None = None
    live: Tensor | None = None
    global_tmp: Tensor | None = None
    probe_tmp: Tensor | None = None
    ngram_workers: int = 0
    ngram_a_tilde: Tensor | None = None
    tc_scratch: TensorCoreScratch | None = None
    prep_sig: tuple[torch.device, int, int, int, int] | None = None

    def bind(self, prep: FastPrepared) -> None:
        """Reset cached scratch tensors whenever reused across a different model or device."""
        sig = (prep.device, prep.units, prep.ngram.num_states, prep.max_count, prep.max_length)
        if self.prep_sig == sig:
            return
        self.prep_sig = sig
        self.sig = None
        self.sig_lo = None
        self.live = None
        self.global_tmp = None
        self.probe_tmp = None
        self.ngram_workers = 0
        self.ngram_a_tilde = None
        self.tc_scratch = None


def _partition_csr_degrees(
    offsets: np.ndarray, start: int, threshold: int, device: torch.device
) -> tuple[int, Tensor, int, Tensor]:
    """Split CSR nodes into warp-heavy (> threshold) and thread-light buckets sorted by degree."""
    deg = offsets[start + 1 :] - offsets[start:-1]
    nodes = np.arange(start, offsets.size - 1, dtype=np.int32)
    heavy_mask = deg > threshold
    heavy_nodes = nodes[heavy_mask]
    heavy_deg = deg[heavy_mask]
    if heavy_nodes.size > 0:
        heavy_order = np.argsort(-heavy_deg, kind="stable")
        heavy_sorted = np.ascontiguousarray(heavy_nodes[heavy_order], dtype=np.int32)
    else:
        heavy_sorted = np.zeros(1, dtype=np.int32)
    light_nodes = nodes[~heavy_mask]
    light_deg = deg[~heavy_mask]
    if light_nodes.size > 0:
        light_order = np.argsort(-light_deg, kind="stable")
        light_sorted = np.ascontiguousarray(light_nodes[light_order], dtype=np.int32)
    else:
        light_sorted = np.zeros(1, dtype=np.int32)
    return (
        int(heavy_nodes.size),
        torch.tensor(heavy_sorted, dtype=_I32, device=device),
        int(light_nodes.size),
        torch.tensor(light_sorted, dtype=_I32, device=device),
    )


def _csr_i64(labels: np.ndarray, size: int, device: torch.device) -> tuple[Tensor, Tensor]:
    counts = np.bincount(labels, minlength=size)
    return (
        torch.tensor(np.r_[0, counts.cumsum()], dtype=_I64, device=device),
        torch.tensor(np.argsort(labels, kind="stable"), dtype=_I64, device=device),
    )


def _validate_runs(data: list[RunData], code_count: int) -> int:
    if not data or code_count < 1:
        raise ValueError("Runs and code inventory must be nonempty")
    width = validate_width(data[0].win.shape[1] - 1, "max_code_length")
    for run in data:
        if run.win.ndim != 2 or len(run.win) < 2 or run.win.shape[1] != width + 1:
            raise ValueError("All runs must share the same positive maximum code width")
        if np.any((run.sids < 0) | (run.sids >= code_count)):
            raise ValueError("Run code IDs must lie within code_count")
    return width


def _pack_observations(
    data: list[RunData],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    np.ndarray,
    np.ndarray,
]:
    windows_list: list[np.ndarray] = []
    occ_list: list[np.ndarray] = []
    codes_list: list[np.ndarray] = []
    lengths: list[int] = []
    run_occ_offsets: list[int] = [0]
    run_code_offsets: list[int] = [0]
    run_code_ids_list: list[np.ndarray] = []
    occ_to_rc_list: list[np.ndarray] = []
    offset = 0
    rc_offset = 0
    for run in data:
        lengths.append(len(run.win) - 1)
        valid = run.win >= 0
        count = int(np.count_nonzero(valid))
        win = np.full(run.win.shape, -1, dtype=np.int64)
        occ = np.full(run.win.shape, -1, dtype=np.int64)
        win[valid] = run.sids[run.win[valid]]
        occ[valid] = np.arange(offset, offset + count, dtype=np.int64)
        run_codes = win[valid]
        uniq, inv = np.unique(run_codes, return_inverse=True)
        run_code_ids_list.append(uniq.astype(np.int64, copy=False))
        occ_to_rc_list.append((inv + rc_offset).astype(np.int64, copy=False))
        rc_offset += int(uniq.size)
        run_code_offsets.append(rc_offset)
        windows_list.append(win)
        occ_list.append(occ)
        codes_list.append(run_codes)
        offset += count
        run_occ_offsets.append(offset)
    rc_ids = (
        np.concatenate(run_code_ids_list) if run_code_ids_list else np.empty(0, dtype=np.int64)
    )
    occ_to_rc = np.concatenate(occ_to_rc_list) if occ_to_rc_list else np.empty(0, dtype=np.int64)
    return (
        np.concatenate(windows_list),
        np.concatenate(occ_list),
        np.concatenate(codes_list),
        tuple(lengths),
        tuple(run_occ_offsets),
        tuple(run_code_offsets),
        rc_ids,
        occ_to_rc,
    )


def prepare_ngram(
    lm: NgramLM, data: list[RunData], code_count: int, *, device: Device = "cpu"
) -> FastPrepared:
    """Upload an absolute-discounting order-N automaton and observations to ``device``.

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "b")] * 6, ["a", "b"], order=3)
        >>> runs = build_runs(["xyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
        >>> p = prepare_ngram(lm, runs, 2, device="cpu")
        >>> p.nodes == lm.num_states and p.occurrences == 4
        True
    """
    width = _validate_runs(data, code_count)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA execution requires a physical CUDA GPU")
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device == "cuda"
        else torch.device("cpu")
    )
    (
        windows,
        occurrence,
        occ_codes,
        lengths,
        run_occ_offsets,
        run_code_offsets,
        run_code_ids,
        occ_to_run_code,
    ) = _pack_observations(data)
    offsets = np.r_[0, np.cumsum([n + 1 for n in lengths])]
    code_off, code_occs = _csr_i64(occ_codes, code_count, dev)
    arrays = _DeviceArrays(
        offsets=torch.tensor(offsets, dtype=_I64, device=dev),
        offsets_host=tuple(int(x) for x in offsets),
        lengths=torch.tensor(lengths, dtype=_I64, device=dev),
        windows=torch.tensor(np.ascontiguousarray(windows), dtype=_I64, device=dev),
        occurrence=torch.tensor(np.ascontiguousarray(occurrence), dtype=_I64, device=dev),
        code_offsets=code_off,
        code_occurrences=code_occs,
        all_run_ids=torch.arange(len(lengths), dtype=_I64, device=dev),
        all_run_ids_host=tuple(range(len(lengths))),
        run_occ_offsets=run_occ_offsets,
        occ_codes=torch.tensor(np.ascontiguousarray(occ_codes), dtype=_I64, device=dev),
        run_code_offsets=run_code_offsets,
        run_code_ids=torch.tensor(np.ascontiguousarray(run_code_ids), dtype=_I64, device=dev),
        occ_to_run_code=torch.tensor(np.ascontiguousarray(occ_to_run_code), dtype=_I64, device=dev),
    )
    null_unit = lm.num_units - 1 if lm.null_prior > 0.0 else -1
    in_prob_arr = np.array(lm.in_prob, dtype=np.float64, copy=True)
    out_prob_arr = np.array(lm.out_prob, dtype=np.float64, copy=True)
    if null_unit >= 0:
        is_null_state = lm.state_last_unit == null_unit
        out_prob_arr[is_null_state[lm.out_dst]] = 1.0
        for dst in np.flatnonzero(is_null_state):
            in_prob_arr[int(lm.in_edge_offsets[dst]) : int(lm.in_edge_offsets[dst + 1])] = 1.0
    n_in_heavy, in_heavy_dst, n_in_light, in_light_dst = _partition_csr_degrees(
        lm.in_edge_offsets, 1, 8, dev
    )
    n_out_heavy, out_heavy_src, n_out_light, out_light_src = _partition_csr_degrees(
        lm.out_edge_offsets, 0, 8, dev
    )
    ng = _NgramDeviceArrays(
        max_depth=lm.max_depth,
        num_states=lm.num_states,
        depth_offsets=torch.tensor(np.ascontiguousarray(lm.depth_offsets), dtype=_I32, device=dev),
        bo_parent=torch.tensor(np.ascontiguousarray(lm.bo_parent), dtype=_I32, device=dev),
        bo_weight=torch.tensor(np.ascontiguousarray(lm.bo_weight), dtype=_F64, device=dev),
        bo_child_offsets=torch.tensor(
            np.ascontiguousarray(lm.bo_child_offsets), dtype=_I32, device=dev
        ),
        bo_children=torch.tensor(np.ascontiguousarray(lm.bo_children), dtype=_I32, device=dev),
        in_edge_offsets=torch.tensor(
            np.ascontiguousarray(lm.in_edge_offsets), dtype=_I32, device=dev
        ),
        in_src=torch.tensor(np.ascontiguousarray(lm.in_src), dtype=_I32, device=dev),
        in_prob=torch.tensor(in_prob_arr, dtype=_F64, device=dev),
        n_in_heavy=n_in_heavy,
        in_heavy_dst=in_heavy_dst,
        n_in_light=n_in_light,
        in_light_dst=in_light_dst,
        out_edge_offsets=torch.tensor(
            np.ascontiguousarray(lm.out_edge_offsets), dtype=_I32, device=dev
        ),
        out_dst=torch.tensor(np.ascontiguousarray(lm.out_dst), dtype=_I32, device=dev),
        out_prob=torch.tensor(out_prob_arr, dtype=_F64, device=dev),
        n_out_heavy=n_out_heavy,
        out_heavy_src=out_heavy_src,
        n_out_light=n_out_light,
        out_light_src=out_light_src,
        state_last_unit=torch.tensor(
            np.ascontiguousarray(lm.state_last_unit), dtype=_I32, device=dev
        ),
        unit_state_offsets=torch.tensor(
            np.ascontiguousarray(lm.unit_state_offsets), dtype=_I32, device=dev
        ),
        unit_states=torch.tensor(np.ascontiguousarray(lm.unit_states), dtype=_I32, device=dev),
        null_unit=null_unit,
        base_null_prob=float(lm.null_prior),
        compact=build_compact_transition(lm, dev),
    )
    sigma = math.log(lm.num_units) if lm.num_units > 1 else 0.0
    return FastPrepared(
        device=dev,
        units=lm.num_units,
        nodes=lm.num_states,
        codes=code_count,
        occurrences=len(occ_codes),
        max_count=width,
        lengths=lengths,
        max_length=max(lengths),
        glyphs=sum(lengths),
        sigma=sigma,
        arrays=arrays,
        ngram=ng,
    )


# === Input validation and launch helpers ===


def _check_theta(prep: FastPrepared, theta: Tensor) -> Tensor:
    if theta.ndim == 2:
        theta = theta.unsqueeze(0)
    if theta.ndim != 3 or theta.shape[1:] != (prep.codes, prep.units):
        raise ValueError(f"theta must have shape (B, {prep.codes}, {prep.units})")
    if theta.dtype != _F64 or theta.device != prep.device:
        raise ValueError("theta must be float64 on the prepared device")
    return theta.contiguous()


def _check_lam(prep: FastPrepared, batch: int, lam: float | Tensor) -> Tensor:
    if isinstance(lam, Tensor):
        if lam.shape != (batch,) or lam.dtype != _F64 or lam.device != prep.device:
            raise ValueError("lam tensor must be float64 (B,) on the prepared device")
        return lam.contiguous()
    return torch.full((batch,), float(lam), dtype=_F64, device=prep.device)


def _validate_null_prob_tensor(
    prep: FastPrepared, batch: int, null_prob: Tensor, *, validate: bool = True
) -> Tensor:
    if null_prob.shape != (batch,) or null_prob.dtype != _F64 or null_prob.device != prep.device:
        raise ValueError("null_prob tensor must be float64 (B,) on the prepared device")
    out = null_prob.contiguous()
    if validate:
        bad = ~torch.isfinite(out) | (out < 0.0) | (out >= 1.0)
        if bool(bad.any().item()):
            raise ValueError("null_prob entries must lie in [0.0, 1.0)")
    return out


def _check_null_prob(
    prep: FastPrepared, batch: int, null_prob: float | Tensor | None, *, validate: bool = True
) -> Tensor:
    has_null = prep.ngram.null_unit >= 0
    if null_prob is None:
        base = prep.ngram.base_null_prob if has_null else 0.0
        return torch.full((batch,), base, dtype=_F64, device=prep.device)
    if isinstance(null_prob, Tensor):
        out = _validate_null_prob_tensor(prep, batch, null_prob, validate=validate)
        if validate and not has_null and bool((out > 0.0).any().item()):
            raise ValueError("null_prob > 0 requires a null-enabled NgramLM")
        return out
    val = float(null_prob)
    if not (math.isfinite(val) and 0.0 <= val < 1.0):
        raise ValueError(f"null_prob must lie in [0.0, 1.0) (got {null_prob!r})")
    if not has_null and val > 0.0:
        raise ValueError("null_prob > 0 requires a null-enabled NgramLM")
    return torch.full((batch,), val, dtype=_F64, device=prep.device)


def _check_run_ids(prep: FastPrepared, run_ids: Tensor | None) -> Tensor:
    if run_ids is None:
        return prep.arrays.all_run_ids
    if run_ids.ndim != 1 or run_ids.numel() == 0:
        raise ValueError("run_ids must be a nonempty 1D integer tensor")
    if run_ids.dtype not in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
        raise ValueError("run_ids must have an integer dtype")
    sel = run_ids.to(device=prep.device, dtype=_I64).contiguous()
    if bool(((sel < 0) | (sel >= len(prep.lengths))).any().item()):
        raise ValueError(f"run_ids entries must lie in [0, {len(prep.lengths)})")
    return sel


def _check_tilt(
    prep: FastPrepared, batch: int, tilt: Tensor | None, damp: Tensor | None = None
) -> tuple[Tensor, int]:
    """Validate optional tilt/damp inputs without allocating ``exp(-tilt)``.

    Returns ``(tensor, tilt_mode)`` where ``tilt_mode == 0`` means untilted,
    ``1`` means direct occurrence ``tilt`` (evaluated in-kernel as ``exp(-tilt)`` or
    ``-tilt`` in log-space rescue), and ``2`` means legacy precomputed ``damp``.
    """
    expected_shape = (batch, prep.occurrences, prep.units)
    if damp is not None:
        if damp.shape != expected_shape or damp.dtype != _F64 or damp.device != prep.device:
            raise ValueError(f"damp must be float64 ({batch}, {prep.occurrences}, {prep.units})")
        return damp.contiguous(), 2
    if tilt is None:
        return torch.empty(1, dtype=_F64, device=prep.device), 0
    if tilt.ndim == 2:
        tilt = tilt.unsqueeze(0).expand(batch, -1, -1)
    if tilt.shape != expected_shape or tilt.dtype != _F64 or tilt.device != prep.device:
        raise ValueError(f"tilt must be float64 ({batch}, {prep.occurrences}, {prep.units})")
    return tilt.contiguous(), 1


def _check_flags(flags: Tensor, run_ids: Tensor, *, allow_unexplained: bool = False) -> None:
    if not bool(flags.any().item()):
        return
    vals = flags.cpu().numpy()
    if allow_unexplained:
        bad = vals & ~1
        if not bool(bad.any()):
            return
        vals = bad
    elif bool((vals == 1).any()):
        _, unexp_keys = np.nonzero(vals == 1)
        lanes = tuple(sorted({int(k) for k in unexp_keys}))
        raise NoExplanation(
            "A run has no positive-probability path under the current key", failed_lanes=lanes
        )
    rows, keys = np.nonzero(vals)
    rids = run_ids.cpu().numpy()
    details = [(int(rids[r]), int(k), int(vals[r, k])) for r, k in zip(rows, keys, strict=True)]
    lanes = tuple(sorted({int(k) for k in keys}))
    raise FitNumericalError(
        f"Fast FP64 kernel failed (run,key,flag): {details[:8]}", failed_lanes=lanes
    )


def _launch_ngram_e_step(
    prep: FastPrepared,
    pool: WorkerScratch,
    *,
    tasks: int,
    batch: int,
    tilt_mode: int,
    want_counts: bool = True,
    want_grad: bool,
    want_post: int,
    u_tile_start: int = 0,
    u_tile_len: int = 0,
    zero_face: bool,
    selected: Tensor,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    counts: Tensor,
    gradient: Tensor,
    posterior: Tensor,
    log_z: Tensor,
    pieces: Tensor,
    coverage: Tensor,
    null_grad: Tensor,
    flags: Tensor,
) -> None:
    ng = prep.ngram
    ring_w = prep.max_count + 1
    tmp_doubles = (
        80 + 3 * ring_w + 3 * prep.max_count * prep.units + (prep.max_count + 3) * ng.num_states
    )
    smem_bytes = tmp_doubles * 8
    static_smem = 256  # covers __shared__ int bs_live[24] (96 B) plus alignment
    use_smem = (smem_bytes + static_smem) <= max_shared_memory_bytes(prep.device)
    per_worker = (
        (prep.max_length + 1) * (ng.num_states + 3) + (0 if use_smem else tmp_doubles)
    ) * 8
    workers = recommended_workers(
        prep.device,
        (smem_bytes + static_smem) if use_smem else 32 * 1024,
        tasks,
        bytes_per_worker=per_worker,
    )
    block_x = 128 if ng.num_states <= 512 else _BLOCK_THREADS
    rows = prep.max_length + 1
    need_tmp = 1 if use_smem else workers * tmp_doubles
    if (
        pool.ngram_a_tilde is None
        or pool.ngram_workers < workers
        or pool.ngram_a_tilde.shape[1] < rows
        or pool.ngram_a_tilde.shape[2] != ng.num_states
    ):
        w_n = max(workers, pool.ngram_workers)
        pool.ngram_workers = w_n
        pool.ngram_a_tilde = torch.empty((w_n, rows, ng.num_states), dtype=_F64, device=prep.device)
        pool.sig = torch.empty((w_n, rows), dtype=_F64, device=prep.device)
        pool.sig_lo = torch.empty((w_n, rows), dtype=_F64, device=prep.device)
        pool.live = torch.empty((w_n, rows), dtype=_I32, device=prep.device)
    if pool.global_tmp is None or pool.global_tmp.numel() < need_tmp:
        pool.global_tmp = torch.empty(need_tmp, dtype=_F64, device=prep.device)
    assert pool.sig is not None and pool.sig_lo is not None and pool.live is not None
    a = prep.arrays
    args: dict[str, NativeArg] = {
        "total_tasks": tasks,
        "U": prep.units,
        "M": ng.num_states,
        "max_depth": ng.max_depth,
        "S": prep.codes,
        "O": prep.occurrences,
        "B": batch,
        "K": prep.max_count,
        "tilted": int(tilt_mode),
        "want_counts": int(want_counts),
        "want_grad": int(want_grad),
        "want_post": int(want_post),
        "u_tile_start": int(u_tile_start),
        "u_tile_len": int(u_tile_len if u_tile_len > 0 else prep.units),
        "zero_face": int(zero_face),
        "use_smem": int(use_smem),
        "max_L": prep.max_length,
        "null_unit": ng.null_unit,
        "base_null_prob": ng.base_null_prob,
        "offsets": a.offsets,
        "lengths": a.lengths,
        "run_ids": selected,
        "windows": a.windows,
        "occurrence": a.occurrence,
        "depth_offsets": ng.depth_offsets,
        "bo_parent": ng.bo_parent,
        "bo_weight": ng.bo_weight,
        "bo_child_offsets": ng.bo_child_offsets,
        "bo_children": ng.bo_children,
        "in_edge_offsets": ng.in_edge_offsets,
        "in_src": ng.in_src,
        "in_prob": ng.in_prob,
        "n_in_heavy": ng.n_in_heavy,
        "in_heavy_dst": ng.in_heavy_dst,
        "n_in_light": ng.n_in_light,
        "in_light_dst": ng.in_light_dst,
        "out_edge_offsets": ng.out_edge_offsets,
        "out_dst": ng.out_dst,
        "out_prob": ng.out_prob,
        "n_out_heavy": ng.n_out_heavy,
        "out_heavy_src": ng.out_heavy_src,
        "n_out_light": ng.n_out_light,
        "out_light_src": ng.out_light_src,
        "state_last_unit": ng.state_last_unit,
        "unit_state_offsets": ng.unit_state_offsets,
        "unit_states": ng.unit_states,
        "theta": th,
        "damp_in": damp_t,
        "lam_arr": lam_t,
        "null_prob_arr": null_prob_t,
        "work_a_tilde": pool.ngram_a_tilde,
        "work_sig": pool.sig,
        "work_sig_lo": pool.sig_lo,
        "work_live": pool.live,
        "work_global_tmp": pool.global_tmp,
        "counts": counts,
        "gradient": gradient,
        "posterior": posterior,
        "log_z_out": log_z,
        "pieces_out": pieces,
        "coverage_out": coverage,
        "null_grad_out": null_grad,
        "flags_out": flags,
    }
    launch(prep.device, "fast_ngram_e_step", workers, block_x, smem_bytes if use_smem else 0, args)


def _launch_ngram_probe(
    prep: FastPrepared,
    pool: WorkerScratch,
    *,
    tasks: int,
    batch: int,
    tilt_mode: int,
    selected: Tensor,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    log_z: Tensor,
    pieces: Tensor,
    variance: Tensor,
    flags: Tensor,
) -> None:
    ng = prep.ngram
    ring_w = prep.max_count + 1
    probe_doubles = (
        80 + 4 * ring_w + prep.max_count * prep.units + 3 * (prep.max_count + 2) * ng.num_states
    )
    smem_bytes = probe_doubles * 8
    static_smem = 256  # covers __shared__ int live_ring[24] (96 B) plus alignment
    use_smem = (smem_bytes + static_smem) <= max_shared_memory_bytes(prep.device)
    glob_per_w = 0 if use_smem else probe_doubles
    workers = recommended_workers(
        prep.device,
        (smem_bytes + static_smem) if use_smem else 32 * 1024,
        tasks,
        bytes_per_worker=glob_per_w * 8,
    )
    block_x = 128 if ng.num_states <= 512 else _BLOCK_THREADS
    need = 1 if use_smem else workers * probe_doubles
    if pool.probe_tmp is None or pool.probe_tmp.numel() < need:
        pool.probe_tmp = torch.empty(need, dtype=_F64, device=prep.device)
    a = prep.arrays
    args: dict[str, NativeArg] = {
        "total_tasks": tasks,
        "U": prep.units,
        "M": ng.num_states,
        "max_depth": ng.max_depth,
        "S": prep.codes,
        "O": prep.occurrences,
        "B": batch,
        "K": prep.max_count,
        "tilted": int(tilt_mode),
        "use_smem": int(use_smem),
        "null_unit": ng.null_unit,
        "base_null_prob": ng.base_null_prob,
        "offsets": a.offsets,
        "lengths": a.lengths,
        "run_ids": selected,
        "windows": a.windows,
        "occurrence": a.occurrence,
        "depth_offsets": ng.depth_offsets,
        "bo_child_offsets": ng.bo_child_offsets,
        "bo_children": ng.bo_children,
        "bo_weight": ng.bo_weight,
        "in_edge_offsets": ng.in_edge_offsets,
        "in_src": ng.in_src,
        "in_prob": ng.in_prob,
        "n_in_heavy": ng.n_in_heavy,
        "in_heavy_dst": ng.in_heavy_dst,
        "n_in_light": ng.n_in_light,
        "in_light_dst": ng.in_light_dst,
        "state_last_unit": ng.state_last_unit,
        "theta": th,
        "damp_in": damp_t,
        "lam_arr": lam_t,
        "null_prob_arr": null_prob_t,
        "work_global_tmp": pool.probe_tmp,
        "log_z_out": log_z,
        "pieces_out": pieces,
        "variance_out": variance,
        "flags_out": flags,
    }
    launch(prep.device, "fast_ngram_probe", workers, block_x, smem_bytes if use_smem else 0, args)


def _launch_ngram_logz(
    prep: FastPrepared,
    pool: WorkerScratch,
    *,
    tasks: int,
    batch: int,
    tilt_mode: int,
    selected: Tensor,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    log_z: Tensor,
    flags: Tensor,
) -> None:
    ng = prep.ngram
    ring_w = prep.max_count + 1
    logz_doubles = (
        80 + 3 * ring_w + prep.max_count * prep.units + (prep.max_count + 2) * ng.num_states
    )
    smem_bytes = logz_doubles * 8
    static_smem = 256
    use_smem = (smem_bytes + static_smem) <= max_shared_memory_bytes(prep.device)
    glob_per_w = 0 if use_smem else logz_doubles
    workers = recommended_workers(
        prep.device,
        (smem_bytes + static_smem) if use_smem else 32 * 1024,
        tasks,
        bytes_per_worker=glob_per_w * 8,
    )
    block_x = 128 if ng.num_states <= 512 else _BLOCK_THREADS
    need = 1 if use_smem else workers * logz_doubles
    if pool.probe_tmp is None or pool.probe_tmp.numel() < need:
        pool.probe_tmp = torch.empty(need, dtype=_F64, device=prep.device)
    a = prep.arrays
    args: dict[str, NativeArg] = {
        "total_tasks": tasks,
        "U": prep.units,
        "M": ng.num_states,
        "max_depth": ng.max_depth,
        "S": prep.codes,
        "O": prep.occurrences,
        "B": batch,
        "K": prep.max_count,
        "tilted": int(tilt_mode),
        "use_smem": int(use_smem),
        "null_unit": ng.null_unit,
        "base_null_prob": ng.base_null_prob,
        "offsets": a.offsets,
        "lengths": a.lengths,
        "run_ids": selected,
        "windows": a.windows,
        "occurrence": a.occurrence,
        "depth_offsets": ng.depth_offsets,
        "bo_child_offsets": ng.bo_child_offsets,
        "bo_children": ng.bo_children,
        "bo_weight": ng.bo_weight,
        "in_edge_offsets": ng.in_edge_offsets,
        "in_src": ng.in_src,
        "in_prob": ng.in_prob,
        "n_in_heavy": ng.n_in_heavy,
        "in_heavy_dst": ng.in_heavy_dst,
        "n_in_light": ng.n_in_light,
        "in_light_dst": ng.in_light_dst,
        "state_last_unit": ng.state_last_unit,
        "theta": th,
        "damp_in": damp_t,
        "lam_arr": lam_t,
        "null_prob_arr": null_prob_t,
        "work_global_tmp": pool.probe_tmp,
        "log_z_out": log_z,
        "flags_out": flags,
    }
    launch(prep.device, "fast_ngram_logz", workers, block_x, smem_bytes if use_smem else 0, args)


def _selected_run_ids_host(
    prep: FastPrepared, run_ids: Tensor | None, selected: Tensor
) -> tuple[int, ...]:
    if run_ids is None:
        return prep.arrays.all_run_ids_host
    arr = selected.detach().cpu().numpy()
    return tuple(int(arr[i]) for i in range(int(arr.size)))


def _rescue_flagged_lanes(
    prep: FastPrepared,
    pool: WorkerScratch,
    *,
    selected: Tensor,
    tilt_mode: int,
    want_grad: bool,
    want_post: bool,
    zero_face_slots: bool,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    counts: Tensor,
    gradient: Tensor,
    posterior: Tensor,
    log_z: Tensor,
    pieces: Tensor,
    coverage: Tensor,
    null_grad: Tensor,
    flags: Tensor,
) -> Tensor:
    bad_idx = torch.nonzero(((flags & 32) != 0).any(dim=0), as_tuple=False).flatten()
    nb = int(bad_idx.numel())
    if nb == 0:
        return bad_idx
    r_cnt = int(selected.numel())
    r_th = th.index_select(0, bad_idx).contiguous()
    r_damp = damp_t.index_select(0, bad_idx).contiguous() if tilt_mode != 0 else damp_t
    r_lam = lam_t.index_select(0, bad_idx).contiguous()
    r_np = null_prob_t.index_select(0, bad_idx).contiguous()
    r_cnts = torch.zeros((nb, prep.codes, prep.units), dtype=_F64, device=prep.device)
    r_grad = (
        torch.zeros((nb, prep.codes, prep.units), dtype=_F64, device=prep.device)
        if want_grad
        else gradient
    )
    r_post = (
        torch.zeros((nb, prep.occurrences, prep.units), dtype=_F64, device=prep.device)
        if want_post
        else posterior
    )
    r_lz = torch.empty((r_cnt, nb), dtype=_F64, device=prep.device)
    r_pc = torch.empty((r_cnt, nb), dtype=_F64, device=prep.device)
    r_cv = torch.empty((r_cnt, nb), dtype=_F64, device=prep.device)
    r_ng = torch.zeros((r_cnt, nb), dtype=_F64, device=prep.device)
    r_fl = torch.zeros((r_cnt, nb), dtype=_I32, device=prep.device)
    _launch_ngram_e_step(
        prep,
        pool,
        tasks=r_cnt * nb,
        batch=nb,
        tilt_mode=tilt_mode,
        want_counts=True,
        want_grad=want_grad,
        want_post=1 if want_post else 0,
        zero_face=zero_face_slots,
        selected=selected,
        th=r_th,
        damp_t=r_damp,
        lam_t=r_lam,
        null_prob_t=r_np,
        counts=r_cnts,
        gradient=r_grad,
        posterior=r_post,
        log_z=r_lz,
        pieces=r_pc,
        coverage=r_cv,
        null_grad=r_ng,
        flags=r_fl,
    )
    counts.index_copy_(0, bad_idx, r_cnts)
    if want_grad:
        gradient.index_copy_(0, bad_idx, r_grad)
    if want_post:
        posterior.index_copy_(0, bad_idx, r_post)
    log_z.index_copy_(1, bad_idx, r_lz)
    pieces.index_copy_(1, bad_idx, r_pc)
    coverage.index_copy_(1, bad_idx, r_cv)
    null_grad.index_copy_(1, bad_idx, r_ng)
    flags.index_copy_(1, bad_idx, r_fl)
    return bad_idx


def _run_e_step_kernels(
    prep: FastPrepared,
    pool: WorkerScratch,
    *,
    run_ids: Tensor | None,
    selected: Tensor,
    tasks: int,
    batch: int,
    tilt_mode: int,
    want_grad: bool,
    want_post: bool,
    zero_face_slots: bool,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    counts: Tensor,
    gradient: Tensor,
    posterior: Tensor,
    log_z: Tensor,
    pieces: Tensor,
    coverage: Tensor,
    null_grad: Tensor,
    flags: Tensor,
) -> None:
    compact = prep.ngram.compact
    if prep.device.type == "cuda" and compact is not None:
        if pool.tc_scratch is None:
            pool.tc_scratch = TensorCoreScratch()
        ok = tc_e_step(
            device=prep.device,
            compact=compact,
            scratch=pool.tc_scratch,
            selected_ids=_selected_run_ids_host(prep, run_ids, selected),
            all_lengths=prep.lengths,
            offsets_host=prep.arrays.offsets_host,
            windows=prep.arrays.windows,
            occurrence=prep.arrays.occurrence,
            units=prep.units,
            codes=prep.codes,
            occurrences=prep.occurrences,
            max_count=prep.max_count,
            batch=batch,
            tilted=tilt_mode,
            want_grad=want_grad,
            want_post=want_post,
            zero_face=zero_face_slots,
            th=th,
            damp_t=damp_t,
            lam_t=lam_t,
            null_prob_t=null_prob_t,
            counts=counts,
            gradient=gradient,
            posterior=posterior,
            log_z_out=log_z,
            pieces_out=pieces,
            coverage_out=coverage,
            null_grad_out=null_grad,
            flags_out=flags,
        )
        if not ok:
            _rescue_flagged_lanes(
                prep,
                pool,
                selected=selected,
                tilt_mode=tilt_mode,
                want_grad=want_grad,
                want_post=want_post,
                zero_face_slots=zero_face_slots,
                th=th,
                damp_t=damp_t,
                lam_t=lam_t,
                null_prob_t=null_prob_t,
                counts=counts,
                gradient=gradient,
                posterior=posterior,
                log_z=log_z,
                pieces=pieces,
                coverage=coverage,
                null_grad=null_grad,
                flags=flags,
            )
        return
    _launch_ngram_e_step(
        prep,
        pool,
        tasks=tasks,
        batch=batch,
        tilt_mode=tilt_mode,
        want_counts=True,
        want_grad=want_grad,
        want_post=1 if want_post else 0,
        zero_face=zero_face_slots,
        selected=selected,
        th=th,
        damp_t=damp_t,
        lam_t=lam_t,
        null_prob_t=null_prob_t,
        counts=counts,
        gradient=gradient,
        posterior=posterior,
        log_z=log_z,
        pieces=pieces,
        coverage=coverage,
        null_grad=null_grad,
        flags=flags,
    )


# === Public operations ===


@torch.no_grad()
def e_step(
    prep: FastPrepared,
    theta: Tensor,
    lam: float | Tensor = 0.0,
    *,
    tilt: Tensor | None = None,
    damp: Tensor | None = None,
    run_ids: Tensor | None = None,
    want_grad: bool = True,
    want_post: bool = True,
    zero_face_slots: bool = False,
    scratch: WorkerScratch | None = None,
    null_prob: float | Tensor | None = None,
    validate_inputs: bool = True,
) -> FastEvaluation:
    """Run one single-launch pure-FP64 fused forward-backward E-step across ``B`` keys.

    Args:
        prep: Prepared device factors and observation indices.
        theta: Coalesced FP64 key tensor shaped ``(B, S, U)`` (or ``(S, U)``).
        lam: Scalar or per-start ``(B,)`` piece log-weight multiplier.
        tilt: Optional FP64 occurrence penalties shaped ``(B, O, U)``.
        damp: Optional precomputed ``exp(-tilt)`` tensor avoiding repeated ``exp()`` calls.
        run_ids: Optional subset of passage indices (default all passages).
        want_grad: Accumulate pre-emission exact gradient ``(B, S, U)`` for KKT.
        want_post: Write occurrence posteriors ``(B, O, U)`` for PR1 updates.
        zero_face_slots: When True (requires ``want_post=True`` and ``run_ids=None``), write exact
            log unpenalized occurrence derivatives into ``theta == 0`` and ``null_prob == 0``
            posterior slots for exact Danskin water-filling in ``pr1_step(theta=...)``. A posterior
            tensor created with ``zero_face_slots=True`` is valid only for ``pr1_step`` with the
            same ``theta`` and ``null_prob``.
        scratch: Optional reusable persistent worker buffer pool.
        null_prob: Optional scalar or per-start ``(B,)`` null transition probability in
            ``[0.0, 1.0)`` for null-enabled n-gram models (defaults to ``lm.null_prior``).

    Returns:
        Exact counts, optional gradient/posterior, log partitions, expected pieces, coverage,
        and per-run ``null_gradient`` (``d log Z / d null_prob``) for null-enabled n-gram models.

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
        >>> runs = build_runs(["xx"], {"x": 0}, max_code_length=1, boundaries="hidden")
        >>> p = prepare_ngram(lm, runs, 1, device="cpu")
        >>> res = e_step(p, torch.ones((1, 1, 1), dtype=torch.float64))
        >>> round(res.counts.item(), 12), round(res.coverage.item(), 12)
        (2.0, 2.0)
    """
    if zero_face_slots and (not want_post or run_ids is not None):
        raise ValueError("zero_face_slots=True requires want_post=True and full-data run_ids=None")
    th = _check_theta(prep, theta)
    batch = th.shape[0]
    lam_t = _check_lam(prep, batch, lam)
    null_prob_t = _check_null_prob(prep, batch, null_prob, validate=validate_inputs)
    damp_t, tilt_mode = _check_tilt(prep, batch, tilt, damp)
    selected = _check_run_ids(prep, run_ids)
    r_sel = selected.numel()
    tasks = r_sel * batch

    pool = WorkerScratch() if scratch is None else scratch
    pool.bind(prep)

    counts = torch.zeros((batch, prep.codes, prep.units), dtype=_F64, device=prep.device)
    gradient = (
        torch.zeros_like(counts) if want_grad else torch.empty(1, dtype=_F64, device=prep.device)
    )
    posterior = (
        torch.zeros((batch, prep.occurrences, prep.units), dtype=_F64, device=prep.device)
        if want_post
        else torch.empty(1, dtype=_F64, device=prep.device)
    )
    log_z = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    pieces = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    coverage = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    has_ngram_null = prep.ngram.null_unit >= 0
    null_grad = torch.zeros((r_sel, batch), dtype=_F64, device=prep.device)
    flags = torch.zeros((r_sel, batch), dtype=_I32, device=prep.device)

    _run_e_step_kernels(
        prep,
        pool,
        run_ids=run_ids,
        selected=selected,
        tasks=tasks,
        batch=batch,
        tilt_mode=tilt_mode,
        want_grad=want_grad,
        want_post=want_post,
        zero_face_slots=zero_face_slots,
        th=th,
        damp_t=damp_t,
        lam_t=lam_t,
        null_prob_t=null_prob_t,
        counts=counts,
        gradient=gradient,
        posterior=posterior,
        log_z=log_z,
        pieces=pieces,
        coverage=coverage,
        null_grad=null_grad,
        flags=flags,
    )
    _check_flags(flags, selected)
    return FastEvaluation(
        log_z=log_z,
        counts=counts,
        gradient=gradient if want_grad else None,
        posterior=posterior if want_post else None,
        pieces=pieces,
        coverage=coverage,
        run_ids=selected,
        null_gradient=null_grad if has_ngram_null else None,
    )


@torch.no_grad()
def scalar_probe(
    prep: FastPrepared,
    theta: Tensor,
    lam: float | Tensor = 0.0,
    *,
    tilt: Tensor | None = None,
    damp: Tensor | None = None,
    run_ids: Tensor | None = None,
    scratch: WorkerScratch | None = None,
    allow_unexplained: bool = False,
    null_prob: float | Tensor | None = None,
    validate_inputs: bool = True,
) -> ScalarProbeResult:
    """Compute exact FP64 ``log_z``, ``E[pieces]`` and ``Var[pieces] = dE[pieces]/dlam``.

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
        >>> runs = build_runs(["xx"], {"x": 0, "xx": 1}, max_code_length=2, boundaries="hidden")
        >>> p = prepare_ngram(lm, runs, 2, device="cpu")
        >>> got = scalar_probe(p, torch.full((1, 2, 1), 0.5, dtype=torch.float64))
        >>> round(got.pieces.item(), 12), round(got.variance.item(), 12)
        (1.333333333333, 0.222222222222)
    """
    th = _check_theta(prep, theta)
    batch = th.shape[0]
    lam_t = _check_lam(prep, batch, lam)
    null_prob_t = _check_null_prob(prep, batch, null_prob, validate=validate_inputs)
    damp_t, tilt_mode = _check_tilt(prep, batch, tilt, damp)
    selected = _check_run_ids(prep, run_ids)
    r_sel = selected.numel()
    tasks = r_sel * batch

    log_z = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    pieces = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    variance = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    flags = torch.zeros((r_sel, batch), dtype=_I32, device=prep.device)

    pool = WorkerScratch() if scratch is None else scratch
    pool.bind(prep)
    _launch_ngram_probe(
        prep,
        pool,
        tasks=tasks,
        batch=batch,
        tilt_mode=tilt_mode,
        selected=selected,
        th=th,
        damp_t=damp_t,
        lam_t=lam_t,
        null_prob_t=null_prob_t,
        log_z=log_z,
        pieces=pieces,
        variance=variance,
        flags=flags,
    )
    _check_flags(flags, selected, allow_unexplained=allow_unexplained)
    return ScalarProbeResult(log_z=log_z, pieces=pieces, variance=variance, run_ids=selected)


@torch.no_grad()
def log_partition(
    prep: FastPrepared,
    theta: Tensor,
    lam: float | Tensor = 0.0,
    *,
    tilt: Tensor | None = None,
    damp: Tensor | None = None,
    run_ids: Tensor | None = None,
    scratch: WorkerScratch | None = None,
    allow_unexplained: bool = False,
    null_prob: float | Tensor | None = None,
    validate_inputs: bool = True,
) -> Tensor:
    """Compute exact FP64 per-run ``log_z`` via the lightweight ``m0``-only forward kernel.

    Uses 3x less shared memory and FLOPs than ``scalar_probe`` whenever piece moments are not
    needed (for example, unconstrained MDL trials and held-out validation scoring).

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "a")] * 4, ["a"], order=2)
        >>> runs = build_runs(["xx"], {"x": 0, "xx": 1}, max_code_length=2, boundaries="hidden")
        >>> p = prepare_ngram(lm, runs, 2, device="cpu")
        >>> th = torch.full((1, 2, 1), 0.5, dtype=torch.float64)
        >>> abs(log_partition(p, th).item() - scalar_probe(p, th).log_z.item()) < 1e-13
        True
    """
    th = _check_theta(prep, theta)
    batch = th.shape[0]
    lam_t = _check_lam(prep, batch, lam)
    null_prob_t = _check_null_prob(prep, batch, null_prob, validate=validate_inputs)
    damp_t, tilt_mode = _check_tilt(prep, batch, tilt, damp)
    selected = _check_run_ids(prep, run_ids)
    r_sel = selected.numel()
    tasks = r_sel * batch

    log_z = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    flags = torch.zeros((r_sel, batch), dtype=_I32, device=prep.device)

    pool = WorkerScratch() if scratch is None else scratch
    pool.bind(prep)
    compact = prep.ngram.compact
    if prep.device.type == "cuda" and compact is not None:
        if pool.tc_scratch is None:
            pool.tc_scratch = TensorCoreScratch()
        tc_log_partition(
            device=prep.device,
            compact=compact,
            scratch=pool.tc_scratch,
            selected_ids=_selected_run_ids_host(prep, run_ids, selected),
            all_lengths=prep.lengths,
            offsets_host=prep.arrays.offsets_host,
            windows=prep.arrays.windows,
            occurrence=prep.arrays.occurrence,
            units=prep.units,
            codes=prep.codes,
            occurrences=prep.occurrences,
            max_count=prep.max_count,
            batch=batch,
            tilted=tilt_mode,
            th=th,
            damp_t=damp_t,
            lam_t=lam_t,
            null_prob_t=null_prob_t,
            log_z_out=log_z,
            flags_out=flags,
        )
    else:
        _launch_ngram_logz(
            prep,
            pool,
            tasks=tasks,
            batch=batch,
            tilt_mode=tilt_mode,
            selected=selected,
            th=th,
            damp_t=damp_t,
            lam_t=lam_t,
            null_prob_t=null_prob_t,
            log_z=log_z,
            flags=flags,
        )
    _check_flags(flags, selected, allow_unexplained=allow_unexplained)
    return log_z


def _validate_pr1_tensors(
    prep: FastPrepared, tilt: Tensor, posterior: Tensor
) -> tuple[Tensor, Tensor, int]:
    if tilt.ndim != 3 or posterior.ndim != 3:
        raise ValueError("tilt and posterior must be 3D tensors shaped (B, O, U)")
    batch = tilt.shape[0]
    expected = (batch, prep.occurrences, prep.units)
    if tilt.shape != expected or posterior.shape != expected:
        raise ValueError(f"tilt and posterior must have shape {expected}")
    if tilt.dtype != _F64 or posterior.dtype != _F64:
        raise ValueError("tilt and posterior must have dtype torch.float64")
    if tilt.device != prep.device or posterior.device != prep.device:
        raise ValueError(f"tilt and posterior must reside on {prep.device}")
    return tilt.contiguous(), posterior.contiguous(), batch


def _validate_code_sigma(
    prep: FastPrepared, code_sigma: Tensor | None, *, validate: bool = True
) -> tuple[int, Tensor]:
    if code_sigma is None:
        return 0, torch.empty(1, dtype=_F64, device=prep.device)
    if code_sigma.shape != (prep.codes,) or code_sigma.dtype != _F64:
        raise ValueError(f"code_sigma must be float64 with shape ({prep.codes},)")
    if code_sigma.device != prep.device:
        raise ValueError(f"code_sigma must reside on {prep.device}")
    out = code_sigma.contiguous()
    if validate and bool((~torch.isfinite(out) | (out < 0.0)).any().item()):
        raise ValueError("code_sigma entries must be finite and nonnegative")
    return 1, out


def _validate_pr1_face_args(
    prep: FastPrepared,
    batch: int,
    theta: Tensor | None,
    null_prob: Tensor | None,
    precomputed_logits: bool,
    *,
    validate: bool = True,
) -> tuple[int, int, Tensor, Tensor]:
    if precomputed_logits and (theta is not None or null_prob is not None):
        raise ValueError("precomputed_logits=True cannot be combined with theta or null_prob")
    dummy = torch.empty(1, dtype=_F64, device=prep.device)
    if precomputed_logits:
        return 2, -1, dummy, dummy
    if theta is None:
        return 0, -1, dummy, dummy
    th_c = _check_theta(prep, theta)
    if th_c.shape[0] != batch:
        raise ValueError(f"theta batch ({th_c.shape[0]}) must match tilt batch ({batch})")
    if prep.ngram.null_unit >= 0:
        np_c = _check_null_prob(prep, batch, null_prob, validate=validate)
        return 1, prep.ngram.null_unit, th_c, np_c
    return 1, -1, th_c, dummy


@torch.no_grad()
def pr1_step(
    prep: FastPrepared,
    tilt: Tensor,
    posterior: Tensor,
    *,
    sigma: float | None = None,
    code_sigma: Tensor | None = None,
    theta: Tensor | None = None,
    null_prob: Tensor | None = None,
    precomputed_logits: bool = False,
    in_place: bool = False,
    validate_inputs: bool = True,
) -> PR1Result:
    """Compute one exact damped PR1 projection across all codes, units and keys in one launch.

    Args:
        prep: Prepared device factors and occurrence CSR tables.
        tilt: Current occurrence tilts ``(B, O, U)``.
        posterior: Occurrence posteriors ``(B, O, U)``, or log-scores on zero-face blocks when
            ``theta`` is supplied, or precomputed rolling logits when ``precomputed_logits=True``.
        sigma: Optional uniform dual budget overriding ``prep.sigma`` when ``code_sigma`` is None.
        code_sigma: Optional per-code nonnegative dual budget tensor shaped ``(S,)`` (for example,
            MDL code-length budgets ``log(U) + |e| * H_1(Sigma)``).
        theta: Optional key tensor ``(B, S, U)`` enabling exact undamped Danskin water-filling on
            zero-face ``theta == 0`` (and ``null_prob == 0``) blocks when ``posterior`` was built
            with ``e_step(..., zero_face_slots=True)``.
        null_prob: Optional per-start null probabilities ``(B,)`` paired with ``theta``.
        precomputed_logits: When True, treat finite entries in ``posterior`` as cached
            ``logit(clip(q)) + d_eval`` values (``-inf`` inactive) and apply damped projection.
        in_place: Overwrite ``tilt`` in place when True.

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "b")] * 4, ["a", "b"], order=2)
        >>> runs = build_runs(["xx"], {"x": 0}, max_code_length=1, boundaries="hidden")
        >>> p = prepare_ngram(lm, runs, 1, device="cpu")
        >>> z = torch.zeros((1, 2, 2), dtype=torch.float64)
        >>> out = pr1_step(p, z, z + 0.5, sigma=1.0)
        >>> out.next_tilt.shape, round(out.dual_gap.item(), 12)
        (torch.Size([1, 2, 2]), 0.25)
    """
    tilt_c, post_c, batch = _validate_pr1_tensors(prep, tilt, posterior)
    use_cs, cs_t = _validate_code_sigma(prep, code_sigma, validate=validate_inputs)
    pr1_mode, null_unit, th_c, np_c = _validate_pr1_face_args(
        prep, batch, theta, null_prob, precomputed_logits, validate=validate_inputs
    )
    tilt_out = tilt_c if in_place else torch.empty_like(tilt_c)
    budget = prep.sigma if sigma is None else float(sigma)
    per_key = prep.codes * prep.units
    max_batch = max(1, ((1 << 31) - 1) // max(1, per_key))
    dual_gap = torch.empty(batch, dtype=_F64, device=prep.device)
    dual_gap_sum = torch.empty(batch, dtype=_F64, device=prep.device)
    for start in range(0, batch, max_batch):
        end = min(batch, start + max_batch)
        sub_b = end - start
        sub_items = sub_b * per_key
        imbalance = torch.empty((sub_b, per_key), dtype=_F64, device=prep.device)
        args: dict[str, NativeArg] = {
            "total_items": sub_items,
            "B": sub_b,
            "S": prep.codes,
            "U": prep.units,
            "O": prep.occurrences,
            "sigma": budget,
            "use_code_sigma": use_cs,
            "code_sigma": cs_t,
            "pr1_mode": pr1_mode,
            "null_unit": null_unit,
            "theta": th_c[start:end].contiguous() if pr1_mode == 1 else th_c,
            "null_prob_arr": np_c[start:end].contiguous()
            if (pr1_mode == 1 and null_unit >= 0)
            else np_c,
            "code_offsets": prep.arrays.code_offsets,
            "code_occurrences": prep.arrays.code_occurrences,
            "tilt_in": tilt_c[start:end].contiguous(),
            "posterior": post_c[start:end].contiguous(),
            "tilt_out": tilt_out[start:end],
            "code_imbalance": imbalance,
        }
        launch(
            prep.device, "fast_pr1_project", sub_items, _BLOCK_THREADS, 0, args, elementwise=True
        )
        pos_imb = imbalance.clamp_min(0.0)
        dual_gap[start:end] = pos_imb.amax(dim=1) / float(prep.glyphs)
        dual_gap_sum[start:end] = pos_imb.sum(dim=1) / float(prep.glyphs)
    return PR1Result(next_tilt=tilt_out, dual_gap=dual_gap, dual_gap_sum=dual_gap_sum)


@torch.no_grad()
def pr1_step_tile(
    prep: FastPrepared,
    tilt: Tensor,
    posterior_tile: Tensor,
    *,
    u_start: int,
    u_tile: int,
    tilt_out: Tensor | None = None,
    sigma: float | None = None,
    code_sigma: Tensor | None = None,
    theta: Tensor | None = None,
    null_prob: Tensor | None = None,
    precomputed_logits: bool = False,
    validate_inputs: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run exact damped PR1 projection on unit tile ``[u_start, u_start + u_tile)``.

    Projects ``posterior_tile`` shaped ``(B, O, u_tile)`` directly into ``tilt_out``
    (dense ``(B, O, U)``) without ever allocating a full ``(B, O, U)`` posterior tensor.
    Returns ``(tilt_out, tile_dual_gap, tile_dual_gap_sum)``.

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "b")] * 4, ["a", "b"], order=2)
        >>> runs = build_runs(["xx"], {"x": 0}, max_code_length=1, boundaries="hidden")
        >>> p = prepare_ngram(lm, runs, 1, device="cpu")
        >>> z = torch.zeros((1, 2, 2), dtype=torch.float64)
        >>> out, dg, dgs = pr1_step_tile(p, z, z[:, :, :1] + 0.5, u_start=0, u_tile=1, sigma=1.0)
        >>> out.shape, round(dg.item(), 12)
        (torch.Size([1, 2, 2]), 0.25)
    """
    if u_start < 0 or u_tile < 1 or u_start + u_tile > prep.units:
        raise ValueError(f"Invalid unit tile [{u_start}, {u_start + u_tile}) for U={prep.units}")
    if tilt.ndim != 3 or posterior_tile.ndim != 3:
        raise ValueError("tilt and posterior_tile must be 3D tensors")
    batch = tilt.shape[0]
    if tilt.shape != (batch, prep.occurrences, prep.units) or tilt.dtype != _F64:
        raise ValueError(f"tilt must be float64 ({batch}, {prep.occurrences}, {prep.units})")
    if (
        posterior_tile.shape != (batch, prep.occurrences, u_tile)
        or posterior_tile.dtype != _F64
        or tilt.device != prep.device
        or posterior_tile.device != prep.device
    ):
        raise ValueError(f"posterior_tile must be float64 ({batch}, {prep.occurrences}, {u_tile})")
    tilt_c = tilt.contiguous()
    post_c = posterior_tile.contiguous()
    out_t = torch.empty_like(tilt_c) if tilt_out is None else tilt_out
    if out_t.shape != tilt_c.shape or out_t.dtype != _F64 or out_t.device != prep.device:
        raise ValueError("tilt_out must match tilt shape, dtype and device")
    use_cs, cs_t = _validate_code_sigma(prep, code_sigma, validate=validate_inputs)
    pr1_mode, null_unit, th_c, np_c = _validate_pr1_face_args(
        prep, batch, theta, null_prob, precomputed_logits, validate=validate_inputs
    )
    budget = prep.sigma if sigma is None else float(sigma)
    per_key = prep.codes * u_tile
    max_batch = max(1, ((1 << 31) - 1) // max(1, per_key))
    dual_gap = torch.empty(batch, dtype=_F64, device=prep.device)
    dual_gap_sum = torch.empty(batch, dtype=_F64, device=prep.device)
    for start in range(0, batch, max_batch):
        end = min(batch, start + max_batch)
        sub_b = end - start
        sub_items = sub_b * per_key
        imbalance = torch.empty((sub_b, per_key), dtype=_F64, device=prep.device)
        args: dict[str, NativeArg] = {
            "total_items": sub_items,
            "B": sub_b,
            "S": prep.codes,
            "U": prep.units,
            "O": prep.occurrences,
            "u_start": u_start,
            "u_tile": u_tile,
            "tilt_u_stride": prep.units,
            "tilt_u_offset": u_start,
            "sigma": budget,
            "use_code_sigma": use_cs,
            "code_sigma": cs_t,
            "pr1_mode": pr1_mode,
            "null_unit": null_unit,
            "theta": th_c[start:end].contiguous() if pr1_mode == 1 else th_c,
            "null_prob_arr": np_c[start:end].contiguous()
            if (pr1_mode == 1 and null_unit >= 0)
            else np_c,
            "code_offsets": prep.arrays.code_offsets,
            "code_occurrences": prep.arrays.code_occurrences,
            "tilt_in": tilt_c[start:end].contiguous(),
            "posterior_tile": post_c[start:end].contiguous(),
            "tilt_out": out_t[start:end],
            "code_imbalance": imbalance,
        }
        launch(
            prep.device,
            "fast_pr1_project_tile",
            sub_items,
            _BLOCK_THREADS,
            0,
            args,
            elementwise=True,
        )
        pos_imb = imbalance.clamp_min(0.0)
        dual_gap[start:end] = pos_imb.amax(dim=1) / float(prep.glyphs)
        dual_gap_sum[start:end] = pos_imb.sum(dim=1) / float(prep.glyphs)
    return out_t, dual_gap, dual_gap_sum


def should_tile_pr1(
    prep: FastPrepared,
    batch: int,
    *,
    post_budget_bytes: int = 256 * 1024 * 1024,
) -> bool:
    """Return True when dense ``(B, O, U)`` posteriors exceed ``post_budget_bytes``.

    Examples:
        >>> callable(should_tile_pr1)
        True
    """
    return int(batch) * prep.occurrences * prep.units * 8 > post_budget_bytes


def choose_pr1_tile_units(
    prep: FastPrepared,
    batch: int,
    *,
    tile_budget_bytes: int = 64 * 1024 * 1024,
    default_tile: int = 32,
) -> int:
    """Choose unit tile width ``J in [1, default_tile]`` fitting inside ``tile_budget_bytes``.

    Examples:
        >>> callable(choose_pr1_tile_units)
        True
    """
    per_u = max(1, int(batch) * prep.occurrences * 8)
    max_u = max(1, tile_budget_bytes // per_u)
    return max(1, min(prep.units, default_tile, max_u))


def _apply_tile_face_grad(
    prep: FastPrepared,
    *,
    th: Tensor,
    null_prob_t: Tensor,
    tilt_in: Tensor,
    tilt_out: Tensor,
    tile_view: Tensor,
    u0: int,
    u_len: int,
    want_grad: bool,
    gradient: Tensor,
    pieces: Tensor,
    null_grad: Tensor,
) -> bool:
    """Detect zero-face tilt changes and analytically refresh tile gradients without (B,O,U)."""
    u1 = u0 + u_len
    batch = th.shape[0]
    nu = prep.ngram.null_unit
    face_su = (th[:, :, u0:u1] == 0.0).clone()
    has_null_in_tile = nu >= u0 and nu < u1
    if has_null_in_tile:
        face_su[:, :, nu - u0] |= (null_prob_t == 0.0).unsqueeze(1)
    if not bool(face_su.any().item()):
        return False
    face_ou = face_su[:, prep.arrays.occ_codes, :]
    in_tile = tilt_in[:, :, u0:u1]
    out_tile = tilt_out[:, :, u0:u1]
    diff = (out_tile - in_tile).abs().masked_fill(~face_ou, 0.0)
    changed = bool((diff > 1e-12).any().item())
    if not changed or not want_grad:
        return changed
    valid = face_ou & torch.isfinite(tile_view)
    w_tile = torch.where(valid, tile_view - out_tile, 0.0)
    w_tile.exp_()
    w_tile.masked_fill_(~valid, 0.0)
    if nu >= 0:
        s_real = (1.0 - null_prob_t) / (1.0 - prep.ngram.base_null_prob)
        scale = s_real.view(-1, 1, 1).expand(-1, 1, u_len).clone()
        if has_null_in_tile:
            scale[:, 0, nu - u0] = null_prob_t
    else:
        scale = torch.ones((batch, 1, u_len), dtype=_F64, device=prep.device)
    g_face = torch.zeros((batch, prep.codes, u_len), dtype=_F64, device=prep.device)
    codes_exp = prep.arrays.occ_codes.view(1, -1, 1).expand(batch, -1, u_len)
    g_face.scatter_add_(1, codes_exp, w_tile * scale)
    gradient[:, :, u0:u1] = torch.where(face_su, g_face, gradient[:, :, u0:u1])
    if has_null_in_tile:
        zero_null = null_prob_t == 0.0
        if bool(zero_null.any().item()):
            th_n = th[:, prep.arrays.occ_codes, nu]
            tot_gn = (w_tile[:, :, nu - u0] * th_n).sum(dim=1)
            tot_real = pieces.sum(dim=0)
            null_grad[:, zero_null] = 0.0
            null_grad[0, zero_null] = tot_gn[zero_null] - tot_real[zero_null]
    return True


def _can_use_tc_saved_beta(prep: FastPrepared, batch: int) -> bool:
    if prep.device.type != "cuda" or prep.ngram.compact is None:
        return False
    _, _, num_chunks = tc_chunk_metrics(prep.lengths, batch)
    return num_chunks == 1


def _fill_post_tile_ngram(
    prep: FastPrepared,
    pool: WorkerScratch,
    *,
    selected: Tensor,
    batch: int,
    tilt_mode: int,
    u_start: int,
    u_tile: int,
    want_counts: bool,
    want_grad: bool,
    zero_face: bool,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    counts: Tensor,
    gradient: Tensor,
    post_tile: Tensor,
    log_z: Tensor,
    pieces: Tensor,
    coverage: Tensor,
    null_grad: Tensor,
    flags: Tensor,
) -> None:
    _launch_ngram_e_step(
        prep,
        pool,
        tasks=int(selected.numel()) * batch,
        batch=batch,
        tilt_mode=tilt_mode,
        want_counts=want_counts,
        want_grad=want_grad,
        want_post=2,
        u_tile_start=u_start,
        u_tile_len=u_tile,
        zero_face=zero_face,
        selected=selected,
        th=th,
        damp_t=damp_t,
        lam_t=lam_t,
        null_prob_t=null_prob_t,
        counts=counts,
        gradient=gradient,
        posterior=post_tile,
        log_z=log_z,
        pieces=pieces,
        coverage=coverage,
        null_grad=null_grad,
        flags=flags,
    )


def _rescue_tile_for_lanes(
    prep: FastPrepared,
    pool: WorkerScratch,
    *,
    selected: Tensor,
    bad_idx: Tensor,
    tilt_mode: int,
    u_start: int,
    u_tile: int,
    zero_face: bool,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    post_tile: Tensor,
) -> None:
    nb = int(bad_idx.numel())
    if nb == 0:
        return
    r_cnt = int(selected.numel())
    dummy = torch.empty(1, dtype=_F64, device=prep.device)
    r_post = torch.zeros((nb, prep.occurrences, u_tile), dtype=_F64, device=prep.device)
    r_lz = torch.empty((r_cnt, nb), dtype=_F64, device=prep.device)
    r_pc = torch.empty((r_cnt, nb), dtype=_F64, device=prep.device)
    r_cv = torch.empty((r_cnt, nb), dtype=_F64, device=prep.device)
    r_ng = torch.zeros((r_cnt, nb), dtype=_F64, device=prep.device)
    r_fl = torch.zeros((r_cnt, nb), dtype=_I32, device=prep.device)
    _fill_post_tile_ngram(
        prep,
        pool,
        selected=selected,
        batch=nb,
        tilt_mode=tilt_mode,
        u_start=u_start,
        u_tile=u_tile,
        want_counts=False,
        want_grad=False,
        zero_face=zero_face,
        th=th.index_select(0, bad_idx).contiguous(),
        damp_t=damp_t.index_select(0, bad_idx).contiguous() if tilt_mode != 0 else damp_t,
        lam_t=lam_t.index_select(0, bad_idx).contiguous(),
        null_prob_t=null_prob_t.index_select(0, bad_idx).contiguous(),
        counts=dummy,
        gradient=dummy,
        post_tile=r_post,
        log_z=r_lz,
        pieces=r_pc,
        coverage=r_cv,
        null_grad=r_ng,
        flags=r_fl,
    )
    _check_flags(r_fl, selected)
    post_tile.index_copy_(0, bad_idx, r_post)


@torch.no_grad()
def e_step_pr1_tiled(
    prep: FastPrepared,
    theta: Tensor,
    lam: float | Tensor,
    tilt: Tensor,
    *,
    tile_units: int = 32,
    sigma: float | None = None,
    code_sigma: Tensor | None = None,
    want_grad: bool = True,
    zero_face_slots: bool = False,
    apply_face_grad: bool = False,
    in_place: bool = False,
    scratch: WorkerScratch | None = None,
    null_prob: float | Tensor | None = None,
    validate_inputs: bool = True,
) -> tuple[FastEvaluation, PR1Result]:
    """Run exact FP64 E-step + PR1 update in unit tiles without allocating ``(B, O, U)`` posterior.

    On single-chunk CUDA Tensor-Core runs, executes ONE forward-backward DP pass with saved
    backward messages and sweeps ``tc_post_tile`` + ``fast_pr1_project_tile`` over unit tiles
    ``[u0, u0 + tile_units)``. On CPU or multi-chunk fallback runs, streams tiles through
    ``fast_ngram_e_step``. Produces exact FP64 parity with dense ``e_step`` + ``pr1_step``.

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> from cipher_methods.fast_gpu.sdk import build_runs
        >>> lm = build_ngram_lm([("a", "b")] * 4, ["a", "b"], order=2)
        >>> runs = build_runs(["xyxy"], {"x": 0, "y": 1}, max_code_length=1, boundaries="hidden")
        >>> p = prepare_ngram(lm, runs, 2, device="cpu")
        >>> th = torch.full((1, 2, 2), 0.5, dtype=torch.float64)
        >>> tl = torch.zeros((1, 4, 2), dtype=torch.float64)
        >>> ev, pr = e_step_pr1_tiled(p, th, 0.0, tl, tile_units=1)
        >>> ev.posterior is None and pr.next_tilt.shape == tl.shape
        True
    """
    th = _check_theta(prep, theta)
    batch = th.shape[0]
    lam_t = _check_lam(prep, batch, lam)
    null_prob_t = _check_null_prob(prep, batch, null_prob, validate=validate_inputs)
    tilt_c, tilt_mode = _check_tilt(prep, batch, tilt)
    selected = prep.arrays.all_run_ids
    r_sel = int(selected.numel())
    step_u = max(1, min(int(tile_units), prep.units))

    pool = WorkerScratch() if scratch is None else scratch
    pool.bind(prep)
    counts = torch.zeros((batch, prep.codes, prep.units), dtype=_F64, device=prep.device)
    gradient = (
        torch.zeros_like(counts) if want_grad else torch.empty(1, dtype=_F64, device=prep.device)
    )
    dummy = torch.empty(1, dtype=_F64, device=prep.device)
    log_z = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    pieces = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    coverage = torch.empty((r_sel, batch), dtype=_F64, device=prep.device)
    null_grad = torch.zeros((r_sel, batch), dtype=_F64, device=prep.device)
    flags = torch.zeros((r_sel, batch), dtype=_I32, device=prep.device)
    tilt_out = tilt_c if in_place else torch.empty_like(tilt_c)
    dual_gap = torch.zeros(batch, dtype=_F64, device=prep.device)
    dual_gap_sum = torch.zeros(batch, dtype=_F64, device=prep.device)
    face_changed = False
    post_tile = torch.empty((batch, prep.occurrences, step_u), dtype=_F64, device=prep.device)

    use_tc_saved = _can_use_tc_saved_beta(prep, batch)
    bad_idx = torch.empty(0, dtype=_I64, device=prep.device)
    if use_tc_saved:
        compact = prep.ngram.compact
        assert compact is not None
        if pool.tc_scratch is None:
            pool.tc_scratch = TensorCoreScratch()
        ok = tc_e_step(
            device=prep.device,
            compact=compact,
            scratch=pool.tc_scratch,
            selected_ids=prep.arrays.all_run_ids_host,
            all_lengths=prep.lengths,
            offsets_host=prep.arrays.offsets_host,
            windows=prep.arrays.windows,
            occurrence=prep.arrays.occurrence,
            units=prep.units,
            codes=prep.codes,
            occurrences=prep.occurrences,
            max_count=prep.max_count,
            batch=batch,
            tilted=tilt_mode,
            want_grad=want_grad,
            want_post=False,
            zero_face=False,
            save_beta_all=True,
            th=th,
            damp_t=tilt_c,
            lam_t=lam_t,
            null_prob_t=null_prob_t,
            counts=counts,
            gradient=gradient,
            posterior=dummy,
            log_z_out=log_z,
            pieces_out=pieces,
            coverage_out=coverage,
            null_grad_out=null_grad,
            flags_out=flags,
        )
        if not ok:
            bad_idx = _rescue_flagged_lanes(
                prep,
                pool,
                selected=selected,
                tilt_mode=tilt_mode,
                want_grad=want_grad,
                want_post=False,
                zero_face_slots=False,
                th=th,
                damp_t=tilt_c,
                lam_t=lam_t,
                null_prob_t=null_prob_t,
                counts=counts,
                gradient=gradient,
                posterior=dummy,
                log_z=log_z,
                pieces=pieces,
                coverage=coverage,
                null_grad=null_grad,
                flags=flags,
            )
        _check_flags(flags, selected)

    for u0 in range(0, prep.units, step_u):
        u_len = min(step_u, prep.units - u0)
        tile_view = (
            post_tile
            if u_len == step_u
            else torch.empty((batch, prep.occurrences, u_len), dtype=_F64, device=prep.device)
        )
        tile_view.zero_()
        if use_tc_saved:
            compact = prep.ngram.compact
            assert compact is not None and pool.tc_scratch is not None
            tc_fill_post_tile(
                device=prep.device,
                compact=compact,
                scratch=pool.tc_scratch,
                windows=prep.arrays.windows,
                occurrence=prep.arrays.occurrence,
                units=prep.units,
                codes=prep.codes,
                occurrences=prep.occurrences,
                max_count=prep.max_count,
                batch=batch,
                u_start=u0,
                u_tile=u_len,
                tilted=tilt_mode,
                zero_face=zero_face_slots,
                th=th,
                damp_t=tilt_c,
                lam_t=lam_t,
                null_prob_t=null_prob_t,
                post_tile=tile_view,
                flags_out=flags,
            )
            if bad_idx.numel() > 0:
                _rescue_tile_for_lanes(
                    prep,
                    pool,
                    selected=selected,
                    bad_idx=bad_idx,
                    tilt_mode=tilt_mode,
                    u_start=u0,
                    u_tile=u_len,
                    zero_face=zero_face_slots,
                    th=th,
                    damp_t=tilt_c,
                    lam_t=lam_t,
                    null_prob_t=null_prob_t,
                    post_tile=tile_view,
                )
            _check_flags(flags, selected)
        else:
            first_tile = u0 == 0
            tile_flags = flags if first_tile else torch.zeros_like(flags)
            _fill_post_tile_ngram(
                prep,
                pool,
                selected=selected,
                batch=batch,
                tilt_mode=tilt_mode,
                u_start=u0,
                u_tile=u_len,
                want_counts=first_tile,
                want_grad=want_grad and first_tile,
                zero_face=zero_face_slots,
                th=th,
                damp_t=tilt_c,
                lam_t=lam_t,
                null_prob_t=null_prob_t,
                counts=counts if first_tile else dummy,
                gradient=gradient if (want_grad and first_tile) else dummy,
                post_tile=tile_view,
                log_z=log_z if first_tile else torch.empty_like(log_z),
                pieces=pieces if first_tile else torch.empty_like(pieces),
                coverage=coverage if first_tile else torch.empty_like(coverage),
                null_grad=null_grad if first_tile else torch.zeros_like(null_grad),
                flags=tile_flags,
            )
            _check_flags(tile_flags, selected)
        _, tile_dg, tile_dgs = pr1_step_tile(
            prep,
            tilt_c,
            tile_view,
            u_start=u0,
            u_tile=u_len,
            tilt_out=tilt_out,
            sigma=sigma,
            code_sigma=code_sigma,
            theta=th if zero_face_slots else None,
            null_prob=null_prob_t if (zero_face_slots and prep.ngram.null_unit >= 0) else None,
            validate_inputs=validate_inputs and (u0 == 0),
        )
        dual_gap = torch.maximum(dual_gap, tile_dg)
        dual_gap_sum = dual_gap_sum + tile_dgs
        if zero_face_slots and apply_face_grad:
            tile_changed = _apply_tile_face_grad(
                prep,
                th=th,
                null_prob_t=null_prob_t,
                tilt_in=tilt_c,
                tilt_out=tilt_out,
                tile_view=tile_view,
                u0=u0,
                u_len=u_len,
                want_grad=want_grad,
                gradient=gradient,
                pieces=pieces,
                null_grad=null_grad,
            )
            face_changed = face_changed or tile_changed

    ev = FastEvaluation(
        log_z=log_z,
        counts=counts,
        gradient=gradient if want_grad else None,
        posterior=None,
        pieces=pieces,
        coverage=coverage,
        run_ids=selected,
        null_gradient=null_grad if prep.ngram.null_unit >= 0 else None,
    )
    pr = PR1Result(
        next_tilt=tilt_out,
        dual_gap=dual_gap,
        dual_gap_sum=dual_gap_sum,
        face_changed=face_changed,
    )
    return ev, pr


@torch.no_grad()
def kkt_gap(
    theta: Tensor,
    gradient: Tensor,
    glyphs: int,
    *,
    full_row_mass: Tensor | None = None,
    pin_mask: Tensor | None = None,
) -> Tensor:
    """Compute exact per-key simplex KKT stationarity gap in ``(B, S, U)`` layout.

    Examples:
        >>> th = torch.tensor([[[0.5], [0.5]]], dtype=torch.float64)
        >>> gr = torch.tensor([[[2.0], [4.0]]], dtype=torch.float64)
        >>> round(kkt_gap(th, gr, 2).item(), 12)
        0.5
    """
    if pin_mask is None:
        maximum = gradient.amax(dim=1).clamp_min(0.0)  # (B, U)
        gap = (theta * (maximum.unsqueeze(1) - gradient)).sum(dim=1)  # (B, U)
    else:
        pm = pin_mask.to(device=theta.device, dtype=torch.bool).unsqueeze(0)
        grad_allowed = gradient.masked_fill(~pm, -math.inf)
        maximum = grad_allowed.amax(dim=1).clamp_min(0.0)
        diff = torch.where(pm, maximum.unsqueeze(1) - gradient, 0.0)
        gap = (theta * diff).sum(dim=1)
    mass = torch.ones_like(maximum) if full_row_mass is None else full_row_mass
    missing = (mass - theta.sum(dim=1)).clamp_min(0.0)
    gap = gap + missing * maximum
    return gap.amax(dim=1) / float(glyphs)


@torch.no_grad()
def null_kkt_gap(
    null_prob: Tensor,
    null_gradient: Tensor,
    glyphs: int,
    max_null_fraction: float,
) -> Tensor:
    """Compute exact per-key box Frank-Wolfe KKT gap for ``null_prob`` on ``[0, max_null]``.

    Args:
        null_prob: Current per-start null probabilities shaped ``(B,)``.
        null_gradient: Exact per-start derivatives ``d log Z / d null_prob`` shaped ``(B,)``.
        glyphs: Total training glyphs used for per-glyph normalization.
        max_null_fraction: Upper box ceiling ``p_max`` in ``(0, 0.5]``.

    Returns:
        Nonnegative per-start box KKT stationarity gaps shaped ``(B,)``.

    Examples:
        >>> p = torch.tensor([0.0, 0.5, 0.2], dtype=torch.float64)
        >>> g = torch.tensor([-2.0, 3.0, 4.0], dtype=torch.float64)
        >>> [round(x, 6) for x in null_kkt_gap(p, g, 10, 0.5).tolist()]
        [0.0, 0.0, 0.12]
    """
    up = null_gradient * (float(max_null_fraction) - null_prob)
    down = null_gradient * (-null_prob)
    return torch.maximum(up, down).clamp_min(0.0) / float(glyphs)
