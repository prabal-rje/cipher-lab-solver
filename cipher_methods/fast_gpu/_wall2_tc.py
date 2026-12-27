"""Rectangular ``(C, Q)`` Char-Trie + Wall 2 (M1-M4) Tensor-Core & C++17 GPU/Host engine.

Executes the exact compiled ``w2_*`` CUDA/C++17 kernels from ``kernels.cu`` paired with
8-aligned FP64 matrix multiplications (``cublasDgemm_v2`` on CUDA, ``torch.mm`` on CPU host
emulation) under the Rounds 1-5 two-mode arrival policy, greedy chunking, byte admission,
and whole-start log-domain rescue with bounded ``O(L * C)`` host witnesses.

File map:
- CUDA C++ driver & thread-safe handle: ``_w2_tc_driver``, ``_W2_CUDA_LOCK``.
- Operator, batch packers, chunking & byte admission: ``Wall2CompactOperator``,
  ``build_wall2_compact_operator``, ``Wall2BatchData``, ``prepare_wall2_batch``,
  ``choose_wall2_arrival_mode``, ``admit_wall2_wave_size``, ``build_wall2_code_occ_csr``.
- Validation & log-domain rescue helpers: ``Wall2TileRescueNeeded``, ``_validate_w2_inputs``,
  ``_rescue_suspect_starts``.
- Batched inference & tiled PR1 projection: ``Wall2BatchParams``, ``Wall2BatchEvaluation``,
  ``Wall2BatchProbe``, ``w2_tc_e_step``, ``w2_tc_post_tile``, ``w2_tc_probe``,
  ``w2_pr1_project_tile``.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import subprocess
import sys
import tempfile
import threading
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any, Final, Literal

from attrs import define

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ._native import NativeArg, cache_directory, cuda_function, cxx_compiler, launch
from ._tensor_core import find_cublas_library
from ._wall2_logspace import (
    Wall2LogspaceRunWitness,
    wall2_e_step_logspace,
    wall2_post_tile_logspace,
    wall2_probe_logspace,
    wall2_structural_reachability,
)
from .char_trie import CompiledReadingOperator, EscapeMode
from .ngram import MAX_WIDTH
from .wall2_model import Wall2Params, Wall2Run

type ArrivalMode = Literal["auto", "saved", "ring"]
type ResolvedArrivalMode = Literal["saved", "ring"]
type LogspaceRescueMode = Literal["logspace", "refuse"]

MAX_CHUNK_ROWS: Final[int] = 1_600_000
_F64 = torch.float64
_I64 = torch.int64
_I32 = torch.int32
_BLOCK_THREADS = 128
_SMEM_W2_FWD = 160 * 8  # 1,280 B (< 2 KiB, independent of C, Q, U)
_SMEM_W2_BWD = 232 * 8  # 1,856 B (< 2 KiB, independent of C, Q, U)
_SMEM_W2_NORM = 80 * 8  # 640 B
_SMEM_W2_POST = 136 * 8  # 1,088 B
_SAVED_Q_CAP = 512
_COMPILE_TIMEOUT = 120
_W2_CUDA_LOCK = threading.Lock()


class Wall2TileRescueNeeded(RuntimeError):
    """Raised when ``w2_tc_post_tile`` detects a new runtime error on non-rescued starts."""

    def __init__(self, failed_starts: tuple[int, ...], message: str = "") -> None:
        self.failed_starts = failed_starts
        super().__init__(
            message or f"w2_tc_post_tile requires log-domain rescue on starts {failed_starts}"
        )


class Wall2RescueRefused(ArithmeticError):
    """Raised when ``rescue='refuse'`` blocks host CPU log-space fallback."""


# === CUDA C++ driver ===


_W2_CPP_DRIVER_SRC = r"""
#include <cstdint>
#include <dlfcn.h>

typedef long long I;
typedef int (*cuLaunchKernel_t)(
    void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
    unsigned, void*, void**, void**);
typedef int (*cublasCreate_t)(void**);
typedef int (*cublasSetStream_t)(void*, void*);
typedef int (*cublasDgemm_t)(
    void*, int, int, int, int, int,
    const double*, const double*, int,
    const double*, int,
    const double*, double*, int);

static cuLaunchKernel_t p_cuLaunchKernel = nullptr;
static cublasDgemm_t p_cublasDgemm = nullptr;
static cublasSetStream_t p_cublasSetStream = nullptr;
static void* g_cublas = nullptr;

extern "C" int w2_driver_init(const char* cublas_path) {
    void* libcuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!libcuda) return -1;
    p_cuLaunchKernel = (cuLaunchKernel_t)dlsym(libcuda, "cuLaunchKernel");
    if (!p_cuLaunchKernel) return -2;
    void* libcb = dlopen(cublas_path, RTLD_LAZY | RTLD_GLOBAL);
    if (!libcb) return -3;
    auto p_create = (cublasCreate_t)dlsym(libcb, "cublasCreate_v2");
    p_cublasSetStream = (cublasSetStream_t)dlsym(libcb, "cublasSetStream_v2");
    p_cublasDgemm = (cublasDgemm_t)dlsym(libcb, "cublasDgemm_v2");
    if (!p_create || !p_cublasSetStream || !p_cublasDgemm) return -4;
    if (!g_cublas) {
        int st = p_create(&g_cublas);
        if (st != 0) return -100 - st;
    }
    return 0;
}

static inline int row_dgemm(
    int m, int n, int k, double alpha,
    const double* A, const double* B, double beta, double* C
) {
    return p_cublasDgemm(g_cublas, 0, 0, n, m, k, &alpha, B, n, A, k, &beta, C, n);
}

extern "C" int w2_run_estep_chunk(
    void* fn_init0, void* fn_fwd, void* fn_end, void* fn_bwd, void* fn_norm, void* stream,
    int max_L, int B, int U, int U_lex, int C, int C_pad, int Q, int Q_pad, int S, int O, int K,
    int tilted, int want_grad, int want_post, int zero_face,
    int null_unit, int space_unit, int has_space,
    int ring_w, int save_a_slots, int save_beta_all, int stride_pos,
    int smem_fwd, int smem_bwd, int smem_norm,
    const int* n_act_by_p, const int* n_trans_by_p, const int* end_off,
    void* run_offsets, void* run_lengths, void* windows, void* occurrence, void* escape_probs,
    void* slot_unit, void* slot_dst, void* unit_slot_offsets,
    void* dst_slot_offsets, void* dst_slot_indices, void* ctx_ends_space,
    void* sp_out_off, void* sp_out_col, void* sp_out_val,
    void* sp_in_off, void* sp_in_src, void* sp_in_val,
    void* theta, void* damp_in, void* eff_w, void* inv_z, void* g_vec, void* n_vec,
    void* r0_arr, void* r1_arr, void* p_mark_arr, void* s_esc_arr, void* lam_arr,
    double* a_slots_buf, double* a_slots_cur, double* alpha_all, double* f_lex_d_all,
    void* sig_all, void* sig_lo_all, void* live_all,
    void* lz_hi, void* lz_lo, void* beta_ring, void* tau_ring, void* tau_lo_ring, void* bs_live,
    double* b_slots, double* b_raw, void* b_null_esc, void* ref_hi, void* ref_lo,
    void* counts, void* grad, void* post, void* unit_counts, void* d_w_pos,
    void* lex_dep, void* b_scalars, void* p_acc, void* c_acc, void* flags_out,
    const double* P0, const double* P0_T, void* end_locs_dev
) {
    int st_s = p_cublasSetStream(g_cublas, stream);
    if (st_s != 0) return -150 - st_s;
    void* i0a[] = {
        &stride_pos, &B, &C, &C_pad, &has_space,
        &sp_in_off, &sp_in_src, &sp_in_val,
        &inv_z, &g_vec, &p_mark_arr,
        &alpha_all, &f_lex_d_all, &sig_all, &sig_lo_all, &live_all, &flags_out
    };
    int st = p_cuLaunchKernel(
        fn_init0, (unsigned)stride_pos, 1, 1, 128, 1, 1, 0, stream, i0a, nullptr
    );
    if (st != 0) return st;
    int n_tr0 = n_trans_by_p[0];
    if (n_tr0 > 0 && Q > 0) {
        st = row_dgemm(n_tr0, Q_pad, C_pad, 1.0, f_lex_d_all, P0_T, 0.0, a_slots_buf);
        if (st != 0) return -200 - st;
    }
    int save_alpha_all = 1, N_act = 0, p = 0;
    void* fa[] = {
        &N_act, &p, &B, &U, &U_lex, &C, &C_pad, &Q, &Q_pad, &S, &O, &K,
        &tilted, &null_unit, &has_space, &ring_w, &save_a_slots, &save_alpha_all, &stride_pos,
        &run_offsets, &run_lengths, &windows, &occurrence, &escape_probs,
        &slot_unit, &dst_slot_offsets, &dst_slot_indices,
        &sp_in_off, &sp_in_src, &sp_in_val,
        &theta, &damp_in, &eff_w, &inv_z, &g_vec, &n_vec, &p_mark_arr, &s_esc_arr, &lam_arr,
        &a_slots_buf, &alpha_all, &f_lex_d_all, &sig_all, &sig_lo_all, &live_all, &flags_out
    };
    for (p = 1; p <= max_L; ++p) {
        N_act = n_act_by_p[p];
        st = p_cuLaunchKernel(
            fn_fwd, (unsigned)N_act, 1, 1, 128, 1, 1, (unsigned)smem_fwd, stream, fa, nullptr
        );
        if (st != 0) return st;
        int n_tr = n_trans_by_p[p];
        if (n_tr > 0 && Q > 0) {
            int as_slot = save_a_slots ? p : (p % ring_w);
            st = row_dgemm(
                n_tr, Q_pad, C_pad, 1.0,
                f_lex_d_all + (I)p * stride_pos * C_pad,
                P0_T, 0.0,
                a_slots_buf + (I)as_slot * stride_pos * Q_pad
            );
            if (st != 0) return -210 - st;
        }
    }
    int eb = end_off[max_L], ee = end_off[max_L + 1];
    if (ee > eb) {
        int ne = ee - eb, ep = max_L;
        void* ea[] = {
            &ne, &eb, &ep, &B, &C, &C_pad, &ring_w, &save_beta_all, &stride_pos,
            &end_locs_dev, &sig_all, &sig_lo_all, &live_all,
            &lz_hi, &lz_lo, &beta_ring, &tau_ring, &tau_lo_ring, &bs_live, &flags_out
        };
        st = p_cuLaunchKernel(fn_end, (unsigned)(ne * B), 1, 1, 128, 1, 1, 0, stream, ea, nullptr);
        if (st != 0) return st;
    }
    double* a_src_bwd = save_a_slots ? a_slots_buf : a_slots_cur;
    void* ba[] = {
        &N_act, &p, &B, &U, &U_lex, &C, &C_pad, &Q, &Q_pad, &S, &O, &K,
        &tilted, &want_grad, &want_post, &zero_face, &null_unit, &space_unit,
        &ring_w, &save_a_slots, &save_beta_all, &stride_pos,
        &run_offsets, &run_lengths, &windows, &occurrence, &escape_probs,
        &slot_unit, &slot_dst, &unit_slot_offsets, &ctx_ends_space,
        &theta, &damp_in, &eff_w, &n_vec, &r0_arr, &r1_arr, &p_mark_arr, &s_esc_arr, &lam_arr,
        &a_src_bwd, &alpha_all, &sig_all, &sig_lo_all, &live_all, &lz_hi, &lz_lo,
        &beta_ring, &tau_ring, &tau_lo_ring, &bs_live,
        &b_slots, &b_null_esc, &ref_hi, &ref_lo,
        &counts, &grad, &post, &unit_counts, &d_w_pos, &b_scalars, &p_acc, &c_acc, &flags_out
    };
    void* na[] = {
        &N_act, &p, &B, &C, &C_pad, &has_space, &ring_w, &save_beta_all, &stride_pos,
        &ctx_ends_space, &sp_out_off, &sp_out_col, &sp_out_val,
        &sp_in_off, &sp_in_src, &sp_in_val,
        &inv_z, &g_vec, &r0_arr, &r1_arr, &p_mark_arr, &s_esc_arr, &lam_arr,
        &alpha_all, &sig_all, &sig_lo_all, &live_all, &lz_hi, &lz_lo,
        &b_raw, &b_null_esc, &ref_hi, &ref_lo,
        &beta_ring, &tau_ring, &tau_lo_ring, &bs_live, &lex_dep, &b_scalars, &flags_out
    };
    for (p = max_L - 1; p >= 0; --p) {
        N_act = n_trans_by_p[p];
        if (N_act > 0) {
            if (!save_a_slots && Q > 0) {
                st = row_dgemm(
                    N_act, Q_pad, C_pad, 1.0,
                    f_lex_d_all + (I)p * stride_pos * C_pad, P0_T, 0.0, a_slots_cur
                );
                if (st != 0) return -220 - st;
            }
            st = p_cuLaunchKernel(
                fn_bwd, (unsigned)N_act, 1, 1, 128, 1, 1, (unsigned)smem_bwd, stream, ba, nullptr
            );
            if (st != 0) return st;
            if (Q > 0) {
                st = row_dgemm(N_act, C_pad, Q_pad, 1.0, b_slots, P0, 0.0, b_raw);
                if (st != 0) return -230 - st;
            }
            st = p_cuLaunchKernel(
                fn_norm, (unsigned)N_act, 1, 1, 128, 1, 1, (unsigned)smem_norm, stream, na, nullptr
            );
            if (st != 0) return st;
        }
        eb = end_off[p]; ee = end_off[p + 1];
        if (ee > eb) {
            int ne = ee - eb, ep = p;
            void* ea[] = {
                &ne, &eb, &ep, &B, &C, &C_pad, &ring_w, &save_beta_all, &stride_pos,
                &end_locs_dev, &sig_all, &sig_lo_all, &live_all,
                &lz_hi, &lz_lo, &beta_ring, &tau_ring, &tau_lo_ring, &bs_live, &flags_out
            };
            st = p_cuLaunchKernel(
                fn_end, (unsigned)(ne * B), 1, 1, 128, 1, 1, 0, stream, ea, nullptr
            );
            if (st != 0) return st;
        }
    }
    return 0;
}
"""

_W2_ESTEP_ARGTYPES: Final[list[Any]] = (
    [ct.c_void_p] * 6 + [ct.c_int] * 25 + [ct.c_void_p] * 62
)


def _build_w2_driver_so(binary: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="fast-gpu-w2-", dir=binary.parent) as work:
        cpp, output = Path(work) / "w2_drv.cpp", Path(work) / binary.name
        cpp.write_text(_W2_CPP_DRIVER_SRC)
        link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        cmd = [
            cxx_compiler(), "-std=c++17", "-O3", "-fPIC", link, str(cpp), "-o", str(output), "-ldl"
        ]
        proc = subprocess.run(
            cmd, check=False, capture_output=True, text=True, timeout=_COMPILE_TIMEOUT
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Wall 2 C++ driver compilation failed:\n{proc.stderr}")
        os.replace(output, binary)


@cache
def _w2_tc_driver() -> Any:  # Any: ctypes CDLL wrapper at foreign-function boundary
    folder = cache_directory()
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(_W2_CPP_DRIVER_SRC.encode("utf-8")).hexdigest()[:16]
    binary = folder / f"fast-gpu-w2-{digest}.so"
    if not binary.exists():
        if fcntl is not None:
            with (folder / "fast-gpu-w2.lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not binary.exists():
                    _build_w2_driver_so(binary)
        else:
            _build_w2_driver_so(binary)
    lib = ct.CDLL(str(binary))
    lib.w2_driver_init.argtypes = [ct.c_char_p]
    lib.w2_driver_init.restype = ct.c_int
    lib.w2_run_estep_chunk.argtypes = _W2_ESTEP_ARGTYPES
    lib.w2_run_estep_chunk.restype = ct.c_int
    status = int(lib.w2_driver_init(find_cublas_library().encode("utf-8")))
    if status != 0:
        raise RuntimeError(f"w2_driver_init failed with status {status}")
    return lib


# === Operator, batch packers, chunking & byte admission ===


@define(frozen=True, slots=True)
class Wall2CompactOperator:
    """8-aligned static shared ``(C_pad, Q_pad)`` operator and sparse ``T_space`` on device."""

    op: CompiledReadingOperator
    device: torch.device
    c_cnt: int
    c_pad: int
    q_cnt: int
    q_pad: int
    u_lex: int
    u_total: int
    space_unit: int
    null_unit: int
    p0: Tensor  # (Q_pad, C_pad)
    p0_t: Tensor  # (C_pad, Q_pad)
    a_unit: Tensor  # (U_lex, C)
    is_multi_unit: Tensor  # (U_lex,) bool
    slot_unit: Tensor  # (Q,) int32
    slot_dst: Tensor  # (Q,) int32
    unit_slot_offsets: Tensor  # (U_lex + 1,) int32
    dst_slot_offsets: Tensor  # (C + 1,) int32
    dst_slot_indices: Tensor  # (Q,) int32
    ctx_ends_space: Tensor  # (C,) int32
    sp_out_off: Tensor  # (C + 1,) int32
    sp_out_col: Tensor  # (nnz,) int32
    sp_out_val: Tensor  # (nnz,) float64
    sp_in_off: Tensor  # (C + 1,) int32
    sp_in_src: Tensor  # (nnz,) int32
    sp_in_val: Tensor  # (nnz,) float64


def _canonical_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and str(dev) == "cuda":
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return dev


def _pack_sparse_t_space(
    t_space: np.ndarray, device: torch.device
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    c_cnt = int(t_space.shape[0])
    out_off = [0]
    out_col: list[int] = []
    out_val: list[float] = []
    in_buckets: list[list[tuple[int, float]]] = [[] for _ in range(c_cnt)]
    for h in range(c_cnt):
        cols = np.flatnonzero(t_space[h] > 0.0)
        for d in cols.tolist():
            v = float(t_space[h, d])
            out_col.append(int(d))
            out_val.append(v)
            in_buckets[int(d)].append((h, v))
        out_off.append(len(out_col))
    in_off = [0]
    in_src: list[int] = []
    in_val: list[float] = []
    for d in range(c_cnt):
        for h, v in in_buckets[d]:
            in_src.append(h)
            in_val.append(v)
        in_off.append(len(in_src))
    if not out_col:
        out_col, out_val = [0], [0.0]
        in_src, in_val = [0], [0.0]
    return (
        torch.tensor(out_off, dtype=_I32, device=device),
        torch.tensor(out_col, dtype=_I32, device=device),
        torch.tensor(out_val, dtype=_F64, device=device),
        torch.tensor(in_off, dtype=_I32, device=device),
        torch.tensor(in_src, dtype=_I32, device=device),
        torch.tensor(in_val, dtype=_F64, device=device),
    )


def build_wall2_compact_operator(
    op: CompiledReadingOperator, device: torch.device | str = "cpu"
) -> Wall2CompactOperator:
    """Pack ``CompiledReadingOperator`` into 8-aligned GPU/host tensors.

    Examples:
        >>> from cipher_methods.fast_gpu.char_trie import (
        ...     build_char_trie_lm, compile_reading_operator,
        ... )
        >>> lm = build_char_trie_lm(["aba", "bab"] * 6, order=2, max_contexts=16)
        >>> op = compile_reading_operator(lm, ["a", "b", "ab"])
        >>> cop = build_wall2_compact_operator(op, "cpu")
        >>> cop.c_pad % 8 == 0 and cop.q_pad % 8 == 0
        True
    """
    dev = _canonical_device(device)
    c_cnt, q_cnt = op.num_contexts, op.num_slots
    c_pad = ((c_cnt + 7) // 8) * 8
    q_pad = max(8, ((q_cnt + 7) // 8) * 8)
    p0_pad = np.zeros((q_pad, c_pad), dtype=np.float64)
    if q_cnt > 0:
        p0_pad[:q_cnt, :c_cnt] = op.p0
    p0_t = torch.tensor(p0_pad, dtype=_F64, device=dev)
    sp_out_off, sp_out_col, sp_out_val, sp_in_off, sp_in_src, sp_in_val = _pack_sparse_t_space(
        op.t_space, dev
    )
    return Wall2CompactOperator(
        op=op,
        device=dev,
        c_cnt=c_cnt,
        c_pad=c_pad,
        q_cnt=q_cnt,
        q_pad=q_pad,
        u_lex=op.num_lexical_units,
        u_total=op.num_units,
        space_unit=op.space_unit,
        null_unit=op.null_unit,
        p0=p0_t,
        p0_t=p0_t.t().contiguous(),
        a_unit=torch.tensor(op.a_unit, dtype=_F64, device=dev),
        is_multi_unit=torch.tensor(op.is_multi_unit, dtype=torch.bool, device=dev),
        slot_unit=torch.tensor(op.slot_unit, dtype=_I32, device=dev),
        slot_dst=torch.tensor(op.slot_dst, dtype=_I32, device=dev),
        unit_slot_offsets=torch.tensor(op.unit_slot_offsets, dtype=_I32, device=dev),
        dst_slot_offsets=torch.tensor(op.dst_slot_offsets, dtype=_I32, device=dev),
        dst_slot_indices=torch.tensor(op.dst_slot_indices, dtype=_I32, device=dev),
        ctx_ends_space=torch.tensor(
            op.ctx_ends_with_space.astype(np.int32), dtype=_I32, device=dev
        ),
        sp_out_off=sp_out_off,
        sp_out_col=sp_out_col,
        sp_out_val=sp_out_val,
        sp_in_off=sp_in_off,
        sp_in_src=sp_in_src,
        sp_in_val=sp_in_val,
    )


@define(frozen=True, slots=True)
class Wall2BatchData:
    """Packed multi-run observation lattice on device for ``w2_*`` kernels."""

    device: torch.device
    num_runs: int
    max_len: int
    max_width: int
    total_occurrences: int
    total_glyphs: int
    lengths_host: tuple[int, ...]
    run_offsets: Tensor  # (R,) int64
    run_lengths: Tensor  # (R,) int64
    windows: Tensor  # (total_rows * (K+1),) int64
    occurrence: Tensor  # (total_rows * (K+1),) int64
    escape_probs: Tensor  # (total_rows,) float64
    sorted_orig_idx: tuple[int, ...]
    runs: tuple[Wall2Run, ...]
    occ_codes: Tensor  # (O,) int64 (-1 if not owned)


def _validate_run_arrays(r: Wall2Run, total_occurrences: int) -> None:
    if not (1 <= r.max_width <= MAX_WIDTH):
        raise ValueError(f"Wall2Run max_width must lie in 1..{MAX_WIDTH} (got {r.max_width})")
    unused = (r.win == -1) & (r.occ == -1)
    present = (r.win >= 0) & (r.occ >= 0) & (r.occ < total_occurrences)
    if not bool((unused | present).all()):
        raise ValueError(
            "Wall2Run windows/occ entries must be (-1, -1) or valid (0 <= code, 0 <= occ < O)"
        )


def prepare_wall2_batch(
    runs: Sequence[Wall2Run], total_occurrences: int, device: torch.device | str = "cpu"
) -> Wall2BatchData:
    """Pack ``Wall2Run`` passages sorted by descending length into contiguous device tensors."""
    if total_occurrences < 0:
        raise ValueError(f"total_occurrences must be >= 0 (got {total_occurrences})")
    dev = _canonical_device(device)
    runs_tuple = tuple(runs)
    for r in runs_tuple:
        _validate_run_arrays(r, total_occurrences)
    order = sorted(range(len(runs_tuple)), key=lambda i: (-runs_tuple[i].length, i))
    k_max = max((r.max_width for r in runs_tuple), default=1)
    if not (1 <= k_max <= MAX_WIDTH):
        raise ValueError(f"max_width must lie in 1..{MAX_WIDTH} (got {k_max})")
    offsets: list[int] = []
    lengths: list[int] = []
    win_parts: list[np.ndarray] = []
    occ_parts: list[np.ndarray] = []
    esc_parts: list[np.ndarray] = []
    occ_codes_np = np.full(total_occurrences, -1, dtype=np.int64)
    row_cursor = 0
    for idx in order:
        r = runs_tuple[idx]
        l_len = r.length
        offsets.append(row_cursor)
        lengths.append(l_len)
        w_pad = np.full((l_len + 1, k_max + 1), -1, dtype=np.int64)
        o_pad = np.full((l_len + 1, k_max + 1), -1, dtype=np.int64)
        w_pad[:, : r.max_width + 1] = r.win
        o_pad[:, : r.max_width + 1] = r.occ
        pres = r.occ >= 0
        if bool(pres.any()):
            occ_codes_np[r.occ[pres]] = r.win[pres]
        win_parts.append(w_pad.ravel())
        occ_parts.append(o_pad.ravel())
        ep_pad = np.zeros(l_len + 1, dtype=np.float64)
        ep_pad[:l_len] = r.escape_probs
        esc_parts.append(ep_pad)
        row_cursor += l_len + 1
    win_cat = np.concatenate(win_parts) if win_parts else np.empty(0, dtype=np.int64)
    occ_cat = np.concatenate(occ_parts) if occ_parts else np.empty(0, dtype=np.int64)
    esc_cat = np.concatenate(esc_parts) if esc_parts else np.empty(0, dtype=np.float64)
    return Wall2BatchData(
        device=dev,
        num_runs=len(runs_tuple),
        max_len=max(lengths, default=0),
        max_width=k_max,
        total_occurrences=total_occurrences,
        total_glyphs=sum(lengths),
        lengths_host=tuple(lengths),
        run_offsets=torch.tensor(offsets, dtype=_I64, device=dev),
        run_lengths=torch.tensor(lengths, dtype=_I64, device=dev),
        windows=torch.tensor(win_cat, dtype=_I64, device=dev),
        occurrence=torch.tensor(occ_cat, dtype=_I64, device=dev),
        escape_probs=torch.tensor(esc_cat, dtype=_F64, device=dev),
        sorted_orig_idx=tuple(order),
        runs=runs_tuple,
        occ_codes=torch.tensor(occ_codes_np, dtype=_I64, device=dev),
    )


def build_wall2_code_occ_csr(
    occ_codes: NDArray[np.int64] | Tensor, num_codes: int, device: torch.device | str
) -> tuple[Tensor, Tensor]:
    """Build CSR ``(code_offsets[S+1], code_occurrences[O])`` on ``device`` for PR1.

    Examples:
        >>> starts, ids = build_wall2_code_occ_csr(np.array([1, 0, 1]), 2, "cpu")
        >>> starts.tolist(), ids.tolist()
        ([0, 1, 3], [1, 0, 2])
    """
    dev = _canonical_device(device)
    oc_np: NDArray[np.int64] = (
        np.asarray(occ_codes.detach().cpu().numpy(), dtype=np.int64)
        if isinstance(occ_codes, Tensor)
        else np.asarray(occ_codes, dtype=np.int64)
    )
    buckets: list[list[int]] = [[] for _ in range(num_codes)]
    for occ_i, cid_raw in enumerate(oc_np.tolist()):
        cid = int(cid_raw)
        if 0 <= cid < num_codes:
            buckets[cid].append(occ_i)
    offsets = [0]
    flat: list[int] = []
    for bkt in buckets:
        flat.extend(bkt)
        offsets.append(len(flat))
    return (
        torch.tensor(offsets, dtype=_I64, device=dev),
        torch.tensor(flat, dtype=_I64, device=dev),
    )


def choose_wall2_arrival_mode(
    q_cnt: int,
    max_len: int,
    stride_pos: int,
    q_pad: int,
    *,
    requested: ArrivalMode = "auto",
    free_bytes: int | None = None,
) -> ResolvedArrivalMode:
    """Select ``"saved"`` when ``Q <= 512`` fits VRAM, else ``"ring"`` + backward recompute.

    Examples:
        >>> choose_wall2_arrival_mode(350, 400, 10, 352, free_bytes=40 * 1024**3)
        'saved'
        >>> choose_wall2_arrival_mode(2800, 400, 10, 2800, free_bytes=40 * 1024**3)
        'ring'
    """
    if requested == "saved":
        return "saved"
    if requested == "ring":
        return "ring"
    if q_cnt > _SAVED_Q_CAP:
        return "ring"
    if free_bytes is not None:
        saved_bytes = (max_len + 1) * stride_pos * q_pad * 8
        if saved_bytes > int(0.45 * float(free_bytes)):
            return "ring"
    return "saved"


def _greedy_run_chunks(
    lengths_sorted: tuple[int, ...], batch_size: int, max_rows: int = MAX_CHUNK_ROWS
) -> list[list[int]]:
    """Greedy length-sorted chunking obeying ``(L_max + 1) * len(chunk) * B <= max_rows``."""
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_max_l = 0
    for loc_r, ln in enumerate(lengths_sorted):
        cand_max = max(cur_max_l, ln)
        cand_rows = (cand_max + 1) * (len(cur) + 1) * max(1, batch_size)
        if cur and cand_rows > max_rows:
            chunks.append(cur)
            cur = [loc_r]
            cur_max_l = ln
        else:
            cur.append(loc_r)
            cur_max_l = cand_max
    if cur:
        chunks.append(cur)
    return chunks


def estimate_wall2_wave_bytes(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    wave_b: int,
    *,
    save_beta_all: bool = True,
    u_tile: int = 64,
    double_buffer_tilt: bool = True,
    arrival_mode: ArrivalMode = "auto",
    free_bytes: int | None = None,
) -> int:
    """Estimate peak live device bytes for a wave of ``wave_b`` starts."""
    chunks = _greedy_run_chunks(batch_data.lengths_host, wave_b)
    worst_dp = 0
    for ch in chunks:
        max_l = max(batch_data.lengths_host[i] for i in ch)
        stride_pos = len(ch) * wave_b
        ring_w = batch_data.max_width + 1
        mode = choose_wall2_arrival_mode(
            cop.q_cnt, max_l, stride_pos, cop.q_pad, requested=arrival_mode, free_bytes=free_bytes
        )
        a_dim = (max_l + 1) if mode == "saved" else ring_w
        b_dim = (max_l + 1) if save_beta_all else ring_w
        dp_bytes = 8 * (
            a_dim * stride_pos * cop.q_pad
            + stride_pos * cop.q_pad * 2
            + 2 * (max_l + 1) * stride_pos * cop.c_pad
            + b_dim * stride_pos * cop.c_pad
            + stride_pos * cop.c_pad * 2
        )
        if dp_bytes > worst_dp:
            worst_dp = dp_bytes
    tilt_copies = 2 if double_buffer_tilt else 1
    tilt_bytes = tilt_copies * 8 * wave_b * batch_data.total_occurrences * cop.u_total
    tile_bytes = 8 * wave_b * batch_data.total_occurrences * min(u_tile, cop.u_total)
    op_bytes = 8 * (2 * cop.q_pad * cop.c_pad + cop.u_lex * cop.c_cnt)
    rescue_bytes = 2 * 8 * (batch_data.max_len + 1) * cop.c_cnt
    return worst_dp + tilt_bytes + tile_bytes + op_bytes + rescue_bytes


def admit_wall2_wave_size(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    requested_b: int,
    free_bytes: int,
    *,
    save_beta_all: bool = True,
    u_tile: int = 64,
    double_buffer_tilt: bool = True,
    arrival_mode: ArrivalMode = "auto",
    budget_fraction: float = 0.80,
) -> int:
    """Admit largest wave ``<= requested_b`` fitting inside ``free_bytes * budget_fraction``."""
    budget = int(float(free_bytes) * budget_fraction)
    cand = max(1, int(requested_b))
    while cand >= 1:
        need = estimate_wall2_wave_bytes(
            cop,
            batch_data,
            cand,
            save_beta_all=save_beta_all,
            u_tile=u_tile,
            double_buffer_tilt=double_buffer_tilt,
            arrival_mode=arrival_mode,
            free_bytes=free_bytes,
        )
        if need <= budget:
            return cand
        if cand == 1:
            raise MemoryError(
                f"Single Wall 2 start requires ~{need / (1024**2):.1f} MiB, "
                f"exceeding admitted budget {budget / (1024**2):.1f} MiB"
            )
        cand = max(1, cand // 2)
    return 1


def _available_device_bytes(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    free_b, _ = torch.cuda.mem_get_info(device)
    return int(free_b)


# === Batched parameter / evaluation records & strict validation ===


@define(frozen=True, slots=True)
class Wall2BatchParams:
    """Batched ``(B, ...)`` device parameters for ``w2_tc_e_step`` and ``w2_tc_probe``."""

    theta: Tensor  # (B, S, U)
    unit_weights: Tensor  # (B, U_lex)
    p_mark: Tensor  # (B,)
    rho_null_mid: Tensor  # (B,)
    rho_null_space: Tensor  # (B,)
    rho_escape: Tensor  # (B,)
    lam: Tensor  # (B,)

    @staticmethod
    def from_list(
        params_list: Sequence[Wall2Params],
        device: torch.device | str = "cpu",
        *,
        lam: Sequence[float] | float = 0.0,
    ) -> Wall2BatchParams:
        dev = _canonical_device(device)
        b_cnt = len(params_list)
        if b_cnt == 0:
            raise ValueError("params_list must be nonempty")
        if isinstance(lam, (int, float)):
            lam_vals = [float(lam)] * b_cnt
        else:
            lam_vals = [float(v) for v in lam]
            if len(lam_vals) != b_cnt:
                raise ValueError(f"lam length {len(lam_vals)} != batch size {b_cnt}")
        return Wall2BatchParams(
            theta=torch.tensor(
                np.ascontiguousarray(np.stack([p.theta for p in params_list]), dtype=np.float64),
                dtype=_F64,
                device=dev,
            ).contiguous(),
            unit_weights=torch.tensor(
                np.ascontiguousarray(
                    np.stack([p.unit_weights for p in params_list]), dtype=np.float64
                ),
                dtype=_F64,
                device=dev,
            ).contiguous(),
            p_mark=torch.tensor([p.p_mark for p in params_list], dtype=_F64, device=dev),
            rho_null_mid=torch.tensor(
                [p.rho_null_mid for p in params_list], dtype=_F64, device=dev
            ),
            rho_null_space=torch.tensor(
                [p.rho_null_space for p in params_list], dtype=_F64, device=dev
            ),
            rho_escape=torch.tensor([p.rho_escape for p in params_list], dtype=_F64, device=dev),
            lam=torch.tensor(lam_vals, dtype=_F64, device=dev),
        )


@define(frozen=True, slots=True)
class _SavedChunkState:
    chunk_batch: Wall2BatchData
    a_slots_buf: Tensor
    f_lex_d_all: Tensor
    alpha_all: Tensor
    sig_all: Tensor
    sig_lo_all: Tensor
    live_all: Tensor
    lz_hi: Tensor
    lz_lo: Tensor
    beta_all: Tensor
    tau_all: Tensor
    tau_lo_all: Tensor
    bs_live_all: Tensor
    flags_sorted: Tensor
    save_a_slots: bool


@define(frozen=True, slots=True)
class _SavedW2PostState:
    chunk_batches: tuple[Wall2BatchData, ...]
    single_chunk_state: _SavedChunkState | None
    eff_w: Tensor
    r0_arr: Tensor
    r1_arr: Tensor
    pm_arr: Tensor
    s_arr: Tensor
    escape_mode: EscapeMode
    arrival_mode: ArrivalMode
    rescued_starts: frozenset[int]
    rescued_witnesses: dict[int, tuple[Wall2LogspaceRunWitness, ...]]
    rescued_params: dict[int, Wall2Params]


@define(frozen=True, slots=True)
class Wall2BatchEvaluation:
    """Batched exact FP64 outputs from ``w2_tc_e_step`` matching ``wall2_e_step``."""

    log_z: Tensor  # (R, B) in original run order
    counts: Tensor  # (B, S, U)
    gradient: Tensor  # (B, S, U)
    posterior: Tensor | None  # (B, O, U) when want_post=True
    pieces: Tensor  # (R, B)
    coverage: Tensor  # (R, B)
    unit_counts: Tensor  # (B, U_lex)
    lexical_departures: Tensor  # (B, C)
    grad_unit_weights: Tensor  # (B, U_lex)
    marked_space_count: Tensor  # (B,)
    silent_space_count: Tensor  # (B,)
    grad_p_mark: Tensor  # (B,)
    null_mid_count: Tensor  # (B,)
    null_mid_exposure: Tensor  # (B,)
    grad_rho_null_mid: Tensor  # (B,)
    null_space_count: Tensor  # (B,)
    null_space_exposure: Tensor  # (B,)
    grad_rho_null_space: Tensor  # (B,)
    escape_count: Tensor  # (B,)
    grad_rho_escape: Tensor  # (B,)
    arrival_mode_used: ResolvedArrivalMode
    flags: Tensor  # (R, B)
    gradient_overflow: Tensor  # (B,) bool
    rescued_starts: frozenset[int] = frozenset()
    saved_state: _SavedW2PostState | None = None


@define(frozen=True, slots=True)
class Wall2BatchProbe:
    """Batched exact piece-moment semiring outputs from ``w2_tc_probe``."""

    log_z: Tensor  # (R, B)
    pieces: Tensor  # (R, B)
    variance: Tensor  # (R, B)
    flags: Tensor  # (R, B)
    rescued_starts: frozenset[int] = frozenset()


def _check_tensor(
    t: Tensor,
    name: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
    shape: tuple[int, ...] | None = None,
) -> Tensor:
    if t.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype} (got {t.dtype})")
    if _canonical_device(t.device) != _canonical_device(device):
        raise ValueError(f"{name} must reside on {device} (got {t.device})")
    if shape is not None and tuple(t.shape) != shape:
        raise ValueError(f"{name} must have shape {shape} (got {tuple(t.shape)})")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return t


def _validate_w2_batch_tensors(batch_data: Wall2BatchData, dev: torch.device, s_cnt: int) -> None:
    if _canonical_device(batch_data.device) != _canonical_device(dev):
        raise ValueError(f"batch_data device {batch_data.device} != operator device {dev}")
    if not (1 <= batch_data.max_width <= MAX_WIDTH):
        raise ValueError(f"max_width must lie in 1..{MAX_WIDTH} (got {batch_data.max_width})")
    _check_tensor(batch_data.run_offsets, "run_offsets", dtype=_I64, device=dev)
    _check_tensor(batch_data.run_lengths, "run_lengths", dtype=_I64, device=dev)
    _check_tensor(batch_data.windows, "windows", dtype=_I64, device=dev)
    _check_tensor(batch_data.occurrence, "occurrence", dtype=_I64, device=dev)
    _check_tensor(batch_data.escape_probs, "escape_probs", dtype=_F64, device=dev)
    if batch_data.windows.numel() > 0:
        w_t, o_t = batch_data.windows, batch_data.occurrence
        unused = (w_t == -1) & (o_t == -1)
        present = (w_t >= 0) & (w_t < s_cnt) & (o_t >= 0) & (o_t < batch_data.total_occurrences)
        if not bool((unused | present).all().item()):
            raise ValueError("windows/occurrence contain out-of-range code or occurrence indices")


def _validate_w2_inputs(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    tilt: Tensor | None,
) -> tuple[int, int]:
    dev = cop.device
    if bp.theta.ndim != 3 or bp.theta.shape[2] != cop.u_total:
        raise ValueError(f"theta must have shape (B, S, {cop.u_total})")
    b_cnt, s_cnt = int(bp.theta.shape[0]), int(bp.theta.shape[1])
    if b_cnt < 1 or s_cnt < 1:
        raise ValueError("theta batch and code counts must be positive")
    _validate_w2_batch_tensors(batch_data, dev, s_cnt)
    _check_tensor(bp.theta, "theta", dtype=_F64, device=dev, shape=(b_cnt, s_cnt, cop.u_total))
    _check_tensor(bp.unit_weights, "unit_weights", dtype=_F64, device=dev, shape=(b_cnt, cop.u_lex))
    for nm, vec in (
        ("p_mark", bp.p_mark),
        ("rho_null_mid", bp.rho_null_mid),
        ("rho_null_space", bp.rho_null_space),
        ("rho_escape", bp.rho_escape),
        ("lam", bp.lam),
    ):
        _check_tensor(vec, nm, dtype=_F64, device=dev, shape=(b_cnt,))
    if tilt is not None:
        _check_tensor(
            tilt, "tilt", dtype=_F64, device=dev,
            shape=(b_cnt, batch_data.total_occurrences, cop.u_total),
        )
    return b_cnt, s_cnt


def _derive_batch_tensors(
    cop: Wall2CompactOperator, bp: Wall2BatchParams, escape_mode: EscapeMode
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    b_cnt = int(bp.theta.shape[0])
    dev = cop.device
    pm = bp.p_mark if cop.space_unit >= 0 else torch.zeros(b_cnt, dtype=_F64, device=dev)
    r0 = bp.rho_null_mid if cop.null_unit >= 0 else torch.zeros(b_cnt, dtype=_F64, device=dev)
    r1 = bp.rho_null_space if cop.null_unit >= 0 else torch.zeros(b_cnt, dtype=_F64, device=dev)
    s_esc = bp.rho_escape if escape_mode == "on" else torch.zeros(b_cnt, dtype=_F64, device=dev)
    w_multi = torch.where(cop.is_multi_unit.unsqueeze(0), bp.unit_weights, 0.0)
    z_c = 1.0 + w_multi @ cop.a_unit
    inv_z = torch.zeros((b_cnt, cop.c_pad), dtype=_F64, device=dev)
    inv_z[:, : cop.c_cnt] = 1.0 / z_c
    eff_w = bp.unit_weights.clone()
    if cop.space_unit >= 0:
        eff_w[:, cop.space_unit] = pm
    is_sp = cop.ctx_ends_space.to(torch.bool).unsqueeze(0)
    r_c = torch.where(is_sp, r1.unsqueeze(1), r0.unsqueeze(1))
    g_vec = torch.zeros((b_cnt, cop.c_pad), dtype=_F64, device=dev)
    n_vec = torch.zeros((b_cnt, cop.c_pad), dtype=_F64, device=dev)
    keep_s = (1.0 - s_esc).unsqueeze(1)
    g_vec[:, : cop.c_cnt] = keep_s * (1.0 - r_c)
    n_vec[:, : cop.c_cnt] = keep_s * r_c
    return (
        eff_w.contiguous(),
        inv_z,
        g_vec,
        n_vec,
        pm.contiguous(),
        r0.contiguous(),
        r1.contiguous(),
        s_esc.contiguous(),
    )


def _plan_positions(lengths: tuple[int, ...], batch: int, device: torch.device) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, Tensor
]:
    max_l = max(lengths, default=0)
    n_act = np.array(
        [sum(1 for ln in lengths if ln >= p) * batch for p in range(max_l + 1)], dtype=np.int32
    )
    n_tr = np.array(
        [sum(1 for ln in lengths if ln > p) * batch for p in range(max_l + 1)], dtype=np.int32
    )
    by_len: dict[int, list[int]] = {}
    for loc_r, ln in enumerate(lengths):
        by_len.setdefault(ln, []).append(loc_r)
    end_off = [0]
    end_locs: list[int] = []
    for p in range(max_l + 1):
        end_locs.extend(by_len.get(p, ()))
        end_off.append(len(end_locs))
    return (
        n_act,
        n_tr,
        np.array(end_off, dtype=np.int32),
        torch.tensor(end_locs if end_locs else [0], dtype=_I32, device=device),
    )


def _prefill_device_zero_faces(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    eff_w: Tensor,
    r0: Tensor,
    r1: Tensor,
    post: Tensor,
    *,
    u_start: int = 0,
    u_tile: int | None = None,
) -> None:
    """Vectorized zero-face ``-inf`` prefill across all occurrences ``0..O-1``."""
    u_len = cop.u_total if u_tile is None else u_tile
    oc = batch_data.occ_codes  # (O,) int64
    valid_o = oc >= 0
    if not bool(valid_o.any().item()):
        return
    oc_safe = torch.where(valid_o, oc, 0)
    # theta_occ: (B, O, u_len)
    th_sub = bp.theta[:, :, u_start : u_start + u_len]
    th_occ = th_sub[:, oc_safe, :]
    face = th_occ == 0.0
    if u_start < cop.u_lex:
        lex_end = min(cop.u_lex, u_start + u_len)
        du_lex = lex_end - u_start
        face[:, :, :du_lex] |= (eff_w[:, u_start:lex_end] == 0.0).unsqueeze(1)
    if cop.null_unit >= u_start and cop.null_unit < u_start + u_len:
        du_n = cop.null_unit - u_start
        face[:, :, du_n] |= ((r0 == 0.0) & (r1 == 0.0)).unsqueeze(1)
    face &= valid_o.view(1, -1, 1)
    post.masked_fill_(face, -float("inf"))


# === Host & CUDA E-step execution ===


def _host_forward_pass(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    *,
    tilted: int,
    damp_t: Tensor,
    save_a_slots: int,
    eff_w: Tensor,
    inv_z: Tensor,
    g_vec: Tensor,
    n_vec: Tensor,
    pm: Tensor,
    s_esc: Tensor,
    n_act: np.ndarray,
    n_tr: np.ndarray,
    bufs: dict[str, Tensor],
) -> None:
    dev = cop.device
    b_cnt, s_cnt = int(bp.theta.shape[0]), int(bp.theta.shape[1])
    stride_pos = batch_data.num_runs * b_cnt
    ring_w = batch_data.max_width + 1
    has_sp = 1 if cop.space_unit >= 0 else 0
    launch(
        dev, "w2_prepare_init", stride_pos, _BLOCK_THREADS, 0,
        {
            "stride_pos": stride_pos, "B": b_cnt, "C": cop.c_cnt, "C_pad": cop.c_pad,
            "has_space": has_sp, "sp_in_off": cop.sp_in_off, "sp_in_src": cop.sp_in_src,
            "sp_in_val": cop.sp_in_val, "inv_z": inv_z, "g_vec": g_vec, "p_mark_arr": pm,
            "alpha_buf": bufs["alpha_all"], "f_lex_d_buf": bufs["f_lex_d_all"],
            "sig_buf": bufs["sig_all"], "sig_lo_buf": bufs["sig_lo_all"],
            "live_buf": bufs["live_all"], "flags_out": bufs["flags"],
        },
    )
    if int(n_tr[0]) > 0 and cop.q_cnt > 0:
        n0 = int(n_tr[0])
        bufs["a_slots_buf"][0, :n0].copy_(bufs["f_lex_d_all"][0, :n0] @ cop.p0_t)
    for p in range(1, batch_data.max_len + 1):
        na = int(n_act[p])
        launch(
            dev, "w2_fwd_pad", na, _BLOCK_THREADS, _SMEM_W2_FWD,
            {
                "N_act": na, "p": p, "B": b_cnt, "U": cop.u_total, "U_lex": cop.u_lex,
                "C": cop.c_cnt, "C_pad": cop.c_pad, "Q": cop.q_cnt, "Q_pad": cop.q_pad,
                "S": s_cnt, "O": batch_data.total_occurrences, "K": batch_data.max_width,
                "tilted": tilted, "null_unit": cop.null_unit, "has_space": has_sp,
                "ring_w": ring_w, "save_a_slots": save_a_slots, "save_alpha_all": 1,
                "stride_pos": stride_pos, "run_offsets": batch_data.run_offsets,
                "run_lengths": batch_data.run_lengths, "windows": batch_data.windows,
                "occurrence": batch_data.occurrence, "escape_probs": batch_data.escape_probs,
                "slot_unit": cop.slot_unit, "dst_slot_offsets": cop.dst_slot_offsets,
                "dst_slot_indices": cop.dst_slot_indices, "sp_in_off": cop.sp_in_off,
                "sp_in_src": cop.sp_in_src, "sp_in_val": cop.sp_in_val,
                "theta": bp.theta, "damp_in": damp_t, "eff_w": eff_w,
                "inv_z": inv_z, "g_vec": g_vec, "n_vec": n_vec,
                "p_mark_arr": pm, "s_esc_arr": s_esc, "lam_arr": bp.lam,
                "a_slots_buf": bufs["a_slots_buf"], "alpha_buf": bufs["alpha_all"],
                "f_lex_d_buf": bufs["f_lex_d_all"], "sig_buf": bufs["sig_all"],
                "sig_lo_buf": bufs["sig_lo_all"], "live_buf": bufs["live_all"],
                "flags_out": bufs["flags"],
            },
        )
        nt = int(n_tr[p])
        if nt > 0 and cop.q_cnt > 0:
            slot_p = p if save_a_slots else (p % ring_w)
            bufs["a_slots_buf"][slot_p, :nt].copy_(bufs["f_lex_d_all"][p, :nt] @ cop.p0_t)


def _host_init_ends(
    cop: Wall2CompactOperator,
    ep: int,
    b_cnt: int,
    ring_w: int,
    save_beta_all: int,
    stride_pos: int,
    end_off: np.ndarray,
    end_locs: Tensor,
    bufs: dict[str, Tensor],
) -> None:
    eb, ee = int(end_off[ep]), int(end_off[ep + 1])
    if ee <= eb:
        return
    ne = ee - eb
    launch(
        cop.device, "w2_init_end_pad", ne * b_cnt, _BLOCK_THREADS, 0,
        {
            "n_end": ne, "eb": eb, "end_p": ep, "B": b_cnt, "C": cop.c_cnt, "C_pad": cop.c_pad,
            "ring_w": ring_w, "save_beta_all": save_beta_all, "stride_pos": stride_pos,
            "end_locs": end_locs, "sig_all": bufs["sig_all"], "sig_lo_all": bufs["sig_lo_all"],
            "live_all": bufs["live_all"], "log_z_hi_arr": bufs["lz_hi"],
            "log_z_lo_arr": bufs["lz_lo"], "beta_ring": bufs["beta_ring"],
            "tau_ring": bufs["tau_ring"], "tau_lo_ring": bufs["tau_lo_ring"],
            "bs_live_ring": bufs["bs_live"], "flags_out": bufs["flags"],
        },
    )


def _run_host_estep_loop(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    *,
    tilted: int,
    damp_t: Tensor,
    want_grad: int,
    want_post: int,
    zero_face: int,
    save_a_slots: int,
    save_beta_all: int,
    eff_w: Tensor,
    inv_z: Tensor,
    g_vec: Tensor,
    n_vec: Tensor,
    pm: Tensor,
    r0: Tensor,
    r1: Tensor,
    s_esc: Tensor,
    n_act: np.ndarray,
    n_tr: np.ndarray,
    end_off: np.ndarray,
    end_locs: Tensor,
    bufs: dict[str, Tensor],
) -> None:
    dev = cop.device
    b_cnt, s_cnt = int(bp.theta.shape[0]), int(bp.theta.shape[1])
    stride_pos = batch_data.num_runs * b_cnt
    max_l = batch_data.max_len
    ring_w = batch_data.max_width + 1
    has_sp = 1 if cop.space_unit >= 0 else 0
    _host_forward_pass(
        cop, batch_data, bp, tilted=tilted, damp_t=damp_t, save_a_slots=save_a_slots,
        eff_w=eff_w, inv_z=inv_z, g_vec=g_vec, n_vec=n_vec, pm=pm, s_esc=s_esc,
        n_act=n_act, n_tr=n_tr, bufs=bufs,
    )
    _host_init_ends(cop, max_l, b_cnt, ring_w, save_beta_all, stride_pos, end_off, end_locs, bufs)
    for p in range(max_l - 1, -1, -1):
        na = int(n_tr[p])
        if na > 0:
            if not save_a_slots and cop.q_cnt > 0:
                bufs["a_slots_cur"][:na].copy_(bufs["f_lex_d_all"][p, :na] @ cop.p0_t)
            a_src = bufs["a_slots_buf"] if save_a_slots else bufs["a_slots_cur"]
            launch(
                dev, "w2_bwd_pad", na, _BLOCK_THREADS, _SMEM_W2_BWD,
                {
                    "N_act": na, "p": p, "B": b_cnt, "U": cop.u_total, "U_lex": cop.u_lex,
                    "C": cop.c_cnt, "C_pad": cop.c_pad, "Q": cop.q_cnt, "Q_pad": cop.q_pad,
                    "S": s_cnt, "O": batch_data.total_occurrences, "K": batch_data.max_width,
                    "tilted": tilted, "want_grad": want_grad, "want_post": want_post,
                    "zero_face": zero_face, "null_unit": cop.null_unit,
                    "space_unit": cop.space_unit, "ring_w": ring_w,
                    "save_a_slots": save_a_slots, "save_beta_all": save_beta_all,
                    "stride_pos": stride_pos, "run_offsets": batch_data.run_offsets,
                    "run_lengths": batch_data.run_lengths, "windows": batch_data.windows,
                    "occurrence": batch_data.occurrence, "escape_probs": batch_data.escape_probs,
                    "slot_unit": cop.slot_unit, "slot_dst": cop.slot_dst,
                    "unit_slot_offsets": cop.unit_slot_offsets,
                    "ctx_ends_space": cop.ctx_ends_space,
                    "theta": bp.theta, "damp_in": damp_t, "eff_w": eff_w, "n_vec": n_vec,
                    "r0_arr": r0, "r1_arr": r1, "p_mark_arr": pm, "s_esc_arr": s_esc,
                    "lam_arr": bp.lam, "a_slots_src": a_src, "alpha_all": bufs["alpha_all"],
                    "sig_all": bufs["sig_all"], "sig_lo_all": bufs["sig_lo_all"],
                    "live_all": bufs["live_all"], "log_z_hi_arr": bufs["lz_hi"],
                    "log_z_lo_arr": bufs["lz_lo"], "beta_ring": bufs["beta_ring"],
                    "tau_ring": bufs["tau_ring"], "tau_lo_ring": bufs["tau_lo_ring"],
                    "bs_live_ring": bufs["bs_live"], "b_slots_out": bufs["b_slots"],
                    "b_null_esc_out": bufs["b_null_esc"], "ref_hi_out": bufs["ref_hi"],
                    "ref_lo_out": bufs["ref_lo"], "counts": bufs["counts"],
                    "gradient": bufs["gradient"], "posterior": bufs["posterior"],
                    "unit_counts": bufs["unit_counts"], "d_w_pos": bufs["d_w_pos"],
                    "b_scalars": bufs["b_scalars"], "pieces_acc": bufs["pieces"],
                    "cov_acc": bufs["coverage"], "flags_out": bufs["flags"],
                },
            )
            if cop.q_cnt > 0:
                bufs["b_raw"][:na].copy_(bufs["b_slots"][:na] @ cop.p0)
            else:
                bufs["b_raw"][:na].zero_()
            launch(
                dev, "w2_norm_pad", na, _BLOCK_THREADS, _SMEM_W2_NORM,
                {
                    "N_act": na, "p": p, "B": b_cnt, "C": cop.c_cnt, "C_pad": cop.c_pad,
                    "has_space": has_sp, "ring_w": ring_w, "save_beta_all": save_beta_all,
                    "stride_pos": stride_pos, "ctx_ends_space": cop.ctx_ends_space,
                    "sp_out_off": cop.sp_out_off, "sp_out_col": cop.sp_out_col,
                    "sp_out_val": cop.sp_out_val, "sp_in_off": cop.sp_in_off,
                    "sp_in_src": cop.sp_in_src, "sp_in_val": cop.sp_in_val,
                    "inv_z": inv_z, "g_vec": g_vec, "r0_arr": r0, "r1_arr": r1,
                    "p_mark_arr": pm, "s_esc_arr": s_esc, "lam_arr": bp.lam,
                    "alpha_all": bufs["alpha_all"], "sig_all": bufs["sig_all"],
                    "sig_lo_all": bufs["sig_lo_all"], "live_all": bufs["live_all"],
                    "log_z_hi_arr": bufs["lz_hi"], "log_z_lo_arr": bufs["lz_lo"],
                    "b_raw": bufs["b_raw"], "b_null_esc": bufs["b_null_esc"],
                    "ref_b_hi_arr": bufs["ref_hi"], "ref_b_lo_arr": bufs["ref_lo"],
                    "beta_ring": bufs["beta_ring"], "tau_ring": bufs["tau_ring"],
                    "tau_lo_ring": bufs["tau_lo_ring"], "bs_live_ring": bufs["bs_live"],
                    "lex_dep": bufs["lex_dep"], "b_scalars": bufs["b_scalars"],
                    "flags_out": bufs["flags"],
                },
            )
        _host_init_ends(cop, p, b_cnt, ring_w, save_beta_all, stride_pos, end_off, end_locs, bufs)


def _run_cuda_estep_loop(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    *,
    tilted: int,
    damp_t: Tensor,
    want_grad: int,
    want_post: int,
    zero_face: int,
    save_a_slots: int,
    save_beta_all: int,
    eff_w: Tensor,
    inv_z: Tensor,
    g_vec: Tensor,
    n_vec: Tensor,
    pm: Tensor,
    r0: Tensor,
    r1: Tensor,
    s_esc: Tensor,
    n_act: np.ndarray,
    n_tr: np.ndarray,
    end_off: np.ndarray,
    end_locs: Tensor,
    bufs: dict[str, Tensor],
) -> None:  # pragma: no cover - requires NVIDIA CUDA runtime
    dev = cop.device
    drv = _w2_tc_driver()
    b_cnt = int(bp.theta.shape[0])
    s_cnt = int(bp.theta.shape[1])
    stride_pos = batch_data.num_runs * b_cnt
    ring_w = batch_data.max_width + 1
    has_sp = 1 if cop.space_unit >= 0 else 0
    with _W2_CUDA_LOCK, torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev).cuda_stream
        st = int(
            drv.w2_run_estep_chunk(
                cuda_function(dev, "w2_prepare_init"),
                cuda_function(dev, "w2_fwd_pad"),
                cuda_function(dev, "w2_init_end_pad"),
                cuda_function(dev, "w2_bwd_pad"),
                cuda_function(dev, "w2_norm_pad"),
                ct.c_void_p(stream),
                ct.c_int(batch_data.max_len), ct.c_int(b_cnt), ct.c_int(cop.u_total),
                ct.c_int(cop.u_lex), ct.c_int(cop.c_cnt), ct.c_int(cop.c_pad),
                ct.c_int(cop.q_cnt), ct.c_int(cop.q_pad), ct.c_int(s_cnt),
                ct.c_int(batch_data.total_occurrences), ct.c_int(batch_data.max_width),
                ct.c_int(tilted), ct.c_int(want_grad), ct.c_int(want_post), ct.c_int(zero_face),
                ct.c_int(cop.null_unit), ct.c_int(cop.space_unit), ct.c_int(has_sp),
                ct.c_int(ring_w), ct.c_int(save_a_slots), ct.c_int(save_beta_all),
                ct.c_int(stride_pos), ct.c_int(_SMEM_W2_FWD), ct.c_int(_SMEM_W2_BWD),
                ct.c_int(_SMEM_W2_NORM),
                ct.c_void_p(n_act.ctypes.data), ct.c_void_p(n_tr.ctypes.data),
                ct.c_void_p(end_off.ctypes.data),
                ct.c_void_p(batch_data.run_offsets.data_ptr()),
                ct.c_void_p(batch_data.run_lengths.data_ptr()),
                ct.c_void_p(batch_data.windows.data_ptr()),
                ct.c_void_p(batch_data.occurrence.data_ptr()),
                ct.c_void_p(batch_data.escape_probs.data_ptr()),
                ct.c_void_p(cop.slot_unit.data_ptr()), ct.c_void_p(cop.slot_dst.data_ptr()),
                ct.c_void_p(cop.unit_slot_offsets.data_ptr()),
                ct.c_void_p(cop.dst_slot_offsets.data_ptr()),
                ct.c_void_p(cop.dst_slot_indices.data_ptr()),
                ct.c_void_p(cop.ctx_ends_space.data_ptr()),
                ct.c_void_p(cop.sp_out_off.data_ptr()), ct.c_void_p(cop.sp_out_col.data_ptr()),
                ct.c_void_p(cop.sp_out_val.data_ptr()),
                ct.c_void_p(cop.sp_in_off.data_ptr()), ct.c_void_p(cop.sp_in_src.data_ptr()),
                ct.c_void_p(cop.sp_in_val.data_ptr()),
                ct.c_void_p(bp.theta.data_ptr()), ct.c_void_p(damp_t.data_ptr()),
                ct.c_void_p(eff_w.data_ptr()), ct.c_void_p(inv_z.data_ptr()),
                ct.c_void_p(g_vec.data_ptr()), ct.c_void_p(n_vec.data_ptr()),
                ct.c_void_p(r0.data_ptr()), ct.c_void_p(r1.data_ptr()),
                ct.c_void_p(pm.data_ptr()), ct.c_void_p(s_esc.data_ptr()),
                ct.c_void_p(bp.lam.data_ptr()),
                ct.c_void_p(bufs["a_slots_buf"].data_ptr()),
                ct.c_void_p(bufs["a_slots_cur"].data_ptr()),
                ct.c_void_p(bufs["alpha_all"].data_ptr()),
                ct.c_void_p(bufs["f_lex_d_all"].data_ptr()),
                ct.c_void_p(bufs["sig_all"].data_ptr()),
                ct.c_void_p(bufs["sig_lo_all"].data_ptr()),
                ct.c_void_p(bufs["live_all"].data_ptr()),
                ct.c_void_p(bufs["lz_hi"].data_ptr()), ct.c_void_p(bufs["lz_lo"].data_ptr()),
                ct.c_void_p(bufs["beta_ring"].data_ptr()),
                ct.c_void_p(bufs["tau_ring"].data_ptr()),
                ct.c_void_p(bufs["tau_lo_ring"].data_ptr()),
                ct.c_void_p(bufs["bs_live"].data_ptr()),
                ct.c_void_p(bufs["b_slots"].data_ptr()), ct.c_void_p(bufs["b_raw"].data_ptr()),
                ct.c_void_p(bufs["b_null_esc"].data_ptr()),
                ct.c_void_p(bufs["ref_hi"].data_ptr()), ct.c_void_p(bufs["ref_lo"].data_ptr()),
                ct.c_void_p(bufs["counts"].data_ptr()), ct.c_void_p(bufs["gradient"].data_ptr()),
                ct.c_void_p(bufs["posterior"].data_ptr()),
                ct.c_void_p(bufs["unit_counts"].data_ptr()),
                ct.c_void_p(bufs["d_w_pos"].data_ptr()), ct.c_void_p(bufs["lex_dep"].data_ptr()),
                ct.c_void_p(bufs["b_scalars"].data_ptr()), ct.c_void_p(bufs["pieces"].data_ptr()),
                ct.c_void_p(bufs["coverage"].data_ptr()), ct.c_void_p(bufs["flags"].data_ptr()),
                ct.c_void_p(cop.p0.data_ptr()), ct.c_void_p(cop.p0_t.data_ptr()),
                ct.c_void_p(end_locs.data_ptr()),
            )
        )
    if st != 0:
        raise RuntimeError(f"w2_run_estep_chunk failed with status {st}")


def _allocate_chunk_dp_buffers(
    cop: Wall2CompactOperator,
    chunk: Wall2BatchData,
    b_cnt: int,
    *,
    save_a_slots: bool,
    save_beta_all: bool,
    shared_agg: dict[str, Tensor],
) -> dict[str, Tensor]:
    dev = cop.device
    max_l = chunk.max_len
    ring_w = chunk.max_width + 1
    stride_pos = chunk.num_runs * b_cnt
    a_slots_dim = (max_l + 1) if save_a_slots else ring_w
    beta_dim = (max_l + 1) if save_beta_all else ring_w
    return {
        "a_slots_buf": torch.zeros((a_slots_dim, stride_pos, cop.q_pad), dtype=_F64, device=dev),
        "a_slots_cur": torch.zeros((stride_pos, cop.q_pad), dtype=_F64, device=dev),
        "alpha_all": torch.zeros((max_l + 1, stride_pos, cop.c_pad), dtype=_F64, device=dev),
        "f_lex_d_all": torch.zeros((max_l + 1, stride_pos, cop.c_pad), dtype=_F64, device=dev),
        "sig_all": torch.full((max_l + 1, stride_pos), -float("inf"), dtype=_F64, device=dev),
        "sig_lo_all": torch.zeros((max_l + 1, stride_pos), dtype=_F64, device=dev),
        "live_all": torch.zeros((max_l + 1, stride_pos), dtype=_I32, device=dev),
        "lz_hi": torch.full((stride_pos,), -float("inf"), dtype=_F64, device=dev),
        "lz_lo": torch.zeros((stride_pos,), dtype=_F64, device=dev),
        "beta_ring": torch.zeros((beta_dim, stride_pos, cop.c_pad), dtype=_F64, device=dev),
        "tau_ring": torch.full((beta_dim, stride_pos), -float("inf"), dtype=_F64, device=dev),
        "tau_lo_ring": torch.zeros((beta_dim, stride_pos), dtype=_F64, device=dev),
        "bs_live": torch.zeros((beta_dim, stride_pos), dtype=_I32, device=dev),
        "b_slots": torch.zeros((stride_pos, cop.q_pad), dtype=_F64, device=dev),
        "b_raw": torch.zeros((stride_pos, cop.c_pad), dtype=_F64, device=dev),
        "b_null_esc": torch.zeros((stride_pos, cop.c_pad), dtype=_F64, device=dev),
        "ref_hi": torch.full((stride_pos,), -float("inf"), dtype=_F64, device=dev),
        "ref_lo": torch.zeros((stride_pos,), dtype=_F64, device=dev),
        "pieces": torch.zeros((stride_pos,), dtype=_F64, device=dev),
        "coverage": torch.zeros((stride_pos,), dtype=_F64, device=dev),
        "flags": torch.zeros((stride_pos,), dtype=_I32, device=dev),
        **shared_agg,
    }


def _extract_start_params(bp: Wall2BatchParams, b: int) -> tuple[Wall2Params, float]:
    p = Wall2Params(
        theta=bp.theta[b].detach().cpu().numpy().copy(),
        unit_weights=bp.unit_weights[b].detach().cpu().numpy().copy(),
        p_mark=float(bp.p_mark[b].item()),
        rho_null_mid=float(bp.rho_null_mid[b].item()),
        rho_null_space=float(bp.rho_null_space[b].item()),
        rho_escape=float(bp.rho_escape[b].item()),
    )
    return p, float(bp.lam[b].item())


def _min_positive(t: Tensor) -> float:
    pos = t[t > 0.0]
    return float(pos.min().item()) if pos.numel() > 0 else 0.0


def format_rescue_diagnostic(
    bp: Wall2BatchParams, reasons: dict[int, str], context: str = ""
) -> str:
    """Summarize refused lanes with their trigger reason and parameter extremes."""
    parts: list[str] = []
    for b in sorted(reasons)[:6]:
        parts.append(
            f"lane {b} ({reasons[b]}): "
            f"pm={float(bp.p_mark[b].item()):.3e} "
            f"r0={float(bp.rho_null_mid[b].item()):.3e} "
            f"r1={float(bp.rho_null_space[b].item()):.3e} "
            f"esc={float(bp.rho_escape[b].item()):.3e} "
            f"min_th={_min_positive(bp.theta[b]):.3e} "
            f"min_w={_min_positive(bp.unit_weights[b]):.3e}"
        )
    extra = f" (+{len(reasons) - 6} more)" if len(reasons) > 6 else ""
    head = f"logspace rescue refused ({context})" if context else "logspace rescue refused"
    return f"{head}: {'; '.join(parts)}{extra}"


def _suspect_reason(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    tilt: Tensor | None,
    escape_mode: EscapeMode,
    b: int,
    fl_col: NDArray[np.int32],
    lz_col: NDArray[np.float64],
    cv_col: NDArray[np.float64],
    cnt_ok: bool,
    grd_ok: bool,
) -> str | None:
    nonzero = fl_col[fl_col != 0]
    if nonzero.size > 0:
        mask = int(np.bitwise_or.reduce(nonzero))
        return f"flags={mask} (0x{mask:x}) on {int(nonzero.size)}/{len(fl_col)} runs"
    if not cnt_ok:
        return "nonfinite_counts"
    if not grd_ok:
        return "nonfinite_grad"
    return _start_mismatch_reason(cop, batch_data, bp, tilt, escape_mode, b, lz_col, cv_col)


def _find_suspect_starts_estep(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    tilt: Tensor | None,
    escape_mode: EscapeMode,
    *,
    upfront_suspect: set[int],
    log_z: Tensor,
    coverage: Tensor,
    flags: Tensor,
    counts: Tensor,
    gradient: Tensor,
    want_grad: bool,
) -> dict[int, str]:
    b_cnt = int(bp.theta.shape[0])
    reasons: dict[int, str] = {b: "upfront_subnormal_or_tilt" for b in upfront_suspect}
    fl_cpu = flags.detach().cpu().numpy()
    lz_cpu = log_z.detach().cpu().numpy()
    cv_cpu = coverage.detach().cpu().numpy()
    cnt_ok = torch.isfinite(counts).all(dim=(1, 2)).detach().cpu().numpy()
    grd_ok = (
        torch.isfinite(gradient).all(dim=(1, 2)).detach().cpu().numpy()
        if want_grad
        else np.ones(b_cnt, dtype=np.bool_)
    )
    for b in range(b_cnt):
        if b in reasons:
            continue
        reason = _suspect_reason(
            cop, batch_data, bp, tilt, escape_mode, b, fl_cpu[:, b], lz_cpu[:, b], cv_cpu[:, b],
            bool(cnt_ok[b]), bool(grd_ok[b]),
        )
        if reason is not None:
            reasons[b] = reason
    return reasons


def _start_mismatch_reason(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    tilt: Tensor | None,
    escape_mode: EscapeMode,
    b: int,
    lz_b: NDArray[np.float64],
    cv_b: NDArray[np.float64],
) -> str | None:
    has_nonfin = False
    for r_i, run in enumerate(batch_data.runs):
        lz_v = float(lz_b[r_i])
        cv_v = float(cv_b[r_i])
        if math.isfinite(lz_v):
            if abs(cv_v - float(run.length)) > 1e-8 * max(1.0, float(run.length)):
                return f"coverage_mismatch(run={r_i},cv={cv_v:.6g},len={run.length})"
        else:
            has_nonfin = True
    if not has_nonfin:
        return None
    p_b, _ = _extract_start_params(bp, b)
    t_b = None if tilt is None else tilt[b].detach().cpu().numpy()
    reach = wall2_structural_reachability(
        cop.op, batch_data.runs, batch_data.total_occurrences, p_b,
        tilt=t_b, escape_mode=escape_mode,
    )
    bad = [
        i for i in range(len(batch_data.runs))
        if reach.run_reachable[i] and not math.isfinite(float(lz_b[i]))
    ]
    return f"reachable_nonfinite_logz({len(bad)} runs, first={bad[0]})" if bad else None


def _replace_start_from_logspace(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    tilt: Tensor | None,
    escape_mode: EscapeMode,
    b: int,
    *,
    want_grad: bool,
    want_post: bool,
    zero_face: bool,
    out_lz: Tensor,
    out_pc: Tensor,
    out_cv: Tensor,
    out_fl: Tensor,
    agg: dict[str, Tensor],
    grad_overflow: Tensor,
) -> tuple[Wall2Params, tuple[Wall2LogspaceRunWitness, ...]]:
    dev = cop.device
    p_b, lam_b = _extract_start_params(bp, b)
    t_b = None if tilt is None else tilt[b].detach().cpu().numpy()
    res = wall2_e_step_logspace(
        cop.op, batch_data.runs, batch_data.total_occurrences, p_b,
        lam=lam_b, tilt=t_b, zero_face_slots=zero_face, escape_mode=escape_mode,
        materialize_posterior=want_post,
    )
    ev = res.evaluation
    out_lz[:, b] = torch.tensor(ev.log_z, dtype=_F64, device=dev)
    out_pc[:, b] = torch.tensor(ev.pieces, dtype=_F64, device=dev)
    out_cv[:, b] = torch.tensor(ev.coverage, dtype=_F64, device=dev)
    out_fl[:, b] = torch.tensor(
        [0 if math.isfinite(float(v)) else 1 for v in ev.log_z], dtype=_I32, device=dev
    )
    agg["counts"][b] = torch.tensor(ev.counts, dtype=_F64, device=dev)
    if want_grad:
        agg["gradient"][b] = torch.tensor(ev.gradient, dtype=_F64, device=dev)
    if want_post:
        agg["posterior"][b] = torch.tensor(ev.posterior, dtype=_F64, device=dev)
    agg["unit_counts"][b] = torch.tensor(ev.unit_counts, dtype=_F64, device=dev)
    agg["lex_dep"][b, : cop.c_cnt] = torch.tensor(ev.lexical_departures, dtype=_F64, device=dev)
    # Reconstruct d_w_pos so final grad_w formula yields exact ev.grad_unit_weights.
    denom_u = cop.op.a_unit @ (ev.lexical_departures / (1.0 + (
        p_b.unit_weights[cop.op.is_multi_unit] @ cop.op.a_unit[cop.op.is_multi_unit]
        if bool(cop.op.is_multi_unit.any())
        else 0.0
    )))
    agg["d_w_pos"][b] = torch.tensor(ev.grad_unit_weights + denom_u, dtype=_F64, device=dev)
    sc = agg["b_scalars"]
    sc[b].zero_()
    sc[b, 0] = ev.marked_space_count
    sc[b, 1] = ev.silent_space_count
    sc[b, 2] = ev.grad_p_mark
    sc[b, 4] = ev.null_mid_count
    sc[b, 5] = ev.null_space_count
    sc[b, 6] = ev.null_mid_exposure - ev.null_mid_count
    sc[b, 7] = ev.null_space_exposure - ev.null_space_count
    sc[b, 8] = ev.grad_rho_null_mid
    sc[b, 9] = ev.grad_rho_null_space
    sc[b, 10] = ev.escape_count
    sc[b, 11] = ev.grad_rho_escape
    grad_overflow[b] = ev.gradient_overflow
    return p_b, res.run_witnesses


def _slice_chunk_batch(batch_data: Wall2BatchData, loc_indices: Sequence[int]) -> Wall2BatchData:
    if len(loc_indices) == batch_data.num_runs:
        return batch_data
    orig_ids = [batch_data.sorted_orig_idx[i] for i in loc_indices]
    sub_runs = [batch_data.runs[o] for o in orig_ids]
    return prepare_wall2_batch(sub_runs, batch_data.total_occurrences, device=batch_data.device)


def _run_one_estep_chunk(
    cop: Wall2CompactOperator,
    chunk: Wall2BatchData,
    bp: Wall2BatchParams,
    *,
    tilted: int,
    damp_t: Tensor,
    want_grad: bool,
    want_post: bool,
    zero_face: bool,
    save_beta_all: bool,
    eff_w: Tensor,
    inv_z: Tensor,
    g_vec: Tensor,
    n_vec: Tensor,
    pm: Tensor,
    r0: Tensor,
    r1: Tensor,
    s_esc: Tensor,
    arrival_mode: ArrivalMode,
    free_bytes: int | None,
    shared_agg: dict[str, Tensor],
) -> tuple[ResolvedArrivalMode, dict[str, Tensor]]:
    b_cnt = int(bp.theta.shape[0])
    stride_pos = chunk.num_runs * b_cnt
    mode = choose_wall2_arrival_mode(
        cop.q_cnt, chunk.max_len, stride_pos, cop.q_pad,
        requested=arrival_mode, free_bytes=free_bytes,
    )
    save_a = mode == "saved"
    n_act, n_tr, end_off, end_locs = _plan_positions(chunk.lengths_host, b_cnt, cop.device)
    bufs = _allocate_chunk_dp_buffers(
        cop, chunk, b_cnt, save_a_slots=save_a, save_beta_all=save_beta_all, shared_agg=shared_agg
    )
    runner = _run_cuda_estep_loop if cop.device.type == "cuda" else _run_host_estep_loop
    runner(
        cop, chunk, bp,
        tilted=tilted, damp_t=damp_t, want_grad=int(want_grad), want_post=int(want_post),
        zero_face=int(zero_face), save_a_slots=int(save_a), save_beta_all=int(save_beta_all),
        eff_w=eff_w, inv_z=inv_z, g_vec=g_vec, n_vec=n_vec, pm=pm, r0=r0, r1=r1, s_esc=s_esc,
        n_act=n_act, n_tr=n_tr, end_off=end_off, end_locs=end_locs, bufs=bufs,
    )
    return mode, bufs


def _scalars_risk_subnormal(
    s: float, r0: float, r1: float, pm: float, *, has_space: bool, floor: float
) -> bool:
    scalars = (
        s,
        1.0 - s if s < 1.0 else 0.0,
        r0,
        1.0 - r0 if r0 < 1.0 else 0.0,
        r1,
        1.0 - r1 if r1 < 1.0 else 0.0,
        pm if has_space else 0.0,
        (1.0 - pm) if (has_space and pm < 1.0) else 0.0,
    )
    if any(0.0 < v < floor for v in scalars):
        return True
    if s < 1.0:
        for rv in (r0, r1):
            if rv > 0.0 and (1.0 - s) * rv < floor:
                return True
            if rv < 1.0 and (1.0 - s) * (1.0 - rv) < floor:
                return True
    return False


def _find_upfront_logspace_starts(
    cop: Wall2CompactOperator,
    bp: Wall2BatchParams,
    tilt: Tensor | None,
    escape_mode: EscapeMode,
) -> set[int]:
    """Check scalar channel subnormal risk & tilt >= 680 on device (zero GPU->CPU bulk copies)."""
    b_cnt = int(bp.theta.shape[0])
    flr = 2.2250738585072014e-308
    zeros_f = np.zeros(b_cnt, dtype=np.float64)
    s_v: NDArray[np.float64] = (
        bp.rho_escape.detach().cpu().numpy() if escape_mode == "on" else zeros_f
    )
    r0_v: NDArray[np.float64] = (
        bp.rho_null_mid.detach().cpu().numpy() if cop.null_unit >= 0 else zeros_f
    )
    r1_v: NDArray[np.float64] = (
        bp.rho_null_space.detach().cpu().numpy() if cop.null_unit >= 0 else zeros_f
    )
    pm_v: NDArray[np.float64] = (
        bp.p_mark.detach().cpu().numpy() if cop.space_unit >= 0 else zeros_f
    )
    tilt_risk: NDArray[np.bool_] = (
        (torch.isfinite(tilt) & (tilt >= 680.0)).view(b_cnt, -1).any(dim=1).detach().cpu().numpy()
        if (tilt is not None and tilt.numel() > 0)
        else np.zeros(b_cnt, dtype=np.bool_)
    )
    out: set[int] = set()
    for b in range(b_cnt):
        if bool(tilt_risk[b]) or _scalars_risk_subnormal(
            float(s_v[b]), float(r0_v[b]), float(r1_v[b]), float(pm_v[b]),
            has_space=(cop.space_unit >= 0), floor=flr,
        ):
            out.add(b)
    return out


def _scatter_chunk_run_outputs(
    batch_data: Wall2BatchData,
    ch: Sequence[int],
    ch_batch: Wall2BatchData,
    bufs: dict[str, Tensor],
    b_cnt: int,
    multi_chunk: bool,
    out_lz: Tensor,
    out_pc: Tensor,
    out_cv: Tensor,
    out_fl: Tensor,
) -> None:
    ch_r = ch_batch.num_runs
    lz_m = bufs["lz_hi"].view(ch_r, b_cnt)
    pc_m = bufs["pieces"].view(ch_r, b_cnt)
    cv_m = bufs["coverage"].view(ch_r, b_cnt)
    fl_m = bufs["flags"].view(ch_r, b_cnt)
    for loc_i, orig_in_ch in enumerate(ch_batch.sorted_orig_idx):
        global_orig = batch_data.sorted_orig_idx[ch[orig_in_ch]] if multi_chunk else orig_in_ch
        if batch_data.runs[global_orig].length == 0:
            out_lz[global_orig], out_pc[global_orig], out_cv[global_orig] = 0.0, 0.0, 0.0
            out_fl[global_orig] = 0
        else:
            out_lz[global_orig] = lz_m[loc_i]
            out_pc[global_orig] = pc_m[loc_i]
            out_cv[global_orig] = cv_m[loc_i]
            out_fl[global_orig] = fl_m[loc_i]


def _make_saved_chunk_state(
    ch_batch: Wall2BatchData, bufs: dict[str, Tensor], mode_c: ResolvedArrivalMode
) -> _SavedChunkState:
    return _SavedChunkState(
        chunk_batch=ch_batch,
        a_slots_buf=bufs["a_slots_buf"],
        f_lex_d_all=bufs["f_lex_d_all"],
        alpha_all=bufs["alpha_all"],
        sig_all=bufs["sig_all"],
        sig_lo_all=bufs["sig_lo_all"],
        live_all=bufs["live_all"],
        lz_hi=bufs["lz_hi"],
        lz_lo=bufs["lz_lo"],
        beta_all=bufs["beta_ring"],
        tau_all=bufs["tau_ring"],
        tau_lo_all=bufs["tau_lo_ring"],
        bs_live_all=bufs["bs_live"],
        flags_sorted=bufs["flags"],
        save_a_slots=(mode_c == "saved"),
    )


@torch.no_grad()
def w2_tc_e_step(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    *,
    tilt: Tensor | None = None,
    want_grad: bool = True,
    want_post: bool = False,
    zero_face: bool = False,
    save_beta_all: bool = False,
    escape_mode: EscapeMode = "on",
    arrival_mode: ArrivalMode = "auto",
    rescue: LogspaceRescueMode = "logspace",
) -> Wall2BatchEvaluation:
    """Run exact batched rectangular ``(C, Q)`` + Wall 2 E-step with chunking & log-space rescue."""
    b_cnt, s_cnt = _validate_w2_inputs(cop, batch_data, bp, tilt)
    dev, r_cnt = cop.device, batch_data.num_runs
    eff_w, inv_z, g_vec, n_vec, pm, r0, r1, s_esc = _derive_batch_tensors(cop, bp, escape_mode)
    tilted = 0 if tilt is None else 1
    damp_t = torch.empty(1, dtype=_F64, device=dev) if tilt is None else tilt.contiguous()
    free_b = _available_device_bytes(dev)
    upfront_suspect = _find_upfront_logspace_starts(cop, bp, tilt, escape_mode)

    shared_agg: dict[str, Tensor] = {
        "counts": torch.zeros((b_cnt, s_cnt, cop.u_total), dtype=_F64, device=dev),
        "gradient": (
            torch.zeros((b_cnt, s_cnt, cop.u_total), dtype=_F64, device=dev)
            if want_grad
            else torch.empty(1, dtype=_F64, device=dev)
        ),
        "posterior": (
            torch.zeros((b_cnt, batch_data.total_occurrences, cop.u_total), dtype=_F64, device=dev)
            if want_post
            else torch.empty(1, dtype=_F64, device=dev)
        ),
        "unit_counts": torch.zeros((b_cnt, cop.u_lex), dtype=_F64, device=dev),
        "d_w_pos": torch.zeros((b_cnt, cop.u_lex), dtype=_F64, device=dev),
        "lex_dep": torch.zeros((b_cnt, cop.c_pad), dtype=_F64, device=dev),
        "b_scalars": torch.zeros((b_cnt, 16), dtype=_F64, device=dev),
    }
    if want_post and zero_face:
        _prefill_device_zero_faces(cop, batch_data, bp, eff_w, r0, r1, shared_agg["posterior"])

    out_lz = torch.zeros((r_cnt, b_cnt), dtype=_F64, device=dev)
    out_pc = torch.zeros((r_cnt, b_cnt), dtype=_F64, device=dev)
    out_cv = torch.zeros((r_cnt, b_cnt), dtype=_F64, device=dev)
    out_fl = torch.zeros((r_cnt, b_cnt), dtype=_I32, device=dev)
    grad_overflow = torch.zeros(b_cnt, dtype=torch.bool, device=dev)

    chunks = _greedy_run_chunks(batch_data.lengths_host, b_cnt)
    chunk_batches: list[Wall2BatchData] = [_slice_chunk_batch(batch_data, ch) for ch in chunks]
    single_state: _SavedChunkState | None = None
    mode_used: ResolvedArrivalMode = "saved"
    multi_chunk = len(chunks) > 1
    if len(upfront_suspect) < b_cnt and r_cnt > 0:
        for ch, ch_batch in zip(chunks, chunk_batches, strict=True):
            keep_beta = save_beta_all and not multi_chunk
            mode_c, bufs = _run_one_estep_chunk(
                cop, ch_batch, bp, tilted=tilted, damp_t=damp_t, want_grad=want_grad,
                want_post=want_post, zero_face=zero_face, save_beta_all=keep_beta,
                eff_w=eff_w, inv_z=inv_z, g_vec=g_vec, n_vec=n_vec, pm=pm, r0=r0, r1=r1,
                s_esc=s_esc, arrival_mode=arrival_mode, free_bytes=free_b, shared_agg=shared_agg,
            )
            if mode_c == "ring":
                mode_used = "ring"
            _scatter_chunk_run_outputs(
                batch_data, ch, ch_batch, bufs, b_cnt, multi_chunk, out_lz, out_pc, out_cv, out_fl
            )
            if keep_beta:
                single_state = _make_saved_chunk_state(ch_batch, bufs, mode_c)

    suspect = _find_suspect_starts_estep(
        cop, batch_data, bp, tilt, escape_mode, upfront_suspect=upfront_suspect,
        log_z=out_lz, coverage=out_cv, flags=out_fl, counts=shared_agg["counts"],
        gradient=shared_agg["gradient"], want_grad=want_grad,
    )
    if suspect and rescue == "refuse":
        raise Wall2RescueRefused(format_rescue_diagnostic(bp, suspect, context="w2_tc_e_step"))
    rescued_wit: dict[int, tuple[Wall2LogspaceRunWitness, ...]] = {}
    rescued_par: dict[int, Wall2Params] = {}
    for b in sorted(suspect):
        p_b, wit_b = _replace_start_from_logspace(
            cop, batch_data, bp, tilt, escape_mode, b,
            want_grad=want_grad, want_post=want_post, zero_face=zero_face,
            out_lz=out_lz, out_pc=out_pc, out_cv=out_cv, out_fl=out_fl,
            agg=shared_agg, grad_overflow=grad_overflow,
        )
        rescued_par[b] = p_b
        rescued_wit[b] = wit_b

    lex_dep_c = shared_agg["lex_dep"][:, : cop.c_cnt]
    denom_u = (lex_dep_c * inv_z[:, : cop.c_cnt]) @ cop.a_unit.t()
    grad_w = torch.where(cop.is_multi_unit.unsqueeze(0), shared_agg["d_w_pos"] - denom_u, 0.0)
    sc = shared_agg["b_scalars"]
    zeros_b = torch.zeros(b_cnt, dtype=_F64, device=dev)
    saved = (
        _SavedW2PostState(
            chunk_batches=tuple(chunk_batches),
            single_chunk_state=single_state,
            eff_w=eff_w,
            r0_arr=r0,
            r1_arr=r1,
            pm_arr=pm,
            s_arr=s_esc,
            escape_mode=escape_mode,
            arrival_mode=arrival_mode,
            rescued_starts=frozenset(suspect),
            rescued_witnesses=rescued_wit,
            rescued_params=rescued_par,
        )
        if save_beta_all
        else None
    )
    return Wall2BatchEvaluation(
        log_z=out_lz,
        counts=shared_agg["counts"],
        gradient=shared_agg["gradient"],
        posterior=shared_agg["posterior"] if want_post else None,
        pieces=out_pc,
        coverage=out_cv,
        unit_counts=shared_agg["unit_counts"],
        lexical_departures=lex_dep_c,
        grad_unit_weights=grad_w,
        marked_space_count=sc[:, 0],
        silent_space_count=sc[:, 1],
        grad_p_mark=sc[:, 2] + sc[:, 3],
        null_mid_count=sc[:, 4],
        null_mid_exposure=sc[:, 4] + sc[:, 6],
        grad_rho_null_mid=sc[:, 8] if cop.null_unit >= 0 else zeros_b,
        null_space_count=sc[:, 5],
        null_space_exposure=sc[:, 5] + sc[:, 7],
        grad_rho_null_space=sc[:, 9] if cop.null_unit >= 0 else zeros_b,
        escape_count=sc[:, 10],
        grad_rho_escape=sc[:, 11] if escape_mode == "on" else zeros_b,
        arrival_mode_used=mode_used,
        flags=out_fl,
        gradient_overflow=grad_overflow,
        rescued_starts=frozenset(suspect),
        saved_state=saved,
    )


def _launch_post_tile_for_chunk(
    cop: Wall2CompactOperator,
    cs: _SavedChunkState,
    bp: Wall2BatchParams,
    st: _SavedW2PostState,
    *,
    u_start: int,
    u_tile: int,
    tilted: int,
    damp_t: Tensor,
    zero_face: bool,
    pos_chunk: int,
    post_tile: Tensor,
) -> Tensor:
    ch = cs.chunk_batch
    b_cnt, s_cnt = int(bp.theta.shape[0]), int(bp.theta.shape[1])
    stride_pos = ch.num_runs * b_cnt
    max_l = ch.max_len
    tile_flags = torch.zeros_like(cs.flags_sorted)
    if max_l == 0 or stride_pos == 0:
        return tile_flags
    if cs.save_a_slots:
        args: dict[str, NativeArg] = {
            "p_start": 0, "p_count": max_l, "stride_pos": stride_pos, "B": b_cnt,
            "U": cop.u_total, "U_lex": cop.u_lex, "C": cop.c_cnt, "C_pad": cop.c_pad,
            "Q_pad": cop.q_pad, "S": s_cnt, "O": ch.total_occurrences, "K": ch.max_width,
            "u_start": u_start, "u_tile": u_tile, "tilted": tilted, "zero_face": int(zero_face),
            "null_unit": cop.null_unit, "space_unit": cop.space_unit, "a_slots_local": 0,
            "run_offsets": ch.run_offsets, "run_lengths": ch.run_lengths,
            "windows": ch.windows, "occurrence": ch.occurrence,
            "slot_dst": cop.slot_dst, "unit_slot_offsets": cop.unit_slot_offsets,
            "ctx_ends_space": cop.ctx_ends_space, "theta": bp.theta, "damp_in": damp_t,
            "eff_w": st.eff_w, "r0_arr": st.r0_arr, "r1_arr": st.r1_arr,
            "p_mark_arr": st.pm_arr, "s_esc_arr": st.s_arr, "lam_arr": bp.lam,
            "a_slots_buf": cs.a_slots_buf, "alpha_all": cs.alpha_all,
            "sig_all": cs.sig_all, "sig_lo_all": cs.sig_lo_all, "live_all": cs.live_all,
            "log_z_hi_arr": cs.lz_hi, "log_z_lo_arr": cs.lz_lo,
            "beta_all": cs.beta_all, "tau_all": cs.tau_all,
            "tau_lo_all": cs.tau_lo_all, "bs_live_all": cs.bs_live_all,
            "post_tile": post_tile, "flags_in": cs.flags_sorted, "tile_flags_out": tile_flags,
        }
        launch(cop.device, "w2_post_tile", max_l * stride_pos, _BLOCK_THREADS, _SMEM_W2_POST, args)
        return tile_flags

    for p0 in range(0, max_l, pos_chunk):
        p_cnt = min(pos_chunk, max_l - p0)
        a_local = (
            (cs.f_lex_d_all[p0 : p0 + p_cnt].reshape(-1, cop.c_pad) @ cop.p0_t).view(
                p_cnt, stride_pos, cop.q_pad
            )
            if cop.q_cnt > 0
            else torch.zeros((p_cnt, stride_pos, cop.q_pad), dtype=_F64, device=cop.device)
        )
        args_c: dict[str, NativeArg] = {
            "p_start": p0, "p_count": p_cnt, "stride_pos": stride_pos, "B": b_cnt,
            "U": cop.u_total, "U_lex": cop.u_lex, "C": cop.c_cnt, "C_pad": cop.c_pad,
            "Q_pad": cop.q_pad, "S": s_cnt, "O": ch.total_occurrences, "K": ch.max_width,
            "u_start": u_start, "u_tile": u_tile, "tilted": tilted, "zero_face": int(zero_face),
            "null_unit": cop.null_unit, "space_unit": cop.space_unit, "a_slots_local": 1,
            "run_offsets": ch.run_offsets, "run_lengths": ch.run_lengths,
            "windows": ch.windows, "occurrence": ch.occurrence,
            "slot_dst": cop.slot_dst, "unit_slot_offsets": cop.unit_slot_offsets,
            "ctx_ends_space": cop.ctx_ends_space, "theta": bp.theta, "damp_in": damp_t,
            "eff_w": st.eff_w, "r0_arr": st.r0_arr, "r1_arr": st.r1_arr,
            "p_mark_arr": st.pm_arr, "s_esc_arr": st.s_arr, "lam_arr": bp.lam,
            "a_slots_buf": a_local, "alpha_all": cs.alpha_all,
            "sig_all": cs.sig_all, "sig_lo_all": cs.sig_lo_all, "live_all": cs.live_all,
            "log_z_hi_arr": cs.lz_hi, "log_z_lo_arr": cs.lz_lo,
            "beta_all": cs.beta_all, "tau_all": cs.tau_all,
            "tau_lo_all": cs.tau_lo_all, "bs_live_all": cs.bs_live_all,
            "post_tile": post_tile, "flags_in": cs.flags_sorted, "tile_flags_out": tile_flags,
        }
        launch(
            cop.device, "w2_post_tile", p_cnt * stride_pos, _BLOCK_THREADS, _SMEM_W2_POST, args_c
        )
    return tile_flags


def _stream_multichunk_post_tile(
    cop: Wall2CompactOperator,
    bp: Wall2BatchParams,
    st: _SavedW2PostState,
    *,
    u_start: int,
    u_tile: int,
    tilted: int,
    damp_t: Tensor,
    zero_face: bool,
    pos_chunk: int,
    post_tile: Tensor,
    newly_failed: set[int],
) -> None:
    dev = cop.device
    b_cnt, s_cnt = int(bp.theta.shape[0]), int(bp.theta.shape[1])
    eff_w, inv_z, g_vec, n_vec, pm, r0, r1, s_esc = _derive_batch_tensors(cop, bp, st.escape_mode)
    free_b = _available_device_bytes(dev)
    dummy_agg = {
        "counts": torch.zeros((b_cnt, s_cnt, cop.u_total), dtype=_F64, device=dev),
        "gradient": torch.empty(1, dtype=_F64, device=dev),
        "posterior": torch.empty(1, dtype=_F64, device=dev),
        "unit_counts": torch.zeros((b_cnt, cop.u_lex), dtype=_F64, device=dev),
        "d_w_pos": torch.zeros((b_cnt, cop.u_lex), dtype=_F64, device=dev),
        "lex_dep": torch.zeros((b_cnt, cop.c_pad), dtype=_F64, device=dev),
        "b_scalars": torch.zeros((b_cnt, 16), dtype=_F64, device=dev),
    }
    for ch in st.chunk_batches:
        mode_c, bufs = _run_one_estep_chunk(
            cop, ch, bp, tilted=tilted, damp_t=damp_t, want_grad=False, want_post=False,
            zero_face=zero_face, save_beta_all=True, eff_w=eff_w, inv_z=inv_z,
            g_vec=g_vec, n_vec=n_vec, pm=pm, r0=r0, r1=r1, s_esc=s_esc,
            arrival_mode=st.arrival_mode, free_bytes=free_b, shared_agg=dummy_agg,
        )
        cs = _make_saved_chunk_state(ch, bufs, mode_c)
        tf = _launch_post_tile_for_chunk(
            cop, cs, bp, st, u_start=u_start, u_tile=u_tile, tilted=tilted,
            damp_t=damp_t, zero_face=zero_face, pos_chunk=pos_chunk, post_tile=post_tile,
        )
        _collect_failed_tile_starts(tf, b_cnt, st.rescued_starts, newly_failed)


def _populate_rescued_post_tiles(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    st: _SavedW2PostState,
    tilt: Tensor | None,
    *,
    u_start: int,
    u_tile: int,
    zero_face: bool,
    post_tile: Tensor,
) -> None:
    for b in sorted(st.rescued_starts):
        t_b = None if tilt is None else tilt[b].detach().cpu().numpy()
        tile_np = wall2_post_tile_logspace(
            cop.op, batch_data.runs, batch_data.total_occurrences,
            st.rescued_params[b], st.rescued_witnesses[b],
            u_start=u_start, u_tile=u_tile, lam=float(bp.lam[b].item()),
            tilt=t_b, zero_face_slots=zero_face, escape_mode=st.escape_mode,
        )
        post_tile[b] = torch.tensor(tile_np, dtype=_F64, device=cop.device)


@torch.no_grad()
def w2_tc_post_tile(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    ev: Wall2BatchEvaluation,
    *,
    u_start: int,
    u_tile: int,
    tilt: Tensor | None = None,
    zero_face: bool = False,
    pos_chunk: int = 64,
) -> Tensor:
    """Compute exact posterior tile ``(B, O, u_tile)`` with race-free flags & tiled rescue."""
    st = ev.saved_state
    if st is None:
        raise ValueError("w2_tc_post_tile requires save_beta_all=True on w2_tc_e_step")
    b_cnt, _ = _validate_w2_inputs(cop, batch_data, bp, tilt)
    if u_start < 0 or u_tile < 1 or u_start + u_tile > cop.u_total:
        raise ValueError(
            f"Invalid tile range u_start={u_start}, u_tile={u_tile} for U={cop.u_total}"
        )
    if pos_chunk < 1:
        raise ValueError(f"pos_chunk must be >= 1 (got {pos_chunk})")
    dev = cop.device
    tilted = 0 if tilt is None else 1
    damp_t = torch.empty(1, dtype=_F64, device=dev) if tilt is None else tilt.contiguous()
    post_tile = torch.zeros(
        (b_cnt, batch_data.total_occurrences, u_tile), dtype=_F64, device=dev
    )
    if zero_face:
        _prefill_device_zero_faces(
            cop, batch_data, bp, st.eff_w, st.r0_arr, st.r1_arr, post_tile,
            u_start=u_start, u_tile=u_tile,
        )
    newly_failed: set[int] = set()
    if len(st.rescued_starts) < b_cnt:
        if st.single_chunk_state is not None:
            tf = _launch_post_tile_for_chunk(
                cop, st.single_chunk_state, bp, st, u_start=u_start, u_tile=u_tile,
                tilted=tilted, damp_t=damp_t, zero_face=zero_face, pos_chunk=pos_chunk,
                post_tile=post_tile,
            )
            _collect_failed_tile_starts(tf, b_cnt, st.rescued_starts, newly_failed)
        else:
            _stream_multichunk_post_tile(
                cop, bp, st, u_start=u_start, u_tile=u_tile, tilted=tilted, damp_t=damp_t,
                zero_face=zero_face, pos_chunk=pos_chunk, post_tile=post_tile,
                newly_failed=newly_failed,
            )
    if newly_failed:
        raise Wall2TileRescueNeeded(tuple(sorted(newly_failed)))
    _populate_rescued_post_tiles(
        cop, batch_data, bp, st, tilt, u_start=u_start, u_tile=u_tile,
        zero_face=zero_face, post_tile=post_tile,
    )
    return post_tile


def _collect_failed_tile_starts(
    tile_flags: Tensor, b_cnt: int, rescued: frozenset[int], out: set[int]
) -> None:
    if not bool((tile_flags != 0).any().item()):
        return
    fl_mat = tile_flags.view(-1, b_cnt).detach().cpu().numpy()
    for b in range(b_cnt):
        if b not in rescued and bool((fl_mat[:, b] != 0).any()):
            out.add(b)


# === Batched piece-moment probe ===


def _run_one_probe_chunk(
    cop: Wall2CompactOperator,
    ch: Wall2BatchData,
    bp: Wall2BatchParams,
    *,
    tilted: int,
    damp_t: Tensor,
    eff_w: Tensor,
    inv_z: Tensor,
    g_vec: Tensor,
    n_vec: Tensor,
    pm: Tensor,
    s_esc: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    dev = cop.device
    b_cnt, s_cnt = int(bp.theta.shape[0]), int(bp.theta.shape[1])
    stride_pos = ch.num_runs * b_cnt
    ring_w = ch.max_width + 1
    max_l = ch.max_len
    has_sp = 1 if cop.space_unit >= 0 else 0
    n_act, n_tr, _, _ = _plan_positions(ch.lengths_host, b_cnt, dev)

    m0_r = torch.zeros((ring_w, stride_pos, cop.c_pad), dtype=_F64, device=dev)
    m1_r = torch.zeros((ring_w, stride_pos, cop.c_pad), dtype=_F64, device=dev)
    m2_r = torch.zeros((ring_w, stride_pos, cop.c_pad), dtype=_F64, device=dev)
    s0_r = torch.zeros((ring_w, stride_pos, cop.q_pad), dtype=_F64, device=dev)
    s1_r = torch.zeros((ring_w, stride_pos, cop.q_pad), dtype=_F64, device=dev)
    s2_r = torch.zeros((ring_w, stride_pos, cop.q_pad), dtype=_F64, device=dev)
    f0 = torch.zeros((stride_pos, cop.c_pad), dtype=_F64, device=dev)
    f1 = torch.zeros((stride_pos, cop.c_pad), dtype=_F64, device=dev)
    f2 = torch.zeros((stride_pos, cop.c_pad), dtype=_F64, device=dev)
    sig_r = torch.full((ring_w, stride_pos), -float("inf"), dtype=_F64, device=dev)
    sig_lo_r = torch.zeros((ring_w, stride_pos), dtype=_F64, device=dev)
    mu_r = torch.zeros((ring_w, stride_pos), dtype=_F64, device=dev)
    live_r = torch.zeros((ring_w, stride_pos), dtype=_I32, device=dev)
    flags = torch.zeros((stride_pos,), dtype=_I32, device=dev)

    launch(
        dev, "w2_prepare_init", stride_pos, _BLOCK_THREADS, 0,
        {
            "stride_pos": stride_pos, "B": b_cnt, "C": cop.c_cnt, "C_pad": cop.c_pad,
            "has_space": has_sp, "sp_in_off": cop.sp_in_off, "sp_in_src": cop.sp_in_src,
            "sp_in_val": cop.sp_in_val, "inv_z": inv_z, "g_vec": g_vec, "p_mark_arr": pm,
            "alpha_buf": m0_r[0], "f_lex_d_buf": f0, "sig_buf": sig_r[0],
            "sig_lo_buf": sig_lo_r[0], "live_buf": live_r[0], "flags_out": flags,
        },
    )
    if int(n_tr[0]) > 0 and cop.q_cnt > 0:
        n0 = int(n_tr[0])
        s0_r[0, :n0].copy_(f0[:n0] @ cop.p0_t)

    lz_out = torch.full((stride_pos,), -float("inf"), dtype=_F64, device=dev)
    pc_out = torch.zeros((stride_pos,), dtype=_F64, device=dev)
    vr_out = torch.zeros((stride_pos,), dtype=_F64, device=dev)
    by_len: dict[int, list[int]] = {}
    for loc_r, ln in enumerate(ch.lengths_host):
        by_len.setdefault(ln, []).append(loc_r)
    for loc_r in by_len.get(0, ()):
        t0, t1 = loc_r * b_cnt, (loc_r + 1) * b_cnt
        lz_out[t0:t1] = 0.0

    for p in range(1, max_l + 1):
        na = int(n_act[p])
        launch(
            dev, "w2_probe_fwd_pad", na, _BLOCK_THREADS, _SMEM_W2_FWD,
            {
                "N_act": na, "p": p, "B": b_cnt, "U": cop.u_total, "U_lex": cop.u_lex,
                "C": cop.c_cnt, "C_pad": cop.c_pad, "Q_pad": cop.q_pad, "S": s_cnt,
                "O": ch.total_occurrences, "K": ch.max_width, "tilted": tilted,
                "null_unit": cop.null_unit, "has_space": has_sp, "ring_w": ring_w,
                "stride_pos": stride_pos, "run_offsets": ch.run_offsets,
                "run_lengths": ch.run_lengths, "windows": ch.windows, "occurrence": ch.occurrence,
                "escape_probs": ch.escape_probs, "slot_unit": cop.slot_unit,
                "dst_slot_offsets": cop.dst_slot_offsets, "dst_slot_indices": cop.dst_slot_indices,
                "sp_in_off": cop.sp_in_off, "sp_in_src": cop.sp_in_src, "sp_in_val": cop.sp_in_val,
                "theta": bp.theta, "damp_in": damp_t, "eff_w": eff_w, "inv_z": inv_z,
                "g_vec": g_vec, "n_vec": n_vec, "p_mark_arr": pm, "s_esc_arr": s_esc,
                "lam_arr": bp.lam, "s0_ring": s0_r, "s1_ring": s1_r, "s2_ring": s2_r,
                "m0_ring": m0_r, "m1_ring": m1_r, "m2_ring": m2_r,
                "f0_out": f0, "f1_out": f1, "f2_out": f2,
                "sig_ring": sig_r, "sig_lo_ring": sig_lo_r, "mu_ring": mu_r,
                "live_ring": live_r, "flags_out": flags,
            },
        )
        cs = p % ring_w
        nt = int(n_tr[p])
        if nt > 0 and cop.q_cnt > 0:
            s0_r[cs, :nt].copy_(f0[:nt] @ cop.p0_t)
            s1_r[cs, :nt].copy_(f1[:nt] @ cop.p0_t)
            s2_r[cs, :nt].copy_(f2[:nt] @ cop.p0_t)
        for loc_r in by_len.get(p, ()):
            t0, t1 = loc_r * b_cnt, (loc_r + 1) * b_cnt
            is_ok = live_r[cs, t0:t1].to(torch.bool)
            lz_out[t0:t1] = torch.where(is_ok, sig_r[cs, t0:t1], -float("inf"))
            pc_out[t0:t1] = torch.where(is_ok, mu_r[cs, t0:t1], 0.0)
            v_sum = m2_r[cs, t0:t1, : cop.c_cnt].sum(dim=1).clamp_min(0.0)
            vr_out[t0:t1] = torch.where(is_ok, v_sum, 0.0)
    return (
        lz_out.view(ch.num_runs, b_cnt),
        pc_out.view(ch.num_runs, b_cnt),
        vr_out.view(ch.num_runs, b_cnt),
        flags.view(ch.num_runs, b_cnt),
    )


def _probe_start_needs_rescue(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    tilt: Tensor | None,
    escape_mode: EscapeMode,
    b: int,
    fl_b: NDArray[np.int32],
    lz_b: NDArray[np.float64],
    pc_b: NDArray[np.float64],
    vr_b: NDArray[np.float64],
) -> bool:
    if bool((fl_b != 0).any()):
        return True
    r_cnt = batch_data.num_runs
    if any(
        math.isfinite(float(lz_b[i]))
        and (not math.isfinite(float(pc_b[i])) or not math.isfinite(float(vr_b[i])))
        for i in range(r_cnt)
    ):
        return True
    if not any(not math.isfinite(float(lz_b[i])) for i in range(r_cnt)):
        return False
    p_b, _ = _extract_start_params(bp, b)
    t_b = None if tilt is None else tilt[b].detach().cpu().numpy()
    reach = wall2_structural_reachability(
        cop.op, batch_data.runs, batch_data.total_occurrences, p_b,
        tilt=t_b, escape_mode=escape_mode,
    )
    return any(reach.run_reachable[i] and not math.isfinite(float(lz_b[i])) for i in range(r_cnt))


@torch.no_grad()
def w2_tc_probe(
    cop: Wall2CompactOperator,
    batch_data: Wall2BatchData,
    bp: Wall2BatchParams,
    *,
    tilt: Tensor | None = None,
    escape_mode: EscapeMode = "on",
) -> Wall2BatchProbe:
    """Compute exact batched ``(log_z, pieces, variance)`` with chunking & log-space rescue."""
    b_cnt, _ = _validate_w2_inputs(cop, batch_data, bp, tilt)
    dev, r_cnt = cop.device, batch_data.num_runs
    eff_w, inv_z, g_vec, n_vec, pm, _, _, s_esc = _derive_batch_tensors(cop, bp, escape_mode)
    tilted = 0 if tilt is None else 1
    damp_t = torch.empty(1, dtype=_F64, device=dev) if tilt is None else tilt.contiguous()
    upfront_suspect = _find_upfront_logspace_starts(cop, bp, tilt, escape_mode)

    out_lz = torch.zeros((r_cnt, b_cnt), dtype=_F64, device=dev)
    out_pc = torch.zeros((r_cnt, b_cnt), dtype=_F64, device=dev)
    out_vr = torch.zeros((r_cnt, b_cnt), dtype=_F64, device=dev)
    out_fl = torch.zeros((r_cnt, b_cnt), dtype=_I32, device=dev)

    chunks = _greedy_run_chunks(batch_data.lengths_host, b_cnt)
    multi_chunk = len(chunks) > 1
    if len(upfront_suspect) < b_cnt and r_cnt > 0:
        for ch in chunks:
            ch_b = _slice_chunk_batch(batch_data, ch)
            lz_m, pc_m, vr_m, fl_m = _run_one_probe_chunk(
                cop, ch_b, bp, tilted=tilted, damp_t=damp_t, eff_w=eff_w,
                inv_z=inv_z, g_vec=g_vec, n_vec=n_vec, pm=pm, s_esc=s_esc,
            )
            for loc_i, orig_in_ch in enumerate(ch_b.sorted_orig_idx):
                g_orig = batch_data.sorted_orig_idx[ch[orig_in_ch]] if multi_chunk else orig_in_ch
                out_lz[g_orig], out_pc[g_orig] = lz_m[loc_i], pc_m[loc_i]
                out_vr[g_orig], out_fl[g_orig] = vr_m[loc_i], fl_m[loc_i]

    suspect = set(upfront_suspect)
    fl_cpu = out_fl.detach().cpu().numpy()
    lz_cpu = out_lz.detach().cpu().numpy()
    pc_cpu = out_pc.detach().cpu().numpy()
    vr_cpu = out_vr.detach().cpu().numpy()
    for b in range(b_cnt):
        if b not in suspect and _probe_start_needs_rescue(
            cop, batch_data, bp, tilt, escape_mode, b,
            fl_cpu[:, b], lz_cpu[:, b], pc_cpu[:, b], vr_cpu[:, b],
        ):
            suspect.add(b)

    for b in sorted(suspect):
        p_b, lam_b = _extract_start_params(bp, b)
        t_b = None if tilt is None else tilt[b].detach().cpu().numpy()
        pr = wall2_probe_logspace(
            cop.op, batch_data.runs, p_b, lam=lam_b, tilt=t_b, escape_mode=escape_mode
        )
        out_lz[:, b] = torch.tensor(pr.log_z, dtype=_F64, device=dev)
        out_pc[:, b] = torch.tensor(pr.pieces, dtype=_F64, device=dev)
        out_vr[:, b] = torch.tensor(pr.variance, dtype=_F64, device=dev)
        out_fl[:, b] = torch.tensor(
            [0 if math.isfinite(float(v)) else 1 for v in pr.log_z], dtype=_I32, device=dev
        )

    return Wall2BatchProbe(
        log_z=out_lz, pieces=out_pc, variance=out_vr, flags=out_fl,
        rescued_starts=frozenset(suspect),
    )


# === V2-only tiled PR1 projector using masked face_theta and null_unit=-1 ===


def _build_wall2_face_theta(
    cop: Wall2CompactOperator, bp: Wall2BatchParams, escape_mode: EscapeMode
) -> Tensor:
    """Return copy of ``theta`` with inactive Wall 2 ``(b, u)`` columns masked to ``0.0``."""
    eff_w, _, _, _, _, r0, r1, _ = _derive_batch_tensors(cop, bp, escape_mode)
    face_th = bp.theta.clone()
    inactive_lex = eff_w == 0.0  # (B, U_lex)
    face_th[:, :, : cop.u_lex] = torch.where(
        inactive_lex.unsqueeze(1), 0.0, face_th[:, :, : cop.u_lex]
    )
    if cop.null_unit >= 0:
        null_off = (r0 == 0.0) & (r1 == 0.0)
        face_th[:, :, cop.null_unit] = torch.where(
            null_off.unsqueeze(1), 0.0, face_th[:, :, cop.null_unit]
        )
    return face_th.contiguous()


@torch.no_grad()
def w2_pr1_project_tile(
    cop: Wall2CompactOperator,
    bp: Wall2BatchParams,
    code_offsets: Tensor,
    code_occurrences: Tensor,
    code_sigma: Tensor,
    tilt_in: Tensor,
    post_tile: Tensor,
    tilt_out: Tensor,
    *,
    u_start: int,
    u_tile: int,
    glyphs: int,
    zero_face: bool = True,
    escape_mode: EscapeMode = "on",
) -> tuple[Tensor, Tensor]:
    """Project one ``(B, O, u_tile)`` posterior tile via native ``fast_pr1_project_tile``.

    Uses ``pr1_mode=1``, masked ``face_theta`` obeying the unified Wall 2 zero-face predicate,
    and ``null_unit=-1`` (projector-only) so locked ``v1`` kernels need zero edits.
    """
    dev = cop.device
    b_cnt, s_cnt, u_cnt = int(bp.theta.shape[0]), int(bp.theta.shape[1]), cop.u_total
    o_cnt = int(tilt_in.shape[1])
    if u_start < 0 or u_tile < 1 or u_start + u_tile > u_cnt:
        raise ValueError(f"Invalid tile range u_start={u_start}, u_tile={u_tile} for U={u_cnt}")
    _check_tensor(code_offsets, "code_offsets", dtype=_I64, device=dev, shape=(s_cnt + 1,))
    _check_tensor(code_occurrences, "code_occurrences", dtype=_I64, device=dev)
    _check_tensor(code_sigma, "code_sigma", dtype=_F64, device=dev, shape=(s_cnt,))
    _check_tensor(tilt_in, "tilt_in", dtype=_F64, device=dev, shape=(b_cnt, o_cnt, u_cnt))
    _check_tensor(tilt_out, "tilt_out", dtype=_F64, device=dev, shape=(b_cnt, o_cnt, u_cnt))
    _check_tensor(post_tile, "post_tile", dtype=_F64, device=dev, shape=(b_cnt, o_cnt, u_tile))

    face_th = _build_wall2_face_theta(cop, bp, escape_mode) if zero_face else bp.theta
    dummy_np = torch.zeros(b_cnt, dtype=_F64, device=dev)
    total_items = b_cnt * s_cnt * u_tile
    code_imb = torch.zeros((b_cnt, s_cnt * u_tile), dtype=_F64, device=dev)
    launch(
        dev,
        "fast_pr1_project_tile",
        total_items,
        _BLOCK_THREADS,
        0,
        {
            "total_items": total_items,
            "B": b_cnt,
            "S": s_cnt,
            "U": u_cnt,
            "O": o_cnt,
            "u_start": u_start,
            "u_tile": u_tile,
            "tilt_u_stride": u_cnt,
            "tilt_u_offset": u_start,
            "sigma": 0.0,
            "use_code_sigma": 1,
            "code_sigma": code_sigma,
            "pr1_mode": 1 if zero_face else 0,
            "null_unit": -1,
            "theta": face_th,
            "null_prob_arr": dummy_np,
            "code_offsets": code_offsets,
            "code_occurrences": code_occurrences,
            "tilt_in": tilt_in,
            "posterior_tile": post_tile,
            "tilt_out": tilt_out,
            "code_imbalance": code_imb,
        },
        elementwise=True,
    )
    denom = float(max(1, glyphs))
    pos_imb = code_imb.clamp_min(0.0)
    return pos_imb.amax(dim=1) / denom, pos_imb.sum(dim=1) / denom
