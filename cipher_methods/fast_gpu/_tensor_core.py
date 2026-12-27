"""Exact compact-state FP64 Tensor-Core DP engine via C++ cuLaunchKernel + cublasDgemm_v2.

File map:
- Compact transition reduction: ``CompactTransition`` and ``build_compact_transition``.
- C++ cuBLAS host driver: ``_tc_driver`` compiled once into ``cache_directory()``.
- Reusable chunk planning & scratch: ``TensorCoreScratch`` and ``_build_chunks``.
- Public CUDA dispatch: ``tc_log_partition`` and ``tc_e_step``.
"""

from __future__ import annotations

import ctypes as ct
import glob
import hashlib
import os
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path
from typing import Any

from attrs import define

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import numpy as np
import torch
from torch import Tensor

from ._native import cache_directory, cuda_function, cxx_compiler
from .ngram import NgramLM

_F64 = torch.float64
_I64 = torch.int64
_I32 = torch.int32
_MAX_COMPACT_REAL = 1024
MAX_CHUNK_ROWS = 1_600_000
_COMPILE_TIMEOUT = 120
_RESCUE_FLAG = 32

_CPP_DRIVER_SRC = r"""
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

extern "C" int tc_driver_init(const char* cublas_path) {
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

extern "C" int tc_run_logz_chunk(
    void* fn_fwd, void* stream,
    int max_Lc, int B, int U, int R, int R_pad, int N_pad, int S, int O, int K,
    int tilted, int null_unit, double base_null_prob,
    int ring_w, int stride_pos, int smem_fwd,
    const int* n_act_by_p, const int* n_trans_by_p,
    void* run_offsets, void* windows, void* occurrence, void* real_unit,
    void* theta, void* damp_in, void* lam_arr, void* null_prob_arr,
    double* a_real_ring, double* merged_ring,
    void* sig_ring, void* sig_lo_ring, void* live_ring,
    void* flags_out, const double* T_s_T
) {
    int st_s = p_cublasSetStream(g_cublas, stream);
    if (st_s != 0) return -150 - st_s;
    int save_all = 0, N_act = 0, p = 0;
    void* args[] = {
        &N_act, &p, &B, &U, &R, &R_pad, &N_pad, &S, &O, &K,
        &tilted, &null_unit, &base_null_prob, &ring_w, &save_all, &stride_pos,
        &run_offsets, &windows, &occurrence, &real_unit,
        &theta, &damp_in, &lam_arr, &null_prob_arr,
        &a_real_ring, &merged_ring, &sig_ring, &sig_lo_ring, &live_ring, &flags_out
    };
    for (p = 1; p <= max_Lc; ++p) {
        N_act = n_act_by_p[p];
        int cs = p % ring_w;
        int st = p_cuLaunchKernel(
            fn_fwd, (unsigned)N_act, 1, 1, 128, 1, 1, (unsigned)smem_fwd, stream, args, nullptr
        );
        if (st != 0) return st;
        int N_tr = n_trans_by_p[p];
        if (N_tr > 0) {
            st = row_dgemm(
                N_tr, R_pad, N_pad, 1.0,
                merged_ring + (I)cs * stride_pos * N_pad,
                T_s_T, 0.0,
                a_real_ring + (I)cs * stride_pos * R_pad
            );
            if (st != 0) return -200 - st;
        }
    }
    return 0;
}

extern "C" int tc_run_estep_chunk(
    void* fn_fwd, void* fn_bwd, void* fn_norm, void* fn_init, void* fn_check, void* stream,
    int max_Lc, int B, int U, int R, int R_pad, int N_pad, int S, int O, int K,
    int tilted, int want_grad, int want_post, int zero_face,
    int null_unit, double base_null_prob,
    int ring_w, int save_beta_all, int stride_pos, int single_k1,
    int smem_fwd, int smem_bwd, int smem_norm,
    const int* n_act_by_p, const int* n_trans_by_p, const int* end_off,
    void* run_offsets, void* run_lengths, void* windows, void* occurrence,
    void* real_unit, void* unit_real_offsets, void* unit_real_states,
    void* theta, void* damp_in, void* lam_arr, void* null_prob_arr,
    double* a_all, double* m_all, void* s_all, void* sl_all, void* lv_all,
    void* lz_hi, void* lz_lo, void* b_ring, void* t_ring, void* tl_ring, void* bl_ring,
    double* b_real, double* b_null, void* ref_hi, void* ref_lo,
    void* cnt, void* grd, void* pst,
    void* p_acc, void* c_acc, void* gn_acc, void* rp_acc, void* ng_out, void* flags_out,
    const double* T_s, const double* T_s_T, void* end_locs_dev
) {
    int st_s = p_cublasSetStream(g_cublas, stream);
    if (st_s != 0) return -150 - st_s;
    int save_all = 1, N_act = 0, p = 0, N_ctx = R + 1;
    void* fa[] = {
        &N_act, &p, &B, &U, &R, &R_pad, &N_pad, &S, &O, &K,
        &tilted, &null_unit, &base_null_prob, &ring_w, &save_all, &stride_pos,
        &run_offsets, &windows, &occurrence, &real_unit,
        &theta, &damp_in, &lam_arr, &null_prob_arr,
        &a_all, &m_all, &s_all, &sl_all, &lv_all, &flags_out
    };
    for (p = 1; p <= max_Lc; ++p) {
        N_act = n_act_by_p[p];
        int st = p_cuLaunchKernel(
            fn_fwd, (unsigned)N_act, 1, 1, 128, 1, 1, (unsigned)smem_fwd, stream, fa, nullptr
        );
        if (st != 0) return st;
        int N_tr = n_trans_by_p[p];
        if (N_tr > 0) {
            st = row_dgemm(
                N_tr, R_pad, N_pad, 1.0,
                m_all + (I)p * stride_pos * N_pad,
                T_s_T, 0.0,
                a_all + (I)p * stride_pos * R_pad
            );
            if (st != 0) return -200 - st;
        }
    }
    int eb = end_off[max_Lc], ee = end_off[max_Lc + 1];
    if (ee > eb) {
        int ne = ee - eb, ep = max_Lc;
        void* ia[] = {
            &ne, &eb, &ep, &B, &N_ctx, &N_pad, &ring_w, &save_beta_all, &stride_pos,
            &end_locs_dev, &s_all, &sl_all, &lv_all, &lz_hi, &lz_lo,
            &b_ring, &t_ring, &tl_ring, &bl_ring, &flags_out
        };
        int st = p_cuLaunchKernel(
            fn_init, (unsigned)(ne * B), 1, 1, 128, 1, 1, 0, stream, ia, nullptr
        );
        if (st != 0) return st;
    }
    void* ba[] = {
        &N_act, &p, &B, &U, &R, &R_pad, &N_pad, &S, &O, &K,
        &tilted, &want_grad, &want_post, &zero_face, &null_unit, &base_null_prob,
        &ring_w, &save_beta_all, &stride_pos, &single_k1,
        &run_offsets, &run_lengths, &windows, &occurrence,
        &real_unit, &unit_real_offsets, &unit_real_states,
        &theta, &damp_in, &lam_arr, &null_prob_arr,
        &a_all, &m_all, &s_all, &sl_all, &lv_all, &lz_hi, &lz_lo,
        &b_ring, &t_ring, &tl_ring, &bl_ring,
        &b_real, &b_null, &ref_hi, &ref_lo,
        &cnt, &grd, &pst, &p_acc, &c_acc, &gn_acc, &rp_acc, &flags_out
    };
    void* na[] = {
        &N_act, &p, &B, &R, &N_pad, &ring_w, &save_beta_all, &stride_pos,
        &lam_arr, &b_null, &ref_hi, &ref_lo,
        &b_ring, &t_ring, &tl_ring, &bl_ring, &flags_out
    };
    const double dgemm_beta = (null_unit >= 0) ? 1.0 : 0.0;
    for (p = max_Lc - 1; p >= 0; --p) {
        N_act = n_trans_by_p[p];
        if (N_act > 0) {
            int st = p_cuLaunchKernel(
                fn_bwd, (unsigned)N_act, 1, 1, 128, 1, 1, (unsigned)smem_bwd, stream, ba, nullptr
            );
            if (st != 0) return st;
            st = row_dgemm(N_act, N_pad, R_pad, 1.0, b_real, T_s, dgemm_beta, b_null);
            if (st != 0) return -300 - st;
            st = p_cuLaunchKernel(
                fn_norm, (unsigned)N_act, 1, 1, 128, 1, 1, (unsigned)smem_norm, stream, na, nullptr
            );
            if (st != 0) return st;
        }
        eb = end_off[p];
        ee = end_off[p + 1];
        if (ee > eb) {
            int ne = ee - eb, ep = p;
            void* ia[] = {
                &ne, &eb, &ep, &B, &N_ctx, &N_pad, &ring_w, &save_beta_all, &stride_pos,
                &end_locs_dev, &s_all, &sl_all, &lv_all, &lz_hi, &lz_lo,
                &b_ring, &t_ring, &tl_ring, &bl_ring, &flags_out
            };
            int st = p_cuLaunchKernel(
                fn_init, (unsigned)(ne * B), 1, 1, 128, 1, 1, 0, stream, ia, nullptr
            );
            if (st != 0) return st;
        }
    }
    unsigned chk_blocks = (unsigned)((stride_pos + 127) / 128);
    void* ca[] = {
        &stride_pos, &B, &N_pad, &null_unit, &run_lengths, &null_prob_arr,
        &lz_hi, &lz_lo, &b_ring, &t_ring, &tl_ring, &bl_ring,
        &p_acc, &c_acc, &gn_acc, &rp_acc, &ng_out, &flags_out
    };
    return p_cuLaunchKernel(fn_check, chk_blocks, 1, 1, 128, 1, 1, 0, stream, ca, nullptr);
}
"""


# === Compact transition reduction ===


@define(frozen=True, slots=True)
class CompactTransition:
    """Exact 8-aligned compact transition matrix for FP64 Tensor-Core inference.

    Examples:
        >>> "t_mat" in CompactTransition.__annotations__
        True
    """

    real_count: int
    real_pad: int
    ctx_pad: int
    null_unit: int
    base_null_prob: float
    t_mat: Tensor  # (real_pad, ctx_pad)
    t_mat_t: Tensor  # (ctx_pad, real_pad)
    real_unit: Tensor  # (real_count,) int32
    unit_real_offsets: Tensor  # (U + 1,) int32
    unit_real_states: Tensor  # (real_count,) int32
    init_a_real: Tensor  # (real_pad,) float64


def _verify_null_collapse(
    lm: NgramLM, null_unit: int, emit_real: np.ndarray, in_deg: np.ndarray
) -> bool:
    emit_null = np.flatnonzero(lm.state_last_unit == null_unit)
    expected_src = np.r_[0, emit_real]
    if emit_null.size != expected_src.size or bool(np.any(in_deg[emit_null] != 1)):
        return False
    null_src = lm.in_src[lm.in_edge_offsets[emit_null]]
    return (
        np.array_equal(null_src, expected_src)
        and np.array_equal(lm.bo_parent[emit_null], expected_src)
        and bool(np.all(lm.bo_weight[emit_null] == 1.0))
    )


def _verify_compact_invariants(
    lm: NgramLM,
    null_unit: int,
    emit_real: np.ndarray,
    in_deg: np.ndarray,
) -> bool:
    if lm.num_states < 2 or int(lm.state_last_unit[0]) != -1:
        return False
    if emit_real.size == 0 or emit_real.size > _MAX_COMPACT_REAL:
        return False
    silent = np.flatnonzero(lm.state_last_unit < 0)
    if bool(np.any(in_deg[silent] != 0)):
        return False
    return True if null_unit < 0 else _verify_null_collapse(lm, null_unit, emit_real, in_deg)


def _dense_composite_matrix(lm: NgramLM, null_unit: int) -> np.ndarray:
    m_states = lm.num_states
    in_prob = np.array(lm.in_prob, dtype=np.float64, copy=True)
    if null_unit >= 0:
        for dst in np.flatnonzero(lm.state_last_unit == null_unit):
            in_prob[int(lm.in_edge_offsets[dst]) : int(lm.in_edge_offsets[dst + 1])] = 1.0
    b_mat = np.eye(m_states, dtype=np.float64)
    for d in range(lm.max_depth - 1, -1, -1):
        for c in range(int(lm.depth_offsets[d]), int(lm.depth_offsets[d + 1])):
            for at in range(int(lm.bo_child_offsets[c]), int(lm.bo_child_offsets[c + 1])):
                ch = int(lm.bo_children[at])
                b_mat[c, :] += lm.bo_weight[ch] * b_mat[ch, :]
    a_mat = np.zeros((m_states, m_states), dtype=np.float64)
    for dst in range(1, m_states):
        for e in range(int(lm.in_edge_offsets[dst]), int(lm.in_edge_offsets[dst + 1])):
            a_mat[dst, int(lm.in_src[e])] += in_prob[e]
    return a_mat @ b_mat


def build_compact_transition(
    lm: NgramLM, device: torch.device, *, allow_cpu: bool = False
) -> CompactTransition | None:
    """Build exact 8-aligned dense ``(R_pad, N_pad)`` operator for CUDA Tensor Cores.

    Returns ``None`` on CPU (unless ``allow_cpu=True`` for host parity testing) or when
    the automaton exceeds compact limits or lacks the exact silent/null collapse structure.

    Examples:
        >>> from cipher_methods.fast_gpu.ngram import build_ngram_lm
        >>> lm = build_ngram_lm([("a", "b")] * 4, ["a", "b"], order=2)
        >>> build_compact_transition(lm, torch.device("cpu")) is None
        True
    """
    if device.type != "cuda" and not allow_cpu:
        return None
    null_unit = lm.num_units - 1 if lm.null_prior > 0.0 else -1
    emit_real = np.flatnonzero((lm.state_last_unit >= 0) & (lm.state_last_unit != null_unit))
    in_deg = lm.in_edge_offsets[1:] - lm.in_edge_offsets[:-1]
    if not _verify_compact_invariants(lm, null_unit, emit_real, in_deg):
        return None
    t_full = _dense_composite_matrix(lm, null_unit)
    ctx_states = np.r_[0, emit_real]
    r_cnt = int(emit_real.size)
    r_pad = ((r_cnt + 7) // 8) * 8
    n_pad = ((r_cnt + 1 + 7) // 8) * 8
    t_pad = np.zeros((r_pad, n_pad), dtype=np.float64)
    t_pad[:r_cnt, : r_cnt + 1] = t_full[np.ix_(emit_real, ctx_states)]
    t_mat = torch.tensor(t_pad, dtype=_F64, device=device)
    t_mat_t = t_mat.t().contiguous()
    real_u = np.ascontiguousarray(lm.state_last_unit[emit_real], dtype=np.int32)
    u_counts = np.bincount(real_u, minlength=lm.num_units)
    u_offsets = np.ascontiguousarray(np.r_[0, u_counts.cumsum()], dtype=np.int32)
    u_states = np.ascontiguousarray(np.argsort(real_u, kind="stable"), dtype=np.int32)
    return CompactTransition(
        real_count=r_cnt,
        real_pad=r_pad,
        ctx_pad=n_pad,
        null_unit=null_unit,
        base_null_prob=float(lm.null_prior),
        t_mat=t_mat,
        t_mat_t=t_mat_t,
        real_unit=torch.tensor(real_u, dtype=_I32, device=device),
        unit_real_offsets=torch.tensor(u_offsets, dtype=_I32, device=device),
        unit_real_states=torch.tensor(u_states, dtype=_I32, device=device),
        init_a_real=t_mat[:, 0].contiguous(),
    )


# === C++ cuBLAS host driver ===


def find_cublas_library() -> str:
    """Locate the first loadable ``libcublas.so`` (excluding cuBLASLt) for CUDA GEMMs."""
    root = Path(torch.__file__).resolve().parent
    cands = (
        sorted(glob.glob(str(root.parent / "nvidia" / "**" / "libcublas.so*"), recursive=True))
        + sorted(glob.glob(str(root / "lib" / "libcublas.so*")))
        + ["libcublas.so.13", "libcublas.so.12", "libcublas.so"]
    )
    tried: list[str] = []
    for path in cands:
        if "Lt" in Path(path).name:
            continue
        tried.append(path)
        try:
            ct.CDLL(path)
            return path
        except OSError:
            continue
    raise RuntimeError(
        f"No loadable libcublas.so found for CUDA Tensor-Core inference (tried {tried[:8]})"
    )


_find_cublas_library = find_cublas_library


def _build_driver_so(binary: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="fast-gpu-tc-", dir=binary.parent) as work:
        cpp, output = Path(work) / "tc_drv.cpp", Path(work) / binary.name
        cpp.write_text(_CPP_DRIVER_SRC)
        link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        proc = subprocess.run(
            [
                cxx_compiler(),
                "-std=c++17",
                "-O3",
                "-fPIC",
                link,
                str(cpp),
                "-o",
                str(output),
                "-ldl",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=_COMPILE_TIMEOUT,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Tensor-Core C++ driver compilation failed:\n{proc.stderr}")
        os.replace(output, binary)


@cache
def _tc_driver() -> Any:  # Any: ctypes CDLL wrapper at foreign-function boundary
    folder = cache_directory()
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(_CPP_DRIVER_SRC.encode("utf-8")).hexdigest()[:16]
    binary = folder / f"fast-gpu-tc-{digest}.so"
    if not binary.exists():
        if fcntl is not None:
            with (folder / "fast-gpu-tc.lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not binary.exists():
                    _build_driver_so(binary)
        else:
            _build_driver_so(binary)
    lib = ct.CDLL(str(binary))
    lib.tc_driver_init.argtypes = [ct.c_char_p]
    lib.tc_driver_init.restype = ct.c_int
    lib.tc_run_logz_chunk.restype = ct.c_int
    lib.tc_run_estep_chunk.restype = ct.c_int
    status = int(lib.tc_driver_init(_find_cublas_library().encode("utf-8")))
    if status != 0:
        raise RuntimeError(f"tc_driver_init failed with status {status}")
    return lib


# === Reusable chunk planning & scratch ===


@define(frozen=True, slots=True)
class _ChunkMeta:
    orig_sel_pos: tuple[int, ...]
    orig_sel_dev: Tensor
    lengths: tuple[int, ...]
    max_len: int
    run_offsets_dev: Tensor
    run_lengths_dev: Tensor
    n_act_by_p: np.ndarray
    n_trans_by_p: np.ndarray
    end_offsets: np.ndarray
    end_locs_dev: Tensor


@define(slots=True)
class TensorCoreScratch:
    """Reusable flat contiguous device buffers for Tensor-Core DP chunks.

    Examples:
        >>> TensorCoreScratch().max_rows
        0
    """

    max_rows: int = 0
    max_stride: int = 0
    max_beta_rows: int = 0
    flat_a_real: Tensor | None = None
    flat_merged: Tensor | None = None
    flat_sig: Tensor | None = None
    flat_sig_lo: Tensor | None = None
    flat_live: Tensor | None = None
    flat_beta_ring: Tensor | None = None
    flat_tau_ring: Tensor | None = None
    flat_tau_lo: Tensor | None = None
    flat_bs_live: Tensor | None = None
    b_real: Tensor | None = None
    b_null: Tensor | None = None
    ref_hi: Tensor | None = None
    ref_lo: Tensor | None = None
    lz_hi: Tensor | None = None
    lz_lo: Tensor | None = None
    pieces_acc: Tensor | None = None
    cov_acc: Tensor | None = None
    gn_acc: Tensor | None = None
    rp_acc: Tensor | None = None
    ng_out: Tensor | None = None
    flags_buf: Tensor | None = None
    plan_key: tuple[tuple[int, ...], int] | None = None
    plan_chunks: tuple[_ChunkMeta, ...] = ()

    def ensure_fwd(
        self, rows: int, r_pad: int, n_pad: int, device: torch.device
    ) -> None:
        if (
            self.flat_a_real is not None
            and self.max_rows >= rows
            and self.flat_a_real.numel() >= rows * r_pad
            and self.flat_merged is not None
            and self.flat_merged.numel() >= rows * n_pad
        ):
            return
        self.max_rows = max(rows, self.max_rows)
        self.flat_a_real = None
        self.flat_merged = None
        self.flat_sig = None
        self.flat_sig_lo = None
        self.flat_live = None
        self.flat_a_real = torch.empty(self.max_rows * r_pad, dtype=_F64, device=device)
        self.flat_merged = torch.empty(self.max_rows * n_pad, dtype=_F64, device=device)
        self.flat_sig = torch.empty(self.max_rows, dtype=_F64, device=device)
        self.flat_sig_lo = torch.empty(self.max_rows, dtype=_F64, device=device)
        self.flat_live = torch.empty(self.max_rows, dtype=_I32, device=device)

    def ensure_bwd(
        self,
        stride_pos: int,
        beta_slots: int,
        r_pad: int,
        n_pad: int,
        device: torch.device,
    ) -> None:
        beta_rows = beta_slots * stride_pos
        need_beta = (
            self.flat_beta_ring is None
            or self.max_beta_rows < beta_rows
            or self.flat_beta_ring.numel() < beta_rows * n_pad
        )
        need_stride = self.b_real is None or self.max_stride < stride_pos
        if not need_beta and not need_stride:
            return
        if need_beta:
            self.max_beta_rows = max(beta_rows, self.max_beta_rows)
            mb = self.max_beta_rows
            self.flat_beta_ring = None
            self.flat_tau_ring = None
            self.flat_tau_lo = None
            self.flat_bs_live = None
            self.flat_beta_ring = torch.empty(mb * n_pad, dtype=_F64, device=device)
            self.flat_tau_ring = torch.empty(mb, dtype=_F64, device=device)
            self.flat_tau_lo = torch.empty(mb, dtype=_F64, device=device)
            self.flat_bs_live = torch.empty(mb, dtype=_I32, device=device)
        if need_stride:
            self.max_stride = max(stride_pos, self.max_stride)
            ms = self.max_stride
            self.b_real = None
            self.b_null = None
            self.b_real = torch.empty((ms, r_pad), dtype=_F64, device=device)
            self.b_null = torch.empty((ms, n_pad), dtype=_F64, device=device)
            self.ref_hi = torch.empty(ms, dtype=_F64, device=device)
            self.ref_lo = torch.empty(ms, dtype=_F64, device=device)
            self.lz_hi = torch.empty(ms, dtype=_F64, device=device)
            self.lz_lo = torch.empty(ms, dtype=_F64, device=device)
            self.pieces_acc = torch.empty(ms, dtype=_F64, device=device)
            self.cov_acc = torch.empty(ms, dtype=_F64, device=device)
            self.gn_acc = torch.empty(ms, dtype=_F64, device=device)
            self.rp_acc = torch.empty(ms, dtype=_F64, device=device)
            self.ng_out = torch.empty(ms, dtype=_F64, device=device)
            self.flags_buf = torch.empty(ms, dtype=_I32, device=device)


def _build_chunk_meta(
    chunk_sel: list[tuple[int, int, int]],
    offsets_host: tuple[int, ...],
    batch: int,
    device: torch.device,
) -> _ChunkMeta:
    sel_positions = tuple(s_pos for s_pos, _, _ in chunk_sel)
    lengths = tuple(ln for _, _, ln in chunk_sel)
    max_len = lengths[0]
    run_offsets = torch.tensor(
        [offsets_host[run_id] for _, run_id, _ in chunk_sel], dtype=_I64, device=device
    )
    run_lengths = torch.tensor(lengths, dtype=_I64, device=device)
    n_act = np.array(
        [sum(1 for ln in lengths if ln >= p) * batch for p in range(max_len + 1)], dtype=np.int32
    )
    n_trans = np.array(
        [sum(1 for ln in lengths if ln > p) * batch for p in range(max_len + 1)], dtype=np.int32
    )
    by_len: dict[int, list[int]] = {}
    for loc_r, ln in enumerate(lengths):
        by_len.setdefault(ln, []).append(loc_r)
    end_off = [0]
    end_locs: list[int] = []
    for p in range(max_len + 1):
        end_locs.extend(by_len.get(p, ()))
        end_off.append(len(end_locs))
    return _ChunkMeta(
        orig_sel_pos=sel_positions,
        orig_sel_dev=torch.tensor(sel_positions, dtype=_I64, device=device),
        lengths=lengths,
        max_len=max_len,
        run_offsets_dev=run_offsets,
        run_lengths_dev=run_lengths,
        n_act_by_p=n_act,
        n_trans_by_p=n_trans,
        end_offsets=np.array(end_off, dtype=np.int32),
        end_locs_dev=torch.tensor(end_locs if end_locs else [0], dtype=_I32, device=device),
    )


def _get_chunks(
    scratch: TensorCoreScratch,
    selected_ids: tuple[int, ...],
    all_lengths: tuple[int, ...],
    offsets_host: tuple[int, ...],
    batch: int,
    device: torch.device,
) -> tuple[_ChunkMeta, ...]:
    key = (selected_ids, batch)
    if scratch.plan_key == key:
        return scratch.plan_chunks
    items = sorted(
        [(pos, run_id, all_lengths[run_id]) for pos, run_id in enumerate(selected_ids)],
        key=lambda x: (-x[2], x[0]),
    )
    grouped: list[list[tuple[int, int, int]]] = []
    cur: list[tuple[int, int, int]] = []
    for item in items:
        cand = [*cur, item]
        if cur and (cand[0][2] + 1) * len(cand) * batch > MAX_CHUNK_ROWS:
            grouped.append(cur)
            cur = [item]
        else:
            cur = cand
    if cur:
        grouped.append(cur)
    chunks = tuple(_build_chunk_meta(ch, offsets_host, batch, device) for ch in grouped)
    scratch.plan_key = key
    scratch.plan_chunks = chunks
    return chunks


# === Public CUDA dispatch ===


def tc_chunk_metrics(lengths: tuple[int, ...], batch: int) -> tuple[int, int, int]:
    """Return ``(max_rows, max_stride, num_chunks)`` for greedy run chunking at ``batch``.

    Examples:
        >>> tc_chunk_metrics((10, 10), 4)
        (88, 8, 1)
    """
    sorted_lens = sorted(lengths, reverse=True)
    max_rows = 0
    max_stride = 0
    num_chunks = 0
    cur_max = 0
    cur_cnt = 0
    for ln in sorted_lens:
        cand_max = cur_max if cur_cnt > 0 else ln
        cand_cnt = cur_cnt + 1
        if cur_cnt > 0 and (cand_max + 1) * cand_cnt * batch > MAX_CHUNK_ROWS:
            max_rows = max(max_rows, (cur_max + 1) * cur_cnt * batch)
            max_stride = max(max_stride, cur_cnt * batch)
            num_chunks += 1
            cur_max = ln
            cur_cnt = 1
        else:
            if cur_cnt == 0:
                cur_max = ln
            cur_cnt += 1
    if cur_cnt > 0:
        max_rows = max(max_rows, (cur_max + 1) * cur_cnt * batch)
        max_stride = max(max_stride, cur_cnt * batch)
        num_chunks += 1
    return max_rows, max_stride, num_chunks


def tc_worst_case_chunk_metrics(
    lengths: tuple[int, ...], max_batch: int
) -> tuple[int, int]:
    """Return worst-case ``(max_rows, max_stride)`` across all active counts ``1..max_batch``.

    Active-lane compaction can cause greedy run chunking to pack more runs together when
    ``batch`` shrinks, increasing peak padded rows above the ``max_batch`` value.

    Examples:
        >>> rows, _ = tc_worst_case_chunk_metrics((79_999, 79_999), 11)
        >>> rows
        1600000
    """
    worst_rows = 0
    worst_stride = 0
    for b in range(1, max(1, max_batch) + 1):
        rows, stride, _ = tc_chunk_metrics(lengths, b)
        if rows > worst_rows:
            worst_rows = rows
        if stride > worst_stride:
            worst_stride = stride
    return worst_rows, worst_stride


def tc_log_partition(
    *,
    device: torch.device,
    compact: CompactTransition,
    scratch: TensorCoreScratch,
    selected_ids: tuple[int, ...],
    all_lengths: tuple[int, ...],
    offsets_host: tuple[int, ...],
    windows: Tensor,
    occurrence: Tensor,
    units: int,
    codes: int,
    occurrences: int,
    max_count: int,
    batch: int,
    tilted: int,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    log_z_out: Tensor,
    flags_out: Tensor,
) -> None:
    """Run exact Tensor-Core forward log-partition over ``selected_ids``.

    Examples:
        >>> callable(tc_log_partition)
        True
    """
    drv = _tc_driver()
    fn_fwd = cuda_function(device, "tc_fwd_pad")
    ring_w = max_count + 1
    smem_fwd = 180 * 8
    chunks = _get_chunks(scratch, selected_ids, all_lengths, offsets_host, batch, device)
    max_stride = max(len(ch.orig_sel_pos) * batch for ch in chunks)
    scratch.ensure_fwd(ring_w * max_stride, compact.real_pad, compact.ctx_pad, device)
    if scratch.flags_buf is None or scratch.flags_buf.numel() < max_stride:
        scratch.flags_buf = torch.empty(max_stride, dtype=_I32, device=device)
    assert scratch.flat_a_real is not None and scratch.flat_merged is not None
    assert scratch.flat_sig is not None and scratch.flat_sig_lo is not None
    assert scratch.flat_live is not None and scratch.flags_buf is not None

    stream_p = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    for ch in chunks:
        n_runs = len(ch.orig_sel_pos)
        stride_pos = n_runs * batch
        a_ring = scratch.flat_a_real[: ring_w * stride_pos * compact.real_pad].view(
            ring_w, stride_pos, compact.real_pad
        )
        m_ring = scratch.flat_merged[: ring_w * stride_pos * compact.ctx_pad].view(
            ring_w, stride_pos, compact.ctx_pad
        )
        s_ring = scratch.flat_sig[: ring_w * stride_pos].view(ring_w, stride_pos)
        sl_ring = scratch.flat_sig_lo[: ring_w * stride_pos].view(ring_w, stride_pos)
        lv_ring = scratch.flat_live[: ring_w * stride_pos].view(ring_w, stride_pos)
        fl_c = scratch.flags_buf[:stride_pos]
        s_ring.fill_(float("-inf"))
        s_ring[0].zero_()
        sl_ring.zero_()
        lv_ring.zero_()
        lv_ring[0].fill_(1)
        m_ring[0].zero_()
        m_ring[0, :, 0] = 1.0
        a_ring[0].copy_(compact.init_a_real.unsqueeze(0).expand(stride_pos, compact.real_pad))
        fl_c.zero_()

        rc = int(
            drv.tc_run_logz_chunk(
                fn_fwd,
                stream_p,
                ct.c_int(ch.max_len),
                ct.c_int(batch),
                ct.c_int(units),
                ct.c_int(compact.real_count),
                ct.c_int(compact.real_pad),
                ct.c_int(compact.ctx_pad),
                ct.c_int(codes),
                ct.c_int(occurrences),
                ct.c_int(max_count),
                ct.c_int(int(tilted)),
                ct.c_int(compact.null_unit),
                ct.c_double(compact.base_null_prob),
                ct.c_int(ring_w),
                ct.c_int(stride_pos),
                ct.c_int(smem_fwd),
                ch.n_act_by_p.ctypes.data_as(ct.c_void_p),
                ch.n_trans_by_p.ctypes.data_as(ct.c_void_p),
                ct.c_void_p(ch.run_offsets_dev.data_ptr()),
                ct.c_void_p(windows.data_ptr()),
                ct.c_void_p(occurrence.data_ptr()),
                ct.c_void_p(compact.real_unit.data_ptr()),
                ct.c_void_p(th.data_ptr()),
                ct.c_void_p(damp_t.data_ptr()),
                ct.c_void_p(lam_t.data_ptr()),
                ct.c_void_p(null_prob_t.data_ptr()),
                ct.c_void_p(a_ring.data_ptr()),
                ct.c_void_p(m_ring.data_ptr()),
                ct.c_void_p(s_ring.data_ptr()),
                ct.c_void_p(sl_ring.data_ptr()),
                ct.c_void_p(lv_ring.data_ptr()),
                ct.c_void_p(fl_c.data_ptr()),
                ct.c_void_p(compact.t_mat_t.data_ptr()),
            )
        )
        if rc != 0:
            raise RuntimeError(f"tc_run_logz_chunk failed with code {rc}")
        fl_view = fl_c.view(n_runs, batch)
        for loc_r, (sel_pos, ln) in enumerate(zip(ch.orig_sel_pos, ch.lengths, strict=True)):
            slot = ln % ring_w
            s0, s1 = loc_r * batch, (loc_r + 1) * batch
            alive = lv_ring[slot, s0:s1] != 0
            fl_r = torch.where(alive | (fl_view[loc_r] != 0), fl_view[loc_r], 1)
            flags_out[sel_pos] = fl_r
            log_z_out[sel_pos] = torch.where(fl_r == 0, s_ring[slot, s0:s1], float("-inf"))


def tc_e_step(
    *,
    device: torch.device,
    compact: CompactTransition,
    scratch: TensorCoreScratch,
    selected_ids: tuple[int, ...],
    all_lengths: tuple[int, ...],
    offsets_host: tuple[int, ...],
    windows: Tensor,
    occurrence: Tensor,
    units: int,
    codes: int,
    occurrences: int,
    max_count: int,
    batch: int,
    tilted: int,
    want_grad: bool,
    want_post: bool,
    zero_face: bool,
    save_beta_all: bool = False,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    counts: Tensor,
    gradient: Tensor,
    posterior: Tensor,
    log_z_out: Tensor,
    pieces_out: Tensor,
    coverage_out: Tensor,
    null_grad_out: Tensor,
    flags_out: Tensor,
) -> bool:
    """Run exact Tensor-Core forward-backward E-step; return False if rescue is needed.

    Examples:
        >>> callable(tc_e_step)
        True
    """
    drv = _tc_driver()
    fn_fwd = cuda_function(device, "tc_fwd_pad")
    fn_bwd = cuda_function(device, "tc_bwd_pad")
    fn_norm = cuda_function(device, "tc_norm_pad")
    fn_init = cuda_function(device, "tc_init_end_pad")
    fn_check = cuda_function(device, "tc_check_finish")
    ring_w = max_count + 1
    smem_fwd = 180 * 8
    smem_bwd = 180 * 8
    smem_norm = 80 * 8
    chunks = _get_chunks(scratch, selected_ids, all_lengths, offsets_host, batch, device)
    if save_beta_all and len(chunks) != 1:
        raise ValueError("save_beta_all=True requires all selected runs to fit in one TC chunk")
    max_rows = max((ch.max_len + 1) * len(ch.orig_sel_pos) * batch for ch in chunks)
    max_stride = max(len(ch.orig_sel_pos) * batch for ch in chunks)
    beta_slots = (chunks[0].max_len + 1) if save_beta_all else ring_w
    scratch.ensure_fwd(max_rows, compact.real_pad, compact.ctx_pad, device)
    scratch.ensure_bwd(max_stride, beta_slots, compact.real_pad, compact.ctx_pad, device)
    assert scratch.flat_a_real is not None and scratch.flat_merged is not None
    assert scratch.flat_sig is not None and scratch.flat_sig_lo is not None
    assert scratch.flat_live is not None and scratch.flat_beta_ring is not None
    assert scratch.flat_tau_ring is not None and scratch.flat_tau_lo is not None
    assert scratch.flat_bs_live is not None and scratch.b_real is not None
    assert scratch.b_null is not None and scratch.ref_hi is not None and scratch.ref_lo is not None
    assert scratch.lz_hi is not None and scratch.lz_lo is not None
    assert scratch.pieces_acc is not None and scratch.cov_acc is not None
    assert scratch.gn_acc is not None and scratch.rp_acc is not None
    assert scratch.ng_out is not None and scratch.flags_buf is not None

    single_k1 = 1 if (len(selected_ids) == 1 and max_count == 1) else 0
    stream_p = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)

    for ch in chunks:
        n_runs = len(ch.orig_sel_pos)
        stride_pos = n_runs * batch
        rows = ch.max_len + 1
        a_all = scratch.flat_a_real[: rows * stride_pos * compact.real_pad].view(
            rows, stride_pos, compact.real_pad
        )
        m_all = scratch.flat_merged[: rows * stride_pos * compact.ctx_pad].view(
            rows, stride_pos, compact.ctx_pad
        )
        s_all = scratch.flat_sig[: rows * stride_pos].view(rows, stride_pos)
        sl_all = scratch.flat_sig_lo[: rows * stride_pos].view(rows, stride_pos)
        lv_all = scratch.flat_live[: rows * stride_pos].view(rows, stride_pos)
        b_slots = rows if save_beta_all else ring_w
        b_ring = scratch.flat_beta_ring[: b_slots * stride_pos * compact.ctx_pad].view(
            b_slots, stride_pos, compact.ctx_pad
        )
        t_ring = scratch.flat_tau_ring[: b_slots * stride_pos].view(b_slots, stride_pos)
        tl_ring = scratch.flat_tau_lo[: b_slots * stride_pos].view(b_slots, stride_pos)
        bl_ring = scratch.flat_bs_live[: b_slots * stride_pos].view(b_slots, stride_pos)
        s_all[0].zero_()
        sl_all[0].zero_()
        lv_all[0].fill_(1)
        m_all[0].zero_()
        m_all[0, :, 0] = 1.0
        a_all[0].copy_(compact.init_a_real.unsqueeze(0).expand(stride_pos, compact.real_pad))
        t_ring.fill_(float("-inf"))
        tl_ring.zero_()
        bl_ring.zero_()
        scratch.pieces_acc[:stride_pos].zero_()
        scratch.cov_acc[:stride_pos].zero_()
        scratch.gn_acc[:stride_pos].zero_()
        scratch.rp_acc[:stride_pos].zero_()
        scratch.ng_out[:stride_pos].zero_()
        scratch.flags_buf[:stride_pos].zero_()

        rc = int(
            drv.tc_run_estep_chunk(
                fn_fwd,
                fn_bwd,
                fn_norm,
                fn_init,
                fn_check,
                stream_p,
                ct.c_int(ch.max_len),
                ct.c_int(batch),
                ct.c_int(units),
                ct.c_int(compact.real_count),
                ct.c_int(compact.real_pad),
                ct.c_int(compact.ctx_pad),
                ct.c_int(codes),
                ct.c_int(occurrences),
                ct.c_int(max_count),
                ct.c_int(int(tilted)),
                ct.c_int(int(want_grad)),
                ct.c_int(int(want_post)),
                ct.c_int(int(zero_face)),
                ct.c_int(compact.null_unit),
                ct.c_double(compact.base_null_prob),
                ct.c_int(ring_w),
                ct.c_int(int(save_beta_all)),
                ct.c_int(stride_pos),
                ct.c_int(single_k1),
                ct.c_int(smem_fwd),
                ct.c_int(smem_bwd),
                ct.c_int(smem_norm),
                ch.n_act_by_p.ctypes.data_as(ct.c_void_p),
                ch.n_trans_by_p.ctypes.data_as(ct.c_void_p),
                ch.end_offsets.ctypes.data_as(ct.c_void_p),
                ct.c_void_p(ch.run_offsets_dev.data_ptr()),
                ct.c_void_p(ch.run_lengths_dev.data_ptr()),
                ct.c_void_p(windows.data_ptr()),
                ct.c_void_p(occurrence.data_ptr()),
                ct.c_void_p(compact.real_unit.data_ptr()),
                ct.c_void_p(compact.unit_real_offsets.data_ptr()),
                ct.c_void_p(compact.unit_real_states.data_ptr()),
                ct.c_void_p(th.data_ptr()),
                ct.c_void_p(damp_t.data_ptr()),
                ct.c_void_p(lam_t.data_ptr()),
                ct.c_void_p(null_prob_t.data_ptr()),
                ct.c_void_p(a_all.data_ptr()),
                ct.c_void_p(m_all.data_ptr()),
                ct.c_void_p(s_all.data_ptr()),
                ct.c_void_p(sl_all.data_ptr()),
                ct.c_void_p(lv_all.data_ptr()),
                ct.c_void_p(scratch.lz_hi.data_ptr()),
                ct.c_void_p(scratch.lz_lo.data_ptr()),
                ct.c_void_p(b_ring.data_ptr()),
                ct.c_void_p(t_ring.data_ptr()),
                ct.c_void_p(tl_ring.data_ptr()),
                ct.c_void_p(bl_ring.data_ptr()),
                ct.c_void_p(scratch.b_real.data_ptr()),
                ct.c_void_p(scratch.b_null.data_ptr()),
                ct.c_void_p(scratch.ref_hi.data_ptr()),
                ct.c_void_p(scratch.ref_lo.data_ptr()),
                ct.c_void_p(counts.data_ptr()),
                ct.c_void_p(gradient.data_ptr()),
                ct.c_void_p(posterior.data_ptr()),
                ct.c_void_p(scratch.pieces_acc.data_ptr()),
                ct.c_void_p(scratch.cov_acc.data_ptr()),
                ct.c_void_p(scratch.gn_acc.data_ptr()),
                ct.c_void_p(scratch.rp_acc.data_ptr()),
                ct.c_void_p(scratch.ng_out.data_ptr()),
                ct.c_void_p(scratch.flags_buf.data_ptr()),
                ct.c_void_p(compact.t_mat.data_ptr()),
                ct.c_void_p(compact.t_mat_t.data_ptr()),
                ct.c_void_p(ch.end_locs_dev.data_ptr()),
            )
        )
        if rc != 0:
            raise RuntimeError(f"tc_run_estep_chunk failed with code {rc}")
        fl_c = scratch.flags_buf[:stride_pos].view(n_runs, batch)
        flags_out[ch.orig_sel_dev] = fl_c
        log_z_out[ch.orig_sel_dev] = scratch.lz_hi[:stride_pos].view(n_runs, batch)
        pieces_out[ch.orig_sel_dev] = scratch.pieces_acc[:stride_pos].view(n_runs, batch)
        coverage_out[ch.orig_sel_dev] = scratch.cov_acc[:stride_pos].view(n_runs, batch)
        null_grad_out[ch.orig_sel_dev] = scratch.ng_out[:stride_pos].view(n_runs, batch)

    return not bool(((flags_out & _RESCUE_FLAG) != 0).any().item())


def tc_fill_post_tile(
    *,
    device: torch.device,
    compact: CompactTransition,
    scratch: TensorCoreScratch,
    windows: Tensor,
    occurrence: Tensor,
    units: int,
    codes: int,
    occurrences: int,
    max_count: int,
    batch: int,
    u_start: int,
    u_tile: int,
    tilted: int,
    zero_face: bool,
    th: Tensor,
    damp_t: Tensor,
    lam_t: Tensor,
    null_prob_t: Tensor,
    post_tile: Tensor,
    flags_out: Tensor,
) -> None:
    """Populate a ``(B, O, u_tile)`` posterior slice from saved single-chunk TC states.

    Must be called immediately after ``tc_e_step(..., save_beta_all=True)`` on the same
    ``scratch`` before any other call overwrites ``scratch``.

    Examples:
        >>> callable(tc_fill_post_tile)
        True
    """
    from ._native import NativeArg, launch

    if len(scratch.plan_chunks) != 1:
        raise RuntimeError("tc_fill_post_tile requires a single-chunk saved TC E-step")
    ch = scratch.plan_chunks[0]
    n_runs = len(ch.orig_sel_pos)
    stride_pos = n_runs * batch
    rows = ch.max_len + 1
    assert scratch.flat_a_real is not None and scratch.flat_merged is not None
    assert scratch.flat_sig is not None and scratch.flat_sig_lo is not None
    assert scratch.flat_live is not None and scratch.flat_beta_ring is not None
    assert scratch.flat_tau_ring is not None and scratch.flat_tau_lo is not None
    assert scratch.flat_bs_live is not None and scratch.lz_hi is not None
    assert scratch.lz_lo is not None and scratch.flags_buf is not None
    args: dict[str, NativeArg] = {
        "max_Lc": ch.max_len,
        "stride_pos": stride_pos,
        "B": batch,
        "U": units,
        "R": compact.real_count,
        "R_pad": compact.real_pad,
        "N_pad": compact.ctx_pad,
        "S": codes,
        "O": occurrences,
        "K": max_count,
        "u_start": u_start,
        "u_tile": u_tile,
        "tilted": int(tilted),
        "zero_face": int(zero_face),
        "null_unit": compact.null_unit,
        "base_null_prob": compact.base_null_prob,
        "run_offsets": ch.run_offsets_dev,
        "run_lengths": ch.run_lengths_dev,
        "windows": windows,
        "occurrence": occurrence,
        "unit_real_offsets": compact.unit_real_offsets,
        "unit_real_states": compact.unit_real_states,
        "theta": th,
        "damp_in": damp_t,
        "lam_arr": lam_t,
        "null_prob_arr": null_prob_t,
        "a_real_all": scratch.flat_a_real[: rows * stride_pos * compact.real_pad],
        "merged_all": scratch.flat_merged[: rows * stride_pos * compact.ctx_pad],
        "sig_all": scratch.flat_sig[: rows * stride_pos],
        "sig_lo_all": scratch.flat_sig_lo[: rows * stride_pos],
        "live_all": scratch.flat_live[: rows * stride_pos],
        "log_z_hi_arr": scratch.lz_hi[:stride_pos],
        "log_z_lo_arr": scratch.lz_lo[:stride_pos],
        "beta_all": scratch.flat_beta_ring[: rows * stride_pos * compact.ctx_pad],
        "tau_all": scratch.flat_tau_ring[: rows * stride_pos],
        "tau_lo_all": scratch.flat_tau_lo[: rows * stride_pos],
        "bs_live_all": scratch.flat_bs_live[: rows * stride_pos],
        "post_tile": post_tile,
        "flags_out": scratch.flags_buf[:stride_pos],
    }
    launch(device, "tc_post_tile", ch.max_len * stride_pos, 128, 128 * 8, args)
    fl_c = scratch.flags_buf[:stride_pos].view(n_runs, batch)
    flags_out[ch.orig_sel_dev] |= fl_c
