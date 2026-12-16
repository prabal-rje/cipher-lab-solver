"""Compile and launch pure-FP64 CUDA/C++17 kernels with NVRTC or serial host emulation.

File map:
- Source inspection: parse kernel signatures directly from ``kernels.cu``.
- CPU host compilation: build a C++17 shared library that executes the exact kernel bodies.
- CUDA compilation: NVRTC with ``--fmad=true`` and dynamic shared-memory opt-in per device.
- Launch boundary: typed ctypes marshaling confined strictly to the foreign-function edge.
"""

from __future__ import annotations

import ctypes as ct
import ctypes.util
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from functools import cache
from pathlib import Path
from typing import Any, Literal

from attrs import define

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

import torch
from torch import Tensor

type NativeArg = Tensor | int | float
type KernelName = Literal[
    "fast_pr1_project",
    "fast_pr1_project_tile",
    "fast_ngram_e_step",
    "fast_ngram_probe",
    "fast_ngram_logz",
    "fast_ngram_viterbi",
    "tc_fwd_pad",
    "tc_bwd_pad",
    "tc_norm_pad",
    "tc_init_end_pad",
    "tc_check_finish",
    "tc_post_tile",
    "w2_prepare_init",
    "w2_fwd_pad",
    "w2_init_end_pad",
    "w2_bwd_pad",
    "w2_norm_pad",
    "w2_post_tile",
    "w2_probe_fwd_pad",
]

_SOURCE = Path(__file__).with_name("kernels.cu")
_COMPILE_TIMEOUT = 120
_CU_ATTR_MAX_DYNAMIC_SMEM = 8  # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
_CU_ATTR_PREF_SMEM_CARVEOUT = 9  # CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
_CU_DEV_ATTR_MP_COUNT = 16  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
_CU_DEV_ATTR_MAX_SMEM_PER_MP = 81  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR
_CU_DEV_ATTR_MAX_SMEM_OPTIN = 97  # CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
_HOST_HEADER = """#include <math.h>
#include <vector>
#define __global__
#define __device__
#define __shared__
#define __syncthreads() ((void)0)
struct Dim3 { unsigned int x; };
static thread_local Dim3 blockIdx, blockDim, gridDim, threadIdx;
static thread_local double* host_smem_ptr = nullptr;
inline double atomicAdd(double* p, double x) { double old = *p; *p += x; return old; }
inline int atomicOr(int* p, int x) { int old = *p; *p |= x; return old; }
"""


def cache_directory() -> Path:
    """Locate the writable native cache without modifying the package directory.

    Returns:
        ``CIPHER_BUILD_DIR`` when set; otherwise ``cipher-methods/native`` under
        ``XDG_CACHE_HOME``, or ``~/.cache`` when ``XDG_CACHE_HOME`` is unset.

    Examples:
        >>> cache_directory().is_absolute()
        True
    """
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.environ.get("CIPHER_BUILD_DIR", base / "cipher-methods/native")).resolve()


@cache
def _source() -> str:
    return _SOURCE.read_text()


@cache
def _signatures() -> dict[str, tuple[str, ...]]:
    stripped = re.sub(r"//[^\n]*", "", _source())
    found = re.findall(r'extern "C" __global__ void (\w+)\((.*?)\)\s*\{', stripped, re.S)
    return {
        name: tuple(" ".join(part.split()) for part in args.split(",") if part.strip())
        for name, args in found
    }


def _host_source() -> str:
    wrappers: list[str] = []
    for name, args in _signatures().items():
        names = ", ".join(arg.split()[-1] for arg in args)
        wrappers.append(
            f'extern "C" void host_{name}(int grid_x, int smem_bytes, {", ".join(args)}) {{'
            "std::vector<double> smem_buf((size_t)(smem_bytes / 8 + 64), 0.0);"
            "host_smem_ptr = smem_buf.data();"
            "gridDim.x = (unsigned int)grid_x; blockDim.x = 1; threadIdx.x = 0;"
            f"for (unsigned int bx = 0; bx < (unsigned int)grid_x; ++bx) {{"
            f"blockIdx.x = bx; {name}({names});"
            "}}"
        )
    return _HOST_HEADER + _source() + "\n" + "\n".join(wrappers)


def _ctype(argument: str) -> type[ct.c_void_p] | type[ct.c_double] | type[ct.c_int]:
    if "*" in argument:
        return ct.c_void_p
    return ct.c_double if argument.startswith("double ") else ct.c_int


def _cxx_compiler() -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        return env_cxx
    for name in ("clang++", "g++", "c++"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("No C++17 compiler found (set CXX or install clang++/g++)")


def _build_host(binary: Path, source: str) -> None:
    with tempfile.TemporaryDirectory(prefix="fast-gpu-host-", dir=binary.parent) as work:
        cpp, output = Path(work) / "fast_gpu.cpp", Path(work) / binary.name
        cpp.write_text(source)
        link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
        proc = subprocess.run(
            [
                _cxx_compiler(),
                "-std=c++17",
                "-O3",
                "-fPIC",
                link,
                str(cpp),
                "-o",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=_COMPILE_TIMEOUT,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Host C++17 compilation failed:\n{proc.stderr}")
        os.replace(output, binary)


@cache
def _cpu_kernels() -> dict[str, Any]:  # Any: ctypes foreign-function table
    folder = cache_directory()
    folder.mkdir(parents=True, exist_ok=True)
    suffix = ".dylib" if sys.platform == "darwin" else ".so"
    source = _host_source()
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
    binary = folder / f"fast-gpu-host-{digest}{suffix}"
    if not binary.exists():
        if fcntl is not None:
            with (folder / "fast-gpu-host.lock").open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not binary.exists():
                    _build_host(binary, source)
        else:
            _build_host(binary, source)
    lib = ct.CDLL(str(binary))
    out: dict[str, Any] = {}  # Any: ctypes function objects
    for name, args in _signatures().items():
        fn = getattr(lib, "host_" + name)
        fn.argtypes = [ct.c_int, ct.c_int, *(_ctype(arg) for arg in args)]
        fn.restype = None
        out[name] = fn
    return out


_NVRTC_REQUIRED_SYMBOLS: tuple[str, ...] = (
    "nvrtcCreateProgram",
    "nvrtcCompileProgram",
    "nvrtcDestroyProgram",
    "nvrtcGetProgramLogSize",
    "nvrtcGetProgramLog",
    "nvrtcGetCUBINSize",
    "nvrtcGetCUBIN",
    "nvrtcGetErrorString",
)


def _nvrtc_library_candidates(root: Path, found: str | None) -> tuple[str, ...]:
    names: list[str] = ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]
    if found and "builtins" not in Path(found).name.lower():
        names.append(found)
    search_dirs = (
        root / "lib",
        root.parent / "nvidia" / "cuda_nvrtc" / "lib",
        root.parent / "nvidia" / "cu13" / "lib",
    )
    for folder in search_dirs:
        for path in sorted(folder.glob("libnvrtc.so*")):
            if "builtins" not in path.name.lower():
                names.append(str(path))
    return tuple(dict.fromkeys(names))


@cache
def _nvrtc() -> ct.CDLL:
    root = Path(torch.__file__).resolve().parent
    found = ctypes.util.find_library("nvrtc")
    failures: list[OSError] = []
    for name in _nvrtc_library_candidates(root, found):
        try:
            lib = ct.CDLL(name)
        except OSError as error:
            failures.append(error)
            continue
        if not all(hasattr(lib, sym) for sym in _NVRTC_REQUIRED_SYMBOLS):
            failures.append(OSError(f"{name} does not export required NVRTC symbols"))
            continue
        return lib
    raise RuntimeError("NVRTC is required for CUDA execution") from failures[-1]


def _rtc_api(lib: ct.CDLL) -> None:
    ptr = ct.c_void_p
    spec: dict[str, list[Any]] = {  # Any: ctypes argtype definitions
        "nvrtcCreateProgram": [
            ct.POINTER(ptr),
            ct.c_char_p,
            ct.c_char_p,
            ct.c_int,
            ptr,
            ptr,
        ],
        "nvrtcCompileProgram": [ptr, ct.c_int, ct.POINTER(ct.c_char_p)],
        "nvrtcDestroyProgram": [ct.POINTER(ptr)],
        "nvrtcGetProgramLogSize": [ptr, ct.POINTER(ct.c_size_t)],
        "nvrtcGetProgramLog": [ptr, ptr],
        "nvrtcGetCUBINSize": [ptr, ct.POINTER(ct.c_size_t)],
        "nvrtcGetCUBIN": [ptr, ptr],
    }
    for name, args in spec.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, ct.c_int
    lib.nvrtcGetErrorString.argtypes, lib.nvrtcGetErrorString.restype = [ct.c_int], ct.c_char_p


def _rtc_check(lib: ct.CDLL, status: int) -> None:
    if status:
        raise RuntimeError(lib.nvrtcGetErrorString(status).decode())


def _rtc_bytes(lib: ct.CDLL, program: ct.c_void_p, kind: str) -> bytes:
    size = ct.c_size_t()
    _rtc_check(lib, getattr(lib, f"nvrtcGet{kind}Size")(program, ct.byref(size)))
    buf = ct.create_string_buffer(size.value)
    _rtc_check(lib, getattr(lib, f"nvrtcGet{kind}")(program, buf))
    return buf.raw


@cache
def compile_cuda(capability: str) -> bytes:
    """Compile all pure-FP64 CUDA kernels via NVRTC with FMA enabled.

    Args:
        capability: Target SM digits such as ``"80"`` (A100) or ``"90"`` (H100).

    Returns:
        Compiled CUBIN binary bytes.

    Examples:
        >>> callable(compile_cuda)
        True
    """
    if not re.fullmatch(r"[1-9][0-9]+", capability):
        raise ValueError("capability must contain SM digits")
    lib, program = _nvrtc(), ct.c_void_p()
    _rtc_api(lib)
    _rtc_check(
        lib,
        lib.nvrtcCreateProgram(
            ct.byref(program), _source().encode(), b"fast_gpu_kernels.cu", 0, None, None
        ),
    )
    options = (f"--gpu-architecture=sm_{capability}", "--fmad=true", "--std=c++17")
    args = (ct.c_char_p * len(options))(*(opt.encode() for opt in options))
    try:
        status = lib.nvrtcCompileProgram(program, len(options), args)
        if status:
            raise RuntimeError(_rtc_bytes(lib, program, "ProgramLog").decode())
        return _rtc_bytes(lib, program, "CUBIN")
    finally:
        _rtc_check(lib, lib.nvrtcDestroyProgram(ct.byref(program)))


@cache
def _driver() -> ct.CDLL:
    lib = ct.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    ptr = ct.c_void_p
    spec: dict[str, list[Any]] = {  # Any: ctypes argtype definitions
        "cuDeviceGet": [ct.POINTER(ct.c_int), ct.c_int],
        "cuDeviceGetAttribute": [ct.POINTER(ct.c_int), ct.c_int, ct.c_int],
        "cuModuleLoadData": [ct.POINTER(ptr), ptr],
        "cuModuleGetFunction": [ct.POINTER(ptr), ptr, ct.c_char_p],
        "cuFuncSetAttribute": [ptr, ct.c_int, ct.c_int],
        "cuLaunchKernel": [ptr, *([ct.c_uint] * 7), ptr, ptr, ptr],
        "cuGetErrorString": [ct.c_int, ct.POINTER(ct.c_char_p)],
    }
    for name, args in spec.items():
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, ct.c_int
    return lib


def _driver_check(status: int) -> None:
    if status:
        msg = ct.c_char_p()
        _driver().cuGetErrorString(status, ct.byref(msg))
        raise RuntimeError(msg.value.decode() if msg.value else f"CUDA error {status}")


@define(frozen=True, slots=True)
class _CudaModule:
    handle: ct.c_void_p
    functions: Mapping[str, ct.c_void_p]
    max_smem: int


@cache
def _device_limits(device: torch.device) -> tuple[int, int, int]:
    """Query exact hardware SM and opt-in SRAM limits via CUDA Driver API."""
    with torch.cuda.device(device):
        idx = torch.cuda.current_device()
    lib = _driver()
    cu_dev = ct.c_int()
    _driver_check(lib.cuDeviceGet(ct.byref(cu_dev), idx))
    optin, sms, per_mp = ct.c_int(), ct.c_int(), ct.c_int()
    _driver_check(lib.cuDeviceGetAttribute(ct.byref(optin), _CU_DEV_ATTR_MAX_SMEM_OPTIN, cu_dev))
    _driver_check(lib.cuDeviceGetAttribute(ct.byref(sms), _CU_DEV_ATTR_MP_COUNT, cu_dev))
    _driver_check(
        lib.cuDeviceGetAttribute(ct.byref(per_mp), _CU_DEV_ATTR_MAX_SMEM_PER_MP, cu_dev)
    )
    max_optin = max(48 * 1024, int(optin.value))
    return max_optin, max(1, int(sms.value)), max(max_optin, int(per_mp.value))


@cache
def _cuda_module(device: torch.device) -> _CudaModule:
    torch.empty(0, device=device)
    with torch.cuda.device(device):
        major, minor = torch.cuda.get_device_capability(device)
        if major < 6:
            raise RuntimeError("Native FP64 atomicAdd requires CUDA capability 6.0+")
        max_smem, _, _ = _device_limits(device)
        image = ct.create_string_buffer(compile_cuda(f"{major}{minor}"))
        lib, module = _driver(), ct.c_void_p()
        _driver_check(lib.cuModuleLoadData(ct.byref(module), image))
        functions: dict[str, ct.c_void_p] = {}
        dyn_limit = max(0, max_smem - 1024)
        for name in _signatures():
            fn = ct.c_void_p()
            _driver_check(lib.cuModuleGetFunction(ct.byref(fn), module, name.encode()))
            if name.startswith("fast_ngram_") and dyn_limit > 48 * 1024:
                _driver_check(lib.cuFuncSetAttribute(fn, _CU_ATTR_MAX_DYNAMIC_SMEM, dyn_limit))
                if name in ("fast_ngram_e_step", "fast_ngram_logz"):
                    _driver_check(lib.cuFuncSetAttribute(fn, _CU_ATTR_PREF_SMEM_CARVEOUT, 50))
            functions[name] = fn
        return _CudaModule(module, functions, dyn_limit)


def cuda_function(device: torch.device, name: KernelName) -> ct.c_void_p:
    """Return the compiled CUDA driver ``CUfunction`` handle for ``name`` on ``device``.

    Examples:
        >>> callable(cuda_function)
        True
    """
    return _cuda_module(device).functions[name]


def cxx_compiler() -> str:
    """Return the C++17 compiler executable used for native host helpers.

    Examples:
        >>> bool(cxx_compiler())
        True
    """
    return _cxx_compiler()


def max_shared_memory_bytes(device: torch.device) -> int:
    """Return the per-block opt-in dynamic shared memory limit on ``device``.

    Examples:
        >>> max_shared_memory_bytes(torch.device("cpu")) > 0
        True
    """
    if device.type != "cuda":
        return 228 * 1024
    return _cuda_module(device).max_smem


def recommended_workers(
    device: torch.device,
    smem_bytes: int,
    tasks: int,
    *,
    bytes_per_worker: int = 0,
    max_scratch_bytes: int | None = None,
) -> int:
    """Choose persistent worker count to saturate SMs within scratch memory budget.

    Examples:
        >>> recommended_workers(torch.device("cpu"), 65536, 10)
        1
    """
    if device.type != "cuda":
        return 1
    _, sms, smem_per_sm = _device_limits(device)
    per_sm = max(1, min(16, smem_per_sm // max(smem_bytes, 16 * 1024)))
    limit = sms * per_sm
    if bytes_per_worker > 0:
        if max_scratch_bytes is None:
            free_mem, _ = torch.cuda.mem_get_info(device)
            budget = max(bytes_per_worker, int(free_mem * 0.45))
        else:
            budget = max(bytes_per_worker, max_scratch_bytes)
        limit = min(limit, max(1, budget // bytes_per_worker))
    return max(1, min(tasks, limit))


def _c_value(value: NativeArg) -> Any:  # Any: ctypes scalar/pointer wrapper
    if isinstance(value, Tensor):
        return ct.c_void_p(value.data_ptr())
    if isinstance(value, int):
        if not -(1 << 31) <= value < (1 << 31):
            raise ValueError(f"Kernel integer {value} exceeds signed int32")
        return ct.c_int(value)
    return ct.c_double(value)


def launch(
    device: torch.device,
    name: KernelName,
    grid_x: int,
    block_x: int,
    smem_bytes: int,
    arguments: Mapping[str, NativeArg],
    *,
    elementwise: bool = False,
) -> None:
    """Launch a compiled FP64 kernel on CPU emulation or CUDA.

    Args:
        device: Target CPU or CUDA device.
        name: Kernel function name in ``kernels.cu``.
        grid_x: Number of threadblocks (or total items when ``elementwise=True``).
        block_x: Threads per block on CUDA (ignored on host emulation).
        smem_bytes: Dynamic shared-memory bytes requested per block.
        arguments: Mapping from C parameter names to tensors or scalars.
        elementwise: When True, ``grid_x`` is the total item count; CUDA converts
            it to ``ceil(grid_x / block_x)`` blocks while host runs ``grid_x`` items.

    Examples:
        >>> callable(launch)
        True
    """
    sig = _signatures()[name]
    values = tuple(_c_value(arguments[arg.split()[-1]]) for arg in sig)
    if device.type == "cpu":
        _cpu_kernels()[name](grid_x, smem_bytes, *values)
        return
    cuda_blocks = (grid_x + block_x - 1) // block_x if elementwise else grid_x
    with torch.cuda.device(device):
        fn = _cuda_module(device).functions[name]
        ptrs = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        stream = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        _driver_check(
            _driver().cuLaunchKernel(
                fn,
                max(1, cuda_blocks),
                1,
                1,
                block_x,
                1,
                1,
                smem_bytes,
                stream,
                ptrs,
                None,
            )
        )
