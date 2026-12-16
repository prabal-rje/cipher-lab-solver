"""Lossless FP64 tilt storage (implicit zero, packed sparse, dense, or host memmap).

File map:
- Storage format enum and container: ``TiltFormat``, ``TiltStore``.
- Exact lossless conversion: ``from_dense``, ``to_dense``, ``slice_units``, ``update_units``.
- Host streaming / file-backed archive: ``HostMemmapTable`` and ``SavedTiltArchive``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from attrs import define
from torch import Tensor

type TiltFormat = Literal["zero", "packed", "dense"]
type _MemmapF64 = np.memmap[Any, np.dtype[np.float64]]  # Any: numpy shape parameter
_F64 = torch.float64
_PACK_MAX_DENSITY = 0.25
_MEMMAP_TRIGGER_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB early host file-backing trigger


# === Lossless FP64 TiltStore ===


@define(frozen=True, slots=True)
class TiltStore:
    """Lossless FP64 container for occurrence tilts ``(B, O, U)`` with zero/packed/dense modes.

    All three representations store exact IEEE-754 float64 entries without quantization or
    dropping any positive entry:
    - ``"zero"``: identically zero ``(B, O, U)`` tensor (0 payload bytes).
    - ``"packed"``: flat sorted 64-bit indices and exact FP64 nonzero values (used when
      nonzero density is strictly below 25%).
    - ``"dense"``: contiguous ``(B, O, U)`` float64 tensor.

    Examples:
        >>> z = TiltStore.zeros(2, 4, 3, torch.device("cpu"))
        >>> z.kind, z.nbytes(), z.to_dense().shape
        ('zero', 0, torch.Size([2, 4, 3]))
    """

    kind: TiltFormat
    shape: tuple[int, int, int]
    device: torch.device
    dense: Tensor | None = None
    flat_idx: Tensor | None = None
    values: Tensor | None = None

    @staticmethod
    def zeros(batch: int, occurrences: int, units: int, device: torch.device) -> TiltStore:
        """Create an implicit-zero ``TiltStore`` with zero payload bytes."""
        return TiltStore(kind="zero", shape=(batch, occurrences, units), device=device)

    @staticmethod
    def from_dense(
        tensor: Tensor, *, pack_threshold: float = _PACK_MAX_DENSITY
    ) -> TiltStore:
        """Store ``(B, O, U)`` float64 tensor losslessly using zero, packed, or dense mode.

        Examples:
            >>> t = torch.zeros((1, 10, 8), dtype=torch.float64)
            >>> t[0, 3, 5] = 1.25
            >>> s = TiltStore.from_dense(t)
            >>> s.kind, float(s.to_dense()[0, 3, 5].item())
            ('packed', 1.25)
        """
        if tensor.ndim != 3 or tensor.dtype != _F64:
            raise ValueError("TiltStore requires a 3D float64 tensor shaped (B, O, U)")
        shape = (int(tensor.shape[0]), int(tensor.shape[1]), int(tensor.shape[2]))
        total = tensor.numel()
        if total == 0:
            return TiltStore(kind="zero", shape=shape, device=tensor.device)
        flat = tensor.contiguous().view(-1)
        nz_idx = torch.nonzero(flat != 0.0, as_tuple=False).flatten()
        nnz = int(nz_idx.numel())
        if nnz == 0:
            return TiltStore(kind="zero", shape=shape, device=tensor.device)
        if float(nnz) / float(total) < pack_threshold:
            return TiltStore(
                kind="packed",
                shape=shape,
                device=tensor.device,
                flat_idx=nz_idx.to(dtype=torch.int64).contiguous(),
                values=flat.index_select(0, nz_idx).contiguous(),
            )
        return TiltStore(
            kind="dense",
            shape=shape,
            device=tensor.device,
            dense=tensor.contiguous().clone(),
        )

    def nbytes(self) -> int:
        """Return exact live payload bytes held by this store."""
        if self.kind == "zero":
            return 0
        if self.kind == "dense":
            assert self.dense is not None
            return int(self.dense.numel() * self.dense.element_size())
        assert self.flat_idx is not None and self.values is not None
        return int(
            self.flat_idx.numel() * self.flat_idx.element_size()
            + self.values.numel() * self.values.element_size()
        )

    def to_dense(self, *, device: torch.device | None = None) -> Tensor:
        """Materialize the exact contiguous ``(B, O, U)`` float64 tensor."""
        dev = self.device if device is None else device
        if self.kind == "zero":
            return torch.zeros(self.shape, dtype=_F64, device=dev)
        if self.kind == "dense":
            assert self.dense is not None
            return self.dense.to(device=dev, dtype=_F64).contiguous()
        assert self.flat_idx is not None and self.values is not None
        out = torch.zeros(
            self.shape[0] * self.shape[1] * self.shape[2], dtype=_F64, device=dev
        )
        out.index_copy_(
            0,
            self.flat_idx.to(device=dev, dtype=torch.int64),
            self.values.to(device=dev, dtype=_F64),
        )
        return out.view(self.shape)

    def to_device(self, device: torch.device) -> TiltStore:
        """Move the lossless store to ``device`` without materializing zeros."""
        if device == self.device:
            return self
        if self.kind == "zero":
            return TiltStore(kind="zero", shape=self.shape, device=device)
        if self.kind == "dense":
            assert self.dense is not None
            return TiltStore(
                kind="dense",
                shape=self.shape,
                device=device,
                dense=self.dense.to(device=device, dtype=_F64).contiguous(),
            )
        assert self.flat_idx is not None and self.values is not None
        return TiltStore(
            kind="packed",
            shape=self.shape,
            device=device,
            flat_idx=self.flat_idx.to(device=device, dtype=torch.int64).contiguous(),
            values=self.values.to(device=device, dtype=_F64).contiguous(),
        )

    def slice_units(
        self, u_start: int, u_tile: int, *, device: torch.device | None = None
    ) -> Tensor:
        """Materialize one contiguous ``(B, O, u_tile)`` slice losslessly."""
        dev = self.device if device is None else device
        b, o_cnt, u_cnt = self.shape
        if u_start < 0 or u_tile < 1 or u_start + u_tile > u_cnt:
            msg = f"Unit slice [{u_start}, {u_start + u_tile}) out of bounds [0, {u_cnt})"
            raise ValueError(msg)
        if self.kind == "zero":
            return torch.zeros((b, o_cnt, u_tile), dtype=_F64, device=dev)
        if self.kind == "dense":
            assert self.dense is not None
            return self.dense[:, :, u_start : u_start + u_tile].to(
                device=dev, dtype=_F64
            ).contiguous()
        assert self.flat_idx is not None and self.values is not None
        u_col = torch.remainder(self.flat_idx, u_cnt)
        mask = (u_col >= u_start) & (u_col < u_start + u_tile)
        out = torch.zeros(b * o_cnt * u_tile, dtype=_F64, device=dev)
        if bool(mask.any().item()):
            sel_idx = self.flat_idx[mask]
            bo_idx = torch.div(sel_idx, u_cnt, rounding_mode="floor")
            du = u_col[mask] - u_start
            local_idx = (bo_idx * u_tile + du).to(device=dev, dtype=torch.int64)
            out.index_copy_(0, local_idx, self.values[mask].to(device=dev, dtype=_F64))
        return out.view(b, o_cnt, u_tile)


# === Host streaming & early memmap archive ===


class HostKeyBuffer:
    """Host ``(N, S, U)`` FP64 key buffer switching to disk-backed ``memmap`` above trigger.

    Examples:
        >>> buf = HostKeyBuffer(2, 3, 2, memmap_trigger_bytes=1024)
        >>> buf.write_slice(0, torch.ones((2, 3, 2), dtype=torch.float64))
        >>> buf.read_indices([1]).shape
        torch.Size([1, 3, 2])
        >>> buf.close()
    """

    def __init__(
        self,
        total: int,
        codes: int,
        units: int,
        *,
        memmap_trigger_bytes: int = _MEMMAP_TRIGGER_BYTES,
        scratch_dir: Path | None = None,
    ) -> None:
        self.shape = (int(total), int(codes), int(units))
        self.nbytes = int(total) * int(codes) * int(units) * 8
        self._array: _MemmapF64 | None = None
        self._tensor: Tensor | None = None
        if self.nbytes >= memmap_trigger_bytes and self.nbytes > 0:
            base_dir = scratch_dir if scratch_dir is not None else Path(tempfile.gettempdir())
            base_dir.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix="fastgpu-keys-", suffix=".mmap", dir=str(base_dir))
            os.close(fd)
            path = Path(name)
            try:
                self._array = np.memmap(path, dtype=np.float64, mode="w+", shape=self.shape)
            finally:
                if path.exists():
                    path.unlink()
        else:
            self._tensor = torch.empty(self.shape, dtype=_F64, device="cpu")

    @property
    def is_memmap(self) -> bool:
        """Return True when backed by a temporary ``numpy.memmap`` file."""
        return self._array is not None

    def write_slice(self, offset: int, chunk: Tensor) -> None:
        """Write contiguous fitted key slice ``[offset : offset + chunk.shape[0]]``."""
        end = offset + int(chunk.shape[0])
        if self._array is not None:
            self._array[offset:end] = chunk.detach().to(device="cpu", dtype=_F64).numpy()
            self._array.flush()
        else:
            assert self._tensor is not None
            self._tensor[offset:end].copy_(chunk.detach().to(device="cpu", dtype=_F64))

    def read_indices(self, indices: list[int] | tuple[int, ...]) -> Tensor:
        """Load selected starts into a contiguous CPU float64 tensor."""
        if self._array is not None:
            sub = np.ascontiguousarray(self._array[list(indices)], dtype=np.float64)
            return torch.as_tensor(sub, dtype=_F64)
        assert self._tensor is not None
        idx_t = torch.tensor(list(indices), dtype=torch.long)
        return self._tensor.index_select(0, idx_t).contiguous()

    def read_slice(self, start: int, end: int) -> Tensor:
        """Load contiguous start slice ``[start:end]`` as a CPU float64 tensor."""
        if self._array is not None:
            sub = np.ascontiguousarray(self._array[start:end], dtype=np.float64)
            return torch.as_tensor(sub, dtype=_F64)
        assert self._tensor is not None
        return self._tensor[start:end].contiguous()

    def as_tensor(self) -> Tensor:
        """Return a CPU tensor view (zero-copy ``torch.as_tensor`` when memmap-backed)."""
        if self._array is not None:
            return torch.as_tensor(self._array, dtype=_F64)
        assert self._tensor is not None
        return self._tensor

    def close(self) -> None:
        """Flush and release the buffer handle (unlinked mmap stays live until GC)."""
        if self._array is not None:
            self._array.flush()
            self._array = None


class SavedTiltArchive:
    """Host archive of per-start warm tilts using lossless ``TiltStore`` + memmap spill.

    Spills large warm tilts onto disk whenever aggregate resident host bytes would exceed
    ``max_host_bytes`` (default ``2 GiB``), keeping total host RSS bounded even at
    ``U = 2,473`` across 250 starts.

    Examples:
        >>> arch = SavedTiltArchive(max_host_bytes=64)
        >>> t = torch.ones((4, 4), dtype=torch.float64)
        >>> arch.put(0, t)
        >>> torch.equal(arch.get(0, (4, 4)), t)
        True
        >>> arch.close()
    """

    def __init__(
        self,
        *,
        max_host_bytes: int = _MEMMAP_TRIGGER_BYTES,
        scratch_dir: Path | None = None,
    ) -> None:
        self._max_host_bytes = max(0, int(max_host_bytes))
        self._scratch_dir = scratch_dir
        self._stores: dict[int, TiltStore] = {}
        self._files: dict[int, Path] = {}
        self._host_bytes: int = 0

    @property
    def host_bytes(self) -> int:
        """Current resident RAM bytes held across in-memory warm tilts."""
        return self._host_bytes

    @property
    def spilled_count(self) -> int:
        """Number of warm tilts currently spilled to disk."""
        return len(self._files)

    def __contains__(self, start_idx: int) -> bool:
        return start_idx in self._stores or start_idx in self._files

    def _delete_entry(self, start_idx: int) -> None:
        old = self._stores.pop(start_idx, None)
        if old is not None:
            self._host_bytes -= old.nbytes()
        old_path = self._files.pop(start_idx, None)
        if old_path is not None and old_path.exists():
            old_path.unlink()

    def put(self, start_idx: int, tilt_2d: Tensor) -> None:
        """Store one ``(O, U)`` warm tilt losslessly, spilling to disk if host budget tight."""
        self._delete_entry(start_idx)
        cpu_t = tilt_2d.detach().to(device="cpu", dtype=_F64).contiguous()
        store = TiltStore.from_dense(cpu_t.unsqueeze(0))
        size = store.nbytes()
        if size == 0 or self._host_bytes + size <= self._max_host_bytes:
            self._stores[start_idx] = store
            self._host_bytes += size
            return
        base_dir = (
            self._scratch_dir if self._scratch_dir is not None else Path(tempfile.gettempdir())
        )
        base_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(
            prefix=f"fastgpu-tilt-{start_idx}-", suffix=".npz", dir=str(base_dir)
        )
        os.close(fd)
        path = Path(name)
        if store.kind == "packed":
            assert store.flat_idx is not None and store.values is not None
            np.savez(
                path,
                kind=np.array(1, dtype=np.int8),
                shape=np.array(store.shape, dtype=np.int64),
                flat_idx=store.flat_idx.numpy(),
                values=store.values.numpy(),
            )
        else:
            np.savez(
                path,
                kind=np.array(2, dtype=np.int8),
                shape=np.array(store.shape, dtype=np.int64),
                dense=cpu_t.numpy(),
            )
        self._files[start_idx] = path

    def get(self, start_idx: int, shape_ou: tuple[int, int]) -> Tensor:
        """Retrieve ``(O, U)`` float64 warm tilt (or zeros if absent)."""
        if start_idx in self._stores:
            return self._stores[start_idx].to_dense()[0]
        if start_idx in self._files:
            with np.load(self._files[start_idx]) as data:
                kind = int(data["kind"].item())
                if kind == 1:
                    sh = tuple(int(x) for x in data["shape"].tolist())
                    out = np.zeros(sh[0] * sh[1] * sh[2], dtype=np.float64)
                    out[data["flat_idx"]] = data["values"]
                    return torch.as_tensor(out.reshape(sh[1], sh[2]), dtype=_F64)
                return torch.as_tensor(
                    np.ascontiguousarray(data["dense"], dtype=np.float64), dtype=_F64
                )
        return torch.zeros(shape_ou, dtype=_F64)

    def clear(self) -> None:
        """Clear all entries and unlink any spilled temporary files."""
        self.close()

    def close(self) -> None:
        """Release memory and unlink all spilled temporary files."""
        self._stores.clear()
        self._host_bytes = 0
        for path in list(self._files.values()):
            if path.exists():
                path.unlink()
        self._files.clear()
