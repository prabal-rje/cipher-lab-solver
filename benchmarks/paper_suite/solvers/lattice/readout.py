"""Zero-cost Viterbi on the SDK plan with strict first-maximum ties.

The C++ loop preserves score order. It skips negative infinity only.
It has no access to any keys, answers or corpus files.
"""

from __future__ import annotations

import ctypes as ct
import math
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np
from attrs import define
from numpy.typing import NDArray

from cipher_methods.fast_gpu.wall2_model import (
    LabelKind,
    Wall2Run,
    Wall2ViterbiPlan,
    Wall2ViterbiResult,
    Wall2ViterbiStep,
)

__all__ = ["Readout"]

type _Array = NDArray[np.float64] | NDArray[np.int32]


class _Model(ct.Structure):
    _fields_ = [(k, ct.c_int32) for k in ("contexts", "slots", "width", "null")] + [
        (k, ct.c_void_p)
        for k in (
            "codes",
            "offsets",
            "ids",
            "units",
            "dst",
            "trans",
            "out",
            "n",
            "emit",
            "range_begin",
            "indices",
            "esc",
        )
    ]


@cache
def _library() -> ct.CDLL:
    with tempfile.TemporaryDirectory(prefix="readout-") as work:
        binary = Path(work) / "readout.so"
        source = Path(__file__).with_suffix(".cpp")
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-fPIC",
                "-O3",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-ffp-contract=off",
                "-shared",
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
            timeout=45,
        )
        lib = ct.CDLL(str(binary))
        lib.decode.argtypes = [ct.POINTER(_Model), ct.c_int32, ct.c_void_p, ct.c_void_p]
        lib.decode.restype = ct.c_double
        return lib


def _pack(v: Wall2ViterbiPlan) -> tuple[_Array, ...]:
    slots = v.code_slot_idx
    offsets = np.cumsum([0, *map(len, slots)], dtype=np.int32)
    ints = (offsets, np.concatenate(slots), v.op.slot_unit, v.op.slot_dst)
    uid = v.op.null_unit
    emit = np.array([math.log(x) if uid >= 0 and x > 0 else -math.inf for x in v.theta[:, uid]])
    trans = np.ascontiguousarray(v.log_trans.T, dtype=np.float64)
    if np.isnan(trans).any() or trans.shape != (v.op.num_slots, v.op.num_contexts):
        raise ValueError("Invalid Viterbi transition matrix")
    if max(trans.size, ints[1].size) >= 2**31:
        raise OverflowError("Viterbi plan exceeds signed index range")
    present = np.isfinite(trans)
    present[present.sum(1) * 2 >= v.op.num_contexts] = False
    ranges = np.cumsum(np.r_[0, present.sum(1)], dtype=np.int32)
    indices = (np.flatnonzero(present) % v.op.num_contexts).astype(np.int32)
    floats = (trans, np.concatenate(v.code_slot_log_th), v.log_n, emit)
    return (
        tuple(np.ascontiguousarray(x, dtype=np.int32) for x in ints)
        + tuple(np.ascontiguousarray(x, dtype=np.float64) for x in floats)
        + (ranges, indices)
    )


def _trace(
    links: NDArray[np.int32], dst: NDArray[np.int32], null: int, score: float
) -> Wall2ViterbiResult:
    steps: list[Wall2ViterbiStep] = []
    pos = len(dst) - 1
    while pos > 0 and math.isfinite(score):
        _, w, u, c = map(int, links[pos])
        if not 0 < w <= pos:
            raise RuntimeError("Broken Viterbi link")
        kind: LabelKind = "escape" if c < 0 else "null" if u == null else "lexical"
        steps.append(Wall2ViterbiStep(pos - w, pos, kind, u, c, int(dst[pos])))
        pos -= w
    return Wall2ViterbiResult(score, tuple(reversed(steps)))


@define(frozen=True, slots=True)
class Readout:
    """Reuse one trained plan for all passages.

    Examples:
        >>> callable(Readout.prepare)
        True
    """

    plan: Wall2ViterbiPlan
    _packed: tuple[_Array, ...]

    @classmethod
    def prepare(cls, plan: Wall2ViterbiPlan) -> Readout:
        """Pack transitions once.

        Args:
            plan: Fitting parameters with no local tilts.
        Returns:
            A reusable readout.
        Examples:
            >>> callable(Readout.prepare)
            True
        """
        return cls(plan, _pack(plan))

    def path(self, run: Wall2Run) -> Wall2ViterbiResult:
        """Compute the maximum labelled path without local costs.

        Args:
            run: Input run in the plan's coordinates.
        Returns:
            Complete path, or minus infinity and no steps.
        Raises:
            ValueError: A run does not fit its plan.
        Examples:
            >>> callable(Readout.path)
            True
        """
        v, n = self.plan, run.length
        rho = v.derived.rho_escape
        esc = np.array(
            [
                math.log(rho) + math.log(p) if p > 0 and rho > 0 else -math.inf
                for p in run.escape_probs
            ],
            dtype=np.float64,
        )
        raw = np.where(run.occ >= 0, run.win, -1)
        if raw.shape != (n + 1, run.max_width + 1) or raw.max() >= len(v.theta) or esc.size != n:
            raise ValueError("Invalid codes or escape array")
        if max((n + 1) * v.op.num_contexts, raw.size) >= 2**31:
            raise ValueError("Run exceeds signed index range")
        codes = np.ascontiguousarray(raw, dtype=np.int32)
        buffers = (codes, *self._packed, esc)
        model = _Model(
            v.op.num_contexts,
            v.op.num_slots,
            run.max_width,
            v.op.null_unit,
            *(a.ctypes.data for a in buffers),
        )
        links = np.zeros((n + 1, 4), dtype=np.int32)
        dst = np.zeros(n + 1, dtype=np.int32)
        score = float(_library().decode(ct.byref(model), n, links.ctypes.data, dst.ctypes.data))
        return _trace(links, dst, v.op.null_unit, score)
