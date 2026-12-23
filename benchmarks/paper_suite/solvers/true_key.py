"""Training bound ``L(d)`` of fixed parameters, with the tilt ``d`` refined by sweeps.

The true-key diagnostic holds a gold ``theta`` (and the other parameters) fixed and
reports the same bound that ranks the starts of a fit: ``H(theta, d) - glyphs * gap(d)``.
The bound is certified at every ``d``; more sweeps only make it tighter.

The library has no public call that refines ``d`` while ``theta`` stays fixed, and the
library stays unchanged in this work. So ``profile_fixed_params`` runs the cohort's own
consistency sweep and final certification on one lane (private helpers, named below).
It gives the tilt the sweeps of one fitted start (``max_updates * pr1_inner_steps`` and
the four terminal sweeps) with every M-step removed. With ``max_updates=0`` it equals
``analyze_wall2_hills`` exactly; a differential test checks this.

At fixed ``theta`` the per-glyph gap falls about as ``1 / sweeps`` (on a 1,424-glyph
slice: 5.2e-5 after 500 sweeps, 2.4e-5 after 1,000). The library tolerance of 1e-6 is
therefore rarely met, and ``converged`` reports whether it was.

File map:

- ``FixedParams``, ``fixed_params_bytes``, ``save_fixed_params``, ``load_fixed_params``:
  the ``.npz`` file of one parameter point (true-key requests and exported starts).
- ``FixedBound``, ``sweep_budget`` and ``profile_fixed_params``: the bound.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch
from attrs import evolve, frozen
from numpy.typing import NDArray

from benchmarks.paper_suite import store
from benchmarks.paper_suite.solvers.em_problem import EmProblem
from cipher_methods.fast_gpu._wall2_tc import (
    Wall2BatchParams,
    build_wall2_code_occ_csr,
    build_wall2_compact_operator,
    prepare_wall2_batch,
)
from cipher_methods.fast_gpu._wall2_wave import Wall2WaveState
from cipher_methods.fast_gpu.engine import Device
from cipher_methods.fast_gpu.hills import profiled_training_lower_bound
from cipher_methods.fast_gpu.wall2_cohort import (
    Wall2CohortConfig,
    _certify_wave_final_state,  # pyright: ignore[reportPrivateUsage]
    _resolve_cohort_code_sigma,  # pyright: ignore[reportPrivateUsage]
    _run_pr1_sweep_for_wave,  # pyright: ignore[reportPrivateUsage]
)
from cipher_methods.fast_gpu.wall2_model import Wall2Params

__all__ = [
    "FixedBound",
    "FixedParams",
    "fixed_params_bytes",
    "load_fixed_params",
    "profile_fixed_params",
    "save_fixed_params",
    "sweep_budget",
]

_F64 = torch.float64
_TERMINAL_SWEEPS = 4  # the cohort's final sweeps before certification (``_run_one_wave``)


@frozen
class FixedParams:
    """Fixed parameters with the code and unit order they were built for."""

    params: Wall2Params
    codes: tuple[str, ...]
    units: tuple[str, ...]


def fixed_params_bytes(fixed: FixedParams) -> bytes:
    """Return the ``.npz`` bytes of fixed parameters (no pickled objects).

    Example:
        >>> p = Wall2Params(np.eye(2), np.ones(1), 0.5)
        >>> back = load_fixed_params(fixed_params_bytes(FixedParams(p, ("0", "1"), ("a", ""))))
        >>> back.codes, back.params.p_mark
        (('0', '1'), 0.5)
    """
    p = fixed.params
    buffer = io.BytesIO()
    np.savez(
        buffer,
        theta=np.asarray(p.theta, dtype=np.float64),
        unit_weights=np.asarray(p.unit_weights, dtype=np.float64),
        scalars=np.array([p.p_mark, p.rho_null_mid, p.rho_null_space, p.rho_escape]),
        codes=np.array(fixed.codes, dtype=np.str_),
        units=np.array(fixed.units, dtype=np.str_),
    )
    return buffer.getvalue()


def save_fixed_params(path: Path, fixed: FixedParams) -> None:
    """Write a fixed-parameter request file atomically (the true-key input of a job)."""
    store.write_bytes_atomic(path, fixed_params_bytes(fixed))


def _floats(value: object) -> NDArray[np.float64]:
    return np.asarray(value, dtype=np.float64)


def _strings(value: object) -> tuple[str, ...]:
    return tuple(str(item) for item in np.asarray(value, dtype=np.str_).tolist())


def load_fixed_params(data: bytes) -> FixedParams:
    """Read a fixed-parameter request file written by ``save_fixed_params``."""
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        theta = _floats(archive["theta"])
        weights = _floats(archive["unit_weights"])
        scalars = _floats(archive["scalars"])
        codes, units = _strings(archive["codes"]), _strings(archive["units"])
    if scalars.shape != (4,) or theta.shape != (len(codes), len(units)):
        raise ValueError("fixed parameters do not match their code and unit lists")
    p_mark, null_mid, null_space, escape = (float(x) for x in scalars)
    params = Wall2Params(theta, weights, p_mark, null_mid, null_space, escape)
    return FixedParams(params, codes, units)


@frozen
class FixedBound:
    """The bound of fixed parameters after the tilt refinement (``glyphs``: fitting positions)."""

    lower_bound: float | None
    objective: float
    dual_gap_sum: float | None
    glyphs: int
    sweeps: int
    converged: bool


def _torch_device(device: Device) -> torch.device:
    if device == "cuda":
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device(device)


def sweep_budget(cfg: Wall2CohortConfig) -> int:
    """Return the tilt sweeps that one start of a cohort with ``cfg`` receives.

    Example:
        >>> sweep_budget(Wall2CohortConfig(max_updates=500, pr1_inner_steps=1))
        504
    """
    return cfg.max_updates * cfg.pr1_inner_steps + _TERMINAL_SWEEPS


def profile_fixed_params(
    problem: EmProblem, params: Wall2Params, cfg: Wall2CohortConfig, device: Device
) -> FixedBound:
    """Refine ``d`` at fixed ``params`` and return the certified training bound.

    The tilt gets ``sweep_budget(cfg)`` sweeps; with ``cfg.fixed_sweeps`` off they stop
    early once the sweep gap is at most ``cfg.tolerance``. Parameters never change: no
    M-step runs.
    """
    dev = _torch_device(device)
    op, lattice, codes = problem.op, problem.lattice, problem.alphabet.codes
    cop = build_wall2_compact_operator(op, device=dev)
    batch = prepare_wall2_batch(lattice.runs, lattice.occurrences, device=dev)
    fixed_cfg = evolve(cfg, update_weights=False, update_channels=False)
    sigma_np, sigma_t = _resolve_cohort_code_sigma(codes, op.num_units, problem.fit, fixed_cfg, dev)
    bp = Wall2BatchParams.from_list([params], device=dev, lam=0.0)
    tilt: torch.Tensor | None = None
    sweeps = 0
    if sigma_t is not None:
        offsets, occurrences = build_wall2_code_occ_csr(lattice.ids, len(codes), dev)
        tilt_in = torch.zeros((1, batch.total_occurrences, cop.u_total), dtype=_F64, device=dev)
        tilt, _, sweeps = _run_pr1_sweep_for_wave(
            cop,
            batch,
            bp,
            offsets,
            occurrences,
            sigma_t,
            tilt_in,
            torch.empty_like(tilt_in),
            fixed_cfg,
            set(),
            0,
            steps_override=sweep_budget(cfg),
        )
    state = Wall2WaveState(lane_failed=[False], completed_updates=[0])
    _, _, summaries, _, _, _ = _certify_wave_final_state(
        cop, batch, bp, lattice.ids, sigma_np, tilt, None, fixed_cfg, 0, state, set()
    )
    summary = summaries[0]
    gap = summary.dual_gap_sum
    return FixedBound(
        lower_bound=profiled_training_lower_bound(summary, batch.total_glyphs),
        objective=summary.objective,
        dual_gap_sum=gap,
        glyphs=batch.total_glyphs,
        sweeps=sweeps,
        converged=gap is not None and gap <= cfg.tolerance,
    )
