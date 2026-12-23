"""Switch table of the three EM arms and the Figure 4 ablations.

File map:

- ``ArmSwitches``: every setting that differs between arms, in one frozen record.
- ``JOINT``, ``FIXED_JOINT``, ``PLAIN``: Joint EM on hidden boundaries, Joint EM on a
  fixed cut (Segment before Joint EM, and Joint EM on given cuts), and Plain EM.
- ``arm_switches``: the switches of one job (solver, fixed cut, ablation).
- ``cohort_config``, ``initial_theta``, ``initial_params``: the library inputs of one fit.

The settings equal the reference GPU workers: Joint EM and the fixed-cut arm follow the
edge worker, Plain EM follows the French worker.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
from attrs import evolve, frozen
from numpy.typing import NDArray

from benchmarks.paper_suite.spec import Ablation, ArrivalMode, Solver
from cipher_methods.fast_gpu.char_trie import CompiledReadingOperator
from cipher_methods.fast_gpu.wall2_cohort import LogspaceRescueMode, Wall2CohortConfig
from cipher_methods.fast_gpu.wall2_model import Wall2Params

__all__ = [
    "FIXED_JOINT",
    "JOINT",
    "PLAIN",
    "ArmSwitches",
    "arm_switches",
    "cohort_config",
    "initial_params",
    "initial_theta",
]

type Observer = Callable[[str, int], None]


@frozen
class ArmSwitches:
    """Settings of one EM arm.

    ``p_marks`` cycles over the start index: start ``i`` uses ``p_marks[i % len]``.
    ``stratified_starts`` gives starts ``i % 4 >= 2`` a width-stratified emission mass.
    """

    regularization: Literal["pr1", "none"]
    pr1_inner_steps: int
    mdl_length_scale: float
    allow_nulls: bool
    boundary_marks: Literal["optional", "off"]
    p_marks: tuple[float, ...]
    escape_mode: Literal["on", "off"]
    max_escape: float
    warmup_updates: int
    s_warmup: float
    rho_escape: float
    null_prior: float
    max_null_fraction: float
    learn_null_fraction: bool
    rho_null: float
    smoothing: float
    stratified_starts: bool


JOINT = ArmSwitches(
    regularization="pr1",
    pr1_inner_steps=1,
    mdl_length_scale=1.0,
    allow_nulls=True,
    boundary_marks="optional",
    p_marks=(0.0, 0.5),
    escape_mode="on",
    max_escape=0.05,
    warmup_updates=25,
    s_warmup=0.02,
    rho_escape=0.02,
    null_prior=0.05,
    max_null_fraction=0.5,
    learn_null_fraction=True,
    rho_null=0.05,
    smoothing=0.0,
    stratified_starts=True,
)

FIXED_JOINT = evolve(
    JOINT,
    mdl_length_scale=0.0,
    escape_mode="off",
    rho_escape=0.0,
    smoothing=1e-6,
    stratified_starts=False,
)

PLAIN = ArmSwitches(
    regularization="none",
    pr1_inner_steps=0,
    mdl_length_scale=0.0,
    allow_nulls=False,
    boundary_marks="optional",
    p_marks=(0.0,),
    escape_mode="off",
    max_escape=0.0,
    warmup_updates=0,
    s_warmup=0.0,
    rho_escape=0.0,
    null_prior=0.0,
    max_null_fraction=0.0,
    learn_null_fraction=False,
    rho_null=0.0,
    smoothing=1e-6,
    stratified_starts=False,
)


def _ablated(base: ArmSwitches, ablation: Ablation) -> ArmSwitches:
    match ablation:
        case Ablation.FULL:
            return base
        case Ablation.NO_CONSISTENCY:
            return evolve(base, regularization="none", pr1_inner_steps=0)
        case Ablation.NO_LENGTH_PENALTY:
            return evolve(base, mdl_length_scale=0.0)
        case Ablation.NO_NULLS:
            return evolve(base, allow_nulls=False)
        case Ablation.NO_WORD_BREAKS:
            return evolve(base, boundary_marks="off", p_marks=(0.0,))
        case Ablation.NO_NULLS_OR_WORD_BREAKS:
            return evolve(base, allow_nulls=False, boundary_marks="off", p_marks=(0.0,))


def arm_switches(solver: Solver, fixed: bool, ablation: Ablation) -> ArmSwitches:
    """Return the switches of one EM job.

    Joint EM on a fixed cut (Segment before Joint EM, or a segmented archive) uses
    ``FIXED_JOINT``. Ablations apply to Joint EM only.

    Example:
        >>> arm_switches(Solver.SEG, True, Ablation.FULL) == FIXED_JOINT
        True
        >>> arm_switches(Solver.JOINT, False, Ablation.NO_NULLS).allow_nulls
        False
    """
    match solver:
        case Solver.JOINT:
            return _ablated(FIXED_JOINT if fixed else JOINT, ablation)
        case Solver.SEG | Solver.PLAIN if ablation != Ablation.FULL or not fixed:
            raise ValueError(f"{solver} runs on a fixed cut without ablations")
        case Solver.SEG:
            return FIXED_JOINT
        case Solver.PLAIN:
            return PLAIN
        case Solver.CTTS | Solver.CT2:
            raise ValueError(f"{solver} is not an EM arm")


def cohort_config(
    arm: ArmSwitches,
    *,
    starts: int,
    updates: int,
    seed: int,
    wave_size: int,
    arrival_mode: ArrivalMode,
    logspace_rescue: LogspaceRescueMode = "logspace",
    observer: Observer | None = None,
) -> Wall2CohortConfig:
    """Return the library schedule of one fit.

    Example:
        >>> cfg = cohort_config(
        ...     PLAIN, starts=4, updates=2, seed=1, wave_size=4, arrival_mode=ArrivalMode.AUTO
        ... )
        >>> cfg.regularization, cfg.escape_mode, cfg.arrival_mode
        ('none', 'off', 'auto')
    """
    mode: Literal["auto", "ring", "saved"]
    match arrival_mode:
        case ArrivalMode.AUTO:
            mode = "auto"
        case ArrivalMode.RING:
            mode = "ring"
        case ArrivalMode.SAVED:
            mode = "saved"
    return Wall2CohortConfig(
        starts=starts,
        max_updates=updates,
        seed=seed,
        wave_size=wave_size,
        regularization=arm.regularization,
        pr1_inner_steps=arm.pr1_inner_steps,
        escape_mode=arm.escape_mode,
        max_escape=arm.max_escape,
        warmup_updates=arm.warmup_updates,
        s_warmup=arm.s_warmup,
        null_prior=arm.null_prior,
        max_null_fraction=arm.max_null_fraction,
        learn_null_fraction=arm.learn_null_fraction,
        fixed_sweeps=True,
        price_constructed_only=True,
        mdl_length_scale=arm.mdl_length_scale,
        arrival_mode=mode,
        logspace_rescue=logspace_rescue,
        observer=observer,
    )


def initial_theta(
    widths: NDArray[np.int64],
    units: int,
    *,
    seed: int,
    index: int,
    total: int,
    stratified: bool,
) -> NDArray[np.float64]:
    """Return the emission start of start ``index`` (``SeedSequence((seed, 1, index))``).

    Columns are uniform Dirichlet draws. With ``stratified``, starts ``i % 4 >= 2``
    rescale each code width by ``exp(-slope * (width - 1))``; the slope rises from -0.5
    to 4.5 over the blocks of four starts.

    Example:
        >>> theta = initial_theta(np.array([1, 2]), 3, seed=1, index=0, total=4, stratified=True)
        >>> theta.shape, bool(np.allclose(theta.sum(axis=0), 1.0))
        ((2, 3), True)
    """
    rng = np.random.default_rng(np.random.SeedSequence((seed, 1, index)))
    theta = rng.gamma(1.0, 1.0, size=(len(widths), units))
    if not stratified or index % 4 < 2:
        return theta / theta.sum(axis=0)
    n_blocks = max(1, (total + 3) // 4)
    slope = -0.5 + 5.0 * (index // 4) / float(max(1, n_blocks - 1))
    present = np.unique(widths)
    masses = np.exp(-slope * (present - 1))
    for width, mass in zip(present, masses / masses.sum(), strict=True):
        rows = widths == width
        theta[rows] = (theta[rows] / theta[rows].sum(axis=0)) * mass
    return theta


def initial_params(
    arm: ArmSwitches,
    op: CompiledReadingOperator,
    codes: tuple[str, ...],
    *,
    seed: int,
    starts: int,
) -> tuple[Wall2Params, ...]:
    """Return the start bank of one fit, in start order."""
    widths = np.array([len(code) for code in codes], dtype=np.int64)
    return tuple(
        Wall2Params(
            theta=initial_theta(
                widths,
                op.num_units,
                seed=seed,
                index=i,
                total=starts,
                stratified=arm.stratified_starts,
            ),
            unit_weights=np.where(op.is_multi_unit, 0.5, 1.0),
            p_mark=arm.p_marks[i % len(arm.p_marks)],
            rho_null_mid=arm.rho_null,
            rho_null_space=arm.rho_null,
            rho_escape=arm.rho_escape,
        )
        for i in range(starts)
    )
