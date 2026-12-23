"""Build the gold parameters of every true-key job of a run folder.

Usage: ``python -m replication.diagnostics.true_key --run-dir R --data-root D
[--cyphersolver-repo C] [--transcriptions-repo T]``.

The parameters fix the gold key of the archive on the job's own codes and units:

- ``theta[c, u]`` is ``1 / n`` for the ``n`` gold codes whose reading is unit ``u``. A
  unit without a gold code gets a uniform column; a multi-letter unit without one also
  gets weight 0, so the language model never writes it.
- Gold multi-letter units get weight 1.
- ``p_mark``, ``rho_null_mid``, ``rho_null_space`` and ``rho_escape`` come from counts on
  the graded gold page (``calibrate``), clamped to the box of the job's EM arm.

A gold reading that is not a unit of the job leaves its codes to the escape channel.

Note on scoring fixed regular keys: ``gold_fixed_params`` keeps only the regular gold key
entries fixed with uniform ``1 / n`` homophone weights, unit multi-letter weights, and
held-out calibrated scalar rates (no M-steps run). On archives that also contain many
unmodeled whole-word codes (such as Ceva's 95 three-digit codes) or between-word nulls,
unmapped codes route through the single-glyph escape channel and yield a lower un-fitted
``L(d)`` than EM starts that absorb recurring codes directly. Use the decoded character
accuracy of this job as the regular-key accuracy reference; to compare ``L(d)`` on equal
footing with fitted EM starts, initialize EM from the key and let it fit scalars,
homophone weights, and unmodeled codes.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from attrs import frozen

from benchmarks.paper_suite import store
from benchmarks.paper_suite.cli import load_plan
from benchmarks.paper_suite.data.paths import MissingSourceError, resolve_roots
from benchmarks.paper_suite.prepare import true_key_path
from benchmarks.paper_suite.solvers.em_arms import JOINT, ArmSwitches, arm_switches
from benchmarks.paper_suite.solvers.em_problem import EmProblem, build_problem
from benchmarks.paper_suite.solvers.true_key import FixedParams, save_fixed_params
from benchmarks.paper_suite.spec import Ablation, Archive, Block, EmJob, Inventory, Solver
from cipher_methods.fast_gpu.wall2_model import Wall2Params
from replication.grading.gold import GoldArchive, load_gold

__all__ = ["Scalars", "calibrate", "gold_fixed_params", "gold_units", "main"]

SPACE_UNIT = "_"
NULL_UNIT = ""


def gold_units(gold: GoldArchive) -> dict[str, str]:
    """Return the gold unit of each code: its reading, ``""`` for a null, ``"_"`` for a break."""
    units = {code: forms[0] if forms else NULL_UNIT for code, forms in gold.key.items()}
    breaks = {e.code for run in gold.runs for e in run.elements if e.kind == "break"}
    units.update(dict.fromkeys(breaks, SPACE_UNIT))
    return units


@frozen
class Scalars:
    """The four channel rates of the gold parameters."""

    p_mark: float
    rho_null_mid: float
    rho_null_space: float
    rho_escape: float


def _clamp(value: float, high: float) -> float:
    return min(max(value, 0.0), high)


def _clamped(rates: Scalars, arm: ArmSwitches) -> Scalars:
    """Keep each rate inside the box that the M-step of ``arm`` allows."""
    marks = 1.0 if arm.boundary_marks == "optional" else 0.0
    nulls = arm.max_null_fraction if arm.allow_nulls else 0.0
    escape = arm.max_escape if arm.escape_mode == "on" else 0.0
    return Scalars(
        p_mark=_clamp(rates.p_mark, marks),
        rho_null_mid=_clamp(rates.rho_null_mid, nulls),
        rho_null_space=_clamp(rates.rho_null_space, nulls),
        rho_escape=_clamp(rates.rho_escape, escape),
    )


def calibrate(gold: GoldArchive, mean_word: float, arm: ArmSwitches = JOINT) -> Scalars:
    """Estimate the channel rates from the gold elements of the graded page.

    Null rates count nulls against nulls plus units, after a break or elsewhere. The
    escape rate is the share of elements without a unit reading (words, unvalued,
    punctuation). ``p_mark`` is the share of word ends that a break marks, with the word
    ends estimated as the letters over ``mean_word``.

    Each rate then stays inside the box that the M-step of ``arm`` (Joint EM by default)
    allows: ``p_mark`` in ``[0, 1]``, the null rates in ``[0, arm.max_null_fraction]``
    and ``rho_escape`` in ``[0, arm.max_escape]``. A rate whose switch is off (word
    breaks, nulls or escape) is 0. In the example, Joint EM caps the escape share 1/6 at
    0.05, and Plain EM has no nulls and no escape.

    Example:
        >>> from replication.grading.gold import GoldElement, GoldRun
        >>> from benchmarks.paper_suite.solvers.em_arms import PLAIN
        >>> from benchmarks.paper_suite.spec import Archive
        >>> kinds = ("letter", "null", "break", "null", "letter", "unvalued")
        >>> elements = tuple(
        ...     GoldElement(i, i + 1, str(i), "a" if k == "letter" else "", k)
        ...     for i, k in enumerate(kinds)
        ... )
        >>> run = GoldRun("012345", elements, "aa")
        >>> gold = GoldArchive(Archive.CEVA, "heldout", "it", {}, {}, (run,), {})
        >>> rates = calibrate(gold, 2.0)
        >>> rates.p_mark, rates.rho_null_space, round(rates.rho_null_mid, 3), rates.rho_escape
        (1.0, 0.5, 0.333, 0.05)
        >>> calibrate(gold, 2.0, PLAIN)
        Scalars(p_mark=1.0, rho_null_mid=0.0, rho_null_space=0.0, rho_escape=0.0)
    """
    counts = {"null_mid": 0, "null_space": 0, "unit_mid": 0, "unit_space": 0, "escape": 0}
    letters = breaks = 0
    for run in gold.runs:
        after_break = True
        for e in run.elements:
            where = "space" if after_break else "mid"
            match e.kind:
                case "null":
                    counts[f"null_{where}"] += 1
                case "letter" | "break":
                    counts[f"unit_{where}"] += 1
                case _:
                    counts["escape"] += 1
            letters += len(e.text) if e.kind == "letter" else 0
            breaks += e.kind == "break"
            after_break = e.kind == "break"
    total = sum(counts.values())

    def rate(nulls: int, units: int) -> float:
        return nulls / (nulls + units) if nulls + units else 0.0

    rates = Scalars(
        p_mark=min(1.0, breaks / max(1.0, letters / mean_word)),
        rho_null_mid=rate(counts["null_mid"], counts["unit_mid"]),
        rho_null_space=rate(counts["null_space"], counts["unit_space"]),
        rho_escape=counts["escape"] / total if total else 0.0,
    )
    return _clamped(rates, arm)


def gold_fixed_params(
    problem: EmProblem, units_of: Mapping[str, str], scalars: Scalars
) -> tuple[FixedParams, tuple[str, ...]]:
    """Return the gold parameters on the problem's codes and units, and the gold readings
    that are not units of the problem.
    """
    codes, units = problem.alphabet.codes, problem.op.units
    index = {unit: i for i, unit in enumerate(units)}
    theta = np.zeros((len(codes), len(units)), dtype=np.float64)
    for row, code in enumerate(codes):
        column = index.get(units_of.get(code, "\0"))
        if column is not None:
            theta[row, column] = 1.0
    empty = theta.sum(axis=0) == 0.0
    theta[:, empty] = 1.0
    theta /= theta.sum(axis=0, keepdims=True)
    lexical = problem.op.num_lexical_units
    weights = np.where(problem.op.is_multi_unit & empty[:lexical], 0.0, 1.0).astype(np.float64)
    params = Wall2Params(
        theta,
        weights,
        scalars.p_mark,
        scalars.rho_null_mid,
        scalars.rho_null_space,
        scalars.rho_escape,
    )
    absent = tuple(sorted({u for c, u in units_of.items() if c in set(codes) and u not in index}))
    return FixedParams(params, codes, units), absent


def _problem(run_dir: Path, request: Mapping[str, object]) -> tuple[EmProblem, ArmSwitches]:
    config = store.as_record(request.get("config"))
    inputs = store.as_record(request.get("inputs"))
    cipher = store.as_record(store.read_json(run_dir / store.text_field(inputs, "cipher")))
    corpus = store.as_record(store.read_json(run_dir / store.text_field(inputs, "corpus")))
    fixed = store.bool_field(cipher, "fixed")
    top = [v for v in store.as_list(config.get("inventory")) if isinstance(v, int)]
    arm = arm_switches(
        Solver(store.text_field(config, "solver")),
        fixed,
        Ablation(store.text_field(config, "ablation")),
    )
    problem = build_problem(
        store.lines_field(cipher, "fit"),
        store.lines_field(cipher, "eval"),
        store.works_field(corpus, "works"),
        fixed=fixed,
        kp=store.int_field(config, "kp"),
        lm_order=store.int_field(config, "lm_order"),
        inventory=Inventory(top[0], top[1], top[2]),
        arm=arm,
    )
    return problem, arm


def _mean_word(run_dir: Path, request: Mapping[str, object]) -> float:
    inputs = store.as_record(request.get("inputs"))
    corpus = store.as_record(store.read_json(run_dir / store.text_field(inputs, "corpus")))
    words = [w for work in store.works_field(corpus, "works") for w in work]
    return sum(map(len, words)) / len(words) if words else 1.0


def build_all(
    run_dir: Path, gold_of: Mapping[Archive, GoldArchive], jobs: Sequence[EmJob]
) -> list[str]:
    """Write the parameter file of each true-key job; return one report line per job."""
    lines: list[str] = []
    for job in jobs:
        request = store.as_record(store.read_json(store.request_path(run_dir, job.job_id)))
        gold = gold_of[job.archive]
        problem, arm = _problem(run_dir, request)
        scalars = calibrate(gold, _mean_word(run_dir, request), arm)
        fixed, absent = gold_fixed_params(problem, gold_units(gold), scalars)
        save_fixed_params(run_dir / true_key_path(job.job_id), fixed)
        lines.append(
            f"{job.job_id}: {len(fixed.codes)} codes, {len(fixed.units)} units, {scalars}; "
            f"readings without a unit: {', '.join(absent) or 'none'}"
        )
    return lines


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m replication.diagnostics.true_key", description=__doc__
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--cyphersolver-repo", type=Path, default=None)
    parser.add_argument("--transcriptions-repo", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command; return the exit code."""
    args = _parser().parse_args(argv)
    jobs = [
        j for j in load_plan(args.run_dir).jobs if isinstance(j, EmJob) and j.block == Block.TRUEKEY
    ]
    try:
        roots = resolve_roots(
            args.data_root,
            cyphersolver=args.cyphersolver_repo,
            transcriptions=args.transcriptions_repo,
        )
        gold_of = {archive: load_gold(archive, roots) for archive in {job.archive for job in jobs}}
        report = build_all(args.run_dir, gold_of, jobs)
    except (MissingSourceError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("\n".join([*report, f"wrote {len(report)} true-key parameter files"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
