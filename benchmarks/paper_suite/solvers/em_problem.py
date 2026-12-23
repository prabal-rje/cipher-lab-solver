"""One compiled EM problem and the frozen-key decode of one parameter point.

File map:

- ``EmProblem`` and ``build_problem``: alphabet, reading operator and fitting lattice.
- ``Decoded`` and ``decode_params``: zero-cost Viterbi on the fitting text, the frozen
  key, frozen-key readings of the fitting and evaluation text, and the raw Viterbi
  readings of the evaluation text on a hidden cut.
- ``span_rows``, ``key_json`` and ``decoded_json``: JSON forms with per-element glyph spans.

The em worker and the CPU decode worker both decode through ``decode_params``, so the
decode of a start is the same in both places.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Literal

import numpy as np
from attrs import frozen

from benchmarks.paper_suite.data.text import Lines, Works
from benchmarks.paper_suite.solvers.em_arms import ArmSwitches
from benchmarks.paper_suite.solvers.lattice import visible
from benchmarks.paper_suite.solvers.lattice.alphabet import Alphabet, Lattice
from benchmarks.paper_suite.solvers.lattice.readout import Readout
from benchmarks.paper_suite.solvers.lattice.visible import Key, Passage
from benchmarks.paper_suite.spec import Inventory
from cipher_methods.fast_gpu.char_trie import (
    CompiledReadingOperator,
    build_char_trie_lm,
    build_v2_reading_inventory,
    compile_reading_operator,
)
from cipher_methods.fast_gpu.wall2_model import Wall2Params, Wall2Run, prepare_wall2_viterbi

__all__ = [
    "Decoded",
    "EmProblem",
    "SpanRow",
    "build_problem",
    "decode_params",
    "decoded_json",
    "key_json",
    "span_rows",
]

type SpanRow = tuple[int, int, str, str | None, str]

_MAX_CONTEXTS = 512
_STOCHASTIC_TOLERANCE = 1e-13


@frozen
class EmProblem:
    """Fitting-side inputs of one EM job, compiled once."""

    alphabet: Alphabet
    op: CompiledReadingOperator
    lattice: Lattice
    fit: Lines
    eval: Lines

    @property
    def fixed(self) -> bool:
        """Whether the cut is fixed (space-separated tokens)."""
        return self.alphabet.fixed


def build_problem(
    fit: Lines,
    eval_text: Lines,
    works: Works,
    *,
    fixed: bool,
    kp: int,
    lm_order: int,
    inventory: Inventory,
    arm: ArmSwitches,
) -> EmProblem:
    """Compile the alphabet, the reading operator and the fitting lattice.

    The reading inventory keeps the top ``inventory`` substrings of widths 2, 3 and 4 up
    to ``kp``; the language model is a character trie of order ``lm_order``.

    Example:
        >>> from benchmarks.paper_suite.solvers.em_arms import JOINT
        >>> problem = build_problem(
        ...     ("01010",), (), (("ab", "ba"),), fixed=False, kp=2, lm_order=2,
        ...     inventory=Inventory(5, 5, 5), arm=JOINT,
        ... )
        >>> problem.alphabet.codes, problem.op.units
        (('0', '1', '01', '10', '010'), ('a', 'b', '_', 'ab', 'ba', ''))
    """
    alphabet = Alphabet.build(fit, fixed)
    words = tuple(word for work in works for word in work)
    units = build_v2_reading_inventory(
        words,
        max_unit_length=kp,
        boundary_marks=arm.boundary_marks,
        top_width2=inventory.top2,
        top_width3=inventory.top3,
        top_width4_plus=inventory.top4,
    )
    lm = build_char_trie_lm(
        words,
        work_word_lists=works,
        order=lm_order,
        max_contexts=_MAX_CONTEXTS,
        all_histories=True,
        smoothing="fixed",
        boundary_marks=arm.boundary_marks,
    )
    op = compile_reading_operator(lm, units, allow_nulls=arm.allow_nulls, compact_products=True)
    rows = op.lm.char_trans.sum(axis=(0, 2))
    if float(np.max(np.abs(rows - 1.0))) > _STOCHASTIC_TOLERANCE:
        raise ArithmeticError("Non-stochastic character model")
    return EmProblem(alphabet, op, alphabet.prepare(fit), fit, eval_text)


@frozen
class Decoded:
    """Frozen key and frozen-key readings of one parameter point.

    ``eval_viterbi`` holds the zero-cost Viterbi paths of the evaluation text before the
    frozen key relabels them. It is empty on a fixed cut.
    """

    key: Key
    counts: tuple[tuple[str, int], ...]
    train: tuple[Passage, ...]
    eval: tuple[Passage, ...]
    eval_viterbi: tuple[Passage, ...]


def _tokens(problem: EmProblem, line: str) -> Sequence[str]:
    return line.split() if problem.fixed else line


def _paths(
    problem: EmProblem, readout: Readout, lines: Lines, runs: tuple[Wall2Run, ...]
) -> tuple[Passage, ...]:
    codes, units = problem.alphabet.codes, problem.op.units
    return tuple(
        visible.contextual(readout.path(run), _tokens(problem, line), codes, units)
        for line, run in zip(lines, runs, strict=True)
    )


def decode_params(problem: EmProblem, params: Wall2Params) -> Decoded:
    """Decode the fitting text at ``params``, freeze the key and read both texts.

    Hidden cuts: the evaluation text gets its own zero-cost Viterbi path, relabeled
    with the frozen key. Fixed cuts: each token is looked up in the frozen key.
    """
    mode: Literal["on", "off"] = "off" if problem.fixed else "on"
    readout = Readout.prepare(prepare_wall2_viterbi(problem.op, params, escape_mode=mode))
    train_paths = _paths(problem, readout, problem.fit, problem.lattice.runs)
    key = visible.freeze(train_paths)
    lookup = dict(key)
    counts = Counter(
        event.code for path in train_paths for event in path if event.reading.text is not None
    )
    totals = tuple(sorted(counts.items()))
    if problem.fixed:
        train = tuple(visible.fixed(line.split(), lookup) for line in problem.fit)
        evaluated = tuple(visible.fixed(line.split(), lookup) for line in problem.eval)
        return Decoded(key, totals, train, evaluated, ())
    train = tuple(visible.relabel(path, lookup) for path in train_paths)
    runs = problem.alphabet.prepare(problem.eval).runs if problem.eval else ()
    eval_paths = _paths(problem, readout, problem.eval, runs)
    evaluated = tuple(visible.relabel(path, lookup) for path in eval_paths)
    return Decoded(key, totals, train, evaluated, eval_paths)


def span_rows(
    lines: Lines, paths: tuple[Passage, ...], *, fixed: bool
) -> tuple[tuple[SpanRow, ...], ...]:
    """Return ``(start, end, code, text, role)`` rows in glyph offsets of each passage.

    A fixed token at token index ``i`` covers the glyphs of that token.

    Example:
        >>> path = visible.fixed(["12", "3"], {"12": visible.Reading("a", "letter")})
        >>> span_rows(("12 3",), (path,), fixed=True)
        (((0, 2, '12', 'a', 'letter'), (2, 3, '3', None, 'unread')),)
    """
    out: list[tuple[SpanRow, ...]] = []
    for line, path in zip(lines, paths, strict=True):
        if not fixed:
            out.append(
                tuple((e.start, e.end, e.code, e.reading.text, e.reading.role) for e in path)
            )
            continue
        ends = np.cumsum([0, *map(len, line.split())]).tolist()
        out.append(
            tuple(
                (ends[e.start], ends[e.end], e.code, e.reading.text, e.reading.role) for e in path
            )
        )
    return tuple(out)


def key_json(key: Key) -> dict[str, dict[str, str | None]]:
    """Return the frozen key as ``{code: {"text": ..., "role": ...}}``.

    Example:
        >>> key_json((("12", visible.Reading("", "null")),))
        {'12': {'text': '', 'role': 'null'}}
    """
    return {code: {"text": reading.text, "role": reading.role} for code, reading in key}


def decoded_json(problem: EmProblem, decoded: Decoded) -> dict[str, object]:
    """Return the key, the fitting code counts and the glyph spans of both texts.

    ``eval_viterbi_spans`` holds the raw Viterbi readings of the evaluation text on a
    hidden cut; it is empty on a fixed cut and when there is no evaluation text.
    """
    viterbi = decoded.eval_viterbi
    return {
        "frozen_key": key_json(decoded.key),
        "train_code_counts": dict(decoded.counts),
        "train_spans": span_rows(problem.fit, decoded.train, fixed=problem.fixed),
        "eval_spans": span_rows(problem.eval, decoded.eval, fixed=problem.fixed),
        "eval_viterbi_spans": span_rows(problem.eval, viterbi, fixed=False) if viterbi else (),
    }
