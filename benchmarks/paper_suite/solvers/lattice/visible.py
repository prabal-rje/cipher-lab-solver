"""Freeze visible readings on fitting paths. Preserve skip, unseen and failure events.

The data flow is path to votes, votes to immutable key, key to readings.
Fixed cuts bypass contextual prediction on all new inputs.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from attrs import define

from cipher_methods.fast_gpu.wall2_model import Wall2ViterbiResult

__all__ = [
    "Key",
    "Passage",
    "Reading",
    "Role",
    "Span",
    "contextual",
    "fixed",
    "freeze",
    "relabel",
]

type Role = Literal["letter", "null", "break", "skip", "unread", "failure"]


@define(frozen=True, slots=True)
class Reading:
    """A blank has a diagnostic role. An unread has no text.

    Examples:
        >>> Reading("", "null").text
        ''
    """

    text: str | None
    role: Role

    def __attrs_post_init__(self) -> None:
        valid = (
            bool(self.text)
            if self.role == "letter"
            else self.text == ""
            if self.role in ("null", "break")
            else self.text is None
        )
        if not valid:
            raise ValueError("Inconsistent visible text and role")


@define(frozen=True, slots=True)
class Span:
    """A half-open interval in glyphs or fixed tokens.

    Examples:
        >>> Span(0, 1, "?", Reading("a", "letter")).end
        1
    """

    start: int
    end: int
    code: str
    reading: Reading


type Passage = tuple[Span, ...]
type Key = tuple[tuple[str, Reading], ...]
_UNREAD = Reading(None, "unread")
_FAILED = Reading(None, "failure")
_SKIP = Reading(None, "skip")


def _label(unit: str) -> Reading:
    if unit == "":
        return Reading("", "null")
    return Reading("", "break") if unit == "_" else Reading(unit, "letter")


def contextual(
    path: Wall2ViterbiResult,
    tokens: Sequence[str],
    codes: tuple[str, ...],
    units: tuple[str, ...],
) -> Passage:
    """Validate coverage and translate each ordinary step to one vote.

    Args:
        path: The zero-cost Viterbi result.
        tokens: Individual glyphs or externally supplied tokens.
        codes: Fitting types in parameter order.
        units: Unit spellings in parameter order.
    Returns:
        One event per step, or one failed event per input position.
    Raises:
        ValueError: The returned path does not cover the input exactly.
    Examples:
        >>> contextual(Wall2ViterbiResult(-math.inf, ()), ("xy",), (), ())[0].reading.role
        'failure'
    """
    if not math.isfinite(path.score):
        return tuple(Span(i, i + 1, tok, _FAILED) for i, tok in enumerate(tokens))
    cur = 0
    events: list[Span] = []
    for step in path.steps:
        if step.start != cur or not cur < step.end <= len(tokens):
            raise ValueError("Non-contiguous path")
        code = "".join(tokens[cur : step.end])
        if step.kind == "escape":
            if step.end != cur + 1:
                raise ValueError("Non-atomic skip")
            reading = _SKIP
        else:
            if step.code_id < 0 or code != codes[step.code_id] or step.unit_id < 0:
                raise ValueError("Bad ordinary label")
            reading = _label(units[step.unit_id])
        events.append(Span(cur, step.end, code, reading))
        cur = step.end
    if cur != len(tokens):
        raise ValueError("Incomplete path")
    return tuple(events)


def _plurality(votes: Counter[Reading]) -> Reading:
    pooled: Counter[str] = Counter()
    for reading, count in votes.items():
        if reading.text is not None:
            pooled[reading.text] += count
    text = min(pooled, key=lambda label: (-pooled[label], label))
    if text:
        return Reading(text, "letter")
    null, space = Reading("", "null"), Reading("", "break")
    return null if votes[null] >= votes[space] else space


def freeze(training: Iterable[Passage]) -> Key:
    """Pool blank roles before plurality, with alphabetical ties and null-first subtype ties.

    Args:
        training: Fitting paths only.
    Returns:
        Sorted immutable key. A type with no ordinary votes has no entry.
    Examples:
        >>> freeze(((Span(0, 1, "?", _SKIP),),))
        ()
    """
    votes: defaultdict[str, Counter[Reading]] = defaultdict(Counter)
    for path in training:
        for event in path:
            if event.reading.text is not None:
                votes[event.code][event.reading] += 1
    return tuple((code, _plurality(votes[code])) for code in sorted(votes))


def relabel(path: Passage, key: Mapping[str, Reading]) -> Passage:
    """Keep contextual spans but replace ordinary readings using the frozen key.

    Args:
        path: A hidden-cut path.
        key: Mapping built from fitting events only.
    Returns:
        Visible predictions with explicit skips and failures.
    Examples:
        >>> relabel((Span(0, 1, "x", _SKIP),), {"x": Reading("a", "letter")})[0].reading
        Reading(text=None, role='skip')
    """
    return tuple(
        e if e.reading.text is None else Span(e.start, e.end, e.code, key.get(e.code, _UNREAD))
        for e in path
    )


def fixed(tokens: Sequence[str], key: Mapping[str, Reading]) -> Passage:
    """Look up each supplied token directly, including unseen tokens.

    Args:
        tokens: Supplied code sequence.
        key: Mapping built from fitting events only.
    Returns:
        Exactly one event per token.
    Examples:
        >>> fixed(["AB"], {})[0].reading.role
        'unread'
    """
    return tuple(Span(i, i + 1, code, key.get(code, _UNREAD)) for i, code in enumerate(tokens))
