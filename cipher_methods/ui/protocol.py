"""Validate solve requests and translate the FP64 SDK to the workspace wire format.

File map:
- Domain and wire types: validated requests, reading spans, diagnostics and progress snapshots.
- Boundary parsing: JSON, size limits, settings and reference cleanup.
- SDK adapter: fit, align and serialize the full reading with KKT/PR1/SQUAREM diagnostics.
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Callable, Mapping
from itertools import accumulate
from time import monotonic
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, TypeGuard

from attrs import define
from attrs import evolve as replace

if TYPE_CHECKING:
    from cipher_methods.fast_gpu import CipherSolution, StartSummary

MAX_BODY = 2 * 1024 * 1024
MAX_CIPHERTEXT = 24_000
MAX_REFERENCE = 200_000
JOB_TIMEOUT = 3_600
type Boundary = Literal["hidden", "codes", "words"]
type Device = Literal["auto", "cpu", "cuda"]
type Regularization = Literal["pr1", "none"]
type JobStatus = Literal["queued", "running", "done", "cancelled", "error"]

_SETTINGS_KEYS = frozenset(
    {
        "boundaries",
        "maxCodeWidth",
        "maxPlainWidth",
        "restarts",
        "steps",
        "seed",
        "allowNulls",
        "nullPrior",
        "learnNullFraction",
        "maxNullFraction",
        "regularization",
        "useSquarem",
        "charContexts",
        "lmOrder",
        "tolerance",
    }
)


# === Domain and wire types ===


class RequestError(ValueError):
    """Represent a request failure with a response-safe message and HTTP status.

    Examples:
        >>> RequestError("Enter a reference.", 400).status
        400
    """

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@define(frozen=True, slots=True)
class Settings:
    """Bounded solver parameters supplied by the workspace.

    Examples:
        >>> s = Settings()
        >>> (s.code_width, s.plain_width, s.restarts, s.steps, s.allow_nulls, s.regularization)
        (2, 2, 100, 1000, True, 'pr1')
    """

    boundaries: Boundary = "hidden"
    code_width: int = 2
    plain_width: int = 2
    restarts: int = 100
    steps: int = 1_000
    seed: int = 17
    allow_nulls: bool = True
    null_prior: float = 0.05
    learn_null_fraction: bool = True
    max_null_fraction: float = 0.5
    regularization: Regularization = "pr1"
    use_squarem: bool = True
    lm_order: int = 5
    char_contexts: int = 1024
    tolerance: float = 1e-6


@define(frozen=True, slots=True)
class SolveRequest:
    """Ciphertext and independent reference text with validated settings.

    Examples:
        >>> SolveRequest("01", "ab", Settings()).ciphertext
        '01'
    """

    ciphertext: str
    reference: str
    settings: Settings
    clues: tuple[tuple[str, str], ...] = ()


class Span(TypedDict):
    """A code and its reading with offsets in Unicode code points, excluding whitespace."""

    code: str
    reading: str
    cipherGap: str
    plainGap: str
    cipherStart: int
    cipherEnd: int
    plainStart: int
    plainEnd: int


class KeyRow(TypedDict):
    """The most frequent reading for a code and its Viterbi agreement."""

    code: str
    reading: str
    probability: float
    count: int


class Reading(TypedDict):
    """The complete ordered reading and its display data."""

    decoded: str
    spans: list[Span]
    key: list[KeyRow]
    probabilityKind: Literal["agreement"]
    wordBreaks: Literal["estimated", "supplied", "none"]


class TracePoint(TypedDict):
    """A finite objective measured at the close of one SDK restart."""

    restart: int
    step: int
    objective: float


class Diagnostics(TypedDict):
    """Convergence, KKT, PR1, SQUAREM and validation diagnostics for a completed fit."""

    status: Literal["stationary", "capped", "uncertified", "failed"]
    stationaryStarts: int
    cappedStarts: int
    uncertifiedStarts: int
    failedStarts: int
    hills: int
    kktGap: float | None
    dualGap: float | None
    heldResidual: float | None
    mapResidual: float | None
    objectiveChange: float | None
    squaremAccepts: int
    squaremProposals: int
    consensusCount: int
    valScore: float | None
    valScorable: bool
    inSample: bool
    regularization: Regularization
    useSquarem: bool
    allowNulls: bool
    learnNullFraction: bool
    maxNullFraction: float
    nullFraction: float | None
    charContexts: int
    activeContexts: int
    selectedStart: int
    heldOutUnit: Literal["glyph", "element"]
    lmOrder: int


class Progress(TypedDict):
    """Current fitting progress or the final scored result."""

    restart: int
    restarts: int
    step: int
    steps: int | None
    activeStart: int | None
    activeStep: int | None
    elapsedMs: float
    objective: float | None
    bitsPerGlyph: float | None
    progress: float | None
    reading: Reading | None
    trace: list[TracePoint]
    device: Literal["cpu", "cuda"] | None
    diagnostics: Diagnostics | None


class Snapshot(TypedDict):
    """Wire response for one solve job."""

    status: JobStatus
    progress: Progress
    error: NotRequired[str]
    jobId: NotRequired[str]


# === Boundary parsing ===


def _mapping(value: object) -> TypeGuard[dict[object, object]]:
    return isinstance(value, dict)


def is_object(value: object) -> TypeGuard[dict[str, object]]:
    """Identify a JSON object with string field names.

    Args:
        value: Any decoded JSON value.

    Examples:
        >>> is_object({"ciphertext": "01"}), is_object(["01"])
        (True, False)
    """
    return _mapping(value) and all(isinstance(key, str) for key in value)


def _pairs(items: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in items:
        if name in result:
            raise RequestError("JSON field names must be unique.")
        result[name] = value
    return result


def _non_finite(_: str) -> object:
    raise RequestError("JSON numbers must be finite.")


def load_json(data: bytes) -> object:
    """Read a bounded UTF-8 JSON value, rejecting duplicate fields and nonfinite numbers.

    Args:
        data: UTF-8 request bytes.

    Raises:
        RequestError: The input exceeds the cap or is malformed.

    Examples:
        >>> load_json(b'{"ciphertext":"01"}')
        {'ciphertext': '01'}
    """
    if len(data) > MAX_BODY:
        raise RequestError("The request exceeds the byte limit.", 413)
    try:
        result: object = json.loads(
            data.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_non_finite
        )
        return result
    except RequestError:
        raise
    except (ValueError, RecursionError) as exc:
        raise RequestError("Send a valid UTF-8 JSON request.") from exc


def _text(value: object, label: str, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RequestError(f"{label} must be nonempty text.")
    if len(value) > maximum:
        raise RequestError(f"{label} exceeds {maximum:,} characters.", 413)
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise RequestError(f"{label} must be valid Unicode.") from exc
    if "\x00" in value:
        raise RequestError(f"{label} contains a null character.")
    return value


def _integer(mapping: Mapping[str, object], key: str, default: int, low: int, high: int) -> int:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise RequestError(f"{key} must be an integer between {low} and {high}.")
    return value


def _boolean(mapping: Mapping[str, object], key: str, default: bool) -> bool:
    value = mapping.get(key, default)
    if not isinstance(value, bool):
        raise RequestError(f"{key} must be a boolean.")
    return value


def _bounded_float(
    mapping: Mapping[str, object],
    key: str,
    default: float,
    low: float,
    high: float,
    *,
    high_inclusive: bool = False,
) -> float:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise RequestError(f"{key} must be a number between {low} and {high}.")
    try:
        num = float(value)
    except OverflowError as error:
        raise RequestError(f"{key} exceeds the numerical range.") from error
    upper_ok = num <= high if high_inclusive else num < high
    if not (math.isfinite(num) and low < num and upper_ok):
        bound = f"in ({low}, {high}]" if high_inclusive else f"strictly between {low} and {high}"
        raise RequestError(f"{key} must lie {bound}.")
    return num


def _boundary(value: object) -> Boundary:
    match value:
        case "hidden":
            return "hidden"
        case "codes":
            return "codes"
        case "words":
            return "words"
        case _:
            raise RequestError("Boundary mode must be hidden, codes or words.")


def _regularization(value: object) -> Regularization:
    match value:
        case "pr1":
            return "pr1"
        case "none":
            return "none"
        case _:
            raise RequestError("regularization must be pr1 or none.")


_DEFAULT = Settings()


def _context_budget(value: Mapping[str, object]) -> int:
    budget = _integer(value, "charContexts", _DEFAULT.char_contexts, 256, 2048)
    if budget not in (256, 512, 1024, 2048):
        raise RequestError("Choose 256, 512, 1024 or 2048 character contexts.")
    return budget


def _settings(value: object) -> Settings:
    if not is_object(value):
        raise RequestError("Settings must be a JSON object.")
    if value.keys() - _SETTINGS_KEYS:
        raise RequestError("Settings contained an unknown field.")
    boundaries = _boundary(value.get("boundaries", "hidden"))
    code_width = (
        1 if boundaries == "codes" else _integer(value, "maxCodeWidth", _DEFAULT.code_width, 1, 20)
    )
    allow_nulls = _boolean(value, "allowNulls", _DEFAULT.allow_nulls)
    null_prior = _bounded_float(
        value, "nullPrior", _DEFAULT.null_prior, 0.0, 0.5, high_inclusive=True
    )
    learn_null = _boolean(value, "learnNullFraction", _DEFAULT.learn_null_fraction)
    max_null = _bounded_float(
        value, "maxNullFraction", _DEFAULT.max_null_fraction, 0.0, 0.5, high_inclusive=True
    )
    if allow_nulls and learn_null and null_prior > max_null:
        raise RequestError("nullPrior must not exceed maxNullFraction.")
    return Settings(
        boundaries=boundaries,
        code_width=code_width,
        plain_width=_integer(value, "maxPlainWidth", _DEFAULT.plain_width, 1, 20),
        restarts=_integer(value, "restarts", _DEFAULT.restarts, 1, 256),
        steps=_integer(value, "steps", _DEFAULT.steps, 1, 1_000),
        seed=_integer(value, "seed", _DEFAULT.seed, 0, 2_147_483_647),
        allow_nulls=allow_nulls,
        null_prior=null_prior,
        learn_null_fraction=learn_null,
        max_null_fraction=max_null,
        regularization=_regularization(value.get("regularization", "pr1")),
        use_squarem=_boolean(value, "useSquarem", _DEFAULT.use_squarem),
        lm_order=_integer(value, "lmOrder", _DEFAULT.lm_order, 2, 6),
        char_contexts=_context_budget(value),
        tolerance=_bounded_float(value, "tolerance", _DEFAULT.tolerance, 0.0, 1.0),
    )


def _lowercase(value: str) -> str:
    return unicodedata.normalize("NFC", value).replace("İ", "i").lower()


def _reference_letters(value: str) -> str:
    lowercase = _lowercase(value)
    letters = "".join(
        char if char.isalpha() or unicodedata.category(char).startswith("M") else " "
        for char in lowercase
    )
    if not any(char.isalpha() for char in letters):
        raise RequestError("Reference text must contain letters.")
    return " ".join(letters.split())


def _unit_bound(width: int, alphabet: int) -> int:
    # Single letters, the space marker, a possible null and frequent whole words.
    if width == 1:
        return alphabet + 2
    return alphabet + 2 + 50 + 120 * min(2, width - 1) + 2 * max(0, width - 3)


def _check_work(ciphertext: str, reference: str, settings: Settings) -> None:
    tokens = ciphertext.split()
    glyphs = tokens if settings.boundaries == "codes" else "".join(tokens)
    cipher_alphabet = len(set(glyphs))
    alphabet = len(set(reference) - {" "})
    if alphabet > 128 or (settings.boundaries != "codes" and cipher_alphabet > 512):
        raise RequestError("The reference or cipher alphabet exceeds the server limit.", 413)
    units = _unit_bound(settings.plain_width, alphabet)
    candidates = (
        cipher_alphabet
        if settings.boundaries == "codes"
        else (
            min(
                len(glyphs) * settings.code_width,
                sum(cipher_alphabet**width for width in range(1, settings.code_width + 1)),
            )
        )
    )
    states = settings.char_contexts * min(8, settings.restarts) * len(glyphs)
    if candidates * units * settings.restarts > 200_000_000 or states > 50_000_000:
        raise RequestError("Reduce the input length, widths, context budget or random starts.", 413)


def _clues(
    value: object,
    settings: Settings,
    reference: str,
) -> tuple[tuple[str, str], ...]:
    if not is_object(value) or len(value) > 128:
        raise RequestError("Supply up to 128 known plaintext clues as a JSON object.")
    alphabet = set(reference) - {" "}
    pairs: list[tuple[str, str]] = []
    for code, raw in value.items():
        limit = MAX_CIPHERTEXT if settings.boundaries == "codes" else settings.code_width
        _text(code, "Cipher element", limit)
        if any(c.isspace() for c in code) or not isinstance(raw, str):
            raise RequestError("Use a cipher element without spaces and a text reading.")
        unit = _lowercase(raw)
        if unit == "" and not settings.allow_nulls:
            raise RequestError("Enable nulls to use a silent reading.")
        if len(unit) > settings.plain_width:
            raise RequestError("A known reading exceeds the chosen plaintext width.")
        if unit == "_" and settings.boundaries == "words":
            raise RequestError("Word spaces already supply the word boundaries.")
        if unit != "_" and set(unit) - alphabet:
            raise RequestError("Each known reading must use letters from the reference text.")
        pairs.append((code, unit))
    return tuple(pairs)


def parse_request(raw: object) -> SolveRequest:
    """Validate the solve body before it reaches the fitting process.

    Args:
        raw: A JSON object with ciphertext, reference and optional settings.

    Raises:
        RequestError: The input is invalid, oversized or outside the fit budget.

    Examples:
        >>> parse_request({"ciphertext": "01", "reference": "AB."}).reference
        'ab'
    """
    if not is_object(raw) or raw.keys() - {"ciphertext", "reference", "settings", "clues"}:
        raise RequestError("Send ciphertext and reference text. Settings and clues are optional.")
    ciphertext = _text(raw.get("ciphertext"), "Ciphertext", MAX_CIPHERTEXT)
    reference = _reference_letters(_text(raw.get("reference"), "Reference", MAX_REFERENCE))
    settings = _settings(raw.get("settings", {}))
    _check_work(ciphertext, reference, settings)
    clues = _clues(raw.get("clues", {}), settings, reference)
    if settings.boundaries == "codes" and dict(clues).keys() - set(ciphertext.split()):
        raise RequestError("A clue names an element absent from the supplied ciphertext.")
    return SolveRequest(ciphertext, reference, settings, clues)


def solve_body(request: SolveRequest) -> dict[str, object]:
    """Return the public solve fields in the shared JSON format.

    Args:
        request: The validated solver input.

    Examples:
        >>> solve_body(SolveRequest("01", "ab", Settings()))["ciphertext"]
        '01'
    """
    s = request.settings
    return {
        "ciphertext": request.ciphertext,
        "reference": request.reference,
        "clues": dict(request.clues),
        "settings": {
            "boundaries": s.boundaries,
            "maxCodeWidth": s.code_width,
            "maxPlainWidth": s.plain_width,
            "restarts": s.restarts,
            "steps": s.steps,
            "seed": s.seed,
            "allowNulls": s.allow_nulls,
            "nullPrior": s.null_prior,
            "learnNullFraction": s.learn_null_fraction,
            "maxNullFraction": s.max_null_fraction,
            "regularization": s.regularization,
            "useSquarem": s.use_squarem,
            "lmOrder": s.lm_order,
            "charContexts": s.char_contexts,
            "tolerance": s.tolerance,
        },
    }


# === SDK adapter ===


def _finite(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def pending(
    restarts: int,
    steps: int | None,
    elapsed_ms: float = 0,
    device: Literal["cpu", "cuda"] | None = None,
) -> Progress:
    """Return an indeterminate progress snapshot while the SDK fits.

    Examples:
        >>> pending(4, 8)["progress"] is None
        True
    """
    return {
        "restart": 0,
        "restarts": restarts,
        "step": 0,
        "steps": steps,
        "activeStart": None,
        "activeStep": None,
        "elapsedMs": elapsed_ms,
        "objective": None,
        "bitsPerGlyph": None,
        "progress": None,
        "reading": None,
        "trace": [],
        "device": device,
        "diagnostics": None,
    }


def _alignment(
    request: SolveRequest, solution: CipherSolution, labels: Mapping[str, str]
) -> list[Span]:
    tokens = request.ciphertext.split()
    boundaries = request.settings.boundaries
    word_ends: set[int] = set(accumulate(map(len, tokens))) if boundaries == "words" else set()
    cipher_at = plain_at = 0
    spans: list[Span] = []
    for symbol, reading in (entry for path in solution.paths for entry in path):
        code = labels.get(symbol, symbol)
        plain_gap = " " if cipher_at in word_ends else ""
        cipher_gap = " " if cipher_at and boundaries == "codes" else plain_gap
        spans.append(
            {
                "code": code,
                "reading": reading,
                "cipherGap": cipher_gap,
                "plainGap": plain_gap,
                "cipherStart": cipher_at,
                "cipherEnd": cipher_at + len(code),
                "plainStart": plain_at,
                "plainEnd": plain_at + len(reading),
            }
        )
        cipher_at += len(code)
        plain_at += len(reading)
    if "".join(span["code"] for span in spans) != "".join(tokens):
        raise RuntimeError("The solver did not return a full alignment.")
    return spans


def _diagnostics(settings: Settings, solution: CipherSolution, consensus_count: int) -> Diagnostics:
    best = solution.summaries[solution.best_start]
    assert solution.char_trie_op is not None
    model = solution.char_trie_op.lm
    stat_n = sum(1 for s in solution.summaries if s.status == "stationary")
    cap_n = sum(1 for s in solution.summaries if s.status == "capped")
    uncert_n = sum(1 for s in solution.summaries if s.status == "uncertified")
    fail_n = len(solution.summaries) - stat_n - cap_n - uncert_n
    status: Literal["stationary", "capped", "uncertified", "failed"]
    match best.status:
        case "stationary" | "capped" | "uncertified":
            status = best.status
        case _:
            status = "failed"
    return {
        "status": status,
        "stationaryStarts": stat_n,
        "cappedStarts": cap_n,
        "uncertifiedStarts": uncert_n,
        "failedStarts": fail_n,
        "hills": len(solution.hills),
        "kktGap": _finite(best.kkt_gap),
        "dualGap": _finite(best.dual_gap),
        "heldResidual": _finite(best.held_residual),
        "mapResidual": _finite(best.map_residual),
        "objectiveChange": _finite(best.objective_change),
        "squaremAccepts": solution.squarem_accepts,
        "squaremProposals": solution.squarem_proposals,
        "consensusCount": consensus_count,
        "valScore": _finite(solution.val_score),
        "valScorable": solution.val_scorable,
        "inSample": solution.val_reused_train,
        "regularization": settings.regularization,
        "useSquarem": settings.use_squarem,
        "allowNulls": settings.allow_nulls,
        "learnNullFraction": settings.learn_null_fraction and settings.allow_nulls,
        "maxNullFraction": settings.max_null_fraction,
        "nullFraction": _finite(solution.null_fraction) if settings.allow_nulls else 0.0,
        "charContexts": settings.char_contexts,
        "activeContexts": model.num_contexts,
        "selectedStart": solution.best_start + 1,
        "heldOutUnit": "element" if settings.boundaries == "codes" else "glyph",
        "lmOrder": model.order,
    }


def _fitting_score(
    summary: StartSummary,
    settings: Settings,
    glyphs: int,
) -> float | None:
    from cipher_methods.fast_gpu.hills import profiled_training_lower_bound

    if settings.regularization == "pr1":
        return _finite(profiled_training_lower_bound(summary, glyphs))
    return _finite(summary.objective)


def _result(
    request: SolveRequest, solution: CipherSolution, elapsed_ms: float, labels: Mapping[str, str]
) -> Progress:
    from cipher_methods.fast_gpu import consensus_code_pins, decoded_code_map

    spans = _alignment(request, solution, labels)
    fitting = replace(solution, paths=solution.train_paths)
    key: list[KeyRow] = [
        {"code": labels.get(code, code), "reading": unit, "count": count, "probability": agreement}
        for code, (unit, count, agreement) in decoded_code_map(fitting).items()
    ]
    trace: list[TracePoint] = [
        {"restart": summary.index + 1, "step": summary.updates, "objective": score}
        for summary in solution.summaries
        if (score := _fitting_score(summary, request.settings, solution.train_glyphs)) is not None
    ]
    reading: Reading = {
        "decoded": "".join(span["plainGap"] + span["reading"] for span in spans).replace("_", " "),
        "spans": spans,
        "key": key,
        "probabilityKind": "agreement",
        "wordBreaks": "supplied"
        if request.settings.boundaries == "words"
        else "estimated"
        if any(s["reading"] == "_" for s in spans)
        else "none",
    }
    pins = consensus_code_pins(solution, allow_null=False)
    best = solution.summaries[solution.best_start]
    return {
        **pending(request.settings.restarts, request.settings.steps, elapsed_ms, solution.device),
        "restart": len(solution.summaries),
        "step": best.updates,
        "objective": _fitting_score(best, request.settings, solution.train_glyphs),
        "bitsPerGlyph": (
            _finite(solution.val_bits_per_glyph)
            if solution.val_scorable and not solution.val_reused_train
            else None
        ),
        "progress": 1,
        "reading": reading,
        "trace": trace,
        "diagnostics": _diagnostics(request.settings, solution, len(pins)),
    }


def _sdk_inputs(request: SolveRequest) -> tuple[str | list[str], dict[str, str], dict[str, str]]:
    # A label has no intrinsic width. Give each supplied element one private-use
    # symbol so the SDK applies the same priors to "7", "007" and longer names.
    if request.settings.boundaries == "codes":
        tokens = request.ciphertext.split()
        symbols = {code: chr(0xF0000 + i) for i, code in enumerate(sorted(set(tokens)))}
        pins = {symbols[code]: unit for code, unit in request.clues}
        text = " ".join(symbols[code] for code in tokens)
        return text, pins, {symbol: code for code, symbol in symbols.items()}
    if request.settings.boundaries == "words":
        return request.ciphertext.split(), dict(request.clues), {}
    return request.ciphertext, dict(request.clues), {}


def run_solver(
    request: SolveRequest,
    device: Device = "auto",
    *,
    report: Callable[[Progress], None] | None = None,
) -> Progress:
    """Fit the character model and decode the full input with the selected key.

    Args:
        request: Validated text, known plaintext clues and web settings.
        device: CPU, CUDA or automatic selection.
        report: Receive live steps and the best fit after each group of starts.

    Returns:
        Aligned readings, a key based on fitting occurrences and the held-out score.

    Examples:
        >>> request = parse_request({"ciphertext": "010101", "reference": "ab ab ab"})
        >>> request.settings.char_contexts, request.settings.lm_order, request.settings.use_squarem
        (1024, 5, True)
    """
    from cipher_methods.fast_gpu import CipherConfig, solve_cipher
    from cipher_methods.fast_gpu.wall2_cohort import interactive_kkt

    from .batches import stream_fit

    started = monotonic()
    s = request.settings
    # Pass each supplied word as a separate passage with one shared key.
    words = s.boundaries == "words"
    text, pins, labels = _sdk_inputs(request)
    cfg = CipherConfig(
        boundaries="codes" if s.boundaries == "codes" else "hidden",
        boundary_marks="off" if words else "optional",
        max_code_length=1 if labels else s.code_width,
        max_unit_length=s.plain_width,
        starts=s.restarts,
        max_updates=s.steps,
        wave_size=min(8, s.restarts),
        seed=s.seed,
        device=device,
        lm_topology="char_trie",
        lm_order=s.lm_order,
        char_contexts=s.char_contexts,
        regularization=s.regularization,
        zero_face_escape=False,
        constrain_mean_length=False,
        mean_length_policy="mdl" if s.regularization == "pr1" else "fixed",
        allow_nulls=s.allow_nulls,
        null_prior=s.null_prior,
        learn_null_fraction=s.learn_null_fraction,
        max_null_fraction=s.max_null_fraction,
        escape_mode="off" if s.boundaries == "codes" else "on",
        code_oov_policy="reserved",
        tolerance=s.tolerance,
    )

    def fit(config: CipherConfig) -> CipherSolution:
        return solve_cipher(
            text,
            request.reference,
            eval_ciphertext=text,
            pinned_codes=pins,
            decode_train=True,
            config=config,
            squarem=s.use_squarem,
        )

    def snapshot(solution: CipherSolution) -> Progress:
        return _result(request, solution, (monotonic() - started) * 1000, labels)

    token = interactive_kkt.set(s.use_squarem)
    try:
        if report is None:
            return snapshot(fit(cfg))
        return stream_fit(cfg, fit, snapshot, report)
    finally:
        interactive_kkt.reset(token)
