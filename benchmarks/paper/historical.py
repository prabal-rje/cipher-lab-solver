"""Grade B, Grade C, and negative-control historical cipher loaders and runners.

Loads local historical transcriptions without stripping diacritics or archival marks,
keeps all witnesses strictly outside solver inputs, and evaluates key accuracy,
CER (preserving unread '?' predictions), consensus pins, and equal-budget jumbled controls.

File map:
- Constants & records: ``HistoricalDataset``, ``ExcerptSpec``, ``ExtractedExcerpt``,
  ``HistoricalKeyGrade``, ``HistoricalStartGrade``, ``HistoricalRunResult``.
- Historical reference loaders: ``load_historical_reference``.
- Cipher & witness loaders: ``load_morosini_r31``, ``load_ceva_francia346``,
  ``load_francia32_r5613_r5621``, ``load_sforza_record``, ``load_bazin_1573``,
  ``load_zodiac_408``, ``load_copiale``, ``load_borg``, ``load_sforza_r5521_p2``,
  ``load_cosimo_1538_grade_c``, ``load_branicki_446_grade_c``, ``load_biglia_1565``.
- Runners & grading: ``grade_historical_start``, ``run_historical_benchmark``,
  ``run_language_mismatch_control``, ``run_low_reference_control``.
"""

from __future__ import annotations

import ast
import csv
import os
import re
import unicodedata
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, TypeGuard

from attrs import define, field
from attrs import evolve as replace

from cipher_methods.fast_gpu.ngram import BoundaryMode
from cipher_methods.fast_gpu.sdk import (
    CipherConfig,
    CipherSolution,
    ShuffleControlReport,
    consensus_code_pins,
    decode_solution_start,
    run_shuffle_controls,
    solve_cipher,
)

from .data_paths import (
    resolve_biglia_file,
    resolve_borg_dir,
    resolve_branicki_dir,
    resolve_ceva_witness_key_file,
    resolve_copiale_dir,
    resolve_decode_r31_file,
    resolve_decode_r75_file,
    resolve_french_hist_dir,
    resolve_germanc_dir,
    resolve_italian_sanudo_dir,
    resolve_italian_tuscan_dir,
    resolve_lampeter_dir,
    resolve_latin_zip,
    resolve_morosini_meister40_file,
    resolve_zodiac408_file,
)
from .decode_groupb import (
    load_acciaiuoli_1757 as load_acciaiuoli_1757,
)
from .decode_groupb import (
    load_nunzio_1736 as load_nunzio_1736,
)
from .decode_groupb import (
    load_pallotto_1628 as load_pallotto_1628,
)
from .decode_groupb import (
    parse_decode_diplomatic_text as parse_decode_diplomatic_text,
)
from .decode_groupb import (
    parse_morosini_meister40_key as parse_morosini_meister40_key,
)
from .metrics import (
    UNREAD_SENTINEL,
    freeze_training_code_map,
    levenshtein_distance,
)

# === Constants and records ===

type HistoricalGrade = Literal["B", "C", "negative"]
type ExcerptSplit = Literal["train", "val", "mixed", "eval_only"]
type LineSplit = Literal["train", "val", "eval_only"]
type ReferenceKind = Literal[
    "english_lampeter",
    "german_germanc",
    "italian_tuscan",
    "italian_tuscan_prose",
    "italian_sanudo",
    "french_historical",
    "latin_library",
]

ITALIAN_PROSE_EXCLUDED_CONTROL_FILE: Final[str] = "16nn-1748-giannone.txt"
"""Held-out Giannone prose file reserved strictly for author-disjoint V2 papal controls."""

ITALIAN_PROSE_ALLOWLIST: Final[tuple[str, ...]] = (
    "15nn-1609-ferdinando.txt",
    "16nn-1750-muratori1.txt",
    "16nn-1750-muratori2.txt",
    "16nn-1750-muratori3.txt",
    "16nn-1750-muratori4.txt",
    "16nn-1750-muratori5.txt",
    "1771-marsili.txt",
    "1783-morpurgo.txt",
    "1805-1810-law.txt",
    "1817-giovio.txt",
    "1817-sismondi1.txt",
    "1817-sismondi2.txt",
    "1817-sismondi3.txt",
    "1817-sismondi4.txt",
    "1817-sismondi5.txt",
    "1819-lucchesini1.txt",
    "1819-lucchesini2.txt",
    "1827-botta1.txt",
    "1827-botta2.txt",
    "1827-botta3.txt",
    "1827-botta4.txt",
    "1830-jorioz.txt",
    "1833-botta1.txt",
    "1833-botta2.txt",
    "1833-botta3.txt",
    "1833-botta4.txt",
    "1833-botta5.txt",
    "1833-botta6.txt",
    "1847-belgioioso.txt",
    "1848-azeglio.txt",
    "1848-cimino.txt",
    "1897-verri.txt",
)


@define(frozen=True, slots=True)
class HistoricalReferenceBundle:
    """Work-separated historical prose reference with per-source counts and content hashes."""

    words: tuple[str, ...]
    work_word_lists: tuple[tuple[str, ...], ...]
    source_names: tuple[str, ...]
    per_source_counts: Mapping[str, int]
    per_source_hashes: Mapping[str, str]
    input_hash: str

DEFAULT_BRANICKI_DIR: Final[Path] = resolve_branicki_dir()
DEFAULT_KOBER_SOURCES_DIR: Final[Path] = Path(
    os.environ.get(
        "CIPHER_LAB_SOURCES_DIR", str(Path.home() / ".local" / "share" / "cipher-lab" / "sources")
    )
)

DEFAULT_ITALIAN_TUSCAN_DIR: Final[Path] = resolve_italian_tuscan_dir()
DEFAULT_ITALIAN_SANUDO_DIR: Final[Path] = resolve_italian_sanudo_dir()
DEFAULT_FRENCH_HIST_DIR: Final[Path] = resolve_french_hist_dir()
_BIGLIA_FOLIO_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"^\d+[rv]\d+\s+")

_ASCII_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[a-z]+")
_BRACKET_RE: Final[re.Pattern[str]] = re.compile(r"\[[^\]]*\]")
_ANGLE_RE: Final[re.Pattern[str]] = re.compile(r"⟨[^⟩]*⟩")
_CLEAR_RE: Final[re.Pattern[str]] = re.compile(r"<<[^>]*>>")
_FENCE_RE: Final[re.Pattern[str]] = re.compile(r"```text\s*\n(.*?)\n```", re.DOTALL)
_MOROSINI_DOTTED: Final[str] = "abcdefghij"
_MOROSINI_STROKED: Final[str] = "klmnopqrst"
_SANUDO_FRONT_MATTER_WORDS: Final[int] = 300
_FR32_CBLK_RE: Final[re.Pattern[str]] = re.compile(r"\{C\d+:\s*([^}]*)\}")
_FR32_BREAK_RE: Final[re.Pattern[str]] = re.compile(
    r"‖|//|/|⟨[^⟩]*⟩|\[unresolved[^\]]*\]|\[[0-9]{2,3}[rv][^\]]*\]|"
    r"\[[^\]]*(?:glyph|sign|span|line|block|prose|margin|portion|stroke|mark|loop|"
    r"upright|baseline|shaped|like|above|below|overwritten|uncertain|figure|oval|"
    r"opening|clipped|curled|double|cross|hooked|extended|common)[^\]]*\]|\[\?\]"
)
_FR32_TOK_RE: Final[re.Pattern[str]] = re.compile(
    r"\[([^\[\]|?]+)(?:\|[^\[\]]*)?\?\](?:[\u0300-\u036f⁺†]+|\^\{[^}]+\})?"
    r"|[0-9a-zA-Z](?:[\u0300-\u036f⁺†]+|\^\{[^}]+\})?"
    r"|//"
)
_FR32_CHOICE_RE: Final[re.Pattern[str]] = re.compile(r"\[([^\[\]|?]+)(?:\|[^\[\]]*)?\?\](.*)")
_FR32_VALID_SYM_RE: Final[re.Pattern[str]] = re.compile(r"[0-9](?:[\u0300-\u036f⁺†])?|[a-z]")
_ATOMIC_POOL: Final[str] = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    + "".join(chr(0xE100 + i) for i in range(256))
)
_COPIALE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"\*[^*\s]+\*")
_BORG_ANGLE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"<[^>]*>")
_BORG_INNER_BRACKET_RE: Final[re.Pattern[str]] = re.compile(r"\[[^\[\]]*\]")
_BORG_PAREN_RE: Final[re.Pattern[str]] = re.compile(r"\([^)]*\)")

# Published Knight, Megyesi, and Schaefer (2011) Figure 2/Figure 6 single-letter signs
# (umlauts folded to ASCII a/o/u; ambiguous gam/grc/f omitted) plus the 21 unambiguous
# single-letter Roman nulls and 5 calligraphic Roman-letter space signs.
_COPIALE_ROMAN_NULL_TOKENS: Final[tuple[str, ...]] = (
    "a", "b", "c", "e", "h", "i", "k", "l", "m", "n", "o",
    "p", "q", "r", "s", "t", "u", "v", "w", "x", "y",
)
_COPIALE_SPACE_NULL_TOKENS: Final[tuple[str, ...]] = (
    "ds", "ft", "gs", "longs", "zs",
)
_COPIALE_NULL_TOKENS: Final[tuple[str, ...]] = (
    *_COPIALE_ROMAN_NULL_TOKENS,
    *_COPIALE_SPACE_NULL_TOKENS,
)
_COPIALE_WITNESS_KEY: Final[Mapping[str, str]] = {
    "p.": "a", "n.": "a", "h.": "a", "fem": "a",
    "sqp": "b", "bas": "c", "pi": "d", "z": "d",
    "ah": "e", "eh": "e", "ih": "e", "oh": "e", "uh": "e", "grr": "e", "zzz": "e",
    "sqi": "f", "del": "g", "x.": "g", "hd": "h",
    "y..": "i", "ns": "i", "iot": "i", "car": "j", "c.": "l", "plus": "m",
    "mu": "n", "ru": "n", "nu": "n", "g": "n",
    "tri": "o", "o.": "o", "no": "o", "d": "p",
    "r.": "r", "three": "r", "j": "r", "bar": "s", "lam": "t",
    "ni": "u", "ki": "u", "grl": "u", "mal": "v", "m.": "w", "inf": "y", "s.": "z",
    **dict.fromkeys(_COPIALE_NULL_TOKENS, ""),
}

# Published 22-letter Aldarrab, Megyesi, and Knight Borg cipher substitution key.
_BORG_WITNESS_KEY: Final[Mapping[str, str]] = {
    "a": "v", "b": "z", "c": "g", "d": "u", "h": "t", "i": "c", "k": "y", "m": "h",
    "n": "s", "o": "o", "q": "r", "v": "d", "w": "e", "x": "i", "y": "x",
    "0": "p", "1": "m", "4": "f", "5": "b", "6": "a", "8": "l", "9": "n",
}


@define(frozen=True, slots=True)
class NullGroupSpec:
    """Named subset of witness null codes for breakdown reporting (e.g., Copiale)."""

    group: str
    codes: tuple[str, ...]


@define(frozen=True, slots=True)
class NullGroupGrade:
    """Matched, total, and admitted counts for one named witness null group."""

    group: str
    matched: int
    total: int
    admitted: int


@define(frozen=True, slots=True)
class ExcerptSpec:
    """Prespecified archival passage locator for reproducible Grade-C readout."""

    excerpt_id: str
    coordinates: str
    line_indices: tuple[int, ...]
    line_labels: tuple[str, ...]
    line_splits: tuple[LineSplit, ...]
    token_slice: tuple[int, int] | None = None
    glyph_slice: tuple[int, int] | None = None


@define(frozen=True, slots=True)
class ExtractedExcerpt:
    """Raw decoded output and split provenance for one prespecified Grade-C excerpt."""

    excerpt_id: str
    coordinates: str
    split: ExcerptSplit
    line_indices: tuple[int, ...]
    line_labels: tuple[str, ...]
    line_splits: tuple[LineSplit, ...]
    raw_ciphertext: tuple[str, ...]
    raw_decoded_lines: tuple[str, ...]
    raw_decoded_joined: str
    raw_decoded_slice: str | None = None


@define(frozen=True, slots=True)
class HistoricalStartGrade:
    """Graded historical key/CER metrics for one selected cohort start."""

    start_index: int
    key_type_orth: float | None
    key_tok_orth: float | None
    witness_cer_orth: float | None
    matched_types_orth: int | None
    gradable_types: int | None
    key_shared_tok_orth: float | None = None


def _empty_str_map() -> dict[str, str]:
    return {}


def _empty_int_map() -> dict[str, int]:
    return {}


def _empty_secondary_keys() -> dict[str, Mapping[str, str]]:
    return {}


def _empty_secondary_grades() -> dict[str, HistoricalKeyGrade]:
    return {}


@define(frozen=True, slots=True)
class HistoricalDataset:
    """Self-contained historical cipher with separate public inputs and archival witnesses."""

    name: str
    grade: HistoricalGrade
    language: str
    boundaries: BoundaryMode
    max_code_length: int
    max_unit_length: int
    train_passages: tuple[str, ...]
    val_passages: tuple[str, ...]
    eval_passages: tuple[str, ...]
    symbol_table: Mapping[str, str]
    witness_key: Mapping[str, str]
    witness_plain_text: str | None
    source_paths: tuple[str, ...]
    realized_stats: Mapping[str, float | int | str]
    excerpt_line_index: int | None = None
    excerpt_token_slice: tuple[int, int] | None = None
    witness_plain_passages: tuple[str, ...] | None = None
    val_witness_plain_passages: tuple[str, ...] | None = None
    excerpt_specs: tuple[ExcerptSpec, ...] = ()
    null_groups: tuple[NullGroupSpec, ...] = ()
    witness_plain_passage_groups: tuple[tuple[int, ...], ...] | None = None
    secondary_witness_keys: Mapping[str, Mapping[str, str]] = field(
        factory=_empty_secondary_keys
    )
    witness_opaque_code_prefixes: tuple[tuple[str, int], ...] = ()
    witness_opaque_codes: frozenset[str] = frozenset()
    witness_opaque_forbidden_inner: str = ""
    witness_shared_code_weights: Mapping[str, int] = field(factory=_empty_int_map)


@define(frozen=True, slots=True)
class HistoricalKeyGrade:
    """Frozen training-decode key accuracy against a published or archival witness key."""

    gradable_types: int
    matched_types: int
    matched_types_orth: int
    type_accuracy: float | None
    type_accuracy_orth: float | None
    gradable_tokens: int
    matched_tokens_orth: int
    token_weighted_accuracy_orth: float | None
    witness_null_types: int = 0
    matched_null_types: int = 0
    representable_types: int = 0
    representable_reading_types: int = 0
    admitted_code_types: int = 0
    false_positive_null_types: int = 0
    predicted_null_types_total: int = 0
    null_group_grades: tuple[NullGroupGrade, ...] = ()
    shared_gradable_tokens: int = 0
    shared_matched_tokens_orth: int = 0
    shared_weighted_accuracy_orth: float | None = None


@define(frozen=True, slots=True)
class WitnessLeafCerDetail:
    """Per-leaf gold length, raw/orthographic edit errors, and raw prediction."""

    leaf_index: int
    gold_chars: int
    edit_errors: int
    edit_errors_orth: int
    pred_text: str


@define(frozen=True, slots=True)
class HistoricalPathGrade:
    """Shared post-hoc witness grading bundle for both EM and external SA solvers."""

    key_grade: HistoricalKeyGrade | None
    witness_cer: float | None
    witness_cer_orth: float | None
    witness_cer_edit_errors: int | None
    witness_cer_orth_edit_errors: int | None
    witness_cer_gold_chars: int | None
    witness_mean_passage_agreement: float | None
    val_witness_cer_orth: float | None
    frozen_train_map: Mapping[str, str] = field(factory=_empty_str_map)
    train_code_counts: Mapping[str, int] = field(factory=_empty_int_map)
    secondary_key_grades: Mapping[str, HistoricalKeyGrade] = field(
        factory=_empty_secondary_grades
    )
    witness_cer_leaf_details: tuple[WitnessLeafCerDetail, ...] = ()


@define(frozen=True, slots=True)
class HistoricalRunResult:
    """Complete evaluation summary for one historical cipher or negative control run."""

    dataset_name: str
    grade: HistoricalGrade
    reference_label: str
    val_score: float
    val_scorable: bool
    train_objective: float
    learned_null_fraction: float
    mean_length: float
    wall_seconds: float
    fit_wall_seconds: float
    train_vocab_size: int
    val_oov_tokens: int
    eval_oov_tokens: int
    consensus_nonempty: int
    consensus_empty: int
    key_grade: HistoricalKeyGrade | None
    witness_cer: float | None
    witness_cer_orth: float | None
    excerpt_raw_output: str | None
    shuffle_report: ShuffleControlReport | None = None
    solution: CipherSolution | None = None
    witness_mean_passage_agreement: float | None = None
    val_witness_cer_orth: float | None = None
    excerpts: tuple[ExtractedExcerpt, ...] = ()
    effective_max_code_length: int = 8
    effective_max_unit_length: int = 8
    effective_config: CipherConfig | None = None
    witness_cer_edit_errors: int | None = None
    witness_cer_orth_edit_errors: int | None = None
    witness_cer_gold_chars: int | None = None
    mdl_active: bool = False
    frozen_train_map: Mapping[str, str] = field(factory=_empty_str_map)
    train_code_counts: Mapping[str, int] = field(factory=_empty_int_map)
    secondary_key_grades: Mapping[str, HistoricalKeyGrade] = field(
        factory=_empty_secondary_grades
    )
    witness_cer_leaf_details: tuple[WitnessLeafCerDetail, ...] = ()


# === Normalization and reference loaders ===


def _fold_latin_letters(text: str) -> str:
    """Fold Romance/Latin diacritics to plain ASCII lowercase letters without losing base chars."""
    repl = (
        text.lower()
        .replace("œ", "oe")
        .replace("æ", "ae")
        .replace("ß", "ss")
        .replace("\u017f", "s")
    )
    decomposed = unicodedata.normalize("NFKD", repl)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _orth_normalize(text: str) -> str:
    """Normalize historical u/v and i/j orthographic equivalence for archival grading."""
    return _fold_latin_letters(text).replace("v", "u").replace("j", "i")


def _extract_histcorp_words(path: Path) -> list[str]:
    words: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#"):
            continue
        words.extend(_ASCII_WORD_RE.findall(_fold_latin_letters(line)))
    return words


def _load_latin_library_words(zip_path: Path, max_words: int | None) -> tuple[str, ...]:
    if not zip_path.is_file():
        raise FileNotFoundError(
            f"Missing CLTK Latin Library archive: {zip_path} (see benchmarks/paper/REPRODUCE.md)"
        )
    out: list[str] = []
    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(
            n
            for n in zf.namelist()
            if (n.startswith("caesar/") or "/caesar/" in n) and n.endswith(".txt")
        )
        if not members:
            raise FileNotFoundError(f"No caesar/*.txt files found inside {zip_path}")
        for name in members:
            raw = zf.read(name).decode("utf-8", errors="replace")
            out.extend(_ASCII_WORD_RE.findall(_fold_latin_letters(raw)))
            if max_words is not None and len(out) >= max_words:
                return tuple(out[:max_words])
    return tuple(out)


def _resolve_reference_folder(
    kind: Literal[
        "english_lampeter",
        "german_germanc",
        "italian_tuscan",
        "italian_sanudo",
        "french_historical",
    ],
    sources_dir: Path | None,
) -> Path:
    match kind:
        case "english_lampeter":
            return (
                resolve_lampeter_dir()
                if sources_dir is None
                else sources_dir
                / "histcorp-english-lampeter-20261102"
                / "english"
                / "lampeter"
                / "txt"
            )
        case "german_germanc":
            return resolve_germanc_dir(sources_dir)
        case "italian_tuscan":
            return resolve_italian_tuscan_dir(sources_dir)
        case "italian_sanudo":
            return resolve_italian_sanudo_dir(sources_dir)
        case "french_historical":
            return resolve_french_hist_dir(sources_dir)


def _allocate_work_quotas(
    lengths: Mapping[str, int], max_words: int | None
) -> dict[str, int]:
    names = sorted(lengths)
    if max_words is None or sum(lengths.values()) <= max_words:
        return {name: lengths[name] for name in names}
    taken = dict.fromkeys(names, 0)
    remaining = int(max_words)
    while remaining > 0:
        avail = [n for n in names if taken[n] < lengths[n]]
        if not avail:
            break
        share = max(1, remaining // len(avail))
        progressed = False
        for n in avail:
            if remaining <= 0:
                break
            add = min(share, lengths[n] - taken[n], remaining)
            if add > 0:
                taken[n] += add
                remaining -= add
                progressed = True
        if not progressed:
            break
    return taken


def load_italian_tuscan_prose_bundle(
    *,
    max_words: int | None = 100_000,
    sources_dir: Path | None = None,
) -> HistoricalReferenceBundle:
    """Load genre-checked Italian historical prose excluding verse and held-out Giannone.

    Allocates deterministic per-work quotas with shortfall redistribution while preserving
    exact within-work word order so character-trie LMs reset context at work boundaries.

    Examples:
        >>> callable(load_italian_tuscan_prose_bundle)
        True
    """
    import hashlib

    folder = resolve_italian_tuscan_dir(sources_dir)
    if not folder.is_dir():
        raise FileNotFoundError(
            f"Missing Italian Gutenberg corpus directory: {folder} "
            "(see benchmarks/paper/REPRODUCE.md)"
        )
    by_work: dict[str, list[str]] = {}
    raw_hashes: dict[str, str] = {}
    for fname in ITALIAN_PROSE_ALLOWLIST:
        assert fname != ITALIAN_PROSE_EXCLUDED_CONTROL_FILE
        path = folder / fname
        if not path.is_file():
            continue
        words = _extract_histcorp_words(path)
        if words:
            by_work[fname] = words
            raw_hashes[fname] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    if not by_work:
        raise FileNotFoundError(
            f"None of the allowlisted Italian prose files were found under {folder}"
        )
    quotas = _allocate_work_quotas({k: len(v) for k, v in by_work.items()}, max_words)
    names = tuple(sorted(k for k, q in quotas.items() if q > 0))
    work_lists = tuple(tuple(by_work[n][: quotas[n]]) for n in names)
    all_words = tuple(w for wk in work_lists for w in wk)
    per_counts = {n: quotas[n] for n in names}
    per_hashes = {n: raw_hashes[n] for n in names}
    digest_payload = "\n".join(
        f"{n}:{per_counts[n]}:{per_hashes[n]}" for n in names
    ).encode("utf-8")
    return HistoricalReferenceBundle(
        words=all_words,
        work_word_lists=work_lists,
        source_names=names,
        per_source_counts=per_counts,
        per_source_hashes=per_hashes,
        input_hash=hashlib.sha256(digest_payload).hexdigest(),
    )


def load_giannone_control_plaintext(
    *,
    sources_dir: Path | None = None,
) -> tuple[str, tuple[str, ...], str]:
    """Load strictly held-out Pietro Giannone (1723) prose for author-disjoint V2 controls.

    Returns ``(joined_space_text, words_tuple, sha256_hex)``.

    Examples:
        >>> callable(load_giannone_control_plaintext)
        True
    """
    import hashlib

    folder = resolve_italian_tuscan_dir(sources_dir)
    path = folder / ITALIAN_PROSE_EXCLUDED_CONTROL_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing held-out Giannone prose file: {path} (see benchmarks/paper/REPRODUCE.md)"
        )
    words = tuple(_extract_histcorp_words(path))
    if not words:
        raise ValueError(f"Giannone file {path} yielded zero words")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return " ".join(words), words, digest


def load_historical_reference(
    kind: ReferenceKind,
    *,
    max_words: int | None = None,
    sources_dir: Path | None = None,
) -> tuple[str, ...]:
    """Load deterministic historical prose tokens for English, German, Italian, French, or Latin.

    Args:
        kind: Reference corpus selector (``english_lampeter``, ``german_germanc``,
            ``italian_tuscan``, ``italian_tuscan_prose``, ``italian_sanudo``,
            ``french_historical``, or ``latin_library``).
        max_words: Optional prefix cap in word tokens (used for size-matched wrong-language
            and low-reference shrinkage controls).
        sources_dir: Optional root directory overriding ``CIPHER_LAB_DATA_DIR`` / defaults.

    Returns:
        Deterministic tuple of lowercase ASCII words.

    Examples:
        >>> callable(load_historical_reference)
        True
    """
    if kind == "latin_library":
        return _load_latin_library_words(resolve_latin_zip(sources_dir), max_words)
    if kind == "italian_tuscan_prose":
        return load_italian_tuscan_prose_bundle(
            max_words=max_words, sources_dir=sources_dir
        ).words

    folder = _resolve_reference_folder(kind, sources_dir)
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise FileNotFoundError(
            f"No reference text files found under {folder} (see benchmarks/paper/REPRODUCE.md)"
        )

    skip_prefix = _SANUDO_FRONT_MATTER_WORDS if kind == "italian_sanudo" else 0
    out: list[str] = []
    for path in files:
        words = _extract_histcorp_words(path)
        out.extend(words[skip_prefix:] if skip_prefix and len(words) > skip_prefix else words)
        if max_words is not None and len(out) >= max_words:
            return tuple(out[:max_words])
    return tuple(out)


def _split_passages_85_15(passages: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    items = [p for p in passages if p]
    if len(items) < 2:
        raise ValueError("Need at least two nonempty passages for a disjoint train/val split")
    n_val = max(1, round(len(items) * 0.15))
    n_val = min(n_val, len(items) - 1)
    return tuple(items[:-n_val]), tuple(items[-n_val:])


# === Historical cipher loaders (preserving all marks and diacritics) ===


def _encode_morosini_line(line: str) -> tuple[str, dict[str, str]]:
    """Map Morosini digits, dotted digits (d^.), and stroked digits (d_) to atomic 1-char glyphs."""
    out: list[str] = []
    mapping: dict[str, str] = {}
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch.isdigit():
            if i + 2 < n and line[i + 1 : i + 3] == "^.":
                sym = _MOROSINI_DOTTED[int(ch)]
                mapping[f"{ch}^."] = sym
                out.append(sym)
                i += 3
            elif i + 1 < n and line[i + 1] == "_":
                sym = _MOROSINI_STROKED[int(ch)]
                mapping[f"{ch}_"] = sym
                out.append(sym)
                i += 2
            else:
                mapping[ch] = ch
                out.append(ch)
                i += 1
        else:
            i += 1
    return "".join(out), mapping


def _load_morosini_witness_key(key_check_path: Path) -> dict[str, str]:
    key: dict[str, str] = {}
    if not key_check_path.is_file():
        return key
    with key_check_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            code = (row.get("code") or "").strip()
            val = (row.get("commonest letter in the published key's decode") or "").strip().lower()
            graded = (row.get("graded letter tokens") or "").strip()
            if code and val and graded.isdigit() and int(graded) >= 3:
                enc_code, _ = _encode_morosini_line(code)
                if enc_code:
                    key[enc_code] = val
    return key


def _resolve_morosini_r31_path(
    branicki_root: Path, sources_dir: Path | None, *, require_cleanroom: bool = False
) -> tuple[Path, bool]:
    cleanroom = branicki_root / "morosini-1587" / "transcription" / "R31_digits.txt"
    if require_cleanroom:
        return cleanroom, True
    legacy = resolve_decode_r31_file(sources_dir)
    explicit_legacy = bool(os.environ.get("CIPHER_LAB_MOROSINI_R31_FILE", "").strip())
    if explicit_legacy and legacy.is_file():
        return legacy, False
    if cleanroom.is_file():
        return cleanroom, True
    return legacy, False


_MOROSINI_CLEANROOM_SHA16: Final[str] = "1a369e9f90369b33"
_MOROSINI_MEISTER40_SHA16: Final[str] = "bd5f130c3fb47e2c"
_MOROSINI_LEGACY34_SHA16: Final[str] = "a1f792e043e66171"


def _hash_lines_16(lines: Sequence[str]) -> str:
    import hashlib

    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]


def _hash_key_16(mapping: Mapping[str, str]) -> str:
    import hashlib

    payload = "\n".join(f"{c}={v}" for c, v in sorted(mapping.items())).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _verify_morosini_frozen_inputs(
    train_p: Sequence[str],
    val_p: Sequence[str],
    w_key: Mapping[str, str],
    legacy_key: Mapping[str, str],
) -> None:
    p_fp = _hash_lines_16((*train_p, "--", *val_p))
    if p_fp != _MOROSINI_CLEANROOM_SHA16:
        raise ValueError(
            f"Morosini clean-room R31 fingerprint mismatch: got {p_fp}, "
            f"expected {_MOROSINI_CLEANROOM_SHA16}"
        )
    m40_fp = _hash_key_16(w_key)
    if len(w_key) != 178 or m40_fp != _MOROSINI_MEISTER40_SHA16:
        raise ValueError(
            f"Morosini Meister no. 40 witness mismatch: got ({len(w_key)}, {m40_fp}), "
            f"expected (178, {_MOROSINI_MEISTER40_SHA16})"
        )
    l34_fp = _hash_key_16(legacy_key)
    if len(legacy_key) != 34 or l34_fp != _MOROSINI_LEGACY34_SHA16:
        raise ValueError(
            f"Morosini legacy_34 witness mismatch: got ({len(legacy_key)}, {l34_fp}), "
            f"expected (34, {_MOROSINI_LEGACY34_SHA16})"
        )


def _resolve_morosini_witnesses(
    resolved_branicki: Path,
    sources_dir: Path | None,
    meister40_path: Path | None,
    *,
    require_meister40: bool,
) -> tuple[
    dict[str, str],
    dict[str, Mapping[str, str]],
    dict[str, int | str],
    list[str],
    int,
]:
    legacy_path = resolved_branicki / "morosini-1587" / "key_check.tsv"
    legacy_key = _load_morosini_witness_key(legacy_path)
    m40_path = (
        resolve_morosini_meister40_file(sources_dir) if meister40_path is None else meister40_path
    )
    if meister40_path is not None and not meister40_path.is_file():
        raise FileNotFoundError(f"Missing Morosini Meister (1906) no. 40 key: {meister40_path}")
    if require_meister40 and not m40_path.is_file():
        raise FileNotFoundError(
            f"Missing Morosini Meister (1906) no. 40 key: {m40_path} "
            "(required for paper/verify profile; see benchmarks/paper/REPRODUCE.md)"
        )
    if require_meister40 and not legacy_key:
        raise FileNotFoundError(
            f"Missing Morosini legacy 34-entry witness key: {legacy_path} "
            "(required alongside Meister no. 40 for paper/verify dual-cohort grading)"
        )
    secondary: dict[str, Mapping[str, str]] = {}
    extra_stats: dict[str, int | str] = {}
    extra_paths: list[str] = []
    if m40_path.is_file():
        w_key, m40_stats = parse_morosini_meister40_key(m40_path)
        extra_stats.update(m40_stats)
        extra_stats["witness_revision"] = "meister_1906_no40"
        extra_paths.append(str(m40_path))
        if legacy_key:
            secondary["legacy_34"] = legacy_key
            extra_paths.append(str(legacy_path))
        return w_key, secondary, extra_stats, extra_paths, len(legacy_key)
    extra_stats["witness_revision"] = "legacy_key_check_34"
    extra_paths.append(str(legacy_path))
    return legacy_key, secondary, extra_stats, extra_paths, len(legacy_key)


def load_morosini_r31(
    *,
    sources_dir: Path | None = None,
    branicki_dir: Path | None = None,
    meister40_path: Path | None = None,
    require_meister40: bool = False,
) -> HistoricalDataset:
    """Load Morosini R31 (1587, Italian, hidden cuts) preserving dotted and stroked marks.

    Prefers the clean-room author transcription under ``branicki-1757/morosini-1587/transcription``
    and uses the independent Meister (1906) no. 40 key as the primary witness (mandatory when
    ``require_meister40=True`` or an explicit ``meister40_path`` is supplied), while retaining the
    legacy 34-entry ``key_check.tsv`` cohort as a secondary witness.

    Examples:
        >>> callable(load_morosini_r31)
        True
    """
    resolved_branicki = resolve_branicki_dir() if branicki_dir is None else branicki_dir
    r31, is_cleanroom = _resolve_morosini_r31_path(
        resolved_branicki, sources_dir, require_cleanroom=require_meister40
    )
    if not r31.is_file():
        raise FileNotFoundError(
            f"Missing Morosini R31 file: {r31} "
            "(expected branicki-1757/morosini-1587/transcription/R31_digits.txt "
            "or DECODE Record 31 fallback; see benchmarks/paper/REPRODUCE.md)"
        )
    lines: list[str] = []
    sym_table: dict[str, str] = {}
    for raw in r31.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith(("#", "[", "=")):
            continue
        for seg in s.split("[?]"):
            enc, local_map = _encode_morosini_line(seg)
            if enc:
                lines.append(enc)
                sym_table.update(local_map)
    train_p, val_p = _split_passages_85_15(lines)
    w_key, secondary, extra_stats, extra_paths, n_legacy = _resolve_morosini_witnesses(
        resolved_branicki,
        sources_dir,
        meister40_path,
        require_meister40=require_meister40,
    )
    if require_meister40:
        _verify_morosini_frozen_inputs(train_p, val_p, w_key, secondary.get("legacy_34", {}))
    extra_stats["transcription_source"] = "cleanroom" if is_cleanroom else "legacy_decode"
    src_paths = [str(r31), *extra_paths]
    return HistoricalDataset(
        name="morosini_r31_1587",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=val_p,
        symbol_table=sym_table,
        witness_key=w_key,
        witness_plain_text=None,
        source_paths=tuple(src_paths),
        realized_stats={
            "total_lines": len(lines),
            "total_glyphs": sum(len(x) for x in lines),
            "train_glyphs": sum(len(x) for x in train_p),
            "val_glyphs": sum(len(x) for x in val_p),
            "eval_glyphs": sum(len(x) for x in val_p),
            "distinct_atomic_glyphs": len(set("".join(lines))),
            "witness_key_entries": len(w_key),
            "legacy_witness_key_entries": n_legacy,
            **extra_stats,
        },
        secondary_witness_keys=secondary,
    )


def _extract_digit_runs(raw_lines: Sequence[str]) -> list[str]:
    runs: list[str] = []
    for raw in raw_lines:
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("[cleartext]"):
            continue
        parts = s.split(" ", 1)
        body = parts[1] if (len(parts) == 2 and parts[0].startswith(("C", "L"))) else s
        cleaned = _BRACKET_RE.sub(" ", body)
        for seg in re.findall(r"[0-9]+", cleaned):
            if len(seg) >= 6:
                runs.append(seg)
    return runs


def _parse_ceva_witness_key(cipher_py: Path) -> dict[str, str]:
    """Parse Lasry's published Ceva 2-digit key literals safely via AST (no exec)."""
    if not cipher_py.is_file():
        return {}
    tree = ast.parse(cipher_py.read_text(encoding="utf-8"))
    key: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Tuple) and len(node.elts) == 2:
            left, right = node.elts
            if (
                isinstance(left, ast.Constant)
                and isinstance(right, ast.Constant)
                and isinstance(left.value, str)
                and isinstance(right.value, str)
                and all(tok.isdigit() and len(tok) == 2 for tok in left.value.split("|"))
            ):
                for code in left.value.split("|"):
                    key[code] = right.value.lower()
    for d in range(10):
        key[f"2{d}"] = ""
    return key


def _resolve_ceva_r75_paths(
    branicki_root: Path, sources_dir: Path | None
) -> tuple[Path, ...]:
    fr346_t = branicki_root / "francia-346-full" / "transcription"
    cleanroom = (fr346_t / "R75_f081r_digits.txt", fr346_t / "R75_f081v_digits.txt")
    legacy = resolve_decode_r75_file(sources_dir)
    explicit_legacy = sources_dir is not None or bool(
        os.environ.get("CIPHER_LAB_CEVA_R75_FILE", "").strip()
    )
    if explicit_legacy and legacy.is_file():
        return (legacy,)
    if all(p.is_file() for p in cleanroom):
        return cleanroom
    return (legacy,)


def load_ceva_francia346(
    *,
    sources_dir: Path | None = None,
    branicki_dir: Path | None = None,
) -> HistoricalDataset:
    """Load Ceva / Francia 346 (1632, Italian, hidden cuts) with Lasry's published key.

    Prefers the clean-room author transcriptions ``R75_f081r_digits.txt`` and
    ``R75_f081v_digits.txt`` under ``branicki-1757/francia-346-full/transcription`` (falling back
    to ``resolve_decode_r75_file`` when absent or explicitly overridden), splits R75 plus the
    Francia 346 leaves (excluding R5635) 85/15 into train and validation, holds out R5635 strictly
    as blind evaluation, and keeps Lasry's key solely for grading.

    Examples:
        >>> callable(load_ceva_francia346)
        True
    """
    resolved_branicki = resolve_branicki_dir() if branicki_dir is None else branicki_dir
    r75_paths = _resolve_ceva_r75_paths(resolved_branicki, sources_dir)
    leaves_dir = resolved_branicki / "francia-346-leaves" / "transcription"
    r5635 = resolved_branicki / "francia-346-full" / "transcription" / "R5635_f205r_digits.txt"
    cipher_py = resolve_ceva_witness_key_file(sources_dir)
    if not all(p.is_file() for p in r75_paths) or not r5635.is_file():
        missing_str = ", ".join(str(p) for p in (*r75_paths, r5635) if not p.is_file())
        raise FileNotFoundError(
            f"Missing Ceva files: {missing_str} (see benchmarks/paper/REPRODUCE.md)"
        )

    train_runs: list[str] = []
    src_paths: list[str] = []
    for r75_path in r75_paths:
        train_runs.extend(_extract_digit_runs(r75_path.read_text(encoding="utf-8").splitlines()))
        src_paths.append(str(r75_path))
    if leaves_dir.is_dir():
        for leaf in sorted(leaves_dir.glob("*_digits.txt")):
            if leaf.name == r5635.name:
                continue
            train_runs.extend(_extract_digit_runs(leaf.read_text(encoding="utf-8").splitlines()))
            src_paths.append(str(leaf))
    eval_runs = _extract_digit_runs(r5635.read_text(encoding="utf-8").splitlines())
    src_paths.extend((str(r5635), str(cipher_py)))
    w_key = _parse_ceva_witness_key(cipher_py)
    train_p, val_p = _split_passages_85_15(train_runs)
    return HistoricalDataset(
        name="ceva_francia346_1632",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=8,
        max_unit_length=8,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=tuple(eval_runs),
        symbol_table={str(d): str(d) for d in range(10)},
        witness_key=w_key,
        witness_plain_text=None,
        source_paths=tuple(src_paths),
        realized_stats={
            "train_runs": len(train_p),
            "val_runs": len(val_p),
            "eval_runs": len(eval_runs),
            "train_glyphs": sum(len(x) for x in train_p),
            "val_glyphs": sum(len(x) for x in val_p),
            "eval_glyphs": sum(len(x) for x in eval_runs),
            "witness_key_entries": len(w_key),
        },
    )


def _normalize_francia32_token(tok: str) -> str | None:
    """Resolve Francia 32 bracket doubt marks while strictly preserving every diacritic."""
    if not tok or tok == "//":
        return None
    m = _FR32_CHOICE_RE.fullmatch(tok)
    raw = m.group(1).strip() + m.group(2) if m is not None else tok
    raw = raw.replace("^{+}", "⁺").replace("^{∧}", "\u0302").replace("\u0305", "\u0304")
    norm = unicodedata.normalize("NFC", raw)
    return norm if _FR32_VALID_SYM_RE.fullmatch(norm) is not None else None


def _tokenize_francia32_file(path: Path, sym_table: dict[str, str]) -> list[str]:
    runs: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        body = s.split(" ", 1)[1] if " " in s else s
        body = _FR32_CBLK_RE.sub(r" // \1 // ", body)
        body = _FR32_BREAK_RE.sub(" // ", body)
        cur: list[str] = []
        for match in _FR32_TOK_RE.finditer(body):
            norm = _normalize_francia32_token(match.group(0))
            if norm is None:
                if len(cur) >= 4:
                    runs.append("".join(cur))
                cur = []
                continue
            glyph = sym_table.get(norm)
            if glyph is None:
                glyph = _ATOMIC_POOL[len(sym_table)]
                sym_table[norm] = glyph
            cur.append(glyph)
        if len(cur) >= 4:
            runs.append("".join(cur))
    return runs


def _extract_witness_plain(md_path: Path) -> str:
    text = md_path.read_text(encoding="utf-8")
    blocks = _FENCE_RE.findall(text)
    cleaned: list[str] = []
    for blk in blocks:
        for line in blk.splitlines():
            s = re.sub(r"^C\d+\s+", "", line.strip())
            s = s.replace("<?>", "").replace("‖", "").replace("|", "").replace("*", "")
            s = s.replace("·", "").replace("?", "").replace("[", "").replace("]", "")
            cleaned.extend(_ASCII_WORD_RE.findall(_fold_latin_letters(s)))
    return "".join(cleaned)


def load_francia32_r5613_r5621(
    *, branicki_dir: Path | None = None
) -> HistoricalDataset:
    """Load Francia 32 (Italian, hidden cuts) preserving every diacritic; eval on R5613 & R5621.

    Examples:
        >>> callable(load_francia32_r5613_r5621)
        True
    """
    resolved_branicki = resolve_branicki_dir() if branicki_dir is None else branicki_dir
    tdir = resolved_branicki / "francia-32" / "transcription"
    rdir = resolved_branicki / "francia-32" / "records"
    if not tdir.is_dir():
        raise FileNotFoundError(f"Missing Francia 32 transcription dir: {tdir}")
    sym_table: dict[str, str] = {}
    train_runs: list[str] = []
    eval_runs: list[str] = []
    src_paths: list[str] = []
    eval_prefixes = ("R5613_", "R5621_")
    for path in sorted(tdir.glob("*_digits.txt")):
        if path.name.startswith(("R5618_", "R5620_")):
            continue
        runs = _tokenize_francia32_file(path, sym_table)
        src_paths.append(str(path))
        if path.name.startswith(eval_prefixes):
            eval_runs.extend(runs)
        else:
            train_runs.extend(runs)
    w_plain = _extract_witness_plain(rdir / "r5613.md") + _extract_witness_plain(rdir / "r5621.md")
    train_p, raw_val_p = _split_passages_85_15(train_runs)
    train_chars = frozenset("".join(train_p))
    # Keep R5613/R5621 strictly as blind eval; drop rare-singleton val runs unseen in train.
    val_p = tuple(r for r in raw_val_p if set(r).issubset(train_chars))
    return HistoricalDataset(
        name="francia32_r5613_r5621",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=tuple(eval_runs),
        symbol_table=sym_table,
        witness_key={},
        witness_plain_text=w_plain or None,
        source_paths=tuple(src_paths),
        realized_stats={
            "train_runs": len(train_p),
            "val_runs": len(val_p),
            "eval_runs": len(eval_runs),
            "train_glyphs": sum(len(x) for x in train_p),
            "val_glyphs": sum(len(x) for x in val_p),
            "eval_glyphs": sum(len(x) for x in eval_runs),
            "distinct_diacritic_symbols": len(sym_table),
            "witness_plain_chars": len(w_plain),
        },
    )


def _load_sforza_labeled_sign_lines(paths: Sequence[Path]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    for path in paths:
        for raw in path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            label = parts[0]
            toks = [t for t in parts[1:] if t != "?"]
            if toks:
                rows.append((label, " ".join(toks)))
    return rows


def _load_sforza_sign_lines(paths: Sequence[Path]) -> list[str]:
    return [line for _, line in _load_sforza_labeled_sign_lines(paths)]


def load_sforza_record(
    record: Literal["R5488", "R5579"],
    *,
    branicki_dir: Path | None = None,
) -> HistoricalDataset:
    """Load one Sforza Chancery record (R5488 or R5579, given sign cuts) with R5347 witness.

    Each Sforza page uses a record-local sign-label alphabet, so R5488 and R5579 are loaded
    as separate datasets rather than merged across incompatible label tables.

    Examples:
        >>> callable(load_sforza_record)
        True
    """
    resolved_branicki = resolve_branicki_dir() if branicki_dir is None else branicki_dir
    base = resolved_branicki / "sforza-160-records"
    sign_files = sorted((base / "transcription").glob(f"{record}_p*_signs.txt"))
    md_file = base / "records" / f"{record.lower()}.md"
    if not sign_files:
        raise FileNotFoundError(f"Missing Sforza transcription files for {record} in {base}")
    lines = _load_sforza_sign_lines(sign_files)
    train_p, val_p = _split_passages_85_15(lines)
    w_plain = _extract_witness_plain(md_file) if md_file.is_file() else None
    all_toks = [tok for line in lines for tok in line.split()]
    return HistoricalDataset(
        name=f"sforza_{record.lower()}",
        grade="B",
        language="it",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=tuple(lines),
        symbol_table={t: t for t in sorted(set(all_toks))},
        witness_key={},
        witness_plain_text=w_plain,
        source_paths=tuple(str(p) for p in (*sign_files, md_file)),
        realized_stats={
            "total_lines": len(lines),
            "total_tokens": len(all_toks),
            "distinct_signs": len(set(all_toks)),
            "witness_plain_chars": 0 if w_plain is None else len(w_plain),
        },
    )


def _parse_bazin_runs(tpath: Path) -> list[str]:
    runs: list[str] = []
    for raw in tpath.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        body = _CLEAR_RE.sub(" [?] ", s.split(":", 1)[1])
        cur: list[str] = []
        for tok in body.split():
            if tok == "[?]":
                if len(cur) >= 4:
                    runs.append(" ".join(cur))
                cur = []
                continue
            cur.append(tok.split("|", 1)[0])
        if len(cur) >= 4:
            runs.append(" ".join(cur))
    return runs


def _load_bazin_witness_key(kpath: Path) -> dict[str, str]:
    w_key: dict[str, str] = {}
    if not kpath.is_file():
        return w_key
    with kpath.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            sign = (row.get("sign") or "").strip()
            val = (row.get("key value") or "").strip().lower()
            verdict = (row.get("verdict") or "").strip().lower()
            if sign and val and verdict == "pure":
                w_key[sign] = val
    return w_key


def load_bazin_1573(*, branicki_dir: Path | None = None) -> HistoricalDataset:
    """Load Bazin 1573 pp. 191-198 (French, given sign cuts) with pure key witness entries.

    Examples:
        >>> callable(load_bazin_1573)
        True
    """
    resolved_branicki = resolve_branicki_dir() if branicki_dir is None else branicki_dir
    base = resolved_branicki / "bazin-1573"
    tpath = base / "transcription.txt"
    kpath = base / "key_check.tsv"
    if not tpath.is_file():
        raise FileNotFoundError(f"Missing Bazin transcription: {tpath}")
    runs = _parse_bazin_runs(tpath)
    train_p, val_p = _split_passages_85_15(runs)
    w_key = _load_bazin_witness_key(kpath)
    all_toks = [t for r in runs for t in r.split()]
    return HistoricalDataset(
        name="bazin_1573_french",
        grade="B",
        language="fr",
        boundaries="codes",
        max_code_length=max((len(t) for t in all_toks), default=4),
        max_unit_length=4,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=val_p,
        symbol_table={t: t for t in sorted(set(all_toks))},
        witness_key=w_key,
        witness_plain_text=None,
        source_paths=(str(tpath), str(kpath)),
        realized_stats={
            "total_runs": len(runs),
            "total_tokens": len(all_toks),
            "distinct_signs": len(set(all_toks)),
            "pure_witness_key_entries": len(w_key),
        },
    )


def load_sforza_r5521_p2(*, branicki_dir: Path | None = None) -> HistoricalDataset:
    """Load Grade C unkeyed Sforza R5521 p. 2 (Italian, given sign cuts) with C23 excerpt index.

    Examples:
        >>> callable(load_sforza_r5521_p2)
        True
    """
    resolved_branicki = resolve_branicki_dir() if branicki_dir is None else branicki_dir
    path = resolved_branicki / "sforza-160-records" / "transcription" / "R5521_p2_signs.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Sforza R5521 p. 2 file: {path}")
    labeled = _load_sforza_labeled_sign_lines([path])
    lines = [line for _, line in labeled]
    train_p, val_p = _split_passages_85_15(lines)
    all_toks = [t for line in lines for t in line.split()]
    # Line C23 is index 22 (0-based); signs 8..37 (1-based) are slice (7, 37).
    c23_idx = next((i for i, (lbl, _) in enumerate(labeled) if lbl == "C23"), 22)
    c23_split: LineSplit = "train" if c23_idx < len(train_p) else "val"
    c23_spec = ExcerptSpec(
        excerpt_id="sforza_r5521_p2_c23",
        coordinates="DECODE R5521, p. 2, C23 (signs 8-37)",
        line_indices=(c23_idx,),
        line_labels=("C23",),
        line_splits=(c23_split,),
        token_slice=(7, 37),
    )
    return HistoricalDataset(
        name="sforza_r5521_p2_grade_c",
        grade="C",
        language="it",
        boundaries="codes",
        max_code_length=4,
        max_unit_length=4,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=tuple(lines),
        symbol_table={t: t for t in sorted(set(all_toks))},
        witness_key={},
        witness_plain_text=None,
        source_paths=(str(path),),
        realized_stats={
            "total_lines": len(lines),
            "total_tokens": len(all_toks),
            "distinct_signs": len(set(all_toks)),
        },
        excerpt_line_index=c23_idx,
        excerpt_token_slice=(7, 37),
        excerpt_specs=(c23_spec,),
    )


def _parse_biglia_lines(raw_text: str) -> list[str]:
    """Parse Biglia 1565 digits from clean ``letter2.txt`` or upstream ``transcription.txt``."""
    lines: list[str] = []
    for raw in raw_text.splitlines():
        body = raw.split("#", 1)[0].strip()
        if not body:
            continue
        body = _BIGLIA_FOLIO_PREFIX_RE.sub("", body)
        digits = "".join(ch for ch in body if ch.isdigit())
        if digits:
            lines.append(digits)
    return lines


_COSIMO_MAIN_RECORDS: Final[tuple[str, ...]] = (
    "R4039",
    "R4041",
    "R4042",
    "R4043",
    "R4044",
    "R4045",
    "R4046",
    "R4047",
    "R4048",
    "R4049",
    "R4050",
    "R4052",
    "R4053",
    "R4054",
)


def _is_obj_tuple(val: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(val, tuple)


def _is_obj_dict(val: object) -> TypeGuard[dict[object, object]]:
    return isinstance(val, dict)


def _is_obj_iterable(val: object) -> TypeGuard[set[object] | list[object] | tuple[object, ...]]:
    return isinstance(val, (set, list, tuple))


def _extract_z408_tuples(
    path: Path,
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, set[str]]]:
    """Parse ``PLAINTEXT``, ``CIPHERTEXT``, and ``KEY`` from Gorman's ``z408.py`` via AST."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name) and tgt.id in ("PLAINTEXT", "CIPHERTEXT", "KEY"):
                found[tgt.id] = ast.literal_eval(node.value)
    pt_raw, ct_raw, key_raw = found.get("PLAINTEXT"), found.get("CIPHERTEXT"), found.get("KEY")
    if not (
        _is_obj_tuple(pt_raw)
        and _is_obj_tuple(ct_raw)
        and _is_obj_dict(key_raw)
        and len(pt_raw) == 408
        and len(ct_raw) == 408
    ):
        raise ValueError(f"Unexpected Zodiac-408 literals in {path}")
    pt = tuple(str(x) for x in pt_raw)
    ct = tuple(str(x) for x in ct_raw)
    key: dict[str, set[str]] = {
        str(k): {str(s) for s in v}
        for k, v in key_raw.items()
        if _is_obj_iterable(v)
    }
    return pt, ct, key


def load_zodiac_408(*, sources_dir: Path | None = None) -> HistoricalDataset:
    """Load the classic Zodiac-408 benchmark from Kyle Gorman's ``z408.py`` (given symbol cuts).

    Examples:
        >>> callable(load_zodiac_408)
        True
    """
    path = resolve_zodiac408_file(sources_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Zodiac-408 file: {path} (see benchmarks/paper/REPRODUCE.md)"
        )
    pt, ct, key = _extract_z408_tuples(path)
    sym_table: dict[str, str] = {}
    encoded: list[str] = []
    for glyph in ct:
        if glyph not in sym_table:
            sym_table[glyph] = f"Z{len(sym_table):02d}"
        encoded.append(sym_table[glyph])
    rows = [" ".join(encoded[i : i + 17]) for i in range(0, 408, 17)]
    pt_rows = tuple("".join(pt[i : i + 17]).lower() for i in range(0, 408, 17))
    train_p, val_p = _split_passages_85_15(rows)
    val_pt_rows = pt_rows[-len(val_p) :]
    sym_to_letters: dict[str, set[str]] = {}
    for letter, glyphs in key.items():
        for glyph in glyphs:
            if glyph in sym_table:
                sym_to_letters.setdefault(sym_table[glyph], set()).add(letter.lower())
    witness_key = {
        tok: next(iter(letters)) for tok, letters in sym_to_letters.items() if len(letters) == 1
    }
    return HistoricalDataset(
        name="zodiac_408_classic",
        grade="B",
        language="en",
        boundaries="codes",
        max_code_length=3,
        max_unit_length=1,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=tuple(rows),
        symbol_table=sym_table,
        witness_key=witness_key,
        witness_plain_text="".join(pt).lower(),
        source_paths=(str(path),),
        realized_stats={
            "total_lines": len(rows),
            "total_tokens": 408,
            "val_lines": len(val_p),
            "distinct_signs": len(sym_table),
            "unambiguous_witness_key_entries": len(witness_key),
        },
        witness_plain_passages=pt_rows,
        val_witness_plain_passages=val_pt_rows,
    )


def _clean_copiale_plain_line(raw: str) -> str:
    no_tags = _COPIALE_TAG_RE.sub(" ", raw)
    return "".join(_ASCII_WORD_RE.findall(_fold_latin_letters(no_tags)))


def _read_copiale_noncomment_lines(path: Path) -> list[str]:
    return [
        s
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if (s := raw.strip()) and not s.startswith("#")
    ]


def load_copiale(*, sources_dir: Path | None = None) -> HistoricalDataset:
    """Load the Copiale cipher (1730s German, given sign cuts) with published witness key & lines.

    Reads the 1-to-1 line-aligned ``copiale-transcription.txt`` and ``copiale-deciphered.txt``
    files across all 102 ``## PAGE`` sections, splitting strictly by disjoint lines:
    train ``lines[:450]``, validation ``lines[450:550]``, and blind evaluation ``lines[550:]``.

    Examples:
        >>> callable(load_copiale)
        True
    """
    base = resolve_copiale_dir(sources_dir)
    ct_path = base / "copiale-transcription.txt"
    pt_path = base / "copiale-deciphered.txt"
    if not ct_path.is_file() or not pt_path.is_file():
        raise FileNotFoundError(
            f"Missing Copiale files under {base} (see benchmarks/paper/REPRODUCE.md)"
        )
    ct_lines = _read_copiale_noncomment_lines(ct_path)
    pt_lines = _read_copiale_noncomment_lines(pt_path)
    if len(ct_lines) != len(pt_lines) or len(ct_lines) <= 550:
        raise ValueError(
            f"Unexpected Copiale line alignment: ct={len(ct_lines)}, pt={len(pt_lines)}"
        )
    train_p = tuple(ct_lines[:450])
    val_p = tuple(ct_lines[450:550])
    eval_p = tuple(ct_lines[550:])
    eval_plain = tuple(_clean_copiale_plain_line(line) for line in pt_lines[550:])
    all_toks = [tok for line in ct_lines for tok in line.split()]
    return HistoricalDataset(
        name="copiale_1730s_german",
        grade="B",
        language="de",
        boundaries="codes",
        max_code_length=12,
        max_unit_length=1,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=eval_p,
        symbol_table={t: t for t in sorted(set(all_toks))},
        witness_key=dict(_COPIALE_WITNESS_KEY),
        witness_plain_text="".join(eval_plain),
        source_paths=(str(ct_path), str(pt_path)),
        realized_stats={
            "total_lines": len(ct_lines),
            "train_lines": len(train_p),
            "val_lines": len(val_p),
            "eval_lines": len(eval_p),
            "train_tokens": sum(len(line.split()) for line in train_p),
            "val_tokens": sum(len(line.split()) for line in val_p),
            "eval_tokens": sum(len(line.split()) for line in eval_p),
            "distinct_signs": len(set(all_toks)),
            "witness_key_entries": len(_COPIALE_WITNESS_KEY),
            "eval_witness_chars": sum(len(p) for p in eval_plain),
        },
        witness_plain_passages=eval_plain,
        null_groups=(
            NullGroupSpec("roman_letter_nulls", _COPIALE_ROMAN_NULL_TOKENS),
            NullGroupSpec("calligraphic_space_nulls", _COPIALE_SPACE_NULL_TOKENS),
        ),
    )


def _parse_borg_pages(text: str) -> tuple[list[str], dict[str, list[str]]]:
    order: list[str] = []
    pages: dict[str, list[str]] = {}
    cur: str | None = None
    for raw in text.splitlines():
        s = raw.strip()
        if s.startswith("#page"):
            parts = s.split(None, 1)
            if len(parts) == 2:
                cur = parts[1].strip()
                if cur not in pages:
                    pages[cur] = []
                    order.append(cur)
        elif cur is not None:
            pages[cur].append(raw)
    return order, pages


def _extract_borg_ct_passage(lines: Sequence[str]) -> str:
    joined = "\n".join(lines)
    cleaned = _BORG_ANGLE_TAG_RE.sub(" ", joined)
    cleaned = _BORG_INNER_BRACKET_RE.sub(" ", cleaned)
    toks = [ch for ch in cleaned if ch.isalnum()]
    return " ".join(toks)


def _extract_borg_latin_witness(lines: Sequence[str]) -> str:
    latin = " ".join(s for raw in lines if "|" in (s := raw.strip()))
    if not latin:
        return ""
    cleaned = _BORG_INNER_BRACKET_RE.sub(" ", latin)
    cleaned = _BORG_INNER_BRACKET_RE.sub(" ", cleaned)
    cleaned = _BORG_PAREN_RE.sub(" ", cleaned)
    cleaned = _BORG_ANGLE_TAG_RE.sub("", cleaned)
    return "".join(_ASCII_WORD_RE.findall(_fold_latin_letters(cleaned)))


def load_borg(*, sources_dir: Path | None = None) -> HistoricalDataset:
    """Load the Borg cipher (MSS-Borg.lat.898, Latin, given sign cuts) on disjoint aligned folios.

    Aligns ``transcription-0001r-0204v.txt`` and ``corrected-Latin-translation.txt`` by ``#page``
    folio ID, keeping one concatenated passage per aligned folio: train = first 40 aligned folios,
    validation = next 10 aligned folios, and blind evaluation = next 25 unseen aligned folios.

    Examples:
        >>> callable(load_borg)
        True
    """
    base = resolve_borg_dir(sources_dir)
    ct_path = base / "transcription-0001r-0204v.txt"
    pt_path = base / "corrected-Latin-translation.txt"
    if not ct_path.is_file() or not pt_path.is_file():
        raise FileNotFoundError(
            f"Missing Borg files under {base} (see benchmarks/paper/REPRODUCE.md)"
        )
    ct_order, ct_pages = _parse_borg_pages(ct_path.read_text(encoding="utf-8", errors="replace"))
    _, pt_pages = _parse_borg_pages(pt_path.read_text(encoding="utf-8", errors="replace"))

    aligned: list[tuple[str, str, str]] = []
    for folio_id in ct_order:
        if folio_id not in pt_pages:
            continue
        ct_passage = _extract_borg_ct_passage(ct_pages[folio_id])
        pt_plain = _extract_borg_latin_witness(pt_pages[folio_id])
        if ct_passage and pt_plain:
            aligned.append((folio_id, ct_passage, pt_plain))
    if len(aligned) < 75:
        raise ValueError(f"Expected at least 75 aligned Borg folios, found {len(aligned)}")

    train_s, val_s, eval_s = aligned[:40], aligned[40:50], aligned[50:75]
    train_p = tuple(ct for _, ct, _ in train_s)
    val_p = tuple(ct for _, ct, _ in val_s)
    eval_p = tuple(ct for _, ct, _ in eval_s)
    eval_plain = tuple(pt for _, _, pt in eval_s)
    used_toks = [tok for passage in (*train_p, *val_p, *eval_p) for tok in passage.split()]
    return HistoricalDataset(
        name="borg_lat898_latin",
        grade="B",
        language="la",
        boundaries="codes",
        max_code_length=2,
        max_unit_length=1,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=eval_p,
        symbol_table={t: t for t in sorted(set(used_toks))},
        witness_key=dict(_BORG_WITNESS_KEY),
        witness_plain_text="".join(eval_plain),
        source_paths=(str(ct_path), str(pt_path)),
        realized_stats={
            "aligned_folios_total": len(aligned),
            "train_folios": len(train_p),
            "val_folios": len(val_p),
            "eval_folios": len(eval_p),
            "train_tokens": sum(len(p.split()) for p in train_p),
            "val_tokens": sum(len(p.split()) for p in val_p),
            "eval_tokens": sum(len(p.split()) for p in eval_p),
            "distinct_signs": len(set(used_toks)),
            "witness_key_entries": len(_BORG_WITNESS_KEY),
            "eval_witness_chars": sum(len(p) for p in eval_plain),
        },
        witness_plain_passages=eval_plain,
    )


_COSIMO_R4054_IMG5_ROWS: Final[frozenset[str]] = frozenset(
    ("C10", "C11", "C12", "C13", "C14", "C15", "C16", "C17")
)


def _parse_cosimo_labeled_runs(
    rec_id: str, path: Path
) -> list[tuple[str, str, str, str]]:
    runs: list[tuple[str, str, str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        cols = s.split("\t")
        img, row_lbl = (cols[0].strip(), cols[1].strip()) if len(cols) >= 3 else ("?", "?")
        body = cols[2] if len(cols) >= 3 else s
        body = body.replace("~", "").replace("[?]", " ").replace("#", " ")
        for seg in re.findall(r"[0-9]+", body):
            if len(seg) >= 6:
                runs.append((rec_id, img, row_lbl, seg))
    return runs


def _build_cosimo_excerpt_specs(
    labeled: Sequence[tuple[str, str, str, str]], n_train: int
) -> tuple[ExcerptSpec, ...]:
    specs: list[ExcerptSpec] = []
    r4039_hits = [
        (i, f"{rec} f.{img} {lbl}")
        for i, (rec, img, lbl, _) in enumerate(labeled)
        if rec == "R4039" and img == "3" and lbl == "C11"
    ]
    if r4039_hits:
        idx0, lbl0 = r4039_hits[0]
        sp0: LineSplit = "train" if idx0 < n_train else "val"
        specs.append(
            ExcerptSpec(
                excerpt_id="cosimo_r4039_f3_c11",
                coordinates="DECODE R4039, folio 3, C11 (digits 1-45)",
                line_indices=(idx0,),
                line_labels=(lbl0,),
                line_splits=(sp0,),
                glyph_slice=(0, 45),
            )
        )
    r4054_hits = [
        (i, f"{rec} img.{img} {lbl}")
        for i, (rec, img, lbl, _) in enumerate(labeled)
        if rec == "R4054" and img == "5" and lbl in _COSIMO_R4054_IMG5_ROWS
    ]
    if r4054_hits:
        specs.append(
            ExcerptSpec(
                excerpt_id="cosimo_r4054_img5_l14_l21",
                coordinates="DECODE R4054, image 5, L14-L21 (rows C10-C17)",
                line_indices=tuple(i for i, _ in r4054_hits),
                line_labels=tuple(lbl for _, lbl in r4054_hits),
                line_splits=tuple("train" if i < n_train else "val" for i, _ in r4054_hits),
            )
        )
    return tuple(specs)


def load_cosimo_1538_grade_c(*, branicki_dir: Path | None = None) -> HistoricalDataset:
    """Load Grade C unkeyed Cosimo I de' Medici main-system letters (1538-1539, unspaced Italian).

    Reads the 14 unkeyed main-system letters (R4039, R4041-R4050, R4052-R4054) from
    ``branicki-1757/cosimo-1537/transcription/``, excluding the earlier keyed records R4034-R4038.

    Examples:
        >>> callable(load_cosimo_1538_grade_c)
        True
    """
    resolved_branicki = resolve_branicki_dir() if branicki_dir is None else branicki_dir
    tdir = resolved_branicki / "cosimo-1537" / "transcription"
    if not tdir.is_dir():
        raise FileNotFoundError(
            f"Missing Cosimo I transcription dir: {tdir} (see benchmarks/paper/REPRODUCE.md)"
        )
    labeled: list[tuple[str, str, str, str]] = []
    src_paths: list[str] = []
    for rec_id in _COSIMO_MAIN_RECORDS:
        p = tdir / f"{rec_id}_digits.txt"
        if not p.is_file():
            raise FileNotFoundError(f"Missing Cosimo I letter file: {p}")
        labeled.extend(_parse_cosimo_labeled_runs(rec_id, p))
        src_paths.append(str(p))
    runs = [seg for _, _, _, seg in labeled]
    train_p, val_p = _split_passages_85_15(runs)
    ex_specs = _build_cosimo_excerpt_specs(labeled, len(train_p))
    return HistoricalDataset(
        name="cosimo_1538_main_grade_c",
        grade="C",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=tuple(runs),
        symbol_table={str(d): str(d) for d in range(10)},
        witness_key={},
        witness_plain_text=None,
        source_paths=tuple(src_paths),
        realized_stats={
            "letters": len(src_paths),
            "total_runs": len(runs),
            "total_digits": sum(len(x) for x in runs),
        },
        excerpt_specs=ex_specs,
    )


def _expand_branicki_row(
    toks: Sequence[str], foot_inserts: Mapping[str, Sequence[str]]
) -> str:
    expanded: list[str] = []
    for tok in toks:
        if tok in foot_inserts:
            expanded.extend(foot_inserts[tok])
        elif tok not in ("^", "+"):
            expanded.append(tok)
    return " ".join(expanded)


def _parse_branicki_446_labeled_lines(raw_text: str) -> list[tuple[str, str]]:
    foot_inserts: dict[str, list[str]] = {}
    body_rows: list[tuple[str, list[str]]] = []
    for raw in raw_text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 2:
            continue
        label, toks = parts[0], parts[1:]
        if label.endswith(".foot") and len(toks) >= 2:
            foot_inserts[toks[0]] = toks[1:]
        else:
            body_rows.append((label, toks))
    return [
        (label, line)
        for label, row in body_rows
        if (line := _expand_branicki_row(row, foot_inserts))
    ]


def load_branicki_446_grade_c(*, branicki_dir: Path | None = None) -> HistoricalDataset:
    """Load Grade C unkeyed Branicki to Potocki AGAD 446 (1757, French, given sign cuts).

    Examples:
        >>> callable(load_branicki_446_grade_c)
        True
    """
    resolved_branicki = resolve_branicki_dir() if branicki_dir is None else branicki_dir
    path = resolved_branicki / "transcription_446.txt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Branicki AGAD 446 file: {path} (see benchmarks/paper/REPRODUCE.md)"
        )
    labeled = _parse_branicki_446_labeled_lines(path.read_text(encoding="utf-8"))
    lines = [line for _, line in labeled]
    train_p, val_p = _split_passages_85_15(lines)
    all_toks = [tok for line in lines for tok in line.split()]
    first_lbl, first_line = labeled[0]
    val_idx = len(train_p)
    val_lbl = labeled[val_idx][0]
    ex_specs = (
        ExcerptSpec(
            excerpt_id="agad_446_first_line",
            coordinates=f"AGAD 446, {first_lbl} (first nonempty cipher line)",
            line_indices=(0,),
            line_labels=(first_lbl,),
            line_splits=("train",),
            token_slice=(0, len(first_line.split())),
        ),
        ExcerptSpec(
            excerpt_id="agad_446_first_val_line",
            coordinates=f"AGAD 446, {val_lbl} (first held-out validation line)",
            line_indices=(val_idx,),
            line_labels=(val_lbl,),
            line_splits=("val",),
        ),
    )
    return HistoricalDataset(
        name="branicki_agad446_1757_grade_c",
        grade="C",
        language="fr",
        boundaries="codes",
        max_code_length=max((len(t) for t in all_toks), default=4),
        max_unit_length=4,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=tuple(lines),
        symbol_table={t: t for t in sorted(set(all_toks))},
        witness_key={},
        witness_plain_text=None,
        source_paths=(str(path),),
        realized_stats={
            "total_lines": len(lines),
            "total_tokens": len(all_toks),
            "distinct_signs": len(set(all_toks)),
        },
        excerpt_line_index=0,
        excerpt_token_slice=(0, len(first_line.split())),
        excerpt_specs=ex_specs,
    )


def load_biglia_1565(*, sources_dir: Path | None = None) -> HistoricalDataset:
    """Load Biglia 1565 negative control (10-digit small-alphabet polyphony, hidden cuts).

    Accepts either the stripped ``letter2.txt`` format or the upstream ``dbourdeau/cyphersolver``
    ``targets/biglia1565/transcription.txt`` format (stripping ``#`` comments and folio prefixes).

    Examples:
        >>> callable(load_biglia_1565)
        True
    """
    path = resolve_biglia_file(sources_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Biglia 1565 file: {path} (see benchmarks/paper/REPRODUCE.md)"
        )
    lines = _parse_biglia_lines(path.read_text(encoding="utf-8"))
    train_p, val_p = _split_passages_85_15(lines)
    return HistoricalDataset(
        name="biglia_1565_polyphony_negative",
        grade="negative",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=val_p,
        symbol_table={str(d): str(d) for d in range(10)},
        witness_key={},
        witness_plain_text=None,
        source_paths=(str(path),),
        realized_stats={
            "total_lines": len(lines),
            "total_digits": sum(len(x) for x in lines),
            "distinct_digits": len(set("".join(lines))),
        },
    )


# === Unified historical runner and post-hoc witness grading ===


def _count_train_code_occurrences(
    train_paths: Sequence[Sequence[tuple[str, str]]],
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in train_paths:
        for code, _ in path:
            counts[code] = counts.get(code, 0) + 1
    return counts


def _witness_representability(
    witness_key: Mapping[str, str],
    admitted_codes: Sequence[str] | None,
    admitted_units: Sequence[str] | None,
) -> tuple[int, int, int]:
    code_set = None if admitted_codes is None else frozenset(admitted_codes)
    unit_orth = (
        None if admitted_units is None else frozenset(_orth_normalize(u) for u in admitted_units)
    )
    rep_both = 0
    rep_units = 0
    adm_codes = 0
    for code, gold_u in witness_key.items():
        code_ok = True if code_set is None else (code in code_set)
        unit_ok = True if unit_orth is None else (_orth_normalize(gold_u) in unit_orth)
        adm_codes += int(code_ok)
        rep_units += int(unit_ok)
        rep_both += int(code_ok and unit_ok)
    return rep_both, rep_units, adm_codes


def _grade_null_groups(
    null_groups: Sequence[NullGroupSpec],
    frozen_train_map: Mapping[str, str],
    admitted_codes: Sequence[str] | None,
) -> tuple[NullGroupGrade, ...]:
    code_set = None if admitted_codes is None else frozenset(admitted_codes)
    out: list[NullGroupGrade] = []
    for spec in null_groups:
        matched = sum(1 for c in spec.codes if frozen_train_map.get(c) == "")
        admitted = (
            len(spec.codes)
            if code_set is None
            else sum(1 for c in spec.codes if c in code_set)
        )
        out.append(NullGroupGrade(spec.group, matched, len(spec.codes), admitted))
    return tuple(out)


def _shared_witness_totals(
    witness_key: Mapping[str, str],
    frozen_train_map: Mapping[str, str],
    shared_code_weights: Mapping[str, int] | None,
) -> tuple[int, int, float | None]:
    if not shared_code_weights:
        return 0, 0, None
    grad_toks = 0
    match_toks = 0
    for code, gold_u in witness_key.items():
        w = shared_code_weights.get(code, 0)
        if w <= 0:
            continue
        grad_toks += w
        pred_u = frozen_train_map.get(code)
        if pred_u is not None and _orth_normalize(pred_u) == _orth_normalize(gold_u):
            match_toks += w
    acc = None if grad_toks == 0 else float(match_toks) / float(grad_toks)
    return grad_toks, match_toks, acc


def _grade_witness_key(
    witness_key: Mapping[str, str],
    frozen_train_map: Mapping[str, str],
    train_paths: Sequence[Sequence[tuple[str, str]]],
    *,
    admitted_codes: Sequence[str] | None = None,
    admitted_units: Sequence[str] | None = None,
    null_groups: Sequence[NullGroupSpec] = (),
    shared_code_weights: Mapping[str, int] | None = None,
) -> HistoricalKeyGrade | None:
    if not witness_key:
        return None
    counts = _count_train_code_occurrences(train_paths)
    gradable = len(witness_key)
    matched_raw = 0
    matched_orth = 0
    grad_toks = 0
    match_toks = 0
    for code, gold_u in witness_key.items():
        pred_u = frozen_train_map.get(code)
        tok_w = counts.get(code, 0)
        grad_toks += tok_w
        if pred_u is not None and pred_u == gold_u:
            matched_raw += 1
        if pred_u is not None and _orth_normalize(pred_u) == _orth_normalize(gold_u):
            matched_orth += 1
            match_toks += tok_w
    null_total = sum(1 for gold_u in witness_key.values() if gold_u == "")
    null_matched = sum(
        1
        for code, gold_u in witness_key.items()
        if gold_u == "" and frozen_train_map.get(code) == ""
    )
    fp_nulls = sum(
        1
        for code, gold_u in witness_key.items()
        if gold_u != "" and frozen_train_map.get(code) == ""
    )
    pred_nulls_total = sum(1 for reading in frozen_train_map.values() if reading == "")
    rep_both, rep_units, adm_codes = _witness_representability(
        witness_key, admitted_codes, admitted_units
    )
    group_grades = _grade_null_groups(null_groups, frozen_train_map, admitted_codes)
    sh_grad, sh_match, sh_acc = _shared_witness_totals(
        witness_key, frozen_train_map, shared_code_weights
    )
    return HistoricalKeyGrade(
        gradable_types=gradable,
        matched_types=matched_raw,
        matched_types_orth=matched_orth,
        type_accuracy=matched_raw / float(gradable) if gradable > 0 else None,
        type_accuracy_orth=matched_orth / float(gradable) if gradable > 0 else None,
        gradable_tokens=grad_toks,
        matched_tokens_orth=match_toks,
        token_weighted_accuracy_orth=match_toks / float(grad_toks) if grad_toks > 0 else None,
        witness_null_types=null_total,
        matched_null_types=null_matched,
        representable_types=rep_both,
        representable_reading_types=rep_units,
        admitted_code_types=adm_codes,
        false_positive_null_types=fp_nulls,
        predicted_null_types_total=pred_nulls_total,
        null_group_grades=group_grades,
        shared_gradable_tokens=sh_grad,
        shared_matched_tokens_orth=sh_match,
        shared_weighted_accuracy_orth=sh_acc,
    )


def _group_pred_paths(
    pred_paths: Sequence[Sequence[tuple[str, str]]],
    passage_groups: Sequence[Sequence[int]] | None,
) -> list[list[tuple[str, str]]]:
    if passage_groups is None:
        return [list(p) for p in pred_paths]
    seen: list[int] = [idx for grp in passage_groups for idx in grp]
    if seen != list(range(len(pred_paths))):
        raise ValueError(
            "witness_plain_passage_groups must partition pred_paths indices 0..N-1 in order"
        )
    return [[pair for idx in grp for pair in pred_paths[idx]] for grp in passage_groups]


def _grade_witness_cer_passages_counts(
    witness_plain_passages: Sequence[str],
    pred_paths: Sequence[Sequence[tuple[str, str]]],
    *,
    passage_groups: Sequence[Sequence[int]] | None = None,
) -> tuple[
    float | None,
    float | None,
    int | None,
    int | None,
    int | None,
    tuple[WitnessLeafCerDetail, ...],
]:
    grouped_preds = _group_pred_paths(pred_paths, passage_groups)
    if len(witness_plain_passages) != len(grouped_preds):
        raise ValueError(
            f"witness_plain_passages length {len(witness_plain_passages)} != "
            f"grouped pred_paths length {len(grouped_preds)}"
        )
    err_raw = 0
    err_orth = 0
    gold_chars = 0
    details: list[WitnessLeafCerDetail] = []
    for leaf_idx, (gold_p, pred_p) in enumerate(
        zip(witness_plain_passages, grouped_preds, strict=True)
    ):
        raw_pred = "".join(r.replace("?", UNREAD_SENTINEL) for _, r in pred_p)
        gold_raw = _fold_latin_letters(gold_p)
        gold_orth = _orth_normalize(gold_p)
        pred_orth = _orth_normalize(raw_pred)
        gold_chars += len(gold_raw)
        d_raw = levenshtein_distance(gold_raw, raw_pred)
        d_orth = (
            d_raw
            if gold_orth == gold_raw and pred_orth == raw_pred
            else levenshtein_distance(gold_orth, pred_orth)
        )
        err_raw += d_raw
        err_orth += d_orth
        details.append(
            WitnessLeafCerDetail(
                leaf_index=leaf_idx,
                gold_chars=len(gold_raw),
                edit_errors=d_raw,
                edit_errors_orth=d_orth,
                pred_text="".join(r for _, r in pred_p),
            )
        )
    if gold_chars == 0:
        return None, None, None, None, None, ()
    denom = float(gold_chars)
    return err_raw / denom, err_orth / denom, err_raw, err_orth, gold_chars, tuple(details)


def _grade_witness_cer_counts(
    witness_plain: str | None,
    pred_paths: Sequence[Sequence[tuple[str, str]]],
    *,
    witness_plain_passages: Sequence[str] | None = None,
    passage_groups: Sequence[Sequence[int]] | None = None,
) -> tuple[
    float | None,
    float | None,
    int | None,
    int | None,
    int | None,
    tuple[WitnessLeafCerDetail, ...],
]:
    if witness_plain_passages is not None:
        return _grade_witness_cer_passages_counts(
            witness_plain_passages, pred_paths, passage_groups=passage_groups
        )
    if not witness_plain:
        return None, None, None, None, None, ()
    raw_pred = "".join(
        r.replace("?", UNREAD_SENTINEL) for path in pred_paths for _, r in path
    )
    gold_raw = _fold_latin_letters(witness_plain)
    gold_orth = _orth_normalize(witness_plain)
    pred_orth = _orth_normalize(raw_pred)
    gold_chars = len(gold_raw)
    if gold_chars == 0:
        return None, None, None, None, None, ()
    err_raw = levenshtein_distance(gold_raw, raw_pred)
    err_orth = levenshtein_distance(gold_orth, pred_orth)
    denom = float(gold_chars)
    return err_raw / denom, err_orth / denom, err_raw, err_orth, gold_chars, ()


def _grade_witness_cer(
    witness_plain: str | None,
    pred_paths: Sequence[Sequence[tuple[str, str]]],
    *,
    witness_plain_passages: Sequence[str] | None = None,
    passage_groups: Sequence[Sequence[int]] | None = None,
) -> tuple[float | None, float | None]:
    cer_raw, cer_orth, _, _, _, _ = _grade_witness_cer_counts(
        witness_plain,
        pred_paths,
        witness_plain_passages=witness_plain_passages,
        passage_groups=passage_groups,
    )
    return cer_raw, cer_orth


def _grade_witness_mean_agreement(
    witness_plain_passages: Sequence[str] | None,
    pred_paths: Sequence[Sequence[tuple[str, str]]],
    *,
    passage_groups: Sequence[Sequence[int]] | None = None,
) -> float | None:
    if witness_plain_passages is None:
        return None
    grouped_preds = _group_pred_paths(pred_paths, passage_groups)
    if len(witness_plain_passages) != len(grouped_preds):
        return None
    scores: list[float] = []
    for gold_p, pred_p in zip(witness_plain_passages, grouped_preds, strict=True):
        gold_orth = _orth_normalize(gold_p)
        if not gold_orth:
            continue
        raw_pred = "".join(r.replace("?", UNREAD_SENTINEL) for _, r in pred_p)
        pred_orth = _orth_normalize(raw_pred)
        cer_i = levenshtein_distance(gold_orth, pred_orth) / float(len(gold_orth))
        scores.append(max(0.0, 1.0 - cer_i))
    return sum(scores) / float(len(scores)) if scores else None


def _slice_hidden_path(
    path: Sequence[tuple[str, str]], glyph_slice: tuple[int, int]
) -> str:
    lo, hi = glyph_slice
    pos = 0
    parts: list[str] = []
    for code, reading in path:
        end = pos + len(code)
        if end > lo and pos < hi:
            parts.append(reading)
        pos = end
    return "".join(parts)


def _summarize_excerpt_split(splits: Sequence[LineSplit]) -> ExcerptSplit:
    uniq = set(splits)
    if uniq == {"train"}:
        return "train"
    if uniq == {"val"}:
        return "val"
    if uniq == {"eval_only"}:
        return "eval_only"
    return "mixed"


def _extract_one_excerpt(
    spec: ExcerptSpec, dataset: HistoricalDataset, sol: CipherSolution
) -> ExtractedExcerpt | None:
    if not spec.line_indices or any(i < 0 or i >= len(sol.paths) for i in spec.line_indices):
        return None
    raw_ct = tuple(dataset.eval_passages[i] for i in spec.line_indices)
    dec_lines = tuple("".join(r for _, r in sol.paths[i]) for i in spec.line_indices)
    dec_slice: str | None = None
    if len(spec.line_indices) == 1:
        p0 = sol.paths[spec.line_indices[0]]
        if spec.token_slice is not None:
            lo, hi = spec.token_slice
            dec_slice = "".join(r for _, r in p0[lo:hi])
        elif spec.glyph_slice is not None:
            dec_slice = _slice_hidden_path(p0, spec.glyph_slice)
    return ExtractedExcerpt(
        excerpt_id=spec.excerpt_id,
        coordinates=spec.coordinates,
        split=_summarize_excerpt_split(spec.line_splits),
        line_indices=spec.line_indices,
        line_labels=spec.line_labels,
        line_splits=spec.line_splits,
        raw_ciphertext=raw_ct,
        raw_decoded_lines=dec_lines,
        raw_decoded_joined="\n".join(dec_lines),
        raw_decoded_slice=dec_slice,
    )


def _extract_all_excerpts(
    dataset: HistoricalDataset, sol: CipherSolution
) -> tuple[ExtractedExcerpt, ...]:
    if dataset.excerpt_specs:
        found = [
            ex
            for spec in dataset.excerpt_specs
            if (ex := _extract_one_excerpt(spec, dataset, sol)) is not None
        ]
        return tuple(found)
    if dataset.excerpt_line_index is None or dataset.excerpt_token_slice is None:
        return ()
    idx = dataset.excerpt_line_index
    if idx < 0 or idx >= len(sol.paths):
        return ()
    sp: LineSplit = "train" if idx < len(dataset.train_passages) else "val"
    fallback = ExcerptSpec(
        excerpt_id=f"{dataset.name}_line_{idx}",
        coordinates=f"{dataset.name} line {idx}",
        line_indices=(idx,),
        line_labels=(str(idx),),
        line_splits=(sp,),
        token_slice=dataset.excerpt_token_slice,
    )
    ex = _extract_one_excerpt(fallback, dataset, sol)
    return () if ex is None else (ex,)


def _extract_excerpt(
    dataset: HistoricalDataset, sol: CipherSolution, excerpts: Sequence[ExtractedExcerpt]
) -> str | None:
    if excerpts:
        first = excerpts[0]
        if first.raw_decoded_slice is not None:
            return first.raw_decoded_slice
        return first.raw_decoded_joined
    if dataset.excerpt_line_index is None or dataset.excerpt_token_slice is None:
        return None
    if dataset.excerpt_line_index >= len(sol.paths):
        return None
    lo, hi = dataset.excerpt_token_slice
    return "".join(r for _, r in sol.paths[dataset.excerpt_line_index][lo:hi])


def grade_historical_start(
    dataset: HistoricalDataset,
    solution: CipherSolution,
    start_index: int,
    reference_words: Sequence[str],
    config: CipherConfig,
) -> HistoricalStartGrade:
    """Decode and grade one start from ``solution`` against ``dataset`` witnesses.

    Reuses ``solution.train_paths`` and ``solution.paths`` when ``start_index`` matches
    ``solution.best_start``, and performs zero Viterbi decodes when no witness is present.

    Examples:
        >>> callable(grade_historical_start)
        True
    """
    has_key = bool(dataset.witness_key)
    has_plain = bool(dataset.witness_plain_text) or dataset.witness_plain_passages is not None
    if not has_key and not has_plain:
        return HistoricalStartGrade(start_index, None, None, None, None, None)
    if start_index == solution.best_start:
        tr_paths = solution.train_paths
        ev_paths = solution.paths
    else:
        tr_paths = (
            decode_solution_start(
                solution, start_index, dataset.train_passages, reference_words, config
            )
            if has_key
            else ()
        )
        ev_paths = (
            decode_solution_start(
                solution, start_index, dataset.eval_passages, reference_words, config
            )
            if has_plain
            else ()
        )
    shared_w: Mapping[str, int] | None = None
    if has_key:
        if dataset.witness_shared_code_weights:
            shared_w = dataset.witness_shared_code_weights
        else:
            from .extra_inputs import compute_shared_witness_weights

            shared_w = compute_shared_witness_weights(dataset) or None
    kg = (
        _grade_witness_key(
            dataset.witness_key,
            freeze_training_code_map(tr_paths),
            tr_paths,
            admitted_codes=solution.codes,
            admitted_units=solution.units,
            null_groups=dataset.null_groups,
            shared_code_weights=shared_w,
        )
        if has_key
        else None
    )
    _, cer_orth = (
        _grade_witness_cer(
            dataset.witness_plain_text,
            ev_paths,
            witness_plain_passages=dataset.witness_plain_passages,
            passage_groups=dataset.witness_plain_passage_groups,
        )
        if has_plain
        else (None, None)
    )
    return HistoricalStartGrade(
        start_index=start_index,
        key_type_orth=None if kg is None else kg.type_accuracy_orth,
        key_tok_orth=None if kg is None else kg.token_weighted_accuracy_orth,
        witness_cer_orth=cer_orth,
        matched_types_orth=None if kg is None else kg.matched_types_orth,
        gradable_types=None if kg is None else kg.gradable_types,
        key_shared_tok_orth=None if kg is None else kg.shared_weighted_accuracy_orth,
    )


def _grade_secondary_cohorts(
    dataset: HistoricalDataset,
    fmap: Mapping[str, str],
    train_paths: Sequence[Sequence[tuple[str, str]]],
    *,
    admitted_codes: Sequence[str] | None,
    admitted_units: Sequence[str] | None,
    secondary_shared_weights: Mapping[str, Mapping[str, int]] | None,
) -> dict[str, HistoricalKeyGrade]:
    sec_grades: dict[str, HistoricalKeyGrade] = {}
    for cohort_name, sec_key in dataset.secondary_witness_keys.items():
        if not sec_key:
            continue
        if secondary_shared_weights is not None and cohort_name in secondary_shared_weights:
            sec_w: Mapping[str, int] = secondary_shared_weights[cohort_name]
        else:
            from .extra_inputs import compute_shared_witness_weights

            sec_w = compute_shared_witness_weights(replace(dataset, witness_key=sec_key))
        skg = _grade_witness_key(
            sec_key,
            fmap,
            train_paths,
            admitted_codes=admitted_codes,
            admitted_units=admitted_units,
            shared_code_weights=sec_w or None,
        )
        if skg is not None:
            sec_grades[cohort_name] = skg
    return sec_grades


def grade_historical_paths(
    dataset: HistoricalDataset,
    train_paths: Sequence[Sequence[tuple[str, str]]],
    eval_paths: Sequence[Sequence[tuple[str, str]]],
    *,
    val_paths: Sequence[Sequence[tuple[str, str]]] | None = None,
    frozen_train_map: Mapping[str, str] | None = None,
    admitted_codes: Sequence[str] | None = None,
    admitted_units: Sequence[str] | None = None,
    shared_code_weights: Mapping[str, int] | None = None,
    secondary_shared_weights: Mapping[str, Mapping[str, int]] | None = None,
) -> HistoricalPathGrade:
    """Grade arbitrary decoded historical paths through the shared witness key and CER grader.

    Examples:
        >>> callable(grade_historical_paths)
        True
    """
    fmap = freeze_training_code_map(train_paths) if frozen_train_map is None else frozen_train_map
    train_counts = _count_train_code_occurrences(train_paths)
    kgrade = _grade_witness_key(
        dataset.witness_key,
        fmap,
        train_paths,
        admitted_codes=admitted_codes,
        admitted_units=admitted_units,
        null_groups=dataset.null_groups,
        shared_code_weights=shared_code_weights,
    )
    sec_grades = _grade_secondary_cohorts(
        dataset,
        fmap,
        train_paths,
        admitted_codes=admitted_codes,
        admitted_units=admitted_units,
        secondary_shared_weights=secondary_shared_weights,
    )
    cer_raw, cer_orth, err_raw, err_orth, gold_chars, leaf_details = _grade_witness_cer_counts(
        dataset.witness_plain_text,
        eval_paths,
        witness_plain_passages=dataset.witness_plain_passages,
        passage_groups=dataset.witness_plain_passage_groups,
    )
    mean_agree = _grade_witness_mean_agreement(
        dataset.witness_plain_passages,
        eval_paths,
        passage_groups=dataset.witness_plain_passage_groups,
    )
    val_cer_orth: float | None = None
    if dataset.val_witness_plain_passages is not None and val_paths is not None:
        _, val_cer_orth = _grade_witness_cer(
            None,
            val_paths,
            witness_plain_passages=dataset.val_witness_plain_passages,
        )
    return HistoricalPathGrade(
        key_grade=kgrade,
        witness_cer=cer_raw,
        witness_cer_orth=cer_orth,
        witness_cer_edit_errors=err_raw,
        witness_cer_orth_edit_errors=err_orth,
        witness_cer_gold_chars=gold_chars,
        witness_mean_passage_agreement=mean_agree,
        val_witness_cer_orth=val_cer_orth,
        frozen_train_map=dict(fmap),
        train_code_counts=dict(train_counts),
        secondary_key_grades=sec_grades,
        witness_cer_leaf_details=leaf_details,
    )


def run_historical_benchmark(
    dataset: HistoricalDataset,
    reference_words: Sequence[str],
    config: CipherConfig,
    *,
    reference_label: str = "matched",
    num_shuffles: int = 0,
    shared_code_weights: Mapping[str, int] | None = None,
    secondary_shared_weights: Mapping[str, Mapping[str, int]] | None = None,
) -> HistoricalRunResult:
    """Run ``solve_cipher`` on a historical dataset and grade strictly post hoc.

    Examples:
        >>> callable(run_historical_benchmark)
        True
    """
    train_passages = dataset.train_passages
    if dataset.name == "pallotto_1628" and config.passage_chunk_len > 0:
        from .baselines import _chunk_train_passages  # pyright: ignore[reportPrivateUsage]

        train_passages = _chunk_train_passages(
            dataset.train_passages, dataset.boundaries, config.passage_chunk_len
        )
    max_len = max(
        (
            len(p.split()) if dataset.boundaries == "codes" else len(p)
            for p in (*train_passages, *dataset.val_passages, *dataset.eval_passages)
        ),
        default=1000,
    )
    cfg = replace(
        config,
        boundaries=dataset.boundaries,
        max_code_length=dataset.max_code_length,
        max_unit_length=dataset.max_unit_length,
        passage_chunk_len=max(config.passage_chunk_len, max_len + 16),
        code_oov_policy="reserved" if dataset.boundaries == "codes" else config.code_oov_policy,
    )
    sol = solve_cipher(
        train_passages,
        reference_words,
        val_ciphertext=dataset.val_passages,
        eval_ciphertext=dataset.eval_passages,
        config=cfg,
        decode_train=True,
    )
    pins = consensus_code_pins(sol, allow_null=cfg.allow_nulls)
    ne_pins = sum(1 for u in pins.values() if u != "")
    em_pins = len(pins) - ne_pins
    pgrade = grade_historical_paths(
        dataset,
        sol.train_paths,
        sol.paths,
        val_paths=sol.val_paths,
        admitted_codes=sol.codes,
        admitted_units=sol.units,
        shared_code_weights=shared_code_weights,
        secondary_shared_weights=secondary_shared_weights,
    )
    shuf: ShuffleControlReport | None = None
    if num_shuffles > 0:
        shuf = run_shuffle_controls(
            dataset.train_passages,
            reference_words,
            real_solution=sol,
            num_shuffles=num_shuffles,
            val_ciphertext=dataset.val_passages,
            config=cfg,
        )
    excerpts = _extract_all_excerpts(dataset, sol)
    from .baselines import lattice_has_variable_counts

    mdl_used = (
        cfg.mean_length_policy == "mdl"
        and cfg.regularization == "pr1"
        and cfg.boundaries in ("hidden", "words")
        and cfg.max_code_length > 1
        and lattice_has_variable_counts(
            dataset.train_passages,
            sol.codes,
            max_code_length=cfg.max_code_length,
            boundaries=cfg.boundaries,
        )
    )
    return HistoricalRunResult(
        dataset_name=dataset.name,
        grade=dataset.grade,
        reference_label=reference_label,
        val_score=sol.val_score,
        val_scorable=sol.val_scorable,
        train_objective=sol.train_objective,
        learned_null_fraction=sol.null_fraction,
        mean_length=sol.mean_length,
        wall_seconds=sol.wall_seconds,
        fit_wall_seconds=sol.fit_wall_seconds,
        train_vocab_size=len(sol.codes),
        val_oov_tokens=sol.val_oov_tokens,
        eval_oov_tokens=sol.eval_oov_tokens,
        consensus_nonempty=ne_pins,
        consensus_empty=em_pins,
        key_grade=pgrade.key_grade,
        witness_cer=pgrade.witness_cer,
        witness_cer_orth=pgrade.witness_cer_orth,
        excerpt_raw_output=_extract_excerpt(dataset, sol, excerpts),
        shuffle_report=shuf,
        solution=sol,
        witness_mean_passage_agreement=pgrade.witness_mean_passage_agreement,
        val_witness_cer_orth=pgrade.val_witness_cer_orth,
        excerpts=excerpts,
        effective_max_code_length=cfg.max_code_length,
        effective_max_unit_length=cfg.max_unit_length,
        effective_config=cfg,
        witness_cer_edit_errors=pgrade.witness_cer_edit_errors,
        witness_cer_orth_edit_errors=pgrade.witness_cer_orth_edit_errors,
        witness_cer_gold_chars=pgrade.witness_cer_gold_chars,
        mdl_active=mdl_used,
        frozen_train_map=pgrade.frozen_train_map,
        train_code_counts=pgrade.train_code_counts,
        secondary_key_grades=pgrade.secondary_key_grades,
        witness_cer_leaf_details=pgrade.witness_cer_leaf_details,
    )


def run_language_mismatch_control(
    dataset: HistoricalDataset,
    references: Mapping[str, Sequence[str]],
    config: CipherConfig,
) -> tuple[HistoricalRunResult, ...]:
    """Run Negative Control #2 across size-matched candidate-language / dialect references.

    Examples:
        >>> callable(run_language_mismatch_control)
        True
    """
    return tuple(
        run_historical_benchmark(dataset, words, config, reference_label=label)
        for label, words in references.items()
    )


def run_low_reference_control(
    dataset: HistoricalDataset,
    reference_words: Sequence[str],
    word_budgets: Sequence[int],
    config: CipherConfig,
) -> tuple[HistoricalRunResult, ...]:
    """Run Negative Control #3 by shrinking nested reference prefixes (e.g. 100k -> 1k words).

    Examples:
        >>> callable(run_low_reference_control)
        True
    """
    results: list[HistoricalRunResult] = []
    for budget in word_budgets:
        if budget < 1 or budget > len(reference_words):
            raise ValueError(
                f"Reference word budget {budget} outside 1..{len(reference_words)}"
            )
        results.append(
            run_historical_benchmark(
                dataset,
                reference_words[:budget],
                config,
                reference_label=f"ref_{budget}_words",
            )
        )
    return tuple(results)
