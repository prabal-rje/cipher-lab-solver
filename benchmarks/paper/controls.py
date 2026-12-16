"""Real-corpus Grade-A artificial control builders with strict work/author disjointness.

Constructs the three consensus Grade-A controls agreed for Section 5:
1. Continuous unspaced 1-4 <-> 1-4 controls on disjoint Lampeter English works (0% & 15% nulls).
2. High-homophony given-code GerManC controls on disjoint GerManC German works.
3. Unspaced 6-table Naibbe Pliny control paired with Caesar Latin Library reference text.

File map:
- Constants & records: ``WorkRecord``, ``SplitManifest``, ``ControlDataset``.
- Historical corpus loaders: Lampeter English, GerManC German, and Caesar Latin Library.
- Writers & builders: ``build_planted_lampeter_control``, ``build_germanc_homophonic_control``,
  ``load_naibbe_pliny_control``.
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
import zipfile
from collections import Counter
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import Final, TypeGuard

import numpy as np
from attrs import define
from numpy.typing import NDArray

from cipher_methods.fast_gpu.ngram import BoundaryMode
from cipher_methods.fast_gpu.sdk import build_unit_inventory, segment_reference

from .data_paths import (
    resolve_germanc_dir,
    resolve_lampeter_dir,
    resolve_latin_zip,
    resolve_naibbe_dir,
)
from .metrics import OccurrenceSpan

# === Naibbe table reader ===

type LetterTables = dict[str, dict[str, str]]


class _TablePart(Enum):
    SINGLE = "unigram"
    PREFIX = "prefix"
    SUFFIX = "suffix"


@define(frozen=True, slots=True)
class Tables:
    """The alphabet, deck multiplicities and three sets of letter tables.

    Args:
        alphabet: Plaintext letters in the supplied table order.
        deck_52: Number of cards assigned to each named table.
        unigram: Whole-word glyph strings indexed by table and plaintext letter.
        prefix: Initial glyph strings indexed by table and plaintext letter.
        suffix: Final glyph strings indexed by table and plaintext letter.

    Examples:
        >>> tables = Tables(["a"], {"one": 52}, {"one": {"a": "xy"}}, {}, {})
        >>> tables.unigram["one"]["a"], sum(tables.deck_52.values())
        ('xy', 52)
    """

    alphabet: list[str]
    deck_52: dict[str, int]
    unigram: LetterTables
    prefix: LetterTables
    suffix: LetterTables


def _is_mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    return isinstance(value, Mapping)


def _is_list(value: object) -> TypeGuard[list[object]]:
    return isinstance(value, list)


def _alphabet(value: object) -> list[str]:
    if not _is_list(value):
        raise ValueError("Expected an alphabet list")
    letters: list[str] = []
    for letter in value:
        if not isinstance(letter, str):
            raise ValueError("Expected alphabet strings")
        letters.append(letter)
    return letters


def _deck(value: object) -> dict[str, int]:
    if not _is_mapping(value):
        raise ValueError("Expected deck multiplicities")
    deck: dict[str, int] = {}
    for table, count in value.items():
        if not isinstance(table, str) or not isinstance(count, int):
            raise ValueError("Expected table names and integer multiplicities")
        deck[table] = count
    return deck


def _letter_table(value: object) -> dict[str, str]:
    if not _is_mapping(value):
        raise ValueError("Expected a letter-to-glyph table")
    table: dict[str, str] = {}
    for letter, glyphs in value.items():
        if not isinstance(letter, str) or not isinstance(glyphs, str):
            raise ValueError("Expected letters and glyph strings")
        table[letter] = glyphs
    return table


def _letter_tables(value: object) -> LetterTables:
    if not _is_mapping(value):
        raise ValueError("Expected named letter tables")
    tables: LetterTables = {}
    for name, raw in value.items():
        if not isinstance(name, str):
            raise ValueError("Expected a table name")
        tables[name] = _letter_table(raw)
    return tables


def read_tables(path: Path) -> Tables:
    """Read a caller-supplied Naibbe table file (`.csv` or `.json`), preserving order.

    Args:
        path: Published CSV or its local JSON transcription.

    Returns:
        Typed alphabet, deck multiplicities and letter-table mappings.

    Raises:
        ValueError: A table part or JSON field has an invalid type.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as folder:
        ...     p = Path(folder) / "tables.json"
        ...     _ = p.write_text(
        ...         json.dumps(
        ...             {
        ...                 "alphabet": ["a"],
        ...                 "deck_52": {"one": 52},
        ...                 "unigram": {},
        ...                 "prefix": {},
        ...                 "suffix": {},
        ...             }
        ...         )
        ...     )
        ...     read_tables(p).alphabet
        ['a']
    """
    if path.suffix.lower() == ".csv":
        rows: dict[_TablePart, LetterTables] = {part: {} for part in _TablePart}
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                state, table, letter = row["code"].split("_")
                rows[_TablePart(state)].setdefault(table, {})[letter] = row["glyphs"]
        deck: dict[str, int] = dict(
            zip(
                ("alpha", "beta1", "beta2", "beta3", "gamma1", "gamma2"),
                (20, 8, 8, 8, 4, 4),
                strict=True,
            )
        )
        return Tables(
            list(rows[_TablePart.SINGLE]["alpha"]),
            deck,
            rows[_TablePart.SINGLE],
            rows[_TablePart.PREFIX],
            rows[_TablePart.SUFFIX],
        )
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not _is_mapping(data):
        raise ValueError("Expected a Naibbe table record")
    return Tables(
        _alphabet(data["alphabet"]),
        _deck(data["deck_52"]),
        _letter_tables(data["unigram"]),
        _letter_tables(data["prefix"]),
        _letter_tables(data["suffix"]),
    )


# === Constants and typed records ===

DEFAULT_LAMPETER_DIR: Final[Path] = resolve_lampeter_dir()
DEFAULT_GERMANC_DIR: Final[Path] = resolve_germanc_dir()
DEFAULT_LATIN_ZIP: Final[Path] = resolve_latin_zip()
DEFAULT_NAIBBE_DIR: Final[Path] = resolve_naibbe_dir()

CAESAR_ALLOWLIST: Final[tuple[str, ...]] = (
    "lat_text_latin_library-master/caesar/gall1.txt",
    "lat_text_latin_library-master/caesar/gall2.txt",
    "lat_text_latin_library-master/caesar/gall3.txt",
    "lat_text_latin_library-master/caesar/gall4.txt",
    "lat_text_latin_library-master/caesar/gall5.txt",
    "lat_text_latin_library-master/caesar/gall6.txt",
    "lat_text_latin_library-master/caesar/gall7.txt",
    "lat_text_latin_library-master/caesar/bc1.txt",
    "lat_text_latin_library-master/caesar/bc2.txt",
    "lat_text_latin_library-master/caesar/bc3.txt",
)

NAIBBE_SPLITS: Final[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = (
    (0, 30_006),
    (30_006, 35_002),
    (35_002, 40_002),
)

_PLANTED_ALPHABET: Final[str] = "0123456789abcdefghijklmnopqrstuv"
_LAMPETER_GENERATOR_MAX_UNIT_LEN: Final[int] = 4
_LAMPETER_GENERATOR_PLAIN_PER_LEN: Final[int] = 2
_ASCII_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[a-z]+")
_GERMAN_SUBS: Final[tuple[tuple[str, str], ...]] = (
    ("a\u0364", "ae"),
    ("o\u0364", "oe"),
    ("u\u0364", "ue"),
    ("ä", "ae"),
    ("ö", "oe"),
    ("ü", "ue"),
    ("ß", "ss"),
    ("\u017f", "s"),
    ("ů", "u"),
)
_ANON_AUTHORS: Final[frozenset[str]] = frozenset({"", "unknown", "anon", "anon.", "anonymous"})


@define(frozen=True, slots=True)
class WorkRecord:
    """One normalized historical work with author-group metadata for disjoint splitting."""

    work_id: str
    author_group: str
    title: str
    words: tuple[str, ...]


@define(frozen=True, slots=True)
class SplitManifest:
    """Explicit record of work IDs assigned to each disjoint partition."""

    reference_works: tuple[str, ...]
    dev_works: tuple[str, ...]
    train_works: tuple[str, ...]
    val_works: tuple[str, ...]
    test_works: tuple[str, ...]


@define(frozen=True, slots=True)
class ControlDataset:
    """Self-contained Grade-A control with separate public inputs and grading truth."""

    name: str
    language: str
    boundaries: BoundaryMode
    max_code_length: int
    max_unit_length: int
    reference_words: tuple[str, ...]
    train_passages: tuple[str, ...]
    val_passages: tuple[str, ...]
    test_passages: tuple[str, ...]
    train_gold: tuple[OccurrenceSpan, ...]
    val_gold: tuple[OccurrenceSpan, ...]
    test_gold: tuple[OccurrenceSpan, ...]
    train_doc_lengths: Mapping[int, int]
    val_doc_lengths: Mapping[int, int]
    test_doc_lengths: Mapping[int, int]
    true_null_rate: float
    true_code_weights: Mapping[str, Mapping[str, float]]
    split_manifest: SplitManifest
    realized_stats: Mapping[str, float | int | str]


# === Historical corpus normalization and disjoint work splitting ===


def _normalize_text(raw: str, *, language: str) -> tuple[str, ...]:
    lowered = unicodedata.normalize("NFC", raw).lower()
    if language == "de":
        for old, new in _GERMAN_SUBS:
            lowered = lowered.replace(old, new)
    elif language == "la":
        lowered = lowered.replace("j", "i").replace("k", "c").replace("w", "uu")
    return tuple(_ASCII_WORD_RE.findall(lowered))


def _parse_histcorp_work(path: Path, *, language: str) -> WorkRecord:
    author = ""
    title = ""
    body_lines: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("# "):
            if line.startswith("# author:"):
                author = line.split(":", 1)[1].strip()
            elif line.startswith("# title:"):
                title = line.split(":", 1)[1].strip()
        else:
            body_lines.append(line)
    norm_author = author.strip().lower()
    author_group = f"work:{path.stem}" if norm_author in _ANON_AUTHORS else f"author:{norm_author}"
    words = _normalize_text(" ".join(body_lines), language=language)
    return WorkRecord(work_id=path.stem, author_group=author_group, title=title, words=words)


def load_histcorp_works(directory: Path, *, language: str) -> tuple[WorkRecord, ...]:
    """Load and normalize all ``*.txt`` historical works from a histcorp directory.

    Examples:
        >>> callable(load_histcorp_works)
        True
    """
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt works found under {directory}")
    return tuple(_parse_histcorp_work(p, language=language) for p in files)


def _assign_disjoint_pools(
    works: Sequence[WorkRecord],
    *,
    seed: int,
    counts: tuple[int, int, int, int],
) -> tuple[
    tuple[WorkRecord, ...],
    tuple[WorkRecord, ...],
    tuple[WorkRecord, ...],
    tuple[WorkRecord, ...],
    tuple[WorkRecord, ...],
]:
    """Partition works by author group into disjoint (dev, train, val, test, reference)."""
    n_dev, n_train, n_val, n_test = counts
    by_group: dict[str, list[WorkRecord]] = {}
    for w in works:
        by_group.setdefault(w.author_group, []).append(w)
    group_keys = sorted(by_group)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(group_keys)).tolist()

    buckets: list[list[WorkRecord]] = [[], [], [], [], []]
    targets = (n_dev, n_train, n_val, n_test)
    for g_idx in order:
        grp = by_group[group_keys[g_idx]]
        placed = False
        for bi, target in enumerate(targets):
            if len(buckets[bi]) < target:
                buckets[bi].extend(grp)
                placed = True
                break
        if not placed:
            buckets[4].extend(grp)

    seen_ids: set[str] = set()
    seen_groups: set[str] = set()
    for b in buckets:
        b_ids = {w.work_id for w in b}
        b_groups = {w.author_group for w in b}
        assert not (seen_ids & b_ids), "Work overlap detected across splits"
        assert not (seen_groups & b_groups), "Author-group overlap detected across splits"
        seen_ids |= b_ids
        seen_groups |= b_groups
    return (
        tuple(buckets[0]),
        tuple(buckets[1]),
        tuple(buckets[2]),
        tuple(buckets[3]),
        tuple(buckets[4]),
    )


def _pool_words(works: Sequence[WorkRecord]) -> tuple[str, ...]:
    return tuple(w for rec in works for w in rec.words)


# === Planted 1-4 <-> 1-4 continuous unspaced Lampeter control ===


def _draw_unique_code(
    width: int,
    used: set[str],
    rng: np.random.Generator,
) -> str:
    n_alpha = len(_PLANTED_ALPHABET)
    for _ in range(10_000):
        idx = rng.integers(0, n_alpha, size=width)
        code = "".join(_PLANTED_ALPHABET[int(i)] for i in idx)
        if code not in used:
            used.add(code)
            return code
    raise RuntimeError(f"Failed to sample unique code of width {width}")


def _build_planted_codebook(
    units: Sequence[str],
    *,
    rng: np.random.Generator,
) -> tuple[dict[str, tuple[str, str]], tuple[str, str]]:
    """Assign each unit two equiprobable codes of widths {1,4} or {2,3}, plus two null codes."""
    used: set[str] = set()
    # Balance {1,4} vs {2,3} width pairs across plaintext units deterministically.
    pair_modes = [(1, 4) if i % 2 == 0 else (2, 3) for i in range(len(units))]
    perm = [int(i) for i in rng.permutation(len(units))]
    codebook: dict[str, tuple[str, str]] = {}
    for rank, u_idx in enumerate(perm):
        w1, w2 = pair_modes[rank]
        c1 = _draw_unique_code(w1, used, rng)
        c2 = _draw_unique_code(w2, used, rng)
        codebook[units[u_idx]] = (c1, c2)
    null_codes = (_draw_unique_code(2, used, rng), _draw_unique_code(3, used, rng))
    return codebook, null_codes


def _take_unit_events(
    words: Sequence[str],
    units: tuple[str, ...],
    max_unit_length: int,
    n_events: int,
) -> tuple[str, ...]:
    seqs = segment_reference(words, units, max_unit_length)
    flat = [u for seq in seqs for u in seq]
    if len(flat) < n_events:
        raise ValueError(f"Need {n_events} plaintext events, pool only has {len(flat)}")
    return tuple(flat[:n_events])


def _render_planted_stream(
    events: Sequence[str],
    codebook: Mapping[str, tuple[str, str]],
    null_codes: tuple[str, str],
    *,
    null_rate: float,
    hom_rng: np.random.Generator,
    null_rng: np.random.Generator,
    doc_id: int = 0,
) -> tuple[str, tuple[OccurrenceSpan, ...]]:
    """Encode nonempty events and interleave exact null count using independent RNG streams."""
    n_real = len(events)
    n_null = 0 if null_rate <= 0.0 else round(n_real * null_rate / (1.0 - null_rate))
    # Independent null_rng guarantees identical nonempty homophones across paired null rates.
    null_at: Counter[int] = Counter(
        int(i) for i in null_rng.integers(0, n_real + 1, size=n_null).tolist()
    )
    chunks: list[str] = []
    spans: list[OccurrenceSpan] = []
    pos = 0
    for idx in range(n_real + 1):
        for _ in range(null_at.get(idx, 0)):
            nc = null_codes[int(null_rng.integers(0, len(null_codes)))]
            chunks.append(nc)
            spans.append(OccurrenceSpan(doc_id, pos, pos + len(nc), nc, ""))
            pos += len(nc)
        if idx < n_real:
            unit = events[idx]
            opts = codebook[unit]
            code = opts[int(hom_rng.integers(0, len(opts)))]
            chunks.append(code)
            spans.append(OccurrenceSpan(doc_id, pos, pos + len(code), code, unit))
            pos += len(code)
    return "".join(chunks), tuple(spans)


def _realized_planted_stats(
    train_gold: Sequence[OccurrenceSpan],
    val_gold: Sequence[OccurrenceSpan],
    test_gold: Sequence[OccurrenceSpan],
) -> dict[str, float | int | str]:
    all_sp = (*train_gold, *val_gold, *test_gold)
    c_widths = Counter(len(s.code) for s in all_sp)
    p_widths = Counter(len(s.reading) for s in all_sp)
    tr_glyphs = sum(len(s.code) for s in train_gold)
    va_glyphs = sum(len(s.code) for s in val_gold)
    te_glyphs = sum(len(s.code) for s in test_gold)
    return {
        "train_events": len(train_gold),
        "val_events": len(val_gold),
        "test_events": len(test_gold),
        "train_glyphs": tr_glyphs,
        "val_glyphs": va_glyphs,
        "test_glyphs": te_glyphs,
        "train_true_mean_length": round(tr_glyphs / float(max(1, len(train_gold))), 4),
        "test_true_mean_length": round(te_glyphs / float(max(1, len(test_gold))), 4),
        "train_distinct_gold_codes": len({s.code for s in train_gold}),
        "test_distinct_gold_codes": len({s.code for s in test_gold}),
        "cipher_width_hist": json.dumps(dict(sorted(c_widths.items()))),
        "plain_width_hist": json.dumps(dict(sorted(p_widths.items()))),
    }


def build_planted_lampeter_control(
    *,
    key_seed: int,
    null_rate: float = 0.0,
    split_seed: int = 20261206,
    event_counts: tuple[int, int, int] = (1700, 425, 850),
    lampeter_dir: Path | None = None,
    use_dev_pool: bool = False,
    generator_units: Sequence[str] | None = None,
) -> ControlDataset:
    """Build one continuous unspaced 1-4 <-> 1-4 Lampeter English control.

    Pairing ``null_rate=0.0`` and ``null_rate=0.15`` with the same ``key_seed`` and ``split_seed``
    preserves the exact underlying plaintext passages, codebook, and non-null realizations.
    The generator inventory is frozen at ``(max_unit_length=4, plain_units_per_length=2)`` unless
    explicitly overridden via ``generator_units``, keeping the test problem invariant to learner
    inventory experiments.

    Args:
        key_seed: Deterministic seed controlling codebook and homophone draws.
        null_rate: Target fraction of null events among all events (e.g. ``0.0`` or ``0.15``).
        split_seed: Deterministic seed controlling disjoint author-group partitioning.
        event_counts: Nonempty event counts ``(train, val, test)``.
        lampeter_dir: Path to Lampeter ``txt/`` works (defaults via ``CIPHER_LAB_DATA_DIR``).
        use_dev_pool: If True, draw cipher passages from the reserved dev works (for tuning).
        generator_units: Optional explicit generator reading inventory overriding the frozen
            ``(4, 2)`` reference inventory.

    Returns:
        ``ControlDataset`` with strictly disjoint LM reference and train/val/test splits.

    Examples:
        >>> callable(build_planted_lampeter_control)
        True
    """
    if not (0.0 <= null_rate < 0.5):
        raise ValueError(f"null_rate must lie in [0.0, 0.5), got {null_rate!r}")
    resolved_lampeter = resolve_lampeter_dir() if lampeter_dir is None else lampeter_dir
    works = load_histcorp_works(resolved_lampeter, language="en")
    dev_w, tr_w, va_w, te_w, ref_w = _assign_disjoint_pools(
        works, seed=split_seed, counts=(6, 4, 2, 3)
    )
    ref_words = _pool_words(ref_w)
    units = (
        build_unit_inventory(
            ref_words,
            max_unit_length=_LAMPETER_GENERATOR_MAX_UNIT_LEN,
            plain_units_per_length=_LAMPETER_GENERATOR_PLAIN_PER_LEN,
            plain_units_by_length=None,
        )
        if generator_units is None
        else tuple(generator_units)
    )

    key_rng = np.random.default_rng(key_seed)
    codebook, null_codes = _build_planted_codebook(units, rng=key_rng)

    if use_dev_pool:
        src_tr, src_va, src_te = dev_w[:2], dev_w[2:4], dev_w[4:]
    else:
        src_tr, src_va, src_te = tr_w, va_w, te_w

    n_tr, n_va, n_te = event_counts
    tr_ev = _take_unit_events(_pool_words(src_tr), units, 4, n_tr)
    va_ev = _take_unit_events(_pool_words(src_va), units, 4, n_va)
    te_ev = _take_unit_events(_pool_words(src_te), units, 4, n_te)

    # Independent homophone and null RNG streams guarantee identical nonempty codes across nulls.
    tr_ct, tr_gold = _render_planted_stream(
        tr_ev,
        codebook,
        null_codes,
        null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 101),
        null_rng=np.random.default_rng(key_seed + 1101),
    )
    va_ct, va_gold = _render_planted_stream(
        va_ev,
        codebook,
        null_codes,
        null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 202),
        null_rng=np.random.default_rng(key_seed + 1202),
    )
    te_ct, te_gold = _render_planted_stream(
        te_ev,
        codebook,
        null_codes,
        null_rate=null_rate,
        hom_rng=np.random.default_rng(key_seed + 303),
        null_rng=np.random.default_rng(key_seed + 1303),
    )

    weights: dict[str, dict[str, float]] = {
        u: {c1: 0.5, c2: 0.5} for u, (c1, c2) in codebook.items()
    }
    if null_rate > 0.0:
        weights[""] = {null_codes[0]: 0.5, null_codes[1]: 0.5}

    manifest = SplitManifest(
        reference_works=tuple(w.work_id for w in ref_w),
        dev_works=tuple(w.work_id for w in dev_w),
        train_works=tuple(w.work_id for w in src_tr),
        val_works=tuple(w.work_id for w in src_va),
        test_works=tuple(w.work_id for w in src_te),
    )
    tag = "dev" if use_dev_pool else "test"
    return ControlDataset(
        name=f"lampeter_1to4_{tag}_k{key_seed}_null{round(null_rate * 100)}",
        language="en",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        reference_words=ref_words,
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(te_ct)},
        true_null_rate=float(null_rate),
        true_code_weights=weights,
        split_manifest=manifest,
        realized_stats=_realized_planted_stats(tr_gold, va_gold, te_gold),
    )


# === GerManC high-homophony German control ===


def _allocate_homophones(
    letter_counts: Counter[str], total_codes: int
) -> dict[str, int]:
    letters = sorted(letter_counts)
    if total_codes < len(letters):
        raise ValueError(f"total_codes={total_codes} < alphabet size {len(letters)}")
    extra = total_codes - len(letters)
    total_freq = float(sum(letter_counts.values()))
    raw = {ch: extra * letter_counts[ch] / total_freq for ch in letters}
    alloc = {ch: 1 + int(raw[ch]) for ch in letters}
    rem = total_codes - sum(alloc.values())
    by_frac = sorted(letters, key=lambda ch: (-(raw[ch] - int(raw[ch])), ch))
    for ch in by_frac[:rem]:
        alloc[ch] += 1
    return alloc


def _render_germanc_stream(
    letters: Sequence[str],
    codebook: Mapping[str, tuple[str, ...]],
    rng: np.random.Generator,
    doc_id: int = 0,
) -> tuple[str, tuple[OccurrenceSpan, ...]]:
    tokens: list[str] = []
    spans: list[OccurrenceSpan] = []
    pos = 0
    for ch in letters:
        opts = codebook[ch]
        code = opts[int(rng.integers(0, len(opts)))]
        tokens.append(code)
        spans.append(OccurrenceSpan(doc_id, pos, pos + len(code), code, ch))
        pos += len(code)
    return " ".join(tokens), tuple(spans)


def build_germanc_homophonic_control(
    *,
    key_seed: int,
    split_seed: int = 20261206,
    event_counts: tuple[int, int, int] = (790, 200, 400),
    total_codes: int = 122,
    germanc_dir: Path | None = None,
) -> ControlDataset:
    """Build a given-code, high-homophony German control from disjoint GerManC works.

    Examples:
        >>> callable(build_germanc_homophonic_control)
        True
    """
    resolved_germanc = resolve_germanc_dir() if germanc_dir is None else germanc_dir
    works = load_histcorp_works(resolved_germanc, language="de")
    dev_w, tr_w, va_w, te_w, ref_w = _assign_disjoint_pools(
        works, seed=split_seed, counts=(6, 4, 2, 3)
    )
    ref_words = _pool_words(ref_w)
    letter_counts = Counter(ch for w in ref_words for ch in w)
    alloc = _allocate_homophones(letter_counts, total_codes)

    rng = np.random.default_rng(key_seed)
    code_labels = [f"{i:03d}" for i in range(1, total_codes + 1)]
    perm = [int(i) for i in rng.permutation(total_codes)]
    codebook: dict[str, tuple[str, ...]] = {}
    cursor = 0
    for ch in sorted(alloc):
        k = alloc[ch]
        codebook[ch] = tuple(code_labels[perm[cursor + j]] for j in range(k))
        cursor += k

    n_tr, n_va, n_te = event_counts
    tr_ch = list("".join(_pool_words(tr_w)))[:n_tr]
    va_ch = list("".join(_pool_words(va_w)))[:n_va]
    te_ch = list("".join(_pool_words(te_w)))[:n_te]

    tr_ct, tr_gold = _render_germanc_stream(
        tr_ch, codebook, np.random.default_rng(key_seed + 101)
    )
    va_ct, va_gold = _render_germanc_stream(
        va_ch, codebook, np.random.default_rng(key_seed + 202)
    )
    te_ct, te_gold = _render_germanc_stream(
        te_ch, codebook, np.random.default_rng(key_seed + 303)
    )

    weights = {
        ch: {c: 1.0 / float(len(opts)) for c in opts} for ch, opts in codebook.items()
    }
    stats = {
        "planted_code_types": total_codes,
        "observed_train_code_types": len({s.code for s in tr_gold}),
        "observed_test_code_types": len({s.code for s in te_gold}),
        "train_events": len(tr_gold),
        "val_events": len(va_gold),
        "test_events": len(te_gold),
    }
    manifest = SplitManifest(
        reference_works=tuple(w.work_id for w in ref_w),
        dev_works=tuple(w.work_id for w in dev_w),
        train_works=tuple(w.work_id for w in tr_w),
        val_works=tuple(w.work_id for w in va_w),
        test_works=tuple(w.work_id for w in te_w),
    )
    return ControlDataset(
        name=f"germanc_homophonic_k{key_seed}_v{total_codes}",
        language="de",
        boundaries="codes",
        max_code_length=3,
        max_unit_length=1,
        reference_words=ref_words,
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: sum(len(s.code) for s in tr_gold)},
        val_doc_lengths={0: sum(len(s.code) for s in va_gold)},
        test_doc_lengths={0: sum(len(s.code) for s in te_gold)},
        true_null_rate=0.0,
        true_code_weights=weights,
        split_manifest=manifest,
        realized_stats=stats,
    )


# === Unspaced 6-table Naibbe Pliny control ===


def _load_caesar_reference(latin_zip: Path) -> tuple[str, ...]:
    words: list[str] = []
    with zipfile.ZipFile(latin_zip) as zf:
        for member in CAESAR_ALLOWLIST:
            raw = zf.read(member).decode("utf-8", errors="replace")
            words.extend(_normalize_text(raw, language="la"))
    return tuple(words)


def _align_naibbe_elementary(
    ct_lines: Sequence[str],
    pt_lines: Sequence[str],
    tables: Tables,
) -> tuple[str, list[OccurrenceSpan]]:
    prefixes: dict[str, list[str]] = {
        c: sorted({t[c] for t in tables.prefix.values()}, key=len, reverse=True)
        for c in tables.alphabet
    }
    suffixes: dict[str, set[str]] = {
        c: {t[c] for t in tables.suffix.values()} for c in tables.alphabet
    }

    chunks: list[str] = []
    spans: list[OccurrenceSpan] = []
    pos = 0
    for cl, pl in zip(ct_lines, pt_lines, strict=True):
        for word, chunk in zip(cl.split(), pl.split(), strict=True):
            chunks.append(word)
            if len(chunk) == 1:
                spans.append(OccurrenceSpan(0, pos, pos + len(word), word, chunk))
            elif len(chunk) == 2:
                hits = [
                    (pr, word[len(pr) :])
                    for pr in prefixes[chunk[0]]
                    if word.startswith(pr) and word[len(pr) :] in suffixes[chunk[1]]
                ]
                if len(hits) != 1:
                    raise ValueError(f"Expected unique split for {word!r}/{chunk!r}, got {hits}")
                pr, su = hits[0]
                spans.append(OccurrenceSpan(0, pos, pos + len(pr), pr, chunk[0]))
                spans.append(OccurrenceSpan(0, pos + len(pr), pos + len(word), su, chunk[1]))
            else:
                raise ValueError(f"Invalid Naibbe chunk length: {chunk!r}")
            pos += len(word)
    return "".join(chunks), spans


def _slice_spans(
    spans: Sequence[OccurrenceSpan], lo: int, hi: int
) -> tuple[OccurrenceSpan, ...]:
    out = [
        OccurrenceSpan(0, s.start - lo, s.end - lo, s.code, s.reading)
        for s in spans
        if s.start >= lo and s.end <= hi
    ]
    if not out or out[0].start != 0 or out[-1].end != hi - lo:
        raise ValueError(f"Split [{lo}, {hi}) does not land cleanly on elementary boundaries")
    return tuple(out)


def _resolve_naibbe_tables_path(naibbe_dir: Path, tables_path: Path | None) -> Path:
    if tables_path is not None:
        return tables_path
    json_path = naibbe_dir / "naibbe_tables.json"
    if json_path.is_file():
        return json_path
    return naibbe_dir / "naibbe_tables.csv"


def load_naibbe_pliny_control(
    *,
    naibbe_dir: Path | None = None,
    latin_zip: Path | None = None,
    tables_path: Path | None = None,
    splits: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] = NAIBBE_SPLITS,
) -> ControlDataset:
    """Load the unspaced 6-table Naibbe Pliny stress test with exact elementary letter spans.

    Examples:
        >>> callable(load_naibbe_pliny_control)
        True
    """
    resolved_naibbe = resolve_naibbe_dir() if naibbe_dir is None else naibbe_dir
    resolved_latin = resolve_latin_zip() if latin_zip is None else latin_zip
    ct_lines = (resolved_naibbe / "nathist_output_ciphertext.txt").read_text("utf-8").splitlines()
    pt_lines = (
        (resolved_naibbe / "nathist_pre_encryption_respaced_plaintext.txt")
        .read_text("utf-8")
        .splitlines()
    )
    tables = read_tables(_resolve_naibbe_tables_path(resolved_naibbe, tables_path))
    flat_ct, all_spans = _align_naibbe_elementary(ct_lines, pt_lines, tables)
    (tr_lo, tr_hi), (va_lo, va_hi), (te_lo, te_hi) = splits
    tr_gold = _slice_spans(all_spans, tr_lo, tr_hi)
    va_gold = _slice_spans(all_spans, va_lo, va_hi)
    te_gold = _slice_spans(all_spans, te_lo, te_hi)

    tr_ct, va_ct, te_ct = flat_ct[tr_lo:tr_hi], flat_ct[va_lo:va_hi], flat_ct[te_lo:te_hi]
    ref_words = _load_caesar_reference(resolved_latin)

    # Empirical projected emission weights P(code | letter) from training elementary events.
    u_counts: dict[str, Counter[str]] = {}
    for sp in tr_gold:
        u_counts.setdefault(sp.reading, Counter())[sp.code] += 1
    proj_weights = {
        u: {c: float(cnt) / float(sum(c_map.values())) for c, cnt in c_map.items()}
        for u, c_map in u_counts.items()
    }
    stats = {
        "train_glyphs": len(tr_ct),
        "val_glyphs": len(va_ct),
        "test_glyphs": len(te_ct),
        "train_elem_events": len(tr_gold),
        "val_elem_events": len(va_gold),
        "test_elem_events": len(te_gold),
        "train_true_mean_length": round(len(tr_ct) / float(len(tr_gold)), 4),
        "test_max_elem_width": max(s.end - s.start for s in te_gold),
        "caesar_ref_words": len(ref_words),
    }
    manifest = SplitManifest(
        reference_works=CAESAR_ALLOWLIST,
        dev_works=(),
        train_works=(f"nathist[{tr_lo}:{tr_hi})",),
        val_works=(f"nathist[{va_lo}:{va_hi})",),
        test_works=(f"nathist[{te_lo}:{te_hi})",),
    )
    return ControlDataset(
        name="naibbe_pliny_unspaced_6table",
        language="la",
        boundaries="hidden",
        max_code_length=8,
        max_unit_length=8,
        reference_words=ref_words,
        train_passages=(tr_ct,),
        val_passages=(va_ct,),
        test_passages=(te_ct,),
        train_gold=tr_gold,
        val_gold=va_gold,
        test_gold=te_gold,
        train_doc_lengths={0: len(tr_ct)},
        val_doc_lengths={0: len(va_ct)},
        test_doc_lengths={0: len(te_ct)},
        true_null_rate=0.0,
        true_code_weights=proj_weights,
        split_manifest=manifest,
        realized_stats=stats,
    )


def true_theta_matrix(
    dataset: ControlDataset,
    codes: Sequence[str],
    units: Sequence[str],
) -> tuple[NDArray[np.float64], float]:
    """Build exact column-normalized writer matrix ``theta*`` on ``(codes, units)``.

    Returns:
        Tuple ``(theta_su, representable_mass_fraction)`` where the second entry reports the
        mean fraction of each gold unit's writer emission mass represented in ``codes``.

    Examples:
        >>> callable(true_theta_matrix)
        True
    """
    code_ids = {c: i for i, c in enumerate(codes)}
    theta = np.zeros((len(codes), len(units)), dtype=np.float64)
    covered: list[float] = []
    for u_idx, unit in enumerate(units):
        dist = dataset.true_code_weights.get(unit)
        if not dist:
            continue
        mass = 0.0
        for code, prob in dist.items():
            cid = code_ids.get(code)
            if cid is not None:
                theta[cid, u_idx] = prob
                mass += prob
        covered.append(mass)
        if mass > 0.0:
            theta[:, u_idx] /= mass
    rep = 1.0 if not covered else float(sum(covered)) / float(len(covered))
    return theta, rep
