"""Gold token streams read from the published sources. Only the evaluator reads them.

File map:

- ``GoldToken``, ``Unit`` and ``Kind``: one gold element before placement.
- Readings: ``normalize`` and ``readings``.
- Ceva: a row parse of the page reading against the digit rows.
- Paired sections (Nunzio and Acciaiuoli), the Lasry keys and their corrected values.
- Farnese, Bagno, L'Abbé and Kauderbach.
- Zodiac, Borg and Copiale.

A builder returns the published key (code to accepted readings; an empty tuple marks a
null or a word space) and the gold tokens of the graded text, in loader order.
"""

from __future__ import annotations

import ast
import json
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Literal, TypeGuard

from attrs import evolve, frozen

from benchmarks.paper_suite.data.archives import decode_runs
from benchmarks.paper_suite.data.paths import DataRoots, read_target
from benchmarks.paper_suite.data.text import digit_runs, fold_latin_letters
from benchmarks.paper_suite.store import as_list, as_record, int_field, text_field

__all__ = [
    "GoldToken",
    "Key",
    "Kind",
    "Unit",
    "acciaiuoli_units",
    "bagno_units",
    "borg_tokens",
    "ceva_units",
    "copiale_tokens",
    "corrected",
    "farnese_units",
    "forced",
    "kauderbach_units",
    "labbe_codes",
    "lasry_key",
    "normalize",
    "nunzio_units",
    "readings",
    "zodiac_tokens",
]

type Kind = Literal["letter", "null", "break", "word", "punct", "unvalued"]
type Key = dict[str, tuple[str, ...]]


@frozen
class GoldToken:
    """One gold element: the glyphs the loader renders, the code and the reading."""

    glyphs: str
    code: str
    text: str
    kind: Kind


@frozen
class Unit:
    """Gold tokens of one row, section or record, and the loader runs it covers.

    ``segments`` holds every digit run of the unit; ``graded`` marks the runs that the
    loader keeps.
    """

    tokens: tuple[GoldToken, ...]
    segments: tuple[str, ...]
    graded: tuple[bool, ...]


_GERMAN = (
    ("aͤ", "ae"),
    ("oͤ", "oe"),
    ("uͤ", "ue"),
    ("ä", "ae"),
    ("ö", "oe"),
    ("ü", "ue"),
    ("ß", "ss"),
    ("\u017f", "s"),
    ("ů", "u"),
)


def normalize(text: str, language: str) -> str:
    """Fold a reading to graded letters: lowercase ``a``-``z``, ``v`` to ``u``, ``j`` to ``i``.

    German applies its letter map first. Spaces, ``_``, digits and punctuation drop.

    Example:
        >>> normalize("Città, V.S. 1632 _", "it"), normalize("Hände", "de")
        ('cittaus', 'haende')
    """
    lowered = text.lower()
    if language == "de":
        for old, new in _GERMAN:
            lowered = lowered.replace(old, new)
    letters = "".join(ch for ch in fold_latin_letters(lowered) if "a" <= ch <= "z")
    return letters.replace("v", "u").replace("j", "i")


def readings(value: str, language: str) -> tuple[str, ...]:
    """Return the accepted readings of a key value; slash or bar alternatives split.

    Example:
        >>> readings("u/v", "it"), readings("quel/del", "it"), readings("_", "fr")
        (('u',), ('quel', 'del'), ())
    """
    forms = (normalize(form, language) for form in re.split(r"[/|]", value))
    return tuple(dict.fromkeys(form for form in forms if form))


def _rows(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip() and not line.startswith("#")]


def _is_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(value, tuple)


def _is_set(value: object) -> TypeGuard[set[object] | frozenset[object]]:
    return isinstance(value, set | frozenset)


def _strings(value: object, name: str) -> tuple[str, ...]:
    if _is_tuple(value) or _is_set(value):
        return tuple(str(item) for item in value)
    try:
        return tuple(str(item) for item in as_list(value))
    except ValueError as error:
        raise ValueError(f"{name} is not a collection") from error


def _str_pairs(value: object) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for item in as_list(value):
        if not (_is_tuple(item) and len(item) == 2):
            raise ValueError("expected (codes, value) pairs in the Ceva key")
        a, b = _strings(item, "pair")
        pairs.append((a, b))
    return pairs


# === Ceva ===

_CEVA_ROW = re.compile(r"^- R5635, f\. 205r, (C\d\d): `(.*)`$")
_CEVA_SYMBOL = re.compile(r"\[(\d)(?:\|[^\]]*)?\?\]|(\[unresolved cipher run\])|(\[[^\]]*\])|(\d)")
_CEVA_ITEM = re.compile(r"(\[…\])|\[(\d{3})(?: \?[^\]]*)?\]|\{~?([^}]*)\}|(·)|( )|([a-z])")

type _Item = tuple[str, str]
type _Move = tuple[int, int, float, GoldToken | None]


def _ceva_published(source: str) -> dict[str, str]:
    loops = [node for node in ast.parse(source).body if isinstance(node, ast.For)]
    if len(loops) != 1:
        raise ValueError("expected one key loop in the Ceva key")
    pairs = _str_pairs(ast.literal_eval(loops[0].iter))
    return {code: value for codes, value in pairs for code in codes.split("|")}


def _ceva_pages(table: str) -> dict[str, str]:
    rows = [line.split("\t") for line in _rows(table)][1:]
    return {r[0]: r[2] for r in rows if len(r) > 2 and r[1] in ("letter", "syllable")}


def _ceva_symbols(body: str) -> list[str]:
    symbols: list[str] = []
    for match in _CEVA_SYMBOL.finditer(body):
        doubt, gap, sign, digit = match.groups()
        symbols.append(doubt or digit or ("G" if gap else "S" if sign else ""))
    if "".join(_CEVA_SYMBOL.sub("", body).split()):
        raise ValueError(f"unknown mark in the Ceva row {body[:40]!r}")
    return symbols


def _ceva_items(row: str) -> list[_Item]:
    items: list[_Item] = []
    for match in _CEVA_ITEM.finditer(row):
        gap, code, word, dot, space, letter = match.groups()
        tags = (("G", gap), ("U", code), ("W", word), (".", dot), (" ", space), ("L", letter))
        items.extend((tag, value) for tag, value in tags if value is not None)
    if _CEVA_ITEM.sub("", row):
        raise ValueError(f"unknown mark in the Ceva reading {row[:40]!r}")
    return items


def _code_moves(
    sym: Sequence[str], items: Sequence[_Item], at: tuple[int, int], pages: Mapping[str, str]
) -> Iterator[_Move]:
    i, j = at
    pair = "".join(sym[i : i + 2])
    if len(pair) != 2 or not pair.isdigit():
        return
    if pair[0] == "2":
        yield i + 2, j, 0.0, GoldToken(pair, pair, "", "null")
    value = normalize(pages.get(pair, ""), "it")
    ahead = items[j : j + len(value)]
    if (
        value
        and all(tag == "L" for tag, _ in ahead)
        and normalize("".join(v for _, v in ahead), "it") == value
    ):
        yield i + 2, j + len(value), 0.0, GoldToken(pair, pair, value, "letter")
    elif value and j < len(items) and items[j][0] == "L":
        yield i + 2, j + 1, 2.0, GoldToken(pair, pair, "", "unvalued")


def _space_moves(
    sym: Sequence[str], items: Sequence[_Item], at: tuple[int, int]
) -> Iterator[_Move]:
    i, j = at
    space = j < len(items) and items[j][0] == " "
    if i < len(sym) and sym[i] == "6":
        yield i + 1, j + int(space), 0.0 if space else 1.0, GoldToken("6", "6", "", "break")
    if space:
        yield i, j + 1, 1.0, None


def _dot_moves(sym: Sequence[str], at: tuple[int, int]) -> Iterator[_Move]:
    i, j = at
    signs = next((k for k in range(i, len(sym)) if sym[k] != "S"), len(sym)) - i
    if signs:
        yield i + signs, j + 1, 0.0, None
    for width in (2, 3):
        run = "".join(sym[i : i + width])
        if len(run) == width and run.isdigit():
            yield i + width, j + 1, 0.0, GoldToken(run, run, "", "unvalued")


def _group_moves(
    sym: Sequence[str], items: Sequence[_Item], at: tuple[int, int]
) -> Iterator[_Move]:
    i, j = at
    if j >= len(items):
        return
    tag, value = items[j]
    digits = "".join(sym[i : i + 3])
    three = len(digits) == 3 and digits.isdigit()
    if tag == "U" and three:
        cost = float(sum(a != b for a, b in zip(digits, value, strict=True)))
        yield i + 3, j + 1, cost, GoldToken(digits, digits, "", "unvalued")
    elif tag == "W" and three:
        yield i + 3, j + 1, 0.0, GoldToken(digits, digits, value, "word")
    elif tag == "G" and i < len(sym) and sym[i] == "G":
        yield i + 1, j + 1, 0.0, None
    elif tag == ".":
        yield from _dot_moves(sym, at)


def _skip_moves(sym: Sequence[str], items: Sequence[_Item], at: tuple[int, int]) -> Iterator[_Move]:
    i, j = at
    if i < len(sym):
        cost = {"S": 0.5, "G": 1.0}.get(sym[i], 1.5)
        glyph = sym[i] if sym[i].isdigit() else ""
        yield i + 1, j, cost, GoldToken(glyph, glyph, "", "unvalued") if glyph else None
    if j < len(items):
        yield i, j + 1, 1.0, None


def _ceva_parse(
    sym: Sequence[str], items: Sequence[_Item], pages: Mapping[str, str]
) -> tuple[tuple[GoldToken, ...], float]:
    """Align one digit row with its page reading at the lowest cost (ties: first move)."""
    inf = float("inf")
    cost = [[inf] * (len(items) + 1) for _ in range(len(sym) + 1)]
    back: dict[tuple[int, int], tuple[int, int, GoldToken | None]] = {}
    cost[0][0] = 0.0
    for i in range(len(sym) + 1):
        for j in range(len(items) + 1):
            if cost[i][j] == inf:
                continue
            at = (i, j)
            moves = (
                *_code_moves(sym, items, at, pages),
                *_space_moves(sym, items, at),
                *_group_moves(sym, items, at),
                *_skip_moves(sym, items, at),
            )
            for ni, nj, step, token in moves:
                if cost[i][j] + step < cost[ni][nj]:
                    cost[ni][nj] = cost[i][j] + step
                    back[(ni, nj)] = (i, j, token)
    tokens: list[GoldToken] = []
    at = (len(sym), len(items))
    while at != (0, 0):
        i, j, token = back[at]
        tokens.extend([token] if token is not None else [])
        at = (i, j)
    return tuple(reversed(tokens)), cost[len(sym)][len(items)]


def _labelled(lines: Sequence[str]) -> dict[str, str]:
    return {
        parts[0]: parts[1]
        for line in lines
        if len(parts := line.strip().split(" ", 1)) == 2 and re.fullmatch(r"C\d\d", parts[0])
    }


def ceva_units(roots: DataRoots) -> tuple[Key, tuple[Unit, ...], dict[str, float]]:
    """Return the Ceva key (71), the R5635 row units and the parse cost of each row."""
    pages = _ceva_pages(read_target(roots, "francia346/key-and-key-free-read/key.tsv"))
    published = _ceva_published(read_target(roots, "ceva1632/cipher.py"))
    key: Key = {
        code: readings(f"{value}/{pages.get(code, value)}", "it")
        for code, value in published.items()
    }
    key.update({f"2{d}": () for d in range(10)})
    gold = {
        m.group(1): m.group(2)
        for line in read_target(roots, "francia346/r5635.md").splitlines()
        if (m := _CEVA_ROW.match(line))
    }
    cipher = _labelled(
        read_target(roots, "francia346/transcription/R5635_f205r_digits.txt").splitlines()
    )
    target_file = roots.transcription_file("francia-346-full/transcription/R5635_f205r_digits.txt")
    target = _labelled(target_file.read_text("utf-8").splitlines())
    if not (gold.keys() == cipher.keys() == target.keys()):
        raise ValueError("the Ceva gold, digit and target rows differ in labels")
    units: list[Unit] = []
    costs: dict[str, float] = {}
    for label in sorted(gold):
        tokens, costs[label] = _ceva_parse(
            _ceva_symbols(cipher[label]), _ceva_items(gold[label]), pages
        )
        runs = digit_runs([f"{label} {target[label]}"], min_len=1)
        units.append(Unit(tokens, runs, tuple(len(run) >= 6 for run in runs)))
    return key, tuple(units), costs


# === Paired sections and the Lasry keys ===

_SECTION = re.compile(r"^#CATALOG NAME: .*?\d+[\\/](\d+)\s*$")
_TAG_LINE = re.compile(r"^\s*<[A-Za-z]")
_DECORATED = re.compile(r"([0-9])[?_^.,\-vV\u00b4`\u00d5\u2019]+")
_UNDERLINED = re.compile(r"(?:[0-9]_+){2,}")


def _read_decode(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def _sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    in_tag = False
    for line in text.replace("\r\n", "\n").splitlines():
        if match := _SECTION.match(line):
            current = sections.setdefault(match.group(1), [])
        elif in_tag or _TAG_LINE.match(line):
            in_tag = ">" not in line
        elif current is not None and line.strip() and not line.startswith("#"):
            current.append(line)
    return sections


def _cipher_glyphs(token: str) -> str:
    if token.isdigit():
        return token
    if _UNDERLINED.fullmatch(token):
        return "".join(ch for ch in token if ch.isdigit())
    decorated = _DECORATED.fullmatch(token)
    return decorated.group(1) if decorated else ""


def _reading_token(glyphs: str, reading: str | None, words: Mapping[str, str]) -> GoldToken:
    match reading:
        case None:
            return GoldToken(glyphs, glyphs, "", "unvalued")
        case "_":
            return GoldToken(glyphs, glyphs, "", "null")
        case ";":
            return GoldToken(glyphs, glyphs, "", "punct")
        case _ if reading.startswith("<") and reading[1:-1] in words:
            return GoldToken(glyphs, glyphs, words[reading[1:-1]], "word")
        case _ if re.fullmatch(r"[a-z]+(?:/[a-z]+)?", reading):
            return GoldToken(glyphs, glyphs, reading.split("/")[0], "letter")
        case _:
            return GoldToken(glyphs, glyphs, "", "unvalued")


def _paired_tokens(lines: Sequence[str], words: Mapping[str, str]) -> tuple[GoldToken, ...]:
    tokens: list[GoldToken] = []
    for cipher, reading in zip(lines[0::2], lines[1::2], strict=True):
        below = {m.start(): m.group() for m in re.finditer(r"\S+", reading)}
        for match in re.finditer(r"\S+", cipher):
            if glyphs := _cipher_glyphs(match.group()):
                tokens.append(_reading_token(glyphs, below.get(match.start()), words))
    return tuple(tokens)


def lasry_key(text: str) -> Key:
    """Parse a Lasry ``code|code - reading`` key; ``<NULL>`` is a null; punctuation drops.

    Example:
        >>> lasry_key("7 - <NULL>\\n25 - ;\\n05|20 - a\\n59|93 - u|v\\n")
        {'7': (), '05': ('a',), '20': ('a',), '59': ('u',), '93': ('u',)}
    """
    key: Key = {}
    for line in text.replace("\r\n", "\n").splitlines():
        if " - " not in line or line.lstrip().startswith(("#", "<")):
            continue
        lhs, rhs = (part.strip() for part in line.split(" - ", 1))
        value = re.sub(r"\([^)]*\)", "", rhs).strip()
        forms = () if value.upper() == "<NULL>" else readings(value, "it")
        if forms or value.upper() == "<NULL>":
            key.update(dict.fromkeys((c.strip() for c in lhs.split("|") if c.strip()), forms))
    return key


def corrected(
    key: Key, units: Sequence[Unit], values: Mapping[str, str]
) -> tuple[Key, tuple[Unit, ...]]:
    """Put corrected values into a filed key and into the gold tokens that use them.

    A two-digit code is a key entry; a longer code is a whole word of the text. A token
    without a value stays without one.

    Example:
        >>> tokens = (GoldToken("30", "30", "to", "letter"), GoldToken("7", "7", "", "null"))
        >>> unit = Unit(tokens, ("307",), (True,))
        >>> key, units = corrected({"30": ("to",), "7": ()}, [unit], {"30": "ta"})
        >>> key, [t.text for t in units[0].tokens]
        ({'30': ('ta',), '7': ()}, ['ta', ''])
    """

    def fixed(token: GoldToken) -> GoldToken:
        if token.code not in values:
            return token
        match token.kind:
            case "letter" | "punct":
                return evolve(token, text=values[token.code], kind="letter")
            case "word":
                return evolve(token, text=values[token.code])
            case _:
                return token

    entries: Key = {code: (value,) for code, value in values.items() if len(code) == 2}
    return key | entries, tuple(evolve(u, tokens=tuple(map(fixed, u.tokens))) for u in units)


def _record_runs(path: Path) -> tuple[str, ...]:
    return decode_runs(_read_decode(path), where=str(path))


def _paired_units(
    roots: DataRoots, folder: str, gold: str, records: Mapping[str, str], words: Mapping[str, str]
) -> tuple[Unit, ...]:
    sections = _sections(_read_decode(roots.cipher_file(f"{folder}/{gold}")))
    docs = roots.cipher_file(f"{folder}/docs")
    units: list[Unit] = []
    for record, section in records.items():
        runs = _record_runs(docs / record)
        units.append(Unit(_paired_tokens(sections[section], words), runs, (True,) * len(runs)))
    return tuple(units)


def nunzio_units(roots: DataRoots, records: Mapping[str, str]) -> tuple[Key, tuple[Unit, ...]]:
    """Return the Nunzio key (60) and the held-out section units of D3292."""
    folder = "decode-groupb-20261209/nunzio_1736"
    key = lasry_key(_read_decode(roots.cipher_file(f"{folder}/witness_key/DOC_R26_D3291_3291.txt")))
    extra = roots.cipher_file(f"{folder}/witness_key/key_extra.txt").read_text("utf-8")
    words = {
        code.strip(): value.strip()
        for line in extra.splitlines()
        if "=" in line
        for code, value in [line.split("=", 1)]
    }
    units = _paired_units(roots, folder, "witness_key/DOC_R187_D3292_3292.txt", records, words)
    return key, units


def acciaiuoli_units(roots: DataRoots, records: Mapping[str, str]) -> tuple[Key, tuple[Unit, ...]]:
    """Return the Acciaiuoli key (65) and the held-out section units of D3235."""
    folder = "decode-groupb-20261209/acciaiuoli_1757"
    key = lasry_key(_read_decode(roots.cipher_file(f"{folder}/docs/DOC_R25_D3232_3232.txt")))
    return key, _paired_units(roots, folder, "docs/DOC_R196_D3235_3235.txt", records, {})


# === Farnese, Bagno, L'Abbé, Kauderbach ===


def _marked(code: str) -> str:
    """Render ``d^`` as the letter ``a``-``j`` as the loader does (``27^`` is ``2h``)."""
    return re.sub(r"(\d)\^", lambda m: chr(ord("a") + int(m.group(1))), code)


def farnese_units(roots: DataRoots, runs: Sequence[str]) -> tuple[Key, tuple[Unit, ...]]:
    """Return the Farnese key (29) and the tokens that the public transcription holds."""
    path = "decode-groupb-20261209/extra_papal/farnese_1542/public_exact_alignment.tsv"
    rows = [line.split("\t") for line in _rows(roots.cipher_file(path).read_text("utf-8"))][1:]
    key: Key = {}
    tokens: list[GoldToken] = []
    for row in rows:
        code, value = _marked(row[8]), row[9]
        forms = () if value == "<NULL>" else readings(value, "it")
        if key.setdefault(code, forms) != forms:
            raise ValueError(f"Farnese code {row[8]} has two values")
        if row[5] == "1":
            kind: Kind = "null" if value == "<NULL>" else "letter"
            tokens.append(GoldToken(code, code, forms[0] if forms else "", kind))
    return key, (Unit(tuple(tokens), tuple(runs), (True,) * len(runs)),)


def _bagno_glyphs(label: str) -> str:
    return re.sub(r"(\d)q", lambda m: chr(ord("a") + int(m.group(1))), label).replace("x", "")


def bagno_units(
    roots: DataRoots, runs: Sequence[str], page_order: Sequence[str]
) -> tuple[Key, tuple[Unit, ...]]:
    """Return the Bagno key (46) and the tokens of the four pages in loader order."""
    audit = as_record(
        json.loads(
            roots.cipher_file("decode-groupb-20261209/bagno_1652/AUDIT.json").read_text("utf-8")
        )
    )
    table = {text_field(r, "label"): r for r in map(as_record, as_list(audit["code_frequency"]))}
    key: Key = {
        label: readings(text_field(r, "key_reading"), "it")
        for label, r in table.items()
        if text_field(r, "status") == "unqualified"
        and int_field(r, "digits_in_label") <= 2
        and label != "04q"
    }
    pages: dict[str, list[str]] = {}
    current: list[str] = []
    for line in read_target(roots, "bagno1652/transcription/all.txt").splitlines():
        if match := re.match(r"^# IMG_R5622_I\d+_(P\d)\.jpg", line):
            current = pages.setdefault(match.group(1), [])
        elif line.strip() and not line.startswith("#"):
            current.extend(
                t.strip() for t in line.split(";") if t.strip() and t.strip() != "PLAINTEXT"
            )
    labels = [label for page in page_order for label in pages[page]]
    counts = Counter(labels)
    if any(counts[label] != int_field(r, "count") for label, r in table.items()):
        raise ValueError("Bagno token counts differ from the audit table")
    tokens = tuple(_bagno_token(label, table[label]) for label in labels)
    return key, (Unit(tokens, tuple(runs), (True,) * len(runs)),)


def _bagno_token(label: str, record: Mapping[str, object]) -> GoldToken:
    glyphs = _bagno_glyphs(label)
    value = text_field(record, "key_reading")
    if text_field(record, "status") != "unqualified" or "?" in value:
        return GoldToken(glyphs, glyphs, "", "unvalued")
    kind: Kind = "word" if int_field(record, "digits_in_label") > 2 else "letter"
    return GoldToken(glyphs, glyphs, readings(value, "it")[0], kind)


def _edit_grid(x: str, y: str) -> tuple[list[list[int]], list[list[int]]]:
    dist = [[0] * (len(y) + 1) for _ in range(len(x) + 1)]
    ways = [[1] * (len(y) + 1) for _ in range(len(x) + 1)]
    dist[0] = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        dist[i][0] = i
        for j, b in enumerate(y, 1):
            edges = (
                (dist[i - 1][j] + 1, ways[i - 1][j]),
                (dist[i][j - 1] + 1, ways[i][j - 1]),
                (dist[i - 1][j - 1] + int(a != b), ways[i - 1][j - 1]),
            )
            dist[i][j] = min(k for k, _ in edges)
            ways[i][j] = sum(n for k, n in edges if k == dist[i][j])
    return dist, ways


def forced(x: str, y: str) -> dict[int, int]:
    """Map each ``y`` offset that every optimal edit script matches to its ``x`` offset.

    Example:
        >>> forced("001", "01")
        {1: 2}
    """
    d, w = _edit_grid(x, y)
    r, t = _edit_grid(x[::-1], y[::-1])
    result: dict[int, int] = {}
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            u, v = len(x) - 1 - i, len(y) - 1 - j
            if a == b and d[i][j] + r[u][v] == d[-1][-1] and w[i][j] * t[u][v] == w[-1][-1]:
                result[j] = i
    return result


def labbe_codes(roots: DataRoots) -> tuple[Key, dict[str, list[tuple[str, int]]], dict[str, str]]:
    """Return the L'Abbé key (28), the drafts, and the forced codes of each block.

    Each forced code comes with its offset in the block draft.
    """
    text = read_target(roots, "labbe1582/cipher_inventory.md")
    drafts = {
        k: s.replace(".", "")
        for k, s in re.findall(r"^## (.*?)\n[\s\S]*?^```\n(.*?)\n```", text, flags=re.M)
    }
    rows = [line.split("\t") for line in _rows(read_target(roots, "labbe1582/reading_pr20.txt"))]
    if [r[0] for r in rows] != list(drafts):
        raise ValueError("L'Abbé readings and blocks differ")
    placed: dict[str, list[tuple[str, int]]] = {}
    for block, codes in ((r[0], r[1].split("|")) for r in rows if "[hidden]" not in r[1]):
        verified = forced(drafts[block], "".join(codes))
        offset = 0
        for code in codes:
            if offset in verified and all(
                verified.get(offset + k) == verified[offset] + k for k in range(len(code))
            ):
                placed.setdefault(block, []).append((code, verified[offset]))
            offset += len(code)
    entries = [line.split("\t") for line in _rows(read_target(roots, "labbe1582/validation.tsv"))]
    key: Key = {code: readings(value, "fr") for code, value in entries if code != "?"}
    return key, placed, drafts


def kauderbach_units(
    roots: DataRoots,
    runs: Sequence[str],
    records: Sequence[int],
    rejected: frozenset[str],
    nulls: Sequence[str],
) -> tuple[Key, tuple[Unit, ...], dict[str, int]]:
    """Return the Kauderbach key (56), the mask tokens and the legacy weights."""
    masks = [read_target(roots, f"kauderbach1754/cipher/R{rec}.txt").split() for rec in records]
    seen = Counter(code for mask in masks for code in mask)
    raw: object = json.loads(read_target(roots, "kauderbach1754/key.json"))
    published = {k: text_field(as_record(raw), k) for k in as_record(raw)}
    key: Key = {
        c: readings(v, "fr") for c, v in published.items() if c in seen and c not in rejected
    }
    key.update(dict.fromkeys(nulls, ()))
    tokens = tuple(
        GoldToken(code, code, key[code][0], "letter")
        if key.get(code)
        else GoldToken(code, code, "", "unvalued")
        for mask in masks
        for code in mask
    )
    digits = Counter("".join(runs))
    inside = Counter("".join(code * n for code, n in seen.items()))
    weights = {c: max(0, digits[c] - inside[c]) if len(c) == 1 else seen[c] for c in key}
    return key, (Unit(tokens, tuple(runs), (True,) * len(runs)),), weights


# === Zodiac, Borg, Copiale ===


def _assigned(source: str, name: str) -> object:
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"no {name} in the Zodiac file")


def zodiac_tokens(roots: DataRoots) -> tuple[Key, tuple[str, ...]]:
    """Return the Zodiac key over loader tokens and the plaintext letter of each glyph."""
    source = roots.cipher_file("cipher-z408-gorman-20261102/z408.py").read_text("utf-8")
    glyphs = _strings(_assigned(source, "CIPHERTEXT"), "CIPHERTEXT")
    plain = _strings(_assigned(source, "PLAINTEXT"), "PLAINTEXT")
    letters: dict[str, set[str]] = {}
    for letter, signs in as_record(_assigned(source, "KEY")).items():
        for sign in _strings(signs, "KEY"):
            letters.setdefault(sign, set()).add(letter.lower())
    names: dict[str, str] = {}
    for glyph in glyphs:
        names.setdefault(glyph, f"Z{len(names):02d}")
    key: Key = {names[g]: (min(ls),) for g, ls in letters.items() if g in names and len(ls) == 1}
    return key, tuple(p.lower() for p in plain)


_BORG_KEY = {
    "a": "v", "b": "z", "c": "g", "d": "u", "h": "t", "i": "c", "k": "y", "m": "h",
    "n": "s", "o": "o", "q": "r", "v": "d", "w": "e", "x": "i", "y": "x",
    "0": "p", "1": "m", "4": "f", "5": "b", "6": "a", "8": "l", "9": "n",
}  # fmt: skip
_COPIALE_LETTERS = {
    "p.": "a", "n.": "a", "h.": "a", "fem": "a", "sqp": "b", "bas": "c", "pi": "d", "z": "d",
    "ah": "e", "eh": "e", "ih": "e", "oh": "e", "uh": "e", "grr": "e", "zzz": "e",
    "sqi": "f", "del": "g", "x.": "g", "hd": "h", "y..": "i", "ns": "i", "iot": "i",
    "car": "j", "c.": "l", "plus": "m", "mu": "n", "ru": "n", "nu": "n", "g": "n",
    "tri": "o", "o.": "o", "no": "o", "d": "p", "r.": "r", "three": "r", "j": "r",
    "bar": "s", "lam": "t", "ni": "u", "ki": "u", "grl": "u", "mal": "v", "m.": "w",
    "inf": "y", "s.": "z",
}  # fmt: skip
_COPIALE_NULLS = tuple("abcehiklmnopqrstuvwxy")
_COPIALE_SPACES = ("ds", "ft", "gs", "longs", "zs")


def borg_tokens(
    roots: DataRoots, folios: Sequence[str]
) -> tuple[Key, dict[str, str], tuple[str, ...]]:
    """Return the Borg key (22), the token kinds and the Latin text of each folio."""
    pages: dict[str, list[str]] = {}
    current: list[str] = []
    path = roots.cipher_file("cipher-borg-su-20261102/corrected-Latin-translation.txt")
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.strip().split(None, 1)
        if raw.strip().startswith("#page") and len(parts) == 2:
            current = pages.setdefault(parts[1].strip(), [])
        else:
            current.append(raw)
    texts: list[str] = []
    for folio in folios:
        latin = " ".join(s for raw in pages[folio] if "|" in (s := raw.strip()))
        latin = re.sub(r"\([^)]*\)", " ", re.sub(r"\[[^\[\]]*\]", " ", latin))
        texts.append(normalize(re.sub(r"<[^>]*>", "", latin), "la"))
    key: Key = {code: (value,) for code, value in _BORG_KEY.items()}
    return key, dict.fromkeys(_BORG_KEY, "letter"), tuple(texts)


def copiale_tokens(roots: DataRoots) -> tuple[Key, dict[str, str], tuple[str, ...]]:
    """Return the Copiale key, the token kinds and the German text of each held-out line."""
    path = roots.cipher_file("cipher-copiale-su-20261102/copiale-deciphered.txt")
    lines = [
        s
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if (s := raw.strip()) and not s.startswith("#")
    ]
    texts = tuple(normalize(re.sub(r"\*[^*\s]+\*", " ", line), "de") for line in lines[550:])
    key: Key = {code: (value,) for code, value in _COPIALE_LETTERS.items()}
    key.update(dict.fromkeys((*_COPIALE_NULLS, *_COPIALE_SPACES), ()))
    kinds = {
        **dict.fromkeys(_COPIALE_LETTERS, "letter"),
        **dict.fromkeys(_COPIALE_NULLS, "null"),
        **dict.fromkeys(_COPIALE_SPACES, "break"),
    }
    return key, kinds, texts
