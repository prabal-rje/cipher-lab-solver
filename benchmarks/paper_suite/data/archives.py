"""Ciphertext of the eleven archives. No loader here opens a key or a reading.

File map:

- ``CipherText`` and the Table B2 glyph counts.
- DECODE diplomatic lexer (ciphertext runs only): ``decode_runs``.
- Loaders by archive, in Table B2 order.
- ``load_archive``: the dispatch.

Passages are natural runs. Unsegmented runs are glyph strings; segmented passages are
space-separated tokens. Cutting into 1,000-glyph pieces happens in the request builder.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeGuard

from attrs import frozen

from benchmarks.paper_suite.data.paths import (
    ACCIAIUOLI_DOCS,
    BAGNO_FILE,
    BORG_FILE,
    COPIALE_FILE,
    FARNESE_FILE,
    NUNZIO_DOCS,
    ZODIAC_FILE,
    DataRoots,
    read_target,
)
from benchmarks.paper_suite.data.text import Lines, digit_runs, glyph_count, split_85_15
from benchmarks.paper_suite.spec import SEGMENTED, Archive

__all__ = [
    "TABLE_B2_GLYPHS",
    "CipherText",
    "decode_runs",
    "load_archive",
]


@frozen
class CipherText:
    """Fitting, development and held-out ciphertext of one archive."""

    archive: Archive
    fit: Lines
    dev: Lines
    heldout: Lines

    @property
    def segmented(self) -> bool:
        """Whether passages are space-separated tokens."""
        return self.archive in SEGMENTED

    def glyphs(self, passages: Sequence[str]) -> int:
        """Count glyphs (tokens for a segmented archive)."""
        return glyph_count(passages, segmented=self.segmented)

    def table_b2_glyphs(self) -> int:
        """Count glyphs by the Table B2 rule of this archive."""
        if self.archive in _B2_ALL_TEXT:
            return self.glyphs((*self.fit, *self.dev, *self.heldout))
        return self.glyphs(self.fit)


_B2_ALL_TEXT = frozenset({Archive.BORG, Archive.COPIALE, Archive.COSIMO})
TABLE_B2_GLYPHS: dict[Archive, int] = {
    Archive.CEVA: 18_881,
    Archive.NUNZIO: 10_483,
    Archive.FARNESE: 6_411,
    Archive.ACCIAIUOLI: 6_231,
    Archive.BAGNO: 3_404,
    Archive.LABBE: 911,
    Archive.KAUDERBACH: 6_096,
    Archive.ZODIAC: 408,
    Archive.BORG: 21_574,
    Archive.COPIALE: 74_860,
    Archive.COSIMO: 9_235,
}

# === DECODE diplomatic lexer ===

_HTML_RE = re.compile(r"^\s*(?:<!doctype\s+html|<html\b|<head\b|<body\b)|decrypt-web/login", re.I)
_DIGITS_RE = re.compile(r"[0-9]+")
_UNDERLINED_RE = re.compile(r"(?:[0-9]_+){2,}")
_FLUSH_RE = re.compile(
    r"\?+|[A-Za-z:,]\?|\.+|_{2,}|\u2014+|[0-9]/[0-9A-Za-z:][?^_vV\u00b4`\u00d5\u2019.,-]*"
)
_CONTINUATION_RE = re.compile(r"[=-]+")
_DECORATED_RE = re.compile(r"([0-9])[?_^.,\-vV\u00b4`\u00d5\u2019]+")
_KNOWN_TAG_RE = re.compile(r"^(CLEARTEXT|CATCHWORD|NOTE)(?:\s|$|:)")
_EOF_CLEARTEXT_RE = re.compile(r"^<\s*CLEARTEXT(?:\s|$)", re.I)


class _Runs:
    def __init__(self) -> None:
        self.done: list[str] = []
        self.cur: list[str] = []

    def flush(self) -> None:
        if self.cur:
            self.done.append("".join(self.cur))
            self.cur.clear()


def _check_tag(tag: str, where: str) -> None:
    upper = tag.lstrip("<").rstrip(">").strip().upper()
    if _KNOWN_TAG_RE.match(upper) or (upper and all(c.isdigit() or c in " ?.-/" for c in upper)):
        return
    raise ValueError(f"unrecognized angle tag {tag[:48]!r} in {where}")


def _token(tok: str, runs: _Runs, where: str) -> None:
    if _DIGITS_RE.fullmatch(tok):
        runs.cur.extend(tok)
    elif _UNDERLINED_RE.fullmatch(tok):
        runs.cur.extend(ch for ch in tok if ch.isdigit())
    elif _FLUSH_RE.fullmatch(tok):
        runs.flush()
    elif _CONTINUATION_RE.fullmatch(tok):
        return
    elif decorated := _DECORATED_RE.fullmatch(tok):
        runs.cur.append(decorated.group(1))
    else:
        raise ValueError(f"unrecognized diplomatic token {tok!r} in {where}")


def _strip_tags(
    line: str, in_tag: bool, tag_buf: str, where: str
) -> tuple[list[str], bool, str, bool]:
    segments: list[str] = []
    cur = ""
    leading = False
    i = 0
    while i < len(line):
        if in_tag:
            leading = leading or not segments
            close = line.find(">", i)
            if close == -1:
                return segments, True, f"{tag_buf} {line[i:]}", leading
            _check_tag(f"{tag_buf} {line[i : close + 1]}", where)
            i, in_tag, tag_buf = close + 1, False, ""
            continue
        start = line.find("<", i)
        if start == -1:
            cur += line[i:]
            break
        cur += line[i:start]
        if cur:
            segments.append(cur)
            cur = ""
        else:
            leading = leading or not segments
        close = line.find(">", start)
        if close == -1:
            return segments, True, line[start:], leading
        _check_tag(line[start : close + 1], where)
        i = close + 1
    return [*segments, cur] if cur else segments, in_tag, tag_buf, leading


def _body_line(line: str, runs: _Runs, in_tag: bool, tag_buf: str, where: str) -> tuple[bool, str]:
    segments, in_tag, tag_buf, leading = _strip_tags(line, in_tag, tag_buf, where)
    if leading:
        runs.flush()
    for index, segment in enumerate(segments):
        if index:
            runs.flush()
        for tok in segment.split():
            _token(tok, runs, where)
    if in_tag or line.rstrip().endswith(">"):
        runs.flush()
    return in_tag, tag_buf


def decode_runs(
    text: str, *, allow_unclosed_cleartext: bool = False, where: str = "<text>"
) -> Lines:
    """Parse a digit-spaced DECODE transcription into uninterrupted digit runs.

    Angle tags, ``#`` lines and blank lines break runs. A lacuna, break punctuation or a
    masked alternative breaks a run. Unknown markup raises ``ValueError``.

    Example:
        >>> decode_runs("#CATALOG\\n<CLEARTEXT IT 1628>\\n1 2 3? ? 4 5\\n")
        ('123', '45')
    """
    if _HTML_RE.search(text):
        raise ValueError(f"refusing an HTML page instead of a transcription in {where}")
    norm = text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")
    runs, in_tag, tag_buf = _Runs(), False, ""
    for lineno, line in enumerate(norm.splitlines(), 1):
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            in_tag, tag_buf = _body_line(line, runs, in_tag, tag_buf, f"{where}:{lineno}")
        elif stripped and in_tag:
            raise ValueError(f"unclosed angle tag before a header in {where}:{lineno}")
        elif not in_tag:
            runs.flush()
    if in_tag and not (allow_unclosed_cleartext and _EOF_CLEARTEXT_RE.match(tag_buf)):
        raise ValueError(f"unclosed angle tag {tag_buf[:48]!r} in {where}")
    runs.flush()
    return tuple(runs.done)


def _read_decode(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


type _Record = tuple[str, str, int, bool]

# (record, file, digits, held out)
_NUNZIO: tuple[_Record, ...] = (
    ("R26", "DOC_R26_D1635_1635.txt", 3907, False),
    ("R179", "DOC_R179_D1621_1621.txt", 1621, False),
    ("R180", "DOC_R180_D1613_1613.txt", 288, False),
    ("R181", "DOC_R181_D1615_1615.txt", 924, False),
    ("R182", "DOC_R182_D1620_1620.txt", 420, False),
    ("R183", "DOC_R183_D1622_1622.txt", 994, False),
    ("R184", "DOC_R184_D1617_1617.txt", 1797, False),
    ("R185", "DOC_R185_D1618_1618.txt", 532, False),
    ("R186", "DOC_R186_D1623_1623.txt", 1370, True),
    ("R187", "DOC_R187_D1619_1619.txt", 3195, True),
    ("R188", "DOC_R188_D1637_1637.txt", 2835, True),
)
_ACCIAIUOLI: tuple[_Record, ...] = (
    ("R25", "DOC_R25_D1656_1656.txt", 1908, False),
    ("R195", "DOC_R195_D1657_1657.txt", 857, False),
    ("R200", "DOC_R200_D1662_1662.txt", 1982, False),
    ("R201", "DOC_R201_D1663_1663.txt", 1484, False),
    ("R196", "DOC_R196_D1658_1658.txt", 487, True),
    ("R197", "DOC_R197_D1659_1659.txt", 149, True),
    ("R198", "DOC_R198_D1660_1660.txt", 472, True),
    ("R199", "DOC_R199_D1661_1661.txt", 654, True),
)


def _decode_records(
    docs: Path, records: tuple[_Record, ...], unclosed: frozenset[str]
) -> tuple[Lines, Lines]:
    fit: list[str] = []
    held: list[str] = []
    for record_id, name, digits, held_out in records:
        path = docs / name
        allow = record_id in unclosed
        runs = decode_runs(_read_decode(path), allow_unclosed_cleartext=allow, where=str(path))
        if sum(map(len, runs)) != digits:
            raise ValueError(f"{path}: {sum(map(len, runs))} digits, expected {digits}")
        (held if held_out else fit).extend(runs)
    return tuple(fit), tuple(held)


# === Loaders ===


def _ceva(roots: DataRoots) -> CipherText:
    full = "francia-346-full/transcription"
    r5635 = roots.transcription_file(f"{full}/R5635_f205r_digits.txt")
    sources = [roots.transcription_file(f"{full}/R75_f081{side}_digits.txt") for side in "rv"]
    leaves = roots.transcription_file("francia-346-leaves/transcription")
    sources += [p for p in sorted(leaves.glob("*_digits.txt")) if p.name != r5635.name]
    runs = [run for path in sources for run in digit_runs(path.read_text("utf-8").splitlines())]
    fit, dev = split_85_15(runs)
    heldout = digit_runs(r5635.read_text("utf-8").splitlines())
    return CipherText(Archive.CEVA, fit, dev, heldout)


def _nunzio(roots: DataRoots) -> CipherText:
    fit, held = _decode_records(roots.cipher_file(NUNZIO_DOCS), _NUNZIO, frozenset({"R182"}))
    return CipherText(Archive.NUNZIO, fit, (), held)


def _acciaiuoli(roots: DataRoots) -> CipherText:
    fit, held = _decode_records(roots.cipher_file(ACCIAIUOLI_DOCS), _ACCIAIUOLI, frozenset())
    return CipherText(Archive.ACCIAIUOLI, fit, (), held)


def _marked_digit(line: str, i: int) -> tuple[str, int] | None:
    """Read ``d^``, ``d^.``, ``d^,`` or ``d^-`` at ``i`` as the letter ``a``-``j``."""
    if not line[i].isdigit() or line[i + 1 : i + 2] != "^":
        return None
    width = 3 if line[i + 2 : i + 3] in (".", ",", "-") and line[i + 2 : i + 3] else 2
    return chr(ord("a") + int(line[i])), width


def _farnese_line(line: str) -> list[str]:
    runs: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(line):
        marked = _marked_digit(line, i)
        if marked is not None:
            cur.append(marked[0])
            i += marked[1]
        elif line[i].isdigit():
            cur.append(line[i])
            i += 1
        else:
            if len(cur) >= 6:
                runs.append("".join(cur))
            cur = []
            attached = line[i + 1 : i + 2] == "^" and line[i + 2 : i + 3] in (".", ",", "-")
            i += 3 if attached and line[i + 2 : i + 3] else 1
    return [*runs, "".join(cur)] if len(cur) >= 6 else runs


def _farnese(roots: DataRoots) -> CipherText:
    lines = roots.cipher_file(FARNESE_FILE).read_text("utf-8").splitlines()
    runs = [
        run
        for raw in lines
        if (s := raw.strip()) and not s.startswith("[")
        for run in _farnese_line(s)
    ]
    return CipherText(Archive.FARNESE, tuple(runs), (), ())


def _bagno_line(line: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(line):
        if line[i].isdigit() and line[i + 1 : i + 2] == "^":
            out.append(chr(ord("a") + int(line[i])))
            i += 2
            continue
        if line[i].isdigit():
            out.append(line[i])
        i += 1
    return "".join(out)


def _bagno(roots: DataRoots) -> CipherText:
    lines = roots.cipher_file(BAGNO_FILE).read_text("utf-8").splitlines()
    runs = [
        run
        for raw in lines
        if (s := raw.strip()) and not s.startswith("[")
        if (run := _bagno_line(s))
    ]
    return CipherText(Archive.BAGNO, tuple(runs), (), ())


def _labbe(roots: DataRoots) -> CipherText:
    text = read_target(roots, "labbe1582/cipher_inventory.md")
    blocks = re.findall(r"^## (.*?)\n[\s\S]*?^```\n(.*?)\n```", text, flags=re.M)
    if len(blocks) != 31:
        raise ValueError(f"expected 31 L'Abbé blocks, found {len(blocks)}")
    runs = tuple(run for _, body in blocks for run in body.replace(".", "").split("[?]"))
    if not all(run.isdigit() for run in runs):
        raise ValueError("L'Abbé runs must be digits only")
    return CipherText(Archive.LABBE, runs, (), ())


def _untag(text: str) -> tuple[Lines, int]:
    depth = 0
    out: list[str] = []
    for ch in text:
        if ch == "<":
            depth += 1
            out.append(" ")
        elif ch == ">":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced '>' in a Kauderbach transcription")
        elif depth == 0 and not ch.isspace():
            out.append(ch if ch.isascii() and ch.isdigit() else " ")
    return tuple("".join(out).split()), depth


_KAUDERBACH: tuple[tuple[int, int, int, int], ...] = (
    (1043, 1956, 2245, 34),
    (1044, 1952, 1329, 19),
    (2078, 3618, 2522, 25),
)


def _kauderbach(roots: DataRoots) -> CipherText:
    runs: list[str] = []
    for rec, doc, digits, count in _KAUDERBACH:
        body = read_target(roots, f"kauderbach1754/decode/DOC_R{rec}_D{doc}_{doc}.txt")
        text = "\n".join(s for s in body.splitlines() if not s.strip().startswith("#"))
        parts, depth = _untag(text)
        # R1043 ends inside an unclosed clear-text field.
        if depth != (1 if rec == 1043 else 0) or (sum(map(len, parts)), len(parts)) != (
            digits,
            count,
        ):
            raise ValueError(f"Kauderbach R{rec}: unexpected runs or tags")
        runs.extend(parts)
    return CipherText(Archive.KAUDERBACH, tuple(runs), (), ())


def _is_tuple(value: object) -> TypeGuard[tuple[object, ...]]:
    return isinstance(value, tuple)


def _zodiac(roots: DataRoots) -> CipherText:
    tree = ast.parse(roots.cipher_file(ZODIAC_FILE).read_text("utf-8"))
    values: list[object] = [
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "CIPHERTEXT"
    ]
    glyphs = values[0] if len(values) == 1 else None
    if not _is_tuple(glyphs):
        raise ValueError("expected one CIPHERTEXT tuple in the Zodiac-408 file")
    symbols: dict[str, str] = {}
    tokens = [symbols.setdefault(str(g), f"Z{len(symbols):02d}") for g in glyphs]
    if len(tokens) != 408:
        raise ValueError(f"expected 408 Zodiac glyphs, found {len(tokens)}")
    return CipherText(Archive.ZODIAC, (" ".join(tokens),), (), ())


def _copiale(roots: DataRoots) -> CipherText:
    raw = roots.cipher_file(COPIALE_FILE).read_text(encoding="utf-8", errors="replace")
    lines = [s for line in raw.splitlines() if (s := line.strip()) and not s.startswith("#")]
    if len(lines) <= 550:
        raise ValueError(f"expected more than 550 Copiale lines, found {len(lines)}")
    return CipherText(
        Archive.COPIALE, tuple(lines[:450]), tuple(lines[450:550]), tuple(lines[550:])
    )


def _borg_folios() -> tuple[str, ...]:
    pages = [f"{n:04d}{side}" for n in range(2, 40) for side in "rv"]
    return tuple(page for page in pages if page != "0007v")


_BORG_FOLIOS = _borg_folios()


def _borg(roots: DataRoots) -> CipherText:
    pages: dict[str, list[str]] = {}
    current: list[str] | None = None
    for raw in (
        roots.cipher_file(BORG_FILE).read_text(encoding="utf-8", errors="replace").splitlines()
    ):
        parts = raw.strip().split(None, 1)
        if raw.strip().startswith("#page") and len(parts) == 2:
            current = pages.setdefault(parts[1].strip(), [])
        elif current is not None:
            current.append(raw)

    def passage(folio: str) -> str:
        joined = re.sub(r"\[[^\[\]]*\]", " ", re.sub(r"<[^>]*>", " ", "\n".join(pages[folio])))
        return " ".join(ch for ch in joined if ch.isalnum())

    texts = tuple(passage(folio) for folio in _BORG_FOLIOS)
    if len(texts) != 75 or not all(texts):
        raise ValueError("expected 75 nonempty Borg folios")
    return CipherText(Archive.BORG, texts[:40], texts[40:50], texts[50:75])


_COSIMO_FIT = ("R4039", *(f"R{n}" for n in range(4041, 4051)), "R4052", "R4053")


def _cosimo_runs(path: Path) -> Lines:
    runs: list[str] = []
    for raw in path.read_text("utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        body = cols[2] if len(cols) >= 3 else line
        body = body.replace("~", "").replace("[?]", " ").replace("#", " ")
        runs.extend(seg for seg in re.findall(r"[0-9]+", body) if len(seg) >= 6)
    return tuple(runs)


def _cosimo(roots: DataRoots) -> CipherText:
    folder = "cosimo-1537/transcription"
    fit = [
        run
        for rec in _COSIMO_FIT
        for run in _cosimo_runs(roots.transcription_file(f"{folder}/{rec}_digits.txt"))
    ]
    held = _cosimo_runs(roots.transcription_file(f"{folder}/R4054_digits.txt"))
    return CipherText(Archive.COSIMO, tuple(fit), (), held)


_LOADERS: dict[Archive, Callable[[DataRoots], CipherText]] = {
    Archive.CEVA: _ceva,
    Archive.NUNZIO: _nunzio,
    Archive.FARNESE: _farnese,
    Archive.ACCIAIUOLI: _acciaiuoli,
    Archive.BAGNO: _bagno,
    Archive.LABBE: _labbe,
    Archive.KAUDERBACH: _kauderbach,
    Archive.ZODIAC: _zodiac,
    Archive.BORG: _borg,
    Archive.COPIALE: _copiale,
    Archive.COSIMO: _cosimo,
}


def load_archive(archive: Archive, roots: DataRoots) -> CipherText:
    """Load the ciphertext of one archive.

    Raises:
        MissingSourceError: A source file or repository is absent.
        ValueError: A source does not have the expected shape.
    """
    return _LOADERS[archive](roots)
