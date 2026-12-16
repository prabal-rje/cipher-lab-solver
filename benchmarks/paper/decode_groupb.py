"""Diplomatic DECODE parser and archival Group B dataset loaders.

Loads the hidden-boundary DECODE papal archival benchmarks (Pallotto 1628,
Nunzio 1736 / Guiccioli, and Acciaiuoli 1758-60) plus the independent
Meister (1906) no. 40 witness key for Morosini. Keeps ciphertext attachments
strictly separated from witness keys and contemporary decipherments, enforces
explicit per-record document allowlists, rejects HTML login pages and unknown
markup, and returns full position-reconciliation counts.

File map:
- Typed records & allowlists: ``DecodeRecordSpec``, ``DiplomaticParseResult``,
  and frozen per-corpus allowlists.
- Diplomatic DECODE lexer: ``parse_decode_diplomatic_text`` and helpers.
- Witness key & clerk parsers: ``parse_pallotto_merged_key``,
  ``parse_lasry_decode_key``, ``parse_morosini_meister40_key``,
  ``parse_acciaiuoli_onleaf_clerks``.
- Dataset loaders: ``load_pallotto_1628``, ``load_nunzio_1736``,
  ``load_acciaiuoli_1757``.
"""

from __future__ import annotations

import ast
import hashlib
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from attrs import define

from .data_paths import (
    resolve_acciaiuoli_1757_dir,
    resolve_nunzio_1736_dir,
    resolve_pallotto_1628_dir,
)

if TYPE_CHECKING:
    from .historical import HistoricalDataset

# === Typed records and frozen allowlists ===

type SplitRole = Literal["train", "val", "eval"]
type AlternativePolicy = Literal["break", "first"]

_MOROSINI_DOTTED: Final[str] = "abcdefghij"

_HTML_GUARD_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:<!doctype\s+html|<html\b|<head\b|<body\b)", re.IGNORECASE
)
_LOGIN_GUARD_RE: Final[re.Pattern[str]] = re.compile(
    r"<form\b[^>]*login|decrypt-web/login|please\s+log\s+in", re.IGNORECASE
)
_BARE_DIGITS_RE: Final[re.Pattern[str]] = re.compile(r"[0-9]+")
_UNDERLINED_SEQ_RE: Final[re.Pattern[str]] = re.compile(r"(?:[0-9]_+){2,}")
_LACUNA_RE: Final[re.Pattern[str]] = re.compile(r"\?+|[A-Za-z:,]\?")
_CONTINUATION_RE: Final[re.Pattern[str]] = re.compile(r"[=-]+")
_BREAK_PUNCT_RE: Final[re.Pattern[str]] = re.compile(r"\.+|_{2,}|\u2014+")
_ALTERNATIVE_RE: Final[re.Pattern[str]] = re.compile(
    r"([0-9])/(?:[0-9A-Za-z:])(?:[?^_vV\u00b4`\u00d5\u2019.,-]*)"
)
_DECORATED_DIGIT_RE: Final[re.Pattern[str]] = re.compile(
    r"([0-9])([?_^.,\-vV\u00b4`\u00d5\u2019]+)"
)
_DOUBLE_SPACE_BETWEEN_DIGITS_RE: Final[re.Pattern[str]] = re.compile(
    r"[0-9][^\s]*(?=  +[0-9])"
)
_KNOWN_TAG_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"^(CLEARTEXT|CATCHWORD|NOTE)(?:\s|$|:)"
)
_EOF_CLEARTEXT_RE: Final[re.Pattern[str]] = re.compile(r"^<\s*CLEARTEXT(?:\s|$)", re.IGNORECASE)
_LOWER_ASCII_RE: Final[re.Pattern[str]] = re.compile(r"[a-z]")
_FILED_MARK_CLEAN_RE: Final[re.Pattern[str]] = re.compile(r"[._^`?]+")
_PAREN_GLOSS_RE: Final[re.Pattern[str]] = re.compile(r"\([^)]*\)")
_ASCII_LETTERS_RE: Final[re.Pattern[str]] = re.compile(r"[a-z]+")
_CLEAR_LEAF_RE: Final[re.Pattern[str]] = re.compile(
    r'##\s+117/[456]\s*=\s*(R19[789])\b.*?Clear on the leaf:\s*"([^"]+)"',
    re.DOTALL,
)


@define(frozen=True, slots=True)
class DecodeRecordSpec:
    """Allowlisted DECODE ciphertext attachment and frozen whole-dispatch split role."""

    record_id: str
    doc_filename: str
    split: SplitRole
    expected_digits: int = 0
    expected_sha256_prefix: str = ""


@define(frozen=True, slots=True)
class DiplomaticParseResult:
    """Parsed cipher passages and complete position-reconciliation counters."""

    passages: tuple[str, ...]
    passage_records: tuple[str, ...]
    cipher_rows: int
    retained_digits: int
    clean_digits: int
    doubtful_digits: int
    marked_digits: int
    unknown_breaks: int
    masked_alternatives: int
    punctuation_breaks: int
    ignored_punctuation: int
    double_space_gaps: int
    excluded_cleartext_tags: int
    excluded_catchword_tags: int
    excluded_angle_notes: int
    excluded_tag_digits: int
    unclosed_cleartext_tags: int


PALLOTTO_1628_RECORDS: Final[tuple[DecodeRecordSpec, ...]] = (
    DecodeRecordSpec("R215", "DOC_R215_D1504_1504.txt", "train", 6905, "030a5059c2c869cb"),
    DecodeRecordSpec("R216", "DOC_R216_D1475_1475.txt", "train", 1577, "4e08ae490d072a56"),
    DecodeRecordSpec("R217", "DOC_R217_D1480_1480.txt", "train", 6093, "ae48dcd7651b413f"),
    DecodeRecordSpec("R218", "DOC_R218_D1481_1481.txt", "train", 1358, "a86c84f46b4a135c"),
    DecodeRecordSpec("R220", "DOC_R220_D1483_1483.txt", "train", 4873, "a75267a041455300"),
    DecodeRecordSpec("R221", "DOC_R221_D1484_1484.txt", "train", 874, "101a1650763fdc36"),
    DecodeRecordSpec("R222", "DOC_R222_D1485_1485.txt", "train", 9894, "694a40f076f7be4a"),
    DecodeRecordSpec("R223", "DOC_R223_D1486_1486.txt", "train", 3010, "ba53b50af402a2f4"),
    DecodeRecordSpec("R224", "DOC_R224_D1467_1467.txt", "train", 2290, "4d7319cd968a6658"),
    DecodeRecordSpec("R225", "DOC_R225_D1468_1468.txt", "train", 4350, "b1078a769a2e929f"),
    DecodeRecordSpec("R226", "DOC_R226_D1827_1827.txt", "val", 4489, "81edc246ee9f7c76"),
    DecodeRecordSpec("R227", "DOC_R227_D1469_1469.txt", "val", 4857, "20f749601f65432e"),
    DecodeRecordSpec("R228", "DOC_R228_D1862_1862.txt", "eval", 12002, "f825f605c378e489"),
)

NUNZIO_1736_RECORDS: Final[tuple[DecodeRecordSpec, ...]] = (
    DecodeRecordSpec("R26", "DOC_R26_D1635_1635.txt", "train", 3907, "59b20d8113acdef0"),
    DecodeRecordSpec("R179", "DOC_R179_D1621_1621.txt", "train", 1621, "e044866aa6255f1e"),
    DecodeRecordSpec("R180", "DOC_R180_D1613_1613.txt", "train", 288, "0d631e165345edf7"),
    DecodeRecordSpec("R181", "DOC_R181_D1615_1615.txt", "train", 924, "5a30cdbb89e69aed"),
    DecodeRecordSpec("R182", "DOC_R182_D1620_1620.txt", "train", 420, "8fd0d9283a7d217a"),
    DecodeRecordSpec("R183", "DOC_R183_D1622_1622.txt", "train", 994, "0b556073777eb756"),
    DecodeRecordSpec("R184", "DOC_R184_D1617_1617.txt", "train", 1797, "3431f6a51dc70893"),
    DecodeRecordSpec("R185", "DOC_R185_D1618_1618.txt", "train", 532, "4869051d6d3da5d3"),
    DecodeRecordSpec("R186", "DOC_R186_D1623_1623.txt", "val", 1370, "0b495fb869cac6b5"),
    DecodeRecordSpec("R187", "DOC_R187_D1619_1619.txt", "eval", 3195, "890a8303d9789166"),
    DecodeRecordSpec("R188", "DOC_R188_D1637_1637.txt", "eval", 2835, "bd9ff858c7a09867"),
)

ACCIAIUOLI_1757_RECORDS: Final[tuple[DecodeRecordSpec, ...]] = (
    DecodeRecordSpec("R25", "DOC_R25_D1656_1656.txt", "train", 1908, "26940d82045cdc81"),
    DecodeRecordSpec("R195", "DOC_R195_D1657_1657.txt", "train", 857, "d13b951d276d42b7"),
    DecodeRecordSpec("R200", "DOC_R200_D1662_1662.txt", "train", 1982, "d5ea6df7317411fe"),
    DecodeRecordSpec("R201", "DOC_R201_D1663_1663.txt", "train", 1484, "ae1085bb7b737030"),
    DecodeRecordSpec("R196", "DOC_R196_D1658_1658.txt", "val", 487, "9b271e66c4cdf9e2"),
    DecodeRecordSpec("R197", "DOC_R197_D1659_1659.txt", "eval", 149, "128f34ed89dc9bda"),
    DecodeRecordSpec("R198", "DOC_R198_D1660_1660.txt", "eval", 472, "64fb8103542fd633"),
    DecodeRecordSpec("R199", "DOC_R199_D1661_1661.txt", "eval", 654, "8d85acbbbd9632c3"),
)

_PALLOTTO_KEY_FP: Final[tuple[int, str]] = (124, "5d0907a87530dd8d")
_NUNZIO_KEY_FP: Final[tuple[int, str]] = (60, "d98ff5ebf8ffe56a")
_NUNZIO_FILED_WEIGHT_FP: Final[tuple[int, str]] = (4694, "e22076d2a968f5de")
_ACCIAIUOLI_KEY_FP: Final[tuple[int, str]] = (65, "e038425c5e8dcaf4")
_ACCIAIUOLI_CLERK_FP: Final[tuple[tuple[int, ...], str]] = ((108, 342, 462), "9d2a2d837e7b6c45")
_ACCIAIUOLI_FILED_WEIGHT_FP: Final[tuple[int, str]] = (2767, "192dda2220928fff")


# === Normalization and HTML guards ===


def _fold_ascii(text: str) -> str:
    repl = (
        text.lower()
        .replace("\u0153", "oe")
        .replace("\u00e6", "ae")
        .replace("\u00df", "ss")
        .replace("\u017f", "s")
    )
    decomposed = unicodedata.normalize("NFKD", repl)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _norm_key_reading(raw: str) -> str:
    """Normalize a witness key reading to lowercase ASCII letters (handling u/v variants)."""
    cleaned = _PAREN_GLOSS_RE.sub("", raw).strip()
    if cleaned.lower() in ("u/v", "u|v", "v/u", "v|u"):
        return "u"
    folded = _fold_ascii(cleaned)
    return "".join(_ASCII_LETTERS_RE.findall(folded))


def _reject_html_response(text: str, source_name: str) -> None:
    if _HTML_GUARD_RE.search(text) or _LOGIN_GUARD_RE.search(text):
        raise ValueError(
            f"Refusing HTML/login payload instead of DECODE transcription in {source_name}"
        )


def _normalize_newlines(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def read_decode_text(path: Path) -> str:
    """Read a DECODE transcription strictly as UTF-8, falling back explicitly to cp1252.

    Examples:
        >>> callable(read_decode_text)
        True
    """
    raw_bytes = path.read_bytes()
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("cp1252")


# === Stateful diplomatic DECODE lexer ===


@define(slots=True)
class _LexerCounters:
    cipher_rows: int = 0
    retained_digits: int = 0
    clean_digits: int = 0
    doubtful_digits: int = 0
    marked_digits: int = 0
    unknown_breaks: int = 0
    masked_alternatives: int = 0
    punctuation_breaks: int = 0
    ignored_punctuation: int = 0
    double_space_gaps: int = 0
    excluded_cleartext_tags: int = 0
    excluded_catchword_tags: int = 0
    excluded_angle_notes: int = 0
    excluded_tag_digits: int = 0
    unclosed_cleartext_tags: int = 0


def _classify_tag(tag_text: str, counts: _LexerCounters, source_name: str, lineno: int) -> None:
    upper = tag_text.lstrip("<").rstrip(">").strip().upper()
    counts.excluded_tag_digits += sum(ch.isdigit() for ch in tag_text)
    m = _KNOWN_TAG_PREFIX_RE.match(upper)
    if m is not None:
        kind = m.group(1)
        if kind == "CLEARTEXT":
            counts.excluded_cleartext_tags += 1
        elif kind == "CATCHWORD":
            counts.excluded_catchword_tags += 1
        else:
            counts.excluded_angle_notes += 1
        return
    if upper and all(ch.isdigit() or ch in " ?.-/" for ch in upper):
        counts.excluded_angle_notes += 1
        return
    raise ValueError(f"Unrecognized angle tag {tag_text[:48]!r} in {source_name}:{lineno}")


def _close_open_tag(
    line: str,
    start: int,
    tag_buf: str,
    counts: _LexerCounters,
    source_name: str,
    lineno: int,
) -> tuple[int, bool, str]:
    close_idx = line.find(">", start)
    if close_idx == -1:
        return len(line), True, tag_buf + " " + line[start:]
    _classify_tag(tag_buf + " " + line[start : close_idx + 1], counts, source_name, lineno)
    return close_idx + 1, False, ""


def _consume_tag_from_open(
    line: str,
    open_idx: int,
    counts: _LexerCounters,
    source_name: str,
    lineno: int,
) -> tuple[int, bool, str]:
    close_idx = line.find(">", open_idx)
    if close_idx == -1:
        return len(line), True, line[open_idx:]
    _classify_tag(line[open_idx : close_idx + 1], counts, source_name, lineno)
    return close_idx + 1, False, ""


def _flush_seg(cur: list[str], segments: list[str], leading_break: bool) -> bool:
    if cur:
        segments.append("".join(cur))
        cur.clear()
        return leading_break
    return leading_break or not segments


def _strip_tags_from_line(
    line: str,
    *,
    in_tag: bool,
    tag_buf: str,
    counts: _LexerCounters,
    source_name: str,
    lineno: int,
) -> tuple[list[str], bool, str, bool]:
    """Strip angle tags, returning segments and whether a tag opened/closed before the first."""
    segments: list[str] = []
    cur: list[str] = []
    leading_break = False
    i = 0
    n = len(line)
    while i < n:
        if in_tag:
            leading_break = leading_break or not segments
            i, in_tag, tag_buf = _close_open_tag(line, i, tag_buf, counts, source_name, lineno)
            continue
        open_idx = line.find("<", i)
        if open_idx == -1:
            cur.append(line[i:])
            break
        if open_idx > i:
            cur.append(line[i:open_idx])
        leading_break = _flush_seg(cur, segments, leading_break)
        i, in_tag, tag_buf = _consume_tag_from_open(line, open_idx, counts, source_name, lineno)
    if cur:
        segments.append("".join(cur))
    return segments, in_tag, tag_buf, leading_break


def _flush_run(cur: list[str], passages: list[str], records: list[str], record_id: str) -> None:
    if cur:
        passages.append("".join(cur))
        records.append(record_id)
        cur.clear()


def _consume_token(
    tok: str,
    cur: list[str],
    passages: list[str],
    records: list[str],
    *,
    record_id: str,
    counts: _LexerCounters,
    alternative_policy: AlternativePolicy,
    source_name: str,
    lineno: int,
) -> bool:
    """Process one whitespace token; return True if the token belongs to a cipher body row."""
    if _BARE_DIGITS_RE.fullmatch(tok):
        cur.extend(tok)
        counts.retained_digits += len(tok)
        counts.clean_digits += len(tok)
        return True
    if _UNDERLINED_SEQ_RE.fullmatch(tok):
        digits = [ch for ch in tok if ch.isdigit()]
        cur.extend(digits)
        counts.retained_digits += len(digits)
        counts.marked_digits += len(digits)
        return True
    if _LACUNA_RE.fullmatch(tok):
        _flush_run(cur, passages, records, record_id)
        counts.unknown_breaks += 1
        return True
    if _CONTINUATION_RE.fullmatch(tok):
        counts.ignored_punctuation += 1
        return False
    if _BREAK_PUNCT_RE.fullmatch(tok):
        _flush_run(cur, passages, records, record_id)
        counts.punctuation_breaks += 1
        return False
    return _consume_annotated_digit(
        tok,
        cur,
        passages,
        records,
        record_id=record_id,
        counts=counts,
        alternative_policy=alternative_policy,
        source_name=source_name,
        lineno=lineno,
    )


def _consume_annotated_digit(
    tok: str,
    cur: list[str],
    passages: list[str],
    records: list[str],
    *,
    record_id: str,
    counts: _LexerCounters,
    alternative_policy: AlternativePolicy,
    source_name: str,
    lineno: int,
) -> bool:
    alt_m = _ALTERNATIVE_RE.fullmatch(tok)
    if alt_m is not None:
        if alternative_policy == "first":
            cur.append(alt_m.group(1))
            counts.retained_digits += 1
            counts.doubtful_digits += 1
        else:
            _flush_run(cur, passages, records, record_id)
            counts.masked_alternatives += 1
        return True
    dec_m = _DECORATED_DIGIT_RE.fullmatch(tok)
    if dec_m is not None:
        digit, suffix = dec_m.group(1), dec_m.group(2)
        cur.append(digit)
        counts.retained_digits += 1
        if "?" in suffix:
            counts.doubtful_digits += 1
        if any(ch != "?" for ch in suffix):
            counts.marked_digits += 1
        return True
    raise ValueError(f"Unrecognized diplomatic token {tok!r} in {source_name}:{lineno}")


def _process_cipher_segments(
    segments: Sequence[str],
    cur: list[str],
    passages: list[str],
    records: list[str],
    *,
    record_id: str,
    counts: _LexerCounters,
    break_on_double_space: bool,
    alternative_policy: AlternativePolicy,
    source_name: str,
    lineno: int,
) -> bool:
    row_has_cipher = False
    for seg_idx, seg in enumerate(segments):
        if seg_idx > 0:
            _flush_run(cur, passages, records, record_id)
        counts.double_space_gaps += len(_DOUBLE_SPACE_BETWEEN_DIGITS_RE.findall(seg))
        chunks = re.split(r"  +", seg) if break_on_double_space else [seg]
        for chunk_idx, chunk in enumerate(chunks):
            if chunk_idx > 0:
                _flush_run(cur, passages, records, record_id)
            for tok in chunk.split():
                if _consume_token(
                    tok,
                    cur,
                    passages,
                    records,
                    record_id=record_id,
                    counts=counts,
                    alternative_policy=alternative_policy,
                    source_name=source_name,
                    lineno=lineno,
                ):
                    row_has_cipher = True
    return row_has_cipher


def _finalize_unclosed_tag(
    tag_buf: str,
    counts: _LexerCounters,
    *,
    allow_unclosed_eof_cleartext: bool,
    source_name: str,
) -> None:
    if allow_unclosed_eof_cleartext and _EOF_CLEARTEXT_RE.match(tag_buf):
        counts.excluded_cleartext_tags += 1
        counts.unclosed_cleartext_tags += 1
        counts.excluded_tag_digits += sum(ch.isdigit() for ch in tag_buf)
        return
    raise ValueError(f"Unclosed angle tag {tag_buf[:48]!r} in {source_name}")


def _handle_nonbody_line(
    stripped: str,
    *,
    in_tag: bool,
    cur: list[str],
    passages: list[str],
    records: list[str],
    record_id: str,
    source_name: str,
    lineno: int,
) -> bool:
    """Return True when a blank or ``#`` metadata line was handled."""
    if not stripped:
        if not in_tag:
            _flush_run(cur, passages, records, record_id)
        return True
    if stripped.startswith("#"):
        if in_tag:
            raise ValueError(
                f"Unclosed angle tag before metadata header at {source_name}:{lineno}"
            )
        _flush_run(cur, passages, records, record_id)
        return True
    return False


def parse_decode_diplomatic_text(
    text: str,
    *,
    record_id: str,
    source_name: str = "<memory>",
    break_on_newline: bool = True,
    break_on_double_space: bool = False,
    alternative_policy: AlternativePolicy = "break",
    allow_unclosed_eof_cleartext: bool = False,
) -> DiplomaticParseResult:
    """Parse one DECODE digit-spaced transcription into clean hidden-boundary passages.

    Examples:
        >>> res = parse_decode_diplomatic_text(
        ...     "#CATALOG NAME: demo\\n<CLEARTEXT IT 1628>\\n1 2 3? ? 4 5\\n",
        ...     record_id="R0",
        ... )
        >>> res.passages, res.retained_digits, res.doubtful_digits, res.unknown_breaks
        (('123', '45'), 5, 1, 1)
    """
    _reject_html_response(text, source_name)
    norm = _normalize_newlines(text)
    counts = _LexerCounters()
    passages: list[str] = []
    records: list[str] = []
    cur: list[str] = []
    in_tag = False
    tag_buf = ""

    for lineno, line in enumerate(norm.splitlines(), 1):
        if _handle_nonbody_line(
            line.strip(),
            in_tag=in_tag,
            cur=cur,
            passages=passages,
            records=records,
            record_id=record_id,
            source_name=source_name,
            lineno=lineno,
        ):
            continue
        segments, in_tag, tag_buf, leading_break = _strip_tags_from_line(
            line,
            in_tag=in_tag,
            tag_buf=tag_buf,
            counts=counts,
            source_name=source_name,
            lineno=lineno,
        )
        if leading_break:
            _flush_run(cur, passages, records, record_id)
        if _process_cipher_segments(
            segments,
            cur,
            passages,
            records,
            record_id=record_id,
            counts=counts,
            break_on_double_space=break_on_double_space,
            alternative_policy=alternative_policy,
            source_name=source_name,
            lineno=lineno,
        ):
            counts.cipher_rows += 1
        if break_on_newline or in_tag or line.rstrip().endswith(">"):
            _flush_run(cur, passages, records, record_id)

    if in_tag:
        _finalize_unclosed_tag(
            tag_buf,
            counts,
            allow_unclosed_eof_cleartext=allow_unclosed_eof_cleartext,
            source_name=source_name,
        )
    _flush_run(cur, passages, records, record_id)
    return DiplomaticParseResult(
        passages=tuple(passages),
        passage_records=tuple(records),
        cipher_rows=counts.cipher_rows,
        retained_digits=counts.retained_digits,
        clean_digits=counts.clean_digits,
        doubtful_digits=counts.doubtful_digits,
        marked_digits=counts.marked_digits,
        unknown_breaks=counts.unknown_breaks,
        masked_alternatives=counts.masked_alternatives,
        punctuation_breaks=counts.punctuation_breaks,
        ignored_punctuation=counts.ignored_punctuation,
        double_space_gaps=counts.double_space_gaps,
        excluded_cleartext_tags=counts.excluded_cleartext_tags,
        excluded_catchword_tags=counts.excluded_catchword_tags,
        excluded_angle_notes=counts.excluded_angle_notes,
        excluded_tag_digits=counts.excluded_tag_digits,
        unclosed_cleartext_tags=counts.unclosed_cleartext_tags,
    )


# === Witness key and contemporary clerk parsers ===


def _summarize_key_categories(key: Mapping[str, str]) -> dict[str, int]:
    return {
        "witness_key_entries": len(key),
        "witness_null_entries": sum(1 for v in key.values() if v == ""),
        "witness_1char_entries": sum(1 for v in key.values() if len(v) == 1),
        "witness_2_4char_entries": sum(1 for v in key.values() if 2 <= len(v) <= 4),
        "witness_gt4char_entries": sum(1 for v in key.values() if len(v) > 4),
    }


def _assign_unique_key(key: dict[str, str], code: str, reading: str, path: Path) -> None:
    if code in key and key[code] != reading:
        raise ValueError(
            f"Conflicting witness key definition for {code!r} in {path}: "
            f"{key[code]!r} vs {reading!r}"
        )
    key[code] = reading


def _record_excluded_code(
    key: Mapping[str, str], excluded_codes: set[str], code: str, path: Path
) -> None:
    if code in key:
        raise ValueError(
            f"Conflicting key assignment for code {code!r} in {path}: "
            f"{key[code]!r} vs excluded punctuation/unresolved"
        )
    excluded_codes.add(code)


def _assign_checked_key(
    key: dict[str, str], excluded_codes: set[str], code: str, value: str, path: Path
) -> None:
    if code in excluded_codes:
        raise ValueError(
            f"Conflicting key assignment for code {code!r} in {path}: "
            f"excluded punctuation/unresolved vs {value!r}"
        )
    _assign_unique_key(key, code, value, path)


def parse_pallotto_merged_key(path: Path) -> tuple[dict[str, str], dict[str, int]]:
    """Parse Biermann & Bosbach's 2018 merged Pallotto key (``DOC_R215_D1508_1508.txt``).

    Examples:
        >>> callable(parse_pallotto_merged_key)
        True
    """
    raw = _normalize_newlines(read_decode_text(path))
    _reject_html_response(raw, str(path))
    key: dict[str, str] = {}
    excluded_codes: set[str] = set()
    excluded_unresolved = 0
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            raise ValueError(f"Malformed Pallotto key row {s!r} in {path}")
        code, rhs = parts[0], parts[1].strip()
        if rhs.lower() == "null":
            _assign_checked_key(key, excluded_codes, code, "", path)
            continue
        norm = _norm_key_reading(rhs)
        if not norm:
            _record_excluded_code(key, excluded_codes, code, path)
            excluded_unresolved += 1
            continue
        _assign_checked_key(key, excluded_codes, code, norm, path)
    stats = _summarize_key_categories(key)
    stats["excluded_unresolved_entries"] = excluded_unresolved
    return key, stats


def _require_digit_codes(codes: Sequence[str], kind: str, path: Path) -> None:
    for code in codes:
        if not code.isdigit():
            raise ValueError(f"Unexpected non-digit {kind} code {code!r} in {path}")


def _add_lasry_row(
    key: dict[str, str],
    excluded_codes: set[str],
    codes: Sequence[str],
    rhs_clean: str,
    path: Path,
) -> int:
    if rhs_clean.upper() == "<NULL>":
        _require_digit_codes(codes, "null", path)
        for code in codes:
            _assign_checked_key(key, excluded_codes, code, "", path)
        return 0
    norm = _norm_key_reading(rhs_clean)
    if not norm:
        _require_digit_codes(codes, "excluded", path)
        for code in codes:
            _record_excluded_code(key, excluded_codes, code, path)
        return len(codes)
    _require_digit_codes(codes, "key", path)
    for code in codes:
        _assign_checked_key(key, excluded_codes, code, norm, path)
    return 0


def parse_lasry_decode_key(path: Path) -> tuple[dict[str, str], dict[str, int]]:
    """Parse a Lasry 2020 DECODE ``code|code - reading`` key (Nunzio 1736 or Acciaiuoli).

    Explicitly excludes punctuation-only rows (such as ``25 - ;``) rather than mapping
    punctuation silently to a null, rejects conflicting definitions across categories,
    and records excluded counts in the returned stats dict.

    Examples:
        >>> callable(parse_lasry_decode_key)
        True
    """
    raw = _normalize_newlines(read_decode_text(path))
    _reject_html_response(raw, str(path))
    key: dict[str, str] = {}
    excluded_codes: set[str] = set()
    excluded_punct = 0
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "<")) or " - " not in s:
            continue
        lhs, rhs = s.split(" - ", 1)
        codes = [c.strip() for c in lhs.split("|") if c.strip()]
        excluded_punct += _add_lasry_row(key, excluded_codes, codes, rhs.strip(), path)
    stats = _summarize_key_categories(key)
    stats["excluded_punctuation_entries"] = excluded_punct
    return key, stats


def _parse_str_dict_node(value: ast.expr, name: str) -> dict[str, str]:
    if not isinstance(value, ast.Dict):
        raise ValueError(f"Expected dict literal for {name} in Morosini key")
    out: dict[str, str] = {}
    for k_node, v_node in zip(value.keys, value.values, strict=True):
        if not (
            isinstance(k_node, ast.Constant)
            and isinstance(v_node, ast.Constant)
            and isinstance(k_node.value, str)
            and isinstance(v_node.value, str)
        ):
            raise ValueError(f"Unsupported non-string literal entry in {name} dictionary")
        if k_node.value in out:
            raise ValueError(f"Duplicate key {k_node.value!r} in {name} dictionary")
        out[k_node.value] = v_node.value
    return out


def _extract_dict_literal(tree: ast.Module, name: str) -> dict[str, str]:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return _parse_str_dict_node(node.value, name)
    raise ValueError(f"Missing literal dictionary {name!r} in Morosini Meister no. 40 source")


def parse_morosini_meister40_key(decrypt_py: Path) -> tuple[dict[str, str], dict[str, int]]:
    """Parse Meister (1906) no. 40 literal key tables via AST only (zero ``exec``).

    Extracts ``LET``, ``ALT``, and ``NOM`` strictly for Meister no. 40 (ignoring ``KEYB``/
    ``NOM_B``), encodes dotted middle digits with ``_MOROSINI_DOTTED``, adds explicit nulls
    ``8`` and ``80``..``89``, and excludes the two alternate-reading codes in ``ALT`` so
    every graded entry has a unique determinate reading.

    Examples:
        >>> callable(parse_morosini_meister40_key)
        True
    """
    tree = ast.parse(decrypt_py.read_text(encoding="utf-8"))
    let_map = _extract_dict_literal(tree, "LET")
    alt_map = _extract_dict_literal(tree, "ALT")
    nom_map = _extract_dict_literal(tree, "NOM")

    ambiguous = frozenset(alt_map)
    key: dict[str, str] = {"8": "", **{f"8{d}": "" for d in range(10)}}
    for reading, codes_str in let_map.items():
        norm = _norm_key_reading(reading)
        if not norm:
            continue
        for code in codes_str.split():
            if code in ambiguous:
                continue
            _assign_unique_key(key, code, norm, decrypt_py)
    for digits3, reading in nom_map.items():
        if len(digits3) != 3 or not digits3.isdigit():
            raise ValueError(f"Invalid Morosini dotted code {digits3!r} in {decrypt_py}")
        enc_code = digits3[0] + _MOROSINI_DOTTED[int(digits3[1])] + digits3[2]
        norm = _norm_key_reading(reading)
        if norm:
            _assign_unique_key(key, enc_code, norm, decrypt_py)
    stats = _summarize_key_categories(key)
    stats["excluded_alternate_entries"] = len(ambiguous)
    stats["dotted_nomenclator_entries"] = len(nom_map)
    return key, stats


def parse_acciaiuoli_onleaf_clerks(reading_md: Path) -> tuple[str, str, str]:
    """Extract the three contemporary on-leaf Secretariat decipherments (R197, R198, R199).

    Bracketed editorial insertions (``[esce]`` on R197 and ``[e]`` on R199, absent from
    the enciphered stream) are excluded so CER compares decoded cipher text strictly
    against the 912 unbracketed clerk characters (108 + 342 + 462).

    Examples:
        >>> callable(parse_acciaiuoli_onleaf_clerks)
        True
    """
    raw = _normalize_newlines(read_decode_text(reading_md))
    found: dict[str, str] = {}
    for m in _CLEAR_LEAF_RE.finditer(raw):
        rec_id = m.group(1)
        body = m.group(2)
        cleaned = re.sub(r"\[[^\]]*\]", " ", body)
        found[rec_id] = "".join(_ASCII_LETTERS_RE.findall(_fold_ascii(cleaned)))
    missing = [r for r in ("R197", "R198", "R199") if r not in found or not found[r]]
    if missing:
        raise ValueError(
            f"Missing Acciaiuoli on-leaf Secretariat decipherments {missing} in {reading_md}"
        )
    return found["R197"], found["R198"], found["R199"]


# === Corpus assembly and loaders ===


@define(frozen=True, slots=True)
class _SplitAssembly:
    train_passages: tuple[str, ...]
    val_passages: tuple[str, ...]
    eval_passages: tuple[str, ...]
    eval_record_groups: tuple[tuple[int, ...], ...]
    source_paths: tuple[str, ...]
    stats: Mapping[str, int]


def _sha16_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _verify_key_fp(
    key: Mapping[str, str], expected: tuple[int, str], label: str, path: Path
) -> None:
    fp = _sha16_text("\n".join(f"{c}={v}" for c, v in sorted(key.items())))
    if len(key) != expected[0] or fp != expected[1]:
        raise ValueError(
            f"Frozen {label} witness key mismatch in {path}: got ({len(key)}, {fp}), "
            f"expected {expected}"
        )


def _extract_filed_line_tokens(line_stripped: str) -> list[str]:
    body = line_stripped[:-1].strip()
    if not body or _LOWER_ASCII_RE.search(body):
        return []
    out: list[str] = []
    for tok in body.split():
        cleaned = tok if tok.isdigit() else _FILED_MARK_CLEAN_RE.sub("", tok)
        if cleaned.isdigit():
            out.append(cleaned)
    return out


def _extract_filed_sections(path: Path) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Parse Lasry's filed decipherment sections into ``(image_headers, code_tokens)``."""
    sections: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
    cur_meta: list[str] = []
    cur_toks: list[str] = []
    in_sec = False
    for raw in _normalize_newlines(read_decode_text(path)).splitlines():
        s = raw.strip()
        if s.startswith("################"):
            if in_sec:
                sections.append((tuple(cur_meta), tuple(cur_toks)))
            cur_meta, cur_toks, in_sec = [], [], True
        elif s.startswith("#IMAGE NAME:"):
            cur_meta.append(s)
        elif s.endswith("|"):
            cur_toks.extend(_extract_filed_line_tokens(s))
    if in_sec:
        sections.append((tuple(cur_meta), tuple(cur_toks)))
    return sections


def _align_filed_tokens_to_passages(
    passages: Sequence[str],
    filed_toks: Sequence[str],
    witness_key: Mapping[str, str],
) -> tuple[Counter[str], int, int]:
    """Count gradable filed tokens lying strictly inside aligned, unbroken passage spans."""
    f_str = "".join(filed_toks)
    p_str = "".join(passages)
    breaks: set[int] = set()
    p_cursor = 0
    for p in passages[:-1]:
        p_cursor += len(p)
        breaks.add(p_cursor)
    sm = SequenceMatcher(None, f_str, p_str, autojunk=False)
    f_to_p: list[int] = [-1] * len(f_str)
    matched_doc_digits = 0
    for blk in sm.get_matching_blocks():
        matched_doc_digits += blk.size
        for k in range(blk.size):
            f_to_p[blk.a + k] = blk.b + k
    counts: Counter[str] = Counter()
    pos = 0
    for tok in filed_toks:
        lo, hi = pos, pos + len(tok)
        pos = hi
        if tok not in witness_key:
            continue
        p0 = f_to_p[lo]
        if p0 < 0 or any(f_to_p[idx] != p0 + (idx - lo) for idx in range(lo, hi)):
            continue
        if any((p0 + off) in breaks for off in range(1, len(tok))):
            continue
        counts[tok] += 1
    return counts, matched_doc_digits, len(p_str) - matched_doc_digits


def _verify_filed_weight_fp(
    weights: Mapping[str, int],
    expected: tuple[int, str],
    label: str,
    path: Path,
) -> None:
    total = sum(weights.values())
    fp = _sha16_text("\n".join(f"{c}={v}" for c, v in sorted(weights.items())))
    if total != expected[0] or fp != expected[1]:
        raise ValueError(
            f"Frozen {label} filed shared-weight vector mismatch in {path}: "
            f"got ({total}, {fp}), expected {expected}"
        )


def _compute_filed_train_weights(
    filed_path: Path,
    root: Path,
    specs: Sequence[DecodeRecordSpec],
    witness_key: Mapping[str, str],
    *,
    expected_fp: tuple[int, str] | None = None,
    label: str = "",
    unclosed_eof_records: frozenset[str] = frozenset(),
) -> tuple[dict[str, int], dict[str, int]]:
    """Derive solver-independent shared training weights from Lasry's filed code boundaries."""
    sections = _extract_filed_sections(filed_path)
    counts: Counter[str] = Counter()
    aligned_digits = 0
    unaligned_digits = 0
    for sp in specs:
        if sp.split != "train":
            continue
        doc_path = root / "docs" / sp.doc_filename
        txt = _normalize_newlines(read_decode_text(doc_path))
        img_hdr = next(
            (ln.strip() for ln in txt.splitlines() if ln.strip().startswith("#IMAGE NAME:")),
            "",
        )
        matched_secs = [toks for meta, toks in sections if meta and meta[0] == img_hdr]
        if len(matched_secs) != 1:
            raise ValueError(
                f"Expected unique filed decipherment section for {sp.record_id} ({img_hdr!r}) "
                f"in {filed_path}, found {len(matched_secs)}"
            )
        parsed = parse_decode_diplomatic_text(
            txt,
            record_id=sp.record_id,
            source_name=str(doc_path),
            break_on_newline=False,
            break_on_double_space=False,
            alternative_policy="break",
            allow_unclosed_eof_cleartext=(sp.record_id in unclosed_eof_records),
        )
        rec_c, al_d, unal_d = _align_filed_tokens_to_passages(
            parsed.passages, matched_secs[0], witness_key
        )
        counts.update(rec_c)
        aligned_digits += al_d
        unaligned_digits += unal_d
    weights = {code: counts.get(code, 0) for code in witness_key}
    if expected_fp is not None:
        _verify_filed_weight_fp(weights, expected_fp, label or filed_path.name, filed_path)
    stats = {
        "filed_aligned_train_digits": aligned_digits,
        "filed_unaligned_train_digits": unaligned_digits,
        "filed_shared_witness_tokens": sum(weights.values()),
    }
    return weights, stats


def _verify_record_integrity(
    spec: DecodeRecordSpec, parsed: DiplomaticParseResult, path: Path
) -> None:
    if not parsed.passages or parsed.retained_digits <= 0:
        raise ValueError(
            f"Allowlisted DECODE record {spec.record_id} ({path}) has an empty cipher body"
        )
    if spec.expected_digits > 0 and parsed.retained_digits != spec.expected_digits:
        raise ValueError(
            f"DECODE record {spec.record_id} ({path}) digit count mismatch: "
            f"got {parsed.retained_digits}, expected {spec.expected_digits}"
        )
    if spec.expected_sha256_prefix:
        actual_fp = _sha16_text("\n".join(parsed.passages))
        if actual_fp != spec.expected_sha256_prefix:
            raise ValueError(
                f"DECODE record {spec.record_id} ({path}) canonical fingerprint mismatch: "
                f"got {actual_fp}, expected {spec.expected_sha256_prefix}"
            )


def _load_allowlisted_records(
    root: Path,
    specs: Sequence[DecodeRecordSpec],
    *,
    unclosed_eof_records: frozenset[str] = frozenset(),
) -> _SplitAssembly:
    docs_dir = root / "docs"
    by_split: dict[SplitRole, list[str]] = {"train": [], "val": [], "eval": []}
    eval_groups: list[tuple[int, ...]] = []
    src_paths: list[str] = []
    totals: dict[str, int] = {
        "cipher_rows": 0,
        "retained_digits": 0,
        "clean_digits": 0,
        "doubtful_digits": 0,
        "marked_digits": 0,
        "unknown_breaks": 0,
        "masked_alternatives": 0,
        "double_space_gaps": 0,
        "excluded_cleartext_tags": 0,
        "excluded_catchword_tags": 0,
        "excluded_angle_notes": 0,
        "excluded_tag_digits": 0,
        "unclosed_cleartext_tags": 0,
    }
    for spec in specs:
        doc_path = docs_dir / spec.doc_filename
        if not doc_path.is_file():
            raise FileNotFoundError(
                f"Missing allowlisted DECODE transcription {spec.record_id}: {doc_path} "
                "(see benchmarks/paper/REPRODUCE.md)"
            )
        parsed = parse_decode_diplomatic_text(
            read_decode_text(doc_path),
            record_id=spec.record_id,
            source_name=str(doc_path),
            break_on_newline=False,
            break_on_double_space=False,
            alternative_policy="break",
            allow_unclosed_eof_cleartext=(spec.record_id in unclosed_eof_records),
        )
        _verify_record_integrity(spec, parsed, doc_path)
        start_idx = len(by_split[spec.split])
        by_split[spec.split].extend(parsed.passages)
        if spec.split == "eval":
            grp = tuple(range(start_idx, len(by_split["eval"])))
            if not grp:
                raise ValueError(f"Empty eval passage group for {spec.record_id}")
            eval_groups.append(grp)
        src_paths.append(str(doc_path))
        for field_name in totals:
            totals[field_name] += int(getattr(parsed, field_name))

    train_p = tuple(by_split["train"])
    val_p = tuple(by_split["val"])
    eval_p = tuple(by_split["eval"])
    totals["train_runs"] = len(train_p)
    totals["val_runs"] = len(val_p)
    totals["eval_runs"] = len(eval_p)
    totals["train_glyphs"] = sum(len(x) for x in train_p)
    totals["val_glyphs"] = sum(len(x) for x in val_p)
    totals["eval_glyphs"] = sum(len(x) for x in eval_p)
    totals["distinct_atomic_glyphs"] = len(set("".join((*train_p, *val_p, *eval_p))))
    return _SplitAssembly(
        train_passages=train_p,
        val_passages=val_p,
        eval_passages=eval_p,
        eval_record_groups=tuple(eval_groups),
        source_paths=tuple(src_paths),
        stats=totals,
    )


def _resolve_existing_file(candidates: Sequence[Path], label: str) -> Path:
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Missing {label}: expected one of {', '.join(str(p) for p in candidates)} "
        "(see benchmarks/paper/REPRODUCE.md)"
    )


def load_pallotto_1628(
    *,
    pallotto_dir: Path | None = None,
    sources_dir: Path | None = None,
) -> HistoricalDataset:
    """Load Pallotto 1628 (BAV Barb. lat. 6956, 13 clean DECODE dispatches, hidden cuts).

    Excludes R219 (1629) and low-quality R229/R230 before fitting. Whole-dispatch split:
    R215-218 and R220-225 train, R226-227 val, R228 eval. Grades against Biermann &
    Bosbach's 2018 merged key (124 entries: nulls 1/8, 63 two-digit, 59 three-digit).

    Examples:
        >>> callable(load_pallotto_1628)
        True
    """
    from .historical import HistoricalDataset

    root = resolve_pallotto_1628_dir(sources_dir) if pallotto_dir is None else pallotto_dir
    asm = _load_allowlisted_records(root, PALLOTTO_1628_RECORDS)
    key_path = _resolve_existing_file(
        (
            root / "witness_key" / "DOC_R215_D1508_1508.txt",
            root / "docs" / "DOC_R215_D1508_1508.txt",
        ),
        "Pallotto 1628 merged witness key",
    )
    w_key, k_stats = parse_pallotto_merged_key(key_path)
    _verify_key_fp(w_key, _PALLOTTO_KEY_FP, "Pallotto 1628", key_path)
    return HistoricalDataset(
        name="pallotto_1628",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=asm.train_passages,
        val_passages=asm.val_passages,
        eval_passages=asm.eval_passages,
        symbol_table={str(d): str(d) for d in range(10)},
        witness_key=w_key,
        witness_plain_text=None,
        source_paths=(*asm.source_paths, str(key_path)),
        realized_stats={**asm.stats, **k_stats, "excluded_records": "R219,R229,R230"},
    )


def load_nunzio_1736(
    *,
    nunzio_dir: Path | None = None,
    sources_dir: Path | None = None,
) -> HistoricalDataset:
    """Load Nunzio 1736 / Guiccioli (AAV Spagna 423, 11 DECODE dispatches, hidden cuts).

    Whole-dispatch split: R26 and R179-185 train, R186 val, R187-188 eval. Grades against
    George Lasry's 2020 filed key ASV-S423 (60 determinate entries: null 7 plus 59
    two-digit codes, explicitly excluding punctuation 25=; and noting 167 unvalued
    four-digit nomenclator groups).

    Examples:
        >>> callable(load_nunzio_1736)
        True
    """
    from .historical import HistoricalDataset

    root = resolve_nunzio_1736_dir(sources_dir) if nunzio_dir is None else nunzio_dir
    asm = _load_allowlisted_records(
        root, NUNZIO_1736_RECORDS, unclosed_eof_records=frozenset({"R182"})
    )
    key_path = _resolve_existing_file(
        (
            root / "witness_key" / "DOC_R26_D3291_3291.txt",
            root / "witness_key" / "decode" / "keep" / "lasry_key_S423.txt",
        ),
        "Nunzio 1736 Lasry witness key",
    )
    w_key, k_stats = parse_lasry_decode_key(key_path)
    _verify_key_fp(w_key, _NUNZIO_KEY_FP, "Nunzio 1736", key_path)
    filed_path = _resolve_existing_file(
        (root / "witness_key" / "DOC_R26_D3290_3290.txt", root / "docs" / "DOC_R26_D3290_3290.txt"),
        "Nunzio 1736 Lasry filed decipherment",
    )
    filed_weights, filed_stats = _compute_filed_train_weights(
        filed_path,
        root,
        NUNZIO_1736_RECORDS,
        w_key,
        expected_fp=_NUNZIO_FILED_WEIGHT_FP,
        label="Nunzio 1736",
        unclosed_eof_records=frozenset({"R182"}),
    )
    return HistoricalDataset(
        name="nunzio_1736",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=asm.train_passages,
        val_passages=asm.val_passages,
        eval_passages=asm.eval_passages,
        symbol_table={str(d): str(d) for d in range(10)},
        witness_key=w_key,
        witness_plain_text=None,
        source_paths=(*asm.source_paths, str(key_path), str(filed_path)),
        realized_stats={
            **asm.stats,
            **k_stats,
            **filed_stats,
            "unvalued_4digit_nomenclator_types": 167,
            "shared_weight_source": "lasry_filed_D3290_aligned",
        },
        witness_opaque_code_prefixes=(("1", 4),),
        witness_opaque_codes=frozenset({"25"}),
        witness_shared_code_weights=filed_weights,
    )


def load_acciaiuoli_1757(
    *,
    acciaiuoli_dir: Path | None = None,
    sources_dir: Path | None = None,
) -> HistoricalDataset:
    """Load Acciaiuoli 1758-60 (AAV Portogallo 117, 8 DECODE dispatches, hidden cuts).

    Whole-dispatch split: R25, R195, R200, R201 train; R196 val; R197-199 eval (the three
    on-leaf contemporary Secretariat decipherments). Grades both key accuracy against
    George Lasry's 2020 filed base key (65 entries: null 6 plus 64 two-digit codes) and
    leaf-grouped held-out orthographic CER across R197, R198, and R199 (zero cross-leaf
    edits).

    Examples:
        >>> callable(load_acciaiuoli_1757)
        True
    """
    from .historical import HistoricalDataset

    root = resolve_acciaiuoli_1757_dir(sources_dir) if acciaiuoli_dir is None else acciaiuoli_dir
    asm = _load_allowlisted_records(root, ACCIAIUOLI_1757_RECORDS)
    key_path = _resolve_existing_file(
        (root / "witness_key" / "DOC_R25_D3232_3232.txt", root / "docs" / "DOC_R25_D3232_3232.txt"),
        "Acciaiuoli Lasry base witness key",
    )
    reading_path = _resolve_existing_file(
        (root / "witness_key" / "READING.md",),
        "Acciaiuoli on-leaf clerk decipherment witness",
    )
    w_key, k_stats = parse_lasry_decode_key(key_path)
    _verify_key_fp(w_key, _ACCIAIUOLI_KEY_FP, "Acciaiuoli 1758-60", key_path)
    clerk_leaves = parse_acciaiuoli_onleaf_clerks(reading_path)
    clerk_fp = _sha16_text("\n".join(clerk_leaves))
    if (
        tuple(len(c) for c in clerk_leaves) != _ACCIAIUOLI_CLERK_FP[0]
        or clerk_fp != _ACCIAIUOLI_CLERK_FP[1]
    ):
        raise ValueError(
            f"Frozen Acciaiuoli clerk witness mismatch in {reading_path}: "
            f"got ({tuple(len(c) for c in clerk_leaves)}, {clerk_fp}), "
            f"expected {_ACCIAIUOLI_CLERK_FP}"
        )
    if len(asm.eval_record_groups) != len(clerk_leaves):
        raise ValueError(
            f"Acciaiuoli eval leaf groups ({len(asm.eval_record_groups)}) != "
            f"on-leaf clerk plaintexts ({len(clerk_leaves)})"
        )
    filed_path = _resolve_existing_file(
        (root / "witness_key" / "DOC_R25_D3231_3231.txt", root / "docs" / "DOC_R25_D3231_3231.txt"),
        "Acciaiuoli 1758-60 Lasry filed decipherment",
    )
    filed_weights, filed_stats = _compute_filed_train_weights(
        filed_path,
        root,
        ACCIAIUOLI_1757_RECORDS,
        w_key,
        expected_fp=_ACCIAIUOLI_FILED_WEIGHT_FP,
        label="Acciaiuoli 1758-60",
    )
    return HistoricalDataset(
        name="acciaiuoli_1757",
        grade="B",
        language="it",
        boundaries="hidden",
        max_code_length=4,
        max_unit_length=4,
        train_passages=asm.train_passages,
        val_passages=asm.val_passages,
        eval_passages=asm.eval_passages,
        symbol_table={str(d): str(d) for d in range(10)},
        witness_key=w_key,
        witness_plain_text=None,
        witness_plain_passages=clerk_leaves,
        witness_plain_passage_groups=asm.eval_record_groups,
        source_paths=(*asm.source_paths, str(key_path), str(reading_path), str(filed_path)),
        realized_stats={
            **asm.stats,
            **k_stats,
            **filed_stats,
            "unvalued_4digit_nomenclator_types": 107,
            "witness_plain_leaves": len(clerk_leaves),
            "witness_plain_chars": sum(len(x) for x in clerk_leaves),
            "clerk_bracket_policy": "exclude_editorial_brackets",
            "shared_weight_source": "lasry_filed_D3231_aligned",
        },
        witness_opaque_code_prefixes=(("2", 4),),
        witness_opaque_forbidden_inner="6",
        witness_shared_code_weights=filed_weights,
    )
