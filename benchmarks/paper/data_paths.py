"""Standard data-directory resolvers and local input readiness checks for paper benchmarks.

Resolves external corpora and historical transcriptions cleanly from ``CIPHER_LAB_DATA_DIR``
(or per-dataset environment overrides), with backwards-compatible fallbacks to existing local
development layouts. Never bundles or downloads third-party or custodian-held corpora.

File map:
- Typed records & constants: ``AccessTier``, ``InputStatus``, upstream source URLs.
- Dynamic path resolvers: call-time resolution for Grade A, Grade B/C, and reference corpora.
- Input readiness & job requirements: ``check_local_inputs``, ``missing_inputs_for_job``,
  ``format_input_check_report``.
"""

from __future__ import annotations

import os
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Literal

from attrs import define

# === Typed records and constants ===

type AccessTier = Literal["open", "decode"]

_HISTCORP_ZENODO_10013189: Final[str] = "https://zenodo.org/records/10013189/files"
_HISTCORP_ZENODO_10017218: Final[str] = "https://zenodo.org/records/10017218/files"
_CYPHERSOLVER_RAW: Final[str] = "https://raw.githubusercontent.com/dbourdeau/cyphersolver/main"

URL_LAMPETER: Final[str] = f"{_HISTCORP_ZENODO_10013189}/english-lampeter-txt.zip?download=1"
URL_GERMANC: Final[str] = f"{_HISTCORP_ZENODO_10013189}/german-GerManC-txt.zip?download=1"
URL_FRENCH_PARIS: Final[str] = f"{_HISTCORP_ZENODO_10013189}/french-paris-txt.zip?download=1"
URL_ITALIAN_GUTENBERG: Final[str] = (
    f"{_HISTCORP_ZENODO_10017218}/italian-gutenberg-txt.zip?download=1"
)
URL_LATIN_LIBRARY: Final[str] = (
    "https://github.com/cltk/lat_text_latin_library/archive/refs/heads/master.zip"
)
URL_NAIBBE_REPO: Final[str] = "https://github.com/greshko/naibbe-cipher"
URL_SANUDO_VOL1: Final[str] = (
    "https://archive.org/download/idiariidimarinos01sanu/idiariidimarinos01sanu_djvu.txt"
)
URL_BRANICKI_REPO: Final[str] = "https://github.com/prabal-rje/branicki-1757"
URL_BIGLIA_1565: Final[str] = f"{_CYPHERSOLVER_RAW}/targets/biglia1565/transcription.txt"
URL_CEVA_WITNESS_KEY: Final[str] = f"{_CYPHERSOLVER_RAW}/targets/ceva1632/cipher.py"
URL_ZODIAC_408: Final[str] = (
    "https://gist.githubusercontent.com/kylebgorman/5d1ca713b7e288f89db8ef174347b7be/raw/z408.py"
)
URL_DECODE_R31: Final[str] = "https://de-crypt.org/decrypt-web/RecordsView/31"
URL_DECODE_R75: Final[str] = "https://de-crypt.org/decrypt-web/RecordsView/75"
URL_COPIALE: Final[str] = (
    "https://www.su.se/english/research/research-catalogue/research-projects/d/"
    "decipherment-of-historical-manuscripts/the-copiale-cipher"
)
URL_BORG: Final[str] = (
    "https://www.su.se/english/research/research-catalogue/research-projects/d/"
    "decipherment-of-historical-manuscripts/the-borg-cipher"
)
URL_ENGLISH_MODERN: Final[str] = "https://wortschatz.uni-leipzig.de/en/download/English"
URL_GOERTZ_R4350: Final[str] = "https://de-crypt.org/decrypt-web/RecordsView/4350"
URL_PALLOTTO_1628: Final[str] = "https://de-crypt.org/decrypt-web/RecordsView/215"
URL_NUNZIO_1736: Final[str] = "https://de-crypt.org/decrypt-web/RecordsView/26"
URL_ACCIAIUOLI_1757: Final[str] = "https://de-crypt.org/decrypt-web/RecordsView/25"
URL_MOROSINI_MEISTER40: Final[str] = f"{_CYPHERSOLVER_RAW}/targets/morosini1588/decrypt.py"

_REF_TAG_TO_INPUT_KEY: Final[Mapping[str, str]] = {
    "english_lampeter_100k": "lampeter",
    "english_modern_100k": "english_modern",
    "german_germanc_100k": "germanc",
    "italian_tuscan_100k": "italian_tuscan",
    "italian_tuscan_1k": "italian_tuscan",
    "italian_sanudo_100k": "italian_sanudo",
    "french_historical_100k": "french_historical",
    "latin_library_100k": "latin_zip",
}

_HIST_REGIME_TO_INPUT_KEYS: Final[Mapping[str, tuple[str, ...]]] = {
    "morosini": ("branicki", "morosini_meister40"),
    "ceva": ("branicki", "ceva_witness_key"),
    "ceva_francia346": ("branicki", "ceva_witness_key"),
    "francia32": ("branicki",),
    "pallotto_1628": ("pallotto_1628",),
    "nunzio_1736": ("nunzio_1736",),
    "acciaiuoli_1757": ("acciaiuoli_1757",),
    "sforza_r5488": ("branicki",),
    "sforza_r5579": ("branicki",),
    "bazin": ("branicki",),
    "zodiac_408": ("zodiac_408",),
    "copiale": ("copiale",),
    "borg": ("borg",),
    "sforza_r5521_p2": ("branicki",),
    "cosimo_1538": ("branicki",),
    "branicki_446": ("branicki",),
    "biglia": ("biglia_1565",),
    "goertz_r4350": ("goertz_r4350",),
}


@define(frozen=True, slots=True)
class InputStatus:
    """Readiness status and provenance pointer for one external benchmark input.

    Examples:
        >>> st = InputStatus(
        ...     key="lampeter",
        ...     label="Lampeter English",
        ...     tier="open",
        ...     profiles=("smoke", "mini", "candidate-c"),
        ...     ready=True,
        ...     resolved_path=Path("/tmp/lampeter"),
        ...     source_url=URL_LAMPETER,
        ...     license_note="CC BY-NC-SA 3.0",
        ... )
        >>> st.ready and st.tier == "open"
        True
    """

    key: str
    label: str
    tier: AccessTier
    profiles: tuple[str, ...]
    ready: bool
    resolved_path: Path
    source_url: str
    license_note: str


# === Dynamic path resolvers ===


def _env_path(var_name: str) -> Path | None:
    raw = os.environ.get(var_name, "").strip()
    return Path(raw).expanduser() if raw else None


def _data_root() -> Path | None:
    return _env_path("CIPHER_LAB_DATA_DIR")


def _sources_root(sources_dir: Path | None = None) -> Path:
    if sources_dir is not None:
        return sources_dir
    env = _env_path("CIPHER_LAB_SOURCES_DIR")
    return env if env is not None else Path.home() / ".local" / "share" / "cipher-lab" / "sources"


def _has_txt_files(directory: Path) -> bool:
    return directory.is_dir() and any(p.stat().st_size > 0 for p in directory.glob("*.txt"))


def _latin_zip_ready(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
    except zipfile.BadZipFile:
        return False
    return "lat_text_latin_library-master/caesar/gall1.txt" in names


def _first_txt_dir(candidates: Sequence[Path], fallback: Path) -> Path:
    for cand in candidates:
        if _has_txt_files(cand):
            return cand
    return fallback


def _first_file(candidates: Sequence[Path], fallback: Path) -> Path:
    for cand in candidates:
        if cand.is_file():
            return cand
    return fallback


def _first_dir(candidates: Sequence[Path], fallback: Path) -> Path:
    for cand in candidates:
        if cand.is_dir():
            return cand
    return fallback


def _data_subdirs(*relative_parts: tuple[str, ...]) -> list[Path]:
    root = _data_root()
    if root is None:
        return []
    return [root.joinpath(*parts) for parts in relative_parts]


def resolve_lampeter_dir() -> Path:
    """Resolve the Lampeter English ``*.txt`` directory at call time.

    Examples:
        >>> isinstance(resolve_lampeter_dir(), Path)
        True
    """
    explicit = _env_path("CIPHER_LAB_LAMPETER_DIR")
    if explicit is not None:
        return explicit
    data_cands = _data_subdirs(
        ("histcorp", "english", "lampeter", "txt"),
        ("english", "lampeter", "txt"),
        ("lampeter",),
    )
    if data_cands:
        return _first_txt_dir(data_cands, data_cands[0])
    return _sources_root() / "histcorp-english-lampeter-20261102" / "english" / "lampeter" / "txt"


def resolve_germanc_dir(sources_dir: Path | None = None) -> Path:
    """Resolve the GerManC German ``*.txt`` directory at call time.

    Examples:
        >>> isinstance(resolve_germanc_dir(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_GERMANC_DIR")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("histcorp", "german", "GerManC", "txt"),
            ("german", "GerManC", "txt"),
            ("germanc",),
        )
        if data_cands:
            return _first_txt_dir(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "histcorp-german-germanc-20261102" / "german" / "GerManC" / "txt",
        src / "histcorp" / "german" / "GerManC" / "txt",
        src / "german" / "GerManC" / "txt",
    )
    return _first_txt_dir(legacy_cands, legacy_cands[0])


def resolve_latin_zip(sources_dir: Path | None = None) -> Path:
    """Resolve the CLTK Latin Library ``master.zip`` archive path at call time.

    Examples:
        >>> isinstance(resolve_latin_zip(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_LATIN_ZIP")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("latin", "lat_text_latin_library-master.zip"),
            ("lat_text_latin_library-master.zip",),
        )
        if data_cands:
            return _first_file(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "corpus-latin-library-cltk-20261110" / "lat_text_latin_library-master.zip",
        src / "latin" / "lat_text_latin_library-master.zip",
    )
    return _first_file(legacy_cands, legacy_cands[0])


def resolve_naibbe_dir() -> Path:
    """Resolve the Greshko Naibbe Pliny input directory at call time.

    Examples:
        >>> isinstance(resolve_naibbe_dir(), Path)
        True
    """
    explicit = _env_path("CIPHER_LAB_NAIBBE_DIR")
    if explicit is not None:
        return explicit
    data_cands = _data_subdirs(("naibbe",))
    if data_cands:
        return _first_dir(data_cands, data_cands[0])
    return Path.home() / ".cache" / "cipher-lab" / "naibbe-inputs"


def resolve_italian_tuscan_dir(sources_dir: Path | None = None) -> Path:
    """Resolve the HistCorp Italian Gutenberg ``*.txt`` directory at call time.

    Examples:
        >>> isinstance(resolve_italian_tuscan_dir(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_ITALIAN_TUSCAN_DIR")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("histcorp", "italian", "gutenberg", "txt"),
            ("italian", "gutenberg", "txt"),
            ("italian_tuscan",),
        )
        if data_cands:
            return _first_txt_dir(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "histcorp-italian-gutenberg-20261102" / "italian" / "gutenberg" / "txt",
        src / "histcorp" / "italian" / "gutenberg" / "txt",
        src / "italian" / "gutenberg" / "txt",
    )
    return _first_txt_dir(legacy_cands, legacy_cands[0])


def resolve_italian_sanudo_dir(sources_dir: Path | None = None) -> Path:
    """Resolve the Venetian Marino Sanudo *I Diarii* ``*.txt`` directory at call time.

    Examples:
        >>> isinstance(resolve_italian_sanudo_dir(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_ITALIAN_SANUDO_DIR")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(("sanudo",), ("sanudo", "words"), ("italian_sanudo",))
        if data_cands:
            return _first_txt_dir(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "corpus-sanudo-diarii-20261110" / "raw",
        src / "sanudo",
        src / "corpus-sanudo-diarii-20261110" / "derived" / "words",
    )
    return _first_txt_dir(legacy_cands, legacy_cands[0])


def resolve_french_hist_dir(sources_dir: Path | None = None) -> Path:
    """Resolve the HistCorp French Paris ``*.txt`` directory at call time.

    Examples:
        >>> isinstance(resolve_french_hist_dir(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_FRENCH_HIST_DIR")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("histcorp", "french", "paris", "txt"),
            ("french", "paris", "txt"),
            ("french_historical",),
        )
        if data_cands:
            return _first_txt_dir(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "histcorp-french-paris-20261102" / "french" / "paris" / "txt",
        src / "histcorp" / "french" / "paris" / "txt",
        src / "french" / "paris" / "txt",
    )
    return _first_txt_dir(legacy_cands, legacy_cands[0])


def resolve_branicki_dir() -> Path:
    """Resolve the ``branicki-1757`` public transcription checkout at call time.

    Examples:
        >>> isinstance(resolve_branicki_dir(), Path)
        True
    """
    explicit = _env_path("CIPHER_LAB_BRANICKI_DIR")
    if explicit is not None:
        return explicit
    data_cands = _data_subdirs(("branicki-1757",))
    if data_cands:
        return _first_dir(data_cands, data_cands[0])
    return Path.home() / ".local" / "share" / "cipher-lab" / "branicki-1757"


def resolve_biglia_file(sources_dir: Path | None = None) -> Path:
    """Resolve the Biglia 1565 cipher transcription file at call time.

    Examples:
        >>> isinstance(resolve_biglia_file(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_BIGLIA_FILE")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("cyphersolver", "biglia1565", "transcription.txt"),
            ("biglia1565", "transcription.txt"),
            ("biglia1565", "letter2.txt"),
        )
        if data_cands:
            return _first_file(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "cipher-biglia1565-solver-20261111" / "letter2.txt",
        src / "cyphersolver" / "biglia1565" / "transcription.txt",
    )
    return _first_file(legacy_cands, legacy_cands[0])


def resolve_ceva_witness_key_file(sources_dir: Path | None = None) -> Path:
    """Resolve Lasry's published Ceva 1632 witness ``cipher.py`` at call time.

    Examples:
        >>> isinstance(resolve_ceva_witness_key_file(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_CEVA_KEY_FILE")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("cyphersolver", "ceva1632", "cipher.py"),
            ("ceva1632", "cipher.py"),
        )
        if data_cands:
            return _first_file(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "cipher-ceva1632-cyphersolver-20261110" / "cipher.py",
        src / "cyphersolver" / "ceva1632" / "cipher.py",
    )
    return _first_file(legacy_cands, legacy_cands[0])


def resolve_zodiac408_file(sources_dir: Path | None = None) -> Path:
    """Resolve Kyle Gorman's Zodiac-408 ``z408.py`` benchmark script at call time.

    Examples:
        >>> isinstance(resolve_zodiac408_file(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_ZODIAC408_FILE")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(("zodiac", "z408.py"), ("z408.py",))
        if data_cands:
            return _first_file(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "cipher-z408-gorman-20261102" / "z408.py",
        src / "zodiac" / "z408.py",
    )
    return _first_file(legacy_cands, legacy_cands[0])


def resolve_decode_r31_file(sources_dir: Path | None = None) -> Path:
    """Resolve the custodian-held DECODE Morosini R31 transcription file at call time.

    Examples:
        >>> isinstance(resolve_decode_r31_file(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_MOROSINI_R31_FILE")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(("decode", "R31.txt"))
        if data_cands:
            return _first_file(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "cipher-morosini1588-solver-20261111" / "R31.txt",
        src / "decode" / "R31.txt",
    )
    return _first_file(legacy_cands, legacy_cands[0])


def resolve_decode_r75_file(sources_dir: Path | None = None) -> Path:
    """Resolve the custodian-held DECODE Ceva R75 transcription file at call time.

    Examples:
        >>> isinstance(resolve_decode_r75_file(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_CEVA_R75_FILE")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(("decode", "R75.txt"))
        if data_cands:
            return _first_file(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "cipher-ceva1632-solver-20261111" / "R75.txt",
        src / "decode" / "R75.txt",
    )
    return _first_file(legacy_cands, legacy_cands[0])


def resolve_copiale_dir(sources_dir: Path | None = None) -> Path:
    """Resolve the Stockholm University Copiale cipher directory at call time.

    Examples:
        >>> isinstance(resolve_copiale_dir(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_COPIALE_DIR")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(("copiale",))
        if data_cands:
            return _first_dir(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "cipher-copiale-su-20261102",
        src / "copiale",
    )
    return _first_dir(legacy_cands, legacy_cands[0])


def resolve_borg_dir(sources_dir: Path | None = None) -> Path:
    """Resolve the Stockholm University Borg cipher directory at call time.

    Examples:
        >>> isinstance(resolve_borg_dir(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_BORG_DIR")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(("borg",))
        if data_cands:
            return _first_dir(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "cipher-borg-su-20261102",
        src / "borg",
    )
    return _first_dir(legacy_cands, legacy_cands[0])


def resolve_english_modern_file(sources_dir: Path | None = None) -> Path:
    """Resolve the Leipzig English Wikipedia 2016 1M sentences file at call time.

    Examples:
        >>> isinstance(resolve_english_modern_file(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_ENGLISH_MODERN_FILE")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("leipzig", "eng_wikipedia_2016_1M-sentences.txt"),
            ("leipzig", "eng_wikipedia_2016_1M", "eng_wikipedia_2016_1M-sentences.txt"),
            ("english_modern", "eng_wikipedia_2016_1M-sentences.txt"),
        )
        if data_cands:
            return _first_file(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src
        / "leipzig-english-wikipedia"
        / "eng_wikipedia_2016_1M"
        / "eng_wikipedia_2016_1M-sentences.txt",
        src / "leipzig" / "eng_wikipedia_2016_1M-sentences.txt",
    )
    return _first_file(legacy_cands, legacy_cands[0])


def resolve_goertz_r4350_file(sources_dir: Path | None = None) -> Path:
    """Resolve the Görtz 1717 (DECODE R4350) transcription file at call time.

    Examples:
        >>> isinstance(resolve_goertz_r4350_file(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_GOERTZ_FILE")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("decode", "R4350.txt"),
            ("goertz", "R4350.txt"),
        )
        if data_cands:
            return _first_file(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "cipher-goertz1717-solver-20261111" / "R4350.txt",
        src / "decode" / "R4350.txt",
    )
    return _first_file(legacy_cands, legacy_cands[0])


def resolve_pallotto_1628_dir(sources_dir: Path | None = None) -> Path:
    """Resolve the Pallotto 1628 (BAV Barb. lat. 6956, DECODE R215-228) directory.

    Examples:
        >>> isinstance(resolve_pallotto_1628_dir(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_PALLOTTO_DIR")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("decode", "pallotto_1628"),
            ("pallotto_1628",),
        )
        if data_cands:
            return _first_dir(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "decode-groupb-20261209" / "pallotto_1628",
        src / "decode" / "pallotto_1628",
    )
    return _first_dir(legacy_cands, legacy_cands[0])


def resolve_nunzio_1736_dir(sources_dir: Path | None = None) -> Path:
    """Resolve the Nunzio 1736 / Guiccioli (AAV Spagna 423, DECODE R26/R179-188) directory.

    Examples:
        >>> isinstance(resolve_nunzio_1736_dir(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_NUNZIO1736_DIR")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("decode", "nunzio_1736"),
            ("nunzio_1736",),
        )
        if data_cands:
            return _first_dir(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "decode-groupb-20261209" / "nunzio_1736",
        src / "decode" / "nunzio_1736",
    )
    return _first_dir(legacy_cands, legacy_cands[0])


def resolve_acciaiuoli_1757_dir(sources_dir: Path | None = None) -> Path:
    """Resolve the Acciaiuoli 1758-60 (AAV Portogallo 117, DECODE R25/R195-201) directory.

    Examples:
        >>> isinstance(resolve_acciaiuoli_1757_dir(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_ACCIAIUOLI_DIR")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("decode", "acciaiuoli_1757"),
            ("acciaiuoli_1757",),
        )
        if data_cands:
            return _first_dir(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "decode-groupb-20261209" / "acciaiuoli_1757",
        src / "decode" / "acciaiuoli_1757",
    )
    return _first_dir(legacy_cands, legacy_cands[0])


def resolve_morosini_meister40_file(sources_dir: Path | None = None) -> Path:
    """Resolve the Morosini Meister no. 40 witness key file (``decrypt.py``) at call time.

    Examples:
        >>> isinstance(resolve_morosini_meister40_file(), Path)
        True
    """
    if sources_dir is None:
        explicit = _env_path("CIPHER_LAB_MOROSINI_MEISTER40_FILE")
        if explicit is not None:
            return explicit
        data_cands = _data_subdirs(
            ("morosini1588", "decrypt.py"),
            ("cyphersolver", "targets", "morosini1588", "decrypt.py"),
            ("decode", "morosini_key", "witness_key", "decrypt.py"),
        )
        if data_cands:
            return _first_file(data_cands, data_cands[0])
    src = _sources_root(sources_dir)
    legacy_cands = (
        src / "decode-groupb-20261209" / "morosini_key" / "witness_key" / "decrypt.py",
        src / "morosini1588" / "decrypt.py",
    )
    return _first_file(legacy_cands, legacy_cands[0])


# === Input readiness and job requirements ===


_PALLOTTO_ALLOWLIST_DOCS: Final[tuple[str, ...]] = (
    "DOC_R215_D1504_1504.txt",
    "DOC_R216_D1475_1475.txt",
    "DOC_R217_D1480_1480.txt",
    "DOC_R218_D1481_1481.txt",
    "DOC_R220_D1483_1483.txt",
    "DOC_R221_D1484_1484.txt",
    "DOC_R222_D1485_1485.txt",
    "DOC_R223_D1486_1486.txt",
    "DOC_R224_D1467_1467.txt",
    "DOC_R225_D1468_1468.txt",
    "DOC_R226_D1827_1827.txt",
    "DOC_R227_D1469_1469.txt",
    "DOC_R228_D1862_1862.txt",
)

_NUNZIO_ALLOWLIST_DOCS: Final[tuple[str, ...]] = (
    "DOC_R26_D1635_1635.txt",
    "DOC_R179_D1621_1621.txt",
    "DOC_R180_D1613_1613.txt",
    "DOC_R181_D1615_1615.txt",
    "DOC_R182_D1620_1620.txt",
    "DOC_R183_D1622_1622.txt",
    "DOC_R184_D1617_1617.txt",
    "DOC_R185_D1618_1618.txt",
    "DOC_R186_D1623_1623.txt",
    "DOC_R187_D1619_1619.txt",
    "DOC_R188_D1637_1637.txt",
)

_ACCIAIUOLI_ALLOWLIST_DOCS: Final[tuple[str, ...]] = (
    "DOC_R25_D1656_1656.txt",
    "DOC_R195_D1657_1657.txt",
    "DOC_R196_D1658_1658.txt",
    "DOC_R197_D1659_1659.txt",
    "DOC_R198_D1660_1660.txt",
    "DOC_R199_D1661_1661.txt",
    "DOC_R200_D1662_1662.txt",
    "DOC_R201_D1663_1663.txt",
)


def _decode_dir_ready(
    root: Path, doc_names: Sequence[str], witness_candidates: Sequence[Path]
) -> bool:
    docs_dir = root / "docs"
    has_docs = all((docs_dir / name).is_file() for name in doc_names)
    has_witness = any(cand.is_file() for cand in witness_candidates)
    return has_docs and has_witness


def _pallotto_1628_ready(path: Path) -> bool:
    return _decode_dir_ready(
        path,
        _PALLOTTO_ALLOWLIST_DOCS,
        (
            path / "witness_key" / "DOC_R215_D1508_1508.txt",
            path / "docs" / "DOC_R215_D1508_1508.txt",
        ),
    )


def _nunzio_1736_ready(path: Path) -> bool:
    has_base = _decode_dir_ready(
        path,
        _NUNZIO_ALLOWLIST_DOCS,
        (
            path / "witness_key" / "DOC_R26_D3291_3291.txt",
            path / "witness_key" / "decode" / "keep" / "lasry_key_S423.txt",
        ),
    )
    has_filed = (path / "witness_key" / "DOC_R26_D3290_3290.txt").is_file() or (
        path / "docs" / "DOC_R26_D3290_3290.txt"
    ).is_file()
    return has_base and has_filed


def _acciaiuoli_1757_ready(path: Path) -> bool:
    has_base = _decode_dir_ready(
        path,
        _ACCIAIUOLI_ALLOWLIST_DOCS,
        (path / "witness_key" / "DOC_R25_D3232_3232.txt", path / "docs" / "DOC_R25_D3232_3232.txt"),
    )
    has_filed = (path / "witness_key" / "DOC_R25_D3231_3231.txt").is_file() or (
        path / "docs" / "DOC_R25_D3231_3231.txt"
    ).is_file()
    return has_base and (path / "witness_key" / "READING.md").is_file() and has_filed


def _naibbe_ready(path: Path) -> bool:
    has_ct = (path / "nathist_output_ciphertext.txt").is_file()
    has_pt = (path / "nathist_pre_encryption_respaced_plaintext.txt").is_file()
    has_tbl = (path / "naibbe_tables.csv").is_file() or (path / "naibbe_tables.json").is_file()
    return has_ct and has_pt and has_tbl


def _branicki_ready(path: Path) -> bool:
    sforza_t = path / "sforza-160-records" / "transcription"
    fr346_t = path / "francia-346-full" / "transcription"
    required = (
        path / "bazin-1573" / "transcription.txt",
        path / "transcription_446.txt",
        path / "cosimo-1537" / "transcription" / "R4039_digits.txt",
        path / "morosini-1587" / "transcription" / "R31_digits.txt",
        path / "morosini-1587" / "key_check.tsv",
        path / "francia-32" / "transcription",
        path / "francia-32" / "records" / "r5613.md",
        path / "francia-32" / "records" / "r5621.md",
        sforza_t / "R5521_p2_signs.txt",
        fr346_t / "R75_f081r_digits.txt",
        fr346_t / "R75_f081v_digits.txt",
        fr346_t / "R5635_f205r_digits.txt",
    )
    has_r5488 = sforza_t.is_dir() and any(sforza_t.glob("R5488_p*_signs.txt"))
    has_r5579 = sforza_t.is_dir() and any(sforza_t.glob("R5579_p*_signs.txt"))
    return all(p.exists() for p in required) and has_r5488 and has_r5579


def _copiale_ready(path: Path) -> bool:
    return (path / "copiale-transcription.txt").is_file() and (
        path / "copiale-deciphered.txt"
    ).is_file()


def _borg_ready(path: Path) -> bool:
    return (path / "transcription-0001r-0204v.txt").is_file() and (
        path / "corrected-Latin-translation.txt"
    ).is_file()


def check_local_inputs() -> tuple[InputStatus, ...]:
    """Inspect every external benchmark input and return its local readiness status.

    Examples:
        >>> statuses = check_local_inputs()
        >>> len(statuses)
        21
    """
    lamp = resolve_lampeter_dir()
    germ = resolve_germanc_dir()
    lat = resolve_latin_zip()
    naib = resolve_naibbe_dir()
    it_t = resolve_italian_tuscan_dir()
    it_s = resolve_italian_sanudo_dir()
    fr_h = resolve_french_hist_dir()
    bran = resolve_branicki_dir()
    bigl = resolve_biglia_file()
    ckey = resolve_ceva_witness_key_file()
    z408 = resolve_zodiac408_file()
    r31 = resolve_decode_r31_file()
    r75 = resolve_decode_r75_file()
    cop = resolve_copiale_dir()
    borg = resolve_borg_dir()
    en_mod = resolve_english_modern_file()
    goertz = resolve_goertz_r4350_file()
    pallotto = resolve_pallotto_1628_dir()
    nunzio = resolve_nunzio_1736_dir()
    acciaiuoli = resolve_acciaiuoli_1757_dir()
    mor_m40 = resolve_morosini_meister40_file()
    all_p = ("smoke", "mini", "candidate-c")
    full_p = ("mini", "candidate-c")
    return (
        InputStatus(
            "lampeter",
            "Lampeter English (HistCorp)",
            "open",
            all_p,
            _has_txt_files(lamp),
            lamp,
            URL_LAMPETER,
            "CC BY-NC-SA 3.0",
        ),
        InputStatus(
            "germanc",
            "GerManC German (HistCorp)",
            "open",
            all_p,
            _has_txt_files(germ),
            germ,
            URL_GERMANC,
            "CC BY-NC-SA 3.0",
        ),
        InputStatus(
            "latin_zip",
            "CLTK Latin Library (Caesar)",
            "open",
            full_p,
            _latin_zip_ready(lat),
            lat,
            URL_LATIN_LIBRARY,
            "Public Domain Mark 1.0",
        ),
        InputStatus(
            "naibbe",
            "Naibbe Pliny cipher and tables (optional)",
            "open",
            (),
            _naibbe_ready(naib),
            naib,
            URL_NAIBBE_REPO,
            "Modified MIT (cite Greshko 2025/2026)",
        ),
        InputStatus(
            "italian_tuscan",
            "Italian Gutenberg (HistCorp)",
            "open",
            full_p,
            _has_txt_files(it_t),
            it_t,
            URL_ITALIAN_GUTENBERG,
            "Project Gutenberg terms",
        ),
        InputStatus(
            "italian_sanudo",
            "Venetian Sanudo Diarii",
            "open",
            ("candidate-c",),
            _has_txt_files(it_s),
            it_s,
            URL_SANUDO_VOL1,
            "Public Domain (1879 Venice edition, Internet Archive)",
        ),
        InputStatus(
            "french_historical",
            "French Paris (HistCorp)",
            "open",
            full_p,
            _has_txt_files(fr_h),
            fr_h,
            URL_FRENCH_PARIS,
            "CC BY-NC-SA 3.0",
        ),
        InputStatus(
            "branicki",
            "Author transcriptions (branicki-1757)",
            "open",
            full_p,
            _branicki_ready(bran),
            bran,
            URL_BRANICKI_REPO,
            "Public repository (DECODE credited)",
        ),
        InputStatus(
            "biglia_1565",
            "Biglia 1565 (cyphersolver)",
            "open",
            full_p,
            bigl.is_file(),
            bigl,
            URL_BIGLIA_1565,
            "CC BY 4.0 (Dan Bourdeau)",
        ),
        InputStatus(
            "ceva_witness_key",
            "Ceva 1632 published key (Lasry)",
            "open",
            full_p,
            ckey.is_file(),
            ckey,
            URL_CEVA_WITNESS_KEY,
            "MIT code (Dan Bourdeau; George Lasry key)",
        ),
        InputStatus(
            "zodiac_408",
            "Zodiac-408 classic benchmark (Gorman)",
            "open",
            full_p,
            z408.is_file(),
            z408,
            URL_ZODIAC_408,
            "Public GitHub Gist (Kyle Gorman / Harper key)",
        ),
        InputStatus(
            "decode_r31",
            "DECODE Record 31 (optional legacy fallback)",
            "decode",
            (),
            r31.is_file(),
            r31,
            URL_DECODE_R31,
            "DECODE research access (Uppsala)",
        ),
        InputStatus(
            "decode_r75",
            "DECODE Record 75 (optional legacy fallback)",
            "decode",
            (),
            r75.is_file(),
            r75,
            URL_DECODE_R75,
            "DECODE research access (Uppsala)",
        ),
        InputStatus(
            "copiale",
            "Copiale cipher (Stockholm University)",
            "open",
            full_p,
            _copiale_ready(cop),
            cop,
            URL_COPIALE,
            "Public research files (Knight/Megyesi/Schaefer 2011)",
        ),
        InputStatus(
            "borg",
            "Borg cipher (Stockholm University)",
            "open",
            full_p,
            _borg_ready(borg),
            borg,
            URL_BORG,
            "Public research files (Aldarrab/Megyesi/Knight; Orneholm)",
        ),
        InputStatus(
            "english_modern",
            "Modern English Wikipedia 2016 (Leipzig 1M)",
            "open",
            ("paper", "verify"),
            en_mod.is_file(),
            en_mod,
            URL_ENGLISH_MODERN,
            "CC BY 4.0 (Leipzig Corpora Collection)",
        ),
        InputStatus(
            "goertz_r4350",
            "Görtz 1717 memorandum (DECODE R4350)",
            "decode",
            ("paper", "verify"),
            goertz.is_file(),
            goertz,
            URL_GOERTZ_R4350,
            "DECODE research access (Uppsala; KB Stockholm I.g.18)",
        ),
        InputStatus(
            "pallotto_1628",
            "Pallotto 1628 dispatches (DECODE R215-218, R220-228)",
            "decode",
            ("paper", "verify"),
            _pallotto_1628_ready(pallotto),
            pallotto,
            URL_PALLOTTO_1628,
            "DECODE research access (BAV Barb. lat. 6956; Biermann & Bosbach 2018 key)",
        ),
        InputStatus(
            "nunzio_1736",
            "Nunzio 1736 / Guiccioli (DECODE R26, R179-188)",
            "decode",
            ("paper", "verify"),
            _nunzio_1736_ready(nunzio),
            nunzio,
            URL_NUNZIO_1736,
            "DECODE research access (AAV Spagna 423; George Lasry 2020 key)",
        ),
        InputStatus(
            "acciaiuoli_1757",
            "Acciaiuoli 1758-60 dispatches (DECODE R25, R195-201)",
            "decode",
            ("paper", "verify"),
            _acciaiuoli_1757_ready(acciaiuoli),
            acciaiuoli,
            URL_ACCIAIUOLI_1757,
            "DECODE research access (AAV Portogallo 117; George Lasry 2020 key)",
        ),
        InputStatus(
            "morosini_meister40",
            "Morosini Meister (1906) no. 40 key (cyphersolver)",
            "open",
            ("paper", "verify"),
            mor_m40.is_file(),
            mor_m40,
            URL_MOROSINI_MEISTER40,
            "MIT code (Dan Bourdeau; Meister 1906 p. 393 no. 40)",
        ),
    )


def _resolve_reference_input_key(section: str, regime: str, reference_tag: str) -> str | None:
    if reference_tag:
        if reference_tag not in _REF_TAG_TO_INPUT_KEY:
            raise ValueError(f"Unregistered reference tag: {reference_tag!r}")
        return _REF_TAG_TO_INPUT_KEY[reference_tag]
    if section == "sec5_historical" or regime in ("ceva", "ceva_francia346"):
        return "italian_tuscan"
    return None


def required_input_keys_for_job(
    section: str, regime: str, reference_tag: str = ""
) -> tuple[str, ...]:
    """Return external input keys needed to execute one benchmark job.

    Examples:
        >>> required_input_keys_for_job("sec5_grade_a", "lampeter_null0")
        ('lampeter',)
        >>> required_input_keys_for_job("sec5_historical", "biglia", "italian_tuscan_100k")
        ('biglia_1565', 'italian_tuscan')
    """
    ref_key = _resolve_reference_input_key(section, regime, reference_tag)
    if section == "sec5_historical":
        if regime not in _HIST_REGIME_TO_INPUT_KEYS:
            raise ValueError(f"Unregistered historical benchmark regime: {regime!r}")
        keys: list[str] = list(_HIST_REGIME_TO_INPUT_KEYS[regime])
    elif section == "sec6_3_boundary" or regime.startswith("lampeter"):
        keys = ["lampeter"]
    elif regime.startswith("germanc"):
        keys = ["germanc"]
    elif regime == "naibbe_pliny":
        keys = ["naibbe", "latin_zip"]
    else:
        keys = list(_HIST_REGIME_TO_INPUT_KEYS.get(regime, ()))
    if ref_key is not None:
        keys.append(ref_key)
    return tuple(dict.fromkeys(keys))


def missing_inputs_for_job(
    section: str,
    regime: str,
    reference_tag: str,
    status_by_key: Mapping[str, InputStatus],
) -> tuple[InputStatus, ...]:
    """Return any missing ``InputStatus`` items blocking one job (fails closed on unknown keys).

    Examples:
        >>> by_key = {s.key: s for s in check_local_inputs()}
        >>> isinstance(missing_inputs_for_job("sec5_grade_a", "lampeter_null0", "", by_key), tuple)
        True
    """
    req = required_input_keys_for_job(section, regime, reference_tag)
    missing: list[InputStatus] = []
    for k in req:
        st = status_by_key.get(k)
        if st is None:
            missing.append(
                InputStatus(
                    key=k,
                    label=f"Unregistered input key {k}",
                    tier="decode",
                    profiles=(),
                    ready=False,
                    resolved_path=Path(f"<missing:{k}>"),
                    source_url="",
                    license_note="Missing from local input status map",
                )
            )
        elif not st.ready:
            missing.append(st)
    return tuple(missing)


def format_input_check_report(
    statuses: Sequence[InputStatus],
    *,
    profile: str = "smoke",
    section: str = "all",
    required_keys: frozenset[str] | None = None,
) -> tuple[str, bool]:
    """Render a human-readable readiness report and whether selected jobs have all inputs ready.

    Examples:
        >>> text, ok = format_input_check_report(check_local_inputs(), profile="smoke")
        >>> "Input readiness check" in text and isinstance(ok, bool)
        True
    """
    data_root = _data_root()
    root_note = str(data_root) if data_root is not None else "(unset; using per-input defaults)"
    req_set = (
        required_keys
        if required_keys is not None
        else frozenset(s.key for s in statuses if profile in s.profiles)
    )
    lines = [
        f"Input readiness check (profile={profile}, section={section}, "
        f"CIPHER_LAB_DATA_DIR={root_note})",
        "",
    ]
    for st in statuses:
        state = "READY  " if st.ready else "MISSING"
        req_tag = "*" if st.key in req_set else " "
        lines.append(f"[{state}] {req_tag} {st.key:18s} ({st.tier:6s}) {st.resolved_path}")
        if not st.ready:
            lines.append(f"            source: {st.source_url} ({st.license_note})")

    req_items = [s for s in statuses if s.key in req_set]
    req_ready = sum(1 for s in req_items if s.ready)
    open_items = [s for s in statuses if s.tier == "open"]
    open_ready = sum(1 for s in open_items if s.ready)
    decode_items = [s for s in statuses if s.tier == "decode"]
    decode_ready = sum(1 for s in decode_items if s.ready)
    all_ready = req_ready == len(req_items)
    lines.extend(
        [
            "",
            f"Selected '{profile}/{section}' (*): {req_ready}/{len(req_items)} ready | "
            f"Open inputs: {open_ready}/{len(open_items)} | "
            f"DECODE custodian inputs: {decode_ready}/{len(decode_items)}",
        ]
    )
    if not all_ready:
        lines.append(
            "See benchmarks/paper/REPRODUCE.md for download commands, or pass --skip-missing "
            "to run every job whose inputs are present."
        )
    return "\n".join(lines), all_ready
