"""Prepare cipher n-gram count files and KenLM character models for RWTH det_unravel.

Builds gzipped cipher n-gram count tables (``cipher.1gram.gz`` through
``cipher.Ngram.gz``) from a whitespace-tokenized ciphertext and optionally
trains a character-level KenLM ARPA model via ``lmplz`` from any historical
plaintext corpus.

File map:
- Constants & records: boundary markers and immutable CLI options.
- Pure n-gram helpers: deterministic cipher n-gram counting and character line extraction.
- I/O & CLI entrypoint: gzip writer, ``lmplz`` runner, and argument parsing.
"""

from __future__ import annotations

import argparse
import gzip
import subprocess
from collections import Counter
from pathlib import Path
from typing import Final, NamedTuple

# ---------------------------------------------------------------------------
# Constants and immutable configuration records
# ---------------------------------------------------------------------------

DEFAULT_MAX_ORDER: Final[int] = 8
BOUNDARY_START: Final[str] = "<s>"
BOUNDARY_END: Final[str] = "</s>"
SPACE_SYMBOL: Final[str] = "_"


class PrepOptions(NamedTuple):
    """Validated CLI configuration for preparing det_unravel inputs."""

    cipher_path: Path
    out_dir: Path
    max_order: int
    corpus_path: Path | None
    keep_spaces: bool
    lm_memory: str


# ---------------------------------------------------------------------------
# Pure n-gram counting and character normalization helpers
# ---------------------------------------------------------------------------


def count_cipher_ngrams(
    tokens: tuple[str, ...],
    order: int,
) -> tuple[tuple[str, int], ...]:
    """Count boundary-padded cipher n-grams of a given order in sorted key order.

    Args:
        tokens: Ciphertext symbol sequence.
        order: Positive n-gram order.

    Returns:
        Sorted ``(space_joined_ngram, count)`` pairs.

    Examples:
        >>> count_cipher_ngrams(("A", "B", "A"), 2)
        (('<s> A', 1), ('A </s>', 1), ('A B', 1), ('B A', 1))
    """
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    padded = (BOUNDARY_START, *tokens, BOUNDARY_END)
    counts: Counter[tuple[str, ...]] = Counter(
        padded[idx : idx + order] for idx in range(len(padded) - order + 1)
    )
    return tuple(sorted((" ".join(gram), count) for gram, count in counts.items()))


def format_character_line(raw_line: str, *, keep_spaces: bool) -> str:
    """Convert one plaintext line into space-separated lowercase letters for KenLM.

    Args:
        raw_line: Raw line from a reference corpus.
        keep_spaces: If True, keep whitespace as ``_`` tokens.

    Returns:
        Space-separated character string (empty if no valid characters remain).

    Examples:
        >>> format_character_line("Ab c!", keep_spaces=False)
        'a b c'
        >>> format_character_line("Ab c!", keep_spaces=True)
        'a b _ c'
    """
    chars: list[str] = []
    for ch in raw_line.strip().lower():
        if ch.isalpha():
            chars.append(ch)
        elif keep_spaces and ch.isspace():
            chars.append(SPACE_SYMBOL)
    return " ".join(chars)


# ---------------------------------------------------------------------------
# I/O and CLI entrypoint
# ---------------------------------------------------------------------------


def _write_cipher_ngram_counts(tokens: tuple[str, ...], out_dir: Path, max_order: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for order in range(1, max_order + 1):
        rows = count_cipher_ngrams(tokens, order)
        out_path = out_dir / f"cipher.{order}gram.gz"
        with gzip.open(out_path, "wt", encoding="utf-8") as fh:
            for gram, count in rows:
                fh.write(f"{gram}\t{count}\n")


def _write_char_corpus(corpus_path: Path, out_char_path: Path, *, keep_spaces: bool) -> int:
    lines_written = 0
    with (
        corpus_path.open("r", encoding="utf-8") as src,
        out_char_path.open("w", encoding="utf-8") as dst,
    ):
        for raw_line in src:
            formatted = format_character_line(raw_line, keep_spaces=keep_spaces)
            if formatted:
                dst.write(formatted + "\n")
                lines_written += 1
    if lines_written == 0:
        raise ValueError(f"No valid character lines extracted from {corpus_path}")
    return lines_written


def _train_kenlm(char_corpus: Path, arpa_gz_path: Path, *, order: int, memory: str) -> None:
    arpa_path = arpa_gz_path.with_suffix("")
    with char_corpus.open("rb") as stdin_f, arpa_path.open("wb") as stdout_f:
        subprocess.run(
            ["lmplz", "-o", str(order), "-S", memory, "--discount_fallback"],
            stdin=stdin_f,
            stdout=stdout_f,
            check=True,
        )
    with arpa_path.open("rb") as src, gzip.open(arpa_gz_path, "wb") as dst:
        dst.write(src.read())
    arpa_path.unlink()


def _parse_args(argv: list[str] | None = None) -> PrepOptions:
    parser = argparse.ArgumentParser(description="Prepare inputs for RWTH det_unravel.")
    parser.add_argument(
        "--cipher", type=Path, required=True, help="Whitespace-separated ciphertext tokens"
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="Output directory for count files and LM"
    )
    parser.add_argument(
        "--max-order", type=int, default=DEFAULT_MAX_ORDER, help="Max n-gram order (default: 8)"
    )
    parser.add_argument(
        "--corpus", type=Path, default=None, help="Optional historical plaintext corpus for KenLM"
    )
    parser.add_argument(
        "--keep-spaces", action="store_true", help="Represent spaces as '_' in character LM"
    )
    parser.add_argument(
        "--lm-memory", type=str, default="2G", help="Memory budget passed to lmplz -S"
    )
    ns = parser.parse_args(argv)
    assert isinstance(ns.cipher, Path)
    assert isinstance(ns.out_dir, Path)
    assert isinstance(ns.max_order, int)
    assert ns.corpus is None or isinstance(ns.corpus, Path)
    assert isinstance(ns.keep_spaces, bool)
    assert isinstance(ns.lm_memory, str)
    return PrepOptions(
        cipher_path=ns.cipher,
        out_dir=ns.out_dir,
        max_order=ns.max_order,
        corpus_path=ns.corpus,
        keep_spaces=ns.keep_spaces,
        lm_memory=ns.lm_memory,
    )


def main(argv: list[str] | None = None) -> None:
    """Run the UNRAVEL input preparation CLI."""
    opts = _parse_args(argv)
    tokens = tuple(opts.cipher_path.read_text(encoding="utf-8").split())
    if not tokens:
        raise ValueError(f"Cipher file {opts.cipher_path} contains no tokens")

    _write_cipher_ngram_counts(tokens, opts.out_dir, opts.max_order)
    print(f"Wrote cipher.1gram.gz .. cipher.{opts.max_order}gram.gz to {opts.out_dir}")

    if opts.corpus_path is not None:
        char_corpus = opts.out_dir / "lm_chars.txt"
        _write_char_corpus(opts.corpus_path, char_corpus, keep_spaces=opts.keep_spaces)
        arpa_gz = opts.out_dir / f"historical.lm.{opts.max_order}gram.gz"
        _train_kenlm(char_corpus, arpa_gz, order=opts.max_order, memory=opts.lm_memory)
        print(f"Trained KenLM {opts.max_order}-gram character LM at {arpa_gz}")


if __name__ == "__main__":
    main()
