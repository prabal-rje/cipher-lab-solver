"""Fixed cuts of unsegmented ciphertext and the CTTS capacity rule.

File map:

- SentencePiece boundary: ``train_unigram`` and ``segment`` (typed through Protocols).
- MDL choice of the Unigram vocabulary: ``select_mdl_unigram``.
- ``Cutter``: one frozen cut rule fitted on the fitting text, applied to any text.
- CTTS: ``ctts_letter_capacities``, ``ctts_capacity``, ``CttsCapacityError``,
  ``CTTS_EXCLUSIONS`` and ``ctts_cut``.

Every cut is fitted on fitting text only.
"""

from __future__ import annotations

import importlib
import io
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Protocol

from attrs import frozen

from benchmarks.paper_suite.data.text import Lines, Works, pairs
from benchmarks.paper_suite.spec import CTTS_EXCLUSIONS, Archive, Cut

__all__ = [
    "LONG_VOCAB_GRID",
    "MDL_VOCAB_GRID",
    "CttsCapacityError",
    "Cutter",
    "ctts_capacity",
    "ctts_cut",
    "ctts_letter_capacities",
    "fit_cutter",
    "segment",
    "select_mdl_unigram",
    "token_types",
    "train_unigram",
]

MDL_VOCAB_GRID: tuple[int, ...] = (64, 96, 128, 160, 192, 224, 256)
LONG_VOCAB_GRID: tuple[int, ...] = (*range(20, 64, 4), *MDL_VOCAB_GRID)
# The longest token and the vocabulary sizes of each Unigram cut.
_UNIGRAM_CUTS: dict[Cut, tuple[int, tuple[int, ...]]] = {
    Cut.UNIG: (4, MDL_VOCAB_GRID),
    Cut.W2: (2, MDL_VOCAB_GRID),
    Cut.UNIG_SMALL: (4, LONG_VOCAB_GRID),
    Cut.W2_SMALL: (2, LONG_VOCAB_GRID),
}
_CTTS_GROUP_SIZES: dict[int, tuple[int, ...]] = {
    1: (-1, 26),
    2: (-1, 16, 10),
    3: (-1, 8, 8, 10),
    4: (-1, 5, 5, 6, 10),
    5: (-1, 4, 4, 4, 4, 10),
    6: (-1, 3, 3, 3, 3, 4, 10),
    7: (-1, 2, 2, 3, 3, 3, 3, 10),
}
_VOWELS = frozenset("aeiouv")


class _Processor(Protocol):
    def load_from_serialized_proto(self, proto: bytes) -> object: ...

    def encode(self, text: str, *, out_type: type) -> list[object]: ...

    def get_piece_size(self) -> int: ...


class _ProcessorFactory(Protocol):
    def __call__(self) -> _Processor: ...


class _Trainer(Protocol):
    def train(self, **options: object) -> None: ...


@lru_cache(maxsize=16)
def _processor(proto: bytes) -> _Processor:
    factory: _ProcessorFactory = importlib.import_module("sentencepiece").SentencePieceProcessor
    processor = factory()
    processor.load_from_serialized_proto(proto)
    return processor


def train_unigram(passages: Sequence[str], *, vocab_size: int, max_width: int) -> bytes:
    """Train a deterministic SentencePiece Unigram model on ciphertext; return its proto.

    Settings: full character coverage, identity normalization, no dummy prefix,
    one thread, no shuffling.
    """
    lines = [p for p in passages if p]
    if not lines:
        raise ValueError("cannot train a cut on empty text")
    trainer: _Trainer = importlib.import_module("sentencepiece").SentencePieceTrainer
    buffer = io.BytesIO()
    trainer.train(
        sentence_iterator=iter(lines),
        model_writer=buffer,
        model_type="unigram",
        vocab_size=vocab_size,
        character_coverage=1.0,
        max_sentencepiece_length=max_width,
        max_sentence_length=max(16_384, max(len(s.encode()) for s in lines) + 64),
        add_dummy_prefix=False,
        normalization_rule_name="identity",
        remove_extra_whitespaces=False,
        split_by_whitespace=False,
        split_by_unicode_script=False,
        split_by_number=False,
        byte_fallback=False,
        hard_vocab_limit=False,
        unk_id=0,
        bos_id=-1,
        eos_id=-1,
        pad_id=-1,
        num_threads=1,
        shuffle_input_sentence=False,
        minloglevel=2,
    )
    return buffer.getvalue()


def _tokens(text: str, proto: bytes) -> list[str]:
    processor = _processor(proto)
    pieces = processor.encode(text, out_type=str)
    ids = processor.encode(text, out_type=int)
    tokens: list[str] = []
    for piece, piece_id in zip(pieces, ids, strict=True):
        if not isinstance(piece, str) or not isinstance(piece_id, int):
            raise TypeError("SentencePiece returned an unexpected piece type")
        # An unknown span becomes single glyphs, so the width cap holds.
        tokens.extend(piece if piece_id == 0 and len(piece) > 1 else [piece])
    return tokens


def segment(passages: Iterable[str], proto: bytes, max_width: int) -> Lines:
    """Apply a SentencePiece model; return space-separated tokens that cover each passage."""
    out: list[str] = []
    for text in passages:
        tokens = _tokens(text, proto)
        if "".join(tokens) != text or any(not t or len(t) > max_width for t in tokens):
            raise AssertionError("cut tokens do not cover the passage within the width cap")
        out.append(" ".join(tokens))
    return tuple(out)


def token_types(passages: Iterable[str]) -> int:
    """Count distinct space-separated tokens.

    Example:
        >>> token_types(["01 02", "01"])
        2
    """
    return len({token for p in passages for token in p.split()})


def _mdl_cost(passages: Sequence[str], cut: Lines) -> float:
    tokens = [token for p in cut for token in p.split()]
    if not tokens:
        return math.inf
    counts = Counter(tokens)
    glyphs = Counter(ch for p in passages for ch in p if not ch.isspace())
    total = sum(glyphs.values())
    h1 = -sum((c / total) * math.log(c / total) for c in glyphs.values())
    nll = -sum(c * math.log(c / len(tokens)) for c in counts.values())
    types = max(1, len(counts))
    return nll + sum(len(t) * h1 + math.log(types) for t in counts if len(t) > 1)


def select_mdl_unigram(
    passages: Sequence[str], *, max_width: int, sizes: Sequence[int] = MDL_VOCAB_GRID
) -> tuple[bytes, int]:
    """Choose the Unigram vocabulary of least training MDL among ``sizes``.

    Returns:
        The model proto and the requested vocabulary size.
    """
    best: tuple[float, bytes, int] | None = None
    for vocab in sizes:
        proto = train_unigram(passages, vocab_size=vocab, max_width=max_width)
        cost = _mdl_cost(passages, segment(passages, proto, max_width))
        if best is None or cost < best[0]:
            best = (cost, proto, vocab)
    if best is None:
        raise ValueError("empty list of vocabulary sizes")
    return best[1], best[2]


@frozen
class Cutter:
    """A cut rule fitted on fitting text. ``proto`` is empty for pairs."""

    cut: Cut
    proto: bytes
    max_width: int
    vocab_size: int

    def apply(self, passages: Iterable[str]) -> Lines:
        """Cut passages with the frozen rule."""
        if self.cut == Cut.PAIRS:
            return pairs(passages)
        return segment(passages, self.proto, self.max_width)


def fit_cutter(cut: Cut, fit: Sequence[str], *, ctts_cap: int = 0) -> Cutter:
    """Fit one fixed cut on fitting text.

    ``unig`` is the MDL Unigram at width 4, ``w2`` the MDL Unigram at width 2,
    ``pairs`` the disjoint pairs, and ``unig_ctts`` the width-4 Unigram refit at
    ``ctts_cap + 1``. ``unig_small`` and ``w2_small`` choose from ``LONG_VOCAB_GRID``.

    Example:
        >>> fit_cutter(Cut.PAIRS, ("0123",)).apply(("0123",))
        ('01 23',)
    """
    match cut:
        case Cut.PAIRS:
            return Cutter(cut, b"", 2, 0)
        case Cut.UNIG | Cut.W2 | Cut.UNIG_SMALL | Cut.W2_SMALL:
            width, sizes = _UNIGRAM_CUTS[cut]
            proto, vocab = select_mdl_unigram(fit, max_width=width, sizes=sizes)
            return Cutter(cut, proto, width, vocab)
        case Cut.UNIG_CTTS:
            if ctts_cap <= 0:
                raise ValueError("unig_ctts needs the CTTS capacity")
            return Cutter(
                cut, train_unigram(fit, vocab_size=ctts_cap + 1, max_width=4), 4, ctts_cap + 1
            )
        case Cut.HIDDEN | Cut.GIVEN | Cut.WIN:
            raise ValueError(f"{cut} is not a fixed cut")


def ctts_letter_capacities(words: Iterable[str], *, max_homophones: int = 7) -> dict[str, int]:
    """Return CTTS homophone slots per letter (vowels first, then by reference count).

    Example:
        >>> caps = ctts_letter_capacities(["abcdefghijklmnopqrstuvwxyz"])
        >>> sum(caps.values()), caps["a"], min(caps.values())
        (130, 7, 1)
    """
    counts = Counter(ch for word in words for ch in word.lower() if "a" <= ch <= "z")
    ranked = sorted(counts, key=lambda ch: (ch not in _VOWELS, -counts[ch], ch))
    row = _CTTS_GROUP_SIZES[max_homophones]
    slots = [mh for mh in range(max_homophones, 0, -1) for _ in range(row[mh])]
    return dict(zip(ranked, slots, strict=False))


def ctts_capacity(works: Works) -> int:
    """Return the CTTS cipher-symbol capacity of a reference corpus (7 homophones)."""
    return sum(ctts_letter_capacities(w for work in works for w in work).values())


class CttsCapacityError(ValueError):
    """A CTTS cell has more cipher symbols than the CTTS capacity."""


def ctts_cut(archive: Archive, cut: Cut, fit: Sequence[str], cap: int) -> Cutter | None:
    """Return the cut CTTS runs for a cell, or ``None`` for a segmented archive.

    ``unig`` above the capacity becomes ``unig_ctts``. Any other cell above the
    capacity raises ``CttsCapacityError`` unless ``CTTS_EXCLUSIONS`` lists it.
    """
    if cut == Cut.GIVEN:
        if token_types(fit) > cap and (archive, cut) not in CTTS_EXCLUSIONS:
            raise CttsCapacityError(f"{archive} {cut}: {token_types(fit)} symbols > {cap}")
        return None
    cutter = fit_cutter(cut, fit)
    if cut == Cut.UNIG and token_types(cutter.apply(fit)) > cap:
        cutter = fit_cutter(Cut.UNIG_CTTS, fit, ctts_cap=cap)
    types = token_types(cutter.apply(fit))
    if types > cap and (archive, cut) not in CTTS_EXCLUSIONS:
        raise CttsCapacityError(f"{archive} {cutter.cut}: {types} symbols > capacity {cap}")
    return cutter
