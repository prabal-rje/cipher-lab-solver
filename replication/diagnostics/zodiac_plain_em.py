"""Plain EM on Zodiac-408 with a language model made for this cipher.

Usage: ``python -m replication.diagnostics.zodiac_plain_em --data-root D``.

The paper gives every solver the same general English text. Berg-Kirkpatrick and Klein
(2013) report a higher accuracy for Plain EM with one letter per sign. This command runs
their setup on the local CPU:

- The language model mixes single letters, pairs and triples in equal parts. It puts a
  weight of 0.9 on other messages of the Zodiac killer, and the rest on general text.
- Each start draws its key probabilities at random. Each of 200 updates adds 0.1 to the
  expected count of each letter and sign. The start with the highest likelihood wins.
- The result is an average over every draw of 100 starts, because single draws differ.

The general text is the English text of the paper; they used the Google n-grams. For
comparison, the command also fits a model of the general text alone. It stands alone: no
solver of the paper uses it. Table C5 of the paper shows the results.

File map:

- Language model: ``LetterModel``, ``letter_model`` and ``blend``.
- Plain EM: ``posteriors`` (E-step), ``run_em``, ``Start`` and ``fit``.
- Result: ``average_best``.
- Command: ``main``.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import torch
from attrs import frozen
from torch import Tensor

from benchmarks.paper_suite.data.archives import load_archive
from benchmarks.paper_suite.data.corpora import load_corpus
from benchmarks.paper_suite.data.paths import DataRoots, MissingSourceError, resolve_roots
from benchmarks.paper_suite.data.text import Works
from benchmarks.paper_suite.matrix import SEEDS
from benchmarks.paper_suite.spec import Archive, Corpus
from replication.grading.gold import GoldArchive, load_gold
from replication.grading.metrics import char_accuracy

__all__ = [
    "DRAW",
    "LETTERS_DIR",
    "LETTER_WEIGHT",
    "SMOOTHING",
    "LetterModel",
    "Start",
    "average_best",
    "blend",
    "fit",
    "letter_model",
    "main",
    "posteriors",
    "run_em",
]

LETTERS_DIR = "letters-zodiac-wikisource-20261222"
LETTER_WEIGHT = 0.9
SMOOTHING = 0.1
DRAW = 100
_ALPHABET = "abcdefghijklmnopqrstuvwxyz"

# === Language model ===


@frozen
class LetterModel:
    """A trigram model over letters, without word spaces.

    ``first[j]``, ``second[i, j]`` and ``third[h, i, j]`` are the chances of letter ``j``
    at the start, after ``i`` and after ``h i``.
    """

    first: Tensor
    second: Tensor
    third: Tensor

    def to(self, device: torch.device) -> LetterModel:
        """Return the model on another device."""
        return LetterModel(self.first.to(device), self.second.to(device), self.third.to(device))


def letter_model(works: Iterable[Sequence[str]]) -> LetterModel:
    """Average the relative frequencies of single letters, pairs and triples.

    A pair or triple whose context never occurs uses the next shorter context.

    Example:
        >>> lm = letter_model([("ab", "ab")])
        >>> [round(float(p), 3) for p in (lm.first[1], lm.second[0, 1], lm.third[1, 0, 1])]
        [0.5, 0.75, 0.833]
        >>> round(float(lm.third[2, 0, 1]), 3)
        0.833
    """
    n = len(_ALPHABET)
    one, two, three = np.zeros(n), np.zeros((n, n)), np.zeros((n, n, n))
    for words in works:
        text = np.array([_ALPHABET.index(letter) for word in words for letter in word], dtype=int)
        np.add.at(one, text, 1)
        np.add.at(two, (text[:-1], text[1:]), 1)
        np.add.at(three, (text[:-2], text[1:-1], text[2:]), 1)
    single = one / one.sum()
    after_one, after_two = two.sum(-1, keepdims=True), three.sum(-1, keepdims=True)
    pair = np.where(after_one > 0, two / np.maximum(after_one, 1), single)
    triple = np.where(after_two > 0, three / np.maximum(after_two, 1), pair)
    tables = (single, (single + pair) / 2, (single + pair + triple) / 3)
    return LetterModel(*(torch.tensor(table, dtype=torch.float32) for table in tables))


def blend(letters: LetterModel, general: LetterModel) -> LetterModel:
    """Give ``letters`` the weight ``LETTER_WEIGHT`` and ``general`` the rest.

    Example:
        >>> lm = blend(letter_model([("a",)]), letter_model([("b",)]))
        >>> [round(float(p), 2) for p in lm.first[:2]]
        [0.9, 0.1]
    """
    a, b = LETTER_WEIGHT, 1 - LETTER_WEIGHT
    return LetterModel(
        a * letters.first + b * general.first,
        a * letters.second + b * general.second,
        a * letters.third + b * general.third,
    )


# === Plain EM ===


def posteriors(theta: Tensor, text: Tensor, lm: LetterModel) -> tuple[Tensor, Tensor]:
    """Return the log likelihood of each start and the share of each letter at each place.

    ``theta[start, letter, sign]`` is the chance that a letter is written with a sign.
    ``text`` holds one sign per place. The shares have the axes start, place and letter.

    Example:
        >>> lm = letter_model([("ab" * 9,)])
        >>> theta = torch.zeros(1, 26, 2)
        >>> theta[0, 0, 0] = theta[0, 1, 1] = 1.0
        >>> _, share = posteriors(theta, torch.tensor([0, 1, 0]), lm)
        >>> share[0].argmax(-1).tolist()
        [0, 1, 0]
    """
    chance = theta[:, :, text].permute(2, 0, 1)  # place, start, letter
    # ahead[place - 1][start, i, j]: letter i stands at place - 1 and letter j at place.
    state = (chance[0] * lm.first)[:, :, None] * lm.second * chance[1][:, None]
    ahead: list[Tensor] = []
    scales: list[Tensor] = []
    for place in range(1, len(text)):
        if place > 1:
            state = torch.einsum("sij,ijk->sjk", state, lm.third) * chance[place][:, None]
        scales.append(state.sum((1, 2)))
        state = state / scales[-1][:, None, None]
        ahead.append(state)
    share = theta.new_empty(theta.shape[0], len(text), theta.shape[1])
    behind = torch.ones_like(state)
    for place in range(len(text) - 1, 0, -1):
        both = ahead[place - 1] * behind
        share[:, place] = both.sum(1)
        if place == 1:
            share[:, 0] = both.sum(2)
            break
        after = behind * chance[place][:, None] / scales[place - 1][:, None, None]
        behind = torch.einsum("ijk,sjk->sij", lm.third, after)
    return torch.stack(scales).cpu().double().log().sum(0), share


def run_em(theta: Tensor, text: Tensor, lm: LetterModel, updates: int) -> Tensor:
    """Return the key probabilities ``theta`` after a number of EM updates.

    Example:
        >>> theta = torch.full((1, 26, 2), 0.5)
        >>> theta[0, 0] = torch.tensor([0.6, 0.4])
        >>> after = run_em(theta, torch.tensor([0, 1, 0]), letter_model([("ab" * 9,)]), 5)
        >>> bool(after[0, 0, 0] > 0.7), bool(after[0, 1, 1] > 0.7)
        (True, True)
    """
    for _ in range(updates):
        _, share = posteriors(theta, text, lm)
        counts = torch.full_like(theta, SMOOTHING).index_add_(2, text, share.transpose(1, 2))
        theta = counts / counts.sum(2, keepdim=True)
    return theta


@frozen
class Start:
    """A fitted start: the log likelihood of the text and the most probable letters."""

    score: float
    reading: str


def fit(
    signs: Sequence[str],
    lm: LetterModel,
    *,
    seed: int,
    starts: int,
    updates: int,
    device: torch.device,
) -> tuple[Start, ...]:
    """Fit random starts. The same seed gives the same starts on every device.

    Example:
        >>> lm, cpu = letter_model([("ab" * 9,)]), torch.device("cpu")
        >>> starts = fit("xyxyxy", lm, seed=1, starts=8, updates=20, device=cpu)
        >>> max(starts, key=lambda start: start.score).reading in ("ababab", "bababa")
        True
    """
    codes = sorted(set(signs))
    text = torch.tensor([codes.index(sign) for sign in signs], device=device)
    rng = torch.Generator().manual_seed(seed)
    theta = torch.rand((starts, len(_ALPHABET), len(codes)), generator=rng).to(device)
    lm = lm.to(device)
    theta = run_em(theta / theta.sum(2, keepdim=True), text, lm, updates)
    score, share = posteriors(theta, text, lm)
    return tuple(
        Start(float(value), "".join(_ALPHABET[int(letter)] for letter in letters))
        for value, letters in zip(score, share.argmax(-1).cpu(), strict=True)
    )


# === Result ===


def average_best(starts: Iterable[tuple[float, float]], draw: int) -> float:
    """Return the accuracy of the likeliest start of a draw, averaged over every draw.

    Each start is a likelihood and an accuracy. A draw takes ``draw`` starts at random,
    and it can take a start more than once.

    Example:
        >>> starts = [(-1.0, 90.0), (-2.0, 50.0)]
        >>> average_best(starts, 1), average_best(starts, 2)
        (70.0, 80.0)
    """
    ranked = [accuracy for _, accuracy in sorted(starts, reverse=True)]
    n = len(ranked)
    return sum(
        accuracy * ((1 - i / n) ** draw - (1 - (i + 1) / n) ** draw)
        for i, accuracy in enumerate(ranked)
    )


# === Command ===


def _letters(roots: DataRoots) -> Works:
    folder = roots.corpus_file(LETTERS_DIR)
    texts = [path.read_text("utf-8").lower() for path in sorted(folder.glob("*.txt"))]
    works = tuple(tuple(re.findall("[a-z]+", re.sub("['\u2019]", "", text))) for text in texts)
    if not any(works):
        raise MissingSourceError(f"no letters of the Zodiac killer in {folder}")
    return works


def _accuracy(gold: GoldArchive, reading: str) -> float:
    signs = gold.runs[0].glyphs.split()
    rows = tuple(
        (place, place + 1, sign, letter, "letter")
        for place, (sign, letter) in enumerate(zip(signs, reading, strict=True))
    )
    return char_accuracy(gold.runs, (rows,), gold.language).accuracy


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m replication.diagnostics.zodiac_plain_em",
        description="Plain EM on Zodiac-408 with and without the letters of the killer.",
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--starts", type=int, default=1000)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument(
        "--device", type=torch.device, default="cpu", help="for example cuda or mps"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Print the character accuracy with each language model; return the exit code."""
    args = _parser().parse_args(argv)
    try:
        roots = resolve_roots(args.data_root)
        letters = _letters(roots)
        general = letter_model(load_corpus(Corpus.EN, roots))
        signs = load_archive(Archive.ZODIAC, roots).fit[0].split()
        gold = load_gold(Archive.ZODIAC, roots)
    except MissingSourceError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    models = {
        "general text": general,
        "general text and the letters": blend(letter_model(letters), general),
    }
    print(f"letters: {len(letters)} files, {sum(map(len, letters)):,} words")
    print(f"{'accuracy (%)':<30}{f'best of {DRAW}':>12}{'best of all':>12}")
    for name, lm in models.items():
        fitted = fit(
            signs, lm, seed=SEEDS[0], starts=args.starts, updates=args.updates, device=args.device
        )
        graded = [(start.score, _accuracy(gold, start.reading)) for start in fitted]
        print(f"{name:<30}{average_best(graded, DRAW):12.1f}{max(graded)[1]:12.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
