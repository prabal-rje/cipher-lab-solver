"""Plain EM on Zodiac-408 with the killer's letters: the updates and the command.

A short English phrase stands in for the solution and for the letters.
"""

from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor

from benchmarks.paper_suite.data.paths import ZODIAC_FILE
from replication.diagnostics.zodiac_plain_em import (
    SMOOTHING,
    LetterModel,
    average_best,
    main,
    posteriors,
    run_em,
)

_LETTERS, _SIGNS, _LENGTH, _STARTS = 3, 2, 5, 2
_PHRASE = "the cat sat on the mat and saw a dog"


def _shares(rng: torch.Generator, *shape: int) -> Tensor:
    draw = torch.rand(shape, generator=rng) + 0.01
    return draw / draw.sum(-1, keepdim=True)


def _problem(seed: int) -> tuple[Tensor, Tensor, LetterModel]:
    """Return random key probabilities, a random text and a random model of three letters."""
    rng = torch.Generator().manual_seed(seed)
    n = _LETTERS
    lm = LetterModel(_shares(rng, n), _shares(rng, n, n), _shares(rng, n, n, n))
    return _shares(rng, _STARTS, n, _SIGNS), torch.randint(_SIGNS, (_LENGTH,), generator=rng), lm


@given(seed=st.integers(0, 2**32 - 1))
@settings(max_examples=20, deadline=None)
def test_the_letter_shares_equal_a_sum_over_every_reading(seed: int) -> None:
    theta, text, lm = _problem(seed)
    total = torch.zeros(_STARTS)
    share = torch.zeros(_STARTS, _LENGTH, _LETTERS)
    for reading in product(range(_LETTERS), repeat=_LENGTH):
        a, b, *_ = reading
        prior = lm.first[a] * lm.second[a, b]
        for i, j, k in zip(reading, reading[1:], reading[2:], strict=False):
            prior = prior * lm.third[i, j, k]
        chance = prior * theta[:, list(reading), text].prod(1)
        total += chance
        for place, letter in enumerate(reading):
            share[:, place, letter] += chance
    score, found = posteriors(theta, text, lm)
    assert torch.allclose(score.float(), total.log(), atol=1e-4)
    assert torch.allclose(found, share / total[:, None, None], atol=1e-4)


@given(seed=st.integers(0, 2**32 - 1))
@settings(max_examples=20, deadline=None)
def test_no_update_lowers_the_smoothed_likelihood(seed: int) -> None:
    theta, text, lm = _problem(seed)

    def objective(updates: int) -> Tensor:
        key = run_em(theta, text, lm, updates)
        return posteriors(key, text, lm)[0] + SMOOTHING * key.log().sum((1, 2))

    values = torch.stack([objective(updates) for updates in range(6)])
    assert bool((values.diff(dim=0) >= -1e-4).all())


def _write_sources(root: Path) -> Path:
    """Write a tiny data root and return its folder of letters.

    The solution repeats the phrase under 53 signs. The general text is random letters.
    """
    solution = (_PHRASE.replace(" ", "") * 20)[:408]
    alphabet = sorted(set(solution))
    share, extra = divmod(53, len(alphabet))
    counts = {letter: share + (i < extra) for i, letter in enumerate(alphabet)}
    seen: Counter[str] = Counter()
    signs: list[str] = []
    for letter in solution:
        signs.append(f"{letter}{seen[letter] % counts[letter]}")
        seen[letter] += 1
    key = {x.upper(): tuple(sorted({s for s in signs if s[0] == x})) for x in alphabet}
    cipher = root / ZODIAC_FILE
    cipher.parent.mkdir(parents=True)
    plain = tuple(solution.upper())
    cipher.write_text(f"CIPHERTEXT = {tuple(signs)}\nPLAINTEXT = {plain}\nKEY = {key}\n")
    draws = np.random.default_rng(0).integers(97, 123, size=(100_000, 4), dtype=np.uint8)
    wiki = root / "leipzig-english-wikipedia/eng_wikipedia_2016_1M"
    wiki.mkdir(parents=True)
    general = " ".join(bytes(row).decode() for row in draws)
    (wiki / "eng_wikipedia_2016_1M-sentences.txt").write_text(general)
    letters = root / "letters-zodiac-wikisource-20261222"
    letters.mkdir()
    (letters / "1969-08-04.txt").write_text(f"{_PHRASE.capitalize()}! " * 20)
    return letters


def test_the_command_reads_the_cipher_only_with_the_letters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    letters = _write_sources(tmp_path)
    command = ["--data-root", str(tmp_path), "--starts", "8", "--updates", "20"]
    assert main(command) == 0
    rows = [line.rsplit(maxsplit=2) for line in capsys.readouterr().out.splitlines()[-2:]]
    scores = {name.strip(): (float(average), float(best)) for name, average, best in rows}
    general, weighted = scores["general text"], scores["general text and the letters"]
    assert max(general) < 40 < 90 < min(weighted)

    (letters / "1969-08-04.txt").unlink()
    assert main(command) == 1
    assert letters.name in capsys.readouterr().err


def test_the_average_covers_every_draw_of_starts() -> None:
    starts = [(-3.0, 20.0), (-1.0, 90.0), (-2.0, 50.0)]  # likelihood and accuracy
    best = [max(draw)[1] for draw in product(starts, repeat=4)]
    assert average_best(starts, 4) == pytest.approx(sum(best) / len(best))
