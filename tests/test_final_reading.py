"""Each cipher element has one reading in the printed text: its most frequent one."""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path
from typing import Literal

import pytest
from attrs import evolve
from hypothesis import given
from hypothesis import strategies as st

from cipher_methods.fast_gpu import (
    CipherConfig,
    CodeOovPolicy,
    decode_solution_start,
    decoded_code_map,
    solve_cipher,
)
from cipher_methods.fast_gpu.length_policy import solve_with_length_policy
from cipher_methods.fast_gpu.sdk import final_key, read_with_key

type Model = Literal["unit", "char_trie", "length_policy"]
type Steps = list[tuple[str, str]]

_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
_NOTE = (_EXAMPLES / "note.txt").read_text(encoding="utf-8").strip()
_REFERENCE = (_EXAMPLES / "reference.txt").read_text(encoding="utf-8")
# After eight updates, some elements still have several readings in context.
_CONFIG = CipherConfig(
    lm_topology="char_trie",
    constrain_mean_length=False,
    max_code_length=2,
    max_unit_length=1,
    starts=4,
    max_updates=8,
    seed=2,
    device="cpu",
)
_READINGS = st.sampled_from(("", "_", "a", "b", "ab", "#"))
_PATHS = st.lists(st.lists(st.tuples(st.sampled_from("1234"), _READINGS), max_size=12), max_size=3)
_CLUES = st.dictionaries(st.sampled_from("45"), st.sampled_from(("", "c")))


@given(_PATHS, _CLUES)
def test_key_takes_the_most_frequent_reading(paths: list[Steps], clues: dict[str, str]) -> None:
    """A skipped glyph does not vote. Nulls and word breaks vote together as blanks."""
    votes: defaultdict[str, Counter[str]] = defaultdict(Counter)
    for code, reading in chain.from_iterable(paths):
        if reading != "#":
            votes[code][reading] += 1
    key = final_key(paths, clues)
    assert key.keys() == votes.keys() | clues.keys()
    assert all(key[code] == (clues[code], 1.0) for code in clues.keys() - votes.keys())
    for code, own in votes.items():
        reading, agreement = key[code]
        letters = {letter: count for letter, count in own.items() if letter not in ("", "_")}
        blanks, most = own[""] + own["_"], max(letters.values(), default=0)
        match reading:
            case "":
                assert blanks >= most and own[""] >= own["_"]
            case "_":
                assert blanks >= most and own["_"] > own[""]
            case _:
                assert most > blanks
                assert reading == min(letter for letter in letters if letters[letter] == most)
        assert agreement == own[reading] / own.total()


@given(_PATHS, _CLUES)
def test_reading_with_the_key_keeps_the_elements(paths: list[Steps], clues: dict[str, str]) -> None:
    """A skipped glyph stays skipped. A second pass changes nothing."""
    key = final_key(paths, clues)
    read = read_with_key(paths, key)
    assert read == tuple(
        tuple((code, "#" if reading == "#" else key[code][0]) for code, reading in path)
        for path in paths
    )
    assert read_with_key(read, final_key(read, clues)) == read
    assert read_with_key([[("9", "a")]], key) == ((("9", "?"),),)


def test_note_is_right_once_each_element_has_one_reading() -> None:
    truth = "meet_me_at_the_east_mast_at_ten_meet_me_at_the_mast_at_ten"
    config = evolve(_CONFIG, mean_length_policy="mdl")
    fit = solve_cipher(_NOTE, _REFERENCE, val_ciphertext=_NOTE, decode_train=True, config=config)
    context = decode_solution_start(fit, fit.best_start, _NOTE, _REFERENCE, config)
    assert "".join(reading for _, reading in context[0]) != truth
    assert fit.decoded_text == truth
    assert [code for code, _ in fit.paths[0]] == [code for code, _ in context[0]]
    assert fit.paths == fit.val_paths == fit.train_paths


@pytest.mark.parametrize("policy", ["legacy", "reserved"])
@pytest.mark.parametrize("model", ["unit", "char_trie", "length_policy"])
def test_supplied_elements_read_as_the_key_says(model: Model, policy: CodeOovPolicy) -> None:
    """The fitting text has no ``77`` and no ``88``. Only ``77`` has a clue.

    The character model has no path for the page, because two word breaks follow each other.
    """
    tokens = [_NOTE[i : i + 2] for i in range(0, len(_NOTE), 2)]
    fitting, page = " ".join(tokens), " ".join([*tokens, "77", "77", "88"])
    clue = "_" if model == "char_trie" else "n"
    clues = {"77": clue}
    config = evolve(
        _CONFIG,
        lm_topology="char_trie" if model == "char_trie" else "unit",
        mean_length_policy="fixed" if model == "length_policy" else "mdl",
        boundaries="codes",
        escape_mode="off",
        code_oov_policy=policy,
    )
    if model == "length_policy":
        fit = solve_with_length_policy(
            fitting,
            _REFERENCE,
            "mdl_pr1",
            val_ciphertext=fitting,
            eval_ciphertext=page,
            config=config,
            pinned_codes=clues,
        ).solution
    else:
        fit = solve_cipher(
            fitting,
            _REFERENCE,
            val_ciphertext=fitting,
            eval_ciphertext=page,
            config=config,
            pinned_codes=clues,
        )
    context = decode_solution_start(
        fit, fit.best_start, fitting, _REFERENCE, config, pinned_codes=clues
    )
    key = final_key(context, clues)
    assert min(agreement for _, agreement in key.values()) < 1.0
    readings = [*(key[code][0] for code in tokens), clue, clue, "?"]
    assert fit.paths == (tuple(zip(page.split(), readings, strict=True)),)
    assert fit.decoded_text == "".join(readings)
    counts = Counter(page.split())
    assert decoded_code_map(fit) == {
        code: (reading, counts[code], agreement) for code, (reading, agreement) in key.items()
    }
