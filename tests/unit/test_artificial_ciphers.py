"""Artificial copies of the unsegmented ciphers, for every solver of the paper.

Invented originals and invented words stand in for the real ciphers and the source texts.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import accumulate, product
from pathlib import Path

import pytest
from attrs import evolve
from hypothesis import given, settings
from hypothesis import strategies as st

from benchmarks.paper_suite import store
from benchmarks.paper_suite.data.synthetic import synthetic_works
from benchmarks.paper_suite.local_run import run_local
from benchmarks.paper_suite.solvers.payloads import worker_payload
from benchmarks.paper_suite.spec import (
    HOME_CORPUS,
    UNSEGMENTED,
    Archive,
    Corpus,
    Cut,
    SaJob,
    Solver,
)
from replication.diagnostics import artificial_ciphers as artificial
from replication.diagnostics.artificial_ciphers import (
    SOURCES,
    Cipher,
    Model,
    choose_passage,
    cipher_jobs,
    cipher_requests,
    copy_of,
    encipher,
    grade,
    main,
    measure,
    median_uses,
    new_key,
    read_ciphers,
    read_words,
    readings,
    start_of,
    table,
    with_errors,
)
from replication.grading.gold import GoldArchive
from replication.tables import permutation_p

# Invented word lists; every letter of the language occurs.
_IT = (
    "il principe che non manda la nuoua con quel per di del se qui uenetia fo ambasciator "
    "xe hoggi grazia"
)
_FR = (
    "que le roi de pas pour la bonne nouuelle qui est ce que ie uous et du ministre en beaux "
    "faits gazette heyduk"
)
_WORDS = {Corpus.IT: tuple(_IT.split()), Corpus.FR: tuple(_FR.split())}
_SYLLABLES = tuple(map("".join, product("bcdfglmnprstu", "aeio")))
_ORIGINALS = st.sampled_from(UNSEGMENTED)
_SEEDS = st.integers(0, 10_000)


def _passage(corpus: Corpus, seed: int, words: int) -> tuple[str, ...]:
    """Return random words: one half common words, one half rare ones."""
    rng = random.Random(seed)
    rare = ["".join(rng.choices(_SYLLABLES, k=rng.randint(1, 4))) for _ in range(words)]
    return tuple(rng.choice((word, rng.choice(_WORDS[corpus]))) for word in rare)


def _model(original: Archive, seed: int) -> Model:
    """Return an invented original: a random system of numbers and random habits."""
    rng = random.Random(seed)
    null, end, sign, *free = rng.sample("0123456789", 10)
    nulls, breaks = rng.random() < 0.5, rng.random() < 0.5
    signs = artificial.SIGN_DIGITS.get(original, 0)
    pairs = ["".join(pair) for pair in product(free, repeat=2)]
    rng.shuffle(pairs)
    readings = [*"aaeeiioubcdfghlmnpqrstuxz", "che", "con", "di", "er", "qu", "que"]
    codes = [free[0], free[1], *pairs]  # two one-digit codes, which also begin longer codes
    return Model(
        letters=tuple((c, r, rng.randint(1, 40)) for c, r in zip(codes, readings, strict=False)),
        nulls=((null, 1),) if nulls else (),
        breaks=((end, 1),) if breaks else (),
        signs=tuple(f"{sign}{n:0{signs - 1}d}" for n in range(100)) if signs else (),
        null_rate=0.15 if nulls else 0.0,
        break_rate=0.1 if breaks else 0.0,
        sign_rate=0.06 if signs else 0.0,
        inside_rate=0.05 if nulls else 0.0,
        uses=12,
        glyphs=0,
        line=rng.randint(30, 120),
    )


def _cipher(original: Archive, seed: int, count: int) -> tuple[tuple[str, ...], Cipher]:
    """Return a copy of an invented original without errors, and its words."""
    words = _passage(HOME_CORPUS[original], seed, count)
    key, runs = copy_of(_model(original, seed), words, str(seed))
    return words, Cipher(f"{original}-1", "sanudo", original, readings(key), runs)


@given(original=_ORIGINALS, seed=_SEEDS)
@settings(max_examples=40, deadline=None)
def test_a_copy_has_the_measures_of_its_original(original: Archive, seed: int) -> None:
    model, copy = _model(original, seed), _cipher(original, seed, 1000)[1]
    again = measure(copy.gold(), copy.lines, model.uses)
    assert model.line - 5 < again.line <= model.line
    old, new = (
        Counter((len(code), reading) for code, reading, _ in item.letters)
        for item in (model, again)
    )
    assert old == new and len(again.nulls) == len(model.nulls)
    assert abs(again.null_rate - model.null_rate) < 0.04
    assert abs(again.break_rate - model.break_rate) < 0.04
    assert abs(again.sign_rate - model.sign_rate) < 0.02
    assert abs(again.inside_rate - model.inside_rate) < 0.02


@given(original=_ORIGINALS, seed=_SEEDS)
@settings(max_examples=60, deadline=None)
def test_a_new_key_keeps_the_system_of_the_numbers(original: Archive, seed: int) -> None:
    model = _model(original, seed)
    key = new_key(model, random.Random(seed))

    def numbers(item: Model) -> list[str]:
        marks = [code for code, _ in (*item.nulls, *item.breaks)]
        return [*(code for code, _, _ in item.letters), *marks, *item.signs]

    # One new name for each glyph turns every old number into a new one, in the same place.
    old, new = "".join(numbers(model)), "".join(numbers(key))
    names = dict(zip(old, new, strict=True))
    assert len(set(names.values())) == len(names) and "".join(names[g] for g in old) == new
    # Each reading keeps the length and the uses of its codes.
    assert Counter((len(c), r, n) for c, r, n in key.letters) == Counter(
        (len(c), r, n) for c, r, n in model.letters
    )
    # It moves only to a code that is used about as often.
    for width in (1, 2):
        old_uses, new_uses = (
            [uses for code, _, uses in item.letters if len(code) == width] for item in (model, key)
        )
        ranks = sorted(old_uses, reverse=True)
        for before, after in zip(old_uses, new_uses, strict=True):
            last = len(ranks) - 1 - ranks[::-1].index(before)
            assert (
                ranks[max(0, ranks.index(before) - 7)]
                >= after
                >= ranks[min(last + 7, len(ranks) - 1)]
            )


def test_two_seeds_give_two_keys() -> None:
    model = _model(Archive.CEVA, 1)
    assert new_key(model, random.Random(1)).letters != new_key(model, random.Random(2)).letters


@given(original=_ORIGINALS, seed=_SEEDS, count=st.integers(30, 200))
@settings(max_examples=60, deadline=None)
def test_the_true_boundaries_and_readings_give_the_text_back(
    original: Archive, seed: int, count: int
) -> None:
    words, cipher = _cipher(original, seed, count)
    known = {r for _, r, _ in _model(original, seed).letters if len(r) == 1}
    plain = "".join(run.text for run in cipher.runs)
    written = "".join(words)
    assert plain and (written == plain or not set(written) <= known)
    texts: dict[str, set[str]] = {}
    for run in cipher.runs:
        assert [e.start for e in run.elements] == [0, *(e.end for e in run.elements[:-1])]
        assert run.elements[-1].end == len(run.glyphs)
        assert "".join(e.text for e in run.elements) == run.text
        for element in run.elements:
            glyphs = run.glyphs[element.start : element.end]
            assert glyphs == element.code or glyphs[:1] + glyphs[2:] == element.code
            texts.setdefault(element.code, set()).add(element.text)
    assert all(len(found) == 1 for found in texts.values())  # no code has two meanings
    assert all(texts.get(code, {text}) == {text} for code, text in cipher.key.items())


def test_a_word_takes_the_longest_readings_and_leaves_out_an_unknown_letter() -> None:
    letters = (("11", "a", 1), ("12", "u", 1), ("13", "e", 1), ("14", "qu", 1), ("15", "que", 1))
    key = Model(letters, (), (), (), 0.0, 0.0, 0.0, 0.0, uses=1, glyphs=0, line=60)
    runs = encipher(("haqua", "que"), key, {}, random.Random(0))
    assert [e.text for e in runs[0].elements] == ["a", "qu", "a", "que"]


def test_a_null_inside_a_code_belongs_to_the_code() -> None:
    letters = (("12", "a", 1), ("3", "b", 1))
    key = Model(letters, (("5", 1),), (), (), 0.0, 0.0, 0.0, 1.0, uses=1, glyphs=0, line=60)
    (run,) = encipher(("aba",), key, {}, random.Random(0))
    assert run.glyphs == "1523152"
    assert [(e.start, e.end, e.code) for e in run.elements] == [
        (0, 3, "12"),
        (3, 4, "3"),
        (4, 7, "12"),
    ]


@given(original=st.sampled_from([a for a in UNSEGMENTED if HOME_CORPUS[a] == Corpus.IT]))
@settings(deadline=None)
def test_nulls_and_word_breaks_stand_between_words(original: Archive) -> None:
    words, cipher = _cipher(original, 11, 600)
    ends = {0, *accumulate(map(len, words))}
    at = 0
    for element in (e for run in cipher.runs for e in run.elements):
        at += len(element.text)
        assert element.kind in ("letter", "word") or at in ends


def test_errors_change_two_percent_of_the_glyphs_and_keep_the_plaintext() -> None:
    clean = _cipher(Archive.NUNZIO, 5, 3000)[1].runs
    noisy = with_errors(clean, 7)
    assert [run.text for run in noisy] == [run.text for run in clean]
    glyphs = sum(len(run.glyphs) for run in noisy)
    wrong = [
        sum(run.glyphs[e.start : e.end] != e.code for run in runs for e in run.elements)
        for runs in (clean, noisy)
    ]
    lost = sum(len(run.elements) for run in clean) - sum(len(run.elements) for run in noisy)
    assert 0.015 < (wrong[1] - wrong[0] + lost) / glyphs < 0.025
    assert with_errors(clean, 8) != noisy


@given(uses=st.integers(2, 20))
@settings(deadline=None)
def test_a_cipher_ends_where_the_typical_key_entry_has_enough_uses(uses: int) -> None:
    whole = _cipher(Archive.FARNESE, 3, 1500)[1]
    start = start_of(whole, "x", uses)
    assert start.runs == whole.runs[: len(start.runs)] and start.name == "x"
    before = evolve(start, runs=start.runs[:-1])
    assert median_uses(before) < uses <= median_uses(start)


def test_a_text_that_is_too_short_for_the_uses_is_refused() -> None:
    with pytest.raises(ValueError, match="too short"):
        start_of(_cipher(Archive.FARNESE, 3, 100)[1], "x", 200)


def test_titles_page_headers_and_line_ends_leave_no_trace(tmp_path: Path) -> None:
    page = "# A title\nScrive che il Sul¬ \n\nMDXXVI,  LUGLIO.\n211 \nmano va a la guer- \nra\n"
    header = "I  Diarii  di  M.  Sanuto.  —  Tom.  XLII. \n"
    path = tmp_path / "a.txt"
    path.write_text(page + header + "Città. \n", encoding="utf-8")
    assert " ".join(read_words(path)) == "scriue che il sulmano ua a la guerra citta"


def test_passages_are_prose_and_never_overlap() -> None:
    prose, names = _WORDS[Corpus.IT], tuple(f"nome{chr(97 + i)}" for i in range(20))
    common = SOURCES["sanudo"].common
    work = tuple(random.Random(1).choices(prose, k=3000)) + names * 150
    taken: list[tuple[int, range]] = []
    rng = random.Random(2)
    for _ in range(4):
        words = choose_passage((work,), 500, common, taken, rng)
        assert len(words) == 500 and not set(words) & set(names)
    places = [set(place) for _, place in taken]
    assert sum(map(len, places)) == len(set[int]().union(*places)) == 2000
    with pytest.raises(ValueError, match="no free passage"):
        choose_passage((names * 100,), 500, common, [], rng)


def _write_sources(root: Path) -> None:
    """Write the three source texts, and nothing else: no reference text."""
    folders = {
        "corpus-sanudo-diarii-20261110/raw": (Corpus.IT, 4),
        "reports-venetian-wikisource-20261223": (Corpus.IT, 2),
        "letters-voltaire-1757-wikisource-20261223": (Corpus.FR, 6),
    }
    for number, (folder, (corpus, files)) in enumerate(folders.items()):
        for i in range(files):
            text = " ".join(_passage(corpus, 10 * number + i, 9000))
            store.write_text_atomic(root / folder / f"{i}.txt", text)


def _invented(_: object) -> dict[Archive, tuple[GoldArchive, tuple[str, ...]]]:
    """Return an invented original for each real cipher."""
    ciphers = {a: _cipher(a, i, 700)[1] for i, a in enumerate(UNSEGMENTED)}
    return {a: (cipher.gold(), cipher.lines) for a, cipher in ciphers.items()}


def test_every_original_gets_two_copies_of_full_length(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_sources(tmp_path / "data")
    monkeypatch.setattr(artificial, "originals", _invented)
    monkeypatch.setattr(artificial, "REAL_USES", dict.fromkeys(UNSEGMENTED, 12))
    command = ["make", "--data-root", str(tmp_path / "data"), "--run-dir", str(tmp_path / "run")]
    assert main(command) == 0
    ciphers = read_ciphers(tmp_path / "run")
    printed = capsys.readouterr().out
    assert Counter(cipher.original for cipher in ciphers) == dict.fromkeys(UNSEGMENTED, 2)
    for cipher in ciphers:
        assert cipher.name in printed and 12 <= median_uses(cipher) < 14
    sources = Counter(cipher.source for cipher in ciphers)
    assert sources == {"sanudo": 5, "reports": 5, "voltaire": 4}
    # The ciphers are fixed before the first run: a second call changes nothing.
    assert main(command) == 1
    assert read_ciphers(tmp_path / "run") == ciphers


def _reference(*_: object) -> tuple[tuple[str, ...], ...]:
    """Return an invented reference text."""
    return synthetic_works(words=900)


def _ready(tmp_path: Path) -> tuple[Cipher, Path]:
    return _cipher(Archive.BAGNO, 3, 160)[1], tmp_path / "run"


def test_every_solver_gets_the_same_text_and_the_same_reference(tmp_path: Path) -> None:
    cipher, run_dir = _ready(tmp_path)
    cipher = evolve(cipher, runs=with_errors(cipher.runs, 1), seed=1602)
    requests = cipher_requests(cipher, _reference(), run_dir)
    solvers = Counter(Solver(job.solver) for job, _ in requests)
    cuts = solvers[Solver.SEG]
    assert solvers[Solver.JOINT] == 1 and 3 <= cuts <= 5 and solvers[Solver.PLAIN] == cuts
    assert solvers[Solver.CT2] == 3 * cuts and 0 < solvers[Solver.CTTS] <= 3 * cuts
    text = "".join(run.glyphs for run in cipher.runs)
    for job, record in requests:
        assert job.job_id.startswith("bagno-1.") and job.job_id.endswith(".s1602")
        assert store.as_record(record["config"])["seed"] == 1602
        inputs = store.as_record(record["inputs"])
        lines = store.lines_field(
            store.as_record(store.read_json(run_dir / store.text_field(inputs, "cipher"))), "fit"
        )
        assert "".join(lines).replace(" ", "") == text
        corpus = store.as_record(store.read_json(run_dir / store.text_field(inputs, "corpus")))
        assert store.works_field(corpus, "works") == _reference()
        assert worker_payload(run_dir, record)["job_id"] == job.job_id


def test_the_price_covers_only_the_chosen_ciphers_and_nothing_starts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    first, run_dir = _ready(tmp_path)
    second = evolve(first, name="bagno-2")
    store.write_json(run_dir / "ciphers.json", artificial.to_json((first, second)))
    monkeypatch.setattr(artificial, "load_corpus", _reference)
    command = ["run", "--run-dir", str(run_dir), "--data-root", str(tmp_path), "--max-usd", "50"]
    assert main([*command, "--only", "bagno-2"]) == 0
    jobs = len(cipher_requests(second, _reference(), tmp_path / "again"))
    assert f"to run {jobs};" in capsys.readouterr().out
    assert (run_dir / "bagno-2").exists() and not (run_dir / "bagno-1").exists()
    assert not store.output_path(run_dir, "bagno-2").parent.exists()


def test_a_small_cut_joins_only_where_it_changes_the_text() -> None:
    cipher = _cipher(Archive.BAGNO, 3, 160)[1]
    cuts = {job.cut for job in cipher_jobs(cipher) if isinstance(job, SaJob)}
    lines = tuple(run.glyphs for run in cipher.runs)
    for cut, small in ((Cut.UNIG, Cut.UNIG_SMALL), (Cut.W2, Cut.W2_SMALL)):
        differs = artificial.cut_text(cut, lines) != artificial.cut_text(small, lines)
        assert cut in cuts and (small in cuts) == differs


def test_a_perfect_output_scores_100_and_leads_the_table(tmp_path: Path) -> None:
    cipher, run_dir = _ready(tmp_path)
    store.write_json(run_dir / "ciphers.json", artificial.to_json((cipher,)))
    requests = cipher_requests(cipher, _reference(), run_dir)
    for job, record in requests:
        store.write_json(store.request_path(run_dir, job.job_id), record)
        right = job.solver == Solver.JOINT
        key = {
            e.code: {
                "text": e.text if right else "x",
                "role": e.kind if right and e.kind != "word" else "letter",
            }
            for run in cipher.runs
            for e in run.elements
        }
        spans = [
            [
                [e.start, e.end, e.code, key[e.code]["text"], key[e.code]["role"]]
                for e in run.elements
            ]
            for run in cipher.runs
        ]
        output = {
            "job_id": job.job_id,
            "status": "complete",
            "worker_revision": store.WORKER_REVISION,
            "config": record["config"],
            "frozen_key": key,
            "train_spans": spans,
            "eval_spans": [],
        }
        store.write_json(store.output_path(run_dir, job.job_id), output)
    rows, missing = grade(run_dir, (cipher,))
    assert not missing and len(rows) == len(requests)
    best = next(row for row in rows if row["solver"] == "joint")
    assert best["char_accuracy"] == best["weighted_key"] == best["boundary_f1"] == 100.0
    average = _line(table(rows, (cipher,), missing=0), "Average")
    assert average[-5] == "\\textbf{100.0}" and "textbf" not in "".join(average[-4:])


def _line(rendered: str, label: str, skip: int = 0) -> list[str]:
    lines = [line for line in rendered.splitlines() if label in line]
    return [cell.strip() for cell in lines[skip].removesuffix("\\\\").split("&")]


def _rows(scores: Mapping[str, Sequence[float]]) -> list[dict[str, object]]:
    """One graded job for each cipher and solver."""
    base: dict[str, object] = {"block": "main", "noise_pct": 0, "effort": 100, "lm_order": 3}
    return [
        base
        | {"archive": name, "solver": str(solver), "cut": "w2"}
        | {"char_accuracy": value, "weighted_key": 50 + value / 2}
        for name, values in scores.items()
        for solver, value in zip(artificial.SOLVERS, values, strict=True)
    ]


def _set() -> tuple[Cipher, ...]:
    """Return two copies of two originals."""
    return tuple(
        evolve(_cipher(original, 1, 600)[1], name=f"{original}-{number}")
        for original in (Archive.CEVA, Archive.FARNESE)
        for number in (1, 2)
    )


_SCORES = {
    "ceva-1": (90.0, 80.0, 70.0, 60.0, 50.0),
    "ceva-2": (70.0, 60.0, 70.0, 60.0, 90.0),
    "farnese-1": (50.0, 55.0, 30.0, 20.0, 10.0),
    "farnese-2": (60.0, 65.0, 30.0, 20.0, -40.0),
}


def test_the_table_gives_every_copy_and_the_averages() -> None:
    rendered = table(_rows(_SCORES), _set(), missing=0)
    labels = [line.split("&")[0].strip() for line in rendered.splitlines() if "\\cipher" in line]
    assert labels == ["\\cipher{Ceva}"] * 2 + ["\\cipher{Farnese}"] * 2
    # A score below zero counts as 0.
    assert _line(rendered, "Farnese", 1)[-5:] == ["60.0", "\\textbf{65.0}", "30.0", "20.0", "0.0"]
    assert _line(rendered, "Average")[-5:] == ["\\textbf{67.5}", "65.0", "50.0", "40.0", "37.5"]


def test_the_p_values_compare_the_originals_not_the_copies() -> None:
    rendered = table(_rows(_SCORES), _set(), missing=0)
    leads = ([10.0, -5.0], [10.0, 25.0], [20.0, 35.0], [10.0, 50.0])  # Ceva, Farnese
    expected = [f"{permutation_p(pair):.3f}" for pair in leads]
    assert _line(rendered, "$p$-value")[-5:] == ["", *expected]
    missing = [row for row in _rows(_SCORES) if row["archive"] != "ceva-2"]
    partial = table(missing, _set(), missing=5)
    assert "$p$-value" not in partial and "Average" not in partial and "PARTIAL: 5" in partial


def test_the_key_accuracy_belongs_to_the_setting_behind_each_score() -> None:
    rows = _rows(_SCORES)
    worse = {"cut": "unig", "char_accuracy": -50.0, "weighted_key": 100.0}
    rows += [row | worse for row in rows if row["solver"] != "joint"]
    line = _line(table(rows, _set(), missing=0), "weighted key accuracy")
    assert line[-5:] == ["\\textbf{83.8}", "82.5", "75.0", "70.0", "63.8"]


def test_the_joint_job_runs_on_the_local_cpu(tmp_path: Path) -> None:
    cipher, run_dir = _ready(tmp_path)
    requests = cipher_requests(cipher, _reference(), run_dir)
    job, record = next(pair for pair in requests if pair[0].solver == Solver.JOINT)
    config = {**store.as_record(record["config"]), "starts": 4, "updates": 12, "wave_size": 4}
    record = {**record, "config": config}
    limits = artificial.Limits(max_usd=1.0, gpus=1, cpus=1)
    run = artificial.build_run(run_dir, [(job, record)], limits)
    assert run_local(run, log=lambda _: None).code == 0
    # A second call finds the finished output.
    again = artificial.build_run(run_dir, [(job, record)], limits)
    assert again.done == {job.job_id} and not again.todo
