"""The ``tooldata`` block: CTTS and CrypTool 2 with the language data that each tool ships."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from attrs import evolve

from benchmarks.paper_suite import prepare, store
from benchmarks.paper_suite.data.archives import CipherText
from benchmarks.paper_suite.data.paths import DataRoots
from benchmarks.paper_suite.data.synthetic import synthetic_cipher, synthetic_works
from benchmarks.paper_suite.data.text import Works
from benchmarks.paper_suite.data.tool_data import ctts_text
from benchmarks.paper_suite.matrix import build_plan
from benchmarks.paper_suite.solvers.sa_requests import sa_output, sa_payload
from benchmarks.paper_suite.solvers.sa_worker import run_sa
from benchmarks.paper_suite.spec import (
    INVENTORY_B,
    Archive,
    Block,
    Corpus,
    Filters,
    Job,
    Mode,
    Solver,
)
from replication.diagnostics.tool_data_table import own_results
from replication.grading.select import select_winners
from replication.tables import Results, own_data, table_rows

_TOOLS = frozenset({Solver.CTTS, Solver.CT2})
_TABLE = b"\x1f\x8b\x00 a packed table"
_CTTS_WORDS = synthetic_works(seed=7, words=400)[0]
_FILES = {
    "corpus-ctts-texts-20261222/italian.txt": f"Già VIVA l'anno, jeri! {' '.join(_CTTS_WORDS)}",
    "corpus-ctts-texts-20261222/english.txt": "Every JOB is very good.",
    "corpus-ctts-texts-20261222/german.txt": "Für die Straße",
}

# Knows only "solve". It reads the first token ID as "Ä" and reports the tables it got.
_FAKE_CT2 = """
import json, pathlib, sys
args = sys.argv[1:]
option = {name: args[args.index(name) + 1] for name in ("--cipher", "--stats-dir", "--out-json")}
tables = {p.name: p.read_bytes().hex() for p in pathlib.Path(option["--stats-dir"]).iterdir()}
ids = sorted(set(open(option["--cipher"]).read().split()))
raw = {"best_cost": -5.0, "elapsed_seconds": 1.5, "mapping": dict.fromkeys(ids, "E")}
raw["mapping"][ids[0]] = chr(196)
raw |= {"alphabet": tables, "letter_limits": "--unigrams-json" in args}
with open(option["--out-json"], "w") as out:
    json.dump(raw, out)
"""


def _part(filters: Filters) -> tuple[Job, ...]:
    return build_plan(Mode.PART, INVENTORY_B, max_usd=1e9, filters=filters).jobs


def test_the_block_repeats_every_main_job_of_both_tools() -> None:
    main = _part(Filters(blocks=frozenset({Block.MAIN}), solvers=_TOOLS))
    own = _part(Filters(blocks=frozenset({Block.TOOLDATA})))
    assert len(own) == 585
    assert own == tuple(
        evolve(job, block=Block.TOOLDATA, job_id=job.job_id.replace("main.", "tooldata.", 1))
        for job in main
    )


def test_no_plan_holds_the_block_unless_a_filter_names_it() -> None:
    modes = (Mode.SMOKE, Mode.FULL_B2W, Mode.FULL_B2)
    plans = [build_plan(mode, INVENTORY_B, max_usd=1e9).jobs for mode in modes]
    plans.append(_part(Filters(solvers=_TOOLS)))
    ids = [job.job_id for jobs in plans for job in jobs]
    assert not [job_id for job_id in ids if job_id.startswith("tooldata.")]


@pytest.fixture
def roots(tmp_path: Path) -> DataRoots:
    data = tmp_path / "data"
    for name, text in _FILES.items():
        store.write_text_atomic(data / name, text)
    store.write_bytes_atomic(data / "corpus-cryptool2-tables-20261222/it-5gram-nocs.gz", _TABLE)
    return DataRoots(data, data, None, None)


def test_the_ctts_text_gets_the_letters_of_our_text(roots: DataRoots) -> None:
    assert ctts_text(Corpus.IT, roots)[0][:5] == ("gia", "uiua", "l", "anno", "ieri")
    assert ctts_text(Corpus.EN, roots) == (("every", "job", "is", "very", "good"),)
    assert ctts_text(Corpus.DE, roots) == (("fuer", "die", "strasse"),)


def _cipher(archive: Archive, _: DataRoots) -> CipherText:
    return synthetic_cipher(archive, glyphs=600)


def _reference(_: Corpus, __: DataRoots) -> Works:
    return synthetic_works(words=400)


@pytest.fixture
def requests(
    roots: DataRoots, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, dict[str, object]]:
    """The prepared requests of one Bagno cell, for both tools and both kinds of data."""
    monkeypatch.setattr(prepare, "load_archive", _cipher)
    monkeypatch.setattr(prepare, "load_corpus", _reference)
    blocks, only = frozenset({Block.MAIN, Block.TOOLDATA}), "*.bagno.ct*.pairs.g5.n00.s1601"
    filters = Filters(blocks=blocks, only=frozenset({only}))
    plan = build_plan(Mode.PART, INVENTORY_B, max_usd=1e9, filters=filters)
    assert prepare.write_requests(plan, roots, tmp_path / "run", stage=1) == 4
    paths = {job.job_id: store.request_path(tmp_path / "run", job.job_id) for job in plan.jobs}
    return {
        job_id.removesuffix(".pairs.g5.n00.s1601"): store.as_record(store.read_json(path))
        for job_id, path in paths.items()
    }


@pytest.mark.parametrize(
    ("tool", "ours", "own"),
    [
        ("ctts", {"corpus_text"}, {"corpus_text"}),
        ("ct2", {"corpus_text"}, {"ngram_table"}),
    ],
)
def test_a_tool_data_job_changes_only_the_language_data(
    requests: dict[str, dict[str, object]], tmp_path: Path, tool: str, ours: set[str], own: set[str]
) -> None:
    main, tooldata = (
        sa_payload(tmp_path / "run", requests[f"{block}.bagno.{tool}"])
        for block in ("main", "tooldata")
    )
    same = {name for name in main if main[name] == tooldata.get(name)}
    assert set(main) - same == {"job_id", "config"} | ours
    assert set(tooldata) - same == {"job_id", "config"} | own
    configs = [store.as_record(payload["config"]) for payload in (main, tooldata)]
    assert {name for name in configs[0] if configs[0][name] != configs[1][name]} == {
        "job_id",
        "block",
    }


def test_the_tools_get_the_shipped_files(
    requests: dict[str, dict[str, object]], tmp_path: Path
) -> None:
    ctts, ct2 = (
        sa_payload(tmp_path / "run", requests[f"tooldata.bagno.{tool}"]) for tool in ("ctts", "ct2")
    )
    assert ctts["corpus_text"] == " ".join(("gia uiua l anno ieri", *_CTTS_WORDS)).replace("v", "u")
    assert ct2["ngram_table"] == _TABLE


def test_cryptool_solves_with_its_own_table_and_letters(
    requests: dict[str, dict[str, object]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    program = tmp_path / "bin" / "ct2-hsa"
    store.write_text_atomic(program, f"#!{sys.executable}\n{_FAKE_CT2}")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(program.parent))
    record = requests["tooldata.bagno.ct2"]
    result = json.loads(json.dumps(run_sa(sa_payload(tmp_path / "run", record))))
    output = sa_output(tmp_path / "run", record, store.as_record(result))
    report = store.as_record(output["solver_report"])
    # One table of the tool, and its own letter frequencies.
    assert report["alphabet"] == {"it-5gram-nocs.gz": _TABLE.hex()}
    assert report["letter_limits"] is False
    key = store.as_record(output["frozen_key"])
    letters = [store.as_record(key[token])["text"] for token in sorted(key)]
    assert letters == ["ä", *["e"] * (len(letters) - 1)]


def _cell(
    block: str, solver: str, cut: str, order: int, scores: tuple[float, float, float]
) -> list[dict[str, object]]:
    base: dict[str, object] = {"block": block, "archive": "bagno", "solver": solver, "cut": cut}
    base |= {"noise_pct": 0, "effort": 100, "ngram_order": order}
    return [
        {**base, "seed": seed, "char_accuracy": score}
        for seed, score in zip((1601, 1602, 1603), scores, strict=True)
    ]


def test_the_table_picks_the_cut_and_order_of_the_own_runs_like_table_two() -> None:
    main = [
        *_cell("main", "joint", "none", 3, (60.0, 65.0, 70.0)),
        *_cell("main", "ct2", "w2", 4, (28.0, 30.0, 31.0)),
        *_cell("main", "ctts", "w2", 5, (58.0, 59.0, 60.0)),
    ]
    own = [
        *_cell("tooldata", "ct2", "w2", 4, (20.0, 21.0, 99.0)),
        *_cell("tooldata", "ct2", "pairs", 5, (30.0, 40.4, 41.0)),
        *_cell("tooldata", "ctts", "unig_small", 6, (70.0, 71.0, 72.0)),
    ]
    cells = store.as_record(select_winners(main)["cells"])
    winners = {name: store.as_record(cell) for name, cell in cells.items()}
    paper = Results(tuple(main), winners, frozenset(), 3, {})
    # The main rows in the second argument must not count.
    rows = dict(table_rows(own_data(paper, own_results([*main, *own], runs=3, partial=False))))
    assert rows["\\cipher{Bagno}"] == (
        "65.0",
        *("30.0", "40.4", "30.0--41.0 (Pairs, 5g)"),
        *("59.0", "\\textbf{71.0}", "70.0--72.0 (Unig$^*$, 6g)"),
    )
    assert set(rows["\\cipher{Ceva}"]) == {"n/a"}
