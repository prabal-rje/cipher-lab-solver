"""Table C6: boundaries and readings of the cipher elements, by the length of the reading."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from benchmarks.paper_suite import store
from benchmarks.paper_suite.spec import Archive
from replication.diagnostics.reading_length_table import GROUPS, counts, table
from replication.grading.gold import GoldArchive, GoldElement, GoldRun
from replication.grading.metrics import SpanRow
from replication.grading.sources import Kind
from replication.tables import COLUMNS, Results, Row

type Part = tuple[str, str, Kind]

_PARTS: tuple[Part, ...] = (
    ("11", "a", "letter"),
    ("22", "co", "letter"),
    ("33", "che", "letter"),
    ("4444", "roma", "word"),
    ("5", "", "null"),
    ("6", "", "break"),
    ("77", "", "unvalued"),
)


def _run(parts: Sequence[Part]) -> GoldRun:
    elements: list[GoldElement] = []
    for code, text, kind in parts:
        start = elements[-1].end if elements else 0
        elements.append(GoldElement(start, start + len(code), code, text, kind))
    glyphs, text = ("".join(part[i] for part in parts) for i in (0, 1))
    return GoldRun(glyphs, tuple(elements), text)


def _rows(run: GoldRun, letters: int) -> tuple[SpanRow, ...]:
    """Return the true boundaries with the first ``letters`` letters of each reading."""
    roles = {"null": "null", "break": "break"}
    return tuple(
        (e.start, e.end, e.code, e.text[:letters], roles.get(e.kind, "letter"))
        for e in run.elements
    )


@given(st.lists(st.sampled_from(_PARTS), min_size=2, max_size=30))
def test_boundaries_and_readings_are_counted_apart(parts: list[Part]) -> None:
    run = _run(parts)
    merged: SpanRow = (0, len(run.glyphs), run.glyphs, run.text, "letter")
    sizes = {name: sum(map(keep, run.elements)) for name, keep in GROUPS.items()}
    assert sum(sizes.values()) - sizes["All, with nulls and word breaks"] == sum(
        part[2] in ("letter", "word") for part in parts
    )
    for name, keep in GROUPS.items():
        n = sizes[name]
        assert counts([run], (_rows(run, 9),), "it", keep) == (n, n, n)
        assert counts([run], ((merged,),), "it", keep) == (0, 0, n)
        # A method that writes one letter for each code reads no longer reading right.
        short = sum(keep(e) and len(e.text) < 2 for e in run.elements)
        assert counts([run], (_rows(run, 1),), "it", keep) == (n, short, n)


def test_the_table_pools_the_winning_runs(tmp_path: Path) -> None:
    run = _run(_PARTS * 3)
    gold = GoldArchive(Archive.BAGNO, "fit", "it", {}, {}, (run,), {})
    store.write_json(tmp_path / "cipher.json", {"fit": [run.glyphs], "val": [], "eval": []})
    rows: list[Row] = []
    for solver in COLUMNS:
        for cut, letters in (("w2", 9 if solver == "joint" else 1), ("unig", 0)):
            for seed in (1, 2, 3):
                job = f"{solver}.{cut}.{seed}"
                spans = [[list(row) for row in _rows(run, letters)]]
                store.write_json(store.output_path(tmp_path, job), {"train_spans": spans})
                store.write_json(
                    store.request_path(tmp_path, job), {"inputs": {"cipher": "cipher.json"}}
                )
                name = "hidden" if solver == "joint" else cut
                rows.append(
                    {"job_id": job, "block": "main", "archive": "bagno", "solver": str(solver)}
                    | {"noise_pct": 0, "effort": 100, "seed": seed, "cut": name, "lm_order": 3}
                )
    joint = [row for row in rows if row["solver"] != "joint" or "w2" in str(row["job_id"])]
    winners = {f"{solver}.bagno": {"cut": "w2", "order": 3} for solver in COLUMNS[1:]}
    results = Results(tuple(joint), winners, frozenset(), 3, {})
    lines = table(results, {Archive.BAGNO: gold}, tmp_path).splitlines()
    cells = {line.split(" & ")[0].strip(): line.split(" & ")[1:] for line in lines if " & " in line}
    assert cells["One letter"] == ["3", "\\textbf{100 / 100}", *["100 / 100"] * 3, "100 / 100 \\\\"]
    assert cells["Three or more letters"][:3] == ["3", "\\textbf{100 / 100}", "100 / \\phantom{0}0"]
    assert cells["All, with nulls and word breaks"][:3] == ["18", "\\textbf{100 / 100}", "100 / 50"]
