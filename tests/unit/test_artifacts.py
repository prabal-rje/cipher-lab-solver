"""The tables put each value at its own cell; the checks catch drift; the figures fit.

The smoke plan builds every artifact and passes every check.
"""

from __future__ import annotations

import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from attrs import evolve
from hypothesis import given
from hypothesis import strategies as st

from benchmarks.paper_suite import store
from benchmarks.paper_suite.matrix import build_plan, em_job
from benchmarks.paper_suite.prepare import job_config
from benchmarks.paper_suite.spec import (
    INVENTORY_B,
    SEGMENTED,
    UNSEGMENTED,
    Archive,
    ArrivalMode,
    Block,
    Cut,
    DecodeJob,
    EmJob,
    Mode,
    Plan,
    SaJob,
    Solver,
)
from replication.build_paper_artifacts import GradedRun, build, render, results_of
from replication.checks import (
    BREAKDOWN,
    CEILINGS,
    FIGURE_C1,
    FIGURE_FOUR,
    MAIN,
    METRICS,
    Artifacts,
    Context,
    check_labels_and_bold,
    check_main_inside_range,
    run_checks,
)
from replication.figures import (
    FourRow,
    Point,
    draw_figure_four,
    figure_c1_data,
    figure_four_rows,
    min_font_size,
)
from replication.grading.gold import ArchiveContract, load_contract
from replication.grading.rows import CONFIG_FIELDS
from replication.grading.select import PRESEGMENTED, select_winners
from replication.stats import ArchiveStats
from replication.style import MIN_POINTS
from replication.tables import (
    ABSENT,
    ARCHIVE_OF,
    ARCHIVES,
    COLUMNS,
    NOT_RUN,
    Results,
    choice_label,
    facts,
    main_results,
    number,
    own_data,
    percent,
    permutation_p,
    plain,
    planned_cells,
    table_rows,
)

type Option = tuple[str, int]
type Cell = tuple[Archive, Solver]

_OFFSET = {1601: -0.2, 1602: 0.0, 1603: 0.2}


def _base(archive: Archive, solver: Solver) -> float:
    """A different value for every (archive, solver) cell."""
    return 40.0 + 5 * ARCHIVES.index(archive) + COLUMNS.index(solver)


def _option(job: EmJob | SaJob) -> Option:
    return str(job.cut), job.ngram_order if isinstance(job, SaJob) else job.lm_order


def _row(job: EmJob | SaJob, winner: Option) -> dict[str, object]:
    value = _base(job.archive, job.solver) + _OFFSET[job.seed]
    value -= 0.0 if _option(job) == winner else 30.0
    order = "ngram_order" if isinstance(job, SaJob) else "lm_order"
    row: dict[str, object] = {
        "block": "main",
        "archive": str(job.archive),
        "solver": str(job.solver),
        "cut": str(job.cut),
        order: _option(job)[1],
        "seed": job.seed,
        "noise_pct": 0,
        "effort": 100,
        "char_accuracy": value,
        "key_accuracy": value - 10,
        "weighted_key": value - 5,
        "occurrence_hits": round((value - 20) * 10),
        "occurrence_total": 1000,
    }
    if isinstance(job, SaJob):
        row |= {"ceiling_hits": round((value - 10) * 10), "ceiling_total": 1000}
    return row


def _fixture() -> tuple[GradedRun, dict[Cell, Option], dict[Archive, ArchiveContract]]:
    plan = build_plan(Mode.FULL_B2W, INVENTORY_B, max_usd=1e9)
    jobs = [
        job
        for job in plan.jobs
        if isinstance(job, EmJob | SaJob) and job.block == Block.MAIN and job.noise_pct == 0
    ]
    options: dict[Cell, set[Option]] = defaultdict(set)
    for job in jobs:
        options[job.archive, job.solver].add(_option(job))
    chosen = {
        cell: sorted(found)[(ARCHIVES.index(cell[0]) + COLUMNS.index(cell[1])) % len(found)]
        for cell, found in options.items()
    }
    rows = tuple(_row(job, chosen[job.archive, job.solver]) for job in jobs)
    cells = store.as_record(select_winners(rows)["cells"])
    winners = {key: store.as_record(value) for key, value in cells.items()}
    status: dict[str, object] = {"planned": len(rows), "complete": len(rows), "missing": []}
    run = GradedRun(plan, rows, (), winners, {}, status)
    return run, chosen, load_contract()


def _smoke_row(job: EmJob | SaJob, index: int, terms: ArchiveContract) -> dict[str, object]:
    """A row in the shape of ``replication.grade``; Cosimo I has no gold, so no grades."""
    config = job_config(job, job.cut, 10_000)
    kind = "sa" if isinstance(job, SaJob) else "em"
    row: dict[str, object] = {"job_id": job.job_id, "kind": kind, "effort": 100}
    row |= {name: config[name] for name in CONFIG_FIELDS if name in config}
    row |= {"fit_seconds": 600.0 + index, "total_seconds": 660.0 + index}
    if isinstance(job, EmJob):
        row |= {"selected_start": 0, "lower_bound": -7.0, "val_bpg": 2.5}
    if job.block == Block.TRUEKEY:
        row["true_key"] = {"lower_bound": -6.5}
    if terms.split == "none":
        return row
    value = 20.0 + (7 * index) % 70
    row |= {"char_accuracy": value, "key_accuracy": value - 5, "weighted_key": value - 3}
    row |= {"occurrence_hits": round(value * 10), "occurrence_total": 1000}
    if isinstance(job, SaJob):
        row |= {"ceiling_hits": round(value * 10) + 50, "ceiling_total": 1000}
    return row


def _start(source: str, start: int) -> dict[str, object]:
    fields: dict[str, object] = {"job_id": source, "start": start, "rank": start + 1}
    fields["status"] = "stationary"
    fields |= {"lower_bound": start / 10 - 20, "val_bpg": 2.5}
    return fields | {"char_accuracy": float(start % 90), "key_accuracy": float(start % 80)}


def _smoke_run(plan: Plan, contract: dict[Archive, ArchiveContract]) -> GradedRun:
    """Every graded row of the smoke plan: job rows, effort rows, per-start rows."""
    jobs = [job for job in plan.jobs if isinstance(job, EmJob | SaJob)]
    rows = [_smoke_row(job, i, contract[job.archive]) for i, job in enumerate(jobs)]
    starts: list[dict[str, object]] = []
    for source in (job.source_job_id for job in plan.jobs if isinstance(job, DecodeJob)):
        base = next(row for row in rows if row["job_id"] == source)
        rows += [{**base, "effort": r, "char_accuracy": float(r)} for r in (1, 4, 16, 32)]
        starts += [_start(source, start) for start in range(100)]
    cells = store.as_record(select_winners(rows)["cells"])
    winners = {key: store.as_record(value) for key, value in cells.items()}
    planned = sum(isinstance(job, EmJob | SaJob | DecodeJob) for job in plan.jobs)
    status: dict[str, object] = {"planned": planned, "complete": planned, "missing": []}
    return GradedRun(plan, tuple(rows), tuple(starts), winners, {}, status)


def _stats(contract: dict[Archive, ArchiveContract]) -> dict[Archive, ArchiveStats]:
    shape = ((1, 2), (1, 3), 1.5, 3, (0, 4.0, 28), 1, 0, 5)
    return {
        a: ArchiveStats(a, contract[a].regular, contract[a].graded_glyphs, *shape, _true_key(a))
        for a in ARCHIVES
    }


def _true_key(archive: Archive) -> float:
    """A value above every solver cell, so a wrong bold mark shows."""
    return 90.0 + ARCHIVES.index(archive)


def _context(run: GradedRun, contract: dict[Archive, ArchiveContract]) -> Context:
    return Context(run.winners, contract, _stats(contract), planned_cells(run.plan), ())


def _table(artifacts: Artifacts, name: str) -> dict[Archive, tuple[str, ...]]:
    return {ARCHIVE_OF[label]: cells for label, cells in table_rows(artifacts.texts[name])}


def _range(archive: Archive, solver: Solver, winner: Option) -> str:
    base = _base(archive, solver)
    label = choice_label(solver, *winner)
    return f"{base - 0.2:.1f}--{base + 0.2:.1f}" + (f" ({label})" if label else "")


def test_every_cell_holds_its_own_value_and_all_checks_pass() -> None:
    run, chosen, contract = _fixture()
    artifacts = render(run, _stats(contract), contract)
    main, ranges = _table(artifacts, MAIN), _table(artifacts, BREAKDOWN)
    metrics, ceilings = _table(artifacts, METRICS), _table(artifacts, CEILINGS)
    for archive in ARCHIVES:
        for column, solver in enumerate(COLUMNS):
            if archive in SEGMENTED and solver == Solver.SEG:
                assert plain(main[archive][column + 1])[0] == ranges[archive][column] == NOT_RUN
                continue
            base = _base(archive, solver)
            assert plain(main[archive][column + 1])[0] == percent(base)
            assert ranges[archive][column] == _range(archive, solver, chosen[archive, solver])
            if solver in PRESEGMENTED:
                assert run.winners[f"{solver}.{archive}"]["cut"] == chosen[archive, solver][0]
            if archive in UNSEGMENTED:
                key = f"{number(base - 10)} / {number(base - 5)}"
                assert plain(metrics[archive][column + 1])[0] == key
    assert [main[a][-1] for a in UNSEGMENTED] == [percent(_true_key(a)) for a in UNSEGMENTED]
    assert {main[a][-1] for a in SEGMENTED} == {NOT_RUN}
    for archive in UNSEGMENTED:
        joint, ct2, ctts = (_base(archive, s) for s in (Solver.JOINT, Solver.CT2, Solver.CTTS))
        actual_ceiling = [f"{number(b - 20)} / {number(b - 10)}" for b in (ct2, ctts)]
        assert ceilings[archive] == (number(joint - 20), *actual_ceiling)
    checks = run_checks(artifacts, _context(run, contract))
    assert [c.name for c in checks if not c.passed] == [], checks


def test_the_smoke_plan_builds_every_artifact_and_passes_every_check(tmp_path: Path) -> None:
    plan = build_plan(Mode.SMOKE, INVENTORY_B, max_usd=15.0)
    contract = load_contract()
    used = {job.archive for job in plan.jobs if isinstance(job, EmJob | SaJob)}
    stats = {a: s for a, s in _stats(contract).items() if a in used}
    checks = build(_smoke_run(plan, contract), tmp_path, stats, contract)
    assert (len(plan.jobs), [c for c in checks if not c.passed]) == (63, [])
    latex = "0 Overfull lines" if shutil.which("pdflatex") else "not run: pdflatex is not on PATH"
    assert {c.name: c.detail for c in checks}["latex"] == latex
    assert store.as_record(store.read_json(tmp_path / "checks.json"))["passed"] is True


def test_a_planted_out_of_range_main_value_fails_the_range_check() -> None:
    run, _, contract = _fixture()
    artifacts = render(run, _stats(contract), contract)
    context = _context(run, contract)
    assert check_main_inside_range(artifacts, context).passed
    ceva = re.escape(percent(_base(Archive.CEVA, Solver.JOINT)))
    planted = re.sub(
        rf"(\\cipher\{{Ceva\}} & Italian & ){ceva} &", r"\g<1>40.3 &", artifacts.texts[MAIN]
    )
    assert planted != artifacts.texts[MAIN]
    texts = {**artifacts.texts, MAIN: planted}
    check = check_main_inside_range(
        Artifacts(texts, artifacts.pdfs, artifacts.figure_data), context
    )
    assert not check.passed and "ceva joint: 40.3 outside 39.8--40.2" in check.detail


def test_the_checks_read_accuracies_below_zero() -> None:
    run, _, contract = _fixture()
    below = {1601: -9.0, 1602: -4.5, 1603: 2.7}
    rows = tuple(
        {**row, "char_accuracy": below[int(str(row["seed"]))]}
        if (row["archive"], row["solver"]) == ("zodiac", "plain")
        else row
        for row in run.rows
    )
    artifacts = render(evolve(run, rows=rows), _stats(contract), contract)
    assert _table(artifacts, MAIN)[Archive.ZODIAC][3] == "-4.5"
    assert _table(artifacts, BREAKDOWN)[Archive.ZODIAC][2] == "-9.0--2.7"
    for check in (check_main_inside_range, check_labels_and_bold):
        assert check(artifacts, _context(run, contract)).passed


# Tables 2 and C4 of the paper: Joint EM, Segment before Joint EM, Plain EM, CrypTool 2, CTTS;
# then CrypTool 2 and CTTS with their own language data.
_PAPER: dict[Archive, tuple[float, ...]] = {
    Archive.CEVA: (65.9, 47.7, 18.4, 46.2, 38.6, 30.1, 39.5),
    Archive.NUNZIO: (75.4, 58.0, 17.8, 27.8, 36.4, 29.0, 36.7),
    Archive.FARNESE: (70.0, 55.9, 43.3, 22.8, 58.2, 23.1, 57.7),
    Archive.ACCIAIUOLI: (69.6, 51.2, 43.5, 51.9, 55.1, 46.5, 57.0),
    Archive.BAGNO: (65.5, 53.6, 50.2, 30.0, 59.5, 35.4, 62.5),
    Archive.LABBE: (82.0, 70.3, 41.7, 29.3, 78.8, 24.7, 78.6),
    Archive.KAUDERBACH: (54.0, 62.9, 40.9, 29.7, 56.5, 27.3, 56.6),
}


def _with_medians(columns: dict[Solver, int], left_out: Cell | None = None) -> Results:
    """Three runs whose median prints as the value of ``_PAPER`` in the column of a solver."""
    rows = tuple(
        {
            "block": "main",
            "archive": str(archive),
            "solver": str(solver),
            "cut": "w2",
            "ngram_order": 3,
            "seed": seed,
            "noise_pct": 0,
            "effort": 100,
            "char_accuracy": medians[column] - 0.04 + seed - 1602,
        }
        for archive, medians in _PAPER.items()
        for solver, column in columns.items()
        for seed in (1601, 1602, 1603)
        if (archive, solver) != left_out
    )
    cells = store.as_record(select_winners(rows)["cells"])
    winners = {key: store.as_record(value) for key, value in cells.items()}
    return Results(rows, winners, frozenset(), 3, {})


def _closing(tex: str) -> list[list[str]]:
    """The cells of the average row and of the p-value row."""
    lines = [line.strip().removesuffix("\\\\") for line in tex.splitlines()]
    return [
        [cell.strip() for cell in line.split("&")[1:]]
        for line in lines
        if line.startswith("\\emph{")
    ]


def test_the_printed_medians_give_the_averages_and_p_values_of_the_paper() -> None:
    ours = {solver: column for column, solver in enumerate(COLUMNS)}
    main, stats = _with_medians(ours), _stats(load_contract())
    assert _closing(main_results(main, stats)) == [
        ["", "\\textbf{68.9}", "57.1", "36.5", "34.0", "54.7", "93.0"],
        ["", "", "0.031", "0.016", "0.016", "0.031", ""],
    ]
    assert _closing(own_data(main, _with_medians({Solver.CT2: 5, Solver.CTTS: 6}))) == [
        ["\\textbf{68.9}", "34.0", "30.9", "", "54.7", "55.5", ""],
        ["", "0.016", "0.016", "", "0.031", "0.031", ""],
    ]
    # Six ciphers cannot stand for seven.
    partial = _with_medians(ours, left_out=(Archive.CEVA, Solver.CTTS))
    average, p_values = _closing(main_results(partial, stats))
    assert (average[5], p_values[5]) == (ABSENT, ABSENT)
    assert (average[4], p_values[4]) == ("34.0", "0.016")


@given(st.lists(st.integers(-60, 60), min_size=1, max_size=8))
def test_the_p_value_is_the_share_of_sign_choices_as_far_from_zero(differences: list[int]) -> None:
    sums = Counter({0: 1})
    for size in differences:
        wider: Counter[int] = Counter()
        for total, count in sums.items():
            wider[total + size] += count
            wider[total - size] += count
        sums = wider
    far = sum(count for total, count in sums.items() if abs(total) >= abs(sum(differences)))
    assert permutation_p(differences) == far / 2 ** len(differences)


def test_each_kp_one_macro_reads_the_rows_of_one_solver() -> None:
    accuracy = {("zodiac", "joint"): 90.0, ("zodiac", "plain"): 60.0}
    accuracy |= {("borg", "joint"): 80.0, ("borg", "plain"): 50.0}
    rows = tuple(
        {
            "block": "kp1",
            "archive": archive,
            "solver": solver,
            "seed": seed,
            "char_accuracy": median + seed - 1602,
        }
        for (archive, solver), median in accuracy.items()
        for seed in (1601, 1602, 1603)
    )
    macros = facts(Results(rows, {}, frozenset(), 3, {}), {}, {}, {}).splitlines()
    assert [line for line in macros if "KpOne" in line] == [
        "\\newcommand{\\KpOneBorg}{80.0}",
        "\\newcommand{\\KpOneZodiac}{90.0}",
        "\\newcommand{\\KpOneZodiacPlain}{60.0}",
    ]


def test_the_mean_macros_need_all_seven_unsegmented_ciphers() -> None:
    run, _, contract = _fixture()
    results = results_of(run, contract)
    best = {str(a): {"w2": 30.0, "pairs": 60.0 + i} for i, a in enumerate(UNSEGMENTED)}
    assert _means(facts(results, {}, best, {})) == {"JointEmMean": "55", "OneLetterKeyMean": "63"}
    del best["ceva"]
    assert _means(facts(results, {}, best, {}))["OneLetterKeyMean"] == ABSENT


def _means(tex: str) -> dict[str, str]:
    return dict(re.findall(r"\\newcommand\{\\(\w+Mean)\}\{([^}]*)\}", tex))


def test_figure_four_removes_nulls_and_word_breaks_together() -> None:
    accuracy = {
        "no_consistency": 11.0,
        "no_length_penalty": 12.0,
        "no_nulls": 13.0,
        "no_word_breaks": 14.0,
        "no_nulls_or_word_breaks": 15.0,
    }
    fields = {"block": "abl", "archive": "ceva", "solver": "joint", "lm_order": 3, "corpus": "it"}
    rows = tuple(
        {**fields, "noise_pct": 0, "effort": 100, "ablation": name, "char_accuracy": value}
        for name, value in accuracy.items()
    )
    drawn = figure_four_rows(Results(rows, {}, frozenset(), 1, {}))
    shown = {row.label: row.points[0].median for row in drawn if row.points and row.points[0]}
    assert shown == {
        "No consistency penalty": 11.0,
        "No cipher element length penalty": 12.0,
        "No support for nulls or word breaks": 15.0,
    }


def test_the_label_of_a_wide_range_stays_right_of_the_axis() -> None:
    wide, narrow = Point(61.4, 5.0, 62.0, 3), Point(70.0, 69.0, 71.0, 3)
    figure = draw_figure_four([FourRow("row", "4 starts", (wide, narrow, None))])
    left, middle = (axis.texts[0] for axis in figure.axes[:2])
    assert (left.get_text(), middle.get_text()) == ("61.4", "70.0")
    assert left.get_position()[0] > wide.high and middle.get_position()[0] < narrow.low


def test_the_noise_panel_shows_the_better_size_list_at_each_rate() -> None:
    accuracy = {(5, "unig"): 39.0, (10, "unig"): 15.0, (10, "unig_small"): 22.0}
    accuracy |= {(15, "unig"): -18.0, (15, "unig_small"): -25.0}
    fields = {"block": "noise", "archive": "ceva", "solver": "seg", "lm_order": 3, "effort": 100}
    rows = tuple(
        {**fields, "noise_pct": pct, "cut": cut, "char_accuracy": value}
        for (pct, cut), value in accuracy.items()
    )
    winners = {"seg.ceva": {"cut": "unig", "order": 3}}
    panel = figure_c1_data(Results(rows, winners, frozenset(), 1, {}), (), 1601).noise
    seg = next(series for series in panel if series.solver == Solver.SEG)
    assert [None if p is None else p.median for p in seg.points] == [None, 39.0, 22.0, -18.0]


def test_ranked_starts_follow_the_job_id_of_the_graded_row() -> None:
    ring = em_job(Block.MAIN, Archive.CEVA, Solver.JOINT, Cut.HIDDEN, arrival_mode=ArrivalMode.RING)
    assert ring.job_id.endswith(".s1601.ring")
    fields = {"block": "main", "archive": "ceva", "solver": "joint", "ablation": "full"}
    fields |= {"lm_order": 3, "corpus": "it", "noise_pct": 0, "seed": 1601, "effort": 100}
    truth = {
        "block": "truekey",
        "archive": "ceva",
        "lm_order": 3,
        "true_key": {"lower_bound": -7.5},
    }
    results = Results(({**fields, "job_id": ring.job_id}, truth), {}, frozenset(), 1, {})
    starts = [
        {
            "job_id": ring.job_id,
            "rank": rank,
            "char_accuracy": 30.0 * rank,
            "lower_bound": rank - 10,
        }
        for rank in (3, 1, 2)
    ]
    three = figure_c1_data(results, starts, 1601).starts[0]
    assert (three.lm_order, three.points, three.true_key) == (
        3,
        ((1, 30.0), (2, 60.0), (3, 90.0)),
        2.5,
    )


def test_figures_fill_the_text_width_without_author_metadata() -> None:
    run, _, contract = _fixture()
    artifacts = render(run, _stats(contract), contract)
    for name, height in ((FIGURE_FOUR, 3.84), (FIGURE_C1, 2.52)):
        pdf = artifacts.pdfs[name]
        box = re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([\d.]+)\s+([\d.]+)\s*\]", pdf)
        assert box is not None
        width, tall = (float(value) / 72 for value in box.groups())
        assert abs(width - 6.30) <= 0.02 and abs(tall - height) <= 0.02
        assert not any(key in pdf for key in (b"/Author", b"/Creator", b"/Producer"))
    figure = draw_figure_four(figure_four_rows(results_of(run, contract)))
    assert min_font_size(figure) >= MIN_POINTS
