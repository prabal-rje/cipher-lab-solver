"""Render LaTeX tables, Markdown summary, paper numbers JSON, and claim-to-receipt crosswalk.

File map:
- Formatting and escaping: atomic UTF-8 writes, LaTeX escaping, and cell checks.
- LaTeX table emitters: Tables 2 and 3 and E1 to E4, plus the vector Figure E2.
- Markdown and JSON serializers: strict allow_nan=False JSON numbers and per-cell claim crosswalk.
- Public entrypoint: ``write_export_artifacts``.
"""

# pyright: strict

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final
from uuid import uuid4

from attrs import asdict

from .aggregators import (
    ExportBundle,
    L67FailureRow,
    PackageDFactorialRow,
    StressCaseRow,
    Table1Row,
    Table2Row,
    fmt_pct1,
)
from .comparisons import number, record
from .receipts import CompletenessReport, MetricSeries, is_obj_dict

# === Formatting and escaping ===

_TEX_ESCAPE_MAP: Final[dict[str, str]] = {
    "\\": "\\textbackslash{}",
    "%": "\\%",
    "&": "\\&",
    "$": "\\$",
    "#": "\\#",
    "_": "\\_",
    "{": "\\{",
    "}": "\\}",
    "~": "$\\sim$",
    "^": "\\textasciicircum{}",
    "‡": "$^\\ddagger$",
    "*": "$^\\ast$",
}
_TEX_ESCAPE_RE: Final = re.compile("|".join(re.escape(k) for k in _TEX_ESCAPE_MAP))


def tex_escape(text: str) -> str:
    """Escape plain text for LaTeX table cells.

    Examples:
        >>> tex_escape("Lampeter 5 (15%)")
        'Lampeter 5 (15\\\\%)'
    """
    return _TEX_ESCAPE_RE.sub(lambda m: _TEX_ESCAPE_MAP[m.group(0)], text)


def _write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


def _mean_range(series: MetricSeries) -> str:
    if series.min_val is None or series.max_val is None:
        return "-- & --"
    return f"{fmt_pct1(series.mean)} & {fmt_pct1(series.min_val)}--{fmt_pct1(series.max_val)}"


def _fmt_num(val: float | None, digits: int = 2, *, signed: bool = False) -> str:
    if val is None:
        return "n/a"
    return f"{val:+.{digits}f}" if signed else f"{val:.{digits}f}"


def _fmt_int_ratio(num: int | None, den: int | None) -> str:
    if num is None or den is None:
        return "n/a"
    return f"{num}/{den}"


# === LaTeX table emitters ===


def _subcell(value: str, index: int) -> str:
    """Preserve an absent second measure in partial exports.

    Examples:
        >>> _subcell("31.5 / 79.1", 1), _subcell("n/a", 1), _subcell("42.0%", 0)
        ('79.1', '--', '42.0')
    """
    cells = value.replace("%", "").split(" / ")
    return "--" if index >= len(cells) or cells[index] == "n/a" else cells[index]


def _tool_cells(row: Table1Row, index: int) -> tuple[str, ...]:
    fields = (row.joint_em_cell, row.seg_em_cell, row.ct2_cell, row.ctts_cell)
    return tuple(_subcell(value, index) for value in fields)


def _measure(row: Table1Row) -> str:
    return row.metric_label.replace("Non-null", "Excl. nulls")


def _render_table1_tex(rows: Sequence[Table1Row]) -> str:
    lines = [
        "% Table 2. Accuracy (%) by key entry and weighted by frequency.",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}",
        r"  \toprule",
        r"  Cipher & Measure & Joint EM & \emph{Segment then EM} & CrypTool 2 & CTTS \\",
        r"  \midrule",
    ]
    for r in rows:
        for index, metric in enumerate(_measure(r).split(" / ")):
            name = tex_escape(r.cipher) if index == 0 else ""
            cells = _tool_cells(r, index)
            lines.append("  " + " & ".join((name, metric, *cells)) + r" \\")
    lines.extend((r"  \bottomrule", r"\end{tabular*}", ""))
    return "\n".join(lines)


def _boundary_label(row: Table2Row) -> str:
    return "Supplied" if row.boundaries == "codes" else "Hidden"


def _group_c_cells(r: Table2Row) -> tuple[str, ...]:
    return (
        _fmt_num(r.gain_best_bpg, signed=True),
        _fmt_num(r.intact_cons_nonempty_incl_mark, 0),
        _fmt_num(r.max_jumbled_readings, 0),
    )


def _render_table2_tex(rows: Sequence[Table2Row]) -> str:
    lines = [
        "% Table 3. Gain in bits per glyph and readings including word breaks.",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrr@{}}",
        r"  \toprule",
        r"  Cipher & Boundaries & Gain & Rank & Intact & Shuffled ciphertext \\",
        r"  \midrule",
    ]
    for r in rows:
        gain, intact, maximum = _group_c_cells(r)
        rank = _fmt_int_ratio(r.rank, r.total_runs)
        lines.append(
            "  "
            + " & ".join((tex_escape(r.cipher), _boundary_label(r), gain, rank, intact, maximum))
            + r" \\"
        )
    lines.extend((r"  \bottomrule", r"\end{tabular*}", ""))
    return "\n".join(lines)


_PANELS: Final = {
    "table_e1_controlled": ("duration", "confirmation", "cuts", "entries", "scatter", "paired"),
    "table_e2_archival": ("seeds", "inventory", "contrasts"),
    "table_e3_sa_sensitivity": ("tools",),
    "table_e4_agreement": ("calibration", "stress", "longer", "letters"),
}
_LOCAL_ROWS: Final = {"duration", "seeds", "contrasts", "longer"}


def _tool_labels(rows: str) -> str:
    """Use the published names for panels B and C without altering the saved rows.

    Examples:
        >>> _tool_labels("Zodiac (340) & Text & 96.1")
        'Zodiac-408 (340) & Text & 96.1'
    """
    return (
        rows.replace("Zodiac (", "Zodiac-408 (")
        .replace("Unigram or supplied", "Unigram segmentation or supplied")
        .replace("Regular two-digit elements", "Known 2-digit cipher elements")
        .replace(
            "on the fitting text. Boundaries are given.",
            "on the fitting ciphertext with supplied boundaries.",
        )
    )


def _tables(bundle: ExportBundle) -> dict[str, str]:
    if bundle.control_results is None:
        return {}
    required = {k for group in _PANELS.values() for k in group} - _LOCAL_ROWS
    rows = bundle.control_results.get("tables")
    if not is_obj_dict(rows) or set(rows) != required:
        raise ValueError("Missing controls or inventory comparison.")
    result: dict[str, str] = {}
    for name, lines in rows.items():
        if not isinstance(lines, str) or not lines.strip():
            raise ValueError(f"Missing rows for {name}")
        result[name] = _tool_labels(lines.strip()) if name == "tools" else lines.strip()
    result["duration"] = "\n".join(_e1_rows(bundle))
    result["seeds"] = "\n".join(_seed_rows(bundle))
    result["longer"] = "\n".join(_longer(bundle.l67_rows))
    result["contrasts"] = "\n".join(_contrast_rows(bundle))
    return result


def _clean(tex: str) -> str:
    tex = tex.replace(r"G{\"o}rtz", "Görtz")
    flat = re.sub(r"\\(?:textbf|cipher)\{([^{}]*)\}", r"\1", tex)
    flat = flat.replace("~", " ").replace("$", "")
    return " ".join(flat.replace(r"\cipher", "").split())


def _check_main_table(row: Table1Row, lines: list[str]) -> None:
    name = row.cipher.split(" (")[0]
    first = next(i for i, line in enumerate(lines) if line.startswith(name))
    expected_input = [row.lang, row.vocab_str, _clean(tex_escape(row.nv_str))]
    if lines[first].split(" & ")[1:4] != expected_input:
        raise ValueError(f"Table 2, {name}: expected language, types and N/V {expected_input}")
    for i, _ in enumerate(row.metric_label.split(" / ")):
        expected = " & ".join(_tool_cells(row, i))
        if not lines[first + i].endswith(expected + r" \\"):
            raise ValueError(f"Table 2, {name}: expected {expected}")


def _supplementary(bundle: ExportBundle, manuscript: Path) -> dict[str, str]:
    """Export the actual typeset panels only after verifying their numerical rows.

    The header, caption, and short transcriptions live in one place. Each named
    data block is generated separately from the grade files, so a stale row
    or missing control in the manuscript stops publication.
    """
    rows = _tables(bundle)
    if not rows:
        return {}
    source = (manuscript / "appendices.tex").read_text(encoding="utf-8")
    category = source.split(r"\tightfloatpages")[-1]
    tables = re.findall(r"\\begin\{table\*\}.*?\\end\{table\*\}", category, re.DOTALL)
    output: dict[str, str] = {}
    for (name, keys), table in zip(_PANELS.items(), tables, strict=True):
        for key in keys:
            marker = "segmentation" if key == "cuts" else key
            start, stop = f"% Data: {marker}\n", f"% End: {marker}\n"
            _, data = table.split(start)
            body, _ = data.split(stop)
            if _clean(body) != _clean(rows[key]):
                raise ValueError(f"Rebuild {key} in {name}. Expected:\n{rows[key]}")
        output[name] = table + "\n"
    return output


def verify_manuscript_values(bundle: ExportBundle, manuscript: Path) -> None:
    r"""Require the published cells to match the control and benchmark exports.

    Args:
        bundle: Complete numerical export, including all additional controls.
        manuscript: Directory of the active LaTeX sources.

    Examples:
        >>> _clean(r"\cipher{Francia~32} & \textbf{42.8}")
        'Francia 32 & 42.8'
    """

    def read(stem: str) -> str:
        return (manuscript / f"{stem}.tex").read_text(encoding="utf-8")

    lines = [_clean(s) for s in read("table-main-results").splitlines() if " & " in s]
    for row in bundle.table1_rows:
        _check_main_table(row, lines)
    body = read("results")
    for r in bundle.table2_rows:
        name = r.cipher.split(" (")[0].replace("Gortz", "Görtz")
        expected = " & ".join(_group_c_cells(r))
        prefix = f"{name} & {r.lang} & {_boundary_label(r)} & "
        if not any(
            _clean(s).startswith(prefix) and expected in _clean(s) for s in body.splitlines()
        ):
            raise ValueError(f"Table 3, {name}: expected {expected}")
    _supplementary(bundle, manuscript)


def _e1_values(
    updates: int,
    nn: MetricSeries,
    all_scores: MetricSeries,
    cuts: float | None,
    seconds: float | None,
) -> str:
    f1 = "--" if cuts is None else fmt_pct1(cuts)
    return (
        f"{updates} & {_mean_range(nn)} & {_mean_range(all_scores)} & "
        f"{f1} & {_fmt_num(seconds, 0)} " + r"\\"
    )


def _e1_rows(bundle: ExportBundle) -> list[str]:
    rows: list[str] = []
    fixed: list[str] = []
    for r in bundle.ext_budget_rows:
        if rows:
            rows.append(r"\addlinespace[2pt]")
        label = tex_escape(r.regime_label)
        base = _e1_values(
            120, r.default_nonnull, r.default_all, r.default_boundary_f1, r.default_wall_s.mean
        )
        extra = _e1_values(
            240, r.ext240_nonnull, r.ext240_all, r.ext240_boundary_f1, r.ext240_wall_s.mean
        )
        rows.extend((f"{label} & {r.nv} & {base}", f"& & {extra}"))
        if r.fixed_nonnull and r.fixed_all:
            values = _e1_values(
                120, r.fixed_nonnull, r.fixed_all, r.fixed_boundary_f1, r.fixed_wall_s
            )
            fixed.append(f"Fixed, {label.split(' (')[0]} & {r.nv} & {values}")
    return [*rows, r"\midrule", *fixed]


def _cells(*items: str | int | None) -> str:
    return " & ".join("--" if v in (None, "n/a") else str(v) for v in items) + r" \\"


def _two_keys(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        raise ValueError("Both exploratory keys are required")
    return fmt_pct1((a + b) / 2)


def _longer(rows: Sequence[L67FailureRow]) -> list[str]:
    """Average only within one reading limit and one null rate.

    Examples:
        >>> _two_keys(.13, .166)
        '14.8'
    """
    cases = ((6, 4, 15), (7, 8, 15), (7, 8, 45))
    pairs = zip(rows[::2], rows[1::2], strict=True)
    result: list[str] = []
    for (a, b), (control, limit, nulls) in zip(pairs, cases, strict=True):
        label = f"Lampeter {control} ({nulls}% nulls)"
        if (a.regime_label, b.regime_label, a.key_seed, b.key_seed) != (label, label, 101, 102):
            raise ValueError(f"Expected keys 101 and 102 of {label}")
        result.append(
            _cells(
                rf"\cipher{{Lampeter}} {control}",
                limit,
                rf"{nulls}\%",
                _two_keys(a.boundary_f1_pct, b.boundary_f1_pct),
                _two_keys(a.nonempty_pct, b.nonempty_pct),
                _two_keys(a.exact_all_pct, b.exact_all_pct),
            )
        )
    return result


def _seconds(value: float | None) -> str:
    return "--" if value is None else f"{value:,.0f}"


def _seed_rows(bundle: ExportBundle) -> list[str]:
    if bundle.control_results is None:
        return []
    timings = record(bundle.control_results, "checks", "seed11")
    names = ("ceva", "morosini", "francia32", "nunzio", "acciaiuoli", "pallotto")
    out: list[str] = []
    for name, r in zip(names, bundle.archival_seeds, strict=True):
        row = record(timings, name)
        if row["joint"] != r.seed2_job_id or not r.seed2_job_id.endswith("_s11"):
            raise ValueError(f"Missing seed 11 for {name}")
        metrics = (
            r.primary_type_pct,
            r.seed2_type_pct,
            r.primary_shared_pct,
            r.seed2_shared_pct,
            r.primary_char_pct,
            r.seed2_char_pct,
        )
        out.append(
            _cells(
                r.cipher,
                r.primary_job_id.rsplit("_s", 1)[1],
                *[fmt_pct1(a) for a in metrics],
                _seconds(number(row, "joint_seconds")),
                _seconds(number(row, "fixed_seconds")),
            )
        )
    return out


def _contrast_rows(bundle: ExportBundle) -> list[str]:
    if bundle.control_results is None:
        return []
    _, acc, _ = bundle.archival_extra_contrasts
    sf, bz = bundle.given_archival_rows
    data = bundle.control_results
    blind = number(record(data, "zodiac_full", "blind"), "char_accuracy")

    def character(tool: str) -> str:
        selected = record(
            data, "local", "zodiac_408_all_" + tool, "metrics", "character", "selected"
        )
        return fmt_pct1(number(selected, "fraction"))

    return [
        _cells(
            "Acciaiuoli 1757",
            "Characters (three leaves)",
            *(
                _subcell(v, 0)
                for v in (acc.joint_em_cell, acc.seg_em_cell, acc.ct2_cell, acc.ctts_cell)
            ),
        ),
        _cells(
            "Sforza",
            "Characters (two letters)",
            fmt_pct1(sf.joint_primary_mean),
            "--",
            _subcell(sf.ct2_cell, 0),
            _subcell(sf.ctts_cell, 0),
        ),
        _cells(
            "Bazin",
            "Key entries",
            fmt_pct1(bz.joint_primary_mean),
            "--",
            _subcell(bz.ct2_cell, 0),
            _subcell(bz.ctts_cell, 0),
        ),
        _cells(
            "",
            "Weighted key",
            fmt_pct1(bz.joint_all_mean),
            "--",
            _subcell(bz.ct2_cell, 1),
            _subcell(bz.ctts_cell, 1),
        ),
        _cells(
            "Zodiac-408",
            "Characters (fit all 408)",
            fmt_pct1(blind),
            "--",
            character("ct25_language_null0"),
            character("ctts5"),
        ),
    ]


# === Markdown and JSON serializers ===


def _md_completeness(report: CompletenessReport) -> list[str]:
    lines = [
        "# Manuscript results",
        "",
        f"- All required pools complete: `{report.all_required_complete}`",
        "",
        "| Pool | Loaded | Expected | Required | Status |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for p in report.pools:
        status = "COMPLETE" if p.loaded == p.expected else f"MISSING {p.expected - p.loaded}"
        lines.append(f"| `{p.pool.name}` | {p.loaded} | {p.expected} | {p.required} | {status} |")
    if report.all_required_complete:
        lines.extend(
            (
                "",
                "Numerical tables in LaTeX",
                "",
                "- [Ablations and paired fits, Table E1](tables/table_e1_controlled.tex)",
                "- [Archive scores and reading limits, Table E2](tables/table_e2_archival.tex)",
                "- [External search settings, Table E3](tables/table_e3_sa_sensitivity.tex)",
                "- [Start agreement, Table E4](tables/table_e4_agreement.tex)",
            )
        )
    lines.append("")
    return lines


def _md_table1(rows: Sequence[Table1Row]) -> list[str]:
    lines = [
        "## Table 2. Artificial controls, archives and classic benchmarks",
        "",
        "All scores are percentages. Paired scores follow the order in the metric column.",
        "",
        "| Section | Cipher | Metric | Joint EM | Segment then EM | CrypTool 2 | CTTS |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        cells = (r.joint_em_cell, r.seg_em_cell, r.ct2_cell, r.ctts_cell)
        scores = " | ".join(cell.replace("%", "") for cell in cells)
        lines.append(f"| {r.section} | {r.cipher} | {_measure(r)} | {scores} |")
    lines.append("")
    return lines


def _md_table2(rows: Sequence[Table2Row]) -> list[str]:
    lines = [
        "## Table 3. Candidate readings and negative controls",
        "",
        (
            "| Group | Cipher | Gain (bits/glyph) | Rank | Usable controls | Intact readings "
            "| Most readings on shuffled ciphertext | Most nulls on shuffled ciphertext |"
        ),
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        gain, intact, maximum = _group_c_cells(r)
        lines.append(
            f"| {r.section} | {r.cipher} | {gain} | {_fmt_int_ratio(r.rank, r.total_runs)} | "
            f"{r.finite_shuffles}/{r.num_shuffles_loaded} | {intact} | {maximum} | "
            f"{r.max_jumbled_nulls} |"
        )
    lines.extend(("", "Readings include word breaks. Rank is descriptive.", ""))
    return lines


def _md_pkgd_and_l67(
    pkgd: Sequence[PackageDFactorialRow],
    stress: Sequence[StressCaseRow],
    l67: Sequence[L67FailureRow],
) -> list[str]:
    lines = [
        "## Additional checks with prose and verse",
        "",
        (
            "| Archive | Corpus | Inventory | Readings | Key (%) "
            "| Weighted key (%) | Characters (%) | Space marking probability |"
        ),
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in pkgd:
        lines.append(
            f"| {r.cipher} | {r.corpus} | {r.menu} | {r.num_units} | {fmt_pct1(r.key_type_pct)} | "
            f"{fmt_pct1(r.key_shared_pct)} | {fmt_pct1(r.char_acc_pct)} | "
            f"{_fmt_num(r.learned_p_mark, 3)} |"
        )
    lines.extend(
        (
            "",
            "## Additional stress cases",
            "",
            "Agreed readings and breaks count toward the total. Nulls are separate.",
            "",
            (
                "| Cipher | Reference | Words | LM order | Key (%) | Weighted key (%) "
                "| Readings | Breaks | Nulls | Total |"
            ),
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        )
    )
    for st in stress:
        lines.append(
            f"| {st.case_label} | {st.condition} | {st.ref_words:,} | {st.lm_order} | "
            f"{fmt_pct1(st.key_type_pct)} | "
            f"{fmt_pct1(st.key_shared_pct)} | {st.cons_lexical} | {st.cons_mark} | "
            f"{st.cons_empty} | {st.cons_nonempty_incl_mark} |"
        )
    lines.extend(
        (
            "",
            "## Exploratory controls with cipher elements of up to eight glyphs",
            "",
            "| Job ID | Regime | Excl. nulls (%) | All (%) "
            "| Boundary F1 (%) | Character error (%) |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        )
    )
    for r in l67:
        lines.append(
            f"| `{r.job_id}` | {r.regime_label} | {fmt_pct1(r.nonempty_pct)} | "
            f"{fmt_pct1(r.exact_all_pct)} | {fmt_pct1(r.boundary_f1_pct)} | {fmt_pct1(r.cer_pct)} |"
        )
    lines.append("")
    return lines


def _completeness_to_json(report: CompletenessReport) -> dict[str, object]:
    return {
        "all_required_complete": report.all_required_complete,
        "reuse_hash_mismatches": list(report.reuse_hash_mismatches),
        "pools": [
            {
                "pool": p.pool.name,
                "expected": p.expected,
                "loaded": p.loaded,
                "required": p.required,
                "missing_count": len(p.missing_ids),
                "missing_sample": list(p.missing_ids[:10]),
            }
            for p in report.pools
        ],
    }


def bundle_to_json(bundle: ExportBundle, report: CompletenessReport) -> dict[str, object]:
    """Collect the figures and table rows in the saved export format.

    Args:
        bundle: Statistics and source identifiers for each experiment.
        report: Counts for the eight input groups.

    Returns:
        A mapping with the same keys as the numerical export.

    Examples:
        >>> callable(bundle_to_json)
        True
    """
    return {
        "schema": "unified_v2_paper_numbers_v1",
        "completeness": _completeness_to_json(report),
        "manuscript_tables": {"table1": "Table 2", "table2": "Table 3"},
        "additional_results": {
            k: v for k, v in (bundle.control_results or {}).items() if k != "tables"
        },
        "table1": [asdict(r) for r in bundle.table1_rows],
        "table2": [asdict(r) for r in bundle.table2_rows],
        "archival_seeds": [asdict(r) for r in bundle.archival_seeds],
        "archival_extra_contrasts": [asdict(r) for r in bundle.archival_extra_contrasts],
        "given_archival": [asdict(r) for r in bundle.given_archival_rows],
        "classic_kp4": [asdict(r) for r in bundle.classic_kp4_rows],
        "null_breakdowns": [asdict(r) for r in bundle.null_breakdowns],
        "package_d": [asdict(r) for r in bundle.pkgd_rows],
        "stress": [asdict(r) for r in bundle.stress_rows],
        "l67_disclosure": [asdict(r) for r in bundle.l67_rows],
        "sa_sensitivity": [asdict(r) for r in bundle.sa_sens_rows],
        "ext_budget": [asdict(r) for r in bundle.ext_budget_rows],
        "fig4_ablations": [asdict(r) for r in bundle.ablation_points],
        "fig_e1_noise": {
            "lampeter5_v2": [asdict(r) for r in bundle.l5_noise_curve],
            "lampeter5_insertions": [asdict(r) for r in bundle.l5_insertions],
            "lampeter1_v2": [asdict(r) for r in bundle.l1_v2_noise_curve],
            "lampeter1_ct2": [asdict(r) for r in bundle.l1_ct2_noise_curve],
            "lampeter1_ctts": [asdict(r) for r in bundle.l1_ctts_noise_curve],
        },
    }


# === Public entrypoint ===


def write_export_artifacts(
    bundle: ExportBundle,
    report: CompletenessReport,
    out_dir: Path,
) -> tuple[Path, ...]:
    """Write all generated LaTeX tables, Markdown summary, paper numbers JSON, and crosswalk JSON.

    Args:
        bundle: Aggregated ``ExportBundle``.
        report: Completeness audit across all receipt pools.
        out_dir: Destination directory for generated export artifacts.

    Returns:
        Tuple of all written artifact paths.

    Examples:
        >>> callable(write_export_artifacts)
        True
    """
    tables_dir = out_dir / "tables"
    supplementary = _supplementary(bundle, Path(__file__).resolve().parents[2] / "manuscript")
    outputs: list[tuple[Path, str]] = [
        (tables_dir / "table1_main_results.tex", _render_table1_tex(bundle.table1_rows)),
        (tables_dir / "table2_grade_c.tex", _render_table2_tex(bundle.table2_rows)),
        (
            tables_dir / "fig_e2_shuffled.tex",
            r"\includegraphics[width=\textwidth]{figures/shuffled-ciphertext.pdf}" + "\n",
        ),
        (
            out_dir / "tables_summary.md",
            "\n".join(
                [
                    *_md_completeness(report),
                    *_md_table1(bundle.table1_rows),
                    *_md_table2(bundle.table2_rows),
                    *_md_pkgd_and_l67(bundle.pkgd_rows, bundle.stress_rows, bundle.l67_rows),
                ]
            ),
        ),
        (
            out_dir / "paper_numbers_unified_v2.json",
            json.dumps(bundle_to_json(bundle, report), indent=2, sort_keys=True, allow_nan=False)
            + "\n",
        ),
        (
            out_dir / "claim_to_receipt_crosswalk.json",
            json.dumps(
                {
                    "schema": "unified_v2_claim_crosswalk_v1",
                    "control_tables": list(_tables(bundle)),
                    "all_required_complete": report.all_required_complete,
                    "claim_count": len(bundle.crosswalk),
                    "claims": [asdict(c) for c in bundle.crosswalk],
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
        ),
    ]
    outputs.extend(
        (tables_dir / f"{name}_rows.tex", rows + "\n") for name, rows in _tables(bundle).items()
    )
    outputs.extend((tables_dir / f"{name}.tex", table) for name, table in supplementary.items())
    written: list[Path] = []
    for path, text in outputs:
        _write_atomic(path, text)
        written.append(path)
    return tuple(written)
