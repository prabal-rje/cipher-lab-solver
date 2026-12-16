"""Single-source-of-truth exporter for ``paper_numbers.json``, Markdown, LaTeX, and figure CSVs.

Reads saved ``<out_dir>/jobs/*.json`` files (restricted to exact planned run IDs when a plan
is provided), aggregates via ``export_specs.py``, validates completeness and representability
ceilings, and emits:
- ``tables/paper_numbers.json`` (strict RFC-8259 JSON, ``allow_nan=False``)
- ``tables/tables_summary.md``
- ``tables/table_{2a_grade_a,2b_grade_b,3_grade_c,e1_grade_a_expanded}.tex``
- ``tables/table_{e2_stress,e3_sa_sensitivity,e4_efficiency,e4_sensitivity}.tex``
- ``tables/figures/{fig4,fig4_replay,fig5a,fig5b,figE1,figE2,figE2_replicates}.{json,csv}``

File map:
- Formatting helpers: ``_fmt_pct``, ``_fmt_num``, ``_fmt_stat_pct``, ``_tex_escape``.
- Renderers: ``_md_and_tex_*``, ``_write_csv``, ``_flatten_*``.
- Public entrypoint: ``ExportResult``, ``load_saved_job_records``, ``export_paper_artifacts``.
"""

from __future__ import annotations

import csv
import json
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final
from uuid import uuid4

from attrs import define

from .export_specs import applicable_historical_ceiling, build_paper_numbers
from .job_payloads import (
    is_obj_dict,
    is_obj_list,
    validate_saved_job_obj,
)
from .suite import ReproPlan, RunJobSpec

# === Formatting helpers ===


def _fmt_pct(val: object) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{100.0 * float(val):.1f}"
    return "n/a"


def _fmt_num(val: object, digits: int = 3) -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return f"{float(val):.{digits}f}"
    return "n/a"


def _fmt_stat_pct(stat: object) -> str:
    if not is_obj_dict(stat):
        return "n/a"
    mean = stat.get("mean")
    lo = stat.get("min")
    hi = stat.get("max")
    n = stat.get("n")
    if not isinstance(mean, (int, float)) or isinstance(mean, bool):
        return "n/a"
    has_range = (
        isinstance(n, int)
        and n > 1
        and isinstance(lo, (int, float))
        and isinstance(hi, (int, float))
    )
    if has_range:
        assert isinstance(lo, (int, float)) and isinstance(hi, (int, float))
        return f"{100.0 * float(mean):.1f} ({100.0 * float(lo):.1f}-{100.0 * float(hi):.1f})"
    return f"{100.0 * float(mean):.1f}"


def _write_atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


_TEX_ESCAPE_MAP: dict[str, str] = {
    "\\": "\\textbackslash{}",
    "%": "\\%",
    "&": "\\&",
    "$": "\\$",
    "#": "\\#",
    "_": "\\_",
    "{": "\\{",
    "}": "\\}",
    "~": "\\textasciitilde{}",
    "^": "\\textasciicircum{}",
}
_TEX_ESCAPE_RE = re.compile("|".join(re.escape(k) for k in _TEX_ESCAPE_MAP))


def _tex_escape(text: str) -> str:
    return _TEX_ESCAPE_RE.sub(lambda m: _TEX_ESCAPE_MAP[m.group(0)], text)


# === Markdown and LaTeX renderers ===


def _md_and_tex_t1(
    rows: Sequence[Mapping[str, object]], *, title: str = "Table 2 (Group A): Artificial Controls"
) -> tuple[list[str], str]:
    md = [
        f"## {title}",
        "",
        "| Cell | Solver | Arm | Noise | Exact All (%) | Non-Null (%) | Realized Ceil (%) "
        "| Bnd F1 (%) | Bnd P/R (%) | CER (%) | Cons Prec (%) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_rows: list[str] = []
    for r in rows:
        cell = str(r.get("cell", ""))
        sol = str(r.get("solver", ""))
        arm = str(r.get("arm", ""))
        noise = f"{r.get('noise_rate_pct', 0)}%"
        ea = _fmt_stat_pct(r.get("exact_all"))
        nn = _fmt_stat_pct(r.get("exact_nonnull"))
        cl = _fmt_stat_pct(r.get("ceiling_realized"))
        bf = _fmt_stat_pct(r.get("boundary_f1"))
        bp = _fmt_stat_pct(r.get("boundary_precision"))
        br = _fmt_stat_pct(r.get("boundary_recall"))
        cer = _fmt_stat_pct(r.get("cer"))
        cp = _fmt_stat_pct(r.get("cons_nonempty_prec"))
        md.append(
            f"| {cell} | {sol} | {arm} | {noise} | {ea} | {nn} | {cl} | {bf} | {bp}/{br} "
            f"| {cer} | {cp} |"
        )
        tex_rows.append(
            f"  {_tex_escape(cell)} & {_tex_escape(sol)} & {_tex_escape(arm)} & "
            f"{_tex_escape(noise)} & {_tex_escape(ea)} & {_tex_escape(nn)} & "
            f"{_tex_escape(cl)} & {_tex_escape(bf)} & {_tex_escape(cer)} \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{tabular}{@{}lllrccccc@{}}",
            "  \\toprule",
            "  Cell & Solver & Arm & Noise & Exact & Non-Null & Ceiling & Bnd F1 & CER \\\\",
            "  \\midrule",
            *tex_rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )
    return md, tex


# (case, cell, bnd, reading, null_s, scope, ct2_arm, em_arm, ctts_arm, field)
_E1_PANEL1_SPECS: Final[
    tuple[tuple[str, str, str, str, str, str, str, str, str, str], ...]
] = (
    ("L3", "A2", "Given", "1-let.", "15%", "All occ.", "ct2_nulls_off", "joint_em", "ctts_p7",
     "exact_all"),
    ("L3", "A2", "Given", "1-let.", "15%", "Non-null", "ct2_nulls_on", "joint_em", "ctts_p7",
     "exact_nonnull"),
    ("L3", "A2", "Given", "1-let.", "15%", "Non-null", "ct2_nulls_off", "joint_em", "ctts_p7",
     "exact_nonnull"),
    ("L3b", "A3", "Given", "1-let.", "30%", "All occ.", "ct2_nulls_on", "joint_em", "ctts_p7",
     "exact_all"),
    ("L3b", "A3", "Given", "1-let.", "30%", "All occ.", "ct2_nulls_off", "joint_em", "ctts_p7",
     "exact_all"),
    ("L3b", "A3", "Given", "1-let.", "30%", "Non-null", "ct2_nulls_on", "joint_em", "ctts_p7",
     "exact_nonnull"),
    ("L3b", "A3", "Given", "1-let.", "30%", "Non-null", "ct2_nulls_off", "joint_em", "ctts_p7",
     "exact_nonnull"),
    ("L1b", "A5", "Hidden", "1-let.", "0%", "All occ.", "ct2_nulls_on", "joint_em", "ctts_p7",
     "exact_all"),
    ("L4b", "B1", "Given", "1--4", "0%", "All occ.", "ct2_nulls_off", "joint_em", "ctts_p7",
     "exact_all"),
    ("L5", "B4", "Hidden", "1--4", "15%", "Non-null", "ct2_nulls_on", "joint_em", "ctts_p7",
     "exact_nonnull"),
    ("L5", "B4", "Hidden", "1--4", "15%", "All occ.", "ct2_nulls_on", "joint_em", "ctts_p7",
     "exact_all"),
    ("L6 (true)", "L6", "True", "1--4", "15%", "Non-null", "ct2_truecut_nulls_on",
     "known_boundaries", "ctts_truecut_p7", "exact_nonnull"),
    ("L6 (true)", "L6", "True", "1--4", "15%", "All occ.", "ct2_truecut_nulls_on",
     "known_boundaries", "ctts_truecut_p7", "exact_all"),
    ("L7 (30%)", "L7_n30", "Hidden", "1--8", "30%", "Non-null", "ct2_nulls_on", "joint_em",
     "ctts_p7", "exact_nonnull"),
    ("L7 (30%)", "L7_n30", "Hidden", "1--8", "30%", "All occ.", "ct2_nulls_on", "joint_em",
     "ctts_p7", "exact_all"),
    ("L7 (45%, 850)", "L7_n45_e850", "Hidden", "1--8", "45%", "Non-null", "ct2_nulls_on",
     "joint_em", "ctts_p7", "exact_nonnull"),
    ("L7 (45%, 850)", "L7_n45_e850", "Hidden", "1--8", "45%", "All occ.", "ct2_nulls_on",
     "joint_em", "ctts_p7", "exact_all"),
    ("L7 (45%, 425)", "L7_n45_e425", "Hidden", "1--8", "45%", "Non-null", "ct2_nulls_on",
     "joint_em", "ctts_p7", "exact_nonnull"),
    ("L7 (45%, 425)", "L7_n45_e425", "Hidden", "1--8", "45%", "All occ.", "ct2_nulls_on",
     "joint_em", "ctts_p7", "exact_all"),
    ("L7 (15% true)", "L7_n15", "True", "1--8", "15%", "Non-null", "ct2_truecut_nulls_on",
     "known_boundaries", "ctts_truecut_p7", "exact_nonnull"),
    ("L7 (15% true)", "L7_n15", "True", "1--8", "15%", "All occ.", "ct2_truecut_nulls_on",
     "known_boundaries", "ctts_truecut_p7", "exact_all"),
    ("L7 (45% true)", "L7_n45", "True", "1--8", "45%", "Non-null", "ct2_truecut_nulls_on",
     "known_boundaries", "ctts_truecut_p7", "exact_nonnull"),
    ("L7 (45% true)", "L7_n45", "True", "1--8", "45%", "All occ.", "ct2_truecut_nulls_on",
     "known_boundaries", "ctts_truecut_p7", "exact_all"),
)

_E1_OPTIONAL_PANEL1_SPECS: Final[
    tuple[tuple[str, str, str, str, str, str, str, str, str, str], ...]
] = (
    ("L6 (18.7k ref, true)", "L6_ref18720", "True", "1--4", "15%", "Non-null",
     "ct2_truecut_nulls_on", "known_boundaries", "ctts_truecut_p7", "exact_nonnull"),
    ("L6 (18.7k ref, true)", "L6_ref18720", "True", "1--4", "15%", "All occ.",
     "ct2_truecut_nulls_on", "known_boundaries", "ctts_truecut_p7", "exact_all"),
)


def _e1_row_lookup(
    rows: Sequence[Mapping[str, object]],
) -> dict[tuple[str, str, str], Mapping[str, object]]:
    out: dict[tuple[str, str, str], Mapping[str, object]] = {}
    for r in rows:
        if r.get("noise_rate_pct", 0) != 0:
            continue
        out[(str(r.get("cell", "")), str(r.get("solver", "")), str(r.get("arm", "")))] = r
    return out


def _fmt_mean_range(stat_obj: object) -> str:
    if not is_obj_dict(stat_obj):
        return "n/a"
    m, lo, hi = stat_obj.get("mean"), stat_obj.get("min"), stat_obj.get("max")
    if (
        isinstance(m, (int, float))
        and isinstance(lo, (int, float))
        and isinstance(hi, (int, float))
    ):
        return f"{float(m) * 100.0:.1f}% [{float(lo) * 100.0:.1f}--{float(hi) * 100.0:.1f}]"
    return _fmt_stat_pct(stat_obj)


def _e1_panel1(
    by_key: Mapping[tuple[str, str, str], Mapping[str, object]],
) -> tuple[list[str], list[str]]:
    md = [
        "### Panel 1: Controlled Comparisons and Exact Tool Ceilings",
        "",
        "| Case | Boundary | Reading | Null | Scope | CT2 Null | Joint EM "
        "| Seg->EM | CT2 Score | CT2 Ceil | CTTS Score | CTTS Ceil |",
        "| --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex: list[str] = []
    specs: list[tuple[str, str, str, str, str, str, str, str, str, str]] = list(
        _E1_PANEL1_SPECS
    )
    for opt in _E1_OPTIONAL_PANEL1_SPECS:
        if any(
            (opt[1], sol, arm) in by_key
            for sol, arm in (("joint-em", opt[7]), ("ct2", opt[6]), ("ctts", opt[8]))
        ):
            specs.append(opt)
    for case, cell, bnd, rdg, n_s, scope, ct2_arm, em_arm, ctts_arm, field in specs:
        c_field = "ceiling_nonnull_realized" if field == "exact_nonnull" else "ceiling_realized"
        r_em = by_key.get((cell, "joint-em", em_arm))
        r_seg = (
            None
            if bnd != "Hidden"
            else (
                by_key.get((cell, "joint-em", "sp_unigram_mdl"))
                or by_key.get((cell, "joint-em", "sp_unigram_w4"))
            )
        )
        r_ct2 = by_key.get((cell, "ct2", ct2_arm))
        r_ctts = by_key.get((cell, "ctts", ctts_arm))
        em_v = _fmt_stat_pct(None if r_em is None else r_em.get(field))
        seg_v = _fmt_stat_pct(None if r_seg is None else r_seg.get(field))
        c2_v = _fmt_stat_pct(None if r_ct2 is None else r_ct2.get(field))
        c2_c = _fmt_stat_pct(None if r_ct2 is None else r_ct2.get(c_field))
        ct_v = _fmt_stat_pct(None if r_ctts is None else r_ctts.get(field))
        ct_c = _fmt_stat_pct(None if r_ctts is None else r_ctts.get(c_field))
        flag = "On" if "nulls_on" in ct2_arm else "Off"
        md.append(
            f"| {case} | {bnd} | {rdg} | {n_s} | {scope} | {flag} | {em_v} | {seg_v} "
            f"| {c2_v} | {c2_c} | {ct_v} | {ct_c} |"
        )
        tex.append(
            f"  {_tex_escape(case)} & {_tex_escape(bnd)} & {_tex_escape(rdg)} & "
            f"{_tex_escape(n_s)} & {_tex_escape(scope)} & {flag} & {_tex_escape(em_v)} & "
            f"{_tex_escape(seg_v)} & {_tex_escape(c2_v)} & {_tex_escape(c2_c)} & "
            f"{_tex_escape(ct_v)} & {_tex_escape(ct_c)} \\\\"
        )
    return md, tex


def _e1_panel2_multi(
    label: str,
    cell: str,
    given_key: tuple[str, str],
    by_key: Mapping[tuple[str, str, str], Mapping[str, object]],
) -> list[tuple[str, str, str, str, str]]:
    r_em = by_key.get((cell, "joint-em", "joint_em"))
    r_un = by_key.get((cell, "joint-em", "sp_unigram_mdl")) or by_key.get(
        (cell, "joint-em", "sp_unigram_w4")
    )
    r_bp = by_key.get((cell, "joint-em", "sp_bpe_w4"))
    r_gv = by_key.get((given_key[0], "joint-em", given_key[1]))
    r_kk = by_key.get((cell, "joint-em", "known_key"))

    def _pr(r: Mapping[str, object] | None) -> str:
        if r is None:
            return "n/a"
        bp = _fmt_stat_pct(r.get("boundary_precision"))
        br = _fmt_stat_pct(r.get("boundary_recall"))
        return f"{bp} / {br}"

    def _f(r: Mapping[str, object] | None, key: str) -> str:
        return _fmt_stat_pct(None if r is None else r.get(key))

    def _mr(r: Mapping[str, object] | None) -> str:
        return _fmt_mean_range(None if r is None else r.get("exact_all"))

    return [
        (label, "Exact acc. (mean [min--max])", _mr(r_em), _mr(r_un), _mr(r_bp)),
        (label, "True-boundary fit", _f(r_gv, "exact_all"), "n/a", "n/a"),
        (label, "Known key (emp. upper bound)", _f(r_kk, "exact_all"), "n/a", "n/a"),
        (label, "Boundary precision / recall", _pr(r_em), _pr(r_un), _pr(r_bp)),
        (label, "Weighted key accuracy", _f(r_em, "key_tok_acc"), _f(r_un, "key_tok_acc"),
         _f(r_bp, "key_tok_acc")),
        (label, "Raw CER (lower better)", _f(r_em, "cer"), _f(r_un, "cer"), _f(r_bp, "cer")),
        (label, "Consensus precision", _f(r_em, "cons_nonempty_prec"),
         _f(r_un, "cons_nonempty_prec"), _f(r_bp, "cons_nonempty_prec")),
    ]


def _e1_panel2_hard(
    label: str,
    cell: str,
    by_key: Mapping[tuple[str, str, str], Mapping[str, object]],
    *,
    include_directional: bool,
) -> list[tuple[str, str, str, str, str]]:
    r_em = by_key.get((cell, "joint-em", "joint_em"))
    r_un = by_key.get((cell, "joint-em", "sp_unigram_mdl"))
    r_gv = by_key.get((cell, "joint-em", "known_boundaries"))
    r_kk = by_key.get((cell, "joint-em", "known_key"))

    def _f(r: Mapping[str, object] | None, key: str) -> str:
        return _fmt_stat_pct(None if r is None else r.get(key))

    def _pair(r: Mapping[str, object] | None, k1: str, k2: str) -> str:
        return "n/a" if r is None else f"{_f(r, k1)} / {_f(r, k2)}"

    rows = [
        (
            label,
            "Non-null exact [min--max]",
            _fmt_mean_range(None if r_em is None else r_em.get("exact_nonnull")),
            _fmt_mean_range(None if r_un is None else r_un.get("exact_nonnull")),
            "n/a",
        ),
        (label, "True-boundary fit (non-null)", _f(r_gv, "exact_nonnull"), "n/a", "n/a"),
        (label, "Known key (non-null)", _f(r_kk, "exact_nonnull"), "n/a", "n/a"),
        (label, "Boundary F1", _f(r_em, "boundary_f1"), _f(r_un, "boundary_f1"), "n/a"),
        (
            label,
            "Null prec. / recall",
            _pair(r_em, "null_precision", "null_recall"),
            _pair(r_un, "null_precision", "null_recall"),
            "n/a",
        ),
    ]
    if include_directional:
        def _dir(r: Mapping[str, object] | None) -> str:
            if r is None:
                return "n/a"
            return (
                f"{_f(r, 'dir_8_to_1')} / {_f(r, 'dir_1_to_8')} / {_f(r, 'dir_8_to_8')}"
            )

        rows.append((label, "Dir. 8->1 / 1->8 / 8->8", _dir(r_em), _dir(r_un), "n/a"))
    return rows


def _e1_panel2(
    by_key: Mapping[tuple[str, str, str], Mapping[str, object]],
) -> tuple[list[str], list[str]]:
    tuples = [
        *_e1_panel2_multi("Lampeter 4 (0% nulls)", "B3", ("B1", "joint_em"), by_key),
        *_e1_panel2_multi("Lampeter 5 (15% nulls)", "B4", ("B4", "known_boundaries"), by_key),
        *_e1_panel2_hard("Lampeter 6 (15% nulls)", "L6", by_key, include_directional=False),
        *_e1_panel2_hard("Lampeter 7 (15% nulls)", "L7_n15", by_key, include_directional=True),
        *_e1_panel2_hard("Lampeter 7 (45% nulls)", "L7_n45", by_key, include_directional=True),
    ]
    for lbl, cell in (("GerManC 1 (given)", "G48"), ("GerManC 2 (given)", "G122")):
        r_em = by_key.get((cell, "joint-em", "joint_em"))
        mr_s = _fmt_mean_range(None if r_em is None else r_em.get("exact_all"))
        tuples.append((lbl, "Exact acc. (mean [min--max])", mr_s, "n/a", "n/a"))
        wk_cer = (
            "n/a"
            if r_em is None
            else f"{_fmt_stat_pct(r_em.get('key_tok_acc'))} / {_fmt_stat_pct(r_em.get('cer'))}"
        )
        tuples.append((lbl, "Weighted key acc. / Raw CER", wk_cer, "n/a", "n/a"))
    md = [
        "### Panel 2: Secondary Measures, BPE Contrasts, and Upper Bounds",
        "",
        "| Control | Measure | Joint EM | Seg->EM (Unig.) | Seg->EM (BPE) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    tex: list[str] = []
    for ctrl, meas, v_em, v_un, v_bp in tuples:
        md.append(f"| {ctrl} | {meas} | {v_em} | {v_un} | {v_bp} |")
        tex.append(
            f"  {_tex_escape(ctrl)} & {_tex_escape(meas)} & {_tex_escape(v_em)} & "
            f"{_tex_escape(v_un)} & {_tex_escape(v_bp)} \\\\"
        )
    return md, tex


def _md_and_tex_e1(rows: Sequence[Mapping[str, object]]) -> tuple[list[str], str]:
    """Render Appendix Table E1 across both panels (10 comparison rows + 18 measure rows)."""
    by_key = _e1_row_lookup(rows)
    md1, tex1 = _e1_panel1(by_key)
    md2, tex2 = _e1_panel2(by_key)
    md = [
        "## Table E1: Expanded Group A Controls, Ceilings, and Secondary Measures",
        "",
        *md1,
        "",
        *md2,
    ]
    p1_hdr = (
        "  Case & Boundary & Reading & Null & Scope & CT2 Null & Joint EM "
        "& Seg.$\\to$EM & CT2 Score & CT2 Ceil & CTTS Score & CTTS Ceil \\\\"
    )
    tex_parts = [
        "\n".join(
            [
                "\\begin{tabular}{@{}lllllcrrrrrr@{}}",
                "  \\toprule",
                p1_hdr,
                "  \\midrule",
                *tex1,
                "  \\bottomrule",
                "\\end{tabular}",
            ]
        ),
        "\n".join(
            [
                "\\begin{tabular}{@{}llrrr@{}}",
                "  \\toprule",
                "  Control & Measure & Joint EM & Seg.$\\to$EM (Unig.) & Seg.$\\to$EM (BPE) \\\\",
                "  \\midrule",
                *tex2,
                "  \\bottomrule",
                "\\end{tabular}",
            ]
        ),
    ]
    return md, "\n\\vspace{4pt}\n".join(tex_parts)


def _md_and_tex_t2(rows: Sequence[Mapping[str, object]]) -> tuple[list[str], str]:
    md = [
        "## Table 2 (Group B & Classic): Archival and Classic Ciphers",
        "",
        "| Cipher | Solver | Arm | Kp | Ref | Key Type (%) | Shared Tok (%) | Char Acc (%) "
        "| Raw CER (%) | Nulls (FP) | Learned Null (%) | Appl Ceil (%) | C1 / C1+eps (%) |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_rows: list[str] = []
    for r in rows:
        cip = str(r.get("cipher", ""))
        sol = str(r.get("solver", ""))
        arm = str(r.get("arm", ""))
        kp = str(r.get("effective_kp", "n/a"))
        ref = str(r.get("reference", ""))
        kt = _fmt_pct(r.get("key_type_orth"))
        sh = _fmt_pct(r.get("key_shared_tok_orth"))
        ca = _fmt_pct(r.get("char_acc_orth"))
        rc = _fmt_pct(r.get("witness_cer"))
        mn = r.get("matched_null_types")
        wn = r.get("witness_null_types")
        fp = r.get("false_positive_null_types")
        nulls = f"{mn}/{wn}" if isinstance(mn, int) and isinstance(wn, int) and wn > 0 else "n/a"
        if isinstance(fp, int) and nulls != "n/a":
            nulls = f"{nulls} (FP {fp})"
        ln = _fmt_pct(r.get("learned_null_frac"))
        appl_c = _fmt_pct(applicable_historical_ceiling(r))
        c1 = _fmt_pct(r.get("ceiling_single_letter"))
        c1n = _fmt_pct(r.get("ceiling_single_letter_with_nulls"))
        both_c = "n/a" if c1 == "n/a" and c1n == "n/a" else f"{c1} / {c1n}"
        md.append(
            f"| {cip} | {sol} | {arm} | {kp} | {ref} | {kt} | {sh} | {ca} | {rc} "
            f"| {nulls} | {ln} | {appl_c} | {both_c} |"
        )
        tex_rows.append(
            f"  {_tex_escape(cip)} & {_tex_escape(sol)} & {_tex_escape(arm)} & {_tex_escape(kp)} & "
            f"{_tex_escape(kt)} & {_tex_escape(sh)} & {_tex_escape(ca)} & {_tex_escape(rc)} & "
            f"{_tex_escape(nulls)} & {_tex_escape(appl_c)} \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{tabular}{@{}lllrcccccc@{}}",
            "  \\toprule",
            "  Cipher & Solver & Arm & $K_p$ & Key Type & Shared Tok & Char Acc & Raw CER "
            "& Nulls & 1-Let Ceil \\\\",
            "  \\midrule",
            *tex_rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )
    return md, tex


def _md_and_tex_t3(rows: Sequence[Mapping[str, object]]) -> tuple[list[str], str]:
    md = [
        "## Table 3 / Figure E2: Group C Letters and Shuffle Calibration Anchors",
        "",
        "| Target | Cuts | Real (b/p) | Best Shuf (b/p) | Gap vs Best | Gap vs Med "
        "| p-val | Real Pins | Strongest Jumble Pins | R |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_rows: list[str] = []
    for r in rows:
        tgt = str(r.get("target", ""))
        cuts = str(r.get("boundaries", ""))
        real_s = _fmt_num(r.get("real_val_bpp"), 3)
        best_s = _fmt_num(r.get("max_shuffle_bpp"), 3)
        gb = _fmt_num(r.get("gap_over_best_bpg"), 3)
        gm = _fmt_num(r.get("gap_over_median_bpg"), 3)
        pv = _fmt_num(r.get("monte_carlo_p"), 3)
        rp = str(r.get("real_cons_nonempty", "n/a"))
        sp_raw = r.get("strongest_jumble_cons_nonempty")
        sp = str(r.get("max_shuffle_nonempty_pins", "n/a") if sp_raw is None else sp_raw)
        nf = str(r.get("num_shuffles", 0))
        md.append(
            f"| {tgt} | {cuts} | {real_s} | {best_s} | {gb} | {gm} | {pv} | {rp} | {sp} | {nf} |"
        )
        tex_rows.append(
            f"  {_tex_escape(tgt)} & {_tex_escape(cuts)} & {_tex_escape(real_s)} & "
            f"{_tex_escape(gb)} & {_tex_escape(gm)} & {_tex_escape(pv)} & "
            f"{_tex_escape(rp)} & {_tex_escape(sp)} \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{tabular}{@{}llcccccc@{}}",
            "  \\toprule",
            "  Target & Cuts & Real (b/p) & Best Gap & Med Gap & $p$ & Real Pins & Shuf Pins \\\\",
            "  \\midrule",
            *tex_rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )
    return md, tex


def _e2_panel1_and_2(
    grade_b: Sequence[Mapping[str, object]],
    null_rows: Sequence[Mapping[str, object]],
) -> tuple[list[str], list[str], list[str], list[str]]:
    md1 = [
        "### Panel 1: Group B Secondary Diagnostics",
        "",
        "| Cipher | Shared Tok (%) | Raw CER (%) | Learned Null (%) | 1-Let Ceil (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    tex1: list[str] = []
    md2 = [
        "### Panel 2: Witness Null-Type Recovery",
        "",
        "| Cipher | Solver | Arm | Gold Nulls | Recovered | False Positives |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    tex2: list[str] = []
    for r in grade_b:
        cip = str(r.get("cipher", ""))
        sh = _fmt_pct(r.get("key_shared_tok_orth"))
        rc = _fmt_pct(r.get("witness_cer"))
        ln = _fmt_pct(r.get("learned_null_frac"))
        c_raw = r.get("ceiling_single_letter_with_nulls")
        c_val = c_raw if c_raw is not None else r.get("ceiling_single_letter")
        c1 = _fmt_pct(c_val)
        md1.append(f"| {cip} | {sh} | {rc} | {ln} | {c1} |")
        tex1.append(
            f"  {_tex_escape(cip)} & {_tex_escape(sh)} & {_tex_escape(rc)} & "
            f"{_tex_escape(ln)} & {_tex_escape(c1)} \\\\"
        )
    for r in null_rows:
        cip = str(r.get("cipher", ""))
        sol = str(r.get("solver", ""))
        arm = str(r.get("arm", ""))
        wn = str(r.get("witness_null_types", "n/a"))
        mn = str(r.get("matched_null_types", "n/a"))
        fp = str(r.get("false_positive_null_types", "n/a"))
        md2.append(f"| {cip} | {sol} | {arm} | {wn} | {mn} | {fp} |")
        tex2.append(
            f"  {_tex_escape(cip)} & {_tex_escape(sol)} & {_tex_escape(arm)} & "
            f"{_tex_escape(wn)} & {_tex_escape(mn)} & {_tex_escape(fp)} \\\\"
        )
    return md1, tex1, md2, tex2


def _e2_morosini_legacy34_panel(
    leg_rows: Sequence[Mapping[str, object]],
) -> tuple[list[str], list[str]]:
    md_m = [
        "### Panel 1a: Morosini Legacy-34 Cohort (All Solvers)",
        "",
        "| Solver | Arm | Key Type (%) | Shared Tok (%) |",
        "| --- | --- | ---: | ---: |",
    ]
    tex_m: list[str] = []
    for r in leg_rows:
        sol = str(r.get("solver", ""))
        arm = str(r.get("arm", ""))
        lt = _fmt_pct(r.get("legacy34_type_orth"))
        ls = _fmt_pct(r.get("legacy34_shared_tok_orth"))
        md_m.append(f"| {sol} | {arm} | {lt} | {ls} |")
        tex_m.append(
            f"  {_tex_escape(sol)} & {_tex_escape(arm)} & "
            f"{_tex_escape(lt)} & {_tex_escape(ls)} \\\\"
        )
    return md_m, tex_m


def _e2_acciaiuoli_clerk_panel(
    acc_rows: Sequence[Mapping[str, object]],
) -> tuple[list[str], list[str]]:
    md_a = [
        "### Panel 1d: Acciaiuoli 1757 Clerk Decipherment (912 chars, R197--199)",
        "",
        "| Solver | Arm | Char Acc (1-CER_orth, %) | Raw CER (%) |",
        "| --- | --- | ---: | ---: |",
    ]
    tex_a: list[str] = []
    for r in acc_rows:
        sol = str(r.get("solver", ""))
        arm = str(r.get("arm", ""))
        ca = _fmt_pct(r.get("char_acc_orth"))
        rc = _fmt_pct(r.get("witness_cer"))
        md_a.append(f"| {sol} | {arm} | {ca} | {rc} |")
        tex_a.append(
            f"  {_tex_escape(sol)} & {_tex_escape(arm)} & "
            f"{_tex_escape(ca)} & {_tex_escape(rc)} \\\\"
        )
    return md_a, tex_a


def _e2_ct2_cttscap_panel(
    cap_rows: Sequence[Mapping[str, object]],
) -> tuple[list[str], list[str]]:
    md_c = [
        "### Panel 1c: CrypTool 2 on CTTS-Capped Cuts (S+1=122)",
        "",
        "| Cipher | Key Type (%) | Shared Tok (%) | Raw CER (%) |",
        "| --- | ---: | ---: | ---: |",
    ]
    tex_c: list[str] = []
    for r in cap_rows:
        cip = str(r.get("cipher", ""))
        kt = _fmt_pct(r.get("key_type_orth"))
        sh = _fmt_pct(r.get("key_shared_tok_orth"))
        rc = _fmt_pct(r.get("witness_cer"))
        md_c.append(f"| {cip} | {kt} | {sh} | {rc} |")
        tex_c.append(
            f"  {_tex_escape(cip)} & {_tex_escape(kt)} & {_tex_escape(sh)} & {_tex_escape(rc)} \\\\"
        )
    return md_c, tex_c


def _e2_given_boundary_panel(
    given_rows: Sequence[Mapping[str, object]],
) -> tuple[list[str], list[str]]:
    md_g = [
        "### Panel 1b: Given-Boundary Archival Checks (All Solvers, K_p=4 and K_p=1)",
        "",
        "| Cipher | Solver | Arm | K_p | Key Type (%) | Shared Tok (%) "
        "| Char Acc (%) | Raw CER (%) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_g: list[str] = []
    for r in given_rows:
        cip = str(r.get("cipher", ""))
        sol = str(r.get("solver", ""))
        arm = str(r.get("arm", ""))
        kp = str(r.get("effective_kp", "n/a"))
        kt = _fmt_pct(r.get("key_type_orth"))
        sh = _fmt_pct(r.get("key_shared_tok_orth"))
        ca = _fmt_pct(r.get("char_acc_orth"))
        rc = _fmt_pct(r.get("witness_cer"))
        md_g.append(f"| {cip} | {sol} | {arm} | {kp} | {kt} | {sh} | {ca} | {rc} |")
        tex_g.append(
            f"  {_tex_escape(cip)} & {_tex_escape(sol)} & {_tex_escape(arm)} & {_tex_escape(kp)} & "
            f"{_tex_escape(kt)} & {_tex_escape(sh)} & {_tex_escape(ca)} & {_tex_escape(rc)} \\\\"
        )
    return md_g, tex_g


def _e2_panel3(classic_kp4: Sequence[Mapping[str, object]]) -> tuple[list[str], list[str]]:
    md3 = [
        "### Panel 3: Classic Multi-Letter Contrasts (K_p=4)",
        "",
        "| Cipher | Reference | Char Acc (%) | Raw CER (%) |",
        "| --- | --- | ---: | ---: |",
    ]
    tex3: list[str] = []
    for r in classic_kp4:
        cip = str(r.get("cipher", ""))
        ref = str(r.get("reference", ""))
        ca = _fmt_pct(r.get("char_acc_orth"))
        rc = _fmt_pct(r.get("witness_cer"))
        md3.append(f"| {cip} | {ref} | {ca} | {rc} |")
        tex3.append(
            f"  {_tex_escape(cip)} & {_tex_escape(ref)} & "
            f"{_tex_escape(ca)} & {_tex_escape(rc)} \\\\"
        )
    return md3, tex3


def _wrap_tabular(spec: str, header: str, rows: Sequence[str]) -> str:
    return "\n".join(
        [
            f"\\begin{{tabular}}{{{spec}}}",
            "  \\toprule",
            header,
            "  \\midrule",
            *rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )


def _e2_panel4(stress_rows: Sequence[Mapping[str, object]]) -> tuple[list[str], list[str]]:
    md4 = [
        "### Panel 4: Dialect, Low-Data, and Polyphonic Stress Controls",
        "",
        "| Cell | Arm | Ref | Ref. Words | Order | Key Type (%) "
        "| Cons Pins | Val (b/p) | Null Frac (%) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex4: list[str] = []
    for r in stress_rows:
        cell = str(r.get("cell", ""))
        arm = str(r.get("arm", ""))
        ref = str(r.get("reference", ""))
        rw_v = r.get("reference_word_cap")
        rw = f"{rw_v:,}" if isinstance(rw_v, int) else "n/a"
        ord_s = str(r.get("lm_order", ""))
        kt = _fmt_pct(r.get("key_type_orth"))
        cp = str(r.get("cons_nonempty", "n/a"))
        vb = _fmt_num(r.get("val_bits_per_position"), 3)
        nf = _fmt_pct(r.get("learned_null_frac"))
        md4.append(f"| {cell} | {arm} | {ref} | {rw} | {ord_s} | {kt} | {cp} | {vb} | {nf} |")
        tex4.append(
            f"  {_tex_escape(cell)} & {_tex_escape(ref)} & {_tex_escape(rw)} & "
            f"{_tex_escape(ord_s)} & {_tex_escape(kt)} & {_tex_escape(cp)} \\\\"
        )
    return md4, tex4


def _md_and_tex_e2(
    e2_all: Mapping[str, object] | None,
    stress_rows: Sequence[Mapping[str, object]],
) -> tuple[list[str], str]:
    gb_rows = _as_row_list(None if e2_all is None else e2_all.get("grade_b_secondary"))
    leg_rows = _as_row_list(None if e2_all is None else e2_all.get("morosini_legacy34"))
    acc_rows = _as_row_list(None if e2_all is None else e2_all.get("acciaiuoli_clerk"))
    given_rows = _as_row_list(None if e2_all is None else e2_all.get("given_boundary_archival"))
    cap_rows = _as_row_list(None if e2_all is None else e2_all.get("ct2_cttscap_companions"))
    null_rows = _as_row_list(None if e2_all is None else e2_all.get("null_recovery"))
    kp4_rows = _as_row_list(None if e2_all is None else e2_all.get("classic_kp4"))
    md1, tex1, md2, tex2 = _e2_panel1_and_2(gb_rows, null_rows)
    md_m, tex_m = _e2_morosini_legacy34_panel(leg_rows)
    md_a, tex_a = _e2_acciaiuoli_clerk_panel(acc_rows)
    md_g, tex_g = _e2_given_boundary_panel(given_rows)
    md_c, tex_c = _e2_ct2_cttscap_panel(cap_rows)
    md3, tex3 = _e2_panel3(kp4_rows)
    md4, tex4 = _e2_panel4(stress_rows)
    md = ["## Table E2: Archival, Classic-Protocol, and Stress Diagnostics", ""]
    for rows_flag, block in (
        (bool(gb_rows), md1),
        (bool(leg_rows), md_m),
        (bool(acc_rows), md_a),
        (bool(given_rows), md_g),
        (bool(cap_rows), md_c),
        (bool(null_rows), md2),
        (bool(kp4_rows), md3),
    ):
        if rows_flag:
            md.extend([*block, ""])
    md.extend(md4)
    tex_specs = (
        ("@{}lrrrr@{}", "  Cipher & Shared Tok & Raw CER & Null Rate & 1-Let Ceil \\\\", tex1),
        ("@{}llrr@{}", "  Solver & Arm & Key Type & Shared Tok \\\\", tex_m),
        ("@{}llrr@{}", "  Solver & Arm & Char Acc & Raw CER \\\\", tex_a),
        (
            "@{}lllrrrrr@{}",
            "  Cipher & Solver & Arm & $K_p$ & Key Type & Shared Tok & Char Acc & Raw CER \\\\",
            tex_g,
        ),
        ("@{}lrrr@{}", "  Cipher & Key Type & Shared Tok & Raw CER \\\\", tex_c),
        (
            "@{}lllrrr@{}",
            "  Cipher & Solver & Arm & Gold Nulls & Recovered & False Pos \\\\",
            tex2,
        ),
        ("@{}llrr@{}", "  Cipher & Reference & Char Acc & Raw CER \\\\", tex3),
    )
    tex_parts = [_wrap_tabular(spec, hdr, rows) for spec, hdr, rows in tex_specs if rows]
    tex_parts.append(
        _wrap_tabular(
            "@{}llrrrr@{}",
            "  Control & Reference & Ref.\\ Words & Order & Key Type & Agreed Types \\\\",
            tex4,
        )
    )
    return md, "\n\\vspace{4pt}\n".join(tex_parts)


def _fmt_sa_pair_cell(row: Mapping[str, object] | None) -> str:
    if row is None:
        return "n/a"
    acc = _fmt_stat_pct(row.get("primary_accuracy"))
    ws_obj = row.get("wall_seconds")
    ws = _fmt_num(ws_obj.get("mean"), 1) if is_obj_dict(ws_obj) else "n/a"
    return f"{acc} ({ws})"


def _md_and_tex_e6(rows: Sequence[Mapping[str, object]]) -> tuple[list[str], str]:
    paired: dict[tuple[str, str, str, str], dict[str, Mapping[str, object]]] = {}
    for r in rows:
        key = (
            str(r.get("cell", "")),
            str(r.get("solver", "")),
            str(r.get("setting") or r.get("arm", "")),
            str(r.get("reference", "")),
        )
        paired.setdefault(key, {})[str(r.get("budget", "1x"))] = r
    md = [
        "## Table E3: External SA Settings and Budget Sensitivity (1x vs 5x)",
        "",
        "| Cell | Solver | Setting | Ref | Metric | Ceil (%) "
        "| 1x Score (s) | 5x Score (s) |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    tex_rows: list[str] = []
    for (cell, sol, setting, ref), by_bud in sorted(paired.items()):
        r1 = by_bud.get("1x")
        r5 = by_bud.get("5x")
        ref_r = r1 if r1 is not None else r5
        assert ref_r is not None
        mkind = str(ref_r.get("metric_kind", "exact_all"))
        cl = _fmt_stat_pct(ref_r.get("ceiling_realized"))
        c1 = _fmt_sa_pair_cell(r1)
        c5 = _fmt_sa_pair_cell(r5)
        md.append(f"| {cell} | {sol} | {setting} | {ref} | {mkind} | {cl} | {c1} | {c5} |")
        tex_rows.append(
            f"  {_tex_escape(cell)} & {_tex_escape(sol)} & {_tex_escape(setting)} & "
            f"{_tex_escape(ref)} & {_tex_escape(cl)} & {_tex_escape(c1)} & "
            f"{_tex_escape(c5)} \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{tabular}{@{}llllrrr@{}}",
            "  \\toprule",
            "  Cell & Solver & Setting & Reference & Ceiling & 1x score (s) & 5x score (s) \\\\",
            "  \\midrule",
            *tex_rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )
    return md, tex


def _fmt_stat_num(stat_obj: object, digits: int = 1) -> str:
    if not is_obj_dict(stat_obj):
        return "n/a"
    return _fmt_num(stat_obj.get("mean"), digits)


def _md_and_tex_appc_eff(rows: Sequence[Mapping[str, object]]) -> tuple[list[str], str]:
    starts_lbl = str(rows[0].get("starts", "250")) if rows else "250"
    md = [
        f"## Table E4 (Panel 1): Solver Efficiency (Lampeter 5, {starts_lbl} Starts)",
        "",
        "| Arm | Fit Wall (s) | Med Upd | Total Upd | Batched Calls | E-steps | Probes "
        "| % Stat | % Flat@Cap | % Cap | Exact (%) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_rows: list[str] = []
    for r in rows:
        arm = str(r.get("arm", ""))
        fw_stat = r.get("fit_wall_seconds")
        has_fw = is_obj_dict(fw_stat) and fw_stat.get("mean") is not None
        ws = _fmt_stat_num(fw_stat if has_fw else r.get("wall_seconds"), 1)
        fp = _fmt_stat_num(r.get("total_forward_passes"), 0)
        es = _fmt_stat_num(r.get("e_steps"), 0)
        sp = _fmt_stat_num(r.get("scalar_probes"), 0)
        mu = _fmt_stat_num(r.get("median_updates"), 1)
        tu = _fmt_stat_num(r.get("total_updates"), 0)
        st = _fmt_stat_num(r.get("pct_stationary"), 1)
        fl = _fmt_stat_num(r.get("pct_flat_at_cap"), 1)
        cp = _fmt_stat_num(r.get("pct_capped"), 1)
        acc = _fmt_stat_pct(r.get("exact_occ"))
        md.append(
            f"| {arm} | {ws} | {mu} | {tu} | {fp} | {es} | {sp} | {st} | {fl} | {cp} | {acc} |"
        )
        tex_rows.append(
            f"  {_tex_escape(arm)} & {_tex_escape(ws)} & {_tex_escape(mu)} & "
            f"{_tex_escape(tu)} & {_tex_escape(fp)} & {_tex_escape(st)} / {_tex_escape(fl)} & "
            f"{_tex_escape(acc)} \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{tabular}{@{}lrrrrrr@{}}",
            "  \\toprule",
            "  Arm & Wall (s) & Med Upd & Total Upd & Batched & Stat./Flat (\\%) & Exact \\\\",
            "  \\midrule",
            *tex_rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )
    return md, tex


def _fmt_sens_val(val: object, metric_kind: str) -> str:
    if metric_kind == "val_bits_per_position":
        return _fmt_num(val, 4)
    return _fmt_pct(val)


def _md_and_tex_appc_sens(rows: Sequence[Mapping[str, object]]) -> tuple[list[str], str]:
    if not rows:
        return [], ""
    st_lbl = str(rows[0].get("starts", "1000"))
    cap_lbl = str(rows[0].get("max_updates", "1000"))
    md = [
        f"## Table E4 (Panel 2): {st_lbl}-Start x {cap_lbl}-Update Budget Sensitivity Checks",
        "",
        "| Run | Cell | Metric | Canon (250x500) | 250-Subset @Cap | Full @Cap "
        "| Fit Wall (s) | % Stat | % Flat@Cap |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tex_rows: list[str] = []
    for r in rows:
        rid = str(r.get("run_id", ""))
        cell = str(r.get("cell", ""))
        mkind = str(r.get("metric_kind", "exact_occ"))
        c_val = _fmt_sens_val(r.get("canonical_primary_metric"), mkind)
        sub_val = _fmt_sens_val(r.get("subset_250_at_1k_metric"), mkind)
        full_val = _fmt_sens_val(r.get("full_primary_metric"), mkind)
        c_ag = str(r.get("canonical_cons_nonempty", "n/a"))
        s_ag = str(r.get("subset_250_at_1k_cons_nonempty", "n/a"))
        f_ag = str(r.get("cons_nonempty", "n/a"))
        fw = _fmt_num(r.get("fit_wall_seconds"), 1)
        ps = _fmt_num(r.get("pct_stationary"), 1)
        pf = _fmt_num(r.get("pct_flat_at_cap"), 1)
        c_disp = f"{c_val} ({c_ag})" if mkind == "val_bits_per_position" else c_val
        s_disp = f"{sub_val} ({s_ag})" if mkind == "val_bits_per_position" else sub_val
        f_disp = f"{full_val} ({f_ag})" if mkind == "val_bits_per_position" else full_val
        md.append(
            f"| {rid} | {cell} | {mkind} | {c_disp} | {s_disp} | {f_disp} | {fw} | {ps} | {pf} |"
        )
        tex_rows.append(
            f"  {_tex_escape(cell)} & {_tex_escape(mkind)} & {_tex_escape(c_disp)} & "
            f"{_tex_escape(s_disp)} & {_tex_escape(f_disp)} & {_tex_escape(fw)} \\\\"
        )
    tex = "\n".join(
        [
            "\\begin{tabular}{@{}llrrrr@{}}",
            "  \\toprule",
            "  Cell & Metric & Canon & 250-Subset & Full & Wall (s) \\\\",
            "  \\midrule",
            *tex_rows,
            "  \\bottomrule",
            "\\end{tabular}",
        ]
    )
    return md, tex


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flat_rows: list[dict[str, object]] = []
    keys: list[str] = []
    seen: set[str] = set()
    for row in rows:
        flat: dict[str, object] = {}
        for k, v in row.items():
            if isinstance(v, (dict, list)):
                continue
            flat[k] = v
            if k not in seen:
                seen.add(k)
                keys.append(k)
        flat_rows.append(flat)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["empty"])
        writer.writeheader()
        for fr in flat_rows:
            writer.writerow(fr)
    os.replace(tmp, path)


# === Public export entrypoint ===


@define(frozen=True, slots=True)
class ExportResult:
    """Paths and diagnostics written by ``export_paper_artifacts``."""

    numbers_json: Path
    summary_md: Path
    latex_files: Mapping[str, Path]
    figure_files: Mapping[str, Path]
    job_count: int
    missing_run_ids: tuple[str, ...]
    ceiling_violations: tuple[str, ...]


def _flatten_fig4_replay(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for row in rows:
        base = {
            "run_id": row.get("run_id"),
            "cell": row.get("cell"),
            "arm": row.get("arm"),
            "key_seed": row.get("key_seed"),
            "replay_pool_size": row.get("replay_pool_size"),
            "replay_sampling_mode": row.get("replay_sampling_mode"),
        }
        for sel, field in (("validation", "replay_val"), ("training", "replay_train")):
            pts = row.get(field)
            if not is_obj_list(pts):
                continue
            for pt in pts:
                if is_obj_dict(pt):
                    out.append({**base, "selector": sel, **pt})
    return out


def _flatten_fige2_replicates(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for row in rows:
        reps = row.get("replicates")
        if not is_obj_list(reps):
            continue
        tgt = row.get("target")
        real_bpp = row.get("real_val_bpp")
        for rep in reps:
            if is_obj_dict(rep):
                out.append({"target": tgt, "real_val_bpp": real_bpp, **rep})
    return out


def _read_planned_record(
    jpath: Path, plan: ReproPlan, job: RunJobSpec, *, validate: bool
) -> tuple[dict[str, object] | None, str | None]:
    raw: object = json.loads(jpath.read_text(encoding="utf-8"))
    if not is_obj_dict(raw):
        raise RuntimeError(f"Corrupt JSON object in {jpath.name}")
    saved_rid = str(raw.get("run_id", ""))
    if saved_rid != job.run_id:
        raise RuntimeError(
            f"Mismatched run_id in {jpath.name}: saved={saved_rid!r} != expected={job.run_id!r}"
        )
    if validate:
        errs = validate_saved_job_obj(raw, plan, job)
        if errs:
            return None, f"{job.run_id}: {errs[0]}"
    # Overlay current plan display tags onto the exact validated record object.
    rec = dict(raw)
    rec["tables"] = list(job.tables)
    rec["figures"] = list(job.figures)
    return rec, None


def _load_planned_records(
    out_dir: Path, plan: ReproPlan, *, validate: bool = False
) -> tuple[list[dict[str, object]], tuple[str, ...]]:
    jobs_dir = out_dir / "jobs"
    records: list[dict[str, object]] = []
    missing: list[str] = []
    incompat: list[str] = []
    seen_ids: set[str] = set()
    for job in plan.jobs:
        if job.run_id in seen_ids:
            raise RuntimeError(f"Duplicate planned run_id {job.run_id!r} in plan {plan.profile!r}")
        seen_ids.add(job.run_id)
        jpath = jobs_dir / f"{job.run_id}.json"
        if not jpath.is_file():
            missing.append(job.run_id)
            continue
        rec, err = _read_planned_record(jpath, plan, job, validate=validate)
        if err is not None:
            incompat.append(err)
        elif rec is not None:
            records.append(rec)
    if incompat:
        raise RuntimeError(
            f"Incompatible saved job(s) for profile {plan.profile!r}: " + "; ".join(incompat[:5])
        )
    return records, tuple(missing)


def load_saved_job_records(
    out_dir: Path, *, plan: ReproPlan | None = None
) -> list[dict[str, object]]:
    """Load saved JSON objects from ``out_dir/jobs/*.json`` (exact planned IDs if ``plan`` given).

    Examples:
        >>> callable(load_saved_job_records)
        True
    """
    if plan is not None:
        recs, _ = _load_planned_records(out_dir, plan)
        return recs
    jobs_dir = out_dir / "jobs"
    if not jobs_dir.is_dir():
        return []
    out: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    for path in sorted(jobs_dir.glob("*.json")):
        raw: object = json.loads(path.read_text(encoding="utf-8"))
        if not is_obj_dict(raw):
            continue
        rid = str(raw.get("run_id", path.stem))
        if rid in seen_ids:
            raise RuntimeError(f"Duplicate saved run_id {rid!r} found in {jobs_dir}")
        seen_ids.add(rid)
        out.append(raw)
    return out


def _as_row_list(obj: object) -> list[Mapping[str, object]]:
    if not is_obj_list(obj):
        return []
    return [item for item in obj if is_obj_dict(item)]


def export_paper_artifacts(
    out_dir: Path,
    *,
    plan: ReproPlan | None = None,
    require_complete: bool = False,
) -> ExportResult:
    """Export ``paper_numbers.json``, Markdown summary, LaTeX tables, and figure files.

    When ``plan`` is supplied, parses each planned ``run_id`` JSON file once, validates
    identity, required metrics, and ceilings on that exact object before publishing,
    and never folds stray or duplicate records into permutation denominators or averages.
    Setting ``require_complete=True`` additionally requires every selected run ID to exist.

    Examples:
        >>> callable(export_paper_artifacts)
        True
    """
    if plan is not None:
        records, missing = _load_planned_records(out_dir, plan, validate=True)
    else:
        records = load_saved_job_records(out_dir)
        missing = ()
    if require_complete and missing:
        sample = ", ".join(missing[:10])
        raise RuntimeError(
            f"Incomplete results ({len(missing)} missing job(s) out of "
            f"{len(plan.jobs) if plan else 0}): {sample}"
        )

    numbers = build_paper_numbers(records)
    raw_viol = numbers.get("ceiling_violations")
    violations = (
        tuple(str(x) for x in raw_viol) if is_obj_list(raw_viol) else ()
    )
    if (plan is not None or require_complete) and violations:
        raise RuntimeError(f"Ceiling invariant violation(s): {'; '.join(violations)}")

    tdir = out_dir / "tables"
    fdir = tdir / "figures"
    tdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    numbers_path = tdir / "paper_numbers.json"
    _write_atomic_text(
        numbers_path,
        json.dumps(numbers, indent=2, sort_keys=True, allow_nan=False) + "\n",
    )

    tabs = numbers["tables"]
    assert is_obj_dict(tabs)
    md_t2a, tex_t2a = _md_and_tex_t1(_as_row_list(tabs.get("T2_A")))
    md_e1, tex_e1 = _md_and_tex_e1(_as_row_list(tabs.get("E1")))
    md_t2b, tex_t2b = _md_and_tex_t2(_as_row_list(tabs.get("T2_B")))
    md_t3, tex_t3 = _md_and_tex_t3(_as_row_list(tabs.get("T3")))
    e2_obj = tabs.get("E2")
    md_e2, tex_e2 = _md_and_tex_e2(
        e2_obj if is_obj_dict(e2_obj) else None,
        _as_row_list(tabs.get("E2_Stress")),
    )
    md_e3, tex_e3 = _md_and_tex_e6(_as_row_list(tabs.get("E3")))
    md_eff, tex_eff = _md_and_tex_appc_eff(_as_row_list(tabs.get("E4_Eff")))
    md_sens, tex_sens = _md_and_tex_appc_sens(_as_row_list(tabs.get("E4_Sens")))

    summary_md = "\n\n".join(
        "\n".join(block)
        for block in (md_t2a, md_t2b, md_t3, md_e1, md_e2, md_e3, md_eff, md_sens)
        if block
    ) + "\n"
    summary_path = tdir / "tables_summary.md"
    _write_atomic_text(summary_path, summary_md)

    tex_map = {
        "T2_A": (tdir / "table_2a_grade_a.tex", tex_t2a),
        "T2_B": (tdir / "table_2b_grade_b.tex", tex_t2b),
        "T3": (tdir / "table_3_grade_c.tex", tex_t3),
        "E1": (tdir / "table_e1_grade_a_expanded.tex", tex_e1),
        "E2": (tdir / "table_e2_stress.tex", tex_e2),
        "E3": (tdir / "table_e3_sa_sensitivity.tex", tex_e3),
        "E4_Eff": (tdir / "table_e4_efficiency.tex", tex_eff),
    }
    if tex_sens:
        tex_map["E4_Sens"] = (tdir / "table_e4_sensitivity.tex", tex_sens)
    latex_paths: dict[str, Path] = {}
    for label, (path, content) in tex_map.items():
        _write_atomic_text(path, content + "\n")
        latex_paths[label] = path

    figs = numbers["figures"]
    assert is_obj_dict(figs)
    fig_paths: dict[str, Path] = {}
    fig_names = (
        ("Fig4", "fig4"),
        ("Fig5a", "fig5a"),
        ("Fig5b", "fig5b"),
        ("FigE1", "figE1"),
        ("FigE1_Ladder", "figE1_ladder"),
        ("FigE2", "figE2"),
    )
    for key, stem in fig_names:
        series = _as_row_list(figs.get(key))
        jp = fdir / f"{stem}.json"
        cp = fdir / f"{stem}.csv"
        _write_atomic_text(jp, json.dumps(series, indent=2, sort_keys=True, allow_nan=False) + "\n")
        _write_csv(cp, series)
        fig_paths[f"{key}.json"] = jp
        fig_paths[f"{key}.csv"] = cp
    fig4_replay_csv = fdir / "fig4_replay.csv"
    _write_csv(fig4_replay_csv, _flatten_fig4_replay(_as_row_list(figs.get("Fig4"))))
    fig_paths["Fig4_replay.csv"] = fig4_replay_csv
    fige2_reps_csv = fdir / "figE2_replicates.csv"
    _write_csv(fige2_reps_csv, _flatten_fige2_replicates(_as_row_list(figs.get("FigE2"))))
    fig_paths["FigE2_replicates.csv"] = fige2_reps_csv
    e4_runs_csv = tdir / "table_e4_convergence_runs.csv"
    _write_csv(e4_runs_csv, _as_row_list(tabs.get("E4_Eff_Runs")))
    fig_paths["TableE4_runs.csv"] = e4_runs_csv

    return ExportResult(
        numbers_json=numbers_path,
        summary_md=summary_path,
        latex_files=latex_paths,
        figure_files=fig_paths,
        job_count=len(records),
        missing_run_ids=missing,
        ceiling_violations=violations,
    )
