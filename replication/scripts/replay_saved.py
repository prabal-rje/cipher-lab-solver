"""Verify the paper tables and render figures from the saved measurements.

Run from any directory. This path is offline and never imports the solver.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from statistics import fmean
from typing import cast

from attrs import asdict, fields
from saved_panels import paper_rows
from unified_v2_lib import aggregators as rows
from unified_v2_lib import chart_data, render_figures, render_tex
from unified_v2_lib.comparisons import Record, entries, number, record
from unified_v2_lib.receipts import (
    CompletenessReport,
    CrosswalkClaim,
    MetricSeries,
    PoolCompleteness,
    ReceiptPool,
    default_receipt_sources,
    is_obj_dict,
    is_obj_list,
    load_receipt_catalog,
)

ROOT = Path(__file__).resolve().parents[1]
SAVED = ROOT / "output" / "unified-v2-export"
MANUSCRIPT = ROOT / "manuscript"
NUMBERS = "paper_numbers_unified_v2.json"
CLAIMS = "claim_to_receipt_crosswalk.json"
SERIES = frozenset(f.name for f in fields(MetricSeries))


def _read(path: Path) -> dict[str, object]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not is_obj_dict(obj):
        raise ValueError(f"Missing JSON object in {path.name}")
    return dict(obj)


def _metric(entry: Record) -> MetricSeries:
    values = tuple(cast(list[float], entry["values"]))
    result = MetricSeries(
        n=int(number(entry, "n")),
        expected_n=int(number(entry, "expected_n")),
        mean=cast(float | None, entry["mean"]),
        min_val=cast(float | None, entry["min_val"]),
        max_val=cast(float | None, entry["max_val"]),
        values=values,
        source_ids=tuple(cast(list[str], entry["source_ids"])),
        source_sha256s=tuple(cast(list[str], entry["source_sha256s"])),
    )
    if len(values) != result.n:
        raise ValueError("Invalid series size")
    if values:
        if result.mean is None or not math.isclose(fmean(values), result.mean, abs_tol=1e-12):
            raise ValueError(f"Invalid mean in {result.source_ids}")
        if (min(values), max(values)) != (result.min_val, result.max_val):
            raise ValueError("Invalid range")
    return result


def _value(item: object) -> object:
    if is_obj_list(item):
        return tuple(item)
    if is_obj_dict(item) and frozenset(item) == SERIES:
        return _metric(item)
    return item


def _rows[T](data: Record, key: str, factory: Callable[..., T]) -> tuple[T, ...]:
    return tuple(factory(**{k: _value(v) for k, v in row.items()}) for row in entries(data, key))


def _report(data: Record) -> CompletenessReport:
    pools = tuple(
        PoolCompleteness(
            ReceiptPool[str(r["pool"])],
            int(number(r, "expected")),
            int(number(r, "loaded")),
            (),
            bool(r["required"]),
        )
        for r in entries(data, "pools")
    )
    result = CompletenessReport(pools, tuple(cast(list[str], data["reuse_hash_mismatches"])))
    if not result.all_required_complete or {r.pool for r in pools} != set(ReceiptPool):
        raise ValueError("Incomplete aggregate inputs")
    return result


def _export(data: Record, claims: Record) -> rows.ExportBundle:
    control = dict(record(data, "additional_results"))
    control["tables"] = paper_rows(control)
    curves = record(data, "fig_e1_noise")
    return rows.ExportBundle(
        table1_rows=_rows(data, "table1", rows.Table1Row),
        table2_rows=_rows(data, "table2", rows.Table2Row),
        archival_seeds=_rows(data, "archival_seeds", rows.ArchivalSeedComparisonRow),
        archival_extra_contrasts=_rows(
            data, "archival_extra_contrasts", rows.ArchivalExtraContrastRow
        ),
        given_archival_rows=_rows(data, "given_archival", rows.Table1Row),
        classic_kp4_rows=_rows(data, "classic_kp4", rows.Table1Row),
        null_breakdowns=_rows(data, "null_breakdowns", rows.NullBreakdownRow),
        pkgd_rows=_rows(data, "package_d", rows.PackageDFactorialRow),
        stress_rows=_rows(data, "stress", rows.StressCaseRow),
        l67_rows=_rows(data, "l67_disclosure", rows.L67FailureRow),
        sa_sens_rows=_rows(data, "sa_sensitivity", rows.SaSensitivityRow),
        ext_budget_rows=_rows(data, "ext_budget", rows.ExtendedBudgetRow),
        ablation_points=_rows(data, "fig4_ablations", rows.AblationPoint),
        l5_noise_curve=_rows(curves, "lampeter5_v2", rows.NoiseCurvePoint),
        l5_insertions=_rows(curves, "lampeter5_insertions", rows.NoiseCurvePoint),
        l1_v2_noise_curve=_rows(curves, "lampeter1_v2", rows.NoiseCurvePoint),
        l1_ct2_noise_curve=_rows(curves, "lampeter1_ct2", rows.NoiseCurvePoint),
        l1_ctts_noise_curve=_rows(curves, "lampeter1_ctts", rows.NoiseCurvePoint),
        crosswalk=_rows(claims, "claims", CrosswalkClaim),
        control_results=control,
    )


def _captions() -> None:
    rows = _read(SAVED / "caption_diagnostics.json")
    high = record(rows, "zodiac-0-blind-N2048-128-250-128")
    low = record(rows, "zodiac-0-blind-N512-128-250-128")
    accuracy = 1 - number(high, "errors") / number(high, "chars")
    time_ratio = number(high, "solve_s") / number(low, "solve_s")
    mdl = number(record(rows, "morosini-0-blind-N512-16-120-16"), "four_glyph_count")
    free = number(record(rows, "morosini-0-nomdl-N512-16-120-16"), "four_glyph_count")
    if f"{accuracy:.3f}" != "0.902" or time_ratio <= 8 or free <= 2 * mdl:
        raise ValueError("E1 or E2 caption evidence changed")
    print(
        f"E1 and E2 | Four-glyph groups {mdl:g} to {free:g}. "
        f"Zodiac {accuracy:.1%}, {time_ratio:.2f}x."
    )


def _public_values(data: object) -> object:
    """Compare all values except file identifiers that change with text removal."""

    def _fields(row: dict[str, object]) -> dict[str, object]:
        return {k: v for k, v in row.items() if k not in {"receipt_sha256s", "source_sha256s"}}

    return json.loads(json.dumps(data, allow_nan=False), object_hook=_fields)


def _recalculate(numbers: Record, claims: Record) -> None:
    catalog = load_receipt_catalog(default_receipt_sources())
    bundle = rows.build_export_bundle(catalog)
    computed = render_tex.bundle_to_json(bundle, catalog.completeness)
    if _public_values(numbers) != _public_values(computed):
        raise ValueError("Recalculated numbers differ from the paper export")
    records = [asdict(c) for c in bundle.crosswalk]
    if _public_values(claims["claims"]) != _public_values(records):
        raise ValueError("A claim, source ID or displayed value differs from the paper export")
    count = sum(pool.loaded for pool in catalog.completeness.pools)
    print(f"Recalculated the paper export from {count} inputs across eight groups.")


def _verify(out: Path) -> rows.ExportBundle:
    report_data = _read(SAVED / NUMBERS)
    claims = _read(SAVED / CLAIMS)
    _recalculate(report_data, claims)
    report = _report(record(report_data, "completeness"))
    bundle = _export(report_data, claims)
    render_tex.verify_manuscript_values(bundle, MANUSCRIPT)
    chart_data.verify_figure_data(bundle)
    render_tex.write_export_artifacts(bundle, report, out)
    for filename in (NUMBERS, CLAIMS):
        if _read(out / filename) != _read(SAVED / filename):
            raise ValueError(f"Round trip changed {filename}")
    if not all(c.receipt_ids for c in bundle.crosswalk):
        raise ValueError("Claim with missing input IDs")
    _captions()
    print(f"Tables 2, 3, E1 to E4 and plot data verified. {len(bundle.crosswalk)} claims.")
    return bundle


def _render(bundle: rows.ExportBundle, out: Path) -> None:
    graphs = render_figures.render_all_figures(bundle, out)
    for name in ("cipher-strip-fiziko", "em-landscape-key-readings"):
        text = (chart_data.FIGURES / f"{name}.tex").read_text(encoding="utf-8")
        diagram = render_figures.render_tex_figure(out / "figures", name, text)
        if not diagram.all_fonts_embedded:
            raise ValueError(f"Missing fonts in {name}")
    print(f"Wrote {len(graphs)} statistical figures and two diagrams.")


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reproduced")
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="Verify tables and plot data without rendering figures.",
    )
    opts = parser.parse_args()
    out = opts.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bundle = _verify(out)
    if not opts.tables_only:
        _render(bundle, out)
    print(f"PASS | {out}")


if __name__ == "__main__":
    _main()
