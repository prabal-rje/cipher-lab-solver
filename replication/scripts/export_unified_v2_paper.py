"""Export the paper's numerical tables, diagnostic figures, and claim crosswalk.

Read the main experiments, archival sources and completed control audits. Use
--check-only to validate inputs without publication. --partial-ok is for
isolated smoke runs. --publish-figures refreshes the manuscript's artwork.
"""

# pyright: strict

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from unified_v2_lib import (
    ReceiptSources,
    build_export_bundle,
    default_receipt_sources,
    load_receipt_catalog,
    render_all_figures,
    write_export_artifacts,
)
from unified_v2_lib.chart_data import verify_figure_data
from unified_v2_lib.render_tex import verify_manuscript_values

_SCRIPT_DIR = Path(__file__).resolve().parent

# === CLI parser ===


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    defaults = default_receipt_sources()
    repo_root = _SCRIPT_DIR.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial-ok",
        action="store_true",
        help="Allow incomplete inputs for a local smoke test.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "recalculated",
        help="Destination directory for generated tables, JSON crosswalk, and figure PDFs.",
    )
    parser.add_argument(
        "--publish-figures",
        action="store_true",
        help="Copy verified rendered vector PDFs/PNGs into output/pdf/ and output/figures/.",
    )
    parser.add_argument(
        "--check-only",
        "--dry-run",
        action="store_true",
        help="Check all inputs and manuscript values without writing output.",
    )
    parser.add_argument("--panel-dir", type=Path, default=defaults.panel_dir)
    parser.add_argument("--stage2-jobs-dir", type=Path, default=defaults.stage2_jobs_dir)
    parser.add_argument("--reuse-manifest", type=Path, default=defaults.reuse_manifest_path)
    parser.add_argument("--pilot-repo-root", type=Path, default=defaults.gamma_pilot_repo_root)
    parser.add_argument("--prose-sa-jobs-dir", type=Path, default=defaults.prose_sa_jobs_dir)
    parser.add_argument("--locked-v1-jobs-dir", type=Path, default=defaults.locked_v1_jobs_dir)
    parser.add_argument("--selective-l67-dir", type=Path, default=defaults.selective_l67_jobs_dir)
    return parser.parse_args(argv)


# === Main orchestration ===


def run_export(
    sources: ReceiptSources,
    out_dir: Path,
    *,
    partial_ok: bool,
    publish_figures: bool,
    repo_root: Path,
    check_only: bool = False,
) -> int:
    """Load verified receipts, export tables/crosswalk, and render publication figures.

    Args:
        sources: Read-only receipt directory paths.
        out_dir: Export destination directory.
        partial_ok: Allow partial receipt pools when True; require 100% completeness when False.
        publish_figures: Publish rendered figures into ``repo_root/output/{pdf,figures}/``.
        repo_root: Manuscript repository root.
        check_only: Validate the inputs and published tables without writing files.

    Returns:
        Exit status code (``0`` on success).

    Examples:
        >>> callable(run_export)
        True
    """
    if publish_figures and (partial_ok or check_only):
        raise ValueError("Publishing requires a complete export without --check-only.")
    catalog = load_receipt_catalog(sources, partial_ok=partial_ok)
    bundle = build_export_bundle(catalog)
    mode = "PARTIAL-OK" if partial_ok else "STRICT"
    print(f"[export-unified-v2] mode={mode} complete={catalog.completeness.all_required_complete}")
    for pool in catalog.completeness.pools:
        req = "required" if pool.required else "optional"
        print(f"  pool {pool.pool.name:24s}: {pool.loaded:3d}/{pool.expected:3d} ({req})")
    if not partial_ok:
        verify_manuscript_values(bundle, repo_root / "manuscript")
    if not partial_ok and not publish_figures:
        verify_figure_data(bundle)
    if check_only:
        result = (
            "Partial preview. Manuscript comparison skipped."
            if partial_ok
            else "All checks passed."
        )
        print(f"  {result} No files written.")
        return 0
    written = write_export_artifacts(bundle, catalog.completeness, out_dir)
    figs = render_all_figures(
        bundle,
        out_dir,
        publish_pdf_dir=(repo_root / "output" / "pdf") if publish_figures else None,
        publish_png_dir=(repo_root / "output" / "figures") if publish_figures else None,
    )
    if publish_figures:
        verify_figure_data(bundle)
    print(
        f"  exported {len(written)} table/json/md artifacts "
        f"({len(bundle.crosswalk)} crosswalk claims) "
        f"and {len(figs)} embedded-font figures -> {out_dir}"
    )
    for fig in figs:
        print(f"    figure {fig.stem}: embedded={fig.all_fonts_embedded} -> {fig.pdf_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for Unified Cipher Lab v2 manuscript export.

    Examples:
        >>> callable(main)
        True
    """
    args = _parse_args(argv)
    sources = ReceiptSources(
        stage2_jobs_dir=args.stage2_jobs_dir,
        reuse_manifest_path=args.reuse_manifest,
        gamma_pilot_repo_root=args.pilot_repo_root,
        prose_sa_jobs_dir=args.prose_sa_jobs_dir,
        locked_v1_jobs_dir=args.locked_v1_jobs_dir,
        selective_l67_jobs_dir=args.selective_l67_dir,
        panel_dir=args.panel_dir,
    )
    return run_export(
        sources,
        args.out_dir,
        partial_ok=bool(args.partial_ok),
        publish_figures=bool(args.publish_figures),
        repo_root=_SCRIPT_DIR.parent,
        check_only=bool(args.check_only),
    )


if __name__ == "__main__":
    raise SystemExit(main())
