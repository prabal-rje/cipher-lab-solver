"""Unified Cipher Lab v2 manuscript receipt loader, aggregator, table/figure renderer."""

# pyright: strict

from __future__ import annotations

from .aggregators import ExportBundle, build_export_bundle
from .receipts import (
    CompletenessReport,
    CrosswalkClaim,
    LoadedReceipt,
    MetricSeries,
    ReceiptCatalog,
    ReceiptSources,
    default_receipt_sources,
    load_receipt_catalog,
)
from .render_figures import RenderedFigure, render_all_figures
from .render_tex import write_export_artifacts

__all__ = (
    "CompletenessReport",
    "CrosswalkClaim",
    "ExportBundle",
    "LoadedReceipt",
    "MetricSeries",
    "ReceiptCatalog",
    "ReceiptSources",
    "RenderedFigure",
    "build_export_bundle",
    "default_receipt_sources",
    "load_receipt_catalog",
    "render_all_figures",
    "write_export_artifacts",
)
