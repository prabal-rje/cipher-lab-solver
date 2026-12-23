# pyright: reportUnknownMemberType=false
# matplotlib's stubs leave **kwargs and os.PathLike untyped, so its members look partly unknown.
"""Shared style of the paper figures: page width, fonts, colors and PDF metadata.

The figures are drawn at the full text width (6.30 in), so the point sizes here are the
printed sizes. No text is below 9 pt. Fonts are embedded as TrueType (Type 42), and
the PDF keeps no creator, producer or date fields.
"""

from __future__ import annotations

import io
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any, Protocol

import matplotlib
from matplotlib.typing import RcKeyType

__all__ = [
    "BLUE",
    "BLUE_BG",
    "BLUE_LIGHT",
    "CRIMSON",
    "CRIMSON_LIGHT",
    "GRAY",
    "GRID",
    "INK",
    "MIN_POINTS",
    "RULE",
    "WIDTH_IN",
    "ZEBRA",
    "PdfTarget",
    "figure_style",
    "save_pdf",
]

WIDTH_IN = 6.30
MIN_POINTS = 9.0
BLUE = "#1B4F72"
BLUE_BG = "#EDF3F8"
BLUE_LIGHT = "#4A8DB7"
CRIMSON = "#921414"
CRIMSON_LIGHT = "#D58A8A"
GRAY = "#444444"
INK = "#222222"
ZEBRA = "#F7F8F5"
RULE = "#ADB4BC"
GRID = "#D9DEE3"
_RC: dict[RcKeyType, Any] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10.0,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 9.0,
}
_NO_METADATA: dict[str, object] = {"Creator": None, "Producer": None, "CreationDate": None}


@contextmanager
def figure_style() -> Generator[None]:
    """Apply the figure style while a figure is built and saved."""
    with matplotlib.rc_context(_RC):
        yield


class PdfTarget(Protocol):
    """The part of a matplotlib ``Figure`` that writes a PDF."""

    def savefig(self, fname: io.BytesIO, *, format: str, metadata: dict[str, object]) -> None: ...


def save_pdf(figure: PdfTarget) -> bytes:
    """Return the figure as a PDF with Type 42 fonts and no creator, producer or date.

    Example:
        >>> from matplotlib.figure import Figure
        >>> data = save_pdf(Figure(figsize=(WIDTH_IN, 1.0)))
        >>> data.startswith(b"%PDF"), b"/Producer" in data, b"/Author" in data
        (True, False, False)
    """
    buffer = io.BytesIO()
    with figure_style():
        figure.savefig(buffer, format="pdf", metadata=_NO_METADATA)
    return buffer.getvalue()
