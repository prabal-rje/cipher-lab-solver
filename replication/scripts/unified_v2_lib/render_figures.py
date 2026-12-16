"""Render print-size vector figures for the joint EM manuscript.

All figures are sized directly to the two-column A4 textwidth (160 mm) with
embedded fonts, >= 10 pt typography at printed size, and
grayscale-distinct color/marker/line encodings.
"""

# pyright: strict, reportUnknownMemberType=false
# Note: Matplotlib 3.10's upstream stubs leave **kwargs untyped on Axes/Figure plotting methods;
# reportUnknownMemberType is disabled strictly at this plotting-library boundary.

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Final

import matplotlib
import matplotlib.pyplot as plt
from attrs import define
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .aggregators import (
    AblationPoint,
    ExportBundle,
    Table2Row,
)
from .chart_data import FIGURES, NOISE, SEARCH, noise_source, search_source
from .receipts import MetricSeries

# === Style and verification helpers ===

_TEXTWIDTH_IN: Final = 160 / 25.4
_INK: Final = "#14181F"
_MUTED: Final = "#555B66"
_GRID: Final = "#C9CDD4"
_NAVY: Final = "#1B4F8C"


@define(frozen=True, slots=True)
class RenderedFigure:
    """Metadata and embedding verification for one rendered vector PDF figure."""

    stem: str
    pdf_path: Path
    png_path: Path
    all_fonts_embedded: bool


def _configure_matplotlib() -> None:
    matplotlib.use("Agg")
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "font.size": 10.3,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10.3,
            "xtick.labelsize": 10.3,
            "ytick.labelsize": 10.3,
            "legend.fontsize": 10.3,
            "axes.edgecolor": _INK,
            "axes.linewidth": 0.8,
            "text.color": _INK,
            "axes.labelcolor": _INK,
            "xtick.color": _INK,
            "ytick.color": _INK,
        }
    )


def _verify_embedded_fonts(pdf_path: Path) -> bool:
    proc = subprocess.run(
        ("pdffonts", str(pdf_path)),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    rows = proc.stdout.splitlines()[2:]
    if not rows:
        return False
    for row in rows:
        parts = row.split()
        if len(parts) < 5 or parts[-5] != "yes":
            return False
    return True


def _save_pdf_and_png(fig: Figure, stem: str, fig_dir: Path) -> RenderedFigure:
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    return _finish_figure(pdf_path)


def _finish_figure(pdf_path: Path) -> RenderedFigure:
    png_prefix = pdf_path.with_suffix("")
    png_path = pdf_path.with_suffix(".png")
    subprocess.run(
        ("pdftoppm", "-png", "-r", "240", "-singlefile", str(pdf_path), str(png_prefix)),
        check=True,
    )
    return RenderedFigure(
        stem=pdf_path.stem,
        pdf_path=pdf_path,
        png_path=png_path,
        all_fonts_embedded=_verify_embedded_fonts(pdf_path),
    )


# === Figure 4: Component ablations ===


_ABLATION_LABELS: Final = (
    ("full_model", "Full joint EM model"),
    ("order2", "2-gram LM"),
    ("no_pr1", "No consistency penalty"),
    ("no_mdl_len", "No MDL length penalty"),
    ("sp_unigram_mdl", "Segment then EM"),
    ("no_nulls", "No nulls"),
    ("dirichlet", "Flat starts"),
    ("val_select", "Select on held-out portion"),
)


def _ablation_label(point: AblationPoint) -> str:
    """Use manuscript terms without changing labels in the numerical export."""
    return next((label for key, label in _ABLATION_LABELS if key == point.row_key), point.row_label)


def _ablation_mark(ax: Axes, series: MetricSeries | None, row: int, reference: bool) -> None:
    if series is None or series.mean is None:
        label = "Not tested" if series is None else "Pending"
        ax.text(
            50,
            row,
            label,
            ha="center",
            va="center",
            color=_MUTED,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
        )
        return
    color = _NAVY if reference else _INK
    if series.n > 1 and series.min_val is not None and series.max_val is not None:
        lo, hi = series.min_val * 100, series.max_val * 100
        ax.hlines(row, lo, hi, color=color, linewidth=1.3)
        ax.vlines([lo, hi], row - 0.12, row + 0.12, color=color, linewidth=0.9)
    mean = 100 * series.mean
    ax.plot(mean, row, marker="D" if reference else "o", markersize=4.3, color=color)
    ax.text(
        139,
        row,
        f"{mean:.1f}",
        ha="right",
        va="center",
        color=color,
        fontweight="bold" if reference else "normal",
    )


def _ablation_column(
    ax: Axes, name: str, points: Sequence[AblationPoint], data: Sequence[MetricSeries | None]
) -> None:
    ax.set_title(name, fontweight="bold", pad=5)
    ax.set_xlim(-6, 140)
    ax.set_ylim(len(points) - 0.45, -0.55)
    ax.set_xticks((0, 50, 100), ("0", "50", "100%"))
    ax.set_yticks(())
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=2)
    ax.grid(axis="x", color=_GRID, linestyle=":", linewidth=0.8)
    for row, (point, series) in enumerate(zip(points, data, strict=True)):
        if point.row_key in ("order2", "dirichlet", "budget_low"):
            ax.axhline(row - 0.5, color=_GRID, linewidth=0.75)
        if point.row_key.startswith("budget_") and series is None:
            if point.row_key == "budget_low":
                ax.text(
                    65,
                    row + 1.5,
                    "Not estimated",
                    ha="center",
                    va="center",
                    color=_MUTED,
                    bbox={"facecolor": "white", "edgecolor": "none"},
                )
            continue
        _ablation_mark(ax, series, row, point.row_key == "full_model")


def render_ablation_figure(points: Sequence[AblationPoint], fig_dir: Path) -> RenderedFigure:
    """Align each mean beside the accuracy range for the corresponding cipher.

    Args:
        points: Model changes and exact subset expectations in comparison order.
        fig_dir: Directory for the figure pair.

    Returns:
        Paths to the vector figure and preview with font verification.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> series = MetricSeries(1, 1, 0.4, 0.4, 0.4, (0.4,), (), ())
        >>> points = (AblationPoint("full_model", "Joint EM", "", series, None, series),)
        >>> with TemporaryDirectory() as directory:
        ...     result = render_ablation_figure(points, Path(directory))
        ...     result.all_fonts_embedded and result.png_path.is_file()
        True
    """
    _configure_matplotlib()
    fig = plt.figure(figsize=(_TEXTWIDTH_IN, (38 + 14 * len(points)) / 72))
    panels = (
        ("Lampeter 5", tuple(p.l5_series for p in points)),
        ("GerManC 2", tuple(p.g122_series for p in points)),
        ("Ceva (1632)", tuple(p.ceva_series for p in points)),
    )
    for i, (name, data) in enumerate(panels):
        ax = fig.add_axes((0.285 + i * 0.244, 0.086, 0.222, 0.825))
        _ablation_column(ax, name, points, data)
        if i == 0:
            for row, point in enumerate(points):
                ax.text(
                    -191,
                    row,
                    _ablation_label(point),
                    va="center",
                    fontstyle="italic" if point.row_key == "sp_unigram_mdl" else "normal",
                    fontweight="bold" if point.row_key == "full_model" else "normal",
                )
    return _save_pdf_and_png(fig, "sec6-ablations-cols", fig_dir)


# === Figure 5: the two diagnostic panels share a standalone LuaLaTeX source. ===


def render_tex_figure(fig_dir: Path, stem: str, text: str) -> RenderedFigure:
    """Render a figure from the supplied LaTeX source.

    Args:
        fig_dir: Output directory for the source, PDF and preview.
        stem: Base name without a file extension.
        text: Complete figure source.

    Returns:
        File paths, dimensions and font check for this figure.

    Examples:
        >>> callable(render_tex_figure)
        True
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    source = (fig_dir / f"{stem}.tex").resolve()
    source.write_text(text, encoding="utf-8")
    proc = subprocess.run(
        ("lualatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", str(source)),
        cwd=fig_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(f"Cannot compile {source.name}: {proc.stdout[-2000:]}{proc.stderr}")
    log = (fig_dir / f"{stem}.log").read_text(encoding="utf-8")
    # LuaLaTeX reports the requested shell setting as a warning.
    log = log.replace("Package shellesc Warning: Shell escape disabled on input line", "")
    log = log.replace("Package epstopdf Warning: Shell escape feature is not enabled.", "")
    for marker in ("Overfull", "Missing character", "Warning:"):
        if marker in log:
            raise ValueError(f"{source.name}: {marker}")
    return _finish_figure(fig_dir / f"{stem}.pdf")


def _publish_inset_copy(fig: RenderedFigure, directory: Path) -> None:
    # Keep the standalone preview next to its source in sync with the manuscript.
    shutil.copy2(fig.pdf_path, directory / fig.pdf_path.name)
    tex = fig.pdf_path.with_suffix(".tex")
    shutil.copy2(tex, directory / tex.name)
    if fig.stem != SEARCH:
        return
    subprocess.run(
        (
            "pdftoppm",
            "-png",
            "-r",
            "120",
            "-singlefile",
            str(fig.pdf_path),
            str(directory / f"{fig.stem}-thumbnail"),
        ),
        check=True,
    )


# === Figure E1: Ciphertext errors ===


def render_noise_figure(bundle: ExportBundle, fig_dir: Path) -> RenderedFigure:
    """Draw means and ranges in separate positions for each corruption rate.

    Args:
        bundle: Exact accuracies across keys, in each boundary condition.
        fig_dir: Directory for the PDF and preview.

    Returns:
        Paths to both figures and a font embedding check.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> from .aggregators import build_export_bundle
        >>> from .receipts import CompletenessReport, ReceiptCatalog
        >>> empty = ReceiptCatalog({}, {}, {}, {}, {}, CompletenessReport((), ()))
        >>> bundle = build_export_bundle(empty)
        >>> with TemporaryDirectory() as directory:
        ...     result = render_noise_figure(bundle, Path(directory))
        ...     result.all_fonts_embedded and result.png_path.is_file()
        True
    """
    return render_tex_figure(fig_dir, NOISE, noise_source(bundle))


# === Figure E2: Scores on jumbled ciphertext and the intact text ===


def _jumble_spread(ax: Axes, y: float, offsets: Sequence[float]) -> None:
    """Place one dot per rank, with heights running from the worst score to zero."""
    if not offsets:
        ax.text(210, y, "No scores", ha="center", va="center", color=_MUTED)
        return
    low = min(offsets)
    digits = 8 if 0 < abs(low) < 0.0001 else 5
    label = f"{low:.{digits}f}".replace("-", "\N{MINUS SIGN}")
    ax.text(160, y, label, ha="right", va="center")
    step = 106 / max(1, len(offsets) - 1)
    xs = [174 + i * step for i in range(len(offsets))]
    heights = [v / abs(low) for v in sorted(offsets)] if low else [0.0] * len(xs)
    ys = [y + 4.1 + 8.2 * fraction for fraction in heights]
    ax.plot(xs, ys, linewidth=0.6, color=_MUTED, marker="o", markersize=2.1)


def _jumble_label(row: Table2Row) -> str:
    return row.cipher.replace("--", "\N{EN DASH}").replace("Gortz", "Görtz")


def _jumble_order(row: Table2Row) -> int:
    """Align the six plots with the reading order in the verification table."""
    order = ("sforza1492", "branicki", "cosimo", "lampsmall", "ceva_fr", "goertz")
    return order.index(row.tag) if row.tag in order else len(order)


def _jumble_row(ax: Axes, row: Table2Row, y: float, origin: float, scale: float) -> None:
    ax.text(2, y, _jumble_label(row), va="center")
    _jumble_spread(ax, y, row.centered_jumble_offsets)
    if row.gain_best_bpg is None:
        ax.text(445, y, "Pending", ha="right", va="center", color=_MUTED)
        return
    gain = row.gain_best_bpg
    color = _NAVY if row.section == "Group C" else _INK
    ax.hlines(y, origin, origin + scale * gain, linewidth=3.4, color=color)
    ax.text(450, y, f"{gain:+.2f}", ha="right", va="center", color=color)


def render_jumble_figure(rows: Sequence[Table2Row], fig_dir: Path) -> RenderedFigure:
    """Plot every jumbled score in rank order and show gains on a common scale.

    Args:
        rows: Intact scores and offsets from the best jumbled ciphertext control.
        fig_dir: Destination for the vector PDF and its 240 dpi preview.

    Returns:
        Output paths and the result of checking embedded fonts.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> from .aggregators import build_export_bundle
        >>> from .receipts import CompletenessReport, ReceiptCatalog
        >>> empty = ReceiptCatalog({}, {}, {}, {}, {}, CompletenessReport((), ()))
        >>> bundle = build_export_bundle(empty)
        >>> with TemporaryDirectory() as directory:
        ...     result = render_jumble_figure(bundle.table2_rows, Path(directory))
        ...     result.all_fonts_embedded and result.png_path.is_file()
        True
    """
    _configure_matplotlib()
    height = 18 + 14 * len(rows)
    fig = plt.figure(figsize=(_TEXTWIDTH_IN, height / 72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 454), ylim=(0, height))
    ax.set_axis_off()
    for x, label in (
        (2, "Cipher"),
        (130, "Lowest"),
        (376, "Intact gain (bits per glyph)"),
    ):
        ax.text(
            x, height - 6, label, ha="left" if x == 2 else "center", va="center", fontweight="bold"
        )
    ax.hlines(height - 14, 2, 452, linewidth=0.7, color=_INK)
    gains = [row.gain_best_bpg or 0.0 for row in rows]
    low = min([0.0, *gains])
    scale = 99 / (max([1.0, *gains]) - low)
    origin = 310 - low * scale
    ax.vlines(origin, 4, height - 16, color=_GRID, linewidth=0.7, zorder=0)
    previous = None
    for index, row in enumerate(sorted(rows, key=_jumble_order)):
        y = height - 22 - 14 * index
        if previous and previous != row.section:
            ax.hlines(y + 7, 2, 452, linewidth=0.7, color=_GRID)
        _jumble_row(ax, row, y, origin, scale)
        previous = row.section
    # The final typeset heading uses the same baseline as the other columns.
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "strips-base.pdf", format="pdf", metadata={"CreationDate": None})
    plt.close(fig)
    source = (FIGURES / "shuffled-ciphertext.tex").read_text(encoding="utf-8")
    return render_tex_figure(fig_dir, "shuffled-ciphertext", source)


# === Public entrypoint ===


def render_all_figures(
    bundle: ExportBundle,
    out_dir: Path,
    *,
    publish_pdf_dir: Path | None = None,
    publish_png_dir: Path | None = None,
) -> tuple[RenderedFigure, ...]:
    """Render the four data figures and optionally publish their PDFs and previews.

    Args:
        bundle: Aggregated ``ExportBundle``.
        out_dir: Export directory; figures write to ``out_dir/figures/``.
        publish_pdf_dir: Optional manuscript ``output/pdf/`` directory to publish PDFs into.
        publish_png_dir: Optional manuscript ``output/figures/`` directory to publish PNGs into.

    Returns:
        Tuple of ``RenderedFigure`` records with font-embedding verification.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> from .aggregators import build_export_bundle
        >>> from .receipts import CompletenessReport, ReceiptCatalog
        >>> empty = ReceiptCatalog({}, {}, {}, {}, {}, CompletenessReport((), ()))
        >>> bundle = build_export_bundle(empty)
        >>> with TemporaryDirectory() as directory:
        ...     result = render_all_figures(bundle, Path(directory))
        ...     len(result) == 4 and all(fig.all_fonts_embedded for fig in result)
        True
    """
    fig_dir = out_dir / "figures"
    rendered = (
        render_ablation_figure(bundle.ablation_points, fig_dir),
        render_tex_figure(fig_dir, SEARCH, search_source(bundle)),
        render_noise_figure(bundle, fig_dir),
        render_jumble_figure(bundle.table2_rows, fig_dir),
    )
    for fig in rendered:
        if not fig.all_fonts_embedded:
            raise RuntimeError(f"Rendered figure has non-embedded fonts: {fig.pdf_path}")
        if publish_pdf_dir is not None:
            publish_pdf_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fig.pdf_path, publish_pdf_dir / fig.pdf_path.name)
        if publish_png_dir is not None:
            publish_png_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fig.png_path, publish_png_dir / fig.png_path.name)
            if fig.stem in (NOISE, SEARCH):
                _publish_inset_copy(fig, publish_png_dir)
    return rendered
