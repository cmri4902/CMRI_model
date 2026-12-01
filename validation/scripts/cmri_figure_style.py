"""CMRI_model: the shared figure style of the PI composite figures.

Carried over UNCHANGED from `CMRI_Model_PI_composite_figures_v3.ipynb` so a
revised panel sits in the same figure as an unrevised one without a visible
style change: same warm palette, same colormap, same panel-letter weight and
size, same spines, same `svg.fonttype='none'`.

TYPOGRAPHY
    Text stays TEXT in the SVG (`svg.fonttype='none'`), so labels remain
    editable in Illustrator/Inkscape and are never converted to paths. Vector
    panels are never rasterised.

    Font: Arial when the host has it, otherwise the first available approved
    metric-compatible fallback (Liberation Sans, Helvetica, Nimbus Sans,
    DejaVu Sans). `font_report()` records which one was used, so a figure
    rendered on a laptop and one rendered on the HPC can be told apart.

Sizes follow v3: 11 pt body / 12 pt panel titles / 15 pt bold panel letters /
18 pt bold suptitle.
"""
from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# --- v3 palette, unchanged
PALETTE = ["#F4E4A9", "#EDC65F", "#E6A34C", "#DC8051", "#CF5B50", "#B54A55", "#7C546D"]
RED = "#B54A55"
GOLD = "#E6A34C"
PLUM = "#7C546D"
SAND = "#F4E4A9"
AMBER = "#EDC65F"
CORAL = "#DC8051"
WARM = LinearSegmentedColormap.from_list(
    "cmri_warm_high_bright", ["#7C546D", "#B54A55", "#D66A4D", "#E69B48", "#E8C66A"])

APPROVED_FONTS = ("Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans")

PANEL_LETTER_SIZE = 15
PANEL_TITLE_SIZE = 12
BODY_SIZE = 11
SUPTITLE_SIZE = 18


def available_font():
    """First approved font actually installed here, and the full candidate list."""
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in APPROVED_FONTS:
        if name in installed:
            return name, [f for f in APPROVED_FONTS if f in installed]
    return "DejaVu Sans", []


def apply_style():
    """Set the v3 rcParams. Returns the font name actually in use."""
    font, _ = available_font()
    plt.rcParams.update({
        "svg.fonttype": "none",          # keep SVG text editable; never paths
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": font,
        "font.size": BODY_SIZE,
        "axes.labelsize": BODY_SIZE,
        "axes.titlesize": PANEL_TITLE_SIZE,
        "axes.titleweight": "semibold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    return font


def font_report():
    font, found = available_font()
    return {
        "font_in_use": font,
        "approved_fonts_installed": found,
        "approved_font_order": list(APPROVED_FONTS),
        "svg_fonttype": matplotlib.rcParams.get("svg.fonttype"),
        "text_is_text_not_paths": matplotlib.rcParams.get("svg.fonttype") == "none",
        "matplotlib": matplotlib.__version__,
        "note": "Arial is the intended font. A metric-compatible fallback was used if Arial is "
                "not installed on the rendering host; the substitution is recorded here rather "
                "than hidden, because label widths can differ slightly between fonts.",
    }


def panel(ax, letter, title, *, dx=-0.10, dy=1.05):
    """v3 panel decoration: semibold title plus a bold lower-case letter."""
    ax.set_title(title, fontsize=PANEL_TITLE_SIZE)
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=PANEL_LETTER_SIZE,
            fontweight="bold")


def pct(values):
    """Percentages whether the input is a fraction or already a percentage."""
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size and np.nanmax(finite) <= 1.000001:
        return 100.0 * arr
    return arr


def save(fig, out_dir, stem, *, formats=("svg", "png"), dpi=320, close=True):
    """Save the figure to every format; returns the written paths.

    SVG first so a failure in the raster path cannot leave only a PNG. Vector
    panels are not rasterised and text is not converted to paths.
    """
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in formats:
        path = out_dir / ("%s.%s" % (stem, ext))
        fig.savefig(path, bbox_inches="tight", facecolor="white",
                    **({"dpi": dpi} if ext != "svg" else {}))
        written.append(path)
    if close:
        plt.close(fig)
    return written


def svg_text_is_editable(path):
    """True when the SVG contains <text> elements and no converted glyph paths.

    A cheap guard against a style regression silently rasterising labels or
    turning them into outlines, which would make the figure uneditable for the
    journal production step.
    """
    with open(path, encoding="utf-8", errors="replace") as fh:
        svg = fh.read()
    return {
        "has_text_elements": "<text" in svg,
        "n_text_elements": svg.count("<text"),
        "has_embedded_raster": "data:image/png;base64" in svg,
        "uses_glyph_paths": "<glyph" in svg or "font-face-src" in svg,
    }
