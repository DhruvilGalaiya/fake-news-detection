"""Shared chart style (static matplotlib figures for notebooks / README).

Palette: validated reference categorical slots in fixed order; sequential = one-hue blue ramp.
Real = slot 1 (blue), Fake = slot 2 (orange) - an adjacent pair that clears CVD separation.
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

from verilens.config import FIGURES_DIR

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REAL, FAKE = SERIES[0], SERIES[1]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("vl_blues", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


def setup() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white",
        "axes.facecolor": "white", "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False, "legend.fontsize": 9,
        "font.family": "sans-serif", "lines.linewidth": 2, "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def save(fig, name: str) -> None:
    fig.savefig(FIGURES_DIR / f"{name}.png")


def bar_labels(ax, bars, fmt="{:.1%}") -> None:
    """Value labels above vertical bars (text ink, never series colour)."""
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center",
                    va="bottom", fontsize=8, color=TEXT_2, xytext=(0, 2), textcoords="offset points")


def hbar_labels(ax, bars, fmt="{:.1%}") -> None:
    for b in bars:
        ax.annotate(fmt.format(b.get_width()), (b.get_width(), b.get_y() + b.get_height() / 2), ha="left",
                    va="center", fontsize=8, color=TEXT_2, xytext=(3, 0), textcoords="offset points")
