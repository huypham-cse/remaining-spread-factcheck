"""Shared figure style. Colours are a colour-blind-safe categorical palette; series identity
is also carried by marker and line style so the figure survives greyscale printing."""
import matplotlib as mpl

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7", "#6b6a66"


def apply_style():
    mpl.rcParams.update({
        "font.size": 7.5, "font.family": "sans-serif", "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.2, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "grid.linewidth": 0.5, "grid.alpha": 0.30,
        "lines.linewidth": 1.3, "lines.markersize": 3.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
