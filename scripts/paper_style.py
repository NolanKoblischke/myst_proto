"""Paper-style matplotlib helpers used by all replication figures.

Mirrors the look-and-feel that `morganb-phys/VWaves-GaiaDR2` gets from `bovy_plot.bovy_print`
(axes_labelsize=17, tick=15, body=12) and the inferno-with-white-zero hexbin colormap
(`numpy.vstack(([1.,1.,1.,1.], plt.cm.inferno(np.linspace(0, 1, 256))))`).
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


def apply_paper_style() -> None:
    """Set rcParams to mirror `bovy_plot.bovy_print(axes_labelsize=17.0, ...)`."""
    mpl.rcParams.update(
        {
            "axes.labelsize": 17.0,
            "axes.titlesize": 14.0,
            "xtick.labelsize": 15.0,
            "ytick.labelsize": 15.0,
            "legend.fontsize": 12.0,
            "font.size": 12.0,
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )


def inferno_white_zero() -> mcolors.LinearSegmentedColormap:
    """Hexbin colormap from paper code: white at 0 then full inferno."""
    colors = np.vstack(([1.0, 1.0, 1.0, 1.0], plt.cm.inferno(np.linspace(0, 1, 256))))
    return mcolors.LinearSegmentedColormap.from_list("inferno_white_zero", colors)


def colour_bin_palette(bprp_min_edge: float, bprp_max_edge: float, bprp_value: float) -> tuple[float, float, float, float]:
    """Match paper's `plt.cm.plasma(1./(bprp_edges[-2]-bprp_edges[0])*(b - 0.7))`."""
    span = max(bprp_max_edge - bprp_min_edge, 1e-9)
    return plt.cm.plasma((bprp_value - bprp_min_edge) / span)
