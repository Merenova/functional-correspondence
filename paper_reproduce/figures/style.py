"""Print style shared by Figures 1 and 3 (not a figure itself): the rcParams the paper's revision figures were drawn
with, the Pretendard weights they use (SemiBold included), and the Cornflower colours beyond common.py."""
from __future__ import annotations

import os
from pathlib import Path

from common import INK, LIGHT, setup_matplotlib

INK2 = "#565c6b"     # secondary ink
VIOLET = "#9482E0"   # Cornflower categorical slot 7
DIVERGING = ("#0f3780", "#1757c9", "#2469e6", "#6495ED", "#91b4f2", "#f0efec",
             "#f0af94", "#e98f68", "#e06029", "#c44f1c", "#7d3212")  # polarity ramp, negative to positive
STYLE = {"font.size": 7.5, "figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white",
         "text.color": INK, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlecolor": INK,
         "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
         "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.grid": True,
         "grid.color": LIGHT, "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.spines.top": False,
         "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.4, "lines.markersize": 4,
         "savefig.dpi": 300, "figure.dpi": 150}


def setup():
    """common.setup_matplotlib plus every Pretendard weight (the figures set some labels semibold).
    STYLE is applied by the figures inside plt.rc_context, so it does not leak into the other figures."""
    plt = setup_matplotlib()
    from matplotlib import font_manager

    fonts = Path(os.environ.get("WHEREFN_FONT_DIR", Path.home() / ".local/share/fonts/Pretendard"))
    for f in sorted(fonts.glob("Pretendard-*.ttf")):
        if str(f) not in {e.fname for e in font_manager.fontManager.ttflist}:
            font_manager.fontManager.addfont(str(f))
    return plt


def diverging_cmap():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("cornflower_div", DIVERGING)
