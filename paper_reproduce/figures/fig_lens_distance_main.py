"""Figure 3 (fig_lens_distance_main): same-location roles differ, more under the Instruction lens.

For each lens and lineage, the role distance K (Eq. for the cost) on the held-out item half between each mass-sampled
Base activation unit and the SFT unit at the same location (teal, upper half-violin) or at a random other location
(gray, lower half-violin); Gaussian KDE (Scott bandwidth) on a 401-point grid over [0, 1], each half-violin scaled to
its own maximum; white ticks mark medians. Reads data/sec4_finetuning/same_location_roles.json.

The x-axis label is typeset by LaTeX over the figure in the paper (a tikz overlay centred at (0.545, 0.1623) of the
figure, so that its equation number is a live reference); the PDF has no x label and keeps the label's space.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import AQUA, INK, LIGHT, load_json, save_figure  # noqa: E402
from figures.style import STYLE, setup  # noqa: E402

SAME, RAND, FS = AQUA, "#b4b9c4", 7.0
ROWS = [("General", "OLMo", 4.0), ("General", "Tülu", 3.0), ("Instruction", "OLMo", 1.3), ("Instruction", "Tülu", 0.3)]
HV = 0.40


def render() -> Path:
    from matplotlib.patches import Patch
    from scipy.stats import gaussian_kde

    plt = setup()
    cells = load_json("sec4_finetuning/same_location_roles.json")["cells"]
    with plt.rc_context({**STYLE, "axes.grid": False, "font.size": FS, "xtick.labelsize": FS, "ytick.labelsize": FS}):
        fig = plt.figure(figsize=(3.25, 1.8))
        AX = [0.13, 0.275, 0.83, 0.705]
        bx = fig.add_axes(AX)
        grid = np.linspace(0, 1, 401)
        for lens, pair, yc in ROWS:
            c = cells[f"{pair}/{lens.lower()}"]
            a, r = np.array(c["same_location"]), np.array(c["random_location"])
            for v, sgn, col, alpha in ((a, +1, SAME, 0.95), (r, -1, RAND, 0.9)):
                kd = gaussian_kde(v); kg = kd(grid); sc = HV / kg.max()
                bx.fill_between(grid, yc, yc + sgn * kg * sc, color=col, alpha=alpha, lw=0, zorder=2)
                med = float(np.median(v))
                bx.plot([med, med], [yc, yc + sgn * kd(med)[0] * sc], color="white", lw=0.9, zorder=3)
            bx.text(-0.03, yc, pair, ha="right", va="center", fontsize=FS, color=INK)
        for lens, y in (("General lens", 4.78), ("Instruction lens", 2.04)):
            bx.text(0.5, y, lens, ha="center", va="center", fontsize=FS, color=INK, fontweight="semibold")
        bx.axhline(2.32, xmin=0.0, xmax=1.0, color=LIGHT, lw=0.6)
        fig.legend(handles=[Patch(color=SAME, label="same location"), Patch(color=RAND, label="different location")],
                   loc="lower center", bbox_to_anchor=(AX[0] + AX[2] / 2, 0.0), ncol=2, frameon=False, fontsize=6.5,
                   handlelength=1.0, handleheight=0.8, handletextpad=0.4, columnspacing=1.2, borderaxespad=0.1)
        bx.set_xlim(0, 1); bx.set_ylim(-0.25, 4.95)
        bx.set_yticks([]); bx.spines["left"].set_visible(False)
        for sp in ("top", "right"):
            bx.spines[sp].set_visible(False)
        bx.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        bx.tick_params(axis="x", labelsize=6.5, length=2, pad=1.5)
        path = save_figure(fig, "fig_lens_distance_main", tight=False)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(render())
