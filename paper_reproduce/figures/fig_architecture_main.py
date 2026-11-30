"""Figure 7 (fig_architecture_main): shape fidelity 1 - E_shape of coupling-selected targets (x) against
CKA-selected (left) and random (right) targets, one point per case, DeiT-3 -> Swin and Swin -> DeiT-3.
Points below the diagonal favor the coupling; each panel prints its win count. Reads data/sec6_crossarch/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BLUE, GRAY, ORANGE, load_json, save_figure, setup_matplotlib  # noqa: E402

COL_W = 3.25  # one column, in inches


def render() -> Path:
    plt = setup_matplotlib()
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7})
    cases = load_json("sec6_crossarch/effect_shape.json")["cases"]
    fig, axs = plt.subplots(1, 2, figsize=(COL_W, 2.15))
    for ax, arm, title in zip(axs, ("cka", "random"), ("CKA-selected", "Random")):
        rows = [c for c in cases if c["e_shape"][arm] is not None]
        x = 1 - np.array([c["e_shape"]["coupling"] for c in rows])
        y = 1 - np.array([c["e_shape"][arm] for c in rows])
        b2d = np.array([c["direction"] == "base_to_derivative" for c in rows])
        ax.fill_between([0, 1], [0, 0], [0, 1], color=BLUE, alpha=.09, lw=0)
        ax.plot([0, 1], [0, 1], color=GRAY, lw=.7)
        for mask, col, mk in ((b2d, BLUE, "o"), (~b2d, ORANGE, "s")):
            ax.scatter(x[mask], y[mask], s=20, marker=mk, color=col, edgecolor="white", lw=.4, zorder=3)
        ax.text(.05, .9, f"{int(np.sum(x > y))}/{len(x)}", transform=ax.transAxes, fontweight="bold", fontsize=8)
        ax.set(xlim=(-.03, 1), ylim=(-.03, 1), xticks=[0, .5, 1], yticks=[0, .5, 1], xlabel="Coupling-selected",
               ylabel=title)
        ax.set_aspect("equal")
    fig.legend(handles=[Line2D([], [], ls="", marker="o", color=BLUE, label="DeiT-3 → Swin"),
                        Line2D([], [], ls="", marker="s", color=ORANGE, label="Swin → DeiT-3")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.02), handletextpad=.2)
    fig.subplots_adjust(left=.135, right=.955, top=.97, bottom=.28, wspace=.5)
    path = save_figure(fig, "fig_architecture_main", tight=False)
    plt.close(fig)
    return path
