"""Figure 4 (fig_sft_trajectory_bc): OLMo SFT checkpoints coupled to Base (Instruction lens, activations, tolerance 0.6).

(a) same-location, relocated and unmatched mass per checkpoint, with the identity capacity sum_r min(M0_r, M1_r);
(b) role distance between each unit and itself (median with interquartile band, and mass-weighted median) and
between random different-location pairs (median), with the tolerance dotted.

Reads data/sec4_finetuning/sft_trajectory.json. The paper's figure is the middle two panels of a four-panel
figure 7.15 in wide; the same layout is drawn here and the other two panels are hidden before the tight crop.
"""
from __future__ import annotations

import numpy as np

from common import BLUE, INK, ORANGE, load_json, save_figure, setup_matplotlib

FULL_W = 5.5
INK2 = "#565c6b"     # secondary ink
SURFACE = "#fcfcfb"  # neutral in-plot fill
BAND = "#b6cdf7"     # light Cornflower (sequential slot 2)
STYLE = {"font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "legend.fontsize": 7, "lines.linewidth": 1.6, "lines.markersize": 4, "axes.edgecolor": INK2,
         "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": .6,
         "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.grid": True,
         "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white"}


def render():
    plt = setup_matplotlib()
    d = load_json("sec4_finetuning/sft_trajectory.json")
    labs, kappa = d["checkpoints"], d["kappa"]
    rows = [d["base_to"][c] for c in labs]
    same = [r["role_distance_same_location"] for r in rows]
    x = np.arange(len(labs))
    ticks = [f"B→{c}" for c in labs]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(1, 4, figsize=(FULL_W * 1.3, 3.15))
        b = ax[1]
        idn = np.array([r["same_location"] for r in rows])
        rel = np.array([r["relocated"] for r in rows])
        un = np.array([r["unmatched"] for r in rows])
        b.bar(x, idn, color=BLUE, label="same location", width=0.7)
        b.bar(x, rel, bottom=idn, color=ORANGE, label="relocated", width=0.7)
        b.bar(x, un, bottom=idn + rel, color=SURFACE, edgecolor=INK2, linewidth=0.5, hatch="///", label="unmatched", width=0.7)
        b.plot(x, [r["identity_capacity"] for r in rows], color=INK, marker="_", linestyle="none", markersize=9,
               label="identity capacity C")
        b.set_xticks(x, ticks, rotation=45)
        b.set_ylim(0, 1)
        b.set_ylabel("mass")
        b.set_title(r"(a) Base→checkpoint flow ($\kappa$=0.6)")
        b.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=2, handlelength=1.2)
        c = ax[2]
        c.fill_between(x, [s["q25"] for s in same], [s["q75"] for s in same], color=BAND, alpha=0.6, linewidth=0)
        c.plot(x, [s["median"] for s in same], color=BLUE, marker="o", label="same location, median")
        c.plot(x, [s["mass_weighted_median"] for s in same], color=BLUE, marker="s", linestyle="--",
               label="same location, mass-weighted")
        c.plot(x, [r["role_distance_different_location"]["median"] for r in rows], color=INK2, marker="D",
               label="different location, median")
        c.axhline(kappa, color=INK2, linewidth=0.6, linestyle=":")
        c.set_xticks(x, ticks, rotation=45)
        c.set_ylim(0, 1)
        c.set_ylabel(r"role distance $K$")
        c.set_title("(b) Role distance")
        c.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=1, handlelength=1.5)
        fig.tight_layout(w_pad=0.8)
        ax[0].set_visible(False)
        ax[3].set_visible(False)
        path = save_figure(fig, "fig_sft_trajectory_bc", pad=.03, axes=[ax[1], ax[2]])
    plt.close(fig)
    return path
