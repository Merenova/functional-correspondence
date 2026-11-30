"""Figure 2 (fig_mass_main): each setting's total mass at its reporting tolerance, split into same location,
relocated and unmatched; the number at the right is relocated mass as a share of matched mass.

Reads data/sec4_finetuning/mass_decomposition.json. Drawn at the printed column width (3.25 in).
"""
from __future__ import annotations

import numpy as np

from common import BLUE, GRAY, INKBLUE, LIGHT, ORANGE, load_json, save_figure, setup_matplotlib

COL_W = 3.25
STRONG = "#c44f1c"  # Tülu Instruction annotations


def short(label: str) -> str:
    return (label.replace("Tulu", "Tülu").replace("_general", " · General").replace("_instruction", " · Instruction")
            .replace("_weight", " · W").replace("_activation", " · A"))


def render():
    plt = setup_matplotlib()
    cells = {c["label"]: c for c in load_json("sec4_finetuning/mass_decomposition.json")["cells"]}
    order = [f"{lin}_{lens}_{lev}" for lin in ("OLMo", "Tulu") for lens in ("general", "instruction")
             for lev in ("weight", "activation")]
    rows = [cells[k]["at_kappa_star"] for k in order]
    with plt.rc_context({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7}):
        y = np.arange(8)
        fig = plt.figure(figsize=(COL_W, 2.3))
        ax = fig.add_axes([.335, .235, .47, .64])
        left = np.zeros(8)
        for key, color, label, hatch in (("same_location", BLUE, "Same location", None),
                                         ("relocated", ORANGE, "Relocated", "////"),
                                         ("unmatched", LIGHT, "Unmatched", None)):
            vals = np.array([r[key] * 100 for r in rows])
            ax.barh(y, vals, left=left, height=.66, color=color, hatch=hatch, edgecolor="white", linewidth=.35, label=label)
            left += vals
        for j, (k, r) in enumerate(zip(order, rows)):
            v = r["relocated_share"] * 100
            strong = "Tulu_instruction" in k
            ax.text(104, j, "<0.1%" if 0 < v < .1 else f"{v:.1f}%", va="center", ha="left", fontsize=7.5,
                    color=STRONG if strong else INKBLUE, fontweight="bold" if strong else "normal")
        ax.text(104, -1.1, "relocated /\nmatched", va="center", ha="left", fontsize=6.5, color=GRAY, linespacing=1.0)
        for yy in (1.5, 3.5, 5.5):
            ax.axhline(yy, color="white", lw=1.2)
        ax.set(yticks=y, yticklabels=[short(k) for k in order], xlim=(0, 100), xticks=[0, 50, 100], ylim=(7.55, -.55),
               xlabel="Share of total mass (%)")
        ax.tick_params(axis="y", length=0)
        fig.legend(*ax.get_legend_handles_labels(), ncol=3, loc="lower center", frameon=False,
                   bbox_to_anchor=(.5, -.015), handlelength=1.2, columnspacing=1.0, handletextpad=.4)
        path = save_figure(fig, "fig_mass_main", tight=False)
    plt.close(fig)
    return path
