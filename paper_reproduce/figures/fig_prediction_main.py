"""Figure 5 (fig_prediction_main_compact): correspondence predicts independent intervention effects.

(a) One point per weight set i: TV from its prediction to its own observed distribution (y) against the
closest of the other seven (x); original (filled) and replication (open) sets; below the diagonal = identified.
(b) One point per source: E of the coupling-selected targets (y) against the representation-selected
targets (x), log axes, E = 1 reference lines; the panel prints the win count.
Reads data/sec5_prediction/. Drawn in the paper's compact layout (2.2 in tall, 1.6 in panels) and saved as
fig_prediction_main_compact.pdf, the file the paper includes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import BLUE, GRAY, LIGHT, ORANGE, load_json, save_figure, setup_matplotlib  # noqa: E402

FULL_W = 6.75  # two-column width, inches
CELLS = ("OLMo/general", "OLMo/instruction", "Tulu/general", "Tulu/instruction")
LINEAGE = {"OLMo": BLUE, "Tulu": ORANGE}


def identification_rows() -> list[dict]:
    ident = load_json("sec5_prediction/identification.json")
    rows = []
    for run in ("original", "replication"):
        for cell in CELLS:
            d = np.asarray(ident[run][cell]["distance_tv"], float)
            other = np.where(np.eye(8, dtype=bool), np.inf, d).min(1)
            rows += [dict(run=run, lineage=cell.split("/")[0], own=float(o), other=float(t))
                     for o, t in zip(np.diag(d), other)]
    return rows


def reconstruction_rows() -> list[dict]:
    cells = load_json("sec5_prediction/reconstruction.json")["cells"]
    return [dict(lineage=label.split("_")[0], level=label.rsplit("_", 1)[1],
                 coupling=c["E"]["functional"], representation=c["E"]["native"])
            for label, cell in cells.items() for c in cell["cases"] if c["state"] == "DEFINED"]


def draw_identification(ax, rows):
    lim = (0, .9)  # every distance lies below 0.8; the extra room keeps the legend clear of the points
    ax.fill_between(lim, [0, 0], lim, color=BLUE, alpha=.09, lw=0)
    ax.plot(lim, lim, color=GRAY, lw=.7)
    for r in rows:
        c = LINEAGE[r["lineage"]]
        filled = r["run"] == "original"
        ax.scatter(r["other"], r["own"], s=30, marker="o", facecolor=c if filled else "white",
                   edgecolor="white" if filled else c, lw=.4 if filled else 1.0, zorder=3 if filled else 4)
    ax.set(xlim=lim, ylim=lim, xticks=[0, .4, .8], yticks=[0, .4, .8],
           xlabel="Closest competing set (TV)", ylabel="Own set (TV)")
    ax.set_aspect("equal")


def draw_reconstruction(ax, rows):
    lo, hi = .15, 6.5
    ax.fill_between([lo, hi], [lo, lo], [lo, hi], color=BLUE, alpha=.09, lw=0)
    ax.plot([lo, hi], [lo, hi], color=GRAY, lw=.7)
    ax.axvline(1, color=LIGHT, lw=.7, zorder=0)  # E = 1 is the error of removing nothing
    ax.axhline(1, color=LIGHT, lw=.7, zorder=0)
    for r in rows:
        ax.scatter(r["representation"], r["coupling"], s=30, marker="o" if r["level"] == "activation" else "s",
                   color=LINEAGE[r["lineage"]], edgecolor="white", lw=.4, zorder=3)
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi),
           xlabel=r"Representation similarity ($E_{\mathrm{rep}}$)", ylabel=r"Coupling ($E_{\mathrm{cpl}}$)")
    ticks = [.25, .5, 1, 2, 4]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_yticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_aspect("equal")


def render() -> Path:
    plt = setup_matplotlib()
    from matplotlib.lines import Line2D

    ident, recon = identification_rows(), reconstruction_rows()
    wins = {run: sum(r["own"] < r["other"] for r in ident if r["run"] == run) for run in ("original", "replication")}
    recon_wins = sum(r["coupling"] < r["representation"] for r in recon)

    def legend(ax, handles):  # upper-left corner, empty in both panels
        ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=7.2, handletextpad=.1,
                  borderaxespad=.25, labelspacing=.3, markerscale=.85)

    lineage = [Line2D([], [], ls="", marker="o", color=BLUE, label="OLMo"),
               Line2D([], [], ls="", marker="o", color=ORANGE, label="Tülu")]
    runs = [Line2D([], [], ls="", marker="o", color=GRAY, label=f"Original ({wins['original']}/32)"),
            Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=GRAY,
                   label=f"Replication ({wins['replication']}/32)")]
    levels = [Line2D([], [], ls="", marker="o", color=GRAY, label="Activations"),
              Line2D([], [], ls="", marker="s", color=GRAY, label="Weights")]

    H, side, bottom = 2.2, 1.6, .38
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5})  # printed at full text width, so these are the printed sizes
    fig = plt.figure(figsize=(FULL_W, H))
    a = fig.add_axes([1.05 / FULL_W, bottom / H, side / FULL_W, side / H])
    b = fig.add_axes([4.25 / FULL_W, bottom / H, side / FULL_W, side / H])
    draw_identification(a, ident)
    a.set_title("(a) Where does an intervention act?", loc="left", fontweight="bold")
    legend(a, lineage + runs)
    draw_reconstruction(b, recon)
    b.set_title("(b) Does it reproduce the effect?", loc="left", fontweight="bold")
    legend(b, lineage + levels)
    for ax in (a, b):  # smaller markers in the compact layout; as drawn for the paper, this also rescales the shaded fill
        for c in ax.collections:
            if len(c.get_offsets()) == 1:
                c.set_sizes([22])
    b.text(.96, .05, f"{recon_wins}/{len(recon)}", transform=b.transAxes, ha="right", fontsize=9, fontweight="bold")
    path = save_figure(fig, "fig_prediction_main_compact", tight=False)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(render())
