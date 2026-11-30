"""Figure 6 (fig_rollback_main_compact): unmatched mass guides OLMo activation rollback.

(a) Readout-gap recovery gamma^C on 128 new OLMo Instruction items when 1% of units are restored, for the
    rankings G, M1, I, D and one random draw, with 95% item-bootstrap intervals.
(b) Opening-tag reduction against the General-lens change on the original items, for G, M1, D, the mean of
    five random draws (filled diamond) and each draw (hollow diamonds), Base and SFT.
Reads data/sec6_rollback/recovery.json and targeted_rollback.json. Drawn at the printed column width in the paper's
compact layout (1.9 in tall) and saved as fig_rollback_main_compact.pdf, the file the paper includes.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import AQUA, BLUE, GOLD, GRAY, INK, LIGHT, ORANGE, load_json, save_figure, setup_matplotlib  # noqa: E402

COL_W = 3.25


def render() -> Path:
    plt = setup_matplotlib()
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7})
    x3 = load_json("sec6_rollback/recovery.json")["olmo_new_items"]["rankings"]
    x7 = load_json("sec6_rollback/targeted_rollback.json")
    fig = plt.figure(figsize=(COL_W, 1.9))
    a = fig.add_axes([.125, .205, .34, .69])
    b = fig.add_axes([.64, .205, .345, .69])

    names = ["$G$", "$M_1$", "$I$", "$D$", "Rand."]
    arms = ["G", "M1", "I", "D_raw", "random_A"]
    for yy, (arm, col) in enumerate(zip(arms, [BLUE, ORANGE, GOLD, AQUA, GRAY])):
        v = x3[arm]["gamma_C"]
        lo, hi = x3[arm]["gamma_C_ci95"]
        a.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="o", ms=4.5, color=col, capsize=2, lw=1)
        a.text(v - .07 if v > .5 else hi + .05, yy, f"{v:.3f}", va="center", ha="right" if v > .5 else "left",
               fontsize=7)
    a.set(yticks=range(5), yticklabels=names, xlim=(0, 1.02), ylim=(4.55, -.55), xticks=[0, .5, 1],
          xlabel=r"Recovery $\gamma^{\mathcal{C}}$")
    a.set_title("(a) Recovery, new items", loc="left", fontweight="bold")
    a.set_axisbelow(True)
    a.grid(axis="x", zorder=0)

    rk = x7["rankings"]
    lab = {"G": "$G$", "M1": "$M_1$", "D": "$D$"}
    for arm, col, marker, off in (("G", BLUE, "o", (5, 4)), ("M1", ORANGE, "s", (-4, 5)),
                                  ("D", AQUA, "^", (-11, -12))):
        r = rk[arm]
        x, y = r["Delta_gen"], r["tag_reduction"]
        (xl, xh), (yl, yh) = r["Delta_gen_ci95"], r["tag_reduction_ci95"]
        b.errorbar(x, y, xerr=[[x - xl], [xh - x]], yerr=[[y - yl], [yh - y]], fmt=marker, ms=4.5, color=col,
                   capsize=2, lw=.8, zorder=4)
        b.annotate(lab[arm], (x, y), xytext=off, textcoords="offset points", fontsize=8, color=col,
                   fontweight="bold")
    r = rk["random"]
    b.scatter(r["Delta_gen"], r["tag_reduction"], s=22, marker="D", color=GRAY, zorder=4)
    for d in r["draws"]:
        b.scatter(d["Delta_gen"], d["tag_reduction"], s=16, marker="D", facecolor="none", edgecolor=GRAY,
                  alpha=.6, zorder=3)
    b.annotate("Random", (r["Delta_gen"], r["tag_reduction"]), xytext=(5, 6), textcoords="offset points",
               fontsize=7, color=GRAY)
    base = x7["base"]
    b.scatter(base["Delta_gen"], base["tag_reduction"], marker="*", s=46, color=INK, zorder=3)
    b.annotate("Base", (base["Delta_gen"], base["tag_reduction"]), xytext=(-5, -12), textcoords="offset points",
               ha="center", fontsize=7, color=INK)
    b.scatter(0, 0, marker="x", s=20, color=INK, zorder=5)
    b.annotate("SFT", (0, 0), xytext=(-16, -3), textcoords="offset points", fontsize=7, color=INK)
    b.axvline(0, color=LIGHT, lw=.8)
    b.axhline(0, color=LIGHT, lw=.8)
    b.set(xlim=(-.125, .15), ylim=(-.13, 1.17), xticks=[-.1, 0, .1], yticks=[0, .5, 1],
          xlabel=r"$\Delta$ General log-prob.", ylabel="Tag reduction")
    b.set_title("(b) Rollback", loc="left", fontweight="bold")
    path = save_figure(fig, "fig_rollback_main_compact", tight=False)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(render())
