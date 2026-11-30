"""Figure 1 (fig_intro_main): where a component sits and what it does can come apart.

(a) A conceptual schematic, no data: a source chain x -(x3)-> -(x4)-> 12x and target chains that stay, relocate,
    split, merge, lose (disappear) or add (appear) a stage. Box colour = the source stage a target stage corresponds
    to; gray = no counterpart.
(b) Tülu attention head 13/2 before and after SFT: its signed role under exact removal on the 64 random Instruction
    items (effect / sum of |effect| over the 64, x100) in Base and SFT, as a strip in shuffled item order, with three
    items enlarged above it and their instructions highlighted.
Reads data/sec1_intro/reversed_role_example.json. The excerpts are the stored 90-character prompt excerpts, broken
into the printed lines by word counts (EXCERPT_LINES); only the letter case of the first word is changed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import AQUA, INK, LIGHT, load_json, save_figure  # noqa: E402
from figures.style import INK2, STYLE, VIOLET, diverging_cmap, setup  # noqa: E402

FS = 7.0
SHUFFLE_SEED = 20261135   # item order of the strip, chosen so that the three enlarged items are spread along it
HIGHLIGHT = "#f6e6b4"
VMAX = 5.0
# enlarged items: bank column -> segments (words per printed line, highlighted); the excerpt continues after the last
# segment where an ellipsis is drawn
EXCERPT_LINES = {560: [((4, 2), False), ((2, 3), True), ((2,), False)],
                 361: [((3, 1), False), ((4, 3), True), ((3,), False)],
                 521: [((3, 3), True), ((3,), False)]}

# ---- toy chains: (label, [(op, slot, width_in_slots)], output)
S3, S4, NONE = AQUA, VIOLET, "#b4b9c4"
OPCOL = {"×3": S3, "×4": S4, "×2": S4, "×5": NONE}
CHAINS = [
    ("source", [("×3", 0, 1), ("×4", 1, 1)], "12x"),
    ("stay", [("×3", 0, 1), ("×4", 1, 1)], "12x"),
    ("relocate", [("×4", 0, 1), ("×3", 1, 1)], "12x"),
    ("split", [("×3", 0, 1), ("×2", 1, 1), ("×2", 2, 1)], "12x"),
    ("merge", [("×12", 0, 2)], "12x"),
    ("disappear", [("×3", 0, 1), (None, 1, 1)], "3x"),
    ("appear", [("×3", 0, 1), ("×4", 1, 1), ("×5", 2, 1)], "60x"),
]


def excerpt_segments(col: int, excerpt: str) -> list[tuple[str, bool]]:
    """The printed text segments of one enlarged item, from its stored excerpt."""
    words = excerpt.split()
    words[0] = words[0].capitalize()
    out, k = [], 0
    for counts, highlighted in EXCERPT_LINES[col]:
        lines = []
        for n in counts:
            lines.append(" ".join(words[k:k + n]))
            k += n
        out.append(["\n".join(lines), highlighted])
    if k < len(words):
        out[-1][0] += " …"
    return [tuple(s) for s in out]


def draw_toy(fig):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

    ta = fig.add_axes([0.03, 0.025, 0.41, 0.885])
    ta.set_xlim(0, 10); ta.set_ylim(0, 7.5); ta.axis("off")
    X_LAB, X_IN, X_OUT = 0.0, 2.45, 9.35
    SLOT0, DS, BW, BH = 3.55, 1.65, 1.15, 0.62
    ys = [7.0] + [5.85 - 0.95 * k for k in range(6)]

    def arrow(x0, x1, y):
        ta.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=4.5, lw=0.6, color=INK2,
                                     shrinkA=0, shrinkB=0))

    def box(xc, y, w, fc, ec="none", ls="-"):
        ta.add_patch(FancyBboxPatch((xc - w / 2, y - BH / 2), w, BH, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=0.7, ls=ls, zorder=3))

    for (lab, stages, out), y in zip(CHAINS, ys):
        ta.text(X_LAB, y, lab, ha="left", va="center", fontsize=FS - 0.5, color=INK,
                fontweight="semibold" if lab == "source" else "normal")
        ta.text(X_IN, y, r"$x$", ha="center", va="center", fontsize=FS + 0.5, color=INK)
        x_prev = X_IN + 0.25
        for op, slot, wsl in stages:
            w = BW + (wsl - 1) * DS
            xc = SLOT0 + slot * DS + (wsl - 1) * DS / 2
            arrow(x_prev, xc - w / 2 - 0.08, y)
            if op is None:                                       # lost stage: empty dashed slot
                box(xc, y, w, "none", ec=INK2, ls=(0, (2, 1.5)))
                x_prev = xc + w / 2 + 0.08                       # no arrow through an empty slot
                continue
            if op == "×12":                                      # merged stage carries both source colours
                ta.add_patch(Rectangle((xc - w / 2, y - BH / 2), w / 2, BH, fc=S3, ec="none", zorder=2))
                ta.add_patch(Rectangle((xc, y - BH / 2), w / 2, BH, fc=S4, ec="none", zorder=2))
                clip = FancyBboxPatch((xc - w / 2, y - BH / 2), w, BH, boxstyle="round,pad=0,rounding_size=0.12",
                                      fc="none", ec="none", transform=ta.transData)
                ta.add_patch(clip)
                for p in ta.patches[-3:-1]:
                    p.set_clip_path(clip)
                txtc = "white"
            else:
                box(xc, y, w, OPCOL[op])
                txtc = INK if OPCOL[op] == NONE else "white"
            ta.text(xc, y, op, ha="center", va="center", fontsize=FS - 0.3, color=txtc, fontweight="semibold", zorder=4)
            x_prev = xc + w / 2 + 0.08
        arrow(x_prev, X_OUT - 0.55, y)
        ta.text(X_OUT, y, f"${out}$", ha="center", va="center", fontsize=FS + 0.5, color=INK)
    ta.plot([X_LAB, X_OUT + 0.5], [6.45, 6.45], color=LIGHT, lw=0.7)


def draw_head(fig, plt, H):
    from matplotlib.colors import Normalize
    from matplotlib.patches import ConnectionPatch, Rectangle

    d = load_json("sec1_intro/reversed_role_example.json")
    b = np.array(d["items"]["base_exact"], np.float64)
    s = np.array(d["items"]["sft_exact"], np.float64)
    rb, rs = 100 * b / np.abs(b).sum(), 100 * s / np.abs(s).sum()     # signed role (rho+ - rho-) x 100, on 64 items
    cmap = diverging_cmap()
    norm = Normalize(-VMAX, VMAX)
    XA, WA = 0.55, 0.36
    Z_FS = 6.3                                        # excerpt font size

    order = np.random.default_rng(SHUFFLE_SEED).permutation(64)
    pos = {int(j): k for k, j in enumerate(order)}
    ov = fig.add_axes([XA, 0.14 / H, WA, 0.22 / H])
    ov.imshow(np.vstack([rb[order], rs[order]]), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    ov.set_yticks([0, 1], ["Base", "SFT"]); ov.set_xticks([])
    ov.tick_params(length=0, pad=2)
    for sp in ov.spines.values():
        sp.set_visible(False)

    col2j = {c: j for j, c in enumerate(d["items"]["col"])}
    excerpts = {z["col"]: excerpt_segments(z["col"], z["excerpt"]) for z in d["zoom"]}
    zi = sorted((col2j[c] for c in excerpts), key=lambda j: pos[j])
    ZM_H = 0.40 / H
    zm = fig.add_axes([XA, 0.58 / H, WA, ZM_H])
    zm.imshow(np.vstack([rb[zi], rs[zi]]), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    zm.set_yticks([0, 1], ["Base", "SFT"]); zm.set_xticks([])
    zm.set_xticks(np.arange(-.5, len(zi), 1), minor=True); zm.set_yticks([.5], minor=True)
    zm.grid(which="minor", color="white", linewidth=1.2); zm.tick_params(which="minor", length=0)
    zm.tick_params(length=0, pad=2)
    for sp in zm.spines.values():
        sp.set_visible(False)
    LINE_H = Z_FS * 1.17 / 72 / (H * ZM_H)            # one text line in zoom-axes units
    for k, j in enumerate(zi):
        y = 1.07
        for txt, hl in reversed(excerpts[d["items"]["col"][j]]):
            kw = dict(bbox=dict(boxstyle="square,pad=0.12", fc=HIGHLIGHT, ec="none")) if hl else {}
            zm.text(k, y, txt, transform=zm.get_xaxis_transform(), ha="center", va="bottom", fontsize=Z_FS,
                    color=INK if hl else INK2, linespacing=1.05, **kw)
            y += LINE_H * (txt.count("\n") + 1) + (0.025 if hl else 0.0)
        xs = pos[j]
        ov.add_patch(Rectangle((xs - 0.5, -0.5), 1, 2, fill=False, ec=INK, lw=0.7, zorder=5))
        fig.add_artist(ConnectionPatch(xyA=(xs, -0.5), coordsA=ov.transData, xyB=(k, 1.5), coordsB=zm.transData,
                                       color=INK2, lw=0.6, ls=(0, (2, 1.5))))

    cb = fig.add_axes([XA + WA + 0.018, 0.14 / H, 0.009, 0.84 / H])
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cb, extend="both", extendfrac=0.04)
    cbar.set_ticks([-4, -2, 0, 2, 4], labels=["−4", "−2", "0", "+2", "+4"])
    cbar.ax.tick_params(labelsize=6.3, length=1.5, pad=1.5)
    cbar.outline.set_visible(False)
    cbar.set_label("signed role ×100", fontsize=6.3, labelpad=2)


def render() -> Path:
    plt = setup()
    with plt.rc_context({**STYLE, "axes.grid": False, "font.size": FS, "xtick.labelsize": FS, "ytick.labelsize": FS}):
        H = 1.8                                       # figure height, inches
        fig = plt.figure(figsize=(6.75, H))
        for x, lab in ((0.005, "(a)"), (0.475, "(b)")):
            fig.text(x, 0.985, lab, fontsize=8, fontweight="semibold", va="top", ha="left", color=INK)
        draw_toy(fig)
        draw_head(fig, plt, H)
        path = save_figure(fig, "fig_intro_main", tight=False)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(render())
