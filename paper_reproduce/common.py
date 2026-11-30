"""Shared helpers for reproducing the paper's main-text numbers and figures.

The section modules and figures/ read only the small files in data/ and depend only on numpy,
scipy and matplotlib. The extract/ scripts build data/ from the outputs of the experiment code; the
WHEREFN_RESULTS environment variable names the root that holds those outputs (with results/,
artifacts/ and inputs/ below it, the layout the experiment code writes).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGURES = HERE / "figures"
FIG_OUT = FIGURES / "out"


def results_root() -> Path:
    """Root holding results/, artifacts/ and inputs/ as the experiment code writes them."""
    root = os.environ.get("WHEREFN_RESULTS")
    if not root:
        raise SystemExit("set WHEREFN_RESULTS to the experiment output root")
    return Path(root)


def coupling_rung(level: str, cell: str, kappa: float) -> dict:
    """The row of results/method/coupling_paths.json (experiments/method/index_coupling_paths.py) for one
    rung: its certified coupling, or where the rung did not certify, its kept coupling; with its readout."""
    rows = [r for r in json.loads((results_root() / "results/method/coupling_paths.json").read_text())["rungs"]
            if r["level"] == level and r["cell"] == cell and abs(r["kappa"] - kappa) < 1e-9]
    assert len(rows) == 1 and rows[0]["coupling"] is not None, (level, cell, kappa)
    return rows[0]


def load_json(rel: str):
    return json.loads((DATA / rel).read_text())


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


@dataclass(frozen=True)
class Check:
    """One printed claim: where it is in the paper, what the paper prints, what we get."""

    item: str          # e.g. "§4.2 role distance, final model"
    where: str         # e.g. "sections/04_finetuning.tex:50"
    printed: str       # the text as printed in the paper, e.g. "0.61"
    value: float | int | str
    ok: bool

    def row(self) -> str:
        v = self.value if isinstance(self.value, str) else f"{self.value:.6g}"
        return f"{'PASS' if self.ok else 'FAIL'}  {self.item:<55}  paper {self.printed:<12} got {v:<14} ({self.where})"


def rounds_to(value: float, printed: str, *, percent: bool = False) -> bool:
    """True when `value` rounds to the number printed in the paper, at the printed precision.

    `printed` is the paper's text without units, e.g. "0.61", "97", "-0.047", "5.5e-4".
    With percent=True, `value` is a fraction and `printed` is in percent.
    """
    x = value * 100 if percent else value
    text = printed.strip().replace("−", "-")
    if "e" in text.lower():
        mant, exp = text.lower().split("e")
        decimals = len(mant.split(".")[1]) if "." in mant else 0
        scale = 10 ** int(exp)
        return round(x / scale, decimals) == float(mant)
    decimals = len(text.split(".")[1]) if "." in text else 0
    target = float(text)
    # round half away from zero, the convention used when the paper's numbers were written
    q = 10 ** decimals
    r = math.floor(abs(x) * q + 0.5) / q
    return math.copysign(r, x) == target or (r == 0 and target == 0)


def check(item: str, where: str, printed: str, value, *, percent: bool = False) -> Check:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ok = rounds_to(float(value), printed, percent=percent)
    else:
        ok = str(value) == printed
    return Check(item, where, printed, value, ok)


def check_exact(item: str, where: str, printed: str, value) -> Check:
    """For counts and other exact values (e.g. "23 of 32")."""
    return Check(item, where, printed, value, str(value) == printed)


def setup_matplotlib():
    """The paper's figure style: Pretendard if installed (or found in $WHEREFN_FONT_DIR, default
    ~/.local/share/fonts/Pretendard), DejaVu Sans otherwise."""
    import logging

    import matplotlib

    matplotlib.use("Agg")
    logging.getLogger("fontTools").setLevel(logging.ERROR)  # font files carry pre-1970 timestamps
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = Path(os.environ.get("WHEREFN_FONT_DIR", Path.home() / ".local/share/fonts/Pretendard"))
    for weight in ("Regular", "Bold"):
        f = fonts / f"Pretendard-{weight}.ttf"
        if f.exists():
            font_manager.fontManager.addfont(f)
    pretendard = any(e.name == "Pretendard" for e in font_manager.fontManager.ttflist)
    ink, gray, light = "#1b2029", "#707786", "#e2e5ec"
    plt.rcParams.update({
        "font.family": ["Pretendard", "DejaVu Sans"] if pretendard else ["DejaVu Sans"], "font.size": 8,
        "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": gray,
        "axes.labelcolor": ink, "text.color": ink, "xtick.color": ink, "ytick.color": ink,
        "axes.linewidth": .6, "grid.color": light, "grid.linewidth": .5,
        "pdf.fonttype": 42, "mathtext.fontset": "cm", "savefig.facecolor": "white",
    })
    return plt


# Cornflower palette, fixed order.
BLUE, ORANGE, AQUA, GOLD = "#6495ED", "#E8935A", "#3FB6A8", "#D9A62E"
INKBLUE, INK, GRAY, LIGHT = "#1757c9", "#1b2029", "#707786", "#e2e5ec"


def save_figure(fig, name: str, *, tight: bool = True, pad: float = .045, axes=None) -> Path:
    """Save under figures/out/ with the file name the paper uses.

    tight=False keeps the figure's own page size (for figures the paper sized by figsize).
    axes: crop to the union of these axes' tight boxes, padded by `pad` inches.
    """
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    path = FIG_OUT / f"{name}.pdf"
    if axes is not None:
        from matplotlib.transforms import Bbox

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        box = Bbox.union([a.get_tightbbox(renderer) for a in axes])
        fig.savefig(path, bbox_inches=box.transformed(fig.dpi_scale_trans.inverted()).padded(pad))
    elif tight:
        fig.savefig(path, bbox_inches="tight", pad_inches=pad)
    else:
        fig.savefig(path)
    return path
