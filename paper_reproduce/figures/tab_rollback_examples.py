"""Table 1 (tab:rollback-examples): rows of the Tulu rollback example, written as LaTeX.

The paper prints these rows inline in sections/06_applications.tex. Each recorded generation is cut at a word
boundary after about 100 characters (cut in extract/sec6_rollback.py) and escaped for LaTeX; nothing else is
edited. Reads data/sec6_rollback/rollback_example.json; writes figures/out/tab_rollback_examples.tex.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import FIG_OUT, load_json  # noqa: E402

LABELS = {"Prompt": r"\emph{Prompt}", "SFT": "SFT", "Restore G": r"Restore $G$", "Restore M1": r"Restore $M_1$"}
ESCAPE = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "%": r"\%", "#": r"\#",
          "_": r"\_", "^": r"\^{}", "~": r"\~{}", "<": r"\textless{}", ">": r"\textgreater{}",
          "\n": r" {\color{gray}$\hookleftarrow$} "}


def tex(s: str) -> str:
    return "".join(ESCAPE.get(c, c) for c in s)


def rows() -> list[str]:
    """One LaTeX table row per line of the example, as printed in the paper."""
    ex = load_json("sec6_rollback/rollback_example.json")
    out = []
    for r in ex["rows"]:
        cell = tex(r["text"]) + (r"\,\ldots" if r["cut"] else "")
        if r["label"] == "Restore M1" and ex["restore_M1_repeats_to_token_limit"]:
            cell += r" \emph{(repeats up to the 1{,}024-token limit)}"
        out.append(f"{LABELS[r['label']]} & {cell}\\\\")
    return out


def render() -> Path:
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    path = FIG_OUT / "tab_rollback_examples.tex"
    path.write_text("\n".join(rows()) + "\n")
    return path


if __name__ == "__main__":
    print(render())
