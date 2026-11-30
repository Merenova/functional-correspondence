"""Think-tag rollback: shared helpers.

Targeted rollback with the section 6.1 rankings (OLMo, Instruction lens, activations, kappa*=.6): restore Base activation
writes in SFT for the top units under G (target-unmatched), M1 (amount), D (raw change) and amount-decile matched
random (5 draws), at budgets 0.25/0.5/1/2/5% of units.  Outcomes: <think>-tag opening rate under greedy generation
with restoration at every generated position (rollback generation assay), gamma^C / delta^A, and Delta_gen (General
lens, 128 held-out General items).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

OUT = ROOT / "results/sec6_rollback/think_tag_rollback"
TAG = "OLMo_instruction_activation"
EDGE = "E4_OLMO_7B_BASE_TO_SFT"
CELL_ID = f"{EDGE}/instruction/activation"
BUDGETS = ("0.0025", "0.005", "0.01", "0.02", "0.05")
RANKINGS = ("G", "M1", "D")
N_RANDOM = 5
V3 = ROOT / "results/sec6_rollback/rankings"
V4 = ROOT / "results/sec6_rollback/rankings_decomposed"
SEL_JSON = OUT / "selection.json"
SEL_NPZ = OUT / "selection.npz"
# ranking -> (score source, order key, arm name in the rollback selection)
RANK_SRC = {"G": ("v3", "order_unmatched_A", "unmatched_A"), "M1": ("v3", "order_mass", "mass"),
            "D": ("v4", "order_D_raw", "D_raw")}


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    with os.fdopen(fd, "w") as s:
        s.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, path)


def load_e6_selection(src: str):
    """kappa* selection for the OLMo instruction activation cell: (doc, scores, selections).

    ``"v3"`` = rank_by_unmatched_mass.py (rankings/), ``"v4"`` = rank_by_mass_decomposition.py (rankings_decomposed/)."""
    root = V3 if src == "v3" else V4
    doc = json.loads((root / "selection" / TAG / "selection.json").read_text())
    return doc, np.load(ROOT / doc["artifacts"]["scores"]["path"]), np.load(ROOT / doc["artifacts"]["selections"]["path"])


def condition_names() -> list[str]:
    """Execution order (most important first): 1% all rankings + random; then dose curves G/M1/D; then random."""
    out = [f"{r}@0.01" for r in RANKINGS] + [f"R{j}@0.01" for j in range(N_RANDOM)]
    out += [f"{r}@{b}" for b in BUDGETS if b != "0.01" for r in RANKINGS]
    out += [f"R{j}@{b}" for b in BUDGETS if b != "0.01" for j in range(N_RANDOM)]
    return out


def load_selection():
    """Return (selection document, {condition: indices}) from the think-tag rollback selection."""
    rec = json.loads(SEL_JSON.read_text())
    z = np.load(SEL_NPZ)
    out = {}
    for cond in rec["conditions"]:
        idx = np.asarray(z[cond], np.int64)
        out[cond] = idx
    return rec, out
