#!/usr/bin/env python3
"""SFT checkpoint trajectory parity check: re-run items on the pinned final SFT revision vs the canonical unified SFT Instruction bank."""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
name = sys.argv[1]
out = Path(sys.argv[2])
AX = ROOT / "results/method/effect_bank_axes/E4_OLMO_7B_BASE_TO_SFT__sft__instruction.npz"
sys.path.insert(0, str(ROOT))
from experiments.sec4_finetuning.build_trajectory_edges import bank_path
eff = np.load(bank_path("Final_canon"), mmap_mode="r")
with np.load(AX, allow_pickle=False) as ax:
    canon_ids = [str(v) for v in ax["activation_atom_ids"].tolist()]
ids = json.loads((out / name / "activation_atom_ids.json").read_text())
assert ids == canon_ids, "atom id order mismatch"
rows = []
for f in sorted((out / name / "items").glob("[0-9]*.npy")):
    k = int(f.stem)
    v = np.load(f).astype(np.float64)
    c = np.asarray(eff[:, k], np.float64)
    d = np.abs(v - c)
    def roles(x):
        return np.concatenate([np.clip(x, 0, None), np.clip(-x, 0, None)])
    rows.append({"k": k, "split": "D_mass" if k < 256 else "D_role", "bitwise_equal": bool(np.array_equal(v, c)),
                 "n_differ": int((v != c).sum()), "max_abs": float(d.max()), "rel_L1": float(d.sum() / np.abs(c).sum()),
                 "canon_L1": float(np.abs(c).sum()), "max_rel_elem": float((d / np.maximum(np.abs(c), 1e-30)).max())})
print(json.dumps(rows, indent=1))
