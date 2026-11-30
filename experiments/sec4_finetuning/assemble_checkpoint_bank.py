#!/usr/bin/env python3
"""Assemble <banks>/<label>/items/<k>.npy (768 per-item float32 activation-effect vectors) into act_f32.npy
(atoms x 768, D_mass then D_role), with an assembly summary (identity files, revisions, devices)."""
import json, sys
from pathlib import Path
import numpy as np

banks = Path(sys.argv[1]); label = sys.argv[2]
d = banks / label
files = [d / "items" / f"{k:03d}.npy" for k in range(768)]
missing = [f.name for f in files if not f.exists()]
if missing:
    raise SystemExit(f"{label}: missing {len(missing)} items")
first = np.load(files[0])
A = first.size
out = np.lib.format.open_memmap(d / "act_f32.npy.tmp", mode="w+", dtype=np.float32, shape=(A, 768))
for k, f in enumerate(files):
    v = np.load(f)
    assert v.dtype == np.float32 and v.shape == (A,) and np.all(np.isfinite(v))
    out[:, k] = v
out.flush(); del out
(d / "act_f32.npy.tmp").rename(d / "act_f32.npy")
idents = [json.loads(p.read_text()) for p in sorted(d.glob("identity.*.json"))]
rec = {"label": label, "atoms": A, "items": 768,
       "revisions": sorted({i["revision"] for i in idents}), "devices": sorted({i.get("device", "?") for i in idents}),
       "dtypes": sorted({i["model_dtype_param"] for i in idents}), "identities": idents}
(d / "assembly.json").write_text(json.dumps(rec, indent=1))
print(json.dumps({k: rec[k] for k in ("label", "atoms", "revisions", "devices", "dtypes")}))
