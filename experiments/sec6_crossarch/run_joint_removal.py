#!/usr/bin/env python3
# ruff: noqa: E402, E501
"""Joint-capacity test, execution: exact D_test effects for every selected job (tier order; resumable; one process, one device, float32)."""

from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.sec6_crossarch.load_joint_capacity_inputs import OUT, ROOT, SEL, canonical

V9 = ROOT / "results/sec6_crossarch/target_set_comparison"


def main() -> int:
    import torch

    from experiments.sec6_crossarch.remove_image_units_exactly import _TwoStageRuntime

    assert os.environ.get("MC_MODEL_DTYPE") == "float32"
    rec = json.loads(SEL.read_text())
    t0 = time.time()
    rt = _TwoStageRuntime(ROOT)
    exact = rt.materialize_test_runtime().exact_effect
    _t, _s, _i, man = rt._ensure_models()
    items, _ = rt._split_rows(man[0], "D_test")
    items = tuple(str(i) for i in items)
    # runtime parity with compare_target_sets.py: recompute one fixed source vector
    d9 = {c["case_id"]: c for c in json.loads((V9 / "dose.json").read_text())["cases"]}["b2d_00"]
    z9 = np.load(V9 / "held_out_effects.npz", allow_pickle=False)
    pv = np.asarray(exact("base", "activation", (d9["source_atom_id"],), np.asarray((d9["source_dose_matched"],))), np.float64).reshape(-1)
    parity = {"v9_b2d_00_source_matched_bit_identical": bool(np.array_equal(pv, z9["b2d_00_source_matched"])),
              "max_abs_dev": float(np.max(np.abs(pv - z9["b2d_00_source_matched"])))}
    print("[x19 exec] parity", parity, flush=True)
    done = 0
    rev = os.environ.get("X19_REVERSE") == "1"  # second worker (execution-only): same jobs, reverse order
    for n, j in (reversed(list(enumerate(rec["jobs"]))) if rev else enumerate(rec["jobs"])):
        p = OUT / "outcomes" / j["tag"] / j["kind"] / f"{j['key']}.npz"
        if p.is_file():
            continue
        ids = tuple(x for x, _ in j["doses"])
        ds = np.asarray([d for _, d in j["doses"]], np.float64)
        v = np.asarray(exact(j["side"], "activation", ids, ds), np.float64).reshape(-1)
        assert v.shape == (len(items),) and np.all(np.isfinite(v))
        b = {"key": j["key"], "side": j["side"], "kind": j["kind"], "n_atoms": len(ids), "model_dtype": "float32",
             "worker": "reverse" if rev else "forward", "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "parity": "BIT_IDENTICAL_V9" if parity["v9_b2d_00_source_matched_bit_identical"] else "NOT_BIT_IDENTICAL"}
        buf = io.BytesIO()
        np.savez(buf, effect=v, run_json=np.asarray(json.dumps(b, sort_keys=True)))
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp.npz")
        tmp.write_bytes(buf.getvalue())
        tmp.rename(p)
        done += 1
        if done % 50 == 0:
            print(f"[x19 exec] {n + 1}/{len(rec['jobs'])} tier={j['tier']} {time.time() - t0:.0f}s", flush=True)
    (OUT / ("execution_reverse.json" if rev else "execution.json")).write_text(canonical({"schema": "x19-d1a-joint-capacity-execution/v1", "device": str(rt._device),
                                                   "cuda": torch.cuda.is_available(), "parity": parity, "n_jobs": len(rec["jobs"]),
                                                   "executed_this_run": done, "seconds": time.time() - t0}).decode())
    print("[x19 exec] DONE", time.time() - t0, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
