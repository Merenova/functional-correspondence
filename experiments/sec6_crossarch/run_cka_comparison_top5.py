#!/usr/bin/env python3
"""Top-5 image-model comparison at kappa*=0.3: CKA selection, doses, execution.

--select   D_func only.  CKA top-N for every ActDiff case of the four kappa=.3 plans;
           reuses the run_cka_comparison_initial.py bank for sources already scored there; new sources are
           scored with its definition (same features, fp32 screen + fp64 top-64
           recheck per channel group, same certificate).  Writes selection.json.
--seal     doses (B_eval = min(B_case, C_F, C_CKA)); writes dose.json.
--execute  Source + Functional + CKA exact D_test effects, one process, one device.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.sec6_crossarch.run_cka_comparison_initial import (  # noqa: E402
    ITEM_BATCH,
    TOP_K,
    _as_ntc,
    _Capture,
    _site_groups,
    canonical,
    npz_bytes,
    sides,
    write_once,
)

OUT = ROOT / "results/sec6_crossarch/cka_comparison_top5"
SEL = OUT / "selection.json"
BANK = OUT / "cka_bank_new_sources.npz"
DOSE = OUT / "dose.json"
EFFECTS = OUT / "held_out_effects.npz"
EXEC = OUT / "held_out_execution.json"
V3_SELECTION = ROOT / "results/sec6_crossarch/cka_comparison_initial/selection.json"
V3_BANK = ROOT / "results/sec6_crossarch/cka_comparison_initial/cka_bank.npz"
FACTORS = ROOT / "results/sec6_crossarch/amounts_roles/factors.npz"
# Source dose of the weight-group cases, 2^-8. It was selected in an earlier preparation run of the kappa-0.2 cases
# (not distributed): the largest dose of 2^-8, 2^-10, 2^-12 at which, for every weight group of those cases, the exact
# effect on the D_adj images divided by the dose matched the first-order effect (relative error <= 0.10, cosine
# >= 0.99; the same test as the weight-dose calibration in functional_correspondence/experiments/image_models.py).
# At 2^-8 the three groups had relative errors 0.004-0.009 and cosines above 0.9999.
WEIGHT_SOURCE_DOSE = 2.0**-8
PLAN_KEYS = (("weight", "base_to_derivative"), ("weight", "derivative_to_base"), ("activation", "base_to_derivative"), ("activation", "derivative_to_base"))
WEIGHT = "UNAVAILABLE_NO_REGISTERED_WEIGHTDIFF_CKA_REPRESENTATION"
GROUP_BYTES = 5.0e8


def cases() -> list[dict]:
    out = []
    for level, direction in PLAN_KEYS:
        plan = json.loads((OUT / "plans" / f"{level}_{direction}.plan.json").read_text())
        if plan["selected_kappa"] != 0.3:
            raise ValueError("V6_PLAN_KAPPA")
        for c in plan["cases"]:
            out.append({"case_index": len(out), "level": level, "direction": direction,
                        "source_atom_id": c["source_atom_id"], "outgoing_flow": c["outgoing_flow"],
                        "functional_support_atom_ids": list(c["functional_support_atom_ids"]),
                        "local_min_tv_support_atom_ids": list(c["pairwise_support_atom_ids"]), "plan_case_status": c["status"]})
    return out


# ------------------------------------------------------------------ CKA for new sources


def score_new_sources(direction: str, source_ids: list[str], target_ids: tuple[str, ...], candidate: np.ndarray) -> dict:
    import timm
    import torch

    from functional_correspondence.experiments.image_models import D1A_ENDPOINTS, _d1a_v2_image_tensor, _d1a_v2_manifest, _load_d1a_endpoint
    from experiments.sec6_crossarch.run_cka_comparison_initial import d_func_axis

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    item_ids = d_func_axis()
    source_side, target_side = sides(direction)
    _m, image_root, _c = _d1a_v2_manifest(ROOT)
    device = torch.device("cuda")
    images = {s: _d1a_v2_image_tensor(image_root, item_ids, s) for s in (source_side, target_side)}
    models = {s: _load_d1a_endpoint(timm, D1A_ENDPOINTS[s]).to(dtype=torch.float32, device=device).eval() for s in (source_side, target_side)}

    def capture(side, site, channels):
        out = None
        idx = torch.as_tensor(channels, device=device)
        with torch.no_grad(), _Capture(models[side], (site,)) as cap:  # noqa: F821
            for start in range(0, len(item_ids), ITEM_BATCH):
                models[side](images[side][start : start + ITEM_BATCH].to(device))  # noqa: F821
                batch = _as_ntc(cap[site]).detach().float().index_select(2, idx)
                if out is None:
                    out = torch.empty((len(item_ids), *batch.shape[1:]), dtype=torch.float32, device=device)
                out[start : start + batch.shape[0]] = batch
                cap.clear()
        return out

    feats64 = []
    for atom in source_ids:
        (site, entries), = _site_groups([atom]).items()
        feats64.append(capture(source_side, site, [entries[0][1]])[:, :, 0].double().cpu().numpy())
    for atom, f in zip(source_ids, feats64):
        if np.all(f.max(0) == f.min(0)):
            raise ValueError(f"UNAVAILABLE_CKA_ZERO_VARIANCE_SOURCE:{atom}")
    n = len(item_ids)
    xc = [torch.as_tensor(f - f.mean(0, keepdims=True), dtype=torch.float32, device=device) for f in feats64]
    # source Gram (n x n) form when features exceed observations
    kx = [x @ x.T if x.shape[1] > n else None for x in xc]
    xc64 = [torch.as_tensor(f - f.mean(0, keepdims=True), dtype=torch.float64, device=device) for f in feats64]
    kx64 = [x @ x.T if x.shape[1] > n else None for x in xc64]
    xnorm = []
    for f in feats64:
        c = f - f.mean(0)
        xnorm.append(float(np.linalg.norm(c.T @ c if c.shape[1] <= c.shape[0] else c @ c.T, ord="fro")))
    S = len(source_ids)
    screen = np.full((S, len(target_ids)), np.nan)
    zero_var = np.zeros(len(target_ids), dtype=bool)
    ex_ids = [[] for _ in range(S)]
    ex_vals = [[] for _ in range(S)]
    kplus1 = np.zeros(S)
    from experiments.sec6_crossarch.run_cka_comparison_initial import _gram_fro

    groups = _site_groups(target_ids)
    for gi, (site, entries) in enumerate(sorted(groups.items())):
        ts = time.time()
        # probe token count
        probe = capture(target_side, site, [entries[0][1]])
        t = probe.shape[1]
        del probe
        per = max(1, int(GROUP_BYTES // (4 * n * t)))
        for g0 in range(0, len(entries), per):
            grp = entries[g0 : g0 + per]
            atom_index = np.asarray([i for i, _ in grp])
            y = capture(target_side, site, [ch for _, ch in grp])  # [n,t,c]
            const = (y.amax(0) == y.amin(0)).all(0).cpu().numpy()
            yc = y - y.mean(0, keepdim=True)
            ynorm = _gram_fro(torch, yc)
            c = yc.shape[2]
            flat = yc.reshape(n, t * c)
            for s in range(S):
                if kx[s] is not None:
                    z = kx[s] @ flat
                    num = (z * flat).reshape(n, t, c).double().sum((0, 1))
                    del z
                else:
                    cross = (xc[s].T @ flat).reshape(xc[s].shape[1], t, c)
                    num = (cross.double() ** 2).sum((0, 1))
                    del cross
                sc = (num / (xnorm[s] * ynorm)).cpu().numpy()
                sc[const] = np.nan
                screen[s, atom_index] = sc
            zero_var[atom_index] = const
            del yc, flat, y
            torch.cuda.empty_cache()
        # per-site float64 recheck of the site top-K per source (as in run_cka_comparison_initial.py), batched on GPU
        site_index = np.asarray([i for i, _ in entries])
        chan_of = {i: ch for i, ch in entries}
        need: dict[int, list[int]] = {}
        for s in range(S):
            local = screen[s, site_index].copy()
            local[~candidate[site_index] | zero_var[site_index]] = -np.inf
            order = np.argsort(-local, kind="stable")
            top = [int(site_index[j]) for j in order[:TOP_K] if np.isfinite(local[j])]
            if len(order) > TOP_K and np.isfinite(local[order[TOP_K]]):
                kplus1[s] = max(kplus1[s], float(local[order[TOP_K]]))
            for gidx in top:
                need.setdefault(gidx, []).append(s)
        union = sorted(need)
        per64 = max(1, int(2.5e8 // (8 * n * t)))
        for u0 in range(0, len(union), per64):
            chunk = union[u0 : u0 + per64]
            y64 = capture(target_side, site, [chan_of[i] for i in chunk]).double()
            yc64 = y64 - y64.mean(0, keepdim=True)
            del y64
            yn64 = _gram_fro(torch, yc64)
            cu = yc64.shape[2]
            flat64 = yc64.reshape(n, t * cu)
            for s in range(S):
                if kx64[s] is not None:
                    num = ((kx64[s] @ flat64) * flat64).reshape(n, t, cu).sum((0, 1))
                else:
                    num = ((xc64[s].T @ flat64) ** 2).reshape(-1, t, cu).sum((0, 1))
                vals = (num / (xnorm[s] * yn64)).cpu().numpy()
                for j, gidx in enumerate(chunk):
                    if s in need[gidx]:
                        if not np.isfinite(vals[j]) or yn64[j].item() == 0.0:
                            raise ValueError("V6_ZERO_VARIANCE_DISAGREEMENT")
                        ex_ids[s].append(int(gidx))
                        ex_vals[s].append(float(vals[j]))
            del yc64, flat64
            torch.cuda.empty_cache()
        print(f"[v6 select] {direction} site {gi + 1}/{len(groups)} {site} T={t} {time.time() - ts:.1f}s", flush=True)
    del models
    torch.cuda.empty_cache()
    return {"screen": screen, "zero_var": zero_var, "ex_ids": ex_ids, "ex_vals": ex_vals, "kplus1": kplus1}


def _choose(n_sel, ids, vals, screen_row, kplus1, target_ids):
    ids = np.asarray(ids, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float64)
    disc = float(np.max(np.abs(vals - screen_row[ids])))
    order = sorted(range(len(ids)), key=lambda k: (-vals[k], target_ids[ids[k]].encode()))
    chosen = order[:n_sel]
    margin = float(vals[chosen[-1]]) - (kplus1 + 10.0 * disc)
    return chosen, order, ids, vals, disc, margin


def select() -> int:
    cs = cases()
    with np.load(FACTORS, allow_pickle=False) as z:
        inv = {s: (tuple(str(a) for a in z[f"{s}_activation_atom_ids"].tolist()), np.asarray(z[f"{s}_activation_amounts"], dtype=np.float64)) for s in ("base", "derivative")}
    v3r = json.loads(V3_SELECTION.read_text())
    v3_by_source = {(c["direction"], c["source_atom_id"]): c for c in v3r["cases"] if c["level"] == "activation"}
    bank3 = np.load(V3_BANK, allow_pickle=False)
    bank_new: dict[str, np.ndarray] = {}
    rows = []
    for direction in ("base_to_derivative", "derivative_to_base"):
        _ss, ts = sides(direction)
        target_ids, amounts = inv[ts]
        candidate = amounts > 0.0
        dcases = [c for c in cs if c["level"] == "activation" and c["direction"] == direction]
        tag = "b2d" if direction == "base_to_derivative" else "d2b"
        v3_sources = list(bank3[f"{tag}_source_atom_ids"].tolist())
        new = [c["source_atom_id"] for c in dcases if c["source_atom_id"] not in v3_sources]
        scored = score_new_sources(direction, new, target_ids, candidate) if new else None
        if scored is not None:
            bank_new[f"{tag}_source_atom_ids"] = np.asarray(new)
            bank_new[f"{tag}_target_atom_ids"] = np.asarray(target_ids)
            bank_new[f"{tag}_screen_float32_scores"] = scored["screen"]
            bank_new[f"{tag}_target_zero_variance"] = scored["zero_var"]
            bank_new[f"{tag}_kplus1_bound"] = scored["kplus1"]
            for s in range(len(new)):
                bank_new[f"{tag}_exact64_src{s}_target_index"] = np.asarray(scored["ex_ids"][s], dtype=np.int64)
                bank_new[f"{tag}_exact64_src{s}_score"] = np.asarray(scored["ex_vals"][s])
        if tuple(bank3[f"{tag}_target_atom_ids"].tolist()) != target_ids:
            raise ValueError("V6_V3_BANK_AXIS")
        for c in dcases:
            n_sel = len(c["functional_support_atom_ids"])
            if c["source_atom_id"] in v3_sources:
                s = v3_sources.index(c["source_atom_id"])
                screen_row = bank3[f"{tag}_screen_float32_scores"][s]
                ids, vals = bank3[f"{tag}_exact64_src{s}_target_index"], bank3[f"{tag}_exact64_src{s}_score"]
                kp1 = v3_by_source[(direction, c["source_atom_id"])]["screening"]["max_site_kplus1_float32_score"]
                zv = bank3[f"{tag}_target_zero_variance"]
                origin = "REUSED_V3_BANK"
            else:
                s = new.index(c["source_atom_id"])
                screen_row = scored["screen"][s]
                ids, vals, kp1, zv = scored["ex_ids"][s], scored["ex_vals"][s], float(scored["kplus1"][s]), scored["zero_var"]
                origin = "NEW_V6_SAME_DEFINITION"
            chosen, order, ids, vals, disc, margin = _choose(n_sel, ids, vals, screen_row, kp1, target_ids)
            cka_ids = [target_ids[ids[k]] for k in chosen]
            elig = candidate & ~zv
            fscore = []
            for tid in c["functional_support_atom_ids"]:
                ti = target_ids.index(tid)
                fscore.append({"atom_id": tid, "cka_float32_screen": None if np.isnan(screen_row[ti]) else float(screen_row[ti]),
                               "screen_rank_1based": int(np.sum(np.nan_to_num(screen_row[elig], nan=-1) > screen_row[ti]) + 1)})
            rows.append({**c, "N": n_sel, "state": "SELECTED" if margin > 0 else "INVALID_CKA_SCREENING_NOT_CERTIFIED",
                         "cka_origin": origin, "cka_support_atom_ids": cka_ids, "cka_support_scores_float64": [float(vals[k]) for k in chosen],
                         "overlap_atom_ids": sorted(set(cka_ids) & set(c["functional_support_atom_ids"])),
                         "functional_support_cka": fscore,
                         "screening": {"rechecked_candidates": int(len(ids)), "max_abs_float32_minus_float64": disc, "max_group_kplus1_float32_score": kp1, "certificate_margin": margin},
                         "candidate_universe_size": int(np.count_nonzero(elig))})
    for c in cs:
        if c["level"] == "weight":
            rows.append({**c, "N": len(c["functional_support_atom_ids"]), "state": WEIGHT, "cka_support_atom_ids": None})
    rows.sort(key=lambda r: r["case_index"])
    bb = npz_bytes(bank_new)
    write_once(BANK, bb)
    # exemplar (same rule as run_cka_comparison_initial.py: max Functional support size, ties by case ID) fixed here,
    # before any outcome
    ex = sorted(rows, key=lambda r: (-r["N"], r["case_index"]))[0]
    selection = {"schema": "d1a-kstar03-selection/v6",
                 "kappa": 0.3,
                 "new_source_cka_bank": {"path": str(BANK.relative_to(ROOT))},
                 "exemplar": {"rule": "max Functional 95%-flow support cardinality among all v6 cases, ties by case ID", "case_index": ex["case_index"], "level": ex["level"], "N": ex["N"]},
                 "cases": rows}
    write_once(SEL, canonical(selection))
    print(json.dumps({"state": "SELECTED", "exemplar": selection["exemplar"]}))
    return 0


# ------------------------------------------------------------------ doses


def seal() -> int:
    sel = json.loads(SEL.read_text())
    weight_dose = WEIGHT_SOURCE_DOSE
    with np.load(FACTORS, allow_pickle=False) as z:
        mass = {(s, lv): dict(zip((str(a) for a in z[f"{s}_{lv}_atom_ids"].tolist()), np.asarray(z[f"{s}_{lv}_amounts"], dtype=np.float64)))
                for s in ("base", "derivative") for lv in ("weight", "activation")}
    rows = []
    for c in sel["cases"]:
        _ss, ts = sides(c["direction"])
        delta = weight_dose if c["level"] == "weight" else 1.0
        b_case = delta * float(c["outgoing_flow"])
        arms = {"functional": c["functional_support_atom_ids"]}
        if c["state"] == "SELECTED":
            arms["cka"] = c["cka_support_atom_ids"]
        cap = {a: float(np.sum([mass[(ts, c["level"])][x] for x in sup])) for a, sup in arms.items()}
        terms = [("B_case", b_case)] + [("C_F" if a == "functional" else "C_CKA", cap[a]) for a in arms]
        binding, b_eval = min(terms, key=lambda kv: kv[1])
        arm_rows = {}
        for a, sup in arms.items():
            d = min(b_eval / cap[a], 1.0)
            arm_rows[a] = {"support_atom_ids": sup, "M_1": [float(mass[(ts, c["level"])][x]) for x in sup], "C": cap[a], "dose": d, "state": "READY_FOR_EXACT_D_TEST"}
        if c["level"] == "weight":
            arm_rows["cka"] = {"state": WEIGHT}
        elif c["state"] != "SELECTED":
            arm_rows["cka"] = {"state": c["state"]}
        rows.append({"case_index": c["case_index"], "level": c["level"], "direction": c["direction"], "source_atom_id": c["source_atom_id"],
                     "source_dose": delta, "outgoing_flow": c["outgoing_flow"], "B_case": b_case, "B_eval": b_eval, "B_eval_binding": binding, "arms": arm_rows})
    doc = {"schema": "d1a-kstar03-doses/v6", "rule": "R13", "kappa": 0.3,
           "weight_source_dose": weight_dose, "cases": rows}
    write_once(DOSE, canonical(doc))
    print(json.dumps({"state": "DOSES_WRITTEN", "path": str(DOSE)}))
    return 0


def execute() -> int:
    import torch

    from experiments.sec6_crossarch.remove_image_units_exactly import _TwoStageRuntime

    dose = json.loads(DOSE.read_text())
    rt = _TwoStageRuntime(ROOT)
    exact = rt.materialize_test_runtime().exact_effect
    _t, _s, _i, man = rt._ensure_models()
    items, _ = rt._split_rows(man[0], "D_test")
    items = tuple(str(i) for i in items)
    vec: dict[str, np.ndarray] = {"item_ids": np.asarray(items)}
    rows = []
    for c in dose["cases"]:
        ss, ts = sides(c["direction"])
        k = f"case{c['case_index']:02d}"
        vec[f"{k}_source"] = np.asarray(exact(ss, c["level"], (c["source_atom_id"],), np.asarray((c["source_dose"],))), dtype=np.float64).reshape(-1)
        for arm, a in c["arms"].items():
            if a["state"] != "READY_FOR_EXACT_D_TEST":
                rows.append({"case_index": c["case_index"], "arm": arm, "state": a["state"], "vector": None})
                continue
            doses = np.full(len(a["support_atom_ids"]), a["dose"], dtype=np.float64)
            vec[f"{k}_{arm}"] = np.asarray(exact(ts, c["level"], tuple(a["support_atom_ids"]), doses), dtype=np.float64).reshape(-1)
            rows.append({"case_index": c["case_index"], "arm": arm, "state": "EXECUTED", "vector": f"{k}_{arm}"})
        print(f"[v6 exec] case {c['case_index']} done", flush=True)
    buf = io.BytesIO()
    np.savez_compressed(buf, **vec)
    write_once(EFFECTS, buf.getvalue())
    doc = {"schema": "d1a-kstar03-execution/v6", "device": str(rt._device), "torch_cuda_visible": torch.cuda.is_available(),
           "runtime": "_TwoStageRuntime.materialize_test_runtime().exact_effect (float32)", "same_device_same_process": True,
           "effects": {"path": str(EFFECTS.relative_to(ROOT))}, "rows": rows}
    write_once(EXEC, canonical(doc))
    print(json.dumps({"state": "EXECUTED", "device": doc["device"]}))
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    for m in ("select", "seal", "execute"):
        g.add_argument(f"--{m}", action="store_true")
    a = p.parse_args()
    raise SystemExit(select() if a.select else seal() if a.seal else execute())
