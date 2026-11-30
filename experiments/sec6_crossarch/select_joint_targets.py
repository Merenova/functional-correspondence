#!/usr/bin/env python3
# ruff: noqa: E402, E501
"""Joint-capacity test, selection (fit side only): per packet the joint source prescription and the target-arm prescriptions
(coupling, greedy, nn, cka, random x20, nn1), removed/clipped mass and over-claim statistics.
Writes results/sec6_crossarch/joint_capacity/selection.json before any held-out run.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.sec6_crossarch.load_joint_capacity_inputs import (DIRS, KAPPA, N_RANDOM, NEAREST, OUT, ROOT, SEED, SEL, TAG,
                                                                   WORK, canonical, coupling, factors, fsum, sides, write_once)

ARMS = ("coupling", "greedy", "role_only", "role_amount", "nn_v10", "cka", "nn1")


def main() -> int:
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else SEL  # a scratch path for dry runs
    t0 = time.time()
    if out.exists():
        raise SystemExit("selection exists")
    F = factors()
    pk = json.loads((WORK / "packets.json").read_text())
    packets, jobs, dirs_out = [], {}, {}
    for di, direction in enumerate(DIRS):
        tag = TAG[direction]
        ss, ts = sides(direction)
        sids, tids = F[ss]["ids"], F[ts]["ids"]
        M0, M1 = F[ss]["mass"], F[ts]["mass"]
        fitp = WORK / f"fit_{tag}.npz"
        z = np.load(fitp, allow_pickle=False)
        pool, Bp, Nr, offs, nnt, nntv = z["pool"], z["B_pool"], z["N_r"], z["nn_offsets"], z["nn_targets"], z["nn_tv"]
        nn1 = z["nn1"]
        gr, gc, gv = z["greedy_rows"], z["greedy_cols"], z["greedy_vals"]
        prow, pcol, pval, _shape = coupling(direction)
        ckap = WORK / f"cka_{tag}.npz"
        cka = None
        if ckap.is_file():
            cz = np.load(ckap, allow_pickle=False)
            cka = {int(p): cz["top_targets"][cz["top_offsets"][j]:cz["top_offsets"][j + 1]] for j, p in enumerate(cz["pool_positions"])}
            cka_meta = {"path": str(ckap.relative_to(ROOT)), "zero_var_sources": int(cz["zero_var_source"].sum()),
                        "min_boundary_gap": float(cz["boundary_gap"].min())}
        else:
            cka_meta = {"state": "UNAVAILABLE_CKA_NOT_SCORED"}
        elig = np.flatnonzero(F[ts]["defined"] & (M1 > 0))
        mo = sorted(elig.tolist(), key=lambda i: (M1[i], tids[i].encode()))
        mrank = {i: r for r, i in enumerate(mo)}

        def to_doses(alloc: dict):
            doses, rem, al, clip = [], [], [], []
            for s in sorted(alloc, key=lambda s: tids[s].encode()):
                a = alloc[s]
                if not a > 0:
                    continue
                d = min(1.0, a / M1[s])
                doses.append([tids[s], d])
                rem.append(d * M1[s]); al.append(a); clip.append(max(a - M1[s], 0.0))
            return doses, {"allocated": fsum(al), "removed": fsum(rem), "clipped": fsum(clip), "n_targets": len(doses)}

        def near_random(alloc_c: dict, rng):
            excluded = set(alloc_c)
            out = {}
            for s in sorted(alloc_c, key=lambda s: tids[s].encode()):
                r0 = mrank[s]
                cand, lo, hi = [], r0 - 1, r0 + 1
                while len(cand) < NEAREST + 2 and (lo >= 0 or hi < len(mo)):
                    for q in (lo, hi):
                        if 0 <= q < len(mo) and mo[q] not in excluded:
                            cand.append(mo[q])
                    lo -= 1; hi += 1
                # include everything at the boundary distance to break ties by ID bytes
                dmax = sorted(abs(mrank[c] - r0) for c in cand)[min(NEAREST, len(cand)) - 1]
                while lo >= 0 and abs(lo - r0) <= dmax:
                    if mo[lo] not in excluded: cand.append(mo[lo])
                    lo -= 1
                while hi < len(mo) and abs(hi - r0) <= dmax:
                    if mo[hi] not in excluded: cand.append(mo[hi])
                    hi += 1
                cand = sorted(set(cand), key=lambda c: (abs(mrank[c] - r0), tids[c].encode()))[:NEAREST]
                cand = sorted(cand, key=lambda c: tids[c].encode())
                j = cand[int(rng.integers(len(cand)))]
                excluded.add(j)
                out[j] = alloc_c[s]
            return out

        def add_job(kind, doses, tier, name):
            # Identical prescriptions share one job, named after the first packet/arm that needs it.
            content = canonical(doses)
            j = jobs.get((tag, kind, content))
            k = name if j is None else j["key"]
            if j is None or j["tier"] > tier:
                jobs[(tag, kind, content)] = {"direction": direction, "tag": tag, "side": ss if kind == "source" else ts, "kind": kind, "key": k,
                                              "doses": doses, "tier": tier}
            return k

        for si, (pset, arr) in enumerate((("competition", z["comp_packets"]), ("uncompeted", z["unc_packets"]))):
            primary = pset == "competition"
            for pi, P in enumerate(arr.tolist()):
                rr = pool[P]
                B = Bp[P]
                Btot = fsum(B)
                src_d = sorted([[sids[r], min(1.0, float(b / M0[r]))] for r, b in zip(rr, B)], key=lambda x: x[0].encode())
                assert all(b / M0[r] <= 1 + 1e-9 for r, b in zip(rr, B))
                arms, meta = {}, {}
                m = np.isin(prow, rr)
                agg = np.bincount(pcol[m], weights=pval[m], minlength=len(tids))
                alloc_c = {int(s): float(agg[s]) for s in np.flatnonzero(agg > 0)}
                assert abs(fsum(list(alloc_c.values())) - Btot) < 1e-12
                arms["coupling"], meta["coupling"] = to_doses(alloc_c)
                mg = np.isin(gr, rr)
                ga = np.bincount(gc[mg], weights=gv[mg], minlength=len(tids))
                arms["greedy"], meta["greedy"] = to_doses({int(s): float(ga[s]) for s in np.flatnonzero(ga > 0)})
                meta["greedy"]["packet_total_over_B_total"] = meta["greedy"]["allocated"] / Btot
                for arm in ("role_only", "role_amount", "nn_v10", "cka", "nn1"):
                    if arm == "cka" and cka is None:
                        continue
                    al, claims, unalloc = {}, {}, 0.0
                    for p, b in zip(P, B):
                        if arm == "role_amount":
                            tg = nnt[offs[p]:offs[p + 1]]
                            kk = nntv[offs[p]:offs[p + 1]]
                            ok_ = kk < KAPPA
                            if not ok_.any():
                                unalloc += b
                                continue
                            w = KAPPA - kk[ok_]
                            for s, a_ in zip(tg[ok_].tolist(), (b * w / w.sum()).tolist()):
                                al[s] = al.get(s, 0.0) + a_
                                claims[s] = claims.get(s, 0) + 1
                            continue
                        if arm == "nn1":
                            tg = np.asarray([nn1[p]])
                        elif arm in ("nn_v10", "role_only"):
                            tg = nnt[offs[p]:offs[p + 1]]
                        else:
                            tg = cka[p]
                        if arm == "role_only":
                            b = Btot / len(P)
                        C = M1[tg].sum()
                        for s in tg.tolist():
                            al[s] = al.get(s, 0.0) + b * M1[s] / C
                            claims[s] = claims.get(s, 0) + 1
                    arms[arm], meta[arm] = to_doses(al)
                    meta[arm]["unallocatable"] = unalloc
                    meta[arm]["n_targets_over_capacity"] = int(sum(al[s] > M1[s] for s in al))
                    meta[arm]["allocated"] += unalloc
                    meta[arm]["clipped"] += unalloc
                    meta[arm]["overclaim_rate"] = meta[arm]["clipped"] / meta[arm]["allocated"]
                    meta[arm]["frac_targets_multiclaimed"] = sum(v > 1 for v in claims.values()) / len(claims)
                    meta[arm]["frac_mass_on_multiclaimed"] = fsum([al[s] for s in claims if claims[s] > 1]) / meta[arm]["allocated"]
                rd = []
                for d in range(N_RANDOM):
                    rng = np.random.default_rng([SEED, di, si, pi, d])
                    dd, mm = to_doses(near_random(alloc_c, rng))
                    rd.append((dd, mm))
                tb = 0 if primary else 2
                name = f"{pset}-p{pi:02d}"
                keys = {"source": add_job("source", src_d, tb, f"{name}-source")}
                for arm in ARMS:
                    keys[arm] = add_job("target", arms[arm], tb, f"{name}-{arm}") if arm in arms else None
                keys["random"] = [add_job("target", dd, tb + 1, f"{name}-random{d:02d}") for d, (dd, _) in enumerate(rd)]
                meta["random"] = {f: float(np.median([mm[f] for _, mm in rd])) for f in ("allocated", "removed", "clipped", "n_targets")}
                packets.append({"packet_id": f"{tag}/{pset}/p{pi:02d}", "direction": direction, "packet_set": pset, "primary": primary,
                                "sources": [sids[r] for r in rr], "B_total": Btot, "N_r": [int(Nr[p]) for p in P], "arms": meta, "keys": keys})
        dirs_out[direction] = {"fit": pk["directions"][direction]["fit"], "cka": cka_meta, "kappa": KAPPA}
        print(direction, {a: round(float(np.mean([p["arms"][a]["overclaim_rate"] for p in packets if p["direction"] == direction and p["primary"]])), 4)
                          for a in ("role_only", "role_amount", "nn_v10", "cka", "nn1") if a in packets[-1]["arms"]}, flush=True)
    jl = sorted(jobs.values(), key=lambda j: (j["tier"], j["tag"], j["kind"] != "source", j["key"]))
    doc = {"schema": "x19-d1a-joint-capacity-selection/v1", "directions": dirs_out,
           "packets": packets, "jobs": jl, "n_jobs": len(jl), "runtime_s": time.time() - t0}
    write_once(out, canonical(doc))
    print(json.dumps({"n_packets": len(packets), "n_jobs": len(jl)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
