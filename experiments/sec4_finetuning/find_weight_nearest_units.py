#!/usr/bin/env python3
"""Weight-cosine nearest SFT unit for the mass-sampled Base units of measure_same_location_roles.py (Section 4.2,
Appendix E.1). CPU; reads the endpoint checkpoints (safetensors) from the Hugging Face cache.

Weight vector of a unit (float64 from the bf16 checkpoint tensors):
  MLP channel j, layer l : concat(gate_proj.W[j,:], up_proj.W[j,:], down_proj.W[:,j])            (3*d_model)
  attention head h, layer l : concat(q_proj.W[h*dh:(h+1)*dh,:], k_proj.W[g*dh:(g+1)*dh,:],
                                     v_proj.W[g*dh:(g+1)*dh,:], o_proj.W[:,h*dh:(h+1)*dh].T)       (4*dh*d_model)
  with g = h // (n_heads / n_kv_heads)  (HF repeat_kv convention; OLMo-3 7B has no GQA, Llama-3.1 8B has 4 q-heads
  per kv-head, so the k/v blocks are shared within a group).  Norm weights (RMSNorm, OLMo-3 q_norm/k_norm) excluded.
B_W(same layer)  = argmax_v cos(w_u^Base, w_v^SFT) over SFT units of the same kind in the same layer.
B_W(cross layer) = argmax over SFT units of the same kind in all layers.
All cosines are exact float64 (no screening).  Ties -> lowest row index.

Usage: find_weight_nearest_units.py search <PAIR> | validate <PAIR> [--n 6] | eval <PAIR> <lens>
Writes results/sec4_finetuning/same_location_roles/weight_nearest/<PAIR>__weights.parquet (search),
<PAIR>__validation.json (validate), <PAIR>__<lens>__eval.{parquet,json} (eval).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.sec4_finetuning import measure_same_location_roles as W  # noqa: E402

MODELS = {"E4_OLMO_7B_BASE_TO_SFT": {"base": ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f"),
                                     "sft": ("allenai/Olmo-3-7B-Think-SFT", "6ff857587e040d6d523a3d5f3a56e918f5401d66")},
          "E4_TULU_8B_BASE_TO_SFT": {"base": ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
                                     "sft": ("allenai/Llama-3.1-Tulu-3-8B-SFT", "f2a0b46b0cfda21003c6141b1ff837b7e165524d")}}
POP = W.OUT
OUT = W.OUT / "weight_nearest"
LENSES = ("general", "instruction")
TOPK = 5


class Ckpt:
    def __init__(self, repo, rev):
        self.dir = Path(snapshot_download(repo, revision=rev, local_files_only=True))
        self.cfg = json.load(open(self.dir / "config.json"))
        self.map = json.load(open(self.dir / "model.safetensors.index.json"))["weight_map"]
        self.nh = self.cfg["num_attention_heads"]
        self.nkv = self.cfg["num_key_value_heads"]
        self.D = self.cfg["hidden_size"]
        self.dh = self.cfg.get("head_dim") or self.D // self.nh
        self.L = self.cfg["num_hidden_layers"]
        self.I = self.cfg["intermediate_size"]
        self._h = {}

    def get(self, name):
        f = self.map[name]
        if f not in self._h:
            self._h[f] = safe_open(str(self.dir / f), framework="pt", device="cpu")
        return self._h[f].get_tensor(name).to(torch.float64)

    def layer(self, l):
        p = f"model.layers.{l}."
        return {k: self.get(p + n) for k, n in (("gate", "mlp.gate_proj.weight"), ("up", "mlp.up_proj.weight"),
                                                  ("down", "mlp.down_proj.weight"), ("q", "self_attn.q_proj.weight"),
                                                  ("k", "self_attn.k_proj.weight"), ("v", "self_attn.v_proj.weight"),
                                                  ("o", "self_attn.o_proj.weight"))}

    def mlp_mat(self, T, rows=None):
        r = slice(None) if rows is None else torch.as_tensor(rows)
        return torch.cat([T["gate"][r], T["up"][r], T["down"].T[r]], 1)          # (n, 3D)

    def head_blocks(self, T, h):
        dh, g = self.dh, h // (self.nh // self.nkv)
        return [T["q"][h * dh:(h + 1) * dh], T["k"][g * dh:(g + 1) * dh], T["v"][g * dh:(g + 1) * dh],
                T["o"][:, h * dh:(h + 1) * dh].T]

    def head_mat(self, T, heads=None):
        heads = range(self.nh) if heads is None else heads
        return torch.stack([torch.cat([b.reshape(-1) for b in self.head_blocks(T, h)]) for h in heads])  # (n, 4*dh*D)


def parse(a):
    _, l, kind, i = a.split("/")
    return int(l), kind, int(i)


def query_units(pair):
    frames = []
    for lens in LENSES:
        df = pd.read_parquet(POP / f"{pair}__{lens}/units.parquet", columns=["unit", "atom_id", "in_mass_sample"])
        frames.append(df[df["in_mass_sample"]][["unit", "atom_id"]])
    q = pd.concat(frames).drop_duplicates("unit").sort_values("unit").reset_index(drop=True)
    p = [parse(a) for a in q["atom_id"]]
    q["layer"] = [x[0] for x in p]
    q["kind"] = [x[1] for x in p]
    q["idx"] = [x[2] for x in p]
    return q


def unit_rows(pair):
    ax = np.load(W.AXES / f"{pair}__base__general.npz")
    ids = ax["activation_atom_ids"]
    return {a: i for i, a in enumerate(ids)}, ids


def norm_rows(M):
    return M / torch.linalg.vector_norm(M, dim=1, keepdim=True)


def do_search(pair):
    t0 = time.time()
    torch.set_num_threads(W.THREADS)
    base, sft = (Ckpt(*MODELS[pair][s]) for s in ("base", "sft"))
    assert base.cfg["num_hidden_layers"] == sft.cfg["num_hidden_layers"] and base.I == sft.I and base.nkv == sft.nkv
    q = query_units(pair)
    rowmap, ids = unit_rows(pair)
    W.log(f"{pair}: {len(q)} query units ({(q.kind=='attention_head').sum()} heads)")
    # ---- Base query vectors (normalized), kept per kind
    Qv = {"mlp_channel": [None] * len(q), "attention_head": [None] * len(q)}
    for l in sorted(q["layer"].unique()):
        T = base.layer(l)
        sub = q[q.layer == l]
        for kind in Qv:
            s = sub[sub.kind == kind]
            if len(s) == 0:
                continue
            M = base.mlp_mat(T, s["idx"].to_numpy()) if kind == "mlp_channel" else base.head_mat(T, s["idx"].tolist())
            M = norm_rows(M)
            for r, i in zip(s.index, range(len(s))):
                Qv[kind][r] = M[i]
        del T
    qi = {k: np.array([r for r in range(len(q)) if q.kind[r] == k]) for k in Qv}
    Qm = {k: torch.stack([Qv[k][r] for r in qi[k]]) for k in Qv if len(qi[k])}
    del Qv
    W.log(f"base vectors built {time.time()-t0:.0f}s")
    n = len(q)
    res = {c: np.full(n, np.nan) for c in ("cosA", "cos_Bsame", "gap_same", "cos_Bx", "gap_x", "rankA_same")}
    Bsame = np.full(n, -1, np.int64)
    Bx = np.full(n, -1, np.int64)
    blocks = {f"cosA_{b}": np.full(n, np.nan) for b in ("gate", "up", "down", "q", "k", "v", "o")}
    # running cross-layer top-k: (values, atom ids)
    run_v = {k: torch.full((len(qi[k]), TOPK), -np.inf, dtype=torch.float64) for k in Qm}
    run_i = {k: np.empty((len(qi[k]), TOPK), dtype=object) for k in Qm}
    same_top = np.empty((n, TOPK), dtype=object)
    for l in range(sft.L):
        T = sft.layer(l)
        for kind, Q in Qm.items():
            if kind == "mlp_channel":
                S = norm_rows(sft.mlp_mat(T))
                names = [f"native/{l}/mlp_channel/{j}" for j in range(sft.I)]
            else:
                S = norm_rows(sft.head_mat(T))
                names = [f"native/{l}/attention_head/{h}" for h in range(sft.nh)]
            C = Q @ S.T                                                   # (nq_kind, n_layer_units) exact float64
            # cross-layer running top-k (stable: earlier layers / lower index win ties)
            v, i = torch.topk(C, TOPK, dim=1)
            allv = torch.cat([run_v[kind], v], 1)
            alli = np.concatenate([run_i[kind], np.array(names, dtype=object)[i.numpy()]], 1)
            o = torch.argsort(-allv, dim=1, stable=True)[:, :TOPK]
            run_v[kind] = torch.gather(allv, 1, o)
            run_i[kind] = np.take_along_axis(alli, o.numpy(), 1)
            # same layer
            loc = np.where(q.layer.to_numpy()[qi[kind]] == l)[0]
            for li in loc:
                r = qi[kind][li]
                c = C[li]
                srt = torch.argsort(-c, stable=True)
                j0 = int(srt[0])
                Bsame[r] = rowmap[names[j0]]
                res["cos_Bsame"][r] = float(c[j0])
                res["gap_same"][r] = float(c[j0] - c[srt[1]])
                ia = int(q.idx[r])
                res["cosA"][r] = float(c[ia])
                res["rankA_same"][r] = int((c > c[ia]).sum())
                same_top[r] = [rowmap[names[int(x)]] for x in srt[:TOPK]]
            del C, S
        # per-block cos for A at this layer (needs Base blocks; reload Base layer)
        loc_all = np.where(q.layer.to_numpy() == l)[0]
        if len(loc_all):
            Tb = base.layer(l)
            for r in loc_all:
                ia = int(q.idx[r])
                if q.kind[r] == "mlp_channel":
                    pairs = {"gate": (Tb["gate"][ia], T["gate"][ia]), "up": (Tb["up"][ia], T["up"][ia]),
                             "down": (Tb["down"][:, ia], T["down"][:, ia])}
                else:
                    bb, ss = base.head_blocks(Tb, ia), sft.head_blocks(T, ia)
                    pairs = {k: (x.reshape(-1), y.reshape(-1)) for k, x, y in zip(("q", "k", "v", "o"), bb, ss)}
                for k, (x, y) in pairs.items():
                    blocks[f"cosA_{k}"][r] = float(x @ y / (torch.linalg.vector_norm(x) * torch.linalg.vector_norm(y)))
            del Tb
        del T
        W.log(f"layer {l} done {time.time()-t0:.0f}s")
    for kind in Qm:
        for li, r in enumerate(qi[kind]):
            Bx[r] = rowmap[run_i[kind][li, 0]]
            res["cos_Bx"][r] = float(run_v[kind][li, 0])
            res["gap_x"][r] = float(run_v[kind][li, 0] - run_v[kind][li, 1])
    out = q.copy()
    out["Bsame"] = Bsame
    out["Bsame_id"] = ids[Bsame]
    out["Bx"] = Bx
    out["Bx_id"] = ids[Bx]
    out["Bx_layer"] = [parse(a)[0] for a in out["Bx_id"]]
    out["same_top5"] = [list(map(int, x)) for x in same_top]
    for k, v in {**res, **blocks}.items():
        out[k] = v
    assert (out["unit"].to_numpy() == np.array([rowmap[a] for a in out["atom_id"]])).all()
    os.makedirs(OUT, exist_ok=True)
    out.to_parquet(OUT / f"{pair}__weights.parquet", index=False)
    W.log(f"{pair} search done {time.time()-t0:.0f}s; Bsame==A {np.mean(out.Bsame==out.unit):.4f} Bx==A {np.mean(out.Bx==out.unit):.4f}")


def do_validate(pair, n=6):
    """Independent brute force: per-unit numpy loops, unnormalized dot/(norms), over all units of the same kind
    in the same layer (and, for heads, over all layers)."""
    rng = np.random.default_rng(W.SEED)
    out = pd.read_parquet(OUT / f"{pair}__weights.parquet")
    base, sft = (Ckpt(*MODELS[pair][s]) for s in ("base", "sft"))
    rowmap, ids = unit_rows(pair)
    pick = list(rng.choice(np.where(out.kind == "mlp_channel")[0], n // 2, replace=False)) + \
        list(rng.choice(np.where(out.kind == "attention_head")[0], n - n // 2, replace=False))
    # include units where Bsame != A, if any
    diff = np.where(out.Bsame != out.unit)[0]
    pick += list(diff[:2])
    rep = []
    for r in pick:
        u = out.iloc[r]
        l, kind, ia = parse(u.atom_id)
        Tb, Ts = base.layer(l), sft.layer(l)
        if kind == "mlp_channel":
            x = torch.cat([Tb["gate"][ia], Tb["up"][ia], Tb["down"][:, ia]]).numpy()
            G, U, Dn = Ts["gate"].numpy(), Ts["up"].numpy(), Ts["down"].numpy()
            cs = np.array([np.dot(x, np.concatenate([G[j], U[j], Dn[:, j]])) /
                           (np.linalg.norm(x) * np.linalg.norm(np.concatenate([G[j], U[j], Dn[:, j]]))) for j in range(sft.I)])
            names = [f"native/{l}/mlp_channel/{j}" for j in range(sft.I)]
        else:
            x = np.concatenate([b.reshape(-1).numpy() for b in base.head_blocks(Tb, ia)])
            cs, names = [], []
            layers = range(sft.L)   # cross-layer brute force for heads
            for ll in layers:
                Tl = Ts if ll == l else sft.layer(ll)
                for h in range(sft.nh):
                    y = np.concatenate([b.reshape(-1).numpy() for b in sft.head_blocks(Tl, h)])
                    cs.append(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)))
                    names.append(f"native/{ll}/attention_head/{h}")
            cs = np.array(cs)
        nm = np.array(names)
        same = np.array([parse(a)[0] == l for a in nm])
        bs = nm[same][int(np.argmax(cs[same]))]
        rec = {"atom_id": u.atom_id, "kind": kind, "Bsame_fast": u.Bsame_id, "Bsame_brute": str(bs),
               "cosBsame_fast": float(u.cos_Bsame), "cosBsame_brute": float(cs[same].max()),
               "cosA_fast": float(u.cosA), "cosA_brute": float(cs[names.index(u.atom_id)])}
        if kind == "attention_head":
            rec.update({"Bx_fast": u.Bx_id, "Bx_brute": str(nm[int(np.argmax(cs))]),
                        "cosBx_fast": float(u.cos_Bx), "cosBx_brute": float(cs.max())})
        rep.append(rec)
        W.log("validate", rec)
    ok = all(r["Bsame_fast"] == r["Bsame_brute"] and abs(r["cosA_fast"] - r["cosA_brute"]) < 1e-9 and
             r.get("Bx_fast", 0) == r.get("Bx_brute", 0) for r in rep)
    json.dump({"all_agree": ok, "units": rep}, open(OUT / f"{pair}__validation.json", "w"), indent=1)
    W.log("validation all agree:", ok)


def do_eval(pair, lens):
    t0 = time.time()
    wt = pd.read_parquet(OUT / f"{pair}__weights.parquet")
    pop = pd.read_parquet(POP / f"{pair}__{lens}/units.parquet")
    pop = pop[pop.in_mass_sample].reset_index(drop=True)
    df = pop[["unit", "atom_id", "mass"] + [f"{s}_{c}" for s in ("AB", "BA") for c in
                                           ("C", "dFH_A", "dFH_C", "dFH_Bcos", "Bcos", "dFF_A", "dFF_C")]].merge(
        wt.drop(columns=["atom_id"]), on="unit", how="left", validate="one_to_one")
    assert df["cosA"].notna().all() and len(df) == len(pop)
    Gb = W.load_npy_checked(W.act_paths(pair, "base", lens)[0])
    Gs = W.load_npy_checked(W.act_paths(pair, "sft", lens)[0])
    A_items, B_items = W.halves(pair)
    q = df["unit"].to_numpy()
    chk = {}
    for s, (F, H) in {"AB": (A_items, B_items), "BA": (B_items, A_items)}.items():
        dA = W.pair_dist(Gb, Gs, q, q, H, "role")
        chk[s] = float(np.nanmax(np.abs(dA - df[f"{s}_dFH_A"].to_numpy())))
        for X in ("Bsame", "Bx"):
            df[f"{s}_dFH_{X}"] = W.pair_dist(Gb, Gs, q, df[X].to_numpy(), H, "role")
        t5 = np.array(df["same_top5"].tolist())
        d5 = W.pair_dist(Gb, Gs, np.repeat(q, TOPK), t5.ravel(), H, "role").reshape(len(q), TOPK)
        df[f"{s}_dFH_same_top5_min"] = np.nanmin(d5, 1)
    df = df.drop(columns=["same_top5"])
    df.to_parquet(OUT / f"{pair}__{lens}__eval.parquet", index=False)
    m = df["mass"].to_numpy()
    st = {"n": int(len(df)), "check_dFH_A_vs_population_maxabs": chk, "n_heads": int((df.kind == "attention_head").sum())}
    for s in ("AB", "BA"):
        H = lambda X: df[f"{s}_dFH_{X}"].to_numpy()
        ss = {"median": {X: float(np.nanmedian(H(X))) for X in ("A", "Bsame", "Bx", "C", "Bcos")},
              "mw_mean": {X: W.mw(H(X), m) for X in ("A", "Bsame", "Bx", "C")},
              "gt_kappa": {X: float(np.nanmean(H(X) > W.KAPPA)) for X in ("A", "Bsame", "Bx", "C")},
              "differs_from_A": {X: float(np.mean(df[X].to_numpy() != q)) for X in ("Bsame", "Bx")},
              "Bx_other_layer": float(np.mean(df["Bx_layer"].to_numpy() != df["layer"].to_numpy())),
              "minus_C": {X: {t: float(np.nanmean(H(X) - H("C") > t)) for t in (0.1, 0.2)} for X in ("A", "Bsame", "Bx", "Bcos")},
              "C_differs_from_A": float(np.mean(df[f"{s}_C"].to_numpy() != q))}
        wc = 1.0 - df["cosA"].to_numpy()
        sp = {}
        for name, mask in (("all", np.ones(len(df), bool)), ("mlp", df.kind.to_numpy() == "mlp_channel"),
                           ("heads", df.kind.to_numpy() == "attention_head")):
            y = H("A")
            ok = mask & np.isfinite(y)
            if ok.sum() > 5:
                sp[name] = {"rho_wchange_vs_dFH_A": float(spearmanr(wc[ok], y[ok]).statistic),
                            "rho_wchange_vs_A_minus_C": float(spearmanr(wc[ok], (y - H("C"))[ok]).statistic),
                            "n": int(ok.sum())}
        ss["spearman"] = sp
        # joint distribution: quintiles of weight change within MLP; heads separately
        jt = []
        for kind in ("mlp_channel", "attention_head"):
            mk = df.kind.to_numpy() == kind
            if mk.sum() < 10:
                continue
            edges = np.quantile(wc[mk], [0, .2, .4, .6, .8, 1])
            b = np.clip(np.searchsorted(edges, wc, side="right") - 1, 0, 4)
            for k in range(5):
                sel = mk & (b == k)
                y = H("A")[sel]
                jt.append({"kind": kind, "quintile": k, "n": int(sel.sum()),
                           "wchange_lo": float(edges[k]), "wchange_hi": float(edges[k + 1]),
                           "med_dFH_A": float(np.nanmedian(y)), "gt_kappa_A": float(np.nanmean(y > W.KAPPA)),
                           "A_minus_C_gt0.1": float(np.nanmean(y - H("C")[sel] > 0.1)),
                           "C_ne_A": float(np.mean(df[f"{s}_C"].to_numpy()[sel] != q[sel]))})
        ss["joint_quintiles"] = jt
        st[s] = ss
    st["weight_change_quantiles"] = {k: {p: float(np.quantile(1 - df.cosA[df.kind == k], p)) for p in (.05, .25, .5, .75, .95)}
                                     for k in ("mlp_channel", "attention_head") if (df.kind == k).any()}
    st["runtime_s"] = time.time() - t0
    json.dump(st, open(OUT / f"{pair}__{lens}__eval.json", "w"), indent=1)
    W.log(f"{pair} {lens} eval done; check {chk}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["search", "validate", "eval"])
    ap.add_argument("pair", choices=sorted(MODELS))
    ap.add_argument("lens", nargs="?", choices=LENSES)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    {"search": lambda: do_search(a.pair), "validate": lambda: do_validate(a.pair, a.n),
     "eval": lambda: do_eval(a.pair, a.lens)}[a.mode]()
