"""Section 6.1 (selective rollback): data for the prose claims, Figure 6 and Table 1.

Writes into data/sec6_rollback/:
  selection.json         per lineage: kappa* (argmin |T(kappa) - 1/2|), unit count N, k = ceil(1% of N), and
                         whether the stored top-k sets equal the top-k by G_s = max(M1_s - sum_r Pi_rs(kappa*), 0)
                         (recomputed from the pinned coupling) and by M1_s.
  recovery.json          OLMo, 128 new Instruction items: gamma^C per ranking with item-bootstrap 95% intervals and
                         the paired G - M1 difference (Figure 6a, prose); Tulu, original items: gamma^C of G and M1.
  targeted_rollback.json OLMo, 128 original Instruction items: opening-tag reduction and General-lens change
                         (Delta_gen) per ranking, random draws, Base (Figure 6b, prose).
  behavior.json          degenerate share (repeated 4-grams > 0.5) in OLMo (Dolci, IFEval) and Tulu (IFEval,
                         GSM8K), GSM8K accuracy and IFEval prompt-level strict accuracy in Tulu.
  rollback_example.json  the Tulu IFEval prompt of Table 1 with SFT / restore-G / restore-M1 generations, cut.

Bootstrap: 10,000 resamples, numpy default_rng(0) over items (default_rng(1) over General items for
Delta_gen), percentile 95% intervals; gamma^C re-applies the median |Delta| split on every resample.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]))
from common import DATA, results_root, write_json  # noqa: E402
from functional_correspondence.rollback_selection import (  # noqa: E402
    budget_count,
    descending_order,
    select_top_k,
    two_dimensional_outcome,
)

OUT = DATA / "sec6_rollback"
CELLS = {"OLMo": "OLMo_instruction_activation", "Tulu": "Tulu_instruction_activation"}
E6 = "results/sec6_rollback/rankings"
X3 = "results/sec6_rollback/rollback_new_items/outcomes/OLMo_instruction_activation/0.01"
X7 = "results/sec6_rollback/think_tag_rollback"
X20 = "results/sec6_rollback/long_generations"
X26 = "results/sec6_rollback/benchmark_generations"
REF_GEN = f"{X7}/generations/natural.generations.jsonl"  # Base / SFT greedy generations (measure_think_tag_rollback)
BUDGET = "0.01"
N_BOOT = 10_000
TURN = ("[/assistant]", "\n[user]\n", "\n[assistant]\n")
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
TABLE_KEY, CUT, MAX_PROMPT_TOKENS, MAX_NEW = "1082", 105, 40, 1024


# ---------------------------------------------------------------- shared metrics
def ci(v) -> list[float]:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [2.5, 97.5])
    return [float(lo), float(hi)]


def gamma_delta(delta: np.ndarray, resid: np.ndarray) -> tuple[float, float]:
    """(gamma^C, delta^A) as two_dimensional_outcome, vectorised for the bootstrap."""
    changed = np.abs(delta) >= np.median(np.abs(delta))
    gc = 1.0 - np.abs(resid[changed]).sum() / np.abs(delta[changed]).sum()
    ag = ~changed
    den = np.abs(delta[ag]).sum()
    da = np.abs(resid[ag] - delta[ag]).sum() / den if ag.any() and den > 0 else np.nan
    return float(gc), float(da)


def rep4(token_ids: list[int]) -> float:
    """Share of repeated 4-grams of token ids; a response is degenerate when this exceeds 0.5."""
    g = [tuple(token_ids[i:i + 4]) for i in range(len(token_ids) - 3)]
    return 0.0 if not g else 1 - len(set(g)) / len(g)


def tag(text: str) -> int:
    return int(text.lstrip().startswith("<think>"))


def resp_of(raw: str) -> str:
    """The response up to the first turn marker."""
    cut = len(raw)
    for t in TURN:
        i = raw.find(t)
        if i >= 0:
            cut = min(cut, i)
    return raw[:cut]


def answer_of(r: str) -> str:
    if "</think>" in r:
        return r.rsplit("</think>", 1)[1]
    if r.lstrip().startswith("<think>"):
        return ""
    return r


def gsm_pred(text: str):
    i = text.rfind("\\boxed{")
    if i >= 0:
        j, depth = i + 7, 1
        while j < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            j += 1
        cand = text[i + 7:j - 1]
    elif "####" in text:
        cand = text.rsplit("####", 1)[1]
    else:
        m = list(re.finditer(r"answer is", text, flags=re.I))
        cand = text[m[-1].end():] if m else text
    nums = NUM.findall(cand) or NUM.findall(text)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def gsm_correct(text: str, gold: str) -> int:
    p = gsm_pred(text)
    return int(p is not None and abs(p - float(gold)) < 1e-6)


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_chunks(d: Path) -> list[dict]:
    rows = [r for f in sorted(d.glob("chunk_*.jsonl")) for r in jsonl(f)]
    rows.sort(key=lambda r: r["index"])
    return rows


# ---------------------------------------------------------------- selection (G and M1 at 1%)
def selection(root: Path) -> dict:
    out = {}
    for lineage, cell in CELLS.items():
        d = root / E6 / "selection" / cell
        sel = json.loads((d / "selection.json").read_text())
        t_by = {float(k): v for k, v in sel["kappa_star_selection"]["T_by_kappa"].items()}
        kstar = min(t_by, key=lambda k: (abs(t_by[k] - 0.5), k))
        with np.load(root / f"results/method/couplings_activation/{cell}/kappa-{kstar:.1f}/pinned_coupling.npz") as z:
            cols = np.asarray(z["columns"], np.int64)
            vals = np.asarray(z["values"], np.float64)
        scores = np.load(d / "scores.npz")
        ids = [str(v) for v in scores["atom_ids"].tolist()]
        n = len(ids)
        mass = np.asarray(scores["target_mass"], np.float64)
        incoming = np.bincount(cols, weights=vals, minlength=n).astype(np.float64)
        unmatched = np.maximum(mass - incoming, 0.0)
        k = budget_count(BUDGET, n)
        every = np.ones(n, bool)
        stored = np.load(d / "selections.npz")
        same = {}
        for arm, s in (("G", unmatched), ("M1", mass)):
            pick = select_top_k(descending_order(s, every, ids), s, k).indices
            key = {"G": "unmatched_A", "M1": "mass"}[arm]
            same[arm] = bool(np.array_equal(pick, stored[f"{BUDGET}__{key}__indices"]))
        out[lineage] = {"kappa_star": kstar, "transported_at_kappa_star": float(vals.sum()),
                        "transported_recorded": t_by[kstar], "n_units": n, "k": k, "budget": float(BUDGET),
                        "stored_top_k_equals_recomputed": same}
    return out


# ---------------------------------------------------------------- gamma^C (OLMo new items; Tulu original items)
def recovery(root: Path) -> dict:
    arms = ("G", "M1", "I", "D_raw", "random_A")
    docs = {a: json.loads((root / X3 / f"{a}.json").read_text()) for a in arms}
    delta = np.array(docs["G"]["Delta"])
    for a, d in docs.items():
        if d["state"] != "COMPLETE" or d["Delta"] != docs["G"]["Delta"] or d["item_ids"] != docs["G"]["item_ids"]:
            raise SystemExit(f"x3 {a}: outcome on a different item axis")
    resid = {a: np.array(d["residual_e"]) for a, d in docs.items()}
    point = {a: two_dimensional_outcome(delta, resid[a]) for a in arms}
    n = delta.size
    idx = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))
    boot = {a: np.empty(N_BOOT) for a in arms}
    for t in range(N_BOOT):
        d = delta[idx[t]]
        for a in arms:
            boot[a][t] = gamma_delta(d, resid[a][idx[t]])[0]
    olmo = {"n_items": n, "n_changed": point["G"]["n_changed"], "k": docs["G"]["run"]["k"],
            "rankings": {a: {"gamma_C": point[a]["changed_recovery_gamma_L1"]["value"], "gamma_C_ci95": ci(boot[a])}
                         for a in arms},
            "G_minus_M1": {"gamma_C": point["G"]["changed_recovery_gamma_L1"]["value"]
                           - point["M1"]["changed_recovery_gamma_L1"]["value"],
                           "gamma_C_ci95": ci(boot["G"] - boot["M1"])}}
    tulu = {}
    for arm, name in (("G", "unmatched_A"), ("M1", "mass")):
        doc = json.loads((root / E6 / "outcomes" / CELLS["Tulu"] / BUDGET / f"{name}.json").read_text())
        assert doc["state"] == "COMPLETE"
        p = two_dimensional_outcome(np.array(doc["Delta"]), np.array(doc["residual_e"]))
        tulu[arm] = p["changed_recovery_gamma_L1"]["value"]
        tulu["n_items"] = len(doc["item_ids"])
    return {"olmo_new_items": olmo, "tulu_original_items": tulu}


# ---------------------------------------------------------------- tag reduction and Delta_gen (think-tag rollback, 1%)
def targeted_rollback(root: Path) -> dict:
    nat = json.loads((root / X7 / "outcomes/natural.json").read_text())
    ref = jsonl(root / REF_GEN)
    by = {c: sorted((r for r in ref if r["condition"] == c), key=lambda r: r["index"]) for c in ("base", "sft")}
    tag_sft = np.array([tag(r["text"]) for r in by["sft"]])
    tag_base = np.array([tag(r["text"]) for r in by["base"]])
    G0, G1 = np.array(nat["general"]["R0"]), np.array(nat["general"]["R1"])
    n, ng = len(nat["instruction"]["R1"]), G1.size
    bi = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))
    bg = np.random.default_rng(1).integers(0, ng, size=(N_BOOT, ng))
    per = {}
    for c in ("G", "M1", "D") + tuple(f"R{j}" for j in range(5)):
        doc = json.loads((root / X7 / f"outcomes/{c}@{BUDGET}.json").read_text())
        assert doc["state"] == "COMPLETE"
        tags = np.array([tag(r["text"]) for r in jsonl(root / doc["generation"]["path"])])
        dg = np.array(doc["general"]["R_patched"]) - G1
        boot = np.empty((N_BOOT, 2))
        for t in range(N_BOOT):
            ii = bi[t]
            boot[t, 0] = 1.0 - tags[ii].sum() / tag_sft[ii].sum()
            boot[t, 1] = dg[bg[t]].mean()
        per[c] = {"point": np.array([1.0 - tags.sum() / tag_sft.sum(), dg.mean()]), "boot": boot,
                  "tags_remaining": int(tags.sum()), "units": doc["run"]["k"]}

    def summary(point, boot):
        return {"tag_reduction": float(point[0]), "tag_reduction_ci95": ci(boot[:, 0]),
                "Delta_gen": float(point[1]), "Delta_gen_ci95": ci(boot[:, 1])}

    rankings = {c: summary(per[c]["point"], per[c]["boot"]) | {"tags_remaining": per[c]["tags_remaining"],
                                                               "units": per[c]["units"]} for c in ("G", "M1", "D")}
    draws = [f"R{j}" for j in range(5)]
    rankings["random"] = summary(np.mean([per[c]["point"] for c in draws], axis=0),
                                 np.mean([per[c]["boot"] for c in draws], axis=0)) | {
        "tags_remaining_draws": [per[c]["tags_remaining"] for c in draws], "units": per["R0"]["units"],
        "draws": [{"tag_reduction": float(per[c]["point"][0]), "Delta_gen": float(per[c]["point"][1])} for c in draws]}
    base_dg = G0 - G1
    return {"n_items": n, "n_general_items": ng, "sft_tags": int(tag_sft.sum()), "rankings": rankings,
            "base": {"tags_remaining": int(tag_base.sum()), "tag_reduction": float(1.0 - tag_base.sum() / tag_sft.sum()),
                     "Delta_gen": float(base_dg.mean()),
                     "Delta_gen_ci95": ci(np.array([base_dg[bg[t]].mean() for t in range(N_BOOT)]))}}


# ---------------------------------------------------------------- generation behavior (long generations OLMo, benchmarks Tulu)
def behavior(root: Path) -> dict:
    olmo = {}
    for s, n in (("dolci", 128), ("ifeval", 256)):
        deg = {}
        for c in ("SFT", "G@0.01", "M1@0.01"):
            rows = load_chunks(root / X20 / "generations" / s / c.replace("@", "_at_"))
            assert len(rows) == n
            deg[c] = np.array([int(rep4(r["token_ids"]) > 0.5) for r in rows], float)
        B = np.random.default_rng(0).integers(0, n, size=(N_BOOT, n))
        diff = (deg["G@0.01"] - deg["M1@0.01"])[B].mean(1)
        olmo[s] = {"n": n, "degenerate": {c: float(v.mean()) for c, v in deg.items()},
                   "degenerate_G_minus_M1": {"diff": float(deg["G@0.01"].mean() - deg["M1@0.01"].mean()),
                                             "ci95": [float(x) for x in np.percentile(diff, [2.5, 97.5])]}}
    # IFEval checking needs lm-eval, which is not installed here: prompt-level strict accuracy is read from the
    # per-prompt scores stored by the original scoring run (per_prompt.json).
    stored = json.loads((root / X26 / "per_prompt.json").read_text())
    gold = {r["key"]: r["gold"] for r in jsonl(root / X26 / "inputs/gsm8k_200.jsonl")}
    tulu = {}
    for s, n in (("ifeval", 256), ("gsm8k", 200)):
        tulu[s] = {"n": n, "degenerate": {}}
        for c in ("SFT", "Base", "G@0.01", "M1@0.01", "I@0.01"):
            rows = load_chunks(root / X26 / "generations/tulu" / s / c.replace("@", "_at_"))
            assert len(rows) == n
            deg = [int(rep4(r["token_ids"]) > 0.5) for r in rows]
            tulu[s]["degenerate"][c] = float(np.mean(deg))
            if s == "ifeval":
                ref = stored[f"tulu/{s}"][c]
                assert ref["degenerate"] == deg, "stored per-prompt scores are in a different prompt order"
                tulu[s].setdefault("prompt_strict_accuracy", {})[c] = float(np.mean(ref["ife_prompt_strict_answer"]))
            else:
                acc = [gsm_correct(answer_of(resp_of(r["text"])), gold[str(r["key"])]) for r in rows]
                tulu[s].setdefault("accuracy", {})[c] = float(np.mean(acc))
    return {"olmo": olmo, "tulu": tulu}


# ---------------------------------------------------------------- Table 1 example
def cut(text: str, n: int = CUT) -> tuple[str, bool]:
    """Prefix of the recorded text up to a word boundary near n characters, and whether it was cut."""
    if len(text) <= n:
        return text, False
    k = text.rfind(" ", 0, n)
    pre = text[: k if k > n // 2 else n]
    assert text.startswith(pre)
    return pre, True


def rollback_example(root: Path) -> dict:
    """Tulu IFEval prompt 1082, chosen by hand among prompts of at most 40 tokens whose restore-M1 generation is
    degenerate."""
    prompts = {str(r["key"]): r["prompt"] for r in jsonl(root / X20 / "inputs/ifeval_input_data.jsonl")}
    gen = {c: {r["key"]: r for r in load_chunks(root / X26 / "generations/tulu/ifeval" / c)}
           for c in ("SFT", "G_at_0.01", "M1_at_0.01")}
    m = gen["M1_at_0.01"][TABLE_KEY]
    assert int(m["n_prompt_tokens"]) <= MAX_PROMPT_TOKENS and rep4(m["token_ids"]) > 0.5
    rows = []
    for label, text in (("Prompt", prompts[TABLE_KEY].strip()), ("SFT", gen["SFT"][TABLE_KEY]["text"]),
                        ("Restore G", gen["G_at_0.01"][TABLE_KEY]["text"]), ("Restore M1", m["text"])):
        pre, was_cut = cut(text)
        rows.append({"label": label, "text": pre, "cut": was_cut})
    return {"ifeval_key": TABLE_KEY, "rows": rows, "prompt_tokens": int(m["n_prompt_tokens"]),
            "restore_M1_tokens": len(m["token_ids"]), "restore_M1_ended": bool(m["eos"]),
            "restore_M1_repeats_to_token_limit": (not m["eos"]) and len(m["token_ids"]) == MAX_NEW,
            "rep4": {c: rep4(gen[c][TABLE_KEY]["token_ids"]) for c in gen}}


def main() -> None:
    root = results_root()
    write_json(OUT / "selection.json", selection(root))
    write_json(OUT / "recovery.json", recovery(root))
    write_json(OUT / "targeted_rollback.json", targeted_rollback(root))
    write_json(OUT / "behavior.json", behavior(root))
    write_json(OUT / "rollback_example.json", rollback_example(root))


if __name__ == "__main__":
    main()
