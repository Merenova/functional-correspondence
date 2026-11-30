"""Section 6.1 (unmatched mass guides selective rollback): the printed claims, Figure 6 and Table 1.

Reads data/sec6_rollback/ (built by extract/sec6_rollback.py).
"""
from __future__ import annotations

from common import Check, check, check_exact, load_json
from figures.tab_rollback_examples import rows as table_rows

TEX = "sections/06_applications.tex"


def checks() -> list[Check]:
    sel = load_json("sec6_rollback/selection.json")
    rec = load_json("sec6_rollback/recovery.json")
    x3 = rec["olmo_new_items"]
    x7 = load_json("sec6_rollback/targeted_rollback.json")
    beh = load_json("sec6_rollback/behavior.json")
    ex = load_json("sec6_rollback/rollback_example.json")
    tife, tgsm = beh["tulu"]["ifeval"], beh["tulu"]["gsm8k"]
    olmo_deg = {s: beh["olmo"][s]["degenerate"] for s in ("dolci", "ifeval")}

    def deg_range(cond):
        v = [olmo_deg[s][cond] for s in olmo_deg]
        return min(v), max(v)

    c = []
    # Figure 6 caption and panel labels
    c.append(check_exact("Fig. 6 new OLMo items", f"{TEX}:13", "128", x3["n_items"]))
    c.append(check("Fig. 6 restored share of units (OLMo)", f"{TEX}:13", "1",
                   sel["OLMo"]["k"] / sel["OLMo"]["n_units"], percent=True))
    for arm, printed in (("G", "0.889"), ("M1", "0.827"), ("I", "0.633"), ("D_raw", "0.360"), ("random_A", "0.120")):
        c.append(check(f"Fig. 6(a) label gamma^C {arm}", f"{TEX}:12", printed, x3["rankings"][arm]["gamma_C"]))
    # ranking and budget
    for lin in ("OLMo", "Tulu"):
        c.append(check(f"top 1% of units restored ({lin}, k/N)", f"{TEX}:21", "1",
                       sel[lin]["k"] / sel[lin]["n_units"], percent=True))
    # Tulu
    acc = tife["prompt_strict_accuracy"]
    c.append(check("Tulu IFEval strict accuracy, SFT", f"{TEX}:42", "0.691", acc["SFT"]))
    c.append(check("Tulu IFEval strict accuracy, restore G", f"{TEX}:42", "0.195", acc["G@0.01"]))
    c.append(check("Tulu IFEval strict accuracy, restore M1", f"{TEX}:42", "0.176", acc["M1@0.01"]))
    c.append(check("Tulu IFEval strict accuracy, Base", f"{TEX}:42", "0.160", acc["Base"]))
    c.append(check("Tulu degenerate responses, restore M1 (%)", f"{TEX}:43", "88.7", tife["degenerate"]["M1@0.01"],
                   percent=True))
    c.append(check("Tulu degenerate responses, Base (%)", f"{TEX}:43", "96.1", tife["degenerate"]["Base"], percent=True))
    c.append(check("Tulu GSM8K accuracy, SFT", f"{TEX}:43", "0.700", tgsm["accuracy"]["SFT"]))
    c.append(check("Tulu GSM8K accuracy, restore M1", f"{TEX}:43", "0.210", tgsm["accuracy"]["M1@0.01"]))
    c.append(check("Tulu degenerate responses, restore G (%)", f"{TEX}:44", "6.6", tife["degenerate"]["G@0.01"],
                   percent=True))
    c.append(check("Tulu degenerate responses, SFT (%)", f"{TEX}:44", "3.5", tife["degenerate"]["SFT"], percent=True))
    c.append(check("Tulu GSM8K accuracy, restore G", f"{TEX}:44", "0.655", tgsm["accuracy"]["G@0.01"]))
    c.append(check("Tulu degenerate responses, restore I (%)", f"{TEX}:45", "70.3", tife["degenerate"]["I@0.01"],
                   percent=True))
    c.append(check("Tulu GSM8K accuracy, restore I", f"{TEX}:45", "0.295", tgsm["accuracy"]["I@0.01"]))
    ok = ex["restore_M1_repeats_to_token_limit"] and ex["rep4"]["G_at_0.01"] <= 0.5
    c.append(Check("Table 1: M1 repeats to token limit, G coherent", f"{TEX}:46", "repeats the prompt until the token limit",
                   f"{ex['restore_M1_tokens']:,} tokens", ok and f"{ex['restore_M1_tokens']:,}" == "1,024"))
    tg = rec["tulu_original_items"]
    c.append(Check("Tulu gamma^C: M1 higher than G", f"{TEX}:47", "M_1 higher",
                   f"M1 {tg['M1']:.3f} vs G {tg['G']:.3f}", tg["M1"] > tg["G"]))
    # Table 1 rows (as printed, lines 30-33)
    printed_rows = [
        r"\emph{Prompt} & Write a story of exactly 2 paragraphs about a man who wakes up one day and realizes that he's inside a\,\ldots\\",
        r"SFT & One day, Jack woke up in his bed, feeling groggy and disoriented. As he rubbed his eyes and tried to\,\ldots\\",
        r"Restore $G$ & Here's a story about a man named Alex who wakes up one day and realizes that he's inside a video\,\ldots\\",
        r"Restore $M_1$ & Write a story of exactly 2 paragraphs about a man who wakes up one day and realizes that he's inside a\,\ldots \emph{(repeats up to the 1{,}024-token limit)}\\",
    ]
    for i, (want, got) in enumerate(zip(printed_rows, table_rows(), strict=True)):
        label = want.split(" & ")[0]
        c.append(Check(f"Table 1 row {label}", f"{TEX}:{30 + i}", "row text", "identical" if got == want else got,
                       got == want))
    # OLMo
    c.append(check("kappa* (OLMo)", f"{TEX}:58", "0.6", sel["OLMo"]["kappa_star"]))
    c.append(check("OLMo gamma^C, G (new items)", f"{TEX}:58", "0.889", x3["rankings"]["G"]["gamma_C"]))
    c.append(check("OLMo gamma^C, M1 (new items)", f"{TEX}:58", "0.827", x3["rankings"]["M1"]["gamma_C"]))
    c.append(check_exact("OLMo new Instruction items", f"{TEX}:58", "128", x3["n_items"]))
    d = x3["G_minus_M1"]
    c.append(check("OLMo gamma^C gain G - M1", f"{TEX}:58", "0.062", d["gamma_C"]))
    c.append(check("OLMo gain 95% CI low", f"{TEX}:58", "0.026", d["gamma_C_ci95"][0]))
    c.append(check("OLMo gain 95% CI high", f"{TEX}:58", "0.097", d["gamma_C_ci95"][1]))
    c.append(check_exact("OLMo SFT opening tags", f"{TEX}:59", "126", x7["sft_tags"]))
    c.append(check_exact("OLMo prompts", f"{TEX}:59", "128", x7["n_items"]))
    c.append(check_exact("OLMo tags left after restore G (every one removed)", f"{TEX}:59", "0",
                         x7["rankings"]["G"]["tags_remaining"]))
    c.append(check("OLMo General-lens change, G (nats/byte)", f"{TEX}:59", "-0.047", x7["rankings"]["G"]["Delta_gen"]))
    c.append(check("OLMo General-lens change, M1 (nats/byte)", f"{TEX}:59", "-0.093", x7["rankings"]["M1"]["Delta_gen"]))
    lo, hi = deg_range("G@0.01")
    c.append(check("OLMo degenerate under G, low (%)", f"{TEX}:60", "40", lo, percent=True))
    c.append(check("OLMo degenerate under G, high (%)", f"{TEX}:60", "47", hi, percent=True))
    lo, hi = deg_range("M1@0.01")
    c.append(check("OLMo degenerate under M1, low (%)", f"{TEX}:60", "55", lo, percent=True))
    c.append(check("OLMo degenerate under M1, high (%)", f"{TEX}:60", "56", hi, percent=True))
    lo, hi = deg_range("SFT")
    c.append(check("OLMo degenerate without intervention, low (%)", f"{TEX}:60", "2", lo, percent=True))
    c.append(check("OLMo degenerate without intervention, high (%)", f"{TEX}:60", "5", hi, percent=True))
    ci = beh["olmo"]["ifeval"]["degenerate_G_minus_M1"]["ci95"]
    c.append(Check("OLMo degenerate G - M1 reliable on IFEval (CI < 0)", f"{TEX}:60", "reliable",
                   f"[{ci[0]:+.3f}, {ci[1]:+.3f}]", ci[1] < 0))
    return c


if __name__ == "__main__":
    for row in checks():
        print(row.row())
