"""Section 5 (sections/05_intervention_val.tex): correspondence predicts interventions.

5.1: identification of the weight set among eight candidates (original and prospective replication),
the exact permutation tests, the lower-flow bands, and the selection of the weight sets.
5.2: reconstruction of source removal effects by coupling-selected, representation-selected, random and
same-location target sets, and the selection of the 32 sources.
"""
from __future__ import annotations

import numpy as np

from common import Check, check, check_exact, load_json, rounds_to

F = "sections/05_intervention_val.tex"
WORDS = {4: "four", 8: "eight"}


def word(n: int) -> str:
    return WORDS.get(n, str(n))


def identified(cells: dict) -> tuple[int, int]:
    """Sets whose own observed distribution is the strictly closest of the eight (as in Figure 5a)."""
    hits = total = 0
    for row in cells.values():
        d = np.asarray(row["distance_tv"])
        other = np.where(np.eye(len(d), dtype=bool), np.inf, d).min(1)
        hits += int(np.sum(np.diag(d) < other))
        total += len(d)
    return hits, total


def checks() -> list[Check]:
    ident = load_json("sec5_prediction/identification.json")
    sets = load_json("sec5_prediction/weight_sets.json")
    recon = load_json("sec5_prediction/reconstruction.json")
    orig, rep, bands = ident["original"], ident["replication"], ident["bands"]
    out: list[Check] = []

    # 5.1, line 11
    candidates = {len(r["distance_tv"]) for run in (orig, rep) for r in run.values()}
    out.append(check_exact("§5.1 candidates per prediction", f"{F}:11", "eight",
                           word(candidates.pop()) if len(candidates) == 1 else str(candidates)))
    hits, total = identified(orig)
    out.append(check_exact("§5.1 identified, original sets", f"{F}:11", "23 of 32", f"{hits} of {total}"))
    hits_r, total_r = identified(rep)
    out.append(check_exact("§5.1 identified, prospective replication", f"{F}:11", "28 of 32", f"{hits_r} of {total_r}"))
    out.append(check_exact("§5.1 expected by guessing (32 / 8)", f"{F}:11", "4", f"{total / 8:g}"))

    # 5.1, line 13: the weight sets
    o = sets["original"]
    out.append(check_exact("§5.1 settings", f"{F}:13", "four", word(len(o))))
    ok_sets = all(r["sets"] == r["defined"] == 8 and r["disjoint"] for r in o.values())
    out.append(check_exact("§5.1 disjoint weight sets per setting", f"{F}:13", "eight", "eight" if ok_sets else "no"))
    fractions = {r["flow_fraction"] for r in o.values()}
    out.append(check("§5.1 weight sets cover highest-flow share (%)", f"{F}:13", "1",
                     fractions.pop() if len(fractions) == 1 else float("nan"), percent=True))

    # 5.1, line 21: closer on average, exact permutation tests, lower-flow bands
    for run, cells in (("original", orig), ("replication", rep)):
        out.append(check_exact(f"§5.1 settings with ΔD > 0, {run}", f"{F}:21", "four",
                               word(sum(r["delta_D"] > 0 for r in cells.values()))))
    p_max = max(r["exact_p"] for run in (orig, rep) for r in run.values())
    out.append(Check("§5.1 largest exact permutation p (8 tests)", f"{F}:21", "5.5e-4", p_max,
                     p_max <= 5.5e-4 and rounds_to(p_max, "5.5e-4")))
    for band in ("mid", "random"):
        out.append(check_exact(f"§5.1 settings with ΔD > 0, {band} flow band", f"{F}:21", "four",
                               word(sum(r["bands"][band]["delta_D"] > 0 for r in bands.values()))))

    # 5.2, line 28
    cases = [c for cell in recon["cells"].values() for c in cell["cases"] if c["state"] == "DEFINED"]
    for arm, printed in (("native", "29 of 32"), ("random", "30"), ("identity", "26")):
        wins = sum(c["E"]["functional"] < c["E"][arm] for c in cases)
        value = f"{wins} of {len(cases)}" if " of " in printed else str(wins)
        out.append(check_exact(f"§5.2 E_cpl < E for {arm} targets", f"{F}:28", printed, value))

    # 5.2, lines 30-31: the sources and the coupling-selected sets
    out.append(check_exact("§5.2 sources", f"{F}:30", "32", str(len(cases))))
    per_cell = {sum(c["state"] == "DEFINED" for c in cell["cases"]) for cell in recon["cells"].values()}
    out.append(check_exact("§5.2 sources per setting", f"{F}:30", "four",
                           word(per_cell.pop()) if len(per_cell) == 1 else str(per_cell)))
    k_min = min(c["k"] for c in cases)
    out.append(Check("§5.2 flow spread over several targets (smallest k)", f"{F}:30", "several", k_min, k_min >= 2))
    share = min(c["flow_share"] for c in cases)
    out.append(check("§5.2 flow carried by S_cpl (%, smallest)", f"{F}:31", "95", share, percent=True))
    fewest = sum(c["flow_share_without_last"] < recon["flow_support_fraction"] <= c["flow_share"] for c in cases)
    out.append(Check("§5.2 S_cpl is the fewest targets reaching 95%", f"{F}:31", "the fewest targets",
                     f"{fewest} of {len(cases)} minimal", fewest == len(cases)))
    return out
