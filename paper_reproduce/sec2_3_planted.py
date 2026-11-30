"""Sections 2 and 3: the numbers printed in the method section and the planted-transformer section.

Sec. 2: the worked role example, the 16-slice weight groups.
Sec. 3.1: planted-model shape. Sec. 3.2: planted-coupling recovery (edge F1, Table tab:qualification,
which the text cites) and the uncapped nearest-target over-claim. Sec. 3.3: signed-role recovery in
the four constructions and the Tulu sign-distractor example. Reads only data/sec2_3_planted/.
"""
from __future__ import annotations

from common import Check, check, check_exact, load_json, rounds_to

S2 = "sections/02_method.tex"
S3 = "sections/03_qualification.tex"
TABLE = "appendices/app_planted.tex"
RELATIONS = ("identity", "split", "merge", "deletion", "addition")


def flag(item: str, where: str, printed: str, value, ok: bool) -> Check:
    return Check(item, where, printed, value, bool(ok))


def method_checks() -> list[Check]:
    m = load_json("sec2_3_planted/method.json")
    ex = m["role_example"]
    roles = {tuple(r) for r in ex["roles"]}
    groups = m["weight_groups"].values()
    slices = {g["slices_per_group"] for g in groups}
    return [
        flag("§2.2 roles of effects (1,-1) and (2,-2)", f"{S2}:39", "(1/2,0,0,1/2)",
             str(sorted(roles)), roles == {(0.5, 0.0, 0.0, 0.5)}),
        flag("§2.2 amounts of effects (1,-1) and (2,-2)", f"{S2}:39", "1 and 2",
             str(ex["amounts"]), ex["amounts"] == [1.0, 2.0]),
        flag("§2.4 weight group = 16 contiguous slices", f"{S2}:64", "16",
             str(sorted(slices)), slices == {16} and all(g["contiguous"] for g in groups)),
        check_exact("§3.1 planted model blocks", f"{S3}:15", "2", str(m["planted_model"]["blocks"])),
        check_exact("§3.1 planted model residual width", f"{S3}:15", "4", str(m["planted_model"]["residual_width"])),
    ]


def e1_checks() -> list[Check]:
    e1 = load_json("sec2_3_planted/e1_planted.json")
    rel = e1["relations"]
    f1 = {r: rel[r]["edge_f1"] for r in RELATIONS}
    exact = [r for r in RELATIONS if rel[r]["partial_max_abs_error"] == 0.0]
    perfect = [meth for meth in ("one_to_one", "balanced", "partial") if all(f1[r][meth] == 1.0 for r in RELATIONS)]
    out = [
        check("§3.2 tolerance", f"{S3}:27", "0.5", e1["kappa"]),
        check_exact("§3.2 relations recovered exactly by partial coupling", f"{S3}:27", "5", str(len(exact))),
        check("§3.2 partial coupling edge F1 (minimum over relations)", f"{S3}:27", "1.00",
              min(f1[r]["partial"] for r in RELATIONS)),
        check_exact("§3.2 only method with F1 1 in all relations", f"{S3}:27", "partial", ",".join(perfect)),
        flag("§3.2 one-to-one cannot represent split/merge (F1 < 1)", f"{S3}:28", "fails split/merge",
             f"{f1['split']['one_to_one']:.2f}/{f1['merge']['one_to_one']:.2f}",
             f1["split"]["one_to_one"] < 1 and f1["merge"]["one_to_one"] < 1),
        flag("§3.2 balanced misassigns appear/disappear (F1 < 1)", f"{S3}:28", "fails appear/disappear",
             f"{f1['addition']['balanced']:.2f}/{f1['deletion']['balanced']:.2f}",
             f1["addition"]["balanced"] < 1 and f1["deletion"]["balanced"] < 1),
    ]
    rows = (("Stay", ("identity",), 25), ("Split / merge", ("split", "merge"), 26),
            ("Disappear / appear", ("deletion", "addition"), 27))
    printed = {25: ("1.00", "1.00", "1.00"), 26: ("0.67", "1.00", "1.00"), 27: ("1.00", "0.67", "1.00")}
    for label, members, line in rows:
        for meth, text in zip(("one_to_one", "balanced", "partial"), printed[line]):
            values = {f1[r][meth] for r in members}
            assert len(values) == 1, (label, meth, values)  # the table merges relations with equal F1
            out.append(check(f"Table qualification {label}, {meth}", f"{TABLE}:{line}", text, values.pop()))
    return out


def uncapped_checks() -> list[Check]:
    settings = load_json("sec2_3_planted/uncapped.json")["settings"]
    at_star = {label: s["path"][f"{s['kappa_star']:.1f}"] for label, s in settings.items()}
    over = max(at_star.values(), key=lambda p: p["over_claimed_mass"])["over_claimed_mass"]
    fan = max(p["max_fan_in"] for p in at_star.values())
    return [
        check("§3.2 uncapped over-claim, max over settings at kappa*", f"{S3}:30", "46", over, percent=True),
        check_exact("§3.2 sources selecting one target, max at kappa*", f"{S3}:30", "10,585", f"{fan:,}"),
    ]


def e2_checks() -> list[Check]:
    cases = load_json("sec2_3_planted/e2_roles.json")["cases"]
    signed = [(c, c["methods"]["signed_l1_tv"]) for c in cases]
    recovered = [c for c, s in signed if s["support"] == c["aligned_targets"]]
    per_arm = {c["arm"] for c in cases}
    with_counterpart = [s["reconstruction_error"] for c, s in signed if c["aligned_targets"]]
    empty = [s["reconstruction_error"] for c, s in signed if not s["support"]]
    foil = [s["matched_mass"] for c, s in signed if c["relation"] == "opposed_foil"]
    absent = [s["matched_mass"] for c, s in signed if c["relation"] == "absence"]
    opposed_cases = [c for c in cases if c["opposed_targets"]]
    wrong = [c["methods"][m]["selects_opposed"] and c["methods"][m]["reconstruction_error"] >= 1 - 1e-12
             for c in opposed_cases for m in ("parameter_change", "pre_output_cka")]
    return [
        check_exact("§3.3 constructions per arm", f"{S3}:38", "4", str(len(cases) // len(per_arm))),
        check("§3.3 E of the empty target set", f"{S3}:42", "1", max(empty)),
        flag("§3.3 signed roles recover intended targets (both arms)", f"{S3}:44", "all four",
             f"{len(recovered)} of {len(cases)}", len(recovered) == len(cases) == 8),
        flag("§3.3 E where a counterpart exists (max)", f"{S3}:44", "effectively zero",
             max(with_counterpart), max(with_counterpart) < 1e-12),
        flag("§3.3 opposed distractor: matched source mass (both arms)", f"{S3}:45", "0.5", max(foil),
             all(rounds_to(f, "0.5") for f in foil)),
        flag("§3.3 all candidates opposed: matched mass (both arms)", f"{S3}:45", "0", max(absent),
             all(a == 0 for a in absent)),
        flag("§3.3 parameter change and CKA select opposed targets", f"{S3}:46", "both constructions",
             f"{sum(wrong)} of {len(wrong)}", len(opposed_cases) == 4 and all(wrong)),
    ]


def tulu_checks() -> list[Check]:
    t = load_json("sec2_3_planted/tulu_sign.json")
    return [
        check("§3.3 Tulu unsigned TV to distractor", f"{S3}:48", "0.29", t["unsigned_tv_distractor"]),
        check_exact("§3.3 Tulu items with reversed sign", f"{S3}:48", "620 of 768",
                    f"{t['items_opposite_sign']} of {t['items']}"),
        check("§3.3 Tulu signed TV to distractor", f"{S3}:48", "0.95", t["signed_tv_distractor"]),
        check("§3.3 Tulu share of Base mass to same location", f"{S3}:49", "0.78", t["share_to_same_location"]),
        check("§3.3 Tulu flow to distractor", f"{S3}:49", "0", t["flow_to_distractor"]),
    ]


def checks() -> list[Check]:
    return method_checks() + e1_checks() + uncapped_checks() + e2_checks() + tulu_checks()


if __name__ == "__main__":
    for c in checks():
        print(c.row())
