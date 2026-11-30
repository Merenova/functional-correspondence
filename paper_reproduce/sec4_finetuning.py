"""Section 4 (sections/04_finetuning.tex): every numeric claim of the main text.

4 intro   settings, components per level, fitting and intervention items          (setup.json)
4.1       same-location share of matched mass at the reporting tolerance           (mass_decomposition.json)
4.2       same-location vs random-location role distance by lens and lineage        (same_location_roles.json)
          (Figure 3), nearest unit by weight, activation-profile cosine and CKA     (similarity_nearest.json)
4.2       OLMo SFT trajectory, resampling of role distances, head 16/14             (sft_trajectory.json,
                                                                                     resampling.json, head_16_14.json)
4.3       Tülu Instruction relocation, planted-noise floor, half-item refits       (mass_decomposition.json,
                                                                                     planted_noise.json, half_items.json)
"""
from __future__ import annotations

from statistics import median

from common import Check, check, check_exact, load_json

TEX = "sections/04_finetuning.tex"
WORDS = {6: "six", 8: "eight"}


def claim(item: str, line: int, printed: str, value, ok: bool) -> Check:
    """A worded claim (a comparison or a count with a condition) that `check` cannot read from the text."""
    return Check(item, f"{TEX}:{line}", printed, value, bool(ok))


def checks() -> list[Check]:
    setup = load_json("sec4_finetuning/setup.json")
    dec = {c["label"]: c for c in load_json("sec4_finetuning/mass_decomposition.json")["cells"]}
    traj = load_json("sec4_finetuning/sft_trajectory.json")
    res = {c["label"]: c for c in load_json("sec4_finetuning/resampling.json")["cells"]}
    head = load_json("sec4_finetuning/head_16_14.json")
    half = load_json("sec4_finetuning/half_items.json")["cells"]
    planted = load_json("sec4_finetuning/planted_noise.json")
    lens_roles = load_json("sec4_finetuning/same_location_roles.json")["cells"]
    near = load_json("sec4_finetuning/similarity_nearest.json")
    out = []

    # ---- Section 4 intro
    n = setup["n_components"]
    out.append(check_exact("§4 settings (2 lineages x 2 levels x 2 lenses)", f"{TEX}:7", "eight", WORDS.get(setup["n_settings"])))
    out.append(check("§4 fewest components per level", f"{TEX}:8", "1e5", min(n.values())))
    out.append(check("§4 most components per level", f"{TEX}:8", "4.6e5", max(n.values())))
    items = set(setup["fitting_items_per_bank"].values())
    out.append(check_exact("§4 items each lens fits the coupling on", f"{TEX}:9", "768", items.pop() if len(items) == 1 else sorted(items)))
    out.append(check_exact("§4 intervention items, typical (median over E5 cases)", f"{TEX}:9", "128",
                           int(median(setup["intervention_items_per_e5_case"]))))

    # ---- 4.1 most matched mass stays in place
    share = {k: c["at_kappa_star"]["same_location_share"] for k, c in dec.items()}
    passing = [k for k, v in share.items() if round(100 * v) >= 97]
    out.append(check_exact("§4.1 settings with >=97% same location (whole %)", f"{TEX}:23", "six", WORDS.get(len(passing))))
    failing = sorted({k.rsplit("_", 1)[0] for k in share if k not in passing})
    out.append(claim("§4.1 the exception", 23, "Tülu under the Instruction lens", ", ".join(failing),
                     failing == ["Tulu_instruction"]))

    # ---- 4.2 same location, changed role (Figure 3: mass sample, held-out half)
    same = {k: c["same_location_median"] for k, c in lens_roles.items()}
    rand = {k: c["random_location_median"] for k, c in lens_roles.items()}
    out.append(check("§4.2 Fig. 3 same-location median, lowest setting", f"{TEX}:59", "0.37", min(same.values())))
    out.append(check("§4.2 Fig. 3 same-location median, highest setting", f"{TEX}:59", "0.61", max(same.values())))
    out.append(check("§4.2 Fig. 3 random-location median, lowest setting", f"{TEX}:59", "0.73", min(rand.values())))
    out.append(check("§4.2 Fig. 3 random-location median, highest setting", f"{TEX}:59", "0.75", max(rand.values())))
    gap = {lin: same[f"{lin}/instruction"] - same[f"{lin}/general"] for lin in ("OLMo", "Tülu")}
    out.append(claim("§4.2 same-location roles change more under the Instruction lens", 59, "especially under the Instruction lens",
                     ", ".join(f"{k} +{v:.3f}" for k, v in gap.items()), min(gap.values()) > 0))
    cells = near["cells"].values()
    wpick = [c[f"weight_nearest_is_A_{w}"] for c in cells for w in ("same_layer", "any_layer")]
    out.append(claim("§4.2 weight-cosine nearest is the same-location unit (all units)", 60, "every sampled Base unit",
                     f"{min(wpick):.4f}", min(wpick) == 1.0))
    apick = [c["AB"]["baseline_picks_A"]["rep_cos_nearest_Bcos"] for c in cells]
    cka = near["cka_all"]["B_cka_is_A"] / near["cka_all"]["n_sources"]
    out.append(check("§4.2 activation-profile-cosine nearest is same location, lowest", f"{TEX}:60", "87", min(apick), percent=True))
    out.append(check("§4.2 activation-profile cosine or CKA nearest is same location, highest", f"{TEX}:60", "100",
                     max(apick + [cka]), percent=True))

    # ---- 4.2 OLMo SFT trajectory
    b = traj["base_to"]
    first, final = b[traj["checkpoints"][0]], b["Final"]
    reloc = max(b[c]["relocated"] for c in traj["checkpoints"])
    out.append(claim("§4.2 relocated mass < 1% of total, max over checkpoints", 64, "below 1%", f"{reloc:.4f}", reloc < 0.01))
    out.append(check("§4.2 same-location role distance, median at 1k", f"{TEX}:64", "0.42",
                     first["role_distance_same_location"]["median"]))
    out.append(check("§4.2 same-location role distance, median at Final", f"{TEX}:64", "0.61",
                     final["role_distance_same_location"]["median"]))
    off = [b[c]["role_distance_different_location"]["median"] for c in traj["checkpoints"]]
    out.append(check("§4.2 different-location role distance (median over ckpts)", f"{TEX}:64", "0.75", median(off)))
    out.append(check("§4.2 matched mass at 1k", f"{TEX}:65", "0.91", first["T"]))
    out.append(check("§4.2 matched mass at Final", f"{TEX}:65", "0.39", final["T"]))
    reps = res["OLMo_instruction_activation"]["median_abs_change_by_replicate"]
    out.append(check("§4.2 resampling change of K, OLMo Instr. A (mean of 3)", f"{TEX}:69", "0.01", sum(reps) / len(reps)))
    allreps = [v for c in res.values() for v in c["median_abs_change_by_replicate"]]
    out.append(claim("§4.2 resampling change of K, all 8 settings x 3 reps", 69, "about 0.01",
                     f"{min(allreps):.4f}-{max(allreps):.4f}", all(round(v, 2) == 0.01 for v in allreps)))
    rise = final["role_distance_same_location"]["median"] - first["role_distance_same_location"]["median"]
    out.append(check("§4.2 rise of same-location median, 1k to Final", f"{TEX}:69", "0.19", rise))
    spread = max(off) - min(off)
    out.append(claim("§4.2 different-location medians flat (max - min)", 69, "stay flat", f"{spread:.4f}", spread < 0.01))
    rank = head["edges_with_larger_flow"] + 1
    out.append(claim("§4.2 head 16/14 self-flow rank in the coupling", 70, "second-largest", rank, rank == 2))
    out.append(claim("§4.2 head 16/14 role change from sign-flipped items", 70, "more than half",
                     f"{head['sign_flipped_share']:.4f}", head["sign_flipped_share"] > 0.5))
    it = head["largest_change_item"]
    out.append(check("§4.2 head 16/14 item role x100, Base", f"{TEX}:70", "+0.6", 100 * it["base_role"]))
    out.append(check("§4.2 head 16/14 item role x100, SFT", f"{TEX}:70", "-0.3", 100 * it["sft_role"]))

    # ---- 4.3 correspondence at a different location
    rel = {k: c["at_kappa_star"]["relocated_share"] for k, c in dec.items()}
    out.append(check("§4.3 Tülu Instruction W relocated / matched", f"{TEX}:76", "19", rel["Tulu_instruction_weight"], percent=True))
    out.append(check("§4.3 Tülu Instruction A relocated / matched", f"{TEX}:76", "11", rel["Tulu_instruction_activation"], percent=True))
    others = max(v for k, v in rel.items() if not k.startswith("Tulu_instruction"))
    out.append(check("§4.3 largest relocated / matched, other settings", f"{TEX}:76", "3", others, percent=True))
    floor = [planted["runs"][r]["wrong_target_share"] for r in planted["floor_variants"]]
    w, a = rel["Tulu_instruction_weight"], rel["Tulu_instruction_activation"]
    out.append(claim("§4.3 weight share above planted-noise floor", 77, "exceeds",
                     f"{w:.4f} vs {min(floor):.4f}-{max(floor):.4f}", w > max(floor)))
    out.append(claim("§4.3 activation share within planted-noise floor", 77, "unlike the activation-level share",
                     f"{a:.4f} vs {min(floor):.4f}-{max(floor):.4f}", min(floor) <= a <= max(floor)))
    tulu, olmo = half["Tulu_instruction_weight"], half["OLMo_instruction_weight"]
    hs = [tulu[h]["relocated_share"] for h in ("A", "B")]
    oh = max(olmo[h]["relocated_share"] for h in ("A", "B"))
    full = tulu["all"]["relocated_share"]
    out.append(claim("§4.3 Tülu W relocation refit on either half", 77, "persists",
                     f"{hs[0]:.3f}, {hs[1]:.3f} (all items {full:.3f}; OLMo halves <= {oh:.3f})", min(hs) >= full))
    return out
