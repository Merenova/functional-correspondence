"""Abstract and introduction (sections/00_abstract.tex, 01_introduction.tex): every numeric claim, Figure 1 included.

Abstract   matched-mass fall over OLMo SFT, Tülu Instruction weight relocation, the Tülu rollback   (sec4, sec6 data)
Figure 1b  Tülu head 13/2: weight and activation-profile cosine, opposite signs on 64 items      (reversed_role_example.json)
Intro      the head's opposite effects, settings kept in place, SFT trajectory, relocation,     (sec1, sec4 data)
           nearest units by weight and activation-profile similarity in the final model
The introduction restates numbers of Sections 4 and 6; they are checked here against the same data.
Reads data/sec1_intro/, data/sec4_finetuning/ and data/sec6_rollback/.
"""
from __future__ import annotations

from common import Check, check, check_exact, load_json, rounds_to

ABSTRACT = "sections/00_abstract.tex"
INTRO = "sections/01_introduction.tex"
WORDS = {3: "three", 6: "six", 8: "eight"}


def claim(item: str, where: str, printed: str, value, ok: bool) -> Check:
    """A worded claim (a comparison or a count with a condition) that `check` cannot read from the text."""
    return Check(item, where, printed, value, bool(ok))


def checks() -> list[Check]:
    fig = load_json("sec1_intro/reversed_role_example.json")
    dec = {c["label"]: c for c in load_json("sec4_finetuning/mass_decomposition.json")["cells"]}
    traj = load_json("sec4_finetuning/sft_trajectory.json")
    near = load_json("sec4_finetuning/similarity_nearest.json")
    sel = load_json("sec6_rollback/selection.json")
    deg = load_json("sec6_rollback/behavior.json")["tulu"]["ifeval"]["degenerate"]
    b = traj["base_to"]
    first, final = b[traj["checkpoints"][0]], b["Final"]
    reloc = max(b[c]["relocated"] for c in traj["checkpoints"])
    rel = {k: c["at_kappa_star"]["relocated_share"] for k, c in dec.items()}
    tulu_w = rel["Tulu_instruction_weight"]
    others = max(v for k, v in rel.items() if not k.startswith("Tulu_instruction"))
    kept = [k for k, c in dec.items() if round(100 * c["at_kappa_star"]["same_location_share"]) >= 97]
    cells = near["cells"].values()
    wpick = min(c[f"weight_nearest_is_A_{w}"] for c in cells for w in ("same_layer", "any_layer"))
    apick = min(c["AB"]["baseline_picks_A"]["rep_cos_nearest_Bcos"] for c in cells)
    cka = near["cka_all"]["B_cka_is_A"] / near["cka_all"]["n_sources"]
    unit = fig["unit"].split("/")
    opposite = fig["opposite_sign_items"]
    n_items = len(fig["items"]["col"])
    out = []

    # ---- abstract
    out.append(check("abstract: matched mass at 1k steps (%)", f"{ABSTRACT}:4", "91", first["T"], percent=True))
    out.append(check("abstract: matched mass in the final model (%)", f"{ABSTRACT}:4", "39", final["T"], percent=True))
    out.append(claim("abstract: almost no contribution moves (relocated, max over ckpts)", f"{ABSTRACT}:4",
                     "almost no contribution moves", f"{reloc:.4f}", reloc < 0.01))
    out.append(claim("abstract: Tülu Instruction weight relocated / matched", f"{ABSTRACT}:4", "a fifth",
                     f"{tulu_w:.4f}", rounds_to(tulu_w, "0.2")))
    out.append(check("abstract: Tülu units restored (%)", f"{ABSTRACT}:6", "1",
                     sel["Tulu"]["k"] / sel["Tulu"]["n_units"], percent=True))
    out.append(check("abstract: degenerate responses, restore M1 (%)", f"{ABSTRACT}:6", "89", deg["M1@0.01"], percent=True))

    # ---- Figure 1 caption
    out.append(claim("Fig. 1b Tülu attention head, layer/head", f"{INTRO}:12", "13/2", f"{fig['pair']} {fig['unit']}",
                     fig["pair"] == "Tulu" and unit[1:] == ["13", "attention_head", "2"]))
    out.append(check("Fig. 1b weight cosine, Base vs SFT", f"{INTRO}:12", "0.9998", fig["weight_cos"]))
    out.append(check("Fig. 1b activation-profile cosine (all 768 items)", f"{INTRO}:12", "0.992",
                     fig["activation_profile_cos_all_items"]))
    out.append(check_exact("Fig. 1b instruction items, exact removal", f"{INTRO}:12", "64", n_items))
    out.append(check_exact("Fig. 1b items with opposite signs", f"{INTRO}:12", "45", opposite))
    out.append(check_exact("Fig. 1b enlarged items", f"{INTRO}:12", "three", WORDS.get(len(fig["zoom"]))))

    # ---- introduction
    out.append(check("intro: head 13/2 opposite effect on instruction items (%)", f"{INTRO}:23", "70",
                     opposite / n_items, percent=True))
    out.append(check_exact("intro: settings with >=97% of matched mass in place", f"{INTRO}:39", "six", WORDS.get(len(kept))))
    out.append(check_exact("intro: settings", f"{INTRO}:39", "eight", WORDS.get(len(dec))))
    out.append(check("intro: matched mass at 1k steps", f"{INTRO}:40", "0.91", first["T"]))
    out.append(check("intro: matched mass in the final model", f"{INTRO}:40", "0.39", final["T"]))
    out.append(claim("intro: relocated mass at any checkpoint", f"{INTRO}:40", "under 1%", f"{reloc:.4f}", reloc < 0.01))
    out.append(claim("intro: weight / representation similarity point to the same location", f"{INTRO}:40",
                     "still point to the same location", f"weight {wpick:.3f}, act. profile >= {apick:.3f}, CKA {cka:.3f}",
                     wpick == 1.0 and apick > 0.5 and cka == 1.0))
    out.append(check("intro: Tülu Instruction weight relocated / matched", f"{INTRO}:41", "19", tulu_w, percent=True))
    out.append(check("intro: largest relocated / matched, OLMo or General lens", f"{INTRO}:41", "3", others, percent=True))
    return out


if __name__ == "__main__":
    for row in checks():
        print(row.row())
