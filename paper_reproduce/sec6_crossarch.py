"""Section 6.2, signed roles across architectures (DeiT-3 and Swin): every number printed in the main text.

Win counts of coupling-selected targets against CKA-selected and random targets under E_shape, the median
E_shape of the coupling-selected targets, and the protocol counts (classes, sources). Reads data/sec6_crossarch/.
"""
from __future__ import annotations

from common import Check, check, check_exact, load_json

TEX = "sections/06_applications.tex"


def checks() -> list[Check]:
    shape = load_json("sec6_crossarch/effect_shape.json")
    proto = load_json("sec6_crossarch/protocol.json")
    cka, rnd = shape["comparisons"]["cka"]["pooled"], shape["comparisons"]["random"]["pooled"]
    return [
        check_exact("§6.2 coupling beats CKA (E_shape wins)", f"{TEX}:69", "32 of 40", f"{cka['wins']} of {cka['n']}"),
        check_exact("§6.2 coupling beats random (E_shape wins)", f"{TEX}:69", "31 of 39", f"{rnd['wins']} of {rnd['n']}"),
        check_exact("§6.2 ImageNet classes", f"{TEX}:71", "50", proto["n_classes"]),
        check_exact("§6.2 sources compared", f"{TEX}:71", "40", proto["n_sources"]),
        check("§6.2 median E_shape, coupling-selected", f"{TEX}:75", "0.94", shape["median_e_shape"]["coupling"]),
    ]
