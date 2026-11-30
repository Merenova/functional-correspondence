"""Signed-target test (section 3.3) under the shared unified L1/sign-split-TV geometry.

The deliberately small native four-slot fixture is retained, but its amount
and role now come from *one* ordered 64-item functional panel.  This module
does not implement amount, role normalisation, or TV itself: those operations
are imported from :mod:`geometry.l1_tv.amount_role_cost` through the experiment adapters.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch

from functional_correspondence.correspondence import partial_ot
from functional_correspondence.geometry.l1_tv.amount_role_cost import (
    pairwise_total_variation,
    signed_measure_from_effects,
)
from functional_correspondence.experiments import signed_target_selectors as selectors
from functional_correspondence.experiments import signed_target_deletion as analytic
from functional_correspondence.experiments import signed_target_transformer as native
from functional_correspondence.experiments import signed_statistics as stats
from functional_correspondence.experiments.l1_tv import (
    e2_l1_tv_factors,
    e2_unsigned_l1_tv_factors,
)

SCHEMA = "e2-unified-l1-tv/v1"
TARGETS = {
    "identity": (1, 0, 0, 0),
    "positive_split": (1 / 3, 2 / 3, 0, 0),
    "opposed_foil": (1, 0, -1, 0),
    "absence": (0, 0, -1 / 3, -2 / 3),
}
EXPECTED = {"identity": [0], "positive_split": [0, 1], "opposed_foil": [0], "absence": []}
METHODS = ("signed_l1_tv", "unsigned_l1_tv", "parameter_change", "pre_output_cka")


def panel(split):
    if split not in ("audit", "mass", "role", "evaluation"):
        raise ValueError("UNREGISTERED_INPUT_SPLIT")
    return torch.from_numpy(stats.rng(f"{SCHEMA}/inputs/{split}").standard_normal((32, 3, 4)))


def functional_panel() -> torch.Tensor:
    """The frozen ordered ``D_mass || D_role`` 64-item functional panel."""

    return torch.cat((panel("mass"), panel("role")), dim=0)


def materialize(arm, relation):
    if arm not in native.ARMS or relation not in TARGETS:
        raise ValueError("UNREGISTERED_L1_TV_E2_FIXTURE")
    base = native.Transformer()
    source = analytic.LinearReadoutTransformer()
    source.load_state_dict(base.state_dict())
    block = source.blocks[0]
    for name in ("up",) if arm == "mlp" else ("q", "k", "v"):
        block.weights[name][:] = block.weights[name][0].clone().expand(4, -1)
    if arm == "mlp":
        block.up_bias[:] = block.up_bias[0].clone()
    outgoing = "down" if arm == "mlp" else "o"
    a = block.weights[outgoing][:, 0].clone()
    source.blocks[1].weights["o"].zero_()
    source.blocks[1].weights["down"].zero_()
    if arm == "attention":
        block.weights["down"].zero_()
    block.weights[outgoing][:] = a[:, None] * torch.tensor([1, 0, 0, 0])
    target = copy.deepcopy(source)
    target.blocks[0].weights[outgoing][:] = a[:, None] * torch.tensor(
        TARGETS[relation], dtype=torch.float64
    )
    return native.Case(arm, relation, source, target)


def scalar(logits):
    return logits[..., 0] - logits[..., 1]


def exact(model, inputs, arm, support):
    with torch.no_grad():
        # One simultaneous native removal. Subtract scalar lens values as registered.
        return (scalar(model(inputs)) - scalar(native.gated(model, inputs, arm, support))).numpy()


def fo(model, inputs, arm):
    return scalar(native.first_order_effects(model, inputs, arm)).numpy()


def subsets(universe):
    return [list(s) for k in range(len(universe) + 1) for s in itertools.combinations(universe, k)]


def audit(case, inputs):
    """Independent analytic scalar calculation plus native gate/parameter equivalence."""
    query_states = native.representations(case.source, inputs, case.arm)[0].reshape(32, 3, 1)
    outgoing = "down" if case.arm == "mlp" else "o"
    direction = case.source.blocks[0].weights[outgoing][:, 0]
    projected = (case.source.readout[0] - case.source.readout[1]) @ direction
    expected_query = (query_states[:, -1, 0] * projected).numpy()
    if not np.isfinite(expected_query).all() or stats.tree(expected_query**2) == 0:
        raise ValueError("INVALID_ZERO_OR_NONFINITE_SCALAR_QUERY")
    errors = {}

    def check(name, left, right):
        err = float(np.max(np.abs(np.asarray(left) - np.asarray(right))))
        errors[name] = err
        if not np.isfinite(err) or err > native.ATOL:
            raise ValueError(f"INVALID_L1_TV_E2_FIXTURE:{case.case_id}:{name}:{err}")

    for side, model, coefficients in (
        ("source", case.source, (1, 0, 0, 0)),
        ("target", case.target, TARGETS[case.relation]),
    ):
        check(
            f"{side}_FO",
            fo(model, inputs, case.arm),
            np.asarray(coefficients)[:, None] * expected_query,
        )
        with torch.no_grad():
            check(f"{side}_fused", model(inputs).numpy(), model(inputs, fused=True).numpy())
            for support in subsets(range(4)):
                name = f"{side}/{support}"
                check(
                    name + "/analytic",
                    exact(model, inputs, case.arm, support),
                    sum(coefficients[i] for i in support) * expected_query,
                )
                check(
                    name + "/native",
                    native.gated(model, inputs, case.arm, support).numpy(),
                    native.zero_writes(model, case.arm, support)(inputs, fused=True).numpy(),
                )
    return {"status": "VALID", "maximum_error": max(errors.values()), "errors": errors}


def _role_cost(source_factors, target_factors, target_index: int) -> float:
    source_profiles = getattr(source_factors.measure, "roles", None)
    target_profiles = getattr(target_factors.measure, "roles", None)
    if source_profiles is None:
        source_profiles = source_factors.measure.profiles
    if target_profiles is None:
        target_profiles = target_factors.measure.profiles
    costs = pairwise_total_variation(
        source_profiles[:1],
        target_profiles[target_index : target_index + 1],
        source_defined=source_factors.measure.defined[:1],
        target_defined=target_factors.measure.defined[target_index : target_index + 1],
    )
    value = float(costs[0, 0])
    if not np.isfinite(value):
        raise ValueError("UNDEFINED_E2_ROLE_COST")
    return value


def discovery(case):
    audited = audit(case, panel("audit"))
    inputs = functional_panel()
    sf, tf = [fo(model, inputs, case.arm) for model in (case.source, case.target)]
    signed_source = e2_l1_tv_factors(sf.T)
    signed_target = e2_l1_tv_factors(tf.T)
    unsigned_source = e2_unsigned_l1_tv_factors(sf.T)
    unsigned_target = e2_unsigned_l1_tv_factors(tf.T)
    raw = [signed_source.measure.amounts, signed_target.measure.amounts]
    if any(float(np.sum(value)) == 0.0 for value in raw):
        raise ValueError("UNDEFINED_ENDPOINT_MASS")
    source_mass, target_mass = signed_source.mass, signed_target.mass
    active = [
        i
        for i in range(4)
        if target_mass[i] > 0.0 and signed_target.measure.defined[i]
    ]
    if source_mass[0] != 1 or not signed_source.measure.defined[0] or not active:
        raise ValueError("INVALID_QUERY_OR_TARGET_UNIVERSE")
    methods = {}
    for name, source_factors, target_factors in (
        ("signed_l1_tv", signed_source, signed_target),
        ("unsigned_l1_tv", unsigned_source, unsigned_target),
    ):
        costs = np.asarray(
            [[_role_cost(source_factors, target_factors, index) for index in active]], dtype=np.float64
        )
        flow = partial_ot.solve_partial_coupling([1.0], target_mass[active], costs, kappa=0.5)
        support = [j for i, j in enumerate(active) if flow.coupling[0, i] > 1e-8]
        transported = float(stats.tree(flow.coupling[0]))
        methods[name] = dict(
            support=support,
            costs=costs[0].tolist(),
            flows=flow.coupling[0].tolist(),
            transported_mass=transported,
            residual_source_mass=1 - transported,
        )
    source_repr, target_repr = [
        native.representations(m, inputs, case.arm) for m in (case.source, case.target)
    ]
    for name, scores in (
        ("parameter_change", native.parameter_scores(case)),
        ("pre_output_cka", [selectors.cka(source_repr[0], x) for x in target_repr]),
    ):
        methods[name] = dict(
            support=selectors.maximum_support(scores, active),
            scores=scores,
            transported_mass=None,
            residual_source_mass=None,
        )
    return dict(
        case_id=case.case_id,
        arm=case.arm,
        relation=case.relation,
        audit=audited,
        raw_source_mass=raw[0].tolist(),
        raw_target_mass=raw[1].tolist(),
        source_mass=source_mass.tolist(),
        target_mass=target_mass.tolist(),
        source_discovery_effects=sf.tolist(),
        target_discovery_effects=tf.tolist(),
        eligible_targets=active,
        methods=methods,
    )


def reconstruction(source, target, indices=None):
    if indices is not None:
        source, target = source[indices], target[indices]
    numerator, denominator = stats.tree((source - target) ** 2), stats.tree(source**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return numerator / denominator


def _signed_tv(source: np.ndarray, target: np.ndarray) -> float | None:
    source_measure = signed_measure_from_effects(source[None, :], atom_axis=0, item_axis=1)
    target_measure = signed_measure_from_effects(target[None, :], atom_axis=0, item_axis=1)
    if not source_measure.defined[0] or not target_measure.defined[0]:
        return None
    return float(
        pairwise_total_variation(
            source_measure.roles,
            target_measure.roles,
            source_defined=source_measure.defined,
            target_defined=target_measure.defined,
        )[0, 0]
    )


def evaluate(case, frozen, indices):
    inputs = panel("evaluation")
    audited = audit(case, inputs)
    source = exact(case.source, inputs, case.arm, [0])
    if _signed_tv(source, source) is None:
        raise ValueError("UNDEFINED_EVALUATION_QUERY")
    universe = frozen["eligible_targets"]
    support_rows, errors, boot = [], {}, {}
    for support in subsets(universe):
        key = tuple(support)
        effect = exact(case.target, inputs, case.arm, support)
        errors[key] = float(reconstruction(source, effect))
        boot[key] = reconstruction(source, effect, indices)
        cost = _signed_tv(source, effect)
        if case.relation == "absence" and support and (cost is None or cost < 0.5):
            raise ValueError("INVALID_EXACT_ABSENCE_CERTIFICATE")
        support_rows.append(
            dict(
                support=support,
                target_effect=effect.tolist(),
                realized_mass=sum(frozen["target_mass"][i] for i in support),
                reconstruction_error=errors[key],
                signed_role_cost=cost,
                role_status="DEFINED" if cost is not None else "UNDEFINED_ROLE",
            )
        )
    methods = []
    replicate_stats = {}
    for name in METHODS:
        chosen = frozen["methods"][name]
        support = chosen["support"]
        row = next(r for r in support_rows if r["support"] == support)
        methods.append(
            dict(
                method=name,
                **chosen,
                **{k: v for k, v in row.items() if k not in ("target_effect", "support")},
                support_recovered=support == EXPECTED[case.relation],
                opposed_foil_assigned=case.relation == "opposed_foil" and 2 in support,
            )
        )
        replicate_stats[name + "_reconstruction"] = boot[tuple(support)]
    signed = tuple(frozen["methods"]["signed_l1_tv"]["support"])
    random = [tuple(s) for s in itertools.combinations(universe, len(signed))]
    random_errors = np.array([errors[s] for s in random])
    random_boot = stats.tree(np.stack([boot[s] for s in random], axis=-1)) / len(random)
    replicate_stats["random_mean_reconstruction"] = random_boot
    replicate_stats["signed_l1_tv_minus_random_mean"] = boot[signed] - random_boot
    replicate_stats["signed_l1_tv_minus_unsigned_l1_tv"] = (
        boot[signed] - boot[tuple(frozen["methods"]["unsigned_l1_tv"]["support"])]
    )
    null = dict(
        case_id=case.case_id,
        statistic="signed_l1_tv_reconstruction_error",
        support_count=len(random),
        random_supports=[list(s) for s in random],
        random_errors=random_errors.tolist(),
        random_realized_masses=[sum(frozen["target_mass"][i] for i in s) for s in random],
        **stats.null_summary(
            errors[signed], random_errors, exhaustive=True, degenerate=len(random) == 1
        ),
    )
    observed = {
        name + "_reconstruction": errors[tuple(frozen["methods"][name]["support"])]
        for name in METHODS
    }
    observed["random_mean_reconstruction"] = float(stats.tree(random_errors) / len(random_errors))
    observed["signed_l1_tv_minus_random_mean"] = errors[signed] - observed["random_mean_reconstruction"]
    observed["signed_l1_tv_minus_unsigned_l1_tv"] = (
        errors[signed] - observed["unsigned_l1_tv_reconstruction"]
    )
    cis = [
        dict(
            case_id=case.case_id,
            statistic=name,
            observed=observed[name],
            **stats.interval(
                values, unit="complete_evaluation_item", conditioning="fixed_model_and_discovery"
            ),
        )
        for name, values in replicate_stats.items()
    ]
    return (
        dict(
            case_id=case.case_id,
            evaluation_audit=audited,
            source_effect=source.tolist(),
            supports=support_rows,
            methods=methods,
        ),
        null,
        cis,
        replicate_stats,
    )


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with native.execution():
        cases = [materialize(arm, relation) for arm in native.ARMS for relation in TARGETS]
        frozen = dict(cases=[discovery(c) for c in cases])
        # Discovery is persisted before the evaluation panel is opened.
        atomic_json(output / "discovery.json", frozen)
        indices = np.stack(
            [
                stats.rng(f"e2-unified-l1-tv-ci/v1/evaluation/{i}").integers(32, size=32)
                for i in range(stats.DRAWS)
            ]
        )
        evaluations, nulls, cis, arrays = [], [], [], {"indices": indices}
        for case, discovery_row in zip(cases, frozen["cases"], strict=True):
            evaluation, null, ci, reps = evaluate(case, discovery_row, indices)
            evaluations.append(evaluation)
            nulls.append(null)
            cis.extend(ci)
            arrays.update({case.case_id + "/" + name: values for name, values in reps.items()})
            print(f"E2 evaluated {case.case_id}", flush=True)
        stats.holm(nulls)
        for name, value in (
            ("evaluation", evaluations),
            ("null_tests", nulls),
            ("confidence_intervals", cis),
        ):
            atomic_json(output / (name + ".json"), value)
        with (output / "bootstrap.npz.tmp").open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(output / "bootstrap.npz.tmp", output / "bootstrap.npz")
        lines = [
            "# E2 unified L1 signed-measure / TV assay",
            "",
            "Four controlled constructions in each native MLP/attention arm.",
            "The functional panel is the frozen ordered 32-item mass panel followed by the "
            "32-item role panel; amount and role use the shared L1/TV implementation.",
            "",
            "| Case | Signed-L1-TV support | Recovery | Signed error | Unsigned error | "
            "Exact p | Holm p |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for evaluation, null in zip(evaluations, nulls, strict=True):
            methods = {row["method"]: row for row in evaluation["methods"]}
            signed, unsigned = methods["signed_l1_tv"], methods["unsigned_l1_tv"]
            lines.append(
                f"| {evaluation['case_id']} | {signed['support']} | "
                f"{signed['support_recovered']} | {signed['reconstruction_error']:.6g} | "
                f"{unsigned['reconstruction_error']:.6g} | "
                f"{null['p_raw']} | {null['p_adjusted']} |"
            )
        lines.extend(
            [
                "",
                "Foil supports have two possible random choices (minimum exact p=0.5).",
                "Identity, split and absence have degenerate support-size-conditioned nulls.",
                "This null does not independently test abstention.",
                "95% paired percentile item CIs use 9,999 replicates and fixed discovery.",
                "All estimates and interval counts are in `confidence_intervals.json`.",
                "The foil's 0.5 transported mass reflects target capacity; absence has zero flow.",
                "Empty support has undefined role and defined reconstruction error 1.",
                "",
            ]
        )
        (output / "report.md").write_text("\n".join(lines))
