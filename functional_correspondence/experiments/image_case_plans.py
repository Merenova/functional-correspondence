"""Image-model L1-TV post-transport case selection, without opening held-out panels.

The default selection uses the certified ``kappa=0.2`` coupling and reserves
D_adj/D_test for the later exact evaluation
(``image_exact_removal``).  This module deliberately has no model or dataset
imports: it consumes only registered functional factors and an already-saved
coupling, writes a replayable case plan, and keeps unavailable states typed.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from functional_correspondence.geometry.l1_tv.amount_role_cost import GEOMETRY_ID, adjacent_tree_sum
from functional_correspondence.correspondence.pinned_coupling import load_pinned_coupling
from functional_correspondence.experiments.image_audits import minimum_flow_prefix
from functional_correspondence.experiments.image_l1_tv_factors import load_d1a_l1_tv_factors
from functional_correspondence.experiments.image_l1_tv_execution import D1AL1TVExecutionPolicy

_KAPPA_GRID = D1AL1TVExecutionPolicy().kappa_grid
_PRIMARY_KAPPA = 0.2
_PATH_SCOPE = "CONDITIONAL_ON_PINNED_CERTIFIED_SOLVER_REPRESENTATIVE"
_DOWNSTREAM_SCOPE = "PENDING_PROTECTED_D_ADJ_D_TEST_PROVIDER"


class D1AL1TVDownstreamUnavailable(RuntimeError):
    """Typed absence or input mismatch for an unexecuted image-model case plan."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(state)


@dataclass(frozen=True, slots=True)
class D1AL1TVDownstreamCase:
    """One selected source case and its two frozen supports."""

    source_atom_id: str
    outgoing_flow: float
    functional_support_atom_ids: tuple[str, ...]
    pairwise_support_atom_ids: tuple[str, ...]
    status: str


@dataclass(frozen=True, slots=True)
class D1AL1TVDownstreamPlan:
    """A D_func-only plan; no D_adj or D_test values are included."""

    level: Literal["weight", "activation"]
    direction: Literal["base_to_derivative", "derivative_to_base"]
    selected_kappa: float
    claim_scope: str
    cases: tuple[D1AL1TVDownstreamCase, ...]
    coefficient_fit: str
    exact_execution: str
    weight_dose_calibration: str
    state: str


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _atomic_create_once(path: Path, encoded: bytes, *, conflict: str) -> None:
    """Publish only a fully fsynced file; never replace an existing one."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except FileExistsError as error:
        if path.read_bytes() != encoded:
            raise D1AL1TVDownstreamUnavailable(conflict) from error
    finally:
        temporary.unlink(missing_ok=True)


def _ids(values: tuple[str, ...], *, name: str) -> None:
    invalid = not values or len(set(values)) != len(values)
    invalid = invalid or any(not value or "\0" in value for value in values)
    if invalid:
        raise ValueError(f"INVALID_D1A_{name}_ATOM_IDS")


def _measure(roles: np.ndarray, defined: np.ndarray, *, count: int, name: str) -> None:
    if (
        roles.ndim != 2
        or roles.shape != (count, 100)
        or defined.shape != (count,)
        or defined.dtype != np.bool_
        or np.any(~np.isfinite(roles[defined]))
        or np.any(roles[defined] < 0.0)
        or not np.allclose(roles[defined].sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    ):
        raise ValueError(f"INVALID_D1A_{name}_TV_MEASURE")


def _sparse(
    rows: np.ndarray, columns: np.ndarray, values: np.ndarray, *, shape: tuple[int, int]
) -> None:
    if (
        len(shape) != 2
        or min(shape) <= 0
        or rows.ndim != 1
        or columns.ndim != 1
        or values.ndim != 1
        or rows.shape != columns.shape
        or rows.shape != values.shape
        or np.any(rows < 0)
        or np.any(rows >= shape[0])
        or np.any(columns < 0)
        or np.any(columns >= shape[1])
        or np.any(~np.isfinite(values))
        or np.any(values <= 0.0)
    ):
        raise ValueError("INVALID_D1A_PINNED_SPARSE_COUPLING")


def _tv(source: np.ndarray, targets: np.ndarray) -> np.ndarray:
    return 0.5 * adjacent_tree_sum(np.abs(targets - source[None, :]), axis=1)


def build_d1a_l1_tv_downstream_cases(
    *,
    source_atom_ids: tuple[str, ...],
    source_roles: np.ndarray,
    source_defined: np.ndarray,
    target_atom_ids: tuple[str, ...],
    target_roles: np.ndarray,
    target_defined: np.ndarray,
    coupling_rows: np.ndarray,
    coupling_columns: np.ndarray,
    coupling_values: np.ndarray,
    shape: tuple[int, int],
) -> tuple[D1AL1TVDownstreamCase, ...]:
    """Freeze the registered top-five, 95%-flow and equal-cardinality TV cases.

    Rows/columns are deliberately supplied directly so the pure selector can
    be tested without a solver, runtime, or protected D_adj/D_test panels.
    """

    _ids(source_atom_ids, name="SOURCE")
    _ids(target_atom_ids, name="TARGET")
    source_roles = np.asarray(source_roles, dtype=np.float64)
    target_roles = np.asarray(target_roles, dtype=np.float64)
    source_defined = np.asarray(source_defined, dtype=np.bool_)
    target_defined = np.asarray(target_defined, dtype=np.bool_)
    rows = np.asarray(coupling_rows, dtype=np.int64)
    columns = np.asarray(coupling_columns, dtype=np.int64)
    values = np.asarray(coupling_values, dtype=np.float64)
    if shape != (len(source_atom_ids), len(target_atom_ids)):
        raise ValueError("D1A_COUPLING_SHAPE_ATOM_AXIS_MISMATCH")
    _measure(source_roles, source_defined, count=len(source_atom_ids), name="SOURCE")
    _measure(target_roles, target_defined, count=len(target_atom_ids), name="TARGET")
    _sparse(rows, columns, values, shape=shape)
    outgoing = np.bincount(rows, weights=values, minlength=shape[0]).astype(np.float64)
    source_order = tuple(
        sorted(
            (index for index, value in enumerate(outgoing) if value > 0.0),
            key=lambda index: (-float(outgoing[index]), source_atom_ids[index].encode("utf-8")),
        )[:5]
    )
    cases: list[D1AL1TVDownstreamCase] = []
    for source_index in source_order:
        vector = np.zeros(shape[1], dtype=np.float64)
        matched = rows == source_index
        np.add.at(vector, columns[matched], values[matched])
        functional = minimum_flow_prefix(target_atom_ids, vector, coverage=0.95)
        if not functional:
            # This is defensive: a positive outgoing sum must yield a prefix,
            # but never reinterpret a corrupt payload as a valid empty case.
            cases.append(
                D1AL1TVDownstreamCase(
                    source_atom_ids[source_index], float(outgoing[source_index]), (), (),
                    "NO_TRANSPORTED_SOURCE_MASS",
                )
            )
            continue
        if not source_defined[source_index]:
            cases.append(
                D1AL1TVDownstreamCase(
                    source_atom_ids[source_index], float(outgoing[source_index]), functional, (),
                    "UNAVAILABLE_UNDEFINED_SOURCE_TV_ROLE",
                )
            )
            continue
        eligible = np.flatnonzero(target_defined)
        if eligible.size < len(functional):
            cases.append(
                D1AL1TVDownstreamCase(
                    source_atom_ids[source_index], float(outgoing[source_index]), functional, (),
                    "UNAVAILABLE_INSUFFICIENT_DEFINED_TV_TARGETS",
                )
            )
            continue
        costs = _tv(source_roles[source_index], target_roles[eligible])
        order = sorted(
            range(eligible.size),
            key=lambda local: (
                float(costs[local]),
                target_atom_ids[int(eligible[local])].encode("utf-8"),
            ),
        )
        pairwise = tuple(
            target_atom_ids[int(eligible[local])] for local in order[: len(functional)]
        )
        cases.append(
            D1AL1TVDownstreamCase(
                source_atom_ids[source_index], float(outgoing[source_index]), functional, pairwise,
                "READY_FOR_D_ADJ_FIT",
            )
        )
    return tuple(cases)


def _direction_sides(direction: str) -> tuple[str, str]:
    if direction == "base_to_derivative":
        return "base", "derivative"
    if direction == "derivative_to_base":
        return "derivative", "base"
    raise D1AL1TVDownstreamUnavailable("INVALID_D1A_L1_TV_DIRECTION")


def _require_complete_path(
    *,
    level: Literal["weight", "activation"],
    direction: Literal["base_to_derivative", "derivative_to_base"],
    path: Path,
) -> None:
    """Require the complete nine-rung transport path for this level and direction."""

    try:
        document = json.loads((path / "path.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise D1AL1TVDownstreamUnavailable("PENDING_D1A_L1_TV_COMPLETE_TRANSPORT_PATH") from error
    if (
        document.get("schema") != "d1a-l1-tv-certified-transport-path/v1"
        or document.get("geometry_id") != GEOMETRY_ID
        or document.get("claim_scope") != _PATH_SCOPE
        or document.get("level") != level
        or document.get("direction", "base_to_derivative") != direction
        or tuple(document.get("kappas", ())) != _KAPPA_GRID
    ):
        raise D1AL1TVDownstreamUnavailable("INVALID_D1A_L1_TV_COMPLETE_TRANSPORT_PATH")


def create_d1a_l1_tv_downstream_plan(
    root: Path,
    *,
    level: Literal["weight", "activation"],
    direction: Literal["base_to_derivative", "derivative_to_base"],
    transport_path: Path,
) -> D1AL1TVDownstreamPlan:
    """Create a D_func-only plan from a complete nine-rung transport path."""

    _require_complete_path(level=level, direction=direction, path=transport_path)
    source_side, target_side = _direction_sides(direction)
    try:
        factors = load_d1a_l1_tv_factors(root)
    except Exception as error:  # the public surface is a typed prerequisite state
        raise D1AL1TVDownstreamUnavailable("PENDING_D1A_L1_TV_FACTORS") from error
    source = factors[(source_side, level)]
    target = factors[(target_side, level)]
    try:
        pinned = None
        for kappa in _KAPPA_GRID:
            candidate = load_pinned_coupling(
                transport_path / f"kappa-{kappa:.1f}" / "pinned_coupling.npz",
                source_mass=np.asarray(source.amounts, dtype=np.float64),
                target_mass=np.asarray(target.amounts, dtype=np.float64),
                registered_tolerance=1e-6,
            )
            if float(candidate.record["kappa"]) != kappa:
                raise ValueError("pinned coupling kappa differs from its rung")
            if kappa == _PRIMARY_KAPPA:
                pinned = candidate
        if pinned is None:
            raise ValueError("registered primary coupling unavailable")
    except Exception as error:
        raise D1AL1TVDownstreamUnavailable("INVALID_D1A_L1_TV_PRIMARY_PINNED_COUPLING") from error
    cases = build_d1a_l1_tv_downstream_cases(
        source_atom_ids=source.atom_ids,
        source_roles=np.asarray(source.roles, dtype=np.float64),
        source_defined=np.asarray(source.defined, dtype=np.bool_),
        target_atom_ids=target.atom_ids,
        target_roles=np.asarray(target.roles, dtype=np.float64),
        target_defined=np.asarray(target.defined, dtype=np.bool_),
        coupling_rows=pinned.coupling.rows,
        coupling_columns=pinned.coupling.columns,
        coupling_values=pinned.coupling.values,
        shape=pinned.coupling.shape,
    )
    return D1AL1TVDownstreamPlan(
        level=level,
        direction=direction,
        selected_kappa=_PRIMARY_KAPPA,
        claim_scope=_PATH_SCOPE,
        cases=cases,
        coefficient_fit="D_adj_nonnegative_simplex_then_minimum_l2_tie_break",
        exact_execution="simultaneous_target_support_on_D_test_after_frozen_D_adj_fit",
        weight_dose_calibration=(
            "largest_passing_global_D_adj_grid_2^-8_2^-10_2^-12"
            if level == "weight"
            else "activation_source_dose_1"
        ),
        state=_DOWNSTREAM_SCOPE,
    )


def write_d1a_l1_tv_downstream_plan(plan: D1AL1TVDownstreamPlan, output: Path) -> Path:
    """Write one plan; an existing different plan at ``output`` is a conflict."""

    document = {
        "schema": "d1a-l1-tv-downstream-plan/v1",
        "geometry_id": GEOMETRY_ID,
        **asdict(plan),
    }
    encoded = _canonical_json(document) + b"\n"
    _atomic_create_once(output, encoded, conflict="D1A_L1_TV_DOWNSTREAM_PLAN_CONFLICT")
    return output


__all__ = [
    "D1AL1TVDownstreamCase",
    "D1AL1TVDownstreamPlan",
    "D1AL1TVDownstreamUnavailable",
    "build_d1a_l1_tv_downstream_cases",
    "create_d1a_l1_tv_downstream_plan",
    "write_d1a_l1_tv_downstream_plan",
]
