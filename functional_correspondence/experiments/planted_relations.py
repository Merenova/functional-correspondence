from __future__ import annotations

# SciPy optimizer results and NumPy shapes expose dynamic third-party types.
# pyright: reportAny=false, reportUnknownArgumentType=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment, linprog

from functional_correspondence.correspondence.partial_ot import solve_partial_coupling
from functional_correspondence.runner import write_parquet_atomic

E1Relation = Literal["identity", "split", "merge", "deletion", "addition"]


@dataclass(frozen=True, slots=True)
class E1Case:
    relation: E1Relation
    source_mass: NDArray[np.float64]
    target_mass: NDArray[np.float64]
    cost: NDArray[np.float64]
    truth: NDArray[np.float64]

    @property
    def source_unmatched(self) -> NDArray[np.float64]:
        return self.source_mass - np.sum(self.truth, axis=1)

    @property
    def target_unmatched(self) -> NDArray[np.float64]:
        return self.target_mass - np.sum(self.truth, axis=0)


@dataclass(frozen=True, slots=True)
class E1Result:
    case: E1Case
    pairwise_edges: tuple[tuple[int, int], ...]
    one_to_one_edges: tuple[tuple[int, int], ...]
    balanced_coupling: NDArray[np.float64]
    partial_coupling: NDArray[np.float64]


def e1_cases() -> tuple[E1Case, ...]:
    """Return five hand-auditable finite-accounting constructions."""

    return (
        E1Case(
            "identity",
            np.array([0.6, 0.4]),
            np.array([0.6, 0.4]),
            np.array([[0.0, 1.0], [1.0, 0.0]]),
            np.array([[0.6, 0.0], [0.0, 0.4]]),
        ),
        E1Case(
            "split",
            np.array([1.0]),
            np.array([0.4, 0.6]),
            np.zeros((1, 2)),
            np.array([[0.4, 0.6]]),
        ),
        E1Case(
            "merge",
            np.array([0.4, 0.6]),
            np.array([1.0]),
            np.zeros((2, 1)),
            np.array([[0.4], [0.6]]),
        ),
        E1Case(
            "deletion",
            np.array([0.7, 0.3]),
            np.array([1.0]),
            np.array([[0.0], [1.0]]),
            np.array([[0.7], [0.0]]),
        ),
        E1Case(
            "addition",
            np.array([1.0]),
            np.array([0.7, 0.3]),
            np.array([[0.0, 1.0]]),
            np.array([[0.7, 0.0]]),
        ),
    )


def _pairwise_edges(case: E1Case, kappa: float) -> tuple[tuple[int, int], ...]:
    return tuple(
        (int(index[0]), int(index[1])) for index in np.argwhere(case.cost < kappa).tolist()
    )


def _one_to_one_edges(case: E1Case, kappa: float) -> tuple[tuple[int, int], ...]:
    rows, columns = linear_sum_assignment(case.cost)
    return tuple(
        (int(row), int(column))
        for row, column in zip(rows, columns, strict=True)
        if case.cost[row, column] < kappa
    )


def _balanced_coupling(case: E1Case) -> NDArray[np.float64]:
    source_count, target_count = case.cost.shape
    variable_count = source_count * target_count
    equalities = np.zeros((source_count + target_count, variable_count))
    for source in range(source_count):
        equalities[source, source * target_count : (source + 1) * target_count] = 1.0
    for target in range(target_count):
        equalities[source_count + target, target::target_count] = 1.0
    result = linprog(
        case.cost.ravel(),
        A_eq=equalities,
        b_eq=np.concatenate((case.source_mass, case.target_mass)),
        bounds=(0.0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"balanced E1 baseline failed: {result.message}")
    return np.asarray(result.x, dtype=np.float64).reshape(case.cost.shape)


def run_e1(*, kappa: float) -> tuple[E1Result, ...]:
    """Run finite coupling and the three planted-relation baselines."""

    results: list[E1Result] = []
    for case in e1_cases():
        partial = solve_partial_coupling(
            case.source_mass,
            case.target_mass,
            case.cost,
            kappa=kappa,
        )
        results.append(
            E1Result(
                case,
                _pairwise_edges(case, kappa),
                _one_to_one_edges(case, kappa),
                _balanced_coupling(case),
                partial.coupling,
            )
        )
    return tuple(results)


def publish_e1(path: Path, *, kappa: float) -> None:
    """Publish the planted-relation test's canonical long-form result table."""

    rows: list[dict[str, object]] = []
    for result in run_e1(kappa=kappa):
        pairwise = set(result.pairwise_edges)
        hungarian = set(result.one_to_one_edges)
        for source in range(result.case.cost.shape[0]):
            for target in range(result.case.cost.shape[1]):
                rows.append(
                    {
                        "relation": result.case.relation,
                        "source_index": source,
                        "target_index": target,
                        "source_mass": float(result.case.source_mass[source]),
                        "target_mass": float(result.case.target_mass[target]),
                        "cost": float(result.case.cost[source, target]),
                        "truth_flow": float(result.case.truth[source, target]),
                        "pairwise_selected": (source, target) in pairwise,
                        "hungarian_selected": (source, target) in hungarian,
                        "balanced_flow": float(result.balanced_coupling[source, target]),
                        "partial_flow": float(result.partial_coupling[source, target]),
                        "status": "complete",
                    }
                )
    write_parquet_atomic(pa.Table.from_pylist(rows), path)
