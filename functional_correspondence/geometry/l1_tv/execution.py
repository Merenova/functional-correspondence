"""Fail-closed execution policy for the unified L1-TV couplings.

The generic LP loop has different command-line defaults.  L1-TV launchers
must load this policy and pass every limit explicitly; inheriting those
defaults is not an allowed execution path.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import yaml

from functional_correspondence.geometry.l1_tv.amount_role_cost import E4_KAPPAS, GEOMETRY_ID


EXPERIMENT_ID: Final = "l1_tv_unified_dfunc_v1"
POLICY_ID: Final = "user-global-LP-gap-only/scale-aware-1e-5/v1"


class L1TVExecutionPolicyError(RuntimeError):
    """The L1-TV execution policy file is absent or inconsistent."""


@dataclass(frozen=True, slots=True)
class L1TVE4ExecutionPolicy:
    policy_path: Path
    kappa_grid: tuple[float, ...]
    acceptance_policy_id: str
    scaled_global_lp_gap_tolerance: float
    cupdlpx_call_seconds: float
    cupdlpx_working_tolerance: float
    maximum_outer_rounds: int
    cell_wall_seconds: float
    maximum_warm_delta_kappa: float

    def warm_donor(
        self,
        target_kappa: float,
        certified_kappas: tuple[float, ...] | list[float],
    ) -> float | None:
        """Return the nearest admissible lower certified rung, if one exists."""

        target = float(target_kappa)
        if target not in self.kappa_grid:
            raise L1TVExecutionPolicyError("TARGET_KAPPA_OUTSIDE_FROZEN_GRID")
        donors = tuple(
            float(value)
            for value in certified_kappas
            if float(value) in self.kappa_grid
            and float(value) < target
            and target - float(value) <= self.maximum_warm_delta_kappa + 1e-15
        )
        return max(donors) if donors else None

    def historical_driver_arguments(self) -> tuple[str, ...]:
        """Explicit arguments required when the generic LP loop is reused."""

        return (
            "--cupdlpx-time-limit",
            str(self.cupdlpx_call_seconds),
            "--cupdlpx-working-tolerance",
            str(self.cupdlpx_working_tolerance),
            "--maximum-rounds",
            str(self.maximum_outer_rounds),
            "--time-budget-seconds",
            str(self.cell_wall_seconds),
        )


def _exact_number(value: object, expected: float, state: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise L1TVExecutionPolicyError(state) from error
    if not np.isfinite(result) or result != expected:
        raise L1TVExecutionPolicyError(state)
    return result


def load_l1_tv_e4_execution_policy(policy_path: Path) -> L1TVE4ExecutionPolicy:
    """Load the registered policy and reject any incomplete or altered configuration."""

    path = policy_path.resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        e4 = raw["e4"]
        certificate = e4["certificate"]
        limits = e4["execution_limits"]
        warm = e4["kappa_warm_start"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise L1TVExecutionPolicyError("INVALID_L1_TV_EXECUTION_POLICY") from error

    required = (
        raw.get("experiment_id") == EXPERIMENT_ID,
        raw.get("geometry", {}).get("id") == GEOMETRY_ID,
        e4.get("solver") == "cupdlpx",
        e4.get("cost_universe") == "COMPLETE_CARTESIAN",
        e4.get("edge_rule") == "strict_cost_less_than_kappa",
        certificate.get("policy_id") == POLICY_ID,
        certificate.get("exact_primal_feasibility") == "REQUIRED",
        certificate.get("complete_exact_tv_coverage") == "REQUIRED",
        limits.get("exhaustion_state") == "UNCERTIFIED_RESUMABLE",
        warm.get("direction") == "FORWARD_ONLY",
        warm.get("initial_cold_kappa") == 0.1,
        warm.get("donor") == "NEAREST_CERTIFIED_LOWER_KAPPA",
        warm.get("reseed_running_cell") is False,
        warm.get("independent_target_certificate") == "REQUIRED",
    )
    if not all(required):
        raise L1TVExecutionPolicyError("L1_TV_EXECUTION_CONTRACT_MISMATCH")

    try:
        kappas = tuple(float(value) for value in e4["kappa_grid"])
        maximum_rounds = int(limits["maximum_outer_rounds"])
    except (KeyError, TypeError, ValueError) as error:
        raise L1TVExecutionPolicyError("INVALID_L1_TV_EXECUTION_LIMIT") from error
    if kappas != E4_KAPPAS or maximum_rounds != 12:
        raise L1TVExecutionPolicyError("L1_TV_EXECUTION_CONTRACT_MISMATCH")

    return L1TVE4ExecutionPolicy(
        policy_path=path,
        kappa_grid=kappas,
        acceptance_policy_id=POLICY_ID,
        scaled_global_lp_gap_tolerance=_exact_number(
            certificate.get("scaled_global_lp_gap_tolerance"),
            1e-5,
            "L1_TV_ACCEPTANCE_TOLERANCE_MISMATCH",
        ),
        cupdlpx_call_seconds=_exact_number(
            limits.get("cupdlpx_call_seconds"), 600.0, "L1_TV_CALL_LIMIT_MISMATCH"
        ),
        cupdlpx_working_tolerance=_exact_number(
            limits.get("cupdlpx_working_tolerance"),
            1e-10,
            "L1_TV_WORKING_TOLERANCE_MISMATCH",
        ),
        maximum_outer_rounds=maximum_rounds,
        cell_wall_seconds=_exact_number(
            limits.get("cell_wall_seconds"), 72000.0, "L1_TV_CELL_LIMIT_MISMATCH"
        ),
        maximum_warm_delta_kappa=_exact_number(
            warm.get("maximum_delta_kappa"), 0.3, "L1_TV_WARM_DELTA_MISMATCH"
        ),
    )
