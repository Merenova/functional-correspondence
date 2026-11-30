"""Execution policy of the L2-cosine activation couplings (``configs/coupling_activation_l2_cosine.yaml``).

The LP, certificate and kappa-path settings are those of the L1-TV couplings
(:mod:`functional_correspondence.geometry.l1_tv.execution`); the policy adds the
geometry, its amount / role item columns and the cosine separator's settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import yaml

from functional_correspondence.geometry.l2_cosine.amount_role_cost import E4_KAPPAS, GEOMETRY_ID

PACKAGE: Final = "l2_cosine"
EXPERIMENT_ID: Final = "l2_cosine_signsplit_v1"
POLICY_ID: Final = "user-global-LP-gap-only/scale-aware-1e-5/v1"


class L2CosineExecutionPolicyError(RuntimeError):
    """The L2-cosine execution policy file is absent or inconsistent."""


@dataclass(frozen=True, slots=True)
class L2CosineExecutionPolicy:
    policy_path: Path
    kappa_grid: tuple[float, ...]
    acceptance_policy_id: str
    scaled_global_lp_gap_tolerance: float
    cupdlpx_call_seconds: float
    cupdlpx_working_tolerance: float
    maximum_outer_rounds: int
    cell_wall_seconds: float
    maximum_warm_delta_kappa: float
    amount_columns: tuple[int, int]
    role_columns: tuple[int, int]
    source_block: int
    target_block: int
    exact_batch: int
    maximum_added_per_source: int


def _exact_number(value: object, expected: float, state: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise L2CosineExecutionPolicyError(state) from error
    if not np.isfinite(result) or result != expected:
        raise L2CosineExecutionPolicyError(state)
    return result


def _column_range(value: object, state: str) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(type(item) is int for item in value)
        or not 0 <= value[0] < value[1]
    ):
        raise L2CosineExecutionPolicyError(state)
    return int(value[0]), int(value[1])


def load_l2_cosine_execution_policy(policy_path: Path) -> L2CosineExecutionPolicy:
    """Load the policy and reject any incomplete or altered configuration."""

    path = policy_path.resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        geometry = raw["geometry"]
        e4 = raw["e4"]
        certificate = e4["certificate"]
        limits = e4["execution_limits"]
        warm = e4["kappa_warm_start"]
        separator = e4["separator"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise L2CosineExecutionPolicyError("INVALID_L2_COSINE_EXECUTION_POLICY") from error

    required = (
        raw.get("experiment_id") == EXPERIMENT_ID,
        geometry.get("package") == PACKAGE,
        geometry.get("id") == GEOMETRY_ID,
        e4.get("solver") == "cupdlpx",
        e4.get("cost_universe") == "COMPLETE_CARTESIAN",
        e4.get("edge_rule") == "strict_cost_less_than_kappa",
        certificate.get("policy_id") == POLICY_ID,
        certificate.get("exact_primal_feasibility") == "REQUIRED",
        certificate.get("complete_exact_cosine_coverage") == "REQUIRED",
        limits.get("exhaustion_state") == "UNCERTIFIED_RESUMABLE",
        warm.get("direction") == "FORWARD_ONLY",
        warm.get("initial_cold_kappa") == 0.1,
        warm.get("reseed_running_cell") is False,
    )
    if not all(required):
        raise L2CosineExecutionPolicyError("L2_COSINE_EXECUTION_CONTRACT_MISMATCH")
    try:
        kappas = tuple(float(value) for value in e4["kappa_grid"])
        maximum_rounds = int(limits["maximum_outer_rounds"])
        blocks = {
            name: int(separator[name])
            for name in ("source_block", "target_block", "exact_batch", "maximum_added_per_source")
        }
    except (KeyError, TypeError, ValueError) as error:
        raise L2CosineExecutionPolicyError("INVALID_L2_COSINE_EXECUTION_LIMIT") from error
    if kappas != E4_KAPPAS or maximum_rounds != 12 or min(blocks.values()) < 1:
        raise L2CosineExecutionPolicyError("L2_COSINE_EXECUTION_CONTRACT_MISMATCH")
    amount_columns = _column_range(geometry.get("amount_columns"), "L2_COSINE_AMOUNT_COLUMNS_INVALID")
    role_columns = _column_range(geometry.get("role_columns"), "L2_COSINE_ROLE_COLUMNS_INVALID")
    return L2CosineExecutionPolicy(
        policy_path=path,
        kappa_grid=kappas,
        acceptance_policy_id=POLICY_ID,
        scaled_global_lp_gap_tolerance=_exact_number(
            certificate.get("scaled_global_lp_gap_tolerance"), 1e-5, "L2_COSINE_ACCEPTANCE_TOLERANCE_MISMATCH"
        ),
        cupdlpx_call_seconds=_exact_number(limits.get("cupdlpx_call_seconds"), 600.0, "L2_COSINE_CALL_LIMIT_MISMATCH"),
        cupdlpx_working_tolerance=_exact_number(
            limits.get("cupdlpx_working_tolerance"), 1e-10, "L2_COSINE_WORKING_TOLERANCE_MISMATCH"
        ),
        maximum_outer_rounds=maximum_rounds,
        cell_wall_seconds=_exact_number(limits.get("cell_wall_seconds"), 72000.0, "L2_COSINE_CELL_LIMIT_MISMATCH"),
        maximum_warm_delta_kappa=_exact_number(
            warm.get("maximum_delta_kappa"), 0.3, "L2_COSINE_WARM_DELTA_MISMATCH"
        ),
        amount_columns=amount_columns,
        role_columns=role_columns,
        **blocks,
    )
