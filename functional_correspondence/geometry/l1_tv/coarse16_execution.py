"""Fail-closed execution policy for the coarse K=16 L1-TV geometry family.

FORK, not a widening, of :mod:`functional_correspondence.geometry.l1_tv.execution`.
``load_l1_tv_e4_execution_policy`` there hardcodes ``geometry.id == GEOMETRY_ID``
(the fine geometry).  This module hardcodes the coarse family id instead and adds
the coarse-only checks.  Nothing here is imported by, or imports for reuse into,
``execution.py``; the two loaders share no state beyond both reading the
same YAML/npz primitives with the standard library and ``mechanism_
correspondence_min.geometry.l1_tv.coarse16_partition``.

Two coarse partition arms exist, with different admissibility for a primary
cross-lens contrast (policy file, ``coarse_atomization.arms``):

* ``contiguous_k16`` -- ``PRIMARY_STRUCTURAL_GEOMETRY``, lens-invariant,
  admissible.
* ``balanced_tv_kmedoids_defined_only_v1`` -- ``PARTITION_SENSITIVITY_ONLY``,
  lens-dependent, NOT admissible for a primary cross-lens contrast.  This
  module enforces the admissibility rule but does not by itself decide
  whether an arm's data exists on disk.

A cell's two endpoints (``base``, ``sft``) are aggregated from two distinct
fine bank files but share the partition arm, the partition itself, the
aggregation rule and ``K``.  This module therefore resolves one geometry per
(pairing, lens, endpoint role), mirroring how a fine transport problem already
has two distinct sides.  A cell-level caller (the coarse wiring entry point)
is responsible for loading both endpoints and checking that they agree before
treating them as the two sides of one problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import yaml

from functional_correspondence.geometry.l1_tv.amount_role_cost import E4_KAPPAS
from functional_correspondence.geometry.l1_tv.coarse16_partition import (
    COARSE_GEOMETRY_ID,
    CoarsePartition,
    CoarsePartitionUnavailable,
    load_partition,
)

EXPERIMENT_ID: Final = "l1_tv_unified_dfunc_coarse16_v1"
POLICY_ID: Final = "user-global-LP-gap-only/scale-aware-1e-5/v1"
K_COARSE: Final = 16

# The family id is the coarse geometry family; imported from the module that
# actually derives coarse partitions and banks so this loader can never drift
# from it under a separate literal.
FAMILY_ID: Final = COARSE_GEOMETRY_ID

# There is exactly one implemented aggregation rule (sum the first-order effects,
# then reduce), so this is a closed literal, not a caller-suppliable value.
AGGREGATION_RULE_ID: Final = "option_a_sum_first_order_effects_then_reduce"

PRIMARY_ARM_ID: Final = "contiguous_k16"
SENSITIVITY_ONLY_ARM_ID: Final = "balanced_tv_kmedoids_defined_only_v1"

# Each arm's pinned CoarsePartition.kind, per coarse16_partition.py: contiguous_k16
# is built by derive_contiguous_partition (kind "contiguous"); the balanced
# k-medoids arm is built by derive_balanced_tv_kmedoids_partition, which
# publishes kind "similar_role" (it reuses that partition-kind tag, only its
# distinct ``rule`` string and ``device_backend`` actually distinguish it from
# the earlier similar_role_defined_only_v2 rule).
_ARM_PARTITION_KIND: Final[dict[str, str]] = {
    PRIMARY_ARM_ID: "contiguous",
    SENSITIVITY_ONLY_ARM_ID: "similar_role",
}

# The registered arm policy (configs/coupling_weight.yaml,
# coarse_atomization.arms).  Read from the policy file at load time *and*
# asserted against these literals.
_EXPECTED_ARM_POLICY: Final[dict[str, dict[str, object]]] = {
    PRIMARY_ARM_ID: {
        "role": "PRIMARY_STRUCTURAL_GEOMETRY",
        "lens_invariant_partition": True,
        "allowed_for_primary_cross_lens_contrast": True,
    },
    SENSITIVITY_ONLY_ARM_ID: {
        "role": "PARTITION_SENSITIVITY_ONLY",
        "lens_invariant_partition": False,
        "allowed_for_primary_cross_lens_contrast": False,
    },
}


class L1TVCoarse16ExecutionPolicyError(RuntimeError):
    """The coarse-16 execution policy file is absent or inconsistent."""


def _exact_number(value: object, expected: float, state: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise L1TVCoarse16ExecutionPolicyError(state) from error
    if not np.isfinite(result) or result != expected:
        raise L1TVCoarse16ExecutionPolicyError(state)
    return result


@dataclass(frozen=True, slots=True)
class L1TVCoarse16ExecutionPolicy:
    """The policy shared by every cell, endpoint, and arm."""

    policy_path: Path
    family_id: str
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
            raise L1TVCoarse16ExecutionPolicyError("TARGET_KAPPA_OUTSIDE_FROZEN_GRID")
        donors = tuple(
            float(value)
            for value in certified_kappas
            if float(value) in self.kappa_grid
            and float(value) < target
            and target - float(value) <= self.maximum_warm_delta_kappa + 1e-15
        )
        return max(donors) if donors else None

    def assert_admissible_for_primary_cross_lens_contrast(self, partition_arm_id: str) -> None:
        """Refuse an arm that the policy marks unfit for a primary contrast."""

        policy = _EXPECTED_ARM_POLICY.get(partition_arm_id)
        if policy is None:
            raise L1TVCoarse16ExecutionPolicyError("COARSE16_UNKNOWN_PARTITION_ARM_ID")
        if not policy["allowed_for_primary_cross_lens_contrast"]:
            raise L1TVCoarse16ExecutionPolicyError(
                "COARSE16_PARTITION_ARM_NOT_ADMISSIBLE_FOR_PRIMARY_CROSS_LENS_CONTRAST"
            )


def load_l1_tv_e4_coarse16_execution_policy(
    policy_path: Path,
) -> L1TVCoarse16ExecutionPolicy:
    """Load the registered coarse policy and reject any incomplete or altered configuration."""

    path = policy_path.resolve()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        geometry = raw["geometry"]
        coarse_atomization = raw["coarse_atomization"]
        e4 = raw["e4"]
        certificate = e4["certificate"]
        limits = e4["execution_limits"]
        warm = e4["kappa_warm_start"]
        arms = coarse_atomization["arms"]
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise L1TVCoarse16ExecutionPolicyError("INVALID_COARSE16_EXECUTION_POLICY") from error

    def _arm(arm_id: str) -> dict[str, object]:
        value = arms.get(arm_id)
        if not isinstance(value, dict):
            raise L1TVCoarse16ExecutionPolicyError("COARSE16_EXECUTION_CONTRACT_MISMATCH")
        return value

    arm_checks = []
    for arm_id, expected in _EXPECTED_ARM_POLICY.items():
        arm = _arm(arm_id)
        arm_checks.extend(
            (
                arm.get("role") == expected["role"],
                arm.get("lens_invariant_partition") == expected["lens_invariant_partition"],
                arm.get("allowed_for_primary_cross_lens_contrast")
                == expected["allowed_for_primary_cross_lens_contrast"],
            )
        )

    required = (
        raw.get("experiment_id") == EXPERIMENT_ID,
        geometry.get("family_id") == FAMILY_ID,
        # The family id must never double as an "id" a fine-shaped loader
        # would accept: it is a distinct key (family_id, not id) by design.
        "id" not in geometry,
        coarse_atomization.get("K") == K_COARSE,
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
        all(arm_checks),
    )
    if not all(required):
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_EXECUTION_CONTRACT_MISMATCH")

    try:
        kappas = tuple(float(value) for value in e4["kappa_grid"])
        maximum_rounds = int(limits["maximum_outer_rounds"])
    except (KeyError, TypeError, ValueError) as error:
        raise L1TVCoarse16ExecutionPolicyError("INVALID_COARSE16_EXECUTION_LIMIT") from error
    if kappas != E4_KAPPAS or maximum_rounds != 12:
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_EXECUTION_CONTRACT_MISMATCH")

    return L1TVCoarse16ExecutionPolicy(
        policy_path=path,
        family_id=str(geometry["family_id"]),
        kappa_grid=kappas,
        acceptance_policy_id=POLICY_ID,
        scaled_global_lp_gap_tolerance=_exact_number(
            certificate.get("scaled_global_lp_gap_tolerance"),
            1e-5,
            "COARSE16_ACCEPTANCE_TOLERANCE_MISMATCH",
        ),
        cupdlpx_call_seconds=_exact_number(
            limits.get("cupdlpx_call_seconds"), 600.0, "COARSE16_CALL_LIMIT_MISMATCH"
        ),
        cupdlpx_working_tolerance=_exact_number(
            limits.get("cupdlpx_working_tolerance"),
            1e-10,
            "COARSE16_WORKING_TOLERANCE_MISMATCH",
        ),
        maximum_outer_rounds=maximum_rounds,
        cell_wall_seconds=_exact_number(
            limits.get("cell_wall_seconds"), 72000.0, "COARSE16_CELL_LIMIT_MISMATCH"
        ),
        maximum_warm_delta_kappa=_exact_number(
            warm.get("maximum_delta_kappa"), 0.3, "COARSE16_WARM_DELTA_MISMATCH"
        ),
    )


@dataclass(frozen=True, slots=True)
class L1TVCoarse16EndpointGeometry:
    """One (pairing, lens, endpoint role, arm)'s resolved coarse geometry."""

    pairing_id: str
    lens: str
    endpoint_role: str
    partition_arm_id: str
    repository: str
    revision: str
    partition_path: Path
    coarse_bank_path: Path
    aggregation_rule_id: str
    k: int


def _load_endpoint_identity_registry(
    scientific_config_path: Path, *, pairing_id: str, endpoint_role: str
) -> tuple[str, str]:
    try:
        raw = yaml.safe_load(scientific_config_path.read_text(encoding="utf-8"))
        edge = raw["models"]["edges"][pairing_id][endpoint_role]
        repository, revision = str(edge["repository"]), str(edge["revision"])
    except (OSError, KeyError, TypeError, yaml.YAMLError) as error:
        raise L1TVCoarse16ExecutionPolicyError(
            "COARSE16_REFERENCE_ENDPOINT_REGISTRY_UNAVAILABLE"
        ) from error
    if not repository or not revision:
        raise L1TVCoarse16ExecutionPolicyError(
            "COARSE16_REFERENCE_ENDPOINT_REGISTRY_UNAVAILABLE"
        )
    return repository, revision


def load_l1_tv_e4_coarse16_endpoint_geometry(
    *,
    pairing_id: str,
    lens: str,
    endpoint_role: str,
    partition_arm_id: str,
    repository: str,
    revision: str,
    scientific_config_path: Path,
    partition_path: Path,
    expected_fine_atom_count: int,
    expected_reference_endpoint_id: str | None,
    coarse_bank_path: Path,
) -> L1TVCoarse16EndpointGeometry:
    """Resolve one endpoint's coarse partition and bank and check they are usable.

    ``expected_fine_atom_count`` must come from a source independent of the
    partition itself (the documented per-architecture atom count, or an
    independently loaded model config).  ``expected_reference_endpoint_id`` is
    ``None`` for ``contiguous_k16`` (no per-endpoint data used) and the exact
    reference string (``"<pairing_id>__<lens>:<base|sft>"``) for the balanced arm.
    """

    if endpoint_role not in ("base", "sft"):
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_ENDPOINT_ROLE_INVALID")
    if lens not in ("general", "instruction"):
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_LENS_INVALID")
    expected_kind = _ARM_PARTITION_KIND.get(partition_arm_id)
    if expected_kind is None:
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_UNKNOWN_PARTITION_ARM_ID")

    registry_repository, registry_revision = _load_endpoint_identity_registry(
        scientific_config_path, pairing_id=pairing_id, endpoint_role=endpoint_role
    )
    if (
        not repository
        or not revision
        or repository != registry_repository
        or revision != registry_revision
    ):
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_REFERENCE_ENDPOINT_IDENTITY_MISMATCH")

    try:
        partition: CoarsePartition = load_partition(
            partition_path,
            expected_kind=expected_kind,  # type: ignore[arg-type]
            expected_reference_endpoint_id=expected_reference_endpoint_id,
            expected_fine_atom_count=expected_fine_atom_count,
            expected_group_size=K_COARSE,
        )
    except CoarsePartitionUnavailable as error:
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_PARTITION_UNAVAILABLE") from error
    if partition.group_size != K_COARSE:
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_K_MISMATCH")

    if not coarse_bank_path.is_file():
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_BANK_PAYLOAD_UNAVAILABLE")

    return L1TVCoarse16EndpointGeometry(
        pairing_id=pairing_id,
        lens=lens,
        endpoint_role=endpoint_role,
        partition_arm_id=partition_arm_id,
        repository=repository,
        revision=revision,
        partition_path=partition_path,
        coarse_bank_path=coarse_bank_path,
        aggregation_rule_id=AGGREGATION_RULE_ID,
        k=K_COARSE,
    )


def assert_endpoints_share_cell_identity(
    base: L1TVCoarse16EndpointGeometry, sft: L1TVCoarse16EndpointGeometry
) -> None:
    """Both sides of one cell must agree on everything but the endpoint role.

    Base and sft are aggregated from distinct fine bank files.  Every other
    field -- the partition arm, the partition itself, the aggregation rule,
    and K -- must be identical, or the two sides are not the two endpoints of
    one coarse geometry.
    """

    if (
        base.pairing_id != sft.pairing_id
        or base.lens != sft.lens
        or base.partition_arm_id != sft.partition_arm_id
        or base.partition_path != sft.partition_path
        or base.aggregation_rule_id != sft.aggregation_rule_id
        or base.k != sft.k
        or base.endpoint_role == sft.endpoint_role
    ):
        raise L1TVCoarse16ExecutionPolicyError("COARSE16_CELL_ENDPOINT_IDENTITY_MISMATCH")


__all__ = [
    "AGGREGATION_RULE_ID",
    "EXPERIMENT_ID",
    "FAMILY_ID",
    "K_COARSE",
    "POLICY_ID",
    "PRIMARY_ARM_ID",
    "SENSITIVITY_ONLY_ARM_ID",
    "L1TVCoarse16EndpointGeometry",
    "L1TVCoarse16ExecutionPolicyError",
    "L1TVCoarse16ExecutionPolicy",
    "assert_endpoints_share_cell_identity",
    "load_l1_tv_e4_coarse16_endpoint_geometry",
    "load_l1_tv_e4_coarse16_execution_policy",
]
