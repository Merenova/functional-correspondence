"""Deterministic two-stage sparse partial and balanced optimal transport."""

# SciPy/OSQP result records and sparse matrices expose dynamic third-party types.
# pyright: reportAny=false, reportExplicitAny=false, reportUnknownArgumentType=false
# pyright: reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnnecessaryIsInstance=false
# pyright: reportUnreachable=false

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, cast


def _positive(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{field} must be finite and positive")
    return result


def _positive_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _nonnegative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


@dataclass(frozen=True, slots=True)
class TransportSolverSettings:
    """Complete registered numerical contract for both optimization stages."""

    primary_tolerance: float = 1e-8
    optimal_face_tolerance: float = 1e-7
    canonical_tolerance: float = 1e-9
    osqp_certificate_tolerance: float = 1e-8
    max_iterations: int = 20_000
    highs_method: Literal["highs-ds"] = "highs-ds"
    highs_presolve: bool = True
    highs_face_certification_tolerance: float = 1e-10
    osqp_adaptive_rho: bool = True
    osqp_adaptive_rho_interval: int = 25
    osqp_adaptive_rho_tolerance: float = 5.0
    osqp_polishing: bool = True
    osqp_scaling: int = 10
    osqp_rho: float = 0.1
    osqp_sigma: float = 1e-6
    osqp_alpha: float = 1.6
    osqp_fallback_scaling: int = 0
    osqp_fallback_rho: float = 0.001
    osqp_check_termination_interval: int = 25
    osqp_certification_iterations: int = 100
    osqp_diagnostic_iterations: int = 100
    # The active-set repair kernel borrowed osqp_diagnostic_iterations, but the
    # two consumers want opposite budgets: the diagnostic OSQP blocks need a
    # large one, while LSMR repair is actively harmed by it (normr flat to 0.1%
    # over a 10x increase while conda rises an order of magnitude and negative
    # entries accumulate).  Give repair its own budget.
    active_set_repair_iterations: int = 100
    osqp_primal_infeasibility_tolerance: float = 1e-10
    osqp_dual_infeasibility_tolerance: float = 1e-10
    canonical_mantissa_bits: int = 32
    algorithm_version: int = 2

    def __post_init__(self) -> None:
        for field in (
            "primary_tolerance",
            "optimal_face_tolerance",
            "canonical_tolerance",
            "osqp_certificate_tolerance",
            "highs_face_certification_tolerance",
            "osqp_primal_infeasibility_tolerance",
            "osqp_dual_infeasibility_tolerance",
            "osqp_rho",
            "osqp_sigma",
            "osqp_alpha",
            "osqp_fallback_rho",
        ):
            object.__setattr__(self, field, _positive(getattr(self, field), field))
        for field in (
            "max_iterations",
            "osqp_adaptive_rho_interval",
            "osqp_check_termination_interval",
            "osqp_certification_iterations",
            "osqp_diagnostic_iterations",
            "active_set_repair_iterations",
            "canonical_mantissa_bits",
            "algorithm_version",
        ):
            object.__setattr__(self, field, _positive_int(getattr(self, field), field))
        for field in ("osqp_scaling", "osqp_fallback_scaling"):
            object.__setattr__(self, field, _nonnegative_int(getattr(self, field), field))
        if self.highs_method != "highs-ds":
            raise ValueError("the registered primary method is scipy HiGHS dual simplex")
        if not 1e-10 <= self.primary_tolerance <= 1e-7:
            raise ValueError("HiGHS feasibility tolerance must lie in [1e-10, 1e-7]")
        if not 1e-10 <= self.highs_face_certification_tolerance <= self.primary_tolerance:
            raise ValueError("HiGHS face certification tolerance must be supported and tighter")
        if self.optimal_face_tolerance < self.primary_tolerance:
            raise ValueError("optimal face tolerance cannot be tighter than primary feasibility")
        if self.canonical_tolerance > 1e-6:
            raise ValueError("canonical tolerance must not exceed 1e-6")
        if self.osqp_certificate_tolerance > 1e-6:
            raise ValueError("OSQP certificate tolerance must not exceed 1e-6")
        if (
            self.osqp_primal_infeasibility_tolerance > self.canonical_tolerance
            or self.osqp_dual_infeasibility_tolerance > self.canonical_tolerance
        ):
            raise ValueError("OSQP infeasibility tolerances cannot exceed canonical tolerance")
        if not isinstance(self.highs_presolve, bool):
            raise TypeError("highs_presolve must be a bool")
        object.__setattr__(
            self,
            "osqp_adaptive_rho_tolerance",
            _positive(self.osqp_adaptive_rho_tolerance, "osqp_adaptive_rho_tolerance"),
        )
        if not isinstance(self.osqp_adaptive_rho, bool) or not self.osqp_adaptive_rho:
            raise ValueError("registered OSQP uses deterministic interval-based rho adaptation")
        if not isinstance(self.osqp_polishing, bool) or not self.osqp_polishing:
            raise ValueError("canonical OSQP requires polishing")
        if self.osqp_adaptive_rho_tolerance < 1.0:
            raise ValueError("OSQP adaptive rho tolerance must be at least one")
        if not 0.0 < self.osqp_alpha < 2.0:
            raise ValueError("OSQP alpha must lie strictly between zero and two")
        if self.osqp_check_termination_interval > self.max_iterations:
            raise ValueError("OSQP termination interval cannot exceed max iterations")
        if self.osqp_certification_iterations > self.max_iterations:
            raise ValueError("OSQP certification iterations cannot exceed max iterations")
        if self.osqp_diagnostic_iterations > self.max_iterations:
            raise ValueError("OSQP diagnostic iterations cannot exceed max iterations")
        if self.canonical_mantissa_bits > 52:
            raise ValueError("canonical mantissa bits cannot exceed float64 precision")
        if 2.0 ** (-self.canonical_mantissa_bits) > self.canonical_tolerance:
            raise ValueError("canonical mantissa normalization must be finer than tolerance")
        if self.algorithm_version != 2:
            raise ValueError("unsupported transport solver algorithm version")

    def canonical_object(self) -> dict[str, object]:
        return {
            "algorithm_version": self.algorithm_version,
            "canonical_mantissa_bits": self.canonical_mantissa_bits,
            "canonical_tolerance": self.canonical_tolerance.hex(),
            "highs_method": self.highs_method,
            "highs_face_certification_tolerance": self.highs_face_certification_tolerance.hex(),
            "highs_presolve": self.highs_presolve,
            "max_iterations": self.max_iterations,
            "optimal_face_tolerance": self.optimal_face_tolerance.hex(),
            "osqp_adaptive_rho": self.osqp_adaptive_rho,
            "osqp_adaptive_rho_interval": self.osqp_adaptive_rho_interval,
            "osqp_adaptive_rho_tolerance": self.osqp_adaptive_rho_tolerance.hex(),
            "osqp_check_termination_interval": self.osqp_check_termination_interval,
            "osqp_certificate_tolerance": self.osqp_certificate_tolerance.hex(),
            "osqp_certification_iterations": self.osqp_certification_iterations,
            "osqp_diagnostic_iterations": self.osqp_diagnostic_iterations,
            "active_set_repair_iterations": self.active_set_repair_iterations,
            "osqp_dual_infeasibility_tolerance": (self.osqp_dual_infeasibility_tolerance.hex()),
            "osqp_polishing": self.osqp_polishing,
            "osqp_rho": self.osqp_rho.hex(),
            "osqp_sigma": self.osqp_sigma.hex(),
            "osqp_alpha": self.osqp_alpha.hex(),
            "osqp_fallback_scaling": self.osqp_fallback_scaling,
            "osqp_fallback_rho": self.osqp_fallback_rho.hex(),
            "osqp_primal_infeasibility_tolerance": (self.osqp_primal_infeasibility_tolerance.hex()),
            "osqp_scaling": self.osqp_scaling,
            "primary_tolerance": self.primary_tolerance.hex(),
        }

    @classmethod
    def from_object(cls, value: object) -> TransportSolverSettings:
        if not isinstance(value, dict):
            raise ValueError("solver settings must be an object")
        raw = cast(dict[str, object], value)
        expected = {
            "algorithm_version",
            "canonical_mantissa_bits",
            "canonical_tolerance",
            "highs_method",
            "highs_face_certification_tolerance",
            "highs_presolve",
            "max_iterations",
            "optimal_face_tolerance",
            "osqp_adaptive_rho",
            "osqp_adaptive_rho_interval",
            "osqp_adaptive_rho_tolerance",
            "osqp_check_termination_interval",
            "osqp_certificate_tolerance",
            "osqp_certification_iterations",
            "osqp_diagnostic_iterations",
            "active_set_repair_iterations",
            "osqp_dual_infeasibility_tolerance",
            "osqp_polishing",
            "osqp_rho",
            "osqp_sigma",
            "osqp_alpha",
            "osqp_fallback_scaling",
            "osqp_fallback_rho",
            "osqp_primal_infeasibility_tolerance",
            "osqp_scaling",
            "primary_tolerance",
        }
        if set(raw) != expected:
            raise ValueError("solver settings schema mismatch")
        return cls(
            primary_tolerance=float.fromhex(cast(str, raw["primary_tolerance"])),
            optimal_face_tolerance=float.fromhex(cast(str, raw["optimal_face_tolerance"])),
            canonical_tolerance=float.fromhex(cast(str, raw["canonical_tolerance"])),
            osqp_certificate_tolerance=float.fromhex(
                cast(str, raw["osqp_certificate_tolerance"])
            ),
            max_iterations=cast(int, raw["max_iterations"]),
            highs_method=cast(Literal["highs-ds"], raw["highs_method"]),
            highs_face_certification_tolerance=float.fromhex(
                cast(str, raw["highs_face_certification_tolerance"])
            ),
            highs_presolve=cast(bool, raw["highs_presolve"]),
            osqp_adaptive_rho=cast(bool, raw["osqp_adaptive_rho"]),
            osqp_adaptive_rho_interval=cast(int, raw["osqp_adaptive_rho_interval"]),
            osqp_adaptive_rho_tolerance=float.fromhex(
                cast(str, raw["osqp_adaptive_rho_tolerance"])
            ),
            osqp_polishing=cast(bool, raw["osqp_polishing"]),
            osqp_scaling=cast(int, raw["osqp_scaling"]),
            osqp_check_termination_interval=cast(int, raw["osqp_check_termination_interval"]),
            osqp_certification_iterations=cast(int, raw["osqp_certification_iterations"]),
            osqp_diagnostic_iterations=cast(int, raw["osqp_diagnostic_iterations"]),
            active_set_repair_iterations=cast(int, raw["active_set_repair_iterations"]),
            osqp_rho=float.fromhex(cast(str, raw["osqp_rho"])),
            osqp_sigma=float.fromhex(cast(str, raw["osqp_sigma"])),
            osqp_alpha=float.fromhex(cast(str, raw["osqp_alpha"])),
            osqp_fallback_scaling=cast(int, raw["osqp_fallback_scaling"]),
            osqp_fallback_rho=float.fromhex(cast(str, raw["osqp_fallback_rho"])),
            osqp_primal_infeasibility_tolerance=float.fromhex(
                cast(str, raw["osqp_primal_infeasibility_tolerance"])
            ),
            osqp_dual_infeasibility_tolerance=float.fromhex(
                cast(str, raw["osqp_dual_infeasibility_tolerance"])
            ),
            canonical_mantissa_bits=cast(int, raw["canonical_mantissa_bits"]),
            algorithm_version=cast(int, raw["algorithm_version"]),
        )
