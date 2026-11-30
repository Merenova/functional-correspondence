"""Image-model full-universe solver policy for the unified L1-TV transport path."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class D1AL1TVExecutionPolicy:
    """Kappa grid and solver settings of the complete defined-role LP."""

    kappa_grid: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    cupdlpx_call_seconds: float = 300.0
    cupdlpx_working_tolerance: float = 1e-6
    global_gap_tolerance: str = "1e-6"
    pot_initial_iteration_budget: int = 1_000_000


__all__ = ["D1AL1TVExecutionPolicy"]
