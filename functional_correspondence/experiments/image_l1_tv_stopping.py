"""One no-cutoff stopping contract for the image-model L1-TV couplings."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class D1L1TVStoppingContract:
    """Image-model solver stopping settings; they do not inherit the section 2 stopping policy."""

    cupdlpx_call_seconds: float = 300.0
    cupdlpx_working_tolerance: float = 1e-6
    global_gap_tolerance: str = "1e-6"
    pot_initial_iteration_budget: int = 1_000_000
    maximum_outer_rounds: None = None
    cell_wall_seconds: None = None


__all__ = ["D1L1TVStoppingContract"]
