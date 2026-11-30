"""Protected, two-stage exact removal of the planned image-model cases.

The provider accepts only the four separately stored directional plans.  It
first opens D_adj to select one global WeightDiff dose and freeze every
nonnegative-simplex/minimum-L2 fit.  Only a completely successful preparation
may materialize D_test for simultaneous exact target interventions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np


type Level = Literal["weight", "activation"]
type Direction = Literal["base_to_derivative", "derivative_to_base"]
type PlanKey = tuple[Level, Direction]


class D1AL1TVProtectedExecutionUnavailable(RuntimeError):
    """Typed protected-panel or input prerequisite failure."""

    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(state)


@dataclass(frozen=True, slots=True)
class D1AAdjustmentRuntime:
    """D_adj-only exact finite-dose runtime; it has no D_test handle."""

    weight_observed_effect: Callable[[str, str, float], np.ndarray]


@dataclass(frozen=True, slots=True)
class D1ATestRuntime:
    """D_test runtime exposed only after calibration and all fits are frozen."""

    exact_effect: Callable[[str, str, tuple[str, ...], np.ndarray], np.ndarray]


__all__ = [
    "D1AAdjustmentRuntime",
    "D1AL1TVProtectedExecutionUnavailable",
    "D1ATestRuntime",
]
