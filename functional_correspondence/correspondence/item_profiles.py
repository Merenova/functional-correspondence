"""Canonical float64 item-role profiles and their exact costs.

The registered role is the SIGN-SPLIT profile rho±.
A role built from raw signed effects doubles its item axis into a concatenated
positive-part block and negative-part block, so two roles that respond to the
same items with OPPOSITE sign are orthogonal (K = 1) instead of identical.
An unsigned role that squares the effects in place could not tell those two
roles apart at all.

Because ``[g]_+^2 + [-g]_+^2 == g^2`` bit for bit, the normalizer
``Z_r = sum_i g_r(x_i)^2`` and every role norm are unchanged, so K stays in
[0, 1] and the registered kappa grid still means what it meant.

``energy_item_profile`` is deliberately NOT split: its input is already squared
energy, so the sign was discarded before this module ever saw it. That is the
correct behavior for the ActDiff representation role, whose item energy is a
mean squared L2 norm and therefore has no sign to preserve.
"""

from __future__ import annotations


import numpy as np
from numpy.typing import NDArray


def _tree_sum(values: NDArray[np.float64]) -> np.float64:
    """Deterministically reduce adjacent logical leaves in binary64."""

    current = np.asarray(values, dtype=np.float64).reshape(-1).copy()
    while current.size > 1:
        pairs = current.size // 2
        next_values = np.empty(pairs + current.size % 2, dtype=np.float64)
        if pairs:
            next_values[:pairs] = current[: 2 * pairs : 2] + current[1 : 2 * pairs : 2]
        if current.size % 2:
            next_values[-1] = current[-1]
        current = next_values
    return np.float64(0.0) if current.size == 0 else current[0]
