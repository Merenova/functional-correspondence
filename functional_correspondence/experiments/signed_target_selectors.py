"""Signed-target test (section 3.3): discovery, exact joint evaluation, and publication."""

from __future__ import annotations

import math

import numpy as np
import torch


def cka(left, right):
    x, z = left - left.mean(0), right - right.mean(0)
    if not torch.isfinite(x).all() or not torch.isfinite(z).all():
        raise ValueError("NONFINITE_REPRESENTATION")
    a, b = torch.linalg.matrix_norm(x.T @ x), torch.linalg.matrix_norm(z.T @ z)
    if a == 0 or b == 0:
        raise ValueError("UNDEFINED_ZERO_CENTERED_REPRESENTATION")
    score = float((x.T @ z).square().sum() / (a * b))
    if 1 < score <= math.nextafter(1.0, math.inf):
        score = 1.0
    if not np.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("INVALID_CKA_SCORE")
    return score


def maximum_support(scores, active):
    """Exact computed ties, including an all-zero maximum; no hidden rejection."""
    if not active or any(scores[s] is None or not np.isfinite(scores[s]) for s in active):
        raise ValueError("UNDEFINED_MAXIMUM_SCORE_SET")
    best = max(scores[s] for s in active)
    return [s for s in active if scores[s] == best]
