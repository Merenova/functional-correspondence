"""Complete blockwise separation for the item-profile cost geometry.

Scientific costs use the registered adjacent-leaf float64 reduction, byte-for-
byte equivalent to profile_retrieval._exact_cost_matrix(kind='energy'). GEMM
only rejects provably nonviolating pairs using an outward roundoff envelope.
Every potentially violating omitted edge is evaluated with canonical exact K.
No sketch or approximate nearest-neighbor index participates in certification.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from numba import njit
except ImportError:

    def njit(*args, **kwargs):
        return lambda function: function


def integer_residual(benefit, f, g, fl, gl):
    """Exact dyadic sum, rounded only once for reporting (its sign is exact)."""
    pairs = [float(x).as_integer_ratio() for x in (benefit, -f, -g, -fl, -gl)]
    shifts = [den.bit_length() - 1 for _, den in pairs]
    exponent = max(shifts)
    numerator = sum(
        num << (exponent - shift) for (num, _), shift in zip(pairs, shifts, strict=True)
    )
    return numerator / (1 << exponent)


@dataclass(frozen=True)
class SeparationResult:
    source_count: int
    target_count: int
    pairs_covered: int
    omitted_pairs_covered: int
    exact_pairs_evaluated: int
    violations: int
    rows: np.ndarray
    columns: np.ndarray
    costs: np.ndarray
    maximum_omitted_violation: float
    seconds: float
    peak_temporary_bytes: int
    status: str
    coverage: str = "EXACT_FULL_UNIVERSE"
    violation_count_semantics: str = "EXHAUSTIVE_OMITTED_EDGE_COUNT"
    maximum_is_global: bool = True
    cartesian_coverage_declaration: str = "ALL_CARTESIAN_BLOCKS_SCANNED"
    exact_sign_fallbacks: int = 0


def _known_csr(rows, columns, n, m):
    r, c = np.asarray(rows), np.asarray(columns)
    if r.shape != c.shape or r.ndim != 1:
        raise ValueError("invalid working set")
    if r.size and (
        not np.issubdtype(r.dtype, np.integer) or not np.issubdtype(c.dtype, np.integer)
    ):
        raise ValueError("working-set coordinates must be integers")
    if np.any(r < 0) or np.any(r >= n) or np.any(c < 0) or np.any(c >= m):
        raise ValueError("working-set coordinate outside inventory")
    order = np.lexsort((c, r))
    r, c = r[order].astype(np.int64), c[order].astype(np.int64)
    if r.size > 1 and np.any((r[1:] == r[:-1]) & (c[1:] == c[:-1])):
        raise ValueError("duplicate working-set edge")
    ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=n))]
    return ptr, c
