"""Opt-in global LP gap policy. No QP or canonical acceptance conditions.

The final binary64 primal and the dot products are checked as exact dyadics.
Global dual coverage is provided by the existing exact separation implementation.
"""

import os
from fractions import Fraction

import numpy as np

# Acceptance tolerance on the SCALED global LP gap, as an exact integer
# reciprocal so the gate stays a rational comparison (gap * RECIPROCAL <= scale)
# and never a float one. 10_000_000 is the registered 1e-7.
#
# E4_ACCEPT_SCALED_GAP relaxes it for the weight tail. Measured cost of the
# looser gate, over three certified cells, as the worst-case share of
# transported mass the certificate leaves unpinned (drop mass from the
# lowest-coefficient edges first):
#       1e-7  0.07-0.11%      1e-6  0.25-0.34%
#       1e-5  0.82-1.07%      1e-4  2.7-3.5%
# 1e-5 was chosen because the slow leg is 1e-5 -> 1e-7 (13.0 h of 19.7 h for
# OLMo General weight and 9.9 h of 16.5 h for Tulu Instruction weight, both at
# kappa 0.6), while 1e-4 -> 1e-5 costs only 0-2.3 h. So
# 1e-5 buys nearly all the wall clock 1e-4 would, at a third of the uncertainty.
_TOLERANCES = {"1e-7": 10_000_000, "1e-6": 1_000_000, "1e-5": 100_000, "1e-4": 10_000}
_REQUESTED = os.environ.get("E4_ACCEPT_SCALED_GAP", "1e-7").strip()
if _REQUESTED not in _TOLERANCES:
    raise ValueError(
        f"E4_ACCEPT_SCALED_GAP must be one of {sorted(_TOLERANCES)}; got {_REQUESTED!r}"
    )
TOLERANCE = _REQUESTED
RECIPROCAL = _TOLERANCES[_REQUESTED]

# Optional mode: pin each rung at its BEST ACHIEVED bound instead of discarding
# it for missing the registered tolerance.  POLICY/TOLERANCE strings are not
# changed by it; every ungated record carries
# ``within_registered_tolerance=False`` plus its achieved gap so it can never be
# read as a within-tolerance certificate.
GATE_DISABLED = os.environ.get("E4_DISABLE_ACCEPT_GATE", "").strip() == "1"

POLICY = f"user-global-LP-gap-only/scale-aware-{TOLERANCE}/v1"
LABEL = f"scale-aware {TOLERANCE} global-LP-gap-certified coupling."


def repair_primal(a, b, r, c, flow):
    """Downscale only; conservative nonnegative summation bounds, then audit."""
    x = np.asarray(flow, dtype=np.float64).copy()
    if not np.isfinite(x).all() or not all(np.isfinite(z).all() for z in (a, b)):
        raise ValueError("NONFINITE_PRIMAL")
    if np.any(a < 0) or np.any(b < 0):
        raise ValueError("NEGATIVE_CAPACITY")
    x = np.maximum(x, 0)
    for index, cap in ((r, a), (c, b)):
        degree = np.bincount(index, minlength=len(cap))
        error = degree * np.finfo(float).eps
        if np.any(error >= 0.5):
            raise ValueError("SUMMATION_RANGE_EXCEEDED")
        upper = np.nextafter(
            np.bincount(index, weights=x, minlength=len(cap)) / (1 - error), np.inf
        )
        factor = np.ones(len(cap))
        bad = upper > cap
        factor[bad] = np.maximum(0, np.nextafter(cap[bad] / upper[bad], 0))
        x = np.maximum(0, np.nextafter(x * factor[index], 0))
    return x


def repair_working_dual(f, g, r, c, benefit):
    u, v = np.maximum(f, 0).copy(), np.maximum(g, 0).copy()
    delta = np.zeros(len(u))
    residual_upper = np.nextafter(np.nextafter(benefit - u[r], np.inf) - v[c], np.inf)
    np.maximum.at(delta, r, residual_upper)
    u = np.where(u + delta > 0, np.nextafter(u + delta, np.inf), 0.0)
    return u, v


def check_coverage(scan, n, m, working_size):
    if not (
        scan.coverage == "EXACT_FULL_UNIVERSE"
        and scan.source_count == n
        and scan.target_count == m
        and scan.pairs_covered == n * m
        and scan.omitted_pairs_covered == n * m - working_size
        and scan.maximum_is_global
        and scan.violation_count_semantics == "EXHAUSTIVE_OMITTED_EDGE_COUNT"
        and scan.cartesian_coverage_declaration == "ALL_CARTESIAN_BLOCKS_SCANNED"
        and scan.status in ("CERTIFIED_NO_VIOLATION", "VIOLATIONS_FOUND")
        and np.isfinite(scan.maximum_omitted_violation)
        and scan.maximum_omitted_violation >= 0
        and ((scan.violations == 0) == (scan.status == "CERTIFIED_NO_VIOLATION"))
        and ((scan.violations == 0) == (scan.maximum_omitted_violation == 0))
    ):
        raise ValueError("INCOMPLETE_OR_INVALID_GLOBAL_EVIDENCE")


def global_dual_repair(u, v, scan, *, kappa, working_size):
    """Row-wise outward repair from the existing exact exhaustive top-k scan.

    The scanner's exact-sign residual is a compensated binary64 sum. Its stated
    16u error enclosure is bounded here by 128u times the global input magnitude;
    this also covers ranking/repair rounding. Both registered scanner backends
    retain the largest computed exact residual in EVERY violating source row
    when maximum_added_per_source >= 1. This is exhaustive exact-cost selection,
    not ANN or proposal-score search.
    A row with no returned edge has no positive omitted residual. The pad covers
    possible rounding-order reversals in the retained maximum. Working edges
    are independently checked by certify(). Zero-violation scans need no pad.
    """
    check_coverage(scan, len(u), len(v), working_size)
    if scan.violations == 0:
        return u.copy(), v.copy()
    magnitude = 1 + abs(kappa) + float(np.max(u, initial=0)) + float(np.max(v, initial=0))
    pad = np.nextafter(128 * np.finfo(float).eps * magnitude, np.inf)
    if (
        not len(scan.rows)
        or scan.rows.shape != scan.columns.shape
        or scan.rows.shape != scan.costs.shape
        or not np.isfinite(scan.costs).all()
        or np.any(scan.rows < 0)
        or np.any(scan.rows >= len(u))
        or np.any(scan.columns < 0)
        or np.any(scan.columns >= len(v))
    ):
        raise ValueError("MISSING_EXACT_ROW_MAXIMA")
    residual_upper = np.nextafter(
        np.nextafter((kappa - scan.costs) - u[scan.rows], np.inf) - v[scan.columns], np.inf
    )
    delta = np.zeros(len(u))
    np.maximum.at(delta, scan.rows, residual_upper)
    touched = np.unique(scan.rows)
    delta[touched] = np.nextafter(delta[touched] + pad, np.inf)
    repaired = u.copy()
    repaired[touched] = np.nextafter(u[touched] + delta[touched], np.inf)
    return repaired, v.copy()


def _exponent(arrays):
    return max(
        (float(x).as_integer_ratio()[1].bit_length() - 1 for z in arrays for x in z), default=0
    )


def _integers(values, shift):
    for x in values:
        num, den = float(x).as_integer_ratio()
        yield num << (shift - (den.bit_length() - 1))


def certify(a, b, r, c, benefit, flow, u, v, *, scan, scan_u, scan_v, kappa):
    """Independent integer feasibility/dot products over the scanned request.

    u/v must be obtained by global_dual_repair from the scanned request.
    Public runner saves that request, coverage, repair rule, and final u/v.
    """
    check_coverage(scan, len(a), len(b), len(r))
    expected_u, expected_v = global_dual_repair(
        scan_u, scan_v, scan, kappa=kappa, working_size=len(r)
    )
    if not np.array_equal(u, expected_u) or not np.array_equal(v, expected_v):
        raise ValueError("GLOBAL_REPAIR_REQUEST_MISMATCH")
    return _certify_feasible_bounds(a, b, r, c, benefit, flow, u, v)


def _certify_feasible_bounds(a, b, r, c, benefit, flow, u, v):
    """Integer gate only. Caller MUST independently establish global dual validity.

    Kept private: working-edge feasibility does not prove global validity.
    Public entry points validate exact scan/transfer proof.
    """
    if not all(np.isfinite(z).all() for z in (a, b, benefit, flow, u, v)):
        raise ValueError("NONFINITE_CERTIFICATE")
    if any(np.any(z < 0) for z in (a, b, flow, u, v)):
        raise ValueError("NEGATIVE_PRIMAL_OR_DUAL")
    if r.shape != c.shape or r.shape != flow.shape or benefit.shape != flow.shape:
        raise ValueError("INVALID_COO_SHAPE")
    if np.any(r < 0) or np.any(r >= len(a)) or np.any(c < 0) or np.any(c >= len(b)):
        raise ValueError("INVALID_COO_INDEX")
    ms = _exponent((a, b, flow))
    cs = _exponent((benefit, u, v))
    ia, ib = list(_integers(a, ms)), list(_integers(b, ms))
    iu, iv = list(_integers(u, cs)), list(_integers(v, cs))
    rows, cols = [0] * len(a), [0] * len(b)
    lower = 0
    for row, col, mass, value in zip(
        r, c, _integers(flow, ms), _integers(benefit, cs), strict=True
    ):
        rows[row] += mass
        cols[col] += mass
        lower += mass * value
        if iu[row] + iv[col] < value:
            raise ValueError("WORKING_LP_DUAL_INFEASIBLE")
    re = max([0] + [x - y for x, y in zip(rows, ia, strict=True)])
    ce = max([0] + [x - y for x, y in zip(cols, ib, strict=True)])
    if re or ce:
        raise ValueError("FINAL_SAVED_PRIMAL_INFEASIBLE")
    upper = sum(x * y for x, y in zip(ia, iu, strict=True)) + sum(
        x * y for x, y in zip(ib, iv, strict=True)
    )
    denominator = 1 << (ms + cs)
    gap = upper - lower
    scale = denominator + max(abs(lower), abs(upper))
    # Exact rational comparison to the explicitly requested decimal tolerance.
    within = gap >= 0 and gap * RECIPROCAL <= scale
    passed = (gap >= 0) if GATE_DISABLED else within
    return dict(
        policy_id=POLICY,
        acceptance_tolerance=TOLERANCE,
        accepted=bool(passed),
        within_registered_tolerance=bool(within),
        acceptance_gate="DISABLED_PINNED_AT_BEST_ACHIEVED_BOUND" if GATE_DISABLED else "ENFORCED",
        label=(
            LABEL
            if within
            else (
                "UNGATED pin at best achieved bound; NOT within the registered tolerance."
                if passed
                else None
            )
        ),
        status="ACCEPTED" if passed else "UNFINISHED",
        minimum_L2_canonical_claim=False,
        LB=float(Fraction(lower, denominator)),
        UB=float(Fraction(upper, denominator)),
        global_LP_gap=float(Fraction(gap, denominator)),
        scaled_global_LP_gap=float(Fraction(gap, scale)),
        exact_primal_feasible=True,
        max_row_violation=0.0,
        max_column_violation=0.0,
        full_universe_status="COMPLETE_EXACT_GLOBAL_LP_BOUND",
        omitted_QP_zero_is_gate=False,
    )
