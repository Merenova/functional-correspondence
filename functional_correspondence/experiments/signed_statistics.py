"""Numerical primitives for the signed-target test: conditional nulls and item CIs."""

from __future__ import annotations

import numpy as np

from functional_correspondence.inputs import derive_seed

DRAWS = 9999


def rng(label):
    return np.random.Generator(np.random.PCG64(derive_seed(1701, label)))


def tree(values):
    """Canonical adjacent FP64 tree along the last axis, independently per row."""
    current = np.asarray(values, dtype=np.float64)
    while current.shape[-1] > 1:
        n = current.shape[-1]
        following = current[..., : n - n % 2 : 2] + current[..., 1:n:2]
        current = np.concatenate((following, current[..., -1:]), axis=-1) if n % 2 else following
    return current[..., 0] if current.shape[-1] else np.zeros(current.shape[:-1])


def p_value(observed, draws, *, upper=False, exhaustive=False):
    values = np.asarray(draws, dtype=np.float64)
    if observed is None or not np.isfinite(observed) or not np.isfinite(values).all():
        return None
    if not values.size:
        raise ValueError("EMPTY_NULL_DISTRIBUTION")
    tolerance = 100 * np.finfo(np.float64).eps * abs(observed)
    count = np.count_nonzero(
        values >= observed - tolerance if upper else values <= observed + tolerance
    )
    return float(count / values.size if exhaustive else (1 + count) / (values.size + 1))


def holm(rows):
    """Keep unavailable slots in the multiplicity family, with public missing p."""
    order = sorted(
        range(len(rows)), key=lambda i: rows[i]["p_raw"] if rows[i]["p_raw"] is not None else 1.0
    )
    running = 0.0
    for rank, i in enumerate(order):
        p = rows[i]["p_raw"]
        running = max(running, min(1.0, (len(rows) - rank) * (p if p is not None else 1)))
        rows[i].update(
            p_adjusted=running if p is not None else None,
            family_size=len(rows),
            alpha=0.05,
            significant=running <= 0.05 if p is not None else None,
        )


def interval(values, *, unit, conditioning):
    values = np.asarray(values, dtype=np.float64)
    valid = int(np.isfinite(values).sum())
    result = dict(
        confidence_level=0.95,
        method="paired_percentile_linear",
        sampling_unit=unit,
        conditioning=conditioning,
        requested_replicates=len(values),
        valid_replicates=valid,
        invalid_replicates=len(values) - valid,
        ci_low=None,
        ci_high=None,
    )
    if valid != len(values) or not valid:
        result["status"] = "CI_UNAVAILABLE_UNDEFINED_REPLICATES"
    else:
        lo, hi = np.quantile(values, [0.025, 0.975], method="linear")
        result.update(
            ci_low=float(lo), ci_high=float(hi), status="DEGENERATE_CI" if lo == hi else "DEFINED"
        )
    return result


def null_summary(observed, values, *, upper=False, exhaustive=False, degenerate=False):
    values = np.asarray(values, dtype=np.float64)
    p = p_value(observed, values, upper=upper, exhaustive=exhaustive)
    defined = p is not None
    reference = np.quantile(values, [0.025, 0.975], method="linear").tolist() if defined else None
    mean = float(tree(values) / len(values)) if defined else None
    return dict(
        observed=observed if observed is not None and np.isfinite(observed) else None,
        null_mean=mean,
        observed_minus_null_mean=observed - mean if defined else None,
        null_reference_interval=reference,
        p_raw=1.0 if degenerate and defined else p,
        tail="upper" if upper else "lower",
        actual_draw_count=len(values),
        exhaustive=exhaustive,
        status=("DEGENERATE_NULL" if degenerate else "DEFINED")
        if defined
        else "UNAVAILABLE_STATISTIC",
    )
