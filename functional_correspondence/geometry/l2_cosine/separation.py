"""Complete-Cartesian exact separation for the cosine role cost.

For duals ``f, g >= 0`` the separator finds every omitted pair with a positive residual
``kappa - K(r, s) - f_r - g_s``.  A GEMM of the role energies is only a screen: a pair is
skipped only when an outward rounding bound proves ``K >= kappa - f_r - g_s``; every other
pair gets the canonical float64 cost (:meth:`CosineFactors.exact_costs`), and the sign of
its residual is exact (compensated sum, exact dyadic fallback when it is too close to 0).
Each violating source row keeps its ``maximum_added_per_source`` largest exact residuals,
the contract of :mod:`functional_correspondence.correspondence.global_lp_gap`.

Screen bound (nonnegative dot products): the GEMM and the canonical tree sum are both
within ``gamma = (w + c) eps / (1 - (w + c) eps)`` of the exact sum, ``w`` the doubled role
width and ``eps`` that of the screen dtype; ``4 gamma`` covers both paths and the quotient,
and an absolute term covers subnormal or flushed products.  The CPU reference screens raw
energies in float64 (``c = 2``, absolute ``(w + 2)`` min-subnormals); the CUDA scan screens
the normalized energies ``e / ||e||`` (``c = 8``, absolute ``4 (w + 8)`` smallest normals),
in float32 only with TF32 disabled, and only for factors whose raw energy products are normal
float64 numbers (always so for float32 effects).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.correspondence.exact_separation import (
    SeparationResult,
    _known_csr,
    integer_residual,
)
from functional_correspondence.geometry.l2_cosine.amount_role_cost import CosineFactors

CUDA_VERSION = "resident-cuda-cosine/normalized-gemm-outward-screen/canonical-tree-f64/v1"


def _two_sum(left, right):
    total = left + right
    virtual = total - left
    error = (left - (total - virtual)) + (right - virtual)
    return total, error


def certified_residual(
    benefit: NDArray[np.float64], f: NDArray[np.float64], g: NDArray[np.float64]
) -> tuple[NDArray[np.float64], int]:
    """``benefit - f - g`` with an exact sign (compensated sum, exact fallback near 0)."""

    first, e1 = _two_sum(benefit, -f)
    second, e2 = _two_sum(first, -g)
    value = second + (e1 + e2)
    magnitude = np.abs(second) + np.abs(e1) + np.abs(e2)
    bound = np.nextafter(16 * np.finfo(float).eps * magnitude + 16 * np.nextafter(0.0, 1.0), np.inf)
    ambiguous = np.flatnonzero(np.abs(value) <= bound)
    for index in ambiguous:
        value[index] = integer_residual(benefit[index], f[index], g[index], 0.0, 0.0)
    return value, int(ambiguous.size)


def _check_problem(source: CosineFactors, target: CosineFactors, f, g, kappa: float):
    if (
        source.geometry_id != target.geometry_id
        or source.kind != target.kind
        or source.energy.shape[1] != target.energy.shape[1]
        or not 0.0 < kappa < 1.0
    ):
        raise ValueError("invalid cosine separation problem")
    n, m = source.energy.shape[0], target.energy.shape[0]
    ff, gg = np.asarray(f, dtype=np.float64), np.asarray(g, dtype=np.float64)
    if (
        ff.shape != (n,)
        or gg.shape != (m,)
        or not np.all(np.isfinite(ff))
        or not np.all(np.isfinite(gg))
        or np.any(ff < 0)
        or np.any(gg < 0)
    ):
        raise ValueError("invalid cosine separation dual")
    return n, m, ff, gg


def _keep_top(rows, columns, costs, values, cap):
    """Largest ``cap`` residuals per row (ties by column)."""

    order = np.lexsort((columns, -values, rows))
    sorted_rows = rows[order]
    starts = np.r_[0, 1 + np.flatnonzero(sorted_rows[1:] != sorted_rows[:-1])]
    ranks = np.arange(order.size) - np.repeat(starts, np.diff(np.r_[starts, order.size]))
    keep = order[ranks < cap]
    return rows[keep], columns[keep], costs[keep], values[keep]


def separate_complete_cosine(
    source: CosineFactors,
    target: CosineFactors,
    f: ArrayLike,
    g: ArrayLike,
    *,
    kappa: float,
    working_rows: ArrayLike = (),
    working_columns: ArrayLike = (),
    source_block: int = 32,
    target_block: int = 2048,
    exact_batch: int = 2048,
    maximum_added_per_source: int = 16,
    use_gemm_screen: bool = True,
) -> SeparationResult:
    """CPU reference: float64 GEMM screen of raw energies, canonical exact refinement."""

    n, m, ff, gg = _check_problem(source, target, f, g, kappa)
    if min(source_block, target_block, exact_batch, maximum_added_per_source) < 1:
        raise ValueError("block sizes and the addition limit must be positive")
    tick = time.monotonic()
    width = source.energy.shape[1]
    ptr, known = _known_csr(working_rows, working_columns, n, m)
    eps = float(np.finfo(np.float64).eps)
    gamma = (width + 2) * eps / (1 - (width + 2) * eps)
    if 4 * gamma >= 1:
        raise ValueError("dimension outside certified GEMM error bound")
    subnormal = float(np.nextafter(0.0, 1.0)) * (width + 2)
    added_r, added_c, added_k = [], [], []
    violations = exact_count = sign_fallbacks = pruned = 0
    maximum = 0.0
    for i in range(0, n, source_block):
        ni = min(source_block, n - i)
        local = []
        for j in range(0, m, target_block):
            nj = min(target_block, m - j)
            if use_gemm_screen:
                dot = source.energy[i : i + ni] @ target.energy[j : j + nj].T
                if not np.all(np.isfinite(dot)) or np.any(dot < 0):
                    raise ValueError("NONFINITE_EXACT_SEPARATION_SCREEN")
                upper_dot = np.nextafter((dot + subnormal) / (1 - 4 * gamma), np.inf)
                denominator = source.norm[i : i + ni, None] * target.norm[None, j : j + nj]
                upper_cosine = np.nextafter(upper_dot / denominator, np.inf)
                lower_cost = np.nextafter(1 - np.minimum(upper_cosine, 1), -np.inf)
                bound = np.nextafter(np.nextafter(kappa - lower_cost, np.inf) - ff[i : i + ni, None], np.inf)
                bound = np.nextafter(bound - gg[None, j : j + nj], np.inf)
                possible = bound > 0
            else:
                possible = np.ones((ni, nj), dtype=bool)
            in_block = 0
            for row in range(ni):
                existing = known[ptr[i + row] : ptr[i + row + 1]]
                begin, end = np.searchsorted(existing, [j, j + nj])
                possible[row, existing[begin:end] - j] = False
                in_block += end - begin
            rr, cc = np.nonzero(possible)
            pruned += ni * nj - in_block - rr.size
            for begin in range(0, rr.size, exact_batch):
                r, c = rr[begin : begin + exact_batch] + i, cc[begin : begin + exact_batch] + j
                cost = source.exact_costs(target, r, c)
                residual, fallbacks = certified_residual(kappa - cost, ff[r], gg[c])
                sign_fallbacks += fallbacks
                exact_count += r.size
                bad = residual > 0
                count = int(np.count_nonzero(bad))
                violations += count
                if count:
                    maximum = max(maximum, float(np.max(residual[bad])))
                    local.append((r[bad], c[bad], cost[bad], residual[bad]))
            if local:
                local = [_keep_top(*map(np.concatenate, zip(*local)), maximum_added_per_source)]
        if local:
            r, c, k, _ = local[0]
            added_r.append(r)
            added_c.append(c)
            added_k.append(k)
    if pruned + exact_count != n * m - known.size:
        raise RuntimeError("cosine scan did not account for every omitted pair")
    rows = np.concatenate(added_r) if added_r else np.empty(0, dtype=np.int64)
    columns = np.concatenate(added_c) if added_c else np.empty(0, dtype=np.int64)
    costs = np.concatenate(added_k) if added_k else np.empty(0, dtype=np.float64)
    order = np.lexsort((columns, rows))
    return SeparationResult(
        n,
        m,
        n * m,
        n * m - known.size,
        exact_count,
        violations,
        rows[order].astype(np.int64),
        columns[order].astype(np.int64),
        costs[order],
        maximum,
        time.monotonic() - tick,
        0,
        "CERTIFIED_NO_VIOLATION" if violations == 0 else "VIOLATIONS_FOUND",
        exact_sign_fallbacks=sign_fallbacks,
    )


@dataclass(slots=True)
class CudaCosineWorkspace:
    """Resident float64 energies and screen features for one source/target factor pair.

    Bound to the two factor objects it was built from: ``validate`` rejects any other
    factors, also ones with equal shapes, so a workspace is never reused across geometries
    or input data.  Single consumer; reused across separation rounds and kappa rungs.
    """

    source: CosineFactors
    target: CosineFactors
    device: str
    screen_dtype: str
    source_block_capacity: int
    target_block_capacity: int
    e0: Any
    e1: Any
    norm0: Any
    norm1: Any
    z0: Any
    z1: Any
    positive_inf: Any
    negative_inf: Any
    gamma: float
    absolute: float
    resident_bytes: int

    @classmethod
    def create(
        cls,
        source: CosineFactors,
        target: CosineFactors,
        *,
        device: str = "cuda:0",
        screen_dtype: str = "float32",
        source_block: int = 512,
        target_block: int = 16384,
        construction_chunk_rows: int = 16384,
    ) -> CudaCosineWorkspace:
        import torch

        if (
            source.geometry_id != target.geometry_id
            or source.kind != target.kind
            or source.energy.shape[1] != target.energy.shape[1]
            or screen_dtype not in {"float32", "float64"}
            or min(source_block, target_block, construction_chunk_rows) < 1
        ):
            raise ValueError("invalid CUDA cosine workspace")
        if not source.normal_raw_products or not target.normal_raw_products:
            # Subnormal raw products would make the canonical cost inexact in a way the
            # normalized screen does not bound; use the CPU raw-energy scan instead.
            raise ValueError("RESIDENT_INTERVAL_REQUIRES_NORMAL_RAW_PRODUCTS_USE_RAW_CPU_SCAN")
        _require_ieee_float32(screen_dtype)
        torch.cuda.init()
        dtype = torch.float32 if screen_dtype == "float32" else torch.float64
        width = int(source.energy.shape[1])
        tensors = []
        for factors in (source, target):
            energy = torch.empty(factors.energy.shape, dtype=torch.float64, device=device)
            screen = torch.empty(factors.energy.shape, dtype=dtype, device=device)
            norm = torch.tensor(factors.norm, dtype=torch.float64, device=device)
            for start in range(0, factors.energy.shape[0], construction_chunk_rows):
                stop = min(start + construction_chunk_rows, factors.energy.shape[0])
                block = torch.tensor(factors.energy[start:stop], dtype=torch.float64, device=device)
                energy[start:stop].copy_(block)
                screen[start:stop].copy_((block / norm[start:stop, None]).to(dtype))
            tensors.append((energy, norm, screen))
        (e0, norm0, z0), (e1, norm1, z1) = tensors
        eps = float(np.finfo(np.float32 if screen_dtype == "float32" else np.float64).eps)
        gamma = (width + 8) * eps / (1 - (width + 8) * eps)
        if 4 * gamma >= 1:
            raise ValueError("dimension outside validated forward error envelope")
        absolute = 4 * (width + 8) * float(
            np.finfo(np.float32 if screen_dtype == "float32" else np.float64).tiny
        )
        torch.cuda.synchronize(device)
        return cls(
            source,
            target,
            device,
            screen_dtype,
            source_block,
            target_block,
            e0,
            e1,
            norm0,
            norm1,
            z0,
            z1,
            torch.tensor(np.inf, dtype=torch.float64, device=device),
            torch.tensor(-np.inf, dtype=torch.float64, device=device),
            float(gamma),
            float(absolute),
            int(torch.cuda.memory_allocated(device)),
        )

    def validate(
        self,
        source: CosineFactors,
        target: CosineFactors,
        *,
        device: str,
        screen_dtype: str,
        source_block: int,
        target_block: int,
    ) -> None:
        if (
            source is not self.source
            or target is not self.target
            or self.device != device
            or self.screen_dtype != screen_dtype
            or source_block > self.source_block_capacity
            or target_block > self.target_block_capacity
        ):
            raise ValueError("CUDA_COSINE_WORKSPACE_FACTOR_MISMATCH")

    def exact_costs(self, rows: Any, columns: Any) -> Any:
        """Same canonical float64 operations as :meth:`CosineFactors.exact_costs`."""

        import torch

        value = self.e0[rows] * self.e1[columns]
        while value.shape[1] > 1:
            pairs = value.shape[1] // 2
            reduced = value[:, : 2 * pairs : 2] + value[:, 1 : 2 * pairs : 2]
            if value.shape[1] % 2:
                reduced = torch.cat((reduced, value[:, -1:]), dim=1)
            value = reduced
        cosine = value[:, 0] / (self.norm0[rows] * self.norm1[columns])
        tolerance = 64 * np.finfo(np.float64).eps
        if not bool(torch.isfinite(cosine).all()) or bool(
            ((cosine < -tolerance) | (cosine > 1 + tolerance)).any()
        ):
            raise ValueError("NUMERICAL_INVALID_ROLE_COST")
        return 1 - cosine.clamp(0, 1)

    def lower_costs(self, i: int, ni: int, j: int, nj: int) -> Any:
        """Outward lower bound of the canonical cost on one block."""

        import torch

        dot = self.z0[i : i + ni] @ self.z1[j : j + nj].T
        if not bool(torch.isfinite(dot).all()) or bool((dot < 0).any()):
            raise ValueError("NONFINITE_SEPARATION_SCREEN")
        upper = torch.nextafter((dot.to(torch.float64) + self.absolute) / (1 - 4 * self.gamma), self.positive_inf)
        return torch.nextafter(1 - upper.clamp_max(1), self.negative_inf)


def _require_ieee_float32(screen_dtype: str) -> None:
    import torch

    if screen_dtype == "float32" and (
        torch.get_float32_matmul_precision() != "highest" or torch.backends.cuda.matmul.allow_tf32
    ):
        raise ValueError("FLOAT32_INTERVAL_REQUIRES_IEEE_GEMM_NOT_TF32")


def _workspace(source, target, workspace, *, device, screen_dtype, source_block, target_block):
    if workspace is None:
        return CudaCosineWorkspace.create(
            source,
            target,
            device=device,
            screen_dtype=screen_dtype,
            source_block=source_block,
            target_block=target_block,
        )
    workspace.validate(
        source,
        target,
        device=device,
        screen_dtype=screen_dtype,
        source_block=source_block,
        target_block=target_block,
    )
    return workspace


def separate_complete_cosine_cuda(
    source: CosineFactors,
    target: CosineFactors,
    f: ArrayLike,
    g: ArrayLike,
    *,
    kappa: float,
    working_rows: ArrayLike = (),
    working_columns: ArrayLike = (),
    source_block: int = 512,
    target_block: int = 16384,
    exact_batch: int = 32768,
    device: str = "cuda:0",
    maximum_added_per_source: int = 16,
    screen_dtype: str = "float32",
    workspace: CudaCosineWorkspace | None = None,
) -> SeparationResult:
    """Exact full-universe LP separation for the cosine cost on one GPU."""

    import torch

    n, m, ff, gg = _check_problem(source, target, f, g, kappa)
    if min(source_block, target_block, exact_batch, maximum_added_per_source) < 1 or screen_dtype not in {
        "float32",
        "float64",
    }:
        raise ValueError("invalid complete CUDA cosine separation")
    _require_ieee_float32(screen_dtype)
    ptr, known = _known_csr(working_rows, working_columns, n, m)
    tick = time.monotonic()
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    cuda = _workspace(
        source,
        target,
        workspace,
        device=device,
        screen_dtype=screen_dtype,
        source_block=source_block,
        target_block=target_block,
    )
    positive_inf = cuda.positive_inf
    f_gpu = torch.as_tensor(ff, dtype=torch.float64, device=device)
    g_gpu = torch.as_tensor(gg, dtype=torch.float64, device=device)
    sign_fallbacks = 0

    def exact_residual(cost, rows, columns):
        nonlocal sign_fallbacks
        benefit = kappa - cost
        first, e1 = _two_sum(benefit, -f_gpu[rows])
        second, e2 = _two_sum(first, -g_gpu[columns])
        value = second + (e1 + e2)
        magnitude = second.abs() + e1.abs() + e2.abs()
        bound = torch.nextafter(
            16 * np.finfo(float).eps * magnitude + 16 * np.nextafter(0.0, 1.0), positive_inf
        )
        uncertain = torch.nonzero(value.abs() <= bound, as_tuple=True)[0]
        if uncertain.numel():
            sign_fallbacks += int(uncertain.numel())
            coefficients = (
                torch.stack((benefit[uncertain], f_gpu[rows[uncertain]], g_gpu[columns[uncertain]]), dim=1)
                .cpu()
                .numpy()
            )
            repaired = np.array([integer_residual(a, b, c, 0.0, 0.0) for a, b, c in coefficients])
            value[uncertain] = torch.as_tensor(repaired, device=device, dtype=torch.float64)
        return value

    cap = maximum_added_per_source
    added_r, added_c, added_k = [], [], []
    violations = exact_count = pruned = 0
    maximum = 0.0
    for i in range(0, n, source_block):
        ni = min(source_block, n - i)
        best_value = torch.full((ni, cap), -np.inf, dtype=torch.float64, device=device)
        best_col = torch.full((ni, cap), -1, dtype=torch.int64, device=device)
        best_cost = torch.zeros((ni, cap), dtype=torch.float64, device=device)
        known_rows = np.repeat(np.arange(ni), np.diff(ptr[i : i + ni + 1]))
        kr = torch.as_tensor(known_rows, dtype=torch.int64, device=device)
        kc = torch.as_tensor(known[ptr[i] : ptr[i + ni]], dtype=torch.int64, device=device)
        for j in range(0, m, target_block):
            nj = min(target_block, m - j)
            lower_cost = cuda.lower_costs(i, ni, j, nj)
            bound = torch.nextafter(kappa - lower_cost, positive_inf)
            bound = torch.nextafter(bound - f_gpu[i : i + ni, None], positive_inf)
            bound = torch.nextafter(bound - g_gpu[None, j : j + nj], positive_inf)
            possible = bound > 0
            del lower_cost, bound
            in_block = (kc >= j) & (kc < j + nj)
            possible[kr[in_block], kc[in_block] - j] = False
            rr, cc = torch.nonzero(possible, as_tuple=True)
            pruned += ni * nj - int(in_block.sum()) - rr.numel()
            del possible
            local_r, local_c, local_k, local_v = [], [], [], []
            for begin in range(0, rr.numel(), exact_batch):
                local_rows = rr[begin : begin + exact_batch]
                rows = local_rows + i
                columns = cc[begin : begin + exact_batch] + j
                cost = cuda.exact_costs(rows, columns)
                value = exact_residual(cost, rows, columns)
                bad = value > 0
                local_r.append(local_rows[bad])
                local_c.append(columns[bad])
                local_k.append(cost[bad])
                local_v.append(value[bad])
                exact_count += rows.numel()
            if local_r:
                r, c, k, value = map(torch.cat, (local_r, local_c, local_k, local_v))
                violations += r.numel()
                if r.numel():
                    maximum = max(maximum, float(value.max()))
                    # rr is row-major and refinement keeps its order: ragged row packing.
                    counts = torch.bincount(r, minlength=ni)
                    width = int(counts.max())
                    starts = counts.cumsum(0) - counts
                    ranks = torch.arange(r.numel(), device=device) - torch.repeat_interleave(
                        starts, counts, output_size=r.numel()
                    )
                    values = torch.full((ni, cap + width), -np.inf, dtype=torch.float64, device=device)
                    columns = torch.full((ni, cap + width), -1, dtype=torch.int64, device=device)
                    costs = torch.zeros((ni, cap + width), dtype=torch.float64, device=device)
                    values[:, :cap], columns[:, :cap], costs[:, :cap] = best_value, best_col, best_cost
                    values[r, cap + ranks], columns[r, cap + ranks], costs[r, cap + ranks] = value, c, k
                    best_value, chosen = torch.topk(values, cap, dim=1)
                    best_col = columns.gather(1, chosen)
                    best_cost = costs.gather(1, chosen)
        valid = best_value > 0
        global_rows = torch.arange(i, i + ni, device=device)[:, None].expand(ni, cap)
        added_r.append(global_rows[valid].cpu().numpy())
        added_c.append(best_col[valid].cpu().numpy())
        added_k.append(best_cost[valid].cpu().numpy())
    if pruned + exact_count != n * m - known.size:
        raise RuntimeError("complete CUDA cosine scan did not account for every omitted pair")
    rows, columns, costs = map(np.concatenate, (added_r, added_c, added_k))
    order = np.lexsort((columns, rows))
    torch.cuda.synchronize(device)
    return SeparationResult(
        n,
        m,
        n * m,
        n * m - known.size,
        exact_count,
        violations,
        rows[order].astype(np.int64),
        columns[order].astype(np.int64),
        costs[order],
        maximum,
        time.monotonic() - tick,
        int(torch.cuda.max_memory_allocated(device)),
        "CERTIFIED_NO_VIOLATION" if violations == 0 else "VIOLATIONS_FOUND",
        exact_sign_fallbacks=sign_fallbacks,
    )


@dataclass(frozen=True, slots=True)
class CompleteCosineScan:
    source_count: int
    target_count: int
    pairs_covered: int
    screen_pruned: int
    exact_pairs_evaluated: int
    eligible_pairs: int
    seconds: float
    status: str = "EXACT_COMPLETE_CARTESIAN_CUDA"


def scan_complete_cosine_cuda(
    source: CosineFactors,
    target: CosineFactors,
    *,
    kappa: float,
    consumer: Callable[[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]], None] | None = None,
    source_block: int = 512,
    target_block: int = 16384,
    exact_batch: int = 32768,
    device: str = "cuda:0",
    screen_dtype: str = "float32",
    workspace: CudaCosineWorkspace | None = None,
) -> CompleteCosineScan:
    """Every eligible pair (canonical ``K < kappa``) over the complete Cartesian product.

    The screen only skips pairs whose outward lower cost bound is ``>= kappa``; the rest are
    evaluated exactly and passed to ``consumer`` when eligible.
    """

    import torch

    if (
        source.geometry_id != target.geometry_id
        or source.kind != target.kind
        or source.energy.shape[1] != target.energy.shape[1]
        or not 0.0 < kappa < 1.0
        or min(source_block, target_block, exact_batch) < 1
    ):
        raise ValueError("invalid complete CUDA cosine scan")
    _require_ieee_float32(screen_dtype)
    tick = time.monotonic()
    torch.cuda.init()
    cuda = _workspace(
        source,
        target,
        workspace,
        device=device,
        screen_dtype=screen_dtype,
        source_block=source_block,
        target_block=target_block,
    )
    n, m = source.energy.shape[0], target.energy.shape[0]
    pruned = exact = eligible = 0
    for i in range(0, n, source_block):
        ni = min(source_block, n - i)
        for j in range(0, m, target_block):
            nj = min(target_block, m - j)
            possible = cuda.lower_costs(i, ni, j, nj) < kappa
            rr, cc = torch.nonzero(possible, as_tuple=True)
            pruned += ni * nj - rr.numel()
            exact += rr.numel()
            del possible
            for begin in range(0, rr.numel(), exact_batch):
                rows = rr[begin : begin + exact_batch] + i
                columns = cc[begin : begin + exact_batch] + j
                cost = cuda.exact_costs(rows, columns)
                keep = cost < kappa
                eligible += int(keep.sum())
                if consumer is not None and bool(keep.any()):
                    consumer(
                        rows[keep].cpu().numpy().astype(np.int64, copy=False),
                        columns[keep].cpu().numpy().astype(np.int64, copy=False),
                        cost[keep].cpu().numpy(),
                    )
    if pruned + exact != n * m:
        raise RuntimeError("complete CUDA cosine scan did not account for every pair")
    torch.cuda.synchronize(device)
    return CompleteCosineScan(n, m, n * m, pruned, exact, eligible, time.monotonic() - tick)
