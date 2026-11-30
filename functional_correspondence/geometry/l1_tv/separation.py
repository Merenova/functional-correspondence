"""Complete-Cartesian exact-TV scanning for the L1-TV couplings.

The scientific cost is always canonical float64 TV.  A blockwise Hellinger
GEMM is used only to prove ``TV >= kappa`` and skip exact evaluation.  Every
pair not conservatively proved ineligible is evaluated exactly.  No proposal
width or approximate candidate universe exists in this module.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.geometry.l1_tv.amount_role_cost import (
    adjacent_tree_sum,
    compact_signed_roles_from_effects,
    normalize_nonnegative_profiles,
)

ProfileKind = Literal["signed", "nonnegative"]
CUDA_VERSION = "resident-cuda-l1-tv/hellinger-outward-screen/canonical-tree-f64/v1"


@dataclass(frozen=True, slots=True)
class CompactL1TVFactors:
    """Normalized profiles without materializing the doubled sign-split axis."""

    profiles: NDArray[np.float64]
    totals: NDArray[np.float64]
    defined: NDArray[np.bool_]
    kind: ProfileKind

    @classmethod
    def from_signed_effects(cls, item_by_atom_effects: ArrayLike) -> CompactL1TVFactors:
        measure = compact_signed_roles_from_effects(item_by_atom_effects, atom_axis=1, item_axis=0)
        return cls._new(measure.signed_roles, measure.totals, measure.defined, "signed")

    @classmethod
    def from_nonnegative(cls, item_by_atom_values: ArrayLike) -> CompactL1TVFactors:
        values = np.asarray(item_by_atom_values, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("nonnegative factors require an item-by-atom matrix")
        measure = normalize_nonnegative_profiles(values.T)
        return cls._new(measure.profiles, measure.totals, measure.defined, "nonnegative")

    @classmethod
    def _new(
        cls,
        profiles: NDArray[np.float64],
        totals: NDArray[np.float64],
        defined: NDArray[np.bool_],
        kind: ProfileKind,
    ) -> CompactL1TVFactors:
        for value in (profiles, totals, defined):
            value.flags.writeable = False
        return cls(profiles, totals, defined, kind)

    def exact_costs(
        self,
        other: CompactL1TVFactors,
        rows: ArrayLike,
        columns: ArrayLike,
        *,
        batch_size: int = 2048,
    ) -> NDArray[np.float64]:
        """Canonical exact TV for aligned pairs.

        For signed profiles, TV of the expanded positive/negative measures is
        exactly ``0.5 * ||g/L1 - h/L1||_1``; no doubled matrix is needed.
        """

        if self.kind != other.kind or self.profiles.shape[1] != other.profiles.shape[1]:
            raise ValueError("TV factor kinds and coordinate axes must match")
        r, c = np.asarray(rows), np.asarray(columns)
        if (
            r.ndim != 1
            or r.shape != c.shape
            or not np.issubdtype(r.dtype, np.integer)
            or not np.issubdtype(c.dtype, np.integer)
        ):
            raise ValueError("paired TV coordinates must be aligned integer vectors")
        if (
            np.any(r < 0)
            or np.any(r >= self.profiles.shape[0])
            or np.any(c < 0)
            or np.any(c >= other.profiles.shape[0])
            or np.any(~self.defined[r])
            or np.any(~other.defined[c])
            or batch_size < 1
        ):
            raise ValueError("paired TV coordinates require defined in-range roles")
        result = np.empty(r.size, dtype=np.float64)
        for start in range(0, r.size, batch_size):
            stop = min(start + batch_size, r.size)
            left = self.profiles[r[start:stop]]
            right = other.profiles[c[start:stop]]
            if self.kind == "signed":
                # Preserve the registered logical coordinate order exactly:
                # all positive coordinates followed by all negative ones.
                # This uses a doubled batch temporary, never a doubled bank.
                delta = np.concatenate(
                    (
                        np.abs(np.maximum(left, 0.0) - np.maximum(right, 0.0)),
                        np.abs(np.maximum(-left, 0.0) - np.maximum(-right, 0.0)),
                    ),
                    axis=1,
                )
            else:
                delta = np.abs(left - right)
            result[start:stop] = 0.5 * adjacent_tree_sum(delta, axis=1)
        tolerance = 64.0 * np.finfo(np.float64).eps
        if np.any(result < -tolerance) or np.any(result > 1.0 + tolerance):
            raise ValueError("NUMERICAL_INVALID_TV_COST")
        return np.clip(result, 0.0, 1.0)

    def _sqrt_parts(self, rows: slice) -> tuple[NDArray[np.float64], ...]:
        block = self.profiles[rows]
        if self.kind == "nonnegative":
            return (np.sqrt(block),)
        return (np.sqrt(np.maximum(block, 0.0)), np.sqrt(np.maximum(-block, 0.0)))


@dataclass(frozen=True, slots=True)
class CompleteTVScan:
    source_count: int
    target_count: int
    pairs_covered: int
    hellinger_pruned: int
    exact_pairs_evaluated: int
    eligible_pairs: int
    seconds: float
    status: str = "EXACT_COMPLETE_CARTESIAN"


@dataclass(slots=True)
class CudaTVWorkspace:
    """Persistent CUDA geometry for one immutable source/target factor pair.

    The workspace is an engineering cache only.  It records the profile kind
    and coordinate shapes it was built for.  Float64 profiles remain resident for the
    canonical exact-TV refinement; Hellinger factors are constructed into
    their final buffers in bounded row chunks, avoiding the former full-bank
    ``clamp``/``sqrt``/``cat`` temporaries.

    A workspace is deliberately single-consumer.  One process owns it and
    reuses it across separation rounds and kappa rungs; callers must not run
    concurrent scans against the same scratch buffers.
    """

    source_shape: tuple[int, int]
    target_shape: tuple[int, int]
    kind: ProfileKind
    device: str
    screen_dtype: str
    source_block_capacity: int
    target_block_capacity: int
    left64: Any
    right64: Any
    left_defined: Any
    right_defined: Any
    left_screen: Any
    right_screen: Any
    positive_inf: Any
    negative_inf: Any
    gamma: float
    absolute: float
    affinity_scratch: Any
    float64_scratch: Any
    lower_h2_scratch: Any
    defined_scratch: Any
    possible_scratch: Any
    threshold_scratch: Any
    resident_bytes: int
    construction_peak_bytes: int

    @classmethod
    def create(
        cls,
        source: CompactL1TVFactors,
        target: CompactL1TVFactors,
        *,
        device: str = "cuda:0",
        screen_dtype: str = "float32",
        source_block: int = 32,
        target_block: int = 2048,
        construction_chunk_rows: int = 4096,
    ) -> CudaTVWorkspace:
        import torch

        if (
            source.kind != target.kind
            or source.profiles.shape[1] != target.profiles.shape[1]
            or screen_dtype not in {"float32", "float64"}
            or min(source_block, target_block, construction_chunk_rows) < 1
        ):
            raise ValueError("invalid CUDA TV workspace")
        if screen_dtype == "float32" and (
            torch.get_float32_matmul_precision() != "highest"
            or torch.backends.cuda.matmul.allow_tf32
        ):
            raise ValueError("FLOAT32_INTERVAL_REQUIRES_IEEE_GEMM_NOT_TF32")

        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
        dtype = torch.float32 if screen_dtype == "float32" else torch.float64
        left64 = torch.tensor(source.profiles, dtype=torch.float64, device=device)
        right64 = torch.tensor(target.profiles, dtype=torch.float64, device=device)
        left_defined = torch.tensor(source.defined, dtype=torch.bool, device=device)
        right_defined = torch.tensor(target.defined, dtype=torch.bool, device=device)
        dimension = int(source.profiles.shape[1])
        width = dimension if source.kind == "nonnegative" else 2 * dimension
        left_screen = torch.empty((left64.shape[0], width), dtype=dtype, device=device)
        right_screen = torch.empty((right64.shape[0], width), dtype=dtype, device=device)

        def fill_screen(values: Any, destination: Any) -> None:
            for start in range(0, int(values.shape[0]), construction_chunk_rows):
                stop = min(start + construction_chunk_rows, int(values.shape[0]))
                block = values[start:stop]
                if source.kind == "nonnegative":
                    destination[start:stop].copy_(torch.sqrt(block).to(dtype))
                else:
                    destination[start:stop, :dimension].copy_(
                        torch.sqrt(block.clamp_min(0)).to(dtype)
                    )
                    destination[start:stop, dimension:].copy_(
                        torch.sqrt((-block).clamp_min(0)).to(dtype)
                    )

        fill_screen(left64, left_screen)
        fill_screen(right64, right_screen)
        eps = np.finfo(np.float32 if screen_dtype == "float32" else np.float64).eps
        gamma = (width + 8) * eps / (1.0 - (width + 8) * eps)
        if 16.0 * gamma >= 1.0:
            raise ValueError("role dimension outside conservative CUDA Hellinger bound")
        absolute = 8.0 * (width + 8) * np.finfo(
            np.float32 if screen_dtype == "float32" else np.float64
        ).tiny
        shape = (source_block, target_block)
        affinity_scratch = torch.empty(shape, dtype=dtype, device=device)
        float64_scratch = torch.empty(shape, dtype=torch.float64, device=device)
        lower_h2_scratch = torch.empty(shape, dtype=torch.float64, device=device)
        defined_scratch = torch.empty(shape, dtype=torch.bool, device=device)
        possible_scratch = torch.empty(shape, dtype=torch.bool, device=device)
        threshold_scratch = torch.empty(shape, dtype=torch.float64, device=device)
        torch.cuda.synchronize(device)
        return cls(
            tuple(source.profiles.shape),
            tuple(target.profiles.shape),
            source.kind,
            device,
            screen_dtype,
            source_block,
            target_block,
            left64,
            right64,
            left_defined,
            right_defined,
            left_screen,
            right_screen,
            torch.tensor(np.inf, dtype=torch.float64, device=device),
            torch.tensor(-np.inf, dtype=torch.float64, device=device),
            float(gamma),
            float(absolute),
            affinity_scratch,
            float64_scratch,
            lower_h2_scratch,
            defined_scratch,
            possible_scratch,
            threshold_scratch,
            int(torch.cuda.memory_allocated(device)),
            int(torch.cuda.max_memory_allocated(device)),
        )

    def validate(
        self,
        source: CompactL1TVFactors,
        target: CompactL1TVFactors,
        *,
        device: str,
        screen_dtype: str,
        source_block: int,
        target_block: int,
    ) -> None:
        if (
            self.source_shape != tuple(source.profiles.shape)
            or self.target_shape != tuple(target.profiles.shape)
            or self.kind != source.kind
            or source.kind != target.kind
            or self.device != device
            or self.screen_dtype != screen_dtype
            or source_block > self.source_block_capacity
            or target_block > self.target_block_capacity
        ):
            raise ValueError("CUDA_TV_WORKSPACE_GEOMETRY_MISMATCH")

    def block_buffers(self, rows: int, columns: int) -> tuple[Any, ...]:
        if not (0 < rows <= self.source_block_capacity and 0 < columns <= self.target_block_capacity):
            raise ValueError("CUDA_TV_WORKSPACE_BLOCK_EXCEEDS_CAPACITY")
        region = (slice(0, rows), slice(0, columns))
        return (
            self.affinity_scratch[region],
            self.float64_scratch[region],
            self.lower_h2_scratch[region],
            self.defined_scratch[region],
            self.possible_scratch[region],
            self.threshold_scratch[region],
        )

    def exact_costs(self, rows: Any, columns: Any) -> Any:
        """Canonical doubled-coordinate float64 TV for aligned CUDA pairs."""
        import torch

        left, right = self.left64[rows], self.right64[columns]
        values = (
            torch.cat(
                (
                    (left.clamp_min(0) - right.clamp_min(0)).abs(),
                    ((-left).clamp_min(0) - (-right).clamp_min(0)).abs(),
                ),
                dim=1,
            )
            if self.kind == "signed"
            else (left - right).abs()
        )
        while values.shape[1] > 1:
            pairs = values.shape[1] // 2
            reduced = values[:, : 2 * pairs : 2] + values[:, 1 : 2 * pairs : 2]
            if values.shape[1] % 2:
                reduced = torch.cat((reduced, values[:, -1:]), dim=1)
            values = reduced
        costs = 0.5 * values[:, 0]
        tolerance = 64.0 * np.finfo(np.float64).eps
        if not bool(torch.isfinite(costs).all()) or bool(
            ((costs < -tolerance) | (costs > 1.0 + tolerance)).any()
        ):
            raise ValueError("NUMERICAL_INVALID_TV_COST")
        return costs.clamp(0.0, 1.0)


def _workspace_or_create(
    source: CompactL1TVFactors,
    target: CompactL1TVFactors,
    *,
    workspace: CudaTVWorkspace | None,
    device: str,
    screen_dtype: str,
    source_block: int,
    target_block: int,
) -> CudaTVWorkspace:
    if workspace is None:
        return CudaTVWorkspace.create(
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


def scan_complete_tv_cuda(
    source: CompactL1TVFactors,
    target: CompactL1TVFactors,
    *,
    kappa: float,
    consumer: Callable[[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]], None]
    | None = None,
    source_block: int = 32,
    target_block: int = 2048,
    exact_batch: int = 32768,
    device: str = "cuda:0",
    screen_dtype: str = "float32",
    workspace: CudaTVWorkspace | None = None,
) -> CompleteTVScan:
    """GPU Hellinger screen with canonical binary64 TV refinement.

    Hellinger is only a conservative rejection bound.  Every pair that is not
    proven to have ``TV >= kappa`` is refined using the same doubled-coordinate
    adjacent-leaf reduction as :meth:`CompactL1TVFactors.exact_costs`.  The
    float32 screen is allowed only with TF32 disabled and highest-precision
    CUDA matmul; its outward envelope covers input conversion, square root,
    dot-product accumulation, and the final subtraction.
    """

    import torch

    if (
        source.kind != target.kind
        or source.profiles.shape[1] != target.profiles.shape[1]
        or not 0.0 < kappa < 1.0
        or min(source_block, target_block, exact_batch) < 1
        or screen_dtype not in {"float32", "float64"}
    ):
        raise ValueError("invalid complete CUDA TV scan")
    if screen_dtype == "float32" and (
        torch.get_float32_matmul_precision() != "highest"
        or torch.backends.cuda.matmul.allow_tf32
    ):
        raise ValueError("FLOAT32_INTERVAL_REQUIRES_IEEE_GEMM_NOT_TF32")

    tick = time.monotonic()
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    cuda = _workspace_or_create(
        source,
        target,
        workspace=workspace,
        device=device,
        screen_dtype=screen_dtype,
        source_block=source_block,
        target_block=target_block,
    )
    positive_inf, negative_inf = cuda.positive_inf, cuda.negative_inf
    left64, right64 = cuda.left64, cuda.right64
    left_defined, right_defined = cuda.left_defined, cuda.right_defined
    left_screen, right_screen = cuda.left_screen, cuda.right_screen
    gamma, absolute = cuda.gamma, cuda.absolute

    n, dimension = source.profiles.shape
    m = target.profiles.shape[0]
    pruned = exact = eligible = 0

    for i in range(0, n, source_block):
        ni = min(source_block, n - i)
        for j in range(0, m, target_block):
            nj = min(target_block, m - j)
            affinity, upper, lower_h2, defined, possible, _threshold = (
                cuda.block_buffers(ni, nj)
            )
            torch.logical_and(
                left_defined[i : i + ni, None],
                right_defined[None, j : j + nj],
                out=defined,
            )
            torch.mm(
                left_screen[i : i + ni],
                right_screen[j : j + nj].T,
                out=affinity,
            )
            if not bool(torch.isfinite(affinity[defined]).all()) or bool(
                (affinity[defined] < 0).any()
            ):
                raise ValueError("NONFINITE_HELLINGER_SCREEN")
            upper.copy_(affinity).add_(absolute).div_(1.0 - 16.0 * gamma)
            torch.nextafter(upper, positive_inf, out=upper)
            lower_h2.copy_(upper).clamp_max_(1.0)
            torch.sub(1.0, lower_h2, out=lower_h2)
            torch.nextafter(lower_h2, negative_inf, out=lower_h2)
            torch.ge(lower_h2, kappa, out=possible)
            possible.logical_and_(defined)
            pruned += int(possible.sum())
            possible.logical_not_().logical_and_(defined)
            rr, cc = torch.nonzero(possible, as_tuple=True)
            exact += rr.numel()
            for begin in range(0, rr.numel(), exact_batch):
                rows = rr[begin : begin + exact_batch] + i
                columns = cc[begin : begin + exact_batch] + j
                costs = cuda.exact_costs(rows, columns)
                keep = costs < kappa
                eligible += int(keep.sum())
                if consumer is not None and bool(keep.any()):
                    consumer(
                        rows[keep].cpu().numpy().astype(np.int64, copy=False),
                        columns[keep].cpu().numpy().astype(np.int64, copy=False),
                        costs[keep].cpu().numpy(),
                    )

    defined_pairs = int(np.count_nonzero(source.defined)) * int(np.count_nonzero(target.defined))
    if pruned + exact != defined_pairs:
        raise RuntimeError("complete CUDA TV scan did not account for every defined pair")
    torch.cuda.synchronize(device)
    return CompleteTVScan(
        n,
        m,
        n * m,
        pruned,
        exact,
        eligible,
        time.monotonic() - tick,
        status="EXACT_COMPLETE_CARTESIAN_CUDA",
    )


def separate_complete_tv_cuda(
    source: CompactL1TVFactors,
    target: CompactL1TVFactors,
    f: ArrayLike,
    g: ArrayLike,
    *,
    kappa: float,
    working_rows: ArrayLike = (),
    working_columns: ArrayLike = (),
    source_block: int = 32,
    target_block: int = 2048,
    exact_batch: int = 32768,
    device: str = "cuda:0",
    maximum_added_per_source: int = 16,
    screen_dtype: str = "float32",
    workspace: CudaTVWorkspace | None = None,
):
    """Exact full-universe LP separation for L1-TV costs.

    The returned object obeys the existing global-LP certificate contract:
    every omitted pair is either rejected by an outward Hellinger lower bound
    or refined with canonical binary64 TV, and each violating source row keeps
    its largest exact residual.  The Hellinger screen never supplies a cost.
    """

    import torch

    from functional_correspondence.correspondence.exact_separation import (
        SeparationResult,
        _known_csr,
        integer_residual,
    )

    if (
        source.kind != target.kind
        or source.profiles.shape[1] != target.profiles.shape[1]
        or not 0.0 < kappa < 1.0
        or min(source_block, target_block, exact_batch, maximum_added_per_source) < 1
        or screen_dtype not in {"float32", "float64"}
    ):
        raise ValueError("invalid complete CUDA TV separation")
    if screen_dtype == "float32" and (
        torch.get_float32_matmul_precision() != "highest"
        or torch.backends.cuda.matmul.allow_tf32
    ):
        raise ValueError("FLOAT32_INTERVAL_REQUIRES_IEEE_GEMM_NOT_TF32")
    n, dimension = source.profiles.shape
    m = target.profiles.shape[0]
    ff, gg = np.asarray(f, dtype=np.float64), np.asarray(g, dtype=np.float64)
    if (
        ff.shape != (n,)
        or gg.shape != (m,)
        or not np.all(np.isfinite(ff))
        or not np.all(np.isfinite(gg))
        or np.any(ff < 0)
        or np.any(gg < 0)
    ):
        raise ValueError("invalid L1-TV separation dual")
    ptr, known = _known_csr(working_rows, working_columns, n, m)
    working_size = len(known)
    tick = time.monotonic()
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    cuda = _workspace_or_create(
        source,
        target,
        workspace=workspace,
        device=device,
        screen_dtype=screen_dtype,
        source_block=source_block,
        target_block=target_block,
    )
    positive_inf, negative_inf = cuda.positive_inf, cuda.negative_inf
    left64, right64 = cuda.left64, cuda.right64
    left_defined, right_defined = cuda.left_defined, cuda.right_defined
    left_screen, right_screen = cuda.left_screen, cuda.right_screen
    gamma, absolute = cuda.gamma, cuda.absolute
    f_gpu = torch.as_tensor(ff, dtype=torch.float64, device=device)
    g_gpu = torch.as_tensor(gg, dtype=torch.float64, device=device)

    sign_fallbacks = 0

    def exact_residual(costs, rows, columns):
        nonlocal sign_fallbacks
        benefit = kappa - costs
        first = benefit - f_gpu[rows]
        virtual = first - benefit
        e1 = (benefit - (first - virtual)) + (-f_gpu[rows] - virtual)
        second = first - g_gpu[columns]
        virtual = second - first
        e2 = (first - (second - virtual)) + (-g_gpu[columns] - virtual)
        value = second + e1 + e2
        magnitude = second.abs() + e1.abs() + e2.abs()
        bound = torch.nextafter(
            16 * np.finfo(float).eps * magnitude + 16 * np.nextafter(0.0, 1.0),
            positive_inf,
        )
        ambiguous = torch.nonzero(value.abs() <= bound, as_tuple=True)[0]
        if ambiguous.numel():
            sign_fallbacks += int(ambiguous.numel())
            values = torch.stack(
                (
                    benefit[ambiguous],
                    f_gpu[rows[ambiguous]],
                    g_gpu[columns[ambiguous]],
                ),
                dim=1,
            ).cpu().numpy()
            repaired = np.asarray(
                [integer_residual(row[0], row[1], row[2], 0.0, 0.0) for row in values]
            )
            value[ambiguous] = torch.as_tensor(repaired, dtype=torch.float64, device=device)
        return value

    added_r, added_c, added_k = [], [], []
    exact_count = violations = 0
    maximum = 0.0
    cap = maximum_added_per_source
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
            affinity, upper, lower_h2, defined, possible, threshold = (
                cuda.block_buffers(ni, nj)
            )
            torch.logical_and(
                left_defined[i : i + ni, None],
                right_defined[None, j : j + nj],
                out=defined,
            )
            threshold.copy_(kappa - f_gpu[i : i + ni, None] - g_gpu[None, j : j + nj])
            torch.mm(
                left_screen[i : i + ni],
                right_screen[j : j + nj].T,
                out=affinity,
            )
            if not bool(torch.isfinite(affinity[defined]).all()) or bool(
                (affinity[defined] < 0).any()
            ):
                raise ValueError("NONFINITE_HELLINGER_SCREEN")
            upper.copy_(affinity).add_(absolute).div_(1.0 - 16.0 * gamma)
            torch.nextafter(upper, positive_inf, out=upper)
            lower_h2.copy_(upper).clamp_max_(1.0)
            torch.sub(1.0, lower_h2, out=lower_h2)
            torch.nextafter(lower_h2, negative_inf, out=lower_h2)
            torch.gt(threshold, 0, out=possible)
            possible.logical_and_(defined).logical_and_(lower_h2 < threshold)
            in_block = (kc >= j) & (kc < j + nj)
            possible[kr[in_block], kc[in_block] - j] = False
            rr, cc = torch.nonzero(possible, as_tuple=True)
            local_r, local_c, local_k, local_v = [], [], [], []
            for begin in range(0, rr.numel(), exact_batch):
                rows = rr[begin : begin + exact_batch] + i
                columns = cc[begin : begin + exact_batch] + j
                costs = cuda.exact_costs(rows, columns)
                residual = exact_residual(costs, rows, columns)
                bad = residual > 0
                local_r.append(rr[begin : begin + exact_batch][bad])
                local_c.append(columns[bad])
                local_k.append(costs[bad])
                local_v.append(residual[bad])
                exact_count += rows.numel()
            if local_r:
                rows, columns, costs, values = map(
                    torch.cat, (local_r, local_c, local_k, local_v)
                )
                violations += int(rows.numel())
                if rows.numel():
                    maximum = max(maximum, float(values.max()))
                    counts = torch.bincount(rows, minlength=ni)
                    local_width = int(counts.max())
                    starts = counts.cumsum(0) - counts
                    ranks = torch.arange(rows.numel(), device=device) - torch.repeat_interleave(
                        starts, counts, output_size=rows.numel()
                    )
                    candidates = torch.full(
                        (ni, cap + local_width), -np.inf, dtype=torch.float64, device=device
                    )
                    candidate_columns = torch.full(
                        (ni, cap + local_width), -1, dtype=torch.int64, device=device
                    )
                    candidate_costs = torch.zeros_like(candidates)
                    candidates[:, :cap] = best_value
                    candidate_columns[:, :cap] = best_col
                    candidate_costs[:, :cap] = best_cost
                    candidates[rows, cap + ranks] = values
                    candidate_columns[rows, cap + ranks] = columns
                    candidate_costs[rows, cap + ranks] = costs
                    best_value, chosen = torch.topk(candidates, cap, dim=1)
                    best_col = candidate_columns.gather(1, chosen)
                    best_cost = candidate_costs.gather(1, chosen)
        valid = best_value > 0
        global_rows = torch.arange(i, i + ni, device=device)[:, None].expand(ni, cap)
        added_r.append(global_rows[valid].cpu().numpy())
        added_c.append(best_col[valid].cpu().numpy())
        added_k.append(best_cost[valid].cpu().numpy())
    rows, columns, costs = map(np.concatenate, (added_r, added_c, added_k))
    order = np.lexsort((columns, rows))
    torch.cuda.synchronize(device)
    return SeparationResult(
        n,
        m,
        n * m,
        n * m - working_size,
        exact_count,
        violations,
        rows[order],
        columns[order],
        costs[order],
        maximum,
        time.monotonic() - tick,
        int(torch.cuda.max_memory_allocated(device)),
        "CERTIFIED_NO_VIOLATION" if violations == 0 else "VIOLATIONS_FOUND",
        exact_sign_fallbacks=sign_fallbacks,
    )
