"""Opt-in exact-preserving CUDA separator for the L1-TV couplings.

This module deliberately does not replace the registered separator.  It is a
staged engineering implementation whose result can be compared byte-for-byte
with :func:`separation.separate_complete_tv_cuda` before a runner opts
into a new solver-representative lineage.

The only screening rule is exact: if ``kappa - min(f_R) - min(g_S) <= 0``, no
pair in the rectangle can have positive omitted-edge residual because TV is
non-negative.  The sign is decided with exact dyadic arithmetic, so a rounded
zero can never incorrectly discard a rectangle.  Hellinger remains an outward
lower bound only; all remaining candidates use the registered binary64
sign-split TV tree.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.correspondence.exact_separation import (
    SeparationResult,
    _known_csr,
)
from functional_correspondence.geometry.l1_tv.separation import (
    CompactL1TVFactors,
    CudaTVWorkspace,
)

OPTIMIZED_VERSION = "l1-tv-separator-optimized/exact-block-dual/fused-gpu-v1"


@dataclass(frozen=True, slots=True)
class SeparationTelemetry:
    """Per-round work accounting; counts are actual executed operations.

    The pair counters are an exhaustive partition.  Undefined pairs and
    defined known-working edges are removed before either screen counter is
    incremented; the three remaining counters partition defined omitted pairs.
    """

    pairs_total: int
    pairs_undefined: int
    pairs_working: int
    pairs_dual_pruned: int
    pairs_hellinger_pruned: int
    pairs_exact: int
    violations: int
    hellinger_seconds: float
    exact_tv_seconds: float
    packing_seconds: float
    cpu_transfer_seconds: float
    scalar_sync_seconds: float


@dataclass(frozen=True, slots=True)
class OptimizedSeparationResult:
    """Registered separation payload plus non-scientific performance data."""

    source_count: int
    target_count: int
    pairs_covered: int
    omitted_pairs_covered: int
    exact_pairs_evaluated: int
    violations: int
    rows: NDArray[np.int64]
    columns: NDArray[np.int64]
    costs: NDArray[np.float64]
    maximum_omitted_violation: float
    seconds: float
    peak_temporary_bytes: int
    status: str
    coverage: str = "EXACT_FULL_UNIVERSE"
    violation_count_semantics: str = "EXHAUSTIVE_OMITTED_EDGE_COUNT"
    maximum_is_global: bool = True
    cartesian_coverage_declaration: str = "ALL_CARTESIAN_BLOCKS_SCANNED"
    exact_sign_fallbacks: int = 0
    telemetry: SeparationTelemetry | None = None

    def as_registered_result(self) -> SeparationResult:
        """Drop telemetry when a caller explicitly needs the old type."""
        return SeparationResult(
            self.source_count,
            self.target_count,
            self.pairs_covered,
            self.omitted_pairs_covered,
            self.exact_pairs_evaluated,
            self.violations,
            self.rows,
            self.columns,
            self.costs,
            self.maximum_omitted_violation,
            self.seconds,
            self.peak_temporary_bytes,
            self.status,
            self.coverage,
            self.violation_count_semantics,
            self.maximum_is_global,
            self.cartesian_coverage_declaration,
            self.exact_sign_fallbacks,
        )


class _CudaEventTimings:
    """Aggregate requested-device event spans and release them per source block."""

    def __init__(self, torch: Any, device: str) -> None:
        self._torch = torch
        self._stream = torch.cuda.current_stream(device=device)
        self._spans: dict[str, list[tuple[Any, Any]]] = {
            "hellinger": [],
            "exact": [],
            "packing": [],
        }
        self.peak_spans = 0

    def begin(self) -> Any:
        event = self._torch.cuda.Event(enable_timing=True)
        event.record(self._stream)
        return event

    def end(self, name: str, begin: Any) -> None:
        event = self._torch.cuda.Event(enable_timing=True)
        event.record(self._stream)
        self._spans[name].append((begin, event))
        self.peak_spans = max(self.peak_spans, sum(len(spans) for spans in self._spans.values()))

    def flush(self) -> tuple[float, float, float]:
        """Consume a completed source block, then drop its CUDA event handles."""

        values = tuple(
            sum(begin.elapsed_time(end) for begin, end in self._spans[name]) / 1000.0
            for name in ("hellinger", "exact", "packing")
        )
        for spans in self._spans.values():
            spans.clear()
        return values


def _dyadic_residual_numerator(*values: float) -> tuple[int, int]:
    """Return the exact numerator and common binary exponent of a sum."""

    pairs = [float(value).as_integer_ratio() for value in values]
    shifts = [denominator.bit_length() - 1 for _, denominator in pairs]
    exponent = max(shifts)
    return (
        sum(
            numerator << (exponent - shift)
            for (numerator, _), shift in zip(pairs, shifts, strict=True)
        ),
        exponent,
    )


def _exact_residual_sign(benefit: float, f: float, g: float) -> int:
    """Exact sign of ``benefit - f - g`` without float overflow."""

    numerator, _ = _dyadic_residual_numerator(benefit, -f, -g)
    return int(numerator > 0) - int(numerator < 0)


def _exact_residual_value(benefit: float, f: float, g: float) -> float:
    """Exact residual when representable, otherwise a sign-preserving infinity."""

    numerator, exponent = _dyadic_residual_numerator(benefit, -f, -g)
    if numerator == 0:
        return 0.0
    try:
        return numerator / (1 << exponent)
    except OverflowError:
        return float("inf") if numerator > 0 else float("-inf")


def _precompute_block_minima(values: NDArray[np.float64], block_size: int) -> NDArray[np.float64]:
    """Return the exact binary64 minimum selected by every fixed-size block.

    The caller has already checked the dual vector's dtype-domain contract.
    ``np.min`` selects an input binary64 value, so moving this reduction out
    of the Cartesian loop does not change the later dyadic sign decision.
    """

    if values.ndim != 1 or values.size == 0 or block_size < 1:
        raise ValueError("invalid dual block-minimum input")
    return np.asarray(
        [np.min(values[start : start + block_size]) for start in range(0, values.size, block_size)],
        dtype=np.float64,
    )


def _dual_minima_prunable(kappa: float, source_minimum: float, target_minimum: float) -> bool:
    """Exact block prune decision once its precomputed minima are available."""

    return _exact_residual_sign(kappa, source_minimum, target_minimum) <= 0


def _precompute_exact_prune_grid(
    kappa: float,
    source_minima: NDArray[np.float64],
    target_minima: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Classify every fixed dual rectangle without changing its exact sign.

    Directed binary64 intervals prove most signs in vectorized form.  Each
    subtraction is expanded by one representable number, so ``upper <= 0``
    proves a nonpositive exact residual and ``lower > 0`` proves a positive
    one.  Boundary intervals deliberately fall back to the existing dyadic
    integer sign calculation.  Thus this grid changes only host work, never
    the dual-pruning predicate.
    """

    source = np.asarray(source_minima, dtype=np.float64)
    target = np.asarray(target_minima, dtype=np.float64)
    if (
        source.ndim != 1
        or target.ndim != 1
        or source.size == 0
        or target.size == 0
        or not np.isfinite(kappa)
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("invalid precomputed dual minima")
    with np.errstate(over="ignore", under="ignore"):
        first = np.subtract(float(kappa), source[:, None])
        lower = np.nextafter(first, -np.inf)
        upper = np.nextafter(first, np.inf)
        lower = np.nextafter(np.subtract(lower, target[None, :]), -np.inf)
        upper = np.nextafter(np.subtract(upper, target[None, :]), np.inf)
    prunable = upper <= 0.0
    undecided = ~(prunable | (lower > 0.0))
    for source_tile, target_tile in np.argwhere(undecided):
        prunable[source_tile, target_tile] = _dual_minima_prunable(
            float(kappa), float(source[source_tile]), float(target[target_tile])
        )
    return prunable


def _working_edges_by_target_tile(
    ptr: NDArray[np.int64],
    known: NDArray[np.int64],
    *,
    source_start: int,
    source_stop: int,
    target_block: int,
) -> dict[int, tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Stable sparse working-edge buckets for one source block.

    The registered mask observes the source block's CSR order within each
    target tile.  Stable bucketing preserves precisely that order while
    replacing repeated GPU ``>=``/``<`` comparisons with fixed tile lists.
    """

    if not (0 <= source_start < source_stop < ptr.size and target_block > 0):
        raise ValueError("invalid sparse target-tile bucket range")
    start, stop = int(ptr[source_start]), int(ptr[source_stop])
    columns = known[start:stop]
    if columns.size == 0:
        return {}
    rows = np.repeat(
        np.arange(source_stop - source_start, dtype=np.int64),
        np.diff(ptr[source_start : source_stop + 1]),
    )
    tiles = columns // target_block
    order = np.argsort(tiles, kind="stable")
    sorted_tiles = tiles[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_tiles)) + 1]
    stops = np.r_[starts[1:], order.size]
    return {
        int(sorted_tiles[first]): (rows[order[first:last]], columns[order[first:last]])
        for first, last in zip(starts, stops, strict=True)
    }


@dataclass(slots=True)
class OptimizedCudaTVWorkspace:
    """Persistent geometry plus exact-TV buffers for one immutable cell.

    The base workspace owns profiles, Hellinger factors and block buffers.
    This wrapper adds only a reusable gather buffer and an expanded TV tree
    buffer.  It never changes the profiles or the outward Hellinger envelope.
    """

    base: CudaTVWorkspace
    exact_batch_capacity: int
    exact_width: int
    exact_gather: Any
    exact_tree: Any
    exact_reduction: Any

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
        exact_batch: int = 32768,
    ) -> OptimizedCudaTVWorkspace:
        import torch

        if exact_batch < 1:
            raise ValueError("exact_batch must be positive")
        base = CudaTVWorkspace.create(
            source,
            target,
            device=device,
            screen_dtype=screen_dtype,
            source_block=source_block,
            target_block=target_block,
        )
        dimension = source.profiles.shape[1]
        width = dimension if source.kind == "nonnegative" else 2 * dimension
        return cls(
            base,
            exact_batch,
            width,
            torch.empty((exact_batch, dimension), dtype=torch.float64, device=device),
            torch.empty((exact_batch, width), dtype=torch.float64, device=device),
            torch.empty((exact_batch, width), dtype=torch.float64, device=device),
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
        exact_batch: int,
    ) -> None:
        self.base.validate(
            source,
            target,
            device=device,
            screen_dtype=screen_dtype,
            source_block=source_block,
            target_block=target_block,
        )
        if exact_batch > self.exact_batch_capacity:
            raise ValueError("CUDA_TV_WORKSPACE_EXACT_BATCH_EXCEEDS_CAPACITY")

    def exact_costs(self, rows: Any, columns: Any, *, invalid_flag: Any) -> Any:
        """Registered sign-split TV tree with no clamp/cat allocations.

        The expanded coordinate order is exactly positive followed by negative,
        followed by the same adjacent-leaf binary tree as the current path.
        ``index_select(..., out=...)`` and in-place reductions keep all large
        intermediates resident and preallocated.
        """

        import torch

        count = int(rows.numel())
        if count > self.exact_batch_capacity:
            raise ValueError("exact cost batch exceeds workspace capacity")
        dimension = self.base.left64.shape[1]
        gather = self.exact_gather[:count]
        tree = self.exact_tree[:count]
        reduced = self.exact_reduction[:count]
        torch.index_select(self.base.left64, 0, rows, out=gather)
        torch.clamp_min(gather, 0.0, out=gather)
        torch.index_select(self.base.right64, 0, columns, out=tree[:, :dimension])
        torch.clamp_min(tree[:, :dimension], 0.0, out=tree[:, :dimension])
        torch.sub(gather, tree[:, :dimension], out=tree[:, :dimension]).abs_()
        if self.base.kind == "signed":
            torch.index_select(self.base.left64, 0, rows, out=gather)
            torch.neg(gather, out=gather)
            torch.clamp_min(gather, 0.0, out=gather)
            torch.index_select(self.base.right64, 0, columns, out=tree[:, dimension:])
            torch.neg(tree[:, dimension:], out=tree[:, dimension:])
            torch.clamp_min(tree[:, dimension:], 0.0, out=tree[:, dimension:])
            torch.sub(gather, tree[:, dimension:], out=tree[:, dimension:]).abs_()
        width = self.exact_width
        current, next_values = tree, reduced
        while width > 1:
            pairs = width // 2
            torch.add(
                current[:, : 2 * pairs : 2],
                current[:, 1 : 2 * pairs : 2],
                out=next_values[:, :pairs],
            )
            if width % 2:
                next_values[:, pairs].copy_(current[:, width - 1])
            current, next_values = next_values, current
            width = pairs + width % 2
        costs = current[:, 0].mul(0.5)
        tolerance = 64.0 * np.finfo(np.float64).eps
        invalid = torch.logical_not(torch.isfinite(costs))
        invalid.logical_or_((costs < -tolerance) | (costs > 1.0 + tolerance))
        invalid_flag.logical_or_(invalid.any())
        return costs.clamp(0.0, 1.0)


def _optimized_workspace_or_create(
    source: CompactL1TVFactors,
    target: CompactL1TVFactors,
    *,
    workspace: OptimizedCudaTVWorkspace | CudaTVWorkspace | None,
    device: str,
    screen_dtype: str,
    source_block: int,
    target_block: int,
    exact_batch: int,
) -> OptimizedCudaTVWorkspace:
    if workspace is None:
        return OptimizedCudaTVWorkspace.create(
            source,
            target,
            device=device,
            screen_dtype=screen_dtype,
            source_block=source_block,
            target_block=target_block,
            exact_batch=exact_batch,
        )
    if isinstance(workspace, CudaTVWorkspace):
        # Reusing profile geometry is safe, but this call intentionally adds
        # only exact scratch; no science-bearing tensor is rebuilt.
        width = source.profiles.shape[1]
        if source.kind == "signed":
            width *= 2
        workspace = OptimizedCudaTVWorkspace(
            workspace,
            exact_batch,
            width,
            _empty_exact_gather(workspace, exact_batch),
            _empty_exact_tree(workspace, source, exact_batch),
            _empty_exact_tree(workspace, source, exact_batch),
        )
    workspace.validate(
        source,
        target,
        device=device,
        screen_dtype=screen_dtype,
        source_block=source_block,
        target_block=target_block,
        exact_batch=exact_batch,
    )
    return workspace


def _empty_exact_gather(base: CudaTVWorkspace, exact_batch: int) -> Any:
    import torch

    return torch.empty((exact_batch, base.left64.shape[1]), dtype=torch.float64, device=base.device)


def _empty_exact_tree(
    base: CudaTVWorkspace, source: CompactL1TVFactors, exact_batch: int
) -> Any:
    import torch

    width = source.profiles.shape[1]
    if source.kind == "signed":
        width *= 2
    return torch.empty((exact_batch, width), dtype=torch.float64, device=base.device)


def separate_complete_tv_cuda_optimized(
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
    workspace: OptimizedCudaTVWorkspace | CudaTVWorkspace | None = None,
) -> OptimizedSeparationResult:
    """Run one exact L1-TV separation round with pre-GEMM dual pruning.

    This is single-kappa by construction.  A caller may reuse an
    :class:`OptimizedCudaTVWorkspace` across kappa paths, but every call takes
    its own duals and working graph; it cannot accidentally merge path state.
    """

    import torch

    if (
        source.kind != target.kind
        or source.profiles.shape[1] != target.profiles.shape[1]
        or not 0.0 < kappa < 1.0
        or min(source_block, target_block, exact_batch, maximum_added_per_source) < 1
        or screen_dtype not in {"float32", "float64"}
    ):
        raise ValueError("invalid complete optimized CUDA TV separation")
    if screen_dtype == "float32" and (
        torch.get_float32_matmul_precision() != "highest" or torch.backends.cuda.matmul.allow_tf32
    ):
        raise ValueError("FLOAT32_INTERVAL_REQUIRES_IEEE_GEMM_NOT_TF32")
    n, _dimension = source.profiles.shape
    m = target.profiles.shape[0]
    ff, gg = np.asarray(f, dtype=np.float64), np.asarray(g, dtype=np.float64)
    if (
        ff.shape != (n,)
        or gg.shape != (m,)
        or not np.isfinite(ff).all()
        or not np.isfinite(gg).all()
        or np.any(ff < 0)
        or np.any(gg < 0)
    ):
        raise ValueError("invalid L1-TV separation dual")
    ptr, known = _known_csr(working_rows, working_columns, n, m)
    # The dual-domain validation above makes these reusable block minima safe:
    # each is an original finite binary64 value consumed by the same exact
    # dyadic residual sign test used by ``dual_block_prunable``.
    source_minima = _precompute_block_minima(ff, source_block)
    target_minima = _precompute_block_minima(gg, target_block)
    block_prunable = _precompute_exact_prune_grid(kappa, source_minima, target_minima)
    source_defined_counts = np.asarray(
        [
            np.count_nonzero(source.defined[start : start + source_block])
            for start in range(0, n, source_block)
        ],
        dtype=np.int64,
    )
    target_defined_counts = np.asarray(
        [
            np.count_nonzero(target.defined[start : start + target_block])
            for start in range(0, m, target_block)
        ],
        dtype=np.int64,
    )
    tick = time.monotonic()
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)
    cuda = _optimized_workspace_or_create(
        source,
        target,
        workspace=workspace,
        device=device,
        screen_dtype=screen_dtype,
        source_block=source_block,
        target_block=target_block,
        exact_batch=exact_batch,
    )
    base = cuda.base
    f_gpu = torch.as_tensor(ff, dtype=torch.float64, device=device)
    g_gpu = torch.as_tensor(gg, dtype=torch.float64, device=device)
    positive_inf, negative_inf = base.positive_inf, base.negative_inf

    timings = _CudaEventTimings(torch, device)
    sign_fallbacks = 0
    cpu_transfer_seconds = scalar_sync_seconds = 0.0
    hellinger_seconds = exact_seconds = packing_seconds = 0.0
    dual_pruned = hellinger_pruned = exact_count = violations = 0
    maximum = 0.0

    def exact_residual(costs: Any, rows: Any, columns: Any) -> tuple[Any, Any]:
        """Compute a GPU residual and retain an ambiguity mask on-device."""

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
            16 * np.finfo(float).eps * magnitude + 16 * np.nextafter(0.0, 1.0), positive_inf
        )
        return value, value.abs() <= bound

    device_rows: list[Any] = []
    device_columns: list[Any] = []
    device_costs: list[Any] = []
    cap = maximum_added_per_source
    total_defined = int(np.count_nonzero(source.defined)) * int(np.count_nonzero(target.defined))
    known_rows_full = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
    defined_working = int(
        np.count_nonzero(source.defined[known_rows_full] & target.defined[known])
    )

    for source_tile, i in enumerate(range(0, n, source_block)):
        ni = min(source_block, n - i)
        best_value = torch.full((ni, cap), -np.inf, dtype=torch.float64, device=device)
        best_col = torch.full((ni, cap), -1, dtype=torch.int64, device=device)
        best_cost = torch.zeros((ni, cap), dtype=torch.float64, device=device)
        working_by_target_tile = _working_edges_by_target_tile(
            ptr,
            known,
            source_start=i,
            source_stop=i + ni,
            target_block=target_block,
        )
        # Keep the registered CSR order within every tile, but upload each
        # sparse edge once rather than compare the whole source-block graph
        # against every target tile on the GPU.
        device_working_by_target_tile = {
            tile: (
                torch.as_tensor(rows, dtype=torch.int64, device=device),
                torch.as_tensor(
                    columns - tile * target_block, dtype=torch.int64, device=device
                ),
            )
            for tile, (rows, columns) in working_by_target_tile.items()
        }
        # Correctness flags and summary reductions stay resident through the
        # whole source block.  Their one bounded D2H read is timed below.
        source_screen_invalid = torch.zeros((), dtype=torch.bool, device=device)
        source_hellinger_pruned = torch.zeros((), dtype=torch.int64, device=device)
        source_dual_pruned = torch.zeros((), dtype=torch.int64, device=device)
        source_violations = torch.zeros((), dtype=torch.int64, device=device)
        source_maximum = torch.zeros((), dtype=torch.float64, device=device)
        source_exact_invalid = torch.zeros((), dtype=torch.bool, device=device)
        source_has_ambiguous = torch.zeros((), dtype=torch.bool, device=device)
        source_local_rows: list[Any] = []
        source_rows: list[Any] = []
        source_columns: list[Any] = []
        source_costs: list[Any] = []
        source_residuals: list[Any] = []
        source_ambiguous_masks: list[Any] = []
        source_tile_spans: list[tuple[int, int]] = []
        source_offset = 0
        for target_tile, j in enumerate(range(0, m, target_block)):
            nj = min(target_block, m - j)
            # Exact block rule: run it before creating any Hellinger tile.
            if block_prunable[source_tile, target_tile]:
                # Only a pruned rectangle needs an omitted-pair count.  In
                # the common active case the GPU masks below account for its
                # pair-local dual rejections, so avoid host sparse work in
                # every Cartesian tile.
                block_known_rows, block_known_columns = working_by_target_tile.get(
                    target_tile,
                    (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)),
                )
                block_defined = int(source_defined_counts[source_tile]) * int(
                    target_defined_counts[target_tile]
                )
                block_working = int(
                    np.count_nonzero(
                        source.defined[i + block_known_rows] & target.defined[block_known_columns]
                    )
                )
                omitted_defined = block_defined - block_working
                dual_pruned += omitted_defined
                continue

            screen_event = timings.begin()
            affinity, upper, lower_h2, defined, possible, threshold = base.block_buffers(ni, nj)
            torch.logical_and(
                base.left_defined[i : i + ni, None],
                base.right_defined[None, j : j + nj],
                out=defined,
            )
            # Fused in-place mask/threshold path.  The Hellinger tile is
            # constructed only after the exact dual rectangle check above.
            threshold.copy_(kappa - f_gpu[i : i + ni, None] - g_gpu[None, j : j + nj])
            torch.mm(base.left_screen[i : i + ni], base.right_screen[j : j + nj].T, out=affinity)
            # Undefined roles are deliberately private/ineligible and carry
            # NaN profile coordinates.  Match the registered check: only a
            # defined pair can make the Hellinger screen numerically invalid.
            torch.logical_not(torch.isfinite(affinity), out=possible)
            possible.logical_or_(affinity < 0).logical_and_(defined)
            source_screen_invalid.logical_or_(possible.any())
            upper.copy_(affinity).add_(base.absolute).div_(1.0 - 16.0 * base.gamma)
            torch.nextafter(upper, positive_inf, out=upper)
            lower_h2.copy_(upper).clamp_max_(1.0)
            torch.sub(1.0, lower_h2, out=lower_h2)
            torch.nextafter(lower_h2, negative_inf, out=lower_h2)
            torch.gt(threshold, 0, out=possible)
            possible.logical_and_(defined)
            # Working edges are neither omitted candidates nor screen work.
            # Mask both denominators before all counter accumulation.
            tile_working = device_working_by_target_tile.get(target_tile)
            if tile_working is not None:
                tile_rows, tile_columns = tile_working
                defined[tile_rows, tile_columns] = False
                possible[tile_rows, tile_columns] = False
            # Pair-local nonpositive dual residuals are exact dual rejections
            # even when a rectangle as a whole could not be skipped.
            source_dual_pruned.add_(defined.sum()).sub_(possible.sum())
            torch.ge(lower_h2, threshold, out=defined)
            defined.logical_and_(possible)
            source_hellinger_pruned.add_(defined.sum())
            torch.lt(lower_h2, threshold, out=defined)
            possible.logical_and_(defined)
            timings.end("hellinger", screen_event)

            # Dynamic ``nonzero`` determines a variable exact-work list.  It
            # is a necessary bounded tile synchronization and is reported,
            # rather than mislabelled as CUDA packing time.
            scalar_tick = time.monotonic()
            packing_event = timings.begin()
            rr, cc = torch.nonzero(possible, as_tuple=True)
            timings.end("packing", packing_event)
            exact_tile_count = int(rr.shape[0])
            scalar_sync_seconds += time.monotonic() - scalar_tick
            tile_start = source_offset
            exact_event = timings.begin()
            for begin in range(0, exact_tile_count, exact_batch):
                local_rows = rr[begin : begin + exact_batch]
                rows = local_rows + i
                columns = cc[begin : begin + exact_batch] + j
                costs = cuda.exact_costs(rows, columns, invalid_flag=source_exact_invalid)
                residual, ambiguous_mask = exact_residual(costs, rows, columns)
                source_local_rows.append(local_rows)
                source_rows.append(rows)
                source_columns.append(columns)
                source_costs.append(costs)
                source_residuals.append(residual)
                source_ambiguous_masks.append(ambiguous_mask)
                source_has_ambiguous.logical_or_(ambiguous_mask.any())
                source_offset += min(exact_batch, exact_tile_count - begin)
            timings.end("exact", exact_event)
            if exact_tile_count:
                source_tile_spans.append((tile_start, source_offset))
        if source_costs:
            all_local_rows = torch.cat(source_local_rows)
            all_rows = torch.cat(source_rows)
            all_columns = torch.cat(source_columns)
            all_costs = torch.cat(source_costs)
            all_residuals = torch.cat(source_residuals)
            # The exact-cost and exact-sign flags remain resident until this
            # bounded source-block summary.  Neither exact batch performs a
            # Python boolean conversion or a host validation read.
            scalar_tick = time.monotonic()
            exact_flags = torch.stack(
                (
                    source_screen_invalid.to(torch.float64),
                    source_exact_invalid.to(torch.float64),
                    source_has_ambiguous.to(torch.float64),
                )
            ).cpu().numpy()
            scalar_sync_seconds += time.monotonic() - scalar_tick
            if bool(exact_flags[0]):
                raise ValueError("NONFINITE_HELLINGER_SCREEN")
            if bool(exact_flags[1]):
                raise ValueError("NUMERICAL_INVALID_TV_COST")
            if bool(exact_flags[2]):
                # One source-boundary compaction replaces per-exact-batch
                # ambiguity ``nonzero`` calls.  Its synchronization and D2H
                # payload are both measured explicitly.
                scalar_tick = time.monotonic()
                ambiguous_positions = torch.nonzero(
                    torch.cat(source_ambiguous_masks), as_tuple=True
                )[0]
                scalar_sync_seconds += time.monotonic() - scalar_tick
                transfer_tick = time.monotonic()
                ambiguous_values = torch.stack(
                    (
                        (kappa - all_costs)[ambiguous_positions],
                        f_gpu[all_rows[ambiguous_positions]],
                        g_gpu[all_columns[ambiguous_positions]],
                    ),
                    dim=1,
                ).cpu().numpy()
                cpu_transfer_seconds += time.monotonic() - transfer_tick
                sign_fallbacks += int(ambiguous_values.shape[0])
                repaired = np.asarray(
                    [_exact_residual_value(row[0], row[1], row[2]) for row in ambiguous_values],
                    dtype=np.float64,
                )
                all_residuals[ambiguous_positions] = torch.as_tensor(
                    repaired, dtype=torch.float64, device=device
                )
            exact_count += source_offset
            for start, stop in source_tile_spans:
                packing_event = timings.begin()
                local_rows = all_local_rows[start:stop]
                columns = all_columns[start:stop]
                costs = all_costs[start:stop]
                values = all_residuals[start:stop]
                bad = values > 0
                rows = local_rows[bad]
                columns = columns[bad]
                costs = costs[bad]
                values = values[bad]
                source_violations.add_(bad.sum())
                torch.maximum(
                    source_maximum,
                    torch.clamp_min(all_residuals[start:stop], 0.0).max(),
                    out=source_maximum,
                )
                counts = torch.bincount(rows, minlength=ni)
                starts = counts.cumsum(0) - counts
                ranks = torch.arange(rows.shape[0], device=device) - torch.repeat_interleave(
                    starts, counts, output_size=rows.shape[0]
                )
                candidates = torch.full(
                    (ni, cap + target_block), -np.inf, dtype=torch.float64, device=device
                )
                candidate_columns = torch.full(
                    (ni, cap + target_block), -1, dtype=torch.int64, device=device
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
                timings.end("packing", packing_event)
        # One source-block synchronization for screen validity, count and
        # maximum, rather than one per Hellinger tile or exact batch.
        sync_tick = time.monotonic()
        source_summary = torch.stack(
            (
                source_screen_invalid.to(torch.float64),
                source_dual_pruned.to(torch.float64),
                source_hellinger_pruned.to(torch.float64),
                source_violations.to(torch.float64),
                source_maximum,
            )
        ).cpu().numpy()
        scalar_sync_seconds += time.monotonic() - sync_tick
        if bool(source_summary[0]):
            raise ValueError("NONFINITE_HELLINGER_SCREEN")
        dual_pruned += int(source_summary[1])
        hellinger_pruned += int(source_summary[2])
        violations += int(source_summary[3])
        maximum = max(maximum, float(source_summary[4]))
        source_hellinger_seconds, source_exact_seconds, source_packing_seconds = timings.flush()
        hellinger_seconds += source_hellinger_seconds
        exact_seconds += source_exact_seconds
        packing_seconds += source_packing_seconds
        valid = best_value > 0
        device_rows.append(torch.arange(i, i + ni, device=device)[:, None].expand(ni, cap)[valid])
        device_columns.append(best_col[valid])
        device_costs.append(best_cost[valid])

    transfer_tick = time.monotonic()
    # Retained additions are copied once after the full Cartesian round; the
    # bounded per-source exact-sign and scalar reads above are also timed.
    rows, columns, costs = (
        torch.cat(device_rows).cpu().numpy(),
        torch.cat(device_columns).cpu().numpy(),
        torch.cat(device_costs).cpu().numpy(),
    )
    cpu_transfer_seconds += time.monotonic() - transfer_tick
    order = np.lexsort((columns, rows))
    torch.cuda.synchronize(device)
    telemetry = SeparationTelemetry(
        pairs_total=n * m,
        pairs_undefined=n * m - total_defined,
        pairs_working=defined_working,
        pairs_dual_pruned=dual_pruned,
        pairs_hellinger_pruned=hellinger_pruned,
        pairs_exact=exact_count,
        violations=violations,
        hellinger_seconds=hellinger_seconds,
        exact_tv_seconds=exact_seconds,
        packing_seconds=packing_seconds,
        cpu_transfer_seconds=cpu_transfer_seconds,
        scalar_sync_seconds=scalar_sync_seconds,
    )
    return OptimizedSeparationResult(
        n,
        m,
        n * m,
        n * m - len(known),
        exact_count,
        violations,
        rows[order].astype(np.int64, copy=False),
        columns[order].astype(np.int64, copy=False),
        costs[order].astype(np.float64, copy=False),
        maximum,
        time.monotonic() - tick,
        int(torch.cuda.max_memory_allocated(device)),
        "CERTIFIED_NO_VIOLATION" if violations == 0 else "VIOLATIONS_FOUND",
        exact_sign_fallbacks=sign_fallbacks,
        telemetry=telemetry,
    )
