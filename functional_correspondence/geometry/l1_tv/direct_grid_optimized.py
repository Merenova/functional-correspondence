"""Opt-in one-pass exact direct readouts for the fixed kappa grid of the L1-TV couplings.

This is deliberately a readout-only optimization.  It evaluates every
defined source--target pair once with the registered canonical float64 TV
arithmetic, then derives the representative-independent no-partner summaries
for every frozen resolution.  It neither constructs a transport graph nor
changes any certified coupling producer.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.geometry.l1_tv.amount_role_cost import E4_KAPPAS
from functional_correspondence.geometry.l1_tv.separation import (
    CUDA_VERSION,
    CompactL1TVFactors,
    CudaTVWorkspace,
)
from functional_correspondence.geometry.l1_tv.separation_optimized import (
    OPTIMIZED_VERSION,
    OptimizedCudaTVWorkspace,
    _optimized_workspace_or_create,
)

CUDA_DIRECT_GRID_VERSION = "l1-tv-direct-grid-cuda/max-kappa-exact-refine/frozen-e4-kappas/v1"
"""CUDA producer version; distinct from the CPU direct-grid reference."""

_CUDA_DEFINED_STATUS = "EXACT_COMPLETE_CARTESIAN_DIRECT_GRID_CUDA"
_CUDA_NO_DEFINED_PAIR_STATUS = "NO_DEFINED_ROLE_PAIRS_CUDA"


def _freeze_bool(values: NDArray[np.bool_]) -> NDArray[np.bool_]:
    frozen = np.ascontiguousarray(values, dtype=np.bool_)
    frozen.flags.writeable = False
    return frozen


def _mass_vector(values: ArrayLike, *, name: str, count: int) -> NDArray[np.float64]:
    mass = np.asarray(values, dtype=np.float64)
    if mass.ndim != 1 or mass.shape != (count,):
        raise ValueError(f"{name} mass must align with its atom inventory")
    if not np.all(np.isfinite(mass)) or np.any(mass < 0.0):
        raise ValueError(f"{name} mass must be finite and nonnegative")
    return mass


def _frozen_grid(kappas: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    try:
        grid = tuple(float(kappa) for kappa in kappas)
    except (TypeError, ValueError) as exc:
        raise ValueError("kappas must be the frozen E4 kappa grid") from exc
    if grid != E4_KAPPAS:
        raise ValueError("kappas must be the frozen E4 kappa grid")
    return grid


@dataclass(frozen=True, slots=True)
class DirectTVGridPoint:
    """One representative-independent direct role-incompatibility readout."""

    kappa: float
    source_no_partner_mass: float
    target_no_partner_mass: float
    eligible_pairs: int
    source_has_partner: NDArray[np.bool_]
    target_has_partner: NDArray[np.bool_]
    claim_scope: str = "REPRESENTATIVE_INDEPENDENT_FROM_M_K_KAPPA"


@dataclass(frozen=True, slots=True)
class CudaDirectTVGridMetadata:
    """Engineering settings of one CUDA direct-grid readout."""

    producer_version: str
    underlying_cuda_version: str
    exact_primitive_version: str
    frozen_kappas: tuple[float, ...]
    maximum_kappa: float
    cuda_device: str
    screen_dtype: str
    source_block: int
    target_block: int
    exact_batch: int
    cuda_stream_semantics: str


@dataclass(frozen=True, slots=True)
class CudaDirectTVGridScan:
    """One max-kappa CUDA screen plus exact all-grid direct readouts."""

    source_count: int
    target_count: int
    pairs_covered: int
    defined_pairs: int
    hellinger_pruned: int
    exact_pairs_evaluated: int
    dynamic_compaction_tiles: int
    # Host wall time from issuing dynamic compaction through observing its
    # shape.  It includes the necessary stream barrier for queued Hellinger
    # and mask work; it is not an isolated ``torch.nonzero`` kernel duration.
    dynamic_compaction_sync_seconds: float
    seconds: float
    status: str
    points: tuple[DirectTVGridPoint, ...]
    metadata: CudaDirectTVGridMetadata


def _cuda_workspace_or_create(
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
    """Acquire reusable geometry plus preallocated no-sync exact buffers."""

    return _optimized_workspace_or_create(
        source,
        target,
        workspace=workspace,
        device=device,
        screen_dtype=screen_dtype,
        source_block=source_block,
        target_block=target_block,
        exact_batch=exact_batch,
    )


def scan_direct_tv_grid_cuda(
    source: CompactL1TVFactors,
    target: CompactL1TVFactors,
    *,
    source_mass: ArrayLike,
    target_mass: ArrayLike,
    kappas: tuple[float, ...] | list[float] = E4_KAPPAS,
    source_block: int = 32,
    target_block: int = 2048,
    exact_batch: int = 32768,
    device: str = "cuda:0",
    screen_dtype: str = "float32",
    workspace: OptimizedCudaTVWorkspace | CudaTVWorkspace | None = None,
) -> CudaDirectTVGridScan:
    """Run one registered-equivalent maximum-kappa CUDA screen.

    The sole Hellinger decision is the registered outward proof
    ``TV >= max(E4_KAPPAS)``.  Consequently every pair it omits is ineligible
    for all nine resolutions.  Every remaining pair is refined once through
    :meth:`OptimizedCudaTVWorkspace.exact_costs`, then classified under every strict
    frozen ``K < kappa`` predicate while its rows and columns stay on device.
    ``torch.nonzero`` has variable output cardinality, so obtaining its shape
    performs one bounded host synchronization per tile.  The reported
    ``dynamic_compaction_sync_seconds`` is barrier-stall-inclusive wall time:
    it includes prerequisite queued Hellinger/mask work, not just the
    compaction kernel.  No candidate vectors, full edge products, or per-tile
    CUDA event lists cross to the host.
    """

    import torch

    grid = _frozen_grid(kappas)
    if (
        source.kind != target.kind
        or source.profiles.shape[1] != target.profiles.shape[1]
        or min(source_block, target_block, exact_batch) < 1
        or screen_dtype not in {"float32", "float64"}
    ):
        raise ValueError("invalid CUDA direct TV grid scan")
    if screen_dtype == "float32" and (
        torch.get_float32_matmul_precision() != "highest" or torch.backends.cuda.matmul.allow_tf32
    ):
        raise ValueError("FLOAT32_INTERVAL_REQUIRES_IEEE_GEMM_NOT_TF32")
    source_mass_array = _mass_vector(source_mass, name="source", count=source.profiles.shape[0])
    target_mass_array = _mass_vector(target_mass, name="target", count=target.profiles.shape[0])

    tick = time.monotonic()
    torch.cuda.init()
    cuda = _cuda_workspace_or_create(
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
    n, _dimension = source.profiles.shape
    m = target.profiles.shape[0]
    maximum_kappa = grid[-1]
    source_has = torch.zeros((len(grid), n), dtype=torch.bool, device=device)
    target_has = torch.zeros((len(grid), m), dtype=torch.bool, device=device)
    counters = torch.zeros(len(grid) + 2, dtype=torch.int64, device=device)
    # counters[0] = Hellinger-pruned, counters[1] = exact refined, and the
    # remaining entries are compatible-edge counts in frozen grid order.
    invalid_screen = torch.zeros((), dtype=torch.bool, device=device)
    invalid_exact = torch.zeros((), dtype=torch.bool, device=device)
    dynamic_compaction_tiles = 0
    dynamic_compaction_sync_seconds = 0.0

    for i in range(0, n, source_block):
        ni = min(source_block, n - i)
        for j in range(0, m, target_block):
            nj = min(target_block, m - j)
            affinity, upper, lower_h2, defined, possible, _threshold = base.block_buffers(ni, nj)
            torch.logical_and(
                base.left_defined[i : i + ni, None],
                base.right_defined[None, j : j + nj],
                out=defined,
            )
            torch.mm(base.left_screen[i : i + ni], base.right_screen[j : j + nj].T, out=affinity)
            # Keep validation on device until the full scan completes.  This
            # matches the registered rejection condition without a per-tile
            # host boolean transfer.
            torch.logical_not(torch.isfinite(affinity), out=possible)
            possible.logical_or_(affinity < 0).logical_and_(defined)
            invalid_screen.logical_or_(possible.any())

            upper.copy_(affinity).add_(base.absolute).div_(1.0 - 16.0 * base.gamma)
            torch.nextafter(upper, base.positive_inf, out=upper)
            lower_h2.copy_(upper).clamp_max_(1.0)
            torch.sub(1.0, lower_h2, out=lower_h2)
            torch.nextafter(lower_h2, base.negative_inf, out=lower_h2)
            # ``possible`` first means screen-pruned, then is inverted below
            # to mean the exact-refinement candidate set.
            torch.ge(lower_h2, maximum_kappa, out=possible)
            possible.logical_and_(defined)
            counters[0].add_(torch.count_nonzero(possible))
            possible.logical_not_().logical_and_(defined)
            compaction_tick = time.monotonic()
            rows, columns = torch.nonzero(possible, as_tuple=True)
            exact_tile_count = int(rows.shape[0])
            dynamic_compaction_sync_seconds += time.monotonic() - compaction_tick
            dynamic_compaction_tiles += 1
            counters[1].add_(rows.numel())
            for begin in range(0, exact_tile_count, exact_batch):
                batch_rows = rows[begin : begin + exact_batch] + i
                batch_columns = columns[begin : begin + exact_batch] + j
                costs = cuda.exact_costs(batch_rows, batch_columns, invalid_flag=invalid_exact)
                for index, kappa in enumerate(grid):
                    keep = costs < kappa
                    counters[index + 2].add_(torch.count_nonzero(keep))
                    source_has[index, batch_rows[keep]] = True
                    target_has[index, batch_columns[keep]] = True

    # After the explicitly measured dynamic-compaction waits, this final
    # synchronization transfers scalar health/counter state and fixed endpoint
    # masks after every GPU mutation has completed.
    torch.cuda.synchronize(device)
    if bool(invalid_screen):
        raise ValueError("NONFINITE_HELLINGER_SCREEN")
    if bool(invalid_exact):
        raise ValueError("NUMERICAL_INVALID_TV_COST")
    counters_cpu = counters.cpu().numpy()
    source_has_cpu = source_has.cpu().numpy()
    target_has_cpu = target_has.cpu().numpy()
    defined_pairs = int(np.count_nonzero(source.defined)) * int(np.count_nonzero(target.defined))
    hellinger_pruned, exact_pairs = (int(counters_cpu[0]), int(counters_cpu[1]))
    if hellinger_pruned + exact_pairs != defined_pairs:
        raise RuntimeError("CUDA direct TV grid did not account for every defined pair")
    status = _CUDA_DEFINED_STATUS if defined_pairs else _CUDA_NO_DEFINED_PAIR_STATUS
    points = tuple(
        DirectTVGridPoint(
            kappa=kappa,
            source_no_partner_mass=float(source_mass_array[~source_has_cpu[index]].sum()),
            target_no_partner_mass=float(target_mass_array[~target_has_cpu[index]].sum()),
            eligible_pairs=int(counters_cpu[index + 2]),
            source_has_partner=_freeze_bool(source_has_cpu[index]),
            target_has_partner=_freeze_bool(target_has_cpu[index]),
        )
        for index, kappa in enumerate(grid)
    )
    metadata = CudaDirectTVGridMetadata(
        producer_version=CUDA_DIRECT_GRID_VERSION,
        underlying_cuda_version=CUDA_VERSION,
        exact_primitive_version=OPTIMIZED_VERSION,
        frozen_kappas=grid,
        maximum_kappa=maximum_kappa,
        cuda_device=device,
        screen_dtype=screen_dtype,
        source_block=source_block,
        target_block=target_block,
        exact_batch=exact_batch,
        cuda_stream_semantics="CURRENT_STREAM_ON_METADATA_CUDA_DEVICE",
    )
    return CudaDirectTVGridScan(
        source_count=n,
        target_count=m,
        pairs_covered=n * m,
        defined_pairs=defined_pairs,
        hellinger_pruned=hellinger_pruned,
        exact_pairs_evaluated=exact_pairs,
        dynamic_compaction_tiles=dynamic_compaction_tiles,
        dynamic_compaction_sync_seconds=dynamic_compaction_sync_seconds,
        seconds=time.monotonic() - tick,
        status=status,
        points=points,
        metadata=metadata,
    )
