"""Blocked GPU proposal retrieval followed by directional exact-cost reranking."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.correspondence.partial_ot import (
    SparsePartialCoupling,
)

_DESCRIPTOR_BLOCK_SIZE = 2048


@dataclass(frozen=True, slots=True, init=False)
class CandidateGraph:
    """Compact source-row CSR graph with atom strings stored once per inventory."""

    source_ids: tuple[str, ...]
    target_ids: tuple[str, ...]
    indptr: NDArray[np.uint32]
    indices: NDArray[np.uint32]
    exact_costs: NDArray[np.float64]
    proposal_width: int

    def __init__(self, edges: tuple[tuple[str, str, float], ...], proposal_width: int) -> None:
        """Compatibility constructor; production uses :meth:`from_coo`."""

        source_ids = tuple(sorted({edge[0] for edge in edges}, key=lambda value: value.encode()))
        target_ids = tuple(sorted({edge[1] for edge in edges}, key=lambda value: value.encode()))
        source_lookup = {atom_id: index for index, atom_id in enumerate(source_ids)}
        target_lookup = {atom_id: index for index, atom_id in enumerate(target_ids)}
        graph = type(self).from_coo(
            source_ids,
            target_ids,
            np.asarray([source_lookup[edge[0]] for edge in edges], dtype=np.uint32),
            np.asarray([target_lookup[edge[1]] for edge in edges], dtype=np.uint32),
            np.asarray([edge[2] for edge in edges], dtype=np.float64),
            proposal_width=proposal_width,
        )
        for field in (
            "source_ids",
            "target_ids",
            "indptr",
            "indices",
            "exact_costs",
            "proposal_width",
        ):
            object.__setattr__(self, field, getattr(graph, field))

    @classmethod
    def from_coo(
        cls,
        source_ids: tuple[str, ...],
        target_ids: tuple[str, ...],
        rows: NDArray[np.integer],
        columns: NDArray[np.integer],
        costs: NDArray[np.floating],
        *,
        proposal_width: int,
    ) -> CandidateGraph:
        if len(set(source_ids)) != len(source_ids) or len(set(target_ids)) != len(target_ids):
            raise ValueError("candidate atom IDs must be unique")
        if len(source_ids) > np.iinfo(np.uint32).max or len(target_ids) > np.iinfo(np.uint32).max:
            raise ValueError("active candidate graph exceeds uint32 indexing")
        row = np.asarray(rows, dtype=np.uint32)
        column = np.asarray(columns, dtype=np.uint32)
        exact = np.asarray(costs, dtype=np.float64)
        if row.ndim != 1 or row.shape != column.shape or row.shape != exact.shape:
            raise ValueError("candidate COO arrays must be aligned vectors")
        if (
            np.any(row >= len(source_ids))
            or np.any(column >= len(target_ids))
            or not np.all(np.isfinite(exact))
            or np.any(exact < 0.0)
            or np.any(exact > 1.0)
        ):
            raise ValueError("candidate COO values are outside the registered inventories")
        if row.size:
            order = np.lexsort((column, row))
            row = row[order]
            column = column[order]
            exact = exact[order]
            key = row.astype(np.uint64) * np.uint64(len(target_ids)) + column
            if np.unique(key).size != key.size:
                raise ValueError("candidate COO coordinates must be unique")
        counts = np.bincount(row.astype(np.int64), minlength=len(source_ids))
        cumulative = np.cumsum(counts, dtype=np.uint64)
        if cumulative.size and cumulative[-1] > np.iinfo(np.uint32).max:
            raise ValueError("active candidate graph exceeds uint32 edge indexing")
        indptr = np.empty(len(source_ids) + 1, dtype=np.uint32)
        indptr[0] = 0
        indptr[1:] = cumulative.astype(np.uint32)
        for value in (indptr, column, exact):
            value.flags.writeable = False
        instance = object.__new__(cls)
        object.__setattr__(instance, "source_ids", source_ids)
        object.__setattr__(instance, "target_ids", target_ids)
        object.__setattr__(instance, "indptr", indptr)
        object.__setattr__(instance, "indices", column)
        object.__setattr__(instance, "exact_costs", exact)
        object.__setattr__(instance, "proposal_width", proposal_width)
        return instance

    @classmethod
    def from_csr(
        cls,
        source_ids: tuple[str, ...],
        target_ids: tuple[str, ...],
        indptr: NDArray[np.integer],
        indices: NDArray[np.integer],
        costs: NDArray[np.floating],
        *,
        proposal_width: int,
    ) -> CandidateGraph:
        """Validate and rehydrate a canonical CSR graph without a COO sort."""

        if len(set(source_ids)) != len(source_ids) or len(set(target_ids)) != len(target_ids):
            raise ValueError("candidate atom IDs must be unique")
        if len(source_ids) > np.iinfo(np.uint32).max or len(target_ids) > np.iinfo(np.uint32).max:
            raise ValueError("active candidate graph exceeds uint32 indexing")
        pointer = np.asarray(indptr, dtype=np.uint32)
        column = np.asarray(indices, dtype=np.uint32)
        exact = np.asarray(costs, dtype=np.float64)
        if (
            pointer.shape != (len(source_ids) + 1,)
            or pointer[0] != 0
            or np.any(pointer[1:] < pointer[:-1])
            or int(pointer[-1]) != column.size
            or exact.shape != column.shape
            or np.any(column >= len(target_ids))
            or not np.all(np.isfinite(exact))
            or np.any(exact < 0.0)
            or np.any(exact > 1.0)
        ):
            raise ValueError("candidate CSR values are outside the registered inventories")
        if column.size > 1:
            row_starts = np.zeros(column.size, dtype=np.bool_)
            starts = pointer[:-1]
            row_starts[starts[starts < column.size]] = True
            if np.any((column[1:] <= column[:-1]) & ~row_starts[1:]):
                raise ValueError("candidate CSR columns must be strictly ordered within rows")
        pointer = pointer.copy()
        column = column.copy()
        exact = exact.copy()
        for value in (pointer, column, exact):
            value.flags.writeable = False
        instance = object.__new__(cls)
        object.__setattr__(instance, "source_ids", source_ids)
        object.__setattr__(instance, "target_ids", target_ids)
        object.__setattr__(instance, "indptr", pointer)
        object.__setattr__(instance, "indices", column)
        object.__setattr__(instance, "exact_costs", exact)
        object.__setattr__(instance, "proposal_width", proposal_width)
        return instance

    def coo(self) -> tuple[NDArray[np.uint32], NDArray[np.uint32], NDArray[np.float64]]:
        rows = np.repeat(
            np.arange(len(self.source_ids), dtype=np.uint32),
            np.diff(self.indptr.astype(np.int64)),
        )
        return rows, self.indices, self.exact_costs

    @property
    def edges(self) -> tuple[tuple[str, str, float], ...]:
        """Materialize strings only at compatibility/report boundaries."""

        rows, columns, costs = self.coo()
        return tuple(
            (self.source_ids[int(source)], self.target_ids[int(target)], float(cost))
            for source, target, cost in zip(rows, columns, costs, strict=True)
        )


@dataclass(frozen=True, slots=True)
class AdaptiveExactSparsePath:
    """Final exact sparse graph and certified coupling path over a full inventory."""

    graph: CandidateGraph
    couplings: dict[float, SparsePartialCoupling]
    final_width: int
    certified: bool


def _blocked_bidirectional_topk(
    source: NDArray[np.float32],
    target: NDArray[np.float32],
    source_ids: tuple[str, ...],
    target_ids: tuple[str, ...],
    *,
    width: int,
    block_size: int,
    device: torch.device,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """Exhaustively retain canonical top-k descriptor neighbors in both directions."""

    source_canonical = np.asarray(
        sorted(range(len(source_ids)), key=lambda index: source_ids[index].encode()),
        dtype=np.uint32,
    )
    target_canonical = np.asarray(
        sorted(range(len(target_ids)), key=lambda index: target_ids[index].encode()),
        dtype=np.uint32,
    )
    source_rank = np.empty(len(source_ids), dtype=np.int64)
    target_rank = np.empty(len(target_ids), dtype=np.int64)
    source_rank[source_canonical] = np.arange(len(source_canonical))
    target_rank[target_canonical] = np.arange(len(target_canonical))
    source_retained = min(width, len(source_ids))
    target_retained = min(width, len(target_ids))
    source_to_target = np.empty((len(source_ids), target_retained), dtype=np.uint32)
    target_to_source = np.empty((len(target_ids), source_retained), dtype=np.uint32)
    reverse_scores = torch.empty(
        (len(target_ids), source_retained),
        dtype=torch.as_tensor(source).dtype,
        device=device,
    )
    reverse_ranks = torch.empty(
        (len(target_ids), source_retained), dtype=torch.int64, device=device
    )
    started = time.monotonic()
    total_blocks = (len(source_ids) + block_size - 1) // block_size

    def merge(
        best_scores: torch.Tensor,
        best_ranks: torch.Tensor,
        scores: torch.Tensor,
        ranks: torch.Tensor,
        retained: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.cat((best_scores, scores), dim=1)
        ranks = torch.cat((best_ranks, ranks), dim=1)
        canonical_order = torch.argsort(ranks, dim=1, stable=True)
        scores = torch.gather(scores, 1, canonical_order)
        ranks = torch.gather(ranks, 1, canonical_order)
        score_order = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :retained]
        return torch.gather(scores, 1, score_order), torch.gather(ranks, 1, score_order)

    for source_start in range(0, len(source_ids), block_size):
        source_stop = min(source_start + block_size, len(source_ids))
        source_block = torch.as_tensor(source[source_start:source_stop], device=device)
        best_scores = source_block.new_empty((source_block.shape[0], 0))
        best_ranks = torch.empty((source_block.shape[0], 0), dtype=torch.int64, device=device)
        source_ranks = torch.as_tensor(source_rank[source_start:source_stop], device=device)
        previous_source = min(source_start, source_retained)
        current_source = min(source_stop, source_retained)
        for target_start in range(0, len(target_ids), block_size):
            target_stop = min(target_start + block_size, len(target_ids))
            target_block = torch.as_tensor(target[target_start:target_stop], device=device)
            scores = source_block @ target_block.T
            target_ranks = torch.as_tensor(
                target_rank[target_start:target_stop], device=device
            ).expand(
                len(source_block), -1
            )
            best_scores, best_ranks = merge(
                best_scores, best_ranks, scores, target_ranks, target_retained
            )
            reverse_scores[target_start:target_stop, :current_source], reverse_ranks[
                target_start:target_stop, :current_source
            ] = merge(
                reverse_scores[target_start:target_stop, :previous_source],
                reverse_ranks[target_start:target_stop, :previous_source],
                scores.T,
                source_ranks.unsqueeze(0).expand(len(target_block), -1),
                current_source,
            )
        source_to_target[source_start:source_stop] = target_canonical[
            best_ranks.cpu().numpy().astype(np.int64, copy=False)
        ]
        completed = source_start // block_size + 1
        elapsed = time.monotonic() - started
        eta = elapsed * (total_blocks - completed) / completed
        print(
            f"E4 retrieval blocks {completed}/{total_blocks} elapsed={elapsed:.1f}s eta={eta:.1f}s",
            file=sys.stderr,
            flush=True,
        )
    target_to_source[:] = source_canonical[
        reverse_ranks.cpu().numpy().astype(np.int64, copy=False)
    ]
    return source_to_target, target_to_source


def _normalized_exact_profiles(values: ArrayLike, name: str) -> NDArray[np.float64]:
    profiles = np.asarray(values, dtype=np.float64)
    if profiles.ndim != 2 or not profiles.size or not np.all(np.isfinite(profiles)):
        raise ValueError(f"{name} profiles must be a nonempty finite matrix")
    if np.any(profiles < 0.0):
        raise ValueError(f"{name} role profiles must be nonnegative")
    scale = np.max(np.abs(profiles), axis=1)
    if np.any(scale == 0.0):
        raise ValueError(f"{name} role profiles must have positive energy")
    scaled = profiles / scale[:, None]
    norm = np.sqrt(np.sum(scaled * scaled, axis=1, dtype=np.float64))
    return np.ascontiguousarray(scaled / norm[:, None], dtype=np.float64)


def exact_bidirectional_profile_graph(
    source_profiles: ArrayLike,
    target_profiles: ArrayLike,
    *,
    width: int,
    source_ids: tuple[str, ...] | None = None,
    target_ids: tuple[str, ...] | None = None,
    device: torch.device | None = None,
    block_size: int = _DESCRIPTOR_BLOCK_SIZE,
) -> CandidateGraph:
    """Return the exact-cosine forward/reverse top-width union without a dense matrix."""

    source = _normalized_exact_profiles(source_profiles, "source")
    target = _normalized_exact_profiles(target_profiles, "target")
    if source.shape[1] != target.shape[1]:
        raise ValueError("source and target profiles require one shared coordinate axis")
    if isinstance(width, bool) or width <= 0:
        raise ValueError("exact graph width must be a positive integer")
    source_names = source_ids or tuple(f"source/{index:012d}" for index in range(len(source)))
    target_names = target_ids or tuple(f"target/{index:012d}" for index in range(len(target)))
    if len(source_names) != len(source) or len(target_names) != len(target):
        raise ValueError("exact graph IDs must align with profile rows")
    selected_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    forward, reverse = _blocked_bidirectional_topk(
        source,
        target,
        source_names,
        target_names,
        width=width,
        block_size=block_size,
        device=selected_device,
    )
    forward_rows = np.repeat(np.arange(len(source), dtype=np.uint32), forward.shape[1])
    reverse_columns = np.repeat(np.arange(len(target), dtype=np.uint32), reverse.shape[1])
    rows = np.concatenate((forward_rows, reverse.reshape(-1)))
    columns = np.concatenate((forward.reshape(-1), reverse_columns))
    keys = rows.astype(np.uint64) * np.uint64(len(target)) + columns
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    keep = np.ones(sorted_keys.size, dtype=np.bool_)
    if sorted_keys.size > 1:
        keep[1:] = sorted_keys[1:] != sorted_keys[:-1]
    order = order[keep]
    rows = rows[order]
    columns = columns[order]
    cosine = np.sum(
        source[rows.astype(np.int64)] * target[columns.astype(np.int64)],
        axis=1,
        dtype=np.float64,
    )
    tolerance = 64.0 * np.finfo(np.float64).eps
    if np.any(cosine < -tolerance) or np.any(cosine > 1.0 + tolerance):
        raise ValueError("NUMERICAL_INVALID_ROLE_COST")
    costs = 1.0 - np.clip(cosine, 0.0, 1.0)
    return CandidateGraph.from_coo(
        source_names,
        target_names,
        rows,
        columns,
        costs,
        proposal_width=width,
    )


def _omitted_edges_are_strictly_excluded(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    graph: CandidateGraph,
    couplings: dict[float, SparsePartialCoupling],
    *,
    tolerance: float,
    query_block_size: int,
    target_block_size: int,
) -> bool:
    rows, columns, _costs = graph.coo()
    retained_keys = np.sort(
        rows.astype(np.uint64) * np.uint64(len(target)) + columns.astype(np.uint64)
    )
    boundary = 64.0 * np.finfo(np.float64).eps
    for query_start in range(0, len(source), query_block_size):
        query_stop = min(query_start + query_block_size, len(source))
        for target_start in range(0, len(target), target_block_size):
            target_stop = min(target_start + target_block_size, len(target))
            cosine = source[query_start:query_stop] @ target[target_start:target_stop].T
            if np.any(cosine < -boundary) or np.any(cosine > 1.0 + boundary):
                raise ValueError("NUMERICAL_INVALID_ROLE_COST")
            cost = 1.0 - np.clip(cosine, 0.0, 1.0)
            block_rows = np.arange(query_start, query_stop, dtype=np.uint64)[:, None]
            block_columns = np.arange(target_start, target_stop, dtype=np.uint64)[None, :]
            keys = block_rows * np.uint64(len(target)) + block_columns
            locations = np.searchsorted(retained_keys, keys)
            retained = locations < retained_keys.size
            retained[retained] &= retained_keys[locations[retained]] == keys[retained]
            for kappa, coupling in couplings.items():
                beneficial_omitted = (~retained) & (cost < kappa)
                if not np.any(beneficial_omitted):
                    continue
                slack = (
                    coupling.source_capacity_dual[query_start:query_stop, None]
                    + coupling.target_capacity_dual[None, target_start:target_stop]
                    - (kappa - cost)
                )
                if np.any(slack[beneficial_omitted] <= tolerance):
                    return False
    return True
