"""K=16 coarse weight-atom grouping over the native, per-matrix atom order.

``enumerate_native_weight_slices`` (``atoms/native.py``) enumerates every fine
weight atom contiguously per ``(layer, atom_class)`` native matrix -- 224
matrices for the registered decoder architectures.  This module builds the
K=16 coarse groups on top of that order without ever letting a group span two
matrices: the group boundary must be a strict refinement of the matrix
boundary, never the reverse.

Two partitions are supported, both represented the same way -- a dense
``(group_count, group_size)`` matrix of fine atom indices, each row already
sorted ascending for a canonical, order-independent reduction:

* ``contiguous_partition`` -- fixed groups of 16 in native coordinate order.
  This is a pure function of the block layout; it needs no per-endpoint data
  and is the structural baseline.
* the "reference-derived similar-role" partition (built in
  ``geometry/l1_tv/coarse16_partition.py``, which depends on this module) reorders
  atoms *within* each block by role similarity before slicing into groups of
  16; the block-boundary discipline enforced here is unconditional for that
  partition too.

Nothing here reads or writes a bank file; this module is pure atom-structure
bookkeeping so it can be exercised with plain in-memory fixtures.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from functional_correspondence.atoms.native import NativeWeightSlice

GROUP_SIZE: Final[int] = 16


@dataclass(frozen=True, slots=True)
class NativeBlock:
    """One contiguous ``(layer, atom_class)`` native matrix's atom-index span."""

    layer: int
    atom_class: str
    axis: str
    start: int
    stop: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop <= self.start:
            raise ValueError("native block span must be nonempty and ordered")

    @property
    def size(self) -> int:
        return self.stop - self.start


def native_blocks_from_slices(
    slices: Sequence[NativeWeightSlice], *, group_size: int = GROUP_SIZE
) -> tuple[NativeBlock, ...]:
    """Recover the 224 contiguous per-matrix blocks and verify K=16 divisibility.

    Raises rather than assumes: every ``(layer, atom_class)`` key must occur as
    exactly one contiguous run whose coordinates ascend ``0, 1, ..., size - 1``
    (the contract ``enumerate_native_weight_slices`` documents), and every
    block's size must be evenly divisible by ``group_size``.  A model whose
    native matrices are not uniformly K=16-divisible must fail here, not
    silently reshape.
    """

    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    if not slices:
        raise ValueError("native weight slices must be nonempty")
    blocks: list[NativeBlock] = []
    seen_keys: set[tuple[int, str]] = set()
    key = None
    axis = None
    start = 0
    for index, atom in enumerate(slices):
        current_key = (atom.layer, atom.atom_class)
        if current_key != key:
            if key is not None:
                blocks.append(NativeBlock(key[0], key[1], axis, start, index))
            if current_key in seen_keys:
                raise ValueError(
                    f"native matrix (layer={atom.layer}, atom_class={atom.atom_class}) "
                    "is not one contiguous run"
                )
            seen_keys.add(current_key)
            key, axis, start = current_key, atom.axis, index
        elif atom.axis != axis:
            raise ValueError(
                f"native matrix (layer={atom.layer}, atom_class={atom.atom_class}) "
                "mixes input and output axes"
            )
        if atom.coordinate != index - start:
            raise ValueError(
                f"native matrix (layer={atom.layer}, atom_class={atom.atom_class}) "
                "coordinates are not contiguous ascending from zero"
            )
    blocks.append(NativeBlock(key[0], key[1], axis, start, len(slices)))
    for block in blocks:
        if block.size % group_size != 0:
            raise ValueError(
                f"NATIVE_BLOCK_NOT_DIVISIBLE_BY_{group_size}: "
                f"layer={block.layer} atom_class={block.atom_class} size={block.size}"
            )
    return tuple(blocks)


def block_of_atom(blocks: Sequence[NativeBlock], fine_atom_count: int) -> NDArray[np.int64]:
    """Return, for every fine atom index, the index into ``blocks`` covering it."""

    if sum(block.size for block in blocks) != fine_atom_count:
        raise ValueError("blocks do not exactly cover the fine atom count")
    owner = np.empty(fine_atom_count, dtype=np.int64)
    for block_index, block in enumerate(blocks):
        owner[block.start : block.stop] = block_index
    return owner


def contiguous_partition_members(
    blocks: Sequence[NativeBlock], *, group_size: int = GROUP_SIZE
) -> NDArray[np.int64]:
    """Fixed groups of ``group_size`` in native coordinate order, per block.

    Every block was already verified divisible by ``group_size`` by
    ``native_blocks_from_slices``; this function re-verifies it defensively so
    it never silently truncates a caller-assembled block list.
    """

    rows: list[NDArray[np.int64]] = []
    for block in blocks:
        if block.size % group_size != 0:
            raise ValueError(
                f"NATIVE_BLOCK_NOT_DIVISIBLE_BY_{group_size}: "
                f"layer={block.layer} atom_class={block.atom_class} size={block.size}"
            )
        coordinates = np.arange(block.start, block.stop, dtype=np.int64)
        rows.append(coordinates.reshape(-1, group_size))
    return np.concatenate(rows, axis=0)


def validate_partition_members(
    members: NDArray[np.int64],
    blocks: Sequence[NativeBlock],
    *,
    fine_atom_count: int,
    group_size: int = GROUP_SIZE,
) -> None:
    """Verify ``members`` is a group_size-wise partition that respects block boundaries."""

    array = np.asarray(members)
    if (
        array.ndim != 2
        or array.shape[1] != group_size
        or array.dtype.kind not in "iu"
        or array.shape[0] * group_size != fine_atom_count
    ):
        raise ValueError("coarse partition members must be a (group_count, group_size) int matrix")
    flat = array.reshape(-1)
    if flat.min(initial=0) < 0 or flat.max(initial=-1) >= fine_atom_count:
        raise ValueError("coarse partition members reference an out-of-range fine atom index")
    if not np.array_equal(np.sort(flat), np.arange(fine_atom_count, dtype=flat.dtype)):
        raise ValueError("coarse partition members must partition every fine atom exactly once")
    if not np.all(np.diff(array, axis=1) > 0):
        raise ValueError("coarse partition members must be sorted ascending within each group")
    owner = block_of_atom(blocks, fine_atom_count)
    group_owner = owner[array]
    if not np.all(group_owner == group_owner[:, :1]):
        raise ValueError("coarse partition group straddles a native matrix boundary")


__all__ = [
    "GROUP_SIZE",
    "NativeBlock",
    "block_of_atom",
    "contiguous_partition_members",
    "native_blocks_from_slices",
    "validate_partition_members",
]
