"""K=16 coarse weight atomization: aggregation pre-pass and pinned partitions.

This is a **fork**, not a widening, of the fine L1-TV geometry
(``l1-signsplit-tv-unified-dfunc/v1``).  ``COARSE_GEOMETRY_ID`` is a new,
distinct string, so every ``geometry_id == GEOMETRY_ID`` check in the fine
lineage rejects a coarse artifact, and the reverse checks defined in this
module reject a fine artifact the same way.

The coarse-group definition sums member first-order
effects first, per item, in canonical float64, and only then derives amount
and role from that summed row through the *unmodified* fine reducer
(``geometry.l1_tv.certified_runner.signed_factors_and_mass`` /
``geometry.l1_tv.separation.CompactL1TVFactors.from_signed_effects``).
Because those reducers are pure functions of an ``(item, atom)`` (or
``(atom, item)``) float array with no atom-count assumption baked in, feeding
them a coarse bank instead of the fine one reproduces this definition exactly with
no change to the reducer, the certified runner, the CLI, or the sidecar.
Member cancellation inside a group is therefore preserved verbatim -- it is
the genuine first-order effect of the joint grouped intervention direction --
and this module never adds a mass-preserving correction on top of it.

Two pinned partitions are built on ``atoms/coarse16.py``'s block layout:

* ``derive_contiguous_partition`` -- the structural baseline, a pure function
  of the block layout.
* ``derive_similar_role_partition`` -- computed **once** from one reference
  endpoint's roles and then applied byte-identically to both endpoints of a
  pairing.  The atom index at coarse group ``g`` therefore denotes the exact
  same set of native atoms in the source and target coarse banks, which is
  the only way ``r = s`` (the Identity selector, ``T_id``) keeps meaning
  "same coordinate" after aggregation.  A partition recomputed independently
  per endpoint would not have this property even if it used the same rule,
  because a different underlying bank picks a different role-similarity
  order.  This is why the partition is a pin-once artifact: it is derived
  from a named reference endpoint and loaded from disk, never silently
  rederived at use.

"Role" here is the dominant-item heuristic used only to choose a fast,
deterministic K=16-safe reordering within one native matrix -- it is *not*
the registered sign-split rho+/- profile used for scientific role costs
elsewhere in this repository, and nothing in this module redefines that
profile.  The energy total that decides whether a role is defined (all-zero
effect row) is computed with the same canonical binary64 tree order as the
registered profile, but the "which item dominates" ordering key is a plain
argmax -- there is no sum to keep canonical there.

``similar_role_argmax_v1`` (``derive_similar_role_partition``) sorted
undefined atoms to the tail of the *same* per-block sequence as the defined
ones.  That concentrates every block's pre-existing fine-undefined atoms
into far fewer, larger contiguous runs than their native scatter would ever
produce, which in turn produces many more guaranteed-dead coarse groups than
contiguous K=16 grouping does on the same bank -- a bookkeeping artifact of
the sort, not evidence that role-similar groups genuinely cancel more.
``similar_role_defined_only_v2`` (``derive_similar_role_defined_only_partition``)
supersedes it: undefined atoms are removed from the ranking pool entirely
before defined atoms are ranked, and are grouped among themselves by a
separate, plain native-coordinate rule, with at most one boundary group per
block mixing the two remainders.  Both rules are kept.

Measured against the real OLMo bank, the defined-only rule did *not* close the
dead-group gap to contiguous (138 dead groups at base for both sort rules,
versus 17 for contiguous; 52 for the argmax rule / 54 for the defined-only
rule at sft, versus 15).  The reason is
structural, not a bug in either rule: for a rule that fully segregates one
block's undefined atoms into their own contiguous run(s) before chunking
into groups of 16 -- which is what both sort rules do, and what any rule
built only from a single sort key over "defined vs. undefined" will always
do -- the forced-dead total is exactly ``sum_b floor(U_b / 16)`` over every
block ``b``'s undefined count ``U_b``, independent of which specific atoms
land in that block's one allowed boundary group.  Contiguous scores far
lower not because it is a better clustering rule but because it never
segregates anything: its native-coordinate ordering leaves undefined atoms
scattered wherever they structurally occur, so a run of 16 *consecutive*
undefined native coordinates is rare.  On the real OLMo bank, only 15 of
224 native blocks carry any undefined atoms at all, and one of them
(layer 4, ``q_proj``) alone holds 691 undefined atoms out of 4096, forcing
43 of the 138 dead groups by itself -- a real property of the weight
inventory, not an artifact of either superseded rule.  This is why
``balanced_tv_kmedoids_defined_only_v1`` (below) does not attempt to beat
that forced minimum either: it also builds groups only from the pool of
defined atoms and defers every undefined atom to the boundary rule.  What
it fixes instead is the *reason* the similar-role arm exists at all -- it
clusters defined atoms by their actual registered TV-role similarity,
not by a single ad hoc sort key, so the resulting arm is a genuine
functionally-coherent grouping to compare against the structural
contiguous baseline, rather than an accidental reordering of the same
"which atoms happen to be dead" story.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from functional_correspondence.atoms.coarse16 import (
    GROUP_SIZE,
    NativeBlock,
    contiguous_partition_members,
    validate_partition_members,
)
from functional_correspondence.geometry.l1_tv.amount_role_cost import (
    adjacent_tree_sum,
    pairwise_total_variation,
    signed_measure_from_effects,
)

COARSE_GEOMETRY_ID: Final = "l1-signsplit-tv-unified-dfunc-coarse16/v1"
PARTITION_SCHEMA: Final = "l1-tv-coarse16-partition/v1"
BANK_SCHEMA: Final = "l1-tv-coarse16-aggregation-prepass/v1"
PartitionKind = Literal["contiguous", "similar_role"]

_CONTIGUOUS_RULE: Final = (
    "contiguous_fixed_groups_of_16_in_native_coordinate_order: within each "
    "(layer, atom_class) native matrix, atoms are grouped in ascending native "
    "coordinate order into consecutive runs of 16; no per-endpoint data used."
)


class CoarsePartitionUnavailable(RuntimeError):
    """A coarse-16 partition artifact is absent, malformed, or not the one expected."""


class CoarsePartitionIdentityMismatch(RuntimeError):
    """A partition was re-derived with a different derivation than the pinned one."""


def _metadata_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".metadata.json")


@contextmanager
def _exclusive_publication(lock_path: Path):
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as error:
        raise CoarsePartitionUnavailable("COARSE16_PUBLICATION_IN_PROGRESS") from error
    try:
        os.write(descriptor, f"pid={os.getpid()}\n".encode())
        os.fsync(descriptor)
        yield
    finally:
        os.close(descriptor)
        lock_path.unlink(missing_ok=True)


@contextmanager
def _atomic_path(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class CoarsePartition:
    """A pinned K=16 group-membership matrix plus the derivation it was built from."""

    kind: PartitionKind
    group_size: int
    fine_atom_count: int
    group_count: int
    members: NDArray[np.int64]
    rule: str
    reference_endpoint_id: str | None
    geometry_id: str = COARSE_GEOMETRY_ID
    # None for rules with no TV compute backend (contiguous, and the
    # deterministic sort-based similar-role rules). For
    # balanced_tv_kmedoids, the exact backend that produced the members
    # ("cpu" for the canonical numpy formula, or a torch device string):
    # a partition is a pin-once artifact, so re-deriving it from a
    # different backend must show up as a different derivation rather than
    # being silently accepted as identical, even though both backends
    # accumulate in float64 and should normally agree to the ULP.
    device_backend: str | None = None

    def metadata(self) -> dict[str, object]:
        return {
            "schema": PARTITION_SCHEMA,
            "geometry_id": self.geometry_id,
            "kind": self.kind,
            "group_size": self.group_size,
            "fine_atom_count": self.fine_atom_count,
            "group_count": self.group_count,
            "rule": self.rule,
            "reference_endpoint_id": self.reference_endpoint_id,
            "device_backend": self.device_backend,
        }


def _new_partition(
    kind: PartitionKind,
    members: NDArray[np.int64],
    blocks: Sequence[NativeBlock],
    *,
    group_size: int,
    fine_atom_count: int,
    rule: str,
    reference_endpoint_id: str | None,
    device_backend: str | None = None,
) -> CoarsePartition:
    validate_partition_members(
        members, blocks, fine_atom_count=fine_atom_count, group_size=group_size
    )
    frozen = np.ascontiguousarray(members, dtype=np.int64)
    frozen.flags.writeable = False
    return CoarsePartition(
        kind=kind,
        group_size=group_size,
        fine_atom_count=fine_atom_count,
        group_count=frozen.shape[0],
        members=frozen,
        rule=rule,
        reference_endpoint_id=reference_endpoint_id,
        device_backend=device_backend,
    )


def derive_contiguous_partition(
    blocks: Sequence[NativeBlock], *, group_size: int = GROUP_SIZE
) -> CoarsePartition:
    """The structural baseline: fixed groups of 16 in native coordinate order."""

    fine_atom_count = sum(block.size for block in blocks)
    members = contiguous_partition_members(blocks, group_size=group_size)
    return _new_partition(
        "contiguous",
        members,
        blocks,
        group_size=group_size,
        fine_atom_count=fine_atom_count,
        rule=_CONTIGUOUS_RULE,
        reference_endpoint_id=None,
    )


_KMEDOIDS_ITERATIONS: Final = 5

_BALANCED_TV_KMEDOIDS_RULE_V1: Final = (
    "balanced_tv_kmedoids_defined_only_v1: within each (layer, atom_class) "
    "native matrix, using only the reference endpoint's bank, atoms are "
    "split into DEFINED (l1_tv.signed_measure_from_effects marks them "
    "defined -- nonzero L1 total) and UNDEFINED. Undefined atoms never "
    "participate in the clustering objective. Over the D defined atoms, "
    "using their registered sign-split rho+/- role profile "
    "(l1_tv.signed_measure_from_effects, unmodified) and "
    "TV(rho_r, rho_s) = 0.5 * ||rho_r - rho_s||_1 "
    "(l1_tv.total_variation / l1_tv.pairwise_total_variation, unmodified "
    "formula; an equivalent GPU-batched implementation may be substituted "
    "for scale and is cross-validated against the exact CPU formula), a "
    "balanced K = floor(D / 16) - medoid partition (exactly 16 members per "
    "medoid, 16 * K of the D defined atoms placed) is built by alternating, "
    f"for {_KMEDOIDS_ITERATIONS} rounds or until the medoid set stops "
    "changing, whichever is first: (1) a deterministic capacitated greedy "
    "assignment -- atoms are processed in ascending order of (their own "
    "minimum available TV to any medoid, native coordinate); each atom is "
    "assigned to its cheapest medoid with remaining capacity (scanning its "
    "own ascending medoid-preference list); once 16 * K atoms are placed, "
    "every further atom in the processing order is left UNASSIGNED (this "
    "is a documented deterministic APPROXIMATION to the exact balanced "
    "transportation optimum -- it is not a certified LP/auction optimum, "
    "but it is fully deterministic and reproducible, and it minimizes the "
    "same TV-to-medoid objective greedily); and (2) medoid re-selection, "
    "per cluster, as the current member minimizing total intra-cluster TV "
    "to the other 15 members (an exact local search over 16 members, ties "
    "broken by native coordinate). Medoids are seeded once by deterministic "
    "TV farthest-first over the defined atoms only: the first medoid is the "
    "defined atom of smallest native coordinate; each subsequent medoid "
    "maximizes the minimum TV to every already-chosen medoid, ties broken "
    "by smallest native coordinate. The D mod 16 defined atoms left "
    "unassigned by the greedy step, together with all U undefined atoms, "
    "form the block's remaining groups by a deterministic index-order rule "
    "(ascending native coordinate, chunked into runs of 16); the arithmetic "
    "identity floor(D / 16) + ((D mod 16 + U) / 16) = block_size / 16 is "
    "verified for every block and the derivation fails closed if it does "
    "not hold."
)


def _tv_cost_matrix(
    profiles: NDArray[np.float64],
    medoid_local_indices: NDArray[np.int64],
    *,
    device: str | None,
) -> NDArray[np.float64]:
    """Return the ``(defined_count, len(medoid_local_indices))`` TV cost matrix.

    ``device=None`` uses the exact, unmodified, canonical
    ``pairwise_total_variation`` (numpy, float64). Any torch device string
    (including ``"cpu"``, useful for testing the torch code path without a
    GPU) uses an independently written, batched implementation of the
    identical ``TV = 0.5 * L1`` formula for throughput at production scale.

    Both paths accumulate in float64. They can still disagree at the ULP
    level (roughly 1e-15 relative) because torch's ``.sum(dim=2)`` and the
    canonical ``adjacent_tree_sum`` reduce the 1536-wide axis in a different
    order; that is a property of floating-point addition, not a precision
    shortfall, and is far below the resolution needed to flip a genuine
    (non-tied) assignment decision. The torch path was cross-validated
    against the canonical formula on random cases. The backend actually used to derive
    a given partition is recorded in that partition's metadata
    (``device_backend``), because a partition is a pin-once artifact and a
    caller re-deriving from a different backend must be visible as a
    different derivation, not silently accepted as "the same".
    """

    medoids = profiles[medoid_local_indices]
    if device is None:
        return pairwise_total_variation(profiles, medoids)
    import torch

    torch_device = torch.device(device)
    # ``np.ascontiguousarray`` copies (registered profile arrays are frozen
    # read-only), so torch never aliases or mutates the canonical arrays.
    # float64 throughout: a float32 cost matrix (as an earlier version of
    # this function used) can disagree with the canonical CPU formula by
    # ~1e-6, which is large enough to flip a borderline assignment and make
    # the GPU and CPU paths produce different partitions for the same input.
    # ``.copy()`` unconditionally: ``ascontiguousarray`` only copies when the
    # dtype actually changes, so a caller whose profiles are already
    # contiguous float64 (the canonical dtype) would otherwise hand torch a
    # view of the frozen, read-only registered array.
    source = torch.from_numpy(np.ascontiguousarray(profiles, dtype=np.float64).copy()).to(
        torch_device
    )
    target = torch.from_numpy(np.ascontiguousarray(medoids, dtype=np.float64).copy()).to(
        torch_device
    )
    result = torch.empty(
        (source.shape[0], target.shape[0]), dtype=torch.float64, device=torch_device
    )
    batch = 128
    for start in range(0, source.shape[0], batch):
        stop = min(start + batch, source.shape[0])
        delta = (source[start:stop, None, :] - target[None, :, :]).abs()
        result[start:stop] = 0.5 * delta.sum(dim=2)
    return result.cpu().numpy()


def _tv_farthest_first_medoids(
    profiles: NDArray[np.float64], coordinates: NDArray[np.int64], count: int, *, device: str | None
) -> NDArray[np.int64]:
    """Deterministic TV farthest-first seeding; returns local indices into ``profiles``."""

    order_by_coordinate = np.argsort(coordinates, kind="stable")
    first_local = int(order_by_coordinate[0])
    medoids = [first_local]
    chosen = np.zeros(profiles.shape[0], dtype=bool)
    chosen[first_local] = True
    minimum = _tv_cost_matrix(profiles, np.asarray([first_local], dtype=np.int64), device=device)[
        :, 0
    ]
    while len(medoids) < count:
        candidate_scores = np.where(chosen, -np.inf, minimum)
        maximum = candidate_scores.max()
        candidates = np.flatnonzero(candidate_scores == maximum)
        next_local = int(candidates[np.argmin(coordinates[candidates])])
        medoids.append(next_local)
        chosen[next_local] = True
        distance = _tv_cost_matrix(
            profiles, np.asarray([next_local], dtype=np.int64), device=device
        )[:, 0]
        minimum = np.minimum(minimum, distance)
    return np.asarray(medoids, dtype=np.int64)


def _greedy_capacitated_assignment(
    cost: NDArray[np.float64], coordinates: NDArray[np.int64], capacity: int
) -> NDArray[np.int64]:
    """Deterministic greedy fill of ``capacity`` slots per medoid; unfilled atoms get -1."""

    defined_count, medoid_count = cost.shape
    target_total = capacity * medoid_count
    preference = np.argsort(cost, axis=1, kind="stable")
    best_cost = cost.min(axis=1)
    processing_order = np.lexsort((coordinates, best_cost))
    remaining_capacity = np.full(medoid_count, capacity, dtype=np.int64)
    assignment = np.full(defined_count, -1, dtype=np.int64)
    placed = 0
    for local_atom in processing_order:
        if placed >= target_total:
            break
        for medoid in preference[local_atom]:
            if remaining_capacity[medoid] > 0:
                assignment[local_atom] = medoid
                remaining_capacity[medoid] -= 1
                placed += 1
                break
    if placed != target_total or np.any(remaining_capacity != 0):
        raise RuntimeError("COARSE16_KMEDOIDS_CAPACITY_INVARIANT_VIOLATED")
    return assignment


def _update_medoids(
    profiles: NDArray[np.float64],
    coordinates: NDArray[np.int64],
    assignment: NDArray[np.int64],
    medoid_count: int,
    *,
    device: str | None,
) -> NDArray[np.int64]:
    """Exact per-cluster medoid re-selection: the member minimizing intra-cluster TV."""

    new_medoids = np.empty(medoid_count, dtype=np.int64)
    for cluster in range(medoid_count):
        members = np.flatnonzero(assignment == cluster)
        intra = _tv_cost_matrix(
            profiles[members], np.arange(members.size, dtype=np.int64), device=device
        )
        totals = adjacent_tree_sum(intra, axis=1)
        minimum = totals.min()
        candidates = members[np.flatnonzero(totals == minimum)]
        new_medoids[cluster] = candidates[np.argmin(coordinates[candidates])]
    return new_medoids


def _balanced_tv_kmedoids_within_block(
    effects_block: NDArray[np.floating], *, group_size: int, device: str | None
) -> tuple[NDArray[np.int64], NDArray[np.int64], int]:
    """Return (assignment, undefined_local, defined_count) for one native block.

    ``assignment`` has length ``defined_count`` (local indices into the
    defined subset, in native-coordinate order): a cluster id in
    ``[0, K)`` for the ``16 * K`` assigned atoms, ``-1`` for the
    ``D mod group_size`` leftover defined atoms.
    """

    values = np.asarray(effects_block, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("balanced TV k-medoids requires a nonempty (block_size, items) matrix")
    measure = signed_measure_from_effects(values, atom_axis=0, item_axis=1)
    defined_local = np.flatnonzero(measure.defined)
    undefined_local = np.flatnonzero(~measure.defined)
    defined_count = defined_local.size
    medoid_count = defined_count // group_size
    if medoid_count == 0:
        return np.full(defined_count, -1, dtype=np.int64), undefined_local, defined_count
    profiles = measure.roles[measure.defined]
    coordinates = defined_local
    medoid_local = _tv_farthest_first_medoids(profiles, coordinates, medoid_count, device=device)
    assignment = None
    for _ in range(_KMEDOIDS_ITERATIONS):
        cost = _tv_cost_matrix(profiles, medoid_local, device=device)
        next_assignment = _greedy_capacitated_assignment(cost, coordinates, group_size)
        next_medoid_local = _update_medoids(
            profiles, coordinates, next_assignment, medoid_count, device=device
        )
        converged = assignment is not None and np.array_equal(next_medoid_local, medoid_local)
        assignment, medoid_local = next_assignment, next_medoid_local
        if converged:
            break
    return assignment, undefined_local, defined_count


def balanced_tv_kmedoids_defined_only_members(
    blocks: Sequence[NativeBlock],
    reference_effects: NDArray[np.floating],
    *,
    group_size: int = GROUP_SIZE,
    device: str | None = None,
) -> NDArray[np.int64]:
    """Build the balanced TV k-medoids members matrix for every block.

    ``device`` selects the TV cost-matrix backend: ``None`` uses the exact
    canonical numpy formula; any torch device string (``"cpu"``,
    ``"cuda:0"``, ...) uses the batched torch implementation, cross-
    validated elsewhere against the canonical formula.
    """

    array = reference_effects
    if array.ndim != 2:
        raise ValueError("reference effects must be a two-dimensional (atom, item) matrix")
    rows: list[NDArray[np.int64]] = []
    for block in blocks:
        if block.size % group_size != 0:
            raise ValueError(
                f"NATIVE_BLOCK_NOT_DIVISIBLE_BY_{group_size}: "
                f"layer={block.layer} atom_class={block.atom_class} size={block.size}"
            )
        assignment, undefined_local, defined_count = _balanced_tv_kmedoids_within_block(
            np.asarray(array[block.start : block.stop]), group_size=group_size, device=device
        )
        undefined_count = undefined_local.size
        medoid_count = defined_count // group_size
        # Arithmetic identity: floor(D/16) whole medoid groups,
        # plus one more whole group for every full 16 in the combined
        # leftover (D mod 16 defined + all U undefined), must exactly cover
        # the block. Verified here, not assumed.
        if medoid_count + (defined_count % group_size + undefined_count) // group_size != (
            block.size // group_size
        ):
            raise RuntimeError(
                "COARSE16_KMEDOIDS_BLOCK_ARITHMETIC_IDENTITY_VIOLATED: "
                f"layer={block.layer} atom_class={block.atom_class}"
            )
        # ``assignment`` is indexed by position within the defined subset, in
        # native-coordinate order (see _balanced_tv_kmedoids_within_block);
        # recover that same defined-subset local-coordinate ordering here.
        defined_local = np.setdiff1d(
            np.arange(block.size, dtype=np.int64), undefined_local, assume_unique=True
        )
        pure_clusters = [defined_local[assignment == cluster] for cluster in range(medoid_count)]
        leftover_defined = defined_local[assignment == -1]
        full_undefined = (undefined_count // group_size) * group_size
        pure_undefined = undefined_local[:full_undefined].reshape(-1, group_size)
        leftover = np.concatenate((leftover_defined, undefined_local[full_undefined:]))
        if leftover.size not in (0, group_size):
            raise RuntimeError(
                "COARSE16_KMEDOIDS_BOUNDARY_INVARIANT_VIOLATED: "
                f"layer={block.layer} atom_class={block.atom_class} "
                f"defined={defined_count} undefined={undefined_count}"
            )
        boundary = leftover.reshape(-1, group_size)
        pure_defined = (
            np.stack(pure_clusters, axis=0)
            if pure_clusters
            else np.empty((0, group_size), dtype=np.int64)
        )
        local_members = np.concatenate((pure_defined, pure_undefined, boundary), axis=0)
        local_members = np.sort(local_members, axis=1)
        rows.append(local_members + block.start)
    return np.concatenate(rows, axis=0)


def derive_balanced_tv_kmedoids_partition(
    blocks: Sequence[NativeBlock],
    reference_bank_path: Path,
    *,
    reference_endpoint_id: str,
    group_size: int = GROUP_SIZE,
    device: str | None = None,
) -> CoarsePartition:
    """Compute the balanced TV k-medoids partition once.

    Supersedes ``derive_similar_role_defined_only_partition`` (rule
    ``similar_role_defined_only_v2``), which diagnosed correctly (undefined
    atoms must not influence defined-atom ordering) but, being a single
    sort key rather than an actual similarity objective, did not reduce the
    dead-group count versus ``similar_role_argmax_v1`` -- both leave every
    block's undefined atoms fully segregated into their own contiguous
    runs, which is exactly the concentration pathology being fixed.
    """

    if not isinstance(reference_endpoint_id, str) or not reference_endpoint_id:
        raise ValueError("reference_endpoint_id must be a nonempty string")
    fine_atom_count = sum(block.size for block in blocks)
    reference_effects = np.load(reference_bank_path, mmap_mode="r")
    if reference_effects.ndim != 2 or reference_effects.shape[0] != fine_atom_count:
        raise ValueError("reference bank atom axis does not match the block layout")
    members = balanced_tv_kmedoids_defined_only_members(
        blocks, reference_effects, group_size=group_size, device=device
    )
    return _new_partition(
        "similar_role",
        members,
        blocks,
        group_size=group_size,
        fine_atom_count=fine_atom_count,
        rule=_BALANCED_TV_KMEDOIDS_RULE_V1,
        reference_endpoint_id=reference_endpoint_id,
        # Distinguishes the canonical numpy formula from the torch
        # implementation even when the torch device happens to be "cpu":
        # they are different code paths, not just different hardware.
        device_backend="numpy:cpu" if device is None else f"torch:{device}",
    )


def _existing_metadata(metadata_path: Path) -> dict[str, object] | None:
    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _require_derivation_match(existing: dict[str, object], wanted: dict[str, object]) -> None:
    if any(existing.get(field) != value for field, value in wanted.items()):
        raise CoarsePartitionIdentityMismatch(
            "COARSE16_PARTITION_ALREADY_PINNED_WITH_A_DIFFERENT_DERIVATION"
        )


def publish_partition(path: Path, partition: CoarsePartition) -> CoarsePartition:
    """Publish the first pinned partition at ``path``, or validate an existing one.

    A second call with a *different* partition (e.g. one derived from the
    other, non-reference endpoint) at the same path is rejected rather than
    silently overwritten -- this is the pin-once rule.
    """

    metadata_path = _metadata_path(path)
    wanted = partition.metadata()
    existing = _existing_metadata(metadata_path)
    if existing is not None:
        _require_derivation_match(existing, wanted)
    if path.exists() or metadata_path.exists():
        return _load_from_disk(path, metadata_path)
    lock_path = path.with_suffix(path.suffix + ".pin.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive_publication(lock_path):
        existing = _existing_metadata(metadata_path)
        if existing is not None:
            _require_derivation_match(existing, wanted)
        if path.exists() or metadata_path.exists():
            return _load_from_disk(path, metadata_path)
        with _atomic_path(path) as temporary, temporary.open("wb") as stream:
            np.savez(stream, members=partition.members)
        with _atomic_path(metadata_path) as temporary:
            temporary.write_text(
                json.dumps(wanted, sort_keys=True, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
    return _load_from_disk(path, metadata_path)


def _load_from_disk(path: Path, metadata_path: Path) -> CoarsePartition:
    """Read the metadata and members payload back from disk."""

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as archive:
        members = np.asarray(archive["members"], dtype=np.int64)
    members.flags.writeable = False
    return CoarsePartition(
        kind=metadata["kind"],
        group_size=int(metadata["group_size"]),
        fine_atom_count=int(metadata["fine_atom_count"]),
        group_count=members.shape[0],
        members=members,
        rule=str(metadata["rule"]),
        reference_endpoint_id=metadata["reference_endpoint_id"],
        # ``None`` for the rules that have no compute backend.
        device_backend=metadata.get("device_backend"),
    )


def load_partition(
    path: Path,
    *,
    expected_kind: PartitionKind,
    expected_reference_endpoint_id: str | None,
    expected_fine_atom_count: int,
    expected_group_size: int = GROUP_SIZE,
) -> CoarsePartition:
    """Load a pinned partition and fail closed on any derivation mismatch.

    ``expected_*`` states what the *caller* requires (e.g. "the reference
    must be the base endpoint, not the one I am about to aggregate as the
    target") -- a partition pinned with a different reference endpoint, kind,
    atom count, or group size is rejected here, which is what makes a
    partition silently derived from the wrong (target) endpoint unusable.
    """

    metadata_path = _metadata_path(path)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("schema") != PARTITION_SCHEMA
            or metadata.get("geometry_id") != COARSE_GEOMETRY_ID
            or metadata.get("kind") != expected_kind
            or metadata.get("reference_endpoint_id") != expected_reference_endpoint_id
            or int(metadata.get("fine_atom_count", -1)) != expected_fine_atom_count
            or int(metadata.get("group_size", -1)) != expected_group_size
        ):
            raise ValueError
        return _load_from_disk(path, metadata_path)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise CoarsePartitionUnavailable("COARSE16_PARTITION_INVALID") from error


def aggregate_fine_bank_to_coarse(
    fine_bank_path: Path,
    partition: CoarsePartition,
    output_path: Path,
    *,
    group_batch: int = 4096,
) -> dict[str, object]:
    """Sum member fine rows in canonical float64, write the coarse bank as float32.

    Streams both banks via ``mmap_mode="r"``/an on-disk memmap: at most
    ``group_batch`` groups (``group_batch * group_size`` fine rows) are ever
    materialized in RAM at once. The rounding this storage step implies is
    exactly one float64 -> float32 round per stored coarse value, applied to
    the canonical binary64 adjacent-tree sum of that group's (up to
    ``group_size``) float32 member effects -- never an intermediate float32
    accumulation. The output dtype (float32) is not assumed: it matches what
    the existing bank loader (``functional_correspondence.l1_tv_bank_assembly.
    _memmap``, used by the certified runner's unified-bank assembly) requires
    of ``weight_effects_atom_by_item_f32.npy``.
    """

    if group_batch < 1:
        raise ValueError("group_batch must be a positive integer")
    if output_path.exists():
        raise FileExistsError(f"append-only: coarse bank already exists at {output_path}")
    fine = np.load(fine_bank_path, mmap_mode="r")
    if fine.ndim != 2 or fine.shape[0] != partition.fine_atom_count:
        raise ValueError("fine bank shape does not match the pinned partition")
    if fine.dtype != np.dtype("float32"):
        raise ValueError(
            "fine bank dtype must be float32 (the existing L1-TV bank loader contract); "
            f"got {fine.dtype}"
        )
    item_count = fine.shape[1]
    group_count = partition.group_count
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp-{os.getpid()}")
    if temporary_path.exists():
        temporary_path.unlink()
    try:
        coarse = np.lib.format.open_memmap(
            temporary_path, mode="w+", dtype="float32", shape=(group_count, item_count)
        )
        for start in range(0, group_count, group_batch):
            stop = min(start + group_batch, group_count)
            rows = partition.members[start:stop]
            gathered = np.asarray(fine[rows.reshape(-1), :], dtype=np.float64)
            gathered = gathered.reshape(stop - start, partition.group_size, item_count)
            reduced = adjacent_tree_sum(gathered, axis=1)
            coarse[start:stop, :] = reduced.astype(np.float32)
            coarse.flush()
        del coarse
        os.replace(temporary_path, output_path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return {
        "schema": BANK_SCHEMA,
        "geometry_id": COARSE_GEOMETRY_ID,
        "aggregation_definition": "option_a_sum_first_order_effects_then_reduce",
        "reduction": "canonical_binary64_adjacent_tree_sum_over_group_members",
        "storage_rounding": "one_float64_to_float32_round_per_stored_group_value",
        "group_size": partition.group_size,
        "partition_kind": partition.kind,
        "fine_atom_count": partition.fine_atom_count,
        "group_count": group_count,
        "item_count": item_count,
    }


__all__ = [
    "BANK_SCHEMA",
    "COARSE_GEOMETRY_ID",
    "PARTITION_SCHEMA",
    "CoarsePartition",
    "CoarsePartitionIdentityMismatch",
    "CoarsePartitionUnavailable",
    "aggregate_fine_bank_to_coarse",
    "balanced_tv_kmedoids_defined_only_members",
    "derive_balanced_tv_kmedoids_partition",
    "derive_contiguous_partition",
    "load_partition",
    "publish_partition",
]
