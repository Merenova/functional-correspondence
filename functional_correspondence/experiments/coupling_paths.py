"""Coupling paths over the kappa grid (section 2) and selected cross-level restoration links."""

from __future__ import annotations

# NumPy reductions expose dynamic scalar types to the type checker.
# pyright: reportAny=false, reportUnknownArgumentType=false
import fcntl
import json
import os
import tempfile
import threading
import zipfile
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.correspondence import partial_ot as _partial_ot_module
from functional_correspondence.correspondence.partial_ot import (
    ComponentSignature,
    ContentKey,
    OSQPAttemptTelemetry,
    OSQPCertificateMetrics,
    SparseComponentCheckpoint,
    SparseComponentDiagnostic,
    Stage2FaceParentIdentity,
    solve_partial_coupling,
)


_COMPONENT_CHECKPOINT_LOCK_GUARD = threading.Lock()
_COMPONENT_CHECKPOINT_LOCKS: dict[Path, threading.Lock] = {}
_E4_COMPONENT_SIGNATURE_ARRAYS = (
    ("signature_source_nodes", np.dtype(np.uint32)),
    ("signature_target_nodes", np.dtype(np.uint32)),
    ("signature_rows", np.dtype(np.uint32)),
    ("signature_columns", np.dtype(np.uint32)),
    ("signature_costs", np.dtype(np.float64)),
)
_E4_STAGE2_PARENT_ARRAYS = (
    ("parent_source_mass", np.dtype(np.float64)),
    ("parent_target_mass", np.dtype(np.float64)),
    ("parent_rows", np.dtype(np.uint32)),
    ("parent_columns", np.dtype(np.uint32)),
    ("parent_benefit", np.dtype(np.float64)),
    ("parent_stage1_flow", np.dtype(np.float64)),
    ("parent_stage1_benefit", np.dtype(np.float64)),
    ("parent_retained", np.dtype(np.bool_)),
)


@dataclass(frozen=True, slots=True)
class CorrespondencePoint:
    """Coupling readouts at one registered resolution."""

    kappa: float
    coupling: NDArray[np.float64]
    transported_mass: float
    source_no_partner_mass: float
    target_no_partner_mass: float
    source_transported_fraction: NDArray[np.float64]
    target_transported_fraction: NDArray[np.float64]
    source_unmatched_fraction: NDArray[np.float64]
    target_unmatched_fraction: NDArray[np.float64]
    source_fraction_defined: NDArray[np.bool_]
    target_fraction_defined: NDArray[np.bool_]
    source_effective_partners: NDArray[np.float64]
    target_effective_partners: NDArray[np.float64]
    source_effective_partners_defined: NDArray[np.bool_]
    target_effective_partners_defined: NDArray[np.bool_]

    @property
    def n0(self) -> float:
        """Source mass with no defined positive-mass partner below ``kappa``."""

        return self.source_no_partner_mass

    @property
    def n1(self) -> float:
        """Target mass with no defined positive-mass partner below ``kappa``."""

        return self.target_no_partner_mass


@dataclass(frozen=True, slots=True)
class CorrespondencePath:
    """Complete coupling path for one level-specific transport problem."""

    source_mass: NDArray[np.float64]
    target_mass: NDArray[np.float64]
    cost: NDArray[np.float64]
    source_role_defined: NDArray[np.bool_]
    target_role_defined: NDArray[np.bool_]
    undefined_source_mass: float
    undefined_target_mass: float
    points: tuple[CorrespondencePoint, ...]


def _canonical_float64_sum(values: Sequence[float]) -> float:
    """Sum registered-order leaves by adjacent pairs, carrying an odd last leaf."""

    nodes = [np.float64(value) for value in values]
    if not nodes:
        return 0.0
    while len(nodes) > 1:
        next_nodes = [
            np.float64(nodes[index] + nodes[index + 1]) for index in range(0, len(nodes) - 1, 2)
        ]
        if len(nodes) % 2:
            next_nodes.append(nodes[-1])
        nodes = next_nodes
    return float(nodes[0])


def _canonical_float64_masked_sum(values: NDArray[np.float64], mask: NDArray[np.bool_]) -> float:
    return _canonical_float64_sum([float(values[index]) for index in np.flatnonzero(mask)])


def _canonical_float64_axis_sum(
    values: NDArray[np.float64], *, source: bool
) -> NDArray[np.float64]:
    axes = values if source else values.T
    return np.asarray(
        [_canonical_float64_sum([float(flow) for flow in axis]) for axis in axes],
        dtype=np.float64,
    )


def _canonical_effective_partner_count(flows: NDArray[np.float64]) -> float:
    if not np.all(np.isfinite(flows)):
        raise ValueError("partner flows must be finite")
    if np.any(flows < 0.0):
        raise ValueError("partner flows must be nonnegative")
    total = _canonical_float64_sum([float(flow) for flow in flows])
    if total <= 0.0:
        raise ValueError("effective partner count requires positive transported mass")
    probabilities = flows[flows > 0.0] / total
    entropy = _canonical_float64_sum(
        [float(-probability * np.log(probability)) for probability in probabilities]
    )
    return float(np.exp(entropy))


def _registered_grid(values: tuple[float, ...]) -> tuple[float, ...]:
    kappas = tuple(float(value) for value in values)
    if (
        not kappas
        or not all(np.isfinite(value) for value in kappas)
        or kappas != tuple(sorted(set(kappas)))
        or any(not 0.0 < value < 1.0 for value in kappas)
    ):
        raise ValueError("registered kappas must be sorted unique values in (0, 1)")
    return kappas


def _mass_input(value: ArrayLike, name: str) -> NDArray[np.float64]:
    mass = np.asarray(value, dtype=np.float64)
    if mass.ndim != 1 or mass.size == 0:
        raise ValueError(f"{name} mass must be a nonempty one-dimensional vector")
    if not np.all(np.isfinite(mass)):
        raise ValueError(f"{name} mass must be finite")
    if np.any(mass < 0.0):
        raise ValueError(f"{name} mass must be nonnegative")
    return mass


def _role_mask(value: ArrayLike | None, mass: NDArray[np.float64], name: str) -> NDArray[np.bool_]:
    if value is None:
        return np.ones(mass.shape, dtype=np.bool_)
    mask = np.asarray(value)
    if mask.dtype != np.bool_:
        raise TypeError(f"{name}_role_defined must be a Boolean array")
    if mask.shape != mass.shape:
        raise ValueError(f"{name}_role_defined must have the same shape as {name} mass")
    return np.asarray(mask, dtype=np.bool_).copy()


def _fractions(
    coupling: NDArray[np.float64], mass: NDArray[np.float64], *, source: bool
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.bool_],
]:
    transported = _canonical_float64_axis_sum(coupling, source=source)
    fraction_defined = mass > 0.0
    fraction = np.full(mass.shape, np.nan, dtype=np.float64)
    fraction[fraction_defined] = transported[fraction_defined] / mass[fraction_defined]
    unmatched = np.full(mass.shape, np.nan, dtype=np.float64)
    unmatched[fraction_defined] = 1.0 - fraction[fraction_defined]
    partner_defined = transported > 0.0
    partners = np.full(mass.shape, np.nan, dtype=np.float64)
    flows = coupling if source else coupling.T
    for index in np.flatnonzero(partner_defined):
        partners[index] = _canonical_effective_partner_count(flows[index])
    return fraction, unmatched, fraction_defined, partners, partner_defined


def evaluate_correspondence_path(
    source_mass: ArrayLike,
    target_mass: ArrayLike,
    cost: ArrayLike,
    *,
    registered_kappas: tuple[float, ...],
    source_role_defined: ArrayLike | None = None,
    target_role_defined: ArrayLike | None = None,
) -> CorrespondencePath:
    """Evaluate one complete coupling path from fixed amount and role inputs.

    This evaluator has no exact-effect input: held-out effects cannot alter
    mass, cost, coupling, candidate selection, or support selection here.
    """

    source = _mass_input(source_mass, "source")
    target = _mass_input(target_mass, "target")
    costs = np.asarray(cost, dtype=np.float64)
    kappas = _registered_grid(registered_kappas)
    if costs.ndim != 2 or costs.shape != (source.size, target.size):
        raise ValueError("cost shape must match source-by-target atom counts")
    source_defined = _role_mask(source_role_defined, source, "source")
    target_defined = _role_mask(target_role_defined, target, "target")
    pair_defined = source_defined[:, None] & target_defined[None, :]
    if not np.all(np.isfinite(costs[pair_defined])):
        raise ValueError("defined role costs must be finite")
    if np.any(costs[pair_defined] < 0.0) or np.any(costs[pair_defined] > 1.0):
        raise ValueError("defined role costs must lie in [0, 1]")
    if not np.all(np.isnan(costs[~pair_defined])):
        raise ValueError("undefined role costs must be NaN")
    # Every registered kappa is strictly below 1.0, so this private sentinel
    # makes undefined pairs ineligible without imputing an outward-facing cost.
    solver_cost = np.where(pair_defined, costs, 1.0)
    available_source = (source > 0.0) & source_defined
    available_target = (target > 0.0) & target_defined
    if not np.any(available_source) or not np.any(available_target):
        raise ValueError("each endpoint requires at least one positive-mass defined role")
    points: list[CorrespondencePoint] = []
    for kappa in kappas:
        coupling = solve_partial_coupling(source, target, solver_cost, kappa=kappa).coupling
        source_fraction, source_unmatched, source_fraction_defined, source_partners, source_pd = (
            _fractions(coupling, source, source=True)
        )
        target_fraction, target_unmatched, target_fraction_defined, target_partners, target_pd = (
            _fractions(coupling, target, source=False)
        )
        source_minimum = np.min(solver_cost[:, available_target], axis=1)
        target_minimum = np.min(solver_cost[available_source, :], axis=0)
        points.append(
            CorrespondencePoint(
                float(kappa),
                coupling,
                _canonical_float64_sum([float(flow) for flow in coupling.ravel()]),
                _canonical_float64_masked_sum(source, available_source & (source_minimum >= kappa)),
                _canonical_float64_masked_sum(target, available_target & (target_minimum >= kappa)),
                source_fraction,
                target_fraction,
                source_unmatched,
                target_unmatched,
                source_fraction_defined,
                target_fraction_defined,
                source_partners,
                target_partners,
                source_pd,
                target_pd,
            )
        )
    return CorrespondencePath(
        source.copy(),
        target.copy(),
        costs.copy(),
        source_defined.copy(),
        target_defined.copy(),
        _canonical_float64_masked_sum(source, ~source_defined),
        _canonical_float64_masked_sum(target, ~target_defined),
        tuple(points),
    )


def _e4_bitwise_equal(left: ArrayLike, right: ArrayLike) -> bool:
    """Compare dtype, shape and C-order bytes of one recorded cache input."""

    left_array = np.asarray(left)
    right_array = np.asarray(right)
    return bool(
        left_array.dtype == right_array.dtype
        and left_array.shape == right_array.shape
        and left_array.tobytes(order="C") == right_array.tobytes(order="C")
    )


def _e4_cache_inputs_document(
    settings: Mapping[str, object], arrays: Mapping[str, ArrayLike]
) -> str:
    return json.dumps(
        {
            "settings": dict(settings),
            "arrays": {
                name: {
                    "dtype": np.asarray(values).dtype.str,
                    "shape": list(np.asarray(values).shape),
                }
                for name, values in arrays.items()
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _write_e4_cache_inputs(
    directory: Path,
    stem: str,
    *,
    settings: Mapping[str, object],
    arrays: Mapping[str, ArrayLike],
) -> None:
    """Atomically record the inputs that determine a cache; the JSON is written last."""

    directory.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {name: np.asarray(values) for name, values in arrays.items()}
    for path, write in (
        (
            directory / f"{stem}.npz",
            lambda stream: np.savez(stream, **payload),
        ),
        (
            directory / f"{stem}.json",
            lambda stream: stream.write(
                (_e4_cache_inputs_document(settings, arrays) + "\n").encode("utf-8")
            ),
        ),
    ):
        descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=directory)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                write(stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, path)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise


def _e4_cache_inputs_match(
    directory: Path,
    stem: str,
    *,
    settings: Mapping[str, object],
    arrays: Mapping[str, ArrayLike],
) -> bool:
    """Compare recorded settings exactly and recorded arrays bitwise with the current ones."""

    try:
        recorded = json.loads((directory / f"{stem}.json").read_text(encoding="utf-8"))
        if json.dumps(
            recorded, sort_keys=True, separators=(",", ":")
        ) != _e4_cache_inputs_document(settings, arrays):
            return False
        with np.load(directory / f"{stem}.npz", allow_pickle=False) as archive:
            if set(archive.files) != set(arrays):
                return False
            return all(
                _e4_bitwise_equal(archive[name], values) for name, values in arrays.items()
            )
    except (EOFError, OSError, TypeError, ValueError, json.JSONDecodeError, zipfile.BadZipFile):
        return False


def _require_e4_cache_inputs(
    directory: Path,
    stem: str,
    *,
    settings: Mapping[str, object],
    arrays: Mapping[str, ArrayLike],
    error: str,
) -> None:
    """Record a readable-name cache's inputs once, then raise if they ever differ."""

    if not (directory / f"{stem}.json").is_file():
        _write_e4_cache_inputs(directory, stem, settings=settings, arrays=arrays)
        return
    if not _e4_cache_inputs_match(directory, stem, settings=settings, arrays=arrays):
        raise ValueError(error)


def _e4_kappa_cache_label(kappa: float) -> str:
    return f"kappa-{float(kappa)!r}"


def _require_e4_recorded_kappa(recorded: object, kappa: float) -> None:
    """Refuse a record whose stored kappa differs from the kappa in its name."""

    if float(np.asarray(recorded).item()) != kappa:
        raise RuntimeError("E4_CACHE_RECORDED_KAPPA_MISMATCH")


def _cached_osqp_attempts(item: Mapping[str, object]) -> tuple[OSQPAttemptTelemetry, ...]:
    """Read optional diagnostic attempts without changing cache eligibility."""

    raw_attempts = item.get("osqp_attempts", [])
    if not isinstance(raw_attempts, list) or not all(
        isinstance(attempt, dict) for attempt in raw_attempts
    ):
        return ()
    try:
        return tuple(
            OSQPAttemptTelemetry(
                int(attempt["solver_instance"]),
                float(attempt["setup_time"]),
                float(attempt["solve_time"]),
                float(attempt["update_time"]),
                float(attempt["polish_time"]),
                int(attempt["iterations"]),
                int(attempt["rho_updates"]),
                str(attempt["status"]),
            )
            for attempt in raw_attempts
        )
    except (KeyError, TypeError, ValueError):
        return ()


def _e4_component_checkpoint_directory(directory: Path, kappa: float) -> Path:
    return directory / f"{_e4_kappa_cache_label(kappa)}.components"


def _e4_content_arrays(
    content: ContentKey, layout: tuple[tuple[str, np.dtype[np.generic]], ...]
) -> dict[str, NDArray[np.generic]]:
    """Expand an exact (shape, bytes) content key into named archive arrays."""

    if len(content) != len(layout):
        raise ValueError("E4 content does not match its archive layout")
    return {
        name: np.frombuffer(data, dtype=dtype).reshape(shape)
        for (shape, data), (name, dtype) in zip(content, layout, strict=True)
    }


def _e4_content_from_archive(
    archive: np.lib.npyio.NpzFile, layout: tuple[tuple[str, np.dtype[np.generic]], ...]
) -> ContentKey:
    """Rebuild the exact (shape, bytes) content recorded by ``_e4_content_arrays``."""

    content = []
    for name, dtype in layout:
        array = np.asarray(archive[name])
        if array.dtype != dtype:
            raise ValueError("E4 recorded content has an unexpected dtype")
        content.append((tuple(int(size) for size in array.shape), array.tobytes(order="C")))
    return tuple(content)


def _e4_component_descriptor(signature: ComponentSignature) -> dict[str, int]:
    """Readable summary of one component, used only to narrow exact content lookups."""

    arrays = _e4_content_arrays(signature, _E4_COMPONENT_SIGNATURE_ARRAYS)
    source_nodes = arrays["signature_source_nodes"]
    target_nodes = arrays["signature_target_nodes"]
    return {
        "first_source": int(source_nodes[0]) if source_nodes.size else -1,
        "first_target": int(target_nodes[0]) if target_nodes.size else -1,
        "source_count": int(source_nodes.size),
        "target_count": int(target_nodes.size),
        "edge_count": int(arrays["signature_costs"].size),
    }


def _e4_stage2_parent_prefix(component_signature: ComponentSignature) -> str:
    descriptor = _e4_component_descriptor(component_signature)
    return f"component-s{descriptor['first_source']}-t{descriptor['first_target']}-"


def _e4_stage2_parent_slots(
    directory: Path, *, kappa: float, component_signature: ComponentSignature
) -> tuple[Path, ...]:
    """List the Stage-2 parent slots that may belong to one component, in index order."""

    prefix = _e4_stage2_parent_prefix(component_signature)
    try:
        entries = tuple((_e4_component_checkpoint_directory(directory, kappa) / "stage2").iterdir())
    except OSError:
        return ()
    slots = [
        entry
        for entry in entries
        if entry.name.startswith(prefix) and entry.name[len(prefix) :].isdigit()
    ]
    return tuple(sorted(slots, key=lambda entry: int(entry.name[len(prefix) :])))


def _e4_stage2_parent_matches(
    slot: Path,
    *,
    component_signature: ComponentSignature,
    parent_identity: Stage2FaceParentIdentity | None,
) -> bool:
    """Compare one slot's recorded component and Stage-2 parent inputs exactly."""

    try:
        with np.load(slot / "parent.npz", allow_pickle=False) as archive:
            if (
                _e4_content_from_archive(archive, _E4_COMPONENT_SIGNATURE_ARRAYS)
                != component_signature
            ):
                return False
            return (
                parent_identity is None
                or _e4_content_from_archive(archive, _E4_STAGE2_PARENT_ARRAYS) == parent_identity
            )
    except (EOFError, KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile):
        return False


def _remove_e4_stage2_warm_iterates_for_component(
    directory: Path, *, kappa: float, component_signature: ComponentSignature
) -> None:
    """Clear advisory face hints after a component-level canonical promotion."""

    for slot in _e4_stage2_parent_slots(
        directory, kappa=kappa, component_signature=component_signature
    ):
        if not _e4_stage2_parent_matches(
            slot, component_signature=component_signature, parent_identity=None
        ):
            continue
        try:
            candidates = tuple(slot.iterdir())
        except OSError:
            continue
        for candidate in candidates:
            if candidate.name.endswith(".stage2-warm.npz"):
                with suppress(OSError):
                    candidate.unlink(missing_ok=True)


def _e4_component_checkpoint_manifest_path(directory: Path, kappa: float) -> Path:
    return directory / f"{_e4_kappa_cache_label(kappa)}.components.json"


@contextmanager
def _e4_component_checkpoint_manifest_lock(path: Path):
    """Serialize component index publication across coupling threads and processes."""

    with _COMPONENT_CHECKPOINT_LOCK_GUARD:
        in_process_lock = _COMPONENT_CHECKPOINT_LOCKS.setdefault(path, threading.Lock())
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with in_process_lock, lock_path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _component_checkpoint_is_well_formed(checkpoint: SparseComponentCheckpoint) -> bool:
    """Reject malformed records before publishing a reusable component checkpoint."""

    canonical = checkpoint.canonical_flow
    if (
        checkpoint.source_nodes.ndim != 1
        or checkpoint.target_nodes.ndim != 1
        or checkpoint.stage1_flow.ndim != 1
        or checkpoint.retained.shape != checkpoint.stage1_flow.shape
        or checkpoint.source_capacity_dual.shape != checkpoint.source_nodes.shape
        or checkpoint.target_capacity_dual.shape != checkpoint.target_nodes.shape
        or checkpoint.diagnostic.edge_count != checkpoint.stage1_flow.size
        or not np.isfinite(checkpoint.stage1_benefit)
        or not np.all(np.isfinite(checkpoint.stage1_flow))
        or np.any(checkpoint.stage1_flow < -_partial_ot_module._SOLVER_TOLERANCE)
        or not np.all(np.isfinite(checkpoint.source_capacity_dual))
        or not np.all(np.isfinite(checkpoint.target_capacity_dual))
    ):
        return False
    if checkpoint.result_level == "CERTIFIED_CANONICAL_COMPONENT":
        return bool(
            canonical is not None
            and canonical.shape == checkpoint.stage1_flow.shape
            and np.all(np.isfinite(canonical))
            and not np.any(canonical < -_partial_ot_module._SOLVER_TOLERANCE)
            and (
                (
                    checkpoint.certificate_metrics is not None
                    and checkpoint.certificate_metrics.passed
                )
                or checkpoint.diagnostic.canonical_status == "CERTIFIED_UNIQUE"
            )
        )
    return canonical is None


def _write_e4_component_checkpoint_json(path: Path, document: Mapping[str, object]) -> None:
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(dict(document), stream, sort_keys=True, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def _component_checkpoint_diagnostic(item: Mapping[str, object]) -> SparseComponentDiagnostic:
    return SparseComponentDiagnostic(
        int(item["source_count"]),
        int(item["target_count"]),
        int(item["edge_count"]),
        str(item["canonical_status"]),
        int(item["stage2_edge_count"]),
        float(item["stage1_seconds"]),
        float(item["stage2_seconds"]),
        int(item["pot_result_code"]) if item.get("pot_result_code") is not None else None,
        float(item.get("stage1_pot_seconds", item["stage1_seconds"])),
        float(item.get("stage1_highs_seconds", 0.0)),
        str(item.get("stage1_route", "POT_COLD")),
        _cached_osqp_attempts(item),
    )


def _component_checkpoint_metrics(value: object) -> OSQPCertificateMetrics | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("invalid component certificate metrics")
    metrics = OSQPCertificateMetrics(
        float(value["primal"]),
        float(value["stationarity"]),
        float(value["dual_feasibility"]),
        float(value["complementarity"]),
        float(value["stage1_optimum_equality"]),
    )
    if not all(np.isfinite(value) for value in asdict(metrics).values()):
        raise ValueError("invalid component certificate metrics")
    return metrics


def _component_result_level_rank(level: str) -> int:
    """Order checkpoint evidence so an older writer cannot erase a promotion."""

    ranks = {
        "OSQP_WARM_ITERATE": 0,
        "CERTIFIED_STAGE1": 1,
        "CERTIFIED_T_ONLY": 2,
        "CERTIFIED_STAGE1_REPRESENTATIVE": 2,
        "CERTIFIED_CANONICAL_COMPONENT": 3,
    }
    try:
        return ranks[level]
    except KeyError as error:
        raise ValueError("INVALID_E4_COMPONENT_CHECKPOINT") from error


def _write_e4_component_checkpoint(
    directory: Path,
    *,
    kappa: float,
    checkpoint: SparseComponentCheckpoint,
) -> None:
    """Atomically publish one component state and its index record."""

    if not _component_checkpoint_is_well_formed(checkpoint):
        raise ValueError("INVALID_E4_COMPONENT_CHECKPOINT")
    manifest_path = _e4_component_checkpoint_manifest_path(directory, kappa)
    with _e4_component_checkpoint_manifest_lock(manifest_path):
        _write_e4_component_checkpoint_locked(
            directory,
            kappa=kappa,
            checkpoint=checkpoint,
        )


def _e4_component_content_path(component_directory: Path, index: int) -> Path:
    """Locate the exact component content shared by every level file of one record."""

    return component_directory / f"component-{index}.content.npz"


def _e4_component_record_matches(path: Path, signature: ComponentSignature) -> bool:
    """Compare the component content recorded in one content file exactly."""

    try:
        with np.load(path, allow_pickle=False) as archive:
            return (
                _e4_content_from_archive(archive, _E4_COMPONENT_SIGNATURE_ARRAYS) == signature
            )
    except (EOFError, KeyError, OSError, TypeError, ValueError, zipfile.BadZipFile):
        return False


def _write_e4_component_checkpoint_locked(
    directory: Path,
    *,
    kappa: float,
    checkpoint: SparseComponentCheckpoint,
) -> None:
    if checkpoint.result_level != "OSQP_WARM_ITERATE" and (
        checkpoint.osqp_x is not None or checkpoint.osqp_y is not None
    ):
        raise ValueError("OSQP iterates are operational checkpoint state only")
    manifest_path = _e4_component_checkpoint_manifest_path(directory, kappa)
    records: list[object] = []
    if manifest_path.is_file():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                not isinstance(existing, dict)
                or existing.get("schema") != "e4-component-checkpoint-index/v1"
                or float(existing.get("kappa")) != kappa
                or not isinstance(existing.get("records"), list)
            ):
                raise ValueError("INVALID_E4_COMPONENT_CHECKPOINT")
            records = list(existing["records"])
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError("INVALID_E4_COMPONENT_CHECKPOINT") from error
    component_directory = _e4_component_checkpoint_directory(directory, kappa)
    descriptor = _e4_component_descriptor(checkpoint.component_signature)
    existing_record = next(
        (
            record
            for record in records
            if isinstance(record, dict)
            and isinstance(record.get("index"), int)
            and isinstance(record.get("path"), str)
            and all(record.get(name) == value for name, value in descriptor.items())
            and _e4_component_record_matches(
                _e4_component_content_path(component_directory, record["index"]),
                checkpoint.component_signature,
            )
        ),
        None,
    )
    if (
        isinstance(existing_record, dict)
        and isinstance(existing_record.get("result_level"), str)
        and _component_result_level_rank(existing_record["result_level"])
        > _component_result_level_rank(checkpoint.result_level)
    ):
        return
    index = (
        existing_record["index"]
        if existing_record is not None
        else 1
        + max(
            (
                record["index"]
                for record in records
                if isinstance(record, dict) and isinstance(record.get("index"), int)
            ),
            default=-1,
        )
    )
    component_directory.mkdir(parents=True, exist_ok=True)
    if existing_record is None:
        content_path = _e4_component_content_path(component_directory, index)
        descriptor_file, temporary_name = tempfile.mkstemp(
            prefix=f".{content_path.name}.", dir=component_directory
        )
        try:
            content: dict[str, object] = {
                "schema": np.asarray("e4-component-content/v1"),
                "kappa": np.asarray(kappa),
                **_e4_content_arrays(
                    checkpoint.component_signature, _E4_COMPONENT_SIGNATURE_ARRAYS
                ),
            }
            with os.fdopen(descriptor_file, "wb") as stream:
                np.savez(stream, **content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_name, content_path)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise
    descriptor_file, temporary_name = tempfile.mkstemp(
        prefix=f".component-{index}.", dir=component_directory
    )
    try:
        with os.fdopen(descriptor_file, "wb") as stream:
            payload: dict[str, object] = {
                "schema": np.asarray("e4-component-checkpoint/v1"),
                "kappa": np.asarray(kappa),
                "result_level": np.asarray(checkpoint.result_level),
                "source_nodes": checkpoint.source_nodes,
                "target_nodes": checkpoint.target_nodes,
                "stage1_flow": checkpoint.stage1_flow,
                "stage1_benefit": np.asarray(checkpoint.stage1_benefit),
                "source_capacity_dual": checkpoint.source_capacity_dual,
                "target_capacity_dual": checkpoint.target_capacity_dual,
                "retained": checkpoint.retained,
                "diagnostic_json": np.asarray(
                    json.dumps(asdict(checkpoint.diagnostic), sort_keys=True)
                ),
                "certificate_metrics_json": np.asarray(
                    json.dumps(
                        None
                        if checkpoint.certificate_metrics is None
                        else asdict(checkpoint.certificate_metrics),
                        sort_keys=True,
                    )
                ),
                "has_canonical_flow": np.asarray(checkpoint.canonical_flow is not None),
                "canonical_flow": (
                    np.empty(0, dtype=np.float64)
                    if checkpoint.canonical_flow is None
                    else checkpoint.canonical_flow
                ),
            }
            if checkpoint.result_level == "OSQP_WARM_ITERATE":
                payload["osqp_x"] = (
                    np.empty(0, dtype=np.float64)
                    if checkpoint.osqp_x is None
                    else checkpoint.osqp_x
                )
                payload["osqp_y"] = (
                    np.empty(0, dtype=np.float64)
                    if checkpoint.osqp_y is None
                    else checkpoint.osqp_y
                )
            np.savez(stream, **payload)
            stream.flush()
            os.fsync(stream.fileno())
        path = component_directory / f"component-{index}.{checkpoint.result_level}.npz"
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    record = {
        "index": index,
        "path": path.name,
        "result_level": checkpoint.result_level,
        **descriptor,
    }
    records = (
        [record if item is existing_record else item for item in records]
        if existing_record is not None
        else [*records, record]
    )
    _write_e4_component_checkpoint_json(
        manifest_path,
        {
            "schema": "e4-component-checkpoint-index/v1",
            "kappa": kappa,
            "records": records,
        },
    )

    if checkpoint.result_level == "CERTIFIED_CANONICAL_COMPONENT":
        _remove_e4_stage2_warm_iterates_for_component(
            directory,
            kappa=kappa,
            component_signature=checkpoint.component_signature,
        )


def _load_e4_component_checkpoints(
    directory: Path,
    *,
    kappa: float,
    result_requirement: Literal["canonical", "qualification_t", "stage1_representative", "stage2"],
) -> dict[ComponentSignature, SparseComponentCheckpoint]:
    """Load only structurally valid component states for the requested consumer."""

    # A record that fails validation is skipped, not fatal to the whole kappa.
    # Every record independently carries its exact component content and kappa,
    # and an absent component
    # already means 'solve this component', so dropping one bad record is exactly
    # equivalent to it never having been written.  Returning {} here instead
    # would discard every good record over one bad one and force the largest
    # component (hours of Stage-1) to be re-solved.

    manifest_path = _e4_component_checkpoint_manifest_path(directory, kappa)
    if not manifest_path.is_file():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(manifest, dict)
            or manifest.get("schema") != "e4-component-checkpoint-index/v1"
            or not isinstance(manifest.get("records"), list)
        ):
            return {}
        _require_e4_recorded_kappa(manifest.get("kappa"), kappa)
        records = manifest["records"]
        component_directory = _e4_component_checkpoint_directory(directory, kappa)
        loaded: dict[ComponentSignature, SparseComponentCheckpoint] = {}
        for record in records:
            try:
                if (
                    not isinstance(record, dict)
                    or not isinstance(record.get("index"), int)
                    or not isinstance(record.get("result_level"), str)
                    or record.get("path")
                    != f"component-{record['index']}.{record['result_level']}.npz"
                ):
                    continue
                with np.load(
                    _e4_component_content_path(component_directory, record["index"]),
                    allow_pickle=False,
                ) as archive:
                    if str(archive["schema"].item()) != "e4-component-content/v1":
                        continue
                    _require_e4_recorded_kappa(archive["kappa"], kappa)
                    signature = _e4_content_from_archive(archive, _E4_COMPONENT_SIGNATURE_ARRAYS)
                component_path = component_directory / str(record["path"])
                with np.load(component_path, allow_pickle=False) as archive:
                    if str(archive["schema"].item()) != "e4-component-checkpoint/v1":
                        continue
                    _require_e4_recorded_kappa(archive["kappa"], kappa)
                    result_level = str(archive["result_level"].item())
                    if result_level not in {
                        "CERTIFIED_STAGE1",
                        "CERTIFIED_T_ONLY",
                        "CERTIFIED_STAGE1_REPRESENTATIVE",
                        "CERTIFIED_CANONICAL_COMPONENT",
                        "OSQP_WARM_ITERATE",
                    }:
                        continue
                    source_nodes = np.asarray(archive["source_nodes"], dtype=np.uint32)
                    target_nodes = np.asarray(archive["target_nodes"], dtype=np.uint32)
                    stage1_flow = np.asarray(archive["stage1_flow"], dtype=np.float64)
                    stage1_benefit = float(archive["stage1_benefit"].item())
                    source_dual = np.asarray(archive["source_capacity_dual"], dtype=np.float64)
                    target_dual = np.asarray(archive["target_capacity_dual"], dtype=np.float64)
                    retained = np.asarray(archive["retained"], dtype=np.bool_)
                    canonical_present = bool(archive["has_canonical_flow"].item())
                    canonical_flow = np.asarray(archive["canonical_flow"], dtype=np.float64)
                    diagnostic = _component_checkpoint_diagnostic(
                        json.loads(str(archive["diagnostic_json"].item()))
                    )
                    metrics = _component_checkpoint_metrics(
                        json.loads(str(archive["certificate_metrics_json"].item()))
                    )
                    osqp_x = osqp_y = None
                    if result_level == "OSQP_WARM_ITERATE":
                        osqp_x = np.asarray(archive["osqp_x"], dtype=np.float64)
                        osqp_y = np.asarray(archive["osqp_y"], dtype=np.float64)
                    elif "osqp_x" in archive.files or "osqp_y" in archive.files:
                        continue
                if (
                    source_nodes.ndim != 1
                    or target_nodes.ndim != 1
                    or source_dual.shape != source_nodes.shape
                    or target_dual.shape != target_nodes.shape
                    or stage1_flow.ndim != 1
                    or retained.shape != stage1_flow.shape
                    or diagnostic.edge_count != stage1_flow.size
                    or not np.isfinite(stage1_benefit)
                    or not np.all(np.isfinite(stage1_flow))
                    or np.any(stage1_flow < -_partial_ot_module._SOLVER_TOLERANCE)
                    or not np.all(np.isfinite(source_dual))
                    or not np.all(np.isfinite(target_dual))
                    or (canonical_present and canonical_flow.shape != stage1_flow.shape)
                    or (not canonical_present and canonical_flow.size != 0)
                ):
                    continue
                checkpoint = SparseComponentCheckpoint(
                    signature,
                    result_level,
                    source_nodes,
                    target_nodes,
                    stage1_flow,
                    stage1_benefit,
                    source_dual,
                    target_dual,
                    retained,
                    diagnostic,
                    metrics,
                    canonical_flow if canonical_present else None,
                    osqp_x,
                    osqp_y,
                )
                if not _component_checkpoint_is_well_formed(checkpoint):
                    continue
                if (
                    result_requirement == "canonical"
                    and result_level != "CERTIFIED_CANONICAL_COMPONENT"
                ):
                    if result_level == "CERTIFIED_T_ONLY":
                        raise ValueError("canonical E4 coupling required")
                    continue
                if (
                    result_requirement == "stage1_representative"
                    and result_level == "CERTIFIED_STAGE1_REPRESENTATIVE"
                ):
                    # Full representative pins are deliberately not component
                    # checkpoint artifacts.  Never relabel or consume one
                    # here; the ordinary certified Stage-1 witness below is
                    # the only reusable input to a fresh global recheck.
                    continue
                if result_level == "OSQP_WARM_ITERATE":
                    continue
                loaded[signature] = checkpoint
            except ValueError as error:
                # The canonical-coupling requirement is a caller contract, not a
                # damaged record; it must still reach the caller.
                if str(error) == "canonical E4 coupling required":
                    raise
                continue
            except (KeyError, OSError, TypeError, json.JSONDecodeError):
                # An unreadable or malformed record is skipped like a missing one.
                # Letting it reach the function-level handler would discard every
                # already-loaded record for this kappa and force the largest
                # component to be re-solved.
                continue
        return loaded
    except ValueError as error:
        if str(error) == "canonical E4 coupling required":
            raise
        return {}
    except (KeyError, OSError, TypeError, json.JSONDecodeError):
        return {}


# The production entrypoints below intentionally accept a direct materialized
# boundary.  Native-model acquisition and effect computation happen upstream;
# they are not reimplemented by this coupling module.



