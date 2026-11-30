"""Immutable certified sparse coupling representatives of the certified couplings.

The record names its schema and role geometry (``schema``, ``geometry_id``; by default those of the
L1-TV geometry).
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from functional_correspondence.geometry.l1_tv.amount_role_cost import (
    GEOMETRY_ID,
    REPRESENTATIVE_SCOPE,
    L1TVUnavailable,
)

SCHEMA = "l1-tv-pinned-certified-primal/v1"


@dataclass(frozen=True, slots=True)
class SparseCoupling:
    shape: tuple[int, int]
    rows: NDArray[np.int64]
    columns: NDArray[np.int64]
    values: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class PinnedCoupling:
    coupling: SparseCoupling
    record: dict[str, object]


def certificate_path(payload_path: Path) -> Path:
    """Sidecar holding the global-LP certificate of one pinned coupling."""

    return payload_path.with_suffix(payload_path.suffix + ".certificate.json")


def _validate_certificate(
    certificate: object,
    *,
    registered_tolerance: float,
) -> dict[str, object]:
    if not np.isfinite(registered_tolerance) or registered_tolerance < 0.0:
        raise ValueError("registered tolerance must be finite and nonnegative")
    if not isinstance(certificate, Mapping):
        raise L1TVUnavailable("PINNED_CERTIFIED_PRIMAL_INVALID_CERTIFICATE")
    try:
        accepted = certificate["accepted"] is True
        feasible = certificate["exact_primal_feasible"] is True
        gap = float(certificate["scaled_global_LP_gap"])
        status = certificate["full_universe_status"]
        policy = certificate["policy_id"]
    except (KeyError, TypeError, ValueError) as error:
        raise L1TVUnavailable("PINNED_CERTIFIED_PRIMAL_INVALID_CERTIFICATE") from error
    if (
        not accepted
        or not feasible
        or status != "COMPLETE_EXACT_GLOBAL_LP_BOUND"
        or not isinstance(policy, str)
        or not policy
        or not np.isfinite(gap)
        or gap < 0.0
        or gap > registered_tolerance
    ):
        raise L1TVUnavailable("PINNED_CERTIFIED_PRIMAL_UNCERTIFIED")
    return dict(certificate)


@contextmanager
def _exclusive_publication(lock_path: Path):
    """Prevent two cold workers from choosing different first representatives."""

    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as error:
        raise L1TVUnavailable("PINNED_CERTIFIED_PRIMAL_PUBLICATION_IN_PROGRESS") from error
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


def _validate_sparse(
    rows: ArrayLike,
    columns: ArrayLike,
    values: ArrayLike,
    *,
    shape: tuple[int, int],
    source_mass: ArrayLike,
    target_mass: ArrayLike,
) -> SparseCoupling:
    row = np.asarray(rows, dtype=np.int64)
    column = np.asarray(columns, dtype=np.int64)
    flow = np.asarray(values, dtype=np.float64)
    source = np.asarray(source_mass, dtype=np.float64)
    target = np.asarray(target_mass, dtype=np.float64)
    if (
        len(shape) != 2
        or min(shape) <= 0
        or row.ndim != 1
        or row.shape != column.shape
        or row.shape != flow.shape
        or source.shape != (shape[0],)
        or target.shape != (shape[1],)
        or np.any(row < 0)
        or np.any(row >= shape[0])
        or np.any(column < 0)
        or np.any(column >= shape[1])
        or not np.all(np.isfinite(flow))
        or np.any(flow <= 0.0)
        or not np.all(np.isfinite(source))
        or not np.all(np.isfinite(target))
        or np.any(source < 0.0)
        or np.any(target < 0.0)
    ):
        raise ValueError("invalid sparse coupling payload")
    if row.size:
        order = np.lexsort((column, row))
        row, column, flow = row[order], column[order], flow[order]
        keys = row * np.int64(shape[1]) + column
        if np.unique(keys).size != keys.size:
            raise ValueError("sparse coupling coordinates must be unique")
    row_sum = np.bincount(row, weights=flow, minlength=shape[0])
    column_sum = np.bincount(column, weights=flow, minlength=shape[1])
    tolerance = 512.0 * np.finfo(np.float64).eps
    if np.any(row_sum > source + tolerance) or np.any(column_sum > target + tolerance):
        raise ValueError("sparse coupling violates endpoint capacities")
    for value in (row, column, flow):
        value.flags.writeable = False
    return SparseCoupling(shape, row, column, flow)


def load_pinned_coupling(
    payload_path: Path,
    *,
    source_mass: ArrayLike,
    target_mass: ArrayLike,
    registered_tolerance: float,
    geometry_id: str = GEOMETRY_ID,
    schema: str = SCHEMA,
) -> PinnedCoupling:
    try:
        record = json.loads(certificate_path(payload_path).read_text(encoding="utf-8"))
        if (
            record.get("schema") != schema
            or record.get("geometry_id") != geometry_id
            or record.get("claim_scope") != REPRESENTATIVE_SCOPE
            or float(record.get("registered_tolerance")) != float(registered_tolerance)
        ):
            raise ValueError
        _validate_certificate(record.get("certificate"), registered_tolerance=registered_tolerance)
        with np.load(payload_path, allow_pickle=False) as archive:
            shape = tuple(int(value) for value in archive["shape"].tolist())
            coupling = _validate_sparse(
                archive["rows"],
                archive["columns"],
                archive["values"],
                shape=shape,
                source_mass=source_mass,
                target_mass=target_mass,
            )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise L1TVUnavailable("PINNED_CERTIFIED_PRIMAL_INVALID") from error
    return PinnedCoupling(coupling, record)


def _publish_certified_coupling(
    payload_path: Path,
    *,
    rows: ArrayLike,
    columns: ArrayLike,
    values: ArrayLike,
    shape: tuple[int, int],
    source_mass: ArrayLike,
    target_mass: ArrayLike,
    kappa: float,
    certificate: Mapping[str, object],
    registered_tolerance: float,
    geometry_id: str = GEOMETRY_ID,
    schema: str = SCHEMA,
) -> None:
    coupling = _validate_sparse(
        rows,
        columns,
        values,
        shape=shape,
        source_mass=source_mass,
        target_mass=target_mass,
    )
    with _atomic_path(payload_path) as temporary, temporary.open("wb") as stream:
        np.savez(
            stream,
            shape=np.asarray(shape, dtype=np.int64),
            rows=coupling.rows,
            columns=coupling.columns,
            values=coupling.values,
        )
    record = {
        "schema": schema,
        "geometry_id": geometry_id,
        "claim_scope": REPRESENTATIVE_SCOPE,
        "uniqueness_claim": "NONE",
        "kappa": float(kappa),
        "certificate": dict(certificate),
        "registered_tolerance": float(registered_tolerance),
    }
    with _atomic_path(certificate_path(payload_path)) as temporary:
        temporary.write_text(
            json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def pin_certified_coupling(
    payload_path: Path,
    *,
    rows: ArrayLike,
    columns: ArrayLike,
    values: ArrayLike,
    shape: tuple[int, int],
    source_mass: ArrayLike,
    target_mass: ArrayLike,
    kappa: float,
    certificate: Mapping[str, object],
    registered_tolerance: float,
    geometry_id: str = GEOMETRY_ID,
    schema: str = SCHEMA,
) -> PinnedCoupling:
    """Publish the first certified representative or validate the existing one."""

    if payload_path.exists() or certificate_path(payload_path).exists():
        return load_pinned_coupling(
            payload_path,
            source_mass=source_mass,
            target_mass=target_mass,
            registered_tolerance=registered_tolerance,
            geometry_id=geometry_id,
            schema=schema,
        )
    _validate_certificate(certificate, registered_tolerance=registered_tolerance)
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = payload_path.with_suffix(payload_path.suffix + ".pin.lock")
    with _exclusive_publication(lock_path):
        # A worker may have published between the optimistic check and lock
        # acquisition.  Validate that exact representative instead of writing.
        if payload_path.exists() or certificate_path(payload_path).exists():
            return load_pinned_coupling(
                payload_path,
                source_mass=source_mass,
                target_mass=target_mass,
                registered_tolerance=registered_tolerance,
                geometry_id=geometry_id,
                schema=schema,
            )
        _publish_certified_coupling(
            payload_path,
            rows=rows,
            columns=columns,
            values=values,
            shape=shape,
            source_mass=source_mass,
            target_mass=target_mass,
            kappa=kappa,
            certificate=certificate,
            registered_tolerance=registered_tolerance,
            geometry_id=geometry_id,
            schema=schema,
        )
    return load_pinned_coupling(
        payload_path,
        source_mass=source_mass,
        target_mass=target_mass,
        registered_tolerance=registered_tolerance,
        geometry_id=geometry_id,
        schema=schema,
    )
