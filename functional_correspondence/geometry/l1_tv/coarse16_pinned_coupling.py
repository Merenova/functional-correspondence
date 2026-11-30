"""Coarse K=16 certified-primal pinning.

Same payload layout and validation as
:mod:`functional_correspondence.correspondence.pinned_coupling`, published
under a distinct schema string (``COARSE16_SCHEMA``) so a coarse representative
is never read as a fine one or vice versa.  ``SparseCoupling``,
``PinnedCoupling``, ``_validate_certificate``, ``_exclusive_publication``,
``_atomic_path``, ``_validate_sparse`` and ``sparse_weighted_coupling`` are
reused unmodified from ``pinned_coupling``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import ArrayLike

from functional_correspondence.geometry.l1_tv.amount_role_cost import (
    REPRESENTATIVE_SCOPE,
    L1TVUnavailable,
)
from functional_correspondence.correspondence.pinned_coupling import (
    PinnedCoupling,
    _atomic_path,
    _exclusive_publication,
    _validate_certificate,
    _validate_sparse,
    certificate_path,
)

COARSE16_SCHEMA: Final = "l1-tv-coarse16-pinned-certified-primal/v1"


def load_coarse16_pinned_coupling(
    payload_path: Path,
    *,
    source_mass: ArrayLike,
    target_mass: ArrayLike,
    registered_tolerance: float,
) -> PinnedCoupling:
    try:
        record = json.loads(certificate_path(payload_path).read_text(encoding="utf-8"))
        if (
            record.get("schema") != COARSE16_SCHEMA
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
        raise L1TVUnavailable("COARSE16_PINNED_CERTIFIED_PRIMAL_INVALID") from error
    return PinnedCoupling(coupling, record)


def _publish_coarse16_certified_coupling(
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
        "schema": COARSE16_SCHEMA,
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


def pin_coarse16_certified_coupling(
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
) -> PinnedCoupling:
    """Publish the first certified coarse representative or validate the existing one."""

    if payload_path.exists() or certificate_path(payload_path).exists():
        return load_coarse16_pinned_coupling(
            payload_path,
            source_mass=source_mass,
            target_mass=target_mass,
            registered_tolerance=registered_tolerance,
        )
    _validate_certificate(certificate, registered_tolerance=registered_tolerance)
    payload_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = payload_path.with_suffix(payload_path.suffix + ".pin.lock")
    with _exclusive_publication(lock_path):
        if payload_path.exists() or certificate_path(payload_path).exists():
            return load_coarse16_pinned_coupling(
                payload_path,
                source_mass=source_mass,
                target_mass=target_mass,
                registered_tolerance=registered_tolerance,
            )
        _publish_coarse16_certified_coupling(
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
        )
    return load_coarse16_pinned_coupling(
        payload_path,
        source_mass=source_mass,
        target_mass=target_mass,
        registered_tolerance=registered_tolerance,
    )


__all__ = [
    "COARSE16_SCHEMA",
    "load_coarse16_pinned_coupling",
    "pin_coarse16_certified_coupling",
]
