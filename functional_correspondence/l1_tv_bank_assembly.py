"""Primitive rematerialization and unified-bank assembly for the L1-TV effect banks.

It reads the existing 512-item role sidecars, rematerializes only the
missing 256 itemwise effects, and publishes the ordered ``D_mass`` then
``D_role`` primitive axis required by the L1-TV geometry.  The input role
banks are never overwritten.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from functional_correspondence.atoms.native import (
    enumerate_native_activation_atoms,
    enumerate_native_weight_slices,
)
from functional_correspondence.effect_banks_runtime import _build_item
from functional_correspondence.inputs import CommonLensManifest
from functional_correspondence.model_effect_runtime import (
    LoadedEndpoint,
    first_order_item_effects,
)

SCHEMA = "l1-tv-e4-unified-primitive-bank/v1"
MASS_SCHEMA = "l1-tv-e4-missing-mass-primitives/v1"


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        name = ""
    finally:
        if name:
            Path(name).unlink(missing_ok=True)


def _memmap(path: Path, shape: tuple[int, ...], dtype: str):
    if path.is_file():
        value = np.load(path, mmap_mode="r+", allow_pickle=False)
        if value.shape != shape or value.dtype != np.dtype(dtype):
            raise ValueError(f"L1_TV_CACHE_SHAPE_OR_DTYPE_MISMATCH: {path}")
        return value
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def materialize_missing_mass_primitives(
    loaded: LoadedEndpoint,
    manifest: CommonLensManifest,
    *,
    lens: str,
    output_dir: Path,
) -> Path:
    """Materialize exactly the old 256 mass items, with resumable item commits."""

    if lens not in {"general", "instruction"}:
        raise ValueError("L1-TV E4 lens must be general or instruction")
    mass_ids = tuple(manifest.split_ids[lens]["D_mass"])
    role_ids = tuple(manifest.split_ids[lens]["D_role"])
    if len(mass_ids) != 256 or len(role_ids) != 512 or set(mass_ids) & set(role_ids):
        raise ValueError("L1_TV_E4_FUNCTIONAL_AXIS_MISMATCH")
    evidence = {item.stable_id: item for item in manifest.items}
    if not set(mass_ids).issubset(evidence):
        raise ValueError("L1_TV_E4_MASS_ITEM_OUTSIDE_MANIFEST")
    weight_atoms = enumerate_native_weight_slices(loaded.model)
    activation_atoms = enumerate_native_activation_atoms(loaded.model)
    weight_ids = tuple(atom.atom_id for atom in weight_atoms)
    activation_ids = tuple(atom.atom_id for atom in activation_atoms)
    identity = {
        "schema": MASS_SCHEMA,
        "endpoint_id": loaded.endpoint_id,
        "lens": lens,
        "mass_item_ids": list(mass_ids),
        "role_item_ids": list(role_ids),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "mass_metadata.json"
    if metadata_path.is_file():
        current = json.loads(metadata_path.read_text(encoding="utf-8"))
        if current.get("identity") != identity:
            raise ValueError("L1_TV_MASS_CACHE_IDENTITY_MISMATCH")
    else:
        _atomic_json(metadata_path, {"identity": identity, "state": "INCOMPLETE"})

    weight = _memmap(output_dir / "mass_weight_effects_f32.npy", (256, len(weight_ids)), "float32")
    activation = _memmap(
        output_dir / "mass_activation_effects_f32.npy", (256, len(activation_ids)), "float32"
    )
    representation = _memmap(
        output_dir / "mass_activation_representation_f32.npy",
        (256, len(activation_ids)),
        "float32",
    )
    completed = _memmap(output_dir / "mass_completed_u8.npy", (256,), "uint8")

    for index, item_id in enumerate(mass_ids):
        if int(completed[index]) != 0:
            continue
        runtime_item = _build_item(loaded, evidence[item_id], lens, loaded.input_device)
        result = first_order_item_effects(
            loaded.model, runtime_item, schema_family=loaded.schema_family
        )
        if result.weight_atom_ids != weight_ids or result.activation_atom_ids != activation_ids:
            raise ValueError("L1_TV_RUNTIME_ATOM_INVENTORY_MISMATCH")
        arrays = (
            result.weight_effects.detach().cpu().numpy(),
            result.activation_effects.detach().cpu().numpy(),
            result.activation_representation_energy.detach().cpu().numpy(),
        )
        if any(array.dtype != np.float32 or not np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("L1_TV_NONFINITE_OR_NON_FLOAT32_PRIMITIVE")
        if np.any(arrays[2] < 0):
            raise ValueError("L1_TV_NEGATIVE_REPRESENTATION_ENERGY")
        weight[index] = arrays[0]
        activation[index] = arrays[1]
        representation[index] = arrays[2]
        for array in (weight, activation, representation):
            array.flush()
        completed[index] = 1
        completed.flush()
        print(
            json.dumps(
                {
                    "stage": "l1_tv_e4_mass_primitives",
                    "endpoint_id": loaded.endpoint_id,
                    "lens": lens,
                    "completed": int(np.count_nonzero(completed)),
                    "total": 256,
                }
            ),
            flush=True,
        )
    if not bool(np.all(completed == 1)):
        raise RuntimeError("L1_TV_MASS_PRIMITIVES_INCOMPLETE")
    _atomic_json(metadata_path, {"identity": identity, "state": "COMPLETE"})
    return metadata_path


def assemble_unified_primitive_bank(
    *,
    mass_dir: Path,
    historical_bank_path: Path,
    historical_weight_path: Path,
    historical_activation_path: Path,
    historical_representation_path: Path,
    output_dir: Path,
) -> Path:
    """Concatenate mass256 then role512 without changing either item order."""

    mass_meta = json.loads((mass_dir / "mass_metadata.json").read_text(encoding="utf-8"))
    if mass_meta.get("state") != "COMPLETE":
        raise RuntimeError("L1_TV_MASS_PRIMITIVES_UNAVAILABLE")
    identity = mass_meta["identity"]
    with np.load(historical_bank_path, allow_pickle=False) as bank:
        if (
            str(bank["endpoint_id"]) != identity["endpoint_id"]
            or str(bank["lens"]) != identity["lens"]
            or tuple(bank["mass_item_ids"].tolist()) != tuple(identity["mass_item_ids"])
            or tuple(bank["role_item_ids"].tolist()) != tuple(identity["role_item_ids"])
        ):
            raise ValueError("L1_TV_HISTORICAL_BANK_IDENTITY_MISMATCH")
    output_dir.mkdir(parents=True, exist_ok=True)
    weight_mass = np.load(mass_dir / "mass_weight_effects_f32.npy", mmap_mode="r")
    activation_mass = np.load(mass_dir / "mass_activation_effects_f32.npy", mmap_mode="r")
    representation_mass = np.load(
        mass_dir / "mass_activation_representation_f32.npy", mmap_mode="r"
    )
    role_arrays = (
        np.load(historical_weight_path, mmap_mode="r"),
        np.load(historical_activation_path, mmap_mode="r"),
        np.load(historical_representation_path, mmap_mode="r"),
    )
    mass_arrays = (weight_mass, activation_mass, representation_mass)
    names = (
        "weight_effects_atom_by_item_f32.npy",
        "activation_effects_atom_by_item_f32.npy",
        "activation_representation_atom_by_item_f32.npy",
    )
    for name, mass, role in zip(names, mass_arrays, role_arrays, strict=True):
        if mass.shape[0] != 256 or role.shape != (mass.shape[1], 512):
            raise ValueError("L1_TV_PRIMITIVE_SHAPE_MISMATCH")
        destination = _memmap(output_dir / name, (mass.shape[1], 768), "float32")
        for start in range(0, mass.shape[1], 8192):
            stop = min(start + 8192, mass.shape[1])
            destination[start:stop, :256] = mass[:, start:stop].T
            destination[start:stop, 256:] = role[start:stop]
        destination.flush()

    metadata = {
        "schema": SCHEMA,
        "geometry_id": "l1-signsplit-tv-unified-dfunc/v1",
        "identity": identity,
        "functional_item_ids": [*identity["mass_item_ids"], *identity["role_item_ids"]],
        "functional_item_count": 768,
        "ordered_axis": "D_mass_THEN_D_role",
        "state": "COMPLETE",
    }
    metadata_path = output_dir / "metadata.json"
    _atomic_json(metadata_path, metadata)
    return metadata_path
