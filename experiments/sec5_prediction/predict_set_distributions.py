#!/usr/bin/env python3
"""Preflight and run the section 5.1 set predictions (exact packet runner).

Without ``--execute`` only the selected-packet plan is checked.  With
``--execute`` one packet, or all eight packets of a cell in one batch, is
evaluated and written as an append-only packet outcome.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from functional_correspondence.exact_removal_items import load_exact_e5_items
from functional_correspondence.inputs import InputMaterializationError, validate_common_manifest

OUTCOME_SCHEMA = "l1-tv-e4r-packet-realization-restoration-outcome/v1"
E4R_EXECUTION_CELLS = ("OLMo/general", "OLMo/instruction", "Tulu/general", "Tulu/instruction")
E4R_BATCH_PARITY_V2_ITEM_BATCH_SIZE = 32
E4R_BATCH_PARITY_V3_PROFILE_B16_ITEM_BATCH_SIZE = 16
E4R_BATCH_PARITY_V4_PROFILE_B8_ITEM_BATCH_SIZE = 8
_REQUIRED_PACKET_OUTCOME_FIELDS = frozenset((
    "schema", "cell", "packet_index",
    "q0", "qrp", "qpr", "unmatched_rp_energy",
    "functional_support", "functional_covered_fraction",
    "random_support", "random_state", "oracle_support",
    "restore_item_ids", "weight_effect", "residual_functional", "residual_oracle",
))


class E4RSuccessorRunnerError(RuntimeError):
    pass


def _fixed_e4r_profile_item_id_batches(
    item_ids: Sequence[str], batch_size: int,
) -> tuple[tuple[str, ...], ...]:
    """Freeze one approved full-chunk profile partition in registered order."""

    normalized = tuple(str(item_id) for item_id in item_ids)
    if (
        not normalized
        or len(set(normalized)) != len(normalized)
        or batch_size not in {
            E4R_BATCH_PARITY_V4_PROFILE_B8_ITEM_BATCH_SIZE,
            E4R_BATCH_PARITY_V2_ITEM_BATCH_SIZE,
            E4R_BATCH_PARITY_V3_PROFILE_B16_ITEM_BATCH_SIZE,
        }
        or len(normalized) % batch_size != 0
    ):
        raise E4RSuccessorRunnerError("INVALID_E4R_PROFILE_ITEM_BATCH_PANEL")
    return tuple(
        normalized[start : start + batch_size]
        for start in range(0, len(normalized), batch_size)
    )


def _atomic_npz(path: Path, **arrays: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".npz", dir=path.parent)
    temporary = Path(name)
    try:
        os.close(descriptor)
        np = __import__("numpy")
        np.savez(temporary, **arrays)
        try:
            os.link(temporary, path)
        except FileExistsError:
            return
    finally:
        temporary.unlink(missing_ok=True)


def _is_complete_packet_cache_hit(path: Path, *, cell: str, packet_index: int) -> bool:
    """Accept only a complete self-identifying append-only packet artifact."""

    np = __import__("numpy")
    try:
        with np.load(path, allow_pickle=False) as archive:
            if not _REQUIRED_PACKET_OUTCOME_FIELDS.issubset(archive.files):
                return False
            if (
                str(archive["schema"].item()) != OUTCOME_SCHEMA
                or str(archive["cell"].item()) != cell
                or int(archive["packet_index"].item()) != packet_index
            ):
                return False
            return (
                str(archive["random_state"].item()) != "DEFINED"
                or "residual_random" in archive.files
            )
    except (OSError, KeyError, TypeError, ValueError):
        return False


def preflight_cell(selection_path: Path, cell: str) -> dict[str, object]:
    """Validate the selected packet plan and preserve typed states."""

    try:
        document = json.loads(selection_path.read_text(encoding="utf-8"))
        if document.get("schema") not in {
            "l1-tv-e4r-packet-realization-restoration-selection/v1",
            "l1-tv-e4r-packet-realization-restoration-selection/v2",
            "l1-tv-e4r-packet-realization-restoration-selection/v3-flow-coverage",
        }:
            raise ValueError
        row = document["cells"][cell]
        packets = row["packets"]
        if not isinstance(packets, list) or len(packets) != 8:
            raise ValueError
        states = tuple(str(packet["state"]) for packet in packets)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise E4RSuccessorRunnerError("INVALID_E4R_SUCCESSOR_SELECTION") from error
    if any(state != "DEFINED" for state in states):
        return {
            "state": "UNAVAILABLE_NOT_ALL_EIGHT_WEIGHT_PACKETS_DEFINED",
            "cell": cell,
            "packet_states": states,
            "outcome_opened": False,
        }
    return {
        "state": "READY_FOR_ROOT_REVIEW",
        "cell": cell,
        "packet_states": states,
        "outcome_opened": False,
        "required_cache": [
            "weight_groups/effect_banks/<edge>__<lens>/{base,sft}",
            "weight_groups/partitions/<edge>__<lens>/contiguous_k16.npz",
            "effect_banks/<edge>__<endpoint>__<lens>/activation_effects_atom_by_item_f32.npy",
            "couplings_activation/<Model>_<lens>_{weight,activation}/kappa-<selected>/pinned_coupling.npz",
            "frozen E4-R 128/64/128 item-panel parents",
        ],
    }


def _native_group_doses(group_doses: object, atoms: object, members: object) -> tuple[tuple[object, ...], dict[str, float]]:
    """Expand a coarse-group dose identically over its 16 native slices."""

    native = tuple(atoms)
    result: list[object] = []
    strengths: dict[str, float] = {}
    try:
        for group_id, dose in group_doses:
            index = int(str(group_id).rsplit("g", 1)[1])
            for member in members[index].tolist():
                atom = native[int(member)]
                atom_id = str(atom.atom_id)
                if atom_id in strengths:
                    raise ValueError
                strengths[atom_id] = float(dose)
                result.append(atom)
        if not result or any(not 0.0 <= dose <= 1.0 for dose in strengths.values()):
            raise ValueError
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise E4RSuccessorRunnerError("INVALID_E4R_COARSE_NATIVE_DOSE") from error
    return tuple(result), strengths


def _activation_bank(root: Path, edge_id: str, lens: str, endpoint: str) -> tuple[object, object]:
    """Recover the registered ActDiff mass for sub-stochastic pushforward."""

    np = __import__("numpy")
    from functional_correspondence.geometry.l1_tv.certified_runner import signed_factors_and_mass

    path = root / "results/method/effect_banks" / f"{edge_id}__{endpoint}__{lens}" / "activation_effects_atom_by_item_f32.npy"
    if not path.is_file():
        raise E4RSuccessorRunnerError("MISSING_E4R_ACTIVATION_BANK")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if values.ndim != 2:
        raise E4RSuccessorRunnerError("INVALID_E4R_ACTIVATION_BANK")
    factors, mass = signed_factors_and_mass(values.T)
    return factors, mass


def _packet_pushforward(energy: object, rows: object, columns: object, values: object, source_mass: object, target_count: int) -> tuple[object, float]:
    """One row of the approved sub-stochastic ActDiff pushforward."""

    np = __import__("numpy")
    source = np.asarray(energy, dtype=np.float64)
    source_m = np.asarray(source_mass, dtype=np.float64)
    raw_rows = np.asarray(rows, dtype=np.int64)
    raw_columns = np.asarray(columns, dtype=np.int64)
    raw_values = np.asarray(values, dtype=np.float64)
    if source.shape != source_m.shape:
        raise E4RSuccessorRunnerError("E4R_ACTIVATION_ENERGY_AXIS_MISMATCH")
    fractions = np.divide(raw_values, source_m[raw_rows], out=np.zeros_like(raw_values), where=source_m[raw_rows] > 0)
    predicted = np.bincount(raw_columns, weights=source[raw_rows] * fractions, minlength=target_count).astype(np.float64)
    row_flow = np.bincount(raw_rows, weights=raw_values, minlength=source.size)
    transported_fraction = np.divide(row_flow, source_m, out=np.zeros_like(source_m), where=source_m > 0)
    unmatched = float(np.sum(source * (1.0 - transported_fraction), dtype=np.float64))
    if not np.isclose(float(predicted.sum()) + unmatched, float(source.sum()), rtol=0.0, atol=512.0 * np.finfo(np.float64).eps * max(1., float(source.sum()))):
        raise E4RSuccessorRunnerError("E4R_RP_ACCOUNTING_MISMATCH")
    return predicted, unmatched


def _load_packet_row(selection_path: Path, cell: str, packet_index: int) -> tuple[dict[str, object], dict[str, object]]:
    try:
        document = json.loads(selection_path.read_text(encoding="utf-8"))
        row = document["cells"][cell]
        packet = next(entry for entry in row["packets"] if int(entry["packet_index"]) == packet_index)
        if packet["state"] != "DEFINED":
            raise E4RSuccessorRunnerError(f"PACKET_TYPED_UNAVAILABLE:{packet['state']}")
        return dict(row), dict(packet)
    except E4RSuccessorRunnerError:
        raise
    except (OSError, KeyError, TypeError, StopIteration, ValueError, json.JSONDecodeError) as error:
        raise E4RSuccessorRunnerError("INVALID_E4R_SUCCESSOR_PACKET_SELECTION") from error


def _default_e4r_item_builder(root: Path) -> object:
    """Materialize the fixed section 5.1 panels from their two explicit item parents.

    The fixed source/PR panels are included in inputs/exact_removal_items.json,
    whereas its restoration panel is a separate common-manifest panel.  The
    exact-item builder rejects the latter.  This union is an item-evidence lookup only:
    it does not change panel IDs, their ordering, endpoints, or scored spans.
    """

    config_path = root / "configs" / "experiment.yaml"
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        manifest_value = config["datasets"]["final_common_manifest"]["path"]
        if not isinstance(manifest_value, str) or not manifest_value:
            raise ValueError
        manifest_path = Path(manifest_value)
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path
        manifest = validate_common_manifest(manifest_path, config_path)
        exact_e5 = load_exact_e5_items(
            root / "inputs" / "exact_removal_items.json", parent_manifest=manifest
        )
        # exact_removal_items.json evidence takes precedence where it exists; the common
        # manifest supplies the restoration-only IDs.
        evidence_by_id = {evidence.stable_id: evidence for evidence in manifest.items}
        evidence_by_id.update({evidence.stable_id: evidence for evidence in exact_e5.items})
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError, InputMaterializationError) as error:
        raise E4RSuccessorRunnerError("PENDING_E4R_COMMON_MANIFEST_PANEL_PARENT") from error

    def build(endpoint: object, item_ids: tuple[str, ...], lens: str) -> dict[str, object]:
        from functional_correspondence.model_effect_runtime import tokenized_registered_item

        endpoint_id = getattr(endpoint, "endpoint_id", None)
        tokenizer = getattr(endpoint, "tokenizer", None)
        input_device = getattr(endpoint, "input_device", None)
        if not isinstance(endpoint_id, str) or tokenizer is None or input_device is None:
            raise E4RSuccessorRunnerError("INVALID_E4R_PANEL_ENDPOINT")
        if lens not in {"general", "instruction"}:
            raise E4RSuccessorRunnerError("INVALID_E4R_PANEL_LENS")
        items: dict[str, object] = {}
        for item_id in item_ids:
            try:
                evidence = evidence_by_id[item_id]
            except KeyError as error:
                raise E4RSuccessorRunnerError("E4R_FROZEN_PANEL_ITEM_MISSING_FROM_COMMON_MANIFEST") from error
            try:
                scored = dict(evidence.scored_intervals_by_endpoint)[endpoint_id]
            except KeyError as error:
                raise E4RSuccessorRunnerError("E4R_FROZEN_PANEL_ITEM_ENDPOINT_EVIDENCE_MISSING") from error
            items[item_id] = tokenized_registered_item(
                tokenizer,
                canonical_utf8=evidence.canonical_utf8,
                lens=lens,  # type: ignore[arg-type]
                assistant_intervals=evidence.assistant_intervals,
                registered_scored_intervals=scored,
                device=input_device,
            )
        return items

    return build
