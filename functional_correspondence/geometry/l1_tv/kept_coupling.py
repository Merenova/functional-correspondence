"""Keep the last repaired proposal of a rung that stopped without a certificate.

The certified runners (``certified_runner.run_certified_l1_tv_transport`` and the 16-slice
``coarse16_certified_runner``) stop a rung after the policy's ``maximum_outer_rounds`` or
``cell_wall_seconds`` and raise ``L1_TV_CERTIFIED_TRANSPORT_UNCERTIFIED_RESUMABLE``, leaving
``state.json`` (UNCERTIFIED_RESUMABLE), one ``round-NN.json`` report per round and
``running_working_set.npz``.  The working set holds the repaired (capacity-feasible) primal of the
last round that finished, round ``round_index - 1`` (the runner saves it before a max-round stop
too); that round's report gives the primal's lower and upper LP bounds.  This module writes, next to
them, ``kept_coupling.npz`` (the positive entries of that primal, in the layout of
``pinned_coupling.npz``), ``readout.json`` (its transported mass and the representative-independent
N0/N1 readout, as for a certified rung) and ``kept_working_set.npz`` (a copy of the working set,
the warm start of the next rung of the chain, as ``certified_working_set.npz`` is for a certified
rung; ``warm_start_donor``).  A warm start only seeds the next rung's working graph: its own
certificate is checked on the complete Cartesian universe, so a rung can certify after an
uncertified parent.  The runner's state is not changed, so a later run still resumes the rung; once
it certifies, ``pinned_coupling.npz`` takes precedence
(``experiments/method/index_coupling_paths.py``).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

UNCERTIFIED_STOP = "L1_TV_CERTIFIED_TRANSPORT_UNCERTIFIED_RESUMABLE"
KEPT_PAYLOAD = "kept_coupling.npz"
KEPT_WORKING_SET = "kept_working_set.npz"
CERTIFIED_WORKING_SET = "certified_working_set.npz"
KEPT_READOUT_SCOPE = "KEPT_LAST_REPAIRED_PRIMAL_NOT_THRESHOLD_CERTIFIED"


def _atomic_write(path: Path, write: Callable[[object], None], mode: str) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, mode) as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = ""
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)


def _atomic_json(path: Path, value: object) -> None:
    _atomic_write(path, lambda stream: stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"), "w")


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    _atomic_write(path, lambda stream: np.savez(stream, **arrays), "wb")


def warm_start_donor(rung_dir: Path) -> Path | None:
    """The working set a later rung warm-starts from: the certified one when the rung certified,
    otherwise the kept one; None when the rung left neither (no round finished)."""
    for name in (CERTIFIED_WORKING_SET, KEPT_WORKING_SET):
        if (rung_dir / name).is_file():
            return rung_dir / name
    return None


def is_uncertified_stop(error: BaseException) -> bool:
    """True when a certified runner stopped a rung within its policy without a certificate."""
    return isinstance(error, RuntimeError) and str(error) == UNCERTIFIED_STOP


def keep_last_proposal(
    output_dir: Path,
    *,
    kappa: float,
    shape: tuple[int, int],
    readout_schema: str,
    representative_independent: Callable[[], Mapping[str, object]],
) -> dict[str, object] | None:
    """Write ``kept_coupling.npz`` and ``readout.json`` for an uncertified rung.

    Returns the readout, or None when the rung has no repaired proposal of its own (no round
    finished since the rung started); such a rung has no coupling and no warm-start donor.
    """
    running = output_dir / "running_working_set.npz"
    if not running.is_file():
        return None
    with np.load(running, allow_pickle=False) as archive:
        if float(archive["kappa"]) != float(kappa):
            raise RuntimeError("L1_TV_KEPT_PROPOSAL_KAPPA_MISMATCH")
        rows = np.asarray(archive["rows"], dtype=np.int64)
        columns = np.asarray(archive["columns"], dtype=np.int64)
        flow = np.asarray(archive["flow"], dtype=np.float64)
        round_index = int(archive["round_index"]) - 1
    report_path = output_dir / f"round-{round_index:02d}.json"
    positive = flow > 0
    if round_index < 0 or not report_path.is_file() or not np.any(positive):
        return None
    report = json.loads(report_path.read_text(encoding="utf-8"))
    def copy_working_set(stream: object) -> None:
        with running.open("rb") as source:
            shutil.copyfileobj(source, stream)

    _atomic_write(output_dir / KEPT_WORKING_SET, copy_working_set, "wb")
    _atomic_npz(
        output_dir / KEPT_PAYLOAD,
        shape=np.asarray(shape, dtype=np.int64),
        rows=rows[positive],
        columns=columns[positive],
        values=flow[positive],
    )
    readout = {
        "schema": readout_schema,
        "claim_scope": KEPT_READOUT_SCOPE,
        "threshold_certified": False,
        "kappa": float(kappa),
        "transported_mass": float(np.sum(flow[positive])),
        "representative_independent": dict(representative_independent()),
        "kept_round": {
            "path": report_path.name,
            "round_index": round_index,
            **{key: report.get(key) for key in ("LB", "UB", "global_LP_gap", "scaled_global_LP_gap", "status")},
        },
    }
    _atomic_json(output_dir / "readout.json", readout)
    return readout
