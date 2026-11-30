"""Minimal filesystem-derived orchestration for the frozen campaign."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, Literal, cast

import pyarrow as pa
import pyarrow.parquet as pq

Resource = Literal["cpu", "io", "gpu"]

_ACTIVE_ENDPOINT_PREWARM_JOBS = (
    ("main.bank.olmo_base", "E4_OLMO_7B_BASE_TO_SFT:base"),
    ("main.bank.olmo_sft", "E4_OLMO_7B_BASE_TO_SFT:sft"),
    ("main.bank.tulu_base", "E4_TULU_8B_BASE_TO_SFT:base"),
    ("main.bank.tulu_sft", "E4_TULU_8B_BASE_TO_SFT:sft"),
)


_PROTECTED_SCIENTIFIC_OUTCOME_JOBS = frozenset(
    {
        "d1a.run",
    }
)
_PROGRESS_PREFIX = "MC_PROGRESS "


class JobState(StrEnum):
    COMPLETE = "COMPLETE"
    READY = "READY"
    RUNNING = "RUNNING"
    FAILED = "FAILED"
    BLOCKED_BY_PARENT = "BLOCKED_BY_PARENT"
    NOT_READY = "NOT_READY"
    SKIPPED_ALREADY_COMPLETE = "SKIPPED_ALREADY_COMPLETE"


@dataclass(frozen=True, slots=True)
class ProgressSpec:
    kind: Literal["units", "bytes"]
    paths: tuple[Path, ...]
    total: int
    suffix: str | None = None

    def completed(self) -> int:
        if self.kind == "bytes":
            return sum(path.stat().st_size for path in self.paths if path.is_file())
        count = 0
        for path in self.paths:
            if path.is_file():
                count += self.suffix is None or path.name.endswith(self.suffix)
            elif path.is_dir():
                count += sum(
                    child.is_file()
                    and not child.name.startswith(".")
                    and (self.suffix is None or child.name.endswith(self.suffix))
                    for child in path.iterdir()
                )
        return count


@dataclass(frozen=True, slots=True)
class LiveProgress:
    phase: str
    completed: int
    total: int
    unit: str
    phase_index: int
    phase_total: int
    elapsed: float
    eta: float | None


@dataclass(frozen=True, slots=True)
class JobSpec:
    name: str
    deps: tuple[str, ...]
    outputs: tuple[Path, ...]
    resource: Resource
    command: tuple[str, ...]
    exclusive_gpu: bool = False
    progress: ProgressSpec | None = None


@dataclass(frozen=True, slots=True)
class RunResult:
    states: dict[str, str]


@dataclass(slots=True)
class _RunningJob:
    spec: JobSpec
    process: subprocess.Popen[bytes]
    device: str | None
    started: float
    initial_progress: int
    initial_outputs: tuple[tuple[int, int, int, int] | None, ...]
    log_stream: BinaryIO | None
    log_path: Path | None


class ResourcePool:
    """Small in-memory CPU/GPU slot counter; no persistent scheduler state."""

    def __init__(self, *, cpu_workers: int, devices: tuple[str, ...], gpu_slots: int) -> None:
        if cpu_workers < 1 or gpu_slots < 1:
            raise ValueError("resource limits must be positive")
        self.cpu_workers = cpu_workers
        self.devices = devices
        self.gpu_slots = gpu_slots
        self._cpu_active = 0
        self._gpu_active = {device: 0 for device in devices}
        self._gpu_exclusive = {device: False for device in devices}

    def acquire(self, resource: Resource, *, exclusive: bool) -> str | None:
        if resource != "gpu":
            if self._cpu_active >= self.cpu_workers:
                return None
            self._cpu_active += 1
            return "cpu"
        eligible = [
            device
            for device in self.devices
            if not self._gpu_exclusive[device]
            and (
                self._gpu_active[device] == 0
                if exclusive
                else self._gpu_active[device] < self.gpu_slots
            )
        ]
        if not eligible:
            return None
        device = min(eligible, key=lambda item: (self._gpu_active[item], item))
        self._gpu_active[device] += 1
        self._gpu_exclusive[device] = exclusive
        return device

    def release(self, resource: Resource, device: str | None, *, exclusive: bool) -> None:
        if resource != "gpu":
            self._cpu_active -= 1
            return
        if device is None or device not in self._gpu_active:
            raise ValueError("invalid GPU release")
        self._gpu_active[device] -= 1
        if exclusive:
            self._gpu_exclusive[device] = False


def format_progress(
    spec: JobSpec,
    *,
    completed: int | None,
    initial_completed: int,
    elapsed: float,
    device: str | None,
    live: LiveProgress | None = None,
) -> str:
    resource = device or spec.resource
    if live is not None:
        fraction = min(1.0, live.completed / live.total) if live.total else 1.0
        filled = round(20 * fraction)
        line = (
            f"{spec.name} [{'#' * filled}{'.' * (20 - filled)}] "
            f"{live.completed}/{live.total} {live.unit} {100.0 * fraction:.1f}% "
            f"phase {live.phase_index}/{live.phase_total} {live.phase} "
            f"elapsed={live.elapsed:.0f}s"
        )
        if live.eta is not None:
            line += f" eta={live.eta:.0f}s"
        return f"{line} [{resource}]"
    if spec.progress is None or completed is None:
        return f"{spec.name} RUNNING elapsed={elapsed:.0f}s [{resource}]"
    total = spec.progress.total
    fraction = min(1.0, completed / total) if total else 1.0
    filled = round(20 * fraction)
    line = (
        f"{spec.name} [{'#' * filled}{'.' * (20 - filled)}] "
        f"{completed}/{total} elapsed={elapsed:.0f}s"
    )
    new_units = completed - initial_completed
    if new_units > 0 and completed < total and elapsed > 0:
        eta = (total - completed) / (new_units / elapsed)
        line += f" eta={eta:.0f}s"
    return f"{line} [{resource}]"


def format_dag_progress(completed: int, total: int) -> str:
    fraction = min(1.0, completed / total) if total else 1.0
    filled = round(20 * fraction)
    return (
        f"DAG [{'#' * filled}{'.' * (20 - filled)}] "
        f"{completed}/{total} jobs {100.0 * fraction:.1f}%"
    )


def emit_progress(
    phase: str,
    completed: int,
    total: int,
    *,
    unit: str,
    phase_index: int = 1,
    phase_total: int = 1,
    elapsed: float = 0.0,
    eta: float | None = None,
) -> None:
    """Emit one resumable worker-progress record into the existing job log."""

    if not phase or not unit or total < 0 or completed < 0 or completed > total:
        raise ValueError("invalid worker progress record")
    if phase_total < 1 or phase_index < 1 or phase_index > phase_total:
        raise ValueError("invalid worker progress phase")
    payload = {
        "phase": phase,
        "completed": completed,
        "total": total,
        "unit": unit,
        "phase_index": phase_index,
        "phase_total": phase_total,
        "elapsed": elapsed,
        "eta": eta,
    }
    print(_PROGRESS_PREFIX + json.dumps(payload, separators=(",", ":")), flush=True)


def latest_progress_event(path: Path | None) -> LiveProgress | None:
    """Return the most recent valid progress record from a worker log."""

    if path is None:
        return None
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - 65_536))
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if not line.startswith(_PROGRESS_PREFIX):
            continue
        try:
            value = json.loads(line[len(_PROGRESS_PREFIX) :])
            event = LiveProgress(
                phase=str(value["phase"]),
                completed=int(value["completed"]),
                total=int(value["total"]),
                unit=str(value["unit"]),
                phase_index=int(value["phase_index"]),
                phase_total=int(value["phase_total"]),
                elapsed=float(value["elapsed"]),
                eta=None if value.get("eta") is None else float(value["eta"]),
            )
            if (
                not event.phase
                or not event.unit
                or event.total < 0
                or not 0 <= event.completed <= event.total
                or not 1 <= event.phase_index <= event.phase_total
            ):
                continue
            return event
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue
    return None


def _readable_output(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        if path.suffix == ".parquet":
            if pq.read_metadata(path).num_rows == 0:
                return False
        elif path.suffix == ".json":
            if not json.loads(path.read_text(encoding="utf-8")):
                return False
        elif path.suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as stream:
                if next(csv.DictReader(stream), None) is None:
                    return False
        elif path.suffix in {".md", ".txt"}:
            path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, ValueError):
        return False
    return True


def _complete(spec: JobSpec) -> bool:
    if spec.name == "d1a.run" or spec.name.startswith("main.bank."):
        # These producers resume from their own caches and validate their
        # inputs on every invocation, so readable files never skip them.
        return False
    if spec.name in _PROTECTED_SCIENTIFIC_OUTCOME_JOBS:
        # Never open an outcome merely to classify a cache hit.
        return False
    if not spec.outputs or not all(_readable_output(path) for path in spec.outputs):
        return False
    return True


def _output_snapshot(path: Path) -> tuple[int, int, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)


def _producer_completed(
    spec: JobSpec, initial_outputs: tuple[tuple[int, int, int, int] | None, ...]
) -> bool:
    """Validate outputs only after this invocation's producer returned success."""

    if spec.name.startswith("main.bank."):
        # These producers revalidate their inputs on every invocation. A
        # successful no-op rerun is therefore valid and must not be rejected
        # merely for unchanged bytes.
        return bool(spec.outputs) and all(_readable_output(path) for path in spec.outputs)

    return (
        bool(spec.outputs)
        and len(initial_outputs) == len(spec.outputs)
        and all(_readable_output(path) for path in spec.outputs)
        and all(
            _output_snapshot(path) != initial
            for path, initial in zip(spec.outputs, initial_outputs, strict=True)
        )
    )


def _validate_jobs(jobs: Sequence[JobSpec]) -> dict[str, JobSpec]:
    catalog = {job.name: job for job in jobs}
    if len(catalog) != len(jobs):
        raise ValueError("job names must be unique")
    for job in jobs:
        unknown = set(job.deps) - set(catalog)
        if unknown:
            raise ValueError(f"{job.name} has unknown dependencies: {sorted(unknown)}")
    return catalog


def derive_job_states(jobs: Sequence[JobSpec]) -> dict[str, str]:
    catalog = _validate_jobs(jobs)
    readable = {name for name, spec in catalog.items() if _complete(spec)}
    complete: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name, spec in catalog.items():
            if name in complete or name not in readable or not set(spec.deps) <= complete:
                continue
            newest_parent = max(
                (
                    output.stat().st_mtime_ns
                    for dependency in spec.deps
                    for output in catalog[dependency].outputs
                ),
                default=0,
            )
            oldest_output = min(output.stat().st_mtime_ns for output in spec.outputs)
            if oldest_output <= newest_parent and spec.deps:
                continue
            complete.add(name)
            changed = True
    return {
        name: (
            JobState.SKIPPED_ALREADY_COMPLETE.value
            if name in complete
            else JobState.READY.value
            if set(spec.deps) <= complete
            else JobState.NOT_READY.value
        )
        for name, spec in catalog.items()
    }


def _worker_command(spec: JobSpec, device: str | None) -> list[str]:
    command = list(spec.command)
    if device and "_worker" in command:
        command.extend(("--device", device))
    return command


def _worker_environment(device: str | None) -> dict[str, str]:
    environment = os.environ.copy()
    if device and device.startswith("cuda:"):
        indices = [token.split(":", 1)[1] for token in device.split(",")]
        # cuda:N counts the GPUs this process sees: map it through an inherited mask.
        inherited = [
            token.strip()
            for token in environment.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if token.strip()
        ]
        if inherited:
            if any(int(index) >= len(inherited) for index in indices):
                raise ValueError(f"{device} is outside CUDA_VISIBLE_DEVICES={','.join(inherited)}")
            indices = [inherited[int(index)] for index in indices]
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(indices)
    return environment


def run_jobs(
    jobs: Sequence[JobSpec],
    *,
    cpu_workers: int,
    devices: tuple[str, ...],
    max_gpu_jobs_per_device: int,
    log_dir: Path | None = None,
) -> RunResult:
    """Run one fixed requested job set and keep all transient state in memory."""

    catalog = _validate_jobs(jobs)
    pool = ResourcePool(cpu_workers=cpu_workers, devices=devices, gpu_slots=max_gpu_jobs_per_device)
    initial = derive_job_states(jobs)
    states = dict(initial)
    complete = {
        name for name, state in initial.items() if state == JobState.SKIPPED_ALREADY_COMPLETE
    }
    pending = set(catalog) - complete
    running: dict[str, _RunningJob] = {}
    failed_or_unready: set[str] = set()
    last_refresh = time.monotonic()
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)

    try:
        while pending or running:
            launched = False
            for name in tuple(job.name for job in jobs if job.name in pending):
                spec = catalog[name]
                if any(dep in failed_or_unready for dep in spec.deps):
                    states[name] = JobState.BLOCKED_BY_PARENT.value
                    failed_or_unready.add(name)
                    pending.remove(name)
                    continue
                if not set(spec.deps) <= complete:
                    continue
                device = pool.acquire(spec.resource, exclusive=spec.exclusive_gpu)
                if device is None:
                    continue
                initial_outputs = tuple(_output_snapshot(path) for path in spec.outputs)
                log_path = None if log_dir is None else log_dir / f"{spec.name}.log"
                log_stream = None if log_path is None else log_path.open("wb")
                process = subprocess.Popen(
                    _worker_command(spec, None if device == "cpu" else device),
                    env=_worker_environment(None if device == "cpu" else device),
                    stdout=log_stream,
                    stderr=subprocess.STDOUT if log_stream is not None else None,
                )
                running[name] = _RunningJob(
                    spec,
                    process,
                    None if device == "cpu" else device,
                    time.monotonic(),
                    spec.progress.completed() if spec.progress else 0,
                    initial_outputs,
                    log_stream,
                    log_path,
                )
                states[name] = JobState.RUNNING.value
                pending.remove(name)
                launched = True
                print(f"START {name}" + (f" [{device}]" if device != "cpu" else ""))

            finished = [name for name, item in running.items() if item.process.poll() is not None]
            for name in finished:
                item = running.pop(name)
                pool.release(item.spec.resource, item.device, exclusive=item.spec.exclusive_gpu)
                returncode = cast(int, item.process.returncode)
                if item.log_stream is not None:
                    item.log_stream.close()
                if returncode == 0 and _producer_completed(item.spec, item.initial_outputs):
                    states[name] = JobState.COMPLETE.value
                    complete.add(name)
                    print(f"DONE {name}")
                elif returncode == 2:
                    states[name] = JobState.NOT_READY.value
                    failed_or_unready.add(name)
                    print(f"NOT_READY {name}")
                else:
                    states[name] = JobState.FAILED.value
                    failed_or_unready.add(name)
                    print(f"FAILED {name} exit={returncode}")
            if not launched and not finished:
                if not running:
                    for name in pending:
                        states[name] = JobState.NOT_READY.value
                    break
                time.sleep(0.02)
            now = time.monotonic()
            if sys.stdout.isatty() and running and now - last_refresh >= 1.0:
                lines = [format_dag_progress(len(complete), len(catalog))]
                lines.extend(
                    format_progress(
                        item.spec,
                        completed=item.spec.progress.completed() if item.spec.progress else None,
                        initial_completed=item.initial_progress,
                        elapsed=now - item.started,
                        device=item.device,
                        live=latest_progress_event(item.log_path),
                    )
                    for item in running.values()
                )
                print("\r" + " | ".join(lines), end="", flush=True)
                last_refresh = now
    except BaseException:
        for item in running.values():
            item.process.terminate()
        for item in running.values():
            item.process.wait()
            if item.log_stream is not None:
                item.log_stream.close()
        raise
    return RunResult({name: states[name] for name in catalog})


def write_parquet_atomic(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    try:
        pq.write_table(table, temporary_name)
        os.replace(temporary_name, path)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def campaign_catalog(
    root: Path, *, entrypoint: Path, prewarm_endpoints: bool = False
) -> tuple[JobSpec, ...]:
    """Return the fixed current campaign jobs; this is intentionally not extensible."""

    def command(name: str) -> tuple[str, ...]:
        return (os.fspath(Path(sys.executable)), os.fspath(entrypoint), "_worker", name)

    def job(
        name: str,
        deps: tuple[str, ...],
        outputs: tuple[str, ...],
        resource: Resource,
        *,
        exclusive_gpu: bool = False,
    ) -> JobSpec:
        return JobSpec(
            name,
            deps,
            tuple(root / output for output in outputs),
            resource,
            command(name),
            exclusive_gpu,
        )

    bank_jobs = tuple(
        job(
            name,
            (),
            tuple(
                f".cache/e4/profiles/{endpoint_id.replace(':', '__')}__{lens}.npz"
                for lens in ("general", "instruction")
            ),
            "gpu",
            exclusive_gpu=False,
        )
        for name, endpoint_id in _ACTIVE_ENDPOINT_PREWARM_JOBS
    ) if prewarm_endpoints else ()
    suffix = (
        job("d1a.run", (), ("results/sec6_crossarch/effect_bank_audit/raw.parquet",), "gpu"),
    )
    return (*bank_jobs, *suffix)


def prewarm_endpoint_id(job_name: str) -> str:
    try:
        return dict(_ACTIVE_ENDPOINT_PREWARM_JOBS)[job_name]
    except KeyError as error:
        raise ValueError(f"unknown endpoint prewarm job: {job_name}") from error


def jobs_for_branch(
    jobs: Sequence[JobSpec], branch: str, *, prepare_only: bool
) -> tuple[JobSpec, ...]:
    """Select one named branch and any catalog dependencies it actually has."""

    if branch not in {"main", "d1a"}:
        raise ValueError(f"unknown campaign branch: {branch}")
    catalog = _validate_jobs(jobs)
    selected = {
        name
        for name in catalog
        if name.startswith(f"{branch}.") and (not prepare_only or name.endswith(".prepare"))
    }
    stack = list(selected)
    while stack:
        for dependency in catalog[stack.pop()].deps:
            if dependency not in selected:
                selected.add(dependency)
                stack.append(dependency)
    return tuple(job for job in jobs if job.name in selected)
