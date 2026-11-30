#!/usr/bin/env python3
"""Job runner for the effect-bank jobs (role-item banks per endpoint and lens; the image-model bank)."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from functional_correspondence.runner import (  # noqa: E402
    JobSpec,
    JobState,
    campaign_catalog,
    derive_job_states,
    jobs_for_branch,
    prewarm_endpoint_id,
    run_jobs,
)


def _d1a_readiness() -> int:
    from functional_correspondence.experiments.image_models import d1a_local_readiness

    return d1a_local_readiness(_ROOT)


def _worker(job_name: str, device: str | None) -> int:
    del device  # CUDA visibility is assigned by the parent process.
    if job_name.startswith("main.bank."):
        from functional_correspondence.effect_banks_runtime import prewarm_endpoint_lens_banks

        return prewarm_endpoint_lens_banks(_ROOT, prewarm_endpoint_id(job_name))
    if job_name == "d1a.run":
        readiness_code = _d1a_readiness()
        if readiness_code != 0:
            return readiness_code
        from functional_correspondence.experiments.image_models import run_d1a_job

        return run_d1a_job(_ROOT)
    print(f"{job_name}: PENDING_EXPERIMENT_WORKER_WIRING")
    return 2


def _resource_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--devices", default="cuda:0")
    parser.add_argument("--max-gpu-jobs-per-device", type=int, default=4)
    parser.add_argument("--cpu-workers", type=int, default=8)
    parser.add_argument("--overload-config", type=Path)


def _apply_overload_config(arguments: argparse.Namespace) -> bool:
    path = arguments.overload_config
    if path is None:
        os.environ["MC_ITEM_BATCH_SIZE"] = "1"
        os.environ["MC_ITEM_BATCH_AUTHORIZED"] = "0"
        return False
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError("overload config is unreadable") from error
    required_keys = {
        "devices",
        "max_gpu_jobs_per_device",
        "cpu_workers",
        "item_batch_size",
        "prewarm_endpoints",
    }
    optional_keys = {"model_dtype", "attention_backend"}
    if (
        not isinstance(document, dict)
        or not required_keys.issubset(document)
        or not set(document).issubset(required_keys | optional_keys)
    ):
        raise ValueError("overload config must contain only the fixed operational keys")
    devices = document["devices"]
    if not isinstance(devices, list) or any(not isinstance(item, str) for item in devices):
        raise ValueError("overload devices must be a list of cuda:N tokens")
    parsed_devices = _parse_devices(",".join(devices))
    gpu_slots = document["max_gpu_jobs_per_device"]
    cpu_workers = document["cpu_workers"]
    item_batch_size = document["item_batch_size"]
    prewarm = document["prewarm_endpoints"]
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in (gpu_slots, cpu_workers, item_batch_size)
    ) or not isinstance(prewarm, bool):
        raise ValueError("overload resource and item batch values are invalid")
    if item_batch_size > 1 and not prewarm:
        raise ValueError("item batching requires endpoint prewarm parity")
    arguments.devices = ",".join(parsed_devices)
    arguments.max_gpu_jobs_per_device = gpu_slots
    arguments.cpu_workers = cpu_workers
    os.environ["MC_ITEM_BATCH_SIZE"] = str(item_batch_size)
    os.environ["MC_ITEM_BATCH_AUTHORIZED"] = "1" if item_batch_size > 1 else "0"
    if "model_dtype" in document:
        model_dtype = document["model_dtype"]
        if model_dtype not in {"bfloat16", "float32"}:
            raise ValueError("overload model dtype is invalid")
        os.environ["MC_MODEL_DTYPE"] = model_dtype
    if "attention_backend" in document:
        attention_backend = document["attention_backend"]
        if attention_backend not in {"sdpa", "eager"}:
            raise ValueError("overload attention backend is invalid")
        os.environ["MC_ATTENTION_BACKEND"] = attention_backend
    return prewarm


def _parse_devices(value: str) -> tuple[str, ...]:
    devices = tuple(device.strip() for device in value.split(",") if device.strip())
    if len(set(devices)) != len(devices) or any(
        re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device) is None for device in devices
    ):
        raise ValueError("devices must be unique canonical cuda:N tokens")
    return devices


def _run_selected(jobs: tuple[JobSpec, ...], arguments: argparse.Namespace) -> int:
    devices = _parse_devices(arguments.devices)
    log_dir = _ROOT / "results" / "run_logs"
    result = run_jobs(
        jobs,
        cpu_workers=arguments.cpu_workers,
        devices=devices,
        max_gpu_jobs_per_device=arguments.max_gpu_jobs_per_device,
        log_dir=log_dir,
    )
    for name, state in result.states.items():
        print(f"{name}: {state}")
    if JobState.FAILED.value in result.states.values():
        return 1
    if any(
        state in {JobState.NOT_READY.value, JobState.BLOCKED_BY_PARENT.value}
        for state in result.states.values()
    ):
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments_list = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status")
    all_parser = subparsers.add_parser("all")
    _resource_arguments(all_parser)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("branch", choices=("main", "d1a"))
    _resource_arguments(run_parser)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("branch", choices=("main", "d1a"))
    _resource_arguments(prepare_parser)
    worker_parser = subparsers.add_parser("_worker", help=argparse.SUPPRESS)
    worker_parser.add_argument("job_name")
    worker_parser.add_argument("--device")
    arguments = parser.parse_args(arguments_list)

    prewarm_endpoints = (
        _apply_overload_config(arguments)
        if arguments.command in {"all", "run", "prepare"}
        else False
    )
    jobs = campaign_catalog(
        _ROOT,
        entrypoint=Path(__file__).resolve(),
        prewarm_endpoints=prewarm_endpoints,
    )
    if arguments.command == "status":
        for name, state in derive_job_states(jobs).items():
            print(f"{name}: {state}")
        return 0
    if arguments.command == "_worker":
        return _worker(arguments.job_name, arguments.device)
    if arguments.command == "all":
        return _run_selected(jobs, arguments)
    selected = jobs_for_branch(
        jobs,
        arguments.branch,
        prepare_only=arguments.command == "prepare",
    )
    if not selected:
        print(f"{arguments.branch}: NO_PREPARATION_JOB")
        return 0
    return _run_selected(selected, arguments)


if __name__ == "__main__":
    raise SystemExit(main())
