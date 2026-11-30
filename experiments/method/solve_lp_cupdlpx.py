#!/usr/bin/env python3
"""cuPDLPx LP worker: proposes a primal/dual for one LP round of the coupling fit.

The proposal is not a certificate; the certified runner checks it over the full
source-target universe. ``RemoteCUPDLPx`` writes one round to disk and runs this
file as a local child process on the GPU. Worker dependencies: NumPy, SciPy,
cuPDLPx. All optimizer arrays use the original mass and objective units, without
epsilon.
"""
import argparse
import fcntl
import json
import re
import resource
import sys
import subprocess
import tempfile
import time
import os
import threading
from pathlib import Path

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False))
    temporary.replace(path)


def validate(data):
    caps, r, c, benefit, x, y = (data[k] for k in ("capacities", "rows", "columns", "benefit", "flow", "dual"))
    n = int(data["n"])
    if (caps.ndim != 1 or r.ndim != 1 or c.shape != r.shape or benefit.shape != r.shape
        or x.shape != r.shape or y.shape != caps.shape or not 0 <= n <= len(caps)
        or any(not np.isfinite(z).all() for z in (caps, benefit, x, y))
        or np.any(caps < 0) or np.any(x < 0) or np.any(y < 0)
        or any(not np.issubdtype(z.dtype, np.integer) for z in (r,c))
        or np.any(r < 0) or np.any(r >= n) or np.any(c < 0) or np.any(c >= len(caps)-n)):
        raise ValueError("INVALID_PHYSICAL_LP_FIXTURE")
    if 2*len(r) > np.iinfo(np.int32).max or len(caps) > np.iinfo(np.int32).max:
        raise ValueError("CUPDLPX_EXECUTION_INDEX_LIMIT_NOT_A_SCIENTIFIC_EXCLUSION")


def incidence(data):
    from scipy.sparse import csc_matrix
    validate(data)
    r, c, n = data["rows"], data["columns"], int(data["n"])
    index = np.empty(2*len(r), dtype=np.int32)
    index[0::2], index[1::2] = r, n+c
    pointers = np.arange(len(r)+1, dtype=np.int32)*2
    return csc_matrix((np.ones(2*len(r)), index, pointers),
                      shape=(len(data["capacities"]), len(r))).tocsr()



def repair_primal(x, data):
    """Make a first-order primal EXACTLY capacity-feasible.

    cuPDLPx is a PDHG method: it converges to within a tolerance, so its primal
    violates the row/column capacities slightly (measured 2.1e-09 at tol=1e-8,
    2.1e-11 at tol=1e-10). Certification checks feasibility itself in exact
    dyadic integer arithmetic and raises FINAL_SAVED_PRIMAL_INFEASIBLE on ANY
    excess, so an unrepaired cuPDLPx round would always be rejected.

    Scaling the flows on each violating row and column down by capacity/mass is
    sound: the result is still a feasible primal, and a feasible primal is
    always a valid lower bound. It can only LOWER the bound, never raise it, so
    it cannot manufacture an acceptance. The cost is exactly that lost bound --
    measured 3.4e-09 at tol=1e-10, about 3% of the 1e-7 budget, against 6.3e-08
    (63%) at tol=1e-8, which is why the default tolerance is tightened.

    Returns the repaired primal and a diagnostic. Raises rather than return an
    infeasible primal.
    """
    n = int(data["n"])
    cap = np.asarray(data["capacities"], dtype=np.float64)
    r, c = np.asarray(data["rows"]), np.asarray(data["columns"])
    m = len(cap) - n
    before_obj = float(np.asarray(data["benefit"]) @ x)

    def excess(f):
        rs = np.bincount(r, weights=f, minlength=n)
        cs = np.bincount(c, weights=f, minlength=m)
        return (max(float(np.max(rs - cap[:n], initial=0.0)),
                    float(np.max(cs - cap[n:], initial=0.0))), rs, cs)

    f = np.array(x, dtype=np.float64, copy=True)
    np.maximum(f, 0.0, out=f)            # PDHG can emit tiny negatives
    start, passes = time.monotonic(), 0
    v0 = excess(f)[0]
    for passes in range(1, 41):
        v, rs, cs = excess(f)
        if v <= 0.0:
            break
        sr = np.minimum(1.0, np.divide(cap[:n], rs, out=np.ones(n), where=rs > 0))
        sc = np.minimum(1.0, np.divide(cap[n:], cs, out=np.ones(m), where=cs > 0))
        f *= np.minimum(sr[r], sc[c])
    # guard the dyadic rounding the integer gate applies
    f *= (1.0 - 1e-15)
    v, _, _ = excess(f)
    if v > 0.0:
        raise ValueError("CUPDLPX_PRIMAL_REPAIR_FAILED: residual excess %.3e" % v)
    after_obj = float(np.asarray(data["benefit"]) @ f)
    return f, dict(primal_repair_applied=True,
                   primal_excess_before=v0,
                   primal_excess_after=v,
                   primal_repair_passes=passes,
                   primal_repair_seconds=time.monotonic() - start,
                   working_objective_before_repair=before_obj,
                   working_objective_after_repair=after_obj,
                   bound_conceded_by_repair=before_obj - after_obj)


def solve(data, seconds, tolerance):
    validate(data)
    if not all(np.isfinite(x) and x > 0 for x in (seconds,tolerance)):
        raise ValueError("INVALID_LP_EXECUTION_OPTIONS")
    if not len(data["rows"]):
        # Empty execution graph is not an empty scientific universe. The caller
        # must still perform complete separation and its independent LP gate.
        return data["flow"].copy(), np.zeros_like(data["dual"]), dict(
            working_solver_status="EMPTY_WORKING_GRAPH", iterations=0,
            optimizer_seconds=0.0, matrix_and_model_seconds=0.0,
            working_objective=0.0, working_gap=0.0, original_units=True,
            epsilon_used=False, presolve=False,
            restart_semantics="PRIMAL_DUAL_WARM_RESTART_NOT_INTERNAL_STATE_RESTORE",
            peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            sampled_peak_gpu_process_bytes=None, gpu_memory_sampling_seconds=.5)
    from cupdlpx import Model
    tick = time.monotonic()
    matrix = incidence(data)
    model = Model(objective_vector=-data["benefit"], constraint_matrix=matrix,
                  constraint_lower_bound=np.full(len(data["capacities"]), -np.inf),
                  constraint_upper_bound=data["capacities"],
                  variable_lower_bound=np.zeros(len(data["rows"])))
    model.setParams(Presolve=False, TimeLimit=seconds, FeasibilityTol=tolerance,
                    OptimalityTol=tolerance, OutputFlag=False)
    # Standard minimization upper-bound multipliers are nonpositive.
    model.setWarmStart(primal=data["flow"], dual=-data["dual"])
    preparation = time.monotonic()-tick
    tick = time.monotonic()
    stop = threading.Event()
    samples = []
    def sample_memory():
        while not stop.is_set():
            try:
                text = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits"], text=True, timeout=5)
                for line in text.splitlines():
                    pid, used = line.split(",")
                    if int(pid.strip()) == os.getpid():
                        samples.append(int(used.strip())*1024**2)
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
            stop.wait(.5)
    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    try:
        model.optimize()
    finally:
        stop.set()
        monitor.join(timeout=6)
    duration = time.monotonic()-tick
    if model.X is None or model.Pi is None:
        raise ValueError("CUPDLPX_NATIVE_ITERATE_UNAVAILABLE: "+str(model.StatusName))
    x, raw_pi = np.asarray(model.X), np.asarray(model.Pi)
    if x.shape != data["flow"].shape or raw_pi.shape != data["dual"].shape or not (
        np.isfinite(x).all() and np.isfinite(raw_pi).all()):
        raise ValueError("INVALID_NATIVE_LP_ITERATE")
    diagnostic = dict(working_solver_status=model.StatusName, iterations=int(model.IterCount),
        optimizer_seconds=duration, matrix_and_model_seconds=preparation,
        working_objective=float(model.ObjVal), working_gap=float(model.Gap),
        original_units=True, epsilon_used=False, presolve=False,
        restart_semantics="PRIMAL_DUAL_WARM_RESTART_NOT_INTERNAL_STATE_RESTORE",
        peak_host_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    diagnostic.update(sampled_peak_gpu_process_bytes=max(samples) if samples else None,
                      gpu_memory_sampling_seconds=.5)
    x, repair_info = repair_primal(x, data)
    diagnostic.update(repair_info)
    return x, np.maximum(-raw_pi, 0), diagnostic


def worker(fixture, config, output):
    if output.exists():
        raise ValueError("FRESH_LP_WORKER_OUTPUT_REQUIRED")
    request = json.loads(config.read_text())
    with np.load(fixture, allow_pickle=False) as z:
        data = dict(z)
    validate(data)
    output.mkdir(parents=True)
    x, y, diagnostic = solve(data, request["time_limit_seconds"], request["working_tolerance"])
    np.savez(output/"proposal.npz", flow=x, dual=y)
    atomic_json(output/"result.json", dict(role="UNREGULARIZED_LP_PROPOSAL_NOT_GLOBAL_CERTIFICATE",
        request=request, diagnostic=diagnostic))


class RemoteCUPDLPx:
    def __init__(self, args, output):
        self.args, self.output = args, Path(output)
        self.records = []

    def __call__(self, capacities, rows, columns, benefit, n, flow, dual):
        data = dict(capacities=capacities, rows=rows, columns=columns, benefit=benefit,
                    n=n, flow=flow, dual=dual)
        validate(data)
        nonce = f"{len(self.records):04d}-{time.time_ns()}"
        local = self.output/("lp-round-"+nonce)
        local.mkdir()
        fixture, config = local/"working_lp.npz", local/"config.json"
        np.savez(fixture, **data)
        request = dict(time_limit_seconds=self.args.cupdlpx_time_limit,
                       working_tolerance=self.args.cupdlpx_working_tolerance)
        atomic_json(config, request)
        tick = time.monotonic()
        # Run the worker (this file) as a local child process on the GPU.
        response_dir = local/"response"
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--fixture", str(fixture),
                   "--config", str(config),
                   "--output", str(response_dir)]
        env = dict(os.environ)
        gpu = int(getattr(self.args, "local_gpu_index", 0) or 0)
        inherited = env.get("CUDA_VISIBLE_DEVICES", "").strip()
        if inherited:
            # The parent already mapped a physical GPU into this process's
            # logical CUDA numbering; keep that mask and resolve the logical
            # index through it instead of overwriting it.
            visible = [token.strip() for token in inherited.split(",") if token.strip()]
            if gpu < 0 or gpu >= len(visible):
                raise ValueError("LOCAL_CUPDLPX_LOGICAL_GPU_OUTSIDE_INHERITED_MASK")
            physical_gpu = visible[gpu]
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            physical_gpu = str(gpu)
        # cupdlpx needs more than the CUDA runtime (libcudart and libcublas),
        # so every bundled nvidia lib directory goes on LD_LIBRARY_PATH.
        # The site directory is taken from sys.prefix first: resolving the
        # .venv/bin/python symlink can lead outside the virtualenv, where
        # no nvidia wheels are installed.
        candidates = [Path(sys.prefix), Path(sys.executable).resolve().parent.parent]
        libs = []
        for base in candidates:
            site = base / f"lib/python3.{sys.version_info.minor}/site-packages/nvidia"
            if site.is_dir():
                libs = sorted({str(q.parent) for q in site.glob("*/lib/*.so*")})
                if libs:
                    break
        if not libs:
            raise RuntimeError(
                "CUPDLPX_NVIDIA_RUNTIME_NOT_FOUND: no bundled nvidia lib directory "
                f"under any of {[str(c) for c in candidates]}; refusing to launch a "
                "cuPDLPx worker that would fail on libcudart.so.12")
        env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
        # Hold a per-GPU lock file while the worker runs, so that cells sharing
        # a GPU never run cuPDLPx (which can hold tens of GB) at the same time.
        lock_gpu = re.sub(r"[^A-Za-z0-9._-]", "_", physical_gpu)
        with open(Path(tempfile.gettempdir()) / f"cupdlpx-gpu-{lock_gpu}.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            subprocess.run(command, check=True, env=env)
        remote = f"local:gpu{gpu}"
        response = local/"response"
        evidence = json.loads((response/"result.json").read_text())
        if evidence["request"] != request:
            raise ValueError("LP_RESPONSE_REQUEST_MISMATCH")
        with np.load(response/"proposal.npz", allow_pickle=False) as z:
            x, y = z["flow"].copy(), z["dual"].copy()
        if x.shape != flow.shape or y.shape != dual.shape or not all(np.isfinite(z).all() for z in (x,y)):
            raise ValueError("INVALID_LP_RESPONSE_ARRAYS")
        evidence.update(end_to_end_seconds=time.monotonic()-tick, remote_directory=remote)
        self.records.append(evidence)
        return x, y, evidence["diagnostic"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    worker(a.fixture, a.config, a.output)
