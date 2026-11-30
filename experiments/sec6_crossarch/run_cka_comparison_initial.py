#!/usr/bin/env python3
"""Initial image-model comparison: singleton independent-CKA comparator (ActDiff only).

Modes (run in order; each output is written once):

  --select   D_func only.  Builds the full source x target centered-linear-CKA
             bank for every ActDiff case in both directions, selects the
             independent top-N targets per source and writes
             ``selection.json``.  Never opens D_adj or D_test.
  --fit      Requires the selection.  Opens only the first-order D_adj effect
             bank and fits the simplex/min-L2 coefficients.
  --execute  Requires selection + fit.  Runs the exact simultaneous D_test target
             interventions through the existing image-model runtime, plus a replay of the
             source and Functional interventions.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from functional_correspondence.experiments.image_datasets import D1A_V2_CLASS_IDS  # noqa: E402

OUT = ROOT / "results/sec6_crossarch/cka_comparison_initial"
SELECTION = OUT / "selection.json"
FACTORS = ROOT / "results/sec6_crossarch/amounts_roles/factors.npz"
EFFECT_BANK = ROOT / "artifacts/sec6_crossarch/effects.npz"
HELD_OUT_RESULT_V3 = ROOT / "results/sec6_crossarch/earlier_runs/initial_functional_effects.json"
BANK = OUT / "cka_bank.npz"
FIT = OUT / "d_adj_fit.json"
EXACT = OUT / "held_out_cka_effects.npz"
EXACT_RESULT = OUT / "held_out_cka_execution.json"
TOP_K = 64
ITEM_BATCH = 50
PLAN_KEYS = (
    ("weight", "base_to_derivative"),
    ("weight", "derivative_to_base"),
    ("activation", "base_to_derivative"),
    ("activation", "derivative_to_base"),
)
# case plans at kappa 0.2 (plan_image_cases_top5.py --kappa 0.2; run/sec6_crossarch.sh plan_image_cases_initial)
PLAN_PATHS = {key: OUT / "plans" / f"{key[0]}_{key[1]}.plan.json" for key in PLAN_KEYS}
WEIGHT_STATE = "UNAVAILABLE_NO_REGISTERED_WEIGHTDIFF_CKA_REPRESENTATION"


def d_func_axis() -> tuple[str, ...]:
    """The registered D_func construction: class-major D_mass then D_role."""

    table = pq.read_table(ROOT / "artifacts/sec6_crossarch/item_manifest.parquet", columns=["item_id", "class_id", "split"])
    rows = table.to_pylist()
    axis: list[str] = []
    for class_id in D1A_V2_CLASS_IDS:
        class_rows = [row for row in rows if row["class_id"] == class_id]
        mass = [str(row["item_id"]) for row in class_rows if row["split"] == "D_mass"]
        role = [str(row["item_id"]) for row in class_rows if row["split"] == "D_role"]
        if len(mass) != 4 or len(role) != 24:
            raise ValueError("D1AJ_CKA_INVALID_D_FUNC_AXIS")
        axis.extend(mass)
        axis.extend(role)
    if len(axis) != 1400 or len(set(axis)) != len(axis):
        raise ValueError("D1AJ_CKA_INVALID_D_FUNC_AXIS")
    return tuple(axis)


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def write_once(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"D1A_SINGLETON_CKA_OUTPUT_EXISTS:{path}")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def npz_bytes(payload: Mapping[str, np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **payload)
    return buffer.getvalue()


def sides(direction: str) -> tuple[str, str]:
    return ("base", "derivative") if direction == "base_to_derivative" else ("derivative", "base")


def frozen_cases() -> list[dict]:
    """All 13 cases in registered plan order, from D_func-only plans."""

    cases = []
    for level, direction in PLAN_KEYS:
        plan = json.loads(PLAN_PATHS[(level, direction)].read_text())
        if plan["level"] != level or plan["direction"] != direction or plan["selected_kappa"] != 0.2:
            raise ValueError("D1A_SINGLETON_CKA_PLAN_MISMATCH")
        for case in plan["cases"]:
            cases.append(
                {
                    "case_index": len(cases),
                    "level": level,
                    "direction": direction,
                    "source_atom_id": case["source_atom_id"],
                    "functional_support_atom_ids": list(case["functional_support_atom_ids"]),
                    "outgoing_flow": case["outgoing_flow"],
                    "plan_case_status": case["status"],
                }
            )
    if len(cases) != 13:
        raise ValueError("D1A_SINGLETON_CKA_EXPECTED_13_CASES")
    return cases


# --------------------------------------------------------------------------- select


def _site_groups(atom_ids: Sequence[str]) -> dict[str, list[tuple[int, int]]]:
    from functional_correspondence.experiments.image_models import _parse_d1a_activation_atom

    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for index, atom in enumerate(atom_ids):
        site, channel = _parse_d1a_activation_atom(str(atom))
        grouped[site].append((index, channel))
    return dict(grouped)


class _Capture:
    """fc2 forward-pre-hook capture of full hidden tensors at named sites."""

    def __init__(self, model, site_names):
        from functional_correspondence.experiments.image_models import _d1a_activation_sites

        self.sites = _d1a_activation_sites(model, tuple(site_names))
        self.captured: dict[str, object] = {}
        self.handles = []

    def __enter__(self):
        for name, _site, fc2 in self.sites:
            def hook(_m, inputs, name=name):
                self.captured[name] = inputs[0]
            self.handles.append(fc2.register_forward_pre_hook(hook))
        return self.captured

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()


def _as_ntc(hidden):
    """[B, ..., C] -> [B, T, C] (tokens/spatial flattened in registered order)."""

    return hidden.reshape(hidden.shape[0], -1, hidden.shape[-1])


def _gram_fro(torch, centered):
    """||Zc^T Zc||_F per channel for Zc: [n, T, C] -> [C] (float64 result)."""

    n, t, c = centered.shape
    out = torch.empty(c, dtype=torch.float64, device=centered.device)
    per = max(1, min(int(2.0e8 // (min(n, t) ** 2)), int(2.5e8 // (n * t))))
    for start in range(0, c, per):
        block = centered[:, :, start : start + per].permute(2, 0, 1)  # [c, n, t]
        gram = block.transpose(1, 2) @ block if t <= n else block @ block.transpose(1, 2)
        out[start : start + per] = torch.linalg.norm(gram.flatten(1), dim=1).to(torch.float64)
    return out


def _exact_cka64(source: np.ndarray, target: np.ndarray) -> float | None:
    x = source - source.mean(axis=0, keepdims=True)
    y = target - target.mean(axis=0, keepdims=True)
    xn = float(np.linalg.norm(x.T @ x if x.shape[1] <= x.shape[0] else x @ x.T, ord="fro"))
    yn = float(np.linalg.norm(y.T @ y if y.shape[1] <= y.shape[0] else y @ y.T, ord="fro"))
    if xn == 0.0 or yn == 0.0:
        return None
    return float(np.linalg.norm(x.T @ y, ord="fro") ** 2 / (xn * yn))


def select(args) -> int:
    import timm
    import torch

    from functional_correspondence.experiments.image_models import (
        D1A_ENDPOINTS,
        _d1a_v2_image_tensor,
        _d1a_v2_manifest,
        _load_d1a_endpoint,
    )

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cases = frozen_cases()
    item_ids = d_func_axis()
    with np.load(FACTORS, allow_pickle=False) as factors:
        inventory = {
            side: (
                tuple(str(a) for a in factors[f"{side}_activation_atom_ids"].tolist()),
                np.asarray(factors[f"{side}_activation_amounts"], dtype=np.float64),
                np.asarray(factors[f"{side}_activation_defined"], dtype=np.bool_),
            )
            for side in ("base", "derivative")
        }
    for side, (_ids, amounts, defined) in inventory.items():
        if not np.array_equal(amounts > 0.0, defined):
            raise ValueError("D1A_SINGLETON_CKA_MASS_DEFINED_MISMATCH")
    _manifest, image_root, _c2i = _d1a_v2_manifest(ROOT)
    device = torch.device("cuda")
    t0 = time.time()
    images = {side: _d1a_v2_image_tensor(image_root, item_ids, side) for side in ("base", "derivative")}
    print(f"[select] images loaded {time.time() - t0:.1f}s", flush=True)
    models = {
        side: _load_d1a_endpoint(timm, D1A_ENDPOINTS[side]).to(dtype=torch.float32, device=device).eval()
        for side in ("base", "derivative")
    }

    def site_hidden(side: str, site: str):
        """[n, T, C] float32 on GPU for one site over all D_func images (preallocated)."""

        out = None
        with torch.no_grad(), _Capture(models[side], (site,)) as captured:  # noqa: F821 (called before `del models`)
            for start in range(0, len(item_ids), ITEM_BATCH):
                models[side](images[side][start : start + ITEM_BATCH].to(device))  # noqa: F821
                batch = _as_ntc(captured[site]).detach().float()
                if out is None:
                    out = torch.empty((len(item_ids), *batch.shape[1:]), dtype=torch.float32, device=device)
                out[start : start + batch.shape[0]] = batch
                captured.clear()
                del batch
        return out

    bank: dict[str, np.ndarray] = {"d_func_item_ids": np.asarray(item_ids)}
    selections = []
    for direction in ("base_to_derivative", "derivative_to_base"):
        source_side, target_side = sides(direction)
        dir_cases = [c for c in cases if c["level"] == "activation" and c["direction"] == direction]
        source_ids = [c["source_atom_id"] for c in dir_cases]
        target_ids, target_amounts, _defined = inventory[target_side]
        candidate = target_amounts > 0.0
        # Source features (small): exact float64 copies kept on CPU.
        source_feats64: list[np.ndarray] = []
        for atom in source_ids:
            (site, entries), = _site_groups([atom]).items()
            hidden = site_hidden(source_side, site)
            source_feats64.append(hidden[:, :, entries[0][1]].double().cpu().numpy())
            del hidden
        for atom, feat in zip(source_ids, source_feats64, strict=True):
            if np.all(feat.max(axis=0) == feat.min(axis=0)):
                raise ValueError(f"UNAVAILABLE_CKA_ZERO_VARIANCE_SOURCE:{atom}")
        sx = [torch.as_tensor(f - f.mean(0, keepdims=True), dtype=torch.float32, device=device) for f in source_feats64]
        sx_norm = [float(np.linalg.norm((f - f.mean(0)).T @ (f - f.mean(0)), ord="fro")) for f in source_feats64]
        screen = np.full((len(source_ids), len(target_ids)), np.nan, dtype=np.float64)
        zero_var = np.zeros(len(target_ids), dtype=np.bool_)
        exact_ids: list[list[int]] = [[] for _ in source_ids]
        exact_vals: list[list[float]] = [[] for _ in source_ids]
        kplus1_bound = np.zeros(len(source_ids), dtype=np.float64)  # max over sites of (K+1)-th fp32 score
        groups = _site_groups(target_ids)
        for site_index, (site, entries) in enumerate(sorted(groups.items())):
            ts = time.time()
            hidden = site_hidden(target_side, site)  # [n, T, C_site]
            atom_index = np.asarray([i for i, _ch in entries], dtype=np.int64)
            channel_list = [ch for _i, ch in entries]
            n, t, _call = hidden.shape
            const = np.zeros(len(entries), dtype=np.bool_)
            chunk = max(1, int(1.0e9 // (4 * n * t)))
            for c0 in range(0, len(entries), chunk):
                chans = torch.as_tensor(channel_list[c0 : c0 + chunk], device=device)
                y = hidden.index_select(2, chans)
                cst = (y.amax(0) == y.amin(0)).all(0).cpu().numpy()
                yc = y - y.mean(0, keepdim=True)
                del y
                ynorm = _gram_fro(torch, yc)
                c = yc.shape[2]
                flat = yc.reshape(n, t * c)
                for s, xc in enumerate(sx):
                    cross = (xc.T @ flat).reshape(xc.shape[1], t, c)
                    num = (cross.double() ** 2).sum((0, 1))
                    score = (num / (sx_norm[s] * ynorm)).cpu().numpy()
                    score[cst] = np.nan
                    screen[s, atom_index[c0 : c0 + chunk]] = score
                    del cross
                const[c0 : c0 + chunk] = cst
                del yc, flat
            zero_var[atom_index] = const
            c = len(entries)
            # exact float64 recheck of this site's fp32 top-K per source
            y64_cache: dict[int, np.ndarray] = {}
            for s in range(len(source_ids)):
                local = screen[s, atom_index].copy()
                local[~candidate[atom_index] | const] = -np.inf
                order = np.argsort(-local, kind="stable")
                top = [int(j) for j in order[:TOP_K] if np.isfinite(local[j])]
                if len(order) > TOP_K and np.isfinite(local[order[TOP_K]]):
                    kplus1_bound[s] = max(kplus1_bound[s], float(local[order[TOP_K]]))
                for j in top:
                    if j not in y64_cache:
                        y64_cache[j] = hidden[:, :, channel_list[j]].double().cpu().numpy()
                    exact = _exact_cka64(source_feats64[s], y64_cache[j])
                    if exact is None:
                        raise ValueError("D1A_SINGLETON_CKA_ZERO_VARIANCE_DISAGREEMENT")
                    exact_ids[s].append(int(atom_index[j]))
                    exact_vals[s].append(exact)
            del hidden, y64_cache
            torch.cuda.empty_cache()
            print(f"[select] {direction} site {site_index + 1}/{len(groups)} {site} C={c} T={t} {time.time() - ts:.1f}s", flush=True)
        tag = "b2d" if direction == "base_to_derivative" else "d2b"
        bank[f"{tag}_source_atom_ids"] = np.asarray(source_ids)
        bank[f"{tag}_target_atom_ids"] = np.asarray(target_ids)
        bank[f"{tag}_screen_float32_scores"] = screen
        bank[f"{tag}_target_zero_variance"] = zero_var
        bank[f"{tag}_target_candidate"] = candidate & ~zero_var
        for s, atom in enumerate(source_ids):
            ids = np.asarray(exact_ids[s], dtype=np.int64)
            vals = np.asarray(exact_vals[s], dtype=np.float64)
            bank[f"{tag}_exact64_src{s}_target_index"] = ids
            bank[f"{tag}_exact64_src{s}_score"] = vals
            discrepancy = float(np.max(np.abs(vals - screen[s, ids])))
            case = dir_cases[s]
            n_sel = len(case["functional_support_atom_ids"])
            order = sorted(range(len(ids)), key=lambda k: (-vals[k], target_ids[ids[k]].encode()))
            chosen = order[:n_sel]
            nth = float(vals[chosen[-1]])
            margin = nth - (kplus1_bound[s] + 10.0 * discrepancy)
            certified = margin > 0.0
            # full-universe rank of each Functional target under fp64/fp32 score
            exact_lookup = {int(ids[k]): float(vals[k]) for k in range(len(ids))}
            func_scores = []
            for tid in case["functional_support_atom_ids"]:
                ti = target_ids.index(tid)
                func_scores.append(
                    {
                        "atom_id": tid,
                        "cka_float64": exact_lookup.get(ti),
                        "cka_float32_screen": None if np.isnan(screen[s, ti]) else float(screen[s, ti]),
                        "screen_rank_1based": int(np.sum(np.nan_to_num(screen[s][candidate & ~zero_var], nan=-1) > screen[s, ti]) + 1),
                    }
                )
            selections.append(
                {
                    "case_index": case["case_index"],
                    "level": "activation",
                    "direction": direction,
                    "source_atom_id": atom,
                    "N": n_sel,
                    "state": "SELECTED" if certified else "INVALID_CKA_SCREENING_NOT_CERTIFIED",
                    "cka_support_atom_ids": [target_ids[ids[k]] for k in chosen],
                    "cka_support_scores_float64": [float(vals[k]) for k in chosen],
                    "next_best_after_N": (
                        {"atom_id": target_ids[ids[order[n_sel]]], "cka_float64": float(vals[order[n_sel]])}
                        if len(order) > n_sel
                        else None
                    ),
                    "functional_support_atom_ids": case["functional_support_atom_ids"],
                    "functional_support_cka": func_scores,
                    "overlap_atom_ids": sorted(set(case["functional_support_atom_ids"]) & {target_ids[ids[k]] for k in chosen}),
                    "screening": {
                        "rechecked_candidates": int(len(ids)),
                        "max_abs_float32_minus_float64": discrepancy,
                        "max_site_kplus1_float32_score": float(kplus1_bound[s]),
                        "certificate_margin": margin,
                    },
                    "candidate_universe_size": int(np.count_nonzero(candidate & ~zero_var)),
                    "zero_variance_target_count": int(np.count_nonzero(zero_var & candidate)),
                }
            )
    del models
    torch.cuda.empty_cache()
    for case in cases:
        if case["level"] == "weight":
            selections.append(
                {
                    "case_index": case["case_index"],
                    "level": "weight",
                    "direction": case["direction"],
                    "source_atom_id": case["source_atom_id"],
                    "N": len(case["functional_support_atom_ids"]),
                    "state": WEIGHT_STATE,
                    "cka_support_atom_ids": None,
                    "cka_support_scores_float64": None,
                    "functional_support_atom_ids": case["functional_support_atom_ids"],
                }
            )
    selections.sort(key=lambda row: row["case_index"])
    bank_bytes = npz_bytes(bank)
    write_once(BANK, bank_bytes)
    selection = {
        "schema": "d1a-singleton-cka-selection/v1",
        "d_func": {"image_count": len(item_ids)},
        "cka_bank": {"path": str(BANK.relative_to(ROOT))},
        "top_k_recheck": TOP_K,
        "cases": selections,
    }
    write_once(SELECTION, canonical(selection))
    print(json.dumps({"state": "SELECTED", "path": str(SELECTION)}))
    return 0


# --------------------------------------------------------------------------- fit


def fit(args) -> int:
    from functional_correspondence.experiments.image_audits import fit_simplex_min_norm

    selection = json.loads(SELECTION.read_text())
    rows = []
    with np.load(EFFECT_BANK, allow_pickle=False) as effects:
        arrays = {}
        for side in ("base", "derivative"):
            arrays[side] = (
                {str(a): i for i, a in enumerate(effects[f"{side}_activation_atom_ids"].tolist())},
                effects[f"{side}_activation_adj"],
            )
        for case in selection["cases"]:
            if case["state"] != "SELECTED":
                rows.append({"case_index": case["case_index"], "state": case["state"]})
                continue
            source_side, target_side = sides(case["direction"])
            s_lookup, s_adj = arrays[source_side]
            t_lookup, t_adj = arrays[target_side]
            src = np.asarray(s_adj[s_lookup[case["source_atom_id"]]], dtype=np.float64)
            idx = [t_lookup[a] for a in case["cka_support_atom_ids"]]
            tgt = np.asarray(t_adj[idx], dtype=np.float64)
            result = fit_simplex_min_norm(src, tgt, total_dose=1.0)
            rows.append(
                {
                    "case_index": case["case_index"],
                    "state": "FROZEN_D_ADJ_FIT",
                    "direction": case["direction"],
                    "source_atom_id": case["source_atom_id"],
                    "source_dose": 1.0,
                    "support_atom_ids": case["cka_support_atom_ids"],
                    "coefficients": [float(c) for c in result.coefficients],
                    "coefficient_primary_residual": float(result.primary_residual),
                }
            )
    document = {
        "schema": "d1a-singleton-cka-d-adj-fit/v1",
        "coefficient_fit": "D_adj_nonnegative_simplex_then_minimum_l2_tie_break",
        "rows": rows,
    }
    write_once(FIT, canonical(document))
    print(json.dumps({"state": "FROZEN_D_ADJ_FIT", "path": str(FIT)}))
    return 0


# --------------------------------------------------------------------------- execute


def execute(args) -> int:
    from experiments.sec6_crossarch.remove_image_units_exactly import _TwoStageRuntime

    fitted = json.loads(FIT.read_text())
    v3 = json.loads(HELD_OUT_RESULT_V3.read_text())
    functional = {
        (r["level"], r["direction"], r["source_atom_id"]): r for r in v3["rows"] if r["method"] == "functional"
    }
    runtime = _TwoStageRuntime(ROOT)
    exact = runtime.materialize_test_runtime().exact_effect
    _t, _s, _i, manifest_data = runtime._ensure_models()
    item_ids, _classes = runtime._split_rows(manifest_data[0], "D_test")
    item_ids = tuple(str(i) for i in item_ids)
    cka_effects, replay_source, replay_functional, rows = [], [], [], []
    for row in fitted["rows"]:
        if row["state"] != "FROZEN_D_ADJ_FIT":
            rows.append({"case_index": row["case_index"], "state": row["state"], "cka_effect_index": None})
            continue
        source_side, target_side = sides(row["direction"])
        frozen = functional[("activation", row["direction"], row["source_atom_id"])]
        t = np.asarray(exact(target_side, "activation", tuple(row["support_atom_ids"]), np.asarray(row["coefficients"], dtype=np.float64)), dtype=np.float64).reshape(-1)
        s = np.asarray(exact(source_side, "activation", (row["source_atom_id"],), np.asarray((1.0,), dtype=np.float64)), dtype=np.float64).reshape(-1)
        f = np.asarray(exact(target_side, "activation", tuple(frozen["support_atom_ids"]), np.asarray(frozen["coefficients"], dtype=np.float64)), dtype=np.float64).reshape(-1)
        for vec in (t, s, f):
            if vec.shape != (len(item_ids),) or not np.all(np.isfinite(vec)):
                raise ValueError("D1A_SINGLETON_CKA_INVALID_EXACT_EFFECT")
        rows.append({"case_index": row["case_index"], "state": "EXECUTED", "cka_effect_index": len(cka_effects)})
        cka_effects.append(t)
        replay_source.append(s)
        replay_functional.append(f)
        print(f"[execute] case {row['case_index']} done", flush=True)
    payload = {
        "item_ids": np.asarray(item_ids),
        "cka_target_effects": np.stack(cka_effects),
        "replay_source_effects": np.stack(replay_source),
        "replay_functional_effects": np.stack(replay_functional),
    }
    payload_bytes = npz_bytes(payload)
    write_once(EXACT, payload_bytes)
    document = {
        "schema": "d1a-singleton-cka-d-test-execution/v1",
        "runtime_device": str(runtime._device),
        "effects": {"path": str(EXACT.relative_to(ROOT))},
        "rows": rows,
    }
    write_once(EXACT_RESULT, canonical(document))
    print(json.dumps({"state": "EXECUTED", "path": str(EXACT_RESULT)}))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--select", action="store_true")
    group.add_argument("--fit", action="store_true")
    group.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.select:
        return select(args)
    if args.fit:
        return fit(args)
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
