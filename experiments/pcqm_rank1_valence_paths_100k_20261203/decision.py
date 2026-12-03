"""Pass-60 paired Gap MAE gate, with stratified non-aromatic macro inference."""
import json

import numpy as np

from molgap.training_reproducibility import atomic_json

from model import ARMS
from data import DEV_START, SHARD_ROWS


DRAWS, SEED = 10_000, 42
CELLS = ("unsaturated_acyclic", "unsaturated_cyclic", "saturated_acyclic", "saturated_cyclic")
CONTROLS = ("F_endpoint_sq", "S_cross_perm", "B0_backbone")


def bootstrap(delta, rng):
    result = np.empty((DRAWS, delta.shape[1]))
    for start in range(0, DRAWS, 32):
        count = min(32, DRAWS - start)
        indices = rng.integers(0, len(delta), size=(count, len(delta)), dtype=np.int32)
        result[start:start + count] = delta[indices].mean(axis=1, dtype=np.float64)
    return result


def contrasts(values, strata):
    rng = np.random.default_rng(SEED)
    masks = [strata == i for i in range(4)]
    if not all(mask.any() for mask in masks):
        raise ValueError("Non-aromatic macro requires all four prespecified cells")
    overall = values.mean(axis=0)
    macro = np.stack([values[m].mean(axis=0) for m in masks]).mean(axis=0)
    overall_ci = np.percentile(bootstrap(values, rng), [2.5, 97.5], axis=0)
    macro_draws = sum(bootstrap(values[m], rng) for m in masks) / 4
    macro_ci = np.percentile(macro_draws, [2.5, 97.5], axis=0)
    return overall, overall_ci, macro, macro_ci, masks


def decide(output):
    retained = {}
    for arm in ARMS:
        folder = output / arm
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if summary["completed_passes"] != 60 or summary["smoke"]:
            raise ValueError(f"Expected completed pass-60 EMA for {arm}")
        with np.load(folder / "ema_predictions.npz") as archive:
            retained[arm] = {key: archive[key] for key in archive.files}
    candidate = retained["J_endpoint_prod"]
    y, strata, rows = (candidate[key] for key in ("target", "cells", "rows"))
    if not np.array_equal(rows, np.arange(DEV_START, DEV_START + SHARD_ROWS)):
        raise ValueError("Paired inference requires the fixed development row block")
    errors = {}
    for arm, record in retained.items():
        if any(not np.array_equal(record[key], candidate[key]) for key in ("target", "cells", "rows")):
            raise ValueError(f"Unaligned paired inputs for {arm}")
        errors[arm] = np.abs(record["prediction"].astype(np.float64) - y)
    delta = np.column_stack([errors["J_endpoint_prod"] - errors[arm] for arm in CONTROLS]) * 1000
    overall, overall_ci, macro, macro_ci, masks = contrasts(delta, strata)
    tests = {name: dict(overall_delta_mae_meV=float(overall[i]), overall_95_CI_meV=overall_ci[:, i].tolist(),
                        macro_delta_mae_meV=float(macro[i]), macro_95_CI_meV=macro_ci[:, i].tolist(),
                        per_cell_delta_mae_meV={cell: float(delta[mask, i].mean())
                                               for cell, mask in zip(CELLS, masks)})
             for i, name in enumerate(CONTROLS)}
    passed = bool((macro[:2] <= -3.0).all() and (macro_ci[1, :2] < 0).all())
    report = dict(pass_index=60, weights="EMA 0.999", draws=DRAWS, bootstrap_seed=SEED,
        candidate="J_endpoint_prod", threshold_meV=-3.0, gate_passed=passed, comparisons=tests,
        overall_arm_mae_meV={arm: float(v.mean() * 1000) for arm, v in errors.items()},
        cell_rows={cell: int(mask.sum()) for cell, mask in zip(CELLS, masks)})
    atomic_json(output / "decision.json", report)
    print(json.dumps(report), flush=True)
