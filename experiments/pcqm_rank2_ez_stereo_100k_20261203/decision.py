"""Score the preregistered pass-60 EMA endpoints over the fixed development rows."""
import json

import numpy as np

from data import DEV_START, SHARD_ROWS
from model import ARMS
from molgap.training_reproducibility import atomic_json


def paired_interval(delta):
    rng = np.random.default_rng(42)
    means = np.concatenate([delta[rng.integers(len(delta), size=(100, len(delta)))].mean(axis=1)
                            for _ in range(100)])
    return dict(delta_eV=float(delta.mean()), ci95_eV=np.quantile(means, [.025, .975]).tolist())


def decide(output, assets):
    with np.load(assets / "ez_cache.npz") as cache:
        slice_indices = cache["dev_rows"] - DEV_START
    pairs = json.loads((assets / "families.json").read_text(encoding="utf-8"))
    errors, contrast_errors, scores = {}, {}, {}
    rows_expected = np.arange(DEV_START, DEV_START + SHARD_ROWS)
    target = None
    for arm in ARMS:
        with np.load(output / arm / "ema_predictions.npz") as record:
            pred, y, rows = (record[key] for key in ("prediction", "target", "rows"))
        if not np.array_equal(rows, rows_expected) or pred.shape != rows.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions for {arm}")
        if target is None:
            target = y
        elif not np.array_equal(target, y):
            raise ValueError(f"Target rows differ for {arm}")
        errors[arm] = np.abs(pred.astype(np.float64) - y)
        contrasts = []
        for pair in pairs:
            a, b = (np.asarray(variant)[:, 0].astype(int) - DEV_START for variant in pair["members"])
            p_delta = np.median(pred[a].astype(np.float64)) - np.median(pred[b].astype(np.float64))
            ya, yb = ([gap for _, gap in variant] for variant in pair["members"])
            contrasts.append(abs(p_delta - (np.median(ya) - np.median(yb))))
        contrast_errors[arm] = np.asarray(contrasts)
        scores[arm] = dict(overall_mae_eV=float(errors[arm].mean()),
                           ez_slice_mae_eV=float(errors[arm][slice_indices].mean()),
                           family_contrast_error_eV=float(contrast_errors[arm].mean()))
    candidate = "C_real_ez"
    comparisons = {}
    for arm in (ARMS[0], ARMS[1], ARMS[3]):
        comparisons[arm] = dict(
            family=paired_interval(contrast_errors[candidate] - contrast_errors[arm]),
            ez_slice=paired_interval((errors[candidate] - errors[arm])[slice_indices]),
            overall_delta_eV=scores[candidate]["overall_mae_eV"] - scores[arm]["overall_mae_eV"])
    passed = all(c["family"]["ci95_eV"][1] < 0 and c["ez_slice"]["ci95_eV"][1] < 0 and c["overall_delta_eV"] <= 0
                 for c in comparisons.values())
    atomic_json(output / "decision.json", dict(passed=passed, scores=scores, candidate_minus=comparisons,
                                              families=len(pairs), ez_slice_rows=len(slice_indices)))
