"""Apply the preregistered paired pass-60 factorial and decorrelation gates."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ASSET_FILES, DEV, TRAIN, SequenceData, atomic_json, sha256, verified_assets

A, B, C, D = ARMS = ("A_canon_rope", "B_rand_rope", "C_rand_sin", "D_canon_sin")
REFERENCES = {
    "GPT-T": ("retrieved/pcqm-gptrans-real-tri-pair-500k-20261118-s42/v1/version2/pair_update_norm/development_predictions.pt",
              "3243e225bf62e8a1695d332cdc31341bb488e4d8ce241d92cf95d046a3ec0e52"),
    "DeMol": ("retrieved/pcqm-demol-droppath-fast-500k-20261127-s42/v1/version3/droppath010/development_predictions.pt",
              "da13eb3aca4d16468576df69eb83e24aa80cea2a7a3e618b1a3c076b2bd85aba"),
}
CONTRASTS = {
    "augmentation_RoPE_B_minus_A": [-1, 1, 0, 0],
    "augmentation_sin_C_minus_D": [0, 0, 1, -1],
    "position_randomized_B_minus_C": [0, 1, -1, 0],
    "position_canonical_A_minus_D": [1, 0, 0, -1],
    "augmentation_main_effect": [-0.5, 0.5, 0.5, -0.5],
    "position_main_effect": [0.5, 0.5, -0.5, -0.5],
    "interaction": [-1, 1, -1, 1],
}


def reference_residuals(root, rows, truth):
    residuals = {}
    for name, (relative, digest) in REFERENCES.items():
        path = root / relative
        if sha256(path) != digest:
            raise ValueError(f"{name} reference differs from the pinned development predictions")
        value = torch.load(path, map_location="cpu", weights_only=True)
        order = np.argsort(value["source_idx"].reshape(-1).numpy())
        ids = value["source_idx"].reshape(-1).numpy()[order]
        labels = value["target_eV"].reshape(-1).double().numpy()[order]
        pred = value["prediction_eV"].reshape(-1).double().numpy()[order]
        if not np.array_equal(ids, rows) or not np.allclose(labels, truth, atol=1e-6, rtol=0) or not np.isfinite(pred).all():
            raise ValueError(f"{name} row alignment, targets or predictions differ from the dev contract")
        residuals[name] = pred - truth
    return residuals


def factorial(residuals, baselines):
    errors = np.abs(residuals) * 1000
    means = errors.mean(axis=1)
    rng = np.random.default_rng(42)
    draws = np.empty((2000, len(ARMS)))
    for i in range(len(draws)):
        ids = rng.integers(0, errors.shape[1], size=errors.shape[1])
        draws[i] = errors[:, ids].mean(axis=1)

    def ci(values):
        return np.quantile(values, [0.025, 0.975]).tolist()

    arms = {}
    for i, arm in enumerate(ARMS):
        rho = {k: float(np.corrcoef(residuals[i], v)[0, 1]) for k, v in baselines.items()}
        if not all(np.isfinite(list(rho.values()))):
            raise ValueError(f"Undefined signed-residual Pearson correlation for {arm}")
        interval = ci(draws[:, i])
        gates = dict(rho=all(value <= 0.82 for value in rho.values()),
                     mae=bool(means[i] <= 155), mae_ci_upper=interval[1] < 155)
        arms[arm] = dict(mae_meV=float(means[i]), ci95_meV=interval, signed_residual_rho=rho,
                         gates=gates, gate_pass=all(gates.values()))
    winner = ARMS[int(np.argmin(means))]
    best = arms[winner]
    return dict(arms=arms, winner=winner, bootstrap_draws=len(draws), bootstrap_seed=42,
                contrasts={name: dict(delta_mae_meV=float(means @ weights),
                                      ci95_meV=ci(draws @ weights))
                           for name, weights in CONTRASTS.items()},
                decision="ADVANCE_TO_500K" if best["gate_pass"] else "STOP",
                permanent_stop=best["mae_meV"] > 165 or max(best["signed_residual_rho"].values()) > 0.85)


def analyze(outputs, assets, references_root, report):
    identity = verified_assets(assets, {name: sha256(assets / name) for name in ASSET_FILES})
    dataset = SequenceData(assets)
    rows = dataset.rows[TRAIN[1]:]
    truth = dataset.targets[TRAIN[1]:].astype(np.float64)
    signed = []
    evidence = {}
    for arm in ARMS:
        summary = json.loads((outputs / arm / "summary.json").read_text(encoding="utf-8"))
        path = outputs / arm / "dev_preds_pass60.npy"
        digest = sha256(path)
        if (summary["completed_passes"] != 60 or summary["runtime"]["arm"] != arm
                or summary["runtime"]["limit"] != 60 or summary["runtime"]["asset_identity"] != identity
                or tuple(summary["dev_bounds"]) != DEV or summary["dev_rows"] != len(rows)
                or summary["dev_view"] != "single_canonical_isomeric" or digest != summary["dev_prediction_sha256"]):
            raise ValueError(f"{arm} endpoint provenance does not match the pass-60 dev contract")
        values = np.load(path, allow_pickle=False)
        if values.shape != truth.shape or not np.isfinite(values).all():
            raise ValueError(f"{arm} endpoint size or finiteness check failed")
        signed.append(values.astype(np.float64) - truth)
        evidence[arm] = digest
    result = factorial(np.stack(signed), reference_residuals(references_root, rows, truth))
    atomic_json(report, dict(dev_bounds=DEV, asset_identity=identity, predictions_sha256=evidence,
                             references={name: dict(path=path, sha256=digest) for name, (path, digest) in REFERENCES.items()},
                             **result))
    print(json.dumps(dict(winner=result["winner"], decision=result["decision"], report=str(report))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--references-root", type=Path, default=Path("D:/molgap-artifacts"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.outputs, args.assets, args.references_root, args.report)
