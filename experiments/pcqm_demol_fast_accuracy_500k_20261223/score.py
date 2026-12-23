"""Frozen rule of protocol.md: pass-60 EMA 0.999 dev MAE on rows [501000, 550000), fast run against the stored eager run."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from molgap.router import block_bootstrap_widest  # noqa: E402

BASE = Path("D:/molgap-artifacts/tail_holdout_predictions/eval_20261128")  # the *_development.pt files only
BASELINE = {  # sha256, MAE in meV on [501000, 550000)
    "droppath010": ("205ee2dc260acf6fee2d3b1335363e1be9f518a846ea83711ee5b117669ff862", 98.344848),
    "no_droppath": ("ddf9e3bfc6aa3e608edd8bdd0be88fec048126ca417a760e46867895b381b2cb", 99.994392),
}
LIMIT_MEV = 0.5
FIRST, SKIP = 500_000, 1000  # development starts at row 500000; scoring starts at 501000


def score(retrieved, arm):
    sha, frozen = BASELINE[arm]
    path = BASE / f"{arm}_pass60_development.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Stored baseline predictions changed: {path}")
    old = torch.load(path, map_location="cpu", weights_only=True)
    found = sorted(Path(retrieved).rglob(f"{arm}/dev_pred/pass_060.pt"))
    if len(found) != 1:
        return dict(arm=arm, verdict="INCOMPLETE", pass_060_files=len(found))
    new = torch.load(found[0], map_location="cpu", weights_only=True)
    if not torch.equal(new["source_idx"], torch.arange(FIRST, FIRST + 50_000)) or not torch.equal(new["target_eV"], old["truth_ev"]):
        raise ValueError("Development rows or targets differ from the baseline")
    a = (new["prediction_eV"] - new["target_eV"]).abs().double()[SKIP:].numpy() * 1000
    b = (old["pred_ev"] - old["truth_ev"]).abs().double()[SKIP:].numpy() * 1000
    if abs(b.mean() - frozen) > 1e-4:
        raise ValueError(f"Baseline MAE {b.mean()} differs from the frozen {frozen}")
    interval = block_bootstrap_widest(a - b, np.arange(FIRST + SKIP, FIRST + 50_000), sizes=(500, 1000, 2000))
    result = dict(arm=arm, fast_meV=float(a.mean()), baseline_meV=float(b.mean()), delta_meV=float(a.mean() - b.mean()),
                  ci95_meV=interval["ci95"], within_limit=bool(abs(a.mean() - b.mean()) <= LIMIT_MEV))
    logs = sorted(found[0].parents[1].glob("fast_log.jsonl"))
    if logs:  # a resumed kernel logs only its own passes
        rows = [json.loads(line) for line in logs[0].read_text(encoding="utf-8").splitlines()]
        full = [r["train_seconds"] for r in rows if r["kind"] == "pass" and not r["resumed_partial"]]
        evals = [r["seconds"] for r in rows if r["kind"] == "eval"]
        steps = [r["ms_per_step"] for r in rows if r["kind"] == "pass" and not r["resumed_partial"]]
        result.update(captures=[{k: r[k] for k in ("compile", "compiled_graphs", "drop_path")} for r in rows if r["kind"] == "capture"],
                      median_ms_per_step=float(np.median(steps)) if steps else None, full_passes_timed=len(full), median_train_seconds_per_pass=float(np.median(full)) if full else None,
                      median_eval_seconds=float(np.median(evals)) if evals else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieved", required=True, help="destination given to `pair.py retrieve`")
    args = parser.parse_args()
    arms = {arm: score(args.retrieved, arm) for arm in BASELINE}
    primary = arms["droppath010"]
    verdict = "INCOMPLETE" if primary.get("verdict") == "INCOMPLETE" else (
        "ACCURACY_PASS" if primary["within_limit"] else "ACCURACY_FAIL")
    print(json.dumps(dict(verdict=verdict, decided_by="droppath010", limit_meV=LIMIT_MEV, arms=arms), indent=2))


if __name__ == "__main__":
    sys.exit(main())
