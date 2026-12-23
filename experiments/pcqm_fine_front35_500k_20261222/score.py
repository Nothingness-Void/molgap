"""Frozen scorer (protocol.md), CPU: score.py --slot1 DIR [--out result.json]. DIR = `pair.py retrieve` destination."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from molgap.router import block_bootstrap_widest  # noqa: E402

ROWS = np.arange(501_000, 550_000)
KR = Path("D:/molgap-artifacts/kaggle-retrieved")
CONTROL = {s: KR / f"indep-m1-slot{s}-20261222/molgap-indep-m1-front-slot{s}-500k" for s in (1, 2)}
BASE = Path("D:/molgap-artifacts")
LONG = {43: BASE / "c1-indep-m2-kaggle-slot1-retrieved/molgap-c1-indep-m2-slot1-500k/m2s43/B",
        44: BASE / "c1-indep-m2-kaggle-slot2-retrieved/molgap-c1-indep-m2-slot2-500k/m2s44/B",
        45: BASE / "c1-indep-m2-kaggle-slot2-retrieved/molgap-c1-indep-m2-slot2-500k/m2s45/B"}
CELLS = [(1, 42, "B", 43), (1, 42, "C", 44), (1, 43, "B", 43), (1, 43, "C", 44)]  # slot, front seed, stage, M2 seed
CONTROL_MAE = {(42, 43): 91.57226536955152, (42, 44): 91.35633748648118, (43, 43): 91.41710240743598, (43, 44): 91.61795344887948,
               (44, 44): 91.51638804893105, (44, 45): 91.59587429250989, (45, 44): 91.17141391063222, (45, 45): 91.28148717053082}


def load(folder):
    folder = folder / "C1_exrbf_frozen"
    done = json.loads((folder / "completion.json").read_text(encoding="utf-8"))
    gate = json.loads((folder / "gate3_cloud.json").read_text(encoding="utf-8"))
    npz = np.load(folder / "dev_predictions.npz")
    if not np.array_equal(npz["source_idx"][1000:], ROWS):
        raise ValueError(f"row mismatch: {folder}")
    truth = npz["truth_eV"][1000:].astype(np.float64)
    error = {k: np.abs(npz[k][1000:].astype(np.float64) - truth) * 1000 for k in ("k1_single", "k8_m1_dropout_mean")}
    return error, truth, gate, done.get("status") == "COMPLETE" and done.get("completed") == 20


def effect(delta):
    return dict(delta_meV=float(delta.mean()), ci95_meV=[float(x) for x in block_bootstrap_widest(delta, ROWS)["ci95"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slot1", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    root = {1: args.slot1 / "molgap-fine-front35-slot1-500k"}
    missing = [f"g{f}/{s}" for k, f, s, _ in CELLS if not (root[k] / f"g{f}/{s}/C1_exrbf_frozen/completion.json").is_file()]
    if missing:
        print(json.dumps(dict(verdict="INCOMPLETE", missing=missing)))
        return 2
    ok, k1, k8, long, cells, hashes = True, {}, {}, {}, {}, {}
    for slot, front, stage, m2 in CELLS:
        new, truth, gate, done = load(root[slot] / f"g{front}/{stage}")
        old, old_truth, _, _ = load(CONTROL[slot] / f"f{front}/{stage}")
        ref, ref_truth, _, _ = load(LONG[m2])
        fronts = json.loads((root[slot] / f"g{front}/A/fine/completion.json").read_text(encoding="utf-8"))
        ok &= done and gate["frozen_m1_unchanged"] and fronts.get("status") == "COMPLETE" and fronts.get("completed") == 35
        ok &= np.array_equal(truth, old_truth) and np.array_equal(truth, ref_truth)
        ok &= abs(old["k1_single"].mean() - CONTROL_MAE[front, m2]) < 1e-6
        ok &= hashes.setdefault(front, gate["m1_weight_sha256"]) == gate["m1_weight_sha256"]
        key = (front, m2)
        k1[key], k8[key] = new["k1_single"] - old["k1_single"], new["k8_m1_dropout_mean"] - old["k8_m1_dropout_mean"]
        long[key] = new["k1_single"] - ref["k1_single"]
        cells[f"front{front}_m2s{m2}"] = dict(fine_mae_meV=float(new["k1_single"].mean()), control_mae_meV=float(old["k1_single"].mean()),
                                              delta_meV=float(k1[key].mean()))
    ok &= len(set(hashes.values())) == 2
    primary = effect(np.mean(list(k1.values()), axis=0))
    fronts = {f: float(np.mean([v.mean() for (g, _), v in k1.items() if g == f])) for f in (42, 43)}
    negative = sum(v < 0 for v in fronts.values())
    mean, upper = primary["delta_meV"], primary["ci95_meV"][1]
    verdict = "INVALID" if not ok else "ABANDON" if mean > -0.4 else "PASS" if mean <= -0.8 and upper < 0 and negative == 2 else "GREY"
    result = dict(verdict=verdict, valid=bool(ok), primary_k1=primary, per_front_delta_meV=fronts, fronts_negative=negative, cells=cells,
                  front_hashes=hashes, report_only=dict(front_sd_meV=float(np.std(list(fronts.values()), ddof=1)),
                                                        k8=effect(np.mean(list(k8.values()), axis=0)),
                                                        fine35_minus_long64_k1=effect(np.mean(list(long.values()), axis=0))))
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
