"""Frozen scorer (protocol.md owns the rules). CPU only; dev rows [501000,550000); control = stored 500K C1.

  score.py --retrieved DIR [--out result.json]     DIR is the pair.py retrieve destination
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from molgap.router import assert_disjoint_split, block_bootstrap_widest  # noqa: E402

ART = Path("D:/molgap-artifacts")
CONTROL = ART / "tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen"
D3_SAMPLE = ART / "tgt-demol-3d-500k-20261205/stage3_kaggle_output/tgt_demol3d_s3_500k/seed42/D3_full"
GAP = 1_000
ROWS = np.arange(500_000 + GAP, 550_000)
BEAT_MEV, MARGIN_MEV = -1.0, 0.5
LANES = dict(demol3d_exrbf="D3_exrbf", half_front="C1_exrbf_frozen")


def load(folder):
    npz = np.load(folder / "dev_predictions.npz")
    if not np.array_equal(npz["source_idx"][GAP:], ROWS):
        raise ValueError(f"Row mismatch in {folder}")
    return npz["truth_eV"][GAP:].astype(np.float64), npz["k1_single"][GAP:].astype(np.float64)


def passes(folder):
    log = (folder / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    return float(np.median([json.loads(line)["pass_seconds"] for line in log]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieved", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    assert_disjoint_split(np.arange(500_000), ROWS)
    truth, control = load(CONTROL)
    control_task = json.loads((CONTROL / "gate3_cloud.json").read_text(encoding="utf-8"))
    d3_truth, d3 = load(D3_SAMPLE)
    assert np.array_equal(d3_truth, truth)
    error = lambda p: np.abs(p - truth) * 1000.0
    compare = lambda a, b: dict(delta_meV=float((error(a) - error(b)).mean()),
                                ci95_meV=block_bootstrap_widest(error(a) - error(b), ROWS, sizes=(500, 1000, 2000))["ci95"])
    result = dict(rows=[int(ROWS[0]), int(ROWS[-1]) + 1], control_mae_meV=float(error(control).mean()),
                  control_pass_s=passes(CONTROL), d3_sample_mae_meV=float(error(d3).mean()), lanes={})
    for lane, sub in LANES.items():
        base = next((f.parent for f in args.retrieved.rglob(f"{sub}/completion.json")), None)
        done = base and (base / "dev_predictions.npz").is_file()
        if not done or json.loads((base / "completion.json").read_text())["completed"] != 20:
            result["lanes"][lane] = dict(verdict="INCOMPLETE")
            continue
        t, pred = load(base)
        if not np.array_equal(t, truth):
            raise ValueError(f"Truth mismatch in {lane}")
        report = dict(mae_meV=float(error(pred).mean()), **compare(pred, control), pass_s=passes(base),
                      residual_corr_with_control=float(np.corrcoef(pred - truth, control - truth)[0, 1]))
        low, high = report["ci95_meV"]
        if lane == "demol3d_exrbf":
            report["verdict"] = "BEATS_C1" if report["delta_meV"] <= BEAT_MEV and high < 0 else "DOES_NOT_BEAT_C1"
            report["report_only"] = dict(minus_d3_sample_k1=compare(pred, d3),
                                         half_half_with_c1_minus_c1=compare((pred + control) / 2, control))
        else:
            task = json.loads((base / "gate3_cloud.json").read_text(encoding="utf-8"))
            for key in ("norm", "data", "m2_init_sha256", "source"):
                assert task["task"][key] == control_task["task"][key], (key, task["task"][key], control_task["task"][key])
            assert task["source_sha256"] == control_task["source_sha256"]
            report["verdict"] = ("NON_INFERIOR" if high < MARGIN_MEV else
                                 "INFERIOR" if low > MARGIN_MEV else "NOT_RESOLVED")
        result["lanes"][lane] = report
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
