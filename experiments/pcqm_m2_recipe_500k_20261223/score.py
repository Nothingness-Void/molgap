"""Frozen scorer (protocol.md owns the rules). CPU only; dev rows [501000,550000); delta = lane minus control m2s44.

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

GAP = 1_000
ROWS = np.arange(500_000 + GAP, 550_000)
CONTROL = Path("D:/molgap-artifacts/c1-indep-m2-kaggle-slot2-retrieved/molgap-c1-indep-m2-slot2-500k/m2s44/B/C1_exrbf_frozen/dev_predictions.npz")
LANES = ("lambda01", "clip5")
DROP_ABOVE_MEV = -0.4


def load(path):
    npz = np.load(path)
    if not np.array_equal(npz["source_idx"][GAP:], ROWS):
        raise ValueError(f"Row mismatch in {path}")
    return npz["truth_eV"][GAP:].astype(np.float64), npz["k1_single"][GAP:].astype(np.float64)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieved", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    assert_disjoint_split(np.arange(500_000), ROWS)
    truth, pred = load(CONTROL)
    control = np.abs(pred - truth) * 1000.0
    result = dict(rows=[int(ROWS[0]), int(ROWS[-1]) + 1], control_mae_meV=float(control.mean()), lanes={})
    for lane in LANES:
        base = next(args.retrieved.glob(f"*/{lane}"), None)
        c1 = None if base is None else base / "B/C1_exrbf_frozen"
        if c1 is None or not (c1 / "completion.json").is_file() or json.loads((c1 / "completion.json").read_text())["completed"] != 20:
            result["lanes"][lane] = dict(verdict="INCOMPLETE")
            continue
        t, p = load(c1 / "dev_predictions.npz")
        if not np.array_equal(t, truth):
            raise ValueError(f"Truth mismatch in {lane}")
        delta = np.abs(p - truth) * 1000.0 - control
        boot = block_bootstrap_widest(delta, ROWS, sizes=(500, 1000, 2000))
        gate2 = json.loads((base / "A/M2_sigma015/gate2.json").read_text(encoding="utf-8"))
        point = float(delta.mean())
        result["lanes"][lane] = dict(mae_meV=float(control.mean() + point), delta_meV=point, ci95_meV=boot["ci95"],
                                     clean_dft_mae_meV=gate2["clean_dft_mae_meV"], passes=gate2["passes"],
                                     verdict="DROP" if point > DROP_ABOVE_MEV else "REPLICATE")
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
