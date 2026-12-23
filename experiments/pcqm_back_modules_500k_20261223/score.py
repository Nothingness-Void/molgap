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

CONTROL = Path("D:/molgap-artifacts/tgt-stage3-exrbf-500k-20261206/kaggle_output/tgt_m3_exrbf_500k/C1_exrbf_frozen")
GAP = 1_000
ROWS = np.arange(500_000 + GAP, 550_000)
CONTINUE_MEV = -1.0
ARMS = ("msgfilter", "triangle")


def load(folder):
    npz = np.load(folder / "dev_predictions.npz")
    if not np.array_equal(npz["source_idx"][GAP:], ROWS):
        raise ValueError(f"Row mismatch in {folder}")
    return npz["truth_eV"][GAP:].astype(np.float64), npz["k1_single"][GAP:].astype(np.float64)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pass_seconds(folder):
    return float(np.median([json.loads(line)["pass_seconds"]
                            for line in (folder / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]))


def added_weight_rms(folder):
    """RMS of each zero-initialised output weight in the final EMA: all zero would mean the module never trained."""
    import torch

    state = torch.load(folder / "final_ema.pt", map_location="cpu", weights_only=False)["model"]
    return {k[len("back_modules.layers."):]: float(v.double().square().mean().sqrt()) for k, v in state.items()
            if k.startswith("back_modules.") and k.endswith(("up.weight", "out.weight"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieved", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    assert_disjoint_split(np.arange(500_000), ROWS)
    truth, control = load(CONTROL)
    control_record = read_json(CONTROL / "gate3_cloud.json")
    error = lambda p: np.abs(p - truth) * 1000.0
    control_pass = pass_seconds(CONTROL)
    result = dict(rows=[int(ROWS[0]), int(ROWS[-1]) + 1], control_mae_meV=float(error(control).mean()),
                  control_pass_s=control_pass, arms={})
    for arm in ARMS:
        base = next((f.parent for f in args.retrieved.rglob(f"{arm}/C1_exrbf_frozen/completion.json")), None)
        if not base or not (base / "dev_predictions.npz").is_file() or read_json(base / "completion.json")["completed"] != 20:
            result["arms"][arm] = dict(verdict="INCOMPLETE")
            continue
        t, pred = load(base)
        record = read_json(base / "gate3_cloud.json")
        if not np.array_equal(t, truth):
            raise ValueError(f"Truth mismatch in {arm}")
        for key in ("norm", "data", "m1_sha256", "m2_init_sha256", "source"):
            assert record["task"][key] == control_record["task"][key], (arm, key)
        assert record["source_sha256"] == control_record["source_sha256"] and record["task"]["back_module"]["arm"] == arm
        difference = error(pred) - error(control)
        low, high = block_bootstrap_widest(difference, ROWS, sizes=(500, 1000, 2000))["ci95"]
        delta = float(difference.mean())
        result["arms"][arm] = dict(
            mae_meV=float(error(pred).mean()), delta_meV=delta, ci95_meV=[low, high],
            verdict="CONTINUE" if delta <= CONTINUE_MEV and high < 0 else "STOP_C1_ONLY",
            report_only=dict(pass_s=pass_seconds(base), pass_ratio_to_control=pass_seconds(base) / control_pass,
                             residual_corr_with_control=float(np.corrcoef(pred - truth, control - truth)[0, 1]),
                             added_output_weight_rms=added_weight_rms(base),
                             module_parameters=record["task"]["back_module"]["parameters"]))
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
