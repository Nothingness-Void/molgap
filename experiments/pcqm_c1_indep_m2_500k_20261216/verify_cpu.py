"""CPU-only checks before any GPU run (set CUDA_VISIBLE_DEVICES=-1).

(a) The M2' backbone with seed 42 builds bit-identical initial weights to the unmodified path; seed 43 changes
    backbone tensors only, and leaves the global RNG (heads, DistanceInput) untouched.
(b) predict_dev.py with the accepted c1@fine back reproduces the stored c1@fine predictions on a few dev rows:
    bit for bit against ACC-1's own 256-row CPU run, and against its GPU file within --tolerance per row and
    ACC-1's 0.05 meV MAE rule.
(c) score_gate.py on c1@fine_s43 reproduces the control pair.
(b) runs first and torch is imported late: its child process needs 4 GB of free host RAM.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import predict_dev  # noqa: E402
import score_gate  # noqa: E402


def initial_state(init_seed):
    """TGTNet('m2') as stage2_train builds it: torch.manual_seed(42), then the net. None = unmodified code."""
    import indep_common as common
    import models
    import torch
    original = models.bare_backbone
    if init_seed is not None:
        common.patch_backbone(init_seed)
    try:
        torch.manual_seed(42)
        state = models.TGTNet("m2").state_dict()
        return state, torch.get_rng_state()
    finally:
        models.bare_backbone = original


def check_init():
    import indep_common as common
    import torch
    torch.set_num_threads(2)
    (ref, ref_rng), (same, same_rng), (new, new_rng) = (initial_state(seed) for seed in (None, 42, common.INIT_SEED))
    assert ref.keys() == same.keys() == new.keys()
    assert all(torch.equal(ref[k], same[k]) for k in ref), "seed 42 differs from the unmodified path"
    changed = [k for k in ref if not torch.equal(ref[k], new[k])]
    assert changed and all(k.startswith("backbone.") for k in changed), changed
    assert torch.equal(ref_rng, same_rng) and torch.equal(ref_rng, new_rng)
    return dict(tensors=len(ref), backbone=sum(k.startswith("backbone.") for k in ref), changed_by_seed_43=len(changed))


def check_predictions(out, rows, tolerance):
    back = json.loads((predict_dev.ACC1 / "members.json").read_text(encoding="utf-8"))["back_c1"]["path"]
    code = predict_dev.main(["--back", back, "--out", str(out), "--name", "c1_fine_check", "--limit", str(rows)])
    assert code == 0, f"predict_members exit {code}"
    new, old = np.load(out / "c1_fine_check" / "dev.npz"), np.load(score_gate.PREDS / "c1@fine" / "dev.npz")
    assert np.array_equal(new["source_idx"], old["source_idx"][:rows])
    truth = new["truth_eV"]
    assert np.array_equal(truth, old["truth_eV"][:rows])
    worst = float(np.abs(new["pred_eV"] - old["pred_eV"][:rows]).max())
    mae_gap = float(np.abs(new["pred_eV"] - truth).mean() - np.abs(old["pred_eV"][:rows] - truth).mean()) * 1000
    assert worst <= tolerance and abs(mae_gap) <= 0.05, f"per row {worst} eV, MAE gap {mae_gap} meV"
    cpu_run = score_gate.PREDS.with_name("preds_smoke") / "c1@fine" / "dev.npz"  # ACC-1 on CPU, first 256 rows
    identical = None
    if rows == 256 and cpu_run.exists():
        identical = bool(np.array_equal(new["pred_eV"], np.load(cpu_run)["pred_eV"]))
        assert identical, "differs from ACC-1's own CPU predictions"
    return dict(rows=rows, max_row_diff_eV=worst, mae_gap_meV=mae_gap, identical_to_acc1_cpu_run=identical)


def check_scorer(out):
    result = out / "control_check.json"
    score_gate.main(["--candidate", str(score_gate.PREDS / "c1@fine_s43"), "--out", str(result)])
    record = json.loads(result.read_text(encoding="utf-8"))
    assert abs(record["pair"]["new_mae_meV"] - 90.430) < 0.0005 and record["pair"]["delta_meV"] == 0.0
    return dict(control_pair_meV=record["pair"]["new_mae_meV"], residual_corr=record["residual_corr"],
                verdict=record["verdict"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="scratch folder")
    parser.add_argument("--rows", type=int, default=256, help="dev rows for check (b)")
    parser.add_argument("--tolerance", type=float, default=5e-4, help="max per-row gap in eV to the GPU file")
    args = parser.parse_args(argv)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "set CUDA_VISIBLE_DEVICES=-1: no GPU use in these checks"
    args.out.mkdir(parents=True, exist_ok=True)
    print("CHECK_B " + json.dumps(check_predictions(args.out, args.rows, args.tolerance)), flush=True)
    print("CHECK_C " + json.dumps(check_scorer(args.out)), flush=True)
    print("CHECK_A " + json.dumps(check_init()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
