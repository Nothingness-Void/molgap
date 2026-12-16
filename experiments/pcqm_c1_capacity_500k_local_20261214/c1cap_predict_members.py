"""Signed gap predictions of the C1 capacity arms on dev rows [501000, 550000) (inference only, K=1, pure 2D, fp32).

For each chain root (one seed) it loads big/ and control/ `final_ema.pt` exactly as `score_c1_capacity.py` does, writes
<out>/c1cap_<shape>_s<seed>.npz (source_idx, pred_eV, truth_eV; same layout as the acc1 preds) and checks the MAE against
the saved `result.json` of that root (must agree within --tol meV). Run under gpu_lock; no tail or official rows are read.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import score_c1_capacity as sc  # noqa: E402  # also imports train_c1_arm (model builder, scoring batches, import paths)
import numpy as np  # noqa: E402
import runtime as rt  # noqa: E402
import torch  # noqa: E402

from molgap.router import assert_disjoint_split  # noqa: E402
from sidecar import Cohort, DEV_START  # noqa: E402

arm = sc.arm


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1")
    parser.add_argument("--root", type=Path, nargs="*", default=[], help="chain output root(s), each holding big/ control/ result.json")
    parser.add_argument("--seed", type=int, nargs="*", default=[], help="seed label of each --root, same order")
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("NAME", "DIR"),
                        help="joint NCL-pair arm: DIR holds final_ema.pt of both members; writes c1cap_<NAME>_m0/m1.npz")
    parser.add_argument("--out", required=True, type=Path, help="directory for the .npz files")
    parser.add_argument("--shapes", nargs="+", default=["big", "control"], choices=("big", "control"))
    parser.add_argument("--tol", type=float, default=0.01, help="max |MAE - saved MAE| in meV")
    parser.add_argument("--dev-rows", type=int, default=arm.SCORE_ROWS, help="proof only")
    args = parser.parse_args(argv)
    if len(args.root) != len(args.seed) or not (args.root or args.pair):
        parser.error("--root and --seed need the same number of values, and one of --root / --pair is required")
    shards = rt.load_shards(args)
    dev = Cohort(args.fixed, shards, "development")
    local = np.arange(arm.SCORE_OFFSET, arm.SCORE_OFFSET + args.dev_rows)
    source = DEV_START + local
    assert_disjoint_split(np.arange(arm.TRAIN_ROWS), source)
    m1 = rt.accepted_model("m1", args.m1).eval()
    batches, truth = arm.score_batches(dev, local), dev.labels[local].astype(np.float64)
    args.out.mkdir(parents=True, exist_ok=True)
    report, failed = {}, False
    for root, seed in zip(args.root, args.seed):
        saved = json.loads((root / "result.json").read_text(encoding="utf-8"))
        for shape in args.shapes:
            started = time.time()
            ckpt = torch.load(root / shape / "final_ema.pt", map_location="cpu", weights_only=False)
            model = arm.build_task_model(shape)
            model.load_state_dict(ckpt["model"], strict=True)
            norm = ckpt["identity"]["task"]["norm"]
            pred = arm.ex.predictions(m1, model, batches, norm, 1, precision="fp32")[0].astype(np.float64)
            del model
            torch.cuda.empty_cache()
            mae, expected = float(np.abs(pred - truth).mean() * 1000.0), saved[f"{shape}_mae_meV"]
            ok = abs(mae - expected) <= args.tol if args.dev_rows == arm.SCORE_ROWS else None
            failed |= ok is False
            name = f"c1cap_{shape}_s{seed}"
            np.savez_compressed(args.out / f"{name}.npz", source_idx=source, pred_eV=pred, truth_eV=truth)
            report[name] = dict(mae_meV=mae, saved_mae_meV=expected, reproduced=ok, seconds=time.time() - started)
            print("PRED " + json.dumps({name: report[name]}), flush=True)
    for name, directory in args.pair:  # joint pair: ModuleList EMA, members under the prefixes "0." and "1."
        ckpt = torch.load(Path(directory) / "final_ema.pt", map_location="cpu", weights_only=False)
        last = json.loads((Path(directory) / "train_log.jsonl").read_text().splitlines()[-1])
        for k in range(2):
            model = arm.build_task_model("control")
            model.load_state_dict({key[2:]: v for key, v in ckpt["model"].items() if key.startswith(f"{k}.")}, strict=True)
            pred = arm.ex.predictions(m1, model, batches, ckpt["identity"]["task"]["norm"], 1, precision="fp32")[0].astype(np.float64)
            del model
            torch.cuda.empty_cache()
            mae, expected, label = float(np.abs(pred - truth).mean() * 1000.0), last[f"dev_k1_mae_meV_m{k}"], f"c1cap_{name}_m{k}"
            ok = abs(mae - expected) <= args.tol if args.dev_rows == arm.SCORE_ROWS else None
            failed |= ok is False
            np.savez_compressed(args.out / f"{label}.npz", source_idx=source, pred_eV=pred, truth_eV=truth)
            report[label] = dict(mae_meV=mae, saved_mae_meV=expected, reproduced=ok)
            print("PRED " + json.dumps({label: report[label]}), flush=True)
    (args.out / "predict_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
