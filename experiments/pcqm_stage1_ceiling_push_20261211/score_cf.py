import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
from score import HERE, OUT, bootstrap, dev_cohort
from c1_eval import ExpectedRBFDistanceInput, TGTNet, arms, pair_index, to_device_pure2d
from sidecar import DEV_START, DEV_STOP

LOCAL = OUT.parent / "local"
RESULTS = HERE / "results"
FINAL = Path("C1_exrbf_frozen/final_ema.pt")


def load_arm(checkpoint):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    c1 = TGTNet("m2").cuda()
    c1.dist_in = ExpectedRBFDistanceInput.from_pretrained(c1.dist_in)
    c1.load_state_dict(saved["model"], strict=True)
    return c1.eval(), saved["identity"]["task"]["norm"]


@torch.no_grad()
def score_arms(checkpoints, front_paths):
    models = {name: load_arm(path) for name, path in checkpoints.items()}
    dev = dev_cohort()
    batches = dev.batches(256)
    errors = {name: {key: np.empty(dev.num_rows) for key in front_paths} for name in models}
    for key, path in front_paths.items():
        front = arms.load_predictor("base", path)
        for cpu, rows in batches:
            batch = to_device_pure2d(cpu)
            indices = pair_index(batch, only_valid=False)
            probs = front(batch, *indices)["probs"]
            for name, (c1, (mean, std)) in models.items():
                delta = c1.dist_in(probs, batch.execution_layout["mask"], indices)
                gap = c1(batch, delta=delta)[0].float().cpu().numpy()
                errors[name][key][rows] = np.abs(gap * std + mean - dev.labels[rows])
    maes = {name: {k: float(v.mean() * 1000) for k, v in pair.items()} for name, pair in errors.items()}
    means = {name: (pair["A"] + pair["B"]) / 2 for name, pair in errors.items()}
    return maes, (means["crossfit"] - means["control"]) * 1000


def combine(paths):
    deltas = [json.loads(path.read_text(encoding="utf-8"))["delta_meV"] for path in paths]
    result = dict(fold="combined", fold_deltas_meV=deltas, delta_meV=sum(deltas) / 2)
    arrays = [path.with_suffix(".npy") for path in paths]
    if not all(path.is_file() for path in arrays):
        return result, None
    diffs = [np.load(path, allow_pickle=False) for path in arrays]
    for path, diff, delta in zip(arrays, diffs, deltas):
        if diff.shape != (DEV_STOP - DEV_START,) or not np.isclose(diff.mean(), delta):
            raise ValueError(f"Per-molecule differences disagree with the fold result: {path}")
    return result, np.concatenate(diffs)


def main(argv=None):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mirror", action="store_true")
    mode.add_argument("--combine", type=Path, nargs="*", metavar="JSON", help="use defaults or two fold JSON paths")
    parser.add_argument("--crossfit", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--front-a", type=Path, default=LOCAL / "n250k/base/final_ema.pt")
    parser.add_argument("--front-b", type=Path, default=LOCAL / "foldB/base/final_ema.pt")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    original = RESULTS / "score_cf.json"
    mirror = RESULTS / "score_cf_mirror.json"
    if args.combine is not None:
        paths = args.combine or [original, mirror]
        if len(paths) != 2:
            parser.error("--combine takes either no paths or two fold JSON paths")
        out = args.out or RESULTS / "score_cf_combined.json"
        result, diff = combine(paths)
        if diff is not None:
            torch.cuda.set_per_process_memory_fraction(0.25)
    else:
        torch.cuda.set_per_process_memory_fraction(0.25)
        out = args.out or (mirror if args.mirror else original)
        prefix = "c1_mirror_" if args.mirror else "c1_"
        checkpoints = dict(crossfit=args.crossfit or LOCAL / (prefix + "crossfit") / FINAL,
                           control=args.control or LOCAL / (prefix + "control") / FINAL)
        maes, diff = score_arms(checkpoints, dict(A=args.front_a, B=args.front_b))
        result = dict(fold="mirror" if args.mirror else "original", dev_gap_mae_meV=maes,
                      delta_meV=float(diff.mean()))

    if diff is not None:
        ci = bootstrap(np.zeros_like(diff), diff, np.ones_like(diff))["ci95"]
        result["ci95_meV"] = ci
        result["verdict"] = "PASS" if result["delta_meV"] <= -1.5 and ci[1] < 0 else "FAIL"
    payload = json.dumps(result, indent=2, allow_nan=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.combine is None:
        np.save(out.with_suffix(".npy"), diff)
    out.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
