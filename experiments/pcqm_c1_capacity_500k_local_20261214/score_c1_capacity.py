"""Paired scorer: final EMA of the big and control backs on dev rows [501000, 550000), K=1, pure 2D, fp32.

delta = big - control (negative is better), paired per row, `block_bootstrap_widest`, `assert_disjoint_split` before scoring.
Verdict (one seed): PASS delta <= -2.0 meV and CI upper < 0; BELOW_GATE delta < 0 and CI upper < 0 (run seed 43 for both arms);
otherwise NULL. Writes result.json and per-row errors; never reads tail rows or the official sets.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_c1_arm as arm  # noqa: E402  # sets up the exrbf / 500K parent import paths
import numpy as np  # noqa: E402
import runtime as rt  # noqa: E402
import torch  # noqa: E402

from molgap.router import assert_disjoint_split, block_bootstrap_widest  # noqa: E402
from sidecar import Cohort, DEV_START, sha256_file  # noqa: E402

PASS_MEV = -2.0


def verdict(delta, ci):
    if delta <= PASS_MEV and ci[1] < 0:
        return "PASS"
    return "BELOW_GATE" if delta < 0 and ci[1] < 0 else "NULL"


def score_shape(shape, directory, m1, batches, truth):
    saved = torch.load(directory / "final_ema.pt", map_location="cpu", weights_only=False)
    model = arm.build_task_model(shape)
    model.load_state_dict(saved["model"], strict=True)
    pred = arm.ex.predictions(m1, model, batches, saved["identity"]["task"]["norm"], 1, precision="fp32")[0]
    del model
    torch.cuda.empty_cache()
    return np.abs(pred.astype(np.float64) - truth) * 1000.0, saved["identity"]["task"]["norm"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1")
    parser.add_argument("--root", required=True, type=Path, help="chain output root holding big/ and control/")
    parser.add_argument("--seed", type=int, default=42, help="label only: the seed both arms were trained with")
    parser.add_argument("--dev-rows", type=int, default=arm.SCORE_ROWS, help="proof only")
    args = parser.parse_args(argv)
    shards = rt.load_shards(args)
    dev = Cohort(args.fixed, shards, "development")
    local = np.arange(arm.SCORE_OFFSET, arm.SCORE_OFFSET + args.dev_rows)
    source = DEV_START + local
    assert_disjoint_split(np.arange(arm.TRAIN_ROWS), source)
    m1 = rt.accepted_model("m1", args.m1).eval()
    batches, truth = arm.score_batches(dev, local), dev.labels[local].astype(np.float64)
    errors, norms = {}, {}
    for shape in ("control", "big"):
        errors[shape], norms[shape] = score_shape(shape, args.root / shape, m1, batches, truth)
    if norms["control"] != norms["big"]:
        raise ValueError("The two arms were trained with different label normalization")
    delta = errors["big"] - errors["control"]
    boot = block_bootstrap_widest(delta, source)
    logs = {shape: [json.loads(line) for line in (args.root / shape / "train_log.jsonl").read_text().splitlines()]
            for shape in errors}
    result = dict(
        question="C1 back capacity at 500K: big (23,898,861) minus control (5,886,945), same frozen M1 front, seed " + str(args.seed),
        score_rows=[int(source[0]), int(source[-1]) + 1], n_rows=len(source),
        control_mae_meV=float(errors["control"].mean()), big_mae_meV=float(errors["big"].mean()),
        delta_big_minus_control_meV=float(delta.mean()), ci95_meV=boot["ci95"], ci_method=boot["ci_method"],
        probability_better=boot["probability_better"], verdict=verdict(float(delta.mean()), boot["ci95"] or (0, 1)),
        gate="PASS delta<=-2.0 and CI upper<0; BELOW_GATE delta<0 and CI upper<0 -> seed 43 pair; else NULL",
        final_train_gap_l1_normalized={shape: logs[shape][-1].get("train_gap_l1") for shape in logs},
        final_pass_dev_mae_meV={shape: logs[shape][-1].get("dev_k1_mae_meV") for shape in logs},
        m1_checkpoint_sha256=sha256_file(args.m1), norm=norms["big"],
        arm_params=dict(control=arm.SHAPES["control"]["expected_total_params"], big=arm.SHAPES["big"]["expected_total_params"]))
    np.savez_compressed(args.root / "row_errors.npz", source_idx=source, control_abs_err_meV=errors["control"],
                        big_abs_err_meV=errors["big"])
    (args.root / "result.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("RESULT " + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
