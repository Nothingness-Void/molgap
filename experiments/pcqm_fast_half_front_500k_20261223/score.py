"""Frozen scorer (protocol.md owns the rules). CPU only; dev rows [501000,550000).

  score.py --retrieved DIR [--out result.json]     DIR is the pair.py retrieve destination
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bf_score", HERE.with_name("pcqm_back_front_pair_500k_20261223") / "score.py")
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)  # load(), ROWS, CONTROL, block_bootstrap_widest; puts src on sys.path
from molgap.v4_runtime import state_dict_sha256  # noqa: E402

EAGER_HALF = bf.ART / "back-front-pair-20261223/retrieved/molgap-back-front-pair-500k/half_front/C1_exrbf_frozen"
FULL_PASS_S, FULL_TRAIN_S, MARGIN_MEV = 327.437, 302.191, 0.5
LANES = {"front-s42": 42, "front-s43": 43}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lane(retrieved, name):
    """(front folder, C1 folder) of a finished lane, else None."""
    root = next((f.parents[2] for f in retrieved.rglob(f"{name}/front/half/completion.json")), None)
    if root is None:
        return None
    front, c1 = root / "front/half", root / "c1/C1_exrbf_frozen"
    if not (c1 / "dev_predictions.npz").is_file() or read(front / "completion.json")["completed"] != 60:
        return None
    return (front, c1) if read(c1 / "completion.json")["completed"] == 20 else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieved", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    truth, control = bf.load(bf.CONTROL)
    eager_truth, eager_half = bf.load(EAGER_HALF)
    assert np.array_equal(eager_truth, truth)
    control_task = read(bf.CONTROL / "gate3_cloud.json")
    error = lambda p: np.abs(p - truth) * 1000.0
    ci = lambda diff: bf.block_bootstrap_widest(diff, bf.ROWS, sizes=(500, 1000, 2000))["ci95"]
    compare = lambda a, b: dict(delta_meV=float((error(a) - error(b)).mean()), ci95_meV=ci(error(a) - error(b)))
    result = dict(control_mae_meV=float(error(control).mean()), eager_half_mae_meV=float(error(eager_half).mean()), lanes={})
    deltas = {}
    for name in LANES:
        found = lane(args.retrieved, name)
        if found is None:
            result["lanes"][name] = dict(state="INCOMPLETE")
            continue
        front, c1 = found
        t, pred = bf.load(c1)
        assert np.array_equal(t, truth)
        task = read(c1 / "gate3_cloud.json")
        for key in ("norm", "data", "m2_init_sha256", "source"):
            assert task["task"][key] == control_task["task"][key], (key, task["task"][key], control_task["task"][key])
        assert task["source_sha256"] == control_task["source_sha256"]
        weights = front / "final_ema.pt"
        if weights.is_file():  # the task records the loaded front's state_dict hash, not the file hash
            state = torch.load(weights, map_location="cpu", weights_only=False)["model"]
            core = {k.removeprefix("core."): v for k, v in state.items() if k.startswith("core.")}
            assert state_dict_sha256(core) == task["task"]["m1_sha256"], "C1 ran behind another front"
        log = [json.loads(line) for line in (front / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
        median = lambda key: float(np.median([r[key] for r in log]))
        seconds = {key: median(key) for key in ("train_seconds", "eval_seconds", "pass_seconds")}
        deltas[name] = error(pred) - error(control)
        result["lanes"][name] = dict(state="COMPLETE", mae_meV=float(error(pred).mean()), **compare(pred, control),
                                     minus_eager_half=compare(pred, eager_half), front_seconds=seconds,
                                     full_pass_ratio=FULL_PASS_S / seconds["pass_seconds"],
                                     train_ratio=FULL_TRAIN_S / seconds["train_seconds"],
                                     front_dev_mode_mae=log[-1]["dev_mode_mae"],
                                     front_weights_checked=weights.is_file(), c1_pass_s=bf.passes(c1))
    judge = lambda value: "PASS" if value <= MARGIN_MEV else "FAIL"
    first = result["lanes"]["front-s42"]
    result["primary"] = judge(first["delta_meV"]) if "delta_meV" in first else "INCOMPLETE"
    if len(deltas) == 2:
        mean = 0.5 * (deltas["front-s42"] + deltas["front-s43"])
        result["two_lane_mean"] = dict(delta_meV=float(mean.mean()), ci95_meV=ci(mean), verdict=judge(float(mean.mean())))
        done = list(result["lanes"].values())
        full = all(x["full_pass_ratio"] >= 2.0 for x in done)
        train = all(x["train_ratio"] >= 2.0 for x in done)
        result["speed_2x"] = "MET" if full and train else "MET_ONLY_WITH_EVAL_DIFFERENCE" if full else "NOT_MET"
    else:
        result["two_lane_mean"] = result["speed_2x"] = "INCOMPLETE"
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
