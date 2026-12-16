"""CPU train-slice scorer and pre-registered reading of the C1 capacity result (protocol.md, last addendum).

Scores the final EMA of each arm (eval mode, K=1, fp32, pure 2D, frozen M1 front) on TRAIN rows [0, --rows) and writes
<root>/train_slice.json. Then reads the arms' train_log.jsonl and the gate file <root>/result.json and writes <root>/reading.json
with the fit statistics, generalisation gaps, class and trigger. CPU only: CUDA is hidden before torch loads.
Train rows only: no dev, tail, official valid or test row is read for fitting or selection.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # never touch the GPU that the chain is training on
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import train_c1_arm as arm  # noqa: E402  # sets up the exrbf / 500K parent import paths
import numpy as np  # noqa: E402
import runtime as rt  # noqa: E402
import torch  # noqa: E402
from models import TGTNet  # noqa: E402

from molgap.gptrans_execution_hotpath import development_cpu_view  # noqa: E402
from sidecar import Cohort, pair_index, sha256_file, to_device_pure2d  # noqa: E402

assert torch.cuda.is_available() is False, "this script must run on CPU only"
torch.set_num_threads(2)
FIT_PCT = 2.0  # repo attribution threshold: a train metric change above 2% is a fit change
TAIL_PASSES = 5
ARMS = ("control", "big")


def load_m1(path):
    if sha256_file(path) != rt.CHECKPOINTS["m1"][1]:
        raise ValueError(f"m1 differs from the accepted 500K checkpoint: {path}")
    model = TGTNet("m1")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
    return model.eval()


@torch.no_grad()
def predict_cpu(m1, back, batches, norm):
    """`exrbf_train.predictions` for K=1 fp32 with every tensor on the CPU (the original hard-codes cuda)."""
    torch.manual_seed(arm.ex.GATE3_SEED)
    raw = np.empty(sum(len(rows) for _, rows in batches), dtype=np.float32)
    for cpu, rows in batches:
        batch = to_device_pure2d(development_cpu_view(cpu), "cpu")
        mask = batch.execution_layout["mask"]
        indices = pair_index(batch, only_valid=False)
        probs = arm.ex.pair_log_probs(m1, batch, indices).exp()
        gap, _ = back(batch, delta=back.dist_in(probs, mask, indices))
        raw[rows] = (gap.float() * norm[1] + norm[0]).numpy()
    return raw


def tail_metric(directory, std_ev):
    """Live train metric in meV: mean of the last TAIL_PASSES passes of train_gap_l1 (normalized) x label std."""
    lines = (directory / "train_log.jsonl").read_text(encoding="utf-8").splitlines()
    gaps = [json.loads(line)["train_gap_l1"] for line in lines][-TAIL_PASSES:]
    return float(np.mean(gaps)) * std_ev * 1000.0


def pct(big, control):
    return 100.0 * (big - control) / control


def read_class(verdict, delta, train_pct, train_eval_pct):
    """Pre-registered rules, first match wins (order of protocol.md addendum)."""
    if verdict != "NULL":
        return "gate_" + verdict, "seed 43 pair (protocol Next)"
    if delta >= 0 and train_pct < -FIT_PCT and train_eval_pct < -FIT_PCT:
        return "memorisation", "one big-arm run with back DropPath 0.1 becomes eligible (closed-list check and design review first)"
    if train_pct >= -FIT_PCT and train_eval_pct >= -FIT_PCT:
        return "underfit_or_optimisation", "close width; plan rank 5 (40 passes on control) becomes eligible"
    if delta < 0:
        return "within_noise", "close width at this recipe; no follow-up from this experiment"
    return "insufficient_evidence", "close width at this recipe; no follow-up from this experiment"


def wait_for_chain(root, hours=8.0):
    ready = lambda: all((root / a / "completion.json").is_file() for a in ARMS) and (root / "result.json").is_file()  # noqa: E731
    deadline = time.time() + hours * 3600
    while not ready():
        if time.time() > deadline:
            raise TimeoutError(f"chain did not finish within {hours} h: {root}")
        time.sleep(300)
    time.sleep(10)  # let the writers finish


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    rt.add_inputs(parser, "m1")
    parser.add_argument("--root", required=True, type=Path, help="chain output root holding control/, big/ and result.json")
    parser.add_argument("--rows", type=int, default=arm.SCORE_ROWS, help="train rows [0, N) to score (default 49,000; smaller for proofs)")
    parser.add_argument("--wait", action="store_true", help="poll every 300 s (max 8 h) until both arms and result.json exist")
    parser.add_argument("--no-gate", action="store_true", help="proof only: no result.json; the reading is class 'no_gate'")
    args = parser.parse_args(argv)
    if not 0 < args.rows <= arm.TRAIN_ROWS:
        raise ValueError("--rows must lie inside the training rows [0, 500000)")
    if args.wait:
        wait_for_chain(args.root)
    started = time.perf_counter()
    train = Cohort(args.fixed, rt.load_shards(args), "train", rows=args.rows)
    norm = rt.normalization(train)  # same mean/std over all 500,000 training labels as train_c1_arm.py
    local = np.arange(args.rows)
    batches, truth = arm.score_batches(train, local), train.labels[local].astype(np.float64)
    m1 = load_m1(args.m1)
    slice_mae = {}
    for shape in ARMS:
        saved = torch.load(args.root / shape / "final_ema.pt", map_location="cpu", weights_only=False)
        if not np.allclose(saved["identity"]["task"]["norm"], norm, rtol=0, atol=1e-9):
            raise ValueError(f"{shape}: checkpoint label normalization differs from the training cohort's")
        back = arm.build_task_model(shape, device="cpu")
        back.load_state_dict(saved["model"], strict=True)
        t0 = time.perf_counter()
        pred = predict_cpu(m1, back.eval(), batches, norm)
        slice_mae[shape] = float((np.abs(pred.astype(np.float64) - truth) * 1000.0).mean())
        print(f"SLICE {shape} mae_meV={slice_mae[shape]:.3f} rows={args.rows} seconds={time.perf_counter() - t0:.1f}", flush=True)
        del back, saved
    slice_json = dict(rows=[0, args.rows], eval="final EMA, eval mode, K=1, fp32, pure 2D, CPU", mae_meV=slice_mae,
                      norm=list(norm), m1_checkpoint_sha256=sha256_file(args.m1), seconds=time.perf_counter() - started)
    (args.root / "train_slice.json").write_text(json.dumps(slice_json, indent=1) + "\n", encoding="utf-8")
    live = {shape: tail_metric(args.root / shape, norm[1]) for shape in ARMS}
    train_pct, train_eval_pct = pct(live["big"], live["control"]), pct(slice_mae["big"], slice_mae["control"])
    reading = dict(train_pct=train_pct, train_eval_pct=train_eval_pct, fit_threshold_pct=FIT_PCT, live_train_tail_meV=live,
                   slice_mae_meV=slice_mae, slice_rows=[0, args.rows])
    if args.no_gate:
        reading.update({"class": "no_gate", "trigger": "proof run, no gate result"})
    else:
        gate = json.loads((args.root / "result.json").read_text(encoding="utf-8"))
        dev = dict(control=gate["control_mae_meV"], big=gate["big_mae_meV"])
        delta = gate["delta_big_minus_control_meV"]
        klass, trigger = read_class(gate["verdict"], delta, train_pct, train_eval_pct)
        reading.update(verdict=gate["verdict"], delta_big_minus_control_meV=delta, ci95_meV=gate["ci95_meV"], dev_mae_meV=dev,
                       generalisation_gap_meV={s: dev[s] - slice_mae[s] for s in ARMS}, **{"class": klass, "trigger": trigger})
    (args.root / "reading.json").write_text(json.dumps(reading, indent=1) + "\n", encoding="utf-8")
    print("READING " + json.dumps(reading), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
