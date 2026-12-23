"""Frozen front swap, inference only (protocol_addendum_1.md part B). Dev rows [501000, 550000); submit through local_sched.

  swap.py [--out result_swap.json]
A = polar C1 + full front, B = polar C1 + half front, C = stack C1 + half front, D = stack C1 + full front.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("score_kaggle", HERE / "score.py")
kaggle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kaggle)
stack, err = kaggle.stack, kaggle.err
RETRIEVED = stack.WORK / "retrieved"
OVERLAY = stack.REPLICATE / "dataset/polar_h_550k.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    stack.setup()  # engine before torch; eager forward
    sys.path.insert(0, str(stack.HERE))
    import arms
    import runtime as rt
    import sidecar
    import stack_chain
    import torch
    from molgap.router import block_bootstrap_widest

    stack_chain.add_hydrogens(OVERLAY)
    paths = argparse.Namespace(**{k: Path(v) for k, v in stack_chain.engine.LOCAL.items()})
    batches = list(rt.Batches(sidecar.Cohort(paths.fixed, rt.load_shards(paths), "development"), 256))
    offset = int(stack.ROWS[0]) - 500_000
    errors, mae = {k: [] for k in "ABCD"}, {}
    for seed in (43, 44):
        a, b, c = stack.replicate_lane(seed, "polar")
        front, c1 = stack.stack_lane(RETRIEVED, seed)
        shell = a / "final_ema.pt"  # architecture only; every weight of the back comes from its C1 file
        fronts = dict(full=lambda: rt.load_ema("m1", b / "final_ema.pt"),
                      half=lambda: arms.load_model("half", front / "final_ema.pt").core)
        cells = dict(A=(c, "full"), B=(c, "half"), C=(c1, "half"), D=(c1, "full"))
        truth = stack.dev(c)[2]
        mae[seed] = {}
        for cell, (back, which) in cells.items():
            norm = tuple(stack.read(back / "gate3_cloud.json")["task"]["norm"])
            torch.cuda.empty_cache()
            pred = stack.predict(fronts[which](), back / "final_ema.pt", shell, norm, batches)[offset:]
            errors[cell].append(err((stack.ROWS, pred, truth)))
            mae[seed][cell] = round(float(errors[cell][-1].mean()), 3)
            print(f"SWAP s{seed} {cell} {back.parent.parent.name} + {which}: {mae[seed][cell]} meV", flush=True)
        for cell, back in (("A", c), ("C", c1)):
            stored = float(err(stack.dev(back)).mean())
            print(f"SWAP s{seed} {cell} stored {stored:.3f}", flush=True)
            mae[seed][f"{cell}_stored"] = round(stored, 3)
    reproduced = all(abs(m[x] - m[f"{x}_stored"]) <= 0.05 for m in mae.values() for x in "AC")
    mean = {k: np.mean(v, axis=0) for k, v in errors.items()}

    def interval(d):
        ci = block_bootstrap_widest(d, stack.ROWS, sizes=(500, 1000, 2000))["ci95"]
        return dict(delta_meV=round(float(d.mean()), 3), ci95_meV=[round(float(v), 3) for v in ci])

    d1, d2 = mean["B"] - mean["A"], mean["C"] - mean["D"]
    values = dict(d1_half_minus_full_polar_c1=interval(d1), d2_half_minus_full_stack_c1=interval(d2),
                  q_front=interval((d1 + d2) / 2), mismatch=interval((d1 - d2) / 2), gap_G=interval(mean["C"] - mean["A"]))
    q, gap = values["q_front"], values["gap_G"]["delta_meV"]
    if not reproduced:
        verdict = "NO_READING"
    elif d1.mean() > 0 and d2.mean() > 0 and q["ci95_meV"][0] > 0 and q["delta_meV"] >= gap / 2:
        verdict = "FRONT_LOST_IT"
    elif q["ci95_meV"][1] < gap / 2:
        verdict = "FRONT_NOT_THE_CAUSE"
    else:
        verdict = "PARTLY_OR_UNCLEAR"
    result = dict(verdict=verdict, reproduced=reproduced, mae_meV=mae, **values)
    text = json.dumps(result, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
