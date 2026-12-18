"""Job 2 (GPU): C1' = the recipe of the c1@fine back with M2' (job 1) as the init; then predict and score.

The recipe is exrbf_train.py arm C1_exrbf_frozen (frozen M1_molmean front, train_config.json seed 42, 20 passes).
Then C1' x fine-front predictions on dev rows (predict_dev.py) and the gate (score_gate.py).
Rerun the same command to resume. Exit: 0 done, 2 paused, 3 not started, 4 stopped by the guard.
"""
import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import indep_common as common  # noqa: E402
import exrbf_train as ex  # noqa: E402
import predict_dev  # noqa: E402
import score_gate  # noqa: E402
import torch  # noqa: E402


class C1Engine(common.Guarded, ex.ExpectedEngine):
    pass


def m2_prime(root):
    """The finished job-1 checkpoint; refuses a proof run, a partial run or another seed."""
    run = root / "m2" / "M2_sigma015"
    status = json.loads((run / "completion.json").read_text(encoding="utf-8"))["status"]
    identity = torch.load(run / "final_ema.pt", map_location="cpu", weights_only=False)["identity"]
    found = (status, identity.get("backbone_init_seed"), identity["task"]["arm"], identity["passes"], identity["rows"])
    if found != ("COMPLETE", common.INIT_SEED, "M2_sigma015", 50, None):
        raise ValueError(f"{run} is not the finished M2': {found}")
    return run / "final_ema.pt"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, type=Path, help="reads <root>/m2; writes <root>/c1, preds, result.json")
    parser.add_argument("--wall-seconds", type=float, default=0)
    args = parser.parse_args(argv)
    m2 = m2_prime(args.root)
    common.require_free_vram()
    ex.rt.CHECKPOINTS["m2"] = (str(m2), ex.sha256_file(m2))  # the trainer's accepted-M2 hash check now pins M2'
    ex.ExpectedEngine = C1Engine
    code = ex.main(["--arm", "C1_exrbf_frozen", "--m2", str(m2), "--out", str(args.root / "c1"),
                    "--wall-seconds", str(args.wall_seconds)])
    if code:
        return common.EXIT_GUARD if common.Guarded.tripped else code
    gc.collect()  # the trainer's data and models go before the predictor child needs host RAM and the card
    torch.cuda.empty_cache()
    preds = args.root / "preds"
    back = args.root / "c1" / "C1_exrbf_frozen" / "final_ema.pt"
    code = predict_dev.main(["--back", str(back), "--out", str(preds), "--device", "cuda"])
    return code or score_gate.main(["--candidate", str(preds / predict_dev.NAME), "--out", str(args.root / "result.json")])


if __name__ == "__main__":
    raise SystemExit(main())
