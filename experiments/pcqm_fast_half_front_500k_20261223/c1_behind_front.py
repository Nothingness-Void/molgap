"""Stage 2: the unchanged eager C1 finetune (pcqm_back_front_pair_500k_20261223/half_c1.py) behind stage 1's front.

  c1_behind_front.py --front DIR/half/final_ema.pt --front-seed S --m2 M2.pt --out DIR <exrbf_train data flags>
half_c1 accepts only the stored front's file hash; this checks that the given file is the finished stage-1 front of
seed S and hands half_c1 that file's hash. Nothing else changes: stored M2, C1 seed 42, eager FP32, 20 passes.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HALF_C1 = HERE.with_name("pcqm_back_front_pair_500k_20261223") / "half_c1.py"
FRONT_PASSES = 60


def check_front(front, seed, passes=FRONT_PASSES):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # engine sets it before torch; so do we
    import torch

    done = json.loads((front.parent / "completion.json").read_text(encoding="utf-8"))
    identity = torch.load(front, map_location="cpu", weights_only=False)["identity"]
    found = dict(completed=done["completed"], arm=identity["arm"], passes=identity["passes"], seed=identity["seed"],
                 init_seed=identity.get("init_seed"), fast_backbone=identity.get("fast_backbone"))
    want = dict(completed=passes, arm="half", passes=passes, seed=seed, init_seed=seed, fast_backbone="compile")
    if done["status"] != "COMPLETE" or found != want:
        raise ValueError(f"Not the finished stage-1 front: {found}, want {want}")


def load_half_c1():
    if "half_c1" not in sys.modules:
        spec = importlib.util.spec_from_file_location("half_c1", HALF_C1)
        sys.modules["half_c1"] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return sys.modules["half_c1"]


def main(argv=None, passes=FRONT_PASSES):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--front", type=Path, required=True)
    parser.add_argument("--front-seed", type=int, required=True)
    args, rest = parser.parse_known_args(argv)
    front = args.front.resolve()
    check_front(front, args.front_seed, passes)
    half_c1 = load_half_c1()
    half_c1.HALF_SHA = hashlib.sha256(front.read_bytes()).hexdigest()  # its load_model reads this global
    print(f"STAGE1_FRONT sha256={half_c1.HALF_SHA} seed={args.front_seed}", flush=True)
    return half_c1.main(["--front", str(front), *rest])


if __name__ == "__main__":
    raise SystemExit(main())
