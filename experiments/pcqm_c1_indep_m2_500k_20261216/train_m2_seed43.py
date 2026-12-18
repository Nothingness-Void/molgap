"""Job 1 (GPU): M2' = the accepted M2_sigma015 recipe with ONE change, the backbone init seed (43, not 42).

The recipe is stage2_train.py --arm M2_sigma015 (train_config.json seed 42, 50 passes, 500K rows, batch 256, FP32).
Writes <out>/M2_sigma015/ like stage2_train.py. Rerun the same command to resume.
Exit: 0 done, 2 paused, 3 not started (under 4 GB VRAM free), 4 stopped by the pass-time / VRAM guard.
Other flags go to stage2_train.py (--wall-seconds, --rows, --passes).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import indep_common as common  # noqa: E402
import engine  # noqa: E402
import stage2_train  # noqa: E402


class M2Engine(common.Guarded, engine.Engine):
    pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output root; the run goes to <out>/M2_sigma015")
    args, rest = parser.parse_known_args(argv)
    common.require_free_vram()
    recipe = stage2_train.load_config
    stage2_train.load_config = lambda stage: dict(recipe(stage), backbone_init_seed=common.INIT_SEED)  # into identity
    stage2_train.Engine = M2Engine
    common.patch_backbone(common.INIT_SEED)
    code = stage2_train.main(["--arm", "M2_sigma015", "--out", args.out, *rest])
    return common.EXIT_GUARD if common.Guarded.tripped else code


if __name__ == "__main__":
    raise SystemExit(main())
