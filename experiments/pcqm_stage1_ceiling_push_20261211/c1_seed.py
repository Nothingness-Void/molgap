"""C1 finetune (accepted Expected-RBF recipe) with a chosen seed: python c1_seed.py --seed 43 <exrbf_train args>."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXRBF = HERE.parent / "pcqm_tgt_stage3_exrbf_500k_20261206"
sys.path[:0] = [str(EXRBF), str(HERE.parent / "pcqm_tgt_neural_dist_500k_20261204"), str(HERE.parents[1] / "src")]
sys.dont_write_bytecode = True

import exrbf_train as X  # noqa: E402

args = sys.argv[1:]
seed = int(args[args.index("--seed") + 1])
del args[args.index("--seed"):args.index("--seed") + 2]
base = X.train_config
X.train_config = lambda: {**base(), "seed": seed}
sys.exit(X.main(args))
