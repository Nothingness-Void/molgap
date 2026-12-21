"""Score one member's final C1 EMA on the tail holdout with the registered scorer, unchanged but for the backbone builder.

Same arguments as the frozen protocol; this wrapper only applies tgt_compat.install(42) (the registered builder fails since U6)
and then calls eval_tail_holdout_tgt.main. Weights are loaded with strict=True, so the builder seed cannot change a prediction.
  platforms/local/run.py --script experiments/pcqm_full_indep_members_colab_20261219/eval_member_tail.py -- --arm stage3_c1 ...
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tgt_compat  # noqa: E402

tgt_compat.install(tgt_compat.REGISTERED_INIT_SEED)
import eval_tail_holdout_tgt as scorer  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(scorer.main(sys.argv[1:]))
