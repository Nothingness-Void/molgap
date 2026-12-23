"""Train one 64-bin control back: the accepted C1 recipe (exrbf_train.py, as c1_seed.py runs it) with a chosen seed.

  train_control.py --seed 44 --out DIR [--smoke-rows N --passes P]

M1, M2 and data are the trainer's accepted local defaults (hash-checked there). The only additions are the host-RAM floor and
the card limit from interp_train.py. --smoke-rows cuts the data for a crash check. Rerun to resume. Exit: 0 done, 2 paused.
"""
import argparse
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(EXPERIMENTS / n) for n in ("pcqm_tgt_stage3_exrbf_500k_20261206", "pcqm_tgt_neural_dist_500k_20261204",
                                               "pcqm_interp_train_500k_20261221")] + [str(EXPERIMENTS.parent / "src")]
import exrbf_train as X  # noqa: E402
import interp_train as guards  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, choices=(44, 45), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke-rows", type=int)
    parser.add_argument("--passes", type=int, help="smoke only")
    parser.add_argument("--wall-seconds", default="0")
    args = parser.parse_args(argv)
    if args.passes and not args.smoke_rows:
        parser.error("--passes needs --smoke-rows")
    chain = guards.owner(EXPERIMENTS / "pcqm_polar_h_replicate_500k_20261216" / "polar_chain.py", "polar_chain")
    chain.INIT_SEED = 42
    chain.patch(None)  # today's constructor needs an init seed; 42 is the old fixed value and both checkpoints overwrite it
    guards.install_watchdog()
    X.torch.cuda.set_per_process_memory_fraction(0.9)
    if args.smoke_rows:
        guards.install_smoke_cut(args.smoke_rows)
    recipe = X.train_config()
    recipe.update(seed=args.seed, **({"passes": args.passes} if args.passes else {}))
    X.train_config = lambda: dict(recipe)
    return X.main(["--arm", "C1_exrbf_frozen", "--out", str(args.out), "--wall-seconds", args.wall_seconds])


if __name__ == "__main__":
    raise SystemExit(main())
