"""Stage 1: the stored half front's recipe (train.py --arm half, 60 passes) under the compiled FP32 fast forward.

  front_half.py --seed S [train.py data flags] --out DIR        writes DIR/half/; exit 0 done, 2 paused
Differences from the stored run, all deliberate: compiled forward; the backbone init follows --seed (arms.CompactTGTNet
hardcodes 42; at seed 42 the initial weights are bit-identical); dev metrics are logged every pass, so pass_seconds is a
full pass (monitoring only: no weight and no choice depends on it). --eager is the local comparison switch.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.with_name(n)) for n in ("pcqm_fast_backbone_500k_20261223",
                "pcqm_tgt_stage3_exrbf_500k_20261206", "pcqm_stage1_ceiling_push_20261211")]

import runtime as rt  # noqa: E402  # engine before torch; adds the neural-dist folder and this checkout's src

import torch  # noqa: E402

import arms  # noqa: E402
import engine  # noqa: E402
import fast_backbone  # noqa: E402


def seed_backbone(seed):
    """CompactTGTNet seeds 42 and then builds BondLocalGPTrans inside fork_rng; reseed there, so every backbone draw
    (the blocks included) follows `seed`."""
    build = arms.BondLocalGPTrans

    def seeded(*args, **kwargs):
        torch.random.default_generator.manual_seed(seed)
        return build(*args, **kwargs)

    arms.BondLocalGPTrans = seeded


def setup(seed, compiled=True):
    """Apply the three changes and return the owner's train module."""
    fast_backbone.supply_registered_seed()
    if compiled:
        fast_backbone.enable("inductor")
    seed_backbone(seed)
    load = engine.load_config
    tag = "compile" if compiled else "eager"
    engine.load_config = lambda stage: dict(load(stage), fast_backbone=tag, init_seed=seed)
    import train  # after the patch: it binds load_config at import

    evaluate = train.Task.evaluate  # the owner evaluates every 10th pass and the last one

    def every_pass(task):
        runner = task.engine
        config, runner.cfg = runner.cfg, dict(runner.cfg, passes=runner.completed + 1)
        try:
            return evaluate(task)
        finally:
            runner.cfg = config

    train.Task.evaluate = every_pass
    return train


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--eager", action="store_true")
    args, rest = parser.parse_known_args(argv)
    train = setup(args.seed, not args.eager)
    code = train.main(["--arm", "half", "--seed", str(args.seed), *rest])
    if not args.eager:
        print(f"COMPILE unique_graphs={fast_backbone.compile_count()}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
