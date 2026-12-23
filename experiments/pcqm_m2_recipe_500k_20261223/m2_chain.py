"""One stage of one lane of the M2 recipe test (owner trainers; no shared file is edited).

  --stage m2 [--lambda-denoise X] [--clip Y]   stage2_train.py, backbone init seed 44, arm M2_sigma015, 50 passes,
                                               with the given distance-loss weight and/or gradient clip.
  --stage c1                                   back_passes.py, C1 20 passes, batch-order seed 42.
Other flags go to the trainers unchanged. Exit: 0 done, 2 paused.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLAR = HERE.with_name("pcqm_polar_h_replicate_500k_20261216") / "polar_chain.py"
BACK = HERE.with_name("pcqm_c1_passes40_500k_20261216") / "back_passes.py"
INIT_SEED = 44  # same as control member m2s44


def owner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patch_recipe(changes):
    """Override config keys of stage 2 and write them into the checkpoint identity."""
    import stage2_train
    load, task = stage2_train.load_config, stage2_train.Stage2Task

    def load_changed(stage):
        cfg = load(stage)
        unknown = [key for key in changes if key not in cfg]
        if unknown:
            raise ValueError(f"Unknown config keys {unknown}")
        print("M2_RECIPE " + json.dumps(dict(changes=changes, before={k: cfg[k] for k in changes})), flush=True)
        return dict(cfg, **changes)

    class RecipeTask(task):
        def identity(self):
            return dict(super().identity(), recipe=changes)

    stage2_train.load_config, stage2_train.Stage2Task = load_changed, RecipeTask


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("m2", "c1"), required=True)
    parser.add_argument("--lambda-denoise", type=float, help="stage m2: distance-loss weight (accepted recipe 1.0)")
    parser.add_argument("--clip", type=float, help="stage m2: gradient clip norm (accepted recipe 1.0)")
    parser.add_argument("--out", type=Path, required=True)
    args, rest = parser.parse_known_args(argv)
    chain = owner(POLAR, "polar_chain")
    chain.INIT_SEED = INIT_SEED if args.stage == "m2" else 42
    chain.patch(None)
    if args.stage == "m2":
        changes = {k: v for k, v in (("lambda_denoise", args.lambda_denoise), ("clip", args.clip)) if v is not None}
        if not changes:
            parser.error("stage m2 needs --lambda-denoise or --clip")
        patch_recipe(changes)
        import stage2_train
        return stage2_train.main(["--arm", "M2_sigma015", "--out", str(args.out), *rest])
    return owner(BACK, "back_passes").main(["--passes", "20", "--seed", "42", "--out", str(args.out), *rest])


if __name__ == "__main__":
    sys.exit(main())
