"""One stage of one lane of the same-platform independent-M2 replication, run by the owner trainers.

  --stage m2   polar_chain.py --stage m2: stage2_train.py arm M2_sigma015 (50 passes), backbone init --init-seed
  --stage c1   back_passes.py (backbone builder of polar_chain.py): exrbf_train.py arm C1_exrbf_frozen, 20 passes, batch-order seed --c1-seed, on the
               frozen M1 front (--m1) and this lane's own M2 (--m2)

--init-seed 42 is the accepted backbone init; 43, 44 and 45 change it. Every other flag goes to the trainers unchanged.
Exit: 0 done, 2 paused.
"""
import argparse
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLAR = HERE.with_name("pcqm_polar_h_replicate_500k_20261216") / "polar_chain.py"
BACK = HERE.with_name("pcqm_c1_passes40_500k_20261216") / "back_passes.py"
C1_PASSES = 20


def owner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("m2", "c1"), required=True)
    parser.add_argument("--init-seed", type=int, default=42, help="stage m2: backbone init seed")
    parser.add_argument("--c1-seed", type=int, default=42, help="stage c1: batch-order seed")
    args, rest = parser.parse_known_args(argv)
    chain = owner(POLAR, "polar_chain")
    if args.stage == "m2":
        return chain.main(["--stage", "m2", "--init-seed", str(args.init_seed), *rest])
    chain.INIT_SEED = 42
    chain.patch(None)  # models.bare_backbone() needs a recipe since U6; the M1 and M2 weights replace this init
    return owner(BACK, "back_passes").main(["--passes", str(C1_PASSES), "--seed", str(args.c1_seed), *rest])


if __name__ == "__main__":
    raise SystemExit(main())
