"""The adopted polar-H C1 (distance-denoise weight 0.1, compiled) behind a `polar-hreg` front, seeds 45 / 46.

  fast_run.py --compile -- c1.py --seed S --front front_ema.pt [--probe] [exrbf_train data flags] --out DIR
Runner, stored polar M2 and overlay are those of pcqm_c1_polar_lambda_500k_20261223/c1_local.py, the comparator; only
the front differs. --probe: 2048 / 512 rows, 2 passes. Exit: 0 done, 2 paused.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("pcqm_c1_polar_lambda_500k_20261223")))
sys.dont_write_bytecode = True

import c1_local  # noqa: E402  # engine before torch; stored lanes, hashes, the C1 runner as `kaggle`

import torch  # noqa: E402

import sidecar  # noqa: E402

kaggle = c1_local.kaggle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--seed", type=int, choices=sorted(c1_local.M1_SHA), required=True)
    parser.add_argument("--front", type=Path, required=True, help="that seed's exported polar-hreg front")
    parser.add_argument("--probe", action="store_true")
    args, rest = parser.parse_known_args(argv)
    identity = torch.load(args.front, map_location="cpu", weights_only=False)["identity"]["task"]  # engine: cfg + task
    wanted = dict(h_weight=1.0, init_seed=args.seed, polar_h=kaggle.stack_chain.OVERLAY_SHA)
    found = {key: identity.get(key) for key in wanted}
    if found != wanted:
        raise ValueError(f"Not this seed's polar-hreg front: {found}")
    kaggle.M1_SHA.update(c1_local.M1_SHA)  # argparse choices of the runner
    kaggle.M1_SHA[args.seed] = sidecar.sha256_file(args.front)  # the new front replaces the stored polar M1
    kaggle.stack_chain.M2_SHA.update(c1_local.M2_SHA)
    if args.probe:
        c1_local.short_run()
    m2 = c1_local.lane(args.seed)[1]
    return kaggle.main(["--seed", str(args.seed), "--polar-h", c1_local.OVERLAY, "--m1", str(args.front),
                        "--m2", str(m2), *rest])


if __name__ == "__main__":
    raise SystemExit(main())
