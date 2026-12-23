"""Local (RTX 5060) C1 at weight 0.1 for seeds 45 / 46 of the polar-H chain (protocol_addendum_1.md, part A).

  fast_run.py --compile -- c1_local.py --seed S [--probe] [--wall-seconds N] --out DIR     compiled by inductor
  c1_local.py --seed S --eager [--probe] [--wall-seconds N] --out DIR                        the owner's eager forward
Inputs are the replicate's retrieved lanes polar45 / polar46, pinned by file hash; the Kaggle runner is reused and
stays unchanged. --probe: 2048 / 512 rows, 2 passes, only to see that the forward builds. Exit: 0 done, 2 paused.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import c1_polar_lambda as kaggle  # noqa: E402  # engine before torch; owner folders on the path

LANES = Path("D:/molgap-artifacts/polar-h-replicate-20261216/out_resume")
OVERLAY = "D:/molgap-artifacts/polar-h-replicate-20261216/dataset/polar_h_550k.pt"
M1_SHA = {45: "d0a0bbfc42ab5310a7ab99c4b7cbb17448c670ca419298ef19e10377b07178e3",
          46: "6fc8f196428e1fd7f22c684c5cc86f2c648b288ab187c462cb6690359c7c1869"}
M2_SHA = {45: "7fcaddf06c52317aabf0ac722b5d9ca7f4aea6ec1fca7923123ccc4a96bbf566",
          46: "bcd9a7e87a8f4282c4ee441a1824a1445310746ae0f5fe59b37dc759e8703fd1"}


def lane(seed):
    """(M1, M2) files of a stored polar lane."""
    folder = next(LANES.glob(f"s{seed}/*/polar{seed}"))
    return folder / "B/M1_molmean/final_ema.pt", folder / "A/M2_sigma015/final_ema.pt"


def short_run():
    ex = kaggle.exrbf_train  # rows= only shortens num_rows; the full-cohort H counts are still asserted
    cohort_class, config = ex.Cohort, ex.train_config

    def short(fixed, shards, role):
        rows = dict(train=2048, development=512)[role]
        cohort = cohort_class(fixed, shards, role, rows=rows)
        if role == "development":
            cohort.labels = cohort.labels[:rows]
        return cohort

    ex.Cohort, ex.train_config = short, lambda: dict(config(), passes=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--seed", type=int, choices=sorted(M1_SHA), required=True)
    parser.add_argument("--eager", action="store_true", help="owner forward, not compiled (run without fast_run.py)")
    parser.add_argument("--probe", action="store_true")
    args, rest = parser.parse_known_args(argv)
    kaggle.M1_SHA.update(M1_SHA)
    kaggle.stack_chain.M2_SHA.update(M2_SHA)
    if args.probe:
        short_run()
    m1, m2 = lane(args.seed)
    if not args.eager:
        return kaggle.main(["--seed", str(args.seed), "--polar-h", OVERLAY, "--m1", str(m1), "--m2", str(m2), *rest])
    ex, rt, chain = kaggle.exrbf_train, kaggle.rt, kaggle.stack_chain
    if ex.train_config().get("fast_backbone"):
        raise ValueError("--eager runs without fast_run.py")
    kaggle.polar_chain.INIT_SEED = args.seed
    kaggle.polar_chain.patch(None)
    chain.add_hydrogens(Path(OVERLAY))
    rt.CHECKPOINTS["m1"], rt.CHECKPOINTS["m2"] = (str(m1), M1_SHA[args.seed]), (str(m2), M2_SHA[args.seed])
    config = ex.train_config
    ex.train_config = lambda: dict(config(), polar_h=chain.OVERLAY_SHA, lambda_denoise=kaggle.LAMBDA_DENOISE)
    print(f"C1_POLAR_LAMBDA seed={args.seed} lambda_denoise={kaggle.LAMBDA_DENOISE} EAGER_LOCAL", flush=True)
    return ex.main(["--arm", "C1_exrbf_frozen", "--m1", str(m1), "--m2", str(m2), *rest])


if __name__ == "__main__":
    raise SystemExit(main())
