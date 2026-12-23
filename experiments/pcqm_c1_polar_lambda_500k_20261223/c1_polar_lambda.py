"""C1 only, on the stored polar-H M1 and M2 of one seed, with the distance-denoise loss weight 0.1 instead of 0.5.

  fast_run.py --compile -- c1_polar_lambda.py --seed S --polar-h OVERLAY --m1 M1.pt --m2 M2.pt [--ready-file F]
              <exrbf_train data flags> --out DIR                                                   -> DIR/C1_exrbf_frozen/
M1 (35 passes) and M2 are the polar lanes of pcqm_polar_h_replicate_500k_20261216, pinned by file hash. Against that
lane's C1 two things change: the weight and the compiled forward. C1 seed 42, batch 256, 20 passes. Exit: 0 done,
2 paused.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.with_name("pcqm_stack_polar_half_500k_20261223")))

import stack_chain  # noqa: E402  # engine before torch; add_hydrogens (with count check), M2 file hashes

import torch  # noqa: E402

import engine  # noqa: E402
import exrbf_train  # noqa: E402
import fast_backbone  # noqa: E402
import polar_chain  # noqa: E402
import runtime as rt  # noqa: E402

LAMBDA_DENOISE = 0.1
M1_PASSES = 35
M1_SHA = {43: "2f560c602a218f0348c86b7c1cb41f7b36b6394b1f31a826c7da97bc8680cb81",  # replicate lane polar, B
          44: "2f77e4b1f8efea09bb2a0ea4c8474abea7a2bf3ad01e7062a038f5f0740a9d72"}  # replicate lane polar44, B


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--seed", type=int, choices=sorted(M1_SHA), required=True, help="seed of the stored polar lane")
    parser.add_argument("--polar-h", type=Path, required=True, help="molgap-polar-h-overlay-v1 file")
    parser.add_argument("--m1", type=Path, required=True, help="that lane's 35-pass front, final_ema.pt")
    parser.add_argument("--m2", type=Path, required=True, help="that lane's M2, final_ema.pt")
    parser.add_argument("--ready-file", type=Path, help="written once both cohorts are built")
    args, rest = parser.parse_known_args(argv)
    if exrbf_train.train_config().get("fast_backbone") != "compile":
        raise ValueError("Run through fast_run.py --compile")
    if torch.load(args.m1, map_location="cpu", weights_only=False)["passes"] != M1_PASSES:
        raise ValueError(f"The front does not have {M1_PASSES} passes")
    polar_chain.INIT_SEED = args.seed  # as in the replicate; every M1 / M2 weight then comes from the pinned files
    polar_chain.patch(None)  # seeded bare backbone only; the H nodes are added once, below
    stack_chain.add_hydrogens(args.polar_h)
    if args.ready_file:  # the other lane's data build waits for this
        run = engine.Engine.run

        def ready_then_run(self, *a, **k):
            args.ready_file.write_text("ready", encoding="utf-8")
            return run(self, *a, **k)

        engine.Engine.run = ready_then_run
    rt.CHECKPOINTS["m1"] = (str(args.m1), M1_SHA[args.seed])  # accepted_model checks these file hashes
    rt.CHECKPOINTS["m2"] = (str(args.m2), stack_chain.M2_SHA[args.seed])
    config = exrbf_train.train_config  # already carries the fast_backbone tag of fast_run
    exrbf_train.train_config = lambda: dict(config(), polar_h=stack_chain.OVERLAY_SHA, lambda_denoise=LAMBDA_DENOISE)
    print(f"C1_POLAR_LAMBDA seed={args.seed} lambda_denoise={LAMBDA_DENOISE}", flush=True)
    code = exrbf_train.main(["--arm", "C1_exrbf_frozen", "--m1", str(args.m1), "--m2", str(args.m2), *rest])
    print(f"COMPILE unique_graphs={fast_backbone.compile_count()}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
