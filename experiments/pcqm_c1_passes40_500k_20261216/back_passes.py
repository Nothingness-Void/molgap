"""One C1 back-end run on a frozen front with a chosen pass count. The recipe is exrbf_train's C1 arm; only
--passes and --seed replace train_config.json values (the seed drives batch order; head init stays fixed by the owner).

  back_passes.py --passes 40 --seed 42 --m1 F1 --m2 F2 --out DIR [--polar-h OVERLAY] <exrbf_train data flags>

--polar-h adds explicit N-H, O-H and S-H nodes and needs a front trained with them. Exit: 0 done, 2 paused.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWNER = HERE.parent / "pcqm_polar_h_replicate_500k_20261216" / "polar_chain.py"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--passes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--m1", type=Path, required=True, help="frozen front weights")
    parser.add_argument("--m2", type=Path, required=True, help="pretrained back init weights")
    parser.add_argument("--out", required=True)
    parser.add_argument("--polar-h", type=Path, help="overlay file; omit for the heavy-atom front")
    args, rest = parser.parse_known_args(argv)

    spec = importlib.util.spec_from_file_location("polar_chain", OWNER)
    chain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chain)  # imports engine first, then torch

    import exrbf_train
    import sidecar
    import torch

    if args.polar_h is not None:
        overlay = torch.load(args.polar_h, map_location="cpu", weights_only=False)
        if overlay["format"] != "molgap-polar-h-overlay-v1" or overlay["rows"] != 550000:
            raise ValueError(f"Unexpected polar-H overlay: {args.polar_h}")
        load = sidecar.Cohort.__init__

        def load_with_polar_h(self, *a, **k):
            load(self, *a, **k)
            chain.add_polar_h(self, overlay)

        sidecar.Cohort.__init__ = load_with_polar_h

    original = exrbf_train.train_config
    exrbf_train.train_config = lambda: dict(original(), passes=args.passes, seed=args.seed)
    for role, path in (("m1", args.m1), ("m2", args.m2)):
        exrbf_train.rt.CHECKPOINTS[role] = (str(path), exrbf_train.sha256_file(path))
    print(f"BACK_PASSES passes={args.passes} seed={args.seed} polar_h={args.polar_h is not None} "
          f"m1={exrbf_train.rt.CHECKPOINTS['m1'][1][:12]} m2={exrbf_train.rt.CHECKPOINTS['m2'][1][:12]}", flush=True)
    return exrbf_train.main(["--arm", "C1_exrbf_frozen", "--m1", str(args.m1), "--m2", str(args.m2),
                             "--out", args.out, *rest])


if __name__ == "__main__":
    raise SystemExit(main())
