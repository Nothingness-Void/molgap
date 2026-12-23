"""One stage of one lane: a 35-pass 253-bin front, or a C1 back behind it. Run by the owner trainers.

  --stage m1   train.py --arm fine of pcqm_stage1_ceiling_push_20261211, 35 passes, backbone init --init-seed -> <out>/fine/
  --stage c1   back_passes.py, 20 passes, seed 42, on this lane's front (--m1) and a mounted M2 (--m2) -> <out>/C1_exrbf_frozen/

The back reads the front's 253 probabilities summed to the 64 bins of the controls (arms.coarse), as c1_fine.py does.
Exit: 0 done, 2 paused.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1]
CEILING = EXPERIMENTS / "pcqm_stage1_ceiling_push_20261211"
sys.dont_write_bytecode = True
C1_PASSES, SEED = 20, 42


def owner(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("m1", "c1"), required=True)
    parser.add_argument("--init-seed", type=int, help="stage m1: backbone init seed")
    parser.add_argument("--m1", type=Path, help="stage c1: this lane's front")
    parser.add_argument("--m2", type=Path, help="stage c1: mounted pretrained back")
    args, rest = parser.parse_known_args(argv)
    chain = owner(EXPERIMENTS / "pcqm_polar_h_replicate_500k_20261216/polar_chain.py", "polar_chain")  # engine before torch
    sys.path.insert(0, str(CEILING))
    if args.stage == "m1":
        if args.init_seed is None:
            parser.error("stage m1 needs --init-seed")
        chain.INIT_SEED = args.init_seed
        chain.patch(None)
        return owner(CEILING / "train.py", "ceiling_train").main(["--arm", "fine", "--passes", str(chain.M1_PASSES), *rest])

    chain.INIT_SEED = SEED  # the constructor needs one; both checkpoints overwrite these weights
    chain.patch(None)
    import arms
    import exrbf_train as X

    saved = X.torch.load(args.m1, map_location="cpu", weights_only=False)
    if saved.get("passes") != chain.M1_PASSES or saved["identity"]["task"]["arm"] != "fine":
        raise ValueError(f"Not a {chain.M1_PASSES}-pass 253-bin front: {args.m1}")
    accepted = X.rt.accepted_model

    def load_model(role, path):
        if role != "m1":
            return accepted(role, path)
        model = arms.load_model("fine", path).eval().requires_grad_(False)
        object.__setattr__(model, "backbone", model.core.backbone)
        return model

    @X.torch.no_grad()
    def pair_log_probs(m1, batch, indices):
        return arms.coarse(m1(batch, *indices)[0].softmax(-1)).log()

    X.rt.accepted_model, X.pair_log_probs = load_model, pair_log_probs
    return owner(EXPERIMENTS / "pcqm_c1_passes40_500k_20261216/back_passes.py", "back_passes").main(
        ["--passes", str(C1_PASSES), "--seed", str(SEED), "--m1", str(args.m1), "--m2", str(args.m2), *rest])


if __name__ == "__main__":
    raise SystemExit(main())
