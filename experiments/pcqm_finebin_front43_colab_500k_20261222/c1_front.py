"""Train one C1 back behind a frozen seed-43 front: c1_front.py --front fine|base --front-ckpt F <exrbf_train args>.

Same as c1_fine.py of pcqm_stage1_ceiling_push_20261211, with the front as an argument. --smoke cuts the data (crash check).
"""
import argparse
import importlib.util
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path[:0] = [str(EXPERIMENTS / n) for n in ("pcqm_stage1_ceiling_push_20261211", "pcqm_tgt_stage3_exrbf_500k_20261206",
                                               "pcqm_tgt_neural_dist_500k_20261204")] + [str(EXPERIMENTS.parent / "src")]
import exrbf_train as X  # noqa: E402
import arms  # noqa: E402
import sidecar  # noqa: E402


def patch_backbone():
    """Today's constructor needs an init seed; 42 is the old fixed value and the checkpoints overwrite these weights."""
    spec = importlib.util.spec_from_file_location("polar_chain", EXPERIMENTS / "pcqm_polar_h_replicate_500k_20261216/polar_chain.py")
    chain = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chain)
    chain.INIT_SEED = 42
    chain.patch(None)


def smoke_cut(rows):
    load = sidecar.Cohort.__init__

    def cut(self, *args, **kwargs):
        load(self, *args, rows=rows if args[2] == "train" else 512, **kwargs)
        self.labels = self.labels[:self.num_rows]

    sidecar.Cohort.__init__ = cut


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--front", choices=("fine", "base"), required=True)
    parser.add_argument("--front-ckpt", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args, rest = parser.parse_known_args()
    patch_backbone()
    accepted = X.rt.accepted_model

    def load_model(role, path):
        if role != "m1":
            return accepted(role, path)
        model = arms.load_model(args.front, args.front_ckpt).eval().requires_grad_(False)
        object.__setattr__(model, "backbone", model.core.backbone)
        return model

    @X.torch.no_grad()
    def pair_log_probs(m1, batch, indices):
        logits, _ = m1(batch, *indices)
        return arms.coarse(logits.softmax(-1)).log() if args.front == "fine" else logits.log_softmax(-1)

    X.rt.accepted_model, X.pair_log_probs = load_model, pair_log_probs
    if args.smoke:
        smoke_cut(12_800)
        recipe = dict(X.train_config(), passes=2)
        X.train_config = lambda: dict(recipe)
    return X.main([*rest, "--arm", "C1_exrbf_frozen"])


if __name__ == "__main__":
    raise SystemExit(main())
