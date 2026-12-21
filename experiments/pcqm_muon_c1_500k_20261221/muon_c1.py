"""C1 back-end run on a frozen front with the K1 batched Muon optimiser (the only change against the matched control).

  muon_c1.py --m1 F1 --m2 F2 --out DIR [--init-seed 42] [--smoke-rows N] <exrbf_train data flags>

Runs experiments/pcqm_c1_passes40_500k_20261216/back_passes.py (20 passes, batch-order seed 42, as the controls) with one
hook: the engine's fused AdamW is replaced by `BatchedMuonAdamW` and `parameter_groups` of the archived K1 module
(git tag pre-infra-slim-20261209, src/molgap/k1_muon.py, loaded unchanged and hashed into the resume identity): 2D weights of
nn.Linear outside `head` get Muon (momentum 0.95, Newton-Schulz 5 steps, RMS-matched step so lr 2.75e-4 and decoupled wd 0.05
keep their control values), except the gap output stack `backbone.readout.*`, moved to AdamW here (review finding B1);
embeddings, norms, biases, convolutions, `head` and the readout stay AdamW. Watchdog and smoke cut come
from the interpolated-distance experiment's wrapper. Exit: 0 done, 2 paused.
"""
import argparse
import hashlib
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
TAG, MODULE = "pre-infra-slim-20261209", "src/molgap/k1_muon.py"
READOUT = "backbone.readout."


def install_muon():
    import exrbf_train as ex
    import torch

    source = subprocess.check_output(["git", "show", f"{TAG}:{MODULE}"], cwd=HERE)
    k1 = types.ModuleType("k1_muon")
    exec(compile(source.decode("utf-8"), f"{TAG}:{MODULE}", "exec"), k1.__dict__)
    adamw, init, identity = torch.optim.AdamW, ex.ExpectedEngine.__init__, ex.ExpectedTask.identity

    def init_with_muon(self, task, cfg, out):  # the optimiser must exist before the parent resumes its state
        def build(groups, lr, weight_decay, fused):
            groups = k1.parameter_groups(task.model, weight_decay)
            keep = [n.startswith(READOUT) for n in groups[0]["param_names"]]  # the gap output stack is this model's head
            for key in ("param_names", "params"):
                groups[1][key] += [v for v, k in zip(groups[0][key], keep) if k]
                groups[0][key] = [v for v, k in zip(groups[0][key], keep) if not k]
            print("MUON groups " + " ".join(f"{g['algorithm']}={len(g['params'])} tensors/{sum(p.numel() for p in g['params'])}"
                                            for g in groups), flush=True)
            return k1.BatchedMuonAdamW(groups, lr=lr, weight_decay=weight_decay)

        torch.optim.AdamW = build
        try:
            init(self, task, cfg, out)
        finally:
            torch.optim.AdamW = adamw

    ex.ExpectedEngine.__init__ = init_with_muon
    optimizer = dict(name="k1-batched-muon", tag=TAG, adamw_prefix=READOUT, source_sha256=hashlib.sha256(source).hexdigest(), policy=k1.MUON_POLICY)
    ex.ExpectedTask.identity = lambda self: dict(identity(self), optimizer=optimizer)  # a resume under another optimiser must fail


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--m1", type=Path, required=True)
    parser.add_argument("--m2", type=Path, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--init-seed", type=int, default=42)
    parser.add_argument("--passes", type=int, default=20, help="smoke only")
    parser.add_argument("--smoke-rows", type=int)
    args, rest = parser.parse_known_args(argv)
    import interp_train as shared  # watchdog, smoke cut and module loader of the interpolated-distance wrapper
    chain = shared.owner(EXPERIMENTS / "pcqm_polar_h_replicate_500k_20261216" / "polar_chain.py", "polar_chain")
    chain.INIT_SEED = args.init_seed
    chain.patch(None)  # models.bare_backbone() needs a recipe; weights are overwritten by both checkpoints
    install_muon()
    shared.install_watchdog()
    if args.smoke_rows:
        shared.install_smoke_cut(args.smoke_rows)
    back = shared.owner(EXPERIMENTS / "pcqm_c1_passes40_500k_20261216" / "back_passes.py", "back_passes")
    return back.main(["--passes", str(args.passes), "--seed", "42", "--m1", str(args.m1), "--m2", str(args.m2),
                      "--out", args.out, *rest])


if __name__ == "__main__":
    sys.path.insert(0, str(EXPERIMENTS / "pcqm_interp_train_500k_20261221"))
    raise SystemExit(main())
